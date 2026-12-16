#!/usr/bin/env python3
"""Unitree R1 simulation: PICO -> official TeleVuer -> localhost UDP -> IK.

Run this same file twice, using the existing environments:
  conda activate tv
  python control_arm_v4.py --tracking --controller right

  source .venv/bin/activate
  mjpython control_arm_v4.py --sim --arm right

Controller and arm can be selected independently. Default controller: right;
default simulated arm: left (maintains the previous simulated arm).
Simulation ONLY. No Unitree motor commands, no DDS, no camera streaming.
"""

import argparse
import json
import math
import multiprocessing as mp
import socket
import sys
import time
from pathlib import Path

HOST = "127.0.0.1"
PORT = 5005
TIMEOUT = 0.35
GRIP_ON = 0.6
GRIP_OFF = 0.4
MAX_DISPLACEMENT = 0.20  # metres, per clutch engagement
MAX_SPEED = math.radians(45)
DAMPING = 0.05
GAIN = 5.0

ARM_JOINT_SUFFIXES = [
    "shoulder_pitch_joint",
    "shoulder_roll_joint",
    "shoulder_yaw_joint",
    "elbow_joint",
    "wrist_roll_joint",
]
DEFAULT_MODEL = "unitree_mujoco/unitree_robots/r1/scene.xml"


def controller_sample(event, button, controller="right"):
    """Extract the chosen controller's position and clutch button."""
    matrix = [float(x) for x in event.value[controller]]
    state = event.value[controller + "State"]
    if len(matrix) != 16 or not all(map(math.isfinite, matrix)):
        raise ValueError("expected 16 finite pose values")
    if abs(matrix[15] - 1.0) > 0.01:
        raise ValueError(f"invalid homogeneous pose: matrix[15]={matrix[15]}")
    if not any(abs(matrix[i]) > 0.01 for i in (0, 1, 2, 4, 5, 6, 8, 9, 10)):
        raise ValueError("pose rotation unavailable")
    if button + "Value" not in state and button not in state:
        raise ValueError(f"missing {button} button; state keys={list(state)}")
    raw = state.get(button + "Value", state.get(button, False))
    grip = float(raw)
    if not math.isfinite(grip) or not 0.0 <= grip <= 1.0:
        raise ValueError(f"invalid clutch value: {grip}")
    return matrix[12:15], grip


def run_tracking(args):
    # The previously-tested TeleVuer process workaround on Intel macOS.
    # Do this before importing TeleVuer or starting any threads.
    if sys.platform == "darwin":
        mp.set_start_method("fork")

    from televuer import TeleVuer

    class ForwardingTeleVuer(TeleVuer):
        """Forward actual WebXR input events rather than cached poses."""

        async def on_controller_move(self, event, session, fps=60):
            now = time.monotonic()
            report = args.debug and now - getattr(self, "_last_debug", -math.inf) >= 1.0
            if report:
                self._last_debug = now

            try:
                position, grip = controller_sample(event, args.button, args.controller)
                # Wall clock is common to both Python interpreters. Older
                # Python releases on macOS may use different monotonic origins.
                packet = json.dumps({
                    "position": position,
                    "grip": grip,
                    "sent_at": time.time(),
                }).encode()
                if not hasattr(self, "_udp_socket"):
                    self._udp_socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                    self._udp_socket.setblocking(False)
                self._udp_socket.sendto(packet, (HOST, args.port))

                if report:
                    print(f"[XR] sent {args.controller}: "
                          f"position={position} {args.button}={grip:.2f}", flush=True)

            except (AttributeError, KeyError, TypeError, ValueError, OverflowError, OSError) as exc:
                if report:
                    raw = getattr(event, "value", None)
                    print(f"[XR] event rejected: {exc}; payload={str(raw)[:1400]}", flush=True)

            # Preserve the official handler and shared pose state. Forwarding
            # takes place first so a handler error cannot hide the UDP test.
            try:
                await super().on_controller_move(event, session)
            except Exception as exc:
                if report:
                    print(f"[XR] Unitree handler error: {exc}", flush=True)

    tv = ForwardingTeleVuer(
        use_hand_tracking=False,
        binocular=False,
        img_shape=(480, 640),
        display_mode="pass-through",
        zmq=False,
        webrtc=False,
        cert_file=args.cert,
        key_file=args.key,
    )
    print(f"TeleVuer started; forwarding {args.controller} controller to {HOST}:{args.port}", flush=True)
    print(f"Clutch button: {args.button}. Connect PICO to the existing HTTPS URL.", flush=True)
    try:
        while tv.process.is_alive():
            time.sleep(0.25)
        print("TeleVuer server stopped.", flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        tv.close()


def receive_latest(sock, previous, stats=None):
    """Use a shared wall clock for packet age, local monotonic for timeout."""
    newest = previous
    newest_sent = -math.inf
    for _ in range(256):
        try:
            raw, _ = sock.recvfrom(1024)
        except BlockingIOError:
            break

        if stats is not None:
            stats["received"] += 1
        try:
            event = json.loads(raw)
            position = [float(v) for v in event["position"]]
            grip = float(event["grip"])
            sent_at = float(event["sent_at"])
            age = time.time() - sent_at
            if len(position) != 3 or not all(map(math.isfinite, position)):
                raise ValueError("invalid XYZ")
            if not 0.0 <= grip <= 1.0:
                raise ValueError("invalid grip")
            if not -0.05 <= age <= TIMEOUT:
                raise ValueError(f"packet age {age:.3f}s")
            if sent_at >= newest_sent:
                newest_sent = sent_at
                newest = (position, grip, time.monotonic())
            if stats is not None:
                stats["accepted"] += 1
        except (ValueError, KeyError, TypeError, OverflowError) as exc:
            if stats is not None:
                stats["rejected"] += 1
                stats["reason"] = str(exc)
    return newest


def xr_to_robot(delta):
    """Initial axis mapping: XR right/up/back -> robot forward/left/up."""
    import numpy as np
    x, y, z = delta
    return np.array([-z, -x, y])


class Clutch:
    """Relative displacement with hysteresis and release-to-rearm."""

    def __init__(self, scale):
        self.scale = scale
        self.armed = False
        self.active = False
        self.xr_origin = None
        self.robot_origin = None

    def update(self, sample, now, wrist):
        import numpy as np

        if sample is None or not 0.0 <= now - sample[2] <= TIMEOUT:
            self.armed = self.active = False
            return wrist.copy(), "WAITING / release grip"

        position, grip, _ = sample
        position = np.array(position, dtype=float)

        if grip <= GRIP_OFF:
            self.armed = True
            self.active = False
            return wrist.copy(), "READY / hold grip"

        if not self.armed:
            return wrist.copy(), "RELEASE GRIP"

        if not self.active:
            if grip < GRIP_ON:
                return wrist.copy(), "READY / hold grip"
            self.active = True
            self.xr_origin = position.copy()
            self.robot_origin = wrist.copy()

        offset = self.scale * xr_to_robot(position - self.xr_origin)
        distance = np.linalg.norm(offset)
        if distance > MAX_DISPLACEMENT:
            offset *= MAX_DISPLACEMENT / distance

        return self.robot_origin + offset, "ACTIVE"


def run_sim(args):
    import mujoco
    import mujoco.viewer
    import numpy as np

    model_path = Path(args.model).expanduser().resolve()
    if not model_path.is_file():
        raise SystemExit(f"Model not found: {model_path}\nUse --model /path/to/scene.xml")
    model = mujoco.MjModel.from_xml_path(str(model_path))
    data = mujoco.MjData(model)

    joints = [model.joint(f"{args.arm}_{suffix}") for suffix in ARM_JOINT_SUFFIXES]
    qpos = [int(j.qposadr[0]) for j in joints]
    dofs = [int(j.dofadr[0]) for j in joints]
    minimum = np.array([j.range[0] for j in joints])
    maximum = np.array([j.range[1] for j in joints])
    hand = model.body(f"{args.arm}_wrist_roll_link")
    jacp = np.zeros((3, model.nv))
    jacr = np.zeros((3, model.nv))

    mujoco.mj_forward(model, data)
    clutch = Clutch(args.scale)
    sample = None
    stats = {"received": 0, "accepted": 0, "rejected": 0, "reason": "-"}

    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.bind((HOST, args.port))
        sock.setblocking(False)
        print(f"R1 v4: {args.arm} arm; listening on {HOST}:{args.port}; scale={args.scale}", flush=True)
        print("Release grip, hold grip to calibrate, move controller, release to freeze.")
        print("Close the viewer to exit.")

        with mujoco.viewer.launch_passive(model, data) as viewer:
            previous_time = time.monotonic()
            last_print = 0.0

            while viewer.is_running():
                now = time.monotonic()
                dt = min(now - previous_time, 0.05)
                previous_time = now
                sample = receive_latest(sock, sample, stats)
                now = time.monotonic()

                with viewer.lock():
                    wrist = data.xpos[hand.id].copy()
                    target, status = clutch.update(sample, now, wrist)

                    if clutch.active:
                        error = target - wrist
                        mujoco.mj_jacBody(model, data, jacp, jacr, hand.id)
                        J = jacp[:, dofs]
                        dq = J.T @ np.linalg.solve(
                            J @ J.T + DAMPING**2 * np.eye(3),
                            GAIN * error,
                        )
                        dq = np.clip(dq, -MAX_SPEED, MAX_SPEED)
                        data.qpos[qpos] = np.clip(
                            data.qpos[qpos] + dq * dt, minimum, maximum
                        )
                        # Kinematics only: deliberately no mj_step().
                        mujoco.mj_forward(model, data)

                    actual = data.xpos[hand.id].copy()

                if now - last_print >= 0.5:
                    grip = sample[1] if sample is not None and now - sample[2] <= TIMEOUT else 0.0
                    error_mm = np.linalg.norm(target - actual) * 1000
                    print(f"{status:24s} grip={grip:.2f} "
                          f"target={np.round(target, 3)} "
                          f"actual={np.round(actual, 3)} "
                          f"error={error_mm:.1f} mm", flush=True)
                    if args.debug:
                        print(f"[UDP] {stats}", flush=True)
                    last_print = now

                viewer.sync()
                time.sleep(0.02)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--tracking", action="store_true", help="Run TeleVuer in Conda tv")
    mode.add_argument("--sim", action="store_true", help="Run MuJoCo using mjpython")
    parser.add_argument("--controller", choices=["left", "right"], default="right",
                        help="PICO controller used in tracking mode (default: right)")
    parser.add_argument("--arm", choices=["left", "right"], default="left",
                        help="Simulated arm used in simulation mode (default: left)")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument("--scale", type=float, default=0.6, help="Robot/controller travel ratio")
    parser.add_argument("--button", choices=["squeeze", "trigger"], default="squeeze")
    parser.add_argument("--debug", action="store_true", help="Log XR events and UDP packet counters")
    parser.add_argument("--cert", help="Optional absolute path to the HTTPS certificate")
    parser.add_argument("--key", help="Optional absolute path to the HTTPS private key")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("--port must be 1..65535")
    if not math.isfinite(args.scale) or not 0 < args.scale <= 1:
        parser.error("--scale must be greater than 0 and at most 1")
    if args.tracking:
        run_tracking(args)
    else:
        run_sim(args)


if __name__ == "__main__":
    main()
