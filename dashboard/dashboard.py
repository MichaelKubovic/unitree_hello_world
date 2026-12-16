#!/usr/bin/env python3
"""Read-only, workstation-hosted Unitree R1 diagnostics."""
import argparse
import json
import math
import socket
import threading
import time
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
from unitree_sdk2py.go2.video.video_client import VideoClient
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_


TOPIC = "rt/lowstate"
STATIC = Path(__file__).with_name("static")
# DDS motor slots from the installed R1 r1_low_level_example.py (26 joints).
GROUPS = (
    (0, "Left leg", ("Hip pitch", "Hip roll", "Hip yaw", "Knee", "Ankle pitch", "Ankle roll")),
    (6, "Right leg", ("Hip pitch", "Hip roll", "Hip yaw", "Knee", "Ankle pitch", "Ankle roll")),
    (12, "Waist", ("Waist roll", "Waist yaw")),
    (15, "Left arm", ("Shoulder pitch", "Shoulder roll", "Shoulder yaw", "Elbow", "Wrist roll")),
    (22, "Right arm", ("Shoulder pitch", "Shoulder roll", "Shoulder yaw", "Elbow", "Wrist roll")),
    (29, "Head", ("Head pitch", "Head yaw")),
)


def finite(value):
    return value if math.isfinite(value) else None


def age_ms(received):
    return None if received is None else round((time.monotonic() - received) * 1000)


class Telemetry:
    def __init__(self):
        self.lock = threading.Lock()
        self.latest = None
        self.received = None
        self.count = 0

    def receive(self, sample):
        with self.lock:
            self.latest = sample
            self.received = time.monotonic()
            self.count += 1

    def snapshot(self):
        with self.lock:
            sample = self.latest
            result = dict(age_ms=age_ms(self.received), samples=self.count,
                          tick=None, joints=[], imu=None)
        if sample is None:
            return result
        joints = []
        for start, group, names in GROUPS:
            for slot, name in enumerate(names, start):
                motor = sample.motor_state[slot]
                if sample.mode_pr == 1 and name.startswith("Ankle"):
                    name = "Ankle B" if name == "Ankle pitch" else "Ankle A"
                joints.append(dict(slot=slot, group=group, name=name, q=finite(motor.q),
                                   dq=finite(motor.dq), temperature=list(motor.temperature)))
        imu = sample.imu_state
        vectors = {key: [finite(x) for x in getattr(imu, key)]
                   for key in ("rpy", "gyroscope", "accelerometer", "quaternion")}
        result.update(joints=joints, tick=sample.tick,
                      imu=dict(**vectors, temperature=imu.temperature))
        return result


class Camera:
    """Share one rate-limited image reader among browser streams."""
    def __init__(self, client):
        self.client = client
        self.changed = threading.Condition()
        self.viewers = 0
        self.closed = False
        self.sequence = 0
        self.jpeg = None
        self.received = None
        self.error = None
        self.worker = threading.Thread(target=self.capture, daemon=True)

    def capture(self):
        while True:
            with self.changed:
                self.changed.wait_for(lambda: self.closed or self.viewers > 0)
                if self.closed:
                    return
            started = time.monotonic()
            try:
                code, payload = self.client.GetImageSample()
                if code:
                    raise ValueError(f"Image request returned SDK code {code}")
                jpeg = bytes(payload)
                if not jpeg.startswith(b'\xff\xd8') or not jpeg.endswith(b'\xff\xd9'):
                    raise ValueError("Camera returned an incomplete JPEG")
            except Exception as exc:
                with self.changed:
                    self.error = str(exc)
                delay = 1.0
            else:
                with self.changed:
                    self.jpeg = jpeg
                    self.sequence += 1
                    self.received = time.monotonic()
                    self.error = None
                    self.changed.notify_all()
                delay = 0.25
            with self.changed:
                self.changed.wait_for(lambda: self.closed, max(0, delay - (time.monotonic() - started)))

    def snapshot(self):
        with self.changed:
            return dict(age_ms=age_ms(self.received), error=self.error)

    def stream(self, output):
        with self.changed:
            self.viewers += 1
            previous = self.sequence
            self.changed.notify_all()
        try:
            while True:
                with self.changed:
                    changed = self.changed.wait_for(lambda: self.closed or self.sequence != previous, 5)
                    if self.closed or not changed:
                        return
                    previous, jpeg = self.sequence, self.jpeg
                output.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                             + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n")
        finally:
            with self.changed:
                self.viewers -= 1

    def close(self):
        with self.changed:
            self.closed = True
            self.changed.notify_all()
        self.worker.join(timeout=3)


class Handler(BaseHTTPRequestHandler):
    assets = {"/": ("index.html", "text/html; charset=utf-8"),
              "/dashboard.css": ("dashboard.css", "text/css"),
              "/dashboard.js": ("dashboard.js", "text/javascript")}

    def __init__(self, *args, telemetry, camera, interface, **kwargs):
        self.telemetry = telemetry
        self.camera = camera
        self.interface = interface
        super().__init__(*args, **kwargs)

    def log_request(self, code="-", size="-"):
        if isinstance(code, int) and code >= 400:
            super().log_request(code, size)

    def do_GET(self):
        path = urlsplit(self.path).path
        if path in self.assets:
            filename, content_type = self.assets[path]
            body = (STATIC / filename).read_bytes()
        elif path == "/api/state":
            content_type = "application/json"
            body = json.dumps(dict(interface=self.interface, topic=TOPIC,
                                   state=self.telemetry.snapshot(), camera=self.camera.snapshot()),
                              allow_nan=False, separators=(",", ":")).encode()
        elif path == "/camera.mjpg":
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.connection.settimeout(5)
            try:
                self.camera.stream(self.wfile)
            except (BrokenPipeError, ConnectionResetError, socket.timeout):
                pass
            return
        else:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("interface", nargs="?", default="en6", help="robot Ethernet interface (default en6)")
    parser.add_argument("--port", type=int, default=8080, help="local browser port (default 8080)")
    args = parser.parse_args()
    ChannelFactoryInitialize(0, args.interface)
    telemetry = Telemetry()
    subscriber = ChannelSubscriber(TOPIC, LowState_)
    subscriber.Init(telemetry.receive)
    client = VideoClient()
    client.SetTimeout(1.5)
    client.Init()
    camera = Camera(client)
    camera.worker.start()
    handler = partial(Handler, telemetry=telemetry, camera=camera, interface=args.interface)
    try:
        with ThreadingHTTPServer(("127.0.0.1", args.port), handler) as server:
            print(f"R1 diagnostics at http://127.0.0.1:{server.server_port} via {args.interface}", flush=True)
            server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        camera.close()
        subscriber.Close()


if __name__ == "__main__":
    main()
