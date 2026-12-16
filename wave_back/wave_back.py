#!/usr/bin/env python3
"""Wave back to one person using the R1 camera and a stored arm action.

From the workshop root, run .venv/bin/python wave_back/wave_back.py en6
Add --gesture 26 for wave_above_head (default 25, wave_under_head).
Face the stationary camera, centered, with your upper body in view. Wave one
hand left and right beside your head, keeping it on one side of the picture.
"""
import argparse
import logging
from pathlib import Path
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from list_gestures.list_gestures import R1ArmActionClient, ROBOT_INTERFACE, call_checked
from unitree_sdk2py.core.channel import ChannelFactoryInitialize
from unitree_sdk2py.go2.video.video_client import VideoClient


WAVES = {25: "wave_under_head", 26: "wave_above_head"}
WIDTH = 320  # All motion thresholds below use pixels at this image width.
REQUIRED_STROKES = 2
MIN_STROKE = 18
MAX_GAP = 0.6
QUIET_TIME = 1.0


def moving_hand(previous, current):
    """Estimate the moving patch beside the centered person, in image pixels."""
    height, width = current.shape
    delta = cv2.absdiff(previous, current)
    mask = cv2.threshold(delta, 18, 255, cv2.THRESH_BINARY)[1]
    # Ignore the central torso and the bottom of the picture.
    mask[int(height * 0.75):] = 0
    mask[:, int(width * 0.40):int(width * 0.60)] = 0
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    # Camera movement or a lighting change can affect a large part of the frame.
    if cv2.countNonZero(mask) > 0.10 * mask.size:
        return None
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    patch = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(patch)
    if cv2.contourArea(patch) < 30 or w > width * 0.35 or h > height * 0.55:
        return None
    return x + w / 2, y + h / 2


class Strokes:
    """Count alternating excursions from the most recent horizontal extreme."""

    def __init__(self):
        self.anchor = None
        self.last_seen = 0.0
        self.last_stroke = 0.0
        self.direction = 0
        self.count = 0

    def observe(self, point, now):
        expired = now - self.last_seen > MAX_GAP or now - self.last_stroke > 1.6
        if expired:
            self.anchor = None
            self.count = 0
            self.direction = 0
        if point is None:
            return False
        x, y = point
        self.last_seen = now
        if (self.anchor is None
                or (self.anchor[0] < WIDTH / 2) != (x < WIDTH / 2)
                or abs(y - self.anchor[1]) > MIN_STROKE):
            self.anchor = point
            self.last_stroke = now
            self.direction = 0
            self.count = 0
            return False

        dx = x - self.anchor[0]
        if self.direction * dx > 0:
            self.anchor = (x, self.anchor[1])
        elif abs(dx) >= MIN_STROKE and abs(dx) >= 1.6 * abs(y - self.anchor[1]):
            self.direction = 1 if dx > 0 else -1
            self.anchor = (x, self.anchor[1])
            self.last_stroke = now
            self.count += 1
        return self.count >= REQUIRED_STROKES


def read_frame(video):
    code, payload = video.GetImageSample()
    if code or payload is None or len(payload) == 0:
        raise RuntimeError(f"Camera sample failed (SDK code {code})")
    frame = cv2.imdecode(np.frombuffer(bytes(payload), np.uint8), cv2.IMREAD_GRAYSCALE)
    if frame is None:
        raise RuntimeError("Could not decode the robot camera frame")
    height, width = frame.shape
    small = cv2.resize(frame, (WIDTH, max(1, round(height * WIDTH / width))),
                       interpolation=cv2.INTER_AREA)
    return cv2.GaussianBlur(small, (5, 5), 0)


def watch(video, arm, gesture):
    previous = None
    previous_time = 0.0
    strokes = Strokes()
    waiting_for_quiet = False
    last_motion = 0.0
    last_state = None
    last_log = 0.0
    while True:
        frame = read_frame(video)
        now = time.monotonic()
        point = None
        fresh_pair = (previous is not None and frame.shape == previous.shape
                      and now - previous_time <= MAX_GAP)
        if fresh_pair:
            point = moving_hand(previous, frame)
        else:
            strokes = Strokes()
        previous, previous_time = frame, now

        if waiting_for_quiet:
            if point is not None or not fresh_pair:
                last_motion = now
            waiting_for_quiet = now - last_motion < QUIET_TIME
            state = "Waiting for the hand to pause" if waiting_for_quiet else "Watching"
        elif strokes.observe(point, now):
            logging.info("Wave detected. Sending preset %d %s", gesture, WAVES[gesture])
            call_checked(f"Preset {gesture}", arm.ExecuteAction(gesture))
            logging.info("Robot accepted preset %d", gesture)
            waiting_for_quiet = True
            last_motion = time.monotonic()
            previous = None
            strokes = Strokes()
            state = "Waiting for the hand to pause"
        elif strokes.count or point is not None:
            state = f"Tracking movement ({strokes.count}/{REQUIRED_STROKES} horizontal strokes)"
        else:
            state = "Watching"

        if state != last_state or now - last_log >= 3:
            logging.info(state)
            last_state, last_log = state, now
        time.sleep(0.04)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("interface", nargs="?", default=ROBOT_INTERFACE,
                        help=f"robot Ethernet interface (default {ROBOT_INTERFACE})")
    parser.add_argument("--gesture", choices=WAVES, type=int, default=25,
                        help="25 wave_under_head (default) or 26 wave_above_head")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        datefmt="%H:%M:%S")
    logging.info("Connecting to R1 on %s for preset %d %s",
                 args.interface, args.gesture, WAVES[args.gesture])
    try:
        ChannelFactoryInitialize(0, args.interface)
        video = VideoClient()
        video.SetTimeout(1.5)
        video.Init()
        arm = R1ArmActionClient()
        arm.SetTimeout(30.0)
        arm.Init()
        logging.info("Stand centered and wave one hand beside your head. Ctrl-C to stop.")
        watch(video, arm, args.gesture)
    except KeyboardInterrupt:
        logging.info("Stopped")
    except (RuntimeError, cv2.error) as error:
        logging.error("%s", error)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
