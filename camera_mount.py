import argparse
import ipaddress
import json
import os
import sys
from math import hypot
from pathlib import Path
from threading import Event, Lock, Thread
from time import monotonic
from urllib.error import URLError
from urllib.request import ProxyHandler, Request, build_opener
from uuid import uuid4

import cv2
import numpy as np
import torch

from ball import circle_crop
from camera_stream import CameraStream
from tabletop import BALL_MODEL, webcam
from usb_bridge import open_usb_bridge


ALIGNMENT_PATH = Path(__file__).resolve().with_name("mount_alignment.json")
CENTER_STOP = 40
CENTER_START = 65
PAN_CENTER_STOP = 20
PAN_CENTER_START = 34
TILT_CENTER_STOP = 28
TILT_CENTER_START = 44
AIM_Y_FRACTION = 0.40
CONTROLLER_DEADBAND = 80
CORRECTION_RAMP = 160
BRAKE_LOOKAHEAD = 0.055
REVERSE_CONFIRMATION = 0.075
USB_COMMAND_INTERVAL = 0.045
USB_COMMAND_MAX_AGE = 0.10
LOCK_FRAMES = 2
OBSERVATION_TIMEOUT = 0.22
DETECTION_GRACE = 0.13
APPEARANCE_SIZE = 28
_rows, _cols = np.ogrid[:APPEARANCE_SIZE, :APPEARANCE_SIZE]
BALL_INTERIOR = (_rows - 13.5)**2 + (_cols - 13.5)**2 <= 7.5**2


def load_alignment(path):
    if path is None:
        return {}
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return saved if isinstance(saved, dict) else {}


def screen_offset(position, dimension, target=0.5):
    return max(-1000, min(1000, round((position / dimension - target) * 2000)))


class AxisCorrection:
    def __init__(self, center_stop=CENTER_STOP, center_start=CENTER_START, *, braking_floor=0):
        self.center_stop = center_stop
        self.center_start = center_start
        self.braking_floor = braking_floor
        self.error = 0
        self.offset = 0
        self.direction = 0
        self.reverse_since = None

    def update(self, current, previous, now, elapsed):
        self.error = current
        reversing = self.direction * current < 0
        if not reversing or abs(current) < self.center_start:
            self.reverse_since = None
        elif self.reverse_since is None:
            self.reverse_since = now

        if (min(abs(current), abs(previous)) <= self.center_stop or current * previous <= 0 or
                (reversing and (self.reverse_since is None or now - self.reverse_since < REVERSE_CONFIRMATION))):
            self.offset = 0
            return 0

        # Estimate how much closer the ball will be by the time this command takes effect.
        averaged = round((2 * current + previous) / 3)
        magnitude = min(abs(current), abs(averaged))
        closing = max(0, abs(previous) - abs(current))
        braking = round(closing * BRAKE_LOOKAHEAD / max(0.025, elapsed))
        magnitude = max(self.braking_floor, round(0.45 * magnitude), magnitude - braking)
        if magnitude <= self.center_stop or (not self.offset and abs(current) < self.center_start):
            self.offset = 0
            return 0

        magnitude = min(magnitude, abs(self.offset) + CORRECTION_RAMP)
        self.direction = 1 if current > 0 else -1
        self.offset = self.direction * magnitude
        return self.offset


def controller_offset(offset, center_stop=CENTER_STOP):
    if offset == 0:
        return 0
    # Scale the remaining screen error into the controller's usable input range.
    travel = (abs(offset) - center_stop) / (1000 - center_stop)
    magnitude = CONTROLLER_DEADBAND + 1 + round(travel * (999 - CONTROLLER_DEADBAND))
    return magnitude if offset > 0 else -magnitude


def ball_appearance(frame, circle):
    crop = circle_crop(frame, circle, APPEARANCE_SIZE)
    interior = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)[BALL_INTERIOR]
    middle = np.median(interior, axis=0)
    dark, light = np.percentile(interior[:, 0], (20, 80))
    return np.append(middle, light - dark)


def similar_ball(current, reference):
    return np.all(np.abs(current - reference) <= (58, 28, 28, 43))


def nearby_observations(current, previous, max_travel=0):
    x, y, radius = current
    old_x, old_y, old_radius = previous
    return (0.65 <= radius / old_radius <= 1.55 and
            hypot(x - old_x, y - old_y) <= max(12, 1.35 * max(radius, old_radius), max_travel))


class CameraMount:
    def __init__(self, address, *, stream_address=None, reverse_pan=None, reverse_tilt=None, invert_feed=True,
                 alignment_path=None, bridge=None):
        video_address = stream_address or address
        self.bridge = bridge
        self.stream = f"http://{video_address}:81/stream" if bridge is None else "USB camera"
        self.snapshot = f"http://{video_address}/capture"
        self.endpoint = f"http://{address}/follow"
        self.alignment_path = alignment_path
        saved = load_alignment(alignment_path)
        if reverse_pan is None:
            reverse_pan = saved.get("reverse_pan") is True
        if reverse_tilt is None:
            reverse_tilt = saved.get("reverse_tilt") is True
        self.pan_sign = -1 if reverse_pan else 1
        self.tilt_sign = -1 if reverse_tilt else 1
        self.invert_feed = invert_feed
        self.opener = build_opener(ProxyHandler({}))
        self.lock = Lock()
        self.stop = Event()
        self.command_ready = Event()
        self.active = False
        self.reference_appearance = None
        self.clear_observation()
        self.connection_error = False
        self.worker = Thread(target=self.send_latest, name="camera-mount", daemon=True)
        self.worker.start()

    def clear_observation(self):
        self.previous = None
        self.previous_appearance = None
        self.last_seen = None
        self.last_confirmed = None
        self.observations = 0
        self.pending = None
        self.pan_axis = AxisCorrection(PAN_CENTER_STOP, PAN_CENTER_START,
                                       braking_floor=PAN_CENTER_STOP + 1)
        self.tilt_axis = AxisCorrection(TILT_CENTER_STOP, TILT_CENTER_START,
                                        braking_floor=TILT_CENTER_STOP + 1)

    def toggle(self):
        with self.lock:
            self.active = not self.active
            self.reference_appearance = None
            self.clear_observation()
            self.connection_error = False
            self.command_ready.set()

    def key(self, key):
        action = chr(key).lower()
        if action == "f":
            self.toggle()
        elif action in ("r", "h", "v"):
            with self.lock:
                if action in ("r", "h"):
                    self.pan_sign *= -1
                if action in ("r", "v"):
                    self.tilt_sign *= -1
                self.clear_observation()
                self.command_ready.set()
            self.save_alignment()

    def save_alignment(self):
        path = self.alignment_path
        if path is None:
            return
        temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
        try:
            temporary.write_text(json.dumps({"reverse_pan": self.pan_sign < 0, "reverse_tilt": self.tilt_sign < 0}),
                                 encoding="utf-8")
            temporary.replace(path)
        except OSError as error:
            print(f"Could not save mount direction settings: {error}", file=sys.stderr)
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass

    def draw_alignment_controls(self, frame):
        height, width = frame.shape[:2]
        cv2.drawMarker(frame, (width // 2, round(height * AIM_Y_FRACTION)), (245, 245, 245),
                       cv2.MARKER_CROSS, 15, 1, cv2.LINE_AA)
        cv2.rectangle(frame, (0, height - 22), (width, height), (24, 24, 24), cv2.FILLED)
        cv2.putText(frame, "R reverse both | H pan | V tilt", (8, height - 7),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.44, (235, 235, 235), 1, cv2.LINE_AA)

    def open_stream(self):
        return CameraStream(self.stream, self.snapshot, bridge=self.bridge)

    def orient_frame(self, frame):
        if self.invert_feed:
            return cv2.rotate(frame, cv2.ROTATE_180)
        return frame

    def miss_observation(self, now):
        # Let the current movement ride through a missed frame without refreshing its command.
        self.pending = None
        if self.last_seen is None or now - self.last_seen >= DETECTION_GRACE:
            self.clear_observation()

    def observe(self, frame, circle, *, confirmed=True):
        with self.lock:
            if not self.active or frame is None:
                self.clear_observation()
                if self.active:
                    self.command_ready.set()
                return
            now = monotonic()
            if self.last_seen is not None and now - self.last_seen > OBSERVATION_TIMEOUT:
                self.clear_observation()
            locked = self.observations >= LOCK_FRAMES
            # Motion tracking can bridge a brief detection gap on the same locked ball.
            recent_confirmation = (self.last_confirmed is not None and
                                   now - self.last_confirmed < OBSERVATION_TIMEOUT)
            if circle is None or (not confirmed and not (locked and recent_confirmation)):
                self.miss_observation(now)
                return
            appearance = ball_appearance(frame, circle)
            if self.reference_appearance is not None and not similar_ball(appearance, self.reference_appearance):
                self.miss_observation(now)
                return

            height, width = frame.shape[:2]
            previous = self.previous
            # A visually consistent ball can move farther between frames during a quick pass.
            elapsed = 0 if self.last_seen is None else now - self.last_seen
            max_travel = min(height, width) * min(0.20, 4 * elapsed) if locked else 0
            consistent = (previous is not None and nearby_observations(circle, previous, max_travel) and
                          similar_ball(appearance, self.previous_appearance))
            if locked and not consistent:
                self.miss_observation(now)
                return
            self.previous = circle
            self.previous_appearance = appearance
            self.last_seen = now
            if confirmed:
                self.last_confirmed = now
            if not consistent:
                self.observations = 1
                self.pending = None
                return
            self.observations = min(self.observations + 1, LOCK_FRAMES)
            if self.observations < LOCK_FRAMES:
                return
            if self.reference_appearance is None:
                self.reference_appearance = appearance

            x, y, _ = circle
            old_x, old_y, _ = previous
            pan = self.pan_axis.update(screen_offset(x, width), screen_offset(old_x, width), now, elapsed)
            tilt = self.tilt_axis.update(screen_offset(y, height, AIM_Y_FRACTION),
                                         screen_offset(old_y, height, AIM_Y_FRACTION), now, elapsed)
            if pan or tilt:
                self.pending = (now, self.pan_sign * controller_offset(pan, PAN_CENTER_STOP),
                                self.tilt_sign * controller_offset(tilt, TILT_CENTER_STOP))
            else:
                self.pending = None
            self.command_ready.set()

    def label(self):
        with self.lock:
            if not self.active:
                return "F: start follow"
            if self.connection_error:
                return "Mount connection lost | F: pause"
            if (self.observations < LOCK_FRAMES or self.last_seen is None or
                    monotonic() - self.last_seen >= DETECTION_GRACE):
                return "Waiting for black ball | F: pause"
            if self.pan_axis.offset or self.tilt_axis.offset:
                return "Following | F: pause"
            if (abs(self.pan_axis.error) < self.pan_axis.center_start and
                    abs(self.tilt_axis.error) < self.tilt_axis.center_start):
                return "Ball near center | F: pause"
            return "Waiting for steady target | F: pause"

    def take_command(self, *, moving, max_age):
        with self.lock:
            now = monotonic()
            update = self.pending
            self.pending = None
            if update is not None and now - update[0] <= max_age:
                return update[1:]
            if moving and (self.last_seen is None or now - self.last_seen >= DETECTION_GRACE or
                           not (self.pan_axis.offset or self.tilt_axis.offset)):
                return 0, 0
            return None

    def send_latest(self):
        moving = False
        while not self.stop.is_set():
            if self.bridge is None:
                if self.stop.wait(0.10):
                    break
            else:
                self.command_ready.wait(USB_COMMAND_INTERVAL)
                self.command_ready.clear()
                if self.stop.is_set():
                    break
            try:
                if self.bridge is not None:
                    # Pick the command after the video transaction releases the serial port.
                    with self.lock:
                        has_work = self.pending is not None or moving
                    if not has_work:
                        continue
                    result = self.bridge.send_offset(
                        lambda: self.take_command(moving=moving, max_age=USB_COMMAND_MAX_AGE)
                    )
                    if result is None:
                        continue
                    offsets, healthy = result
                    if healthy:
                        moving = any(offsets)
                else:
                    offsets = self.take_command(moving=False, max_age=0.24)
                    if offsets is None:
                        continue
                    pan, tilt = offsets
                    request = Request(self.endpoint, data=f"{pan},{tilt}".encode("ascii"), method="POST",
                                      headers={"Content-Type": "text/plain"})
                    with self.opener.open(request, timeout=0.16) as response:
                        response.read()
                    healthy = True
            except (OSError, URLError):
                healthy = False
            with self.lock:
                if self.active:
                    self.connection_error = not healthy

    def close(self):
        self.stop.set()
        self.command_ready.set()
        self.worker.join(timeout=0.4)


def camera_address(candidate):
    try:
        address = ipaddress.IPv4Address(candidate)
    except ValueError as error:
        raise argparse.ArgumentTypeError("Enter the IPv4 address printed by the ESP32-CAM.") from error
    if not (address.is_private or address.is_link_local) or address.is_unspecified:
        raise argparse.ArgumentTypeError("Enter the local address of your ESP32-CAM.")
    return address


def main():
    parser = argparse.ArgumentParser(description="Center the ESP32-CAM camera mount on your black ball.")
    parser.add_argument("--port", help="USB COM port of the ESP32 controller")
    parser.add_argument("--wifi", action="store_true", help="use earlier Wi-Fi controller firmware")
    parser.add_argument("--address", type=camera_address, default="192.168.4.1", help="servo controller IP")
    parser.add_argument("--stream-address", type=camera_address, default="192.168.4.200", help="camera board IP")
    parser.add_argument("--reverse-pan", action=argparse.BooleanOptionalAction)
    parser.add_argument("--reverse-tilt", action=argparse.BooleanOptionalAction)
    parser.add_argument("--no-invert", action="store_true", help="show the original camera orientation")
    args = parser.parse_args()

    torch.set_num_threads(min(4, os.cpu_count() or 1))
    bridge = None
    mount = None
    try:
        if not args.wifi:
            bridge = open_usb_bridge(args.port)
        mount = CameraMount(args.address, stream_address=args.stream_address,
                            reverse_pan=args.reverse_pan, reverse_tilt=args.reverse_tilt,
                            invert_feed=not args.no_invert, alignment_path=ALIGNMENT_PATH, bridge=bridge)
        webcam(mount.stream, model_path=BALL_MODEL, threshold=0.66, ball=True, mount=mount)
    except (OSError, ValueError, cv2.error) as error:
        parser.exit(1, f"{error}\n")
    finally:
        if mount is not None:
            mount.close()
        if bridge is not None:
            bridge.close()


if __name__ == "__main__":
    main()
