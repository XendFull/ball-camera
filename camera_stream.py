from contextlib import closing
from http.client import HTTPConnection, HTTPException
from threading import Condition, Event, Thread
from time import monotonic, sleep
from urllib.parse import urlsplit

import cv2
import numpy as np


class CameraStream:
    """Poll the newest camera JPEG, or read MJPEG from earlier firmware."""

    stale_after = 0.45
    timeout_ms = 8000
    frame_interval = 0.095
    usb_interval = 1 / 30
    usb_retry_interval = 0.012

    def __init__(self, url, snapshot_url=None, *, bridge=None):
        self.url = url
        self.bridge = bridge
        self.snapshot = urlsplit(snapshot_url) if snapshot_url is not None else None
        self._condition = Condition()
        self._stop = Event()
        self._latest = None
        self._last_frame = None
        self._worker = Thread(target=self._receive, name="camera-stream", daemon=True)
        self._worker.start()

    def read(self):
        with self._condition:
            self._condition.wait_for(lambda: self._latest is not None or self._stop.is_set(), timeout=0.05)
            frame = self._latest
            self._latest = None
            if frame is not None and monotonic() - self._last_frame <= self.stale_after:
                return True, frame
            return False, None

    def stale(self):
        with self._condition:
            return self._last_frame is None or monotonic() - self._last_frame > self.stale_after

    def release(self):
        self._stop.set()
        with self._condition:
            self._condition.notify_all()
        self._worker.join(timeout=self.timeout_ms / 1000 + 0.5)

    def _publish(self, frame):
        with self._condition:
            self._latest = frame
            self._last_frame = monotonic()
            self._condition.notify()

    def _receive(self):
        if self.bridge is not None:
            self._receive_usb()
            return
        snapshot_seen = False
        while not self._stop.is_set():
            if self.snapshot is not None:
                snapshot_seen = self._receive_snapshots() or snapshot_seen
            if not snapshot_seen and not self._stop.is_set():
                self._receive_mjpeg()
            self._stop.wait(0.25)

    def _receive_usb(self):
        while not self._stop.is_set():
            started = monotonic()
            interval = self.usb_interval
            try:
                jpeg = self.bridge.read_jpeg()
                if jpeg is not None:
                    frame = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
                    if frame is not None:
                        self._publish(frame)
                elif not self.stale():
                    interval = self.usb_retry_interval
            except (OSError, cv2.error):
                self._stop.wait(0.25)
            # Short sleeps use the high-resolution timer on the desktop.
            sleep(max(0.005, interval - (monotonic() - started)))

    def _receive_snapshots(self):
        seen = False
        try:
            with closing(HTTPConnection(self.snapshot.hostname, self.snapshot.port, timeout=1.1)) as client:
                while not self._stop.is_set():
                    started = monotonic()
                    client.request("GET", self.snapshot.path or "/capture")
                    with client.getresponse() as response:
                        seen = seen or response.status in (200, 500)
                        if response.status != 200 or not response.getheader("Content-Type", "").startswith("image/jpeg"):
                            break
                        jpeg = response.read(512_001)
                    end = jpeg.rfind(b"\xff\xd9")
                    if len(jpeg) <= 512_000 and jpeg.startswith(b"\xff\xd8") and end >= 2:
                        frame = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8, count=end + 2), cv2.IMREAD_COLOR)
                        if frame is not None:
                            self._publish(frame)
                    self._stop.wait(max(0, self.frame_interval - (monotonic() - started)))
        except (OSError, HTTPException, cv2.error):
            pass
        return seen

    def _receive_mjpeg(self):
        options = [
            cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, self.timeout_ms,
            cv2.CAP_PROP_READ_TIMEOUT_MSEC, self.timeout_ms,
        ]
        capture = None
        try:
            capture = cv2.VideoCapture(self.url, cv2.CAP_FFMPEG, options)
            if not capture.isOpened():
                return
            while not self._stop.is_set():
                ok, frame = capture.read()
                if not ok:
                    break
                self._publish(frame)
        except cv2.error:
            pass
        finally:
            if capture is not None:
                capture.release()
