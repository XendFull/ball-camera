from threading import Lock
from time import monotonic

import serial
from serial.tools import list_ports


BAUD = 921600
ROLE = b"BALL_CAMERA_BRIDGE_V1"
USB_VENDORS = {0x303A, 0x2886, 0x1A86, 0x10C4, 0x0403}


class UsbBridge:
    """Share one controller COM port between video and the camera mount."""

    def __init__(self, port):
        self.port = port
        self.lock = Lock()

    def read_jpeg(self):
        with self.lock:
            self.port.reset_input_buffer()
            self.port.write(b"J\n")
            header = self.port.read(8)
            if len(header) != 8 or header[:4] != b"BCJ1":
                return None
            size = int.from_bytes(header[4:], "little")
            if not 4 <= size <= 65_536:
                return None
            frame = self.port.read(size)
            return frame if len(frame) == size else None

    def send_offset(self, next_offset):
        with self.lock:
            offsets = next_offset()
            if offsets is None:
                return None
            pan, tilt = offsets
            self.port.reset_input_buffer()
            self.port.write(f"S{pan},{tilt}\n".encode("ascii"))
            return offsets, self.port.readline().strip() == b"OK"

    def close(self):
        self.port.close()


def open_usb_bridge(port_name=None):
    possible = [port_name] if port_name else [
        item.device for item in list_ports.comports() if item.vid in USB_VENDORS
    ]
    for name in possible:
        port = None
        try:
            port = serial.Serial(name, BAUD, timeout=1.0, write_timeout=0.35)
            port.reset_input_buffer()
            for _ in range(3):
                port.write(b"?\n")
                deadline = monotonic() + 1.0
                while monotonic() < deadline:
                    reply = port.readline()
                    if not reply:
                        break
                    if reply.strip() == ROLE:
                        return UsbBridge(port)
        except OSError:
            pass
        if port is not None:
            port.close()
    raise ValueError("Ball Camera USB bridge not found. Upload the controller sketch, close Serial Monitor, "
                     "and connect its USB data cable. Use --port COM5 to select the board manually.")
