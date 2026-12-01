"""Receive Piper H feedback through SocketCAN. No SDK or transmit path is opened."""
from dataclasses import dataclass
import math
from pathlib import Path
import socket
import struct
import threading
import time


SERIAL = "004F00374548570120353731"
CAN_IDS = (0x2A5, 0x2A6, 0x2A7, 0x2A8)
FRAME = struct.Struct("=IB3x8s")
SO_TIMESTAMPNS = 35  # Linux aarch64 timeval ABI
SO_RXQ_OVFL = 40


def identify_interface(serial):
    candidates = []
    for net in Path("/sys/class/net").iterdir():
        try:
            if (net / "type").read_text().strip() != "280":  # ARPHRD_CAN
                continue
            usb = (net / "device").resolve().parent
            if (usb / "serial").read_text().strip() == serial:
                if (usb / "idVendor").read_text().strip() == "1d50" and (usb / "idProduct").read_text().strip() == "606f":
                    candidates.append(net)
        except FileNotFoundError:
            continue
    if len(candidates) != 1:
        raise RuntimeError(f"Expected one Piper USB-CAN with serial {serial}, found {candidates}")
    net = candidates[0]
    if not int((net / "flags").read_text(), 16) & 1:
        raise RuntimeError(f"{net.name} is down")
    return net.name


@dataclass(frozen=True)
class Feedback:
    joints_rad: tuple
    width_m: float
    joint_velocity_rad_s: tuple
    width_velocity_m_s: float
    joint_time_ns: int
    width_time_ns: int
    rx_overflow: int

    @property
    def age_ms(self):
        return (time.monotonic_ns() - min(self.joint_time_ns, self.width_time_ns)) / 1e6


class PassiveFeedback:
    """Return the latest complete joint group and width with backward differences.

    Each channel needs two independent messages. Startup, identity mismatch and
    stale feedback fail closed. Calling sample() never waits for another frame.
    """
    def __init__(self, serial=SERIAL, max_age_ms=40):
        if not 0 < max_age_ms <= 200:
            raise ValueError("max_age_ms must lie in (0, 200]")
        self.interface = identify_interface(serial)
        self.max_age_ms = max_age_ms
        self._cv = threading.Condition()
        self._stop = threading.Event()
        self._socket = None
        self._error = None
        self._joint = self._width = None
        self._overflow = 0
        self.group_count = self.width_count = self.rejected_groups = 0

    def __enter__(self):
        sock = socket.socket(socket.PF_CAN, socket.SOCK_RAW, socket.CAN_RAW)
        self._socket = sock
        try:
            filters = b"".join(struct.pack("=II", i, 0xC00007FF) for i in CAN_IDS)
            sock.setsockopt(socket.SOL_CAN_RAW, socket.CAN_RAW_FILTER, filters)
            sock.setsockopt(socket.SOL_SOCKET, SO_TIMESTAMPNS, 1)
            sock.setsockopt(socket.SOL_SOCKET, SO_RXQ_OVFL, 1)
            sock.settimeout(.05)
            sock.bind((self.interface,))
            self._worker = threading.Thread(target=self._receive, name="piper-rx", daemon=True)
            self._worker.start()
            with self._cv:
                self._cv.wait_for(lambda: self._ready() or self._error is not None, timeout=2.)
            self.sample()
            return self
        except BaseException:
            self.close()
            raise

    def _ready(self):
        return self._joint is not None and self._width is not None and self._joint[2] is not None and self._width[2] is not None

    def _receive(self):
        parts = []
        try:
            while not self._stop.is_set():
                try:
                    raw, ancillary, flags, _ = self._socket.recvmsg(FRAME.size, 128)
                except socket.timeout:
                    continue
                if flags & (socket.MSG_TRUNC | socket.MSG_CTRUNC) or len(raw) != FRAME.size:
                    raise RuntimeError("Truncated CAN receive record")
                now_real = time.time_ns()
                now_mono = time.monotonic_ns()
                kernel = None
                for level, kind, data in ancillary:
                    if level != socket.SOL_SOCKET:
                        continue
                    if kind == SO_TIMESTAMPNS:
                        sec, ns = struct.unpack("@ll", data)
                        kernel = sec * 1_000_000_000 + ns
                    elif kind == SO_RXQ_OVFL:
                        self._overflow = struct.unpack("=I", data)[0]
                if kernel is None:
                    raise RuntimeError("Missing kernel timestamp")
                age = now_real - kernel
                if age < 0 or age > self.max_age_ms * 1e6:
                    parts.clear()
                    continue
                stamp = now_mono - age
                can_id, dlc, payload = FRAME.unpack(raw)
                if dlc != 8:
                    parts.clear()
                    continue
                if can_id == 0x2A8:
                    self._update(False, stamp, (struct.unpack(">i", payload[:4])[0] * 1e-6,))
                    continue
                if can_id == 0x2A5:
                    if parts:
                        self.rejected_groups += 1
                    parts = [(stamp, payload)]
                    continue
                if not parts or can_id != 0x2A5 + len(parts):
                    self.rejected_groups += 1
                    parts.clear()
                    continue
                parts.append((stamp, payload))
                if len(parts) == 3:
                    if 0 <= stamp - parts[0][0] <= 5_000_000:
                        values = struct.unpack(">6i", b"".join(p for _, p in parts))
                        self._update(True, parts[0][0], tuple(math.radians(v * .001) for v in values))
                    else:
                        self.rejected_groups += 1
                    parts.clear()
        except Exception as exc:
            with self._cv:
                self._error = exc
                self._cv.notify_all()

    def _update(self, joint, stamp, values):
        with self._cv:
            previous = self._joint if joint else self._width
            velocity = None
            if previous is not None:
                dt = (stamp - previous[0]) * 1e-9
                if 0 < dt <= self.max_age_ms * .001:
                    velocity = tuple((a - b) / dt for a, b in zip(values, previous[1]))
            observation = stamp, values, velocity
            if joint:
                self._joint = observation
                self.group_count += 1
            else:
                self._width = observation
                self.width_count += 1
            self._cv.notify_all()

    def sample(self):
        with self._cv:
            if self._error is not None:
                raise RuntimeError("CAN feedback reader failed") from self._error
            if self._stop.is_set() or not self._ready():
                raise RuntimeError("Fresh complete Piper joint and width feedback required")
            jt, q, v = self._joint
            wt, w, dw = self._width
            result = Feedback(q, w[0], v, dw[0], jt, wt, self._overflow)
        age = result.age_ms
        if not 0 <= age <= self.max_age_ms:
            raise RuntimeError(f"Piper feedback age {age:.3f} ms")
        return result

    def close(self):
        self._stop.set()
        if hasattr(self, "_worker"):
            self._worker.join()
        if self._socket is not None:
            self._socket.close()

    def __exit__(self, *_):
        self.close()
