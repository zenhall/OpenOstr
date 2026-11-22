"""Host end of the biped firmware's USB link (firmware/biped/main.cpp).

EspLink (ostrbot/link.py) with the biped's frames: BIPED_STATE and
BIPED_SERVO_GAINS in, BIPED_ACTION, BIPED_LIMITS and BIPED_GAINS out. The
handshake, commands, ACK matching and LOG collection are EspLink's own. `port` may also be any object with pyserial's read/write
interface, which is how scripts/run_biped.py --sim puts the simulated robot of
ostrbot/sim_esp.py on the other end.
"""

from __future__ import annotations

import time
from typing import Optional

from ostrbot.link import EspLink, LinkError, LinkStats
from ostrbot.protocol import (
    AckCode,
    AckFrame,
    BipedActionFrame,
    BipedGainsFrame,
    BipedLimitsFrame,
    BipedServoGainsFrame,
    BipedServoVelFrame,
    BipedStateFrame,
    Command,
    FrameDecoder,
    MsgType,
    StateGate,
)


class BipedLink(EspLink):
    def __init__(self, port, baud: int = 460800):
        if isinstance(port, str):
            super().__init__(port, baud)
        else:
            # A ready port object (the simulated robot): skip pyserial's open.
            self.ser = port
            self.decoder = FrameDecoder()
            self.gate = StateGate()
            self.stats = LinkStats()
            self._cmd_seq = 0
            self._action_seq = 0
            self.last_state = None
            self.session_id = None
        self.last_biped: Optional[BipedStateFrame] = None
        self.dropped_session = 0
        self._limits_seq = 0
        self._gains_seq = 0
        # slot -> the newest BIPED_SERVO_GAINS (READ_GAINS, or ARM's read-back)
        self.servo_gains: dict[int, BipedServoGainsFrame] = {}
        self.last_servo_vel: Optional[BipedServoVelFrame] = None   # biped_md firmware only

    def connect(self, settle_s: float = 0.5) -> int:
        self.last_biped = None
        return super().connect(settle_s)

    def poll(self) -> list:
        """Read *everything* buffered, so `last_biped` is the newest frame there is.

        The ESP32 streams 50 frames/s whether or not anyone reads them. After the
        host has been away -- an input() prompt, a slow step -- the OS buffer holds
        seconds of old frames, and reading 4 kB at a time handed them out one
        chunk at a time as if they were current: the IMU calibration's second
        pose was sampled from the backlog recorded while the robot was being
        tilted, and failed as "shaking" by 20 deg.
        """
        frames = []
        while True:
            chunk = super().poll()
            if not chunk:
                break
            frames.extend(chunk)
        for frame in frames:
            if isinstance(frame, BipedServoGainsFrame):
                self.servo_gains[frame.slot] = frame
            if isinstance(frame, BipedServoVelFrame):
                self.last_servo_vel = frame
            if not isinstance(frame, BipedStateFrame):
                continue
            self.stats.states += 1
            if self.session_id is not None and frame.session_id != self.session_id:
                self.dropped_session += 1
                continue
            if self.last_biped is not None and frame.seq <= self.last_biped.seq:
                continue
            self.last_biped = frame
        return frames

    def flush(self) -> None:
        """Drop everything buffered; the next frame read is a fresh one."""
        self.poll()
        self.ser.reset_input_buffer()
        self.decoder.reset()

    def wait_for_biped(self, timeout_s: float = 2.0) -> Optional[BipedStateFrame]:
        """Block until a newer biped state frame arrives."""
        before = self.last_biped
        deadline = time.perf_counter() + timeout_s
        while time.perf_counter() < deadline:
            self.poll()
            if self.last_biped is not None and self.last_biped is not before:
                return self.last_biped
            time.sleep(0.0005)
        return None

    def hint(self) -> str:
        """Why no biped state frame decodes, when the decoder can tell."""
        if self.decoder.stats.payload_errors:
            return ("：收到了长度不对的帧，固件和电脑程序不是同一版"
                    "（2026-11 双足帧从 10 个关节改成了 15 个槽位，11-03 状态帧又加了时序字段），"
                    "重新烧录固件")
        return ""

    def send_limits(self, lo, hi, rate_counts_s: int, tilt_limit_deg: float,
                    drive_mask: int, hold_mask: int = 0, hold_rate_counts_s: int = 0,
                    timeout_s: float = 1.0) -> AckFrame:
        """Per-slot count limits and roles (protocol.BipedLimitsFrame): drive_mask slots
        follow the targets within lo..hi, hold_mask slots are held at lo == hi."""
        self._limits_seq += 1
        frame = BipedLimitsFrame(
            seq=self._limits_seq, lo=tuple(int(v) for v in lo), hi=tuple(int(v) for v in hi),
            rate_counts_s=int(rate_counts_s), tilt_limit_cdeg=int(round(tilt_limit_deg * 100)),
            drive_mask=int(drive_mask), hold_mask=int(hold_mask),
            hold_rate_counts_s=int(hold_rate_counts_s),
        )
        self.ser.write(frame.encode())
        deadline = time.perf_counter() + timeout_s
        while time.perf_counter() < deadline:
            for f in self.poll():
                if isinstance(f, AckFrame) and f.ref_type == MsgType.BIPED_LIMITS and \
                        f.ack_seq == frame.seq:
                    if f.code != AckCode.OK:
                        raise LinkError(f"limits refused: {f.code.name}")
                    return f
            time.sleep(0.001)
        raise LinkError("limits not acknowledged (is the biped firmware flashed?)")

    def send_gains(self, gains: BipedGainsFrame, timeout_s: float = 1.0) -> AckFrame:
        """The gains the next ARM sets (protocol.BipedGainsFrame; its seq is replaced)."""
        self._gains_seq += 1
        frame = BipedGainsFrame(self._gains_seq, gains.p, gains.i, gains.d, gains.deadband,
                                gains.acc, gains.dec)
        self.ser.write(frame.encode())
        deadline = time.perf_counter() + timeout_s
        while time.perf_counter() < deadline:
            for f in self.poll():
                if isinstance(f, AckFrame) and f.ref_type == MsgType.BIPED_GAINS and \
                        f.ack_seq == frame.seq:
                    if f.code != AckCode.OK:
                        raise LinkError(f"gains refused: {f.code.name}")
                    return f
            time.sleep(0.001)
        raise LinkError("gains not acknowledged (firmware from before 2026-11-03? reflash it)")

    def read_gains(self, timeout_s: float = 2.0) -> dict[int, BipedServoGainsFrame]:
        """Every servo's gains as it has them now, by slot; nothing is written."""
        self.servo_gains = {}
        ack = self.command(Command.READ_GAINS, timeout_s=timeout_s)
        if ack is None:
            raise LinkError("READ_GAINS was not answered")
        if ack.code != AckCode.OK:
            raise LinkError(f"READ_GAINS refused: {ack.code.name}")
        return dict(self.servo_gains)

    def send_targets(self, counts) -> int:
        """Returns the action's seq."""
        state = self.last_biped
        if state is None:
            raise LinkError("no biped state frame to reference yet")
        self._action_seq += 1
        frame = BipedActionFrame(seq=self._action_seq, ref_state_seq=state.seq,
                                 target=tuple(int(c) for c in counts))
        self.ser.write(frame.encode())
        self.stats.actions_sent += 1
        return frame.seq

    def arm(self) -> AckFrame:
        """ARM; `servo_gains` then holds what it set on each servo, read back."""
        self.servo_gains = {}
        ack = self.command(Command.ARM)
        if ack is None:
            raise LinkError("ARM was not answered")
        if ack.code != AckCode.OK:
            s = self.last_biped
            detail = "" if s is None else (
                f" (mode {s.mode.name}, fault {s.fault.name}, flags {s.flags!r}, "
                f"slots read {s.pos_valid:015b})")
            raise LinkError(f"ARM refused: {ack.code.name}{detail}")
        return ack
