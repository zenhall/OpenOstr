"""Blocking USB link to the ESP32: handshake, newest-state gate, actions.

The framing lives in ostrbot/protocol.py and the protection logic lives on the
ESP32 (firmware/src/safety.cpp); this is only the host end of the wire, the
part scripts/probe_esp32.py grew organically and both the calibration and the
swing-up loop now need identically.

Deliberately blocking and single-threaded. At 100 Hz in, 50 Hz out, a plain
read/decode/act loop keeps the host's own scheduling out of the measurements;
anything fancier would have to be justified against the 10 ms budget.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional

import serial

from ostrbot.protocol import (
    AckCode,
    AckFrame,
    ActionFrame,
    Command,
    CommandFrame,
    Fault,
    FrameDecoder,
    LogFrame,
    Mode,
    MsgType,
    StateFrame,
    StateGate,
)

DEFAULT_BAUD = 460800  # firmware/src/board_config.h kUsbBaud


class LinkError(RuntimeError):
    pass


@dataclass
class LinkStats:
    states: int = 0
    actions_sent: int = 0
    actions_rejected: int = 0
    rejects: dict = field(default_factory=dict)
    logs: list = field(default_factory=list)


class EspLink:
    def __init__(self, port: str, baud: int = DEFAULT_BAUD, max_age_us: int | None = None):
        # DTR/RTS drive EN/BOOT through the auto-reset circuit on these dev
        # boards, so they are cleared around open(); the board still resets once
        # when the port opens, which is why the caller must wait before the
        # handshake (see connect()).
        ser = serial.Serial()
        ser.port = port
        ser.baudrate = baud
        ser.timeout = 0
        ser.dtr = False
        ser.rts = False
        ser.open()
        ser.dtr = False
        ser.rts = False
        self.ser = ser
        self.decoder = FrameDecoder()
        self.gate = StateGate(max_age_us=max_age_us)
        self.stats = LinkStats()
        self._cmd_seq = 0
        self._action_seq = 0
        self.last_state: Optional[StateFrame] = None
        self.session_id: Optional[int] = None

    # -- lifecycle --------------------------------------------------------

    def connect(self, settle_s: float = 0.5) -> int:
        time.sleep(settle_s)
        self.ser.reset_input_buffer()
        self.decoder.reset()
        ack = self.command(Command.HELLO)
        if ack is None or ack.code != AckCode.OK:
            raise LinkError(f"HELLO failed: {ack}")
        self.session_id = ack.detail
        self.gate.bind(ack.detail)
        return ack.detail

    def close(self) -> None:
        try:
            self.ser.close()
        except Exception:
            pass

    def __enter__(self) -> "EspLink":
        return self

    def __exit__(self, *exc) -> None:
        # Never leave the bench armed because a script raised.
        try:
            self.command(Command.DISARM, timeout_s=0.3)
        except Exception:
            pass
        self.close()

    # -- commands ---------------------------------------------------------

    def command(self, command: Command, arg: int = 0, timeout_s: float = 2.0):
        self._cmd_seq += 1
        seq = self._cmd_seq
        self.ser.write(CommandFrame(seq=seq, command=command, arg=arg).encode())
        deadline = time.perf_counter() + timeout_s
        while time.perf_counter() < deadline:
            for frame in self.poll():
                if isinstance(frame, AckFrame) and frame.ack_seq == seq:
                    return frame
            time.sleep(0.001)
        return None

    def arm(self) -> AckFrame:
        ack = self.command(Command.ARM)
        if ack is None:
            raise LinkError("ARM was not answered")
        if ack.code != AckCode.OK:
            state = self.last_state
            detail = "" if state is None else (
                f" (mode {state.mode.name}, fault {state.fault.name}, "
                f"flags {state.flags!r}, theta {state.theta_cdeg / 100:.1f}deg)"
            )
            raise LinkError(f"ARM refused: {ack.code.name}{detail}")
        return ack

    def disarm(self) -> None:
        self.command(Command.DISARM, timeout_s=0.5)

    # -- streaming --------------------------------------------------------

    def poll(self) -> list:
        """Read whatever is buffered and decode it. Updates `last_state`."""
        data = self.ser.read(4096)
        if not data:
            return []
        frames = self.decoder.feed(data)
        for frame in frames:
            if isinstance(frame, StateFrame):
                self.stats.states += 1
                if self.gate.accept(frame):
                    self.last_state = frame
            elif isinstance(frame, LogFrame):
                self.stats.logs.append(frame)
        return frames

    def wait_for_state(self, timeout_s: float = 2.0, require_valid: bool = True):
        """Block until a state frame the gate accepts arrives.

        The gate already drops frames whose sensors are invalid, so
        `require_valid=False` reaches past it to report *why* nothing is
        arriving - which during bring-up is the whole question.
        """
        deadline = time.perf_counter() + timeout_s
        newest_raw = None
        while time.perf_counter() < deadline:
            before = self.last_state
            for frame in self.poll():
                if isinstance(frame, StateFrame):
                    newest_raw = frame
            if self.last_state is not None and self.last_state is not before:
                return self.last_state
            time.sleep(0.001)
        if not require_valid and newest_raw is not None:
            return newest_raw
        return None

    def send_action(self, target_rad: float) -> None:
        """Send one target, referencing the newest accepted state frame."""
        state = self.last_state
        if state is None:
            raise LinkError("no state frame to reference yet")
        self._action_seq += 1
        frame = ActionFrame.from_target_rad(
            seq=self._action_seq, ref_state_seq=state.seq, target_rad=target_rad
        )
        self.ser.write(frame.encode())
        self.stats.actions_sent += 1

    def note_rejection(self, ack: AckFrame) -> None:
        self.stats.actions_rejected += 1
        name = ack.code.name
        self.stats.rejects[name] = self.stats.rejects.get(name, 0) + 1

    # -- helpers ----------------------------------------------------------

    def drain_logs(self) -> list[str]:
        out = [f"[{f.level.name}] {f.text}" for f in self.stats.logs]
        self.stats.logs.clear()
        return out

    @property
    def faulted(self) -> bool:
        return self.last_state is not None and self.last_state.mode == Mode.FAULT

    @property
    def fault(self) -> Fault:
        return Fault.NONE if self.last_state is None else self.last_state.fault


__all__ = [
    "AckCode",
    "AckFrame",
    "Command",
    "DEFAULT_BAUD",
    "EspLink",
    "Fault",
    "LinkError",
    "Mode",
    "MsgType",
    "StateFrame",
]
