#!/usr/bin/env python3
"""Bench probe for the ESP32 link: read state frames and report what came back.

Read-only by default. It opens the port, does the HELLO handshake, listens for
a few seconds and prints the numbers step 4 of docs/04-mac-rl-training-plan.md
asks for: frame rate, sequence gaps, decoder errors, sample ages, mode/fault,
and the PING round-trip. It never sends an action, so the servo cannot move.

    python3 scripts/probe_esp32.py --port /dev/cu.usbserial-2110 --seconds 10

`--try-arm` additionally sends one ARM and reports the answer. With no sensors
attached the firmware must refuse it; that refusal is the thing being tested.
This is the throwaway ancestor of ostrbot/run.py's shadow mode, not the real
control loop: no policy, no timing guarantees.
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import serial  # noqa: E402

from ostrbot.protocol import (  # noqa: E402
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
    StateFlag,
    StateFrame,
    crc16_ccitt,
)


def open_port(port: str, baud: int) -> serial.Serial:
    """Open without holding the board in reset.

    DTR/RTS are wired to EN/BOOT through the auto-reset circuit on these dev
    boards, so they are cleared before and after open; the board still resets
    once when the port opens, which is why the first bytes are ROM bootloader
    noise at another baud rate.
    """
    ser = serial.Serial()
    ser.port = port
    ser.baudrate = baud
    ser.timeout = 0
    ser.dtr = False
    ser.rts = False
    ser.open()
    ser.dtr = False
    ser.rts = False
    return ser


def wait_for_ack(ser, decoder, seq: int, timeout_s: float):
    """Drain until the ACK for `seq` shows up. Returns (ack, elapsed, others)."""
    deadline = time.perf_counter() + timeout_s
    start = time.perf_counter()
    others = []
    while time.perf_counter() < deadline:
        data = ser.read(4096)
        if data:
            for frame in decoder.feed(data):
                if isinstance(frame, AckFrame) and frame.ack_seq == seq:
                    return frame, time.perf_counter() - start, others
                others.append(frame)
        else:
            time.sleep(0.001)
    return None, time.perf_counter() - start, others


def describe_flags(flags: StateFlag) -> str:
    names = [f.name for f in StateFlag if f.value and (flags & f)]
    return "|".join(names) if names else "none"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", required=True)
    parser.add_argument("--baud", type=int, default=921600)
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument("--try-arm", action="store_true")
    parser.add_argument("--check-guards", action="store_true")
    parser.add_argument("--servo-selftest", action="store_true",
                        help="ask the firmware to run its bounded servo move; "
                             "the arm WILL move about 10 degrees, slowly")
    parser.add_argument("--pings", type=int, default=20)
    args = parser.parse_args()

    ser = open_port(args.port, args.baud)
    decoder = FrameDecoder()
    print(f"opened {args.port} at {args.baud} 8N1")

    # The board resets on open; give the bootloader time to hand over.
    time.sleep(0.5)
    ser.reset_input_buffer()
    decoder.reset()

    cmd_seq = 1
    ser.write(CommandFrame(seq=cmd_seq, command=Command.HELLO).encode())
    ack, elapsed, _ = wait_for_ack(ser, decoder, cmd_seq, timeout_s=2.0)
    if ack is None:
        print("no answer to HELLO within 2s")
        print(f"decoder stats: {decoder.stats}")
        return 1
    session = ack.detail
    print(f"HELLO -> {ack.code.name}, session_id={session}, {elapsed * 1e3:.1f}ms")

    # --- PING round-trip -------------------------------------------------
    rtts = []
    for _ in range(args.pings):
        cmd_seq += 1
        ser.write(CommandFrame(seq=cmd_seq, command=Command.PING).encode())
        ack, elapsed, _ = wait_for_ack(ser, decoder, cmd_seq, timeout_s=0.5)
        if ack is not None:
            rtts.append(elapsed * 1e3)
        time.sleep(0.02)
    if rtts:
        rtts.sort()
        p50 = rtts[len(rtts) // 2]
        p95 = rtts[min(len(rtts) - 1, int(len(rtts) * 0.95))]
        print(
            f"PING round-trip over {len(rtts)}/{args.pings}: "
            f"p50 {p50:.2f}ms  p95 {p95:.2f}ms  max {rtts[-1]:.2f}ms"
        )
    else:
        print("no PING answered")

    # --- listen ----------------------------------------------------------
    print(f"listening for {args.seconds:.0f}s ...")
    states: list[StateFrame] = []
    arrival: list[float] = []
    logs: list[LogFrame] = []
    frames_before = decoder.stats.frames
    t_end = time.perf_counter() + args.seconds
    t_start = time.perf_counter()
    while time.perf_counter() < t_end:
        data = ser.read(4096)
        now = time.perf_counter()
        if not data:
            time.sleep(0.0005)
            continue
        for frame in decoder.feed(data):
            if isinstance(frame, StateFrame):
                states.append(frame)
                arrival.append(now)
            elif isinstance(frame, LogFrame):
                logs.append(frame)
    duration = time.perf_counter() - t_start

    if not states:
        print("no state frames received")
        print(f"decoder stats: {decoder.stats}")
        return 1

    # --- report ----------------------------------------------------------
    seqs = [s.seq for s in states]
    expected = seqs[-1] - seqs[0] + 1
    missing = expected - len(seqs)
    print()
    print(f"state frames   : {len(states)} in {duration:.2f}s "
          f"= {len(states) / duration:.1f} Hz")
    print(f"sequence       : {seqs[0]}..{seqs[-1]}, {missing} missing "
          f"({100.0 * missing / expected:.2f}%)")

    # The ESP32's own clock says what the firmware achieved; arrival times
    # include USB buffering and are the looser of the two.
    esp_dt = [
        (b.t_us - a.t_us) / 1000.0 for a, b in zip(states, states[1:]) if b.seq == a.seq + 1
    ]
    if esp_dt:
        esp_dt_sorted = sorted(esp_dt)
        print(
            f"ESP32 period   : mean {statistics.mean(esp_dt):.3f}ms  "
            f"p50 {esp_dt_sorted[len(esp_dt) // 2]:.3f}  "
            f"p99 {esp_dt_sorted[int(len(esp_dt) * 0.99)]:.3f}  "
            f"max {esp_dt_sorted[-1]:.3f}"
        )
    host_dt = [(b - a) * 1000.0 for a, b in zip(arrival, arrival[1:])]
    if host_dt:
        host_sorted = sorted(host_dt)
        print(
            f"host arrival   : p50 {host_sorted[len(host_dt) // 2]:.3f}ms  "
            f"p99 {host_sorted[int(len(host_dt) * 0.99)]:.3f}  max {host_sorted[-1]:.3f}"
        )

    sessions = {s.session_id for s in states}
    modes = Counter(s.mode.name for s in states)
    faults = Counter(s.fault.name for s in states)
    flagsets = Counter(describe_flags(s.flags) for s in states)
    print(f"session_id     : {sorted(sessions)} (expected [{session}])")
    print(f"mode           : {dict(modes)}")
    print(f"fault          : {dict(faults)}")
    print(f"flags          : {dict(flagsets)}")

    theta_ages = sorted(s.theta_age_us for s in states)
    alpha_ages = sorted(s.alpha_age_us for s in states)
    print(
        f"theta age (us) : p50 {theta_ages[len(theta_ages) // 2]}  "
        f"p99 {theta_ages[int(len(theta_ages) * 0.99)]}  max {theta_ages[-1]}"
    )
    print(
        f"alpha age (us) : p50 {alpha_ages[len(alpha_ages) // 2]}  "
        f"p99 {alpha_ages[int(len(alpha_ages) * 0.99)]}  max {alpha_ages[-1]}"
    )
    last = states[-1]
    print(
        f"last sample    : theta {last.theta_cdeg / 100:+.2f}deg  "
        f"alpha {last.alpha_cdeg / 100:+.2f}deg  target {last.target_cdeg / 100:+.2f}deg  "
        f"servo {last.servo_volt_dv / 10:.1f}V {last.servo_temp_c}C"
    )
    st = decoder.stats
    print(
        f"decoder        : frames {st.frames - frames_before}  crc {st.crc_errors}  "
        f"version {st.version_errors}  type {st.type_errors}  "
        f"payload {st.payload_errors}  discarded {st.bytes_discarded}B"
    )
    for log in logs:
        print(f"log            : [{log.level.name}] {log.text}")

    # --- guard checks ----------------------------------------------------
    if args.check_guards:
        print()
        print("guard checks (no motion possible: the board cannot arm without sensors)")

        def latest_state():
            """Block until a fresh state frame arrives; returns it."""
            deadline = time.perf_counter() + 1.0
            while time.perf_counter() < deadline:
                data = ser.read(4096)
                if data:
                    for f in decoder.feed(data):
                        if isinstance(f, StateFrame):
                            return f
                time.sleep(0.001)
            return None

        def send_action(action_seq, ref_seq, target_cdeg=0):
            ser.write(
                ActionFrame(
                    seq=action_seq, ref_state_seq=ref_seq, target_cdeg=target_cdeg
                ).encode()
            )
            ack, _, _ = wait_for_ack(ser, decoder, action_seq, timeout_s=0.5)
            return ack

        results = []
        act_seq = 1000

        st = latest_state()
        if st is not None:
            act_seq += 1
            ack = send_action(act_seq, st.seq)
            results.append(("fresh ref, disarmed", ack, AckCode.REJECTED_NOT_ARMED))

        act_seq += 1
        ack = send_action(act_seq, 0xFFFFFF)
        results.append(("unknown ref", ack, AckCode.REJECTED_UNKNOWN_REF))

        st = latest_state()
        if st is not None:
            time.sleep(0.060)  # let the referenced sample age past the 40ms budget
            act_seq += 1
            ack = send_action(act_seq, st.seq)
            results.append(("ref older than 40ms", ack, AckCode.REJECTED_STALE))

        for label, ack, expected in results:
            got = ack.code.name if ack is not None else "NO ANSWER"
            mark = "ok " if (ack is not None and ack.code == expected) else "BAD"
            print(f"  [{mark}] {label:<22} -> {got} (expected {expected.name})")

        # Corrupted frame followed by a good one: the firmware must resync.
        bad = bytearray(CommandFrame(seq=9001, command=Command.PING).encode())
        bad[8] ^= 0xFF  # break the CRC
        ser.write(bytes(bad))
        cmd_seq += 1
        ser.write(CommandFrame(seq=cmd_seq, command=Command.PING).encode())
        ack, _, _ = wait_for_ack(ser, decoder, cmd_seq, timeout_s=0.5)
        mark = "ok " if ack is not None and ack.code == AckCode.OK else "BAD"
        print(f"  [{mark}] resync after bad CRC  -> "
              f"{ack.code.name if ack else 'NO ANSWER'} (expected OK)")

        # A frame claiming another protocol version must be ignored, not misread.
        other = bytearray(CommandFrame(seq=9002, command=Command.PING).encode())
        other[2] = 99
        crc = crc16_ccitt(bytes(other[2:5 + other[4]]))
        other[5 + other[4]] = crc & 0xFF
        other[6 + other[4]] = crc >> 8
        ser.write(bytes(other))
        stray, _, _ = wait_for_ack(ser, decoder, 9002, timeout_s=0.2)
        cmd_seq += 1
        ser.write(CommandFrame(seq=cmd_seq, command=Command.PING).encode())
        ack, _, _ = wait_for_ack(ser, decoder, cmd_seq, timeout_s=0.5)
        ok = stray is None and ack is not None and ack.code == AckCode.OK
        print(f"  [{'ok ' if ok else 'BAD'}] wrong version ignored  -> "
              f"{'no ack, next PING OK' if ok else 'unexpected answer'}")

    # --- servo bus self-test ---------------------------------------------
    if args.servo_selftest:
        print()
        print("servo self-test: the firmware will move the arm ~10 deg, slowly")
        cmd_seq += 1
        ser.write(CommandFrame(seq=cmd_seq, command=Command.SERVO_SELF_TEST).encode())
        ack, _, _ = wait_for_ack(ser, decoder, cmd_seq, timeout_s=0.5)
        if ack is None:
            print("  no answer; is the firmware new enough to know the command?")
        elif ack.code != AckCode.OK:
            print(f"  refused: {ack.code.name}")
        else:
            deadline = time.perf_counter() + 12.0
            theta_seen: list[float] = []
            torque_cycles = 0
            finished = False
            while time.perf_counter() < deadline and not finished:
                data = ser.read(4096)
                if not data:
                    time.sleep(0.001)
                    continue
                for frame in decoder.feed(data):
                    if isinstance(frame, StateFrame):
                        theta_seen.append(frame.theta_cdeg / 100.0)
                        if frame.flags & StateFlag.TORQUE_ON:
                            torque_cycles += 1
                    elif isinstance(frame, LogFrame):
                        print(f"  [{frame.level.name}] {frame.text}")
                        if frame.text.startswith("selftest:") and "starting" not in frame.text:
                            finished = True
            if theta_seen:
                print(f"  theta swept {min(theta_seen):+.2f} .. {max(theta_seen):+.2f} deg "
                      f"(range {max(theta_seen) - min(theta_seen):.2f})")
                print(f"  torque was on for {torque_cycles} frames "
                      f"({torque_cycles / 100.0:.1f}s)")
            if not finished:
                print("  did not see a result line within 12s")

    # --- optional ARM ----------------------------------------------------
    if args.try_arm:
        cmd_seq += 1
        ser.write(CommandFrame(seq=cmd_seq, command=Command.ARM).encode())
        ack, elapsed, _ = wait_for_ack(ser, decoder, cmd_seq, timeout_s=0.5)
        if ack is None:
            print("ARM: no answer")
        else:
            verdict = "refused (correct with no sensors)" if ack.code != AckCode.OK else "ACCEPTED"
            print(f"ARM            : {ack.code.name} - {verdict}")

    # Leave the board disarmed no matter how the probe exits.
    cmd_seq += 1
    ser.write(CommandFrame(seq=cmd_seq, command=Command.DISARM).encode())
    time.sleep(0.05)
    ser.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
