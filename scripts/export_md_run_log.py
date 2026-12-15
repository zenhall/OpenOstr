#!/usr/bin/env python3
"""Download the latest saved ESP32 run over USB (READ_RUN_LOG) as JSONL without taking over control.

Over WiFi: scripts/ostrbot_wifi.py logs get (every stored run, not just the newest). Reading flash directly:
scripts/read_md_flash_log.py. The newest run counts as downloaded on the board afterwards.
"""

from __future__ import annotations

import argparse
import json
import secrets
import struct
import time
import zlib
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from probe_esp32 import REPO_ROOT, open_port

from ostrbot.protocol import AckCode, AckFrame, Command, CommandFrame, FrameDecoder, MsgType


class TransferError(ValueError):
    """The board's reply was truncated or corrupted in transit."""


def download(port) -> tuple[bytes, bool]:
    seq = secrets.randbits(32)
    port.reset_input_buffer()
    port.write(CommandFrame(seq, Command.READ_RUN_LOG).encode())
    decoder = FrameDecoder()
    deadline = time.monotonic() + 4.0
    while time.monotonic() < deadline:
        for frame in decoder.feed(port.read(1)):
            if not isinstance(frame, AckFrame) or frame.ack_seq != seq or frame.ref_type != MsgType.COMMAND:
                continue
            if frame.code != AckCode.OK:
                raise ValueError(f"ESP32: {frame.code.name}. Wait until disarmed and 'run log saved'.")
            port.timeout = 2.0
            header = port.read(12)
            if len(header) != 12:
                raise TransferError("Incomplete log header")
            length, crc, flags = struct.unpack("<III", header)
            if not 0 < length <= 255 * 4096:   # firmware/src/md_run_log.h kCapacity
                raise TransferError(f"Invalid log length: {length}")
            port.timeout = 45.0
            data = port.read(length)
            if len(data) != length or zlib.crc32(data) != crc:
                raise TransferError("Incomplete log or CRC mismatch")
            return data, bool(flags & 1)
    raise TransferError("No reply to READ_RUN_LOG. Check the USB port and onboard firmware.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", default="/dev/cu.usbserial-2110")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    path = args.out or REPO_ROOT / "runs" / f"{stamp}-md-offline.jsonl"
    if path.exists():
        parser.error(f"Output already exists: {path}")
    try:
        with open_port(args.port, 460800) as port:
            # Opening some USB-UART bridges resets the ESP32. Wait for startup.
            time.sleep(1.0)
            for attempt in range(3):
                port.timeout = 0.05
                try:
                    data, truncated = download(port)
                    break
                except TransferError as exc:
                    if attempt == 2:
                        raise
                    print(f"{exc}. Retrying download…", flush=True)
        decoder = FrameDecoder(max_buffer=len(data))
        frames = decoder.feed(data)
        if (not frames or decoder.stats.errors or decoder.stats.bytes_discarded or
                sum(len(frame.encode()) for frame in frames) != len(data)):
            raise ValueError("Saved log contains invalid telemetry frames")
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as log:
            for frame in frames:
                log.write(json.dumps({"type": type(frame).__name__, **asdict(frame)}) + "\n")
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Export failed: {exc}\n")
    print(f"Saved {len(frames)} frames to {path}" + (" (capture buffer filled)" if truncated else ""))


if __name__ == "__main__":
    main()
