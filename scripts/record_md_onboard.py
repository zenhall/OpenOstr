#!/usr/bin/env python3
"""Record the board's binary telemetry as JSON Lines without sending commands."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from probe_esp32 import REPO_ROOT, open_port

from ostrbot.protocol import BipedPolicyFrame, BipedStateFrame, FrameDecoder, LogFrame


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", required=True, help="ESP32 USB serial device")
    parser.add_argument("--out", type=Path, help="Output JSONL path; defaults to a new file in runs/")
    args = parser.parse_args()
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    path = args.out or REPO_ROOT / "runs" / f"{stamp}-md-onboard.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    decoder = FrameDecoder(max_buffer=32768)
    last_state_print = 0.0
    last_command = None

    with path.open("x", encoding="utf-8") as log, open_port(args.port, 460800) as port:
        port.timeout = 0.1
        print(f"Recording {args.port} → {path} (Ctrl+C to stop)", flush=True)
        try:
            while True:
                data = port.read(min(port.in_waiting or 1, 16384))
                for frame in decoder.feed(data):
                    log.write(json.dumps({"type": type(frame).__name__, **asdict(frame)}) + "\n")
                    if isinstance(frame, LogFrame):
                        print(frame.text, flush=True)
                    elif isinstance(frame, BipedStateFrame):
                        now = time.monotonic()
                        if now - last_state_print >= 1.0:
                            last_state_print = now
                            print(f"{frame.t_us / 1e6:.2f}s {frame.mode.name} {frame.fault.name} "
                                  f"{frame.volt_dv / 10:.1f} V", flush=True)
                    elif isinstance(frame, BipedPolicyFrame):
                        command = tuple(round(value, 3) for value in frame.obs[-3:])
                        if command != last_command:
                            last_command = command
                            print(f"Policy 0x{frame.policy_id:08X} vx/vy/wz {command}", flush=True)
                log.flush()
        except KeyboardInterrupt:
            print(f"\nSaved {path}")


if __name__ == "__main__":
    main()
