#!/usr/bin/env python3
"""台架测量（固件 env biped_onboard，舵机不上电或机器人悬空、未上力矩）：WiFi 对 50 Hz 控制环和舵机总线的影响，
以及 WiFi 下载的记录和 esptool 直接读 flash 的同一条记录是否逐字节相同。docs/results/2026-11-30-wifi-firmware.md §6。

    .venv/bin/python scripts/wifi_bench.py jitter [--seconds 60]     # 三段：WiFi 空闲 / 不停下载记录 / 10 Hz 遥测
    .venv/bin/python scripts/wifi_bench.py compare --port /dev/cu.usbserial-XXXX [--seq N]

jitter：每段先清零板上统计（/stats_reset），结束时读 /status 的 timing（采样到采样的周期：最小/最大/均值/标准差、
超过 21/25/40 ms 的次数、一次扫描最长、loop 两次之间最长）和总线计数（读不到/重试也失败/写失败/报警）。
"WiFi 空闲"段只在开始和结束各发一个请求。舵机不上电时每个读都超时，总线计数没有意义，周期也被超时撑长：
要量总线，舵机要上电（悬空）。结果写 runs/<now>-wifi-bench.json。

compare：WiFi 下载第 N 条（默认最新），再用 esptool 读整个 mdlog 分区，两份记录逐字节比较（esptool 会让板子复位，
记录在 flash 里不受影响）。
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from ostrbot import md_runlog  # noqa: E402
from ostrbot.robot_wifi import Robot, RobotError  # noqa: E402


def phase(rb: Robot, name: str, seconds: float, load) -> dict:
    rb.stats_reset()
    stop = threading.Event()
    count = {"n": 0, "bytes": 0, "errors": 0}

    def worker():
        while not stop.is_set():
            try:
                count["bytes"] += load()
                count["n"] += 1
            except (OSError, RobotError):
                count["errors"] += 1
                time.sleep(0.2)

    th = None
    if load is not None:
        th = threading.Thread(target=worker, daemon=True)
        th.start()
    time.sleep(seconds)
    stop.set()
    if th is not None:
        th.join(timeout=30)
    st = rb.status()
    t, sv = st["timing"], st["servos"]
    row = {"phase": name, "seconds": seconds, "requests": count["n"], "bytes": count["bytes"],
           "request_errors": count["errors"], **{k: t[k] for k in t}, **{f"bus_{k}": sv[k] for k in
           ("read_missed", "read_lost", "write_failures", "alarms")}, "torque_on": st["safety"]["torque_on"]}
    print(f"{name:10s} {t['cycles']:5d} cycles  period {t['mean_us'] / 1000:.3f} ± {t['std_us'] / 1000:.3f} ms  "
          f"min {t['min_us'] / 1000:.2f} max {t['max_us'] / 1000:.2f}  >21ms {t['over_21ms']} >25ms {t['over_25ms']} "
          f">40ms {t['over_40ms']}  sweep max {t['sweep_max_us']} us  gap max {t['loop_gap_max_us']} us | bus missed "
          f"{sv['read_missed']} lost {sv['read_lost']} wfail {sv['write_failures']} | {count['n']} requests "
          f"{count['bytes'] / 1024:.0f} KB")
    return row


def cmd_jitter(rb: Robot, a) -> int:
    st = rb.status()
    if st["safety"]["torque_on"]:
        print("torque is on: disarm first (this bench test runs disarmed)")
        return 1
    print("build", st["build"], "| net", st["net"])
    runs = rb.logs()
    seq = runs[0]["seq"] if runs else None
    rows = [phase(rb, "idle", a.seconds, None)]
    if seq is not None:
        def download():
            data, _, _ = rb.log_data(seq)
            return len(data)
        rows.append(phase(rb, "download", a.seconds, download))
    else:
        print("no run stored: download phase skipped (press BOOT once with the robot not upright: an aborted start "
              "is recorded)")

    def telemetry():
        time.sleep(0.1)
        rb.status()
        return 0
    rows.append(phase(rb, "telemetry", a.seconds, telemetry))
    out = REPO_ROOT / "runs" / f"{time.strftime('%Y%m%d-%H%M%S')}-wifi-bench.json"
    out.write_text(json.dumps({"build": st["build"], "net": st["net"], "rows": rows}, indent=1))
    print("->", out.relative_to(REPO_ROOT))
    return 0


def cmd_compare(rb: Robot, a) -> int:
    runs = rb.logs()
    if not runs:
        print("no runs on the board")
        return 1
    seq = a.seq if a.seq is not None else runs[0]["seq"]
    wifi, crc, _ = rb.log_data(seq)
    print(f"WiFi: run #{seq} {len(wifi)} B, CRC {crc:08x} ok")
    from read_md_flash_log import read_flash  # noqa: E402
    raw = REPO_ROOT / "runs" / f"{time.strftime('%Y%m%d-%H%M%S')}-mdlog-compare.bin"
    image = read_flash(a.port, md_runlog.PARTITION_OFFSET, md_runlog.PARTITION_SIZE, raw)
    recs = [r for r in md_runlog.parse_partition(image) if r["seq"] == seq and not r.get("legacy")]
    if not recs:
        print(f"esptool: run #{seq} not found in the partition read")
        return 1
    same = recs[0]["data"] == wifi
    print(f"esptool: run #{seq} {recs[0]['length']} B -> {'IDENTICAL' if same else 'DIFFERENT'} to the WiFi download")
    return 0 if same else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host")
    sub = ap.add_subparsers(dest="cmd", required=True)
    j = sub.add_parser("jitter")
    j.add_argument("--seconds", type=float, default=60.0)
    c = sub.add_parser("compare")
    c.add_argument("--port", required=True)
    c.add_argument("--seq", type=int)
    a = ap.parse_args()
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    rb = Robot(host=a.host)
    return cmd_jitter(rb, a) if a.cmd == "jitter" else cmd_compare(rb, a)


if __name__ == "__main__":
    raise SystemExit(main())
