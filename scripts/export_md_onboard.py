#!/usr/bin/env python3
"""把 md 策略（policy_<迭代>.npz）导出成板上推理用的头文件（env biped_onboard，docs/results/2026-11-12-onboard-policy.md）。

    python scripts/export_md_onboard.py --policy runs/md_v14/md_v14_x1/policy_3600.npz
    pio run -d firmware -e biped_onboard            # 编译（烧录前先问用户）

写 firmware/onboard/md_policy_weights.h（不进 git）和同名 .json（来源、policy id、量化误差）。观测归一化折进第一层；
第 0/2/3 层 fp16，第 1 层 int8 每行一个 scale、用 GPTQ 取整（ostrbot/md_onboard.py）。GPTQ 的校准观测取自 run_md.py 的
实机日志（--logs，按文件一半校准一半检验），再加同样多的随机观测。最后报告板上网络和 float 策略的关节目标误差（度）：
留出的实机日志和随机观测各一组。

板子靠 policy id（npz 文件 sha256 的前 4 字节）核对编译进固件的标定和 BIPED_POLICY_SETUP 请求。
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from ostrbot.md_onboard import log_observations, quant_report, quantize, write_header  # noqa: E402
from ostrbot.md_policy import MdPolicy  # noqa: E402

OUT = REPO_ROOT / "firmware" / "onboard" / "md_policy_weights.h"
LOGS = str(REPO_ROOT / "runs" / "biped_real" / "*-md.csv")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", required=True)
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--logs", default=LOGS, help="run_md.py 的实机日志（glob），GPTQ 校准 + 检验；没有就只用随机观测")
    ap.add_argument("--max-logs", type=int, default=40, help="最多用最新的这么多个日志")
    ap.add_argument("--no-gptq", action="store_true", help="第 1 层直接四舍五入（对比用）")
    args = ap.parse_args()

    policy = MdPolicy(Path(args.policy))
    files = sorted(glob.glob(args.logs))[-args.max_logs:] if args.logs else []
    obs = [log_observations(Path(f), policy.meta) for f in files]
    calib = [o for o in obs[0::2] if len(o)]
    held = [o for o in obs[1::2] if len(o)]
    calib = np.vstack(calib) if calib else np.zeros((0, 42))
    held = np.vstack(held) if held else np.zeros((0, 42))
    if not files:
        print(f"!! 没找到实机日志 {args.logs}：GPTQ 只用随机观测校准（误差会大一些），用 --logs 指过去")
    print(f"实机观测：校准 {len(calib)}，检验 {len(held)}（{len(files)} 个日志）")

    net = quantize(Path(args.policy), calib, gptq=not args.no_gptq)
    rng = np.random.default_rng(123)
    rand = policy.mean + policy.std * rng.standard_normal((3000, 42))
    report = quant_report(net, policy, {"robot_logs_heldout": held, "random": rand, "robot_logs_calib": calib})
    write_header(net, Path(args.out), report)
    print(f"policy id 0x{net.policy_id:08X}，权重 {net.nbytes / 1024:.0f} KB → {args.out}")
    for name, r in report.items():
        print(f"  {name:20s} n={r['n']:5d}  最大 {r['max_deg']:.3f}°  p99 {r['p99_deg']:.3f}°  rms {r['rms_deg']:.4f}°")
    print(json.dumps({"servo": policy.meta.get("servo")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
