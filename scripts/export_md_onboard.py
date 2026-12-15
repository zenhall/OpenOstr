#!/usr/bin/env python3
"""把 md 策略（policy_<迭代>.npz）导出成板上推理用的头文件（env biped_onboard，docs/results/2026-11-12-onboard-policy.md）。

    python scripts/export_md_onboard.py --policy runs/md_v14/md_v14_x1/policy_3600.npz
    pio run -d firmware -e biped_onboard            # 编译（烧录前先问用户）

写 firmware/onboard/md_policy_weights.h（不进 git）和同名 .json（来源、policy id、量化误差）。观测归一化折进第一层；
第 0/2/3 层 fp16，第 1 层 int8 每行一个 scale、用 GPTQ 取整（ostrbot/md_onboard.py）。GPTQ 的校准观测取自 run_md.py 的
实机日志（--logs，按文件一半校准一半检验），再加同样多的随机观测。最后报告板上网络和 float 策略的关节目标误差（度）：
留出的实机日志和随机观测各一组。

板子靠 policy id（npz 文件 sha256 的前 4 字节）核对编译进固件的标定和 BIPED_POLICY_SETUP 请求。

多策略（2026-11-30，无线固件，docs/results/2026-11-30-wifi-firmware.md）：A 行走、B 俯卧起身、C 摔倒→俯卧一起编进
firmware/onboard/md_policies.h（不进 git）和 md_policies.json（来源、id、default pose、量化误差）：

    python scripts/export_md_onboard.py --a runs/md_v14/v16_a1/policy_4599.npz \
        --b runs/md_v14/v16_b1/policy_799.npz --c runs/md_v14/v16_c1/policy_1499.npz
    python scripts/export_md_onboard.py --a <新的 A>      # 只换 A：B、C 沿用 md_policies.json 里记的文件

三个策略的关节顺序、控制周期、action_scale、舵机增益必须相同（换策略不重新 ARM），default pose 可以不同。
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

from ostrbot.md_onboard import (check_compatible, log_observations, quant_report, quantize,  # noqa: E402
                                write_header, write_policies_header)
from ostrbot.md_policy import MdPolicy  # noqa: E402

OUT = REPO_ROOT / "firmware" / "onboard" / "md_policy_weights.h"
OUT_MULTI = REPO_ROOT / "firmware" / "onboard" / "md_policies.h"
LOGS = str(REPO_ROOT / "runs" / "biped_real" / "*-md.csv")
# The logs the on-board int8 layer is calibrated on, pinned (2026-12-01): with "the newest 40" every new robot log
# changed the bytes of B and C too when only A was swapped. Paths relative to the repository root.
CALIB_LIST = REPO_ROOT / "firmware" / "onboard" / "md_calib_logs.txt"


def export_one(path: Path, files: list[str], gptq: bool):
    """(net, report) for one policy file: GPTQ on half of the robot logs, checked on the other half + random."""
    policy = MdPolicy(path)
    obs = [log_observations(Path(f), policy.meta) for f in files]
    calib = [o for o in obs[0::2] if len(o)]
    held = [o for o in obs[1::2] if len(o)]
    calib = np.vstack(calib) if calib else np.zeros((0, 42))
    held = np.vstack(held) if held else np.zeros((0, 42))
    print(f"{path}: 实机观测 校准 {len(calib)}，检验 {len(held)}（{len(files)} 个日志）")
    net = quantize(path, calib, gptq=gptq)
    rng = np.random.default_rng(123)
    rand = policy.mean + policy.std * rng.standard_normal((3000, 42))
    report = quant_report(net, policy, {"robot_logs_heldout": held, "random": rand, "robot_logs_calib": calib})
    print(f"  policy id 0x{net.policy_id:08X}，权重 {net.nbytes / 1024:.0f} KB，task {policy.meta.get('task')}")
    for name, r in report.items():
        print(f"  {name:20s} n={r['n']:5d}  最大 {r['max_deg']:.3f}°  p99 {r['p99_deg']:.3f}°  rms {r['rms_deg']:.4f}°")
    return net, report, policy


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", help="单策略：写 md_policy_weights.h（旧用法、原生测试）")
    ap.add_argument("--a", type=Path, help="多策略：A 行走")
    ap.add_argument("--b", type=Path, help="多策略：B 俯卧起身；不给就沿用 md_policies.json 里的")
    ap.add_argument("--c", type=Path, help="多策略：C 摔倒→俯卧；不给就沿用 md_policies.json 里的")
    ap.add_argument("--out", default=None)
    ap.add_argument("--logs", default=None,
                    help="run_md.py 的实机日志：glob，或 @列表文件（每行一个，相对仓库根）；GPTQ 校准 + 检验。"
                         "多策略默认 @firmware/onboard/md_calib_logs.txt（固定的一组，换 A 时 B、C 字节不变），单策略默认最新的")
    ap.add_argument("--max-logs", type=int, default=40, help="最多用最新的这么多个日志")
    ap.add_argument("--no-gptq", action="store_true", help="第 1 层直接四舍五入（对比用）")
    args = ap.parse_args()
    if bool(args.policy) == bool(args.a):
        ap.error("给 --policy（单策略）或 --a [--b --c]（多策略）之一")

    if args.logs is None:
        args.logs = f"@{CALIB_LIST}" if args.a and CALIB_LIST.exists() else LOGS
    if args.logs.startswith("@"):
        listed = [ln.strip() for ln in Path(args.logs[1:]).read_text().splitlines()
                  if ln.strip() and not ln.startswith("#")]
        files = [str(REPO_ROOT / f) for f in listed]
        missing = [f for f in files if not Path(f).exists()]
        if missing:
            ap.error(f"{args.logs}: {len(missing)} 个日志不在了（第一个 {missing[0]}）：B、C 的字节会变，先找回或换列表")
        print(f"校准日志：{args.logs[1:]}（{len(files)} 个，固定）")
    else:
        files = sorted(glob.glob(args.logs))[-args.max_logs:] if args.logs else []
    if not files:
        print(f"!! 没找到实机日志 {args.logs}：GPTQ 只用随机观测校准（误差会大一些），用 --logs 指过去")

    if args.policy:
        net, report, policy = export_one(Path(args.policy), files, not args.no_gptq)
        out = Path(args.out or OUT)
        write_header(net, out, report)
        print(f"→ {out}")
        print(json.dumps({"servo": policy.meta.get("servo")}, ensure_ascii=False))
        return 0

    out = Path(args.out or OUT_MULTI)
    previous = json.loads(out.with_suffix(".json").read_text()) if out.with_suffix(".json").exists() else {}
    paths = {"A": args.a}
    for role, given in (("B", args.b), ("C", args.c)):
        if given is not None:
            paths[role] = given
        elif role in previous:
            paths[role] = Path(previous[role]["source"])
            print(f"{role}: 沿用 {paths[role]}")
    for role, path in paths.items():
        if not Path(path).exists():
            raise SystemExit(f"{role}: {path} 不存在")
    policies = {role: MdPolicy(Path(path)) for role, path in paths.items()}
    check_compatible(policies)
    nets, reports = {}, {}
    for role, path in paths.items():
        nets[role], reports[role], _ = export_one(Path(path), files, not args.no_gptq)
    write_policies_header(nets, out, reports)
    print(f"→ {out}（{', '.join(f'{r} 0x{n.policy_id:08X}' for r, n in nets.items())}）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
