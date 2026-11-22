#!/usr/bin/env python3
"""录完先看这个：采样、报警、电压、覆盖范围，以及不靠 BAM 的两条核对。

    .venv/bin/python scripts/bam_bench/check_logs.py runs/bam_em3/id35
    .venv/bin/python scripts/bam_bench/check_logs.py runs/bam_em3/id35 --plot     # 每组增益画一张 PWM 对误差

1. 控制律：PWM % = a·e − b·v（e 是舵机自己的目标 profile_position 减位置，v 是位置的导数），
   每组 P/D 回归一次，对照总线上 P 8000 D 600 测到的 2.48 %/° 和 0.028 %/(°/s) 按比例换算的值。
   比值就是拟合里 p_ratio、d_ratio 该在的位置；差得多说明 P、D 不是线性换算的。
2. 电机：电流 I = (V·duty − kt·ω)/R，对 [V·duty, ω] 回归得到 R 和 kt（BAM 拟合出来的要和它对得上）。
   电流读数如果不带符号或者不是电机电流，这里会看出来（r² 很低）。
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from ostrbot import em3_bench as eb  # noqa: E402


def deriv(t, x, half=4):
    """Central difference over +-half samples (positions are 0.32 deg steps)."""
    n = len(x)
    i0 = np.clip(np.arange(n) - half, 0, n - 1)
    i1 = np.clip(np.arange(n) + half, 0, n - 1)
    dt = t[i1] - t[i0]
    return np.where(dt > 0, (x[i1] - x[i0]) / np.where(dt > 0, dt, 1), 0.0)


def arrays(log):
    E = log["entries"]
    a = {k: np.array([e[k] for e in E], dtype=float) for k in E[0]}
    a["v"] = deriv(a["timestamp"], a["position"])
    return a


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dir")
    ap.add_argument("--plot", action="store_true")
    args = ap.parse_args()
    d = Path(args.dir)
    files = sorted((d / "raw").glob("*.json"))
    rej = sorted((d / "raw_rejected").glob("*.json"))
    if not files:
        raise SystemExit(f"{d/'raw'} 里没有日志")
    logs = [json.loads(f.read_text()) for f in files]
    print(f"{len(files)} 条可用，{len(rej)} 条报警被丢（raw_rejected）")
    for f in rej:
        print(f"  丢：{f.name}")

    # -- sampling, voltage, coverage
    dts = np.concatenate([np.diff([e["timestamp"] for e in L["entries"]]) for L in logs])
    print(f"\n采样间隔：平均 {dts.mean()*1000:.2f} ms，中位 {np.median(dts)*1000:.2f}，p99 {np.percentile(dts, 99)*1000:.2f}，"
          f"最大 {dts.max()*1000:.1f} ms；丢包共 {sum(L['misses'] for L in logs)}")
    if np.median(dts) > 0.005:
        print("  ！中位间隔超过 5 ms：process 时用 --dt 0.01，或者检查 USB 延迟")
    volts = np.concatenate([[e["input_volts"] for e in L["entries"]] for L in logs])
    print(f"电压：{volts.min():.1f}–{volts.max():.1f} V（各条日志的 vin 是它自己的平均）")
    temps = np.concatenate([[e["temp"] for e in L["entries"]] for L in logs])
    print(f"温度：{temps.min():.0f}–{temps.max():.0f} °C")

    print("\n覆盖（每组配重）：")
    by_load = {}
    for L in logs:
        by_load.setdefault(L["name"], []).append(L)
    for name, Ls in sorted(by_load.items()):
        L0 = Ls[0]
        tau_k = eb.G * (L0["mass"] * L0["length"] + L0["arm_mass"] * L0["arm_com"])
        qs = np.concatenate([[e["position"] for e in L["entries"]] for L in Ls])
        vs = np.concatenate([np.abs(arrays(L)["v"]) for L in Ls])
        cur = np.concatenate([np.abs([e["current"] for e in L["entries"]]) for L in Ls])
        print(f"  {name:12s} {len(Ls):3d} 条  角度 {math.degrees(qs.min()):+6.1f}..{math.degrees(qs.max()):+6.1f}°  "
              f"重力矩到 {tau_k*np.max(np.abs(np.sin(qs))):.3f} N·m  速度 p99 {np.percentile(vs, 99):.1f} rad/s  "
              f"电流 p99 {np.percentile(cur, 99)*1000:.0f} mA")
    caps = {L.get("target_current_ma") for L in logs}
    print(f"  TARGET_CURRENT {caps} mA，MAX_CURRENT {({L.get('max_current_ma') for L in logs})} mA")

    # -- 1. control law
    print("\n控制律（PWM % = a·e − b·v + c，只用 |e| > 1.5 LSB、没饱和的点）：")
    print(f"  {'P':>6s} {'D':>4s} {'点数':>6s}  {'a %/°':>7s} {'预期':>6s} {'比值':>5s}   {'b %/(°/s)':>9s} {'预期':>6s} {'比值':>5s}   {'c %':>5s}  r²")
    gains = sorted({(L["kp"], L["kd"]) for L in logs})
    law = {}
    for P, D in gains:
        E, V, U = [], [], []
        for L in logs:
            if (L["kp"], L["kd"]) != (P, D):
                continue
            a = arrays(L)
            on = a["torque_enable"] > 0.5
            e = np.degrees(a["profile_position"] - a["position"])
            m = on & (np.abs(e) > 1.5 * eb.LSB_DEG) & (np.abs(a["pwm"]) < 0.95)
            E.append(e[m]); V.append(np.degrees(a["v"][m])); U.append(a["pwm"][m] * 100)
        E, V, U = (np.concatenate(x) for x in (E, V, U))
        if len(U) < 50:
            print(f"  {P:6d} {D:4d}  点太少")
            continue
        A = np.column_stack([E, -V, np.ones_like(E)])
        coef, *_ = np.linalg.lstsq(A, U, rcond=None)
        r2 = 1 - np.var(U - A @ coef) / np.var(U)
        ea, eb_ = 2.48 * P / 8000, 0.028 * D / 600
        law[(P, D)] = coef
        print(f"  {P:6d} {D:4d} {len(U):6d}  {coef[0]:7.3f} {ea:6.2f} {coef[0]/ea:5.2f}   {coef[1]:9.4f} {eb_:6.3f} "
              f"{(coef[1]/eb_ if D else float('nan')):5.2f}   {coef[2]:+5.2f}  {r2:.3f}")
        if args.plot:
            import matplotlib.pyplot as plt
            plt.figure()
            plt.plot(E, U, ".", ms=1)
            plt.xlabel("e [deg]"); plt.ylabel("PWM [%]"); plt.title(f"P {P} D {D}"); plt.grid()
    print("  （a 的比值就是 p_ratio；P 之间比值不一样说明不按比例。b 由导数估计，噪声大，看量级）")

    # -- 2. motor from current
    print("\n电机（I = (V·duty)/R − (kt/R)·ω，只用上力、没饱和的点）：")
    X, Y = [], []
    for L in logs:
        a = arrays(L)
        m = (a["torque_enable"] > 0.5) & (np.abs(a["pwm"]) < 0.95)
        X.append(np.column_stack([a["input_volts"][m] * a["pwm"][m], -a["v"][m]]))
        Y.append(a["current"][m])
    X, Y = np.concatenate(X), np.concatenate(Y)
    if np.all(Y >= 0):
        print("  ！电流读数从不为负：是不带符号的大小，下面用 |I| 对 |V·duty| 粗算")
        c = np.polyfit(np.abs(X[:, 0]), Y, 1)
        print(f"  |I| ≈ {c[0]:.3f}·|V·duty| + {c[1]*1000:.0f} mA → R ≈ {1/c[0]:.1f} Ω（忽略反电动势）")
    else:
        coef, *_ = np.linalg.lstsq(X, Y, rcond=None)
        r2 = 1 - np.var(Y - X @ coef) / np.var(Y)
        R = 1 / coef[0]
        kt = coef[1] * R
        print(f"  R = {R:.2f} Ω，kt = {kt:.3f} N·m/A，kt/R = {kt/R*1000:.1f} mN·m/V（11-10 扫频：~65），r² = {r2:.3f}，{len(Y)} 点")
        if r2 < 0.6:
            print("  ！r² 低：电流读数可能不是电机电流（滤波过、只是电源电流），R/kt 就只能靠 BAM 拟合")
    if args.plot:
        import matplotlib.pyplot as plt
        plt.show()


if __name__ == "__main__":
    main()
