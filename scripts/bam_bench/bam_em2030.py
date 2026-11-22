#!/usr/bin/env python3
"""BAM 处理、拟合、评估、画图，EM-2030 摆臂台架版（在 mjlab 的 venv 里跑，那里有 bam）。

    PY=.venv-train/bin/python
    $PY scripts/bam_bench/bam_em2030.py process  --dir runs/bam_em3/id35            # raw/ → processed/
    $PY scripts/bam_bench/bam_em2030.py fit      --dir runs/bam_em3/id35 --model m6 --trials 100000 --validation-kp 4000
    $PY scripts/bam_bench/bam_em2030.py eval     --dir runs/bam_em3/id35 --params runs/bam_em3/id35/params/m1.json ...m6.json
    $PY scripts/bam_bench/bam_em2030.py plot     --dir runs/bam_em3/id35 --params runs/bam_em3/id35/params/m6.json --select '*P8000_D600*'
    $PY scripts/bam_bench/bam_em2030.py mujoco   --params runs/bam_em3/id35/params/m6.json --kp 8000 --kd 600 --vin 7.4

fit 和 bam.fit 一样：optuna 的 CMA-ES（bipop），分数是每一步位置误差的平均（rad），所有日志
打成一批向量化地仿真；只是不用 wandb，并且把 "em2030" 执行器和摆臂台架注册进 bam
（ostrbot/bam_em2030.py）。--validation-kp 把那个 P 的日志全部留出来做验证。
p_ratio、d_ratio 默认固定为 1：先用 check_logs.py 量出来，再 --set '{"p_ratio": 1.02, "d_ratio": 0.9}'。
--select 用文件名通配挑日志（比如 '*sin*' 或 '!*small_steps*' 排除）。最好的参数每 10 s
写一次 params/<model>.json，Ctrl-C 停也不丢。

需要 optuna 和 cmaes（bam 自己的 fit 也要）：
    uv pip install --python .venv-train/bin/python optuna cmaes
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import math
import runpy
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from ostrbot import bam_em2030  # noqa: E402

bam_em2030.register()

from bam.logs import Logs  # noqa: E402
from bam.model import load_model, models  # noqa: E402
from bam.actuators import actuators  # noqa: E402
from bam import simulate  # noqa: E402


def select_logs(logs: Logs, patterns: list[str] | None) -> Logs:
    if not patterns:
        return logs
    keep = []
    for k, f in enumerate(logs.json_files):
        name = Path(f).name
        ok = True
        inc = [p for p in patterns if not p.startswith("!")]
        exc = [p[1:] for p in patterns if p.startswith("!")]
        if inc and not any(fnmatch.fnmatch(name, p) for p in inc):
            ok = False
        if any(fnmatch.fnmatch(name, p) for p in exc):
            ok = False
        if ok:
            keep.append(k)
    logs.json_files = [logs.json_files[k] for k in keep]
    logs.logs = [logs.logs[k] for k in keep]
    return logs


def load_logs(d: Path, select) -> Logs:
    logs = Logs(str(d / "processed"))
    logs = select_logs(logs, select)
    if not logs.logs:
        raise SystemExit(f"{d/'processed'} 里没有日志（先 process，或者 --select 太窄）")
    return logs


def rollout(model, log, reset_period=None) -> np.ndarray:
    sim = simulate.Simulator(model)
    q, _, _ = sim.rollout_log(log, reset_period=reset_period, simulate_control=True)
    return np.array(q)


def score(model, batch, reset_period=None, on_only=False) -> float:
    """Mean |q_sim - q_real| [rad]. on_only: torque-on samples only. Torque off the
    EM-2030 coasts with its driver off (high stiction, little kinetic friction: the
    bare arm stays at -83 deg, loaded drops overshoot 25 deg), a state the robot never
    runs and one friction set can't share with the driven servo."""
    q = rollout(model, batch, reset_period)
    ref = np.array([e["position"] for e in batch["entries"]])
    err = np.abs(q - ref)
    if on_only:
        err = err[np.array([e["torque_enable"] for e in batch["entries"]], dtype=bool)]
    return float(np.mean(err))


def make_model(name: str, fixed: dict, free=()):
    m = models[name]()
    m.set_actuator(actuators[bam_em2030.NAME]())
    params = m.get_parameters()
    for k in free:
        if k not in params:
            raise SystemExit(f"没有参数 {k}；有 {', '.join(params)}")
        params[k].optimize = True
    for k, v in fixed.items():
        if k not in params:
            raise SystemExit(f"没有参数 {k}；有 {', '.join(params)}")
        params[k].value = v
        params[k].optimize = False
    return m


# ----------------------------------------------------------------------------- commands

def cmd_process(args):
    d = Path(args.dir)
    out = d / "processed"
    out.mkdir(exist_ok=True)
    for old in out.glob("*.json"):
        old.unlink()
    sys.argv = ["bam.process", "--raw", str(d / "raw"), "--logdir", str(out), "--dt", str(args.dt)]
    runpy.run_module("bam.process", run_name="__main__")
    n = len(list(out.glob("*.json")))
    lens = sorted({len(json.loads(p.read_text())["entries"]) for p in out.glob("*.json")})
    print(f"{n} 条 → {out}，每条 {lens[0]}..{lens[-1]} 步（dt {args.dt}）")


def cmd_fit(args):
    import optuna

    d = Path(args.dir)
    logs = load_logs(d, args.select)
    fixed = json.loads(args.set) if args.set else {}
    val_batch = None
    if args.validation_kp:
        val = logs.split(args.validation_kp)
        if not val.logs:
            raise SystemExit(f"没有 P {args.validation_kp} 的日志可以留出")
        val_batch = val.make_batch()
        print(f"{len(val.logs)} 条（P {args.validation_kp}）留作验证")
    batch = logs.make_batch()
    print(f"{len(logs.logs)} 条拟合，{len(batch['entries'])} 步")
    out = Path(args.output) if args.output else d / "params" / f"{args.model}.json"
    out.parent.mkdir(parents=True, exist_ok=True)

    def objective(trial):
        m = make_model(args.model, fixed, args.free)
        for name, p in m.get_parameters().items():
            if p.optimize:
                p.value = trial.suggest_float(name, p.min, p.max)
        return score(m, batch, args.reset_period, args.on_only)

    state = {"last": 0.0}

    def save(study, final=False):
        m = make_model(args.model, fixed, args.free)
        m.load_parameters_from_dict(study.best_params)
        data = {k: p.value for k, p in m.get_parameters().items()}
        data |= {"model": args.model, "actuator": bam_em2030.NAME,
                 "score_rad": study.best_value, "trials": len(study.trials),
                 "logs": [Path(f).name for f in logs.json_files]}
        if val_batch is not None:
            data["validation_kp"] = args.validation_kp
            data["validation_score_rad"] = score(m, val_batch, args.reset_period, args.on_only)
            data["on_only"] = args.on_only
        out.write_text(json.dumps(data, indent=2))
        v = f"，验证 {math.degrees(data['validation_score_rad']):.3f}°" if val_batch is not None else ""
        print(f"[{len(study.trials)}] 最好 {math.degrees(study.best_value):.3f}°{v}  → {out}"
              + ("（最终）" if final else ""), flush=True)

    def monitor(study, trial):
        if time.time() - state["last"] > args.save_every:
            state["last"] = time.time()
            save(study)

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    sampler = optuna.samplers.CmaEsSampler(seed=args.seed)
    study = optuna.create_study(sampler=sampler)
    m0 = make_model(args.model, fixed, args.free)
    study.enqueue_trial({k: p.value for k, p in m0.get_parameters().items() if p.optimize})
    try:
        study.optimize(objective, n_trials=args.trials, callbacks=[monitor])
    except KeyboardInterrupt:
        print("Ctrl-C")
    save(study, final=True)
    print_params(load_model(str(out)))


def print_params(model):
    for k, p in model.get_parameters().items():
        edge = ""
        if p.optimize and (abs(p.value - p.min) < 1e-3 * (p.max - p.min) or abs(p.value - p.max) < 1e-3 * (p.max - p.min)):
            edge = "   ← 顶到边界"
        print(f"  {k:34s} {p.value:12.6g}   [{p.min:g}, {p.max:g}]{edge}")


def cmd_eval(args):
    d = Path(args.dir)
    logs = load_logs(d, args.select)
    names = [Path(f).name for f in logs.json_files]
    rows = {}
    for pf in args.params:
        model = load_model(pf)
        errs = []
        for log in logs.logs:
            q = rollout(model, log, args.reset_period)
            ref = np.array([e["position"] for e in log["entries"]])
            err = np.abs(q - ref)
            if args.on_only:
                err = err[np.array([e["torque_enable"] for e in log["entries"]], dtype=bool)]
            errs.append(np.degrees(np.mean(err)))
        rows[Path(pf).stem] = np.array(errs)
    keys = list(rows)
    print("每条日志的平均位置误差（°）")
    print(f"{'日志':60s} " + " ".join(f"{k:>7s}" for k in keys))
    for i, n in enumerate(names):
        print(f"{n[:60]:60s} " + " ".join(f"{rows[k][i]:7.2f}" for k in keys))
    print(f"{'平均':60s} " + " ".join(f"{rows[k].mean():7.2f}" for k in keys))
    # by trajectory and by P/D
    groups = {}
    for i, log in enumerate(logs.logs):
        groups.setdefault(f"traj {log['trajectory']}", []).append(i)
        groups.setdefault(f"P {log['kp']} D {log.get('kd')}", []).append(i)
        groups.setdefault(f"load {log.get('name', '?')}", []).append(i)
    print()
    for g in sorted(groups):
        idx = groups[g]
        print(f"{g:60s} " + " ".join(f"{rows[k][idx].mean():7.2f}" for k in keys))


def cmd_plot(args):
    d = Path(args.dir)
    logdir = d / "processed"
    if args.select:
        tmp = d / "plot_selection"
        tmp.mkdir(exist_ok=True)
        for old in tmp.glob("*.json"):
            old.unlink()
        logs = select_logs(Logs(str(logdir)), args.select)
        for f in logs.json_files:
            (tmp / Path(f).name).write_text(Path(f).read_text())
        logdir = tmp
    sys.argv = ["bam.plot", "--logdir", str(logdir), "--actuator", bam_em2030.NAME]
    if args.params:
        sys.argv += ["--sim", "--params", *args.params]
    if args.reset_period:
        sys.argv += ["--reset_period", str(args.reset_period)]
    runpy.run_module("bam.plot", run_name="__main__")


def cmd_mujoco(args):
    model = load_model(args.params)
    a = model.actuator
    a.kp, a.kd, a.vin = args.kp, args.kd, args.vin
    print_params(model)
    print()
    a.to_mujoco()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("process")
    p.add_argument("--dir", required=True)
    p.add_argument("--dt", type=float, default=0.005)
    p = sub.add_parser("fit")
    p.add_argument("--dir", required=True)
    p.add_argument("--model", default="m6", choices=sorted(models))
    p.add_argument("--trials", type=int, default=100_000)
    p.add_argument("--validation-kp", type=int, default=0)
    p.add_argument("--output", default=None)
    p.add_argument("--set", default="", help='固定参数，JSON：\'{"p_ratio": 1.0}\'')
    p.add_argument("--free", nargs="*", default=[], help="放开默认固定的参数（p_ratio d_ratio）")
    p.add_argument("--select", nargs="*")
    p.add_argument("--reset-period", type=float, default=None)
    p.add_argument("--save-every", type=float, default=10.0)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--on-only", action="store_true", help="只按上力矩的样本打分（不算 lift_and_drop 断力后的滑落）")
    p = sub.add_parser("eval")
    p.add_argument("--dir", required=True)
    p.add_argument("--params", nargs="+", required=True)
    p.add_argument("--select", nargs="*")
    p.add_argument("--reset-period", type=float, default=None)
    p.add_argument("--on-only", action="store_true", help="只算上力矩的样本")
    p = sub.add_parser("plot")
    p.add_argument("--dir", required=True)
    p.add_argument("--params", nargs="*")
    p.add_argument("--select", nargs="*")
    p.add_argument("--reset-period", type=float, default=None)
    p = sub.add_parser("mujoco")
    p.add_argument("--params", required=True)
    p.add_argument("--kp", type=float, default=8000)
    p.add_argument("--kd", type=float, default=600)
    p.add_argument("--vin", type=float, default=7.4)
    args = ap.parse_args(argv)
    {"process": cmd_process, "fit": cmd_fit, "eval": cmd_eval, "plot": cmd_plot,
     "mujoco": cmd_mujoco}[args.cmd](args)


if __name__ == "__main__":
    main()
