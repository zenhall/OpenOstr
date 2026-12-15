#!/usr/bin/env python3
"""通过 WiFi 控制机器人（固件 env biped_onboard，docs/results/2026-11-30-wifi-firmware.md）。

先用 scripts/wifi_provision.py 经 USB 配网一次（写 ~/.config/ostrbot/robot.json，含 token，不进 git）。

    python scripts/ostrbot_wifi.py status [--watch 0.2]          # 状态；--watch 每 0.2 s 刷新一行（低速遥测）
    python scripts/ostrbot_wifi.py disarm                       # 断力矩（不需要认证，最高优先级）
    python scripts/ostrbot_wifi.py run walk --vx 0.3 --walk-s 5    # A：站→走 5 s→站
    python scripts/ostrbot_wifi.py run walk --walk-s 0          # A：只站
    python scripts/ostrbot_wifi.py run getup                    # B：俯卧起身，起来后 A 站
    python scripts/ostrbot_wifi.py run toprone                  # C：倒地→俯卧，然后断力矩
    python scripts/ostrbot_wifi.py run recover --vx 0.1 --walk-s 5  # A 走，摔倒自动 C→B→A
    python scripts/ostrbot_wifi.py run pose --hold-s 300        # 不跑策略：上力保持 A 的默认姿态（静态测量用），到时断力矩
    python scripts/ostrbot_wifi.py run pose --hold-s 300 --p 16000   # 同上，这一次保持用 P 16000（只影响这一次）
    python scripts/ostrbot_wifi.py run pose --hold-s 45 --p 16000 --pulse-deg 4 --pulse-every-s 4          # 站立反馈试验：只打脉冲
    python scripts/ostrbot_wifi.py run pose --hold-s 45 --p 16000 --fb-kp 0.3 --pulse-deg 4 --pulse-every-s 4   # 加手写反馈
    python scripts/ostrbot_wifi.py run pose --hold-s 20 --p 16000 --gait-f 3 --gait-push 2 --gait-lift 4          # 踏步节律（开环）
    python scripts/ostrbot_wifi.py run pose --hold-s 20 --p 16000 --gait-f 3 --gait-push 2 --gait-lift 4 --step-kp 0.3 --step-kd 0.3   # 加前后落点反馈
    python scripts/ostrbot_wifi.py walk --vx 0.1 --wz 0.2 --walk-s 3   # 运行中的 A 换速度
    python scripts/ostrbot_wifi.py stop | clear-fault | imu-cal | stats [--reset]
    python scripts/ostrbot_wifi.py logs                         # 列出板上记录（列出后它们可以被新记录覆盖）
    python scripts/ostrbot_wifi.py logs get [SEQ ...] [--new]   # 下载：jsonl + CSV，和 read_md_flash_log.py 一样
    python scripts/ostrbot_wifi.py logs delete SEQ
    python scripts/ostrbot_wifi.py ota firmware/.pio/build/biped_onboard/firmware.bin [--bench]        # DevKitC
    python scripts/ostrbot_wifi.py ota firmware/.pio/build/biped_onboard_ostr/firmware.bin [--bench]   # 自制主控板 v1

ota 前核对镜像和板子是同一种：自制主控板 v1（env *_ostr）的镜像里有 OSTRBOT_BOARD=ostr_v1;，它的 /status 有
"hw": {"board": "ostr_v1", ...}；两样都没有的是 DevKitC。不一致就拒绝（--force-board 跳过）：DevKitC 的镜像
在新板上 USB 串口不通（它把 Serial 放在 CH340 的 UART0），新板的镜像在 DevKitC 上同样。

--host 192.168.x.y 覆盖配置里的地址（默认 ostrbot.local）。
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from ostrbot import md_runlog  # noqa: E402
from ostrbot.pose_fb import PAIRS, PoseFbParams  # noqa: E402
from ostrbot.pose_gait import PoseGaitParams  # noqa: E402
from ostrbot.robot_wifi import Robot, RobotError, image_sha256  # noqa: E402

PHASES = md_runlog.PHASES
KINDS = md_runlog.KINDS
REASONS = ["none", "start", "preflight", "arm_failed", "ramp_done", "stable", "walk_done", "fall", "prone", "upright",
           "phase_timeout", "attempts", "stop_cmd", "fault", "guard_temp", "guard_volt", "guard_stall",
           "host_takeover", "stand_timeout", "command", "deadman", "sensors", "pose_done"]
FAULTS = ["none", "action_timeout", "encoder", "servo_comm", "theta_limit", "sensor_range", "internal", "imu", "tilt",
          "joint_limit", "stall", "servo_config"]
MODES = ["DISARMED", "ARMED", "FAULT"]


def name(table, i):
    return table[i] if 0 <= i < len(table) else str(i)


def gain_text(lo_hi) -> str:
    """/status 的 [最小, 最大]：所有上力的舵机一样时只写一个数。"""
    lo, hi = lo_hi
    return str(lo) if lo == hi else f"{lo}-{hi}"


def board_of_status(st: dict) -> str:
    """/status 的板子：自制主控板 v1 的固件有 "hw"，没有的是 DevKitC。"""
    return st.get("hw", {}).get("board", "devkitc")


def board_of_image(image: bytes) -> str:
    """镜像是给哪块板编的：env *_ostr 在镜像里留了 OSTRBOT_BOARD=<name>;，没有的是 DevKitC。"""
    m = re.search(rb"OSTRBOT_BOARD=([a-z0-9_]+);", image)
    return m.group(1).decode() if m else "devkitc"


def one_line(st: dict) -> str:
    s, r, i, sv, t = st["safety"], st["run"], st["imu"], st["servos"], st["timing"]
    fault = f" fault={name(FAULTS, s['fault'])}" + (f"@{s['fault_joint']}" if s["fault_joint"] != 255 else "") \
        if s["fault"] else ""
    return (f"{name(MODES, s['mode'])}{fault} torque={'on' if s['torque_on'] else 'off'} | "
            f"{name(KINDS, r['kind'])}/{name(PHASES, r['phase'])} role={'-ABC'[r['role']] if r['role'] < 4 else '?'} "
            f"({name(REASONS, r['reason'])}) | tilt {i['tilt_deg']:5.1f} roll {i['roll_deg']:6.1f} pitch {i['pitch_deg']:6.1f} | "
            f"{sv['volt_min']:.1f} V {sv['temp_max']} C" + (f" bat {st['hw']['vbat']:.2f} V" if "hw" in st else "")
            + f" | cycle max {t['max_us'] / 1000:.1f} ms")


def cmd_status(rb: Robot, a) -> int:
    if a.watch:
        try:
            while True:
                st = rb.status()
                print(f"{datetime.now():%H:%M:%S.%f}"[:-4], one_line(st), flush=True)
                time.sleep(a.watch)
        except KeyboardInterrupt:
            return 0
    st = rb.status()
    if a.json:
        print(json.dumps(st, indent=1))
        return 0
    print(one_line(st))
    print(f"build {st['build']}  boot {st['boot_id']}  net {st['net']}  uptime {st['uptime_ms'] / 1000:.0f} s")
    p, lg, o, t, sv = st["policies"], st["log"], st["ota"], st["timing"], st["servos"]
    mem = ["internal RAM", "PSRAM", "flash"][p["mem"]] if p["mem"] < 3 else "?"
    print(f"policies A {p['A']} B {p['B']} C {p['C']} ({mem}; infer {p['infer_us']} us, max {p['infer_max_us']}, "
          f"switch copy {p['copy_us']} us)")
    print(f"log: {lg['records']} runs, newest #{lg['last_seq']}, ~{lg['free_kb']} KB free"
          + (" FULL (list/download)" if lg["full"] else "") + (" recording" if lg["recording"] else "")
          + (" saving" if lg["saving"] else "") + (" erasing" if lg["preparing"] else ""))
    print(f"owner: {'board' if st['owner']['board'] else 'USB host'}{' (USB active)' if st['owner']['usb_active'] else ''}"
          f"  ota: {'receiving ' if o['active'] else ''}{'NEW IMAGE ON TRIAL' if o['pending_verify'] else 'ok'}")
    if "hw" in st:
        hw = st["hw"]
        print(f"board {hw['board']}: battery {hw['vbat']:.2f} V (min {hw['vbat_min']:.2f} V since the stats reset), "
              f"USB frames dropped (no host reading) {hw['usb_tx_dropped']}")
    else:
        print("board devkitc")
    if t["cycles"]:
        print(f"timing since {t['since_ms'] / 1000:.0f} s: {t['cycles']} cycles, period {t['mean_us'] / 1000:.3f} ± "
              f"{t['std_us'] / 1000:.3f} ms, min {t['min_us'] / 1000:.2f} max {t['max_us'] / 1000:.2f} ms, >21 ms "
              f"{t['over_21ms']}, >25 ms {t['over_25ms']}, >40 ms {t['over_40ms']}; sweep max {t['sweep_max_us']} us, "
              f"loop gap max {t['loop_gap_max_us']} us")
    print(f"bus: missed {sv['read_missed']} lost {sv['read_lost']} write failures {sv['write_failures']} "
          f"alarms {sv['alarms']}")
    if st["safety"]["torque_on"] and "gain_p" in sv:
        print(f"gains in effect: P {gain_text(sv['gain_p'])} D {gain_text(sv['gain_d'])}")
    return 0


def cmd_run(rb: Robot, a) -> int:
    if a.clear_fault:
        print(rb.clear_fault())
    walk_s = a.hold_s if a.kind == "pose" else a.walk_s  # 固件里同一个字段：pose 是保持时长
    if (a.p or a.d) and a.kind != "pose":
        print("--p / --d 只用于 pose：其它运行一律用固件里编译的增益")
        return 2
    fb = PoseFbParams(kp=a.fb_kp, kd=a.fb_kd, pair=PAIRS[a.fb_pair], hp_ms=a.fb_hp_ms, pulse_deg=a.pulse_deg,
                      pulse_ms=a.pulse_ms if a.pulse_deg else 0, pulse_every_ms=int(round(a.pulse_every_s * 1000)))
    if fb.any() and a.kind != "pose":
        print("--fb-* / --pulse-* 只用于 pose")
        return 2
    if not fb.valid():
        print("站立反馈试验的参数超出固件范围：|kp| ≤ 1.5，|kd| ≤ 0.15 s，高通 50–5000 ms 且要有 kp，"
              "脉冲 ≤ 4°、≤ 200 ms，周期 ≥ 1 s（要有脉冲）")
        return 2
    if fb.any() and walk_s > 50:
        print("注意：板上一次记录最长约 50 s，之后的不进日志（--hold-s 45 正好 10 个每 4 s 的脉冲）")
    step_on = bool(a.step_kp or a.step_kd or a.step_ki)
    gait = PoseGaitParams(f_mhz=int(round(a.gait_f * 1000)), push_mm=a.gait_push, push_w=int(round(a.gait_push_w * 1000)),
                          lift_mm=a.gait_lift, lift_d=int(round(a.gait_lift_delay * 1000)),
                          lift_w=int(round(a.gait_lift_w * 1000)), roll_deg=a.gait_roll,
                          roll_ph_deg=int(round(a.gait_roll_phase)) % 360, ramp_ms=int(round(a.gait_ramp_s * 1000)),
                          kp=a.step_kp, kd=a.step_kd, ki=a.step_ki, x_max_mm=a.step_xmax if step_on else 0.0)
    if gait.any():
        if a.kind != "pose":
            print("--gait-* / --step-* 只用于 pose")
            return 2
        if fb.any():
            print("踏步节律和站立反馈试验（--fb-* / --pulse-*）不能同时开")
            return 2
        if not gait.valid():
            print("踏步节律的参数超出固件范围：--gait-f 0.5–5 Hz（必须给），蹬 0–6 mm，抬 0–15 mm，宽度 0.1–0.6，"
                  "抬脚延后 0–0.5，髋滚转 ≤ 8°，渐入 0.5–5 s，|kp|、|kd| ≤ 3，|ki| ≤ 1，落点范围 ≤ 15 mm")
            return 2
        if walk_s > 50:
            print("注意：板上一次记录最长约 50 s，之后的不进日志")
    r = rb.run(a.kind, vx=a.vx, wz=a.wz, walk_s=walk_s, delay_s=a.delay_s, deadman_s=a.deadman_s, nolog=a.nolog,
               p=a.p, d=a.d, fb=fb, gait=gait, feet_fwd=a.feet_fwd, neck_back=a.neck_back)
    print(r.get("text", r))
    if a.keepalive and a.deadman_s > 0:
        print("keepalive every", a.deadman_s / 3, "s; Ctrl-C = stop")
        try:
            while True:
                time.sleep(a.deadman_s / 3)
                rb.keepalive()
        except KeyboardInterrupt:
            print(rb.stop())
    return 0


def save_run(rb: Robot, run: dict, policies) -> None:
    data, crc, flags = rb.log_data(run["seq"])
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    stem = f"{stamp}-run{run['seq']}-{run['boot_id']}"
    out = md_runlog.export(data, crc, stem, policies, info={"seq": run["seq"], "boot_id": run["boot_id"],
                                                             "kind": name(KINDS, run["kind"]), "truncated": bool(flags & 1),
                                                             "via": "wifi"})
    print(f"#{run['seq']} {name(KINDS, run['kind'])}: {out['bytes']} B CRC ok, {out['frames']} frames -> "
          f"{Path(out['jsonl']).relative_to(REPO_ROOT)}" + (f", CSV {Path(out['csv']).relative_to(REPO_ROOT)}"
                                                            if "csv" in out else ", no CSV")
          + (" (TRUNCATED)" if flags & 1 else ""))
    if out["unknown_policy_ids"]:
        print("   policy ids not in md_policies.json (no CSV rows):", out["unknown_policy_ids"],
              "-> pass --policy files")
    for line in out["logs"]:
        print("   ", line)


def cmd_logs(rb: Robot, a) -> int:
    runs = rb.logs()
    if a.action == "list" or a.action is None:
        print(f"{len(runs)} runs (listed: the board may now reuse their space for new runs)")
        for r in runs:
            roles = "".join(c for k, c in ((1, "A"), (2, "B"), (3, "C")) if r["roles"] & (1 << k))
            print(f"  #{r['seq']:<4} {name(KINDS, r['kind']):8s} {r['length'] / 1024:7.1f} KB  roles {roles or '-':3s} "
                  f"boot {r['boot_id']} +{r['uptime_ms'] / 1000:.0f} s{'  truncated' if r['truncated'] else ''}"
                  f"{'  downloaded' if r['downloaded'] else ''}")
        return 0
    if a.action == "get":
        policies = md_runlog.policy_map(a.policy)
        want = [int(s) for s in a.seq] if a.seq else [r["seq"] for r in runs if not a.new or not r["downloaded"]]
        if not a.seq and not a.new:
            want = want[:1]   # default: the newest
        by_seq = {r["seq"]: r for r in runs}
        for seq in want:
            if seq not in by_seq:
                print(f"#{seq}: not on the board")
                continue
            save_run(rb, by_seq[seq], policies)
        return 0
    if a.action == "delete":
        for seq in a.seq:
            print(f"#{seq}:", rb.log_delete(int(seq)))
        return 0
    return 2


def cmd_ota(rb: Robot, a) -> int:
    image = Path(a.bin).read_bytes()
    want = image_sha256(image)
    before = rb.status()
    print(f"running: {before['build']}")
    have, want_board = board_of_status(before), board_of_image(image)
    if have != want_board:
        msg = f"the robot runs a {have} build, the image is for {want_board}"
        if not a.force_board:
            print(f"!! refused: {msg} (USB would be dead on the wrong board). --force-board to upload anyway")
            return 1
        print(f"!! {msg}; uploading anyway (--force-board)")
    print(f"upload {a.bin}: {len(image) / 1024:.0f} KB, image sha256 {want[:16]}…{' (bench: servos waived)' if a.bench else ''}")
    t0 = time.monotonic()
    r = rb.ota(image, bench=a.bench)
    print(f"accepted into {r['partition']} in {time.monotonic() - t0:.1f} s; rebooting")
    deadline = time.monotonic() + a.wait
    st = None
    time.sleep(3)
    while time.monotonic() < deadline:
        try:
            st = rb.status()
            if st["boot_id"] != before["boot_id"]:
                break
        except (OSError, RobotError):
            pass
        time.sleep(1)
    if st is None or st["boot_id"] == before["boot_id"]:
        print("!! the board did not come back on WiFi; check USB (pio device monitor) or reflash over USB")
        return 1
    ok = want[:16] in st["build"].replace(" ", "")
    print(f"running now: {st['build']}  -> {'NEW IMAGE' if ok else 'NOT the uploaded image (rolled back?)'}")
    if st["ota"]["pending_verify"]:
        print("on trial: valid after 5 s with IMU + servo bus up (bench: IMU only); a reboot before that rolls back")
        for _ in range(20):
            time.sleep(1)
            st = rb.status()
            if not st["ota"]["pending_verify"]:
                print("marked valid")
                break
        else:
            print("!! still on trial after 20 s: check servos / IMU (status)")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", help="IP 或 mDNS 名（默认取 ~/.config/ostrbot/robot.json，再默认 ostrbot.local）")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("status")
    s.add_argument("--watch", type=float, default=0.0, help="每隔这么多秒打印一行，Ctrl-C 结束")
    s.add_argument("--json", action="store_true")
    sub.add_parser("disarm")
    r = sub.add_parser("run")
    r.add_argument("kind", choices=["walk", "getup", "toprone", "recover", "pose"])
    r.add_argument("--vx", type=float, default=0.3, help="前进速度指令（默认 0.3，和 BOOT 键一样）")
    r.add_argument("--wz", type=float, default=0.0)
    r.add_argument("--walk-s", type=float, default=5.0, help="A 走多久（0 = 只站）")
    r.add_argument("--hold-s", type=float, default=300.0, help="pose：保持多久（最长 600 s），到时断力矩")
    r.add_argument("--p", type=int, help="pose：这一次保持用的舵机 P（4000–24000；不给 = 固件里编译的 8000）")
    r.add_argument("--d", type=int, help="pose：这一次保持用的舵机 D（最大 1200；不给 = 固件里编译的 600）")
    r.add_argument("--neck-back", type=float, default=0.0,
                   help="pose：脖子（31 号，neck_pitch）比 A 的姿态再往后仰这么多度（v17 上每度重心后移约 0.33 mm；最多 ±28；需要 12-10 晚之后的固件）")
    r.add_argument("--feet-fwd", type=float, default=0.0,
                   help="pose：两腿绕髋转，脚往躯干下方前移这么多度（髋俯仰和踝同时转，脚底和躯干的夹角不变；v17 上每度重心后移约 0.95 mm；最多 ±10，需要 12-10 晚之后的固件）")
    # 站立反馈试验（docs/results/2026-12-08-hand-feedback-plan.md，firmware/src/pose_fb.h）：姿态到位后 3 s 开反馈，5 s 起打脉冲
    r.add_argument("--fb-kp", type=float, default=0.0,
                   help="pose：躯干俯仰偏差 → 关节对目标的比例增益（rad/rad，|kp| ≤ 1.5；正 = 前倾时往回推）")
    r.add_argument("--fb-kd", type=float, default=0.0, help="pose：俯仰角速度 → 目标的增益（s，|kd| ≤ 0.15；符号同上）")
    r.add_argument("--fb-pair", choices=sorted(PAIRS), default="ankle", help="pose：反馈和脉冲加在哪一对关节上（默认踝）")
    r.add_argument("--fb-hp-ms", type=int, default=0,
                   help="pose：>0 时比例项只作用在俯仰减去它自己这个时间常数的低通上（没有静态增益），50–5000")
    r.add_argument("--pulse-deg", type=float, default=0.0, help="pose：目标脉冲的幅度（°，≤ 4；正 = 躯干前倾），第一个脉冲的符号")
    r.add_argument("--pulse-ms", type=int, default=100, help="pose：脉冲宽度（默认 100，≤ 200）")
    r.add_argument("--pulse-every-s", type=float, default=0.0, help="pose：每隔这么久一个脉冲、正负交替（≥ 1；0 = 只打一个）")
    # 踏步节律 + 落点反馈（文档同上第 7 节，firmware/src/pose_gait.h）：姿态到位后 3 s 起节律，不跑策略
    r.add_argument("--gait-f", type=float, default=0.0, help="pose：每条腿每秒迈几步（Hz，0.5–5；0 = 不开节律）")
    r.add_argument("--gait-push", type=float, default=0.0, help="pose：每条腿先伸长（蹬）多少 mm（0–6）")
    r.add_argument("--gait-push-w", type=float, default=0.2, help="pose：蹬的宽度，占周期的比例（0.1–0.6，默认 0.2）")
    r.add_argument("--gait-lift", type=float, default=0.0, help="pose：随后缩短（抬）多少 mm（0–15）")
    r.add_argument("--gait-lift-delay", type=float, default=0.2, help="pose：抬的中心比蹬的中心晚多少个周期（0–0.5，默认 0.2）")
    r.add_argument("--gait-lift-w", type=float, default=0.3, help="pose：抬的宽度，占周期的比例（0.1–0.6，默认 0.3）")
    r.add_argument("--gait-roll", type=float, default=0.0, help="pose：两个髋滚转同向摆的幅度（°，|·| ≤ 8）")
    r.add_argument("--gait-roll-phase", type=float, default=0.0, help="pose：髋滚转摆动落后节律的相位（°，0–359）")
    r.add_argument("--gait-ramp-s", type=float, default=1.0, help="pose：节律从 0 渐入到满幅的时间（0.5–5 s，默认 1）")
    r.add_argument("--step-kp", type=float, default=0.0,
                   help="pose：落点反馈，俯仰偏差项（1 = 刚体倒立摆的捕获点，107 mm/rad；|kp| ≤ 3）")
    r.add_argument("--step-kd", type=float, default=0.0, help="pose：落点反馈，俯仰角速度项（1 = 11.2 mm 每 rad/s；|kd| ≤ 3）")
    r.add_argument("--step-ki", type=float, default=0.0, help="pose：落点反馈，每步累加的慢配平（|ki| ≤ 1）")
    r.add_argument("--step-xmax", type=float, default=12.0, help="pose：落点前后最多挪多少 mm（≤ 15，默认 12；只在给了 --step-k* 时生效）")
    r.add_argument("--delay-s", type=float, default=3.0, help="开始前倒计时")
    r.add_argument("--deadman-s", type=float, default=0.0,
                   help=">0：这么久收不到 keepalive，行走命令降为 0（站着，不断力矩）；默认关：断网不影响运行")
    r.add_argument("--keepalive", action="store_true", help="和 --deadman-s 一起：本脚本持续发 keepalive，Ctrl-C = stop")
    r.add_argument("--nolog", action="store_true", help="日志满时也运行（不记录）")
    r.add_argument("--clear-fault", action="store_true", help="启动前先清掉锁存的故障（等于先跑一次 clear-fault）")
    w = sub.add_parser("walk")
    w.add_argument("--vx", type=float, required=True)
    w.add_argument("--wz", type=float, default=0.0)
    w.add_argument("--walk-s", type=float, default=3.0)
    sub.add_parser("stop")
    sub.add_parser("clear-fault")
    sub.add_parser("imu-cal")
    st = sub.add_parser("stats")
    st.add_argument("--reset", action="store_true")
    lg = sub.add_parser("logs")
    lg.add_argument("action", nargs="?", choices=["list", "get", "delete"])
    lg.add_argument("seq", nargs="*")
    lg.add_argument("--new", action="store_true", help="get：所有还没下载过的")
    lg.add_argument("--policy", nargs="*", help="CSV 用的策略文件（默认 firmware/onboard/md_policies.json 里的）")
    o = sub.add_parser("ota")
    o.add_argument("bin")
    o.add_argument("--bench", action="store_true", help="台架：新镜像判健康时不要求舵机应答（舵机没上电）")
    o.add_argument("--wait", type=float, default=40.0)
    o.add_argument("--force-board", action="store_true", help="镜像和板子不是同一种也上传（一般不要用）")
    a = ap.parse_args()
    rb = Robot(host=a.host)
    try:
        if a.cmd == "status":
            return cmd_status(rb, a)
        if a.cmd == "disarm":
            print(rb.disarm())
            return 0
        if a.cmd == "run":
            return cmd_run(rb, a)
        if a.cmd == "walk":
            print(rb.walk(a.vx, a.wz, a.walk_s))
            return 0
        if a.cmd == "stop":
            print(rb.stop())
            return 0
        if a.cmd == "clear-fault":
            print(rb.clear_fault())
            return 0
        if a.cmd == "imu-cal":
            print(rb.imu_calibrate())
            return 0
        if a.cmd == "stats":
            if a.reset:
                print(rb.stats_reset())
            else:
                st = rb.status()
                print(json.dumps({"timing": st["timing"], "servos": st["servos"], "policies": st["policies"]}, indent=1))
            return 0
        if a.cmd == "logs":
            return cmd_logs(rb, a)
        if a.cmd == "ota":
            return cmd_ota(rb, a)
    except (RobotError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
