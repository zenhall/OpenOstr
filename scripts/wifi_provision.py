#!/usr/bin/env python3
"""经 USB 给板子配网（固件 env biped_onboard）：WiFi 名称/密码、热点密码、mDNS 名、认证 token，写进板子的 NVS。

    .venv/bin/python scripts/wifi_provision.py --port /dev/cu.usbserial-XXXX
    .venv/bin/python scripts/wifi_provision.py --port ... --mode ap          # 只开热点（不连路由器）
    .venv/bin/python scripts/wifi_provision.py --port ... --new-token        # 换一个 token（旧的立即失效）

密码在你自己的终端里输入（getpass，不回显、不写盘、不打印）；脚本不把它们存到任何文件。token 是随机生成的 32 字节，
板子 NVS 一份，本机 ~/.config/ostrbot/robot.json 一份（权限 600，不在仓库里，git 碰不到）。板子从不把密码或 token
发回来。只在未上力矩、没有运行时接受（固件会拒绝）。打开串口会让板子复位一次。

模式：sta+ap（默认，连路由器，15 s 连不上就自己开热点 OstrBot-xxxx）、sta、ap、off。热点密码至少 8 位；不设就没有
热点（不开放无密码热点）。
"""

from __future__ import annotations

import argparse
import getpass
import re
import secrets
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from ostrbot.link import EspLink  # noqa: E402
from ostrbot.protocol import AckCode, AckFrame, BipedStateFrame, LogFrame, MsgType, NetConfigFrame, NetKey  # noqa: E402
from ostrbot.robot_wifi import CONFIG, load_config, save_config  # noqa: E402


def send(link: EspLink, seq: int, key: NetKey, value: bytes = b"", tries: int = 3) -> AckFrame:
    """One setting, ACKed; resent up to `tries` times (1 s each)."""
    for attempt in range(tries):
        link.ser.write(NetConfigFrame(seq, key, value).encode())
        deadline = time.perf_counter() + 1.0
        while time.perf_counter() < deadline:
            for f in link.poll():
                if isinstance(f, AckFrame) and f.ack_seq == seq and f.ref_type == MsgType.NET_CONFIG:
                    if f.code != AckCode.OK:
                        raise SystemExit(f"board refused {key.name}: {f.code.name} (armed/running? AP password < 8?)")
                    return f
            time.sleep(0.005)
    raise SystemExit(f"no answer to {key.name} after {tries} tries (decoder {link.decoder.stats}); "
                     "is the board running biped_onboard of 2026-11-30 or later, and nothing else has the port open?")


def wait_alive(link: EspLink, timeout_s: float = 8.0) -> None:
    """Until the board streams state frames (it may have reset when the port opened), then 0.5 s more."""
    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        if any(isinstance(f, BipedStateFrame) for f in link.poll()):
            time.sleep(0.5)
            link.poll()
            return
        time.sleep(0.01)
    raise SystemExit(f"no state frames from {link.ser.port} in {timeout_s:.0f} s: wrong port, or another program has it open")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", required=True)
    ap.add_argument("--mode", default="sta+ap", choices=["sta+ap", "sta", "ap", "off"])
    ap.add_argument("--hostname", default="ostrbot", help="mDNS 名：<hostname>.local")
    ap.add_argument("--new-token", action="store_true", help="生成新 token（默认沿用本机已有的）")
    ap.add_argument("--keep-wifi", action="store_true", help="只写 token / 名称，不改 WiFi 名称和密码")
    a = ap.parse_args()
    if not re.fullmatch(r"[a-z0-9-]{1,32}", a.hostname):
        ap.error("hostname: a-z 0-9 -")

    cfg = load_config()
    token = bytes.fromhex(cfg["token"]) if cfg.get("token") and not a.new_token else secrets.token_bytes(32)
    ssid = password = ""
    if not a.keep_wifi:
        if a.mode != "ap":
            ssid = input("WiFi 名称 (SSID): ").strip()
            password = getpass.getpass("WiFi 密码（不回显）: ")
        appass = getpass.getpass("机器人热点密码（>= 8 位，不回显；回车 = 不开热点）: ") if a.mode in ("sta+ap", "ap") else ""
        if appass and len(appass) < 8:
            raise SystemExit("热点密码至少 8 位")
        # SSID: at most 32 bytes in UTF-8 (a Chinese character is 3: up to 10 of them); sent as UTF-8, which is what
        # most routers broadcast (an old router set to GBK would not match).
        if len(ssid.encode()) > 32:
            raise SystemExit(f"WiFi 名称 {len(ssid.encode())} 字节，超过 32（中文每个字 3 字节，最多 10 个字）")
        for name, v in (("WiFi 密码", password), ("热点密码", appass)):
            if len(v.encode()) > 64:
                raise SystemExit(f"{name} 太长（> 64 字节）")

    link = EspLink(a.port)
    try:
        wait_alive(link)   # opening the port may reset the board: let it boot (bus check, IMU, policies)
        seq = 1000
        if not a.keep_wifi:
            for key, value in ((NetKey.SSID, ssid.encode()), (NetKey.PASSWORD, password.encode()),
                               (NetKey.AP_PASSWORD, appass.encode())):
                seq += 1
                send(link, seq, key, value)
        for key, value in ((NetKey.WIFI_MODE, a.mode.encode()), (NetKey.HOSTNAME, a.hostname.encode()),
                           (NetKey.TOKEN, token)):
            seq += 1
            send(link, seq, key, value)
        cfg.update(host=f"{a.hostname}.local", token=token.hex())
        save_config(cfg)
        print(f"token 已写入板子和 {CONFIG}（600）")
        seq += 1
        send(link, seq, NetKey.APPLY)
        print("板子重新连网（STA 最多 15 s）……")
        deadline = time.perf_counter() + 45   # a boot-time connect with the old settings may finish first (15 s)
        applying = False
        while time.perf_counter() < deadline:
            for f in link.poll():
                if isinstance(f, LogFrame) and f.text.startswith("wifi: applying"):
                    applying = True
                    continue
                if applying and isinstance(f, LogFrame) and f.text.startswith("wifi:"):
                    print("板子:", f.text)
                    m = re.search(r"(?:sta|ap) (\d+\.\d+\.\d+\.\d+)", f.text)
                    if m:
                        cfg["ip"] = m.group(1)
                        save_config(cfg)
                        print(f"IP {m.group(1)}（也写进了配置；mDNS 不通时用 --host {m.group(1)}）")
                    return 0
            time.sleep(0.01)
        print("45 s 内没有新的 wifi: 日志；看 `ostrbot_wifi.py status` 或串口日志")
        return 1
    finally:
        link.close()


if __name__ == "__main__":
    raise SystemExit(main())
