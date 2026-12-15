"""The robot's WiFi interface (firmware env biped_onboard, firmware/src/net_server.cpp) from the Mac.

Standard library only. Requests that change anything carry X-Ostr-Auth = "<counter>:<HMAC-SHA256(token, msg)>",
msg = "<boot_id>|<counter>|<METHOD>|<uri>|<sha256(body) hex>"; the counter is time.time_ns() (it must grow), the boot id
comes from /status (it changes every boot, so a captured request cannot be replayed later). The token and the robot's
address live in ~/.config/ostrbot/robot.json (mode 600, outside the repository), written by scripts/wifi_provision.py.
"""

from __future__ import annotations

import hashlib
import hmac
import http.client
import json
import os
import time
from pathlib import Path
from urllib.parse import urlencode

CONFIG = Path(os.environ.get("OSTRBOT_ROBOT_CONFIG", Path.home() / ".config" / "ostrbot" / "robot.json"))
CTL_PORT = 80
BULK_PORT = 8080


class RobotError(RuntimeError):
    def __init__(self, status: int, payload):
        self.status = status
        self.payload = payload
        text = payload.get("error") or payload.get("text") if isinstance(payload, dict) else payload
        super().__init__(f"HTTP {status}: {text}")


def load_config(path: Path = CONFIG) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text())


def save_config(cfg: dict, path: Path = CONFIG) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump(cfg, f, indent=1)
    os.replace(tmp, path)
    os.chmod(path, 0o600)


class Robot:
    def __init__(self, host: str | None = None, token: bytes | None = None, timeout: float = 3.0):
        cfg = load_config()
        self.host = host or cfg.get("host") or "ostrbot.local"
        tok = token if token is not None else (bytes.fromhex(cfg["token"]) if cfg.get("token") else None)
        self.token = tok
        self.timeout = timeout
        self._boot_id: str | None = None
        self._addr: str | None = None

    @property
    def addr(self) -> str:
        """The IPv4 address, resolved once. macOS resolves a .local name per connection and waits ~5 s for the AAAA
        answer that never comes (measured 2026-12-01: 5.0 s per request by name, 0.02 s by address): a DISARM must
        not wait for that."""
        if self._addr is None:
            import socket
            try:
                self._addr = socket.getaddrinfo(self.host, None, socket.AF_INET)[0][4][0]
            except OSError:
                self._addr = self.host
        return self._addr

    # ---- transport
    def _request(self, port: int, method: str, uri: str, body: bytes = b"", headers: dict | None = None,
                 auth: bool = True, body_sha: str | None = None, timeout: float | None = None, stream: bool = False):
        hdrs = dict(headers or {})
        if auth:
            if self.token is None:
                raise RobotError(0, "no token: run scripts/wifi_provision.py (or set OSTRBOT_ROBOT_CONFIG)")
            if self._boot_id is None:
                self._boot_id = self.status()["boot_id"]
            sha = body_sha or hashlib.sha256(body).hexdigest()
            counter = time.time_ns()
            msg = f"{self._boot_id}|{counter}|{method}|{uri}|{sha}".encode()
            hdrs["X-Ostr-Auth"] = f"{counter}:{hmac.new(self.token, msg, hashlib.sha256).hexdigest()}"
        if body and "Content-Type" not in hdrs:
            hdrs["Content-Type"] = "application/x-www-form-urlencoded"
        conn = http.client.HTTPConnection(self.addr, port, timeout=timeout or self.timeout)
        conn.request(method, uri, body=body, headers=hdrs)
        resp = conn.getresponse()
        if stream:
            return conn, resp
        data = resp.read()
        conn.close()
        try:
            payload = json.loads(data) if data else {}
        except ValueError:
            payload = data.decode(errors="replace")
        if resp.status == 401 and auth and self._boot_id is not None:
            self._boot_id = None   # the board rebooted: a new boot id; the caller may retry once
        if resp.status != 200:
            raise RobotError(resp.status, payload)
        return payload

    def _post(self, uri: str, fields: dict | None = None, port: int = CTL_PORT, timeout: float | None = None) -> dict:
        body = urlencode(fields or {}).encode()
        try:
            return self._request(port, "POST", uri, body, timeout=timeout)
        except RobotError as e:
            if e.status == 401 and self._boot_id is None:
                return self._request(port, "POST", uri, body, timeout=timeout)
            raise

    # ---- port 80
    def status(self) -> dict:
        st = self._request(CTL_PORT, "GET", "/status", auth=False)
        self._boot_id = st.get("boot_id", self._boot_id)
        return st

    def disarm(self, timeout: float = 1.0) -> dict:
        """No auth: the board takes it at its next loop pass (torque off within one control period of arriving)."""
        return self._request(CTL_PORT, "POST", "/disarm", auth=False, timeout=timeout)

    def run(self, kind: str, vx: float = 0.0, wz: float = 0.0, walk_s: float = 0.0, delay_s: float = 3.0,
            deadman_s: float = 0.0, nolog: bool = False, p: int | None = None, d: int | None = None,
            fb=None, gait=None, feet_fwd: float = 0.0, neck_back: float = 0.0) -> dict:
        """p, d: kind "pose" only, the servos' position-loop gains for that hold (None: the compiled ones).
        fb: kind "pose" only, an ostrbot.pose_fb.PoseFbParams: the standing feedback test on top of the hold.
        gait: kind "pose" only and not with fb, an ostrbot.pose_gait.PoseGaitParams: the stepping rhythm with foot
        placement on top of the hold.
        feet_fwd: kind "pose" only and not with gait, deg: both legs turned about the hips so the feet sit further
        forward under the trunk (+; hip pitch and ankle together, the CoM moves back ~0.95 mm/deg on v17).
        neck_back: kind "pose" only, deg: the neck pitch further back (+; the CoM moves back ~0.33 mm/deg on v17)."""
        fields = {"kind": kind, "vx": f"{vx:.4f}", "wz": f"{wz:.4f}", "walk_ms": int(walk_s * 1000),
                  "delay_ms": int(delay_s * 1000), "deadman_ms": int(deadman_s * 1000), "nolog": int(nolog)}
        if p or d:
            if kind != "pose":
                raise ValueError("p / d only with kind 'pose'")
            fields.update({k: int(v) for k, v in (("p", p), ("d", d)) if v})
        if fb is not None and fb.any():
            if kind != "pose":
                raise ValueError("fb only with kind 'pose'")
            if not fb.valid():
                raise ValueError(f"pose feedback out of range: {fb}")
            fields.update(fb.form_fields())
        if gait is not None and gait.any():
            if kind != "pose":
                raise ValueError("gait only with kind 'pose'")
            if fb is not None and fb.any():
                raise ValueError("gait and fb do not go together")
            if not gait.valid():
                raise ValueError(f"pose gait out of range: {gait}")
            fields.update(gait.form_fields())
        if feet_fwd:
            if kind != "pose" or (gait is not None and gait.any()) or not abs(feet_fwd) <= 10.0:
                raise ValueError("feet_fwd: kind 'pose' only, |deg| <= 10, not with gait")
            fields["feet_fwd"] = f"{feet_fwd:.2f}"
        if neck_back:
            if kind != "pose" or not abs(neck_back) <= 28.0:
                raise ValueError("neck_back: kind 'pose' only, |deg| <= 28")
            fields["neck_back"] = f"{neck_back:.2f}"
        return self._post("/run", fields)

    def walk(self, vx: float, wz: float = 0.0, walk_s: float = 3.0) -> dict:
        return self._post("/walk", {"vx": f"{vx:.4f}", "wz": f"{wz:.4f}", "walk_ms": int(walk_s * 1000)})

    def stop(self) -> dict:
        return self._post("/stop")

    def pose_adjust(self, neck_back: float, feet_fwd: float) -> dict:
        """A running POSE's neck_back / feet_fwd (deg, both absolute) changed while it holds; the board slews to them at
        10 deg/s. Refused (409) when no POSE runs; limits as Robot.run's (neck |28|, feet |10|). Firmware of 12-10 late."""
        if not (abs(neck_back) <= 28.0 and abs(feet_fwd) <= 10.0):
            raise ValueError("pose_adjust: neck |deg| <= 28, feet |deg| <= 10")
        return self._post("/pose_adjust", {"neck_back": f"{neck_back:.2f}", "feet_fwd": f"{feet_fwd:.2f}"})

    def keepalive(self) -> dict:
        return self._post("/keepalive")

    def clear_fault(self) -> dict:
        return self._post("/clear_fault")

    def imu_calibrate(self) -> dict:
        return self._post("/imu_calibrate")

    def stats_reset(self) -> dict:
        return self._post("/stats_reset")

    # ---- port 8080
    def logs(self) -> list[dict]:
        """The stored runs, newest first. Listing counts as the host having seen them: from now on the board may
        erase them for new runs (firmware/src/md_run_log.h)."""
        try:
            return self._request(BULK_PORT, "GET", "/logs", timeout=10)["runs"]
        except RobotError as e:
            if e.status == 401 and self._boot_id is None:
                return self._request(BULK_PORT, "GET", "/logs", timeout=10)["runs"]
            raise

    def log_data(self, seq: int) -> tuple[bytes, int, int]:
        """(frames, crc32, flags) of one run, CRC checked here; then acknowledged as downloaded."""
        uri = f"/logs/{seq}"
        for attempt in range(2):
            conn, resp = self._request(BULK_PORT, "GET", uri, timeout=30, stream=True)
            if resp.status == 401 and attempt == 0:
                resp.read()
                conn.close()
                self._boot_id = None
                continue
            break
        if resp.status != 200:
            data = resp.read()
            conn.close()
            raise RobotError(resp.status, data.decode(errors="replace"))
        length = int(resp.getheader("X-Run-Length"))
        crc = int(resp.getheader("X-Run-Crc32"))
        flags = int(resp.getheader("X-Run-Flags"))
        data = resp.read()
        conn.close()
        import zlib
        if len(data) != length or zlib.crc32(data) != crc:
            raise RobotError(0, f"run {seq}: {len(data)}/{length} bytes, CRC {zlib.crc32(data):08x} != {crc:08x}")
        self._post(f"/logs/{seq}/ack", port=BULK_PORT)
        return data, crc, flags

    def log_delete(self, seq: int) -> dict:
        return self._post(f"/logs/{seq}/delete", port=BULK_PORT)

    def ota(self, image: bytes, bench: bool = False, timeout: float = 120.0) -> dict:
        sha = hashlib.sha256(image).hexdigest()
        if self._boot_id is None:
            self.status()
        return self._request(BULK_PORT, "POST", "/ota", image, auth=True, body_sha=sha, timeout=timeout,
                             headers={"Content-Type": "application/octet-stream", "X-Ota-Sha256": sha,
                                      "X-Ota-Bench": "1" if bench else "0"})


def image_sha256(image: bytes) -> str:
    """The SHA-256 the board reports for its running image (esp_partition_get_sha256): the image's appended digest,
    i.e. the SHA-256 of everything before it. Checked against the .bin's own last 32 bytes."""
    body, tail = image[:-32], image[-32:]
    digest = hashlib.sha256(body).digest()
    if digest != tail:
        raise ValueError("this .bin has no appended SHA-256 (not an ESP32 app image?)")
    return digest.hex()
