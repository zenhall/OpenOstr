#!/usr/bin/env python3
"""microduck's ONNX policy -> robot v14's actor: the weights, normalizer baked into the ONNX, moved to v14's joints.

Input 61 (gyro 3, gravity 3, joint_pos 14, joint_vel 14, last action 14, twist 3, head 4, body 6) -> 42 (the same with v14's 11
joints, no head or body command). Output 14 -> 11. Knee, ankle and neck turn the other way on v14 (checked by what +0.1 rad does
to the foot and by their world axes), which goes into the weights, so everything downstream reads v14's own joints.

A removed input is held at 0, so its column folds into the bias: with obs_v14 and the same obs on microduck's layout (head joints
and their last actions and commands at 0), v14 output = sign * microduck output, to float rounding. tests/test_md_ft.py checks it.
Reads the ONNX with a small protobuf reader: no onnx package in the repo's .venv.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

# v14's actuator order: left 5, right 5, neck. v14 = SIGN * microduck, SLOT = microduck's joint index.
JOINTS = ["left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle",
          "right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee", "right_ankle", "neck_pitch"]
SLOT = np.array([0, 1, 2, 3, 4, 9, 10, 11, 12, 13, 5])
SIGN = np.array([1, 1, 1, -1, -1, 1, 1, 1, -1, -1, -1], dtype=np.float64)
OBS_MD = 61
EPS = 0.01                # rsl_rl's EmpiricalNormalization: (x - mean) / (std + eps)
# The source's normalizer count, about: 4096 envs x 24 steps x 3750 iterations. Big, so the statistics move slowly and the
# network keeps its input scale while it adapts.
NORMALIZER_COUNT = 4096 * 24 * 3750


def _varint(buf: bytes, i: int) -> tuple[int, int]:
    v = sh = 0
    while True:
        b = buf[i]
        i += 1
        v |= (b & 0x7F) << sh
        sh += 7
        if not b & 0x80:
            return v, i


def _fields(buf: bytes):
    i = 0
    while i < len(buf):
        tag, i = _varint(buf, i)
        f, w = tag >> 3, tag & 7
        if w == 0:
            v, i = _varint(buf, i)
        elif w == 1:
            v, i = buf[i:i + 8], i + 8
        elif w == 2:
            n, i = _varint(buf, i)
            v, i = buf[i:i + n], i + n
        elif w == 5:
            v, i = buf[i:i + 4], i + 4
        else:
            raise ValueError(f"protobuf wire type {w}")
        yield f, v


def read_onnx_tensors(path: Path) -> dict[str, np.ndarray]:
    """ModelProto.graph (7) -> GraphProto.initializer (5) -> TensorProto: dims 1, data_type 2, name 8, raw_data 9."""
    graph = next(v for f, v in _fields(Path(path).read_bytes()) if f == 7)
    out = {}
    for f, v in _fields(graph):
        if f != 5:
            continue
        dims, kind, name, raw = [], None, None, None
        for g, u in _fields(v):
            if g == 1:
                dims.append(u)
            elif g == 2:
                kind = u
            elif g == 8:
                name = u.decode()
            elif g == 9:
                raw = u
        out[name] = np.frombuffer(raw, dtype={1: np.float32, 11: np.float64}[kind]).reshape(dims).astype(np.float64)
    return out


def md_layout() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For v14's 42 inputs: microduck's index and the sign; and microduck's inputs that have no v14 counterpart."""
    idx = list(range(6))
    sign = [1.0] * 6
    for start in (6, 20, 34):
        idx += (start + SLOT).tolist()
        sign += SIGN.tolist()
    idx += [48, 49, 50]
    sign += [1.0, 1.0, 1.0]
    dropped = sorted(set(range(OBS_MD)) - set(idx))
    return np.array(idx), np.array(sign), np.array(dropped)


def actor_arrays(onnx_path: Path) -> dict[str, np.ndarray]:
    """rsl_rl MLPModel's arrays, without the distribution: obs_normalizer.*, mlp.{0,2,4,6}.*."""
    t = read_onnx_tensors(onnx_path)
    mean = t["obs_normalizer._mean"][0]
    denom = next(v for k, v in t.items() if k.startswith("onnx::Div"))[0]
    idx, sign, dropped = md_layout()
    w0, b0 = t["mlp.0.weight"], t["mlp.0.bias"]
    # normalized_old = sign * normalized_new with mean_new = sign * mean_old; a dropped input at 0 reads -mean/denom.
    b_new = b0 + w0[:, dropped] @ (-mean[dropped] / denom[dropped])
    w_new = w0[:, idx] * sign
    std = denom[idx] - EPS
    out = {"obs_normalizer._mean": (mean[idx] * sign)[None], "obs_normalizer._var": (std ** 2)[None], "obs_normalizer._std": std[None],
           "mlp.0.weight": w_new, "mlp.0.bias": b_new}
    for k in ("mlp.2.weight", "mlp.2.bias", "mlp.4.weight", "mlp.4.bias"):
        out[k] = t[k]
    out["mlp.6.weight"] = t["mlp.6.weight"][SLOT] * SIGN[:, None]
    out["mlp.6.bias"] = t["mlp.6.bias"][SLOT] * SIGN
    return out


def forward(a: dict[str, np.ndarray], obs: np.ndarray) -> np.ndarray:
    """The MLP by hand, to check against onnxruntime."""
    elu = lambda x: np.where(x > 0, x, np.exp(np.minimum(x, 0.0)) - 1.0)  # noqa: E731
    x = (obs - a["obs_normalizer._mean"]) / (a["obs_normalizer._std"] + EPS)
    for k in (0, 2, 4):
        x = elu(x @ a[f"mlp.{k}.weight"].T + a[f"mlp.{k}.bias"])
    return x @ a["mlp.6.weight"].T + a["mlp.6.bias"]


def actor_state_dict(onnx_path: Path, init_std: float):
    import torch
    sd = {k: torch.as_tensor(v, dtype=torch.float32) for k, v in actor_arrays(onnx_path).items()}
    sd["obs_normalizer.count"] = torch.tensor(NORMALIZER_COUNT, dtype=torch.long)
    sd["distribution.std_param"] = torch.full((len(JOINTS),), float(init_std))
    return sd


def check(onnx_path: Path, n: int = 256, seed: int = 0) -> float:
    """Largest difference between this actor and the ONNX on random observations, rad."""
    import onnxruntime as ort
    rng = np.random.default_rng(seed)
    a = actor_arrays(onnx_path)
    s = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    idx, sign, _ = md_layout()
    worst = 0.0
    for _ in range(n):
        o42 = rng.normal(0.0, 0.5, 42)
        o61 = np.zeros(OBS_MD)
        o61[idx] = o42 * sign
        out = s.run(None, {"obs": o61[None].astype(np.float32)})[0][0]
        worst = max(worst, float(np.max(np.abs(forward(a, o42) - SIGN * out[SLOT]))))
    return worst


if __name__ == "__main__":
    print(f"max difference on random observations: {check(Path(sys.argv[1])):.3g} rad")
