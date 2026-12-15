"""The md policy (ostrbot/md_policy.py) as the ESP32-S3 runs it (env biped_onboard, firmware/src/md_onboard.*).

Why this format: the actor is 42 -> 512 -> 256 -> 128 -> 11 (ELU), ~188k weights, 751 KB as float32. The board has
8 MB PSRAM in the standalone build (IMU moved to GPIO39-42). Keep the compact weights at ~1.3 bytes each
so they can still fit in internal RAM; otherwise the firmware uses PSRAM, then flash. Board timing must be measured.

- the observation normalizer is folded into the first layer: W0' = W0 / (std + eps), b0' = b0 - W0' @ mean;
- layers 0, 2 and 3 are IEEE half floats (fp16; values below fp16's normal range are flushed to 0, which the
  firmware's branch-free decoder needs);
- layer 1 (512 -> 256, 70 % of the weights) is int8 with one float scale per output row, rounded with GPTQ
  (Frantar et al. 2022): each input column's rounding error is pushed onto the columns not yet rounded, weighted by
  the inverse covariance of that layer's input over calibration observations (robot logs + random ones). Plain
  rounding costs up to ~0.8 deg of joint target on held-out robot logs; GPTQ ~0.3 deg max, ~0.05 deg p99.

`OnboardNet.__call__` is the reference forward of exactly those numbers (float64 on the dequantized weights): the
firmware's native test compares the C++ forward with it, and `quant_report` compares it with MdPolicy.
"""

from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ostrbot.md_policy import EPS, OBS_DIM, MdPolicy, _elu

N_JOINTS = 11
FP16_MIN_NORMAL = 2.0 ** -14


def policy_id(path: Path) -> int:
    """What identifies a policy file between the Mac and the board: the first 4 bytes of its sha256, little-endian."""
    return int.from_bytes(hashlib.sha256(Path(path).read_bytes()).digest()[:4], "little")


def fp16_bits(w: np.ndarray) -> np.ndarray:
    """float -> fp16 bit patterns, subnormals flushed to (signed) zero."""
    h = np.asarray(w, dtype=np.float64).astype(np.float16)
    if not np.all(np.isfinite(h)):
        raise ValueError("a weight does not fit in fp16")
    h[np.abs(h.astype(np.float64)) < FP16_MIN_NORMAL] = 0.0
    return h.view(np.uint16)


def fp16_value(bits: np.ndarray) -> np.ndarray:
    """The firmware's decoder (md_onboard.cpp HalfToFloat): normals and zero only."""
    b = np.asarray(bits, dtype=np.uint32)
    em = b & 0x7FFF
    out = ((b & 0x8000) << 16) | np.where(em != 0, (em << 13) + 0x38000000, 0)
    return out.astype(np.uint32).view(np.float32).astype(np.float64)


@dataclass
class Layer:
    kind: str                 # "f16" or "i8"
    w: np.ndarray             # f16: uint16 bits [out, in]; i8: int8 [out, in]
    b: np.ndarray             # float32 [out]
    scale: np.ndarray | None = None   # i8: float32 [out]

    @property
    def shape(self) -> tuple[int, int]:
        return self.w.shape

    def weights(self) -> np.ndarray:
        """Dequantized, float64."""
        if self.kind == "f16":
            return fp16_value(self.w)
        return self.w.astype(np.float64) * self.scale.astype(np.float64)[:, None]

    @property
    def nbytes(self) -> int:
        return self.w.nbytes + self.b.nbytes + (0 if self.scale is None else self.scale.nbytes)


@dataclass
class OnboardNet:
    layers: list[Layer]
    policy_id: int
    meta: dict
    source: str = ""
    info: dict = field(default_factory=dict)

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        """obs [42] or [n, 42] (raw, not normalized) -> action [11] or [n, 11]."""
        x = np.atleast_2d(np.asarray(obs, dtype=np.float64)).T
        for i, layer in enumerate(self.layers):
            x = layer.weights() @ x + layer.b.astype(np.float64)[:, None]
            if i < len(self.layers) - 1:
                x = _elu(x)
        out = x.T
        return out[0] if np.ndim(obs) == 1 else out

    @property
    def nbytes(self) -> int:
        return sum(l.nbytes for l in self.layers)


def folded_layers(policy: MdPolicy) -> list[tuple[np.ndarray, np.ndarray]]:
    """The policy's layers with the normalizer folded into the first: same output on raw observations."""
    w0, b0 = policy.layers[0]
    s = 1.0 / (policy.std + EPS)
    w0f = w0 * s[None, :]
    return [(w0f, b0 - w0f @ policy.mean)] + [(np.asarray(w), np.asarray(b)) for w, b in policy.layers[1:]]


def _gptq_int8(w: np.ndarray, x_in: np.ndarray, damp: float = 0.01) -> tuple[np.ndarray, np.ndarray]:
    """int8 per output row, GPTQ rounding against the layer's inputs `x_in` [n, in]. Returns (q int8, scale)."""
    W = np.array(w, dtype=np.float64)
    scale = np.abs(W).max(axis=1) / 127.0
    scale[scale == 0.0] = 1.0
    H = x_in.T @ x_in / len(x_in)
    H += damp * np.mean(np.diag(H)) * np.eye(H.shape[0])
    U = np.linalg.cholesky(np.linalg.inv(H)).T   # upper factor of H^-1
    Q = np.zeros(W.shape, dtype=np.int8)
    for j in range(W.shape[1]):
        q = np.clip(np.round(W[:, j] / scale), -127, 127)
        Q[:, j] = q
        err = (W[:, j] - q * scale) / U[j, j]
        W[:, j + 1:] -= np.outer(err, U[j, j + 1:])
    return Q, scale.astype(np.float32)


def quantize(policy_path: Path, calib_obs: np.ndarray | None = None, gptq: bool = True, seed: int = 0) -> OnboardNet:
    """policy_N.npz -> the board's format. `calib_obs` [n, 42]: realistic observations for GPTQ (robot logs);
    an equal number of random ones (the normalizer's mean +- std) is always added."""
    policy = MdPolicy(Path(policy_path))
    folded = folded_layers(policy)
    if [w.shape for w, _ in folded] != [(512, OBS_DIM), (256, 512), (128, 256), (N_JOINTS, 128)]:
        raise ValueError(f"unexpected network shape {[w.shape for w, _ in folded]}")
    rng = np.random.default_rng(seed)
    n_rand = max(2000, 0 if calib_obs is None else len(calib_obs))
    rand = policy.mean + policy.std * rng.standard_normal((n_rand, OBS_DIM))
    calib = rand if calib_obs is None or len(calib_obs) == 0 else np.vstack([calib_obs, rand])

    layers = [Layer("f16", fp16_bits(folded[0][0]), folded[0][1].astype(np.float32))]
    x1 = _elu(calib @ layers[0].weights().T + layers[0].b.astype(np.float64))   # layer 1's input, as the board has it
    w1, b1 = folded[1]
    if gptq:
        q1, s1 = _gptq_int8(w1, x1)
    else:
        s1 = (np.abs(w1).max(axis=1) / 127.0).astype(np.float32)
        q1 = np.clip(np.round(w1 / s1.astype(np.float64)[:, None]), -127, 127).astype(np.int8)
    layers.append(Layer("i8", q1, b1.astype(np.float32), s1))
    for w, b in folded[2:]:
        layers.append(Layer("f16", fp16_bits(w), b.astype(np.float32)))
    meta = dict(policy.meta)
    return OnboardNet(layers, policy_id(policy_path), meta, source=str(policy_path),
                      info={"gptq": gptq, "calib_logged": 0 if calib_obs is None else len(calib_obs), "calib_random": n_rand})


# ------------------------------------------------------------ observations from robot logs

def log_observations(path: Path, meta: dict) -> np.ndarray:
    """The observations a run_md.py walk log's policy saw, rebuilt from its columns (gravity from roll/pitch_seen,
    joint speed from successive q over dt_ms, last action from the previous row's a_). Matches the logged action to
    ~0.002 rad (the log rounds q to 0.01 deg and a to 0.001)."""
    names, d0 = meta["joints"], np.asarray(meta["default_pose"])
    rows = list(csv.DictReader(open(path)))
    if not rows or f"a_{names[0]}" not in rows[0]:
        return np.zeros((0, OBS_DIM))
    out, q_prev, a_prev = [], None, np.zeros(len(names))
    for r in rows:
        q = np.radians([float(r[f"q_{n}"]) for n in names])
        dt = float(r["dt_ms"]) / 1e3 or 0.02
        qd = np.zeros(len(names)) if q_prev is None else (q - q_prev) / dt
        q_prev = q
        roll, pitch = np.radians(float(r["roll_seen_deg"])), np.radians(float(r["pitch_seen_deg"]))
        g = np.array([np.tan(pitch), -np.tan(roll), -1.0])
        g /= np.linalg.norm(g)
        gyro = [float(r[f"gyro_{k}"]) for k in "xyz"]
        cmd = [float(r[k]) for k in ("vx", "vy", "wz")]
        out.append(np.concatenate([gyro, g, q - d0, qd, a_prev, cmd]))
        a_prev = np.array([float(r[f"a_{n}"]) for n in names])
    return np.array(out)


def _policy_batch(policy: MdPolicy, X: np.ndarray) -> np.ndarray:
    """MdPolicy on every row of X at once (one call per row wakes every BLAS thread: minutes for a few thousand)."""
    x = ((np.asarray(X, dtype=np.float64) - policy.mean) / (policy.std + EPS)).T
    for w, b in policy.layers[:-1]:
        x = _elu(w @ x + b[:, None])
    w, b = policy.layers[-1]
    return (w @ x + b[:, None]).T


def quant_report(net: OnboardNet, policy: MdPolicy, sets: dict[str, np.ndarray]) -> dict:
    """Joint-target error of the board's net against the float policy, deg (action_scale applied)."""
    scale = float(policy.meta["action_scale"])
    out = {}
    for name, X in sets.items():
        if len(X) == 0:
            continue
        ref = _policy_batch(policy, X)
        err = np.degrees(np.abs(net(X) - ref) * scale)
        out[name] = {"n": int(len(X)), "max_deg": float(err.max()), "p99_deg": float(np.percentile(err, 99)),
                     "rms_deg": float(np.sqrt((err ** 2).mean()))}
    return out


# ------------------------------------------------------------ the generated header

def _c_array(ctype: str, name: str, values, per_line: int = 16, fmt=str) -> str:
    vals = [fmt(v) for v in np.asarray(values).ravel()]
    lines = [", ".join(vals[i:i + per_line]) for i in range(0, len(vals), per_line)]
    return f"alignas(4) static const {ctype} {name}[{len(vals)}] = {{\n  " + ",\n  ".join(lines) + "\n};\n"


def _f32(v) -> str:
    v = float(np.float32(v))
    return repr(v) + "f" if np.isfinite(v) else "0.0f"


def _weights_block(net: OnboardNet, ns: str) -> list[str]:
    parts = [f"namespace {ns} {{", ""]
    for i, layer in enumerate(net.layers):
        if layer.kind == "f16":
            parts.append(_c_array("uint16_t", f"kW{i}", layer.w, 16, lambda v: f"0x{int(v):04X}"))
        else:
            parts.append(_c_array("int8_t", f"kW{i}", layer.w, 32, lambda v: str(int(v))))
            parts.append(_c_array("float", f"kS{i}", layer.scale, 8, _f32))
        parts.append(_c_array("float", f"kB{i}", layer.b, 8, _f32))
    parts += [f"}}  // namespace {ns}", ""]
    return parts


def _net_function(net: OnboardNet, ns: str, fn: str) -> list[str]:
    meta = net.meta
    layer_inits = []
    for i, layer in enumerate(net.layers):
        out_dim, in_dim = layer.shape
        kind = "ostr::MdLayerKind::kF16" if layer.kind == "f16" else "ostr::MdLayerKind::kI8"
        scale = f"{ns}::kS{i}" if layer.kind == "i8" else "nullptr"
        layer_inits.append(f"    {{{kind}, {in_dim}, {out_dim}, {ns}::kW{i}, {scale}, {ns}::kB{i}}}")
    default = ", ".join(_f32(v) for v in meta["default_pose"])
    return [
        f"// {net.source}",
        f"inline const ostr::MdNet& {fn}() {{",
        "  static const ostr::MdNet net = {",
        "    {",
        ",\n".join(layer_inits),
        "    },",
        f"    0x{net.policy_id:08X}u,",
        f"    {{{default}}},",
        f"    {_f32(meta['action_scale'])},",
        "  };",
        "  return net;",
        "}",
        "",
    ]


def render_header(net: OnboardNet) -> str:
    """md_policy_weights.h: one policy as MdPolicyNet() (the single-policy builds and the native parity test)."""
    parts = [
        "// GENERATED by scripts/export_md_onboard.py from",
        f"//   {net.source}",
        f"// policy id 0x{net.policy_id:08X} (sha256[:4] of that file). Do not edit; regenerate.",
        "// Layers: fp16 (normalizer folded in), int8 per-row (GPTQ), fp16, fp16 (ostrbot/md_onboard.py).",
        "// Included once, by the translation unit that runs the on-board policy (firmware/biped/main.cpp,",
        "// the native parity test).",
        "",
        "#pragma once",
        "",
        "#include <stdint.h>",
        "",
        '#include "md_onboard.h"',
        "",
    ]
    parts += _weights_block(net, "md_weights")
    parts += ["// The net and what MdController needs from the policy's meta."]
    parts += _net_function(net, "md_weights", "MdPolicyNet")
    return "\n".join(parts)


ROLES = ("A", "B", "C")   # A walk, B get up from prone (velstand), C fallen -> prone (toprone); firmware md_modes.h MdRole


def render_policies_header(nets: dict) -> str:
    """md_policies.h: every role's net (`nets`: role -> OnboardNet, A required) as MdPolicyNetA/B/C() and
    MdOnboardNet(role) (nullptr for a role not built in). MdPolicyNet() stays A: the USB host's BIPED_POLICY_SETUP
    and the BOOT run use it."""
    if "A" not in nets:
        raise ValueError("policy A (walking) is required")
    parts = [
        "// GENERATED by scripts/export_md_onboard.py. Do not edit; regenerate.",
        "// Layers: fp16 (normalizer folded in), int8 per-row (GPTQ), fp16, fp16 (ostrbot/md_onboard.py).",
    ]
    for role in ROLES:
        if role in nets:
            parts.append(f"//   {role}: 0x{nets[role].policy_id:08X} {nets[role].source}")
    parts += ["", "#pragma once", "", "#include <stdint.h>", "", '#include "md_onboard.h"', ""]
    for role in ROLES:
        if role in nets:
            parts += _weights_block(nets[role], f"md_weights_{role.lower()}")
            parts += _net_function(nets[role], f"md_weights_{role.lower()}", f"MdPolicyNet{role}")
    parts += ["inline const ostr::MdNet& MdPolicyNet() { return MdPolicyNetA(); }", "",
              "// role: 1 A, 2 B, 3 C (ostrbot/protocol.py PolicyRole).",
              "inline const ostr::MdNet* MdOnboardNet(uint8_t role) {",
              "  switch (role) {"]
    for k, role in enumerate(ROLES, start=1):
        parts.append(f"    case {k}: return {'&MdPolicyNet' + role + '()' if role in nets else 'nullptr'};")
    parts += ["    default: return nullptr;", "  }", "}", ""]
    return "\n".join(parts)


def write_header(net: OnboardNet, path: Path, report: dict | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_header(net))
    side = {"source": net.source, "policy_id": f"0x{net.policy_id:08X}", "bytes": net.nbytes,
            "joints": net.meta["joints"], "servo": net.meta.get("servo"), "info": net.info, "quant_error": report or {}}
    path.with_suffix(".json").write_text(json.dumps(side, indent=2, ensure_ascii=False) + "\n")


def write_policies_header(nets: dict, path: Path, reports: dict | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_policies_header(nets))
    side = {role: {"source": n.source, "policy_id": f"0x{n.policy_id:08X}", "bytes": n.nbytes,
                   "task": n.meta.get("task"), "default_pose": list(map(float, n.meta["default_pose"])),
                   "servo": n.meta.get("servo"), "info": n.info, "quant_error": (reports or {}).get(role, {})}
            for role, n in nets.items()}
    path.with_suffix(".json").write_text(json.dumps(side, indent=2, ensure_ascii=False) + "\n")


def check_compatible(policies: dict) -> None:
    """The roles share the joint order, control period, action scale and servo gains (ARM sets the gains once per
    run; switching policies must not need a re-ARM). Default poses may differ."""
    ref_role, ref = next(iter(policies.items()))
    for role, pol in policies.items():
        for key in ("joints", "control_dt", "action_scale", "servo"):
            if pol.meta.get(key) != ref.meta.get(key):
                raise ValueError(f"policy {role} {key} {pol.meta.get(key)} differs from {ref_role}'s {ref.meta.get(key)}")
