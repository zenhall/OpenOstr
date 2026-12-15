"""Build the training model of our 10-DOF biped from its Fusion 360 export.

The export is ACDC4Robot 1.1.1's MJCF (Fusion -> MJCF): geometry, joint frames and
Fusion's mass properties, and by design nothing else -- no floating base, actuator,
sensor or collision (its docs/MJCF_EXPORT.md). This script compiles the export with
MuJoCo and writes `model_dir` from the compiled frames:

- the trunk is re-expressed x-forward / y-left / z-up (from `cad.up` and
  `cad.forward`) and gets a freejoint, as BipedWalkEnv's heading and gravity terms
  assume;
- bodies are named after their part, without Fusion's version and occurrence
  suffixes; a servo housing after the joint it drives;
- masses come from each mesh's volume at `printed_density` (Fusion had given every
  part its default steel), `servo_mass` for housings, or `part_mass` once weighed;
  `group_mass` for a sub-assembly weighed as one piece (shared out by volume);
  inertia scales with the mass, each part being one uniform solid;
- electronics missing from the CAD can be one placeholder box on the trunk (`electronics`;
  null since export v7 put the circuit board in the CAD);
- joints without Fusion limits get `joint_range`;
- only the feet collide: a thin box under the flat bottom of each foot mesh, plus
  the `left_foot`/`right_foot` sites BipedWalkEnv reads; with `cad.sole_edges` the
  listed edges are rounded instead (flat in the middle, the last `width` curving up
  `rise` at the edge, as Open Duck Mini's soles): the box shrinks by `width` on those
  sides and a cylinder tangent to the sole plane runs along each one, the whole sole
  `pad` lower than the mesh's (a pad glued under the foot makes the leg that much longer);
  `cad.sole_pad` is the other way to round it: a glue-on pad whose bottom is flat over
  `flat` of its length and width and curves up `rise` at the rim (an elliptical arc,
  tangent to the flat), one convex mesh per foot, its STL written next to the others;
  `cad.sole_mesh` glues a sole designed in CAD instead (an STL for the right foot, its
  glue face against the foot's sole, `inner` towards the body; the left foot gets the
  mirror image), with the mass and inertia of the real, possibly hollow, mesh;
- each right-leg joint's sign is set so that q_R = -q_L is the mirror image of the
  left leg, which BipedWalkEnv's symmetry term assumes.

fusion/OstrBotExport writes the same layout with more in it (`cad.layout: ostrbot`): a
link is one top-level occurrence, and the other visible parts of it are bodies welded
under its first one. Then a part's mass goes by its own component's name (a servo inside
the thigh is a `servo_part`), bodies are named after their link (the link's joint) plus
the part, `cad.joints` maps our joint names to the export's (`Revolute N`), the export's
joints in `cad.locked` are welded at the export pose (q = 0), and `cad.exclude` drops
welded parts, as scripts/preview_cad_export.py does. `cad.sole: plane` makes the foot's
collision box from the flat of the foot mesh's own bottom, tilted as the CAD has it.
`cad.extra_joints` keeps joints that are not the legs' (robot v13's neck pitch): after
the ten leg joints in joint and actuator order, the same servo class, signed so that
+q turns about `axis` (robot frame), STAND at q = 0 (the export pose).

    python scripts/build_biped_from_cad.py [--config configs/biped10.yaml]
    python scripts/build_biped_from_cad.py --config configs/robot15.yaml   # robot v13
    python scripts/build_biped_from_cad.py --config configs/robot15_neck.yaml   # + neck pitch
    python scripts/build_biped_from_cad.py --set model_dir=models/biped10_rocker \
        --set "cad.sole_edges={width: 0.0165, rise: 0.005, pad: 0.006, sides: [inner, outer]}"
    python scripts/build_biped_from_cad.py --set model_dir=models/biped10_pad \
        --set "cad.sole_pad={flat: 0.8, rise: 0.005, pad: 0.006}"
"""

from __future__ import annotations

import argparse
import re
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[1]
LEG = ["hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle"]
JOINTS = [f"{side}_{j}" for side in ("left", "right") for j in LEG]
LINK = {"hip_yaw": "hip_yaw", "hip_roll": "hip_roll", "hip_pitch": "thigh", "knee": "shank", "ankle": "foot"}


def unit(s: str) -> np.ndarray:
    v = np.zeros(3)
    v["xyz".index(s[-1])] = -1.0 if s.startswith("-") else 1.0
    return v


def part(name: str) -> str:
    """'R_thigh-v2_1__ostr-leg3-v4Mirror_1' -> 'R_thigh': occurrence path, version and instance dropped."""
    return re.sub(r"(-v\d+)?_\d+$", "", name.split("__")[0])


def component(body: str) -> str:
    """'...__left-hip-pitch-v3Mirror_1' -> 'left-hip-pitch': the part's own component (OstrBotExport)."""
    seg = re.sub(r"_\d+$", "", body.split("__")[-1])
    return re.sub(r"-v\d+.*$", "", seg).strip("-")


def link_of(body: str) -> str:
    """The top-level occurrence (OstrBotExport's link) a body belongs to."""
    return component(body.split("__")[0])


def quat(R: np.ndarray) -> np.ndarray:
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(R, dtype=np.float64).flatten())
    return q


def qmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    q = np.zeros(4)
    mujoco.mju_mulQuat(q, a, b)
    return q


def fmt(v) -> str:
    return " ".join(f"{x:.9g}" for x in np.asarray(v, dtype=float).ravel())


def mesh_world(m: mujoco.MjModel, d: mujoco.MjData, b: int) -> np.ndarray:
    """Vertices of body b's meshes in world coordinates."""
    out = []
    for g in np.flatnonzero(m.geom_bodyid == b):
        k = m.geom_dataid[g]
        v = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]]
        out.append(v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g])
    return np.vstack(out)


def mesh_triangles_world(m: mujoco.MjModel, d: mujoco.MjData, b: int) -> np.ndarray:
    """Triangles (n, 3, 3) of body b's meshes in world coordinates."""
    out = []
    for g in np.flatnonzero(m.geom_bodyid == b):
        k = m.geom_dataid[g]
        v = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]]
        f = m.mesh_face[m.mesh_faceadr[k]:m.mesh_faceadr[k] + m.mesh_facenum[k]]
        out.append((v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g])[f])
    return np.vstack(out)


def exclude_parts(root: ET.Element, names: list[str]) -> None:
    """Drop welded parts (bodies with neither a joint nor other parts under them) and their meshes."""
    parent = {ch: p for p in root.iter() for ch in p}
    asset = root.find("asset")
    for name in names:
        el = next((b for b in root.iter("body") if b.get("name") == name), None)
        if el is None:
            raise SystemExit(f"exclude: no body {name} in the export")
        if el.find("body") is not None or el.find("joint") is not None:
            raise SystemExit(f"exclude: {name} carries a joint or other parts; only a welded part can go")
        parent[el].remove(el)
        asset.remove(next(e for e in asset.findall("mesh") if e.get("name") == name))


def borrow_parts(root: ET.Element, items: list[dict]) -> None:
    """cad.borrow: copy welded parts (a body with its mesh, no joint, no children) from another export into this one, under the
    body `into`. For a part hidden in this export whose place hasn't changed (robot v15, 2026-11-30: the battery was hidden in
    the export; v14's battery, same base-link frame, is put back). The mesh keeps its absolute path; its mass goes by
    part_mass / servo_mass / printed_density like any other part."""
    asset = root.find("asset")
    for it in items:
        other = Path(it["export"]) if Path(it["export"]).is_absolute() else REPO / it["export"]
        src = ET.parse(other).getroot()
        el = next((b for b in src.iter("body") if b.get("name") == it["body"]), None)
        if el is None:
            raise SystemExit(f"borrow: no body {it['body']} in {other}")
        if el.find("body") is not None or el.find("joint") is not None:
            raise SystemExit(f"borrow: {it['body']} carries a joint or other parts; only a welded part can be borrowed")
        into = next((b for b in root.iter("body") if b.get("name") == it["into"]), None)
        if into is None:
            raise SystemExit(f"borrow: no body {it['into']} in the export to put {it['body']} under")
        if any(b.get("name") == it["body"] for b in root.iter("body")):
            raise SystemExit(f"borrow: the export already has a body {it['body']}")
        meshes = {g.get("mesh") for g in el.iter("geom") if g.get("mesh")}
        meshdir = other.parent / (src.find("compiler").get("meshdir") or "") if src.find("compiler") is not None else other.parent
        for e in src.find("asset").findall("mesh"):
            if e.get("name") in meshes:
                e = ET.fromstring(ET.tostring(e))
                e.set("file", str((meshdir / e.get("file")).resolve()))
                asset.append(e)
        into.append(ET.fromstring(ET.tostring(el)))


def mesh_volume(m: mujoco.MjModel, b: int) -> float:
    vol = 0.0
    for g in np.flatnonzero(m.geom_bodyid == b):
        k = m.geom_dataid[g]
        v = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]]
        f = m.mesh_face[m.mesh_faceadr[k]:m.mesh_faceadr[k] + m.mesh_facenum[k]]
        vol += abs(np.einsum("ij,ij->i", v[f[:, 0]], np.cross(v[f[:, 1]], v[f[:, 2]])).sum()) / 6
    return vol


def balanced_stand(m: mujoco.MjModel, guess=None) -> np.ndarray:
    """Left-leg STAND closest to the zero pose (or to `guess`, hip_pitch / knee / ankle in
    rad) with the trunk level, the soles flat and the whole-body COM over the soles'
    centre along x.

    Two conditions on hip_pitch / knee / ankle: the minimum-norm solution, by
    Gauss-Newton on the pseudo-inverse. The other joints stay at zero.

    A leg reaches that height with its knee on either side of the hip-ankle line. With
    `guess` (deg; cad.stand_guess) the STAND is the other one: started from the guess, a
    third condition holds the soles at the first solution's height, so the gait's crouch
    (height_offset) means the same in both (robot v13 with its knees pointing back like
    microduck's, the user's choice 2026-11-03).
    """
    d = mujoco.MjData(m)
    names = [m.joint(j).name for j in range(1, m.njnt)]
    pitch = ("hip_pitch", "knee", "ankle")
    li = [7 + names.index(f"left_{j}") for j in pitch]
    ri = [7 + names.index(f"right_{j}") for j in pitch]
    feet = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"{s}_foot_collision") for s in ("left", "right")]

    def resid(th: np.ndarray, sole_z0: float | None = None) -> np.ndarray:
        d.qpos[:] = m.qpos0
        d.qpos[li], d.qpos[ri] = th, -th
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        z = d.geom_xmat[feet[0]].reshape(3, 3)[:, 2]
        sole_x = np.mean([d.geom_xpos[f][0] for f in feet])
        out = [(d.subtree_com[1][0] - sole_x) / 0.02, np.arctan2(z[0], z[2])]  # 20mm ~ 1rad
        if sole_z0 is not None:
            out.append((np.mean([d.geom_xpos[f][2] for f in feet]) - sole_z0) / 0.02)
        return np.array(out)

    th = np.zeros(3)
    for _ in range(30):
        r = resid(th)
        J = np.column_stack([(resid(th + e) - r) / 1e-6 for e in np.eye(3) * 1e-6])
        th = np.linalg.pinv(J) @ (J @ th - r)
    r = resid(th)
    if guess is not None:
        resid(th)
        sole_z0 = float(np.mean([d.geom_xpos[f][2] for f in feet]))
        th = np.radians(np.asarray(guess, dtype=float))
        for _ in range(30):
            r = resid(th, sole_z0)
            J = np.column_stack([(resid(th + e, sole_z0) - r) / 1e-6 for e in np.eye(3) * 1e-6])
            th = th - np.linalg.solve(J, r)
        r = resid(th, sole_z0)
        if abs(r[2]) * 0.02 > 1e-4:
            raise SystemExit(f"no balanced stand at the same height from {guess} (residual {r})")
    if abs(r[0]) * 0.02 > 1e-4 or abs(r[1]) > 1e-3:
        raise SystemExit(f"no balanced stand found (residual {r})")
    full = np.zeros(len(LEG))
    full[[LEG.index(j) for j in pitch]] = th
    print(f"balanced STAND, left leg (deg): {dict(zip(LEG, np.round(np.degrees(full), 1)))}")
    return full


def sole_geoms(f: dict, edges: dict | None) -> tuple[dict, dict, list]:
    """The flat box, the rounded-edge cylinders and the sole site of one foot, foot body frame.

    Box axes are robot forward / left / up (f["box_R"]). An edge rounded over `width`
    rising `rise` is a circular arc of radius (width^2 + rise^2) / (2 rise), tangent to
    the sole plane where the flat part ends: a cylinder of that radius along the whole
    edge, so the sole is that profile extruded and the other edges stay square. `pad`
    (default 0) lowers all of it, and the site, below the mesh's sole.
    """
    hx, hy, hz = f["size"]
    R = np.array(f["box_R"])
    if not edges:
        return {"size": f["size"], "pos": f["pos"]}, {}, f["site"]
    w, rise, pad = float(edges["width"]), float(edges["rise"]), float(edges.get("pad", 0.0))
    if not 0 < w < min(hx, hy) or rise <= 0:
        raise SystemExit(f"sole_edges: need 0 < width < {min(hx, hy) * 1000:.1f} mm and rise > 0")
    r = (w**2 + rise**2) / (2 * rise)
    lo, hi = np.array([-hx, -hy]), np.array([hx, hy])
    outer = 1 if f["side"] == "left" else -1          # +y is the left foot's outside
    where = {"toe": (0, 1), "heel": (0, -1), "outer": (1, outer), "inner": (1, -outer)}
    sides = list(edges["sides"])
    unknown = set(sides) - set(where)
    if unknown:
        raise SystemExit(f"sole_edges.sides: unknown {sorted(unknown)}, use {sorted(where)}")
    flat_lo, flat_hi = lo.copy(), hi.copy()
    for name in sides:
        axis, sgn = where[name]
        if sgn > 0:
            flat_hi[axis] -= w
        else:
            flat_lo[axis] += w
    down = R @ np.array([0.0, 0.0, -pad])
    origin = np.asarray(f["pos"]) + down
    box = {"size": [*((flat_hi - flat_lo) / 2), hz],
           "pos": list(origin + R @ np.r_[(flat_lo + flat_hi) / 2, 0.0])}
    cyls = {}
    for name in sides:
        axis, sgn = where[name]
        other = 1 - axis
        e = np.zeros(3)
        e[axis] = (hi[axis] - w) if sgn > 0 else (lo[axis] + w)
        e[2] = -hz + r                                # axis height above the box centre
        a, b = e.copy(), e.copy()
        a[other], b[other] = lo[other], hi[other]
        cyls[name] = (origin + R @ a, origin + R @ b, r)
    return box, cyls, list(np.asarray(f["site"]) + down)


def sole_pad_mesh(length: float, width: float, flat: float, rise: float, pad: float,
                  n: int = 12) -> tuple[np.ndarray, list[tuple[int, int, int]]]:
    """Vertices (m) and outward triangles of a glue-on pad, origin at the middle of its bottom.

    The bottom is flat over `flat` of the length and the width; outside that each
    direction rises along a quarter ellipse, tangent to the flat, to `rise` at the rim
    (z = max of the two, which is convex). The top is flat at `pad`, so the rim is
    `pad - rise` thick.
    """
    if not (0 < flat < 1 and 0 < rise < pad):
        raise SystemExit("sole_pad: need 0 < flat < 1 and 0 < rise < pad")
    phi = np.linspace(0.0, np.pi / 2, n + 1)

    def axis(half: float) -> tuple[np.ndarray, np.ndarray]:
        f, a = flat * half, (1 - flat) * half
        u = f + a * np.sin(phi)
        z = rise * (1 - np.cos(phi))
        return np.r_[-u[::-1], u], np.r_[z[::-1], z]

    xs, zx = axis(length / 2)
    ys, zy = axis(width / 2)
    nx, ny = len(xs), len(ys)
    V = [(x, y, max(a, b)) for x, a in zip(xs, zx) for y, b in zip(ys, zy)]
    idx = lambda i, j: i * ny + j
    T = []
    for i in range(nx - 1):                           # bottom, normals down
        for j in range(ny - 1):
            a, b, c, d = idx(i, j), idx(i + 1, j), idx(i + 1, j + 1), idx(i, j + 1)
            T += [(a, c, b), (a, d, c)]
    top0 = len(V)
    ring = ([idx(i, 0) for i in range(nx)] + [idx(nx - 1, j) for j in range(1, ny)]
            + [idx(i, ny - 1) for i in range(nx - 2, -1, -1)] + [idx(0, j) for j in range(ny - 2, 0, -1)])
    V += [(V[k][0], V[k][1], pad) for k in ring]      # the rim, lifted to the top
    for k in range(len(ring)):                        # walls
        a, b = ring[k], ring[(k + 1) % len(ring)]
        ta, tb = top0 + k, top0 + (k + 1) % len(ring)
        T += [(a, b, tb), (a, tb, ta)]
    centre = len(V)
    V.append((0.0, 0.0, pad))
    for k in range(len(ring)):                        # top, normals up
        T.append((centre, top0 + k, top0 + (k + 1) % len(ring)))
    return np.array(V), T


def read_stl(path: Path) -> np.ndarray:
    """Triangles (n, 3, 3) of a binary STL, in its own units."""
    import struct
    b = Path(path).read_bytes()
    n = struct.unpack("<I", b[80:84])[0]
    if len(b) != 84 + 50 * n:
        raise SystemExit(f"{path}: not a binary STL")
    rec = np.frombuffer(b[84:84 + 50 * n], dtype=np.dtype([("n", "<3f4"), ("v", "<9f4"), ("a", "<u2")]))
    return rec["v"].reshape(n, 3, 3).astype(float)


def mass_properties(tri: np.ndarray, density: float) -> tuple[float, np.ndarray, np.ndarray]:
    """Mass, COM and inertia about the COM of a closed triangle mesh (m, kg/m3).

    Exact, cavities included: a hollow sole weighs its walls, which the convex hull
    MuJoCo would otherwise use for the inertia does not.
    """
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    det = np.einsum("ij,ij->i", a, np.cross(b, c))
    vol = det.sum() / 6
    com = (det[:, None] * (a + b + c)).sum(0) / (24 * vol)
    S = a + b + c
    C = np.einsum("t,ti,tj->ij", det, S, S) / 120 + sum(np.einsum("t,ti,tj->ij", det, v, v) for v in (a, b, c)) / 120
    C *= density
    m = density * vol
    C_com = C - m * np.outer(com, com)
    inertia = np.trace(C_com) * np.eye(3) - C_com
    return m, com, inertia


def bottom_flat(tri: np.ndarray, hz: float = 0.001) -> dict:
    """The flat of a mesh's bottom as a box 2 hz thick, in the triangles' frame (z up, x forward).

    The faces facing down within 4 mm of the lowest point, rounded rims left out; the box's
    bottom lies in their plane and covers their outline. Its frame: z into the part, x as
    near forward as the plane allows. MuJoCo gives a convex mesh only 3 contacts against
    the floor, a triangle, where the flat really stands on its whole outline.
    """
    cr = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = np.linalg.norm(cr, axis=1) / 2
    nrm = cr / (2 * area[:, None] + 1e-15)
    cen = tri.mean(1)
    flat = (nrm[:, 2] < -0.99) & (cen[:, 2] < tri[..., 2].min() + 0.004)
    n = (nrm[flat] * area[flat, None]).sum(0)
    n /= np.linalg.norm(n)
    ez = -n                                            # into the part
    ex = np.array([1.0, 0.0, 0.0]) - ez[0] * ez
    ex /= np.linalg.norm(ex)
    ey = np.cross(ez, ex)
    P = tri[flat].reshape(-1, 3)
    u, v, w = P @ ex, P @ ey, P @ ez
    centre = ex * (u.min() + u.max()) / 2 + ey * (v.min() + v.max()) / 2 + ez * (w.min() + hz)
    R = np.column_stack([ex, ey, ez])
    return {"size": [np.ptp(u) / 2, np.ptp(v) / 2, hz], "pos": centre, "R": R, "quat": quat(R),
            "bottom": centre - ez * hz, "flatness": float(np.ptp(w)), "area": float(area[flat].sum())}


def sole_mesh_parts(tri_s: np.ndarray, density: float) -> dict:
    """Everything the model needs of one CAD sole, its triangles in the sole frame (m).

    The sole frame is the robot's (x forward, y left, z up) at the middle of the foot's
    sole. Besides mass and the lowest point, the flat of the bottom becomes a thin box.
    """
    m, com, inertia = mass_properties(tri_s, density)
    fb = bottom_flat(tri_s)
    return {"tri": tri_s, "mass": m, "com": com, "inertia": inertia, "z_low": float(tri_s[..., 2].min()),
            "flat": {k: fb[k] for k in ("size", "pos", "quat")}}


def write_stl(path: Path, V: np.ndarray, T: list, scale: float = 1000.0) -> None:
    """Binary STL (what MuJoCo reads) of a triangle mesh, in mm by default."""
    import struct
    out = [b"OstrBot sole pad".ljust(80, b" "), struct.pack("<I", len(T))]
    for t in T:
        a, b, c = (V[i] * scale for i in t)
        nrm = np.cross(b - a, c - a)
        nrm = nrm / (np.linalg.norm(nrm) or 1.0)
        out.append(struct.pack("<12fH", *nrm, *a, *b, *c, 0))
    path.write_bytes(b"".join(out))


def build(cfg: dict) -> Path:
    c = cfg["cad"]
    act = cfg["actuator"]
    src = REPO / c["export"]
    out = REPO / cfg["model_dir"]
    ostrbot = c.get("layout") == "ostrbot"
    src_root = ET.parse(src).getroot()
    exclude_parts(src_root, c.get("exclude") or [])
    borrow_parts(src_root, c.get("borrow") or [])
    src_root.find("compiler").set("meshdir", str(src.parent))
    m0 = mujoco.MjModel.from_xml_string(ET.tostring(src_root, encoding="unicode"))
    d0 = mujoco.MjData(m0)
    mujoco.mj_forward(m0, d0)

    up, fwd = unit(c["up"]), unit(c["forward"])
    left = np.cross(up, fwd)
    C = np.column_stack([fwd, left, up])  # robot axes in CAD coordinates

    # cad.joints: our name -> the export's; the export's joints in cad.locked are welded;
    # cad.extra_joints: kept after the legs.
    extra = c.get("extra_joints") or {}
    joints = JOINTS + list(extra)
    export_name = {n: (c.get("joints") or {}).get(n, n) for n in JOINTS}
    export_name.update({n: e["joint"] for n, e in extra.items()})
    jid = {n: mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_JOINT, export_name[n]) for n in joints}
    missing = [export_name[n] for n, j in jid.items() if j < 0]
    if missing:
        raise SystemExit(f"the export has no joint named {missing}; rename the Fusion joints or map them in cad.joints")
    locked = list(c.get("locked") or [])
    lid = [mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_JOINT, n) for n in locked]
    if min(lid, default=0) < 0:
        raise SystemExit(f"cad.locked: the export has no joint {[n for n, j in zip(locked, lid) if j < 0]}")
    loose = sorted(set(m0.joint(j).name for j in range(m0.njnt)) - set(export_name.values()) - set(locked))
    if loose:
        raise SystemExit(f"joints neither in cad.joints nor in cad.locked: {loose}")
    roots = [b for b in range(1, m0.nbody) if m0.body_parentid[b] == 0]
    if len(roots) != 1:
        raise SystemExit(f"expected one root body, got {[m0.body(b).name for b in roots]}")
    trunk = roots[0]
    G = C.T @ d0.xmat[trunk].reshape(3, 3)  # old trunk frame -> robot frame

    jnt_of = {int(m0.jnt_bodyid[jid[n]]): n for n in joints}
    locked_body = {int(m0.jnt_bodyid[j]) for j in lid}
    children = {b: [k for k in range(1, m0.nbody) if m0.body_parentid[k] == b] for b in range(m0.nbody)}
    names = {}
    if ostrbot:
        # A link's first body after the link (its joint's: left_thigh; a locked one's: its
        # occurrence), the parts welded under it after the link and the part.
        link = {}
        for b in range(1, m0.nbody):                  # parents come before their children
            if b == trunk:
                link[b] = names[b] = "trunk"
            elif b in jnt_of and jnt_of[b] in JOINTS:
                side, j = jnt_of[b].split("_", 1)
                link[b] = names[b] = f"{side}_{LINK[j]}"
            elif b in locked_body or b in jnt_of:     # named as its occurrence: neck
                link[b] = names[b] = link_of(m0.body(b).name).replace("-", "_").lower()
            else:
                link[b] = link[m0.body_parentid[b]]
                p = re.sub(r"^(left|right)-", "", component(m0.body(b).name))   # sided as the link is
                base = name = f"{link[b]}_{p}".replace("-", "_").lower()
                taken, k = set(names.values()), 2
                while name in taken:
                    name, k = f"{base}_{k}", k + 1
                names[b] = name
    else:
        # The part, or for a servo housing the joint it drives (its own, or its child's).
        for b in range(1, m0.nbody):
            p = part(m0.body(b).name)
            if b == trunk:
                names[b] = "trunk"
            elif p == c["servo_part"]:
                driven = [jnt_of[k] for k in [b] + children[b] if k in jnt_of]
                if len(driven) != 1:
                    raise SystemExit(f"{m0.body(b).name}: cannot tell which joint this servo drives ({driven})")
                names[b] = "servo_" + driven[0]
            else:
                names[b] = p
    if len(set(names.values())) != len(names):
        raise SystemExit(f"two bodies share a name: {sorted(names.values())}")

    # Right-leg signs: BipedWalkEnv mirrors with q_R = -q_L, which holds when the right
    # axis is the mirror image (about the sagittal plane) of the left one.
    M = np.eye(3) - 2 * np.outer(left, left)
    mid = (d0.xanchor[jid["left_hip_yaw"]] + d0.xanchor[jid["right_hip_yaw"]]) / 2
    sign = dict.fromkeys(joints, 1.0)
    for j in LEG:
        jl, jr = jid["left_" + j], jid["right_" + j]
        dot = float(d0.xaxis[jr] @ (M @ d0.xaxis[jl]))
        if abs(abs(dot) - 1) > 1e-3:
            raise SystemExit(f"{j}: the right axis is not the mirror of the left one (dot {dot:.3f})")
        sign["right_" + j] = np.sign(dot)
        off = d0.xanchor[jr] - (mid + M @ (d0.xanchor[jl] - mid))
        off -= (off @ d0.xaxis[jr]) * d0.xaxis[jr]
        if np.linalg.norm(off) > 1e-3:
            print(f"warning: {j} axes are {np.linalg.norm(off) * 1000:.1f}mm off mirror symmetry")
    for n, e in extra.items():
        dot = float((C.T @ d0.xaxis[jid[n]]) @ unit(e["axis"]))
        if abs(abs(dot) - 1) > 1e-3:
            raise SystemExit(f"{n}: the export's axis is not along {e['axis']} (dot {dot:.3f})")
        sign[n] = np.sign(dot)

    # Masses: by the part's name (ostrbot layout: its own component's).
    mass, kind = {}, {}
    for b in range(1, m0.nbody):
        p = component(m0.body(b).name) if ostrbot else part(m0.body(b).name)
        if p in c["part_mass"]:
            mass[b], kind[b] = float(c["part_mass"][p]), "board"
        elif p == c["servo_part"]:
            mass[b], kind[b] = float(c["servo_mass"]), "servo"
        else:
            mass[b], kind[b] = mesh_volume(m0, b) * c["printed_density"] * 1000.0, "printed"
    # cad.group_mass: a sub-assembly weighed as one piece (robot v17's controller board, 65 parts): every body under an
    # occurrence of that component shares its mass by volume ...
    groups, merged, merged_away = {}, {}, set()
    for g, total in (c.get("group_mass") or {}).items():
        ids = [b for b in range(1, m0.nbody) if g in [component(seg) for seg in m0.body(b).name.split("__")[1:-1]]]
        if not ids:
            raise SystemExit(f"group_mass: no part under an occurrence of {g!r} in the export")
        vol = {b: mesh_volume(m0, b) for b in ids}
        for b in ids:
            mass[b], kind[b] = float(total) * vol[b] / sum(vol.values()), "board"
        print(f"group {g}: {len(ids)} parts, {sum(vol.values()) * 1e6:.2f} cm3, {float(total) * 1000:.1f} g")
        groups[g] = ids
    # ... and is written as ONE welded body (the first part's frame, named <link>_<group>): its composite mass, COM and
    # inertia, all the parts' triangles in one mesh. 65 tiny bodies cost the simulator for nothing.
    for g, ids in groups.items():
        parents = {int(m0.body_parentid[b]) for b in ids}
        if len(parents) != 1 or any(children[b] for b in ids) or any(b in jnt_of or b in locked_body for b in ids):
            raise SystemExit(f"group_mass {g!r}: its parts must be welded leaves under one body to be merged")
        ref = ids[0]
        p_ref, R_ref = d0.xpos[ref].copy(), d0.xmat[ref].reshape(3, 3).copy()
        mt = sum(mass[b] for b in ids)
        com_w = sum(mass[b] * d0.xipos[b] for b in ids) / mt
        I_w = np.zeros((3, 3))
        for b in ids:
            Ri = d0.ximat[b].reshape(3, 3)
            r = d0.xipos[b] - com_w
            I_w += Ri @ np.diag(m0.body_inertia[b] * mass[b] / m0.body_mass[b]) @ Ri.T
            I_w += mass[b] * (r @ r * np.eye(3) - np.outer(r, r))
        I = R_ref.T @ I_w @ R_ref
        # The visual: parts of up to 2000 triangles as they are, bigger ones (SMD packages of 10k) as their box in the
        # first part's frame; all the triangles would be over MuJoCo's 200k per STL.
        cube = np.array([[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4],
                         [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]])
        tri = []
        for b in ids:
            t = mesh_triangles_world(m0, d0, b)
            if len(t) > 2000:
                v = (t.reshape(-1, 3) - p_ref) @ R_ref
                lo, hi = v.min(0), v.max(0)
                corners = np.array([[x, y, z] for z in (lo[2], hi[2]) for x, y in
                                    ((lo[0], lo[1]), (hi[0], lo[1]), (hi[0], hi[1]), (lo[0], hi[1]))])
                t = (corners @ R_ref.T + p_ref)[cube]
            tri.append(t)
        tri = np.vstack(tri)
        merged[ref] = {"mass": mt, "com": R_ref.T @ (com_w - p_ref), "inertia": (I + I.T) / 2,
                       "tri": (tri - p_ref) @ R_ref}
        for b in ids[1:]:
            merged_away.add(b)
            del names[b]
        names[ref] = f"{link[ref] if ostrbot else 'trunk'}_{g}".replace("-", "_").lower()
        mass[ref] = mt
        print(f"group {g}: merged into one body {names[ref]!r}, COM {fmt(np.round(C.T @ (com_w - d0.xpos[trunk]) * 1000, 2))}"
              f" mm from the trunk origin (robot axes)")

    # Feet: the box under each sole, from the mesh's lowest points at the zero pose; with
    # cad.sole "plane", the flat of the mesh's bottom, tilted as it is.
    t = float(c["sole_thickness"])
    feet = {}
    for side in ("left", "right"):
        b = int(m0.jnt_bodyid[jid[f"{side}_ankle"]])
        # cad.sole_part: the sole is the bottom of a part welded to the foot (a glued-on pad,
        # robot v14's silicone "guijiao"), not of the foot's own mesh.
        sole_b = b
        if c.get("sole_part"):
            kids = [k for k in range(1, m0.nbody) if m0.body_parentid[k] == b and m0.body_jntnum[k] == 0
                    and component(m0.body(k).name).removesuffix("Mirror") == c["sole_part"]]
            if len(kids) != 1:
                raise SystemExit(f"sole_part {c['sole_part']!r}: {len(kids)} such parts on the {side} foot")
            sole_b = kids[0]
        P = mesh_world(m0, d0, sole_b)
        h = P @ up
        Rf = d0.xmat[b].reshape(3, 3)
        if c.get("sole") == "plane":
            fb = bottom_flat(mesh_triangles_world(m0, d0, sole_b) @ C, hz=t / 2)   # robot axes
            Rb = fb["R"]
            tilt = np.degrees(np.arctan2(Rb[1, 2], Rb[2, 2]))
            if c.get("sole_level"):
                # cad.sole_level: the box turned about the forward axis to lie flat at hip roll 0. Robot v14
                # stands on flat soles at hip roll 0 (the user, 2026-11-08; lifted, the outer edge is a little
                # low), where the CAD pad is 2.8 deg lower on the inside and the sim stood on its inner edges.
                r = np.arctan2(Rb[1, 2], Rb[2, 2])
                Rb = np.array([[1.0, 0.0, 0.0], [0.0, np.cos(r), -np.sin(r)], [0.0, np.sin(r), np.cos(r)]]) @ Rb
            feet[b] = dict(side=side, size=fb["size"], pos=Rf.T @ (C @ fb["pos"] - d0.xpos[b]),
                           site=Rf.T @ (C @ fb["bottom"] - d0.xpos[b]), quat=quat(Rf.T @ C @ Rb),
                           box_R=Rf.T @ C @ Rb, bottom=h.min())
            print(f"{side} sole: flat {2000 * fb['size'][0]:.1f} x {2000 * fb['size'][1]:.1f} mm, "
                  f"rolled {tilt:+.1f} deg (+ = lower on the left), flat to {fb['flatness'] * 1000:.2f} mm"
                  + (f", levelled to {np.degrees(np.arctan2(Rb[1, 2], Rb[2, 2])):+.2f}" if c.get("sole_level") else ""))
            continue
        sole = P[h < h.min() + 5e-4]
        a, w = sole @ fwd, sole @ left
        centre = fwd * (a.min() + a.max()) / 2 + left * (w.min() + w.max()) / 2 + up * (h.min() + t / 2)
        feet[b] = dict(side=side, size=[(a.max() - a.min()) / 2, (w.max() - w.min()) / 2, t / 2],
                       pos=Rf.T @ (centre - d0.xpos[b]), site=Rf.T @ (centre - up * t / 2 - d0.xpos[b]),
                       quat=quat(Rf.T @ C), box_R=Rf.T @ C, bottom=h.min())
    z0 = float(d0.xpos[trunk] @ up - min(f["bottom"] for f in feet.values()))

    # ------------------------------------------------------------------ write
    mesh_file = {e.get("name"): e.get("file") for e in src_root.iter("mesh")}
    # The meshes are written in their body's frame: ACDC4Robot puts every geom at the body origin.
    for e in src_root.iter("geom"):
        if np.any(np.fromstring(e.get("pos", "0 0 0") + " " + e.get("euler", "0 0 0"), sep=" ")):
            raise SystemExit(f"geom {e.get('name')} is offset from its body; this script assumes it is not")
    pad = None
    if c.get("sole_pad"):
        sp = c["sole_pad"]
        f0 = next(iter(feet.values()))
        size = [2 * f0["size"][0], 2 * f0["size"][1], float(sp["pad"])]
        V, T = sole_pad_mesh(size[0], size[1], float(sp["flat"]), float(sp["rise"]), size[2])
        tri = V[np.array(T)]
        vol6 = np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2]))
        vol = vol6.sum() / 6
        com_z = float((vol6[:, None] * tri.sum(1)).sum(0)[2] / (4 * vol6.sum()))
        density = float(sp.get("density", c["printed_density"])) * 1000.0   # g/cm3 -> kg/m3
        pad = {"V": V, "T": T, "size": size, "mass": vol * density, "com_z": com_z}
        print(f"sole pad: {vol * 1e6:.2f} cm3, {vol * density * 1000:.1f} g each at {density / 1000:.2f} g/cm3")
    soles = None
    if c.get("sole_mesh"):
        sm = c["sole_mesh"]
        tri = read_stl(REPO / sm["file"]) * float(sm.get("scale", 0.001))
        cr = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        area = np.linalg.norm(cr, axis=1) / 2
        nrm = cr / (2 * area[:, None] + 1e-15)
        cen = tri.mean(1)
        top = (nrm[:, 2] > 0.98) & (cen[:, 2] > tri[..., 2].max() - 0.004)   # the glue face
        nt = (nrm[top] * area[top, None]).sum(0)
        nt /= np.linalg.norm(nt)
        ct = (cen[top] * area[top, None]).sum(0) / area[top].sum()
        inner = unit(sm.get("inner", "+x"))
        xp = inner - (inner @ nt) * nt
        xp /= np.linalg.norm(xp)
        Rp = np.vstack([xp, np.cross(nt, xp), nt])          # STL -> pad frame (x inner, z up)
        p = (tri - ct) @ Rp.T
        right = np.stack([-p[..., 1], p[..., 0], p[..., 2]], axis=-1)   # inner = +y for the right foot
        left = right * np.array([1.0, -1.0, 1.0])
        left = left[:, ::-1]                                # mirrored: keep the faces outward
        density = float(sm.get("density", 1.21)) * 1000.0
        soles = {"right": sole_mesh_parts(right, density), "left": sole_mesh_parts(left, density)}
        if sm.get("mass"):   # weighed: the slicer's walls and infill, not the CAD solid, set it
            for sd in soles.values():
                k = float(sm["mass"]) / sd["mass"]
                sd["mass"], sd["inertia"] = sd["mass"] * k, sd["inertia"] * k
        r = soles["right"]
        print(f"sole mesh {sm['file']}: {r['mass'] * 1000:.1f} g each, {-r['z_low'] * 1000:.1f} mm below the sole at "
              f"its lowest, flat {2 * r['flat']['size'][0] * 1000:.1f} x {2 * r['flat']['size'][1] * 1000:.1f} mm "
              f"tilted {np.degrees(np.arccos(abs(r['flat']['quat'][0]) ** 2 * 2 - 1)):.1f} deg from the sole")
    servo = act.get("class", "sc0043")              # the servo's default class
    root = ET.Element("mujoco", {"model": out.name})
    ET.SubElement(root, "compiler", {"angle": "radian", "meshdir": "assets", "autolimits": "true"})
    default = ET.SubElement(root, "default")
    top = ET.SubElement(default, "default", {"class": "biped10"})
    ET.SubElement(top, "geom", {"contype": "0", "conaffinity": "0", "group": "2"})
    sc = ET.SubElement(top, "default", {"class": servo})
    ET.SubElement(sc, "joint", {
        "damping": str(act["damping"]), "frictionloss": str(act["frictionloss"]),
        "armature": str(act["armature"]),
    })
    ET.SubElement(sc, "position", {
        "kp": str(act["kp"]), "kv": "0",
        "forcerange": f"{-act['torque_limit']} {act['torque_limit']}", "ctrlrange": "-3.2 3.2",
    })
    asset = ET.SubElement(root, "asset")
    ET.SubElement(asset, "material", {"name": "printed", "rgba": "0.85 0.85 0.82 1"})
    ET.SubElement(asset, "material", {"name": "servo", "rgba": "0.2 0.2 0.22 1"})
    ET.SubElement(asset, "material", {"name": "placeholder", "rgba": "1 0.45 0.1 0.6"})
    ET.SubElement(asset, "material", {"name": "board", "rgba": "0.1 0.45 0.25 1"})
    worldbody = ET.SubElement(root, "worldbody")

    def rank(b: int) -> int:
        """Index in joints of the first joint at or below b: left leg, right leg, extras."""
        sub, stack = [], [b]
        while stack:
            k = stack.pop()
            sub.append(k)
            stack.extend(children[k])
        return min((joints.index(jnt_of[k]) for k in sub if jnt_of.get(k) in joints), default=len(joints))

    def emit(b: int, parent: ET.Element) -> None:
        ipos, iquat = m0.body_ipos[b], m0.body_iquat[b]
        if b == trunk:
            el = ET.SubElement(parent, "body", {"name": "trunk", "pos": fmt([0, 0, z0]), "childclass": "biped10"})
            ET.SubElement(el, "freejoint", {"name": "trunk_freejoint"})
            ipos, iquat = G @ ipos, qmul(quat(G), iquat)
        else:
            pos, q = m0.body_pos[b], m0.body_quat[b]
            if m0.body_parentid[b] == trunk:
                pos, q = G @ pos, qmul(quat(G), q)
            if names[b] == "board" and c.get("board_raise"):
                # On a mast: a higher COM falls back slower and lands the upper body over
                # the stance hip sooner, which soft servos need (results 2026-10-09 §9.4).
                raise_ = float(c["board_raise"])
                mast = c.get("board_mast")
                if mast:
                    # The support between the trunk and the raised board: a box of `size`
                    # (m) and `mass` (kg), centred half-way up the gap.
                    sx, sy, sz = (float(v) for v in mast["size"])
                    mm = float(mast["mass"])
                    mb = ET.SubElement(parent, "body", {"name": "mast", "pos": fmt(pos + np.array([0.0, 0.0, raise_ / 2]))})
                    ET.SubElement(mb, "inertial", {"pos": "0 0 0", "mass": f"{mm:.9g}", "diaginertia": fmt(
                        [mm * (sy * sy + sz * sz) / 12, mm * (sx * sx + sz * sz) / 12, mm * (sx * sx + sy * sy) / 12])})
                    ET.SubElement(mb, "geom", {"type": "box", "size": fmt([sx / 2, sy / 2, sz / 2]),
                                               "material": "printed", "contype": "0", "conaffinity": "0"})
                pos = pos + np.array([0.0, 0.0, raise_])
            el = ET.SubElement(parent, "body", {"name": names[b], "pos": fmt(pos), "quat": fmt(q)})
        if b in jnt_of:
            n = jnt_of[b]
            j = jid[n]
            if n in extra:
                lo, hi = extra[n]["range"]
            elif m0.jnt_limited[j]:
                lo, hi = m0.jnt_range[j] * sign[n]
            else:
                lo, hi = c["joint_range"][n.split("_", 1)[1]]
                if n.startswith("right_"):
                    lo, hi = -hi, -lo
            ET.SubElement(el, "joint", {
                "name": n, "class": servo, "pos": fmt(m0.jnt_pos[j]),
                "axis": fmt(m0.jnt_axis[j] * sign[n]), "range": fmt(sorted([lo, hi])),
            })
        if b in merged:
            I = merged[b]["inertia"]
            ET.SubElement(el, "inertial", {
                "pos": fmt(merged[b]["com"]), "mass": f"{mass[b]:.9g}",
                "fullinertia": fmt([I[0, 0], I[1, 1], I[2, 2], I[0, 1], I[0, 2], I[1, 2]]),
            })
        else:
            ET.SubElement(el, "inertial", {
                "pos": fmt(ipos), "quat": fmt(iquat), "mass": f"{mass[b]:.9g}",
                "diaginertia": fmt(m0.body_inertia[b] * mass[b] / m0.body_mass[b]),
            })
        g = {"type": "mesh", "mesh": names[b], "material": kind[b]}
        if b == trunk:
            g["quat"] = fmt(quat(G))
        ET.SubElement(el, "geom", g)
        if b in feet and soles:
            # The foot's own box stays where it was as the sole's frame (the balanced STAND
            # reads it) and touches nothing; the CAD sole is a body welded under the sole.
            f = feet[b]
            sd = soles[f["side"]]
            R = np.array(f["box_R"])
            ET.SubElement(el, "geom", {
                "name": f"{f['side']}_foot_collision", "type": "box", "size": fmt(f["size"]),
                "pos": fmt(f["pos"]), "quat": fmt(f["quat"]), "contype": "0", "conaffinity": "0", "group": "3",
            })
            ET.SubElement(el, "site", {"name": f"{f['side']}_foot",
                                       "pos": fmt(np.asarray(f["site"]) + R @ np.array([0.0, 0.0, sd["z_low"]])),
                                       "group": "3"})
            pb = ET.SubElement(el, "body", {"name": f"{f['side']}_sole", "pos": fmt(f["site"]), "quat": fmt(f["quat"])})
            I = sd["inertia"]
            ET.SubElement(pb, "inertial", {
                "pos": fmt(sd["com"]), "mass": f"{sd['mass']:.9g}",
                "fullinertia": fmt([I[0, 0], I[1, 1], I[2, 2], I[0, 1], I[0, 2], I[1, 2]]),
            })
            ET.SubElement(pb, "geom", {
                "name": f"{f['side']}_foot_sole", "type": "mesh", "mesh": f"sole_{f['side']}", "material": "sole",
                "contype": "1", "conaffinity": "1", "group": "2", "friction": str(cfg["body"]["foot_friction"]),
            })
            fb = sd["flat"]
            ET.SubElement(pb, "geom", {
                "name": f"{f['side']}_foot_flat", "type": "box", "size": fmt(fb["size"]), "pos": fmt(fb["pos"]),
                "quat": fmt(fb["quat"]), "contype": "1", "conaffinity": "1", "group": "3",
                "friction": str(cfg["body"]["foot_friction"]),
            })
        elif b in feet and c.get("sole_pad"):
            # The pad is a body welded under the foot, so its mass and inertia add to the
            # foot's. Its convex mesh gets only 3 contacts against the floor from MuJoCo,
            # a triangle instead of the flat part's rectangle, so the foot's box (the sole's
            # frame, which the balanced STAND and the walking env read) shrinks to the flat
            # part, level with the pad's bottom, and keeps colliding; the mesh adds the rim.
            f, sp = feet[b], c["sole_pad"]
            R = np.array(f["box_R"])
            hz, pad_t, fl = f["size"][2], float(sp["pad"]), float(sp["flat"])
            bottom = np.asarray(f["pos"]) + R @ np.array([0.0, 0.0, -hz - pad_t])
            ET.SubElement(el, "geom", {
                "name": f"{f['side']}_foot_collision", "type": "box",
                "size": fmt([f["size"][0] * fl, f["size"][1] * fl, hz]),
                "pos": fmt(bottom + R @ np.array([0.0, 0.0, hz])), "quat": fmt(f["quat"]),
                "contype": "1", "conaffinity": "1", "group": "3", "friction": str(cfg["body"]["foot_friction"]),
            })
            ET.SubElement(el, "site", {"name": f"{f['side']}_foot", "pos": fmt(bottom), "group": "3"})
            pb = ET.SubElement(el, "body", {"name": f"{f['side']}_sole_pad", "pos": fmt(bottom), "quat": fmt(f["quat"])})
            pm = pad["mass"]
            Lx, Wy, Tz = pad["size"]
            ET.SubElement(pb, "inertial", {
                "pos": fmt([0.0, 0.0, pad["com_z"]]), "mass": f"{pm:.9g}",
                "diaginertia": fmt(np.array([Wy**2 + Tz**2, Lx**2 + Tz**2, Lx**2 + Wy**2]) * pm / 12),
            })
            ET.SubElement(pb, "geom", {
                "name": f"{f['side']}_foot_pad", "type": "mesh", "mesh": "sole_pad", "material": "printed",
                "contype": "1", "conaffinity": "1", "group": "3", "friction": str(cfg["body"]["foot_friction"]),
            })
        elif b in feet:
            f = feet[b]
            box, edges, site = sole_geoms(f, c.get("sole_edges"))
            ET.SubElement(el, "geom", {
                "name": f"{f['side']}_foot_collision", "type": "box", "size": fmt(box["size"]),
                "pos": fmt(box["pos"]), "quat": fmt(f["quat"]), "contype": "1", "conaffinity": "1",
                "group": "3", "friction": str(cfg["body"]["foot_friction"]),
            })
            for name, (a, b2, radius) in edges.items():
                ET.SubElement(el, "geom", {
                    "name": f"{f['side']}_foot_edge_{name}", "type": "cylinder", "size": fmt([radius]),
                    "fromto": fmt(list(a) + list(b2)), "contype": "1", "conaffinity": "1",
                    "group": "3", "friction": str(cfg["body"]["foot_friction"]),
                })
            ET.SubElement(el, "site", {"name": f"{f['side']}_foot", "pos": fmt(site), "group": "3"})
        if b == trunk:
            ET.SubElement(el, "site", {"name": "imu", "pos": fmt(c["imu_pos"]), "group": "3"})
            e = c.get("electronics")
            if e:
                sx, sy, sz = e["size"]
                box = ET.SubElement(el, "body", {"name": "electronics", "pos": fmt(e["pos"])})
                ET.SubElement(box, "inertial", {
                    "pos": "0 0 0", "mass": str(e["mass"]),
                    "diaginertia": fmt(np.array([sy**2 + sz**2, sx**2 + sz**2, sx**2 + sy**2]) * e["mass"] / 12),
                })
                ET.SubElement(box, "geom", {"type": "box", "size": fmt([sx / 2, sy / 2, sz / 2]),
                                            "material": "placeholder"})
        for k in sorted(children[b], key=rank):
            if k not in merged_away:
                emit(k, el)

    emit(trunk, worldbody)
    for b in names:
        ET.SubElement(asset, "mesh", {"name": names[b], "file": f"{names[b]}.stl", "scale": "0.001 0.001 0.001"})
    if pad:
        ET.SubElement(asset, "mesh", {"name": "sole_pad", "file": "sole_pad.stl", "scale": "0.001 0.001 0.001"})
    if soles:
        ET.SubElement(asset, "material", {"name": "sole", "rgba": "0.15 0.35 0.65 1"})
        for side in soles:
            ET.SubElement(asset, "mesh", {"name": f"sole_{side}", "file": f"sole_{side}.stl", "scale": "0.001 0.001 0.001"})

    sensor = ET.SubElement(root, "sensor")
    ET.SubElement(sensor, "gyro", {"name": "imu_gyro", "site": "imu"})
    ET.SubElement(sensor, "accelerometer", {"name": "imu_accel", "site": "imu"})
    actuator = ET.SubElement(root, "actuator")
    for n in joints:
        ET.SubElement(actuator, "position", {"class": servo, "name": n, "joint": n})

    if out.exists():
        shutil.rmtree(out)
    (out / "assets").mkdir(parents=True)
    for b in names:
        if b in merged:
            tri = merged[b]["tri"]
            write_stl(out / "assets" / f"{names[b]}.stl", tri.reshape(-1, 3), [(3 * i, 3 * i + 1, 3 * i + 2) for i in range(len(tri))])
        else:
            shutil.copy(src.parent / mesh_file[m0.body(b).name], out / "assets" / f"{names[b]}.stl")
    if pad:
        write_stl(out / "assets" / "sole_pad.stl", pad["V"], pad["T"])
    if soles:
        for side, sd in soles.items():
            V = sd["tri"].reshape(-1, 3)
            write_stl(out / "assets" / f"sole_{side}.stl", V, [(3 * i, 3 * i + 1, 3 * i + 2) for i in range(len(sd["tri"]))])
    header = (f"<!-- GENERATED by scripts/build_biped_from_cad.py from {c['export']} "
              f"({'OstrBotExport' if ostrbot else 'ACDC4Robot'}). Do not edit by hand. -->\n")
    ET.indent(root)
    (out / "robot.xml").write_text(header + ET.tostring(root, encoding="unicode"))

    # STAND: the left leg from the config (or balanced), the right leg its mirror; trunk
    # height so the lower sole touches the floor in that pose.
    m = mujoco.MjModel.from_xml_path(str(out / "robot.xml"))
    d = mujoco.MjData(m)
    left_stand = (balanced_stand(m, c.get("stand_guess")) if c["stand"] == "balance"
                  else np.asarray(c["stand"], dtype=float))
    stand = list(left_stand) + [-v for v in left_stand] + [0.0] * len(extra)
    d.qpos[7:] = stand
    mujoco.mj_forward(m, d)
    soles = [d.site_xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, f"{s}_foot")][2] for s in ("left", "right")]
    z = float(d.qpos[2] - min(soles) + 1e-3)
    stand_s = " ".join(f"{v:.9g}" for v in stand)
    terrain = cfg.get("sim", {}).get("terrain")
    fric = cfg["body"]["foot_friction"]
    if terrain:
        # Uneven ground: a heightfield the walking env refills every episode
        # (randomize.terrain); its heights are 0 here, so unrandomized it is flat at z = 0.
        n, half, top = int(terrain["cells"]), float(terrain["half_size"]), float(terrain["max_height"])
        floor_asset = f'\n    <hfield name="terrain" nrow="{n}" ncol="{n}" size="{half} {half} {top} 0.01"/>'
        floor_geom = (f'<geom name="floor" type="hfield" hfield="terrain" material="grid" contype="1" conaffinity="1"\n'
                      f'          friction="{fric}"/>')
    else:
        floor_asset = ""
        floor_geom = (f'<geom name="floor" size="0 0 0.05" type="plane" material="grid" contype="1" conaffinity="1"\n'
                      f'          friction="{fric}"/>')
    (out / "scene.xml").write_text(f"""{header}<mujoco model="{out.name}_scene">
  <include file="robot.xml"/>
  <option timestep="{cfg['sim']['physics_dt']}" iterations="10" ls_iterations="10">
    <flag eulerdamp="disable"/>
  </option>
  <visual>
    <headlight diffuse="0.6 0.6 0.6" ambient="0.3 0.3 0.3" specular="0 0 0"/>
    <global azimuth="160" elevation="-20" offwidth="960" offheight="720"/>
  </visual>
  <asset>
    <texture type="2d" name="grid" builtin="checker" mark="edge" rgb1="0.2 0.3 0.4" rgb2="0.1 0.2 0.3"
             markrgb="0.8 0.8 0.8" width="300" height="300"/>
    <material name="grid" texture="grid" texuniform="true" texrepeat="5 5" reflectance="0.1"/>{floor_asset}
  </asset>
  <worldbody>
    <light pos="0 0 3.5" dir="0 0 -1" directional="true"/>
    {floor_geom}
  </worldbody>
  <keyframe>
    <key name="STAND" qpos="0 0 {z:.6g} 1 0 0 0 {stand_s}" ctrl="{stand_s}"/>
  </keyframe>
</mujoco>
""")
    flipped = [n for n in JOINTS if sign[n] < 0]
    print(f"right-leg joints flipped to mirror the left: {flipped or 'none'}")
    for n, e in extra.items():
        print(f"{n}: export {e['joint']}, +q about {e['axis']} ({'flipped' if sign[n] < 0 else 'as exported'}), "
              f"range {np.degrees(e['range']).round(1)} deg")
    return out


def check(out: Path, extra: list[str]) -> None:
    """Joint order, and that q_R = -q_L really is the mirror image, at random poses."""
    m = mujoco.MjModel.from_xml_path(str(out / "scene.xml"))
    d = mujoco.MjData(m)
    order = [m.joint(j).name for j in range(1, m.njnt)]
    if order != JOINTS + extra or [m.actuator(a).name for a in range(m.nu)] != JOINTS + extra:
        raise SystemExit(f"joint/actuator order {order} is not {JOINTS + extra}")
    rng = np.random.default_rng(0)
    site = {s: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, f"{s}_foot") for s in ("left", "right")}
    yaw = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{s}_hip_yaw") for s in ("left", "right")]
    worst = 0.0
    for _ in range(20):
        q = rng.uniform(-0.4, 0.4, 5)
        mujoco.mj_resetDataKeyframe(m, d, 0)
        d.qpos[7:17] = np.concatenate([q, -q])
        mujoco.mj_forward(m, d)
        y_mid = (d.xanchor[yaw[0]][1] + d.xanchor[yaw[1]][1]) / 2  # sagittal plane (trunk is level)
        pl, pr = d.site_xpos[site["left"]].copy(), d.site_xpos[site["right"]]
        pl[1] = 2 * y_mid - pl[1]
        worst = max(worst, float(np.linalg.norm(pr - pl)))
    if worst > 1e-3:
        raise SystemExit(f"q_R = -q_L puts the feet {worst * 1000:.1f}mm off mirror image")
    m_tot = m.body_subtreemass[1]
    print(f"wrote {out}: nq={m.nq} nu={m.nu} total mass={m_tot * 1000:.1f}g, "
          f"feet mirror to {worst * 1e6:.1f}um, trunk start height {m.key_qpos[0][2] * 1000:.1f}mm")
    for b in range(1, m.nbody):
        print(f"  {m.body(b).name:22s} {m.body_mass[b] * 1000:6.2f} g")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=REPO / "configs" / "biped10.yaml")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                   help="override a config entry (value parsed as YAML), e.g. model_dir=models/x")
    args = p.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    for item in args.set:
        key, _, raw = item.partition("=")
        node = cfg
        *path, leaf = key.split(".")
        for k in path:
            node = node.setdefault(k, {})
        node[leaf] = yaml.safe_load(raw)
    check(build(cfg), list(cfg["cad"].get("extra_joints") or {}))


if __name__ == "__main__":
    main()
