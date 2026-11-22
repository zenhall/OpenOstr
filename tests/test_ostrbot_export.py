"""fusion/OstrBotExport against a stand-in for Fusion's API: frames, visibility and joints.

The stand-in mimics the parts of adsk the exporter reads (proxies give root-space
vertices, transform2 is the world pose). The exported MJCF is loaded in MuJoCo and every
mesh vertex, the joint frame and the inertia are checked against the stand-in's geometry.
"""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import mujoco
import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]


# ------------------------------------------------------------------ stand-in adsk

class _Coll(list):
    @property
    def count(self):
        return len(self)

    def item(self, i):
        return self[i]


class _P:
    def __init__(self, v):
        self.v = [float(x) for x in v]

    def asArray(self):
        return list(self.v)


class _M:
    def __init__(self, T):
        self.T = np.asarray(T, float)

    def getCell(self, i, j):
        return float(self.T[i, j])


def _T(R=np.eye(3), t=(0, 0, 0)):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, t
    return T


def _rot(axis, deg):
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    th = np.radians(deg)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


class JointOrigin:
    pass


class Body:
    """A box body proxy: local size/centre in its component; vertices in root space."""

    def __init__(self, name, size, centre, mass, owner, mesh_space="root", visible=True):
        self.name, self.isLightBulbOn, self.isSolid = name, visible, True
        self.size, self.centre, self.mass, self.owner, self.mesh_space = np.array(size), np.array(centre), mass, owner, mesh_space

    def corners_local(self):
        h = self.size / 2
        return np.array([self.centre + h * np.array(s) for s in
                         [(-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1),
                          (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1)]])

    def corners_world(self):
        T = self.owner.world()
        return self.corners_local() @ T[:3, :3].T + T[:3, 3]

    @property
    def vertices(self):
        return [types.SimpleNamespace(geometry=_P(p)) for p in self.corners_world()]

    @property
    def meshManager(self):
        body = self

        class Calc:
            def setQuality(self, q):
                pass

            def calculate(self):
                P = body.corners_world() if body.mesh_space == "root" else body.corners_local()
                faces = [(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7), (0, 1, 5), (0, 5, 4),
                         (1, 2, 6), (1, 6, 5), (2, 3, 7), (2, 7, 6), (3, 0, 4), (3, 4, 7)]
                return types.SimpleNamespace(nodeCoordinatesAsDouble=list(P.ravel()),
                                             nodeIndices=[i for f in faces for i in f])
        return types.SimpleNamespace(createMeshCalculator=lambda: Calc())

    def getPhysicalProperties(self, acc):
        return types.SimpleNamespace(mass=self.mass)


class Occ:
    def __init__(self, name, local, parent=None, visible=True):
        self.name, self.local, self.parent, self.isLightBulbOn = name, np.asarray(local, float), parent, visible
        self.component = types.SimpleNamespace(isBodiesFolderLightBulbOn=True)
        self.children, self.bodies = [], []
        if parent is not None:
            parent.children.append(self)

    def world(self):
        return self.local if self.parent is None else self.parent.world() @ self.local

    @property
    def fullPathName(self):
        return self.name if self.parent is None else self.parent.fullPathName + "+" + self.name

    @property
    def assemblyContext(self):
        return self.parent

    @property
    def transform2(self):
        return _M(self.world())

    @property
    def childOccurrences(self):
        return _Coll(self.children)

    @property
    def bRepBodies(self):
        return _Coll(self.bodies)

    def add_body(self, *a, **k):
        b = Body(*a, owner=self, **k)
        self.bodies.append(b)
        return b

    def getPhysicalProperties(self, acc):
        m = sum(b.mass for b in self.bodies)
        com = sum(b.mass * b.corners_world().mean(0) for b in self.bodies) / m
        return types.SimpleNamespace(centerOfMass=_P(com), mass=m)


class Joint:
    def __init__(self, name, kind, child, parent, origin=(0, 0, 0), axis=(0, 0, 1), limits=None):
        lim = types.SimpleNamespace(isMinimumValueEnabled=limits is not None, isMaximumValueEnabled=limits is not None,
                                    minimumValue=(limits or (0, 0))[0], maximumValue=(limits or (0, 0))[1])
        self.name, self.isSuppressed = name, False
        self.jointMotion = types.SimpleNamespace(jointType=kind, rotationAxisVector=_P(axis), rotationLimits=lim)
        self.occurrenceOne, self.occurrenceTwo = child, parent
        self.geometryOrOriginTwo = types.SimpleNamespace(origin=_P(origin))


def load_exporter(monkeypatch):
    adsk = types.ModuleType("adsk")
    core = types.ModuleType("adsk.core")
    fusion = types.ModuleType("adsk.fusion")
    fusion.JointOrigin = JointOrigin
    fusion.TriangleMeshQualityOptions = types.SimpleNamespace(NormalQualityTriangleMesh=11)
    fusion.CalculationAccuracy = types.SimpleNamespace(HighCalculationAccuracy=2)
    adsk.core, adsk.fusion = core, fusion
    for name, mod in (("adsk", adsk), ("adsk.core", core), ("adsk.fusion", fusion)):
        monkeypatch.setitem(sys.modules, name, mod)
    path = REPO / "mechanical" / "fusion" / "OstrBotExport" / "OstrBotExport.py"
    spec = importlib.util.spec_from_file_location("OstrBotExport", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def robot(unlinked_extra=False):
    """base (own body + nested servo) and leg (wrapper: thigh, servo, a hidden copy)."""
    base = Occ("base v1:1", _T(_rot((0, 0, 1), 30), (1, 2, 3)))
    base.add_body("plate", (4, 3, 2), (0, 0, 1), 0.050, mesh_space="component")
    bservo = Occ("Servo v2:1", _T(_rot((1, 0, 0), 90), (2, 0, 0)), base)
    bservo.add_body("case", (2, 1, 1), (0, 0, 0), 0.006, mesh_space="component")
    leg = Occ("leg v3:1", _T(_rot((0, 1, 0), 20), (0, -5, -4)))
    thigh = Occ("thigh v1:1", _T(t=(0, 0, -2)), leg)
    thigh.add_body("beam", (1, 1, 6), (0, 0, 0), 0.010)
    thigh.add_body("hidden rib", (1, 1, 1), (0, 0, 3), 0.002, visible=False)
    lservo = Occ("Servo v2:1", _T(_rot((0, 0, 1), 45), (0, 1, 0)), leg)
    lservo.add_body("case", (2, 1, 1), (0, 0, 0), 0.006)
    ref = Occ("ref v9:1", _T(t=(5, 5, 5)), leg, visible=False)
    ref.add_body("copy", (3, 3, 3), (0, 0, 0), 0.5)
    tops = [base, leg]
    if unlinked_extra:
        extra = Occ("stray v1:1", _T(t=(9, 9, 9)))
        extra.add_body("lump", (1, 1, 1), (0, 0, 0), 0.001)
        tops.append(extra)
    axis = _rot((0, 0, 1), 10) @ np.array([0, 1, 0.0])
    joints = [Joint("left_hip_pitch", 1, thigh, bservo, origin=(0.5, -1.0, 0.25), axis=axis, limits=(-1.2, 0.8)),
              Joint("Rigid 5", 0, thigh, lservo)]
    root = types.SimpleNamespace(name="robot v12", bRepBodies=_Coll(), occurrences=_Coll(tops),
                                 joints=_Coll(joints), asBuiltJoints=_Coll())
    return types.SimpleNamespace(rootComponent=root), dict(base=base, bservo=bservo, thigh=thigh, lservo=lservo,
                                                            axis=axis, origin=np.array([0.5, -1.0, 0.25]))


def world_verts(m, d, g):
    k = m.geom_dataid[g]
    V = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]]
    return V @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]


def same_points(A, B, tol=1e-6):
    return all(np.min(np.linalg.norm(B - a, axis=1)) < tol for a in A) and \
        all(np.min(np.linalg.norm(A - b, axis=1)) < tol for b in B)


def test_export_frames_joint_and_inertia(monkeypatch, tmp_path):
    ex = load_exporter(monkeypatch)
    design, o = robot()
    rep = ex.export(design, str(tmp_path))
    assert rep["passed"], rep["errors"]
    m = mujoco.MjModel.from_xml_path(rep["mjcf"])
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    names = sorted(m.body(i).name for i in range(1, m.nbody))
    assert names == sorted(["base-v1_1", "base-v1_1__Servo-v2_1", "leg-v3_1__thigh-v1_1", "leg-v3_1__Servo-v2_1"])
    assert rep["root"] == "base v1:1"
    # Every visible box lands where Fusion has it (cm -> m); hidden ones are not there.
    expect = {"base-v1_1": o["base"].bodies[0], "base-v1_1__Servo-v2_1": o["bservo"].bodies[0],
              "leg-v3_1__thigh-v1_1": o["thigh"].bodies[0], "leg-v3_1__Servo-v2_1": o["lservo"].bodies[0]}
    for bname, body in expect.items():
        g = [k for k in range(m.ngeom) if m.geom_bodyid[k] == m.body(bname).id]
        assert len(g) == 1
        assert same_points(world_verts(m, d, g[0]), body.corners_world() * 0.01)
    assert any("ref v9:1" in h for h in rep["hidden"]) and any("hidden rib" in h for h in rep["hidden"])
    assert [s["name"] for s in rep["skipped_joints"]] == ["Rigid 5"]
    # The joint: on the thigh's link, at Fusion's world origin and axis, with the limits.
    j = m.joint("left_hip_pitch").id
    assert m.body(m.jnt_bodyid[j]).name == "leg-v3_1__thigh-v1_1"
    assert np.allclose(d.xanchor[j], o["origin"] * 0.01) and np.allclose(d.xaxis[j], o["axis"])
    assert np.allclose(m.jnt_range[j], [-1.2, 0.8])
    # Turning it carries the whole leg (thigh and its welded servo) about that axis.
    th = 0.7
    d.qpos[m.jnt_qposadr[j]] = th
    mujoco.mj_forward(m, d)
    Rj = _rot(o["axis"], np.degrees(th))
    for bname in ("leg-v3_1__thigh-v1_1", "leg-v3_1__Servo-v2_1"):
        g = [k for k in range(m.ngeom) if m.geom_bodyid[k] == m.body(bname).id][0]
        want = (expect[bname].corners_world() * 0.01 - o["origin"] * 0.01) @ Rj.T + o["origin"] * 0.01
        assert same_points(world_verts(m, d, g), want)
    # Inertia: a 2x1x1 cm, 6 g box about its own axes.
    b = m.body("leg-v3_1__Servo-v2_1").id
    a, bb, c = 0.02, 0.01, 0.01
    assert np.isclose(m.body_mass[b], 0.006)
    assert np.allclose(sorted(m.body_inertia[b]), sorted([0.006 * (bb**2 + c**2) / 12, 0.006 * (a**2 + c**2) / 12,
                                                           0.006 * (a**2 + bb**2) / 12]), rtol=1e-6)


def test_build_script_reads_it(monkeypatch, tmp_path):
    """The export has ACDC4Robot's layout: one mesh geom per body at its origin, named like the body."""
    ex = load_exporter(monkeypatch)
    design, _ = robot()
    rep = ex.export(design, str(tmp_path))
    import xml.etree.ElementTree as ET
    root = ET.parse(rep["mjcf"]).getroot()
    meshes = {e.get("name"): e.get("file") for e in root.iter("mesh")}
    for body in root.iter("body"):
        geoms = body.findall("geom")
        assert len(geoms) == 1 and geoms[0].get("mesh") == body.get("name")
        assert geoms[0].get("pos") == "0 0 0" and geoms[0].get("euler") == "0 0 0"
        assert (Path(rep["mjcf"]).parent / meshes[body.get("name")]).exists()


def test_fails_closed(monkeypatch, tmp_path):
    ex = load_exporter(monkeypatch)
    design, _ = robot(unlinked_extra=True)
    rep = ex.export(design, str(tmp_path))
    assert not rep["passed"]
    assert any("one tree" in e and "stray v1:1" in e for e in rep["errors"])
    out = Path(tmp_path) / "robot-v12"
    assert (out / "ostrbot-export-report.json").exists() and not (out / "robot-v12.xml").exists()


@pytest.mark.parametrize("name,warn", [("Revolute 2", True), ("旋转 3", True), ("left_knee", False)])
def test_default_joint_names_warned(monkeypatch, tmp_path, name, warn):
    ex = load_exporter(monkeypatch)
    design, _ = robot()
    design.rootComponent.joints[0].name = name
    rep = ex.export(design, str(tmp_path))
    assert rep["passed"]
    assert any("default name" in w for w in rep["warnings"]) == warn
