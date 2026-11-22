"""OstrBotExport: one-click MJCF export of the visible robot, for scripts/build_biped_from_cad.py.

Writes what ACDC4Robot 1.1.1's MJCF export writes (<dir>/<design>/<design>.xml, meshes/*.stl
in millimetres, a JSON report), with the same names and frame conventions, but reads the
design as it is and changes nothing in it -- no flattening, unlinking or deleting:

- a link is a top-level occurrence; everything visible inside it (nested sub-assemblies,
  servos, brackets) comes along rigidly, one MJCF body per occurrence that owns visible
  solid bodies, welded to the link's main body (the top-level occurrence's own bodies,
  else its heaviest part);
- hidden things are left out: a body whose light bulb is off, or its Bodies folder's, or
  that of any occurrence above it;
- links are connected only by the joints in the root component: the joints inside
  sub-designs are ignored, and a root joint between two parts of one link is skipped;
- joints follow ACDC4Robot: occurrence one is the child, two the parent; origin and axis
  in world coordinates; the range when both Fusion limits are enabled; q = 0 is the pose
  at export;
- inertia is integrated from each part's mesh at uniform density, with Fusion's mass.

Fails closed like ACDC4Robot: on any error only the report is written.
"""

import json
import math
import os
import re
import shutil
import struct
import traceback
import xml.etree.ElementTree as ET

import adsk.core
import adsk.fusion

TITLE = "OstrBotExport"
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
STATE_FILE = os.path.join(SCRIPT_DIR, "last_dir.json")
DEFAULT_DIR = os.path.expanduser("~/Documents/OstrBot/MJCF")
JOINT_TYPES = {0: "rigid", 1: "revolute", 2: "slider", 3: "cylindrical", 4: "pin-slot", 5: "planar", 6: "ball"}
# Fusion's own names for new joints, which a robot joint should not keep.
DEFAULT_JOINT_NAME = re.compile(r"^(rigid|revolute|slider|joint|as-built joint|刚性|旋转|滑块|联接|按原样联接)\s*\d*$", re.I)
PLACE_TOL = 0.01      # cm: a body's vertices must lie on its mesh this closely
FALLBACK_DENSITY = 1.24e-3   # kg/cm^3, when Fusion reports no mass


# ---------------------------------------------------------------- pure helpers

def export_name(s):
    """ACDC4Robot's names: 'R_foot v1:1+L_foot v5:1' -> 'R_foot-v1_1__L_foot-v5_1'."""
    s = str(s).strip().replace("+", "__").replace(":", "_").replace(" ", "-")
    return re.sub(r"(?u)[^-\w.]", "", s)


def frame(m):
    """Fusion Matrix3D -> (R, t): rotation as rows, translation in cm."""
    return [[m.getCell(i, j) for j in range(3)] for i in range(3)], [m.getCell(i, 3) for i in range(3)]


def matvec(R, v):
    return [R[i][0] * v[0] + R[i][1] * v[1] + R[i][2] * v[2] for i in range(3)]


def tmatvec(R, v):
    """R^T v."""
    return [R[0][i] * v[0] + R[1][i] * v[1] + R[2][i] * v[2] for i in range(3)]


def tmatmul(A, B):
    """A^T B."""
    return [[sum(A[k][i] * B[k][j] for k in range(3)) for j in range(3)] for i in range(3)]


def matmul(A, B):
    return [[sum(A[i][k] * B[k][j] for k in range(3)) for j in range(3)] for i in range(3)]


def sub(a, b):
    return [a[i] - b[i] for i in range(3)]


def to_local(fr, p):
    R, t = fr
    return tmatvec(R, sub(p, t))


def relative(parent, child):
    """Child frame in parent coordinates: (R, t)."""
    (Rp, tp), (Rc, tc) = parent, child
    return tmatmul(Rp, Rc), tmatvec(Rp, sub(tc, tp))


def quat(R):
    """Rotation (rows) -> (w, x, y, z)."""
    tr = R[0][0] + R[1][1] + R[2][2]
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        q = [0.25 * s, (R[2][1] - R[1][2]) / s, (R[0][2] - R[2][0]) / s, (R[1][0] - R[0][1]) / s]
    elif R[0][0] > R[1][1] and R[0][0] > R[2][2]:
        s = math.sqrt(1.0 + R[0][0] - R[1][1] - R[2][2]) * 2
        q = [(R[2][1] - R[1][2]) / s, 0.25 * s, (R[0][1] + R[1][0]) / s, (R[0][2] + R[2][0]) / s]
    elif R[1][1] > R[2][2]:
        s = math.sqrt(1.0 + R[1][1] - R[0][0] - R[2][2]) * 2
        q = [(R[0][2] - R[2][0]) / s, (R[0][1] + R[1][0]) / s, 0.25 * s, (R[1][2] + R[2][1]) / s]
    else:
        s = math.sqrt(1.0 + R[2][2] - R[0][0] - R[1][1]) * 2
        q = [(R[1][0] - R[0][1]) / s, (R[0][2] + R[2][0]) / s, (R[1][2] + R[2][1]) / s, 0.25 * s]
    n = math.sqrt(sum(x * x for x in q))
    return [x / n for x in q]


def fmt(v, scale=1.0):
    return " ".join("%.9g" % (x * scale) for x in v)


def mass_properties(tris, mass):
    """Closed triangle soup (cm) at uniform density -> (volume cm^3, com cm, inertia kg*cm^2 about com).

    Tetrahedra from a reference point near the mesh, so the sums stay well conditioned.
    """
    pts = [p for tri in tris for p in tri]
    ref = [(min(p[i] for p in pts) + max(p[i] for p in pts)) / 2 for i in range(3)]
    V = 0.0
    S1 = [0.0, 0.0, 0.0]
    S2 = [[0.0] * 3 for _ in range(3)]
    for tri in tris:
        a, b, c = (sub(p, ref) for p in tri)
        v = (a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0])
             + a[2] * (b[0] * c[1] - b[1] * c[0])) / 6.0
        s = [a[i] + b[i] + c[i] for i in range(3)]
        V += v
        for i in range(3):
            S1[i] += v * s[i] / 4.0
            for j in range(3):
                S2[i][j] += v / 20.0 * (s[i] * s[j] + a[i] * a[j] + b[i] * b[j] + c[i] * c[j])
    if V < 0:   # inward-facing triangles: every integral flips sign
        V, S1, S2 = -V, [-x for x in S1], [[-x for x in r] for r in S2]
    if V <= 0:
        return 0.0, ref, [[0.0] * 3 for _ in range(3)]
    com_r = [x / V for x in S1]
    C = [[S2[i][j] - V * com_r[i] * com_r[j] for j in range(3)] for i in range(3)]
    rho = mass / V
    trace = C[0][0] + C[1][1] + C[2][2]
    inertia = [[rho * ((trace if i == j else 0.0) - C[i][j]) for j in range(3)] for i in range(3)]
    return V, [com_r[i] + ref[i] for i in range(3)], inertia


def write_stl(path, tris_mm):
    with open(path, "wb") as f:
        f.write(b"OstrBotExport".ljust(80, b"\0"))
        f.write(struct.pack("<I", len(tris_mm)))
        for a, b, c in tris_mm:
            f.write(struct.pack("<12fH", 0, 0, 0, *a, *b, *c, 0))


# ------------------------------------------------------------- Fusion readers

def _flag(obj, attr):
    """A Fusion boolean that may be missing in this API version: missing counts as on."""
    try:
        return bool(getattr(obj, attr))
    except Exception:
        return True


def chain(occ):
    """The occurrence and every occurrence above it."""
    out = []
    while occ is not None:
        out.append(occ)
        try:
            occ = occ.assemblyContext
        except Exception:
            occ = None
    return out


def body_visible(body, owner):
    return (_flag(body, "isLightBulbOn") and _flag(owner.component, "isBodiesFolderLightBulbOn")
            and all(_flag(o, "isLightBulbOn") for o in chain(owner)))


def world_triangles(body, owner):
    """The body's mesh in world coordinates (cm), as a list of triangles.

    The vertices of a body proxy are in root space; the mesh may come in root space or in
    the body's own component space. Whichever puts the vertices on the mesh is taken.
    """
    calc = body.meshManager.createMeshCalculator()
    try:
        calc.setQuality(adsk.fusion.TriangleMeshQualityOptions.NormalQualityTriangleMesh)
    except Exception:
        pass   # the calculator's default quality
    mesh = calc.calculate()
    c = list(mesh.nodeCoordinatesAsDouble)
    nodes = [(c[i], c[i + 1], c[i + 2]) for i in range(0, len(c), 3)]
    idx = list(mesh.nodeIndices)
    R, t = frame(owner.transform2)
    candidates = {"root": nodes, "component": [tuple(x + y for x, y in zip(matvec(R, p), t)) for p in nodes]}
    refs = [tuple(v.geometry.asArray()) for v in list(body.vertices)[:12]]
    if refs:
        def err(pts):
            return max(min(sum((r[i] - p[i]) ** 2 for i in range(3)) for p in pts) for r in refs) ** 0.5
    else:   # no vertices (a sphere, a torus): compare bounding-box centres
        bb = body.boundingBox
        centre = [(a + b) / 2 for a, b in zip(bb.minPoint.asArray(), bb.maxPoint.asArray())]

        def err(pts):
            mid = [(min(p[i] for p in pts) + max(p[i] for p in pts)) / 2 for i in range(3)]
            return sum((m - c_) ** 2 for m, c_ in zip(mid, centre)) ** 0.5
    errors = {k: err(v) for k, v in candidates.items()}
    best = min(errors, key=errors.get)
    if errors[best] > PLACE_TOL:
        raise RuntimeError("mesh of %s does not match its vertices (%s)" % (
            body.name, ", ".join("%s %.3g cm" % kv for kv in errors.items())))
    pts = candidates[best]
    return [(pts[idx[i]], pts[idx[i + 1]], pts[idx[i + 2]]) for i in range(0, len(idx), 3)]


def body_mass(body):
    for getter in (lambda: body.getPhysicalProperties(adsk.fusion.CalculationAccuracy.HighCalculationAccuracy),
                   lambda: body.physicalProperties):
        try:
            return float(getter().mass)
        except Exception:
            continue
    return None


def joint_origin(j):
    """World point (cm) of the joint frame, as ACDC4Robot reads it."""
    g = j.geometry if hasattr(j, "geometry") else j.geometryOrOriginTwo
    if isinstance(g, adsk.fusion.JointOrigin):
        g = g.geometry
    if g is None:
        return None
    return list(g.origin.asArray())


def joint_limits(motion, kind):
    lim = motion.rotationLimits if kind == "revolute" else motion.slideLimits
    if not (lim.isMinimumValueEnabled and lim.isMaximumValueEnabled):
        return None
    scale = 1.0 if kind == "revolute" else 0.01   # rad; cm -> m
    return [lim.minimumValue * scale, lim.maximumValue * scale]


# --------------------------------------------------------------------- export

def export(design, out_root):
    """Read the design, write <out_root>/<design>/ unless something is wrong. Returns the report."""
    root = design.rootComponent
    robot = export_name(root.name) or "robot"
    out = os.path.join(out_root, robot)
    errors, warnings = [], []
    report = {"tool": TITLE, "design": root.name, "links": {}, "joints": [], "skipped_joints": [],
              "hidden": [], "errors": errors, "warnings": warnings}

    if root.bRepBodies.count:
        warnings.append("%d body/bodies directly in the root component are not exported; "
                        "put them in a component" % root.bRepBodies.count)

    # Links: visible top-level occurrences and their visible parts.
    links = {}
    for top in list(root.occurrences):
        if not _flag(top, "isLightBulbOn"):
            report["hidden"].append(top.fullPathName)
            continue
        parts = []

        def walk(occ):
            if not _flag(occ, "isLightBulbOn"):
                report["hidden"].append(occ.fullPathName)
                return
            bodies = []
            for b in list(occ.bRepBodies):
                if not body_visible(b, occ):
                    report["hidden"].append("%s/%s" % (occ.fullPathName, b.name))
                elif not _flag(b, "isSolid"):
                    warnings.append("%s/%s is not a solid and is left out" % (occ.fullPathName, b.name))
                else:
                    bodies.append(b)
            if bodies:
                parts.append({"occ": occ, "bodies": bodies})
            for ch in list(occ.childOccurrences):
                walk(ch)

        walk(top)
        if parts:
            links[top.fullPathName] = {"top": top, "parts": parts}
        else:
            warnings.append("%s has no visible solid body and is left out" % top.fullPathName)
    if not links:
        errors.append("no visible component with solid bodies")
        return _finish(report, out, None)

    # Geometry and mass of every part.
    for name, link in links.items():
        for p in link["parts"]:
            tris, mass, moment = [], 0.0, [0.0, 0.0, 0.0]
            for b in p["bodies"]:
                try:
                    tb = world_triangles(b, p["occ"])
                except Exception as exc:
                    errors.append("%s/%s: %s" % (p["occ"].fullPathName, b.name, exc))
                    continue
                m = body_mass(b)
                vol, com_b, _ = mass_properties(tb, 1.0)
                if m is None or m <= 0:
                    m = vol * FALLBACK_DENSITY
                tris += tb
                mass += m
                moment = [moment[i] + m * com_b[i] for i in range(3)]
            p["name"] = export_name(p["occ"].fullPathName)
            p["frame"] = frame(p["occ"].transform2)
            p["tris"] = tris
            p["mass"] = mass
            if not tris:
                continue
            p["volume"], p["com"], p["inertia"] = mass_properties(tris, mass)
            if p["volume"] <= 0:
                errors.append("%s: its mesh encloses no volume" % p["name"])
            # Placement check against Fusion's own centre of mass (world coordinates, as
            # ACDC4Robot uses it), where the occurrence is exactly what was meshed.
            if (mass > 0 and p["occ"].childOccurrences.count == 0
                    and len(p["bodies"]) == p["occ"].bRepBodies.count):
                try:
                    fc = list(p["occ"].getPhysicalProperties(
                        adsk.fusion.CalculationAccuracy.HighCalculationAccuracy).centerOfMass.asArray())
                except Exception:
                    fc = None
                if fc is not None:
                    ours = [x / mass for x in moment]
                    pts = [q for tri in tris for q in tri]
                    size = max(max(q[i] for q in pts) - min(q[i] for q in pts) for i in range(3))
                    off = sum((a - b) ** 2 for a, b in zip(ours, fc)) ** 0.5
                    if off > max(0.05, 0.02 * size):
                        errors.append("%s: the mesh sits %.2f cm from Fusion's centre of mass; "
                                      "placement is wrong, please report" % (p["name"], off))
        tops = [p for p in link["parts"] if p["occ"].fullPathName == name]
        link["main"] = tops[0] if tops else max(link["parts"], key=lambda p: p["mass"])
        report["links"][name] = {
            "main": link["main"]["name"],
            "parts": [{"name": p["name"], "bodies": [b.name for b in p["bodies"]],
                       "fusion_mass_g": round(p["mass"] * 1000, 3)} for p in link["parts"]],
        }
    if errors:
        return _finish(report, out, None)

    # Joints of the root component only.
    def link_of(occ):
        if occ is None:
            return None
        top = occ.fullPathName.split("+")[0]
        return top if top in links else None

    parent_of = {}
    for j in list(root.joints) + list(root.asBuiltJoints):
        rec = {"name": j.name, "export_name": export_name(j.name)}
        try:
            suppressed = bool(j.isSuppressed)
        except Exception:
            suppressed = False
        if suppressed:
            report["skipped_joints"].append(dict(rec, reason="suppressed"))
            continue
        try:
            kind = JOINT_TYPES.get(j.jointMotion.jointType, "unknown")
            one, two = j.occurrenceOne, j.occurrenceTwo
        except Exception as exc:
            errors.append("joint %s cannot be read (%s); recreate it" % (j.name, exc))
            continue
        child, parent = link_of(one), link_of(two)
        rec.update(type=kind, child=child, parent=parent)
        if one is None or two is None:
            errors.append("joint %s is attached to the root component; join two components" % j.name)
            continue
        if child is None or parent is None:
            report["skipped_joints"].append(dict(rec, reason="attached to a hidden or empty component"))
            continue
        if child == parent:
            report["skipped_joints"].append(dict(rec, reason="both ends in %s" % child))
            continue
        if kind not in ("rigid", "revolute", "slider"):
            errors.append("joint %s is %s; only rigid, revolute and slider joints are exported" % (j.name, kind))
            continue
        if kind != "rigid":
            origin = joint_origin(j)
            if origin is None:
                errors.append("joint %s has no origin geometry; recreate it" % j.name)
                continue
            vec = j.jointMotion.rotationAxisVector if kind == "revolute" else j.jointMotion.slideDirectionVector
            rec.update(origin_cm=origin, axis=list(vec.asArray()), range=joint_limits(j.jointMotion, kind))
            if DEFAULT_JOINT_NAME.match(j.name.strip()):
                warnings.append("joint %s still has Fusion's default name; give it the robot's joint name" % j.name)
        if child in parent_of:
            errors.append("%s has two parents: %s (joint %s) and %s (joint %s); occurrence one is the child" % (
                child, parent_of[child][0], parent_of[child][1]["name"], parent, j.name))
            continue
        parent_of[child] = (parent, rec)
        report["joints"].append(rec)

    names = [r["export_name"] for r in report["joints"] if r["type"] != "rigid"]
    for n in sorted(set(x for x in names if names.count(x) > 1)):
        errors.append("two joints export as %s; give every joint a unique name" % n)
    roots = [n for n in links if n not in parent_of]
    if len(roots) != 1:
        errors.append("the links must form one tree, but %d have no parent: %s" % (len(roots), ", ".join(roots)))
    for n in links:   # a cycle never reaches a root
        seen, k = set(), n
        while k in parent_of and k not in seen:
            seen.add(k)
            k = parent_of[k][0]
        if k in seen:
            errors.append("the joints form a loop through %s" % n)
            break
    report["root"] = roots[0] if len(roots) == 1 else None
    if errors:
        return _finish(report, out, None)

    # MJCF in ACDC4Robot's layout.
    mj = ET.Element("mujoco", {"model": robot})
    ET.SubElement(mj, "compiler", {"angle": "radian", "eulerseq": "XYZ", "inertiafromgeom": "false"})
    ET.SubElement(mj, "option", {"timestep": "0.002", "integrator": "implicitfast"})
    asset = ET.SubElement(mj, "asset")
    world = ET.SubElement(mj, "worldbody")
    ET.SubElement(world, "light", {"directional": "true", "pos": "-0.5 0.5 3", "dir": "0 0 -1"})
    children = {}
    for c, (p, rec) in parent_of.items():
        children.setdefault(p, []).append((c, rec))
    meshes = []

    def body_el(parent_el, part, rel):
        R, t = rel
        el = ET.SubElement(parent_el, "body", {"name": part["name"], "pos": fmt(t, 0.01), "quat": fmt(quat(R))})
        return el

    def fill(el, part):
        ET.SubElement(el, "geom", {"name": part["name"] + "_geom", "type": "mesh", "mesh": part["name"],
                                   "pos": "0 0 0", "euler": "0 0 0",
                                   "contype": "0", "conaffinity": "0", "group": "2"})
        R = part["frame"][0]
        I = matmul(tmatmul(R, part["inertia"]), R)   # R^T I R: world axes -> part axes
        ET.SubElement(el, "inertial", {
            "mass": "%.9g" % part["mass"], "pos": fmt(to_local(part["frame"], part["com"]), 0.01),
            "fullinertia": fmt([I[0][0], I[1][1], I[2][2], I[0][1], I[0][2], I[1][2]], 1e-4),
        })
        ET.SubElement(asset, "mesh", {"name": part["name"], "file": "meshes/%s.stl" % part["name"],
                                      "scale": "0.001 0.001 0.001"})
        meshes.append(part)

    def emit(name, parent_el, parent_frame, rec):
        link = links[name]
        main = link["main"]
        rel = main["frame"] if parent_frame is None else relative(parent_frame, main["frame"])
        el = body_el(parent_el, main, rel)
        if rec is not None and rec["type"] != "rigid":
            attrs = {"name": rec["export_name"], "type": "hinge" if rec["type"] == "revolute" else "slide",
                     "axis": fmt(tmatvec(main["frame"][0], rec["axis"])),
                     "pos": fmt(to_local(main["frame"], rec["origin_cm"]), 0.01)}
            if rec["range"] is not None:
                attrs.update(range=fmt(rec["range"]), limited="true")
            ET.SubElement(el, "joint", attrs)
        fill(el, main)
        for part in link["parts"]:
            if part is not main:
                fill(body_el(el, part, relative(main["frame"], part["frame"])), part)
        for c, crec in sorted(children.get(name, []), key=lambda x: x[0]):
            emit(c, el, main["frame"], crec)

    emit(report["root"], world, None, None)
    return _finish(report, out, (mj, meshes))


def _finish(report, out, model):
    os.makedirs(out, exist_ok=True)
    if model is not None:
        mj, meshes = model
        mesh_dir = os.path.join(out, "meshes")
        if os.path.isdir(mesh_dir):
            shutil.rmtree(mesh_dir)
        os.makedirs(mesh_dir)
        for part in meshes:
            tris = [[[x * 10.0 for x in to_local(part["frame"], p)] for p in tri] for tri in part["tris"]]
            write_stl(os.path.join(mesh_dir, part["name"] + ".stl"), tris)
        ET.indent(mj, space="    ")
        ET.ElementTree(mj).write(os.path.join(out, os.path.basename(out) + ".xml"), encoding="utf-8")
        report["mjcf"] = os.path.join(out, os.path.basename(out) + ".xml")
        report["meshes"] = len(meshes)
    report["passed"] = model is not None
    with open(os.path.join(out, "ostrbot-export-report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    report["dir"] = out
    return report


# ------------------------------------------------------------------------ UI

def _summary(report):
    lines = []
    if report["passed"]:
        moving = sum(1 for j in report["joints"] if j["type"] != "rigid")
        lines.append("已导出 %s" % report["mjcf"])
        lines.append("连杆 %d 个，活动关节 %d 个，网格 %d 个；根连杆：%s" % (
            len(report["links"]), moving, report["meshes"], report["root"]))
    else:
        lines.append("导出失败（%d 个错误），只写了报告：" % len(report["errors"]))
        lines += ["- " + e for e in report["errors"][:12]]
        if len(report["errors"]) > 12:
            lines.append("……其余见报告")
    lines.append("隐藏而未导出：%d 项；跳过的关节：%d 个" % (len(report["hidden"]), len(report["skipped_joints"])))
    if report["warnings"]:
        lines.append("提醒 %d 条：" % len(report["warnings"]))
        lines += ["- " + w for w in report["warnings"][:8]]
    lines.append("报告：%s" % os.path.join(report["dir"], "ostrbot-export-report.json"))
    return "\n".join(lines)


def run(context):
    ui = None
    try:
        app = adsk.core.Application.get()
        ui = app.userInterface
        design = adsk.fusion.Design.cast(app.activeProduct)
        if not design:
            ui.messageBox("请先打开一个设计。", TITLE)
            return
        start = DEFAULT_DIR
        try:
            with open(STATE_FILE, encoding="utf-8") as f:
                start = json.load(f).get("dir", start)
        except Exception:
            pass
        dlg = ui.createFolderDialog()
        dlg.title = "选择导出目录（会在里面建 <设计名> 文件夹）"
        if os.path.isdir(start):
            dlg.initialDirectory = start
        if dlg.showDialog() != adsk.core.DialogResults.DialogOK:
            return
        try:
            with open(STATE_FILE, "w", encoding="utf-8") as f:
                json.dump({"dir": dlg.folder}, f)
        except Exception:
            pass
        report = export(design, dlg.folder)
        ui.messageBox(_summary(report), TITLE)
    except Exception:
        if ui:
            ui.messageBox("出错了：\n%s" % traceback.format_exc(), TITLE)
