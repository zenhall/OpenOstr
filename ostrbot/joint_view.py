"""3D view of an MJCF for the servo bring-up: which joint, which way it turns.

Loads any MJCF and shows it in MuJoCo's passive viewer (needs `mjpython` on macOS)
with, for the joint in focus:

- the link it turns in green, everything riding on that link in pale green;
- its rotation axis as a red arrow and its positive direction (right-hand rule)
  as a yellow arc with an arrowhead;
- a label with the joint, its servo ID and its angle.

The pose of every hinge joint comes from a `source` callable (the real servos,
through the calibration) or stays at q = 0, the CAD pose; `demo` swings one joint
on its own so it can be found at a glance. Kinematics only, no physics: the
trunk is held in the air, as the real robot is during calibration.

Rendering runs in its own thread; the flows set state from theirs. Without a
viewer (tests, `--no-viewer`) the same state is kept and `snapshot` renders it
offscreen.
"""

from __future__ import annotations

import math
import threading
import time
from pathlib import Path
from typing import Callable, Optional

import mujoco
import numpy as np

GREEN = np.array([0.15, 0.78, 0.30, 1.0], dtype=np.float32)
PALE = np.array([0.62, 0.90, 0.66, 1.0], dtype=np.float32)
YELLOW = np.array([1.0, 0.82, 0.05, 1.0], dtype=np.float32)
RED = np.array([0.90, 0.15, 0.15, 1.0], dtype=np.float32)


def short(name: str) -> str:
    """'left_hip_pitch' -> 'L hip_pitch'."""
    for side, tag in (("left_", "L "), ("right_", "R ")):
        if name.startswith(side):
            return tag + name[len(side):]
    return name


class JointView:
    def __init__(self, path: Path, viewer: bool = True, lift: float = 0.03, fps: float = 30.0):
        self.path = Path(path)
        self.m = mujoco.MjModel.from_xml_path(str(self.path))
        self.d = mujoco.MjData(self.m)
        m = self.m
        self.joints = [m.joint(j).name for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
        self.jid = {n: m.joint(n).id for n in self.joints}
        self.qadr = {n: int(m.jnt_qposadr[self.jid[n]]) for n in self.joints}
        self.base = m.qpos0.copy()
        free = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
        if free:
            self.base[m.jnt_qposadr[free[0]] + 2] += lift  # hang it above the floor
        self._rgba0 = m.geom_rgba.copy()
        self._mat0 = m.geom_matid.copy()
        self._links: dict[str, tuple[list[int], list[int]]] = {}
        self._lift_scale()

        self.ids: dict[str, int] = {}
        self.source: Optional[Callable[[], dict[str, float]]] = None
        self.all_labels = False
        self._q = dict.fromkeys(self.joints, 0.0)
        self._focus: Optional[str] = None
        self._note = ""
        self._demo: Optional[tuple[str, float, float, bool, Optional[float]]] = None
        self._lock = threading.Lock()
        self._viewer = None
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._period = 1.0 / fps
        self._want_viewer = viewer

    # ------------------------------------------------------------------ model facts

    def _lift_scale(self) -> None:
        d = mujoco.MjData(self.m)
        d.qpos[:] = self.base
        mujoco.mj_kinematics(self.m, d)
        pts = d.xpos[1:]
        self.center = pts.mean(axis=0)
        self.size = float(max(np.ptp(pts, axis=0).max(), 0.05))

    def link_bodies(self, name: str) -> tuple[list[int], list[int]]:
        """(bodies turned rigidly by this joint, bodies further down the chain)."""
        if name in self._links:
            return self._links[name]
        m = self.m
        root = int(m.jnt_bodyid[self.jid[name]])
        has_joint = set(int(b) for b in m.jnt_bodyid)
        link, rest, stack = [], [], [(root, True)]
        while stack:
            b, rigid = stack.pop()
            rigid = rigid and (b == root or b not in has_joint)
            (link if rigid else rest).append(b)
            stack.extend((k, rigid) for k in range(m.nbody) if m.body_parentid[k] == b and k != b)
        self._links[name] = (link, rest)
        return link, rest

    def axis_world(self, name: str) -> np.ndarray:
        d = mujoco.MjData(self.m)
        d.qpos[:] = self.base
        mujoco.mj_kinematics(self.m, d)
        return d.xaxis[self.jid[name]].copy()

    def joint_range(self, name: str) -> Optional[tuple[float, float]]:
        j = self.jid[name]
        return tuple(float(v) for v in self.m.jnt_range[j]) if self.m.jnt_limited[j] else None

    # ------------------------------------------------------------------ state, from any thread

    def set_q(self, q: dict[str, float]) -> None:
        with self._lock:
            self._q.update({k: v for k, v in q.items() if k in self._q})

    def zero(self) -> None:
        with self._lock:
            self._q = dict.fromkeys(self.joints, 0.0)

    def focus(self, name: Optional[str], note: str = "") -> None:
        with self._lock:
            self._focus, self._note = name, note

    def demo(self, name: str, amplitude: float = 0.4, positive: bool = False,
             duration: Optional[float] = None) -> None:
        """Swing `name` on its own: +-amplitude, or 0 -> +amplitude -> 0 if `positive`."""
        with self._lock:
            self._demo = (name, amplitude, time.monotonic(), positive, duration)

    def stop_demo(self) -> None:
        with self._lock:
            self._demo = None

    # ------------------------------------------------------------------ composing a frame

    def _state(self):
        with self._lock:
            q = dict(self._q)
            focus, note, demo = self._focus, self._note, self._demo
        if self.source is not None:
            try:
                q.update(self.source())
            except Exception:  # a failed read must not kill the render thread
                pass
        if demo is not None:
            name, amp, t0, positive, duration = demo
            t = time.monotonic() - t0
            if duration is None or t < duration:
                phase = 2 * math.pi * t / 2.4
                q[name] = amp * (1 - math.cos(phase)) / 2 if positive else amp * math.sin(phase)
            else:
                q[name] = 0.0
        return q, focus, note

    def _apply(self, d: mujoco.MjData, q: dict[str, float], focus: Optional[str]) -> None:
        m = self.m
        d.qpos[:] = self.base
        for n, v in q.items():
            d.qpos[self.qadr[n]] = v
        mujoco.mj_forward(m, d)
        m.geom_rgba[:] = self._rgba0
        m.geom_matid[:] = self._mat0
        if focus is not None:
            link, rest = self.link_bodies(focus)
            for g in np.flatnonzero(m.geom_bodyid > 0):
                if m.geom_group[g] >= 3:
                    continue
                b = m.geom_bodyid[g]
                if b in link:
                    color = GREEN
                elif b in rest:
                    color = PALE
                else:  # the rest of the robot fades, so the joint and its arrows show through
                    mat = self._mat0[g]
                    color = (m.mat_rgba[mat] if mat >= 0 else self._rgba0[g]).copy()
                    color[3] = 0.25
                m.geom_matid[g] = -1
                m.geom_rgba[g] = color

    def _label(self, name: str, q: dict[str, float], note: str = "") -> str:
        sid = self.ids.get(name)
        text = f"{short(name)}" + (f"  ID{sid}" if sid is not None else "")
        text += f"  {math.degrees(q.get(name, 0.0)):+.1f}deg"
        return text + (f"  {note}" if note else "")

    def draw(self, scn: mujoco.MjvScene, d: mujoco.MjData, q: dict[str, float],
             focus: Optional[str], note: str) -> None:
        """Append the focus decorations to `scn` (the viewer's user_scn or a renderer's)."""
        s = self.size

        def add(kind, width, a, b, rgba, label=""):
            if scn.ngeom >= scn.maxgeom:
                return
            g = scn.geoms[scn.ngeom]
            mujoco.mjv_initGeom(g, kind, np.zeros(3), np.zeros(3), np.eye(3).flatten(), rgba)
            mujoco.mjv_connector(g, kind, width, a, b)
            if label:
                g.label = label
            scn.ngeom += 1

        def text(pos, label):
            if scn.ngeom >= scn.maxgeom:
                return
            g = scn.geoms[scn.ngeom]
            mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_LABEL, np.zeros(3), np.asarray(pos, float),
                                np.eye(3).flatten(), np.ones(4, dtype=np.float32))
            g.label = label
            scn.ngeom += 1

        if focus is not None:
            j = self.jid[focus]
            a, ax = d.xanchor[j].copy(), d.xaxis[j].copy()
            # Out along the axis line, on the side away from the robot: inside it the
            # arrows would be hidden by the parts.
            out = 1.0 if ax @ (a - d.xpos[1:].mean(axis=0)) >= 0 else -1.0
            c = a + out * 0.55 * s * ax
            add(mujoco.mjtGeom.mjGEOM_CAPSULE, 0.007 * s, a - out * 0.15 * s * ax, c, RED)
            # positive rotation: an arc about +axis (right-hand rule) ending in an arrowhead
            u = np.cross(ax, [0, 0, 1.0])
            if np.linalg.norm(u) < 0.3:
                u = np.cross(ax, [1.0, 0, 0])
            u /= np.linalg.norm(u)
            v = np.cross(ax, u)
            r = 0.2 * s
            ts = np.linspace(0, 1.5 * math.pi, 24)
            pts = [c + r * (math.cos(t) * u + math.sin(t) * v) for t in ts]
            for p0, p1 in zip(pts[:-1], pts[1:]):
                add(mujoco.mjtGeom.mjGEOM_CAPSULE, 0.012 * s, p0, p1, YELLOW)
            t = ts[-1]
            tangent = -math.sin(t) * u + math.cos(t) * v
            add(mujoco.mjtGeom.mjGEOM_ARROW, 0.02 * s, pts[-1], pts[-1] + 0.16 * s * tangent, YELLOW)
            text(pts[-1] + 0.2 * s * tangent, "+")
            text(c + np.array([0, 0, 0.3 * s]), self._label(focus, q, note))
        if self.all_labels:
            # Two columns beside the robot, left-leg joints on its left (+y), right on its right.
            top = d.xpos[1:, 2].max() + 0.1 * s
            row = {"left": 0, "right": 0}
            for n in self.joints:
                side = "right" if n.startswith("right_") else "left"
                y = d.xpos[1, 1] + (1.0 if side == "left" else -1.0) * 0.85 * s
                text([d.xpos[1, 0], y, top - 0.13 * s * row[side]], self._label(n, q))
                row[side] += 1

    # ------------------------------------------------------------------ running

    def start(self, key_callback: Optional[Callable[[int], None]] = None) -> "JointView":
        """`key_callback` gets the GLFW key code of every key pressed in the 3D window."""
        if self._want_viewer:
            try:
                from mujoco import viewer as mjviewer

                self._viewer = mjviewer.launch_passive(self.m, self.d, show_left_ui=False,
                                                       show_right_ui=False, key_callback=key_callback)
            except RuntimeError as exc:  # macOS without mjpython
                print(f"[3D] no viewer: {exc}\n[3D] run this script with .venv/bin/mjpython")
                self._viewer = None
            if self._viewer is not None:
                with self._viewer.lock():
                    cam = self._viewer.cam
                    cam.lookat[:] = self.center
                    cam.distance = 3.2 * self.size
                    cam.azimuth, cam.elevation = 135.0, -18.0
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def running(self) -> bool:
        return self._viewer is not None and self._viewer.is_running()

    def _loop(self) -> None:
        while not self._stop.is_set():
            t0 = time.monotonic()
            v = self._viewer
            if v is not None and v.is_running():
                q, focus, note = self._state()
                with v.lock():
                    self._apply(self.d, q, focus)
                    scn = v.user_scn
                    scn.ngeom = 0
                    self.draw(scn, self.d, q, focus, note)
                v.sync()
            time.sleep(max(0.0, self._period - (time.monotonic() - t0)))

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        if self._viewer is not None:
            self._viewer.close()
            self._viewer = None

    def snapshot(self, path: Path, width: int = 800, height: int = 600,
                 azimuth: float = 135.0, elevation: float = -18.0, distance: float = 3.2) -> Path:
        """Render the current state offscreen to a PNG."""
        from PIL import Image

        d = mujoco.MjData(self.m)
        q, focus, note = self._state()
        self._apply(d, q, focus)
        width = min(width, self.m.vis.global_.offwidth)
        height = min(height, self.m.vis.global_.offheight)
        with mujoco.Renderer(self.m, height, width) as r:
            cam = mujoco.MjvCamera()
            cam.lookat[:] = self.center
            cam.distance = distance * self.size
            cam.azimuth, cam.elevation = azimuth, elevation
            r.update_scene(d, cam)
            self.draw(r.scene, d, q, focus, note)
            Image.fromarray(r.render()).save(path)
        self.m.geom_rgba[:] = self._rgba0
        self.m.geom_matid[:] = self._mat0
        return Path(path)
