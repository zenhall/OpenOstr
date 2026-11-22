"""The walking model for MuJoCo Warp, derived from the CPU one without touching it.

Changes, written to a copy of the model directory (scene.xml and robot.xml
edited, the meshes linked):

- the convex hull of every colliding mesh capped at `maxhullvert` vertices: the
  CAD soles' hulls have 4440, and every hull-vs-terrain test walks them;
- floor "plane" (the default): the heightfield floor replaced by a plane. Warp
  collides a heightfield with boxes and meshes through GJK/EPA, which on this
  robot's thin foot pads now and then reports contacts 7-10 mm deep that the CPU
  finds 2 mm deep, more and deeper the further the foot is from the heightfield's
  centre (metres deep 28 m out, 2026-10-19). On a plane Warp and the CPU agree to
  1e-7 after 0.2 s. The CPU env's floor bumps (randomize.terrain) are lost.
- floor "hfield": the heightfield grown from 2 m to `tiles` x `tiles` tiles of
  `tile_size` m at the same 2.5 cm grid. Warp shares one heightfield between all
  worlds, so the env draws one terrain per tile and starts each episode on a
  random tile instead of redrawing the floor (8 m tiles: at 0.3 m/s for 12 s the
  robot walks 3.6 m).
"""

from __future__ import annotations

import re
import tempfile
from pathlib import Path

import mujoco

REPO = Path(__file__).resolve().parents[2]

DEFAULTS = {"maxhullvert": 64, "floor": "plane", "tiles": 8, "tile_size": 8.0}


def gpu_settings(cfg: dict) -> dict:
    """The config's `gpu` section over the defaults.

    Without gpu.tile_size a heightfield tile is as wide as the CPU env's floor,
    2 x sim.terrain_half_size (walk_env.load_scene), when the config sets that.
    """
    out = {**DEFAULTS, **(cfg.get("gpu") or {})}
    half = (cfg.get("sim") or {}).get("terrain_half_size")
    if half and "tile_size" not in (cfg.get("gpu") or {}):
        out["tile_size"] = 2.0 * float(half)
    return out


def _collision_meshes(scene: Path) -> list[str]:
    m = mujoco.MjModel.from_xml_path(str(scene))
    out = []
    for g in range(m.ngeom):
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and (m.geom_contype[g] or m.geom_conaffinity[g]):
            out.append(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_MESH, int(m.geom_dataid[g])))
    return sorted(set(out))


def gpu_model_dir(model_dir: str | Path, maxhullvert: int = 64, floor: str = "plane", tiles: int = 8,
                  tile_size: float = 8.0, floor_z: float = 0.0, cache: Path | None = None) -> Path:
    """Directory of the derived model (scene.xml, robot.xml, assets -> the original's).

    floor_z: height of the heightfield's frame. The env lifts every tile's start patch to
    the same elevation and sinks the floor by it here, once: moving the floor per world
    at run time (Model.geom_pos) gives Warp's heightfield collision contacts metres deep.
    """
    src = REPO / model_dir
    floor_z = float(floor_z) + 0.0          # no "-0" in the directory name
    if floor not in ("plane", "hfield"):
        raise ValueError(f"gpu.floor must be plane or hfield, not {floor!r}")
    key = (f"{src.name}_hull{maxhullvert}_plane" if floor == "plane"
           else f"{src.name}_hull{maxhullvert}_tiles{tiles}x{tile_size:g}_z{floor_z * 1e3:g}mm")
    out = (cache or Path(tempfile.gettempdir()) / "ostrbot_gpu_models") / key
    out.mkdir(parents=True, exist_ok=True)

    robot = (src / "robot.xml").read_text()
    if maxhullvert and maxhullvert > 0:
        for name in _collision_meshes(src / "scene.xml"):
            pat = re.compile(rf'(<mesh name="{re.escape(name)}"[^>]*?)(\s*/>)')
            if not pat.search(robot):
                raise ValueError(f"mesh {name!r} not found in {src / 'robot.xml'}")
            robot = pat.sub(rf'\1 maxhullvert="{int(maxhullvert)}"\2', robot, count=1)

    scene = (src / "scene.xml").read_text()
    hf = re.search(r'<hfield name="terrain" nrow="(\d+)" ncol="(\d+)" size="([^"]+)"\s*/>', scene)
    if hf and floor == "plane":
        geom = re.search(r'<geom name="floor"[^>]*?/>', scene, re.S)
        if geom is None or 'type="hfield" hfield="terrain"' not in geom.group(0):
            raise ValueError("cannot find the heightfield floor geom in scene.xml")
        scene = scene.replace(geom.group(0), geom.group(0).replace(
            'type="hfield" hfield="terrain"', 'type="plane" size="0 0 0.05"'))
    elif hf:
        nrow, ncol = int(hf.group(1)), int(hf.group(2))
        sx, sy, top, base = (float(v) for v in hf.group(3).split())
        cell = 2.0 * sx / (ncol - 1)
        if abs(cell - 2.0 * sy / (nrow - 1)) > 1e-9:
            raise ValueError("terrain cells are not square")
        per_tile = int(round(tile_size / cell))
        n = tiles * per_tile + 1
        half = 0.5 * tiles * per_tile * cell
        scene = scene.replace(hf.group(0),
                              f'<hfield name="terrain" nrow="{n}" ncol="{n}" size="{half:g} {half:g} {top:g} {base:g}"/>')
        if floor_z:
            fg = re.search(r'<geom name="floor"[^>]*?/>', scene, re.S)
            if fg is None or " pos=" in fg.group(0):
                raise ValueError("cannot place the floor geom in scene.xml")
            scene = scene.replace(fg.group(0), fg.group(0).replace(
                '<geom name="floor"', f'<geom name="floor" pos="0 0 {floor_z:g}"', 1))

    for name, text in (("robot.xml", robot), ("scene.xml", scene)):
        path = out / name
        if not path.exists() or path.read_text() != text:
            path.write_text(text)
    link = out / "assets"
    if not link.exists():
        link.symlink_to((src / "assets").resolve(), target_is_directory=True)
    return out
