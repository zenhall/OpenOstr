"""Render the simulation picture on the project home page (docs/images/ostrbot-sim.jpg).

The robot model is loaded as it is; only the stage (floor, sky, lights) and the
colours of a few printed parts are set here, so the picture follows the model.

    python scripts/render_cover.py
    python scripts/render_cover.py --azimuth 142 --elevation -14 --out /tmp/cover.jpg
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]

STAGE = """
<mujoco model="cover">
  <include file="robot.xml"/>
  <visual>
    <global offwidth="{w}" offheight="{h}" fovy="{fovy}"/>
    <quality shadowsize="8192" offsamples="8"/>
    <headlight diffuse="0.30 0.30 0.30" ambient="0.34 0.34 0.34" specular="0.05 0.05 0.05"/>
    <map znear="0.02" zfar="60" shadowclip="1.2"/>
    <rgba haze="0.93 0.94 0.95 1"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.86 0.89 0.93" rgb2="0.97 0.97 0.97" width="256" height="256"/>
    <texture type="2d" name="stage" builtin="checker" mark="edge" rgb1="0.80 0.80 0.78" rgb2="0.785 0.785 0.765"
             markrgb="0.72 0.72 0.70" width="400" height="400"/>
    <material name="stage" texture="stage" texuniform="true" texrepeat="10 10"/>
  </asset>
  <worldbody>
    <light pos="0.5 -0.7 1.6" dir="-0.28 0.42 -1" directional="true" diffuse="0.60 0.60 0.58" specular="0.12 0.12 0.12"/>
    <geom name="stage" type="plane" size="0 0 0.05" material="stage" contype="0" conaffinity="0"/>
  </worldbody>
</mujoco>
"""

# Colours of the robot in the photo next to it: green trunk and head, red upper mouth, the rest white.
GREEN = (0.20, 0.62, 0.33, 1.0)
RED = (0.80, 0.20, 0.18, 1.0)
WHITE = (0.93, 0.93, 0.91, 1.0)
DARK = (0.13, 0.13, 0.14, 1.0)
SILICONE = (0.84, 0.86, 0.86, 1.0)
GREEN_PARTS = ("trunk", "trunk_bat_shell", "trunk_base_link_xiao", "head_yaw", "head_roll", "head_roll_head_back")
RED_PARTS = ("mouth_up",)
SOLE_PARTS = ("left_foot_guijiaomirror", "right_foot_guijiao")


def load(model_dir: Path, width: int, height: int, fovy: float) -> mujoco.MjModel:
    cwd = os.getcwd()
    os.chdir(model_dir)          # robot.xml and its meshdir are relative to the model folder
    try:
        return mujoco.MjModel.from_xml_string(STAGE.format(w=width, h=height, fovy=fovy))
    finally:
        os.chdir(cwd)


def colour(m: mujoco.MjModel) -> None:
    printed = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_MATERIAL, "printed")
    servo = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_MATERIAL, "servo")
    for g in range(m.ngeom):
        if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        mesh = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_MESH, m.geom_dataid[g])
        mat = m.geom_matid[g]
        m.geom_matid[g] = -1
        if mesh in GREEN_PARTS:
            m.geom_rgba[g] = GREEN
        elif mesh in RED_PARTS:
            m.geom_rgba[g] = RED
        elif mesh in SOLE_PARTS:
            m.geom_rgba[g] = SILICONE
        elif mat == servo:
            m.geom_rgba[g] = DARK
        elif mat == printed:
            m.geom_rgba[g] = WHITE
        else:
            m.geom_matid[g] = mat      # board, battery: keep the model's material


def stand(m: mujoco.MjModel, d: mujoco.MjData, pose: dict[str, float]) -> None:
    mujoco.mj_resetData(m, d)
    for name, q in pose.items():
        d.qpos[m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name)]] = q
    d.qpos[2] = 0.3
    mujoco.mj_forward(m, d)
    low = np.inf                 # lowest corner of the two sole boxes
    for name in ("left_foot_collision", "right_foot_collision"):
        g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, name)
        r = d.geom_xmat[g].reshape(3, 3)
        for s in np.array(np.meshgrid([-1, 1], [-1, 1], [-1, 1])).T.reshape(-1, 3):
            low = min(low, (d.geom_xpos[g] + r @ (s * m.geom_size[g]))[2])
    d.qpos[2] -= low
    mujoco.mj_forward(m, d)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="models/robot_v17_flat")
    ap.add_argument("--pose", default="configs/poses/v17_ff35n3.json")
    ap.add_argument("--out", default="docs/images/ostrbot-sim.jpg")
    ap.add_argument("--width", type=int, default=1200)
    ap.add_argument("--height", type=int, default=1600)
    ap.add_argument("--azimuth", type=float, default=218.0)
    ap.add_argument("--elevation", type=float, default=-18.0)
    ap.add_argument("--distance", type=float, default=0.54)
    ap.add_argument("--fovy", type=float, default=32.0)
    ap.add_argument("--lookat-z", type=float, default=0.112)
    args = ap.parse_args()

    ss = 2                       # render at twice the size, then scale down
    m = load(ROOT / args.model, args.width * ss, args.height * ss, args.fovy)
    colour(m)
    d = mujoco.MjData(m)
    stand(m, d, json.loads((ROOT / args.pose).read_text()))

    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = (d.qpos[0], d.qpos[1], args.lookat_z)
    cam.azimuth, cam.elevation, cam.distance = args.azimuth, args.elevation, args.distance
    opt = mujoco.MjvOption()
    opt.geomgroup[:] = 0
    opt.geomgroup[0] = opt.geomgroup[2] = 1      # stage and visual meshes, no collision boxes

    r = mujoco.Renderer(m, height=args.height * ss, width=args.width * ss)
    r.update_scene(d, camera=cam, scene_option=opt)
    img = Image.fromarray(r.render()).resize((args.width, args.height), Image.LANCZOS)
    out = Path(args.out)
    out = out if out.is_absolute() else ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    img.save(out, quality=90, optimize=True)
    print(out, img.size)


if __name__ == "__main__":
    main()
