#!/usr/bin/env python3
"""Render the pictures docs/02-assembly-calibration.md shows, from the calibration model:

    python scripts/render_joint_guide.py            # writes docs/images/

  zero-front.png, zero-side.png   the CAD zero pose every servo is assembled and zeroed to
  joints.png                      15 panels: each joint at +20 deg, with its ID, axis (red) and + arc (yellow)

No hardware and no window (offscreen). Run it again after the model or the IDs change.
"""

from __future__ import annotations

import argparse
import math
import sys
import tempfile
from pathlib import Path

import yaml
from PIL import Image

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from ostrbot.joint_view import JointView  # noqa: E402
from ostrbot.setup_model import setup_model  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=str(REPO / "models" / "robot_v13" / "scene.xml"))
    p.add_argument("--calib", default=str(REPO / "configs" / "robot_v13_servos.yaml"))
    p.add_argument("--out", default=str(REPO / "docs" / "images"))
    p.add_argument("--angle", type=float, default=20.0, help="joint angle in the panels, deg")
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        model, _ = setup_model(Path(args.model), Path(tmp))
        view = JointView(model, viewer=False)
        joints = yaml.safe_load(Path(args.calib).read_text())["joints"]
        view.ids = {n: joints[n]["id"] for n in view.joints if n in joints}

        # The model's +x is forward: azimuth 180 looks at its front, 90 at its left side.
        view.focus(None)
        view.zero()
        g = view.m.vis.global_
        ortho, fovy = g.orthographic, g.fovy
        g.orthographic, g.fovy = 1, 1.35 * view.size  # no perspective: both feet on one line
        for name, azimuth in (("zero-front", 180.0), ("zero-side", 90.0)):
            print("wrote", view.snapshot(out / f"{name}.png", 720, 720, azimuth, 0.0))
        g.orthographic, g.fovy = ortho, fovy

        panels = []
        for n in view.joints:
            view.zero()
            view.focus(n)
            view.set_q({n: math.radians(args.angle)})
            f = view.snapshot(Path(tmp) / f"{n}.png", 800, 640, 135.0, -18.0, distance=3.0)
            panels.append(Image.open(f).convert("RGB"))
        cols = 5
        rows = math.ceil(len(panels) / cols)
        w, h = panels[0].size
        sheet = Image.new("RGB", (cols * w, rows * h))
        for i, im in enumerate(panels):
            sheet.paste(im, ((i % cols) * w, (i // cols) * h))
        sheet = sheet.resize((cols * w // 2, rows * h // 2), Image.LANCZOS)
        sheet.save(out / "joints.png")
        print("wrote", out / "joints.png")


if __name__ == "__main__":
    main()
