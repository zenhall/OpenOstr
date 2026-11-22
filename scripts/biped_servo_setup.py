#!/usr/bin/env python3
"""Biped servo bring-up against its MJCF: IDs, direction and CAD zero, with a 3D view.

Mac USB -> URT-2 -> servo bus, no ESP32. Run it with mjpython (MuJoCo's viewer
needs it on macOS):

    .venv/bin/mjpython scripts/biped_servo_setup.py view               # 3D only, no hardware
    .venv/bin/mjpython scripts/biped_servo_setup.py prep  [--port P]   # A: before assembly, one servo at a time
    .venv/bin/mjpython scripts/biped_servo_setup.py ids   [--port P]   # B: assembled, check ID <-> joint
    .venv/bin/mjpython scripts/biped_servo_setup.py calib [--port P]   # C: direction, CAD zero, sweep check
    .venv/bin/mjpython scripts/biped_servo_setup.py limits [--port P]  # mechanical stops (optional)
    .venv/bin/mjpython scripts/biped_servo_setup.py check [--port P]   # mirror + sweep with the saved file
    .venv/bin/mjpython scripts/biped_servo_setup.py jog   [--port P]   # live positions, move one joint by keys
    .venv/bin/mjpython scripts/biped_servo_setup.py bus   [--port P]   # read-only bus quality test, find bad wiring

--servo picks the servo model: em3 (EM-2030, the default) or sc0043. --model takes any
MJCF; its hinge joints are the joints. The default is the robot each servo is in: EM3,
robot v13 (models/robot_v13/scene.xml, 15 servos), calibrated into
configs/robot_v13_servos.yaml; SC0043, biped10 (10), into configs/biped10_servos.yaml
(the one run_biped.py reads). Joints a training model welds (v13's neck and head) are
given back their joints for the 3D (ostrbot/setup_model.py), as every one has a servo. --fake runs every stage against simulated
servos, to rehearse without hardware.

How to use it: docs/10-servo-setup-guide.md. The procedure, what each stage writes to
the servos and what was measured on the real ones: docs/08-servo-setup.md.
"""

from __future__ import annotations

import argparse
import atexit
import math
import os
import queue
import re
import select
import shutil
import sys
import termios
import threading
import time
import tty
from collections import deque
from contextlib import contextmanager
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from ostrbot.joint_view import JointView, short  # noqa: E402
from ostrbot.setup_model import setup_model  # noqa: E402
from ostrbot import em3  # noqa: E402
from ostrbot.servo_setup import (  # noqa: E402
    EM3,
    SERVO_KINDS,
    Calibration,
    FakeBus,
    Poller,
    Guard,
    ServoKind,
    both_legs_range,
    open_bus,
    renumber_plan,
    stable_position,
    travel_report,
    wait_for_move,
    wait_still,
    with_joint_range,
    wrap_delta,
)

# The robot each servo model is in: EM3 robot v13 (15 servos), SC0043 biped10 (10).
DEFAULT_MODEL = {"em3": REPO / "models" / "robot_v13" / "scene.xml",
                 "sc0043": REPO / "models" / "biped10" / "scene.xml"}
DEFAULT_CALIB = {"em3": REPO / "configs" / "robot_v13_servos.yaml",
                 "sc0043": REPO / "configs" / "biped10_servos.yaml"}
LEG = ["hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle"]

STEP_AMP_MAX = 45.0   # deg, largest `step --amp`
KEY_GAP = 0.15        # s: at most one step per key this often, so a held key cannot run ahead
SWEEP_DEG = 10.0      # amplitude of the check sweep


class Counts:
    """This script's distances and speeds, set in degrees, in the servo's counts
    (on the SC0043 they come out as they always were: 30, 150, 6, 1, 60)."""

    def __init__(self, kind: ServoKind):
        self.move = kind.c(8.0)       # a hand move must reach this to count
        self.slow = kind.c(39.5)      # counts/s for every move this script makes
        # a step is taken only once the previous one is this close (the EM3's loop stops ~3deg short)
        self.reached = max(kind.c(1.6), kind.c(kind.settle_deg))
        self.nudge = kind.c(0.25)     # calib's small zero step; the big one is 10 of them
        self.jump = kind.c(15.8)      # bus test: more than this between two reads ~10ms apart


# --------------------------------------------------------------------------- terminal


class Console:
    """Line prompts and single keys. On a tty, keys are read raw (cbreak, Ctrl-C as a key).
    From a pipe (tests, --fake rehearsals) every line is one answer or one key, and a key
    poll leaves a line it does not accept for the prompt that comes later."""

    def __init__(self):
        self.tty = sys.stdin.isatty()
        self._lines: deque = deque()
        self._eof = False
        self._cv = threading.Condition()
        self._injected: "queue.Queue[str]" = queue.Queue()  # keys pressed in the 3D window
        if not self.tty:
            threading.Thread(target=self._pump, daemon=True).start()

    def inject(self, key: str) -> None:
        self._injected.put(key)

    def _pump(self):
        for line in sys.stdin:
            with self._cv:
                self._lines.append(line.rstrip("\n"))
                self._cv.notify_all()
        with self._cv:
            self._eof = True
            self._cv.notify_all()

    def _next(self, timeout=None):
        with self._cv:
            self._cv.wait_for(lambda: self._lines or self._eof, timeout)
            return self._lines[0] if self._lines else None

    def ask(self, prompt: str) -> str:
        if self.tty:
            try:
                return input(prompt).strip()
            except EOFError:
                return "q"
        print(prompt, end="", flush=True)
        line = self._next()
        if line is None:
            print("<eof>")
            return "q"
        self._lines.popleft()
        print(line)
        return line.strip()

    def confirm(self, prompt: str) -> bool:
        return self.ask(prompt + " [y/N] ").lower() in ("y", "yes")

    @contextmanager
    def keys(self):
        if not self.tty:
            yield
            return
        fd = sys.stdin.fileno()
        old = termios.tcgetattr(fd)
        tty.setcbreak(fd)
        new = termios.tcgetattr(fd)
        new[3] &= ~termios.ISIG          # Ctrl-C arrives as a key, so the flows can clean up
        termios.tcsetattr(fd, termios.TCSANOW, new)
        try:
            yield
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, old)

    def poll(self, timeout: float, accept=None):
        """One key: a character, 'enter', 'left'/'right'/'up'/'down', 'pgup'/'pgdn', or None.

        Keys pressed in the 3D window count too: the viewer takes the keyboard focus
        when it opens, and arrows typed there would otherwise go nowhere.
        """
        try:
            key = self._injected.get_nowait()
            if accept is None or key in accept:
                return key
        except queue.Empty:
            pass
        if not self.tty:
            line = self._next(timeout)
            key = None if line is None else ("enter" if line.strip() == "" else line.strip())
            if key is None or (accept is not None and key not in accept):
                time.sleep(timeout if line is not None or self._eof else 0)
                return None
            self._lines.popleft()
            print(f"  <{key}>")
            return key
        fd = sys.stdin.fileno()
        t_end = time.monotonic() + timeout
        while not select.select([fd], [], [], min(0.02, max(0.0, t_end - time.monotonic())))[0]:
            if not self._injected.empty():
                return self.poll(0, accept)
            if time.monotonic() >= t_end:
                return None
        ch = os.read(fd, 1).decode(errors="ignore")
        if ch == "\x1b":
            seq = ""
            while select.select([fd], [], [], 0.01)[0] and len(seq) < 3:
                seq += os.read(fd, 1).decode(errors="ignore")
                if len(seq) >= 2 and (seq[-1].isalpha() or seq[-1] == "~"):  # seq[0] is "[" or "O"
                    break
            # ESC [ x in normal mode, ESC O x when the terminal is in application-cursor mode
            return {"[A": "up", "[B": "down", "[C": "right", "[D": "left",
                    "OA": "up", "OB": "down", "OC": "right", "OD": "left",
                    "[5~": "pgup", "[6~": "pgdn"}.get(seq, "esc")
        if ch in ("\r", "\n"):
            return "enter"
        if ch == "\x03":
            return "q"
        return ch


def status(text: str) -> None:
    """Rewrite one status line in place."""
    print("\r\x1b[K" + text, end="", flush=True)


def deg(rad: float) -> str:
    return f"{math.degrees(rad):+.1f}deg"


# --------------------------------------------------------------------------- session


class Session:
    """Model, 3D view, calibration file, bus, and the cleanup that must run on exit."""

    def __init__(self, args, need_bus: bool = True):
        self.args = args
        self.kind = SERVO_KINDS[args.servo]
        self.counts = Counts(self.kind)
        self.con = Console()
        self.cal_path = Path(args.calib or DEFAULT_CALIB[self.kind.name])
        rel = os.path.relpath(Path(args.model).resolve(), REPO)
        if self.cal_path.exists():
            self.cal = Calibration.load(self.cal_path)
            if self.cal.servo != self.kind.name:
                raise SystemExit(f"{self.cal_path} is a calibration of {self.cal.kind.label} servos, not "
                                 f"{self.kind.label}: pass --servo {self.cal.servo}, or --calib with another file")
        # The training model welds some joints (v13's head); each has a servo, so the 3D frees them.
        view_model, freed = setup_model(Path(args.model))
        self.view = JointView(view_model, viewer=not args.no_viewer)
        print(f"servos: {self.kind.label}, calibration {os.path.relpath(self.cal_path.resolve(), REPO)}")
        print(f"model: {rel}, {len(self.view.joints)} joints"
              + (f" ({', '.join(freed)} welded in training, free here)" if freed else ""))
        if self.cal_path.exists():
            if Path(self.cal.model) != Path(rel):
                print(f"warning: {self.cal_path.name} was made with {self.cal.model}, the 3D is {rel}")
            added = self.cal.add_missing(self.view.joints)
            if added:
                print(f"joints new to {self.cal_path.name}: {added}")
            self._check_axes()
        else:
            self.cal = Calibration.new(rel, self.view.joints, servo=self.kind.name)
            self.cal.path = self.cal_path
        self.joints = [n for n in self.view.joints if n in self.cal.joints]
        self.view.ids = {n: self.cal.joints[n].id for n in self.joints}
        self.bus = None
        self.poller = None
        self.guard = None
        if need_bus:
            self.bus = self._open_bus()
            # Every torque and goal of the flows goes through the guard (ostrbot/servo_setup.py).
            self.guard = Guard(self.bus, {j.id: n for n, j in self.cal.joints.items()})
        atexit.register(self.cleanup)
        self.view.start(key_callback=self._viewer_key)

    # GLFW key codes the 3D window forwards; letters and digits stay the viewer's own
    # (they toggle its render flags), so only these reach the flows from there.
    VIEWER_KEYS = {262: "right", 263: "left", 264: "down", 265: "up", 266: "pgup", 267: "pgdn"}

    def _viewer_key(self, keycode: int) -> None:
        key = self.VIEWER_KEYS.get(keycode)
        if key is None and 32 <= keycode < 127:
            key = "viewer:" + chr(keycode)  # not acted on: the flows only say where to press it
        if key is not None:
            self.con.inject(key)

    def _check_axes(self):
        for n, j in self.cal.joints.items():
            if j.axis is None or n not in self.view.jid:
                continue
            ax = self.view.m.jnt_axis[self.view.jid[n]]
            if sum(a * b for a, b in zip(ax, j.axis)) < 0.999:
                print(f"warning: {n}: the model's joint axis changed since its direction was set; "
                      f"run `calib` again")

    def _open_bus(self):
        a = self.args
        if a.fake:
            ids = [self.cal.joints[n].id for n in self.joints]
            if a.command == "prep":
                ids = [1]
            mount = {}
            for n in self.joints:  # a mirrored right leg, so the direction step has work to do
                mount[self.cal.joints[n].id] = (self.cal.joints[n].id, -1 if n.startswith("right_") else 1)
            if a.fake_swap:
                x, y = (int(v) for v in a.fake_swap.split(","))
                mount[x], mount[y] = (y, mount[y][1]), (x, mount[x][1])
            print(f"[fake] simulated servos {ids}" + (f", {a.fake_swap} swapped" if a.fake_swap else ""))
            return FakeBus(ids, mount, kind=self.kind)
        port = a.port or self.cal.port or self._find_port()
        print(f"bus: {port} @ {self.cal.baud}")
        bus = open_bus(self.kind, port, self.cal.baud)
        self.cal.port = port
        return bus

    def _find_port(self) -> str:
        from serial.tools import list_ports

        ports = [p.device for p in list_ports.comports()
                 if p.device.startswith("/dev/cu.") and "Bluetooth" not in p.device
                 and "debug-console" not in p.device]
        if len(ports) == 1:
            return ports[0]
        if not ports:
            raise SystemExit("no USB serial port: is the URT-2 plugged in (data cable, not charge-only)? "
                             "It shows up as /dev/cu.usbmodem*.")
        raise SystemExit(f"several serial ports {ports}; pass --port with the URT-2's")

    def save(self):
        for n, j in self.cal.joints.items():
            if j.sign is not None and n in self.view.jid:
                j.axis = [round(float(v), 6) for v in self.view.m.jnt_axis[self.view.jid[n]]]
        self.cal.save(self.cal_path)

    # hardware helpers
    def present(self) -> list[str]:
        missing = [n for n in self.joints if not self.bus.ping(self.cal.joints[n].id)]
        for n in missing:
            print(f"  no answer from {n} (ID {self.cal.joints[n].id})")
        return [n for n in self.joints if n not in missing]

    def start_poller(self, names, extra_ids=()):
        self.poller = Poller(self.bus, [self.cal.joints[n].id for n in names] + list(extra_ids))

    def mirror(self, names):
        """3D follows the real joints through the calibration (sign +1 until checked)."""
        def source():
            pos = self.poller.snapshot()
            return {n: self.cal.q(n, pos[self.cal.joints[n].id]) for n in names
                    if pos.get(self.cal.joints[n].id) is not None}
        self.view.source = source

    @property
    def armed(self) -> set[int]:
        return self.guard.armed if self.guard is not None else set()

    def arm(self, names, torque: int) -> list[str]:
        """Torque on in place, limited; returns the joints that could not be armed."""
        return [n for n in names if self.guard.arm(self.cal.joints[n].id, torque, self.counts.slow) is None]

    def delta(self, a: int, b: int) -> int:
        return wrap_delta(a, b, self.kind.counts)

    def release(self, ids=None):
        """Torque off: every servo with torque, one ID, or several."""
        if self.guard is None:
            return
        if ids is None:
            self.guard.release()
        else:
            for sid in ([ids] if isinstance(ids, int) else ids):
                self.guard.release(sid)

    def events(self) -> list[str]:
        """What the guard did since the last call (torque dropped, and why)."""
        return self.guard.drain() if self.guard is not None else []

    def cleanup(self):
        if self.bus is not None:
            if self.guard is not None:
                self.guard.stop()
            try:
                self.release()
            except Exception as exc:  # the port may be gone; say so rather than hide it
                print(f"\ncould not release torque: {exc}; power the servos off")
            if self.poller is not None:
                self.poller.stop()
            self.bus.close()
            self.bus = None
        self.view.close()

    def wait_hand(self, prompt: str, name: str, direction: int = 1):
        """Prompt, then block until a servo turns or s/q is pressed."""
        print(prompt + "   [s skip, q quit]")
        wait_still(self.poller)
        if isinstance(self.bus, FakeBus):  # the rehearsal's hand, after the baseline
            self.bus.hand_hint(self.cal.joints[name].id, direction)
        with self.con.keys():
            return wait_for_move(self.poller, self.counts.move,
                                 lambda t: self.con.poll(t, accept=("s", "q")), keys="sq")


def tick(flag: bool) -> str:
    return "ok" if flag else "--"


def table(s: Session):
    print(f"\n  {'#':>2}  {'joint':16s} {'ID':>3}  {'zero':>4}  {'sign':>4}  prep  id  zero")
    for i, n in enumerate(s.joints, 1):
        j = s.cal.joints[n]
        sign = {None: "?", 1: "+1", -1: "-1"}[j.sign]
        print(f"  {i:>2}  {n:16s} {j.id:>3}  {j.zero:>4}  {sign:>4}  {tick(j.prepared):>4}  "
              f"{tick(j.id_checked):>2}  {tick(j.zero_checked):>4}")
    print()


def pick_joints(s: Session, text: str) -> list[str] | None:
    """'7,9', '7 9' or 'right_hip_roll,right_knee' -> joint names; None if one is unknown."""
    out = []
    for tok in re.split(r"[,\s]+", text.strip()):
        if not tok:
            continue
        n = pick_joint(s, tok, None)
        if n is None:
            return None
        if n not in out:
            out.append(n)
    return out


def pick_joint(s: Session, answer: str, default: str) -> str | None:
    if answer == "":
        return default
    if answer.isdigit() and 1 <= int(answer) <= len(s.joints):
        return s.joints[int(answer) - 1]
    matches = [n for n in s.joints if answer in (n, short(n), short(n).replace(" ", ""))]
    return matches[0] if len(matches) == 1 else None


# --------------------------------------------------------------------------- view


def cmd_view(s: Session):
    """3D only: every hinge joint, its axis, range and planned ID; swing them one by one."""
    v = s.view
    print(f"\n{s.args.model}: {len(v.joints)} hinge joints\n")
    print(f"  {'#':>2}  {'joint':16s} {'ID':>3}  {'axis (world, q=0)':22s}  range")
    for i, n in enumerate(v.joints, 1):
        ax = v.axis_world(n)
        r = v.joint_range(n)
        rng = f"{math.degrees(r[0]):+.0f}..{math.degrees(r[1]):+.0f}deg" if r else "unlimited"
        print(f"  {i:>2}  {n:16s} {s.view.ids.get(n, '-'):>3}  "
              f"[{ax[0]:+.2f} {ax[1]:+.2f} {ax[2]:+.2f}]  {rng}")
    if s.args.snapshot:
        name = s.args.joint or v.joints[0]
        v.focus(name, "")
        v.set_q({name: math.radians(s.args.angle)})
        print(f"\nwrote {v.snapshot(Path(s.args.snapshot))}")
        return
    print("\n3D: the green link turns about the red axis; the yellow arc is + (right-hand rule).")
    print("keys: n/right next, p/left previous, c cycle on, a all at once, space pause, q quit")

    def show(i):
        n = v.joints[i % len(v.joints)]
        r = v.joint_range(n)
        small = min(abs(r[0]), abs(r[1])) if r else 0.0
        amp = min(0.6, 0.9 * small) if small > 0.05 else 0.5
        v.focus(n)
        v.demo(n, amp)
        status(f"{i % len(v.joints) + 1}/{len(v.joints)} {n}  swinging +-{math.degrees(amp):.0f}deg")

    i, auto, paused = 0, True, False
    show(i)
    t_next = time.monotonic() + 4.8
    with s.con.keys():
        while s.args.no_viewer or v.running():
            if auto and not paused and time.monotonic() >= t_next:
                i += 1
                show(i)
                t_next = time.monotonic() + 4.8
            k = s.con.poll(0.05)
            if k == "q":
                break
            if k in ("n", "right", "p", "left"):
                auto, paused = False, False
                i += 1 if k in ("n", "right") else -1
                show(i)
            elif k == "c":
                auto, paused = True, False
                t_next = time.monotonic() + 4.8
            elif k == "a":
                auto = False
                v.focus(None)
                v.stop_demo()
                status("all joints together")
                _demo_all(s)
                show(i)
            elif k == " ":
                paused = not paused
                if paused:
                    v.stop_demo()
                    status("paused")
                else:
                    show(i)
    print()


def _demo_all(s: Session):
    v = s.view
    t0 = time.monotonic()
    while time.monotonic() - t0 < 4.8:
        t = time.monotonic() - t0
        v.set_q({n: 0.35 * math.sin(2 * math.pi * t / 2.4 + k) for k, n in enumerate(v.joints)})
        time.sleep(0.03)
    v.zero()


# --------------------------------------------------------------------------- A: prep


def cmd_prep(s: Session):
    """One servo on the bus: ID, angle limits, centre (512 / EM3 1500), hold while assembled."""
    bus, cal, kind = s.bus, s.cal, s.kind
    center, slow = kind.center, s.counts.slow
    print(f"\nStage A - before assembly. Every servo gets its joint's ID and is centred at {center};")
    print("the joint is then assembled in its CAD zero pose (what the 3D shows).")
    while True:
        table(s)
        pending = [n for n in s.joints if not cal.joints[n].prepared]
        if not pending:
            print("Every joint is prepared (next, if assembling: `ids`, then `calib`).")
            print("To fit a NEW servo in place of a broken one: unplug the chain from the URT-2 and")
            print("connect only the new servo.")
        a = s.con.ask("Connect ONE servo to the URT-2 (only that one on the bus). Enter to scan, q to quit: ")
        if a == "q":
            return
        planned = [cal.joints[n].id for n in s.joints]
        order = [1] + planned + [i for i in range(0, kind.id_max + 1) if i != 1 and i not in planned]
        print(f"  scanning IDs 0..{kind.id_max} ...", end="", flush=True)
        found = [i for i in order if bus.ping(i)]
        print(f" {found or 'nothing'}")
        if not found:
            print(f"  no servo answered: check its {kind.supply} supply, the 3-pin TTL port, the baud rate "
                  f"({cal.baud}), and that the ESP32 is unplugged")
            continue
        if len(found) > 1:
            print(f"  {len(found)} servos answered ({found}); leave only one on the bus")
            continue
        sid = found[0]
        # A servo with a planned ID is offered its own joint; a new one goes to the next
        # unprepared joint, and when there is none (a replacement) you must say which.
        default = cal.name_of(sid) or (pending[0] if pending else None)
        if default is not None:
            s.view.focus(default, "this one?")
            s.view.demo(default, 0.35, duration=4.8)
        lim, pos, model = bus.angle_limits(sid), bus.position(sid), bus.model(sid)
        print(f"  servo ID {sid}: " + (f"model {model}, " if model is not None else "")
              + f"position {pos}, angle limits {lim}")
        if pos is None and bus.alarm(sid):
            print(f"  it answers but reports: {bus.alarm(sid)}. Check its supply (and that the horn is "
                  f"inside its travel), then scan again.")
            continue
        if default is not None:
            a = s.con.ask(f"  Which joint is it for? Enter = {default} (ID {cal.joints[default].id}), "
                          f"or a number/name from the table: ")
        else:
            a = s.con.ask("  Which joint does it replace? A number/name from the table: ")
        name = pick_joint(s, a, default)
        if name is None:
            print(f"  no joint '{a}'" if a else "  no joint chosen")
            continue
        j = cal.joints[name]
        if j.prepared and (j.sign is not None or j.zero_checked):
            s.view.focus(name, "replace?")
            if not s.con.confirm(f"  {name} (ID {j.id}) is calibrated. This servo replaces it: its direction "
                                 f"and zero are cleared and must be redone with `calib`. Go on?"):
                continue
        target = cal.joints[name].id
        s.view.focus(name)
        s.view.demo(name, 0.35, duration=4.8)
        if sid != target:
            try:
                ok = bus.set_id(sid, target)
            except ValueError as exc:
                print(f"  {exc}")
                continue
            print(f"  ID {sid} -> {target}: {'ok' if ok else 'FAILED'}")
            if not ok:
                continue
        factory = kind.factory_limits
        if lim != factory:
            if s.con.confirm(f"  angle limits are {lim}, not the factory {factory}. Restore them?"):
                print(f"  limits: {'ok' if bus.set_angle_limits(target, *factory) else 'FAILED'}")
        r = s.view.joint_range(name)
        if r:
            ok, text = travel_report(cal, name, *r, zero=center)  # where this servo is about to be centred
            print(f"  {'travel ok' if ok else 'TRAVEL SHORT'}: {text}")
        if s.guard.arm(target, 1000, slow) is None:
            print("  could not switch the torque on safely (no stable reading, or writes not confirmed)")
            continue
        err = s.guard.move_to(target, center, speed=slow)
        if err:
            s.release()
            print(f"  NOT centred: {err}. Torque released and nothing marked; check the {kind.supply}")
            print("  supply and scan again.")
            continue
        print(f"  centred: position {s.guard.position(target)} (target {center})")
        # A new (or replaced) servo: what was calibrated for the old one no longer holds,
        # and run_biped trusts a joint only once its zero is checked.
        j = cal.joints[name]
        j.zero, j.prepared = center, True
        j.sign, j.axis, j.id_checked, j.zero_checked = None, None, False, False
        s.save()
        s.view.stop_demo()
        s.view.focus(name, "zero pose")
        print(f"  Holding torque. Label it '{short(name)} / ID {target}'. Fit the horn and the next part")
        print("  in the pose the 3D shows (the CAD zero) without turning the shaft.")
        s.con.ask("  Enter when done to release the torque: ")
        events = s.events()
        s.release()
        end = stable_position(bus, target)
        for e in events:
            print(f"  !! {e}")
        if events or end is None or abs(s.delta(center, end)) > s.counts.reached:
            print(f"  WARNING: it let go or moved while the horn went on (now at {end}, not {center}):")
            print("  the joint may be off its CAD zero by a tooth. calib will show it; or redo this one.")
        if isinstance(bus, FakeBus):
            bus.swap_in()  # the rehearsal unplugs it and plugs in a new one


# --------------------------------------------------------------------------- B: ids


def cmd_ids(s: Session):
    """Assembled: turn each joint by hand; the servo that moves must carry its ID."""
    bus, cal = s.bus, s.cal
    print("\nStage B - assembled. Checking that each joint's servo carries the joint's ID.")
    names = s.present()
    planned = {cal.joints[n].id for n in s.joints}
    print("  looking for unexpected IDs ...", end="", flush=True)
    extra = [i for i in range(0, s.kind.id_max + 1) if i not in planned and bus.ping(i)]
    print(f" {extra or 'none'}")
    if 1 in extra:
        print("  ID 1 answers: a servo still has its factory ID (not prepared?)")
    if not names and not extra:
        return
    for sid in [cal.joints[n].id for n in names] + extra:
        bus.torque(sid, False)
    # Unplanned IDs are watched too: a joint whose servo carries one shows up as it.
    s.start_poller(names, extra)
    s.mirror(names)
    s.view.all_labels = False
    found: dict[str, int] = {}
    for n in s.joints:  # every joint, also those whose ID did not answer
        sid = cal.joints[n].id
        s.view.focus(n, "turn me")
        s.view.demo(n, 0.35)
        kind, val = s.wait_hand(f"\n  Turn the REAL {n} (green in 3D) by hand, 15deg or more.", n)
        s.view.stop_demo()
        if kind == "key":
            if val == "q":
                break
            print("  skipped")
            continue
        moved, delta = val
        found[n] = moved
        if moved == sid:
            print(f"  ok: ID {moved} moved ({delta:+d} counts)")
            cal.joints[n].id_checked = True
        else:
            print(f"  MISMATCH: expected ID {sid}, but ID {moved} moved - that is "
                  f"{cal.name_of(moved) or 'no joint in the plan'}")
            cal.joints[n].id_checked = False
        s.view.focus(n)
        time.sleep(0.6)
    s.view.focus(None)
    s.save()
    wrong = {n: m for n, m in found.items() if m != cal.joints[n].id}
    if not wrong:
        print(f"\n  {len(found)}/{len(s.joints)} joints checked, no mismatch.")
        table(s)
        return
    print("\n  mismatches:")
    for n, m in wrong.items():
        print(f"    {n:16s} carries ID {m}, should be {cal.joints[n].id}")
    change = {m: cal.joints[n].id for n, m in wrong.items()}
    try:
        plan = renumber_plan(change, in_use=[cal.joints[n].id for n in names] + extra)
    except ValueError as exc:
        print(f"  cannot renumber automatically: {exc}")
        print("  check the wiring and run `ids` again")
        return
    print("  Renumbering fixes it without rewiring: " + ", ".join(f"{a}->{b}" for a, b in plan))
    if not s.con.confirm("  Write these IDs to the servos' EEPROM?"):
        return
    s.poller.stop()
    s.poller = None
    for a, b in plan:
        try:
            ok = bus.set_id(a, b)
        except ValueError as exc:
            print(f"    {exc}")
            ok = False
        print(f"    {a} -> {b}: {'ok' if ok else 'FAILED'}")
        if not ok:
            print("  stopped; run `ids` again to see where it is")
            return
    print("  done. Run `ids` again to confirm.")


# --------------------------------------------------------------------------- C: calib


def cmd_calib(s: Session):
    bus, cal = s.bus, s.cal
    names = s.present()
    if len(names) != len(s.joints) and not s.con.confirm("  Not every servo answers. Go on with the others?"):
        return
    for n in names:
        bus.torque(cal.joints[n].id, False)
    s.start_poller(names)
    s.mirror(names)
    # Which joints: by default what is not done yet; --joint names some to do again
    # (their zero, and their direction too if it is missing or with --redo); --redo all.
    chosen = None
    if s.args.joint:
        chosen = pick_joints(s, s.args.joint)
        if not chosen:
            print(f"  --joint {s.args.joint}: no such joint (numbers or names from the table)")
            return
        silent = [n for n in chosen if n not in names]
        if silent:
            print(f"  {silent} do not answer")
            return

    # 1. direction
    todo = [n for n in (chosen if chosen is not None else names)
            if s.args.redo or cal.joints[n].sign is None]
    if todo:
        print(f"\nStage C1 - direction ({len(todo)} joints). Torque off. Turn each real joint the way")
        print("the 3D swings it (the yellow arc); the 3D then follows the real joint.")
    for n in todo:
        while True:
            s.view.focus(n, "turn this way")
            s.view.demo(n, 0.4, positive=True)
            kind, val = s.wait_hand(f"\n  {n}: turn the REAL joint the way the 3D shows (+), 15deg or more.",
                                    n, +1)
            s.view.stop_demo()
            if kind == "key":
                break
            moved, delta = val
            if moved != cal.joints[n].id:
                print(f"  ID {moved} moved, not {n}'s ID {cal.joints[n].id}: run `ids` first")
                return
            cal.joints[n].sign = 1 if delta > 0 else -1
            cal.joints[n].id_checked = True  # turning this joint moved this ID: that is the ID check
            print(f"  sign {cal.joints[n].sign:+d} (count went {delta:+d})")
            s.view.focus(n, "following")
            a = s.con.ask("  The 3D now follows. Same direction as the real joint? Enter = yes, r = redo: ")
            if a != "r":
                s.save()
                break
            cal.joints[n].sign = None
        if kind == "key" and val == "q":
            return

    # 2. CAD zero: the chosen joints, else those not done yet (a replaced servo), all with --redo
    if chosen is not None:
        zeros = list(chosen)
    else:
        zeros = [n for n in names if s.args.redo or not cal.joints[n].zero_checked]
    if not zeros and not todo:  # everything is calibrated: ask rather than do nothing
        table(s)
        a = s.con.ask("Every joint is calibrated. To set some zeros again, give their numbers or names "
                      "(e.g. 7 or 7,9); Enter for none: ")
        if a and a != "q":
            picked = pick_joints(s, a)
            if picked is None:
                print(f"  no joint '{a}'")
                return
            zeros = [n for n in picked if n in names]
    done_now = [n for n in names if n in todo or n in zeros]
    if not zeros:
        if done_now:
            sweep_check(s, done_now)
        else:
            print("Nothing to calibrate; `check` sweeps every joint, `jog` to look one by one.")
        return
    print(f"\nStage C2 - CAD zero ({len(zeros)} joints). Hang the robot with its feet free.")
    print("  One joint at a time has torque (slow, limited). It is dropped at once if the joint")
    print("  stalls, is pushed by hand, stops answering or reboots.")
    if s.con.ask("  Enter to start, q to stop here: ") == "q":
        return
    s.view.source = None
    s.view.zero()
    center, small, slow = s.kind.center, s.counts.nudge, s.counts.slow
    print("  The 3D shows the CAD zero pose. Nudge each real joint until it matches:")
    print(f"  d/right +{small} count{'s' * (small > 1)}, a/left -{small}, D/up +{10 * small}, "
          f"A/down -{10 * small} (+ = yellow arc), z back to {center},")
    print("  Enter accept and next, b back one, q stop (progress is saved).")
    i = 0
    with s.con.keys():
        while 0 <= i < len(zeros):
            n = zeros[i]
            j = cal.joints[n]
            s.view.focus(n, "match the real one to this")
            if s.guard.arm(j.id, s.args.torque, slow) is None:
                print(f"\n  {n}: could not switch the torque on safely; stopping (progress saved)")
                s.save()
                return
            err = s.guard.move_to(j.id, j.zero, speed=slow)
            if err:
                s.release(j.id)
                print(f"\n  {n}: {err}; stopping (progress saved)")
                s.save()
                return
            last = 0.0
            while True:
                for e in s.events():
                    print(f"\n  !! {e}")
                if j.id not in s.armed:
                    print(f"\n  {n} lost its torque (above). Stopping, progress saved; fix it, run calib again.")
                    s.save()
                    return
                off = (j.sign or 1) * s.delta(center, j.zero) / cal.counts_per_rad
                status(f"  {i + 1}/{len(zeros)} {n:16s} zero {j.zero} ({deg(off)} from {center})")
                k = s.con.poll(0.1)
                step = {"d": 1, "right": 1, "a": -1, "left": -1, "D": 10, "up": 10, "A": -10, "down": -10}.get(k)
                if step:
                    now, pos = time.monotonic(), s.guard.position(j.id)
                    # One step per KEY_GAP, and only once the last one is reached: a held or
                    # repeating key moves it steadily and stops when let go, never runs ahead.
                    if now - last < KEY_GAP or pos is None or abs(s.delta(j.zero, pos)) > s.counts.reached:
                        continue
                    new = max(0, min(s.kind.count_max, j.zero + (j.sign or 1) * step * small))
                    err = s.guard.command(j.id, new)
                    if err:
                        print(f"\n  {err}")
                        continue
                    j.zero, last = new, now
                elif k == "z":
                    err = s.guard.move_to(j.id, center, speed=slow)
                    if err:
                        print(f"\n  {err}")
                    else:
                        j.zero = center
                elif k == "enter":
                    j.zero_checked = True
                    s.save()
                    s.release(j.id)
                    print()
                    i += 1
                    break
                elif k == "b":
                    s.release(j.id)
                    i = max(0, i - 1)
                    break
                elif k == "q":
                    s.release(j.id)
                    s.save()
                    print()
                    return
    print()
    s.save()

    # 3. check what this run calibrated (`check` sweeps them all)
    sweep_check(s, done_now)


def sweep_check(s: Session, names):
    """Each joint in turn swings +-SWEEP_DEG about its zero, the only one with torque;
    the 3D follows the real one."""
    bus, cal = s.bus, s.cal
    print(f"\nSweep check: each joint swings +-{SWEEP_DEG:.0f}deg, starting towards + (the yellow arc).")
    print("Only that joint has torque. The 3D follows the REAL joint: same joint, same direction?")
    s.mirror(names)
    wrong, stopped = [], []
    for n in names:
        j = cal.joints[n]
        slow = s.counts.slow
        s.view.focus(n, "sweep")
        if s.guard.arm(j.id, s.args.torque, slow) is None:
            problem = "could not switch the torque on safely"
        else:
            problem = s.guard.move_to(j.id, j.zero, speed=slow)
        if problem is None:
            bus.set_speed(j.id, 4 * slow)
            t0 = time.monotonic()
            while problem is None and (t := time.monotonic() - t0) < 4.0:
                q = math.radians(SWEEP_DEG) * math.sin(2 * math.pi * t / 2.0)
                r = s.view.joint_range(n)
                if r:
                    q = min(max(q, r[0]), r[1])
                problem = s.guard.command(j.id, cal.count(n, q), verify=False)  # the next tick resends
                time.sleep(0.02)
            bus.set_speed(j.id, slow)
            if problem is None:
                problem = s.guard.move_to(j.id, j.zero, speed=slow)
        events = s.events()
        s.release(j.id)
        for e in events:
            print(f"  !! {e}")
        if problem:
            print(f"  {n}: stopped -- {problem}")
            stopped.append(n)
            continue
        a = s.con.ask(f"  {n}: real and 3D moved alike? Enter = yes, n = no: ")
        if a == "n":
            wrong.append(n)
            j.sign = None
            j.zero_checked = False
        if a == "q":
            break
    s.view.focus(None)
    s.save()
    if wrong:
        print(f"  not alike: {wrong}. Their sign was cleared; run `calib` again.")
    if stopped:
        print(f"  stopped by the guard: {stopped}. Find what is in the way, then run `check` again.")
    if not wrong and not stopped:
        print("  every joint checked.")
    table(s)


# --------------------------------------------------------------------------- limits


def cmd_limits(s: Session):
    bus, cal = s.bus, s.cal
    names = s.present()
    unset = [n for n in names if cal.joints[n].sign is None]
    if unset:
        print(f"  direction not set for {unset}: run `calib` first")
        return
    for n in names:
        bus.torque(cal.joints[n].id, False)
    s.start_poller(names)
    s.mirror(names)
    print("\nMechanical stops. Torque off. Turn each real joint slowly to both ends, without forcing it.")
    for n in names:
        j = cal.joints[n]
        lo = hi = None
        s.view.focus(n, "to both ends")
        print(f"\n  {n}: both ends, then Enter (s skip, q quit)")
        if isinstance(s.bus, FakeBus):
            s.bus.hand_hint(j.id, -1, counts=s.kind.c(53))
            s.bus.hand_hint(j.id, +1, counts=s.kind.c(79), delay=0.6)
        with s.con.keys():
            while True:
                p = s.poller.snapshot().get(j.id)
                if p is not None:
                    q = cal.q(n, p)
                    lo, hi = min(q, lo if lo is not None else q), max(q, hi if hi is not None else q)
                    status(f"  {n}: now {deg(q)}   seen {deg(lo)} .. {deg(hi)}")
                k = s.con.poll(0.05)
                if k == "enter" and (lo is None or hi - lo < math.radians(5)):
                    print("\n  it has barely moved: turn it to both ends first (s to skip)")
                    continue
                if k in ("enter", "s", "q"):
                    break
        print()
        if k == "q":
            break
        if k == "enter" and lo is not None:
            j.lo, j.hi = round(lo, 4), round(hi, 4)
    s.view.focus(None)
    s.save()
    rows = [n for n in names if cal.joints[n].lo is not None]
    for n in rows:
        print(f"  {n:16s} {deg(cal.joints[n].lo)} .. {deg(cal.joints[n].hi)}")
    _offer_joint_range(s)
    _offer_eeprom_limits(s, rows)


def _offer_joint_range(s: Session):
    rng = both_legs_range(s.cal, LEG)
    if rng is None:
        return
    cfg = REPO / "configs" / "biped10.yaml"
    print("\n  joint_range for both legs (left frame):")
    for j, (lo, hi) in rng.items():
        print(f"    {j}: [{lo:.3f}, {hi:.3f}]   ({deg(lo)} .. {deg(hi)})")
    if Path(s.cal.model).parts[:2] != ("models", "biped10") or not cfg.exists():
        print("  (another robot: put these in the config its model is built from)")
        return
    if not s.con.confirm(f"  Write it into {cfg.relative_to(REPO)}?"):
        return
    try:
        cfg.write_text(with_joint_range(cfg.read_text(), rng))
    except ValueError as exc:
        print(f"  {exc}; nothing written")
        return
    print("  written. Rebuild the model: python scripts/build_biped_from_cad.py")


def _offer_eeprom_limits(s: Session, names, margin_deg: float = 3.0):
    """The servo's own angle limits, a few degrees inside the stops, as a guard in hardware."""
    cal = s.cal
    if not names:
        return
    plan = {}
    for n in names:
        j = cal.joints[n]
        m = math.radians(margin_deg)
        a, b = cal.count(n, j.lo + m), cal.count(n, j.hi - m)
        plan[n] = (min(a, b), max(a, b))
    print("\n  servo angle limits (EEPROM), 3deg inside the stops:")
    for n, (a, b) in plan.items():
        print(f"    {n:16s} ID {cal.joints[n].id}: {a}..{b}")
    if not s.con.confirm("  Write them to the servos?"):
        return
    for n, (a, b) in plan.items():
        ok = s.bus.set_angle_limits(cal.joints[n].id, a, b)
        print(f"    {n}: {'ok' if ok else 'FAILED'}")


# --------------------------------------------------------------------------- check


def cmd_check(s: Session):
    bus, cal = s.bus, s.cal
    names = s.present()
    for n in names:
        bus.torque(cal.joints[n].id, False)
    s.start_poller(names)
    s.mirror(names)
    s.view.all_labels = True
    unset = [n for n in names if cal.joints[n].sign is None]
    if unset:
        print(f"  direction not set for {unset} (shown with sign +1)")
    print("\nMirror: torque off, the 3D follows the real joints. Turn any of them by hand.")
    if s.con.ask("Enter for the sweep check (torque on), q to quit: ") != "q":
        sweep_check(s, names)


# --------------------------------------------------------------------------- jog


JOG_HELP = """keys, in the TERMINAL:
 up/down w/s, or the joint's number (1, 5 quickly = 15)  select joint
 left/right a/d     -/+2deg
 A/D PgUp/PgDn      -/+10deg
 f flip this joint  F flip all  (saved)
 z zero  space/t torque  r release all  q quit
in the 3D window only arrows and PgUp/PgDn work"""


def jog_limit(s: Session, name: str, q: float) -> float:
    """Keep a jog inside the model's joint range. Before the sign is known the range
    is taken as symmetric (the smaller side), since + may be either way on the robot."""
    r = s.view.joint_range(name)
    if r is None:
        return q
    lo, hi = r
    if s.cal.joints[name].sign is None:
        hi = min(abs(lo), abs(hi))
        lo = -hi
    return min(max(q, lo), hi)


@contextmanager
def fullscreen(con: Console):
    """The terminal's alternate screen with the cursor hidden, as top uses: a table
    redrawn from the top never scrolls, however short or narrow the panel is."""
    if con.tty:
        print("\x1b[?1049h\x1b[?25l", end="", flush=True)
    try:
        yield
    finally:
        if con.tty:
            print("\x1b[?25h\x1b[?1049l", end="", flush=True)


def paint(con: Console, lines: list[str]) -> None:
    if con.tty:
        width = shutil.get_terminal_size((100, 40)).columns - 1
        print("\x1b[H" + "".join("\x1b[K" + line[:width] + "\n" for line in lines) + "\x1b[J",
              end="", flush=True)
    else:
        print("\n".join(lines))


def cmd_jog(s: Session):
    """Live: every servo's count and angle, the 3D following the real ones; move one by keys.

    For checking IDs: pick a joint, nudge it, and see which real joint moves. Only the
    servos you move get torque (limited, slow), and only through the guard: a step
    waits for the last one to be reached and goes on from it, and the torque is
    dropped if the joint stalls, is pushed, goes silent or reboots.
    """
    bus, cal = s.bus, s.cal
    present = set(s.present())
    names = s.joints
    if not present:
        print("  no servo answers: check the bus first")
        return
    for n in present:
        bus.torque(cal.joints[n].id, False)
    s.start_poller([n for n in names if n in present])
    s.mirror([n for n in names if n in present])
    s.view.all_labels = True
    sel, msg, last_step = 0, "turn joints by hand, or select one and move it with the keys", 0.0
    typed, typed_t = "", 0.0  # the first digit of a two-digit joint number
    if any(cal.joints[n].sign is None for n in present):
        msg = "direction not calibrated: 3D and robot may turn opposite ways (sign, not ID)"

    def draw():
        pos = s.poller.snapshot()
        lines = [msg, "", f"   #  {'joint':11s}  ID  cnt     angle  sg  torque"]
        for i, n in enumerate(names):
            j = cal.joints[n]
            mark = ">" if i == sel else " "
            sign = {None: " ?", 1: "+1", -1: "-1"}[j.sign]
            head = f" {mark}{i + 1:>2}  {short(n):11s}  {j.id:>2}"
            if n not in present:
                lines.append(f"{head}    -  no answer  {sign}")
                continue
            c = pos.get(j.id)
            if c is None or s.poller.age(j.id) > 0.6:
                c, ang = "?", "NO REPLY"
            else:
                ang = deg(cal.q(n, c))
            if j.id in s.armed:
                tq = f"ON {s.guard.goal_of(j.id)}"
            elif j.id in s.guard.faults:
                tq = "STOPPED"
            else:
                tq = "off"
            lines.append(f"{head}  {c:>4}  {ang:>8}  {sign}  {tq}")
        paint(s.con, lines + [""] + JOG_HELP.split("\n"))

    def arm(n) -> str | None:
        """Torque on for `n`, or why not."""
        sid = cal.joints[n].id
        if sid in s.armed:
            return None
        if s.poller.age(sid) > 0.6:
            return f"{n}: NO REPLY -- not switching its torque on"
        if s.guard.arm(sid, s.args.torque, s.counts.slow) is None:
            return f"{n}: torque not switched on (no stable reading, or writes not confirmed)"
        return None

    print(f"\nLive jog. Torque limited to {s.args.torque}/1000, moves at ~40deg/s.\n")
    with fullscreen(s.con):
        with s.con.keys():
            draw()
            while True:
                if s.poller.error is not None:
                    msg = f"bus lost ({s.poller.error}); check the URT-2's USB, then run again"
                    draw()
                    break
                events = s.events()
                if events:
                    msg = "STOPPED " + " | ".join(events)
                n = names[sel]
                sid = cal.joints[n].id
                s.view.focus(n, "selected")
                k = s.con.poll(0.1)
                if k is None:
                    if s.con.tty or events:
                        draw()
                    continue
                try:
                    if k == "q":
                        break
                    elif k.startswith("viewer:"):
                        msg = (f"'{k[7:]}' went to the 3D window: letters and digits work in the "
                               f"terminal only, click it first")
                    elif k in ("up", "w"):
                        sel = (sel - 1) % len(names)
                    elif k in ("down", "s"):
                        sel = (sel + 1) % len(names)
                    elif k.isdigit():
                        # Joint numbers past 9 take two digits: a second digit within 0.8 s
                        # makes one number ("1", "5" -> 15) if there is such a joint.
                        now = time.monotonic()
                        two = int(typed + k) if typed and now - typed_t < 0.8 else None
                        if two is not None and 1 <= two <= len(names):
                            sel, typed = two - 1, ""
                        else:
                            n_ = 10 if k == "0" and len(names) < 11 else int(k)
                            sel = n_ - 1 if 1 <= n_ <= len(names) else sel
                            typed, typed_t = k, now
                    elif k in ("left", "right", "a", "d", "A", "D", "pgup", "pgdn"):
                        now = time.monotonic()
                        if n not in present:
                            msg = f"{n}: ID {sid} does not answer"
                        elif sid in s.guard.faults and sid not in s.armed:
                            msg = f"{n}: {s.guard.faults[sid]} -- space gives it torque again"
                        elif now - last_step < KEY_GAP:
                            pass  # a held key: one step per KEY_GAP at most
                        elif (why := arm(n)) is not None:
                            msg = why
                        else:
                            p, g = s.guard.position(sid), s.guard.goal_of(sid)
                            if p is None:
                                msg = f"{n}: no recent position"
                            elif g is not None and abs(s.delta(g, p)) > s.counts.reached:
                                pass  # the last step is not reached yet: no running ahead
                            else:
                                dq = math.radians({"left": -2, "a": -2, "right": 2, "d": 2, "A": -10,
                                                   "D": 10, "pgdn": -10, "pgup": 10}[k])
                                # From the last goal, which it has reached: from where it is, a
                                # step smaller than the loop's settling error (EM3) never moves it.
                                q = jog_limit(s, n, cal.q(n, p if g is None else g) + dq)
                                err = s.guard.command(sid, cal.count(n, q))
                                msg = err or f"{n} (ID {sid}) -> {deg(q)}: which REAL joint moved?"
                                last_step = now
                    elif k == "z" and n in present:
                        why = arm(n)
                        if why is None:
                            why = s.guard.move_to(sid, cal.joints[n].zero, speed=s.counts.slow)
                        msg = why or f"{n} -> zero (count {cal.joints[n].zero})"
                    elif k in (" ", "t") and n in present:
                        if sid in s.armed:
                            s.release(sid)
                            msg = f"{n}: torque off"
                        else:
                            msg = arm(n) or f"{n}: torque on, holding"
                    elif k == "f":
                        cal.joints[n].sign = -(cal.joints[n].sign or 1)
                        s.save()
                        msg = f"{n}: direction set to {cal.joints[n].sign:+d} and saved"
                    elif k == "F":
                        for m in names:
                            cal.joints[m].sign = -(cal.joints[m].sign or 1)
                        s.save()
                        msg = "every joint's direction flipped and saved"
                    elif k == "r":
                        s.release()
                        msg = "all torque off"
                except Exception as exc:  # the port went away mid-write
                    msg = f"bus error: {exc}"
                    draw()
                    break
                draw()
    s.view.focus(None)
    signs = ", ".join(f"{short(n)} {({None: '?', 1: '+1', -1: '-1'})[cal.joints[n].sign]}" for n in names)
    print(f"directions now: {signs}")
    if msg.startswith(("bus lost", "bus error", "STOPPED")):
        print(msg)


# --------------------------------------------------------------------------- bus test

def cmd_bus(s: Session):
    """Bus quality, read only: no torque, no writes.

    Reads every planned servo in turn, as fast as the bus allows, and counts per servo
    the reads that got no answer, those that got a garbled one (bytes but no valid
    frame), and position jumps no hand could make. Flex the wiring and press on each
    hand-soldered board in turn while it runs: a bad joint shows as a burst of errors
    on the servos behind it. If the URT-2 drops off USB it is counted and reopened.
    """
    bus, cal = s.bus, s.cal
    names = s.joints
    ids = [cal.joints[n].id for n in names]
    st = {sid: {"n": 0, "none": 0, "bad": 0, "jump": 0, "last": None, "t": 0.0, "errs": deque()}
          for sid in ids}
    drops, lost, t_start, t_draw = 0, False, time.monotonic(), 0.0
    msg = "flex each wire and press each soldered board in turn: bad spots show as bursts (####)"

    def draw():
        now = time.monotonic()
        lines = [msg, f"running {now - t_start:5.0f}s   URT-2 drop-outs: {drops}" + ("   RECONNECTING" if lost else ""),
                 "", f"  {'joint':11s}  ID   reads  fail%  none  bad  jump   pos  last 2s"]
        for n, sid in zip(names, ids):
            r = st[sid]
            while r["errs"] and now - r["errs"][0] > 2.0:
                r["errs"].popleft()
            fails = r["none"] + r["bad"]
            pct = 100.0 * fails / r["n"] if r["n"] else 0.0
            pos = r["last"] if r["last"] is not None else "-"
            lines.append(f"  {short(n):11s}  {sid:>2}  {r['n']:>6}  {pct:5.1f}  {r['none']:>4}  {r['bad']:>3}  "
                         f"{r['jump']:>4}  {pos:>4}  {'#' * min(20, len(r['errs']))}")
        lines += ["", "r reset counts   q quit   (read only: nothing is written to the servos)"]
        paint(s.con, lines)

    with fullscreen(s.con):
        with s.con.keys():
            while True:
                if lost:
                    time.sleep(0.5)
                    if bus.reopen():
                        lost, msg = False, f"URT-2 back after drop-out {drops}"
                else:
                    for sid in ids:
                        try:
                            kind, data = bus.probe(sid)
                        except Exception as exc:  # the URT-2 dropped off USB
                            drops, lost = drops + 1, True
                            msg = f"URT-2 gone ({exc}); reopening..."
                            break
                        now, r = time.monotonic(), st[sid]
                        r["n"] += 1
                        if kind == "ok":
                            v = s.kind.from_u16(data)
                            if r["last"] is not None and now - r["t"] < 0.2 and abs(s.delta(r["last"], v)) > s.counts.jump:
                                r["jump"] += 1
                                r["errs"].append(now)
                            r["last"], r["t"] = v, now
                        else:
                            r[kind] += 1
                            r["errs"].append(now)
                k = s.con.poll(0.0 if not lost else 0.05)
                if k == "q":
                    break
                if k == "r":
                    for r in st.values():
                        r.update(n=0, none=0, bad=0, jump=0, errs=deque())
                    drops, t_start = 0, time.monotonic()
                if time.monotonic() - t_draw > 0.2:
                    draw()
                    t_draw = time.monotonic()
    print(f"bus test, {time.monotonic() - t_start:.0f}s, URT-2 drop-outs {drops}:")
    for n, sid in zip(names, ids):
        r = st[sid]
        pct = 100.0 * (r["none"] + r["bad"]) / r["n"] if r["n"] else 0.0
        print(f"  {short(n):11s} ID {sid}: {r['n']} reads, {pct:.1f}% failed "
              f"({r['none']} no answer, {r['bad']} garbled), {r['jump']} jumps")


def cmd_regs(s: Session):
    """The settings that make a servo soft or weak, read only: nothing is written.

    In simulation the walking servos fit as ~4x softer than the model (kp 1.5-2.7
    N*m/rad, 3x the damping), and with that softness no push lifts a foot
    (docs/results/2026-10-09-biped10-slow-walk.md section 9). Addresses from Feetech's
    SCS-series memory table, not yet checked on this SC0043 batch: max torque 16-17 (of
    1000; calib and jog lower it and write the old value back on exit), position-loop
    P/D/I 21/22/23, punch 24-25, CW/CCW dead band 26/27. Read on the biped 2026-10-17:
    max torque 1000, P/D/I 15/15/0, punch 60, dead band 1/1 on every servo.

    EM3: its own table (ostrbot/em3.py). One bare servo read (2026-10-30): current
    limit 400 mA, cap (target current) 400, P/I/D 6000/0/150, punch 0, dead band 1/1
    (0.1 deg), mode 1, shutdown on stall and overheating (0x24), flash switch 0.
    """
    if s.kind is EM3:
        return _regs_em3(s)
    bus, cal = s.bus, s.cal
    print(f"  {'joint':11s}  ID  maxtorque   P   D   I  punch  dead CW/CCW  lock   temp")
    for n in s.joints:
        sid = cal.joints[n].id
        a = bus.read(sid, 9, 19)        # 9..27
        b = bus.read(sid, 48, 16)       # 48..63
        if a is None or b is None:
            print(f"  {short(n):11s}  {sid:>2}  no answer")
            continue
        r = lambda addr: a[addr - 9]
        u16 = lambda addr: (a[addr - 9] << 8) | a[addr - 8]
        print(f"  {short(n):11s}  {sid:>2}  {u16(16):>9}  {r(21):>2}  {r(22):>2}  {r(23):>2}  {u16(24):>5}  "
              f"{r(26):>4}/{r(27):<4}   {b[0]:>4}  {b[63 - 48]:>4}C")   # 62, voltage, reads 0
    print("read only: nothing was written to the servos")


def _regs_em3(s: Session):
    bus, cal = s.bus, s.cal
    lo, hi = em3.REG_MIN_ANGLE_LIMIT, em3.REG_PRESENT_CURRENT + 2
    print(f"  {'joint':11s}  ID  model  limits     maxcur  cap(mA)     P   I    D  punch  dead  "
          f"mode  shutdn  flash  volts  temp   mA")
    for n in s.joints:
        sid = cal.joints[n].id
        m = bus.read(sid, lo, hi - lo)          # 0x0B..0x4D in one read: works on the EM3
        model = bus.model(sid)
        if m is None:
            print(f"  {short(n):11s}  {sid:>2}  no answer" + (f" ({bus.alarm(sid)})" if bus.alarm(sid) else ""))
            continue
        u8 = lambda addr: m[addr - lo]
        u16 = lambda addr: em3.from_le16(m[addr - lo:])
        cur = u16(em3.REG_PRESENT_CURRENT)
        print(f"  {short(n):11s}  {sid:>2}  {model or '?':>5}  {u16(em3.REG_MIN_ANGLE_LIMIT):>4}..{u16(em3.REG_MAX_ANGLE_LIMIT):<4}  "
              f"{u16(em3.REG_MAX_CURRENT):>6}  {u16(em3.REG_TARGET_CURRENT):>7}  {u16(em3.REG_P_GAIN):>5} "
              f"{u16(em3.REG_I_GAIN):>3} {u16(em3.REG_D_GAIN):>4}  {u8(em3.REG_PWM_PUNCH):>5}  "
              f"{u8(em3.REG_CW_DEADBAND)}/{u8(em3.REG_CCW_DEADBAND)}  {u8(em3.REG_CONTROL_MODE):>4}  "
              f"{u8(em3.REG_SHUTDOWN_CONDITION):#6x}  {u8(em3.REG_FLASH_SWITCH):>5}  "
              f"{u8(em3.REG_PRESENT_VOLTAGE) / 10:5.1f}  {u8(em3.REG_PRESENT_TEMPERATURE):>3}C  "
              f"{cur - 65536 if cur > 32767 else cur:>4}")
    print("read only: nothing was written to the servos")


def step_stats(rows, counts_per_rad: float, sign: int | None) -> dict:
    """Medians over a step recording's steps: time to 90 %, mid-travel speed each way
    (rad/s, by +q / -q of the joint), overshoot (% of the step), settling error (counts)."""
    t90, over, settle, speed = [], [], [], {+1: [], -1: []}
    for k in range(1, len(rows)):
        if rows[k][1] == rows[k - 1][1]:
            continue
        g0, g1 = rows[k - 1][1], rows[k][1]
        end = k
        while end < len(rows) and rows[end][1] == g1:
            end += 1
        ts = np.array([r[0] for r in rows[k:end]]) - rows[k][0]
        ps = np.array([r[2] for r in rows[k:end]], dtype=float)
        if len(ps) < 5:
            continue
        frac = (ps - g0) / (g1 - g0)
        reached = np.any(frac >= 0.9)
        if reached:
            t90.append(ts[np.argmax(frac >= 0.9)])
        over.append(frac.max() - 1)
        settle.append(abs(ps[ts > ts[-1] - 0.15].mean() - g1))
        # the first pass only: a joint that sags back later crosses 20-80 % again, slowly
        first = np.arange(len(frac)) < (np.argmax(frac >= 0.9) if reached else len(frac))
        mid = (frac > 0.2) & (frac < 0.8) & first
        if mid.sum() > 3:
            v = abs(np.polyfit(ts[mid], ps[mid], 1)[0]) / counts_per_rad
            speed[int(np.sign(g1 - g0)) * (sign or 1)].append(v)
    med = lambda x: float(np.median(x)) if len(x) else float("nan")
    return {"t90_ms": 1000 * med(t90), "speed_pos": med(speed[+1]), "speed_neg": med(speed[-1]),
            "overshoot_pct": 100 * med(over), "settle_counts": med(settle)}


def cmd_step(s: Session):
    """Step responses, joint after joint, the robot hanging with its feet off the ground.

    Every joint gets torque and holds where it is. Then, joint by joint (--joint to pick
    some, all of them otherwise), Enter tests the next one: from where it is, +amp, back,
    -amp, back (--amp deg, at most STEP_AMP_MAX; --side + or - for one way only), each held
    --hold s, --reps times, at the servo's full speed and --torque (give 1000, what the walk
    uses). Past 12 deg each joint asks again, showing the angles it will reach: the model's
    joint ranges are placeholders, not the legs' real stops. Its result is printed at once
    and the readings saved, with the servo's P/D/I, to runs/servo_step/; at the end a
    table compares each joint with its other side. The walks cannot tell a servo's speed
    from its stiffness (docs/results/2026-10-09-biped10-slow-walk.md section 9.7); this
    can. All through the guard: a stall, a push or silence drops that joint's torque.

    Big steps (20-40 deg) tell whether the servo has a hard top speed of ~6 rad/s or only
    a soft position loop that moves faster the farther the goal is: the +-10 deg steps fit
    both equally well, and the two predict 6 vs 16 rad/s for a 40 deg step.
    """
    a, bus, cal = s.args, s.bus, s.cal
    present = s.present()
    names = pick_joints(s, a.joint) if a.joint else list(present)
    if not names:
        print(f"--joint {a.joint}: no such joint (numbers or names from the table)")
        return
    names = [n for n in names if n in present]
    amp_deg = min(abs(a.amp), STEP_AMP_MAX)
    amp = round(math.radians(amp_deg) * cal.counts_per_rad)
    ways = {"both": (+1, -1), "+": (+1,), "-": (-1,)}[a.side]
    print(f"  {len(names)} joints, steps of {'+-' if len(ways) == 2 else a.side}{amp_deg:.1f} deg ({amp} counts), "
          f"held {a.hold:.1f} s, {a.reps} times each, max torque {a.torque}/1000")
    if not s.con.confirm("robot hanging, both feet off the ground, nothing in the legs' way?"):
        print("nothing moved")
        return
    failed = s.arm(present, a.torque)
    if failed:
        s.release()
        print(f"  torque not switched on for {failed}: nothing moved")
        return
    results = {}

    def test(n: str) -> None:
        j = cal.joints[n]
        sid = j.id
        if sid not in s.armed and s.guard.arm(sid, a.torque, s.counts.slow) is None:
            print(f"  {n}: torque not switched on, skipped")
            return
        start = s.guard.position(sid)
        if start is None:
            print(f"  {n}: no recent position, skipped")
            return
        r = s.view.joint_range(n) if j.sign is not None else None
        steps = [w * (j.sign or 1) * amp for w in ways]    # --side is the joint angle's sign
        ends = [start + c for c in steps]
        if r is not None and any(not r[0] <= cal.q(n, c) <= r[1] for c in ends):
            print(f"  {n}: {amp_deg:.0f} deg from {deg(cal.q(n, start))} leaves the model's range "
                  f"{deg(r[0])}..{deg(r[1])}: skipped (move it nearer the middle, a smaller --amp, "
                  f"or --side)")
            return
        if amp_deg > 12.0 and not s.con.confirm(
                f"{n} goes from {deg(cal.q(n, start))} to " + " and ".join(deg(cal.q(n, c)) for c in ends)
                + " at full speed: clear of the body, the other leg and its own stops?"):
            print(f"  {n}: skipped")
            return
        p_, d_, i_ = bus.pid(sid) or (None, None, None)
        bus.set_speed(sid, 0)    # 0 = full speed, as the ESP32 arms them for walking
        rows, t0 = [], time.monotonic()

        def hold(goal: int, seconds: float) -> bool:
            why = s.guard.command(sid, goal, verify=False, max_step=amp + s.kind.c(2.6))
            if why:
                print(f"  {n} stopped: {why}")
                return False
            t_end = time.monotonic() + seconds
            while time.monotonic() < t_end:
                t_read = time.monotonic()
                pos = bus.position(sid)
                if pos is not None:
                    rows.append((time.monotonic() - t0, goal, pos))
                time.sleep(max(0.0, 0.001 - (time.monotonic() - t_read)))   # at most 1 kHz
                if sid in s.guard.faults:
                    print(f"  {n} stopped: {s.guard.faults[sid]}")
                    return False
            return True

        ok = hold(start, 0.3)
        for _ in range(a.reps):
            for goal in [g for c in steps for g in (start + c, start)]:
                ok = ok and hold(goal, a.hold)
        bus.set_speed(sid, s.counts.slow)
        if not rows:
            print(f"  {n}: no readings")
            return
        out = REPO / "runs" / "servo_step" / f"{time.strftime('%Y%m%d-%H%M%S')}-{n}-P{p_}D{d_}.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w") as f:
            f.write(f"# joint {n} id {sid} P {p_} D {d_} I {i_} max_torque {a.torque} amp_counts {amp} "
                    f"counts_per_rad {cal.counts_per_rad:.4f} sign {j.sign}\n")
            f.write("t,goal,pos\n")
            f.writelines(f"{t:.5f},{g},{p}\n" for t, g, p in rows)
        st = step_stats(rows, cal.counts_per_rad, j.sign)
        results[n] = st
        print(f"  {short(n):11s} ID {sid:>2} P/D {p_}/{d_}: 90% in {st['t90_ms']:4.0f} ms, speed +q {st['speed_pos']:4.1f} "
              f"/ -q {st['speed_neg']:4.1f} rad/s, overshoot {st['overshoot_pct']:+4.0f}%, settles {st['settle_counts']:.1f} counts"
              f"{'' if ok else '  (cut short)'}  [{len(rows) / max(rows[-1][0], 1e-6):.0f} readings/s -> {out.name}]")

    try:
        for i, n in enumerate(names):
            k = s.con.ask(f"[{i + 1}/{len(names)}] Enter: test {n}   s: skip   q: stop ")
            if k == "q":
                break
            if k == "s":
                continue
            test(n)
    finally:
        s.release()
    if not results:
        return
    # Mirrored legs: the left's +q is the right's -q. A hanging leg is helped by gravity one
    # way and held back the other, so each way is compared with its own mirror.
    print("\n  joint       90% to target L / R      speed, same way of each leg (rad/s)     verdict")
    for leg_joint in LEG:
        l, r = results.get(f"left_{leg_joint}"), results.get(f"right_{leg_joint}")
        if not (l and r):
            continue
        ways = [(l["speed_pos"], r["speed_neg"]), (l["speed_neg"], r["speed_pos"])]
        ratios = [rv / lv for lv, rv in ways if np.isfinite(lv) and np.isfinite(rv) and lv > 0]
        t_ratio = l["t90_ms"] / r["t90_ms"] if r["t90_ms"] > 0 else float("nan")   # >1: left takes longer
        slower = []
        if t_ratio > 1.18 and all(x > 1.0 for x in ratios):
            slower = "left slower"
        elif t_ratio < 0.85 and all(x < 1.0 for x in ratios):
            slower = "right slower"
        else:
            slower = "about the same" if 0.85 <= t_ratio <= 1.18 else "mixed (one way each)"
        print(f"  {leg_joint:10s}  {l['t90_ms']:4.0f} / {r['t90_ms']:4.0f} ms              "
              + "   ".join(f"L {lv:4.1f} R {rv:4.1f}" for lv, rv in ways) + f"     {slower}")


def cmd_gains(s: Session):
    """Set the position-loop P (and D) of every servo: --p, --d.

    Only until the servos are powered off (LOCK = 1, as MAX_TORQUE; the EM3's flash
    switch 0): power them off and on to go back to what they had. --persist writes the
    EEPROM, and asks first. No torque is switched on. The robot fits ~4x softer than
    modelled with P = 15 (docs/results/2026-10-09-biped10-slow-walk.md section 9.2), so
    this is for trying a stiffer P; a higher P can buzz or run hot, so feel the joints
    after. The EM3's gains are on another scale (factory P/D 6000/150).
    """
    a, bus, cal = s.args, s.bus, s.cal
    if a.p is None and a.d is None:
        print("give --p and/or --d (e.g. --p 30)")
        return
    lo, hi = s.kind.gain_range
    for v in (a.p, a.d):
        if v is not None and not lo <= v <= hi:
            print(f"{v}: out of the range this tool writes ({lo}..{hi})")
            return
    if a.persist and not s.con.confirm(
            f"write P={a.p} D={a.d} into the EEPROM of all {len(s.joints)} servos (kept after power-off)?"):
        print("nothing written")
        return
    where = "EEPROM (kept)" if a.persist else "RAM (until the servos are powered off)"
    print(f"  {'joint':11s}  ID   P/D before  ->  after    [{where}]")
    for n in s.joints:
        sid = cal.joints[n].id
        before = bus.gains(sid)
        ok = bus.set_gains(sid, a.p, a.d, persist=a.persist)
        after = bus.gains(sid)
        fmt = lambda g: "?" if g is None else f"{g[0]}/{g[1]}"
        print(f"  {short(n):11s}  {sid:>2}   {fmt(before):>9s}  ->  {fmt(after):<7s}{'' if ok else '  FAILED, run it again'}")


# --------------------------------------------------------------------------- main


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["view", "prep", "ids", "calib", "limits", "check", "jog", "bus", "regs", "gains", "step"])
    p.add_argument("--servo", choices=sorted(SERVO_KINDS), default=EM3.name,
                   help="servo model: em3 (EM-2030, default) or sc0043")
    p.add_argument("--model", help="MJCF to load, any (its hinge joints are the joints); default: "
                                   + ", ".join(f"{k} {os.path.relpath(v, REPO)}" for k, v in DEFAULT_MODEL.items()))
    p.add_argument("--calib", help="calibration file to read and write (default: "
                                   + ", ".join(f"{k} {os.path.relpath(v, REPO)}" for k, v in DEFAULT_CALIB.items()) + ")")
    p.add_argument("--port", help="URT-2 serial port (default: the one in the file, or the only one)")
    p.add_argument("--torque", type=int, default=500,
                   help="max torque while calibrating, of 1000 (EM3: of its current limit)")
    p.add_argument("--redo", action="store_true", help="calib: redo directions and zeros already set")
    p.add_argument("--no-viewer", action="store_true", help="no 3D window")
    p.add_argument("--fake", action="store_true", help="simulated servos, to rehearse")
    p.add_argument("--fake-swap", help="with --fake: two IDs whose servos are swapped, e.g. 13,14")
    p.add_argument("--snapshot", help="view: render the focused joint to this PNG and exit")
    p.add_argument("--joint", help="calib: joints to calibrate again, numbers or names, comma-separated "
                                   "(e.g. 7,9 or right_hip_roll); view --snapshot: the joint to show")
    p.add_argument("--angle", type=float, default=20.0, help="view --snapshot: its angle, deg")
    p.add_argument("--p", type=int, help="gains: position-loop P to write (factory 15)")
    p.add_argument("--d", type=int, help="gains: position-loop D to write (factory 15)")
    p.add_argument("--persist", action="store_true", help="gains: into the EEPROM, kept after power-off")
    p.add_argument("--amp", type=float, default=10.0,
                   help=f"step: step size, deg (at most {STEP_AMP_MAX:.0f}; past 12 each joint asks again)")
    p.add_argument("--side", choices=("both", "+", "-"), default="both",
                   help="step: +amp and -amp (both), or one way only (+ / -, joint angle sign)")
    p.add_argument("--hold", type=float, default=0.6, help="step: how long each step is held, s")
    p.add_argument("--reps", type=int, default=3, help="step: how many +amp/-amp cycles")
    args = p.parse_args()
    args.model = args.model or str(DEFAULT_MODEL[args.servo])

    if args.command in ("bus", "regs", "gains", "step"):
        args.no_viewer = True  # nothing to show in 3D
    s = Session(args, need_bus=args.command != "view")
    try:
        {"view": cmd_view, "prep": cmd_prep, "ids": cmd_ids, "calib": cmd_calib,
         "limits": cmd_limits, "check": cmd_check, "jog": cmd_jog, "bus": cmd_bus,
         "regs": cmd_regs, "gains": cmd_gains, "step": cmd_step}[args.command](s)
    finally:
        s.cleanup()


if __name__ == "__main__":
    main()
