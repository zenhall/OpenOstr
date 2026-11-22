"""Servo system identification on the hanging robot: the excitation, the log, a first look.

`scripts/run_biped.py sysid` drives one joint at a time through steps and a chirp
around its start pose (every other joint holds the pose) and logs every state
frame with the firmware's own timing (protocol.BipedStateFrame). What is here
needs no robot: the profile, the notes that say how the log's times relate, and
the per-joint summary printed after each joint (lag at the best correlation,
step gain, top speed). The model fit itself is done from the CSV.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

STEP_PLATEAU_S = 0.3     # a target held this long is a step's level
SETTLE_WINDOW_S = 0.1    # the end of a level the settled position is taken over
MIN_STEP_RAD = math.radians(5.0)


@dataclass(frozen=True)
class Profile:
    """Offsets from the start angle: rest, steps 0 -> +a -> 0 -> -a -> 0 for each a,
    rest, an exponential chirp, rest."""

    steps_deg: tuple = (10.0, 20.0, 30.0)
    step_hold: float = 0.6
    chirp_amp_deg: float = 8.0
    chirp_f0: float = 0.3
    chirp_f1: float = 6.0
    chirp_seconds: float = 12.0
    rest: float = 1.0
    chirp_taper: float = 0.5   # the amplitude fades out over the chirp's last seconds
    chirp_amp_end_deg: float | None = None   # the amplitude ramps linearly to this over the chirp; None: constant

    def levels_deg(self) -> list[float]:
        out = [0.0]
        for a in self.steps_deg:
            out += [a, 0.0, -a, 0.0]
        return out

    @property
    def steps_seconds(self) -> float:
        return len(self.levels_deg()) * self.step_hold

    @property
    def duration(self) -> float:
        return 3 * self.rest + self.steps_seconds + self.chirp_seconds

    def offset(self, t: float) -> tuple[float, str]:
        """(offset from the start angle, rad; segment) at `t` s into the profile."""
        if t < self.rest:
            return 0.0, "rest"
        t -= self.rest
        if t < self.steps_seconds:
            return math.radians(self.levels_deg()[int(t / self.step_hold)]), "step"
        t -= self.steps_seconds
        if t < self.rest:
            return 0.0, "rest"
        t -= self.rest
        if t < self.chirp_seconds:
            end = self.chirp_amp_deg if self.chirp_amp_end_deg is None else self.chirp_amp_end_deg
            return math.radians(self.chirp_amp_deg + (end - self.chirp_amp_deg) * t / self.chirp_seconds) * self._chirp(t), "chirp"
        return 0.0, "rest"

    def chirp_hz(self, t: float) -> float:
        """The chirp's frequency `t` s into it: f0 * (f1/f0)^(t/T)."""
        return self.chirp_f0 * (self.chirp_f1 / self.chirp_f0) ** (t / self.chirp_seconds)

    def _chirp(self, t: float) -> float:
        T, k = self.chirp_seconds, self.chirp_f1 / self.chirp_f0
        phase = 2 * math.pi * self.chirp_f0 * (t if k == 1.0 else T * (k ** (t / T) - 1) / math.log(k))
        fade = 1.0
        if t > T - self.chirp_taper:
            fade = 0.5 * (1 + math.cos(math.pi * (t - (T - self.chirp_taper)) / self.chirp_taper))
        return fade * math.sin(phase)

    def as_dict(self) -> dict:
        d = asdict(self)
        d.update(levels_deg=self.levels_deg(), duration_s=self.duration,
                 chirp="exponential: f(t) = f0 * (f1/f0)^(t/T), offset = amp * sin(phase), "
                       f"faded out over the last {self.chirp_taper} s")
        return d


class Unwrap:
    """The firmware's micros() (u32, wraps every 71.6 min) as a monotonic count."""

    def __init__(self):
        self.base = None
        self.last = None
        self.turns = 0

    def __call__(self, raw: int) -> int:
        if self.last is not None and raw < self.last and self.last - raw > 1 << 31:
            self.turns += 1
        self.last = raw
        value = raw + (self.turns << 32)
        if self.base is None:
            self.base = value - 10 ** 6   # keeps a slightly earlier goal time positive
        return value - self.base

    def other(self, raw: int) -> int:
        """Another firmware time close to the last one (a goal write, a read time)."""
        value = raw + (self.turns << 32)
        if value - (self.last + (self.turns << 32)) > 1 << 31:
            value -= 1 << 32
        return value - self.base


TIMING_NOTES = {
    "clocks": "t_us, goal_t_us, sweep_t_us and read_t_us_<slot> are the ESP32's micros(); "
              "the columns ending in _t are the same times unwrapped, in us, counted from 1 s "
              "before this file's first frame. host_rx_s / host_tx_s are the Mac's "
              "time.perf_counter() from the start of the sysid session: when the frame was "
              "decoded, when the action answering it was written to the port.",
    "frame": "t_us is taken after the sweep of status reads and the safety check, just "
             "before the state frame goes out; cycle_us is since the previous sweep started.",
    "reads": "Slots are read one after another in ascending slot order (read_order), starting "
             "at sweep_t_us = t_us - pos_age_us. Slot k's request goes out at "
             "sweep_t_us + read_us_<k> (65535: not read this cycle). The request is 8 bytes "
             "(80 us at 1 Mbps), then the servo waits RETURN_DELAY (return_delay_us) and "
             "answers with 18 bytes (180 us). When in between it samples its encoder is not "
             "documented: between read_t + 80 us and read_t + 80 us + RETURN_DELAY. Since "
             "2026-11-03 night: no request goes out within 400 us of a goal SYNC WRITE (the "
             "read waits; read_us is after the wait), and a read that got no answer is sent "
             "once more at once, read_us then being the second one's.",
    "goals": "fw_tgt_* is the frame's target[]: what the firmware commands after its "
             "clamp and slew. It went out as one SYNC WRITE that had left the UART at "
             "goal_t_us, and every servo takes its goal at that packet's checksum, so at "
             "goal_t_us. goal_wait_us is from the USB read that brought its action "
             "(action_seq) to goal_t_us. sent_* is what the host sent in answer to this "
             "row's frame (sent_seq); it shows up in fw_tgt_* of a later frame.",
    "angles": "*_rad: a policy joint's angle as the policy sees it (calibration zero and "
              "sign), a held servo's offset from its zero (sign +1 where not set); blank "
              "for a slot left alone.",
}

SIM_NOTES = ("--sim: goal_t_us is when the simulated firmware accepted the action and the "
             "sim's servo delay (sim_delay_s) comes after it; read_us is made up "
             "(ostrbot/sim_esp.py SIM_READ_US), every position is from one instant.")


def joint_response(goal_t_us, target, read_t_us, meas, lag_max_s: float = 0.4,
                   grid_s: float = 0.001) -> dict:
    """Lag, gain and top speed of one joint from its log.

    goal_t_us / target: when each goal took effect and what it was (a zero-order hold);
    read_t_us / meas: the measured angle at its read times (NaN: not read). Firmware
    clock, unwrapped. The lag is the shift of the measured angle behind the target
    that correlates best over the whole record; the gain is the median over the steps
    of the settled move over the commanded one; the top speed is the largest
    two-interval difference of the measured angle.
    """
    g_t = np.asarray(goal_t_us, dtype=float) * 1e-6
    u_all = np.asarray(target, dtype=float)
    m_t = np.asarray(read_t_us, dtype=float) * 1e-6
    y = np.asarray(meas, dtype=float)
    ok = np.isfinite(y) & np.isfinite(m_t)
    m_t, y = m_t[ok], y[ok]
    order = np.argsort(g_t, kind="stable")
    g_t, u_all = g_t[order], u_all[order]
    out = {"lag_s": math.nan, "corr": math.nan, "step_gain": math.nan, "step_gains": [],
           "top_speed_rad_s": math.nan, "samples": int(len(y))}
    if len(y) < 10 or len(g_t) == 0:
        return out

    t0 = max(g_t[0], m_t[0])
    grid = np.arange(t0, m_t[-1], grid_s)
    if len(grid) < 2 * int(lag_max_s / grid_s):
        return out
    u = u_all[np.searchsorted(g_t, grid, side="right") - 1]
    yg = np.interp(grid, m_t, y)

    best, best_lag = -2.0, 0
    for lag in range(int(lag_max_s / grid_s) + 1):
        a = u[:len(u) - lag] - u[:len(u) - lag].mean()
        b = yg[lag:] - yg[lag:].mean()
        den = math.sqrt(float(a @ a) * float(b @ b))
        if den > 0 and (c := float(a @ b) / den) > best:
            best, best_lag = c, lag
    out["lag_s"] = best_lag * grid_s
    out["corr"] = best

    # Levels: runs of one target lasting a step's hold; a slewed step's in-between
    # target lasts a cycle and is not one.
    change = np.flatnonzero(np.diff(u) != 0) + 1
    starts = np.concatenate([[0], change])
    ends = np.concatenate([change, [len(u)]])
    window = int(SETTLE_WINDOW_S / grid_s)
    levels = [(u[s], yg[e - window:e].mean()) for s, e in zip(starts, ends)
              if (e - s) * grid_s >= STEP_PLATEAU_S]
    gains = [(y1 - y0) / (u1 - u0) for (u0, y0), (u1, y1) in zip(levels, levels[1:])
             if abs(u1 - u0) >= MIN_STEP_RAD]
    out["step_gains"] = [round(g, 4) for g in gains]
    if gains:
        out["step_gain"] = float(np.median(gains))

    if len(y) >= 3:
        v = (y[2:] - y[:-2]) / np.maximum(m_t[2:] - m_t[:-2], 1e-6)
        out["top_speed_rad_s"] = float(np.abs(v).max())
    return out
