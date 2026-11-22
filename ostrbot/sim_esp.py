"""The biped and its firmware, simulated, behind a pyserial-shaped port.

`scripts/run_biped.py --sim` talks to this instead of /dev/cu.*: the same
BipedLink, the same frames, servo counts through the same JointMap, IMU
vectors in chip axes through the same ImuMount, at wall-clock speed. So the
whole host side of a real run -- calibration, limits upload, ARM, the ramp to
the start pose, the policy loop and its timing, the stop -- runs once before
the robot is ever powered.

The firmware is emulated, not compiled: the session, limits, ARM and action
rules of firmware/src/biped_safety.cpp that a host script can trip over
(slot roles, ARM needs limits and every driven joint inside them, targets
clamped to the limits and slewed, held slots walked to their count at the hold
rate whatever the actions say, off slots not read, the 100 ms action timeout,
the tilt fault). Its own tests are scripts/test_firmware_native.sh.

The bus has a servo for every slot the JointMap uses: the policy's joints and
the held servos (robot v13's head). The policy's joints are the physics model's;
a held servo is not in the model (welded there at its CAD pose), so it is
emulated as a servo that is where its target is, starting `held_start` rad off
its zero (by hand, unpowered) so the hold has something to do.

The physics is BipedRefWalkEnv's model at its nominal parameters, with the
servo delay applied on the sim's own clock. The robot is held still, as by a
hand, until ARM. With `hang` (run_biped.py sysid) the trunk stays pinned in the
air after ARM, `hang` m above where it stood, as on a stand: the joints move, the
body does not.

The state frame's timing fields are made up to look like the firmware's: the
status reads SIM_READ_US apart in slot order (all positions are in fact taken at
one instant), the goal "written" when the action is accepted (goal_wait_us 0),
the servo delay after that.

The servo gains (BIPED_GAINS, READ_GAINS, ARM's read-back) are emulated as
registers and nothing else: every servo starts at SIM_BASE_GAINS with P 24000, as
after a firmware boot, ARM sets what the session asked for and reports it, and the
physics does not use any of it.
"""

from __future__ import annotations

import time

import mujoco
import numpy as np

from ostrbot.biped_io import ImuMount, JointMap
from ostrbot.protocol import (
    BIPED_SLOTS,
    GRAVITY_SCALE,
    GYRO_SCALE,
    NO_JOINT,
    READ_US_NONE,
    AckCode,
    AckFrame,
    BipedActionFrame,
    BipedFlag,
    BipedGainsFrame,
    BipedLimitsFrame,
    BipedServoGainsFrame,
    BipedStateFrame,
    Command,
    CommandFrame,
    Fault,
    FrameDecoder,
    LogFrame,
    LogLevel,
    Mode,
    MsgType,
    ServoGainsFlag,
)
from ostrbot.walk_env import BipedRefWalkEnv

STATE_PERIOD = 0.020
ACTION_TIMEOUT = 0.100
SIM_READ_US = 420       # one status read at RETURN_DELAY 100 us, estimated (docs/09 §5)
# A servo's baseline in the sim: docs/10's factory P/I/D 6000/0/150 and punch 0, and the
# deadband 1/1 and acc/dec 150/150 all 15 of the robot's servos read (2026-11-03).
SIM_BASE_GAINS = {"p": 6000, "i": 0, "d": 150, "deadband_cw": 1, "deadband_ccw": 1, "punch": 0,
                  "acc": 150, "dec": 150}


class SimEspPort:
    def __init__(self, cfg: dict, joints: JointMap, mount: ImuMount, delay: float = 0.031,
                 held_start: float = 0.15, hang: float = 0.0):
        self.env = BipedRefWalkEnv(cfg, randomize=False)
        self.m, self.d = self.env.model, self.env.data
        if self.m.nu != len(joints.names):
            raise ValueError(f"the model drives {self.m.nu} joints, the joint map {len(joints.names)}")
        self.joints = joints
        self.mount = mount
        self.delay = delay
        self.hang = hang
        self.pinned: np.ndarray | None = None   # the trunk's qpos while hanging
        self.env._pose(self.env.start_pose(0.0, 0.0), z=None)
        self.decoder = FrameDecoder()
        self.out = bytearray()
        self.t_wall0 = time.perf_counter()
        self.sim_t = 0.0                # firmware clock, advances with wall time
        self.next_state = 0.0
        self.seq = 0
        self.session = 1
        self.mode = Mode.DISARMED
        self.fault = Fault.NONE
        self.limits: BipedLimitsFrame | None = None
        self.present = joints.active_mask      # slots with a servo on the bus
        self.table = sum(1 << k for k, sid in enumerate(joints.slot_ids) if sid)
        self.held_pos = np.zeros(BIPED_SLOTS)  # emulated servos, counts
        for k, (slot, zero) in enumerate(zip(joints.held_slots, joints.held_zero)):
            off = held_start * joints.counts_per_rad * (1 if k % 2 == 0 else -1)
            self.held_pos[slot] = zero + off
        self.targets = np.zeros(BIPED_SLOTS, dtype=int)
        self.target_t = 0.0
        self.pending: list[tuple[float, np.ndarray]] = []
        self.last_action_t = 0.0
        self.last_action_seq = 0
        self.history: dict[int, float] = {}
        self.g_arm = np.array([0.0, 0.0, -1.0])
        self.dropped = 0
        self.held = True                # robot held still until ARM
        self.gyro_sum = np.zeros(3)
        self.gyro_n = 0
        self.goal_t_us = 0
        self.request = BipedGainsFrame(0)
        self.gains = {k: BipedGainsFrame(0).resolve(SIM_BASE_GAINS)
                      for k in range(BIPED_SLOTS) if self.present >> k & 1}
        self._log(LogLevel.INFO, "sim biped esp32 ready")

    @property
    def read_mask(self) -> int:
        """The slots read: every one with a servo before the limits, then the active ones."""
        if self.limits is None:
            return self.present
        return (self.limits.drive_mask | self.limits.hold_mask) & self.present

    # ---------------------------------------------------- pyserial interface
    def write(self, data: bytes) -> int:
        self._advance()
        for frame in self.decoder.feed(bytes(data)):
            self._handle(frame)
        return len(data)

    def read(self, n: int = 1) -> bytes:
        self._advance()
        chunk = bytes(self.out[:n])
        del self.out[:n]
        return chunk

    def reset_input_buffer(self) -> None:
        self._advance()
        self.out.clear()

    def close(self) -> None:
        pass

    # --------------------------------------------------------------- robot
    def _measure(self):
        """(counts per slot, gravity and gyro in chip axes)."""
        d = self.d
        counts = np.round(self.held_pos).astype(int)
        counts[self.joints.slots] = self.joints.counts_from_q(self.env._q_enc())   # through the play with actuator.backlash encoder link
        counts = np.where([self.read_mask >> k & 1 for k in range(BIPED_SLOTS)], counts, 0)
        g_trunk = self.env._gravity_true()
        # Mean rate since the last frame, as biped/main.cpp reports it.
        w_trunk = self.gyro_sum / self.gyro_n if self.gyro_n else \
            d.sensordata[self.env.gyro_adr:self.env.gyro_adr + 3].copy()
        # The firmware sees the chip's axes: the inverse of the mount rotation.
        return counts, self.mount.R.T @ g_trunk, self.mount.R.T @ w_trunk

    def _advance(self) -> None:
        target_t = time.perf_counter() - self.t_wall0
        dt = self.m.opt.timestep
        while self.sim_t + dt <= target_t + 1e-12:
            if self.sim_t + 1e-9 >= self.next_state:
                self._sample()
                self.next_state += STATE_PERIOD
            while self.pending and self.pending[0][0] <= self.sim_t + 1e-9:
                counts = self.pending.pop(0)[1]
                self.d.ctrl[:] = self.joints.q_from_frame(counts)
                if self.limits is not None:  # a held servo goes where it is told
                    for k in range(BIPED_SLOTS):
                        if self.limits.hold_mask >> k & 1:
                            self.held_pos[k] = counts[k]
            if not self.held:
                if self.env.enc_link:   # the servo's loop reads through the gear play (actuator.backlash encoder link), as in walk_env
                    goal = self.d.ctrl.copy()
                    self.d.ctrl[:] = self.d.qpos[self.env.qa] + goal - self.env._q_enc()
                self.env.update_friction()
                mujoco.mj_step(self.m, self.d)
                if self.env.enc_link:
                    self.d.ctrl[:] = goal
                if self.pinned is not None:
                    self.d.qpos[:7] = self.pinned
                    self.d.qvel[:6] = 0.0
                    mujoco.mj_forward(self.m, self.d)
                self.gyro_sum += self.d.sensordata[self.env.gyro_adr:self.env.gyro_adr + 3]
                self.gyro_n += 1
            self.sim_t += dt

    def _sample(self) -> None:
        counts, g_chip, w_chip = self._measure()
        if self.mode == Mode.ARMED:
            g_trunk = self.env._gravity_true()
            limit = np.cos(np.radians(self.limits.tilt_limit_cdeg / 100.0))
            if float(g_trunk @ self.g_arm) < limit:
                self._fail(Fault.TILT)
            elif self.sim_t - self.last_action_t > ACTION_TIMEOUT:
                self._fail(Fault.ACTION_TIMEOUT)
        self.seq += 1
        flags = BipedFlag.POS_VALID | BipedFlag.IMU_VALID | BipedFlag.IMU_CALIBRATED
        if self.limits is not None:
            flags |= BipedFlag.LIMITS_SET
        if self.mode == Mode.ARMED:
            flags |= BipedFlag.TORQUE_ON
        t_us = int(self.sim_t * 1e6) & 0xFFFFFFFF
        read = [k for k in range(BIPED_SLOTS) if self.read_mask >> k & 1]
        read_us = [READ_US_NONE] * BIPED_SLOTS
        for n, k in enumerate(read):
            read_us[k] = 20 + n * SIM_READ_US
        bus_us = len(read) * SIM_READ_US
        frame = BipedStateFrame(
            seq=self.seq, t_us=t_us, session_id=self.session,
            pos=tuple(int(c) for c in counts), pos_valid=self.read_mask, pos_age_us=bus_us + 300,
            gravity=tuple(int(round(v * GRAVITY_SCALE)) for v in g_chip),
            gyro=tuple(int(np.clip(round(v * GYRO_SCALE), -32768, 32767)) for v in w_chip),
            imu_age_us=2000, target=tuple(int(c) for c in self.targets),
            action_seq=self.last_action_seq, flags=flags, mode=self.mode, fault=self.fault,
            fault_joint=NO_JOINT, temp_c=tuple(30 if self.read_mask >> k & 1 else 0
                                               for k in range(BIPED_SLOTS)),
            volt_dv=74, goal_t_us=self.goal_t_us, goal_wait_us=0, read_us=tuple(read_us),
            cycle_us=int(STATE_PERIOD * 1e6) if self.seq > 1 else 0, bus_us=bus_us, imu_us=300,
            host_us=40, gain_us=400 if self.mode == Mode.ARMED else 0, tx_us=60,
        )
        self.history[self.seq] = self.sim_t
        self.history.pop(self.seq - 16, None)
        self.out += frame.encode()
        self.gyro_sum[:] = 0.0
        self.gyro_n = 0

    # ------------------------------------------------------------ firmware
    def _log(self, level: LogLevel, text: str) -> None:
        self.out += LogFrame(level, text).encode()

    def _ack(self, seq: int, ref: MsgType, code: AckCode, detail: int = 0) -> None:
        self.out += AckFrame(seq, ref, code, detail).encode()

    def _fail(self, fault: Fault) -> None:
        if self.mode != Mode.FAULT:
            self.mode = Mode.FAULT
            self.fault = fault
            self.d.ctrl[:] = self.d.qpos[self.env.qa]
            self.pending.clear()
            self.held = True
            self._log(LogLevel.ERROR, f"fault {int(fault)} joint 255")

    def _limits_ok(self, f: BipedLimitsFrame) -> bool:
        """BipedSafety::OnLimits's checks."""
        drive, hold = f.drive_mask, f.hold_mask
        roles = drive | hold
        if drive & hold or not roles or roles & ~self.table:
            return False
        top = self.joints.count_max
        for k in range(BIPED_SLOTS):
            if drive >> k & 1 and not f.lo[k] < f.hi[k] <= top:
                return False
            if hold >> k & 1 and not f.lo[k] == f.hi[k] <= top:
                return False
        return 0 < f.tilt_limit_cdeg <= 9000 and f.rate_counts_s > 0 and \
            (not hold or f.hold_rate_counts_s > 0)

    def _handle(self, frame) -> None:
        if isinstance(frame, BipedLimitsFrame):
            if self.mode == Mode.ARMED:
                code = AckCode.REJECTED_ARMED
            elif not self._limits_ok(frame):
                code = AckCode.BAD_LIMITS
            else:
                self.limits = frame
                code = AckCode.OK
            self._ack(frame.seq, MsgType.BIPED_LIMITS, code, self.session)
        elif isinstance(frame, BipedActionFrame):
            if frame.ref_state_seq not in self.history:
                self._ack(frame.seq, MsgType.BIPED_ACTION, AckCode.REJECTED_UNKNOWN_REF)
            elif self.mode != Mode.ARMED:
                self._ack(frame.seq, MsgType.BIPED_ACTION, AckCode.REJECTED_NOT_ARMED)
            else:
                self.targets = self._next_targets(frame)
                self.goal_t_us = int(self.sim_t * 1e6) & 0xFFFFFFFF
                self.pending.append((self.sim_t + self.delay, self.targets.copy()))
                self.last_action_t = self.sim_t
                self.last_action_seq = frame.seq
        elif isinstance(frame, BipedGainsFrame):
            code = AckCode.REJECTED_ARMED if self.mode == Mode.ARMED else AckCode.OK
            if code == AckCode.OK:
                self.request = frame
            self._ack(frame.seq, MsgType.BIPED_GAINS, code, self.session)
        elif isinstance(frame, CommandFrame):
            self._ack(frame.seq, MsgType.COMMAND, self._command(frame.command), self.session)

    def _servo_gains(self, slot: int, flags: ServoGainsFlag) -> None:
        now = self.gains.get(slot)
        f = {"slot": slot, "servo_id": int(self.joints.slot_ids[slot])}
        if now is not None:
            flags |= ServoGainsFlag.READ | ServoGainsFlag.BASE | ServoGainsFlag.FRESH
            f.update(now)
            f.update({"base_" + k: v for k, v in SIM_BASE_GAINS.items()})
        self.out += BipedServoGainsFrame(flags=flags, **f).encode()

    def _next_targets(self, frame: BipedActionFrame) -> np.ndarray:
        """BipedSafety::OnAction: driven slots clamped and slewed, held ones stepped
        towards their count, off ones untouched."""
        lim = self.limits
        dt = min(self.sim_t - self.target_t, 0.1)
        self.target_t = self.sim_t
        step = max(1, int(lim.rate_counts_s * dt))
        hold_step = max(1, int(lim.hold_rate_counts_s * dt))
        out = self.targets.copy()
        for k in range(BIPED_SLOTS):
            prev = int(self.targets[k])
            if lim.drive_mask >> k & 1:
                want = min(max(int(frame.target[k]), lim.lo[k]), lim.hi[k])
                out[k] = min(max(want, prev - step), prev + step)
            elif lim.hold_mask >> k & 1:
                out[k] = min(max(lim.lo[k], prev - hold_step), prev + hold_step)
        return out

    def _command(self, command: Command) -> AckCode:
        if command == Command.HELLO:
            self.session += 1
            if self.mode != Mode.FAULT:
                self.mode = Mode.DISARMED
            self.limits = None
            self.request = BipedGainsFrame(0)
            return AckCode.OK
        if command == Command.READ_GAINS:
            if self.mode == Mode.ARMED:
                return AckCode.REJECTED_ARMED
            for k in range(BIPED_SLOTS):
                if self.table >> k & 1:
                    self._servo_gains(k, ServoGainsFlag.NONE)
            return AckCode.OK
        if command == Command.DISARM:
            if self.mode == Mode.ARMED:
                self.mode = Mode.DISARMED
                self.held = True
            return AckCode.OK
        if command == Command.CLEAR_FAULT:
            if self.mode == Mode.FAULT:
                self.mode, self.fault = Mode.DISARMED, Fault.NONE
            return AckCode.OK
        if command in (Command.PING, Command.IMU_CALIBRATE):
            return AckCode.OK
        if command == Command.ARM:
            if self.mode == Mode.FAULT:
                return AckCode.FAULT_LATCHED
            if self.limits is None:
                return AckCode.REJECTED_NOT_ARMED
            counts, _, _ = self._measure()
            lim = self.limits
            active = lim.drive_mask | lim.hold_mask
            for k in range(BIPED_SLOTS):
                if active >> k & 1 and not self.present >> k & 1:
                    return AckCode.REJECTED_NOT_ARMED   # a servo that does not answer
                if lim.drive_mask >> k & 1 and not lim.lo[k] <= counts[k] <= lim.hi[k]:
                    return AckCode.REJECTED_NOT_ARMED
            self.targets = np.where([active >> k & 1 for k in range(BIPED_SLOTS)], counts, 0)
            self.target_t = self.sim_t
            self.goal_t_us = int(self.sim_t * 1e6) & 0xFFFFFFFF
            self.d.ctrl[:] = self.joints.q_from_frame(counts)
            self.g_arm = self.env._gravity_true()
            self.last_action_t = self.sim_t
            self.mode = Mode.ARMED
            self.held = False
            for k in range(BIPED_SLOTS):
                if active >> k & 1:
                    self.gains[k] = self.request.resolve(SIM_BASE_GAINS)
                    self._servo_gains(k, ServoGainsFlag.ARM)
            if self.hang:
                self.pinned = self.d.qpos[:7].copy()
                self.pinned[2] += self.hang
                # Put back after every step, a free trunk would still fall with its joints inside the step and they'd feel no gravity.
                self.m.dof_armature[:6] = 1e6
                self.d.qpos[:7] = self.pinned
                mujoco.mj_forward(self.m, self.d)
            return AckCode.OK
        return AckCode.UNKNOWN_TYPE

    # ------------------------------------------------------------- report
    @property
    def trunk_xy(self) -> np.ndarray:
        return self.d.qpos[:2].copy()
