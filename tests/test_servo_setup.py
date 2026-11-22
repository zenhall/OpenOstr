import math
import random
import time
from pathlib import Path

import pytest

from ostrbot.scs import (
    INST_PING,
    INST_READ,
    INST_WRITE,
    REG_ID,
    REG_LOCK,
    REG_MAX_ANGLE_LIMIT,
    REG_MIN_ANGLE_LIMIT,
    REG_PRESENT_POSITION,
    be16,
    build_packet,
    checksum,
)
from ostrbot.servo_setup import (
    CENTER,
    COUNTS_PER_RAD_NOMINAL,
    MAX_STEP,
    Calibration,
    FakeBus,
    Guard,
    Poller,
    ServoBus,
    arm_in_place,
    stable_position,
    both_legs_range,
    detect_moved,
    plan_ids,
    renumber_plan,
    travel_report,
    wait_for_move,
    with_joint_range,
    wrap_delta,
)

REPO = Path(__file__).resolve().parent.parent
LEG = ["hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle"]
JOINTS = [f"{s}_{j}" for s in ("left", "right") for j in LEG]


# --------------------------------------------------------------------------- plan and maths


def test_plan_ids_tens_digit_is_the_leg_and_id_1_is_never_used():
    ids = plan_ids(JOINTS)
    assert [ids[f"left_{j}"] for j in LEG] == [11, 12, 13, 14, 15]
    assert [ids[f"right_{j}"] for j in LEG] == [21, 22, 23, 24, 25]
    assert 1 not in ids.values()
    assert plan_ids(["waist", "left_a"]) == {"waist": 31, "left_a": 11}


def test_wrap_delta_takes_the_short_way_across_the_wrap():
    assert wrap_delta(500, 600) == 100
    assert wrap_delta(1020, 3) == 7
    assert wrap_delta(3, 1020) == -7
    assert wrap_delta(0, 512) == 512 or wrap_delta(0, 512) == -512


def test_detect_moved_keeps_the_largest_above_threshold():
    base = {11: 500, 12: 500, 13: None, 14: 1020}
    now = {11: 510, 12: 440, 13: 700, 14: 20}
    assert detect_moved(base, now, 30) == [(12, -60), (14, 24)][:1]
    assert detect_moved(base, now, 20) == [(12, -60), (14, 24)]


def test_counts_and_angles_round_trip_with_sign_and_zero():
    cal = Calibration.new("m.xml", JOINTS)
    j = cal.joints["right_knee"]
    j.zero, j.sign = 530, -1
    c = cal.count("right_knee", math.radians(30))
    assert c == round(530 - math.radians(30) * COUNTS_PER_RAD_NOMINAL)
    assert abs(cal.q("right_knee", c) - math.radians(30)) < 1 / COUNTS_PER_RAD_NOMINAL
    # an unchecked sign is taken as +1, so the 3D can follow before the direction step
    assert cal.q("left_knee", CENTER + 100) > 0


def test_calibration_file_round_trip(tmp_path):
    cal = Calibration.new("models/biped10/scene.xml", JOINTS)
    cal.joints["left_ankle"].sign = -1
    cal.joints["left_ankle"].lo = -0.5
    cal.port = "/dev/cu.usbmodem1"
    path = cal.save(tmp_path / "servos.yaml")
    back = Calibration.load(path)
    assert back.joints["left_ankle"].sign == -1
    assert back.joints["left_ankle"].lo == -0.5
    assert back.joints["right_ankle"].id == 25
    assert back.port == "/dev/cu.usbmodem1"
    assert back.path == path


def test_add_missing_joints_does_not_reuse_an_id():
    cal = Calibration.new("m.xml", ["left_a"])
    cal.joints["left_a"].id = 12
    added = cal.add_missing(["left_a", "left_b"])  # plan gives left_b ID 12: taken
    assert added == ["left_b"]
    assert cal.joints["left_b"].id == 13


def test_travel_report():
    cal = Calibration.new("m.xml", ["left_knee"])
    ok, _ = travel_report(cal, "left_knee", -1.57, 1.57)
    assert ok
    cal.joints["left_knee"].zero = 485  # an old servo's zero, while a new one goes in at 512
    assert "around 512" in travel_report(cal, "left_knee", -1.57, 1.57, zero=CENTER)[1]
    ok, text = travel_report(cal, "left_knee", -2.5, 0.5)  # 143deg one way does not fit 512+-492
    assert not ok and "needs" in text


# --------------------------------------------------------------------------- renumbering


def apply(plan, ids):
    ids = set(ids)
    for a, b in plan:
        assert a in ids and b not in ids, f"{a}->{b} with {sorted(ids)} on the bus"
        ids.remove(a)
        ids.add(b)
    return ids


def test_renumber_swap_goes_through_temporary_ids():
    plan = renumber_plan({13: 14, 14: 13}, in_use=[11, 12, 13, 14, 15])
    assert len(plan) == 3  # one through a temporary ID, two straight
    assert apply(plan, [11, 12, 13, 14, 15]) == {11, 12, 13, 14, 15}
    # follow servo "A" (ID 13 at the start) through the plan
    a = 13
    for x, y in plan:
        if x == a:
            a = y
    assert a == 14


def test_renumber_to_a_free_id_is_one_write():
    assert renumber_plan({1: 14}, in_use=[1, 11, 12]) == [(1, 14)]


def test_renumber_three_cycle_and_refusals():
    plan = renumber_plan({21: 22, 22: 23, 23: 21}, in_use=[21, 22, 23, 200])
    assert all(t != 200 for _, t in plan)
    assert apply(plan, [21, 22, 23, 200]) == {21, 22, 23, 200}
    with pytest.raises(ValueError):
        renumber_plan({13: 15, 14: 15}, in_use=[13, 14])
    with pytest.raises(ValueError):
        renumber_plan({13: 15}, in_use=[13, 15])  # 15 stays and is taken


# --------------------------------------------------------------------------- joint_range


def test_both_legs_range_intersects_the_mirrored_right_leg():
    cal = Calibration.new("m.xml", JOINTS)
    for j in LEG:
        cal.joints[f"left_{j}"].lo, cal.joints[f"left_{j}"].hi = -1.0, 0.5
        cal.joints[f"right_{j}"].lo, cal.joints[f"right_{j}"].hi = -0.4, 0.8  # mirrored: -0.8..0.4
    rng = both_legs_range(cal, LEG)
    assert rng["knee"] == (-0.8, 0.4)
    cal.joints["right_ankle"].lo = None
    assert both_legs_range(cal, LEG) is None


def test_with_joint_range_rewrites_only_the_block():
    text = (REPO / "configs" / "biped10.yaml").read_text()
    out = with_joint_range(text, {j: (-0.25, 0.75) for j in LEG})
    changed = [(a, b) for a, b in zip(text.splitlines(), out.splitlines()) if a != b]
    assert len(text.splitlines()) == len(out.splitlines())
    assert len(changed) == 6  # five ranges and the PLACEHOLDER comment
    assert "    knee: [-0.250, 0.750]" in out
    assert "PLACEHOLDER: hip_yaw/hip_roll" not in out
    with pytest.raises(ValueError):
        with_joint_range(text, {"elbow": (0, 1)})


# --------------------------------------------------------------------------- fake bus flows


def test_wait_for_move_finds_the_servo_and_its_direction():
    bus = FakeBus([11, 12, 13], mount={12: (13, -1), 13: (12, -1)}, hand_delay=0.05)
    poller = Poller(bus, [11, 12, 13])
    try:
        bus.hand_hint(12, +1)  # joint 12's place holds servo 13, mounted reversed
        kind, (sid, delta) = wait_for_move(poller, 30, lambda t: time.sleep(t), keys="")
        assert kind == "moved" and sid == 13 and delta < 0
    finally:
        poller.stop()
        bus.close()


def test_fake_bus_ignores_a_hand_while_torque_is_on():
    bus = FakeBus([11])
    bus.torque(11, True)
    bus.turn(11, 50)
    assert bus.position(11) == CENTER
    bus.torque(11, False)
    bus.goal(11, 600)  # a goal write switches the torque on, as on the real servo
    assert bus.position(11) == 600 and bus.servos[11]["torque"] == 1


def test_poller_ages_a_servo_that_stops_answering():
    bus = FakeBus([11, 21])
    poller = Poller(bus, [11, 21])
    try:
        time.sleep(0.05)
        assert poller.age(21) < 0.2
        bus.servos.pop(21)  # ID 21 goes silent
        time.sleep(0.3)
        assert poller.age(21) > 0.25 and poller.age(11) < 0.1
        assert poller.snapshot()[21] == CENTER  # the last value stays: only age() tells
    finally:
        poller.stop()


def test_poller_stops_and_reports_a_lost_port():
    class Unplugged(FakeBus):
        calls = 0

        def position(self, sid):
            Unplugged.calls += 1
            if Unplugged.calls > 4:
                raise OSError(6, "Device not configured")  # what the URT-2 dropping off gives
            return super().position(sid)

    poller = Poller(Unplugged([11]), [11])
    time.sleep(0.1)
    assert isinstance(poller.error, OSError)
    poller.stop()


# --------------------------------------------------------------------------- the guard


class Jittery(FakeBus):
    """Position reads that disagree with each other, as on a flaky bus."""

    def position(self, sid):
        Jittery.k = getattr(Jittery, "k", 0) + 1
        return CENTER + (0 if Jittery.k % 2 else 200)


def test_a_move_never_starts_from_an_unstable_reading():
    assert stable_position(FakeBus([11]), 11) == CENTER
    bus = Jittery([11])
    assert stable_position(bus, 11) is None
    assert arm_in_place(bus, 11, 150) is None
    assert bus.servos[11]["torque"] == 0  # and the torque stayed off


def guarded(**kw):
    bus = FakeBus([11], **kw)
    return bus, Guard(bus, {11: "left_knee"}, period=0.02)


def wait_event(guard, timeout=1.5):
    t_end = time.time() + timeout
    while time.time() < t_end:
        ev = guard.drain()
        if ev:
            return ev
        time.sleep(0.02)
    return []


def test_guard_drops_a_stalled_servo():
    bus, g = guarded()
    try:
        bus.obstacles[11] = (0, CENTER + 10)  # a stop 10 counts on
        assert g.arm(11, 500, 150) == CENTER
        assert g.command(11, CENTER + 40) is None
        ev = wait_event(g)
        assert ev and "stalled" in ev[0] and "left_knee" in ev[0]
        assert bus.servos[11]["torque"] == 0 and 11 not in g.armed
        assert "arm it again" in g.command(11, CENTER + 5)  # blocked until armed again
        assert g.arm(11, 500, 150) is not None and g.command(11, CENTER + 5) is None
    finally:
        g.stop()


def test_guard_drops_a_servo_forced_by_hand():
    bus, g = guarded()
    try:
        g.arm(11, 500, 150)
        for _ in range(6):
            bus.force(11, 8)
            time.sleep(0.05)
        ev = wait_event(g)
        assert ev and "pushed" in ev[0]
        assert bus.servos[11]["torque"] == 0
    finally:
        g.stop()


def test_guard_reports_a_reboot_and_a_silent_servo():
    bus, g = guarded()
    try:
        g.arm(11, 500, 150)
        bus.reboot(11)  # comes back limp
        ev = wait_event(g)
        assert ev and "rebooted" in ev[0]
        assert "arm it again" in g.command(11, CENTER)  # a goal now would re-arm it at a stale target
        g.arm(11, 500, 150)
        bus.servos.pop(11)
        ev = wait_event(g)
        assert ev and "stopped answering" in ev[0] and "cut the power" in ev[0]
    finally:
        g.stop()


def test_guard_refuses_goals_it_should_not_send():
    bus, g = guarded()
    try:
        assert "no torque" in g.command(11, CENTER)  # a goal write alone would switch it on
        assert bus.servos[11]["torque"] == 0
        g.arm(11, 500, 150)
        assert "over" in g.command(11, CENTER + MAX_STEP + 1)
        assert g.command(11, CENTER + MAX_STEP) is None
    finally:
        g.stop()


def test_move_to_walks_in_steps_from_where_the_servo_is():
    class Recording(FakeBus):
        def goal(self, sid, count, verify=True):
            self.sent.append((self.servos[sid]["pos"], count))
            return super().goal(sid, count, verify)

    bus = Recording([11], start=1003)
    bus.sent = []
    g = Guard(bus, period=0.02)
    try:
        g.arm(11, 1000, 150)
        assert g.move_to(11, CENTER) is None
        assert bus.position(11) == CENTER
        assert all(abs(c - p) <= MAX_STEP for p, c in bus.sent)  # never more than MAX_STEP ahead
        bus.obstacles[11] = (CENTER - 30, 1023)
        err = g.move_to(11, 300)
        assert err and "stalled" in err
    finally:
        g.stop()


def test_release_restores_the_max_torque():
    bus, g = guarded()
    try:
        g.arm(11, 400, 150)
        assert bus.servos[11]["max_torque"] == 400
        g.release()
        assert bus.servos[11]["max_torque"] == 1000 and bus.servos[11]["torque"] == 0
    finally:
        g.stop()


# --------------------------------------------------------------------------- the real bus, over emulated bytes


class EmulatedBus:
    """pyserial stand-in: SCS servos as memory tables, echoing like the URT-2.

    As the real one (2026-10-04): an ID write is answered by the OLD ID, nothing is
    echoed, and a request is lost outright (no effect, no answer) with probability `loss`.
    EEPROM writes record the LOCK they saw.
    """

    def __init__(self, ids, pos=CENTER, loss=0.0, seed=0, garble=0.0):
        self.loss = loss
        self.garble = garble  # share of answers with one byte flipped on the way back
        self.rng = random.Random(seed)
        self.mem = {}
        for sid in ids:
            m = bytearray(80)
            m[REG_ID] = sid
            m[REG_LOCK] = 1
            m[REG_MIN_ANGLE_LIMIT:REG_MIN_ANGLE_LIMIT + 2] = be16(20)
            m[REG_MAX_ANGLE_LIMIT:REG_MAX_ANGLE_LIMIT + 2] = be16(1003)
            m[REG_PRESENT_POSITION:REG_PRESENT_POSITION + 2] = be16(pos)
            self.mem[sid] = m
        self.rx = b""
        self.eeprom_writes = []

    def reset_input_buffer(self):
        self.rx = b""

    def flush(self):
        pass

    def close(self):
        pass

    def read(self, n):
        out, self.rx = self.rx[:n], self.rx[n:]
        return out

    def write(self, pkt):
        if self.rng.random() < self.loss:
            return
        sid, inst, params = pkt[2], pkt[4], pkt[5:-1]
        assert checksum(pkt[2:-1]) == pkt[-1]
        m = self.mem.get(sid)
        if m is None:
            return
        reply = b""
        if inst == INST_READ:
            addr, count = params
            reply = bytes(m[addr:addr + count])
        elif inst == INST_WRITE:
            addr, data = params[0], params[1:]
            if addr < 40:
                self.eeprom_writes.append((sid, addr, bytes(data), m[REG_LOCK]))
            m[addr:addr + len(data)] = data
            if addr == 42:  # as the SC0043: goal clamped to the angle limits, torque on
                lo, hi = (m[9] << 8) | m[10], (m[11] << 8) | m[12]
                m[42:44] = be16(min(max((data[0] << 8) | data[1], lo), hi))
                m[40] = 1
            if addr == REG_ID:
                self.mem[data[0]] = self.mem.pop(sid)
        elif inst != INST_PING:
            return
        body = bytes([sid, len(reply) + 2, 0]) + reply
        frame = bytearray(b"\xff\xff" + body + bytes([checksum(body)]))
        if self.garble and self.rng.random() < self.garble:
            frame[-2] ^= 0x10
        self.rx += bytes(frame)


def test_servo_bus_reads_and_pings_over_the_wire():
    port = EmulatedBus([11, 12], pos=300)
    bus = ServoBus("emulated", ser=port)
    assert bus.ping(11) and bus.ping(12) and not bus.ping(13)
    assert bus.position(11) == 300
    assert bus.angle_limits(12) == (20, 1003)
    assert bus.goal(11, 2000)  # clamped to the servo's own limit before it is sent
    assert bytes(port.mem[11][42:44]) == be16(1003)
    assert port.mem[11][40] == 1  # and, as on the real servo, the torque is on


def test_arming_past_the_limit_holds_at_the_limit():
    from ostrbot.servo_setup import arm_in_place

    port = EmulatedBus([11], pos=1022)
    bus = ServoBus("emulated", ser=port)
    assert arm_in_place(bus, 11, 150) == 1022
    assert bytes(port.mem[11][42:44]) == be16(1003) and port.mem[11][40] == 1


def test_set_id_unlocks_writes_relocks_and_checks_by_ping():
    port = EmulatedBus([1])
    bus = ServoBus("emulated", ser=port)
    assert bus.set_id(1, 13)
    assert list(port.mem) == [13]
    assert (1, REG_ID, bytes([13]), 0) in port.eeprom_writes  # written with LOCK = 0
    assert port.mem[13][REG_LOCK] == 1                       # and locked again after


@pytest.mark.parametrize("seed", range(20))
def test_writes_survive_lost_packets(seed):
    # 4% was measured; 30% is well past it
    port = EmulatedBus([1], pos=700, loss=0.3, seed=seed)
    bus = ServoBus("emulated", ser=port)
    assert bus.set_id(1, 13)
    assert list(port.mem) == [13] and port.mem[13][REG_LOCK] == 1
    assert bus.set_angle_limits(13, 300, 700)
    assert bytes(port.mem[13][9:13]) == be16(300) + be16(700) and port.mem[13][REG_LOCK] == 1
    assert bus.torque(13, True) and port.mem[13][40] == 1
    assert bus.goal(13, 512) and bytes(port.mem[13][42:44]) == be16(512)


def test_probe_tells_no_answer_from_a_garbled_one():
    bus = ServoBus("emulated", ser=EmulatedBus([11], pos=300))
    assert bus.probe(11) == ("ok", be16(300))
    assert bus.probe(12) == ("none", None)
    bus = ServoBus("emulated", ser=EmulatedBus([11], garble=1.0))
    assert bus.probe(11) == ("bad", None)


def test_set_id_refuses_an_id_already_on_the_bus():
    bus = ServoBus("emulated", ser=EmulatedBus([1, 13]))
    with pytest.raises(ValueError):
        bus.set_id(1, 13)


def test_set_angle_limits_goes_to_eeprom_unlocked():
    port = EmulatedBus([14])
    bus = ServoBus("emulated", ser=port)
    assert bus.set_angle_limits(14, 300, 700)
    assert bus.angle_limits(14) == (300, 700)
    assert all(lock == 0 for _, a, _, lock in port.eeprom_writes if a in (9, 11))
    assert port.mem[14][REG_LOCK] == 1


def test_gains_stay_locked_in_ram_unless_persisted():
    port = EmulatedBus([14])
    port.mem[14][21], port.mem[14][22] = 15, 15
    bus = ServoBus("emulated", ser=port)
    assert bus.gains(14) == (15, 15)
    assert bus.set_gains(14, 30, None)
    assert bus.gains(14) == (30, 15)
    assert [lock for _, a, _, lock in port.eeprom_writes if a == 21] and \
        all(lock == 1 for _, a, _, lock in port.eeprom_writes if a == 21)   # locked: RAM only
    assert port.mem[14][REG_LOCK] == 1
    assert bus.set_gains(14, None, 10, persist=True)
    assert bus.gains(14) == (30, 10)
    assert all(lock == 0 for _, a, _, lock in port.eeprom_writes if a == 22)
    assert port.mem[14][REG_LOCK] == 1


def test_packets_match_the_feetech_layout():
    # The ID write the bus sends to servo 1: FF FF 01 04 03 05 0D cs
    pkt = build_packet(1, INST_WRITE, bytes([REG_ID, 13]))
    assert pkt[:7] == b"\xff\xff\x01\x04\x03\x05\x0d"


# --------------------------------------------------------------------------- 3D, headless




# --------------------------------------------------------------------------- EM3 (EM-2030)


from ostrbot import em3  # noqa: E402
from ostrbot.servo_setup import EM3, SC0043, Em3Bus, open_bus  # noqa: E402


class Em3Emulated(EmulatedBus):
    """pyserial stand-in for EM-2030s, as the one read on 2026-10-30 and the SDK notes:
    little-endian table, ID writes answered by neither ID, flash-area writes logged with
    the flash switch they saw, a goal write clamped and switching the torque on, the
    control mode refused while the torque is on, and while `alarm` is set every answer
    is only the error byte."""

    def __init__(self, ids, pos=em3.CENTER, mode=em3.MODE_VELOCITY_POSITION, **kw):
        super().__init__([], **kw)
        self.alarm = 0
        for sid in ids:
            m = bytearray(0x50)
            m[em3.REG_MODEL_NUMBER:2] = em3.le16(em3.MODEL_EM2030)
            m[em3.REG_ID] = sid
            m[em3.REG_MIN_ANGLE_LIMIT:em3.REG_MIN_ANGLE_LIMIT + 4] = em3.le16(0) + em3.le16(3000)
            m[em3.REG_MAX_CURRENT:em3.REG_MAX_CURRENT + 2] = em3.le16(400)
            m[em3.REG_P_GAIN:em3.REG_P_GAIN + 2] = em3.le16(6000)
            m[em3.REG_D_GAIN:em3.REG_D_GAIN + 2] = em3.le16(150)
            m[em3.REG_CONTROL_MODE] = mode
            m[em3.REG_TARGET_CURRENT:em3.REG_TARGET_CURRENT + 2] = em3.le16(400)
            m[em3.REG_VEL_TARGET_VELOCITY:em3.REG_VEL_TARGET_VELOCITY + 2] = em3.le16(9000)
            m[em3.REG_PRESENT_POSITION:em3.REG_PRESENT_POSITION + 2] = em3.le16(pos)
            self.mem[sid] = m

    def write(self, pkt):
        if self.rng.random() < self.loss:
            return
        sid, inst, params = pkt[2], pkt[4], pkt[5:-1]
        assert checksum(pkt[2:-1]) == pkt[-1]
        m = self.mem.get(sid)
        if m is None:
            return
        reply = b""
        if inst == INST_READ:
            addr, count = params
            reply = bytes(m[addr:addr + count])
        elif inst == INST_WRITE:
            addr, data = params[0], params[1:]
            if addr < em3.REG_FLASH_SWITCH:
                self.eeprom_writes.append((sid, addr, bytes(data), m[em3.REG_FLASH_SWITCH]))
            if addr == em3.REG_CONTROL_MODE and m[em3.REG_TORQUE_SWITCH]:
                data = bytes([m[addr]])  # not while the torque is on
            m[addr:addr + len(data)] = data
            if addr == em3.REG_VEL_TARGET_POSITION:
                lo = em3.from_le16(m[em3.REG_MIN_ANGLE_LIMIT:])
                hi = em3.from_le16(m[em3.REG_MAX_ANGLE_LIMIT:])
                m[addr:addr + 2] = em3.le16(min(max(em3.from_le16(data), lo), hi))
                m[em3.REG_TORQUE_SWITCH] = 1
            if addr == em3.REG_TORQUE_SWITCH:
                self.alarm = 0  # switching the torque clears the alarm bits
            if addr == em3.REG_ID:
                self.mem[data[0]] = self.mem.pop(sid)
                return  # answered by neither ID
        elif inst != INST_PING:
            return
        else:
            reply = em3.le16(em3.MODEL_EM2030)
        if self.alarm:
            reply = b""
        body = bytes([sid, len(reply) + 2, self.alarm]) + reply
        self.rx += b"\xff\xff" + body + bytes([checksum(body)])


def test_em3_kind_numbers():
    assert EM3.center == 1500 and EM3.count_max == 3000 and EM3.baud == 1000000
    assert abs(EM3.counts_per_rad - 3000 / math.radians(300)) < 1e-9
    assert EM3.u16(1500) == b"\xdc\x05" and SC0043.u16(512) == b"\x02\x00"
    assert EM3.c(15) == 150 and SC0043.c(15) == MAX_STEP
    assert wrap_delta(2900, 100, EM3.counts) == 800  # one turn is 3600 counts
    assert wrap_delta(1400, 1600, EM3.counts) == 200


def test_em3_calibration_round_trip_and_old_files_are_sc0043(tmp_path):
    cal = Calibration.new("models/biped10/scene.xml", JOINTS, servo="em3")
    assert cal.joints["left_knee"].zero == 1500 and cal.baud == 1000000
    cal.joints["left_knee"].sign = -1
    assert cal.count("left_knee", math.radians(-300)) == 3000      # clamped to the EM3's range
    assert abs(cal.q("left_knee", 1400) - math.radians(10)) < 1e-9  # 0.1 deg per count
    back = Calibration.load(cal.save(tmp_path / "em3.yaml"))
    assert back.servo == "em3" and back.kind is EM3
    assert "3000 counts / 300deg" in (tmp_path / "em3.yaml").read_text()
    old = Calibration.load(REPO / "configs" / "biped10_servos.yaml")  # written before `servo:` existed
    assert old.servo == "sc0043" and old.kind is SC0043


def test_biped_io_maps_em3_counts_and_refuses_an_sc0043_calibration():
    from ostrbot.biped_io import CalibrationError, JointMap

    cal = Calibration.new("m.xml", JOINTS, servo="em3")
    for j in cal.joints.values():
        j.sign, j.zero_checked = 1, True
    jm = JointMap.from_calibration(cal, JOINTS)
    assert jm.wrap == EM3.counts and jm.count_max == EM3.count_max
    assert jm.counts_from_q([math.radians(10)] * 10)[0] == EM3.center + 100
    old = Calibration.new("m.xml", JOINTS, servo="sc0043")
    for j in old.joints.values():
        j.sign, j.zero_checked = 1, True
    with pytest.raises(CalibrationError, match="EM-2030s only"):
        JointMap.from_calibration(old, JOINTS)


def test_em3_bus_reads_little_endian_and_goal_arms_it():
    port = Em3Emulated([11], pos=1515)
    bus = open_bus(EM3, "emulated", ser=port)
    assert isinstance(bus, Em3Bus) and bus.baud == 1000000
    assert bus.ping(11) and not bus.ping(12)
    assert bus.position(11) == 1515 and bus.angle_limits(11) == (0, 3000)
    assert bus.model(11) == em3.MODEL_EM2030
    assert bus.goal(11, 3500)  # clamped to the limit before it is sent
    assert em3.from_le16(port.mem[11][em3.REG_VEL_TARGET_POSITION:]) == 3000
    assert port.mem[11][em3.REG_TORQUE_SWITCH] == 1
    assert bus.state(11) == (1, 3000, 1515)
    assert bus.pid(11) == (6000, 150, 0) and bus.gains(11) == (6000, 150)


def test_em3_set_id_and_limits_go_through_the_flash_switch():
    port = Em3Emulated([1])
    bus = Em3Bus("emulated", ser=port)
    assert bus.set_id(1, 13)  # no answer to the ID write itself: judged by ping
    assert list(port.mem) == [13]
    assert (1, em3.REG_ID, bytes([13]), 1) in port.eeprom_writes     # written with the switch on
    assert port.mem[13][em3.REG_FLASH_SWITCH] == 0                   # and off again after
    assert bus.set_angle_limits(13, 1000, 2000)
    assert bus.angle_limits(13) == (1000, 2000)
    assert all(fl == 1 for _, a, _, fl in port.eeprom_writes if a in (em3.REG_MIN_ANGLE_LIMIT, em3.REG_MAX_ANGLE_LIMIT))
    assert port.mem[13][em3.REG_FLASH_SWITCH] == 0
    assert bus.set_gains(13, 5000, None)                            # RAM: switch stays off
    assert [fl for _, a, _, fl in port.eeprom_writes if a == em3.REG_P_GAIN] == [0]
    assert bus.pid(13)[0] == 5000


def test_em3_arming_sets_mode_1_speed_and_the_current_cap():
    port = Em3Emulated([11], pos=1700, mode=em3.MODE_TIME_POSITION)
    bus = Em3Bus("emulated", ser=port)
    g = Guard(bus, {11: "left_knee"}, period=0.02)
    try:
        assert g.max_step == 150 and g.stall_err == 80
        assert g.arm(11, 500, 395) == 1700
        m = port.mem[11]
        assert m[em3.REG_CONTROL_MODE] == em3.MODE_VELOCITY_POSITION
        assert em3.from_le16(m[em3.REG_VEL_TARGET_VELOCITY:]) == 395           # counts/s = 0.1 deg/s
        assert em3.from_le16(m[em3.REG_TARGET_CURRENT:]) == 200                # 500/1000 of 400 mA
        assert m[em3.REG_TORQUE_SWITCH] == 1
        assert bus.set_speed(11, 0) and em3.from_le16(m[em3.REG_VEL_TARGET_VELOCITY:]) == em3.FULL_SPEED
        g.release()
        assert em3.from_le16(m[em3.REG_TARGET_CURRENT:]) == 400 and m[em3.REG_TORQUE_SWITCH] == 0
    finally:
        g.stop()


def test_guard_reports_an_em3_alarm():
    port = Em3Emulated([11])
    bus = Em3Bus("emulated", ser=port)
    g = Guard(bus, {11: "left_knee"}, period=0.02)
    try:
        assert g.arm(11, 500, 395) is not None
        port.alarm = 0x20  # its own stall protection: answers carry only the error byte
        ev = wait_event(g)
        assert ev and "reports: stall" in ev[0]
        assert port.mem[11][em3.REG_TORQUE_SWITCH] == 0 and port.alarm == 0
    finally:
        g.stop()


@pytest.mark.parametrize("seed", range(10))
def test_em3_writes_survive_lost_packets(seed):
    port = Em3Emulated([1], pos=1700, loss=0.3, seed=seed)
    bus = Em3Bus("emulated", ser=port)
    assert bus.set_id(1, 13)
    assert list(port.mem) == [13] and port.mem[13][em3.REG_FLASH_SWITCH] == 0
    assert bus.set_angle_limits(13, 500, 2500)
    assert bytes(port.mem[13][em3.REG_MIN_ANGLE_LIMIT:em3.REG_MIN_ANGLE_LIMIT + 4]) == em3.le16(500) + em3.le16(2500)
    assert bus.goal(13, 1500) and em3.from_le16(port.mem[13][em3.REG_VEL_TARGET_POSITION:]) == 1500


def test_fake_em3_guard_moves_in_em3_counts():
    bus = FakeBus([11], kind=EM3, start=2500)
    assert bus.position(11) == 2500 and bus.angle_limits(11) == (0, 3000)
    g = Guard(bus, period=0.02)
    try:
        g.arm(11, 1000, 395)
        assert g.move_to(11, EM3.center, speed=2000) is None and bus.position(11) == 1500
        assert "over" in g.command(11, 1500 + 151)
        bus.obstacles[11] = (0, 1550)
        assert g.command(11, 1640) is None
        ev = wait_event(g)
        assert ev and "stalled" in ev[0]
    finally:
        g.stop()


def test_move_to_ends_on_the_target_not_just_within_tolerance():
    # The EM3 settles within 40 counts; a step landing that close must not end the move
    # there, or prep centres a horn 3 deg off (it did, in the first --fake rehearsal).
    class Recording(FakeBus):
        def goal(self, sid, count, verify=True):
            self.sent.append(count)
            return super().goal(sid, count, verify)

    bus = Recording([11], kind=EM3, start=2080)
    bus.sent = []
    g = Guard(bus, period=0.02)
    try:
        g.arm(11, 1000, 395)
        assert g.move_to(11, EM3.center, speed=2000) is None
        assert bus.sent[-1] == EM3.center and bus.position(11) == EM3.center
    finally:
        g.stop()


# --------------------------------------------------------------------------- robot v13: 15 servos

V13 = REPO / "models" / "robot_v13" / "scene.xml"
V13_EXPORT = REPO / "MJCF" / "robot-v13" / "robot-v13.xml"


@pytest.mark.skipif(not V13.exists() or not V13_EXPORT.exists(), reason="robot v13 not built here")
def test_setup_model_frees_v13s_welded_head_joints_where_the_cad_has_them():
    import mujoco
    import numpy as np
    import yaml

    from ostrbot.setup_model import setup_model, welded

    path, added = setup_model(V13)
    assert added == ["neck", "neck_up", "head_yaw", "head_roll", "mouth_up"]
    m = mujoco.MjModel.from_xml_path(str(path))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    hinges = [m.joint(j).name for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
    assert hinges == JOINTS + added
    raw = mujoco.MjModel.from_xml_path(str(V13_EXPORT))
    dr = mujoco.MjData(raw)
    mujoco.mj_forward(raw, dr)
    export_of = dict(yaml.safe_load((REPO / "configs" / "robot15.yaml").read_text())["cad"]["joints"])
    export_of.update({body: j for j, body in welded(V13)})
    names = list(export_of)
    A = np.array([d.xanchor[m.joint(n).id] for n in names])
    B = np.array([dr.xanchor[raw.joint(export_of[n]).id] for n in names])
    dist = lambda P: np.linalg.norm(P[:, None] - P[None], axis=2)  # noqa: E731  frame-free
    assert np.abs(dist(A) - dist(B)).max() < 1e-6
    # The legs keep the training model's axes (right_knee is flipped against the export, for
    # q_R = -q_L); a freed joint keeps the export's, sign included: against an unflipped leg axis.
    Xa = {n: d.xaxis[m.joint(n).id] for n in names}
    Xb = {n: dr.xaxis[raw.joint(export_of[n]).id] for n in names}
    for n in added:
        for ref in ("left_hip_yaw", "left_hip_roll", "left_hip_pitch"):
            assert abs(Xa[n] @ Xa[ref] - Xb[n] @ Xb[ref]) < 1e-9
    assert Xa["right_knee"] @ Xa["left_knee"] == pytest.approx(-(Xb["right_knee"] @ Xb["left_knee"]))




def test_the_head_gets_ids_31_to_35():
    head = ["neck", "neck_up", "head_yaw", "head_roll", "mouth_up"]
    ids = plan_ids(JOINTS + head)
    assert [ids[n] for n in head] == [31, 32, 33, 34, 35]
    assert [ids[n] for n in JOINTS] == [11, 12, 13, 14, 15, 21, 22, 23, 24, 25]
