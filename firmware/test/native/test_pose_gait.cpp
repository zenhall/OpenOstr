// Native test of POSE's stepping rhythm with foot placement (firmware/src/pose_gait.h): its limits, the rhythm's
// timing and symmetry, the leg table, the placement law, and, given scripts/pose_gait_vectors.py's file,
// cycle-by-cycle agreement with the Python law the simulation uses (ostrbot/pose_gait.py).
// Run with scripts/test_pose_gait_native.sh.

#include <math.h>
#include <stdio.h>

#include "pose_gait.h"

using namespace ostr;

namespace {

int g_checks = 0, g_failures = 0;
#define CHECK(cond)                                                    \
  do {                                                                 \
    ++g_checks;                                                        \
    if (!(cond)) {                                                     \
      ++g_failures;                                                    \
      printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond);           \
    }                                                                  \
  } while (0)

constexpr int kJ = PoseGait::kJoints;
bool Near(float a, float b, float tol = 1e-6f) { return fabsf(a - b) <= tol; }

PoseGaitParams Base() {
  PoseGaitParams p;
  p.f_mhz = 3000;
  p.push_mm = 2.0f;
  p.lift_mm = 4.0f;
  return p;
}

void Limits() {
  PoseGaitParams p;
  CHECK(!p.any());
  CHECK(!PoseGait::Valid(p));   // nothing to run: MdModes asks any() first
  p = Base();
  CHECK(p.any() && PoseGait::Valid(p));
  p.f_mhz = PoseGait::kFMinMhz - 1;
  CHECK(!PoseGait::Valid(p));
  p.f_mhz = PoseGait::kFMaxMhz + 1;
  CHECK(!PoseGait::Valid(p));
  p = Base();
  p.f_mhz = 0;                  // amplitudes without the rhythm itself
  CHECK(p.any() && !PoseGait::Valid(p));
  p = Base();
  p.push_mm = PoseGait::kPushMaxMm + 0.1f;
  CHECK(!PoseGait::Valid(p));
  p.push_mm = -0.1f;
  CHECK(!PoseGait::Valid(p));
  p = Base();
  p.lift_mm = PoseGait::kLiftMaxMm + 0.1f;
  CHECK(!PoseGait::Valid(p));
  p.lift_mm = NAN;
  CHECK(!PoseGait::Valid(p));
  p = Base();
  p.push_w = PoseGait::kWidthMin - 1;
  CHECK(!PoseGait::Valid(p));
  p.push_w = 200;
  p.lift_w = PoseGait::kWidthMax + 1;
  CHECK(!PoseGait::Valid(p));
  p.lift_w = 300;
  p.lift_d = PoseGait::kLiftDelayMax + 1;
  CHECK(!PoseGait::Valid(p));
  p = Base();
  p.roll_deg = -PoseGait::kRollMaxDeg;
  p.roll_ph_deg = 359;
  CHECK(PoseGait::Valid(p));
  p.roll_ph_deg = 360;
  CHECK(!PoseGait::Valid(p));
  p.roll_ph_deg = 0;
  p.roll_deg = PoseGait::kRollMaxDeg + 0.1f;
  CHECK(!PoseGait::Valid(p));
  p = Base();
  p.ramp_ms = PoseGait::kRampMinMs - 1;
  CHECK(!PoseGait::Valid(p));
  p.ramp_ms = PoseGait::kRampMaxMs + 1;
  CHECK(!PoseGait::Valid(p));
  p = Base();
  p.kp = 0.3f;                  // gains without a range
  CHECK(!PoseGait::Valid(p));
  p.x_max_mm = 12.0f;
  CHECK(PoseGait::Valid(p));
  p.kp = 0.0f;                  // a range without gains
  CHECK(!PoseGait::Valid(p));
  p.kd = -PoseGait::kKMax;
  p.ki = PoseGait::kKiMax;
  p.x_max_mm = PoseGait::kXMaxMm;
  CHECK(PoseGait::Valid(p));
  p.kd = PoseGait::kKMax + 0.01f;
  CHECK(!PoseGait::Valid(p));
  p.kd = 1.0f;
  p.ki = PoseGait::kKiMax + 0.01f;
  CHECK(!PoseGait::Valid(p));
  p.ki = 0.0f;
  p.x_max_mm = PoseGait::kXMaxMm + 0.1f;
  CHECK(!PoseGait::Valid(p));
  // The largest heights a valid request can ask for are inside the table.
  using namespace pose_gait_table;
  CHECK(-PoseGait::kPushMaxMm >= kDzMin && PoseGait::kLiftMaxMm <= kDzMin + kDzStep * static_cast<float>(kN - 1));
}

void Table() {
  using namespace pose_gait_table;
  float out[kJ] = {};
  PoseGait::Leg(0.0f, 0.0f, 0, out);
  PoseGait::Leg(0.0f, 0.0f, 1, out);
  for (int j = 0; j < kJ; ++j) CHECK(Near(out[j], 0.0f, 1e-6f));   // no height, no offset
  // A shorter leg: the hip pitch and the knee fold further (the pose's own directions), the ankle follows.
  PoseGait::Leg(8.0f, 0.0f, 0, out);
  PoseGait::Leg(8.0f, 0.0f, 1, out);
  CHECK(out[2] * kPose[0] > 0.0f && out[3] * kPose[1] > 0.0f && out[4] * kPose[2] > 0.0f);
  CHECK(fabsf(out[3]) > 0.25f && fabsf(out[3]) < 0.45f);            // 8 mm is about 19 deg of knee
  for (int k = 0; k < 3; ++k) CHECK(Near(out[7 + k], -out[2 + k]));  // the right leg mirrored
  CHECK(out[0] == 0.0f && out[1] == 0.0f && out[5] == 0.0f && out[6] == 0.0f && out[10] == 0.0f);
  // Between two rows: linear.
  float a[kJ] = {}, b[kJ] = {}, m[kJ] = {};
  PoseGait::Leg(3.0f, 0.0f, 0, a);
  PoseGait::Leg(4.0f, 0.0f, 0, b);
  PoseGait::Leg(3.25f, 0.0f, 0, m);
  for (int k = 2; k < 5; ++k) CHECK(Near(m[k], a[k] + 0.25f * (b[k] - a[k]), 1e-6f));
  // Outside the table: held at its ends.
  PoseGait::Leg(99.0f, 0.0f, 0, a);
  PoseGait::Leg(kDzMin + kDzStep * static_cast<float>(kN - 1), 0.0f, 0, b);
  for (int k = 2; k < 5; ++k) CHECK(Near(a[k], b[k]));
  PoseGait::Leg(-99.0f, 0.0f, 0, a);
  PoseGait::Leg(kDzMin, 0.0f, 0, b);
  for (int k = 2; k < 5; ++k) CHECK(Near(a[k], b[k]));
  // The foot forward: linear in x, and a real change.
  PoseGait::Leg(2.0f, 0.0f, 0, a);
  PoseGait::Leg(2.0f, 5.0f, 0, b);
  PoseGait::Leg(2.0f, 10.0f, 0, m);
  for (int k = 2; k < 5; ++k) CHECK(Near(m[k] - a[k], 2.0f * (b[k] - a[k]), 1e-5f));
  CHECK(fabsf(b[2] - a[2]) > 0.02f);
  // The pose check.
  float pose[kJ] = {0, 0, kPose[0], kPose[1], kPose[2], 0, 0, -kPose[0], -kPose[1], -kPose[2], 0};
  CHECK(PoseGait::PoseMatches(pose));
  pose[3] += 0.01f;
  CHECK(!PoseGait::PoseMatches(pose));
  pose[3] -= 0.01f;
  pose[9] = kPose[2];   // the right ankle with the left one's sign
  CHECK(!PoseGait::PoseMatches(pose));
}

void Bumps() {
  const uint32_t C = PoseGait::kCycle;
  CHECK(Near(PoseGait::Bump(250000, 250000, 200000), 1.0f));
  CHECK(Near(PoseGait::Bump(200000, 250000, 200000), 0.5f, 1e-5f) && Near(PoseGait::Bump(300000, 250000, 200000), 0.5f, 1e-5f));
  CHECK(PoseGait::Bump(150000, 250000, 200000) == 0.0f && PoseGait::Bump(350000, 250000, 200000) == 0.0f);
  CHECK(PoseGait::Bump(149999, 250000, 200000) == 0.0f && PoseGait::Bump(700000, 250000, 200000) == 0.0f);
  // Across the wrap: a bump centred at 0.95 of width 0.3 reaches into the next period's start.
  CHECK(PoseGait::Bump(50000, 950000, 300000) > 0.0f && Near(PoseGait::Bump(50000, 950000, 300000), PoseGait::Bump(850000, 950000, 300000), 1e-5f));
  CHECK(PoseGait::Bump(C - 1, 950000, 300000) > 0.5f && PoseGait::Bump(150000, 950000, 300000) == 0.0f);
}

void Rhythm() {
  PoseGaitParams p = Base();   // 3 Hz: a period is 333.3 ms; push centred at phase 0.25, lift at 0.45, width 0.3
  PoseGait g;
  g.Reset(p);
  float out[kJ];
  for (uint32_t t = 0; t < PoseGait::kOnMs; t += 20) {
    g.Step(t, 0.03f, 0.5f, 0.02f, out);
    for (int j = 0; j < kJ; ++j) CHECK(out[j] == 0.0f);   // nothing before the rhythm comes on
    CHECK(!g.just_on());
  }
  g.Step(PoseGait::kOnMs, 0.05f, 0.0f, 0.02f, out);
  CHECK(g.just_on() && Near(g.pitch0(), 0.03f, 1e-6f));    // the mean of 2..3 s, not the pitch at the start
  for (int j = 0; j < kJ; ++j) CHECK(out[j] == 0.0f);      // the ramp starts from zero
  g.Step(PoseGait::kOnMs + 20, 0.05f, 0.0f, 0.02f, out);
  CHECK(!g.just_on());
  // Half way up the ramp: half the height of the full rhythm at the same phase one period-multiple later.
  PoseGait h;
  h.Reset(p);
  float half[kJ], full[kJ];
  h.Step(PoseGait::kOnMs + 500, 0.0f, 0.0f, 0.02f, half);   // phase 1.5 periods -> 0.5: the left leg in its lift
  CHECK(Near(h.dz(0), 0.5f * 4.0f * PoseGait::Bump(500000, 450000, 300000), 1e-5f) && h.dz(0) > 1.0f);
  h.Step(PoseGait::kOnMs + 1500, 0.0f, 0.0f, 0.02f, full);  // 4.5 periods -> the same phase, full size
  CHECK(Near(h.dz(0), 2.0f * 0.5f * 4.0f * PoseGait::Bump(500000, 450000, 300000), 1e-5f));
  // The right leg is the left one half a period later: sample both over one period after the ramp.
  PoseGait a, b;
  a.Reset(p);
  b.Reset(p);
  float oa[kJ], ob[kJ];
  float push_seen = 0.0f, lift_seen = 0.0f;
  uint32_t push_at = 0, lift_at = 0;
  for (uint32_t k = 0; k < 1000; ++k) {       // 1 ms steps over three periods
    const uint32_t t = PoseGait::kOnMs + 3000 + k;
    a.Step(t, 0.0f, 0.0f, 0.001f, oa);
    b.Step(t + 500, 0.0f, 0.0f, 0.001f, ob);  // 1.5 periods later
    for (int j = 0; j < 3; ++j) CHECK(Near(oa[2 + j], -ob[7 + j], 1e-6f) && Near(oa[7 + j], -ob[2 + j], 1e-6f));
    if (-a.dz(0) > push_seen) push_seen = -a.dz(0), push_at = k;
    if (a.dz(0) > lift_seen) lift_seen = a.dz(0), lift_at = k;
    CHECK(oa[0] == 0.0f && oa[5] == 0.0f && oa[10] == 0.0f && oa[1] == 0.0f && oa[6] == 0.0f);   // no yaw, no neck, no roll asked
  }
  CHECK(Near(lift_seen, 4.0f, 0.01f));                         // the lift reaches its size
  CHECK(Near(push_seen, 2.0f, 0.01f));                         // and the push (its peak, 0.25, is before the lift's 0.30)
  // Push first, then lift, about 0.2 of a period (67 ms) apart (the overlap moves both peaks a little).
  const int gap = (static_cast<int>(lift_at) - static_cast<int>(push_at) + 3000) % 333;
  CHECK(gap > 50 && gap < 110);
  // The hip rolls: both the same, the size asked for, a sine at the rhythm's frequency.
  p.roll_deg = 4.0f;
  p.roll_ph_deg = 90;
  PoseGait r;
  r.Reset(p);
  float seen_max = 0.0f;
  for (uint32_t k = 0; k < 400; ++k) {
    r.Step(PoseGait::kOnMs + 2000 + k, 0.0f, 0.0f, 0.001f, out);
    CHECK(out[1] == out[6]);
    if (fabsf(out[1]) > seen_max) seen_max = fabsf(out[1]);
  }
  CHECK(Near(seen_max, 4.0f * 0.01745329252f, 2e-4f));
  r.Step(PoseGait::kOnMs + 3000, 0.0f, 0.0f, 0.001f, out);    // 9 periods: phase 0 -> sin(-90 deg)
  CHECK(Near(out[1], -4.0f * 0.01745329252f, 1e-4f));
}

void Placement() {
  PoseGaitParams p = Base();
  p.kp = 1.0f;
  p.x_max_mm = 12.0f;
  PoseGait g;
  g.Reset(p);
  float out[kJ];
  for (uint32_t t = 0; t < PoseGait::kOnMs; t += 20) g.Step(t, 0.0f, 0.0f, 0.02f, out);
  // Leaning forward by 0.05 rad: both feet end up 107 mm/rad * 0.05 = 5.35 mm forward, each moved only while it is
  // asked at least half its lift (2 mm) up, and not at all during the ramp (1 s): the right leg is in its lift
  // window the moment the rhythm comes on, with its foot still on the floor.
  float prev[2] = {0.0f, 0.0f};
  bool moved_low = false, moved_in_ramp = false, moved_up = false;
  for (uint32_t t = PoseGait::kOnMs; t < PoseGait::kOnMs + 3000; t += 20) {
    g.Step(t, 0.05f, 0.0f, 0.02f, out);
    for (int s = 0; s < 2; ++s) {
      if (g.x(s) != prev[s] && g.dz(s) <= 2.0f) moved_low = true;
      if (g.x(s) != prev[s] && t < PoseGait::kOnMs + p.ramp_ms) moved_in_ramp = true;
      if (g.x(s) != prev[s]) moved_up = true;
      CHECK(fabsf(g.x(s) - prev[s]) <= PoseGait::kSlewMmS * 0.02f + 1e-4f);   // the slew
      prev[s] = g.x(s);
    }
  }
  CHECK(!moved_low && !moved_in_ramp && moved_up);
  CHECK(Near(g.x(0), 5.35f, 0.01f) && Near(g.x(1), 5.35f, 0.01f));
  // The rhythm coming on in the right leg's lift window: its first lift (0..33 ms) does not count, so no trim step
  // with the lean already there, even with the shortest ramp.
  {
    PoseGaitParams q = Base();
    q.ki = 1.0f;
    q.x_max_mm = 12.0f;
    q.ramp_ms = PoseGait::kRampMinMs;
    PoseGait k;
    k.Reset(q);
    for (uint32_t t = 0; t < PoseGait::kOnMs; t += 20) k.Step(t, 0.0f, 0.0f, 0.02f, out);
    k.Step(PoseGait::kOnMs, 0.05f, 0.0f, 0.02f, out);
    CHECK(k.just_on() && k.bias() == 0.0f && k.x(0) == 0.0f && k.x(1) == 0.0f);
  }
  // The foot forward shows in the joints: not the plain rhythm's offsets any more.
  PoseGait plain;
  PoseGaitParams q = Base();
  plain.Reset(q);
  float po[kJ];
  for (uint32_t t = 0; t < PoseGait::kOnMs + 3000; t += 20) plain.Step(t, 0.05f, 0.0f, 0.02f, po);
  g.Step(PoseGait::kOnMs + 2980, 0.05f, 0.0f, 0.02f, out);
  // Both hips move the opposite ways (the right leg's joints are mirrored), not by exactly the same amount: the two
  // feet are at different heights at this moment (left down, right up), and a foot's x moves the joints by its
  // height's row of the table.
  CHECK(fabsf(g.dz(0) - g.dz(1)) > 1.0f);
  CHECK(fabsf(out[2] - po[2]) > 0.02f && fabsf(out[7] - po[7]) > 0.02f && (out[2] - po[2]) * (out[7] - po[7]) < 0.0f);
  // The rate term: 1 rad/s is 107 / 9.57 = 11.18 mm; and the clamp.
  p.kp = 0.0f;
  p.kd = 1.0f;
  g.Reset(p);
  for (uint32_t t = 0; t < PoseGait::kOnMs + 3000; t += 20) g.Step(t, 0.0f, 0.5f, 0.02f, out);
  CHECK(Near(g.x(0), 0.5f * 107.0f / 9.57f, 0.01f) && Near(g.x(1), g.x(0)));
  for (uint32_t t = PoseGait::kOnMs + 3000; t < PoseGait::kOnMs + 6000; t += 20) g.Step(t, 0.0f, -5.0f, 0.02f, out);
  CHECK(Near(g.x(0), -12.0f) && Near(g.x(1), -12.0f));
  // The trim: one step of ki * 107 mm/rad * e at every lift of either foot (six lifts a second at 3 Hz), clamped;
  // none during the ramp (1 s).
  p.kd = 0.0f;
  p.ki = 0.1f;
  g.Reset(p);
  for (uint32_t t = 0; t < PoseGait::kOnMs; t += 20) g.Step(t, 0.0f, 0.0f, 0.02f, out);
  int lifts = 0;
  float last = 0.0f;
  for (uint32_t t = PoseGait::kOnMs; t < PoseGait::kOnMs + p.ramp_ms; t += 20) g.Step(t, -0.02f, 0.0f, 0.02f, out);
  CHECK(g.bias() == 0.0f);
  for (uint32_t t = PoseGait::kOnMs + p.ramp_ms; t < PoseGait::kOnMs + p.ramp_ms + 1000; t += 20) {
    g.Step(t, -0.02f, 0.0f, 0.02f, out);
    if (g.bias() != last) ++lifts, last = g.bias();
  }
  CHECK(lifts == 6 && Near(g.bias(), 6.0f * 0.1f * 107.0f * -0.02f, 1e-4f));
  for (uint32_t t = PoseGait::kOnMs + 1000; t < PoseGait::kOnMs + 30000; t += 20) g.Step(t, -0.02f, 0.0f, 0.02f, out);
  CHECK(Near(g.bias(), -12.0f) && Near(g.x(0), -12.0f));
  // Without gains nothing moves, whatever the pitch does.
  PoseGait off;
  off.Reset(Base());
  for (uint32_t t = 0; t < PoseGait::kOnMs + 3000; t += 20) off.Step(t, 0.3f, 3.0f, 0.02f, out);
  CHECK(off.x(0) == 0.0f && off.x(1) == 0.0f && off.bias() == 0.0f);
}

// scripts/pose_gait_vectors.py's file: the Python law's output per cycle.
void Vectors(const char* path) {
  FILE* f = fopen(path, "r");
  CHECK(f != nullptr);
  if (f == nullptr) return;
  int cases = 0;
  CHECK(fscanf(f, "%d", &cases) == 1 && cases > 0);
  long cycles = 0;
  float worst = 0.0f, worst_x = 0.0f;
  for (int c = 0; c < cases; ++c) {
    PoseGaitParams p;
    unsigned fm = 0, pw = 0, ld = 0, lw = 0, rph = 0, ramp = 0;
    int n = 0;
    CHECK(fscanf(f, "%u %f %u %f %u %u %f %u %u %f %f %f %f %d", &fm, &p.push_mm, &pw, &p.lift_mm, &ld, &lw, &p.roll_deg,
                 &rph, &ramp, &p.kp, &p.kd, &p.ki, &p.x_max_mm, &n) == 14);
    p.f_mhz = static_cast<uint16_t>(fm);
    p.push_w = static_cast<uint16_t>(pw);
    p.lift_d = static_cast<uint16_t>(ld);
    p.lift_w = static_cast<uint16_t>(lw);
    p.roll_ph_deg = static_cast<uint16_t>(rph);
    p.ramp_ms = static_cast<uint16_t>(ramp);
    CHECK(PoseGait::Valid(p));
    PoseGait g;
    g.Reset(p);
    for (int k = 0; k < n; ++k) {
      unsigned t = 0;
      float pitch = 0, rate = 0, dt = 0, want[kJ], x0 = 0, x1 = 0, bias = 0, got[kJ];
      bool ok = fscanf(f, "%u %f %f %f", &t, &pitch, &rate, &dt) == 4;
      for (int j = 0; ok && j < kJ; ++j) ok = fscanf(f, "%f", &want[j]) == 1;
      ok = ok && fscanf(f, "%f %f %f", &x0, &x1, &bias) == 3;
      if (!ok) {
        CHECK(false);
        fclose(f);
        return;
      }
      g.Step(t, pitch, rate, dt, got);
      for (int j = 0; j < kJ; ++j) worst = fmaxf(worst, fabsf(got[j] - want[j]));
      worst_x = fmaxf(worst_x, fmaxf(fabsf(g.x(0) - x0), fmaxf(fabsf(g.x(1) - x1), fabsf(g.bias() - bias))));
      ++cycles;
    }
  }
  fclose(f);
  CHECK(worst < 2e-5f);    // rad: float32 here against Python's doubles
  CHECK(worst_x < 1e-3f);  // mm
  printf("pose_gait vectors: %d cases, %ld cycles, worst difference %.2e rad, %.2e mm\n", cases, cycles, worst, worst_x);
}

}  // namespace

int main(int argc, char** argv) {
  Limits();
  Table();
  Bumps();
  Rhythm();
  Placement();
  if (argc > 1) Vectors(argv[1]);
  printf("pose_gait: %d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
