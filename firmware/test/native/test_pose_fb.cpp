// Native test of POSE's standing feedback (firmware/src/pose_fb.h): its limits, the reference pitch, the output
// clamp, the pulse train, and, given scripts/pose_fb_vectors.py's file, cycle-by-cycle agreement with the Python
// law the simulation uses (ostrbot/pose_fb.py). Run with scripts/test_pose_fb_native.sh.

#include <math.h>
#include <stdio.h>

#include "pose_fb.h"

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

constexpr float kDeg = 0.01745329252f;
bool Near(float a, float b, float tol = 1e-6f) { return fabsf(a - b) <= tol; }

void Limits() {
  PoseFbParams p;
  CHECK(!p.any() && PoseFb::Valid(p));
  p.kp = PoseFb::kKpMax;
  p.kd = -PoseFb::kKdMax;
  CHECK(p.any() && PoseFb::Valid(p));
  p.kp = PoseFb::kKpMax + 0.01f;
  CHECK(!PoseFb::Valid(p));
  p.kp = -PoseFb::kKpMax;
  CHECK(PoseFb::Valid(p));
  p.kd = PoseFb::kKdMax + 0.001f;
  CHECK(!PoseFb::Valid(p));
  p.kd = NAN;
  CHECK(!PoseFb::Valid(p));
  p = PoseFbParams();
  p.pair = PoseFb::kHip;
  CHECK(p.any() && PoseFb::Valid(p));
  p.pair = 2;
  CHECK(!PoseFb::Valid(p));
  p = PoseFbParams();
  p.hp_ms = 300;  // a high-pass without a proportional term does nothing
  CHECK(!PoseFb::Valid(p));
  p.kp = -0.6f;
  CHECK(PoseFb::Valid(p));
  p.hp_ms = PoseFb::kHpMinMs - 1;
  CHECK(!PoseFb::Valid(p));
  p.hp_ms = PoseFb::kHpMaxMs + 1;
  CHECK(!PoseFb::Valid(p));
  p = PoseFbParams();
  p.pulse_deg = 4.0f;  // a size without a length
  CHECK(!PoseFb::Valid(p));
  p.pulse_ms = 100;
  CHECK(PoseFb::Valid(p));
  p.pulse_deg = 0.0f;  // a length without a size
  CHECK(!PoseFb::Valid(p));
  p.pulse_deg = -PoseFb::kPulseMaxDeg;
  CHECK(PoseFb::Valid(p));
  p.pulse_deg = PoseFb::kPulseMaxDeg + 0.1f;
  CHECK(!PoseFb::Valid(p));
  p.pulse_deg = 4.0f;
  p.pulse_ms = PoseFb::kPulseMaxMs + 1;
  CHECK(!PoseFb::Valid(p));
  p.pulse_ms = 100;
  p.pulse_every_ms = PoseFb::kPulseEveryMinMs - 1;
  CHECK(!PoseFb::Valid(p));
  p.pulse_every_ms = PoseFb::kPulseEveryMinMs;
  CHECK(PoseFb::Valid(p));
  p = PoseFbParams();
  p.pulse_every_ms = 4000;  // a period without a pulse
  CHECK(!PoseFb::Valid(p));
}

void Law() {
  PoseFbParams p;
  p.kp = 0.5f;
  p.kd = 0.02f;
  PoseFb fb;
  fb.Reset(p);
  // Nothing before kOnMs, whatever the trunk does; the reference is the mean pitch over the last second before it.
  for (uint32_t t = 0; t < PoseFb::kOnMs; t += 20) {
    const float pitch = t < PoseFb::kRefFromMs ? 0.2f : (t / 20) % 2 == 0 ? 0.04f : 0.06f;
    CHECK(fb.Step(t, pitch, 1.0f, 0.02f) == 0.0f && !fb.just_on());
  }
  float u = fb.Step(PoseFb::kOnMs, 0.05f, 0.0f, 0.02f);
  CHECK(fb.just_on() && Near(fb.pitch0(), 0.05f) && Near(u, 0.0f));
  u = fb.Step(PoseFb::kOnMs + 20, 0.07f, 0.0f, 0.02f);   // leaning 0.02 rad further forward: the pair moves back
  CHECK(!fb.just_on() && Near(u, -0.5f * 0.02f));
  u = fb.Step(PoseFb::kOnMs + 40, 0.05f, -0.5f, 0.02f);  // pitching back at 0.5 rad/s: the pair moves forward
  CHECK(Near(u, 0.02f * 0.5f));
  u = fb.Step(PoseFb::kOnMs + 60, 0.5f, 0.0f, 0.02f);    // far forward: clamped
  CHECK(Near(u, -PoseFb::kOutMaxRad) && Near(PoseFb::kOutMaxRad, 3.0f * kDeg, 1e-6f));
  u = fb.Step(PoseFb::kOnMs + 80, -0.5f, 0.0f, 0.02f);
  CHECK(Near(u, PoseFb::kOutMaxRad));

  // No feedback set: zero for good, and never "on".
  PoseFb none;
  none.Reset(PoseFbParams());
  for (uint32_t t = 0; t < 8000; t += 20) CHECK(none.Step(t, 0.3f, 2.0f, 0.02f) == 0.0f && !none.just_on());

  // The high-pass: a steady lean gives nothing, a change gives the proportional term, which then fades.
  PoseFbParams h;
  h.kp = -0.6f;
  h.hp_ms = 300;
  fb.Reset(h);
  for (uint32_t t = 0; t <= PoseFb::kOnMs + 2000; t += 20) u = fb.Step(t, 0.1f, 0.0f, 0.02f);
  CHECK(Near(u, 0.0f));
  u = fb.Step(PoseFb::kOnMs + 2020, 0.12f, 0.0f, 0.02f);   // low-pass moved 0.02 * 20/300 toward it first
  CHECK(Near(u, 0.6f * 0.02f * (1.0f - 20.0f / 300.0f), 2e-6f));
  for (uint32_t t = PoseFb::kOnMs + 2040; t <= PoseFb::kOnMs + 6000; t += 20) u = fb.Step(t, 0.12f, 0.0f, 0.02f);
  CHECK(fabsf(u) < 1e-5f);
}

void Pulses() {
  PoseFbParams p;
  p.pulse_deg = 4.0f;
  p.pulse_ms = 100;
  p.pulse_every_ms = 4000;
  PoseFb fb;
  fb.Reset(p);
  int cycles[3] = {0, 0, 0};
  for (uint32_t t = 0; t < 14000; t += 20) {
    const float u = fb.Step(t, 0.0f, 0.0f, 0.02f);
    const uint32_t at = PoseFb::kPulseAtMs;
    const bool first = t >= at && t < at + 100, second = t >= at + 4000 && t < at + 4100;
    const bool third = t >= at + 8000 && t < at + 8100;
    if (first || third) {
      CHECK(Near(u, 4.0f * kDeg));
      ++cycles[first ? 0 : 2];
    } else if (second) {
      CHECK(Near(u, -4.0f * kDeg));  // alternating
      ++cycles[1];
    } else {
      CHECK(u == 0.0f);
    }
  }
  CHECK(cycles[0] == 5 && cycles[1] == 5 && cycles[2] == 5);

  p.pulse_every_ms = 0;  // one pulse only
  p.pulse_deg = -3.0f;
  fb.Reset(p);
  int n = 0;
  for (uint32_t t = 0; t < 14000; t += 20) {
    const float u = fb.Step(t, 0.0f, 0.0f, 0.02f);
    if (u != 0.0f) {
      CHECK(Near(u, -3.0f * kDeg) && t >= PoseFb::kPulseAtMs && t < PoseFb::kPulseAtMs + 100);
      ++n;
    }
  }
  CHECK(n == 5);

  // The pulse rides on the clamped feedback: together they may exceed the feedback's own limit.
  p.kp = 1.5f;
  fb.Reset(p);
  float u = 0.0f;
  for (uint32_t t = 0; t <= PoseFb::kPulseAtMs; t += 20) u = fb.Step(t, t < PoseFb::kOnMs ? 0.0f : 0.5f, 0.0f, 0.02f);
  CHECK(Near(u, -PoseFb::kOutMaxRad - 3.0f * kDeg) && Near(fb.fb(), -PoseFb::kOutMaxRad) && Near(fb.pulse(), -3.0f * kDeg));
}

void Joints() {
  int l, r;
  float sl, sr;
  PoseFb::Joints(PoseFb::kAnkle, &l, &r, &sl, &sr);
  CHECK(l == 4 && r == 9 && sl == 1.0f && sr == -1.0f);
  PoseFb::Joints(PoseFb::kHip, &l, &r, &sl, &sr);
  CHECK(l == 2 && r == 7 && sl == -1.0f && sr == 1.0f);
}

// scripts/pose_fb_vectors.py's file: the Python law's output per cycle.
void Vectors(const char* path) {
  FILE* f = fopen(path, "r");
  CHECK(f != nullptr);
  if (f == nullptr) return;
  int cases = 0;
  CHECK(fscanf(f, "%d", &cases) == 1 && cases > 0);
  long cycles = 0;
  float worst = 0.0f;
  for (int c = 0; c < cases; ++c) {
    PoseFbParams p;
    unsigned pair = 0, hp = 0, pms = 0, every = 0;
    int n = 0;
    CHECK(fscanf(f, "%f %f %u %u %f %u %u %d", &p.kp, &p.kd, &pair, &hp, &p.pulse_deg, &pms, &every, &n) == 8);
    p.pair = static_cast<uint8_t>(pair);
    p.hp_ms = static_cast<uint16_t>(hp);
    p.pulse_ms = static_cast<uint16_t>(pms);
    p.pulse_every_ms = static_cast<uint16_t>(every);
    CHECK(PoseFb::Valid(p));
    PoseFb fb;
    fb.Reset(p);
    for (int k = 0; k < n; ++k) {
      unsigned t = 0;
      float pitch = 0, rate = 0, dt = 0, u = 0, ufb = 0, upulse = 0;
      if (fscanf(f, "%u %f %f %f %f %f %f", &t, &pitch, &rate, &dt, &u, &ufb, &upulse) != 7) {
        CHECK(false);
        fclose(f);
        return;
      }
      const float got = fb.Step(t, pitch, rate, dt);
      const float err = fmaxf(fabsf(got - u), fmaxf(fabsf(fb.fb() - ufb), fabsf(fb.pulse() - upulse)));
      if (err > worst) worst = err;
      ++cycles;
    }
  }
  fclose(f);
  CHECK(worst < 5e-6f);  // rad: float32 here against Python's doubles
  printf("pose_fb vectors: %d cases, %ld cycles, worst difference %.2e rad\n", cases, cycles, worst);
}

}  // namespace

int main(int argc, char** argv) {
  Limits();
  Law();
  Pulses();
  Joints();
  if (argc > 1) Vectors(argv[1]);
  printf("pose_fb: %d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
