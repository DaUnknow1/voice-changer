// rvc-native: checks the HSVC generator and its controls against results of the reference implementation
// (files of tools/make_hsvc_fixture.py; no trained model needed).
//   rvcn_hsvc_check DIR [--threads 4]
//     - FFT: every length the generator uses, against a direct sum
//     - generator: whole windows at 48 / 44.1 / 16 kHz, with and without the broadband-noise guard, same noise and phase
//     - skip_head / skip_tail: the samples of a window computed in part, against the same samples computed in full;
//       the parts of the input that are documented as not read are filled with NaN
//     - controls: level curves, cleaning, broadband-noise probability
//     - stream: consecutive windows of HsvcVoice agree where they overlap
//   rvcn_hsvc_check --time MODEL.pth [--threads 4] [--frames 178 --skip-head 145 --skip-tail 0]    time of one window
// Exit code 1 when a limit is exceeded.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>
#include "rvcn/hsvc_voice.hpp"

using namespace rvcn;

namespace {

int failures = 0;

void check(const char* what, double value, double limit, bool at_least) {
  const bool ok = at_least ? value >= limit : value <= limit;  // NaN fails
  failures += !ok;
  std::printf("  %-44s %12.6g   (%s %g)%s\n", what, value, at_least ? ">=" : "<=", limit, ok ? "" : "   FAILED");
}

// normal numbers (NormalRng writes whole blocks of 8)
void fill_normal(NormalRng& rng, std::vector<float>& v) {
  const size_t n = v.size();
  v.resize((n + 7) / 8 * 8);
  rng.fill(v.data(), v.size());
  v.resize(n);
}

double snr_db(const float* ref, const float* x, size_t n) {
  double s = 0, e = 0;
  for (size_t i = 0; i < n; ++i) {
    const double d = double(x[i]) - double(ref[i]);
    s += double(ref[i]) * double(ref[i]);
    e += d * d;
  }
  return 10.0 * std::log10(s / std::max(e, 1e-30));
}
double worst(const std::vector<float>& a, const std::vector<float>& b) {
  if (a.size() != b.size()) return std::numeric_limits<double>::quiet_NaN();
  double m = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    const double d = std::fabs(double(a[i]) - double(b[i]));
    if (!(d <= m)) m = d;
  }
  return m;
}

void check_fft() {
  std::printf("fft\n");
  NormalRng rng;
  rng.seed(5);
  for (int n : {512, 682, 1024, 1366, 1706, 1882, 2048}) {
    Fft fft;
    fft.build(n);
    const size_t N = size_t(n);
    std::vector<float> x(2 * N), work(fft.work_floats());
    fill_normal(rng, x);
    std::vector<float> re(x.begin(), x.begin() + n), im(x.begin() + n, x.end());
    fft.run(re.data(), im.data(), work.data());
    std::vector<double> c(N), s(N);
    for (size_t k = 0; k < N; ++k) {
      c[k] = std::cos(2.0 * 3.14159265358979323846 * double(k) / n);
      s[k] = -std::sin(2.0 * 3.14159265358979323846 * double(k) / n);
    }
    double sig = 0, err = 0;
    for (size_t k = 0; k < N; ++k) {
      double a = 0, b = 0;
      for (size_t j = 0; j < N; ++j) {
        const size_t i = j * k % N;
        a += double(x[j]) * c[i] - double(x[N + j]) * s[i];
        b += double(x[j]) * s[i] + double(x[N + j]) * c[i];
      }
      sig += a * a + b * b;
      err += (a - re[k]) * (a - re[k]) + (b - im[k]) * (b - im[k]);
    }
    // two real signals to half spectra and back
    std::vector<float> h(4 * (N / 2 + 1)), br(N), bi(N);
    const size_t B = N / 2 + 1;
    fft.split(re.data(), im.data(), h.data(), h.data() + B, h.data() + 2 * B, h.data() + 3 * B);
    fft.join_inverse(h.data(), h.data() + B, h.data() + 2 * B, h.data() + 3 * B, br.data(), bi.data(), work.data());
    br.insert(br.end(), bi.begin(), bi.end());
    const std::string l = std::to_string(n);
    check((l + ": against a direct sum, dB").c_str(), 10 * std::log10(sig / std::max(err, 1e-30)), 110, true);
    check((l + ": there and back, dB").c_str(), snr_db(x.data(), br.data(), 2 * N), 110, true);
  }
}

struct Case {
  const pth::Checkpoint* ck;
  int dict;
  bool has(const char* k) const { return ck->get(dict, k) >= 0; }
  std::vector<float> get(const char* k) const { return Weights{ck, dict}.get(k); }
};

Case find_case(const pth::Checkpoint& ck, const std::string& name) {
  const int h = ck.get(ck.root, name.c_str());
  if (h < 0) throw std::runtime_error("missing case " + name);
  return {&ck, h};
}

void check_generator(const std::string& dir, const pth::Checkpoint& cases, const std::string& rate, ThreadPool& pool) {
  pth::Checkpoint model(dir + "/model_" + rate + ".pth");
  for (const char* suffix : {"", "_bb"}) {
    const std::string name = rate + suffix;
    std::printf("generator %s\n", name.c_str());
    const Case c = find_case(cases, name);
    std::vector<float> content = c.get("content"), noise = c.get("noise");
    const std::vector<float> f0 = c.get("f0"), vuv = c.get("vuv"), e = c.get("energy"), hf = c.get("hf"), ref = c.get("out");
    const std::vector<float> bb = c.has("broadband") ? c.get("broadband") : std::vector<float>();
    HsvcOptions o;
    o.frames = int(f0.size());
    o.speaker = 1;
    Hsvc full(model, o, pool);
    full.set_speaker(3);
    Hsvc::Input in;
    in.content = content.data();
    in.f0 = f0.data();
    in.vuv = vuv.data();
    in.energy = e.data();
    in.hf = hf.data();
    in.noise = noise.data();
    in.broadband = bb.empty() ? nullptr : bb.data();
    in.turns = 0.3;
    std::vector<float> out(size_t(full.out_samples())), again(out.size());
    if (out.size() != ref.size()) throw std::runtime_error("unexpected length of the reference");
    full.infer(in, out.data());
    // the reference itself moves by 49 .. 78 dB when its inputs change by a rounding error (3e-7): the second synthesis
    // interpolates phases over the shorter arc, and a phase difference near 180 degrees can go either way
    check("whole window against the reference, dB", snr_db(ref.data(), out.data(), ref.size()), 50, true);
    check("largest difference", worst(ref, out), 5e-3, false);
    full.infer(in, again.data());
    check("same call twice: largest difference", worst(out, again), 0, false);

    // the same inputs four times in a row: long enough for the first frames not to be read
    const auto four = [](std::vector<float> v) {
      const size_t n = v.size();
      v.resize(4 * n);
      for (size_t i = n; i < v.size(); ++i) v[i] = v[i - n];
      return v;
    };
    content = four(content);
    noise = four(noise);
    const std::vector<float> f4 = four(f0), v4 = four(vuv), e4 = four(e), h4 = four(hf), b4 = four(bb);
    o.frames *= 4;
    o.speaker = 3;
    Hsvc wide(model, o, pool);
    in.content = content.data();
    in.noise = noise.data();
    in.f0 = f4.data();
    in.vuv = v4.data();
    in.energy = e4.data();
    in.hf = h4.data();
    in.broadband = bb.empty() ? nullptr : b4.data();
    out.assign(size_t(wide.out_samples()), 0.f);
    wide.infer(in, out.data());
    const int cuts[][2] = {{1, 0}, {17, 3}, {140, 0}, {210, 6}, {233, 0}, {245, 9}};
    for (const auto& k : cuts) {
      o.skip_head = k[0];
      o.skip_tail = k[1];
      Hsvc part(model, o, pool);
      std::vector<float> ct = content, nz = noise, y(size_t(part.out_samples()));
      std::fill(ct.begin(), ct.begin() + part.first_frame() * 768, std::numeric_limits<float>::quiet_NaN());
      std::fill(nz.begin(), nz.begin() + part.first_sample(), std::numeric_limits<float>::quiet_NaN());
      Hsvc::Input p = in;
      p.content = ct.data();
      p.noise = nz.data();
      p.anchor = k[0] * part.hop_in;
      p.turns = wide.turns_at(p.anchor);
      part.infer(p, y.data());
      char label[96];
      std::snprintf(label, sizeof label, "frames %d .. %d (reads from %d), dB", k[0], o.frames - k[1], part.first_frame());
      check(label, snr_db(out.data() + p.anchor, y.data(), y.size()), 90, true);
    }
  }
}

void check_controls(const pth::Checkpoint& cases, ThreadPool& pool) {
  double level = 0, high = 0, f0_err = 0, vuv_err = 0, e_err = 0, h_err = 0, bb_err = 0;
  int n_cases = 0;
  const auto up = [](double& m, double v) {
    if (!(v <= m)) m = v;
  };
  for (;; ++n_cases) {
    const std::string name = "controls_" + std::to_string(n_cases);
    if (cases.get(cases.root, name.c_str()) < 0) break;
    const Case c = find_case(cases, name);
    const std::vector<float> x = c.get("audio");
    const int n = int(x.size()) / 160;
    HsvcControls k;
    k.build(int(x.size()), n, pool.threads());
    k.analyse(pool, x.data());
    up(level, worst(k.energy, c.get("energy")));
    up(high, worst(k.hf, c.get("hf")));
    std::vector<float> f0 = c.get("f0"), vuv = c.get("vuv"), e = c.get("in_energy"), h = c.get("in_hf");
    std::vector<float> half = vuv, bb(size_t(n), 0.f);
    for (float& v : half) v *= 0.5f;
    k.broadband(half.data(), k.energy.data(), bb.data());
    up(bb_err, worst(bb, c.get("broadband")));
    k.clean(f0.data(), vuv.data(), e.data(), h.data(), n, nullptr);
    up(f0_err, worst(f0, c.get("out_f0")));
    up(vuv_err, worst(vuv, c.get("out_vuv")));
    up(e_err, worst(e, c.get("out_energy")));
    up(h_err, worst(h, c.get("out_hf")));
  }
  std::printf("controls (%d cases, largest difference)\n", n_cases);
  if (!n_cases) throw std::runtime_error("no control cases in the file");
  check("level, dB", level, 0.01, false);
  check("level above 3 kHz, dB", high, 0.02, false);
  check("cleaned F0, Hz", f0_err, 0.01, false);
  check("cleaned confidence", vuv_err, 1e-4, false);
  check("calibrated level, dB", e_err, 0.01, false);
  check("calibrated level above 3 kHz, dB", h_err, 0.01, false);
  check("broadband noise", bb_err, 0.005, false);
}

// A steady synthetic voice through overlapping windows.  The output of a window goes 60 ms beyond the start of the next
// one; both are made from the same sound there.  The first 20 ms of it do not depend on the end of the window and must
// agree closely, the rest less so (the earlier window lacks the future).
void check_stream(const std::string& dir, const std::string& rate, ThreadPool& pool) {
  pth::Checkpoint model(dir + "/model_" + rate + ".pth");
  const int block = 8, over = 6, T = 80;
  HsvcVoiceOptions o;
  o.window_samples = T * 160;
  o.block_samples = block * 160;
  o.skip_head = T - block - over;
  HsvcVoice v(model, o, pool);
  const int hop = v.samples_per_frame, O = over * hop;
  std::vector<float> win(size_t(T) * 160), feats(size_t(T / 2) * 768), out(size_t(v.out_samples)), before, conf(size_t(T + 1), 0.9f);
  std::vector<double> f0(size_t(T + 1));
  double num[2] = {}, aa[2] = {}, bb[2] = {};
  for (int w = 0; w < 40; ++w) {
    const int start = w * block;  // frames
    const auto hz = [](double t) { return 150.0 + 20.0 * std::sin(t * 0.05); };
    for (size_t i = 0; i < win.size(); ++i) win[i] = float(0.1 * std::sin(0.06 * double(start * 160 + int(i))));
    for (int t = 0; t <= T; ++t) f0[size_t(t)] = hz(start + t);
    for (int k = 0; k < T / 2; ++k)
      for (int c = 0; c < 768; ++c) feats[size_t(k * 768 + c)] = float(0.3 * std::sin(0.02 * (start / 2 + k) * (1 + c % 7) + c));
    v.set_pitch(f0.data(), conf.data(), T + 1, T);
    v.infer(win.data(), feats.data(), T / 2, out.data());
    if (w > 20)
      for (int i = 0; i < O - hop; ++i) {  // the last 10 ms of a window are left out
        const double a = before[size_t(block * hop + i)], b = out[size_t(i)];
        const int k = i >= 2 * hop;
        num[k] += a * b;
        aa[k] += a * a;
        bb[k] += b * b;
      }
    before = out;
  }
  std::printf("stream %s\n", rate.c_str());
  check("correlation of overlapping windows, 20 ms", num[0] / std::sqrt(aa[0] * bb[0] + 1e-30), 0.999, true);
  check("correlation of the 30 ms after that", num[1] / std::sqrt(aa[1] * bb[1] + 1e-30), 0.9, true);
}

int time_model(const std::string& path, int threads, int frames, int head, int tail) {
  ThreadPool pool(threads);
  pth::Checkpoint ck(path);
  HsvcOptions o;
  o.frames = frames;
  o.skip_head = head;
  o.skip_tail = tail;
  Hsvc g(ck, o, pool);
  NormalRng rng;
  rng.seed(1);
  std::vector<float> content(size_t(frames) * 768), noise(size_t(g.samples)), f0(size_t(frames), 150.f), vuv(size_t(frames), 0.9f), e(size_t(frames), -20.f),
      h(size_t(frames), -40.f), out(size_t(g.out_samples()));
  fill_normal(rng, content);
  fill_normal(rng, noise);
  Hsvc::Input in;
  in.content = content.data();
  in.f0 = f0.data();
  in.vuv = vuv.data();
  in.energy = e.data();
  in.hf = h.data();
  in.noise = noise.data();
  std::vector<double> ms;
  double part[6] = {};
  for (int i = 0; i < 40; ++i) {
    const double t = now_ms();
    g.infer(in, out.data());
    ms.push_back(now_ms() - t);
    for (int k = 0; k < 6; ++k) part[k] += g.prof[k] / 40;
  }
  std::sort(ms.begin(), ms.end());
  std::printf("%d Hz, %d frames, output %d ms, %d threads: median %.2f ms (front %.2f, 1-D %.2f, source %.2f, 2-D %.2f, filters %.2f, synthesis %.2f), %.0f MB\n", g.sr,
              frames, (frames - head - tail) * 10, threads, ms[ms.size() / 2], part[0], part[1], part[2], part[3], part[4], part[5], double(g.arena_bytes()) / 1e6);
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  std::string dir, timed;
  int threads = 4, frames = 178, head = 145, tail = 0;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    const auto next = [&] { return i + 1 < argc ? argv[++i] : "0"; };
    if (a == "--threads") threads = std::atoi(next());
    else if (a == "--time") timed = next();
    else if (a == "--frames") frames = std::atoi(next());
    else if (a == "--skip-head") head = std::atoi(next());
    else if (a == "--skip-tail") tail = std::atoi(next());
    else dir = a;
  }
  if (dir.empty() && timed.empty()) {
    std::fprintf(stderr, "usage: see the head of tools/rvcn_hsvc_check.cpp\n");
    return 2;
  }
  try {
    if (!timed.empty()) return time_model(timed, threads, frames, head, tail);
    ThreadPool pool(threads);
    check_fft();
    pth::Checkpoint cases(dir + "/cases.pt");
    check_controls(cases, pool);
    for (const char* r : {"48000", "44100", "16000"}) {
      check_generator(dir, cases, r, pool);
      check_stream(dir, r, pool);
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
  if (failures) std::printf("%d checks FAILED\n", failures);
  else std::printf("all checks passed\n");
  return failures ? 1 : 0;
}
