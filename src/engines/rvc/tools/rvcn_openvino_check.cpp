// rvc-native: HuBERT through OpenVINO (include/rvcn/ov) against the CPU engine (Windows only).
//   rvcn_openvino_check --hubert hubert_base.pt
//     [--openvino DIR]      folder of openvino_c.dll (default: "openvino" next to this program)
//     [--samples 8640]      window length at 16 kHz
//     [--cache DIR]         where OpenVINO keeps the compiled model
//     [--wav in.wav]        also compare on the windows of a recording
//     [--runs 200]          timed runs
//     [--set KEY=VALUE,..]  more compile properties, e.g. INFERENCE_PRECISION_HINT=f16
//     [--compile-only]      stop after compiling; for an NPU this PC does not have:
//                           --set NPU_PLATFORM=3720,NPU_COMPILER_TYPE=PLUGIN,NPU_CREATE_EXECUTOR=0
//   rvcn_openvino_check --status [--openvino DIR]      only what rvcn_npu_status() says
// The device is the NPU unless the environment variable RVCN_OV_DEVICE names another one (CPU: needs the CPU plugin in
// the folder).  Prints the agreement with rvcn::Hubert on synthetic signals, then the time per inference.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <vector>
#include "audio_in.hpp"
#include "rvcn/hubert.hpp"
#include "rvcn/ov/hubert_ov.hpp"
#include <shellapi.h>

using namespace rvcn;

// Speech-like test signals: harmonics with a moving pitch under a syllable envelope, plus noise.
static std::vector<float> speech(int n, float level, float noise, uint32_t seed) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> nd;
  std::vector<float> x(static_cast<size_t>(n));
  double ph = 0;
  for (int i = 0; i < n; ++i) {
    const double t = i / 16000.0, f0 = 150 + 40 * std::sin(2 * M_PI * 2.1 * t) + 3 * std::sin(2 * M_PI * 5.5 * t);
    ph += 2 * M_PI * f0 / 16000.0;
    double v = 0;
    for (int h = 1; h * f0 < 7000; ++h) {
      const double f = h * f0;
      v += std::sin(h * ph) * (std::exp(-std::pow((f - 600) / 300, 2)) + 0.5 * std::exp(-std::pow((f - 1500) / 400, 2)) + 0.03);
    }
    const double env = 0.55 - 0.45 * std::cos(2 * M_PI * 4 * t);
    x[size_t(i)] = float(level * env * v * 0.3) + noise * nd(rng);
  }
  return x;
}

int main() {
  std::map<std::string, std::string> a;
  int argc = 0;
  wchar_t** argw = CommandLineToArgvW(GetCommandLineW(), &argc);  // paths with any characters
  for (int i = 1; argw && i < argc; ++i) {
    std::string k = ov::narrow(argw[i]);
    if (k.rfind("--", 0) != 0) return 2;
    k = k.substr(2);
    if (i + 1 < argc && std::wcsncmp(argw[i + 1], L"--", 2) != 0) a[k] = ov::narrow(argw[++i]);
    else a[k] = "1";
  }
  LocalFree(argw);
  auto geti = [&](const char* k, int d) { return a.count(k) ? std::atoi(a[k].c_str()) : d; };
  if (!a.count("hubert") && !a.count("status")) {
    std::fprintf(stderr, "usage: see the head of tools/rvcn_openvino_check.cpp\n");
    return 2;
  }
  try {
    const double t0 = now_ms();
    const ov::NpuStatus st = ov::npu_status(a["openvino"]);
    std::printf("status: packaged %d available %d name \"%s\" reason \"%s\" (%.0f ms)\n", st.packaged, st.available, st.name.c_str(), st.reason.c_str(),
                now_ms() - t0);
    if (a.count("status")) return st.available ? 0 : 1;
    const auto rt = ov::Runtime::load(a["openvino"]);
    std::printf("OpenVINO %s, devices:", rt->version().c_str());
    for (const std::string& d : rt->devices()) std::printf(" %s", d.c_str());
    std::printf("\n");
    ov::Runtime::Properties extra;
    for (std::string s = a["set"]; !s.empty();) {
      const std::string one = s.substr(0, s.find(','));
      s = one.size() == s.size() ? "" : s.substr(one.size() + 1);
      const size_t eq = one.find('=');
      if (eq == std::string::npos) throw std::runtime_error("--set: KEY=VALUE expected");
      extra.emplace_back(one.substr(0, eq), one.substr(eq + 1));
    }
    const int n = geti("samples", 8640);
    pth::Limits opaque;
    opaque.allow_opaque = true;
    const pth::Checkpoint ck(a["hubert"], opaque);
    const std::string dev = ov::feature_device();
    if (a.count("compile-only")) {
      int T = 0;
      const double t = now_ms();
      const auto model = ov::HubertOv::read_model(*rt, ck, n, &T);
      std::printf("network read in %.0f ms (%d samples -> %d frames)\n", now_ms() - t, n, T);
      const double t1 = now_ms();
      const auto compiled = rt->compile(model.get(), dev, extra);
      std::printf("compiled for %s in %.0f ms\n", dev.c_str(), now_ms() - t1);
      return 0;
    }
    const double t1 = now_ms();
    ov::HubertOv h(rt, ck, n, a["cache"], extra);
    std::printf("%s: ready in %.0f ms, %d samples -> %d frames\n", h.device().c_str(), now_ms() - t1, n, h.frames());
    ThreadPool pool(4);
    HubertOptions o;
    o.samples = n;
    Hubert cpu(ck, o, pool);
    if (cpu.T != h.frames()) throw std::runtime_error("unexpected number of frames");
    const size_t T = size_t(cpu.T), D = size_t(Hubert::kD);
    std::vector<float> y(T * D);
    double worst_cos = 1;
    auto compare = [&](const char* name, const std::vector<float>& x) {
      h.begin(x.data());
      h.end(y.data());
      cpu.infer(x.data());
      const float* r = cpu.output();
      double dot = 0, rr = 0, yy = 0, ee = 0, mx = 0, peak = 0, low = 1;
      for (size_t t = 0; t < T; ++t) {
        double d = 0, p = 0, q = 0;
        for (size_t c = 0; c < D; ++c) {
          const double u = r[t * D + c], v = y[c * T + t];
          d += u * v; p += u * u; q += v * v; ee += (u - v) * (u - v);
          mx = std::max(mx, std::fabs(u - v));
          peak = std::max(peak, std::fabs(u));
        }
        dot += d; rr += p; yy += q;
        low = std::min(low, d / std::sqrt(p * q + 1e-30));
      }
      std::printf("%-26s cosine %.9f (worst frame %.9f)  relative rms error %.3e  max |diff| %.3e (largest value %.2f)\n", name, dot / std::sqrt(rr * yy + 1e-30), low,
                  std::sqrt(ee / (rr + 1e-30)), mx, peak);
      if (!(low >= worst_cos)) worst_cos = low;
    };
    compare("speech-like, -12 dB", speech(n, 0.25f, 1e-3f, 1));
    compare("speech-like, full scale", [&] {
      auto x = speech(n, 4.f, 1e-2f, 2);
      for (float& v : x) v = std::max(-1.f, std::min(1.f, v));
      return x;
    }());
    compare("quiet speech, -60 dB", speech(n, 1e-3f, 1e-5f, 3));
    compare("noise, -40 dB", speech(n, 0.f, 1e-2f, 4));
    compare("near silence, -90 dB", speech(n, 0.f, 3e-5f, 5));
    compare("silence then speech", [&] {
      auto x = speech(n, 0.5f, 1e-4f, 6);
      std::fill(x.begin(), x.begin() + n / 2, 0.f);
      return x;
    }());
    compare("digital silence", std::vector<float>(size_t(n), 0.f));
    if (a.count("wav")) {
      const std::vector<float> w = rvcn_tools::read_audio(a["wav"]);
      for (size_t p = 0, k = 0; p + size_t(n) <= w.size() && k < 8; p += size_t(n), ++k)
        compare(("wav, window " + std::to_string(k)).c_str(), std::vector<float>(w.begin() + ptrdiff_t(p), w.begin() + ptrdiff_t(p) + n));
    }
    const std::vector<float> x = speech(n, 0.25f, 1e-3f, 1);
    std::vector<double> ms(size_t(std::max(1, geti("runs", 200))));
    std::vector<float> first;
    bool same = true;
    for (double& m : ms) {
      const double t = now_ms();
      h.begin(x.data());
      h.end(y.data());
      m = now_ms() - t;
      if (first.empty()) first = y;
      same &= first == y;
    }
    std::sort(ms.begin(), ms.end());
    std::printf("%zu runs: median %.2f ms, 95%% %.2f ms, max %.2f ms; results %s\n", ms.size(), ms[ms.size() / 2], ms[ms.size() * 95 / 100], ms.back(),
                same ? "identical" : "NOT identical");
    const bool ok = worst_cos > 0.99;
    std::printf(ok ? "OK\n" : "MISMATCH\n");
    return ok ? 0 : 1;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}
