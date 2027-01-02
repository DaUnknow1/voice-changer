// rvc-native: the frames "protect" acts on (IndexMixer in include/rvcn/index.hpp), without a model.
// A synthetic index and a pitch track vowel | consonant | vowel are pushed through the rolling and the full F0 bookkeeping
// block by block; the result must agree with the track, and protect must restore exactly the unvoiced frames.
//   rvcn_voicing <scratch file>      writes a tiny index there; exit code 1 on failure
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <vector>
#include "rvcn/pipeline.hpp"
#include "rvcn/dml/f0_dml.hpp"
#include "rvcn/dml/ref_exec.hpp"

using namespace rvcn;

static void write_index(const char* path) {  // 1 list, 2 vectors of 768 values
  std::FILE* f = std::fopen(path, "wb");
  if (!f) throw std::runtime_error("cannot write the scratch file");
  auto put = [&](const auto& v) { std::fwrite(&v, sizeof v, 1, f); };
  auto header = [&](const char* cc, int64_t n) {
    std::fwrite(cc, 1, 4, f);
    put(int32_t(768)), put(n), put(int64_t(1 << 20)), put(int64_t(1 << 20)), put(uint8_t(1)), put(int32_t(1));
  };
  const std::vector<float> zero(768, 0.f), one(768, 1.f), two(768, 2.f);
  header("IwFl", 2);
  put(uint64_t(1)), put(uint64_t(1));
  header("IxF2", 1);
  put(uint64_t(768));
  std::fwrite(zero.data(), 4, 768, f);
  put(uint8_t(0)), put(uint64_t(0));
  std::fwrite("ilar", 1, 4, f);
  put(uint64_t(1)), put(uint64_t(768 * 4));
  std::fwrite("full", 1, 4, f);
  put(uint64_t(1)), put(uint64_t(2));
  std::fwrite(one.data(), 4, 768, f);
  std::fwrite(two.data(), 4, 768, f);
  put(int64_t(0)), put(int64_t(1));
  std::fclose(f);
}

// The smoothing of the F0 track, on the CPU and as a graph.  Returns the number of failures.
static int check_smoothing() {
  const int n = 200;
  auto cents = [](double a, double b) { return std::fabs(1200.0 * std::log2(a / b)); };
  std::vector<double> f(static_cast<size_t>(n));
  // two notes with a vibrato of 6 Hz (+-50 cents), a trembling estimate and single octave errors
  auto note = [](int i) { return (i < 100 ? 220.0 : 330.0) * std::exp2(50.0 / 1200.0 * std::sin(2 * M_PI * 6.0 * i / 100.0)); };
  for (int i = 0; i < n; ++i) f[size_t(i)] = note(i) * std::exp2((i % 2 ? 15.0 : -15.0) / 1200.0) * (i % 37 == 20 ? 2.0 : 1.0);
  std::vector<double> half = f, full = f, off = f;
  Pipeline::smooth_f0(off.data(), n, 0.0);
  Pipeline::smooth_f0(half.data(), n, 0.5);
  Pipeline::smooth_f0(full.data(), n, 1.0);
  int bad = off != f;
  double worst = 0, worst_before = 0;
  for (int i = 0; i < n; ++i) {
    if (i >= 94 && i < 106) continue;  // the change of the note
    worst = std::max(worst, cents(full[size_t(i)], note(i)));
    worst_before = std::max(worst_before, cents(f[size_t(i)], note(i)));
    bad += std::fabs(half[size_t(i)] - 0.5 * (f[size_t(i)] + full[size_t(i)])) > 1e-6;
  }
  bad += worst > 30.0;
  // gaps stay gaps, and do not leak into the notes next to them
  std::vector<double> gap(30, 0.0);
  std::fill(gap.begin() + 5, gap.begin() + 12, 200.0);
  std::fill(gap.begin() + 14, gap.end(), 400.0);
  std::vector<double> gap_smooth = gap;
  Pipeline::smooth_f0(gap_smooth.data(), 30, 1.0);
  for (size_t i = 0; i < 30; ++i) bad += std::fabs(gap_smooth[i] - gap[i]) > 1e-3;
  // the graph of the GPU backends
  double graph_worst = 0;
  for (const float amount : {0.f, 0.5f, 1.f}) {
    dml::Graph g;
    dml::X row = g.input({1, 1, 1, dml::u32(n)}), a = g.input({1, 1, 1, 1});
    g.output(dml::F0Graph::smooth(g, row, a));
    std::vector<float> in(f.begin(), f.end());
    dml::RefExec ex(g);
    const std::vector<float> out = ex.run({in.data(), &amount});
    const std::vector<double>& want = amount == 0.f ? f : amount == 1.f ? full : half;
    for (size_t i = 0; i < size_t(n); ++i) graph_worst = std::max(graph_worst, cents(out[i], want[i]));
    if (amount == 0.f) bad += out != in;
    const std::vector<float> silent(size_t(n), 0.f);  // no voice at all
    for (float v : ex.run({silent.data(), &amount})) bad += v != 0.f;
  }
  bad += graph_worst > 0.1;
  std::printf("smoothing: off by %.1f cents at most before, %.1f after; graph and CPU differ by %.4f cents; failures: %d\n", worst_before, worst, graph_worst, bad);
  return bad;
}

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  try {
    if (check_smoothing() != 0) return 1;
    write_index(argv[1]);
    auto ix = std::make_shared<FeatureIndex>(argv[1]);
    ThreadPool pool(1, {}, 0);
    // 10 ms frames: voiced except every 20 frames for 7 frames
    auto truth = [](int frame) { return frame >= 0 && frame % 20 < 13; };
    int bad = 0, bad_start = 0, unvoiced_seen = 0, interpolated_unvoiced = 0;
    for (const int block : {4, 8, 16, 25, 30}) {  // frames per chunk (25: the output also uses frames of earlier calls)
      for (const int mode : {0, 1, 2}) {  // rolling with RMVPE, rolling with AstraF0, full
        const bool rolling = mode != 2;
        const int T = 40 + block + 6, Th = T / 2, skip = 40;
        const int n = mode == 0 ? 32 * ((block * 160 + 800 - 1) / 5120 + 1) : mode == 1 ? block + 101 : T + 1;
        const int fresh = mode == 1 ? T - skip : 0;  // frames taken from a new estimate (0: all but the first 3 and the last)
        IndexMixer m;
        m.index = ix;
        m.ratio = 1.f;
        m.protect = 0.f;
        m.prepare(T, Th, skip);
        // silence on a new stream and after a reset: every frame is protected, also those older than the estimate
        for (int pass = 0; pass < 2; ++pass) {
          const std::vector<double> silent(size_t(n), 0.0), tone(size_t(n), 200.0);
          if (pass == 1) {
            for (int i = 0; i < 20; ++i) m.set_voicing(tone.data(), n, rolling ? block : 0, fresh);
            m.reset_voicing();
          }
          m.set_voicing(silent.data(), n, rolling ? block : 0, fresh);
          std::vector<float> phone(size_t(T) * 768, 0.25f);
          m.apply(phone.data(), false, true, pool);
          for (int t = skip; t < T; ++t) bad_start += phone[size_t(t) * 768] != 0.25f;
        }
        m.reset_voicing();
        for (int call = 1; call <= 20; ++call) {
          const int end = 200 + call * block;  // frames of audio so far
          std::vector<double> f0(size_t(n), 0.0);
          for (int i = 0; i < n; ++i) {        // rolling: frame n - 2 is the newest one, n - 1 is not used
            const int frame = rolling ? end - (n - 1) + i : end - T + i;
            f0[size_t(i)] = truth(frame) ? 200.0 : 0.0;
          }
          m.set_voicing(f0.data(), n, rolling ? block : 0, fresh);
          std::vector<float> phone(size_t(T) * 768, 0.25f);
          m.apply(phone.data(), false, true, pool);
          std::vector<int32_t> coarse(f0.size());
          std::vector<float> filled(f0.size());
          Pipeline::post_f0(f0.data(), n, 0.0, coarse.data(), filled.data());
          for (float v : filled) interpolated_unvoiced += v < 1.f;
          if (call * block < T) continue;      // the history is not filled yet
          for (int t = skip; t < T; ++t) {
            const bool voiced = truth(end - T + t);
            const bool restored = phone[size_t(t) * 768] == 0.25f;
            unvoiced_seen += !voiced;
            bad += restored == voiced;
          }
        }
      }
    }
    std::printf("frames protected wrongly: %d | silent frames not protected at the start or after a reset: %d | unvoiced frames checked: %d | unvoiced frames visible in the interpolated F0: %d\n",
                bad, bad_start, unvoiced_seen, interpolated_unvoiced);
    return bad == 0 && bad_start == 0 && unvoiced_seen > 0 ? 0 : 1;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}
