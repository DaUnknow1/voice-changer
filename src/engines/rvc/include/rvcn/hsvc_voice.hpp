// rvc-native: HSVC voice models in a stream of overlapping windows (the controls of hsvc.hpp and its continuity).
// Written from the definitions of IAHispano/HSVC (MIT License, Copyright (c) 2027 AI Hispano): hsvc/audio.py,
// hsvc/vc/pipeline.py, hsvc/vc/streaming.py.
//
//   window (16 kHz) --> level curves (100 Hz), broadband-noise guard ----------------------.
//   F0 and its confidence (raw estimate; rolling caches as in pipeline.hpp) --> cleaning --+--> Hsvc --> samples
//   HuBERT frames (50 Hz) --> 100 Hz, linear -----------------------------------------------'
//
// Differences from the offline pipeline of HSVC, which sees a whole file:
//   - the level curves come from the 16 kHz window (there: the input at the model rate); above 3 kHz they use the
//     normalisation HSVC defines for that rate
//   - the level calibration and the voicing floor use the statistics of the last 20 s instead of those of the file, and
//     the gain moves gradually
//   - a feature frame keeps its place in time from window to window (content_position())
//   - feature index: the ordinary mix of this engine (index.hpp); the index embedded in some checkpoints is not read
// Between windows the phase of the oscillator and the noise continue, so that overlapping parts agree.
#pragma once
#include <memory>
#include "hsvc.hpp"
#include "index.hpp"
#include "rng.hpp"

namespace rvcn {

// Curves of a 16 kHz signal at 100 Hz and the cleaning of the controls (compute_energy_100hz_torch,
// clean_hsvc_controls, compute_broadband_noise_prob).
class HsvcControls {
 public:
  static constexpr int kHop = 160, kFft = 512, kWin = 320, kBins = kFft / 2 + 1;
  std::vector<float> energy, hf;  // [T] dBFS, of the last analyse()

  // Statistics of the level: of a whole recording or of the recent past
  struct Level {
    bool active = false;  // there is a voice in it
    bool noisy = false;   // and an audible background
    float p98 = -120.f, p10 = -120.f, gain = 0.f;  // dBFS, dBFS, dB
  };

  void build(int samples, int frames, int threads) {
    n_ = samples;
    T_ = frames;
    if (samples <= kFft / 2) throw std::runtime_error("hsvc: the window is too short");
    fft_.build(kFft);
    for (int i = 0; i < kWin; ++i) hann_[i] = float(0.5 - 0.5 * std::cos(2.0 * 3.14159265358979323846 * i / kWin));
    for (auto* v : {&energy, &hf, &flat_, &frac_, &harm_}) v->assign(size_t(frames), 0.f);
    for (auto* v : {&keep_, &prev_, &cand_}) v->assign(size_t(frames), 0);
    sort_.reserve(size_t(std::max(frames, kHistory)));
    work_.assign(size_t(threads), std::vector<float>(size_t(kFft) * 2 + size_t(kBins) * 4 + fft_.work_floats()));
  }

  void analyse(ThreadPool& pool, const float* x) {
    pool.parallel((T_ + 1) / 2, [&](int i, int tid) { pair(x, 2 * i, work_[size_t(tid)].data()); });
  }

  // torch.quantile (linear)
  static float quantile(std::vector<float>& tmp, const float* x, int n, double q) {
    tmp.assign(x, x + n);
    const double pos = q * (n - 1);
    const int k = std::min(int(pos), n - 1);
    std::nth_element(tmp.begin(), tmp.begin() + k, tmp.end());
    const float lo = tmp[size_t(k)];
    if (k + 1 >= n) return lo;
    const float hi = *std::min_element(tmp.begin() + k + 1, tmp.end());
    return lo + (hi - lo) * float(pos - k);
  }

  Level level(const float* f0, const float* vuv, const float* e, int n) {
    Level l;
    l.p98 = quantile(sort_, e, n, 0.98);
    l.p10 = quantile(sort_, e, n, 0.10);
    int voiced = 0, count = 0;
    double power = 0;
    for (int t = 0; t < n; ++t) {
      voiced += f0[t] > 1.f && vuv[t] >= 0.3f;
      if (e[t] >= l.p98 - 22.f && e[t] > -68.f) ++count, power += std::pow(10.0, double(e[t]) / 10.0);
    }
    const bool dynamic = l.p98 > -68.f && l.p98 - l.p10 > 12.f, sustained = l.p98 > -58.f && float(voiced) / float(n) > 0.2f;
    l.active = dynamic || sustained;
    l.noisy = dynamic && l.p10 > -70.f;
    const float rms = float(10.0 * std::log10(std::max(power / std::max(count, 1), 1e-12)));
    if (l.active) l.gain = std::min(clip(-17.5f - rms, -10.f, 42.f), clip(-10.5f - l.p98, -10.f, 42.f));
    return l;
  }

  // Cleans the controls in place.  live: statistics to use; null: those of the curves themselves (a whole recording).
  void clean(float* f0, float* vuv, float* e, float* h, int n, const Level* live) {
    for (int t = 0; t < n; ++t) vuv[t] = clip(vuv[t], 0.f, 1.f);
    Level l;
    if (live) l = *live;
    else if (n >= 16) l = level(f0, vuv, e, n);
    // with an audible background the quiet frames are raised less
    const auto lift = [&](float v) { return l.noisy && l.gain > 0.f ? l.gain / (1.f + std::exp(-(v - (l.p10 + 6.f)) / 3.5f)) : l.gain; };
    if (live || n >= 16)
      for (int t = 0; t < n; ++t) {
        const float g = lift(e[t]);
        e[t] = clip(e[t] + g, -100.f, 0.f);
        h[t] = clip(h[t] + g, -100.f, 0.f);
      }
    const float peak = live && live->active ? clip(l.p98 + lift(l.p98), -100.f, 0.f)
                       : n >= 8             ? quantile(sort_, e, n, 0.98)
                                            : *std::max_element(e, e + n);
    const float floor = clip(peak - 34.f, -58.f, -42.f), tail = std::max(floor - 8.f, -58.f);
    // voiced frames in the background noise are estimates of something else; the decay of a voiced sound is kept
    for (int t = 0; t < n; ++t) {
      const bool v = f0[t] > 1.f;
      keep_[size_t(t)] = v && !(e[t] < floor || (e[t] < floor + 8.f && vuv[t] < 0.2f));
      cand_[size_t(t)] = v && e[t] >= tail && vuv[t] >= 0.08f;
    }
    const auto step_ok = [&](int t) {  // between t and t + 1
      return std::fabs(std::log2(std::max(f0[t + 1], 1.f)) - std::log2(std::max(f0[t], 1.f))) <= float(2.5 / 12.0);
    };
    for (int r = 0; r < 4; ++r) {
      std::copy(keep_.begin(), keep_.begin() + n, prev_.begin());
      for (int t = 0; t < n; ++t)
        if (!prev_[size_t(t)] && cand_[size_t(t)])
          keep_[size_t(t)] = (t > 0 && prev_[size_t(t - 1)] && step_ok(t - 1)) || (t + 1 < n && prev_[size_t(t + 1)] && step_ok(t));
    }
    for (int t = 0; t < n; ++t)
      if (!keep_[size_t(t)]) f0[t] = vuv[t] = 0.f;
    // voiced passages shorter than 3 frames are dropped, gaps of 1 or 2 frames within a note are closed
    const auto runs = [&](auto&& f) {
      for (int i = 0; i < n;) {
        const bool v = f0[i] > 1.f;
        int j = i;
        while (j < n && (f0[j] > 1.f) == v) ++j;
        f(i, j, v);
        i = j;
      }
    };
    if (n >= 3)
      runs([&](int a, int b, bool v) {
        if (v && b - a < 3)
          for (int t = a; t < b; ++t) f0[t] = vuv[t] = 0.f;
      });
    if (n >= 4)
      runs([&](int a, int b, bool v) {
        if (v || b - a > 2 || a == 0 || b >= n) return;
        const double fl = f0[a - 1], fr = f0[b], vl = vuv[a - 1], vr = vuv[b];
        const float low = *std::min_element(e + a, e + b);
        if (std::min(vl, vr) < 0.2 || std::fabs(12.0 * std::log2(fr / fl)) > 3.0 || double(std::min(e[a - 1], e[b])) - double(low) > 8.0 || low < tail) return;
        for (int t = a; t < b; ++t) {
          const double w = double(t - a + 1) / double(b - a + 1);
          f0[t] = float(std::exp2(std::log2(fl) * (1.0 - w) + std::log2(fr) * w));
          vuv[t] = float(std::max(double(vuv[t]), 0.65 * (vl * (1.0 - w) + vr * w)));
        }
      });
  }

  // Probability of stationary broadband noise (wind, a fan, hiss), from the cleaned confidence and level.  The result
  // of the last analyse() is used.
  void broadband(const float* vuv, const float* e, float* out) const {
    const auto smooth = [&](const float* x, int t) {  // mean of the last 5 frames
      float s = 0.f;
      for (int i = t - 4; i <= t; ++i) s += x[std::max(i, 0)];
      return s * 0.2f;
    };
    for (int t = 0; t < T_; ++t)
      out[t] = clip((smooth(flat_.data(), t) - 0.42f) / 0.12f, 0.f, 1.f) * clip((0.46f - smooth(harm_.data(), t)) / 0.14f, 0.f, 1.f) *
               clip((smooth(frac_.data(), t) - 0.30f) / 0.15f, 0.f, 1.f) * clip((0.22f - smooth(vuv, t)) / 0.14f, 0.f, 1.f) *
               clip((e[t] + 64.f) / 8.f, 0.f, 1.f);
  }

  static constexpr int kHistory = 2000;  // frames the statistics of a stream go back (20 s)
  static float clip(float x, float a, float b) { return std::min(std::max(x, a), b); }

 private:
  // frames t and t + 1
  void pair(const float* x, int t0, float* w) {
    float *zr = w, *zi = w + kFft, *a = zi + kFft, *b = a + 2 * kBins, *wk = b + 2 * kBins;
    std::memset(w, 0, sizeof(float) * 2 * kFft);
    for (int k = 0; k < 2; ++k) {
      const int t = std::min(t0 + k, T_ - 1);
      // level: RMS of 20 ms around the middle of the frame (zeros outside the signal)
      double p = 0;
      for (int i = std::max(t * kHop - kHop / 2, 0), e = std::min(t * kHop - kHop / 2 + kWin, n_); i < e; ++i) p += double(x[i]) * double(x[i]);
      energy[size_t(t)] = float(20.0 * std::log10(std::max(std::sqrt(p / kWin + 1e-12), 1e-6)));
      float* z = k ? zi : zr;
      for (int j = 0; j < kWin; ++j) {
        int i = t * kHop - kWin / 2 + j;
        if (i < 0) i = -i;
        if (i >= n_) i = 2 * (n_ - 1) - i;
        z[(kFft - kWin) / 2 + j] = x[i] * hann_[j];
      }
    }
    fft_.run(zr, zi, wk);
    fft_.split(zr, zi, a, a + kBins, b, b + kBins);
    for (float* s : {a, b})
      for (int f = 0; f < kBins; ++f) s[f] = s[f] * s[f] + s[kBins + f] * s[kBins + f];
    // autocorrelation: the transform of the power spectrum
    for (int f = 0; f < kBins; ++f) {
      zr[f] = a[f];
      zi[f] = b[f];
      if (f) zr[kFft - f] = a[f], zi[kFft - f] = b[f];
    }
    fft_.run(zr, zi, wk);
    for (int k = 0; k < 2 && t0 + k < T_; ++k) {
      const size_t t = size_t(t0 + k);
      const float *s = k ? b : a, *ac = k ? zi : zr;
      double high = 0, low = 0, all = 0, lg = 0, mean = 0;
      for (int f = 96; f < kBins; ++f) high += double(s[f]);
      // the constants of HSVC for 16 kHz: 449 bins of its 48 kHz analysis, bandwidth and window length relative to it
      const double norm = (2.0 / 3.0) / (256.0 * 256.0 * 449.0 * (4.0 / 9.0));
      hf[t] = float(20.0 * std::log10(std::max(std::sqrt(high * norm + 1e-12), 1e-6)));
      for (int f = 3; f < kBins; ++f) {
        all += double(s[f]);
        if (f <= 80) low += double(s[f]);
        if (f > 128) continue;
        const double v = double(s[f]) * (f * 31.25 / 80.0);  // 80 .. 4000 Hz without the slope of 1 / f
        lg += std::log(std::max(v, 1e-12));
        mean += v;
      }
      flat_[t] = clip(float(std::exp(lg / 126.0) / std::max(mean / 126.0, 1e-12)), 0.f, 1.f);
      frac_[t] = clip(float(low / std::max(all, 1e-12)), 0.f, 1.f);
      const float top = *std::max_element(ac + 32, ac + 213);  // 75 .. 500 Hz
      harm_[t] = clip(float(double(top) / std::max(double(ac[0]), 1e-12 * kFft)), 0.f, 1.f);
    }
  }

  int n_ = 0, T_ = 0;
  Fft fft_;
  float hann_[kWin] = {};
  std::vector<float> flat_, frac_, harm_, sort_;
  std::vector<uint8_t> keep_, prev_, cand_;
  std::vector<std::vector<float>> work_;  // [threads]
};

struct HsvcVoiceOptions {
  int window_samples = 0, block_samples = 0;  // 16 kHz
  int skip_head = 0, skip_tail = 0;           // frames (10 ms)
  bool rolling = true;                        // F0 estimates cover the newest part of the window only
  int speaker = 0;
  double pitch = 0.0;                         // semitones
  uint64_t seed = 0x243F6A8885A308D3ull;
};

class HsvcVoice {
 public:
  static constexpr int kCache = 1024;
  HsvcVoiceOptions opt;
  int T = 0, sr = 0, samples_per_frame = 0, out_samples = 0, n_speakers = 0;

  HsvcVoice(const pth::Checkpoint& ck, const HsvcVoiceOptions& o, ThreadPool& pool) : opt(o), pool_(&pool) {
    T = o.window_samples / 160;
    if (T > kCache) throw std::runtime_error("hsvc: window too long");
    HsvcOptions g;
    g.frames = T;
    g.skip_head = o.skip_head;
    g.skip_tail = o.skip_tail;
    g.speaker = o.speaker;
    gen_ = std::make_unique<Hsvc>(ck, g, pool);
    sr = gen_->sr;
    samples_per_frame = gen_->hop_in;
    out_samples = gen_->out_samples();
    n_speakers = gen_->n_speakers;
    sh_ = o.block_samples / 160;
    ctl_.build(o.window_samples, T, pool.threads());
    content_.resize(size_t(T) * 768);
    for (auto* v : {&f0_, &vuv_, &bb_}) v->assign(size_t(T), 0.f);
    for (auto* v : {&cache_f0_, &cache_vuv_}) v->assign(size_t(kCache), 0.f);
    for (auto* v : {&hist_e_, &hist_f0_, &hist_vuv_}) v->assign(size_t(HsvcControls::kHistory), 0.f);
    noise_.assign(size_t(gen_->samples) + 8, 0.f);
    rng_.seed(o.seed);
    reset();
  }

  Hsvc& generator() { return *gen_; }
  const float* f0() const { return f0_.data(); }  // [T] of the last call: cleaned and shifted
  const float* confidence() const { return vuv_.data(); }
  size_t arena_bytes() const { return gen_->arena_bytes() + (content_.size() + noise_.size()) * sizeof(float); }
  void set_speaker(int sid) {
    gen_->set_speaker(sid);
    opt.speaker = sid;
  }
  void reseed() { rng_.seed(opt.seed); }  // restart the noise sequence (after warm-up calls)
  void reset() {
    resume();
    hist_n_ = hist_at_ = quiet_ = 0;
    level_ = HsvcControls::Level();
  }
  // The audio before this window was not converted: no phase, noise or pitch to continue.  The level stays known.
  void resume() {
    std::fill(cache_f0_.begin(), cache_f0_.end(), 0.f);
    std::fill(cache_vuv_.begin(), cache_vuv_.end(), 0.f);
    started_ = false;
  }

  // The estimate of this window: f0 in Hz (0: unvoiced) and its confidence on RMVPE's scale.  Rolling: the frames
  // [frames - 1 - fresh, frames - 1) replace the newest ones; otherwise frame 0 is the first of the window.
  void set_pitch(const double* f0, const float* conf, int frames, int fresh) {
    float *cf = cache_f0_.data(), *cc = cache_vuv_.data();
    if (!opt.rolling) {
      for (int t = 0; t < T; ++t) {
        const int i = std::min(t, frames - 1);
        cf[kCache - T + t] = float(f0[i]);
        cc[kCache - T + t] = conf[i];
      }
      return;
    }
    std::memmove(cf, cf + sh_, sizeof(float) * size_t(kCache - sh_));
    std::memmove(cc, cc + sh_, sizeof(float) * size_t(kCache - sh_));
    const int from = frames - 1 - fresh;
    for (int i = 0; i < fresh; ++i) {
      cf[kCache - fresh + i] = float(f0[from + i]);
      cc[kCache - fresh + i] = conf[from + i];
    }
  }

  // Highest probability of AstraF0 -> what RMVPE's highest salience is for the same frame.  HSVC was trained with the
  // latter, which is lower for weakly voiced frames.  Medians over 2.7 minutes of read speech (LibriSpeech, 16000 frames).
  static float astra_confidence(float p) {
    static const float x[] = {0.f, 0.06f, 0.10f, 0.23f, 0.30f, 0.40f, 0.50f, 0.60f, 0.70f, 0.80f, 0.85f, 0.90f, 0.95f, 1.f};
    static const float y[] = {0.f, 0.04f, 0.06f, 0.11f, 0.17f, 0.24f, 0.33f, 0.45f, 0.58f, 0.73f, 0.81f, 0.865f, 0.92f, 0.97f};
    for (int i = 1; i < 14; ++i)
      if (p <= x[i]) return y[i - 1] + (y[i] - y[i - 1]) * (std::max(p, 0.f) - x[i - 1]) / (x[i] - x[i - 1]);
    return y[13];
  }

  // Place of the 10 ms frame t among the HuBERT frames.  HSVC stretches the n HuBERT frames of a file over its 2 n + 2
  // frames: t / 2 - 1/4 at the beginning, t / 2 - 5/4 at the end.  The middle of that range is used everywhere here, so
  // that the features of a moment do not move when the window does.
  static float content_position(int t) { return 0.5f * float(t) - 0.75f; }

  // window: 16 kHz.  feats: [n][768] HuBERT frames of the window (50 Hz).
  void infer(const float* window, const float* feats, int n, float* out) {
    ctl_.analyse(*pool_, window);
    std::memcpy(f0_.data(), cache_f0_.data() + (kCache - T), sizeof(float) * size_t(T));
    std::memcpy(vuv_.data(), cache_vuv_.data() + (kCache - T), sizeof(float) * size_t(T));
    follow_level();
    ctl_.clean(f0_.data(), vuv_.data(), ctl_.energy.data(), ctl_.hf.data(), T, &level_);
    ctl_.broadband(vuv_.data(), ctl_.energy.data(), bb_.data());
    const float ratio = float(std::exp2(opt.pitch / 12.0));
    for (float& v : f0_) v *= ratio;
    for (int t = gen_->first_frame(); t < T; ++t) {
      const float p = std::min(std::max(content_position(t), 0.f), float(n - 1));
      const int a = int(p), b = std::min(a + 1, n - 1);
      const __m256 w = _mm256_set1_ps(p - float(a)), w1 = _mm256_set1_ps(1.f - (p - float(a)));
      const float *x = feats + size_t(a) * 768, *y = feats + size_t(b) * 768;
      float* d = content_.data() + size_t(t) * 768;
      for (int c = 0; c < 768; c += 8) _mm256_storeu_ps(d + c, _mm256_fmadd_ps(_mm256_loadu_ps(y + c), w, _mm256_mul_ps(_mm256_loadu_ps(x + c), w1)));
    }
    const int hop = samples_per_frame, anchor = opt.skip_head * hop, step = sh_ * hop, N = gen_->samples;
    Hsvc::Input in;
    in.content = content_.data();
    in.f0 = f0_.data();
    in.vuv = vuv_.data();
    in.energy = ctl_.energy.data();
    in.hf = ctl_.hf.data();
    in.broadband = bb_.data();
    in.noise = noise_.data();
    if (started_) {
      std::memmove(noise_.data(), noise_.data() + step, sizeof(float) * size_t(N - step));
      rng_.fill(noise_.data() + (N - step), size_t(step));
      in.turns = turns_;
      in.anchor = anchor;
    } else {
      rng_.fill(noise_.data(), size_t(N));
    }
    gen_->infer(in, out);
    const double next = gen_->turns_at(std::min(anchor + step, N - 1));  // where the output of the next window starts
    turns_ = next - std::floor(next);
    started_ = true;
  }

  // Feature index (index.hpp).  Searched are the frames of the output and the half second before it: what lies further
  // back reaches the output only through the widest convolutions.
  void prepare_index(IndexMixer& m, int n) {
    m.prepare(T, n, std::max(std::max(gen_->first_frame(), opt.skip_head - 50) - 2, 0));
    phone_.resize(size_t(T) * 768);
  }
  // Mixes the features [n][768] in place.  The mixer works on 10 ms frames (a HuBERT frame twice; with protect the two
  // may differ), so the mean of both is taken afterwards.
  void mix_index(IndexMixer& m, float* feats, int n) {
    for (int t = 0; t < T; ++t) std::memcpy(phone_.data() + size_t(t) * 768, feats + size_t(std::min(t / 2, n - 1)) * 768, sizeof(float) * 768);
    m.apply(phone_.data(), false, true, *pool_);
    for (int k = 0; k < n; ++k) {
      const float *a = phone_.data() + size_t(std::min(2 * k, T - 1)) * 768, *b = phone_.data() + size_t(std::min(2 * k + 1, T - 1)) * 768;
      for (int c = 0; c < 768; ++c) feats[size_t(k) * 768 + size_t(c)] = 0.5f * (a[c] + b[c]);
    }
  }

 private:
  // Statistics of the level over the recent past, from the frames that became complete with this window.
  void follow_level() {
    const float* e = ctl_.energy.data();
    float top = -120.f;
    for (int t = std::max(T - 1 - sh_, 0); t < T - 1; ++t) {
      top = std::max(top, e[t]);
      if (e[t] <= -100.f) continue;  // digital silence says nothing about the recording
      // a pause does not displace the voice from the history
      quiet_ = e[t] <= -68.f || (level_.active && e[t] < level_.p98 - 22.f) ? quiet_ + 1 : 0;
      if (quiet_ > 200) continue;
      hist_e_[size_t(hist_at_)] = e[t];
      hist_f0_[size_t(hist_at_)] = f0_[size_t(t)];
      hist_vuv_[size_t(hist_at_)] = vuv_[size_t(t)];
      hist_at_ = (hist_at_ + 1) % HsvcControls::kHistory;
      hist_n_ = std::min(hist_n_ + 1, HsvcControls::kHistory);
    }
    if (hist_n_ >= 30) {
      const HsvcControls::Level l = ctl_.level(hist_f0_.data(), hist_vuv_.data(), hist_e_.data(), hist_n_);
      if (l.active) {
        const float g = level_.active ? level_.gain : l.gain, sec = float(sh_) * 0.01f;
        level_ = l;
        level_.gain = HsvcControls::clip(l.gain, g - 30.f * sec, g + 12.f * sec);
      }
    }
    // a voice that is suddenly louder is turned down at once
    if (level_.active) level_.gain = std::min(level_.gain, HsvcControls::clip(-7.5f - top, -10.f, 42.f));
  }

  ThreadPool* pool_ = nullptr;
  std::unique_ptr<Hsvc> gen_;
  HsvcControls ctl_;
  HsvcControls::Level level_;
  NormalRng rng_;
  int sh_ = 0, hist_n_ = 0, hist_at_ = 0, quiet_ = 0;
  bool started_ = false;
  double turns_ = 0;
  std::vector<float> content_, phone_, noise_, f0_, vuv_, bb_, cache_f0_, cache_vuv_, hist_e_, hist_f0_, hist_vuv_;
};

}  // namespace rvcn
