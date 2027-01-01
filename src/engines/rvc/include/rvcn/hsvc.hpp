// rvc-native: generator of HSVC V5 voice models (IAHispano/HSVC, MIT License, Copyright (c) 2027
// AI Hispano: hsvc/vc/model.py, hsvc/vocoder/), on the CPU.
// Written from that definition; it follows HSVCGenerator in eval mode with the artifact controls on.
//
//   content [T][768] + F0, voicing confidence, level curves (100 Hz)
//     -> bottleneck, prosody features, timbre bank -> 8 ConvNeXt blocks (100 Hz) -> x2 -> 4 blocks (200 Hz)
//   F0 -> band-limited pulse trains (2) and noise (3) -> STFT ----.
//     -> 4 time-frequency blocks on the source spectra -> filters for the 5 source spectra (256 bands)
//     -> filtered sum -> inverse STFT, averaged with a second synthesis on a grid moved by half a hop -> limiter
//
// Checkpoints: "architecture" "hsvc" (or "harmonix", its earlier name) with spec_2d_causal_norm (V5); 16 .. 48 kHz.
// The embedded feature index ("feature_index") is not used.
//
// Only what the output depends on is computed: every layer starts at the first frame that reaches the output frames
// [skip_head, T - skip_tail), so the samples are those of a full-length computation.  Frames of the input are 10 ms.
// Shapes are fixed at construction; infer() allocates nothing.
#pragma once
#include <algorithm>
#include <cmath>
#include "fft.hpp"
#include "nn.hpp"

namespace rvcn {

struct HsvcOptions {
  int frames = 54;     // T
  int skip_head = 0;   // first frame of the output
  int skip_tail = 0;   // frames at the end that are right context only
  int speaker = 0;
};

class Hsvc {
 public:
  // ---- configuration read from the checkpoint ----
  int sr = 0, hop_in = 0, hop_dec = 0, win = 0, n_fft = 0, bins = 0, n_speakers = 0;
  std::string embedder;
  int T = 0, T2 = 0, samples = 0;  // input frames, synthesis frames (5 ms), samples of the whole window
  HsvcOptions opt;

  struct Input {
    const float* content = nullptr;  // [T][768]; rows before first_frame() are not read
    const float *f0 = nullptr, *vuv = nullptr, *energy = nullptr, *hf = nullptr;  // [T]: Hz (0: unvoiced), 0..1, dBFS, dBFS
    const float* broadband = nullptr;  // [T] 0..1: stationary noise (null: none)
    const float* noise = nullptr;      // [samples] standard normal; values before first_sample() are not read
    // phase of the oscillator in turns: at the start of the window, or (anchor >= 0) at that sample of it
    double turns = 0;
    int anchor = -1;
  };

  // true: the file is an HSVC checkpoint of any version
  static bool matches(const pth::Checkpoint& ck) {
    if (ck.at(ck.root).kind != pth::Kind::Dict) return false;
    const std::string a = str(ck, ck.root, "architecture");
    return a == "hsvc" || a == "harmonix";
  }

  struct ProbeOnly {};
  Hsvc(const pth::Checkpoint& ck, ProbeOnly) { read_config(ck); }

  Hsvc(const pth::Checkpoint& ck, const HsvcOptions& o, ThreadPool& pool) : opt(o) {
    ex_.pool = &pool;
    read_config(ck);
    T = o.frames;
    samples = T * hop_in;
    T2 = samples / hop_dec + 1;
    if (T < 4 || o.skip_head < 0 || o.skip_tail < 0 || o.skip_head + o.skip_tail >= T) throw std::runtime_error("hsvc: invalid frames / skip_head / skip_tail");
    if (samples <= n_fft / 2) throw std::runtime_error("hsvc: the window is too short");
    scratch_.resize(size_t(pool.threads()));
    for (auto& s : scratch_) s = ar_.floats(kScratchFloats);
    ex_.scratch = scratch_.data();
    plan();
    build(ck);
    build_dsp();
    allocate();
    set_speaker(o.speaker);
    ar_.prefault();
  }

  int out_samples() const { return (T - opt.skip_head - opt.skip_tail) * hop_in; }
  int first_frame() const { return enc_[0].in; }    // first row of the content that is read
  int first_sample() const { return n0_; }          // first sample of the noise that is read
  double turns_at(int sample) const { return turns_[size_t(sample)]; }  // phase of the last call
  size_t arena_bytes() const { return ar_.bytes() + turns_.size() * sizeof(double); }
  double prof[6] = {};  // ms of the last call: front end, 100 / 200 Hz blocks, source + STFT, 2-D blocks, filters, synthesis

  void set_speaker(int sid) {
    if (sid < 0 || sid >= n_speakers) throw std::runtime_error("speaker id out of range");
    opt.speaker = sid;
    const float* g = emb_ + size_t(sid) * size_t(S_);
    for (auto* v : {&enc_, &dec_})
      for (Block1& b : *v) film(b.film_w, b.film_b, g, H_, b.norm_g0, b.norm_s0, b.norm_g, b.norm_s);
    for (Block2& b : spec_) film(b.film_w, b.film_b, g, C2_, b.norm_g0, b.norm_s0, b.norm_g, b.norm_s);
    protos_ = proto_values_ + size_t(sid) * size_t(P_ * S_);
  }

  void infer(const Input& in, float* out) {
    ScopedDenormalsOff dz;
    double t0 = now_ms();
    auto lap = [&](int i) {
      const double t = now_ms();
      prof[i] = t - t0;
      t0 = t;
    };
    curves(in);
    front(in);
    lap(0);
    for (Block1& b : enc_) block1(b, X_, T);
    resize_rows();
    for (Block1& b : dec_) block1(b, Y_, T2);
    lap(1);
    source(in);
    analyse();
    lap(2);
    spec2d();
    heads();
    lap(3);
    stabilise();
    filters(in.broadband != nullptr);
    lap(4);
    synthesis(out);
    lap(5);
  }

  // ---- shared with the controls (hsvc_voice.hpp) ----
  static double mel_to_hz(double m) { return m < 15.0 ? m * 200.0 / 3.0 : 1000.0 * std::exp((m - 15.0) * std::log(6.4) / 27.0); }
  static double hz_to_mel(double f) { return f < 1000.0 ? f * 3.0 / 200.0 : 15.0 + std::log(f / 1000.0) * 27.0 / std::log(6.4); }

  // torch.nn.functional.interpolate(mode="linear" / "bilinear", align_corners=False) along one axis
  struct Resize {
    std::vector<int> a, b;
    std::vector<float> w;  // out = in[a] * (1 - w) + in[b] * w
    void build(int in, int out) {
      a.resize(size_t(out));
      b.resize(size_t(out));
      w.resize(size_t(out));
      const float scale = float(in) / float(out);
      for (int i = 0; i < out; ++i) {
        const float p = std::max((float(i) + 0.5f) * scale - 0.5f, 0.f);
        const int k = std::min(int(p), in - 1);
        a[size_t(i)] = k;
        b[size_t(i)] = std::min(k + 1, in - 1);
        w[size_t(i)] = p - float(k);
      }
    }
    float at(const float* x, int i) const { return x[a[size_t(i)]] * (1.f - w[size_t(i)]) + x[b[size_t(i)]] * w[size_t(i)]; }
  };

 private:
  static constexpr double kPi = 3.14159265358979323846;
  static constexpr int kGroups = 8, kHeads = 4, kProsody = 19, kOut = 15, kClasses = 7;
  static constexpr int kMargin = 10;  // frames before the first filter that is used: stabilise() looks 9 back, the taper 1

  struct Block1 {
    int left = 0, right = 0, dil = 1, K = 0;
    int in = 0, out = 0;  // first input row read, first output row computed
    float *dw = nullptr, *db = nullptr;  // [K][H]
    float *norm_g0 = nullptr, *norm_s0 = nullptr, *norm_g = nullptr, *norm_s = nullptr;
    std::vector<float> film_w, film_b;
    PackedConv pw1, pw2;
  };
  struct Block2 {
    int left = 0, right = 0;
    int in = 0, out = 0;
    float *dw = nullptr, *db = nullptr;  // [7][3][C2]
    float *norm_g0 = nullptr, *norm_s0 = nullptr, *norm_g = nullptr, *norm_s = nullptr;
    std::vector<float> film_w, film_b;
    PackedConv pw1, pw2;
  };

  // ======================= configuration =======================
  static std::string str(const pth::Checkpoint& ck, int dict, const char* key) {
    const int h = ck.get(dict, key);
    return h >= 0 && ck.at(h).kind == pth::Kind::Str ? ck.at(h).s : std::string();
  }
  static double num(const pth::Checkpoint& ck, int dict, const char* key, double def) {
    const int h = ck.get(dict, key);
    if (h < 0) return def;
    const pth::Obj& o = ck.at(h);
    if (o.kind == pth::Kind::Float) return o.f;
    if (o.kind == pth::Kind::Int || o.kind == pth::Kind::Bool) return double(o.i);
    throw std::runtime_error(std::string("hsvc: bad config value: ") + key);
  }

  void read_config(const pth::Checkpoint& ck) {
    if (!matches(ck)) throw std::runtime_error("hsvc: not an HSVC checkpoint");
    wd_ = ck.get(ck.root, "weight");
    const int c = ck.get(ck.root, "config");
    if (wd_ < 0 || c < 0 || ck.at(c).kind != pth::Kind::Dict || ck.at(wd_).kind != pth::Kind::Dict)
      throw std::runtime_error("hsvc: weight / config missing in the checkpoint");
    auto i = [&](const char* k, int d) { return int(num(ck, c, k, d)); };
    if (!i("spec_2d_causal_norm", 1) || i("use_spec_res", 0))
      throw std::runtime_error("this HSVC model was made for an HSVC version before V5, which is not supported (train or convert it with HSVC V5)");
    sr = i("sample_rate", 48000);
    ref_sr_ = i("ref_sample_rate", 48000);
    hop_in = i("hop_in", 480);
    hop_dec = i("hop_dec", 240);
    win = i("win_dec", 960);
    n_fft = i("n_fft_dec", 2048);
    bins = n_fft / 2 + 1;
    E_ = i("n_erb_bands", 256);
    F2_ = i("erb_2d_bins", 128);
    Z_ = i("bottleneck_dim", 256);
    H_ = i("hidden_dim", 384);
    S_ = i("spk_dim", 256);
    P_ = i("num_protos", 16);
    C2_ = i("spec_2d_channels", 64);
    n_enc_ = i("n_enc_layers", 8);
    n_dec_ = i("n_dec_1d_layers", 4);
    n_spec_ = i("n_spec_2d_layers", 4);
    sil_mid_ = float(num(ck, c, "silence_thresh_db", -64.0));
    sil_slope_ = float(num(ck, c, "silence_slope_db", 3.0));
    top_hz_ = num(ck, c, "nyquist_ratio", 0.99) * (sr / 2.0);
    soft_limit_ = i("use_soft_limiter", 1) != 0;
    if (i("content_dim", 768) != 768) throw std::runtime_error("hsvc: content_dim must be 768");
    const bool size_ok = E_ % 16 == 0 && F2_ > 8 && Z_ % 16 == 0 && H_ % 32 == 0 && S_ % (16 * kHeads) == 0 && P_ > 0 && P_ <= 64 && C2_ % 32 == 0 && C2_ <= 1024 &&
                         n_enc_ > 0 && n_enc_ <= 32 && n_dec_ > 0 && n_dec_ <= 4 && n_spec_ > 0 && n_spec_ <= 16;
    const bool rate_ok = ref_sr_ == 48000 && sr >= 16000 && sr <= ref_sr_ && sr % 100 == 0 && hop_in == sr / 100 && hop_dec > 0 && win == 4 * hop_dec &&
                         std::abs(hop_dec - sr / 200) <= 1 && n_fft % 2 == 0 && n_fft >= win && n_fft <= 2048;
    if (!size_ok || !rate_ok) throw std::runtime_error("hsvc: unsupported model configuration");
    embedder = str(ck, c, "embedder_model");
    if (embedder.empty()) embedder = str(ck, ck.root, "embedder_model");
    if (embedder.empty()) embedder = "spin-v2";
    const Weights w{&ck, wd_};
    const pth::Tensor& t = w.tensor("timbre_bank.global_emb.weight");
    if (t.shape.size() != 2 || t.shape[1] != S_) throw std::runtime_error("hsvc: unexpected shape: timbre_bank.global_emb.weight");
    n_speakers = int(t.shape[0]);
  }

  // ======================= what has to be computed =======================
  void plan() {
    static const int enc6[6][2] = {{1, 1}, {2, 1}, {4, 0}, {1, 0}, {2, 0}, {4, 0}};
    static const int enc8[8][2] = {{1, 1}, {2, 1}, {4, 0}, {8, 0}, {1, 0}, {2, 0}, {4, 0}, {8, 0}};
    static const int dec4[4][2] = {{1, 1}, {2, 0}, {1, 0}, {2, 0}};
    auto set = [](Block1& b, int K, const int* c) {
      b.K = K;
      b.dil = c[0];
      b.right = std::min(c[1], (K - 1) * b.dil);
      b.left = (K - 1) * b.dil - b.right;
    };
    enc_.resize(size_t(n_enc_));
    dec_.resize(size_t(n_dec_));
    spec_.resize(size_t(n_spec_));
    for (int i = 0; i < n_enc_; ++i) set(enc_[size_t(i)], 7, n_enc_ <= 6 ? enc6[i] : enc8[i % 8]);
    for (int i = 0; i < n_dec_; ++i) set(dec_[size_t(i)], 5, dec4[i]);
    for (int i = 0; i < n_spec_; ++i) spec_[size_t(i)].right = i == 0 ? 1 : 0, spec_[size_t(i)].left = i == 0 ? 1 : 2;

    shift_ = hop_dec / 2;
    frac_ = float(shift_) / float(hop_dec);
    T2s_ = (samples + shift_) / hop_dec + 1;
    out0_ = opt.skip_head * hop_in;
    out1_ = (T - opt.skip_tail) * hop_in;
    // synthesis frame k covers the samples [k hop - win/2, k hop + win/2)
    auto first = [&](int n) { return n < win / 2 ? 0 : (n - win / 2) / hop_dec + 1; };
    auto last = [&](int n, int frames) { return std::min(frames - 1, (n + win / 2 - 1) / hop_dec); };  // n: one past the end
    k0_ = first(out0_);
    k1_ = last(out1_, T2);
    s0_ = first(out0_ + shift_);
    s1_ = last(out1_ + shift_, T2s_);
    r0_ = std::max(std::min(k0_, s0_) - 1, 0);  // both the second grid and the noise limiter look one frame back
    p0_ = std::max(r0_ - kMargin, 0);
    int a = p0_;
    for (size_t i = spec_.size(); i-- > 0;) {
      spec_[i].out = a;
      spec_[i].in = a = std::max(a - spec_[i].left, 0);
    }
    l0_ = a;                       // first row of the 200 Hz features that is used
    q0_ = std::max(a - 1, 0);      // first spectrum (the 3x3 convolution on them looks one frame back)
    n0_ = std::max(q0_ * hop_dec - win / 2, 0);
    for (size_t i = dec_.size(); i-- > 0;) {
      dec_[i].out = a;
      dec_[i].in = a = std::max(a - dec_[i].left, 0);
    }
    up_.build(T, T2);
    a = up_.a[size_t(a)];
    for (size_t i = enc_.size(); i-- > 0;) {
      enc_[i].out = a;
      enc_[i].in = a = std::max(a - enc_[i].left, 0);
    }
  }

  // ======================= weights =======================
  PackedConv dense(const Weights& w, const std::string& n, int ic, int oc, std::vector<int64_t> shape = {}) {
    const auto m = w.get(n + ".weight", shape.empty() ? std::vector<int64_t>{oc, ic} : shape);
    const auto b = w.get(n + ".bias", {oc});
    return pack_generic(ar_, [&](int o, int c, int) { return m[size_t(o) * size_t(ic) + size_t(c)]; }, b.data(), nullptr, oc, ic, 1, false);
  }
  // last layer of a residual block: the layer scale is folded in
  PackedConv dense_scaled(const Weights& w, const std::string& n, int ic, int oc, std::vector<int64_t> shape, const std::vector<float>& gamma) {
    const auto m = w.get(n + ".weight", shape);
    auto b = w.get(n + ".bias", {oc});
    for (int o = 0; o < oc; ++o) b[size_t(o)] *= gamma[size_t(o)];
    return pack_generic(ar_, [&](int o, int c, int) { return m[size_t(o) * size_t(ic) + size_t(c)]; }, b.data(), gamma.data(), oc, ic, 1, false);
  }
  // normalisation gain / offset of the block with the speaker's scale and shift folded in
  static void film(const std::vector<float>& w, const std::vector<float>& b, const float* g, int C, const float* g0, const float* s0, float* g1, float* s1) {
    const int D = int(w.size()) / (2 * C);
    for (int c = 0; c < C; ++c) {
      const float scale = 1.f + b[size_t(c)] + dot16(w.data() + size_t(c) * size_t(D), g, D);
      const float shift = b[size_t(C + c)] + dot16(w.data() + size_t(C + c) * size_t(D), g, D);
      g1[c] = g0[c] * scale;
      s1[c] = s0[c] * scale + shift;
    }
  }

  void build(const pth::Checkpoint& ck) {
    const Weights w{&ck, wd_};
    cn_g_ = arena_copy(ar_, w.get("content_norm.weight", {768}));
    cn_s_ = arena_copy(ar_, w.get("content_norm.bias", {768}));
    down_ = dense(w, "content_down.0", 768, Z_);
    dn_g_ = arena_copy(ar_, w.get("content_down.1.weight", {Z_}));
    dn_s_ = arena_copy(ar_, w.get("content_down.1.bias", {Z_}));
    upc_ = dense(w, "content_up", Z_, H_);
    pro0_ = dense(w, "prosody_proj.0", kProsody, H_ / 2);
    pro2_ = dense(w, "prosody_proj.2", H_ / 2, H_);
    in_g_ = arena_copy(ar_, w.get("in_norm.weight", {H_}));
    in_s_ = arena_copy(ar_, w.get("in_norm.bias", {H_}));
    emb_ = arena_copy(ar_, w.get("timbre_bank.global_emb.weight", {n_speakers, S_}));
    proto_values_ = arena_copy(ar_, w.get("timbre_bank.proto_values.weight", {n_speakers, P_ * S_}));
    proto_keys_ = arena_copy(ar_, w.get("timbre_bank.proto_keys", {P_, S_}));
    qp_ = dense(w, "timbre_bank.q_proj", H_, S_);
    op_ = dense(w, "timbre_bank.out_proj", S_, H_);
    for (int k = 0; k < 2; ++k) {
      auto& v = k ? dec_ : enc_;
      for (size_t i = 0; i < v.size(); ++i) {
        Block1& b = v[i];
        const std::string n = (k ? "dec_1d_blocks." : "enc_blocks.") + std::to_string(i);
        const auto d = w.get(n + ".dwconv.weight", {H_, 1, b.K});
        b.dw = ar_.floats(size_t(b.K) * size_t(H_));
        for (int c = 0; c < H_; ++c)
          for (int j = 0; j < b.K; ++j) b.dw[j * H_ + c] = d[size_t(c) * size_t(b.K) + size_t(j)];
        b.db = arena_copy(ar_, w.get(n + ".dwconv.bias", {H_}));
        b.norm_g0 = arena_copy(ar_, w.get(n + ".norm.weight", {H_}));
        b.norm_s0 = arena_copy(ar_, w.get(n + ".norm.bias", {H_}));
        b.norm_g = ar_.floats(size_t(H_));
        b.norm_s = ar_.floats(size_t(H_));
        b.film_w = w.get(n + ".film.weight", {2 * H_, S_});
        b.film_b = w.get(n + ".film.bias", {2 * H_});
        b.pw1 = dense(w, n + ".pw1", H_, 4 * H_);
        b.pw2 = dense_scaled(w, n + ".pw2", 2 * H_, H_, {H_, 2 * H_}, w.get(n + ".gamma", {1, H_, 1}));
      }
    }
    {  // [C2 * F2][H]: reordered so that one row of the output is [F2][C2]
      const auto m = w.get("latent_to_2d.weight", {C2_ * F2_, H_, 1});
      const auto b0 = w.get("latent_to_2d.bias", {C2_ * F2_});
      std::vector<float> b(b0.size());
      auto from = [&](int o) { return (o % C2_) * F2_ + o / C2_; };
      for (int o = 0; o < C2_ * F2_; ++o) b[size_t(o)] = b0[size_t(from(o))];
      lat_ = pack_generic(ar_, [&](int o, int c, int) { return m[size_t(from(o)) * size_t(H_) + size_t(c)]; }, b.data(), nullptr, C2_ * F2_, H_, 1, false);
    }
    {
      const auto m = w.get("src_to_2d.weight", {C2_, 5, 3, 3});
      src_w_ = ar_.floats(size_t(45) * size_t(C2_));  // [kf][kt][channel][C2]
      for (int o = 0; o < C2_; ++o)
        for (int c = 0; c < 5; ++c)
          for (int k = 0; k < 9; ++k) src_w_[(k * 5 + c) * C2_ + o] = m[(size_t(o) * 5 + size_t(c)) * 9 + size_t(k)];
      src_b_ = arena_copy(ar_, w.get("src_to_2d.bias", {C2_}));
    }
    for (size_t i = 0; i < spec_.size(); ++i) {
      Block2& b = spec_[i];
      const std::string n = "spec_2d_blocks." + std::to_string(i);
      const auto d = w.get(n + ".dw.weight", {C2_, 1, 7, 3});
      b.dw = ar_.floats(size_t(21) * size_t(C2_));
      for (int c = 0; c < C2_; ++c)
        for (int j = 0; j < 21; ++j) b.dw[j * C2_ + c] = d[size_t(c) * 21 + size_t(j)];
      b.db = arena_copy(ar_, w.get(n + ".dw.bias", {C2_}));
      b.norm_g0 = arena_copy(ar_, w.get(n + ".norm.weight", {C2_}));
      b.norm_s0 = arena_copy(ar_, w.get(n + ".norm.bias", {C2_}));
      b.norm_g = ar_.floats(size_t(C2_));
      b.norm_s = ar_.floats(size_t(C2_));
      b.film_w = w.get(n + ".film.weight", {2 * C2_, S_});
      b.film_b = w.get(n + ".film.bias", {2 * C2_});
      b.pw1 = dense(w, n + ".pw1", C2_, 2 * C2_, {2 * C2_, C2_, 1, 1});
      b.pw2 = dense_scaled(w, n + ".pw2", C2_, C2_, {C2_, C2_, 1, 1}, w.get(n + ".gamma", {1, C2_, 1, 1}));
    }
    head1_ = dense(w, "head_1d", H_, kOut * E_, {kOut * E_, H_, 1});
    head2_ = dense(w, "head_2d", C2_, kOut, {kOut, C2_, 1, 1});
  }

  // ======================= fixed tables of the synthesis =======================
  void build_dsp() {
    // centres of the filter bands, and for every bin the two bands it lies between
    std::vector<double> c(static_cast<size_t>(E_));
    const double nyq = ref_sr_ / 2.0, top = hz_to_mel(nyq);
    for (int e = 0; e < E_; ++e) c[size_t(e)] = mel_to_hz(top * e / (E_ - 1));
    erb_hz_ = ar_.floats(size_t(E_));
    for (int e = 0; e < E_; ++e) erb_hz_[e] = float(c[size_t(e)]);
    c[0] = 0.0;
    c[size_t(E_ - 1)] = nyq;
    const int R = 2048, rb = R / 2 + 1;  // the bases are defined on the 48 kHz grid; lower rates use the first bins
    std::vector<int> lo(static_cast<size_t>(rb));
    std::vector<float> wl(static_cast<size_t>(rb)), wh(static_cast<size_t>(rb));
    int e = 0;
    for (int f = 0; f < rb; ++f) {
      const double hz = nyq * f / (rb - 1);
      while (e < E_ - 2 && hz >= c[size_t(e + 1)]) ++e;
      const double h = std::min(std::max((hz - c[size_t(e)]) / std::max(c[size_t(e + 1)] - c[size_t(e)], 1e-8), 0.0), 1.0);
      lo[size_t(f)] = e;
      wh[size_t(f)] = float(h);
      wl[size_t(f)] = float(1.0 - h);
    }
    bin_lo_ = static_cast<int*>(ar_.raw(sizeof(int) * size_t(bins)));
    bin_wl_ = ar_.floats(size_t(bins) + 8);
    bin_wh_ = ar_.floats(size_t(bins) + 8);
    for (int f = 0; f < bins; ++f) bin_lo_[f] = lo[size_t(f)], bin_wl_[f] = wl[size_t(f)], bin_wh_[f] = wh[size_t(f)];
    {  // minimum-phase response of every band through the folded and tapered cepstrum
      Fft ft;
      ft.build(R);
      std::vector<float> zr(static_cast<size_t>(R)), zi(static_cast<size_t>(R)), work(ft.work_floats()), lift(static_cast<size_t>(R), 0.f), ph(size_t(E_) * size_t(bins));
      const int half = (ref_sr_ / 200) * 4 / 2;
      for (int q = 0; q < half; ++q) lift[size_t(q)] = float((q ? 2.0 : 1.0) * 0.5 * (1.0 + std::cos(kPi * q / half)));
      for (int b = 0; b < E_; ++b) {
        for (int f = 0; f < rb; ++f) {
          const float v = lo[size_t(f)] == b ? wl[size_t(f)] : lo[size_t(f)] + 1 == b ? wh[size_t(f)] : 0.f;
          zr[size_t(f)] = v;
          if (f) zr[size_t(R - f)] = v;  // f = 1024 writes the same place
        }
        std::fill(zi.begin(), zi.end(), 0.f);
        ft.run(zr.data(), zi.data(), work.data());
        for (int q = 0; q < R; ++q) zr[size_t(q)] *= lift[size_t(q)] / float(R), zi[size_t(q)] = 0.f;
        ft.run(zr.data(), zi.data(), work.data());
        for (int f = 0; f < bins; ++f) ph[size_t(b) * size_t(bins) + size_t(f)] = zi[size_t(f)];
      }
      minph_ = pack_generic(ar_, [&](int o, int i, int) { return ph[size_t(i) * size_t(bins) + size_t(o)]; }, nullptr, nullptr, bins, E_, 1, false);
    }
    fft_.build(n_fft);
    hann_ = ar_.floats(size_t(win));
    for (int i = 0; i < win; ++i) hann_[i] = float(0.5 - 0.5 * std::cos(2.0 * kPi * i / win));
    // overlap-add weights of both grids over the output
    const int N = out1_ - out0_;
    ola_ = ar_.floats(size_t(N) + 8);
    olas_ = ar_.floats(size_t(N) + 8);
    for (int i = 0; i < N; ++i) {
      for (int g = 0; g < 2; ++g) {
        const int n = out0_ + i + (g ? shift_ : 0);
        double s = 0;
        for (int k = g ? s0_ : k0_; k <= (g ? s1_ : k1_); ++k) {
          const int j = n - k * hop_dec + win / 2;
          if (j >= 0 && j < win) s += double(hann_[j]) * double(hann_[j]);
        }
        (g ? olas_ : ola_)[i] = s > 1e-11 ? float(1.0 / s) : 0.f;
      }
    }
    src_ds_.build(bins, F2_);
    head_up_.build(F2_, E_);
    coord_ = ar_.floats(size_t(F2_) * 2);
    for (int f = 0; f < F2_; ++f) {
      const float hz = float(mel_to_hz(top * f / (F2_ - 1)));
      coord_[2 * f] = (hz / float(nyq)) * 2.f - 1.f;
      coord_[2 * f + 1] = (std::log1p(hz / 200.f) / float(std::log1p(nyq / 200.0))) * 2.f - 1.f;
    }
    hf_w_ = ar_.floats(size_t(E_));
    pink_ = ar_.floats(size_t(E_));
    double mean = 0;
    for (int b = 0; b < E_; ++b) {
      hf_w_[b] = unit((erb_hz_[b] - 1600.f) / 1400.f);
      pink_[b] = -0.5f * std::log(std::max(erb_hz_[b], 80.f) / 500.f);
      mean += double(pink_[b]) / E_;
    }
    for (int b = 0; b < E_; ++b) pink_[b] -= float(mean);
    for (float** p : {&freq_, &g_h_, &g_base_, &g_vb_, &g_ul_, &g_up_, &g_mid_}) *p = ar_.floats(size_t(bins) + 8);
    const float ny = float(sr) / 2.f;
    for (int f = 0; f < bins; ++f) {
      const float hz = float(f) * (float(sr) / float(n_fft));
      freq_[f] = hz;
      g_h_[f] = unit((hz - 5000.f) / 4000.f);
      g_base_[f] = unit((hz - 55.f) / 45.f) * unit((0.99f - hz / ny) / 0.065f);
      g_vb_[f] = unit((4400.f - hz) / 2600.f);
      g_ul_[f] = unit((340.f - hz) / 180.f);
      g_up_[f] = unit((hz - 12000.f) / 1800.f);
      g_mid_[f] = unit((hz - 4500.f) / 1000.f) * (1.f - g_up_[f]);
    }
    sr_gain_ = float(std::sqrt(double(sr) / double(ref_sr_)));
  }

  static float unit(float x) { return x < 0.f ? 0.f : x > 1.f ? 1.f : x; }

  // ======================= buffers =======================
  void allocate() {
    int pad = 8;
    for (auto* v : {&enc_, &dec_})
      for (const Block1& b : *v) pad = std::max(pad, std::max(b.left, b.right));
    B_ = (bins + 15) / 16 * 16;
    C_ = Seq::make(ar_, T, 768, 0);
    ZC_ = Seq::make(ar_, T, Z_, 0);
    PR_ = Seq::make(ar_, T, (kProsody + 7) / 8 * 8, 0);
    PH_ = Seq::make(ar_, T, H_ / 2, 0);
    PX_ = Seq::make(ar_, T, H_, 0);
    X_ = Seq::make(ar_, T, H_, pad);
    Y_ = Seq::make(ar_, T2, H_, pad);
    Q_ = Seq::make(ar_, T, S_, 0);
    TB_ = Seq::make(ar_, T, S_, 0);
    const int n = T2 - std::min(dec_[0].out, T2 - 1);
    const int rows = std::max(n, T);
    N_ = Seq::make(ar_, rows, H_, 0);
    W_ = Seq::make(ar_, rows, 4 * H_, 0);
    G_ = Seq::make(ar_, rows, 2 * H_, 0);
    const int q = T2 - q0_;
    A_ = Seq::make(ar_, q * F2_, C2_, 0);
    AN_ = Seq::make(ar_, q * F2_, C2_, 0);
    AW_ = Seq::make(ar_, q * F2_, 2 * C2_, 0);
    SRC_ = ar_.floats(size_t(q) * size_t(F2_) * 5);
    XR_ = ar_.floats(size_t(q) * 5 * size_t(B_));
    XI_ = ar_.floats(size_t(q) * 5 * size_t(B_));
    HP_ = ar_.floats(size_t(T2 - p0_) * size_t(kOut * E_));
    H2_ = ar_.floats(size_t(T2 - p0_) * size_t(F2_) * 16);
    HL_ = ar_.floats(size_t(T2 - p0_) * size_t(2 * E_));
    HS_ = ar_.floats(size_t(T2 - p0_) * size_t(2 * E_));
    HM_ = ar_.floats(size_t(T2 - p0_) * size_t(2 * E_));
    const size_t f = size_t(T2 - r0_);
    MP_ = ar_.floats(f * 2 * size_t(B_));
    MG_ = ar_.floats(f * 2 * size_t(B_));
    SH_ = ar_.floats(f * 2 * size_t(B_));
    SN_ = ar_.floats(f * 2 * size_t(B_));
    pow_up_.resize(f);
    pow_mid_.resize(f);
    for (auto* v : {&voiced_, &gsil_, &vgate_, &cf0_, &weak_, &weak5_, &inter_}) v->resize(size_t(T));
    for (auto* v : {&gsil2_, &vuv2_, &f02_, &bound2_, &damp2_, &bb2_}) v->resize(size_t(T2));
    inter2_.resize(size_t(T2));
    turns_.assign(size_t(samples), 0.0);
    for (float** p : {&f0s_, &vgs_, &sils_}) *p = ar_.floats(size_t(samples) + 8);
    for (float*& p : wav_) p = ar_.floats(size_t(samples) + 8);
    phase_w_.resize(size_t(hop_in));
    for (int j = 0; j < hop_in; ++j) phase_w_[size_t(j)] = (float(j) + 0.5f) * (1.f / float(hop_in)) - 0.5f + (2 * j + 1 < hop_in ? 1.f : 0.f);
    frames_ = ar_.floats(size_t(std::max(k1_, s1_) + 1 - std::min(k0_, s0_)) * 2 * size_t((win + 15) / 16 * 16));
    tmp_.resize(size_t(ex_.pool->threads()));
    for (float*& p : tmp_) p = ar_.floats(2 * size_t(n_fft + 16) + 8 * size_t(B_) + fft_.work_floats() + 64);
  }

  // ======================= 100 Hz curves =======================
  void curves(const Input& in) {
    for (int t = 0; t < T; ++t) {
      voiced_[size_t(t)] = in.f0[t] > 1.f ? 1.f : 0.f;
      gsil_[size_t(t)] = 1.f / (1.f + std::exp(-(in.energy[t] - sil_mid_) / sil_slope_));
      vgate_[size_t(t)] = voiced_[size_t(t)] * (0.35f + 0.65f * unit(in.vuv[t])) * gsil_[size_t(t)];
    }
    auto v = [&](int t) { return voiced_[size_t(std::min(std::max(t, 0), T - 1))] > 0.f; };
    for (int t = 0; t < T; ++t) {
      inter_[size_t(t)] = v(t - 2) && v(t - 1) && v(t) && v(t + 1) && v(t + 2) ? 1.f : 0.f;
      weak_[size_t(t)] = v(t) && !((t == 0 || v(t - 1)) && (t == T - 1 || v(t + 1))) && in.vuv[t] < 0.2f ? 1.f : 0.f;
      // the pitch of the oscillator: unvoiced frames take that of their voiced neighbours
      const auto hz = [&](int i) { return std::min(std::max(in.f0[i], 35.f), 2400.f); };
      const bool p = t > 0 && v(t - 1), n = t < T - 1 && v(t + 1);
      cf0_[size_t(t)] = v(t) ? hz(t) : p && n ? 0.5f * (hz(t - 1) + hz(t + 1)) : n ? hz(t + 1) : p ? hz(t - 1) : 150.f;
    }
    for (int t = 0; t < T; ++t) {
      float m = 0.f;
      for (int i = std::max(t - 2, 0); i <= std::min(t + 2, T - 1); ++i) m = std::max(m, weak_[size_t(i)]);
      weak5_[size_t(t)] = m;
    }
    const float ns = float(T) / float(T2);
    for (int k = 0; k < T2; ++k) {
      const size_t i = size_t(k);
      gsil2_[i] = up_.at(gsil_.data(), k);
      vuv2_[i] = up_.at(in.vuv, k);
      f02_[i] = up_.at(in.f0, k);
      bound2_[i] = up_.at(weak5_.data(), k);
      inter2_[i] = inter_[size_t(std::min(int(float(k) * ns), T - 1))] > 0.5f;
      damp2_[i] = std::log(std::min(std::max(up_.at(voiced_.data(), k) / 0.25f, 0.15f), 1.f));
      bb2_[i] = in.broadband ? unit(up_.at(in.broadband, k)) : 0.f;
    }
  }

  // ======================= input layers =======================
  static RVCN_INLINE __m256 silu(__m256 x) { return _mm256_mul_ps(x, simd::sigmoid(x)); }
  void run(const PackedConv& pc, const float* src, int src_C, float* dst, int dst_C, int rows, const float* add = nullptr) {
    ConvIO io;
    io.src = src, io.src_C = src_C, io.dst = dst, io.dst_C = dst_C, io.add = add, io.T = rows;
    conv_run(ex_, pc, io);
  }
  void norm(const Seq& x, int a, int b, const float* g, const float* s, float eps) {
    par_range(*ex_.pool, b - a, 8, [&](int i, int j) { layer_norm_rows(x.p, x.C, a + i, a + j, g, s, eps); });
  }

  void front(const Input& in) {
    ThreadPool& pool = *ex_.pool;
    const int a = enc_[0].in, n = T - a;
    std::memcpy(C_.row(a), in.content + size_t(a) * 768, sizeof(float) * size_t(n) * 768);
    norm(C_, a, T, cn_g_, cn_s_, 1e-5f);
    run(down_, C_.row(a), 768, ZC_.row(a), Z_, n);
    norm(ZC_, a, T, dn_g_, dn_s_, 1e-5f);
    float prev_f = 0.f, prev_e = 0.f;
    const float l200 = float(std::log2(200.0));
    for (int t = std::max(a - 1, 0); t < T; ++t) {
      const float v = voiced_[size_t(t)];
      const float lf = (std::log2(std::max(in.f0[t], 30.f)) - l200) / 2.f * v;
      const float e = unit((in.energy[t] + 80.f) / 80.f);
      if (t >= a) {
        float* p = PR_.row(t);
        p[0] = lf;
        p[1] = t > 0 ? (lf - prev_f) * v : 0.f;
        p[2] = v;
        p[3] = unit(in.vuv[t]);
        for (int k = 0; k < 6; ++k) {
          const float ang = float(double(1 << k) * kPi) * lf;
          p[4 + 2 * k] = std::sin(ang) * v;
          p[5 + 2 * k] = std::cos(ang) * v;
        }
        p[16] = e;
        p[17] = t > 0 ? e - prev_e : 0.f;
        p[18] = (1.f - v) * unit((in.hf[t] - in.energy[t] + 30.f) / 30.f) * gsil_[size_t(t)];
      }
      prev_f = lf;
      prev_e = e;
    }
    run(pro0_, PR_.row(a), PR_.C, PH_.row(a), H_ / 2, n);
    for (size_t i = size_t(a) * size_t(H_ / 2); i < size_t(T) * size_t(H_ / 2); i += 8) _mm256_store_ps(PH_.p + i, silu(_mm256_load_ps(PH_.p + i)));
    run(pro2_, PH_.row(a), H_ / 2, PX_.row(a), H_, n);
    run(upc_, ZC_.row(a), Z_, X_.row(a), H_, n, PX_.row(a));
    norm(X_, a, T, in_g_, in_s_, 1e-5f);
    // timbre bank: every frame asks the prototypes of the speaker (4 heads)
    run(qp_, X_.row(a), H_, Q_.row(a), S_, n);
    const int D = S_ / kHeads;
    const float scale = float(1.0 / std::sqrt(double(D)));
    par_range(pool, n, 16, [&](int i0, int i1) {
      for (int t = a + i0; t < a + i1; ++t)
        for (int h = 0; h < kHeads; ++h) {
          const float* q = Q_.row(t) + h * D;
          float* o = TB_.row(t) + h * D;
          float s[64], m = -1e30f, sum = 0.f;
          for (int p = 0; p < P_; ++p) m = std::max(m, s[p] = dot16(q, proto_keys_ + p * S_ + h * D, D) * scale);
          for (int p = 0; p < P_; ++p) sum += s[p] = std::exp(s[p] - m);
          for (int c = 0; c < D; c += 8) {
            __m256 y = _mm256_setzero_ps();
            for (int p = 0; p < P_; ++p) y = _mm256_fmadd_ps(_mm256_set1_ps(s[p]), _mm256_loadu_ps(protos_ + p * S_ + h * D + c), y);
            _mm256_storeu_ps(o + c, _mm256_mul_ps(y, _mm256_set1_ps(1.f / sum)));
          }
        }
    });
    run(op_, TB_.row(a), S_, X_.row(a), H_, n, X_.row(a));
  }

  // x += gamma * pw2(glu(pw1(film(norm(dwconv(x)))))) for the rows [b.out, n)
  void block1(const Block1& b, const Seq& x, int n) {
    ThreadPool& pool = *ex_.pool;
    const int a = b.out, rows = n - a;
    par_range(pool, rows, 4, [&](int i0, int i1) {
      for (int i = i0; i < i1; ++i) {
        const float* s = x.row(a + i - b.left);
        float* d = N_.row(i);
        for (int c = 0; c < H_; c += 32) {
          __m256 y[4];
          for (int u = 0; u < 4; ++u) y[u] = _mm256_load_ps(b.db + c + 8 * u);
          for (int k = 0; k < b.K; ++k) {
            const float *p = s + ptrdiff_t(k) * b.dil * H_ + c, *w = b.dw + k * H_ + c;
            for (int u = 0; u < 4; ++u) y[u] = _mm256_fmadd_ps(_mm256_load_ps(p + 8 * u), _mm256_load_ps(w + 8 * u), y[u]);
          }
          for (int u = 0; u < 4; ++u) _mm256_store_ps(d + c + 8 * u, y[u]);
        }
        layer_norm_rows(d, H_, 0, 1, b.norm_g, b.norm_s, 1e-6f);
      }
    });
    run(b.pw1, N_.p, H_, W_.p, 4 * H_, rows);
    glu(W_.p, G_.p, rows, 2 * H_);
    run(b.pw2, G_.p, 2 * H_, x.row(a), H_, rows, x.row(a));
  }
  // silu(first half) * second half: [rows][2 C] -> [rows][C]
  void glu(const float* src, float* dst, int rows, int C) {
    par_range(*ex_.pool, rows, std::max(1, 6144 / C), [&](int i0, int i1) {
      for (int i = i0; i < i1; ++i) {
        const float* s = src + size_t(i) * size_t(2 * C);
        float* d = dst + size_t(i) * size_t(C);
        for (int c = 0; c < C; c += 8) _mm256_store_ps(d + c, _mm256_mul_ps(silu(_mm256_load_ps(s + c)), _mm256_load_ps(s + C + c)));
      }
    });
  }
  // 100 Hz -> 200 Hz
  void resize_rows() {
    for (int k = dec_[0].in; k < T2; ++k) {
      const float *p = X_.row(up_.a[size_t(k)]), *q = X_.row(up_.b[size_t(k)]);
      const __m256 w = _mm256_set1_ps(up_.w[size_t(k)]), w1 = _mm256_set1_ps(1.f - up_.w[size_t(k)]);
      float* d = Y_.row(k);
      for (int c = 0; c < H_; c += 8) _mm256_store_ps(d + c, _mm256_fmadd_ps(_mm256_load_ps(q + c), w, _mm256_mul_ps(_mm256_load_ps(p + c), w1)));
    }
  }

  // ======================= excitation =======================
  static RVCN_INLINE __m256 vfloor(__m256 x) {
    const __m256 r = _mm256_round_ps(x, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    return _mm256_sub_ps(r, _mm256_and_ps(_mm256_cmp_ps(x, r, _CMP_LT_OQ), _mm256_set1_ps(1.f)));
  }
  static RVCN_INLINE __m256 vceil(__m256 x) {
    const __m256 z = _mm256_setzero_ps();
    return _mm256_sub_ps(z, vfloor(_mm256_sub_ps(z, x)));
  }
  static RVCN_INLINE __m256 vcos(__m256 x) { return simd::sin(_mm256_add_ps(x, _mm256_set1_ps(1.5707963267948966f))); }
  // into [-pi, pi)
  static RVCN_INLINE __m256 wrap(__m256 x) {
    const __m256 pi = _mm256_set1_ps(float(kPi)), tau = _mm256_set1_ps(float(2.0 * kPi));
    const __m256 y = _mm256_add_ps(x, pi);
    return _mm256_sub_ps(_mm256_fnmadd_ps(vfloor(_mm256_div_ps(y, tau)), tau, y), pi);
  }
  // sum of cos(k x + phase) for k = first .. last
  static RVCN_INLINE __m256 cosine_sum(__m256 x, __m256 phase, __m256 first, __m256 last) {
    const __m256 half = _mm256_set1_ps(0.5f), one = _mm256_set1_ps(1.f);
    const __m256 count = _mm256_max_ps(_mm256_add_ps(_mm256_sub_ps(last, first), one), _mm256_setzero_ps());
    const __m256 xw = wrap(x);
    const __m256 s = simd::sin(_mm256_mul_ps(half, xw));
    const __m256 small = _mm256_cmp_ps(_mm256_andnot_ps(_mm256_set1_ps(-0.f), s), _mm256_set1_ps(1e-6f), _CMP_LT_OQ);
    const __m256 q = _mm256_div_ps(simd::sin(_mm256_mul_ps(_mm256_mul_ps(half, count), xw)), _mm256_blendv_ps(s, one, small));
    const __m256 kernel = _mm256_blendv_ps(q, count, small);
    return _mm256_mul_ps(kernel, vcos(_mm256_fmadd_ps(_mm256_mul_ps(half, _mm256_add_ps(first, last)), xw, phase)));
  }
  // pulse train of harmonics up to top_hz_, the highest 800 Hz faded out; every residue class of the harmonic number has
  // its own phase
  __m256 pulse(__m256 x, const __m256* base, int classes, __m256 f0) const {
    const __m256 top = _mm256_set1_ps(float(top_hz_)), start = _mm256_set1_ps(float(top_hz_ - 800.0)), one = _mm256_set1_ps(1.f);
    const __m256 inv = _mm256_set1_ps(1.f / 800.f), nc = _mm256_set1_ps(float(classes)), pi = _mm256_set1_ps(float(kPi));
    f0 = _mm256_max_ps(f0, _mm256_set1_ps(35.f));
    const __m256 slope = _mm256_mul_ps(_mm256_mul_ps(_mm256_mul_ps(pi, nc), f0), inv);
    const __m256 hs = _mm256_div_ps(start, f0), ht = _mm256_div_ps(top, f0);
    __m256 sum = _mm256_setzero_ps();
    for (int c = 0; c < classes; ++c) {
      const __m256 idx = _mm256_set1_ps(float(c)), first = _mm256_set1_ps(c == 0 ? 1.f : 0.f);
      const __m256 flat = vfloor(_mm256_div_ps(_mm256_sub_ps(hs, idx), nc));
      const __m256 last = _mm256_sub_ps(vceil(_mm256_div_ps(_mm256_sub_ps(ht, idx), nc)), one);
      const __m256 off = _mm256_mul_ps(_mm256_mul_ps(pi, _mm256_sub_ps(_mm256_mul_ps(idx, f0), start)), inv);
      const __m256 ff = _mm256_max_ps(_mm256_add_ps(flat, one), first);
      sum = _mm256_add_ps(sum, cosine_sum(x, base[c], first, flat));
      sum = _mm256_fmadd_ps(_mm256_set1_ps(0.5f), cosine_sum(x, base[c], ff, last), sum);
      const __m256 side = _mm256_add_ps(cosine_sum(_mm256_add_ps(x, slope), _mm256_add_ps(base[c], off), ff, last),
                                        cosine_sum(_mm256_sub_ps(x, slope), _mm256_sub_ps(base[c], off), ff, last));
      sum = _mm256_fmadd_ps(_mm256_set1_ps(0.25f), side, sum);
    }
    const __m256 nh = _mm256_max_ps(_mm256_sub_ps(ht, _mm256_set1_ps(0.5f)), one);
    alignas(32) float r[8];
    _mm256_store_ps(r, nh);
    for (float& v : r) v = 0.25f / std::sqrt(0.5f * v);
    return _mm256_mul_ps(sum, _mm256_load_ps(r));
  }

  // 100 Hz -> sample rate, samples [n0, samples)
  void upsample(const std::vector<float>& c, int n0, float* out) const {
    for (int t = n0 / hop_in; t < T; ++t) {
      const float prev = c[size_t(std::max(t - 1, 0))], cur = c[size_t(t)], next = c[size_t(std::min(t + 1, T - 1))];
      float* o = out + size_t(t) * size_t(hop_in);
      const int h = hop_in / 2;  // j < h: between the frame before and this one
      for (int j = 0; j < h; ++j) o[j] = prev * (1.f - phase_w_[size_t(j)]) + cur * phase_w_[size_t(j)];
      for (int j = h; j < hop_in; ++j) o[j] = cur * (1.f - phase_w_[size_t(j)]) + next * phase_w_[size_t(j)];
    }
  }

  void source(const Input& in) {
    upsample(cf0_, 0, f0s_);
    upsample(vgate_, n0_, vgs_);
    upsample(gsil_, n0_, sils_);
    double acc = 0.0;
    for (int n = 0; n < samples; ++n) turns_[size_t(n)] = acc += double(f0s_[n]) / double(sr);
    const double add = in.anchor >= 0 ? in.turns - turns_[size_t(in.anchor)] : in.turns;
    for (double& v : turns_) v += add;
    static const float scatter[kClasses] = {0.f, 2.39996f, 4.79993f, 0.91671f, 3.31667f, 5.71664f, 1.83342f};
    const int b0 = n0_ / 8, b1 = (samples + 7) / 8;
    par_range(*ex_.pool, b1 - b0, 64, [&](int i0, int i1) {
      const __m256 zero[1] = {_mm256_setzero_ps()};
      for (int b = b0 + i0; b < b0 + i1; ++b) {
        const int n = 8 * b;
        alignas(32) float th[8], x7[8], ph[kClasses][8];
        for (int i = 0; i < 8; ++i) {
          const double v = turns_[size_t(std::min(n + i, samples - 1))], u = v - std::floor(v);
          th[i] = float(2.0 * kPi * u);
          const double s7 = double(kClasses) * u;
          x7[i] = float(2.0 * kPi * (s7 - std::floor(s7)));
          for (int c = 0; c < kClasses; ++c) {
            const double s = double(c) * u;
            ph[c][i] = float(2.0 * kPi * (s - std::floor(s))) + scatter[c];
          }
        }
        __m256 base[kClasses];
        for (int c = 0; c < kClasses; ++c) base[c] = _mm256_load_ps(ph[c]);
        const __m256 f0 = _mm256_loadu_ps(f0s_ + n), vg = _mm256_loadu_ps(vgs_ + n), theta = _mm256_load_ps(th);
        const __m256 g = _mm256_mul_ps(vg, _mm256_set1_ps(sr_gain_));
        _mm256_storeu_ps(wav_[0] + n, _mm256_mul_ps(pulse(theta, zero, 1, f0), g));
        _mm256_storeu_ps(wav_[1] + n, _mm256_mul_ps(pulse(_mm256_load_ps(x7), base, kClasses, f0), g));
        alignas(32) float z[8] = {};
        for (int i = 0; i < 8 && n + i < samples; ++i) z[i] = in.noise[n + i];
        const __m256 white = _mm256_mul_ps(_mm256_mul_ps(_mm256_load_ps(z), _mm256_set1_ps(0.25f * sr_gain_)), _mm256_loadu_ps(sils_ + n));
        const __m256 wv = _mm256_mul_ps(white, vg);
        _mm256_storeu_ps(wav_[2] + n, white);
        _mm256_storeu_ps(wav_[3] + n, _mm256_mul_ps(wv, vcos(theta)));
        _mm256_storeu_ps(wav_[4] + n, _mm256_mul_ps(wv, simd::sin(theta)));
      }
    });
  }

  // ======================= spectra of the excitation =======================
  // windowed frame centred on sample `at` of the signal (edges reflected); pad: the signal is preceded by that many
  // reflected samples and `at` counts from there
  void frame(const float* x, int at, int pad, float* z) const {
    const int left = (n_fft - win) / 2, base = at - n_fft / 2 + left, len = samples + pad;
    std::memset(z, 0, sizeof(float) * size_t(n_fft));
    const bool inside = base >= pad && base + win <= len;
    for (int j = 0; j < win; ++j) {
      int i = base + j;
      if (!inside) {
        if (i < 0) i = -i;
        if (i >= len) i = 2 * (len - 1) - i;
        i = i < pad ? pad - i : i - pad;
      } else {
        i -= pad;
      }
      z[left + j] = x[i] * hann_[j];
    }
  }
  void spectrum2(const float* a, const float* b, int at, int pad, float* ar, float* ai, float* br, float* bi, float* tmp) const {
    float *zr = tmp, *zi = tmp + n_fft + 16, *wk = zi + n_fft + 16;
    frame(a, at, pad, zr);
    if (b) frame(b, at, pad, zi);
    else std::memset(zi, 0, sizeof(float) * size_t(n_fft));
    fft_.run(zr, zi, wk);
    fft_.split(zr, zi, ar, ai, br, bi);
  }

  float* xr(int k, int c) const { return XR_ + (size_t(k - q0_) * 5 + size_t(c)) * size_t(B_); }
  float* xi(int k, int c) const { return XI_ + (size_t(k - q0_) * 5 + size_t(c)) * size_t(B_); }

  void analyse() {
    ex_.pool->parallel(T2 - q0_, [&](int i, int tid) {
      const int k = q0_ + i;
      float *t = tmp_[size_t(tid)], *dump = t + 2 * size_t(n_fft + 16) + fft_.work_floats();
      for (int c = 0; c < 4; c += 2) spectrum2(wav_[c], wav_[c + 1], k * hop_dec, 0, xr(k, c), xi(k, c), xr(k, c + 1), xi(k, c + 1), t);
      spectrum2(wav_[4], nullptr, k * hop_dec, 0, xr(k, 4), xi(k, 4), dump, dump + B_, t);
      // what the network sees of them: log magnitudes at 128 places, and the two frequency coordinates
      float* s = SRC_ + size_t(i) * size_t(F2_) * 5;
      for (int f = 0; f < F2_; ++f) {
        const int a = src_ds_.a[size_t(f)], b = src_ds_.b[size_t(f)];
        const float w = src_ds_.w[size_t(f)];
        for (int c = 0; c < 3; ++c) {
          const float *r = xr(k, c), *q = xi(k, c);
          const float la = std::log(std::max(std::sqrt(r[a] * r[a] + q[a] * q[a]), 1e-5f)), lb = std::log(std::max(std::sqrt(r[b] * r[b] + q[b] * q[b]), 1e-5f));
          s[5 * f + c] = la * (1.f - w) + lb * w;
        }
        s[5 * f + 3] = coord_[2 * f];
        s[5 * f + 4] = coord_[2 * f + 1];
      }
    });
  }

  // ======================= time-frequency blocks =======================
  void spec2d() {
    ThreadPool& pool = *ex_.pool;
    auto A = [&](int k) { return A_.p + size_t(k - q0_) * size_t(F2_) * size_t(C2_); };
    run(lat_, Y_.row(l0_), H_, A(l0_), F2_ * C2_, T2 - l0_);
    pool.parallel(T2 - l0_, [&](int i, int) {
      const int k = l0_ + i;
      for (int f = 0; f < F2_; ++f) {
        float* d = A(k) + f * C2_;
        for (int c = 0; c < C2_; c += 32) {
          __m256 y[4];
          for (int u = 0; u < 4; ++u) y[u] = _mm256_add_ps(_mm256_load_ps(d + c + 8 * u), _mm256_load_ps(src_b_ + c + 8 * u));
          for (int kf = std::max(1 - f, 0); kf < std::min(3, F2_ + 1 - f); ++kf)
            for (int kt = 0; kt < 3; ++kt) {
              const int t = k + kt - 1;
              if (t < q0_ || t >= T2) continue;  // t < q0_ only when q0_ is 0
              const float *s = SRC_ + (size_t(t - q0_) * size_t(F2_) + size_t(f + kf - 1)) * 5, *w = src_w_ + (kf * 3 + kt) * 5 * C2_ + c;
              for (int ch = 0; ch < 5; ++ch) {
                const __m256 v = _mm256_set1_ps(s[ch]);
                for (int u = 0; u < 4; ++u) y[u] = _mm256_fmadd_ps(v, _mm256_load_ps(w + ch * C2_ + 8 * u), y[u]);
              }
            }
          for (int u = 0; u < 4; ++u) _mm256_store_ps(d + c + 8 * u, y[u]);
        }
      }
    });
    for (const Block2& b : spec_) {
      const int rows = T2 - b.out;
      pool.parallel(rows, [&](int i, int) {
        const int k = b.out + i;
        float* d = AN_.p + size_t(i) * size_t(F2_) * size_t(C2_);
        const int t0 = std::max(b.left - k, 0), t1 = std::min(3, T2 - k + b.left);
        for (int f = 0; f < F2_; ++f) {
          const int f0 = std::max(3 - f, 0), f1 = std::min(7, F2_ + 3 - f);
          for (int c = 0; c < C2_; c += 32) {
            __m256 y[4];
            for (int u = 0; u < 4; ++u) y[u] = _mm256_load_ps(b.db + c + 8 * u);
            for (int kt = t0; kt < t1; ++kt) {
              const float* s = A(k + kt - b.left) + (f + f0 - 3) * C2_ + c;
              for (int kf = f0; kf < f1; ++kf, s += C2_) {
                const float* w = b.dw + (kf * 3 + kt) * C2_ + c;
                for (int u = 0; u < 4; ++u) y[u] = _mm256_fmadd_ps(_mm256_load_ps(s + 8 * u), _mm256_load_ps(w + 8 * u), y[u]);
              }
            }
            for (int u = 0; u < 4; ++u) _mm256_store_ps(d + f * C2_ + c + 8 * u, y[u]);
          }
        }
        group_norm(d, b.norm_g, b.norm_s);
      });
      run(b.pw1, AN_.p, C2_, AW_.p, 2 * C2_, rows * F2_);
      glu(AW_.p, AN_.p, rows * F2_, C2_);
      run(b.pw2, AN_.p, C2_, A(b.out), C2_, rows * F2_, A(b.out));
    }
  }
  // group normalisation (8 groups) of one frame [F2][C2]
  void group_norm(float* x, const float* gain, const float* shift) const {
    const int gs = C2_ / kGroups;
    alignas(32) float m[1024], v[1024];
    const int C = C2_;
    auto columns = [&](float* o, const float* mean) {
      for (int c = 0; c < C; c += 8) {
        __m256 s = _mm256_setzero_ps();
        const __m256 mu = mean ? _mm256_load_ps(mean + c) : _mm256_setzero_ps();
        for (int f = 0; f < F2_; ++f) {
          const __m256 d = _mm256_sub_ps(_mm256_load_ps(x + f * C + c), mu);
          s = mean ? _mm256_fmadd_ps(d, d, s) : _mm256_add_ps(s, d);
        }
        _mm256_store_ps(o + c, s);
      }
      for (int g = 0; g < kGroups; ++g) {
        double s = 0;
        for (int c = 0; c < gs; ++c) s += double(o[g * gs + c]);
        for (int c = 0; c < gs; ++c) o[g * gs + c] = float(s / (double(gs) * F2_));
      }
    };
    columns(m, nullptr);
    columns(v, m);
    for (int c = 0; c < C; ++c) {
      v[c] = gain[c] / std::sqrt(v[c] + 1e-5f);
      m[c] = shift[c] - m[c] * v[c];
    }
    for (int f = 0; f < F2_; ++f)
      for (int c = 0; c < C; c += 8)
        _mm256_store_ps(x + f * C + c, _mm256_fmadd_ps(_mm256_load_ps(x + f * C + c), _mm256_load_ps(v + c), _mm256_load_ps(m + c)));
  }

  float* params(int k, int ch) const { return HP_ + (size_t(k - p0_) * kOut + size_t(ch)) * size_t(E_); }
  void heads() {
    const int rows = T2 - p0_;
    run(head1_, Y_.row(p0_), H_, HP_, kOut * E_, rows);
    run(head2_, A_.p + size_t(p0_ - q0_) * size_t(F2_) * size_t(C2_), C2_, H2_, 16, rows * F2_);
    ex_.pool->parallel(rows, [&](int i, int) {
      const float* h = H2_ + size_t(i) * size_t(F2_) * 16;
      for (int e = 0; e < E_; ++e) {
        const float *a = h + head_up_.a[size_t(e)] * 16, *b = h + head_up_.b[size_t(e)] * 16, w = head_up_.w[size_t(e)];
        for (int c = 0; c < kOut; ++c) params(p0_ + i, c)[e] += a[c] * (1.f - w) + b[c] * w;
      }
    });
  }

  // ======================= harmonic envelope =======================
  // Holds back single high-frequency peaks of the harmonic filter at the edges of voiced passages and inside them.
  void stabilise() {
    const int rows = T2 - p0_, W = 2 * E_;
    const __m256 lo = _mm256_set1_ps(-12.f), hi = _mm256_set1_ps(4.5f);
    auto clampk = [&](int k) { return std::min(std::max(k, p0_), T2 - 1); };
    par_range(*ex_.pool, rows, 8, [&](int i0, int i1) {
      for (int i = i0; i < i1; ++i) {
        const float* s = params(p0_ + i, 0);
        float* d = HL_ + size_t(i) * size_t(W);
        for (int e = 0; e < W; e += 8) _mm256_store_ps(d + e, _mm256_min_ps(_mm256_max_ps(_mm256_load_ps(s + e), lo), hi));
      }
    });
    if (T2 < 7) {
      std::memcpy(HS_, HL_, sizeof(float) * size_t(rows) * size_t(W));
      return;
    }
    par_range(*ex_.pool, rows, 8, [&](int i0, int i1) {
      for (int i = i0; i < i1; ++i) {
        const int k = p0_ + i;
        const float* h = HL_ + size_t(i) * size_t(W);
        float* d = HM_ + size_t(i) * size_t(W);
        if (inter2_[size_t(k)]) {
          std::memcpy(d, h, sizeof(float) * size_t(W));
          continue;
        }
        bool any = false;
        for (int j = -6; j <= 6; ++j) any = any || inter2_[size_t(clampk(k + j))];
        for (int e = 0; e < W; ++e) {
          const float w = hf_w_[e % E_];
          float cap = w > 0.5f ? -2.5f : h[e];
          if (any) {
            float m = -12.f;
            for (int j = -6; j <= 6; ++j) {
              const int q = clampk(k + j);
              if (inter2_[size_t(q)]) m = std::max(m, HL_[size_t(q - p0_) * size_t(W) + size_t(e)]);
            }
            cap = m + 0.25f + 1.5f * (1.f - w);
          }
          d[e] = std::min(h[e], cap);
        }
      }
    });
    static const int net[16][2] = {{0, 6}, {2, 3}, {4, 5}, {0, 2}, {1, 4}, {3, 6}, {0, 1}, {2, 5}, {3, 4}, {1, 2}, {4, 6}, {2, 3}, {4, 5}, {1, 2}, {3, 4}, {5, 6}};
    par_range(*ex_.pool, rows, 8, [&](int i0, int i1) {
      for (int i = i0; i < i1; ++i) {
        const int k = p0_ + i;
        const float* r[7];
        for (int j = 0; j < 7; ++j) r[j] = HM_ + size_t(clampk(k + j - 3) - p0_) * size_t(W);
        float* d = HS_ + size_t(i) * size_t(W);
        const __m256 damp = _mm256_set1_ps(damp2_[size_t(k)]), margin = _mm256_set1_ps(0.85f), soft = _mm256_set1_ps(0.3f);
        for (int c = 0; c < 2; ++c)
          for (int e = 0; e < E_; e += 8) {
            __m256 v[7];
            for (int j = 0; j < 7; ++j) v[j] = _mm256_load_ps(r[j] + c * E_ + e);
            const __m256 h = v[3];
            for (const auto& x : net) {
              const __m256 a = v[x[0]], b = v[x[1]];
              v[x[0]] = _mm256_min_ps(a, b);
              v[x[1]] = _mm256_max_ps(a, b);
            }
            const __m256 over = _mm256_max_ps(_mm256_sub_ps(h, _mm256_add_ps(v[3], margin)), _mm256_setzero_ps());
            const __m256 kept = _mm256_mul_ps(soft, simd::tanh(_mm256_div_ps(over, soft)));
            const __m256 w = _mm256_load_ps(hf_w_ + e);
            _mm256_store_ps(d + c * E_ + e, _mm256_fmadd_ps(w, damp, _mm256_fnmadd_ps(w, _mm256_sub_ps(over, kept), h)));
          }
      }
    });
  }

  // ======================= filters =======================
  // one value per band -> one per bin
  void to_bins(const float* band, float* out) const {
    for (int f = 0; f < bins; ++f) out[f] = band[bin_lo_[f]] * bin_wl_[f] + band[bin_lo_[f] + 1] * bin_wh_[f];
  }
  size_t at(int k, int c) const { return (size_t(k - r0_) * 2 + size_t(c)) * size_t(B_); }

  // Applies the filters to the source spectra: SH_ (harmonic part) and SN_ (noise), real parts in channel 0 and
  // imaginary parts in channel 1; MG_ / MP_ keep magnitude and phase of the harmonic filters for the second grid.
  void filters(bool has_bb) {
    const int rows = T2 - r0_;
    run(minph_, HS_ + size_t(r0_ - p0_) * size_t(2 * E_), E_, MP_, B_, 2 * rows);
    ex_.pool->parallel(rows, [&](int i, int tid) {
      const int k = r0_ + i;
      const size_t ks = size_t(k);
      float* t = tmp_[size_t(tid)];
      float *band = t, *l = t + E_ + 16;
      float *lm = l, *re = l + B_, *im = l + 2 * size_t(B_);
      const float bb = has_bb ? bb2_[ks] : 0.f, gs = gsil2_[ks];
      float *hr = SH_ + at(k, 0), *hi = SH_ + at(k, 1), *nr = SN_ + at(k, 0), *ni = SN_ + at(k, 1);
      std::memset(hr, 0, sizeof(float) * 2 * size_t(B_));
      std::memset(nr, 0, sizeof(float) * 2 * size_t(B_));
      // gain of the harmonic part: less above 5 kHz where a weakly voiced passage begins or ends
      const float hb = 0.95f * bound2_[ks];
      for (int c = 0; c < 2; ++c) {
        float *ph = MP_ + at(k, c), *mg = MG_ + at(k, c);
        to_bins(HS_ + size_t(k - p0_) * size_t(2 * E_) + c * E_, lm);
        const float* d = params(k, 2 + c);
        for (int e = 0; e < E_; e += 8) _mm256_storeu_ps(band + e, _mm256_mul_ps(simd::tanh(_mm256_load_ps(d + e)), _mm256_set1_ps(float(kPi))));
        to_bins(band, re);
        for (int f = 0; f < bins; ++f) ph[f] += re[f];
        for (int f = 0; f < bins; ++f) re[f] = (1.f - hb * g_h_[f]) * (1.f - bb) * gs;
        const float *ar = xr(k, c), *ai = xi(k, c);
        for (int f = 0; f < B_; f += 8) {
          const __m256 m = _mm256_mul_ps(simd::exp(_mm256_loadu_ps(lm + f)), _mm256_loadu_ps(re + f));
          const __m256 p = _mm256_loadu_ps(ph + f), fr = _mm256_mul_ps(m, vcos(p)), fi = _mm256_mul_ps(m, simd::sin(p));
          const __m256 x = _mm256_loadu_ps(ar + f), y = _mm256_loadu_ps(ai + f);
          _mm256_storeu_ps(mg + f, m);
          _mm256_storeu_ps(hr + f, _mm256_add_ps(_mm256_loadu_ps(hr + f), _mm256_fnmadd_ps(y, fi, _mm256_mul_ps(x, fr))));
          _mm256_storeu_ps(hi + f, _mm256_add_ps(_mm256_loadu_ps(hi + f), _mm256_fmadd_ps(x, fi, _mm256_mul_ps(y, fr))));
        }
        if (bb == 1.f)  // a filter that is switched off: the phase of a complex zero with the signs of its parts
          for (int f = 0; f < bins; ++f) ph[f] = std::copysign(std::cos(ph[f]) < 0.f ? float(kPi) : 0.f, std::sin(ph[f]));
      }
      for (int c = 0; c < 3; ++c) {
        const float* p = params(k, 4 + 3 * c);
        for (int e = 0; e < E_; ++e) band[e] = std::min(std::max(p[e], -12.f), 4.5f);
        if (c == 0 && bb > 0.f) {  // stationary noise: a smooth slope instead of the formants
          double mean = 0;
          for (int e = 0; e < E_; ++e) mean += double(band[e]) / E_;
          for (int e = 0; e < E_; ++e) band[e] = band[e] * (1.f - bb) + std::min(std::max(float(mean) + pink_[e], -12.f), 4.5f) * bb;
        }
        to_bins(band, lm);
        to_bins(params(k, 5 + 3 * c), re);
        to_bins(params(k, 6 + 3 * c), im);
        if (c == 0 && bb > 0.f)
          for (int f = 0; f < bins; ++f) re[f] = re[f] * (1.f - bb) + bb, im[f] *= 1.f - bb;
        const float *ar = xr(k, 2 + c), *ai = xi(k, 2 + c);
        for (int f = 0; f < bins; f += 8) _mm256_storeu_ps(lm + f, simd::exp(_mm256_loadu_ps(lm + f)));
        for (int f = 0; f < bins; ++f) {
          const float g = lm[f] / std::sqrt(re[f] * re[f] + im[f] * im[f] + 1e-6f), fr = re[f] * g, fi = im[f] * g;
          nr[f] += ar[f] * fr - ai[f] * fi;
          ni[f] += ar[f] * fi + ai[f] * fr;
        }
      }
      // gain of the noise: no buzz below the pitch, less under voiced sounds
      const float p = f02_[ks], v = unit(vuv2_[ks]), ip = 1.f / std::max(p, 1.f);
      const float a1 = unit((p - 250.f) / 80.f) * v, a2 = 0.85f * unit((p - 90.f) / 50.f) * v;
      const float vm = 0.9f * unit((p - 200.f) / 140.f) * unit(v / 0.65f), un = 0.8f * unit(1.f - v / 0.45f);
      float up = 0.f, mid = 0.f;
      for (int f = 0; f < bins; ++f) {
        const float q = freq_[f] * ip;
        const float att = std::max(unit((0.95f - q) / 0.23f) * a1, unit((0.80f - q) / 0.18f) * a2);
        const float g = g_base_[f] * (1.f - vm * g_vb_[f]) * (1.f - att) * (1.f - un * g_ul_[f]) * (1.f - bb) + bb;
        nr[f] *= g;
        ni[f] *= g;
        const float e = nr[f] * nr[f] + ni[f] * ni[f];
        up += e * g_up_[f];
        mid += e * g_mid_[f];
      }
      pow_up_[size_t(i)] = up;
      pow_mid_[size_t(i)] = mid;
    });
    // noise above 12 kHz that exceeds the band below it
    for (int i = 0; i < rows; ++i) {
      const int k = r0_ + i;
      const size_t a = size_t(std::max(i - 1, 0)), b = size_t(i), c = size_t(std::min(i + 1, rows - 1));
      const float up = (pow_up_[a] + pow_up_[b] + pow_up_[c]) / 3.f, budget = 0.9f * (pow_mid_[a] + pow_mid_[b] + pow_mid_[c]) / 3.f;
      const float over = std::max(10.f * std::log10((up + 1e-8f) / (budget + 1e-8f)) - 0.75f, 0.f), knee = std::min(over, 2.f);
      const float amp = std::max(std::exp(-float(std::log(10.0) / 20.0) * (knee * knee / 4.f + (over - knee))), float(std::sqrt(0.1)));
      const float cut = (1.f - amp) * unit(1.f - vuv2_[size_t(k)] / 0.65f) * (1.f - bb2_[size_t(k)]), gs = gsil2_[size_t(k)];
      float *nr = SN_ + at(k, 0), *ni = SN_ + at(k, 1);
      for (int f = 0; f < bins; ++f) {
        const float g = (1.f - cut * g_up_[f]) * gs;
        nr[f] *= g;
        ni[f] *= g;
      }
    }
  }

  // ======================= back to samples =======================
  void synthesis(float* out) {
    const int ka = std::min(k0_, s0_), n = std::max(k1_, s1_) + 1 - ka, L = (win + 15) / 16 * 16, left = (n_fft - win) / 2;
    ex_.pool->parallel(n, [&](int i, int tid) {
      const int k = ka + i;
      float* t = tmp_[size_t(tid)];
      float *zr = t, *zi = t + n_fft + 16, *wk = zi + n_fft + 16, *s = wk + fft_.work_floats();
      std::memset(s, 0, sizeof(float) * 4 * size_t(B_));
      float *mr = s, *mi = s + B_, *hr = s + 2 * size_t(B_), *hi = s + 3 * size_t(B_), *er = s + 4 * size_t(B_), *ei = s + 6 * size_t(B_);
      if (k >= k0_ && k <= k1_) {
        const float *a = SH_ + at(k, 0), *b = SH_ + at(k, 1), *c = SN_ + at(k, 0), *d = SN_ + at(k, 1);
        for (int f = 0; f < bins; ++f) mr[f] = 0.5f * a[f] + c[f], mi[f] = 0.5f * b[f] + d[f];
      }
      if (k >= s0_ && k <= s1_) {
        // the harmonic part once more on frames half a hop earlier, the filters halfway between their neighbours
        spectrum2(wav_[0], wav_[1], k * hop_dec, shift_, er, ei, er + B_, ei + B_, t);
        const int kb = std::min(k, T2 - 1), kp = k >= T2 ? T2 - 1 : std::max(k - 1, 0);
        const __m256 fr = _mm256_set1_ps(frac_);
        for (int c = 0; c < 2; ++c) {
          const float *m0 = MG_ + at(kp, c), *m1 = MG_ + at(kb, c), *p0 = MP_ + at(kp, c), *p1 = MP_ + at(kb, c);
          for (int f = 0; f < B_; f += 8) {
            const __m256 a = _mm256_loadu_ps(m1 + f), q = _mm256_loadu_ps(p1 + f);
            const __m256 m = _mm256_fmadd_ps(fr, _mm256_sub_ps(_mm256_loadu_ps(m0 + f), a), a);
            const __m256 p = _mm256_fmadd_ps(fr, wrap(_mm256_sub_ps(_mm256_loadu_ps(p0 + f), q)), q);
            const __m256 gr = _mm256_mul_ps(m, vcos(p)), gi = _mm256_mul_ps(m, simd::sin(p));
            const __m256 x = _mm256_loadu_ps(er + size_t(c) * size_t(B_) + f), y = _mm256_loadu_ps(ei + size_t(c) * size_t(B_) + f);
            _mm256_storeu_ps(hr + f, _mm256_add_ps(_mm256_loadu_ps(hr + f), _mm256_fnmadd_ps(y, gi, _mm256_mul_ps(x, gr))));
            _mm256_storeu_ps(hi + f, _mm256_add_ps(_mm256_loadu_ps(hi + f), _mm256_fmadd_ps(x, gi, _mm256_mul_ps(y, gr))));
          }
        }
      }
      fft_.join_inverse(mr, mi, hr, hi, zr, zi, wk);
      float *o = frames_ + size_t(i) * 2 * size_t(L), *q = o + L;
      for (int j = 0; j < win; ++j) o[j] = zr[left + j] * hann_[j], q[j] = zi[left + j] * hann_[j];
    });
    const int N = out1_ - out0_;
    std::memset(out, 0, sizeof(float) * size_t(N));
    for (int g = 0; g < 2; ++g) {
      float* acc = g ? wav_[3] : wav_[4];  // no longer needed
      const float* w = g ? olas_ : ola_;
      std::memset(acc, 0, sizeof(float) * size_t(N));
      for (int k = g ? s0_ : k0_; k <= (g ? s1_ : k1_); ++k) {
        const float* s = frames_ + (size_t(k - ka) * 2 + size_t(g)) * size_t(L);
        const int at0 = k * hop_dec - win / 2 - out0_ - (g ? shift_ : 0);
        for (int j = std::max(0, -at0), e = std::min(win, N - at0); j < e; ++j) acc[at0 + j] += s[j];
      }
      const float a = g ? 0.5f : 1.f;
      for (int i = 0; i < N; ++i) out[i] += a * acc[i] * w[i];
    }
    for (int i = 0; i < N; ++i) {
      const float x = out[i], ax = std::fabs(x);
      float y = x;
      if (!soft_limit_) y = std::tanh(x);
      else if (ax > 0.85f) y = std::copysign(0.85f + 0.145f * std::tanh((ax - 0.85f) / 0.145f), x);
      out[i] = y * sils_[out0_ + i];
    }
  }

  // ======================= members =======================
  Arena ar_{size_t(1) << 30, std::getenv("RVCN_NO_HUGEPAGE") == nullptr};
  Exec ex_;
  std::vector<float*> scratch_;
  int wd_ = -1;
  int ref_sr_ = 48000, E_ = 0, F2_ = 0, Z_ = 0, H_ = 0, S_ = 0, P_ = 0, C2_ = 0, n_enc_ = 0, n_dec_ = 0, n_spec_ = 0, B_ = 0;
  float sil_mid_ = -64.f, sil_slope_ = 3.f, sr_gain_ = 1.f, frac_ = 0.5f;
  double top_hz_ = 0;
  bool soft_limit_ = true;
  // plan: output samples [out0_, out1_); frames [k0_, k1_] of the synthesis and [s0_, s1_] of its second grid; r0_ first
  // filter used; p0_ first filter computed; l0_ first 200 Hz feature used; q0_ first source spectrum; n0_ first sample
  int shift_ = 0, T2s_ = 0, out0_ = 0, out1_ = 0, k0_ = 0, k1_ = 0, s0_ = 0, s1_ = 0, r0_ = 0, p0_ = 0, l0_ = 0, q0_ = 0, n0_ = 0;
  std::vector<Block1> enc_, dec_;
  std::vector<Block2> spec_;
  PackedConv down_, upc_, pro0_, pro2_, qp_, op_, lat_, head1_, head2_, minph_;
  float *cn_g_ = nullptr, *cn_s_ = nullptr, *dn_g_ = nullptr, *dn_s_ = nullptr, *in_g_ = nullptr, *in_s_ = nullptr;
  float *emb_ = nullptr, *proto_values_ = nullptr, *proto_keys_ = nullptr, *src_w_ = nullptr, *src_b_ = nullptr;
  const float* protos_ = nullptr;
  // tables
  Resize up_, src_ds_, head_up_;
  Fft fft_;
  int* bin_lo_ = nullptr;
  float *bin_wl_ = nullptr, *bin_wh_ = nullptr, *erb_hz_ = nullptr, *hann_ = nullptr, *ola_ = nullptr, *olas_ = nullptr, *coord_ = nullptr, *hf_w_ = nullptr,
        *pink_ = nullptr, *freq_ = nullptr, *g_h_ = nullptr, *g_base_ = nullptr, *g_vb_ = nullptr, *g_ul_ = nullptr, *g_up_ = nullptr, *g_mid_ = nullptr;
  std::vector<float> phase_w_;
  // activations
  Seq C_, ZC_, PR_, PH_, PX_, X_, Y_, Q_, TB_, N_, W_, G_, A_, AN_, AW_;
  float *SRC_ = nullptr, *XR_ = nullptr, *XI_ = nullptr, *HP_ = nullptr, *H2_ = nullptr, *HL_ = nullptr, *HS_ = nullptr, *HM_ = nullptr, *MP_ = nullptr,
        *MG_ = nullptr, *SH_ = nullptr, *SN_ = nullptr, *frames_ = nullptr;
  std::vector<float> voiced_, gsil_, vgate_, cf0_, weak_, weak5_, inter_, gsil2_, vuv2_, f02_, bound2_, damp2_, bb2_, pow_up_, pow_mid_;
  std::vector<uint8_t> inter2_;
  std::vector<double> turns_;
  float *f0s_ = nullptr, *vgs_ = nullptr, *sils_ = nullptr, *wav_[5] = {};
  std::vector<float*> tmp_;
};

}  // namespace rvcn
