// rvc-native: HSVC voice models on the DirectML backend: HuBERT and RMVPE on the GPU (HuBERT also on the NPU), the
// generator on the CPU (hsvc.hpp, hsvc_voice.hpp).
//   submit the GPU work of this window -> AstraF0 on the CPU meanwhile -> wait, read features and salience
//   -> index mix (CPU) -> generator (CPU)
// The graphs hold nothing of the voice model; they are made from the parts the backend keeps between streams, and their
// command lists are recorded once.  The speaker can be changed while the stream runs.
// Clean-room.
#pragma once
#include <memory>
#include <vector>
// order matters: see dml_single.hpp
#include "rvcn/dml/pipeline_dml.hpp"

#include "rvcn/dml/dml_backend.hpp"

namespace rvcn::dml {

class HsvcDml {
 public:
  PipelineOptions opt;
  int T = 0, hubert_frames = 0, f0_samples = 0, f0_frames = 0;
  bool astra = false;
  IndexMixer mixer;
  double ms_features = 0, ms_synth = 0, ms_index = 0;  // last call: HuBERT and F0 (at the same time), generator, index
  double ms_compile = 0;

  // hubert: null with `external`, which then gives the features.  rmvpe: null with AstraF0.
  HsvcDml(Device& dev, const std::string& synth_path, const std::string& rmvpe_path, const PipelineOptions& o, std::shared_ptr<const HubertPart> hubert,
          ExternalFeatures* external, std::shared_ptr<const RmvpePart> rmvpe, int f0_len, ThreadPool& pool)
      : opt(o), dv_(dev), ext_(external) {
    T = o.window_samples / 160;
    if (o.window_samples < 1600 || o.block_samples < 160 || o.block_samples > o.window_samples || o.skip_head < 0 || o.skip_head >= T)
      throw std::runtime_error("pipeline: invalid window / block / skip_head");
    {
      pth::Checkpoint ck(synth_path);
      voice_ = std::make_unique<HsvcVoice>(ck, Pipeline::hsvc_options(o), pool);
    }
    hubert_frames = ext_ ? ext_->frames() : hubert->hubert_frames;
    if (rmvpe_path.empty()) throw std::runtime_error("this model uses F0: an AstraF0 or RMVPE model (astraf0.pt / rmvpe.pt) is required");
    astra = AstraTrack::is_file(rmvpe_path);
    if (astra) {
      track_ = std::make_unique<AstraTrack>(rmvpe_path, o, T, pool);
      f0_samples = track_->samples;
      f0_frames = track_->frames;
      fresh_ = track_->fresh;
    } else {
      f0_samples = f0_len;
      mel_ = std::make_unique<Rmvpe>(Rmvpe::MelOnly{}, f0_samples, pool);
      f0_frames = mel_->frames;
      fresh_ = f0_frames - 4;
    }
    if (o.f0_mode == F0Mode::Rolling ? fresh_ < 1 || fresh_ > HsvcVoice::kCache : f0_frames < T) throw std::runtime_error("pipeline: invalid F0 geometry");
    if (!ext_) rh_ = compile(hubert->g, hubert->phone);
    if (!astra) rr_ = compile(rmvpe->g, rmvpe->sal);
    for (Runner* r : {rh_.get(), rr_.get()})
      if (r) {
        r->record();
        dv_.finish();
      }
    raw_.resize(std::max(size_t(768) * size_t(ext_ ? hubert_frames : T), rr_ ? size_t(rr_->out_elems()) : 0));
    feats_.resize(size_t(768) * size_t(hubert_frames));
    f0_.resize(size_t(f0_frames));
    conf_.resize(size_t(f0_frames));
  }
  ~HsvcDml() { dv_.drop_pending(); }
  HsvcDml(const HsvcDml&) = delete;
  HsvcDml& operator=(const HsvcDml&) = delete;

  HsvcVoice& voice() { return *voice_; }
  void set_index(std::shared_ptr<FeatureIndex> ix) {
    mixer.index = std::move(ix);
    voice_->prepare_index(mixer, hubert_frames);
  }
  void reset() {
    if (track_) track_->reset();
    voice_->reset();
    mixer.reset_voicing();
  }
  void resume() {
    voice_->resume();
    mixer.reset_voicing();
  }
  // a window that is not converted: AstraF0 keeps audio of its own
  void skip(const float* window) {
    if (track_) track_->feed(window);
  }

  void process_window(const float* window, float* out) {
    const double t0 = qpc_ms();
    if (ext_) ext_->begin(window);
    if (rh_) rh_->set_input(0, window);
    if (rr_) {
      mel_->compute_mel(window + (opt.window_samples - f0_samples));
      rr_->set_input(0, mel_->mel());
    }
    const bool gpu = rh_ || rr_;
    const UINT64 fence = gpu ? dv_.execute_pending(true) : 0;
    if (track_) {
      track_->infer(window, f0_.data(), conf_.data());
      for (float& c : conf_) c = HsvcVoice::astra_confidence(c);
    }
    if (gpu) dv_.wait(fence);
    if (rr_) {
      rr_->get_output(raw_.data());
      for (int t = 0; t < f0_frames; ++t) {
        const float* s = raw_.data() + size_t(t) * 360;
        f0_[size_t(t)] = Rmvpe::decode(s);
        conf_[size_t(t)] = *std::max_element(s, s + 360);
      }
    }
    // channels first -> [frame][768]; the graph gives every frame twice
    const size_t width = size_t(ext_ ? hubert_frames : T), every = ext_ ? 1 : 2;
    if (ext_) ext_->end(raw_.data());
    else rh_->get_output(raw_.data());
    for (size_t c = 0; c < 768; ++c)
      for (size_t k = 0; k < size_t(hubert_frames); ++k) feats_[k * 768 + c] = raw_[c * width + k * every];
    if (mixer.index) mixer.set_voicing(f0_.data(), f0_frames, opt.f0_mode == F0Mode::Rolling ? opt.block_samples / 160 : 0, fresh_);
    Pipeline::smooth_f0(f0_.data(), f0_frames, opt.smoothing);
    voice_->set_pitch(f0_.data(), conf_.data(), f0_frames, fresh_);
    const double t1 = qpc_ms();
    if (mixer.active()) voice_->mix_index(mixer, feats_.data(), hubert_frames);
    const double t2 = qpc_ms();
    voice_->opt.pitch = opt.pitch;
    voice_->infer(window, feats_.data(), hubert_frames, out);
    ms_features = t1 - t0;
    ms_index = t2 - t1;
    ms_synth = qpc_ms() - t2;
  }

 private:
  std::unique_ptr<Runner> compile(const Graph& part, X result) {
    Graph g;
    const Graph::Offsets at = g.append(part);
    g.output(at.map(result));
    const double t = qpc_ms();
    Emitted em(dv_.dml, g, false);
    auto r = std::make_unique<Runner>(dv_, em);
    ms_compile += qpc_ms() - t;
    return r;
  }

  Device& dv_;
  ExternalFeatures* ext_;
  std::unique_ptr<HsvcVoice> voice_;
  std::unique_ptr<AstraTrack> track_;
  std::unique_ptr<Rmvpe> mel_;
  std::unique_ptr<Runner> rh_, rr_;
  int fresh_ = 0;
  std::vector<float> raw_, feats_, conf_;
  std::vector<double> f0_;
};

}  // namespace rvcn::dml
