// rvc-native: DirectML window backend of the C API, compiled into the library on Windows (RVCN_WITH_DIRECTML).
// DirectML.dll is the one shipped with Windows, loaded at run time (LoadLibrary); nothing else is needed.
//
// Form: one graph for the whole pipeline,
// command list recorded once and replayed by every call, HuBERT linear layers as GEMM, fp32.
// Precision: this form compiles the whole graph in one precision, and whole-graph fp16 is not accurate enough
// (HuBERT / TextEncoder / RMVPE GRU), so RVCN_PRECISION_FP16 also runs fp32 here (said in the description).
// With a feature index (index_path): three graphs (RMVPE + F0 | HuBERT | synthesizer; two for models without F0), the
// HuBERT output is read back, searched on the CPU (include/rvcn/index.hpp) and uploaded to the synthesizer graph:
// two submissions per call, command lists recorded per call.
// The speaker embedding is a constant of the compiled graph: changing the speaker needs a new stream.
//
// Creating a stream: most of the CPU work does not depend on the voice model (reading hubert_base.pt / rmvpe.pt and
// turning them into graph nodes and constants).  The HuBERT and RMVPE parts of the graph (dml::HubertPart /
// RmvpePart) are therefore kept in memory by this library, one of each, keyed by the fingerprint of the file and the
// length, from the first DirectML stream until the process ends (several hundred MiB of main memory each).  The next
// stream with the same key copies them into its graph instead of reading the files again; the compiled graph, and so
// the output and the speed of the conversion, are the same as without the kept parts.
//
// HuBERT on the NPU (rvcn_directml_create_npu): HuBERT is left out of the graph and runs through OpenVINO
// (include/rvcn/ov/), while the CPU estimates the pitch and draws the noise; its output is a runtime input of the one
// graph with the rest, which is recorded once as above.  The index search happens on the CPU before the upload, so it
// needs no graphs of its own, except with RMVPE, whose F0 comes from the GPU: two graphs then (RMVPE + F0 | synthesizer).
// The compiled HuBERT is kept for the next stream like the parts above.
//
// HSVC voice models (include/rvcn/dml/hsvc_dml.hpp): HuBERT and RMVPE as two graphs made from the same kept parts (or HuBERT
// on the NPU), the generator on the CPU with the threads of rvcn_backend_params.
// Clean-room.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <mutex>
#include "rvcn/backend_iface.h"
#include "rvcn/dml/dml_single.hpp"
#include "rvcn/dml/hsvc_dml.hpp"
#include "rvcn/file_id.hpp"
#include "rvcn/hubert.hpp"
#include "rvcn/ov/hubert_ov.hpp"
#include "rvcn/ov/net_ov.hpp"
#include "rvcn/rvcn.h"

namespace {
using namespace rvcn;

// HuBERT on the NPU.  A call that failed between begin and end leaves a request running: begin waits for it.
struct NpuFeatures final : dml::ExternalFeatures {
  std::unique_ptr<ov::HubertOv> net;
  std::vector<float> rest;
  bool running = false;
  bool usable = false;  // the last call succeeded: one that failed (a lost device) is not given to the next stream
  double similarity = 0, ms = 0;  // measured once after compiling: agreement with the CPU, time of one call
  int frames() const override { return net->frames(); }
  void begin(const float* wave) override {
    if (running) {
      running = false;
      try {
        net->end(rest.data());
      } catch (const std::exception&) {
      }
    }
    usable = false;
    net->begin(wave);
    running = true;
  }
  void end(float* features) override {
    running = false;
    net->end(features);
    usable = true;
  }
};

struct DirectmlBackend {
  ThreadPool pool{1};
  std::shared_ptr<NpuFeatures> npu;
  std::unique_ptr<dml::Device> dev;
  std::unique_ptr<dml::DmlSinglePipeline> sp;
  std::unique_ptr<dml::Runner> runner, runner_h, runner_c;  // runner_h / runner_c: index form only
  std::unique_ptr<dml::DmlSingle> be;
  ~DirectmlBackend() {
    be.reset();  // users before what they refer to
    runner_c.reset();
    runner_h.reset();
    runner.reset();
    sp.reset();
    dev.reset();
  }
};

// The graph parts kept between streams (see the head of this file): the most recently used one of each.
struct PartCache {
  std::mutex m;
  std::string hubert_key, rmvpe_key;
  std::shared_ptr<const dml::HubertPart> hubert;
  std::shared_ptr<const dml::RmvpePart> rmvpe;
};
PartCache g_parts;

// The compiled HuBERT of the NPU, kept for the next stream (guarded by g_parts.m).
std::string g_npu_key;
std::shared_ptr<NpuFeatures> g_npu;

template <class F>
int guarded(int code, char* err, size_t errn, F&& f) noexcept {
  try {
    return f();
  } catch (const std::bad_alloc&) {
    std::snprintf(err, errn, "out of memory");
  } catch (const std::exception& e) {
    std::snprintf(err, errn, "%s", e.what());
  } catch (...) {
    std::snprintf(err, errn, "unknown exception");
  }
  return code;
}

// Something like a voice: a gliding tone with harmonics that swells and fades, over a little noise.
std::vector<float> test_voice(int n) {
  std::vector<float> w(static_cast<size_t>(n));
  double phase = 0;
  uint32_t r = 1;
  for (int i = 0; i < n; ++i) {
    const double t = i / 16000.0;
    phase += 2 * 3.14159265358979323846 * (150.0 + 60.0 * std::sin(5.0 * t)) / 16000.0;
    double v = 0;
    for (int h = 1; h <= 12; ++h) v += std::sin(h * phase) / h;
    r = r * 1664525u + 1013904223u;
    w[size_t(i)] = float(0.12 * v * (0.55 + 0.45 * std::sin(11.0 * t)) + 0.004 * (double(r >> 8) / 8388608.0 - 1.0));
  }
  return w;
}

// Mean cosine similarity of the NPU's features to those of the CPU implementation, over the frames of one window.
// fp16 rounding gives a value just below 1; a driver or compiler that gets the model wrong is far from it.
double compare_with_cpu(NpuFeatures& npu, const char* hubert_path, int samples, int threads) {
  const int T = npu.frames();
  const std::vector<float> wave = test_voice(samples);
  std::vector<float> got(size_t(768) * size_t(T));
  npu.begin(wave.data());
  npu.end(got.data());
  ThreadPool pool{std::clamp(threads, 1, 8)};
  pth::Limits opaque;
  opaque.allow_opaque = true;
  pth::Checkpoint ck(hubert_path, opaque);
  HubertOptions o;
  o.samples = samples;
  Hubert cpu(ck, o, pool);
  if (cpu.T != T) throw std::runtime_error("the NPU form of HuBERT has another length");
  cpu.infer(wave.data());
  double sum = 0;
  for (int t = 0; t < T; ++t) {
    double ab = 0, aa = 0, bb = 0;
    for (int c = 0; c < 768; ++c) {
      const double a = got[size_t(c) * size_t(T) + size_t(t)], b = cpu.output()[size_t(t) * 768 + size_t(c)];
      ab += a * b;
      aa += a * a;
      bb += b * b;
    }
    sum += ab / std::sqrt(aa * bb + 1e-30);
  }
  return sum / T;
}

// The folder for compiled models: one of its own, as OpenVINO chooses the names of the files.  Empty: compiles every time.
std::string openvino_cache(const char* cache_dir) {
  if (!cache_dir || !*cache_dir) return {};
  const std::string dir = std::string(cache_dir) + "/openvino";
  std::error_code ec;
  std::filesystem::create_directories(std::filesystem::path(reinterpret_cast<const char8_t*>(dir.c_str())), ec);
  return ec ? std::string() : dir;
}

std::shared_ptr<NpuFeatures> npu_features(const rvcn_backend_params* p, const std::string& openvino_dir) {
  const std::string key = file_fingerprint(p->hubert_path) + "|" + std::to_string(p->window_samples) + "|" + openvino_dir;
  {
    std::lock_guard<std::mutex> lock(g_parts.m);
    if (g_npu && g_npu.use_count() == 1 && g_npu_key == key && g_npu->usable) return g_npu;  // not in use by another stream
    if (g_npu && g_npu.use_count() == 1) g_npu.reset();
  }
  const ov::NpuStatus status = ov::npu_status(openvino_dir);
  if (!status.available) throw std::runtime_error("HuBERT cannot run on the NPU: " + status.reason);
  const std::string cache = openvino_cache(p->cache_dir);
  auto f = std::make_shared<NpuFeatures>();
  {
    pth::Limits opaque;
    opaque.allow_opaque = true;
    pth::Checkpoint ck(p->hubert_path, opaque);
    f->net = std::make_unique<ov::HubertOv>(ov::Runtime::load(openvino_dir), ck, p->window_samples, cache);
  }
  f->rest.resize(size_t(768) * size_t(f->frames()));
  f->similarity = compare_with_cpu(*f, p->hubert_path, p->window_samples, p->threads);
  if (!(f->similarity >= 0.95)) {  // also NaN
    char b[200];
    std::snprintf(b, sizeof b, "HuBERT gives wrong results on the %s (similarity to the CPU %.3f). Update the Intel NPU driver, or run HuBERT on the GPU.",
                  f->net->device().c_str(), f->similarity);
    throw std::runtime_error(b);
  }
  const std::vector<float> wave = test_voice(p->window_samples);
  const double t = dml::qpc_ms();
  for (int i = 0; i < 4; ++i) {
    f->begin(wave.data());
    f->end(f->rest.data());
  }
  f->ms = (dml::qpc_ms() - t) / 4;
  std::lock_guard<std::mutex> lock(g_parts.m);
  g_npu = f;
  g_npu_key = key;
  return f;
}

int d_process(void* self, const float* window, float* out, double* times, char* err, size_t errn) {
  auto* b = static_cast<DirectmlBackend*>(self);
  return guarded(RVCN_ERR_RUNTIME, err, errn, [&] {
    b->sp->process_window(*b->be, window, out);
    b->be->prepare();  // record-once: nothing to do after the first time
    times[0] = times[1] = times[2] = 0;  // one graph: no per-stage times
    if (b->npu) times[0] = b->sp->ms_external;  // with the work of the CPU that runs at the same time
    times[3] = b->sp->index_mode ? b->sp->ms_index : 0;
    return int(RVCN_OK);
  });
}
int d_reset(void* self, char* err, size_t errn) {
  auto* b = static_cast<DirectmlBackend*>(self);
  return guarded(RVCN_ERR_RUNTIME, err, errn, [&] {
    b->be->reset_state();
    return int(RVCN_OK);
  });
}
int d_set_pitch(void* self, float st) {
  static_cast<DirectmlBackend*>(self)->sp->opt.pitch = st;
  return RVCN_OK;
}
int d_set_smoothing(void* self, float amount) {
  static_cast<DirectmlBackend*>(self)->sp->opt.smoothing = amount;
  return RVCN_OK;
}
int d_set_speaker(void* self, int32_t sid, char* err, size_t errn) {
  if (sid == static_cast<DirectmlBackend*>(self)->sp->opt.speaker) return RVCN_OK;
  std::snprintf(err, errn, "directml backend: the speaker is part of the compiled graph; create a new stream to change it");
  return RVCN_ERR_UNSUPPORTED;
}
int d_set_index(void* self, float ratio, float protect) {
  auto* b = static_cast<DirectmlBackend*>(self);
  b->sp->mixer.ratio = ratio;
  b->sp->mixer.protect = protect;
  return RVCN_OK;
}
void d_destroy(void* self) {
  try {
    delete static_cast<DirectmlBackend*>(self);
  } catch (...) {
  }
}

// ---------------------------------------------------------------- HSVC voice models
struct HsvcBackend {
  std::unique_ptr<ThreadPool> pool;
  std::shared_ptr<NpuFeatures> npu;
  std::unique_ptr<dml::Device> dev;
  std::unique_ptr<dml::HsvcDml> run;
  ~HsvcBackend() {
    run.reset();  // users before what they refer to
    dev.reset();
  }
};

int h_process(void* self, const float* window, float* out, double* times, char* err, size_t errn) {
  dml::HsvcDml& r = *static_cast<HsvcBackend*>(self)->run;
  return guarded(RVCN_ERR_RUNTIME, err, errn, [&] {
    r.process_window(window, out);
    times[0] = r.ms_features;  // the F0 is estimated at the same time
    times[1] = 0;
    times[2] = r.ms_synth;
    times[3] = r.ms_index;
    return int(RVCN_OK);
  });
}
int h_reset(void* self, char*, size_t) {
  static_cast<HsvcBackend*>(self)->run->reset();
  return RVCN_OK;
}
int h_resume(void* self, char*, size_t) {
  static_cast<HsvcBackend*>(self)->run->resume();
  return RVCN_OK;
}
int h_skip(void* self, const float* window, double* times, char*, size_t) {
  static_cast<HsvcBackend*>(self)->run->skip(window);
  times[0] = times[1] = times[2] = times[3] = 0;
  return RVCN_OK;
}
int h_set_pitch(void* self, float st) {
  static_cast<HsvcBackend*>(self)->run->opt.pitch = st;
  return RVCN_OK;
}
int h_set_smoothing(void* self, float amount) {
  static_cast<HsvcBackend*>(self)->run->opt.smoothing = amount;
  return RVCN_OK;
}
int h_set_speaker(void* self, int32_t sid, char* err, size_t errn) {
  return guarded(RVCN_ERR_ARG, err, errn, [&] {
    static_cast<HsvcBackend*>(self)->run->voice().set_speaker(sid);
    return int(RVCN_OK);
  });
}
int h_set_index(void* self, float ratio, float protect) {
  IndexMixer& m = static_cast<HsvcBackend*>(self)->run->mixer;
  m.ratio = ratio;
  m.protect = protect;
  return RVCN_OK;
}
void h_destroy(void* self) {
  try {
    delete static_cast<HsvcBackend*>(self);
  } catch (...) {
  }
}

// The kept part of this file and length, or a new one that is kept from now on.
template <class Part, class Make>
std::shared_ptr<const Part> kept_part(std::shared_ptr<const Part>& slot, std::string& slot_key, const std::string& key, Make&& make) {
  {
    std::lock_guard<std::mutex> lock(g_parts.m);
    if (slot && slot_key == key) return slot;
  }
  std::shared_ptr<const Part> p = make();
  std::lock_guard<std::mutex> lock(g_parts.m);
  slot = p;
  slot_key = key;
  return p;
}

int create_hsvc(const rvcn_backend_params* p, const std::string* openvino_dir, rvcn_backend_instance* out) {
  const double t0 = dml::qpc_ms();
  dml::Tune::gemm_hubert = true;
  auto b = std::make_unique<HsvcBackend>();
  PipelineOptions po;
  po.window_samples = p->window_samples;
  po.block_samples = p->block_samples;
  po.skip_head = p->skip_head_frames;
  po.skip_tail = p->skip_tail_frames;
  po.f0_mode = p->f0_mode == RVCN_F0_FULL ? F0Mode::Full : F0Mode::Rolling;
  po.speaker = p->speaker;
  po.pitch = p->pitch_semitones;
  if (p->seed) po.seed = p->seed;
  const std::vector<int> cpus(p->cpus, p->cpus + (p->cpus ? p->n_cpus : 0));
  b->pool = p->spin_us < 0 ? std::make_unique<ThreadPool>(p->threads, cpus) : std::make_unique<ThreadPool>(p->threads, cpus, p->spin_us);
  b->dev = std::make_unique<dml::Device>(std::string(), p->device < 0 ? 0 : p->device);
  {  // what only the other form of HuBERT needs
    std::lock_guard<std::mutex> lock(g_parts.m);
    if (openvino_dir) g_parts.hubert.reset();
    else g_npu.reset();
  }
  std::shared_ptr<const dml::HubertPart> hubert;
  if (openvino_dir)
    b->npu = npu_features(p, *openvino_dir);
  else  // the keys are those of the other voice models
    hubert = kept_part(g_parts.hubert, g_parts.hubert_key, file_fingerprint(p->hubert_path) + "|" + std::to_string(po.window_samples) + "|gemm",
                       [&] { return dml::make_hubert_part(p->hubert_path, po.window_samples, true); });
  int f0_samples = po.window_samples;
  if (po.f0_mode != F0Mode::Full) f0_samples = std::min(f0_samples, 5120 * ((po.block_samples + 800 - 1) / 5120 + 1) - 160);
  const std::string rmvpe_path = p->rmvpe_path ? p->rmvpe_path : "";
  std::shared_ptr<const dml::RmvpePart> rmvpe;
  if (!rmvpe_path.empty() && !AstraTrack::is_file(rmvpe_path))
    rmvpe = kept_part(g_parts.rmvpe, g_parts.rmvpe_key, file_fingerprint(p->rmvpe_path) + "|" + std::to_string(f0_samples),
                      [&] { return dml::make_rmvpe_part(rmvpe_path, f0_samples); });
  b->run = std::make_unique<dml::HsvcDml>(*b->dev, p->synth_path, rmvpe_path, po, hubert, b->npu.get(), rmvpe, f0_samples, *b->pool);
  dml::HsvcDml& r = *b->run;
  if (p->index_path && *p->index_path) {
    auto index = std::make_shared<FeatureIndex>(p->index_path);
    out->index_loaded = 1;
    out->index_vectors = int64_t(index->ntotal);
    out->index_lists = int64_t(index->nlist);
    out->index_bytes = int64_t(index->memory_bytes());
    out->index_load_ms = index->load_ms;
    r.set_index(std::move(index));
    r.mixer.ratio = p->index_ratio;
    r.mixer.protect = p->protect;
    out->index_queries = r.mixer.queries();
  }
  {
    std::vector<float> win(size_t(po.window_samples), 0.f), tmp(size_t(r.voice().out_samples));
    for (int i = 0; i < 2; ++i) r.process_window(win.data(), tmp.data());
    r.reset();
    r.voice().reseed();
  }
  out->sample_rate = r.voice().sr;
  out->out_samples = r.voice().out_samples;
  out->frames = r.T;
  out->has_f0 = 1;
  out->n_speakers = r.voice().n_speakers;
  out->samples_per_frame = r.voice().samples_per_frame;
  out->speaker_needs_rebuild = 0;
  out->build_ms = dml::qpc_ms() - t0;
  char where[64] = "gpu fp32";
  if (b->npu) std::snprintf(where, sizeof where, "%s (%.1f ms, match %.4f)", b->npu->net->device().c_str(), b->npu->ms, b->npu->similarity);
  std::snprintf(out->description, sizeof out->description, "directml (%s) hubert=%s %s synth=hsvc fp32(cpu, threads=%d)%s", b->dev->adapter_name.c_str(), where,
                r.astra ? "astraf0=fp32(cpu)" : "rmvpe=gpu fp32", p->threads, out->index_loaded ? " index=on" : "");
  if (std::getenv("RVCN_BUILD_TRACE"))
    std::fprintf(stderr, "[rvcn build] directml hsvc total %.0f ms | graphs %.0f ms\n", dml::qpc_ms() - t0, r.ms_compile);
  out->process_window = h_process;
  out->reset = h_reset;
  out->resume = h_resume;
  out->skip_window = h_skip;
  out->set_pitch = h_set_pitch;
  out->set_smoothing = h_set_smoothing;
  out->set_speaker = h_set_speaker;
  out->set_index = h_set_index;
  out->destroy = h_destroy;
  out->self = b.release();
  return RVCN_OK;
}

// openvino_dir: null = HuBERT on the GPU
int create(const rvcn_backend_params* p, const std::string* openvino_dir, rvcn_backend_instance* out, char* err, size_t errn) {
  if (!p || !out || p->struct_size != sizeof(rvcn_backend_params)) {
    std::snprintf(err, errn, "rvcn_directml_create: interface mismatch");
    return RVCN_ERR_ARG;
  }
  return guarded(RVCN_ERR_LOAD, err, errn, [&] {
    if (Hsvc::matches(pth::Checkpoint(p->synth_path))) return create_hsvc(p, openvino_dir, out);
    const double t0 = dml::qpc_ms();
    dml::Tune::gemm_hubert = true;
    dml::Tune::gemm_synth = false;
    auto b = std::make_unique<DirectmlBackend>();
    PipelineOptions po;
    po.window_samples = p->window_samples;
    po.block_samples = p->block_samples;
    po.skip_head = p->skip_head_frames;
    po.f0_mode = p->f0_mode == RVCN_F0_FULL ? F0Mode::Full : F0Mode::Rolling;
    po.speaker = p->speaker;
    po.pitch = p->pitch_semitones;
    if (p->seed) po.seed = p->seed;
    // device < 0: the first hardware adapter in DXGI order; otherwise that index among the hardware adapters
    b->dev = std::make_unique<dml::Device>(std::string(), p->device < 0 ? 0 : p->device);
    const double t_dev = dml::qpc_ms();
    const bool with_index = p->index_path && *p->index_path;
    const std::string rmvpe_path = p->rmvpe_path ? p->rmvpe_path : "";
    {  // what only the other form of HuBERT needs
      std::lock_guard<std::mutex> lock(g_parts.m);
      if (openvino_dir) g_parts.hubert.reset();
      else g_npu.reset();
    }
    if (openvino_dir) b->npu = npu_features(p, *openvino_dir);
    const bool split = with_index && (!b->npu || dml::DmlSinglePipeline::external_needs_split(rmvpe_path, with_index));
    std::shared_ptr<FeatureIndex> index;
    if (with_index) index = std::make_shared<FeatureIndex>(p->index_path);
    // graph parts that do not depend on the voice model: from the previous stream when file and length are the same
    const std::string hkey = file_fingerprint(p->hubert_path) + "|" + std::to_string(po.window_samples) + "|gemm";
    int f0_samples = po.window_samples;  // same rule as the pipeline
    if (po.f0_mode != F0Mode::Full) f0_samples = std::min(f0_samples, 5120 * ((po.block_samples + 800 - 1) / 5120 + 1) - 160);
    const std::string rkey = p->rmvpe_path && !AstraTrack::is_file(p->rmvpe_path) ? file_fingerprint(p->rmvpe_path) + "|" + std::to_string(f0_samples) : "";
    dml::GraphParts parts;
    {
      std::lock_guard<std::mutex> lock(g_parts.m);
      if (g_parts.hubert && g_parts.hubert_key == hkey) parts.hubert = g_parts.hubert;
      if (g_parts.rmvpe && !rkey.empty() && g_parts.rmvpe_key == rkey) parts.rmvpe = g_parts.rmvpe;
    }
    const bool kept_hubert = parts.hubert != nullptr, kept_rmvpe = parts.rmvpe != nullptr;
    double ms_hubert_part = 0;
    if (!parts.hubert && !b->npu) {
      const double t = dml::qpc_ms();
      parts.hubert = dml::make_hubert_part(p->hubert_path, po.window_samples, true);
      ms_hubert_part = dml::qpc_ms() - t;
      std::lock_guard<std::mutex> lock(g_parts.m);
      g_parts.hubert = parts.hubert;
      g_parts.hubert_key = hkey;
    }
    b->sp = std::make_unique<dml::DmlSinglePipeline>(p->synth_path, p->hubert_path, rmvpe_path, po, b->pool, false, split, false, nullptr, &parts,
                                                     b->npu ? b->npu->frames() : 0);
    dml::DmlSinglePipeline& sp = *b->sp;
    if (b->npu) sp.set_external(b->npu.get());
    if (auto made = sp.take_rmvpe_part()) {  // the pipeline had to build the RMVPE part (a model with F0): keep it
      std::lock_guard<std::mutex> lock(g_parts.m);
      g_parts.rmvpe = std::move(made);
      g_parts.rmvpe_key = rkey;
    }
    parts = dml::GraphParts();
    if (po.speaker < 0 || po.speaker >= sp.n_speakers) throw std::runtime_error("speaker id out of range for this model");
    const double t_graph = dml::qpc_ms();
    double ms_emit[3] = {0, 0, 0};  // IR -> DirectML operators, per graph (g, g_h, g_c)
    double ms_emit_consts[3] = {0, 0, 0};
    if (!split || sp.has_f0) {
      const double t = dml::qpc_ms();
      dml::Emitted em(b->dev->dml, sp.g, false);
      ms_emit[0] = dml::qpc_ms() - t;
      ms_emit_consts[0] = em.ms_consts;
      b->runner = std::make_unique<dml::Runner>(*b->dev, em);
    }
    if (split) {
      if (!b->npu) {
        const double t = dml::qpc_ms();
        dml::Emitted em(b->dev->dml, sp.g_h, false);
        ms_emit[1] = dml::qpc_ms() - t;
      ms_emit_consts[1] = em.ms_consts;
        b->runner_h = std::make_unique<dml::Runner>(*b->dev, em);
      }
      {
        const double t = dml::qpc_ms();
        dml::Emitted em(b->dev->dml, sp.g_c, false);
        ms_emit[2] = dml::qpc_ms() - t;
      ms_emit_consts[2] = em.ms_consts;
        b->runner_c = std::make_unique<dml::Runner>(*b->dev, em);
      }
    }
    if (with_index) {
      out->index_loaded = 1;
      out->index_vectors = int64_t(index->ntotal);
      out->index_lists = int64_t(index->nlist);
      out->index_bytes = int64_t(index->memory_bytes());
      out->index_load_ms = index->load_ms;
      sp.set_index(std::move(index));
      sp.mixer.ratio = p->index_ratio;
      sp.mixer.protect = p->protect;
      out->index_queries = sp.mixer.queries();
    }
    out->set_index = d_set_index;
    const double t_run = dml::qpc_ms();
    sp.release_graph();
    b->be = std::make_unique<dml::DmlSingle>(*b->dev, b->runner.get(), b->runner_h.get(), b->runner_c.get(), sp, false, split);
    {  // first call the plain way, then (single graph only) record the command list once and replay it from now on
      std::vector<float> win(size_t(po.window_samples), 0.f), tmp(size_t(sp.out_samples));
      sp.process_window(*b->be, win.data(), tmp.data());
      b->be->reset_state();
      if (!split) {
        b->be->prerecord = b->be->record_once = true;
        b->be->prepare();
      }
      for (int i = 0; i < 2; ++i) sp.process_window(*b->be, win.data(), tmp.data());
      b->be->reset_state();
      sp.reseed();
    }
    if (std::getenv("RVCN_BUILD_TRACE")) {
      std::fprintf(stderr, "[rvcn build] directml total %.0f ms | device %.0f | weights+graph: hubert %.0f (part built: %.0f) rmvpe %.0f synth %.0f | index load %.0f | runners %.0f | warm-up (3 runs) %.0f | kept parts used:%s%s\n",
                   dml::qpc_ms() - t0, t_dev - t0, sp.build_ms[0] + ms_hubert_part, ms_hubert_part, sp.build_ms[1], sp.build_ms[2], with_index ? out->index_load_ms : 0.0,
                   t_run - t_graph, dml::qpc_ms() - t_run, kept_hubert ? " hubert" : "", kept_rmvpe && sp.has_f0 ? " rmvpe" : "");
      {
        std::lock_guard<std::mutex> lock(g_parts.m);
        std::fprintf(stderr, "[rvcn build]   graph parts kept in memory: hubert %.0f MiB, rmvpe %.0f MiB\n", g_parts.hubert ? double(g_parts.hubert->bytes()) / 1048576.0 : 0.0,
                     g_parts.rmvpe ? double(g_parts.rmvpe->bytes()) / 1048576.0 : 0.0);
      }
      const char* names[3] = {split ? "rmvpe+f0" : "single", "hubert", "synth"};
      dml::Runner* rs[3] = {b->runner.get(), b->runner_h.get(), b->runner_c.get()};
      for (int i = 0; i < 3; ++i)
        if (rs[i])
          std::fprintf(stderr, "[rvcn build]   graph %-9s emit %.0f (constants %.0f, operators %.0f) compile %.0f init(upload constants) %.0f ms\n", names[i], ms_emit[i],
                       ms_emit_consts[i], ms_emit[i] - ms_emit_consts[i], rs[i]->ms_compile, rs[i]->ms_init);
    }
    out->sample_rate = sp.sr;
    out->out_samples = sp.out_samples;
    out->frames = sp.T;
    out->has_f0 = sp.has_f0 ? 1 : 0;
    out->n_speakers = sp.n_speakers;
    out->samples_per_frame = sp.sr / 100;
    out->speaker_needs_rebuild = 1;
    out->build_ms = dml::qpc_ms() - t0;
    const int n_graphs = (b->runner ? 1 : 0) + (b->runner_h ? 1 : 0) + (b->runner_c ? 1 : 0);
    const std::string form = split ? std::to_string(n_graphs) + "-graph" + (n_graphs > 1 ? "s" : "") + "+cpu-index" : with_index ? "single-graph record-once+cpu-index" : "single-graph record-once";
    char hubert[64] = "gemm-hubert fp32";
    if (b->npu) std::snprintf(hubert, sizeof hubert, "fp32 hubert=%s(%.1f ms, match %.4f)", b->npu->net->device().c_str(), b->npu->ms, b->npu->similarity);
    std::snprintf(out->description, sizeof out->description, "directml (%s) %s %s%s%s", b->dev->adapter_name.c_str(), form.c_str(), hubert,
                  sp.astra ? " astraf0=fp32(cpu)" : "", p->precision == RVCN_PRECISION_FP16 ? " (fp16 requested: not offered by this form, running fp32)" : "");
    out->process_window = d_process;
    out->reset = d_reset;
    out->set_pitch = d_set_pitch;
    out->set_smoothing = d_set_smoothing;
    out->set_speaker = d_set_speaker;
    out->destroy = d_destroy;
    out->self = b.release();
    return int(RVCN_OK);
  });
}

}  // namespace

extern "C" int rvcn_directml_create(const rvcn_backend_params* p, rvcn_backend_instance* out, char* err, size_t errn) {
  return create(p, nullptr, out, err, errn);
}

extern "C" int rvcn_directml_create_npu(const rvcn_backend_params* p, const char* openvino_dir, rvcn_backend_instance* out, char* err, size_t errn) {
  return guarded(RVCN_ERR_LOAD, err, errn, [&] {
    const std::string dir = openvino_dir ? openvino_dir : "";
    return create(p, &dir, out, err, errn);
  });
}

// One entry per hardware adapter, in the order of rvcn_backend_params.device
extern "C" int rvcn_directml_devices(rvcn_device_info* out, int32_t capacity) {
  int n = 0;
  dml::each_adapter([&](int i, IDXGIAdapter1*, const DXGI_ADAPTER_DESC1& d, const char* name) {
    n = i + 1;
    if (i >= capacity) return;
    rvcn_device_info& o = out[i];
    std::memset(&o, 0, sizeof o);
    std::snprintf(o.name, sizeof o.name, "%s", name);
    o.vendor_id = d.VendorId;
    o.device_id = d.DeviceId;
    o.dedicated_bytes = d.DedicatedVideoMemory;
    o.shared_bytes = d.SharedSystemMemory;
  });
  return n;
}

// 1: usable (name), 0: no usable NPU (reason), RVCN_ERR_UNSUPPORTED: no OpenVINO in the folder (reason)
extern "C" int rvcn_directml_npu_status(const char* openvino_dir, std::string& name, std::string& reason) {
  const ov::NpuStatus s = ov::npu_status(openvino_dir ? openvino_dir : "");
  name = s.name;
  reason = s.reason;
  return s.available ? 1 : s.packaged ? 0 : RVCN_ERR_UNSUPPORTED;
}

// The networks of the application on the NPU (rvcn_npu_net_*).  These throw; rvcn_stream.cpp turns that into error codes.
void* rvcn_directml_npu_net_create(const char* xml, size_t xml_size, const void* weights, size_t weights_size, const char* openvino_dir,
                                   const char* cache_dir, int32_t cpu_threads, rvcn_npu_tensor* tensors, int32_t count) {
  const std::string dir = openvino_dir ? openvino_dir : "";
  const std::string device = cpu_threads > 0 ? "CPU" : ov::feature_device();
  const ov::NpuStatus status = ov::npu_status(dir, device);
  if (!status.available) throw std::runtime_error(status.reason);
  std::vector<ov::NetOv::Tensor> t;
  for (int32_t i = 0; i < count; ++i) t.push_back({tensors[i].name, {tensors[i].dims, tensors[i].dims + tensors[i].rank}, tensors[i].is_input != 0});
  auto net = std::make_unique<ov::NetOv>(ov::Runtime::load(dir), xml, xml_size, weights, weights_size, std::move(t), device, cpu_threads, cpu_threads > 0 ? std::string() : openvino_cache(cache_dir));
  for (int32_t i = 0; i < count; ++i) tensors[i].data = net->tensors[size_t(i)].data;
  return net.release();
}
void rvcn_directml_npu_net_run(void* net) { static_cast<ov::NetOv*>(net)->run(); }
void rvcn_directml_npu_net_destroy(void* net) { delete static_cast<ov::NetOv*>(net); }
