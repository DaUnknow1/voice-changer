// rvc-native: HuBERT (ContentVec) on an OpenVINO device, in practice the NPU of Intel Core Ultra processors (Windows).
// The network is the dml::Graph of hubert_dml.hpp, translated to OpenVINO IR v11 (XML text + weights) in memory.
// The NPU takes static shapes and computes in fp16, hence:
//   - sequences are [1, C, T, 1] instead of [1, C, 1, T] (the same order in memory): the NPU splits work between its
//     two tiles along the height, and its compiler estimates 3 to 14 % less time this way;
//   - linear layers stay 1x1 convolutions; max / sub / exp / sum / div becomes one SoftMax, normalisations become
//     MVN + scale + shift, GELU the (erf) Gelu operator;
//   - the attention scale is applied to the queries, before the product;
//   - two normalisations get larger input than the original, with the same result: see kGain;
//   - weights are fp16 constants (what the checkpoint holds), biases and normalisation parameters fp32.
// Clean-room.
#pragma once
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include "../dml/hubert_dml.hpp"
#include "openvino_rt.hpp"  // after the engine headers: <windows.h> defines macros that clash with their names

namespace rvcn::ov {

// dml::Graph (one runtime input, one output) -> IR v11.  Throws on every node it has no translation for.
// Every tensor [n, C, 1, W] becomes [n, C, W, 1]; tensors with H > 1 keep their shape.
class GraphIr {
  using X = dml::X;
  using Node = dml::Node;
  using Op = dml::Op;
  using u32 = dml::u32;
  using Dims = std::vector<int64_t>;

 public:
  std::string xml;
  size_t weight_bytes = 0;

  GraphIr(const dml::Graph& g, const X& out) : g_(g), val_(g.nodes.size()), softmax_(g.nodes.size(), -1) {
    std::vector<char> live(g.nodes.size(), 0);
    mark_live(out, live);
    for (size_t i = 0; i < g.nodes.size(); ++i)
      if (live[i]) val_[i] = emit(int(i));
    layer("Result", "opset1", "", {read(out)}, {}, nullptr);
    xml = "<?xml version=\"1.0\"?>\n<net name=\"hubert\" version=\"11\">\n<layers>\n" + layers_ + "</layers>\n<edges>\n" + edges_ + "</edges>\n</net>\n";
    layers_.clear();
    edges_.clear();
  }
  // Writes the weights file image (weight_bytes long).  The graph must still be alive.
  void weights(uint8_t* dst) const {
    std::memset(dst, 0, weight_bytes);
    for (const Const& c : consts_) {
      const float* src = c.src ? c.src : c.own.data();
      if (!c.ints.empty()) std::memcpy(dst + c.offset, c.ints.data(), c.ints.size() * 8);
      else if (c.half) simd::float_to_half(src, reinterpret_cast<uint16_t*>(dst + c.offset), c.n);
      else std::memcpy(dst + c.offset, src, c.n * 4);
    }
  }

 private:
  struct Val { int layer = -1, port = 0; Dims dims; };
  struct Const {
    size_t offset = 0, n = 0;
    bool half = false;
    const float* src = nullptr;  // inside Graph::cdata
    std::vector<float> own;
    Dims ints;
  };
  const dml::Graph& g_;
  std::vector<Val> val_;
  std::vector<int> softmax_;  // node index of a Div -> node whose softmax it is
  std::vector<Const> consts_;
  std::string layers_, edges_;
  Val input_;
  u32 input_index_ = 0;
  int n_ = 0;

  [[noreturn]] static void fail(const std::string& s) { throw std::runtime_error("graph -> OpenVINO IR: " + s); }
  static Dims dims_of(const u32* sz) { return sz[2] == 1 ? Dims{sz[0], sz[1], sz[3], 1} : Dims{sz[0], sz[1], sz[2], sz[3]}; }
  static std::string list(const Dims& d) {
    std::string s;
    for (int64_t v : d) s += (s.empty() ? "" : ",") + std::to_string(v);
    return s;
  }
  static std::string num(float v) {
    char b[32];
    std::snprintf(b, sizeof b, "%.9g", double(v));
    return b;
  }
  const Node* node(const X& x) const { return x.node < 0 ? nullptr : &g_.nodes[size_t(x.node)]; }

  // ---- IR text ----
  static std::string port(int id, const char* prec, const Dims& d) {
    std::string s = "<port id=\"" + std::to_string(id) + "\" precision=\"" + prec + "\">";
    for (int64_t v : d) s += "<dim>" + std::to_string(v) + "</dim>";
    return s + "</port>";
  }
  // prec: element type of the output, null for no output
  Val layer(const char* type, const char* opset, const std::string& data, const std::vector<Val>& in, const Dims& out, const char* prec,
            const char* extra = "") {
    const std::string id = std::to_string(n_);
    layers_ += "<layer id=\"" + id + "\" name=\"" + type + "_" + id + "\" type=\"" + type + "\" version=\"" + opset + "\">";
    if (!data.empty()) layers_ += "<data " + data + "/>";
    layers_ += extra;
    if (!in.empty()) {
      layers_ += "<input>";
      for (size_t i = 0; i < in.size(); ++i) {
        layers_ += port(int(i), "FP32", in[i].dims);  // informative for inputs
        edges_ += "<edge from-layer=\"" + std::to_string(in[i].layer) + "\" from-port=\"" + std::to_string(in[i].port) + "\" to-layer=\"" + id +
                  "\" to-port=\"" + std::to_string(i) + "\"/>\n";
      }
      layers_ += "</input>";
    }
    if (prec) layers_ += "<output>" + port(int(in.size()), prec, out) + "</output>";
    layers_ += "</layer>\n";
    return {n_++, int(in.size()), out};
  }
  Val add_const(Const c, const Dims& d, const char* type, const char* prec, size_t bytes) {
    c.offset = (weight_bytes + 63) / 64 * 64;
    weight_bytes = c.offset + bytes;
    const std::string data = std::string("element_type=\"") + type + "\" shape=\"" + list(d) + "\" offset=\"" + std::to_string(c.offset) + "\" size=\"" +
                             std::to_string(bytes) + "\"";
    consts_.push_back(std::move(c));
    return layer("Const", "opset1", data, {}, d, prec);
  }
  Val ints(const Dims& v) {
    Const c;
    c.ints = v;
    return add_const(std::move(c), {int64_t(v.size())}, "i64", "I64", v.size() * 8);
  }
  Val scalar(float v) {
    Const c;
    c.own = {v};
    c.n = 1;
    return add_const(std::move(c), {1, 1, 1, 1}, "f32", "FP32", 4);
  }
  // big: fp16 in memory (if every value fits), converted to fp32 by a node the plugins fold away
  Val floats(Const c, const Dims& d, bool big) {
    c.n = 1;
    for (int64_t v : d) c.n *= size_t(v);
    const float* p = c.src ? c.src : c.own.data();
    c.half = big;
    for (size_t i = 0; i < c.n && c.half; ++i) c.half = std::fabs(p[i]) <= 65504.f;
    const size_t bytes = c.n * (c.half ? 2 : 4);
    const bool half = c.half;
    const Val v = add_const(std::move(c), d, half ? "f16" : "f32", half ? "FP16" : "FP32", bytes);
    if (!half) return v;
    return layer("Convert", "opset1", "destination_type=\"f32\"", {v}, d, "FP32", "<rt_info><attribute name=\"decompression\" version=\"0\"/></rt_info>");
  }
  const float* constant(const X& x) const {
    if (x.node >= 0 || x.has_st || !(g_.inputs[x.index].owned || g_.inputs[x.index].fixed)) fail("a constant was expected");
    return g_.cdata.data() + g_.inputs[x.index].offset;
  }

  // ---- graph ----
  Val reshape(const Val& v, const Dims& d) { return v.dims == d ? v : layer("Reshape", "opset1", "special_zero=\"false\"", {v, ints(d)}, d, "FP32"); }
  Val read(const X& x) {
    if (x.has_st) fail("strided views are only supported inside a softmax");
    if (x.node >= 0) return reshape(val_[size_t(x.node)], dims_of(x.sz));
    const auto& in = g_.inputs[x.index];
    if (in.owned || in.fixed) {
      Const c;
      c.src = constant(x);
      return floats(std::move(c), dims_of(x.sz), false);
    }
    if (input_.layer < 0) {
      input_ = layer("Parameter", "opset1", "shape=\"" + list(dims_of(in.sz)) + "\" element_type=\"f32\"", {}, dims_of(in.sz), "FP32");
      input_index_ = x.index;
    }
    if (x.index != input_index_) fail("more than one runtime input");
    return reshape(input_, dims_of(x.sz));
  }

  // e / sum(e) with e = exp(s - max(s)), everything over the last axis: the node index of s, or -1
  int softmax_source(const Node& div) const {
    if (div.op != Op::Div) return -1;
    auto last_axis = [](const X& b, const X& full) { return b.has_st && b.st[3] == 0 && b.sz[3] == full.sz[3]; };
    const Node *e = node(div.in[0]), *sum = node(div.in[1]);
    if (!e || e->op != Op::Exp || !sum || sum->op != Op::ReduceSum || sum->in[0].node != div.in[0].node || !last_axis(div.in[1], div.in[0])) return -1;
    const Node* sub = node(e->in[0]);
    if (!sub || sub->op != Op::Sub || sub->in[0].node < 0 || sub->in[0].has_st) return -1;
    const Node* mx = node(sub->in[1]);
    if (!mx || mx->op != Op::ReduceMax || mx->in[0].node != sub->in[0].node || !last_axis(sub->in[1], sub->in[0])) return -1;
    return sub->in[0].node;
  }
  void mark_live(const X& out, std::vector<char>& live) {
    if (out.node < 0) fail("the output is not computed");
    live[size_t(out.node)] = 1;
    for (int i = out.node; i >= 0; --i) {
      if (!live[size_t(i)]) continue;
      const Node& n = g_.nodes[size_t(i)];
      const int s = softmax_[size_t(i)] = softmax_source(n);
      if (s >= 0) {
        live[size_t(s)] = 1;
        continue;
      }
      for (int k = 0; k < n.nin; ++k)
        if (n.in[k].valid && n.in[k].node >= 0) live[size_t(n.in[k].node)] = 1;
    }
  }
  Val emit(int i) {
    const Node& n = g_.nodes[size_t(i)];
    const Dims o = dims_of(n.osz);
    if (softmax_[size_t(i)] >= 0) return layer("SoftMax", "opset8", "axis=\"3\"", {reshape(val_[size_t(softmax_[size_t(i)])], o)}, o, "FP32");
    switch (n.op) {
      case Op::Conv: return conv(n, o);
      case Op::Add: return layer("Add", "opset1", "auto_broadcast=\"numpy\"", {read(n.in[0]), read(n.in[1])}, o, "FP32");
      case Op::Gelu: return layer("Gelu", "opset7", "approximation_mode=\"ERF\"", {read(n.in[0])}, o, "FP32");
      case Op::Gemm: {
        if (n.nin != 2 || n.act != dml::Act::None) fail("unsupported form of Gemm");
        Val a = read(n.in[0]);
        if (n.alpha != 1.f) a = layer("Multiply", "opset1", "auto_broadcast=\"numpy\"", {a, scalar(n.alpha)}, a.dims, "FP32");
        const std::string data = std::string("transpose_a=\"") + (n.ta ? "true" : "false") + "\" transpose_b=\"" + (n.tb ? "true" : "false") + "\"";
        return layer("MatMul", "opset1", data, {a, read(n.in[1])}, o, "FP32");
      }
      case Op::Norm: {
        if (n.osz[2] != 1) fail("unsupported form of normalisation");
        Val x = read(n.in[0]);
        if (n.s != 1.f) x = layer("Multiply", "opset1", "auto_broadcast=\"numpy\"", {x, scalar(n.s)}, x.dims, "FP32");  // HubertOv::scale_norms
        const Val m = layer("MVN", "opset6", "normalize_variance=\"true\" eps=\"" + num(n.eps) + "\" eps_mode=\"inside_sqrt\"",
                            {x, ints({n.axis == 3 ? 2 : int64_t(n.axis)})}, o, "FP32");
        const Val s = layer("Multiply", "opset1", "auto_broadcast=\"numpy\"", {m, read(n.in[1])}, o, "FP32");
        return layer("Add", "opset1", "auto_broadcast=\"numpy\"", {s, read(n.in[2])}, o, "FP32");
      }
      default: fail("operator " + std::to_string(int(n.op)) + " is not supported");
    }
  }
  Val conv(const Node& n, const Dims& o) {
    const X& w = n.in[1];
    if (n.transposed || n.act != dml::Act::None || n.in[0].sz[2] != 1 || w.sz[2] != 1 || n.pad_t || n.pad_b) fail("unsupported form of convolution");
    const int64_t G = n.groups, O = w.sz[0], I = w.sz[1], K = w.sz[3];
    int64_t pl = n.pad_l, pr = n.pad_r, k0 = 0, k1 = K;
    Const c;
    c.src = constant(w);
    if (n.stride == 1 && n.dil == 1) {
      // Taps that only ever meet the zero padding are left out: the positional convolution (128 taps, 64 + 63 zeros)
      // has 2 T - 1 useful ones when T < 64.
      const int64_t T = n.in[0].sz[3], To = n.osz[3];
      k0 = std::max<int64_t>(0, pl - (To - 1));
      k1 = std::min<int64_t>(K, pl + T);
      if (k0 > 0 || k1 < K) {
        for (int64_t r = 0; r < O * I; ++r) c.own.insert(c.own.end(), c.src + r * K + k0, c.src + r * K + k1);
        c.src = nullptr;
        pl -= k0;
        pr = To - 1 + (k1 - k0) - T - pl;
      }
    }
    const Dims wd = G == 1 ? Dims{O, I, k1 - k0, 1} : Dims{G, O / G, I, k1 - k0, 1};
    const Val x = read(n.in[0]), f = floats(std::move(c), wd, true);
    const std::string data = "strides=\"" + list({n.stride, 1}) + "\" dilations=\"" + list({n.dil, 1}) + "\" pads_begin=\"" + list({pl, 0}) +
                             "\" pads_end=\"" + list({pr, 0}) + "\" auto_pad=\"explicit\"";
    Val y = layer(G == 1 ? "Convolution" : "GroupConvolution", "opset1", data, {x, f}, o, "FP32");
    if (n.nin == 3 && n.in[2].valid) y = layer("Add", "opset1", "auto_broadcast=\"numpy\"", {y, read(n.in[2])}, o, "FP32");
    return y;
  }
};

class HubertOv {
 public:
  // The normal range of fp16 ends at 6.1e-5.  Two normalisations work below it: the one after the first convolution
  // (eps 1e-5, and the variance of quiet input) and the one after the last (eps 1e-5, variances from 2.5e-5).
  // Normalising k x with k^2 eps gives the same output, so both get their input times kGain; for the first one the
  // input of the network is scaled instead.  Largest variance seen after scaling: 860 (full-scale square wave).
  static constexpr float kGain = 16.f;

  // cache_dir (UTF-8, may be empty): where OpenVINO keeps the compiled model (190 MB for every window length).
  // Compiling for an NPU 3720 took 7 to 12 s on the development PC.  extra: further compile properties (development).
  HubertOv(std::shared_ptr<Runtime> rt, const pth::Checkpoint& ck, int n_samples, const std::string& cache_dir, const Runtime::Properties& extra = {})
      : rt_(std::move(rt)), device_(feature_device()), samples_(n_samples) {
    const Handle<ov_model> model = read_model(*rt_, ck, n_samples, &T_);
    Runtime::Properties props = {{"PERFORMANCE_HINT", "LATENCY"}};
    props.insert(props.end(), extra.begin(), extra.end());
    if (cache_dir.empty()) {
      compiled_ = rt_->compile(model.get(), device_, props);
    } else {
      Runtime::Properties cached = props;
      cached.emplace_back("CACHE_DIR", cache_dir);
      try {
        compiled_ = rt_->compile(model.get(), device_, cached);
      } catch (const std::exception&) {  // damaged or unwritable cache; a real error comes again
        compiled_ = rt_->compile(model.get(), device_, props);
      }
    }
    rt_->check(rt_->ov_compiled_model_create_infer_request(compiled_.get(), request_.out()), "creating the inference request");
    rt_->check(rt_->ov_infer_request_get_input_tensor(request_.get(), in_.out()), "reading the input tensor");
    rt_->check(rt_->ov_infer_request_get_output_tensor(request_.get(), out_.out()), "reading the output tensor");
    in_p_ = static_cast<float*>(tensor_data(in_, size_t(samples_)));
    out_p_ = static_cast<const float*>(tensor_data(out_, size_t(dml::HubertGraph::kD) * size_t(T_)));
  }
  ~HubertOv() { wait_quietly(); }
  HubertOv(const HubertOv&) = delete;
  HubertOv& operator=(const HubertOv&) = delete;

  int samples() const { return samples_; }
  int frames() const { return T_; }
  const std::string& device() const { return device_; }

  // Copies `samples` floats (16 kHz) and starts the inference.  A result that was not fetched is dropped.
  void begin(const float* wave) {
    wait_quietly();
    for (int i = 0; i < samples_; ++i) in_p_[i] = wave[i] * kGain;
    rt_->check(rt_->ov_infer_request_start_async(request_.get()), "starting the inference");
    running_ = true;
  }
  // Waits for it.  out: [768][T] (every channel's T frames together), like the output of dml::HubertGraph.
  void end(float* out) {
    if (!running_) throw std::runtime_error("OpenVINO: no inference was started");
    running_ = false;
    rt_->check(rt_->ov_infer_request_wait(request_.get()), "the inference");
    std::memcpy(out, out_p_, sizeof(float) * size_t(dml::HubertGraph::kD) * size_t(T_));
  }

  // The network as an OpenVINO model.
  static Handle<ov_model> read_model(const Runtime& rt, const pth::Checkpoint& ck, int n_samples, int* frames) {
    Handle<ov_model> model(rt.ov_model_free);
    Handle<ov_tensor> weights(rt.ov_tensor_free);
    std::string xml;
    {
      dml::Graph g;
      g.cdata.reserve(size_t(95) << 20);  // avoids growing (and copying) a 360 MB vector
      const dml::HubertGraph h(g, ck, n_samples);
      *frames = h.T;
      scale_norms(g);
      GraphIr ir(g, h.out);
      int64_t dim = int64_t(ir.weight_bytes);
      rt.check(rt.ov_tensor_create(OV_U8, ov_shape{1, &dim}, weights.out()), "allocating the weights");
      void* p = nullptr;
      rt.check(rt.ov_tensor_data(weights.get(), &p), "allocating the weights");
      ir.weights(static_cast<uint8_t*>(p));
      xml = std::move(ir.xml);
    }
    rt.check(rt.ov_core_read_model_from_memory_buffer(rt.core(), xml.data(), xml.size(), weights.get(), model.out()), "reading the HuBERT network");
    return model;
  }

 private:
  std::shared_ptr<Runtime> rt_;
  std::string device_;
  int samples_ = 0, T_ = 0;
  bool running_ = false;
  // released in reverse order
  Handle<ov_compiled_model> compiled_;
  Handle<ov_infer_request> request_{rt_->ov_infer_request_free};
  Handle<ov_tensor> in_{rt_->ov_tensor_free}, out_{rt_->ov_tensor_free};
  float* in_p_ = nullptr;
  const float* out_p_ = nullptr;

  void wait_quietly() {
    if (running_) rt_->ov_infer_request_wait(request_.get());
    running_ = false;
  }
  void* tensor_data(const Handle<ov_tensor>& t, size_t floats) const {
    size_t bytes = 0;
    void* p = nullptr;
    rt_->check(rt_->ov_tensor_get_byte_size(t.get(), &bytes), "reading a tensor");
    if (bytes != floats * 4) throw std::runtime_error("OpenVINO: unexpected tensor size");
    rt_->check(rt_->ov_tensor_data(t.get(), &p), "reading a tensor");
    return p;
  }
  // kGain on the side of the graph (the input itself is scaled by begin)
  static void scale_norms(dml::Graph& g) {
    dml::Node* norm[2] = {};
    int found = 0;
    for (dml::Node& n : g.nodes)
      if (n.op == dml::Op::Norm && found < 2) norm[found++] = &n;
    auto source = [&](const dml::Node& n) { return n.in[0].node < 0 ? nullptr : &g.nodes[size_t(n.in[0].node)]; };
    const dml::Node* conv = norm[0] ? source(*norm[0]) : nullptr;
    const dml::Node* last = norm[1] ? source(*norm[1]) : nullptr;
    if (!conv || conv->op != dml::Op::Conv || conv->nin != 2 || conv->in[0].node >= 0 || !last || last->op != dml::Op::Gelu)
      throw std::runtime_error("hubert: unexpected first layers");
    norm[1]->s = kGain;
    for (dml::Node* n : norm) n->eps *= kGain * kGain;
  }
};

}  // namespace rvcn::ov
