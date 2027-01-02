// rvc-native: a small network of the application (its noise removal) on the same OpenVINO device as HuBERT, or on
// the CPU (Windows).
// The application brings the network as OpenVINO IR with free dimensions and says how large each named input is.  It
// reads and writes the tensors in place, and every call computes all outputs from all inputs: what the network remembers
// has to be among them.
// Clean-room.
#pragma once
#include <cstring>
#include <memory>
#include <string>
#include <vector>
#include "openvino_rt.hpp"

namespace rvcn::ov {

class NetOv {
 public:
  struct Tensor {
    std::string name;
    std::vector<int64_t> dims;
    bool input = false;
    float* data = nullptr;  // set by NetOv, valid as long as it
  };
  std::vector<Tensor> tensors;

  NetOv(std::shared_ptr<Runtime> rt, const char* xml, size_t xml_size, const void* weights, size_t weights_size, std::vector<Tensor> t,
        const std::string& device, int cpu_threads, const std::string& cache_dir)
      : tensors(std::move(t)), rt_(std::move(rt)) {
    Handle<ov_model> model(rt_->ov_model_free);
    {
      Handle<ov_tensor> w(rt_->ov_tensor_free);
      int64_t dim = int64_t(weights_size);
      void* p = nullptr;
      rt_->check(rt_->ov_tensor_create(OV_U8, ov_shape{1, &dim}, w.out()), "allocating the weights");
      rt_->check(rt_->ov_tensor_data(w.get(), &p), "allocating the weights");
      std::memcpy(p, weights, weights_size);
      rt_->check(rt_->ov_core_read_model_from_memory_buffer(rt_->core(), xml, xml_size, w.get(), model.out()), "reading the network");
    }
    std::vector<std::vector<ov_dimension>> dims;
    std::vector<const char*> names;
    for (const Tensor& x : tensors) {
      if (!x.input) continue;
      names.push_back(x.name.c_str());
      dims.emplace_back();
      for (int64_t d : x.dims) dims.back().push_back({d, d});
    }
    std::vector<ov_partial_shape> shapes;
    for (auto& d : dims) shapes.push_back({{int64_t(d.size()), int64_t(d.size())}, d.data()});
    rt_->check(rt_->ov_model_reshape(model.get(), names.data(), shapes.data(), names.size()), "setting the size of the network");
    Runtime::Properties props{{"PERFORMANCE_HINT", "LATENCY"}};
    if (cpu_threads > 0) props.emplace_back("INFERENCE_NUM_THREADS", std::to_string(cpu_threads));
    compiled_ = rt_->compile_cached(model.get(), device, props, cache_dir);
    rt_->check(rt_->ov_compiled_model_create_infer_request(compiled_.get(), request_.out()), "creating the inference request");
    for (Tensor& x : tensors) {
      Handle<ov_tensor> h(rt_->ov_tensor_free);
      size_t bytes = 0, want = sizeof(float);
      for (int64_t d : x.dims) want *= size_t(d);
      rt_->check(rt_->ov_infer_request_get_tensor(request_.get(), x.name.c_str(), h.out()), ("finding the tensor " + x.name).c_str());
      rt_->check(rt_->ov_tensor_get_byte_size(h.get(), &bytes), "reading a tensor");
      if (bytes != want) throw std::runtime_error("OpenVINO: the tensor " + x.name + " has an unexpected size");
      void* p = nullptr;
      rt_->check(rt_->ov_tensor_data(h.get(), &p), "reading a tensor");
      x.data = static_cast<float*>(p);
      if (x.input) std::memset(p, 0, bytes);
      held_.push_back(std::move(h));
    }
  }
  NetOv(const NetOv&) = delete;
  NetOv& operator=(const NetOv&) = delete;

  void run() {
    rt_->check(rt_->ov_infer_request_start_async(request_.get()), "starting the inference");
    rt_->check(rt_->ov_infer_request_wait(request_.get()), "the inference");
  }

 private:
  std::shared_ptr<Runtime> rt_;
  // released in reverse order
  Handle<ov_compiled_model> compiled_;
  Handle<ov_infer_request> request_{rt_->ov_infer_request_free};
  std::vector<Handle<ov_tensor>> held_;
};

}  // namespace rvcn::ov
