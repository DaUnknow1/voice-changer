// rvc-native: the OpenVINO runtime, loaded at run time (Windows only).
// openvino_c.dll (the C API, Apache-2.0) and the DLLs it needs are looked for in one folder; there is no import library
// and no OpenVINO header: the few functions and structs used are declared here (OpenVINO 2026.x C API).
// Once loaded, the runtime of a folder is kept until the process ends: unloading and reloading the device plugins
// (TBB threads, Level Zero driver) buys nothing and is where such libraries tend to crash.
// Clean-room.
#pragma once
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace rvcn::ov {

// ---- the part of the C API that is used ----
struct ov_core;
struct ov_model;
struct ov_compiled_model;
struct ov_infer_request;
struct ov_tensor;
struct ov_shape { int64_t rank; int64_t* dims; };
struct ov_dimension { int64_t min, max; };
struct ov_partial_shape { ov_dimension rank; ov_dimension* dims; };
struct ov_version { const char* build; const char* description; };
struct ov_devices { char** devices; size_t size; };
struct ov_property { const char* key; const void* value; };
enum ov_type : int { OV_F32 = 4, OV_U8 = 16 };  // ov_element_type_e

// X(result, name, parameters); every function returning int returns an ov_status_e (0: success)
#define RVCN_OV_FUNCTIONS(X)                                                                                         \
  X(const char*, ov_get_error_info, (int))                                                                           \
  X(const char*, ov_get_last_err_msg, ())                                                                            \
  X(void, ov_free, (const char*))                                                                                    \
  X(int, ov_get_openvino_version, (ov_version*))                                                                     \
  X(void, ov_version_free, (ov_version*))                                                                            \
  X(int, ov_core_create, (ov_core**))                                                                                \
  X(void, ov_core_free, (ov_core*))                                                                                  \
  X(int, ov_core_get_available_devices, (const ov_core*, ov_devices*))                                               \
  X(void, ov_available_devices_free, (ov_devices*))                                                                  \
  X(int, ov_core_get_property, (const ov_core*, const char*, const char*, char**))                                   \
  X(int, ov_core_read_model_from_memory_buffer, (const ov_core*, const char*, size_t, const ov_tensor*, ov_model**)) \
  X(void, ov_model_free, (ov_model*))                                                                                \
  X(int, ov_model_reshape, (const ov_model*, const char**, const ov_partial_shape*, size_t))                         \
  X(int, ov_core_compile_model_props,                                                                                \
    (const ov_core*, const ov_model*, const char*, size_t, const ov_property*, ov_compiled_model**))                 \
  X(void, ov_compiled_model_free, (ov_compiled_model*))                                                              \
  X(int, ov_compiled_model_create_infer_request, (const ov_compiled_model*, ov_infer_request**))                     \
  X(void, ov_infer_request_free, (ov_infer_request*))                                                                \
  X(int, ov_infer_request_get_input_tensor, (const ov_infer_request*, ov_tensor**))                                  \
  X(int, ov_infer_request_get_output_tensor, (const ov_infer_request*, ov_tensor**))                                 \
  X(int, ov_infer_request_get_tensor, (const ov_infer_request*, const char*, ov_tensor**))                           \
  X(int, ov_infer_request_start_async, (ov_infer_request*))                                                          \
  X(int, ov_infer_request_wait, (ov_infer_request*))                                                                 \
  X(int, ov_tensor_create, (int, ov_shape, ov_tensor**))                                                             \
  X(int, ov_tensor_get_byte_size, (const ov_tensor*, size_t*))                                                       \
  X(int, ov_tensor_data, (const ov_tensor*, void**))                                                                 \
  X(void, ov_tensor_free, (ov_tensor*))

// Owner of a C API object.
template <class T>
class Handle {
 public:
  Handle() = default;
  explicit Handle(void(__cdecl* free)(T*)) : free_(free) {}
  ~Handle() { reset(); }
  Handle(const Handle&) = delete;
  Handle& operator=(const Handle&) = delete;
  Handle(Handle&& o) noexcept : p_(std::exchange(o.p_, nullptr)), free_(o.free_) {}
  Handle& operator=(Handle&& o) noexcept {
    if (this != &o) {
      reset();
      p_ = std::exchange(o.p_, nullptr);
      free_ = o.free_;
    }
    return *this;
  }
  void reset() {
    if (p_) free_(std::exchange(p_, nullptr));
  }
  T* get() const { return p_; }
  T** out() { return &p_; }  // for the functions that create one

 private:
  T* p_ = nullptr;
  void(__cdecl* free_)(T*) = nullptr;
};

inline std::wstring widen(const std::string& s) {
  if (s.empty()) return {};
  const int n = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s.data(), int(s.size()), nullptr, 0);
  if (n <= 0) throw std::runtime_error("OpenVINO: the path is not valid UTF-8");
  std::wstring w(size_t(n), L'\0');
  MultiByteToWideChar(CP_UTF8, 0, s.data(), int(s.size()), w.data(), n);
  return w;
}
inline std::string narrow(const std::wstring& w) {
  if (w.empty()) return {};
  const int n = WideCharToMultiByte(CP_UTF8, 0, w.data(), int(w.size()), nullptr, 0, nullptr, nullptr);
  std::string s(size_t(n), '\0');
  WideCharToMultiByte(CP_UTF8, 0, w.data(), int(w.size()), s.data(), n, nullptr, nullptr);
  return s;
}
inline std::string windows_error(DWORD code) {
  wchar_t* text = nullptr;
  const DWORD n = FormatMessageW(FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS, nullptr,
                                 code, MAKELANGID(LANG_ENGLISH, SUBLANG_ENGLISH_US), reinterpret_cast<wchar_t*>(&text), 0, nullptr);
  std::wstring w(text ? text : L"", n);
  LocalFree(text);
  while (!w.empty() && (w.back() == L'\n' || w.back() == L'\r' || w.back() == L' ' || w.back() == L'.')) w.pop_back();
  return (w.empty() ? std::string("Windows error") : narrow(w)) + " (" + std::to_string(code) + ")";
}

// The folder of openvino_c.dll as an absolute path; empty `dir`: "openvino" next to the running executable.
inline std::wstring runtime_folder(const std::string& dir) {
  std::wstring w = widen(dir);
  if (w.empty()) {
    w.resize(MAX_PATH);
    for (;;) {
      const DWORD n = GetModuleFileNameW(nullptr, w.data(), DWORD(w.size()));
      if (n == 0) throw std::runtime_error("OpenVINO: the folder of the executable is unknown");
      if (n < w.size()) {
        w.resize(n);
        break;
      }
      w.resize(w.size() * 2);
    }
    w.resize(w.find_last_of(L"\\/") + 1);
    return w + L"openvino";
  }
  const DWORD n = GetFullPathNameW(w.c_str(), 0, nullptr, nullptr);
  std::wstring full(n, L'\0');
  full.resize(GetFullPathNameW(w.c_str(), n, full.data(), nullptr));
  while (full.size() > 3 && (full.back() == L'\\' || full.back() == L'/')) full.pop_back();
  return full;
}
inline bool runtime_packaged(const std::wstring& folder) {
  const DWORD a = GetFileAttributesW((folder + L"\\openvino_c.dll").c_str());
  return a != INVALID_FILE_ATTRIBUTES && !(a & FILE_ATTRIBUTE_DIRECTORY);
}

// The device the feature model runs on: "NPU", or RVCN_OV_DEVICE (development: "CPU" with the CPU plugin in the folder).
inline std::string feature_device() {
  const char* e = std::getenv("RVCN_OV_DEVICE");
  return e && *e ? e : "NPU";
}

class Runtime {
 public:
#define RVCN_OV_DECLARE(ret, name, args) ret(__cdecl* name) args = nullptr;
  RVCN_OV_FUNCTIONS(RVCN_OV_DECLARE)
#undef RVCN_OV_DECLARE

  // Throws std::runtime_error.  The second call for the same folder returns the same object.
  static std::shared_ptr<Runtime> load(const std::string& dir) {
    static std::mutex m;
    static auto& loaded = *new std::map<std::wstring, std::shared_ptr<Runtime>>;  // never destroyed, see above
    const std::wstring folder = runtime_folder(dir);
    std::lock_guard<std::mutex> lock(m);
    std::shared_ptr<Runtime>& r = loaded[folder];
    if (!r) r = std::shared_ptr<Runtime>(new Runtime(folder));
    return r;
  }
  Runtime(const Runtime&) = delete;
  Runtime& operator=(const Runtime&) = delete;

  ov_core* core() const { return core_.get(); }
  std::vector<std::string> devices() const {
    ov_devices d{};
    check(ov_core_get_available_devices(core(), &d), "listing the devices");
    std::vector<std::string> v;
    for (size_t i = 0; i < d.size; ++i) v.emplace_back(d.devices[i]);
    ov_available_devices_free(&d);
    return v;
  }
  std::string property(const std::string& device, const char* key) const {
    char* p = nullptr;
    check(ov_core_get_property(core(), device.c_str(), key, &p), (device + " property " + key).c_str());
    std::string s = p ? p : "";
    ov_free(p);
    return s;
  }
  std::string version() const {
    ov_version v{};
    check(ov_get_openvino_version(&v), "reading the version");
    std::string s = v.build ? v.build : "";
    ov_version_free(&v);
    return s;
  }
  void check(int status, const char* what) const {
    if (status == 0) return;
    const char* info = ov_get_error_info(status);
    const char* msg = ov_get_last_err_msg();  // a copy the API gives no way to release in every version; errors are rare
    std::string s = std::string("OpenVINO: ") + what + " failed: " + (info ? info : "") + " (" + std::to_string(status) + ")";
    if (msg && *msg) s += std::string(": ") + msg;
    for (char& c : s)
      if (c == '\n' || c == '\r') c = ' ';
    while (s.back() == ' ') s.pop_back();
    throw std::runtime_error(s);
  }

  using Properties = std::vector<std::pair<std::string, std::string>>;
  Handle<ov_compiled_model> compile(const ov_model* model, const std::string& device, const Properties& props) const {
    std::vector<ov_property> p;
    for (const auto& [k, v] : props) p.push_back({k.c_str(), v.c_str()});
    Handle<ov_compiled_model> c(ov_compiled_model_free);
    check(ov_core_compile_model_props(core(), model, device.c_str(), p.size(), p.data(), c.out()), ("compiling the model for " + device).c_str());
    return c;
  }
  // The same, keeping the result in the folder cache_dir (UTF-8, may be empty: not kept).
  Handle<ov_compiled_model> compile_cached(const ov_model* model, const std::string& device, const Properties& props, const std::string& cache_dir) const {
    if (!cache_dir.empty()) {
      Properties cached = props;
      cached.emplace_back("CACHE_DIR", cache_dir);
      try {
        return compile(model, device, cached);
      } catch (const std::exception&) {  // damaged or unwritable cache; a real error comes again
      }
    }
    return compile(model, device, props);
  }

 private:
  Handle<ov_core> core_;

  explicit Runtime(const std::wstring& folder) {
    const std::wstring path = folder + L"\\openvino_c.dll";
    if (!runtime_packaged(folder)) throw std::runtime_error("OpenVINO: " + narrow(path) + " not found");
    DWORD mode = 0;
    SetThreadErrorMode(SEM_FAILCRITICALERRORS, &mode);  // no message boxes
    // the altered search path makes the folder of the DLL (not that of the executable) the place of the DLLs it imports
    const HMODULE h = LoadLibraryExW(path.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
    const DWORD e = h ? 0 : GetLastError();
    SetThreadErrorMode(mode, nullptr);
    if (!h)
      throw std::runtime_error("OpenVINO: " + narrow(path) + " could not be loaded: " + windows_error(e) +
                               (e != ERROR_MOD_NOT_FOUND ? ""
                                                         : ". A DLL it needs is missing, most likely the Microsoft Visual C++ 2015-2022 Redistributable (x64), "
                                                           "14.42 or later: https://aka.ms/vs/17/release/vc_redist.x64.exe"));
#define RVCN_OV_RESOLVE(ret, name, args)                                                           \
  name = reinterpret_cast<ret(__cdecl*) args>(reinterpret_cast<void*>(GetProcAddress(h, #name))); \
  if (!name) throw std::runtime_error("OpenVINO: openvino_c.dll has no function " #name " (another version?)");
    RVCN_OV_FUNCTIONS(RVCN_OV_RESOLVE)
#undef RVCN_OV_RESOLVE
    core_ = Handle<ov_core>(ov_core_free);
    check(ov_core_create(core_.out()), "starting the runtime");
  }
};

struct NpuStatus {
  bool packaged = false;   // the folder holds an OpenVINO runtime
  bool available = false;  // and the device can be used
  std::string name, reason;
};

// Never throws.  Loads the runtime and the device plugin (some 100 ms the first time).
inline NpuStatus npu_status(const std::string& dir) {
  NpuStatus s;
  try {
    const std::wstring folder = runtime_folder(dir);
    s.packaged = runtime_packaged(folder);
    if (!s.packaged) {
      s.reason = "The OpenVINO runtime is not part of this package (" + narrow(folder) + "\\openvino_c.dll not found)";
      return s;
    }
    const auto rt = Runtime::load(dir);
    const std::string dev = feature_device();
    // Without the driver the device list is simply empty; with an old one the plugin may throw instead.
    std::string why;
    try {
      for (const std::string& d : rt->devices()) {
        if (d != dev && d.rfind(dev + ".", 0) != 0) continue;
        s.name = rt->property(dev, "FULL_DEVICE_NAME");
        while (!s.name.empty() && s.name.back() == ' ') s.name.pop_back();
        s.available = true;
        return s;
      }
      rt->property(dev, "AVAILABLE_DEVICES");  // the list hides a plugin that does not start; this throws the reason
    } catch (const std::exception& e) {
      why = std::string(" [") + e.what() + "]";
    }
    s.reason = (dev == "NPU" ? "No usable Intel NPU was found. If this PC has one (Intel Core Ultra), install or update the Intel NPU driver, then restart this app"
                             : "OpenVINO cannot use the device " + dev) + why;
  } catch (const std::exception& e) {
    s.reason = e.what();
  } catch (...) {
    s.reason = "OpenVINO: unknown error";
  }
  return s;
}

}  // namespace rvcn::ov
