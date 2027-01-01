// rvc-native: random numbers of the pipelines.
#pragma once
#include <cmath>
#include "core.hpp"

namespace rvcn {

// xoshiro256++ and Box-Muller standard-normal generator (no allocation)
struct NormalRng {
  uint64_t s_[4];
  static uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
  void seed(uint64_t seed) {
    for (auto& v : s_) {  // splitmix64
      seed += 0x9E3779B97F4A7C15ull;
      uint64_t z = seed;
      z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
      z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
      v = z ^ (z >> 31);
    }
  }
  uint64_t next() {
    const uint64_t r = rotl(s_[0] + s_[3], 23) + s_[0];
    const uint64_t t = s_[1] << 17;
    s_[2] ^= s_[0];
    s_[3] ^= s_[1];
    s_[1] ^= s_[2];
    s_[0] ^= s_[3];
    s_[2] ^= t;
    s_[3] = rotl(s_[3], 45);
    return r;
  }
  void fill(float* p, size_t n) {  // n rounded up to 8 (buffers have slack)
    alignas(32) float u1[8], u2[8], r[8];
    for (size_t i = 0; i < n; i += 8) {
      for (int k = 0; k < 4; ++k) {
        const uint64_t a = next();
        u1[k] = (float(uint32_t(a >> 40)) + 1.0f) * (1.0f / 16777216.0f);   // (0, 1]
        u2[k] = float(uint32_t(a) >> 8) * (1.0f / 16777216.0f);             // [0, 1)
        r[k] = r[k + 4] = std::sqrt(-2.0f * std::log(u1[k]));
        u2[k + 4] = u2[k] + 0.25f;  // sin(x + pi/2) = cos(x)
      }
      const __m256 ang = _mm256_mul_ps(_mm256_load_ps(u2), _mm256_set1_ps(6.283185307179586f));
      _mm256_storeu_ps(p + i, _mm256_mul_ps(_mm256_load_ps(r), simd::sin(ang)));
    }
  }
};

}  // namespace rvcn
