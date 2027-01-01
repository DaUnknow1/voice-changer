// rvc-native: single-precision FFT of any length on split real / imaginary arrays (HSVC generator and its controls).
// Powers of two: Stockham radix-2.  Other lengths (the 44.1 / 40 / 32 kHz spectra of HSVC): Bluestein's chirp-z form on
// top of it.  Twiddles are computed in double precision.  Written for this project (no third-party FFT).
#pragma once
#include <cmath>
#include <utility>
#include <vector>
#include "core.hpp"

namespace rvcn {

class Fft {
 public:
  static constexpr double kPi = 3.14159265358979323846;
  int n = 0;

  void build(int len) {
    if (len < 2) throw std::runtime_error("fft: invalid length");
    n = len;
    m_ = 1;
    if ((n & (n - 1)) == 0) {
      m_ = n;
    } else {
      while (m_ < 2 * n - 1) m_ *= 2;
    }
    twr_.resize(size_t(m_ / 2));
    twi_.resize(size_t(m_ / 2));
    for (int k = 0; k < m_ / 2; ++k) {
      twr_[size_t(k)] = float(std::cos(2.0 * kPi * k / m_));
      twi_[size_t(k)] = float(-std::sin(2.0 * kPi * k / m_));
    }
    if (m_ == n) return;
    cr_.resize(size_t(n));
    ci_.resize(size_t(n));
    br_.assign(size_t(m_), 0.f);
    bi_.assign(size_t(m_), 0.f);
    for (int k = 0; k < n; ++k) {
      const double a = kPi * double((int64_t(k) * k) % (2 * int64_t(n))) / n;
      cr_[size_t(k)] = float(std::cos(a));
      ci_[size_t(k)] = float(-std::sin(a));
      const int r = k ? m_ - k : 0;
      br_[size_t(k)] = br_[size_t(r)] = float(std::cos(a) / m_);
      bi_[size_t(k)] = bi_[size_t(r)] = float(std::sin(a) / m_);
    }
    std::vector<float> w(size_t(2 * m_));
    pow2(br_.data(), bi_.data(), w.data());
  }
  size_t work_floats() const { return size_t(m_) * (m_ == n ? 2 : 4); }

  // X[k] = sum x[j] e^{-2 pi i j k / n}, in place.  The inverse (without the factor 1/n) is the same call with re and im swapped.
  void run(float* re, float* im, float* work) const {
    if (m_ == n) return pow2(re, im, work);
    float *ar = work + 2 * size_t(m_), *ai = ar + m_;
    for (int k = 0; k < n; ++k) {
      ar[k] = re[k] * cr_[size_t(k)] - im[k] * ci_[size_t(k)];
      ai[k] = re[k] * ci_[size_t(k)] + im[k] * cr_[size_t(k)];
    }
    std::memset(ar + n, 0, sizeof(float) * size_t(m_ - n));
    std::memset(ai + n, 0, sizeof(float) * size_t(m_ - n));
    pow2(ar, ai, work);
    for (int k = 0; k < m_; ++k) {
      const float r = ar[k] * br_[size_t(k)] - ai[k] * bi_[size_t(k)], i = ar[k] * bi_[size_t(k)] + ai[k] * br_[size_t(k)];
      ar[k] = r;
      ai[k] = i;
    }
    pow2(ai, ar, work);
    for (int k = 0; k < n; ++k) {
      re[k] = ar[k] * cr_[size_t(k)] - ai[k] * ci_[size_t(k)];
      im[k] = ar[k] * ci_[size_t(k)] + ai[k] * cr_[size_t(k)];
    }
  }

  // Spectra of two real signals at once: z = a + i b has been transformed in place; bins 0 .. n/2 of both are written.
  void split(const float* zr, const float* zi, float* ar, float* ai, float* br, float* bi) const {
    for (int k = 0; k <= n / 2; ++k) {
      const int j = k ? n - k : 0;
      ar[k] = 0.5f * (zr[k] + zr[j]);
      ai[k] = 0.5f * (zi[k] - zi[j]);
      br[k] = 0.5f * (zi[k] + zi[j]);
      bi[k] = -0.5f * (zr[k] - zr[j]);
    }
  }
  // The other way: two half spectra -> their real signals a (in zr) and b (in zi), with the factor 1/n.  The imaginary
  // parts of bins 0 and n/2 are ignored.  n must be even.
  void join_inverse(const float* ar, const float* ai, const float* br, const float* bi, float* zr, float* zi, float* work) const {
    const float s = 1.f / float(n);
    for (int k = 1; k < n / 2; ++k) {
      zr[k] = (ar[k] - bi[k]) * s;
      zi[k] = (ai[k] + br[k]) * s;
      zr[n - k] = (ar[k] + bi[k]) * s;
      zi[n - k] = (br[k] - ai[k]) * s;
    }
    zr[0] = ar[0] * s;
    zi[0] = br[0] * s;
    zr[n / 2] = ar[n / 2] * s;
    zi[n / 2] = br[n / 2] * s;
    run(zi, zr, work);
  }

 private:
  void pow2(float* re, float* im, float* work) const {
    float *xr = re, *xi = im, *yr = work, *yi = work + m_;
    for (int len = m_, s = 1; len > 1; len >>= 1, s <<= 1) {
      const int h = len >> 1;
      for (int p = 0; p < h; ++p) {
        const float wr = twr_[size_t(p) * size_t(s)], wi = twi_[size_t(p) * size_t(s)];
        const float *ar = xr + p * s, *ai = xi + p * s, *br = ar + h * s, *bi = ai + h * s;
        float *cr = yr + 2 * p * s, *ci = yi + 2 * p * s, *dr = cr + s, *di = ci + s;
        if (s >= 8) {
          const __m256 vr = _mm256_set1_ps(wr), vi = _mm256_set1_ps(wi);
          for (int q = 0; q < s; q += 8) {
            const __m256 a = _mm256_loadu_ps(ar + q), b = _mm256_loadu_ps(br + q), c = _mm256_loadu_ps(ai + q), d = _mm256_loadu_ps(bi + q);
            const __m256 tr = _mm256_sub_ps(a, b), ti = _mm256_sub_ps(c, d);
            _mm256_storeu_ps(cr + q, _mm256_add_ps(a, b));
            _mm256_storeu_ps(ci + q, _mm256_add_ps(c, d));
            _mm256_storeu_ps(dr + q, _mm256_fnmadd_ps(ti, vi, _mm256_mul_ps(tr, vr)));
            _mm256_storeu_ps(di + q, _mm256_fmadd_ps(ti, vr, _mm256_mul_ps(tr, vi)));
          }
        } else {
          for (int q = 0; q < s; ++q) {
            const float tr = ar[q] - br[q], ti = ai[q] - bi[q], sr = ar[q] + br[q], si = ai[q] + bi[q];
            cr[q] = sr;
            ci[q] = si;
            dr[q] = tr * wr - ti * wi;
            di[q] = tr * wi + ti * wr;
          }
        }
      }
      std::swap(xr, yr);
      std::swap(xi, yi);
    }
    if (xr != re) {
      std::memcpy(re, xr, sizeof(float) * size_t(m_));
      std::memcpy(im, xi, sizeof(float) * size_t(m_));
    }
  }

  int m_ = 0;  // length of the power-of-two transform
  std::vector<float> twr_, twi_, cr_, ci_, br_, bi_;
};

}  // namespace rvcn
