// CPU fallback for TileLang's 64 x 32 FP32, beta=1, threshold=20 specialization.
// Compile one variant per module. Never retain an address or a derived weight.
#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(GDN_VECTOR)
#if defined(__aarch64__)
#include <arm_neon.h>
using Vec = float32x4_t;
// Use glibc's declarations, including the AArch64 vector calling convention.
static inline Vec exp4(Vec x) { return _ZGVnN4v_expf(x); }
static inline Vec log4(Vec x) { return _ZGVnN4v_logf(x); }
#elif defined(__x86_64__)
#include <emmintrin.h>
using Vec = __m128;
extern "C" Vec _ZGVbN4v_expf(Vec);
extern "C" Vec _ZGVbN4v_logf(Vec);
static inline Vec exp4(Vec x) { return _ZGVbN4v_expf(x); }
static inline Vec log4(Vec x) { return _ZGVbN4v_logf(x); }
#else
#error "Use the scalar CPU fallback on this target"
#endif

static inline Vec load4(const float *p) {
  Vec v;
  std::memcpy(&v, p, sizeof(v));
  return v;
}
static inline void store4(float *p, Vec v) {
  std::memcpy(p, &v, sizeof(v));
}
#endif

extern "C" int32_t gdn_gate32(void *g, void *y, void *w, void *a, void *b,
                              void *bias) {
  auto G = static_cast<float *>(g);
  auto Y = static_cast<float *>(y);
  auto W = static_cast<const float *>(w);
  auto A = static_cast<const float *>(a);
  auto B = static_cast<const float *>(b);
  auto Bias = static_cast<const float *>(bias);
  alignas(16) float scale[32];
  for (int h = 0; h < 32; ++h)
    scale[h] = -std::exp(W[h]);

  for (int r = 0; r < 64; ++r) {
#if defined(GDN_VECTOR)
    for (int h = 0; h < 32; h += 4) {
      int i = r * 32 + h;
      const Vec x = load4(A + i) + load4(Bias + h);
      // Mask before exp4 so a discarded lane cannot overflow for x > 20.
      const auto use_log = x <= 20.0f;
      const Vec safe = use_log ? x : 0.0f;
      const Vec sp = use_log ? log4(1.0f + exp4(safe)) : x;
      store4(G + i, load4(scale + h) * sp);
      store4(Y + i, 1.0f / (1.0f + exp4(-load4(B + i))));
    }
#else
    for (int h = 0; h < 32; ++h) {
      int i = r * 32 + h;
      float x = A[i] + Bias[h];
      float sp = x <= 20.0f ? std::log(1.0f + std::exp(x)) : x;
      G[i] = scale[h] * sp;
      Y[i] = 1.0f / (1.0f + std::exp(-B[i]));
    }
#endif
  }
  return 0;
}
