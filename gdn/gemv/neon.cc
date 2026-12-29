// SPDX-License-Identifier: Apache-2.0
#include <cmath>
#include <cstring>
#include <limits>
#include <stdint.h>

#if defined(__FAST_MATH__)
#error "The projection requires strict FP32 operations and explicit BF16 rounding."
#endif

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#elif defined(__FMA__) && defined(__x86_64__)
#include <immintrin.h>
#endif

namespace {

constexpr int hidden = 2560;
constexpr int mid = 9216;
static_assert(hidden % 16 == 0);
static_assert(sizeof(float) == sizeof(uint32_t) && std::numeric_limits<float>::is_iec559);

inline float expand(uint16_t value) {
    const uint32_t bits = uint32_t(value) << 16;
    float result;
    std::memcpy(&result, &bits, sizeof(result));
    return result;
}

inline uint16_t round_bf16(float value) {
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    if ((bits & 0x7fffffffu) > 0x7f800000u)
        return static_cast<uint16_t>((bits >> 16) | 0x0040u);  // Keep NaNs quiet.
    const uint32_t bias = 0x7fffu + ((bits >> 16) & 1u);
    return static_cast<uint16_t>((bits + bias) >> 16);
}

#if defined(__aarch64__) && defined(__ARM_NEON)

using Quad = float32x4_t;
struct Eight { Quad lo, hi; };

inline Eight load8(const uint16_t* p) {
    const uint16x8_t bits = vld1q_u16(p);
    return {
        vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_low_u16(bits)), 16)),
        vreinterpretq_f32_u32(vshlq_n_u32(vmovl_high_u16(bits), 16)),
    };
}

inline Quad madd(Quad sum, Quad x, Quad w) { return vfmaq_f32(sum, x, w); }
inline Quad add(Quad a, Quad b) { return vaddq_f32(a, b); }
inline float horizontal(Quad v) {
    const Quad pairs = vpaddq_f32(v, v);
    return vgetq_lane_f32(pairs, 0) + vgetq_lane_f32(pairs, 1);
}

#elif defined(__FMA__) && defined(__x86_64__)

using Quad = __m128;
struct Eight { Quad lo, hi; };

inline Eight load8(const uint16_t* p) {
    const __m128i bits = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
    const __m128i zero = _mm_setzero_si128();
    return {
        _mm_castsi128_ps(_mm_unpacklo_epi16(zero, bits)),
        _mm_castsi128_ps(_mm_unpackhi_epi16(zero, bits)),
    };
}

inline Quad madd(Quad sum, Quad x, Quad w) { return _mm_fmadd_ps(x, w, sum); }
inline Quad add(Quad a, Quad b) { return _mm_add_ps(a, b); }
inline float horizontal(Quad v) {
    const Quad pairs = _mm_hadd_ps(v, v);
    return _mm_cvtss_f32(_mm_hadd_ps(pairs, pairs));
}

#else

struct Quad { float lane[4]; };
struct Eight { Quad lo, hi; };

inline Eight load8(const uint16_t* p) {
    Eight result;
    for (int i = 0; i < 4; ++i) {
        result.lo.lane[i] = expand(p[i]);
        result.hi.lane[i] = expand(p[i + 4]);
    }
    return result;
}

inline Quad madd(Quad sum, Quad x, Quad w) {
    for (int i = 0; i < 4; ++i)
        sum.lane[i] = std::fma(x.lane[i], w.lane[i], sum.lane[i]);
    return sum;
}
inline Quad add(Quad a, Quad b) {
    for (int i = 0; i < 4; ++i) a.lane[i] += b.lane[i];
    return a;
}
inline float horizontal(Quad v) {
    return (v.lane[0] + v.lane[1]) + (v.lane[2] + v.lane[3]);
}

#endif

inline void accumulate(Quad& a, Quad& b, Eight x, const uint16_t* row) {
    const Eight w = load8(row);
    a = madd(a, x.lo, w.lo);
    b = madd(b, x.hi, w.hi);
}

inline uint16_t finish(const Quad (&s)[4]) {
    return round_bf16(horizontal(add(add(s[0], s[1]), add(s[2], s[3]))));
}

struct Projection { uint16_t first, second; };

// Both modes retain the same 16 independent partial sums per row. Only the
// paired mode consumes the second weight stream, reusing each expanded x.
template <bool paired>
inline Projection dot(const uint16_t* x, const uint16_t* row) {
    Quad a[4]{}, b[4]{};
    for (int k = 0; k < hidden; k += 16) {
        const Eight left = load8(x + k);
        accumulate(a[0], a[1], left, row + k);
        if constexpr (paired)
            accumulate(b[0], b[1], left, row + mid * hidden + k);
        const Eight right = load8(x + k + 8);
        accumulate(a[2], a[3], right, row + k + 8);
        if constexpr (paired)
            accumulate(b[2], b[3], right, row + mid * hidden + k + 8);
    }
    if constexpr (paired) return {finish(a), finish(b)};
    return {finish(a), 0};
}

inline uint16_t activate(uint16_t gate, uint16_t up) {
    const float g = expand(gate);
    const float silu = g / (1.0f + std::exp(-g));
    return round_bf16(silu * expand(up));
}

}  // namespace

extern "C" int project(const uint16_t* x, const uint16_t* w, uint16_t* scratch,
                       uint16_t* out, int paired) {
    if (!x || !w || !out || (paired != 0 && paired != 1) || (!paired && !scratch))
        return 1;
    if (paired) {
        for (int i = 0; i < mid; ++i) {
            const Projection y = dot<true>(x, w + i * hidden);
            out[i] = activate(y.first, y.second);
        }
    } else {
        for (int i = 0; i < 2 * mid; ++i)
            scratch[i] = dot<false>(x, w + i * hidden).first;
        for (int i = 0; i < mid; ++i)
            out[i] = activate(scratch[i], scratch[i + mid]);
    }
    return 0;
}
