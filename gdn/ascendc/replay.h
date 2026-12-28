// CPU semantics for the generated 32-head GDN AIV bodies only. Instructions
// run synchronously. Counters describe calls, not bandwidth or device cycles.
#pragma once
#include <algorithm>
#include <array>
#include <bit>
#include <bitset>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <set>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#define __global__
#define __aicore__
#define __gm__
#define KERNEL_TASK_TYPE_DEFAULT(...) ((void)0)
#define ASCEND_IS_AIV (true)
using GM_ADDR = void*;
enum Pipeline { PIPE_V, PIPE_ALL, PIPE_MTE2, PIPE_MTE3 };

struct bfloat16_t {
    uint16_t bits;
    bfloat16_t() = default;
    explicit bfloat16_t(float x) {
        uint32_t u = std::bit_cast<uint32_t>(x);
        // Round to nearest, ties to even. Keep NaN payloads nonzero.
        bits = std::isnan(x) ? (u >> 16) | 0x40 : (u + 0x7fff + ((u >> 16) & 1)) >> 16;
    }
    explicit operator float() const { return std::bit_cast<float>(uint32_t(bits) << 16); }
};
static_assert(sizeof(bfloat16_t) == 2);

static thread_local uint64_t metrics[4];  // UB copies, broadcasts, flags, barriers
namespace aiv_model {
inline void require(bool valid, const char* message) {
    if (!valid) throw std::runtime_error(message);
}

struct State {
    int elements = 0, block = -1, bindings = 0;
    std::bitset<3073 * 32> written[2];
    std::set<std::pair<int, int>> events;
};
static thread_local State state;

inline void end_block() {
    require(state.events.empty(), "unconsumed SetFlag");
    require(state.block < 0 || state.bindings == 6, "unexpected GM binding count");
}

// Slicing retains the allocation bounds. Byte copies allow overlapping UB
// views of different element types without violating C++ aliasing rules.
template<class T> struct View {
    std::byte* data;
    int size, slot = -1, start = 0;
    View operator[](int i) const {
        require(i >= 0 && i < size, "tensor slice out of bounds");
        return {data + i * sizeof(T), size - i, slot, start + i};
    }
    T get(int i) const {
        T v;
        std::memcpy(&v, (*this)[i].data, sizeof(T));
        return v;
    }
    void put(int i, T v) const {
        auto elem = (*this)[i];
        if (slot >= 0) {
            require(slot == 4 || slot == 5, "write to input GM");
            auto& marks = state.written[slot - 4];
            require(!marks.test(elem.start), "duplicate GM write");
            marks.set(elem.start);
        }
        std::memcpy(elem.data, &v, sizeof(T));
    }
};
} // namespace aiv_model

inline void reset_replay(int rows) {
    aiv_model::require(rows > 0 && rows <= 3073, "invalid live row count");
    aiv_model::state = {};
    aiv_model::state.elements = rows * 32;
    std::fill_n(metrics, 4, 0);
}
inline void run_block(int physical_block_idx) {
    aiv_model::end_block();
    aiv_model::require(aiv_model::state.elements && physical_block_idx >= 0 && physical_block_idx < 96,
                    "invalid physical AIV index");
    aiv_model::state.block = physical_block_idx;
    aiv_model::state.bindings = 0;
}
inline void finish_replay() {
    aiv_model::end_block();
    for (const auto& mask : aiv_model::state.written)
        aiv_model::require(aiv_model::state.elements && int(mask.count()) == aiv_model::state.elements,
                        "missing GM writes");
}

namespace AscendC {
using aiv_model::View;
using aiv_model::require;
using aiv_model::state;
enum class TPosition { A1, A2, B2, CO1, VECCALC };
enum class HardEvent { MTE2_V, MTE3_MTE2, V_MTE2, V_MTE3, MTE3_V, MTE2_MTE3 };
enum class CMPMODE { GT };
enum class SELMODE { VSEL_TENSOR_TENSOR_MODE };
enum class RoundMode { CAST_NONE, CAST_RINT };
inline int GetBlockIdx() { return state.block; }
inline int GetSubBlockIdx() { return state.block % 2; }
template<Pipeline> void PipeBarrier() { ++metrics[3]; }
template<HardEvent E> void SetFlag(int id) {
    require(state.events.emplace(int(E), id).second, "duplicate SetFlag");
    ++metrics[2];
}
template<HardEvent E> void WaitFlag(int id) {
    require(state.events.erase({int(E), id}) == 1, "WaitFlag without SetFlag");
}

template<class T> struct GlobalTensor {
    View<T> view{};
    void SetGlobalBuffer(T* ptr) {
        // The two weights have one row. The input and output matrices have
        // the active request length, even if the caller reserves 64 rows.
        int slot = state.bindings++;
        bool weight = slot == 0 || slot == 3;
        require(ptr && slot < 6 && (std::is_same_v<T, float> == (weight || slot == 4)),
                "unexpected GM binding");
        view = {reinterpret_cast<std::byte*>(ptr), weight ? 32 : state.elements, slot};
    }
    View<T> operator[](int i) const { return view[i]; }
};
template<TPosition Pos> struct TBuf {
    std::vector<std::byte> bytes;
    template<class T> View<T> GetWithOffset(int n, int offset) {
        static_assert(Pos == TPosition::VECCALC);
        require(n > 0 && offset >= 0 && offset % alignof(T) == 0 &&
                size_t(offset) + size_t(n) * sizeof(T) <= bytes.size(), "invalid UB view");
        return {bytes.data() + offset, n};
    }
};
struct TPipe {
    template<TPosition Pos> void InitBuffer(TBuf<Pos>& buffer, int n) {
        if constexpr (Pos == TPosition::VECCALC) {
            require(n > 0 && n <= 196352, "unexpected UB capacity");
            buffer.bytes.assign(n, std::byte{});  // zero the unused tail rows
        }
    }
    void Destroy() {}  // emitted before use of the statically assigned UB offsets
};

using F = View<float>;
using Bytes = View<uint8_t>;
inline void Cast(F d, View<bfloat16_t> s, RoundMode mode, int n) {
    require(mode == RoundMode::CAST_NONE, "unexpected BF16 upcast");
    for (int i = 0; i < n; ++i) d.put(i, float(s.get(i)));
}
inline void Cast(View<bfloat16_t> d, F s, RoundMode mode, int n) {
    require(mode == RoundMode::CAST_RINT, "unexpected BF16 downcast");
    for (int i = 0; i < n; ++i) d.put(i, bfloat16_t(s.get(i)));
}
inline void Exp(F d, F s, int n) {
    for (int i = 0; i < n; ++i) d.put(i, std::exp(s.get(i)));
}
inline void Ln(F d, F s, int n) {
    for (int i = 0; i < n; ++i) d.put(i, std::log(s.get(i)));
}
inline void Abs(F d, F s, int n) {
    for (int i = 0; i < n; ++i) d.put(i, std::abs(s.get(i)));
}
inline void Adds(F d, F s, float a, int n) {
    for (int i = 0; i < n; ++i) d.put(i, s.get(i) + a);
}
inline void Muls(F d, F s, float a, int n) {
    for (int i = 0; i < n; ++i) d.put(i, s.get(i) * a);
}
inline void Add(F d, F a, F b, int n) {
    for (int i = 0; i < n; ++i) d.put(i, a.get(i) + b.get(i));
}
inline void Mul(F d, F a, F b, int n) {
    for (int i = 0; i < n; ++i) d.put(i, a.get(i) * b.get(i));
}
inline void Axpy(F d, F s, float a, int n) {
    for (int i = 0; i < n; ++i) d.put(i, d.get(i) + a * s.get(i));
}
inline void Sigmoid(F d, F s, Bytes tmp, int n) {
    require(tmp.size >= n * 4, "missing sigmoid workspace");
    for (int i = 0; i < n; ++i) d.put(i, 1.f / (1.f + std::exp(-s.get(i))));
}
inline void CompareScalar(Bytes mask, F s, float threshold, CMPMODE, int n) {
    for (int i = 0; i < n; ++i) {
        uint8_t prev = (i % 8) ? mask.get(i / 8) : 0;
        mask.put(i / 8, prev | ((s.get(i) > threshold) << (i % 8)));
    }
}
inline void Select(F d, Bytes mask, F yes, F no, SELMODE, int n) {
    for (int i = 0; i < n; ++i)
        d.put(i, (mask.get(i / 8) & (1 << (i % 8))) ? yes.get(i) : no.get(i));
}
} // namespace AscendC

namespace tl::ascend {
using aiv_model::View;
using aiv_model::require;
template<class T, int W, int H>
void copy_gm_to_ub(View<T> dst, View<T> src, int stride, int rows, int cols, T /*pad*/) {
    static_assert(W == 32 && (H == 1 || H == 32));
    require(dst.slot < 0 && src.slot >= 0 && src.slot < 4 && rows == H && cols == W &&
            (stride == W || (H == 1 && stride == CAPACITY * W)), "unexpected GM to UB copy");
    for (int r = 0; r < H; ++r)
        for (int c = 0; c < W; ++c)
            dst.put(r * W + c, src.get(r * stride + c));
}
template<class T, int W, int H>
void copy_ub_to_gm(View<T> dst, View<T> src, int stride, int rows, int cols) {
    static_assert(W == 32 && (H == 1 || H == 32));
    require(dst.slot >= 4 && src.slot < 0 && rows == H && cols == W &&
            (stride == W || (H == 1 && stride == CAPACITY * W)), "unexpected UB to GM copy");
    for (int r = 0; r < H; ++r)
        for (int c = 0; c < W; ++c)
            dst.put(r * stride + c, src.get(r * W + c));
}
template<class D, class S, int W>
void copy_ub_to_ub(View<D> dst, View<S> src, int h, int w, int stride, int h2, int w2, int stride2) {
    static_assert(W == 32);
    require(h == 1 && h2 == 1 && w == W && w2 == W && stride == W && stride2 == W,
            "unexpected UB row copy");
    for (int i = 0; i < W; ++i) dst.put(i, src.get(i));
    ++metrics[0];
}
template<class T, int Rank, int Axis, bool ReuseSource = false>
void Broadcast(View<T> dst, View<T> src, View<uint8_t> tmp,
               const uint32_t (&out)[2], const uint32_t (&in)[2]) {
    static_assert(std::is_same_v<T, float> && Rank == 2 && Axis == 0 && !ReuseSource);
    require(out[0] == 32 && out[1] == 32 && in[0] == 1 && in[1] == 32, "unexpected broadcast shape");
    require(tmp.data && tmp.size >= 4096, "missing broadcast workspace");
    for (int i = 0; i < 1024; ++i) dst.put(i, src.get(i % 32));
    ++metrics[1];
}
} // namespace tl::ascend
