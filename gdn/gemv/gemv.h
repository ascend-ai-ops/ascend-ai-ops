// Host semantics for TileLang's two emitted BF16 GEMV bodies. The upstream
// example and its generated source retain Tile-AI's MIT license (../LICENSE.tilelang).
// Only independent vector tasks execute. No model of DMA timing or overlap.
#pragma once
#include <array>
#include <bit>
#include <bitset>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <type_traits>

#define __global__
#define __aicore__
#define __gm__
#define KERNEL_TASK_TYPE_DEFAULT(...) ((void)0)
#define ASCEND_IS_AIV (true)
using GM_ADDR = void*;
enum Pipeline { PIPE_V };
extern "C" void main_kernel(GM_ADDR, GM_ADDR, GM_ADDR, uint64_t);

struct bfloat16_t {
    uint16_t bits;
    bfloat16_t() = default;
    explicit bfloat16_t(float value) {
        const uint32_t raw = std::bit_cast<uint32_t>(value);
        // Round at bit 16. Exact halfway cases advance only from an odd
        // retained significand. Preserve NaNs even if their payload was low.
        bits = std::isnan(value) ? uint16_t((raw >> 16) | 0x40u)
                                : uint16_t((raw + 0x7fffu + ((raw >> 16) & 1u)) >> 16);
    }
    explicit operator float() const { return std::bit_cast<float>(uint32_t(bits) << 16); }
};
static_assert(sizeof(bfloat16_t) == 2 && sizeof(float) == 4);

namespace gemv {
constexpr int K = 2560, mid = 9216, rows = 64, cols = 128, strips = K / cols;
constexpr int tasks = 2 * mid / rows;
inline void require(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}

struct Run {
    std::byte* gm[3];
    bool paired;
    uint64_t* metrics;
    std::bitset<tasks * strips> weights;
    std::bitset<tasks> outputs;
    int program = 0;
    int bindings = 0, loads = 0, reductions = 0, narrow = 0, widen = 0;
    int event = -1, flag = -1;
    int length(int slot) const { return slot == 0 ? K : slot == 1 ? 2*mid*K : paired ? mid : 2*mid; }
    int transfers() const { return paired ? 3 : 2; }
    void begin(int p) {
        program = p;
        bindings = loads = reductions = narrow = widen = 0;
        event = flag = -1;
    }
    void finish() const {
        require(bindings == 3 && loads == strips * transfers() && event == -1,
                "incomplete GM bindings, loads or events");
        require(reductions == strips * (paired ? 2 : 1) && outputs.test(program),
                "missing reduction or output");
        require(narrow == (paired ? 3 : 1) && widen == (paired ? 2 : 0),
                "missing BF16 rounding boundary");
    }
};
static thread_local Run* active = nullptr;

// Byte views retain the emitted UB offsets and remain valid across type changes.
template<class T> struct View {
    std::byte* data;
    int size;
    int slot = -1;
    View operator[](int i) const {
        require(i >= 0 && i < size, "slice outside allocation");
        return {data + i * sizeof(T), size - i, slot};
    }
    T read(int i) const {
        T x;
        std::memcpy(&x, (*this)[i].data, sizeof(T));
        return x;
    }
    void write(int i, T x) const { std::memcpy((*this)[i].data, &x, sizeof(T)); }
};
} // namespace gemv

namespace AscendC {
using gemv::active;
using gemv::require;
using gemv::View;
enum class TPosition { A1, A2, B2, CO1, VECCALC };
enum class HardEvent { MTE2_V, V_MTE2, V_MTE3 };
enum class RoundMode { CAST_NONE, CAST_RINT };
inline int GetBlockIdx() { return active->program; }
inline int GetSubBlockIdx() { return active->program % 2; }

template<class T> struct GlobalTensor {
    View<T> base{};
    void SetGlobalBuffer(T* addr) {
        static_assert(std::is_same_v<T, bfloat16_t>);
        int slot = active->bindings++;
        require(slot < 3 && reinterpret_cast<std::byte*>(addr) == active->gm[slot], "wrong GM argument");
        base = {active->gm[slot], active->length(slot), slot};
    }
    View<T> operator[](int i) const { return base[i]; }
};
template<TPosition P> struct TBuf {
    // No matrix instructions or cross-core storage in either vector kernel.
    alignas(64) std::array<std::byte, P == TPosition::VECCALC ? 196352 : 0> ub;
    int capacity = 0;
    template<class T> View<T> GetWithOffset(int n, int start) {
        static_assert(P == TPosition::VECCALC);
        require(n > 0 && start >= 0 && start % 32 == 0 && start + n * sizeof(T) <= capacity,
                "UB offset or extent invalid");
        return {ub.data() + start, n};
    }
};
struct TPipe {
    template<TPosition P> void InitBuffer(TBuf<P>& buf, int bytes) {
        if constexpr (P == TPosition::VECCALC) {
            require(bytes == buf.ub.size(), "unexpected UB capacity");
            buf.ub.fill(std::byte{0xff});
        }
        buf.capacity = bytes;
    }
    void Destroy() {}
};
template<HardEvent E> void SetFlag(int id) {
    require(active->event == -1 && id >= 0 && id < 8, "unexpected local set");
    active->event = int(E);
    active->flag = id;
}
template<HardEvent E> void WaitFlag(int id) {
    require(active->event == int(E) && active->flag == id, "unmatched local wait");
    active->event = active->flag = -1;
}
template<Pipeline P> void PipeBarrier() { static_assert(P == PIPE_V); }

using F = View<float>;
using B = View<bfloat16_t>;
inline void Cast(F d, B s, RoundMode mode, int n) {
    require(mode == RoundMode::CAST_NONE && n == d.size && n == s.size, "invalid BF16 expansion");
    if (n == gemv::rows) {
        require(active->paired && active->narrow == active->widen + 1, "unrounded activation input");
        ++active->widen;
    }
    for (int i = 0; i < n; ++i) d.write(i, float(s.read(i)));
}
inline void Cast(B d, F s, RoundMode mode, int n) {
    require(mode == RoundMode::CAST_RINT && n == gemv::rows && n == d.size && n == s.size,
            "unexpected narrowing mode or extent");
    require(active->narrow == active->widen && active->loads == gemv::strips * active->transfers(),
            "early or repeated rounding");
    for (int i = 0; i < n; ++i) d.write(i, bfloat16_t(s.read(i)));
    ++active->narrow;
    active->metrics[3] += n;
}
inline void Mul(F d, F a, F b, int n) {
    for (int i = 0; i < n; ++i) d.write(i, a.read(i) * b.read(i));
}
inline void Add(F d, F a, F b, int n) {
    for (int i = 0; i < n; ++i) d.write(i, a.read(i) + b.read(i));
}
inline void Adds(F d, F a, float b, int n) {
    for (int i = 0; i < n; ++i) d.write(i, a.read(i) + b);
}
inline void Sub(F d, F a, F b, int n) {
    for (int i = 0; i < n; ++i) d.write(i, a.read(i) - b.read(i));
}
inline void Div(F d, F a, F b, int n) {
    for (int i = 0; i < n; ++i) d.write(i, a.read(i) / b.read(i));
}
inline void Exp(F d, F a, int n) {
    for (int i = 0; i < n; ++i) d.write(i, std::exp(a.read(i)));
}
} // namespace AscendC

namespace tl::ascend {
using namespace gemv;

template<class T> void Fill(View<T> dst, T value, int n) {
    require(dst.size == n, "invalid fill extent");
    for (int i = 0; i < n; ++i) dst.write(i, value);
}

template<class T, int W, int H> void copy_gm_to_ub(
        View<T> dst, View<T> src, int stride, int h, int w, T pad) {
    static_assert(std::is_same_v<T, bfloat16_t> && W == cols && (H == 1 || H == rows));
    auto& run = *active;
    const int bk = run.loads / run.transfers(), part = run.loads % run.transfers();
    const int slot = part == 0 ? 0 : 1;
    const int row = slot == 0 ? 0 : run.program * rows + (part == 2 ? mid : 0);
    const int start = row * K + bk * cols;
    require(bk < strips && stride == K && h == H && w == W && pad.bits == 0 &&
            H == (slot == 0 ? 1 : rows) && dst.slot == -1 && dst.size == H*W, "wrong input tile");
    require(src.slot == slot && src.data == run.gm[slot] + start * sizeof(T) &&
            (H-1)*stride + W <= src.size, "unexpected GM load range");
    if (slot == 1) {
        int tile = row / rows * strips + bk;
        require(!run.weights.test(tile), "duplicate weight tile");
        run.weights.set(tile);
    }
    for (int i = 0; i < H; ++i)
        std::memcpy(dst[i*W].data, src[i*stride].data, W*sizeof(T));
    ++run.loads;
    run.metrics[slot] += H*W*sizeof(T);
}

template<class T, int W> void copy_ub_to_gm(
        View<T> dst, View<T> src, int stride, int h, int w) {
    static_assert(std::is_same_v<T, bfloat16_t> && W == rows);
    auto& run = *active;
    require(dst.slot == 2 && src.slot == -1 && h == 1 && w == W && dst.size >= W &&
            src.size == W && stride == run.length(2) && !run.outputs.test(run.program) &&
            dst.data == run.gm[2] + run.program * W * sizeof(T), "bad or duplicate GM store");
    require(run.narrow == (run.paired ? 3 : 1), "store before final RINT");
    std::memcpy(dst.data, src.data, W*sizeof(T));
    run.outputs.set(run.program);
    run.metrics[2] += W*sizeof(T);
}

template<class T, int H, int W, int Axis> void reduce_sum(
        View<T> dst, View<T> src, View<uint8_t> tmp, bool clear) {
    static_assert(std::is_same_v<T, float> && H == rows && W == cols && Axis == -1);
    require(clear && dst.size == H && src.size == H*W && tmp.size == 16384, "invalid reduction");
    // The dyadic fixture keeps each scaled integer partial sum below 2^24.
    // This serial FP32 sum makes no claim about the device's reduction tree.
    for (int i = 0; i < H; ++i) {
        float sum = 0.0f;
        for (int j = 0; j < W; ++j) sum += src.read(i*W + j);
        dst.write(i, sum);
    }
    ++active->reductions;
}
} // namespace tl::ascend

extern "C" int replay(void* x, void* w, void* y, int paired, uint64_t* metrics) {
    using namespace gemv;
    try {
        require(x && w && y && metrics && (paired == 0 || paired == 1), "invalid replay arguments");
        Run run{{static_cast<std::byte*>(x), static_cast<std::byte*>(w), static_cast<std::byte*>(y)},
                bool(paired), metrics};
        for (int i = 0; i < 3; ++i) {
            auto a = reinterpret_cast<uintptr_t>(run.gm[i]);
            require(a % alignof(bfloat16_t) == 0, "unaligned tensor");
            for (int j = 0; j < i; ++j) {
                auto b = reinterpret_cast<uintptr_t>(run.gm[j]);
                require(a + 2*run.length(i) <= b || b + 2*run.length(j) <= a, "overlapping tensors");
            }
        }
        for (int i = 0; i < 4; ++i) metrics[i] = 0;
        active = &run;
        const int blocks = paired ? 72 : 144;
        for (int block = 0; block < blocks; ++block) {
            for (int vid = 0; vid < 2; ++vid) {
                run.begin(2*block + vid);
                main_kernel(x, w, y, 0);
                run.finish();
            }
        }
        require(run.weights.all() && run.outputs.count() == 2*blocks, "incomplete weight or output coverage");
        active = nullptr;
        return 0;
    } catch (const std::exception& e) {
        active = nullptr;
        std::fprintf(stderr, "GEMV replay failed: %s\n", e.what());
        return 1;
    }
}
