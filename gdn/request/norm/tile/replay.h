// Synchronous host semantics for the two A2 gated RMSNorm bodies. Reuse the
// GDN replay's byte-addressed UB, event checks, FP32 ops and BF16 RNE cast.
#pragma once
#include <cstdio>
#define CAPACITY 64
#include "../../../ascendc/replay.h"
#undef CAPACITY

namespace norm {
using aiv_model::require;
using aiv_model::View;
using B = View<bfloat16_t>;
using F = View<float>;
constexpr int tokens = NORM_TOKENS;
static_assert(tokens == 1 || tokens == 64);
constexpr int heads = 16, width = 128, tile = heads * width;
constexpr int live = 2 * tile, pitch = tokens == 1 ? live : 12288;
constexpr int sizes[] = {tokens * live, (tokens - 1) * pitch + live, width, tokens * live};

struct Run {
    void* gm[4];
    uint64_t* counts;
    std::bitset<tokens * live> z_reads, outputs;
    int task, bindings, loads, reductions, broadcasts, expanded;
    std::byte* rounded;

    void begin(int id) {
        aiv_model::state.block = task = id;
        bindings = loads = reductions = broadcasts = expanded = 0;
        rounded = nullptr;
    }
    int offset(int slot) const {
        if (slot == 2) return 0;
        return (task / 2) * (slot == 1 ? pitch : live) + (task % 2) * tile;
    }
    void finish() const {
        require(bindings == 4 && loads == 7 && rounded && outputs.test(offset(3)),
                "incomplete GM transfers");
        require(aiv_model::state.events.empty(), "unconsumed SetFlag");
    }
};
static thread_local Run* active = nullptr;

// Keep this kernel's bindings separate from the six-slot GDN gate. The source
// is included verbatim inside namespace norm, with no changes to its offsets.
namespace AscendC {
using ::AscendC::TPosition;
using ::AscendC::TPipe;
using ::AscendC::TBuf;
using ::AscendC::GetBlockIdx;
using ::AscendC::GetSubBlockIdx;
using ::AscendC::HardEvent;
using ::AscendC::SetFlag;
using ::AscendC::WaitFlag;
using ::AscendC::PipeBarrier;
using ::AscendC::RoundMode;
using ::AscendC::Add;
using ::AscendC::Adds;
using ::AscendC::Mul;
using ::AscendC::Muls;
using ::AscendC::Exp;

template<class T> struct GlobalTensor {
    B base{};
    void SetGlobalBuffer(T* ptr) {
        static_assert(std::is_same_v<T, bfloat16_t>);
        const int slot = active->bindings++;
        require(slot < 4 && ptr && ptr == active->gm[slot], "wrong GM view base");
        base = {reinterpret_cast<std::byte*>(ptr), sizes[slot], slot};
    }
    B operator[](int i) const { return base[i]; }
};

inline void Cast(F dst, B src, RoundMode mode, int n) {
    require(src.slot < 0 && dst.slot < 0 && src.size == n && dst.size == n &&
            (n == tile || n == width) && !active->rounded, "invalid BF16 expansion");
    ::AscendC::Cast(dst, src, mode, n);
    active->expanded += n;
}
inline void Cast(B dst, F src, RoundMode mode, int n) {
    require(src.slot < 0 && dst.slot < 0 && n == tile && dst.size == n && src.size == n &&
            active->loads == 7 && active->expanded == live + width &&
            active->reductions == 1 && active->broadcasts == 3 && !active->rounded,
            "unexpected or early CAST_RINT");
    ::AscendC::Cast(dst, src, mode, n);
    active->rounded = dst.data;
    active->counts[4] += n;
}
inline void Sqrt(F dst, F src, int n) {
    for (int i = 0; i < n; ++i) dst.put(i, std::sqrt(src.get(i)));
}
inline void Div(F dst, F a, F b, int n) {
    for (int i = 0; i < n; ++i) dst.put(i, a.get(i) / b.get(i));
}
}  // namespace AscendC

namespace tl::ascend {
template<class T, int W, int H>
void copy_gm_to_ub(View<T> dst, View<T> src, int stride, int h, int w, T pad) {
    static_assert(std::is_same_v<T, bfloat16_t> && W == width && (H == heads || H == 1));
    auto& r = *active;
    const int slot = src.slot;
    require(slot >= 0 && slot < 3 && !(r.loads & (1 << slot)) && src.start == r.offset(slot),
            "unexpected or duplicate GM input tile");
    require(dst.slot == -1 && dst.size == H * W && H == (slot == 2 ? 1 : heads) &&
            stride == W && h == H && w == W && !pad.bits, "wrong input transfer shape");
    for (int row = 0; row < H; ++row) {
        const auto line = src[row * stride];
        require(line.size >= W, "GM read past view end");
        if (slot == 1) {
            // Relative to this call's first live Z. A gap contains the next
            // token's Q/K/V and must never be read, including on the last row.
            const int token = line.start / pitch, col = line.start % pitch;
            require(token == r.task / 2 && col + W <= live, "Z read outside the live token");
            for (int i = 0; i < W; ++i) {
                const int index = token * live + col + i;
                require(!r.z_reads.test(index), "repeated Z read");
                r.z_reads.set(index);
            }
        }
        std::memcpy(dst[row * W].data, line.data, W * sizeof(T));
    }
    r.loads |= 1 << slot;
    r.counts[slot] += H * W * sizeof(T);
}

template<class T, int W, int H>
void copy_ub_to_gm(View<T> dst, View<T> src, int stride, int h, int w) {
    static_assert(std::is_same_v<T, bfloat16_t> && W == width && H == heads);
    auto& r = *active;
    require(dst.slot == 3 && dst.start == r.offset(3) && dst.size >= tile &&
            src.slot == -1 && src.data == r.rounded && src.size == tile &&
            stride == W && h == H && w == W, "wrong GM destination or unrounded output");
    for (int i = 0; i < tile; ++i) {
        require(!r.outputs.test(dst.start + i), "duplicate output write");
        r.outputs.set(dst.start + i);
    }
    std::memcpy(dst.data, src.data, tile * sizeof(T));
    r.counts[3] += tile * sizeof(T);
}

template<class T> void Fill(View<T> dst, T value, int n) {
    static_assert(std::is_same_v<T, float>);
    require(n == dst.size, "invalid fill extent");
    for (int i = 0; i < n; ++i) dst.put(i, value);
}

template<class T, int H, int W, int Axis>
void reduce_sum(View<T> dst, View<T> src, View<uint8_t> tmp, bool clear) {
    static_assert(std::is_same_v<T, float> && H == heads && W == width && Axis == -1);
    require(clear && src.size == tile && dst.size == H && tmp.size > 0,
            "invalid per-head reduction");
    // A serial FP32 sum models the expression, not the device reduction tree.
    for (int i = 0; i < H; ++i) {
        float sum = 0.f;
        for (int j = 0; j < W; ++j) sum += src.get(i * W + j);
        dst.put(i, sum);
    }
    ++active->reductions;
    active->counts[8] += H;
}

template<class T, int Rank, int Axis, bool Reuse = false>
void Broadcast(View<T> dst, View<T> src, View<uint8_t> tmp,
               const uint32_t (&out)[2], const uint32_t (&in)[2]) {
    static_assert(std::is_same_v<T, float> && Rank == 2 && (Axis == 0 || Axis == 1) && !Reuse);
    require(out[0] == heads && out[1] == width && in[0] == (Axis ? heads : 1) &&
            in[1] == (Axis ? 1 : width) && dst.size == tile &&
            src.size == (Axis ? heads : width) && tmp.size > 0, "invalid broadcast");
    require(!(active->broadcasts & (1 << Axis)), "repeated broadcast");
    for (int i = 0; i < tile; ++i) dst.put(i, src.get(Axis ? i / width : i % width));
    active->broadcasts |= 1 << Axis;
    ++active->counts[9];
}
}  // namespace tl::ascend

extern "C" void main_kernel(GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, uint64_t);
extern "C" int replay_norm(void* x, void* z, void* weight, void* out, uint64_t* counts) {
    try {
        reset_replay(tokens);
        std::fill_n(counts, 12, 0);
        Run run{{x, z, weight, out}, counts};
        active = &run;
        for (int task = 0; task < 2 * tokens; ++task) {
            run.begin(task);
            main_kernel(x, z, weight, out, 0);
            run.finish();
            ++counts[7];
        }
        require(run.outputs.all() && run.z_reads.all(), "incomplete Z or output coverage");
        counts[5] = run.outputs.count();
        counts[6] = run.z_reads.count();
        counts[10] = ::metrics[2];
        counts[11] = ::metrics[3];
        active = nullptr;
        return 0;
    } catch (const std::exception& error) {
        active = nullptr;
        std::fprintf(stderr, "GDN norm replay failed: %s\n", error.what());
        return 1;
    }
}
}  // namespace norm
