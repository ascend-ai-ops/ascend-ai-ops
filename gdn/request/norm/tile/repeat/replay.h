// The original replay owns the GM bounds, AIV loop, UB and arithmetic. Bind
// only the repeat variant's additional semantics around the emitted C kernel.
#pragma once
#include "../replay.h"

namespace norm::repeat {
struct Task {
    std::byte *x16, *w16, *x32, *w32;
    std::bitset<tile> written;
    std::array<int, width> reads;
    int calls;
};
static thread_local Task task;
static thread_local uint64_t calls, weight_reads, writes;

namespace tl::ascend {
using ::norm::tl::ascend::Broadcast;
using ::norm::tl::ascend::Fill;
using ::norm::tl::ascend::reduce_sum;
using ::norm::tl::ascend::copy_ub_to_gm;

template<class T, int W, int H>
void copy_gm_to_ub(View<T> dst, View<T> src, int stride, int h, int w, T pad) {
    if (!active->loads) task = {};
    ::norm::tl::ascend::copy_gm_to_ub<T, W, H>(dst, src, stride, h, w, pad);
    if (src.slot == 0) task.x16 = dst.data;
    if (src.slot == 2) task.w16 = dst.data;
}
}  // namespace tl::ascend

namespace AscendC {
using namespace ::norm::AscendC;
using ::norm::AscendC::Mul;

inline void Cast(F dst, B src, RoundMode mode, int n) {
    ::norm::AscendC::Cast(dst, src, mode, n);
    if (src.data == task.x16 && n == tile) task.x32 = dst.data;
    if (src.data == task.w16 && n == width) task.w32 = dst.data;
}

struct BinaryRepeatParams {
    uint8_t dstBlkStride, src0BlkStride, src1BlkStride;
    uint8_t dstRepStride, src0RepStride, src1RepStride;
};

inline void Mul(F dst, F x, F weight, uint64_t mask, uint8_t repeats,
                const BinaryRepeatParams& p) {
    constexpr int block = 32 / sizeof(float);
    constexpr int half = width / 2;
    const int start = task.calls * half;
    require(task.calls < 2 && mask == half && repeats == heads &&
            p.dstBlkStride == 1 && p.src0BlkStride == 1 && p.src1BlkStride == 1 &&
            p.dstRepStride == 16 && p.src0RepStride == 16 && !p.src1RepStride,
            "unexpected FP32 repeat geometry");
    require(task.x32 && task.w32 && active->broadcasts == 2 && !active->rounded &&
            dst.data == task.x32 + start * sizeof(float) && x.data == dst.data &&
            weight.data == task.w32 + start * sizeof(float) && dst.start == start &&
            x.start == start && weight.start == start, "wrong X or weight half");
    for (int row = 0; row < repeats; ++row) {
        for (int lane = 0; lane < mask; ++lane) {
            auto index = [&](int blk, int rep) {
                return (row * rep + (lane / block) * blk) * block + lane % block;
            };
            const int d = index(p.dstBlkStride, p.dstRepStride);
            const int a = index(p.src0BlkStride, p.src0RepStride);
            const int b = index(p.src1BlkStride, p.src1RepStride);
            const int col = start + lane, i = row * width + col;
            require(dst.start + d == i && x.start + a == i && weight.start + b == col &&
                    !task.written.test(i), "incorrect repeat lane address");
            dst.put(d, x.get(a) * weight.get(b));
            task.written.set(i);
            ++task.reads[col];
            ++weight_reads;
            ++writes;
        }
    }
    ++task.calls;
    ++calls;
}

inline void Cast(B dst, F src, RoundMode mode, int n) {
    // Only the row factors were broadcast. Require both weight halves instead
    // of the old second broadcast before entering the shared RNE implementation.
    require(src.slot < 0 && dst.slot < 0 && n == tile && dst.size == n && src.size == n &&
            src.data == task.x32 && active->loads == 7 && active->expanded == live + width &&
            active->reductions == 1 && active->broadcasts == 2 && !active->rounded &&
            task.calls == 2 && task.written.all(), "incomplete repeat before CAST_RINT");
    for (int uses : task.reads) require(uses == heads, "incorrect weight reuse count");
    ::AscendC::Cast(dst, src, mode, n);
    active->rounded = dst.data;
    active->counts[4] += n;
}
}  // namespace AscendC

extern "C" int replay_repeat(void* x, void* z, void* w, void* out, uint64_t* counts) {
    calls = weight_reads = writes = 0;
    int rc = ::norm::replay_norm(x, z, w, out, counts);
    counts[12] = calls;
    counts[13] = weight_reads;
    counts[14] = writes;
    return rc;
}
}  // namespace norm::repeat
