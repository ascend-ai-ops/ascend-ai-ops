// The emitted C body runs inside norm::repeat::compact. Keep the existing GM,
// weight-repeat, final RNE and coverage checks. Only the row factors change.
#pragma once
#include "../repeat/replay.h"

namespace norm::repeat::compact {
constexpr int block = 32 / sizeof(float), factors_size = heads * block;
static_assert(block == 8 && heads == 16 && width == 128);

struct Rows {
    int id = -1;
    std::byte *inv, *factors;
    uint64_t barriers;
    std::bitset<tile> written;
    std::array<int, factors_size> reads;
    int calls;
};
struct Traffic {
    uint64_t brcb_calls, inv_reads, factor_writes;
    uint64_t row_calls, factor_reads, row_writes;
};
static thread_local Rows rows;
static thread_local Traffic traffic;

namespace AscendC {
using namespace ::norm::repeat::AscendC;
using ::norm::AscendC::Mul;  // Ordinary, four-argument multiplies.

inline void Div(F dst, F a, F b, int n) {
    if (n == heads) {
        // x16 is the first allocation in this kernel's byte-addressed UB.
        const auto base = reinterpret_cast<uintptr_t>(task.x16);
        require(rows.id != active->task && active->reductions == 1 && !active->broadcasts &&
                task.x16 && reinterpret_cast<uintptr_t>(task.x32) == base + 8448 &&
                reinterpret_cast<uintptr_t>(task.w32) == base + 24832 &&
                dst.slot == -1 && !dst.start && dst.size == heads &&
                reinterpret_cast<uintptr_t>(dst.data) == base + 37760,
                "unexpected FP32 reciprocal destination or task");
        rows = {};
        rows.id = active->task;
        rows.inv = dst.data;
        rows.barriers = ::metrics[3];
    }
    ::norm::AscendC::Div(dst, a, b, n);
}

struct BrcbRepeatParams {
    uint16_t dstBlkStride, dstRepStride;
};

template<class T>
void Brcb(View<T> dst, View<T> src, uint8_t repeats, const BrcbRepeatParams& p) {
    static_assert(std::is_same_v<T, float>);
    require(rows.id == active->task && rows.inv && !rows.factors && !active->broadcasts &&
            ::metrics[3] == rows.barriers + 1 && src.data == rows.inv &&
            src.slot == -1 && !src.start && src.size == heads &&
            dst.slot == -1 && !dst.start && dst.size == factors_size &&
            dst.data == rows.inv + heads * sizeof(float) &&
            repeats == 2 && p.dstBlkStride == 1 && p.dstRepStride == 8,
            "wrong Brcb source, destination, barrier or strides");
    std::bitset<factors_size> written;
    for (int rep = 0; rep < repeats; ++rep) {
        for (int scalar = 0; scalar < block; ++scalar) {
            const int row = rep * block + scalar;
            const float inv = src.get(row);
            ++traffic.inv_reads;
            const int offset = (rep * p.dstRepStride + scalar * p.dstBlkStride) * block;
            for (int lane = 0; lane < block; ++lane) {
                const int i = offset + lane;
                require(i == row * block + lane && !written.test(i), "wrong Brcb block");
                dst.put(i, inv);
                written.set(i);
                ++traffic.factor_writes;
            }
        }
    }
    require(written.all(), "missing Brcb block");
    rows.factors = dst.data;
    // The parent checks this readiness bit on both weight Mul and CAST_RINT.
    // counts[9] continues to count only calls to tl::ascend::Broadcast.
    active->broadcasts |= 1 << 1;
    ++traffic.brcb_calls;
}

inline void Mul(F dst, F x, F rhs, uint64_t mask, uint8_t repeats,
                const BinaryRepeatParams& p) {
    require(rows.id == active->task && rows.factors && !active->rounded,
            "repeat before Brcb or after CAST_RINT");
    if (rows.calls == 2) {
        require(::metrics[3] == rows.barriers + 3, "missing barrier before weights");
        ::norm::repeat::AscendC::Mul(dst, x, rhs, mask, repeats, p);
        return;
    }
    constexpr int half = width / 2;
    const int start = rows.calls * half;
    require(!task.calls && ::metrics[3] == rows.barriers + 2 &&
            mask == half && repeats == heads &&
            p.dstBlkStride == 1 && p.src0BlkStride == 1 && p.src1BlkStride == 0 &&
            p.dstRepStride == 16 && p.src0RepStride == 16 && p.src1RepStride == 1,
            "wrong row-repeat geometry or barrier");
    require(dst.data == task.x32 + start * sizeof(float) && x.data == dst.data &&
            dst.start == start && x.start == start && rhs.data == rows.factors &&
            !rhs.start && rhs.size == factors_size, "wrong X half or row-factor base");
    for (int row = 0; row < repeats; ++row) {
        for (int lane = 0; lane < half; ++lane) {
            auto index = [&](int blk, int rep) {
                return (row * rep + (lane / block) * blk) * block + lane % block;
            };
            const int d = index(p.dstBlkStride, p.dstRepStride);
            const int a = index(p.src0BlkStride, p.src0RepStride);
            const int b = index(p.src1BlkStride, p.src1RepStride);
            const int i = row * width + start + lane;
            require(dst.start + d == i && x.start + a == i && !rows.written.test(i) &&
                    b == row * block + lane % block, "incorrect row-repeat lane address");
            dst.put(d, x.get(a) * rhs.get(b));
            rows.written.set(i);
            ++rows.reads[b];
            ++traffic.factor_reads;
            ++traffic.row_writes;
        }
    }
    ++traffic.row_calls;
    if (++rows.calls == 2) {
        require(rows.written.all(), "missing normalized element");
        for (int uses : rows.reads) require(uses == width / block, "wrong row-factor reuse");
    }
}
}  // namespace AscendC

extern "C" int replay_compact(void* x, void* z, void* w, void* out, uint64_t* counts) {
    rows = {};
    traffic = {};
    const int rc = ::norm::repeat::replay_repeat(x, z, w, out, counts);
    counts[15] = traffic.brcb_calls;
    counts[16] = traffic.inv_reads;
    counts[17] = traffic.factor_writes;
    counts[18] = traffic.row_calls;
    counts[19] = traffic.factor_reads;
    counts[20] = traffic.row_writes;
    return rc;
}
}  // namespace norm::repeat::compact
