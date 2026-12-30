// SPDX-License-Identifier: MIT
// CPU interpretation of the exact masked Div call in the A2 template.
// The original Fill, reduction, output cast and transfers run unchanged.
#pragma once
#include <replay.h>

namespace norm::repeat::compact::scratch {
namespace AscendC {
static thread_local int reservations, divisions;

struct TPipe : ::AscendC::TPipe {
    template<::AscendC::TPosition P>
    void InitBuffer(::AscendC::TBuf<P>& buffer, int bytes) {
        ::AscendC::TPipe::InitBuffer(buffer, bytes);
        if constexpr (P == ::AscendC::TPosition::VECCALC) {
            require(bytes == 50112 && buffer.bytes.size() == 50112,
                    "wrong UB reservation or replay allocation");
            ++reservations;
        }
    }
};

inline void Div(F dst, F one, F denom, uint64_t mask, uint8_t repeats,
                const BinaryRepeatParams& p) {
    static_assert(block == 8 && tile == 2048);
    require(active->task == divisions && work(denom) && life.phase == Phase::Denominator &&
            ::metrics[3] == life.barrier + 3 && one.slot < 0 && dst.slot < 0 &&
            !one.start && one.size == heads && one.data == task.x16 + 37696 &&
            !dst.start && dst.size == tile && dst.data == task.x16 + 37824,
            "wrong gate division order or real UB address");
    require(mask == 64 && repeats == 32 && p.dstBlkStride == 1 && !p.src0BlkStride &&
            p.src1BlkStride == 1 && p.dstRepStride == 8 && !p.src0RepStride &&
            p.src1RepStride == 8, "unexpected gate division geometry");
    std::array<int, block> reads{};
    std::bitset<tile> written;
    for (int r = 0; r < repeats; ++r) {
        for (int lane = 0; lane < mask; ++lane) {
            auto index = [&](int blk, int rep) {
                return (r * rep + (lane / block) * blk) * block + lane % block;
            };
            const int a = index(p.src0BlkStride, p.src0RepStride);
            const int b = index(p.src1BlkStride, p.src1RepStride);
            const int d = index(p.dstBlkStride, p.dstRepStride);
            require(a == lane % block && b == r * 64 + lane && d == b && !written.test(d),
                    "incorrect numerator reuse, denominator or output lane");
            const float numerator = one.get(a);
            require(numerator == 1.0f, "original RMS numerator was overwritten");
            dst.put(d, numerator / denom.get(b));
            ++reads[a];
            written.set(d);
        }
    }
    require(written.all(), "partial sigmoid tile");
    for (int n : reads) require(n == 256, "incorrect lane reuse");
    ++divisions;
    life.phase = Phase::Done;
}
}  // namespace AscendC

namespace tl::ascend {
#define CATLASS_DEVICE inline
#include <gate.inc>
#undef CATLASS_DEVICE
}  // namespace tl::ascend

extern "C" int replay_reserve(void* x, void* z, void* w, void* out, uint64_t* counts) {
    AscendC::reservations = AscendC::divisions = 0;
    const int rc = replay_scratch(x, z, w, out, counts);
    return rc || AscendC::reservations != 2 * NORM_TOKENS || AscendC::divisions != 2 * NORM_TOKENS;
}
}  // namespace norm::repeat::compact::scratch
