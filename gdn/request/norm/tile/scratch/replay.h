// SPDX-License-Identifier: MIT
// Keep the original task, row/column lane and output checks. Only the live
// range of the square buffer changes. All accesses below use its real address.
#pragma once
#include "../compact/replay.h"

namespace norm::repeat::compact::scratch {

enum class Phase { Done, Squared, Reduced, Packed, Negated, Exponent, Denominator };
struct Lifetime {
    int id = -1;
    Phase phase = Phase::Done;
    std::byte* data = nullptr;
    uint64_t barrier = 0;
};
static thread_local Lifetime life;

inline bool work(F view) {
    return view.slot < 0 && view.start == 0 && view.size == tile &&
           view.data == life.data && life.id == active->task;
}

namespace AscendC {
using namespace ::norm::repeat::compact::AscendC;

inline void Mul(F dst, F a, F b, int n) {
    if (!active->reductions) {
        require(life.phase == Phase::Done && life.id + 1 == active->task &&
                n == tile && task.x16 && a.data == task.x32 && b.data == a.data,
                "incorrect input or previous scratch lifetime unfinished");
        life = {active->task, Phase::Squared, task.x16 + 25344, ::metrics[3]};
        require(work(dst), "incorrect square allocation");
    } else {
        require(life.id == active->task && life.phase == Phase::Done,
                "gate output consumed before denominator");
    }
    ::AscendC::Mul(dst, a, b, n);
}

template<class T>
void Brcb(View<T> dst, View<T> src, uint8_t repeats, const BrcbRepeatParams& p) {
    static_assert(std::is_same_v<T, float>);
    require(life.phase == Phase::Reduced && work(dst) && rows.id == active->task &&
            rows.inv && !rows.factors && !active->broadcasts && src.data == rows.inv &&
            src.slot == -1 && !src.start && src.size == heads && rows.barriers > life.barrier &&
            ::metrics[3] == rows.barriers + 1 && repeats == 2 &&
            p.dstBlkStride == 1 && p.dstRepStride == 8,
            "incorrect Brcb arguments or synchronization");
    std::bitset<factors_size> written;
    for (int rep = 0; rep < repeats; ++rep) {
        for (int scalar = 0; scalar < block; ++scalar) {
            const int row = rep * block + scalar;
            const float inverse = src.get(row);
            ++traffic.inv_reads;
            const int offset = (rep * p.dstRepStride + scalar * p.dstBlkStride) * block;
            for (int lane = 0; lane < block; ++lane) {
                const int index = offset + lane;
                require(index == row * block + lane && !written.test(index), "incorrect Brcb lane");
                dst.put(index, inverse);
                written.set(index);
                ++traffic.factor_writes;
            }
        }
    }
    require(written.all(), "missing row blocks");
    rows.factors = dst.data;
    active->broadcasts |= 1 << 1;
    ++traffic.brcb_calls;
    life.phase = Phase::Packed;
}

inline void Mul(F dst, F x, F rhs, uint64_t mask, uint8_t repeats,
                const BinaryRepeatParams& p) {
    require(life.phase == Phase::Packed && life.id == active->task,
            "read of expired row blocks");
    if (rows.calls < 2) {
        require(work(rhs), "row factor read outside shared buffer");
        // Limit the existing lane checker to the initialized 128-float prefix.
        rhs.size = factors_size;
    }
    ::norm::repeat::compact::AscendC::Mul(dst, x, rhs, mask, repeats, p);
}

inline void Muls(F dst, F src, float scale, int n) {
    if (n == heads) {
        require(life.phase == Phase::Reduced && ::metrics[3] == life.barrier + 1,
                "missing barrier after reduction");
    } else {
        require(n == tile && work(dst) && src.data == task.x16 + 16640 && scale == -1.0f &&
                life.phase == Phase::Packed && rows.calls == 2 && task.calls == 2 &&
                ::metrics[3] == rows.barriers + 3, "early overwrite of row blocks");
        life.phase = Phase::Negated;
        life.barrier = ::metrics[3];
    }
    ::AscendC::Muls(dst, src, scale, n);
}

inline void Exp(F dst, F src, int n) {
    require(n == tile && work(dst) && work(src) && life.phase == Phase::Negated &&
            ::metrics[3] == life.barrier + 1, "gate exp out of order");
    ::AscendC::Exp(dst, src, n);
    life.phase = Phase::Exponent;
}

inline void Adds(F dst, F src, float scalar, int n) {
    if (n != heads) {
        require(n == tile && work(dst) && work(src) && life.phase == Phase::Exponent &&
                scalar == 1.0f && ::metrics[3] == life.barrier + 2,
                "gate denominator out of order");
        life.phase = Phase::Denominator;
    }
    ::AscendC::Adds(dst, src, scalar, n);
}

inline void Div(F dst, F a, F b, int n) {
    if (n != heads) {
        require(n == tile && work(b) && life.phase == Phase::Denominator &&
                ::metrics[3] == life.barrier + 3, "gate reciprocal out of order");
        life.phase = Phase::Done;
    }
    ::norm::repeat::compact::AscendC::Div(dst, a, b, n);
}
}  // namespace AscendC

namespace tl::ascend {
using ::norm::repeat::tl::ascend::copy_gm_to_ub;
using ::norm::repeat::tl::ascend::copy_ub_to_gm;
using ::norm::repeat::tl::ascend::Fill;

template<class T, int H, int W, int Axis>
void reduce_sum(View<T> dst, View<T> src, View<uint8_t> tmp, bool clear) {
    require(work(src) && life.phase == Phase::Squared && ::metrics[3] == life.barrier + 1 &&
            dst.data == task.x16 + 33536 && tmp.data == task.x16 + 33600 && tmp.size == 4096,
            "incorrect reduction source, temporary or barrier");
    ::norm::tl::ascend::reduce_sum<T, H, W, Axis>(dst, src, tmp, clear);
    life.phase = Phase::Reduced;
    life.barrier = ::metrics[3];
}

// A contiguous excerpt of the patched MIT-licensed Tile-AI header.
template<class T> using LocalTensor = ::aiv_model::View<T>;
#define CATLASS_DEVICE inline
#include <scale.inc>
#undef CATLASS_DEVICE
}  // namespace tl::ascend

extern "C" int replay_scratch(void* x, void* z, void* w, void* out, uint64_t* counts) {
    life = {};
    const int rc = ::norm::repeat::compact::replay_compact(x, z, w, out, counts);
    return rc || life.phase != Phase::Done || life.id != tokens * 2 - 1;
}
}  // namespace norm::repeat::compact::scratch
