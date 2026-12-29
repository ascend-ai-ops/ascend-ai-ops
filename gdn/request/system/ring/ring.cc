// CPU instruction model for one BF16 CausalConv1dUpdate on the A2 branch.
// The FLA headers are included from the temporary build tree without edits.
// Transfers become visible only up to the producer sequence captured by SetFlag.
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <type_traits>
#include <vector>
#include "causal_conv1d_tiling_data.h"

#define __aicore__
#define __gm__
using GM_ADDR = void*;
using bfloat16_t = uint16_t;

namespace AscendC {
using BF = bfloat16_t;
constexpr int dim = 8192, tile = 512, step = kUpdateStrideTiers[0], blocks = dim / tile;
constexpr int page = 3, pageSize = 3 * dim, stateBase = page * pageSize;
static_assert(step == 4096 && kMaxWidth == 4 && kRingSlotCnt == 5 &&
              kCalcSlotCnt == 8 && kOutSlotCnt == 2);
enum Count {
    Tasks, XBytes, WeightBytes, HistoryBytes, Outputs, StateWrites, ZReads,
    Sets, Waits, M2Sets, M2Waits, StateSets, StateWaits, InputSets, InputWaits,
    Slots, Elements, HistoryOnInput, M2Copies, M3Copies, CountSize
};

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

struct Move {
    BF* dst;
    const BF* src;
};
struct Queue {
    std::array<Move, 8> moves;
    int issued, done;
    void submit(BF* dst, const BF* src) {
        check(issued < int(moves.size()), "too many DMA transfers");
        moves[issued++] = {dst, src};
    }
    void publish(int fence) {
        check(fence >= done && fence <= issued, "invalid DMA fence");
        while (done < fence) {
            const auto& move = moves[done++];
            std::memcpy(move.dst, move.src, tile * sizeof(BF));
        }
    }
};

using TEventID = int;
enum class HardEvent { MTE2_V, V_MTE2, V_MTE3, MTE3_V, MTE3_MTE2, MTE2_MTE3 };
enum Role { Other, Weights, History, Input, Reuse, Output, DrainV, DrainM2 };
struct Event {
    Role role;
    bool allocated, pending, consumed;
    int fence;
};
struct Task {
    int index;
    BF *x, *w, *state, *y;
    uint64_t* counts;
    alignas(8) int32_t cache = page;
    BF *ring, *out;
    float* calc;
    Queue m2, m3;
    Event events[6][8];
    int weightCasts, taps, products, barriers;
    bool reusable, inputReady, activated, rounded, storesReady, drainedV, drainedM2;

    int col() const { return index * tile; }
    Event& event(HardEvent kind, int id) {
        check(id >= 0 && id < 8, "bad event ID");
        auto& e = events[int(kind)][id];
        check(e.allocated, "unallocated event");
        return e;
    }
    void bind(HardEvent kind, int id, Role role) {
        auto& e = event(kind, id);
        check(e.role == Other, "aliased event role");
        e.role = role;
    }
    void finish() const {
        for (const auto& group : events)
            for (const auto& e : group)
                check(!e.allocated && !e.pending, "live event on exit");
        check(m2.issued == 8 && m2.done == 8 && m3.issued == 4 && m3.done == 4 &&
              drainedV && drainedM2 && rounded && products == 4 && barriers == 6,
              "unfinished update");
        ++counts[Tasks];
    }
};
static thread_local Task* current;
inline uint32_t GetBlockIdx() { return current->index; }
inline uint32_t GetBlockNum() { return blocks; }

template<HardEvent E> void SetFlag(int id) {
    auto& t = *current;
    auto& e = t.event(E, id);
    check(e.role != Other && !e.pending && !e.consumed, "unexpected or duplicate SetFlag");
    if constexpr (E == HardEvent::MTE2_V) {
        e.fence = t.m2.issued;
        check((e.role == Weights && e.fence == 4) || (e.role == History && e.fence == 7) ||
              (e.role == Input && e.fence == 8), "wrong MTE2 prefix");
        ++t.counts[M2Sets];
        if (e.role == History) ++t.counts[StateSets];
        if (e.role == Input) ++t.counts[InputSets];
    } else if constexpr (E == HardEvent::V_MTE2) {
        check(t.weightCasts == 4 && t.barriers == 1, "weight buffer reused early");
    } else if constexpr (E == HardEvent::V_MTE3) {
        check(t.rounded && t.inputReady, "premature output signal");
    } else {
        check(t.m3.issued == 4, "drain before all stores");
        e.fence = t.m3.issued;
    }
    e.pending = true;
    ++t.counts[Sets];
}

template<HardEvent E> void WaitFlag(int id) {
    auto& t = *current;
    auto& e = t.event(E, id);
    check(e.pending, "WaitFlag without matching producer");
    if constexpr (E == HardEvent::MTE2_V) {
        ++t.counts[M2Waits];
        if (e.role == History) {
            check(t.m2.issued == 7 && t.m2.done == 4, "history wait outside InitRing");
            ++t.counts[StateWaits];
        }
        if (e.role == Input) {
            check(t.m2.done == 4 || t.m2.done == 7, "unexpected prefix before X wait");
            // Count queued history copies actually published by this input fence.
            t.counts[HistoryOnInput] += 7 - t.m2.done;
            ++t.counts[InputWaits];
            t.inputReady = true;
        }
        t.m2.publish(e.fence);
    } else if constexpr (E == HardEvent::V_MTE2) {
        t.reusable = true;
    } else if constexpr (E == HardEvent::V_MTE3) {
        t.storesReady = true;
    } else {
        t.m3.publish(e.fence);
        if (e.role == DrainV) t.drainedV = true;
        if (e.role == DrainM2) t.drainedM2 = true;
    }
    e.pending = false;
    e.consumed = true;
    ++t.counts[Waits];
}

template<class T> struct LocalTensor {
    T* ptr{};
    int size{};
    LocalTensor operator[](int i) const {
        check(i >= 0 && i < size, "UB slice outside allocation");
        return {ptr + i, size - i};
    }
};
template<class T> struct GlobalTensor {
    T* base{};
    int64_t offset{};
    void SetGlobalBuffer(T* p) { base = p; }
    GlobalTensor operator[](int64_t i) const {
        check(i >= 0 && i < 4 * pageSize && !offset, "invalid GM slice");
        return {base, i};
    }
    T GetValue(int i) const {
        check((std::is_same_v<T, int32_t>) && !i && !offset &&
              static_cast<void*>(base) == &current->cache, "unexpected metadata load");
        return *base;
    }
};
enum class QuePosition { VECIN, VECOUT, VECCALC };
template<QuePosition P> struct TBuf {
    using Value = std::conditional_t<P == QuePosition::VECCALC, float, BF>;
    std::vector<Value> data;
    template<class T> LocalTensor<T> Get() {
        static_assert(std::is_same_v<T, Value>);
        return {data.data(), int(data.size())};
    }
};
struct TPipe {
    template<QuePosition P> void InitBuffer(TBuf<P>& buf, size_t bytes) {
        constexpr int slots = P == QuePosition::VECIN ? kRingSlotCnt :
                              P == QuePosition::VECOUT ? kOutSlotCnt : kCalcSlotCnt;
        check(bytes == slots * step * sizeof(typename TBuf<P>::Value), "unexpected UB allocation");
        buf.data.resize(slots * step);
        if constexpr (P == QuePosition::VECIN) current->ring = buf.data.data();
        if constexpr (P == QuePosition::VECOUT) current->out = buf.data.data();
        if constexpr (P == QuePosition::VECCALC) current->calc = buf.data.data();
    }
    template<HardEvent E> int AllocEventID() {
        for (int id = 0; id < 8; ++id) {
            auto& e = current->events[int(E)][id];
            if (!e.allocated) {
                e.allocated = true;
                return id;
            }
        }
        throw std::runtime_error("event group exhausted");
    }
    template<HardEvent E> void ReleaseEventID(int id) {
        auto& e = current->event(E, id);
        check(!e.pending, "released unmatched event");
        e.allocated = false;
    }
};
inline TPipe* GetTPipePtr() {
    static thread_local TPipe pipe;
    return &pipe;
}

using B = LocalTensor<BF>;
using F = LocalTensor<float>;
using G = GlobalTensor<BF>;
enum class RoundMode { CAST_NONE, CAST_RINT };
template<class T, class U> using IsSameType = std::is_same<T, U>;
enum Pipe { PIPE_V };
template<Pipe P> void PipeBarrier() { ++current->barriers; }

// These operations belong to branches outside this single-token, bias-free UPDATE.
struct DataCopyParams { uint16_t count, length, srcGap, dstGap; };
template<class D, class S> void DataCopy(D, S, DataCopyParams) {
    throw std::runtime_error("unexpected multi-row copy");
}
template<class... A> void Duplicate(A...) { throw std::runtime_error("unexpected zeroing"); }
template<class... A> void Add(A...) { throw std::runtime_error("unexpected FN add"); }
template<class... A> void Adds(A...) { throw std::runtime_error("unexpected bias"); }

void DataCopy(B dst, G src, int n) {
    auto& t = *current;
    const int i = t.m2.issued, slot = i % 4;
    check(n == tile && dst.size >= n && dst.ptr == t.ring + slot * step, "wrong DMA slot");
    if (i < 4) {
        check(src.base == t.w && src.offset == slot * dim + t.col(), "bad weight read");
        t.counts[WeightBytes] += n * sizeof(BF);
    } else if (i < 7) {
        check(t.reusable && src.base == t.state && src.offset == stateBase + slot * dim + t.col(),
              "history read before weight reuse or from wrong row");
        t.counts[HistoryBytes] += n * sizeof(BF);
    } else {
        if (src.offset + n > dim) t.counts[ZReads] += n;
        check(i == 7 && src.base == t.x && src.offset == t.col() && src.offset + n <= dim,
              "X read outside the supplied QKV view");
        t.counts[XBytes] += n * sizeof(BF);
    }
    t.m2.submit(dst.ptr, src.base + src.offset);
    ++t.counts[M2Copies];
}

void DataCopy(G dst, B src, int n) {
    auto& t = *current;
    const int i = t.m3.issued;
    check(t.storesReady && t.m2.done == 8 && n == tile && src.size >= n, "premature MTE3 read");
    if (!i) {
        check(dst.base == t.y && dst.offset == t.col() && src.ptr == t.out, "bad output store");
        t.counts[Outputs] += n;
    } else {
        check(i <= 3 && dst.base == t.state && dst.offset == stateBase + (i - 1) * dim + t.col() &&
              src.ptr == t.ring + i * step, "bad ring writeback");
        t.counts[StateWrites] += n;
    }
    t.m3.submit(dst.base + dst.offset, src.ptr);
    ++t.counts[M3Copies];
}

void Cast(F dst, B src, RoundMode mode, int n) {
    auto& t = *current;
    check(n == tile && mode == RoundMode::CAST_NONE && dst.size >= n && src.size >= n,
          "invalid BF16 expansion");
    if (t.weightCasts < 4) {
        const int slot = t.weightCasts++;
        check(t.m2.done == 4 && src.ptr == t.ring + slot * step &&
              dst.ptr == t.calc + slot * step, "weight not ready");
    } else {
        const int slot = t.taps++;
        check(slot < 4 && t.products == slot && t.inputReady && t.m2.done == 8 &&
              src.ptr == t.ring + slot * step && dst.ptr == t.calc + 6 * step,
              "ring consumer observed an unfenced or wrong slot");
        const BF* expected = slot == 3 ? t.x : t.state + stateBase + slot * dim;
        check(!std::memcmp(src.ptr, expected + t.col(), n * sizeof(BF)), "wrong ring content");
        ++t.counts[Slots];
        t.counts[Elements] += n;
    }
    for (int i = 0; i < n; ++i) dst.ptr[i] = std::bit_cast<float>(uint32_t(src.ptr[i]) << 16);
}

// Model each upstream Mul or MulAddDst as FP32, using the CPU reference's
// non-contracted arithmetic. No assumption about CANN's fused rounding.
template<bool Accumulate> void product(F dst, F x, F w, int n) {
    auto& t = *current;
    const int j = t.products++;
    check(j < 4 && (j > 0) == Accumulate && t.taps == j + 1 && t.barriers == j + 2 &&
          n == tile && w.ptr == t.calc + j * step && dst.ptr == t.calc + 5 * step &&
          x.ptr == t.calc + 6 * step, "invalid convolution tap");
    for (int i = 0; i < n; ++i) {
        const float p = x.ptr[i] * w.ptr[i];
        dst.ptr[i] = Accumulate ? dst.ptr[i] + p : p;
    }
}
void Mul(F dst, F x, F w, int n) { product<false>(dst, x, w, n); }
void MulAddDst(F dst, F x, F w, int n) { product<true>(dst, x, w, n); }
void Silu(F dst, F src, int n) {
    auto& t = *current;
    check(t.products == 4 && t.barriers == 6 && !t.activated && n == tile &&
          dst.ptr == t.calc + 6 * step && src.ptr == t.calc + 5 * step, "invalid SiLU");
    for (int i = 0; i < n; ++i) dst.ptr[i] = src.ptr[i] / (1.f + std::exp(-src.ptr[i]));
    t.activated = true;
}
void Cast(B dst, F src, RoundMode mode, int n) {
    auto& t = *current;
    check(t.activated && !t.rounded && n == tile && mode == RoundMode::CAST_RINT &&
          dst.ptr == t.out && src.ptr == t.calc + 6 * step, "invalid final RNE");
    for (int i = 0; i < n; ++i) {
        const uint32_t u = std::bit_cast<uint32_t>(src.ptr[i]);
        dst.ptr[i] = std::isnan(src.ptr[i]) ? BF((u >> 16) | 0x40u)
                                             : BF((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
    }
    t.rounded = true;
}
}  // namespace AscendC

#include "causal_conv1d_update.h"

namespace {
using namespace AscendC;
struct Kernel : NsCausalConv1d::CausalConv1dUpdate<BF, CAUSAL_CONV1D_TPL_STRIDE_4096> {
    void run(Task& t, const CausalConv1dTilingData& data) {
        alignas(8) int32_t query[2] = {0, 1};
        Init(t.x, t.w, nullptr, t.state, query, &t.cache, nullptr, nullptr, t.y, nullptr, &data);
        // Associate roles with the actual IDs allocated by the upstream kernel.
        t.bind(HardEvent::MTE2_V, weightBiasMte2ToVEvent_, Weights);
        t.bind(HardEvent::MTE2_V, stateMte2ToVEvent_, History);
        t.bind(HardEvent::MTE2_V, inputMte2ToVEvent_[3], Input);
        t.bind(HardEvent::V_MTE2, inputVToMte2Event_, Reuse);
        t.bind(HardEvent::V_MTE3, outVToMte3Event_[0], Output);
        t.bind(HardEvent::MTE3_V, stateWritebackMte3ToVEvent_, DrainV);
        t.bind(HardEvent::MTE3_MTE2, stateWritebackMte3ToMte2Event_, DrainM2);
        Process();
        t.finish();
    }
};
}  // namespace

extern "C" int replay_ring(bfloat16_t* x, bfloat16_t* w, bfloat16_t* pages,
                           bfloat16_t* y, int stride, uint64_t* counts) {
    using namespace AscendC;
    if (!x || !w || !pages || !y || !counts || (stride != dim && stride != 12288)) return 1;
    auto* history = pages + stateBase;
    std::array<BF, 3 * dim> old;
    std::copy_n(history, old.size(), old.begin());
    try {
        std::fill_n(counts, CountSize, 0);
        CausalConv1dTilingData data{};
        data.dim = dim;
        data.xTokenStride = stride;
        data.inputMode = 2;
        data.batch = data.cuSeqlen = data.seqLen = 1;
        data.maxQueryLen = data.padSlotId = -1;
        data.width = 4;
        data.baseDim = tile;
        data.baseDimCnt = blocks;
        data.activationMode = data.hasCacheIndices = data.cacheIndicesDtype = 1;
        data.numCacheLines = 4;
        data.hasNullBlock = data.queryStartLocDtype = 1;
        data.nullBlockId = 0;
        data.stateLen = 3;
        data.convStateStride0 = 3 * dim;
        data.convStateStride1 = dim;
        for (int block = 0; block < blocks; ++block) {
            Task task{block, x, w, pages, y, counts};
            current = &task;
            Kernel{}.run(task, data);
            current = nullptr;
        }
        check(std::equal(old.begin() + dim, old.end(), history) &&
              std::equal(x, x + dim, history + 2 * dim), "wrong next history");
        return 0;
    } catch (const std::exception& e) {
        current = nullptr;
        std::copy(old.begin(), old.end(), history);
        std::fprintf(stderr, "FLA ring replay failed: %s\n", e.what());
        return 1;
    }
}
