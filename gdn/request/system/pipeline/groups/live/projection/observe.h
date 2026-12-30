// SPDX-License-Identifier: MIT
// Observe the pinned single-token unit. The scratch model still owns all data operations.
#pragma once
#include <replay.h>

namespace norm::repeat::compact::scratch {
namespace AscendC {
enum class Stage { Idle, Ready, Allocated, Set, Waited };
struct PipeState {
    Stage stage = Stage::Idle;
    int destroyed = 0, views = 0, pairs = 0, id = -1;
    HardEvent kind{};
};
static thread_local PipeState pipe_state;

template<TPosition Pos> struct TBuf : ::AscendC::TBuf<Pos> {
    static_assert(Pos == TPosition::VECCALC);
    template<class T> View<T> GetWithOffset(int n, int offset) {
        auto& s = pipe_state;
        require(s.stage == Stage::Ready && !s.pairs && ++s.views <= 14 && offset % 32 == 0,
                "UB view outside live pipe");
        return ::AscendC::TBuf<Pos>::template GetWithOffset<T>(n, offset);
    }
};

template<HardEvent E> void advance(int id, Stage before, Stage after) {
    auto& s = pipe_state;
    require(s.stage == before && s.kind == E && s.id == id, "unpaired or wrong AIV event");
    s.stage = after;
}
template<HardEvent E> void SetFlag(int id) {
    advance<E>(id, Stage::Allocated, Stage::Set);
    ::AscendC::SetFlag<E>(id);
}
template<HardEvent E> void WaitFlag(int id) {
    advance<E>(id, Stage::Set, Stage::Waited);
    ::AscendC::WaitFlag<E>(id);
}

struct TPipe {
    void InitBuffer(TBuf<TPosition::VECCALC>& buf, int n) {
        auto& s = pipe_state;
        require(s.stage == Stage::Idle && s.destroyed == active->task && n == 58304, "bad UB init");
        ::AscendC::TPipe{}.InitBuffer<TPosition::VECCALC>(buf, n);
        require(buf.bytes.size() == 58304, "wrong UB capacity");
        s.stage = Stage::Ready;
        s.views = s.pairs = 0;
    }
    template<HardEvent E> int AllocEventID() {
        auto& s = pipe_state;
        require(s.stage == Stage::Ready && s.views == 14 && active->loads == 7 &&
                ((s.pairs == 0 && E == HardEvent::MTE2_V && !active->expanded) ||
                 (s.pairs == 1 && E == HardEvent::V_MTE3 && active->rounded &&
                  !active->outputs.test(active->offset(3)))), "unexpected event allocation");
        s.stage = Stage::Allocated;
        s.kind = E;
        // Both domains can reuse the same slot. Vary it by task to catch literal IDs.
        return s.id = 3 + active->task;
    }
    template<HardEvent E> void ReleaseEventID(int id) {
        advance<E>(id, Stage::Waited, Stage::Ready);
        ++pipe_state.pairs;
        pipe_state.id = -1;
    }
    void Destroy() {
        auto& s = pipe_state;
        require(s.stage == Stage::Ready && s.pairs == 2 && s.views == 14, "early pipe destroy");
        active->finish();  // Includes output write and no pending event.
        s.stage = Stage::Idle;
        ++s.destroyed;
    }
};
}  // namespace AscendC

extern "C" int replay_reserve(void* x, void* z, void* w, void* out, uint64_t* counts) {
    static_assert(NORM_TOKENS == 1 && GDN_LAUNCH_BLOCKS == 2 && GDN_AIV_PER_BLOCK == 1);
    AscendC::pipe_state = {};
    return replay_scratch(x, z, w, out, counts) || AscendC::pipe_state.destroyed != 2 ||
           AscendC::pipe_state.stage != AscendC::Stage::Idle;
}
}  // namespace norm::repeat::compact::scratch
