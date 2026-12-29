// CPU model for the generated TileLang A2 chunk_h kernels only.
// Tile-AI example and generated source are covered by ../LICENSE.tilelang.
// One AIC and two AIV workers per head. Local operations are synchronous.
// Each cross-core set/wait rendezvous is stronger than a device notification.
// No model of DMA latency, physical NZ layout, or hardware reduction order.
#pragma once

#include <array>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <vector>

#define __global__
#define __aicore__
#define __gm__
#define KERNEL_TASK_TYPE_DEFAULT(...) ((void)0)
#define ASCEND_IS_AIC (history::core->matrix())
#define ASCEND_IS_AIV (!history::core->matrix())
using GM_ADDR = void*;
using half = _Float16;
static_assert(sizeof(half) == 2 && sizeof(float) == 4);
enum Pipeline { PIPE_FIX, PIPE_MTE3, PIPE_V, PIPE_ALL };
namespace layout { struct RowMajor {}; }

extern "C" void main_kernel(void*, void*, void*, void*, void*, void*, void*, void*,
                            void*, void*, void*, uint64_t);

namespace history {
constexpr int heads = 2, chunks = 8, side = 128, page = side * side, band = page / 2;
enum Slot { K, W, U, G, WS1, WS2, WS3, WS4, S, V, FS, slots };
constexpr int length[slots] = {16*page, 16*page, 16*page, 2048, 2*page, 2*page,
                               2*page, 2*page, 16*page, 16*page, 2*page};
constexpr unsigned bit(int slot) { return 1u << slot; }
inline void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

// The slot and offset track the generated subscript. Local views can share
// bytes even when their types change across disjoint lifetimes in the UB.
template<class T> struct View {
    std::byte* data;
    int size, slot = -1, offset = 0;
    View operator[](int i) const {
        require(0 <= i && i < size, "tensor slice outside allocation");
        return {data + i * sizeof(T), size - i, slot, offset + i};
    }
    T GetValue(int i) const {
        T x;
        std::memcpy(&x, (*this)[i].data, sizeof(T));
        return x;
    }
    void put(int i, T x) const { std::memcpy((*this)[i].data, &x, sizeof(T)); }
};

struct Team {
    void** gm;
    int head;
    bool candidate;
    bool zero_first;
    std::mutex lock;
    std::condition_variable ready;
    int completed = 0, arrived = 0;
    bool failed = false;
    uint64_t bytes[3][4]{};
    uint64_t w_reads = 0, products = 0, ws1_bytes[3]{};

    void cancel(const char* reason) {
        std::lock_guard guard(lock);
        if (!failed) std::fprintf(stderr, "head %d, event %d: %s\n", head, completed, reason);
        failed = true;
        ready.notify_all();
    }
    void meet(int event) {
        std::unique_lock guard(lock);
        require(!failed && completed == event, "out-of-order cross-core event");
        if (++arrived == 3) {
            arrived = 0;
            ++completed;
            ready.notify_all();
        } else {
            require(ready.wait_for(guard, std::chrono::seconds(30),
                                  [&] { return failed || completed > event; }),
                    "cross-core rendezvous timed out");
            require(!failed, "peer stopped");
        }
    }
};

struct Core {
    Team& team;
    int worker;  // 0 = matrix, 1 and 2 = vector sub-blocks
    int event = 0, pending = -1, bindings = 0;
    unsigned seen = 0;
    bool matrix() const { return worker == 0; }
    int vid() const { return matrix() ? 0 : worker - 1; }

    // For each (head, chunk, worker, event) exactly one transfer is due for
    // every listed slot. The two vector workers own disjoint 64-row bands.
    unsigned expected() const {
        if (event == 4 * chunks) return matrix() ? 0 : bit(FS);
        int i = event / 4;
        if (matrix()) {
            switch (event % 4) {
            case 0: return bit(team.candidate ? S : WS3) | bit(W) | bit(WS1);
            case 2: return bit(WS2) | bit(V) | bit(WS4);
            default: return 0;
            }
        }
        switch (event % 4) {
        case 0: return bit(U) | (i == 0 ? bit(K) | bit(G) : 0);
        case 1:
            if (event == 1 && team.zero_first)
                return bit(U) | bit(G) | bit(K) | bit(V) | bit(WS2);
            return bit(WS1) | bit(V) | bit(WS2);
        case 2: return i + 1 < chunks ? bit(K) | bit(G) : 0;
        default: return bit(WS4) | (i + 1 == chunks ? 0 :
                         bit(S) | (team.candidate ? 0 : bit(WS3)));
        }
    }

    template<class T> void transfer(View<T> gm, int count, bool write) {
        const int s = gm.slot;
        require(s >= 0 && s < slots && (expected() & bit(s)) && !(seen & bit(s)),
                "unexpected or duplicate GM transfer");
        require(write == (matrix() ? s == WS1 || s == WS4 :
                          s == WS2 || s == WS3 || s == S || s == V || s == FS),
                "wrong GM direction");
        int i = event / 4;
        if ((s == K || s == G) && event % 4 == 2) ++i;  // preload
        if (s == S && write) ++i;
        int offset = team.head * page + vid() * band;
        if (s == K || s == W || s == U || s == V || s == S)
            offset = (team.head * chunks + i) * page + vid() * band;
        if (s == G) offset = (team.head * chunks + i) * side;
        require(count == (s == G ? side : matrix() ? page : band) && count <= gm.size &&
                offset == gm.offset && gm.data == static_cast<std::byte*>(team.gm[s]) + offset * sizeof(T),
                "incorrect GM span for head, chunk or vector worker");
        seen |= bit(s);
        if (s == W) team.w_reads += count * sizeof(T);
        if (s == WS1) team.ws1_bytes[worker] += count * sizeof(T);
        if (s == WS3 || s == S || s == FS) {
            const int metric = !write ? 3 : s == WS3 ? 0 : s == S ? 1 : 2;
            team.bytes[worker][metric] += count * sizeof(T);
        }
    }
    void cross(int id, bool set) {
        require(event < 4 * chunks && id == event % 4 && set == (matrix() == (id % 2 == 0)),
                "invalid cross-core producer, consumer or event ID");
        require(expected() == seen && pending == -1, "incomplete transfers before signal");
        team.meet(event);
        ++event;
        seen = 0;
    }
};
static thread_local Core* core;
} // namespace history

namespace AscendC {
using history::core;
using history::require;
using history::View;

inline int GetBlockIdx() { return core->team.head * (core->matrix() ? 1 : 2) + core->vid(); }
inline int GetSubBlockIdx() { return core->vid(); }

enum class TPosition { A2, B2, A1, CO1, VECCALC };
template<TPosition P> struct TBuf {
    std::vector<std::byte> bytes;
    template<class T> View<T> GetWithOffset(int count, int start) {
        require(count > 0 && start >= 0 && start % 32 == 0 &&
                start + count * sizeof(T) <= bytes.size(), "invalid local allocation");
        return {bytes.data() + start, count};
    }
};
struct TPipe {
    template<TPosition P> void InitBuffer(TBuf<P>& buf, int n) { buf.bytes.resize(n); }
    void Destroy() {}
};
template<class T> struct GlobalTensor {
    View<T> base{};
    void SetGlobalBuffer(T* data) {
        int slot = core->bindings++;
        require(slot < history::slots && data == core->team.gm[slot] &&
                (slot == history::G) == std::is_same_v<T, float>, "unexpected GM binding");
        base = {reinterpret_cast<std::byte*>(data), history::length[slot], slot};
    }
    View<T> operator[](int offset) const { return base[offset]; }
};

enum class HardEvent { MTE2_V, V_S, V_MTE3, MTE3_S, V_MTE2 };
template<HardEvent E> void SetFlag(int id) {
    require(!core->matrix() && id == 0 && core->pending == -1, "unexpected local set");
    core->pending = int(E);
}
template<HardEvent E> void WaitFlag(int id) {
    require(id == 0 && core->pending == int(E), "unmatched local wait");
    core->pending = -1;
}
template<Pipeline P> void PipeBarrier() { static_assert(P == PIPE_ALL || P == PIPE_V); }
template<int Mode, Pipeline P> void CrossCoreSetFlag(int id) {
    static_assert(Mode == 2);
    require(P == (core->matrix() ? PIPE_FIX : PIPE_MTE3), "wrong producer pipeline");
    core->cross(id, true);
}
inline void CrossCoreWaitFlag(int id) { core->cross(id, false); }

using F = View<float>;
inline void Adds(F d, F a, float s, int n) {
    for (int i = 0; i < n; ++i) d.put(i, a.GetValue(i) + s);
}
inline void Muls(F d, F a, float s, int n) {
    for (int i = 0; i < n; ++i) d.put(i, a.GetValue(i) * s);
}
inline void Add(F d, F a, F b, int n) {
    for (int i = 0; i < n; ++i) d.put(i, a.GetValue(i) + b.GetValue(i));
}
inline void Sub(F d, F a, F b, int n) {
    for (int i = 0; i < n; ++i) d.put(i, a.GetValue(i) - b.GetValue(i));
}
inline void Exp(F d, F a, int n) {
    for (int i = 0; i < n; ++i) d.put(i, std::exp(a.GetValue(i)));
}
} // namespace AscendC

namespace tl::ascend {
using history::View;
using history::core;
using history::require;

template<class T> void Fill(View<T> d, T value, int n) {
    require(n == d.size, "unexpected fill extent");
    for (int i = 0; i < n; ++i) d.put(i, value);
}
template<class T, int W, int H> void copy_gm_to_l1(
        View<T> dst, View<T> src, int stride, int rows, int cols, bool clear) {
    static_assert(W == 128 && H == 128 && std::is_same_v<T, half>);
    require(core->matrix() && clear && rows == H && cols == W && stride == W &&
            dst.size == W*H, "unexpected GM to L1 shape");
    core->transfer(src, W*H, false);
    std::memcpy(dst.data, src.data, W*H*sizeof(T));
}
template<class T, int W, int H = 1> void copy_gm_to_ub(
        View<T> dst, View<T> src, int stride, int rows, int cols, T pad) {
    static_assert(W == 128 && (H == 1 || H == 64));
    require(!core->matrix() && rows == H && cols == W && dst.size == W*H && pad == 0 &&
            stride == (H == 1 ? 2048 : W), "unexpected GM to UB shape");
    core->transfer(src, W*H, false);
    std::memcpy(dst.data, src.data, W*H*sizeof(T));
}
template<class T, int W, int H> void copy_ub_to_gm(
        View<T> dst, View<T> src, int stride, int rows, int cols) {
    static_assert(W == 128 && H == 64 && std::is_same_v<T, half>);
    require(!core->matrix() && rows == H && cols == W && stride == W &&
            src.size == W*H, "unexpected UB to GM shape");
    core->transfer(dst, W*H, true);
    std::memcpy(dst.data, src.data, W*H*sizeof(T));
}
template<class Out, class In, int N> void copy_ub_to_ub(
        View<Out> dst, View<In> src, int h, int w, int stride, int h2, int w2, int stride2) {
    static_assert(N == 64 || N == 8192);
    require(h == (N == 64 ? 1 : 64) && w == (N == 64 ? 64 : 128) && stride == 128 &&
            h == h2 && w == w2 && stride2 == w && src.size >= N && dst.size == N,
            "unexpected UB conversion shape");
    for (int i = 0; i < N; ++i) dst.put(i, static_cast<Out>(src.GetValue(i)));
}
template<class In, class Out, class Layout, int M, int N, int Relu>
void copy_l0c_to_gm(View<Out> dst, View<In> src, int stride, int rows, int cols, int mode) {
    static_assert(M == 128 && N == 128 && Relu == 0 && std::is_same_v<Layout, layout::RowMajor>);
    static_assert(std::is_same_v<In, float> && std::is_same_v<Out, half>);
    require(core->matrix() && rows == M && cols == N && stride == N &&
            mode == 0 && src.size == M*N, "unexpected L0C to GM shape");
    core->transfer(dst, M*N, true);
    for (int i = 0; i < M*N; ++i) dst.put(i, static_cast<Out>(src.GetValue(i)));
}

// Logical matrices throughout. Both inputs were stored as FP16. W*S uses W
// directly and the second product uses the transpose of the scaled keys.
template<class In, class Out, int M, int N, int K, bool TA, bool TB, int Tile>
void gemm_v0(View<In> a, View<In> b, View<Out> dst,
             AscendC::TBuf<AscendC::TPosition::A2>&,
             AscendC::TBuf<AscendC::TPosition::B2>&, bool init, int k) {
    static_assert(M == 128 && N == 128 && K == 128 && Tile == K && !TB);
    static_assert(std::is_same_v<In, half> && std::is_same_v<Out, float>);
    require(core->matrix() && init && k == K && a.size == M*K && b.size == K*N &&
            dst.size == M*N && core->event % 4 == (TA ? 2 : 0), "unexpected GEMM");
    if (!TA) ++core->team.products;
    std::array<float, K*N> rhs;
    for (int i = 0; i < K*N; ++i) rhs[i] = float(b.GetValue(i));
    for (int row = 0; row < M; ++row) {
        float acc[N]{};
        for (int inner = 0; inner < K; ++inner) {
            float left = float(a.GetValue(TA ? inner*M + row : row*K + inner));
            for (int col = 0; col < N; ++col) acc[col] += left * rhs[inner*N + col];
        }
        for (int col = 0; col < N; ++col) dst.put(row*N + col, acc[col]);
    }
}
} // namespace tl::ascend

namespace history {
inline void run_worker(Team& team, int worker) {
    Core local{team, worker};
    local.event = int(team.zero_first);
    core = &local;
    try {
        auto gm = team.gm;
        main_kernel(gm[0], gm[1], gm[2], gm[3], gm[4], gm[5], gm[6],
                    gm[7], gm[8], gm[9], gm[10], 0);
        require(local.bindings == slots && local.event == 4 * chunks &&
                local.pending == -1 && local.seen == local.expected(), "incomplete kernel");
    } catch (const std::exception& e) {
        team.cancel(e.what());
    }
    core = nullptr;
}
} // namespace history

// Call with the 11 contiguous, distinct tensors from opt_gdn_full.py.
// Return byte counts for WS3/S/FS stores and state loads, then the number
// of completed (head, chunk, flag) rendezvous, not individual flag calls.
// The final three counters report W reads, WS1 read+write bytes and W*S GEMMs.
extern "C" int replay(void* k, void* w, void* u, void* g, void* ws1, void* ws2,
                      void* ws3, void* ws4, void* s, void* v, void* fs,
                      int candidate, uint64_t* metrics) {
    using namespace history;
    try {
        void* gm[slots] = {k, w, u, g, ws1, ws2, ws3, ws4, s, v, fs};
        require(metrics && candidate >= 0 && candidate <= 2, "invalid replay arguments");
        for (int i = 0; i < 8; ++i) metrics[i] = 0;
        for (int i = 0; i < slots; ++i) {
            require(gm[i], "null GM slot");
            for (int j = 0; j < i; ++j) {
                auto a = reinterpret_cast<uintptr_t>(gm[i]);
                auto b = reinterpret_cast<uintptr_t>(gm[j]);
                require(a + length[i]*(i == G ? 4 : 2) <= b || b + length[j]*(j == G ? 4 : 2) <= a,
                        "overlapping GM allocations");
            }
        }
        for (int h = 0; h < heads; ++h) {
            Team team{gm, h, bool(candidate), candidate == 2};
            team.completed = int(team.zero_first); // no epoch 0 rendezvous in this mode
            std::array<std::jthread, 3> workers;
            try {
                for (int i = 0; i < 3; ++i)
                    workers[i] = std::jthread([&team, i] { run_worker(team, i); });
            } catch (...) {
                team.cancel("failed to start worker");
                throw;
            }
            for (auto& thread : workers) thread.join();
            if (team.failed || team.completed != 4*chunks) return 1;
            for (const auto& counts : team.bytes)
                for (int i = 0; i < 4; ++i) metrics[i] += counts[i];
            metrics[4] += team.completed - int(team.zero_first);
            metrics[5] += team.w_reads;
            for (auto n : team.ws1_bytes) metrics[6] += n;
            metrics[7] += team.products;
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "history replay failed: %s\n", e.what());
        return 2;
    }
}
