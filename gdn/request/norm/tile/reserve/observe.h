// SPDX-License-Identifier: MIT
#pragma once
#include <replay.h>

namespace norm::repeat::compact::scratch {
namespace AscendC {
static thread_local int reservations;
struct TPipe : ::AscendC::TPipe {
    template<::AscendC::TPosition P>
    void InitBuffer(::AscendC::TBuf<P>& buffer, int bytes) {
        ::AscendC::TPipe::InitBuffer(buffer, bytes);
        if constexpr (P == ::AscendC::TPosition::VECCALC) {
            require(bytes == 58304 && buffer.bytes.size() == 58304,
                    "emitted UB size or actual replay allocation differs");
            ++reservations;
        }
    }
};
}  // namespace AscendC

extern "C" int replay_reserve(void* x, void* z, void* w, void* out, uint64_t* counts) {
    AscendC::reservations = 0;
    const int rc = replay_scratch(x, z, w, out, counts);
    return rc || AscendC::reservations != 2 * NORM_TOKENS;
}
}  // namespace norm::repeat::compact::scratch
