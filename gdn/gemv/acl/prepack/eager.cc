// SPDX-License-Identifier: Apache-2.0
// One TU. Keep the earlier FP32 activation path separate from vLLM CPU eager.
#include "../paired.cc"

extern "C" int project_eager(const uint16_t* x, const uint16_t* w,
                             uint16_t* scratch, uint16_t* out) {
    if (!x || !w || !out) return 1;
    for (int i = 0; i < mid; ++i) {
        const Projection y = paired_blocks(x, w + i * hidden);
        if (scratch) {
            scratch[i] = y.first;
            scratch[mid + i] = y.second;
        }
        // Eager F.silu returns BF16 before multiplying by the BF16 up stream.
        const float g = expand(y.first);
        const uint16_t act = round_bf16(g / (1.0f + std::exp(-g)));
        out[i] = round_bf16(expand(act) * expand(y.second));
    }
    return 0;
}
