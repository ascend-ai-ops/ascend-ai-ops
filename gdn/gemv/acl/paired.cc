// SPDX-License-Identifier: Apache-2.0
// Build this translation unit alone. It also exports the original project().
#include "../neon.cc"

namespace {

constexpr int block_width = 640;
static_assert(hidden == 4 * block_width && block_width % 16 == 0);

inline uint16_t merge_block(const Quad (&s)[4], uint16_t previous) {
    // Keep the current block in FP32 until the previous BF16 result is added.
    const float partial = horizontal(add(add(s[0], s[1]), add(s[2], s[3])));
    return round_bf16(partial + expand(previous));
}

inline Projection paired_blocks(const uint16_t* x, const uint16_t* gate) {
    const uint16_t* up = gate + mid * hidden;
    Projection result{};
    for (int start = 0; start < hidden; start += block_width) {
        Quad a[4]{}, b[4]{};
        for (int k = start; k < start + block_width; k += 16) {
            const Eight left = load8(x + k);
            accumulate(a[0], a[1], left, gate + k);
            accumulate(b[0], b[1], left, up + k);
            const Eight right = load8(x + k + 8);
            accumulate(a[2], a[3], right, gate + k + 8);
            accumulate(b[2], b[3], right, up + k + 8);
        }
        result.first = merge_block(a, result.first);
        result.second = merge_block(b, result.second);
    }
    return result;
}

}  // namespace

extern "C" int project_acl(const uint16_t* x, const uint16_t* w,
                           uint16_t* scratch, uint16_t* out) {
    if (!x || !w || !out) return 1;
    for (int i = 0; i < mid; ++i) {
        const Projection y = paired_blocks(x, w + i * hidden);
        if (scratch) {
            scratch[i] = y.first;
            scratch[mid + i] = y.second;
        }
        out[i] = activate(y.first, y.second);
    }
    return 0;
}
