// Independent, synchronous CPU model of one four-tap depthwise convolution.
// No device headers, scheduling runtime or FLA implementation is linked.
#include <algorithm>
#include <array>
#include <bit>
#include <bitset>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace {
using BF = uint16_t;
constexpr int channels = 8192, head = 128, history = 3, block = 32 / sizeof(BF);
enum Count { Live, History, Tail, Pairs, Reloads, Output, State, Z, Tasks, First, Last, Size };

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

float wide(BF v) {
    return std::bit_cast<float>(uint32_t(v) << 16);
}

BF activate(float s) {
    const float value = s / (1.f + std::exp(-s));
    const uint32_t bits = std::bit_cast<uint32_t>(value);
    if (std::isnan(value)) return BF((bits >> 16) | 0x40u);
    return BF((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}

template<int Rows, int Columns>
struct Replay {
    static_assert(channels % Columns == 0 && Columns % block == 0);
    const BF *x, *weights, *storage;
    uint64_t storage_size, offset;
    int stride;
    BF* y;
    uint64_t* counts;
    std::bitset<Rows * channels> live, written;
    std::bitset<history * channels> updated;
    std::array<BF, history * channels> initial, next;
    std::array<BF, (history + 3) * Columns> local;

    // Compute the transfer address from 32-byte block lengths and gaps. Check
    // against the torch storage base, element offset and logical token bounds
    // independently, including reads made solely for history and writeback.
    void load(int token, int column, int rows, BF* dst, Count kind) {
        constexpr int blocks = Columns / block;
        const int gap = (stride - Columns) / block;
        check(token >= 0 && token + rows <= Rows && column >= 0 &&
              column + Columns <= channels && gap >= 0 && gap <= 65535,
              "invalid input region");
        int pos = token * stride + column;
        for (int i = 0; i < rows; ++i, pos += (blocks + gap) * block) {
            const int row = token + i;
            const int start = pos - row * stride;
            if (start < 0 || start + Columns > channels) {
                ++counts[Z];
                throw std::runtime_error("QKV transfer enters the gap or another token");
            }
            const uint64_t at = offset + row * stride + column;
            check(at + Columns <= storage_size && x + pos == storage + at,
                  "QKV view address mismatch");
            if (kind == Live) {
                for (int j = 0; j < Columns; ++j) {
                    const int index = row * channels + start + j;
                    check(!live.test(index), "duplicate current input");
                    live.set(index);
                }
            }
            std::memcpy(dst + i * Columns, x + pos, Columns * sizeof(BF));
            counts[kind] += Columns * sizeof(BF);
            counts[First] = std::min(counts[First], at);
            counts[Last] = std::max(counts[Last], at + Columns - 1);
        }
        if (kind == Live && rows == 2) ++counts[Pairs];
        if (kind == Tail) ++counts[Reloads];
    }

    void convolve(int begin, int length, int column) {
        for (int i = 0; i < Columns; ++i) {
            const int c = column + i;
            const float w0 = wide(weights[c]), w1 = wide(weights[channels + c]);
            const float w2 = wide(weights[2 * channels + c]), w3 = wide(weights[3 * channels + c]);
            const float a = wide(local[i]), b = wide(local[Columns + i]), d = wide(local[2 * Columns + i]);
            // The first sum belongs to the current output. Two more partial
            // sums represent the next two windows in the prefill task.
            float current = (a * w0 + b * w1) + d * w2;
            float later = b * w0 + d * w1, last = d * w0;
            for (int t = 0; t < length; ++t) {
                const float sample = wide(local[(history + t) * Columns + i]);
                const BF staged = activate(current + sample * w3);
                if constexpr (Rows > 1) {
                    current = sample * w2 + later;
                    later = sample * w1 + last;
                    last = sample * w0;
                }
                // For UPDATE with one row this is simply channel c.
                const int index = ((c / head) * Rows + begin + t) * head + c % head;
                check(!written.test(index), "duplicate convolution output");
                written.set(index);
                y[index] = staged;
            }
        }
    }

    void run(BF* state) {
        std::fill_n(counts, Size, 0);
        counts[First] = storage_size;
        check(offset <= storage_size && storage_size - offset >= (Rows - 1) * stride + channels &&
              x == storage + offset, "incomplete QKV view");
        std::copy_n(state, initial.size(), initial.begin());
        for (int begin = 0; begin < Rows; begin += 3) {
            const int length = std::min(3, Rows - begin);
            for (int col = 0; col < channels; col += Columns) {
                ++counts[Tasks];
                for (int h = 0; h < history; ++h) {
                    BF* dst = local.data() + h * Columns;
                    if (begin == 0) std::copy_n(initial.data() + h * channels + col, Columns, dst);
                    else load(begin - history + h, col, 1, dst, History);
                }
                load(begin, col, 1, local.data() + history * Columns, Live);
                if (length > 1)
                    load(begin + 1, col, length - 1, local.data() + (history + 1) * Columns, Live);
                convolve(begin, length, col);
                if (begin + length != Rows) continue;

                const BF* tail = local.data() + Columns;  // UPDATE keeps old rows 1,2 and current X.
                if constexpr (Rows == 64) {
                    // 64 mod 3 = 1. The final task must reload all three raw rows.
                    load(Rows - history, col, history, local.data(), Tail);
                    tail = local.data();
                }
                for (int h = 0; h < history; ++h) {
                    const int index = h * channels + col;
                    for (int j = 0; j < Columns; ++j) {
                        check(!updated.test(index + j), "duplicate history write");
                        updated.set(index + j);
                    }
                    std::copy_n(tail + h * Columns, Columns, next.data() + index);
                }
            }
        }
        check(live.all() && written.all() && updated.all(), "incomplete convolution coverage");
        counts[Output] = written.count();
        counts[State] = updated.count();
        std::copy(next.begin(), next.end(), state);
    }
};
}  // namespace

extern "C" int conv(const BF* x, const BF* weights, BF* state, BF* y, int rows, int stride,
                    const BF* storage, uint64_t storage_size, uint64_t offset, uint64_t* counts) {
    try {
        check(x && weights && state && y && storage && counts &&
              (stride == channels || stride == 12288) && (rows == 64 || rows == 1),
              "unsupported convolution arguments");
        if (rows == 64)
            Replay<64, 4096>{x, weights, storage, storage_size, offset, stride, y, counts}.run(state);
        else
            Replay<1, 512>{x, weights, storage, storage_size, offset, stride, y, counts}.run(state);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "convolution replay failed: %s\n", e.what());
        return 1;
    }
}
