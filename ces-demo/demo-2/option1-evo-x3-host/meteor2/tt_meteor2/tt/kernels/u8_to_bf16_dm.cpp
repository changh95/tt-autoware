// SPDX-License-Identifier: Apache-2.0
// Exact uint8 -> bfloat16 ROW_MAJOR conversion using both BRISC (HALF=0) and NCRISC (HALF=1) in parallel (2 * NC
// workers). Works around tt-metal-e2's TypecastRowMajorChunkedProgramFactory restriction (W % 32 == 0) and uint8
// unpack bug on Blackhole.
#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

constexpr uint32_t R = get_compile_time_arg_val(0);
constexpr uint32_t W = get_compile_time_arg_val(1);
constexpr uint32_t NC = get_compile_time_arg_val(2);
constexpr uint32_t GX = get_compile_time_arg_val(3);
constexpr uint32_t HALF = get_compile_time_arg_val(4);
constexpr uint32_t cb_in = get_compile_time_arg_val(5);
constexpr uint32_t cb_out = get_compile_time_arg_val(6);
constexpr uint32_t IN_STRIDE = get_compile_time_arg_val(7);
constexpr uint32_t OUT_STRIDE = get_compile_time_arg_val(8);
constexpr auto x_args = TensorAccessorArgs<9>();
constexpr auto y_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();

static inline uint32_t u8_to_bf16_scalar(uint32_t v) {
    if (!v) {
        return 0u;
    }
    uint32_t e = 0u;
    uint32_t x = v;
    if (x >= 16u) {
        e += 4u;
        x >>= 4u;
    }
    if (x >= 4u) {
        e += 2u;
        x >>= 2u;
    }
    if (x >= 2u) {
        e += 1u;
    }
    return ((127u + e) << 7u) | ((v << (7u - e)) & 0x7Fu);
}

void kernel_main() {
    const uint32_t ci = get_absolute_logical_y() * GX + get_absolute_logical_x();
    if (ci >= NC) {
        return;
    }
    const uint32_t nw = NC * 2u;
    const uint32_t wid = ci * 2u + HALF;
    const uint32_t r0 = wid * R / nw;
    const uint32_t r1 = (wid + 1u) * R / nw;
    if (r0 >= r1) {
        return;
    }

    const auto x_acc = TensorAccessor(x_args, get_common_arg_val<uint32_t>(0));
    const auto y_acc = TensorAccessor(y_args, get_common_arg_val<uint32_t>(1));

    cb_reserve_back(cb_in, 2);
    cb_reserve_back(cb_out, 2);
    const uint32_t in_base = get_write_ptr(cb_in);
    const uint32_t out_base = get_write_ptr(cb_out);

    const uint32_t words = W >> 2u;
    const uint32_t out_bytes = W << 1u;

    // Prefetch first row
    noc_async_read(x_acc.get_noc_addr(r0), in_base, W);
    uint32_t cur = 0u;
    for (uint32_t r = r0; r < r1; ++r) {
        noc_async_read_barrier();
        const uint32_t nxt = cur ^ 1u;
        if (r + 1u < r1) {
            noc_async_read(x_acc.get_noc_addr(r + 1u), in_base + nxt * IN_STRIDE, W);
        }
        if (r >= r0 + 2u) {
            noc_async_writes_flushed();
        }
        const uint32_t* __restrict src = reinterpret_cast<const uint32_t*>(in_base + cur * IN_STRIDE);
        uint32_t* __restrict dst = reinterpret_cast<uint32_t*>(out_base + cur * OUT_STRIDE);
        for (uint32_t i = 0u; i < words; ++i) {
            const uint32_t w = src[i];
            const uint32_t b0 = u8_to_bf16_scalar(w & 0xFFu);
            const uint32_t b1 = u8_to_bf16_scalar((w >> 8u) & 0xFFu);
            const uint32_t b2 = u8_to_bf16_scalar((w >> 16u) & 0xFFu);
            const uint32_t b3 = u8_to_bf16_scalar(w >> 24u);
            dst[2u * i] = b0 | (b1 << 16u);
            dst[2u * i + 1u] = b2 | (b3 << 16u);
        }
        noc_async_write(out_base + cur * OUT_STRIDE, y_acc.get_noc_addr(r), out_bytes);
        cur = nxt;
    }
    noc_async_write_barrier();
}
