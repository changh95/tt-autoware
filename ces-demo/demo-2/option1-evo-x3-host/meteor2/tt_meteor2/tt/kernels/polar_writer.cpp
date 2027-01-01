// SPDX-License-Identifier: Apache-2.0
// polar (tt/fused.py), writer: a column's 4 output tiles (bins b x channels c) as the 64 rows (n, b, w) of the
// row-major [N, 64, W, 64] lift table (row page (n * 64 + b) * W + w, 128 B): row b of tile (b / 32, cj) is the face
// row b % 32 (faces 0-1 or 2-3), 2 x 32 B per tile.
#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

constexpr uint32_t ITEMS = get_compile_time_arg_val(0);
constexpr uint32_t W = get_compile_time_arg_val(1);
constexpr uint32_t WB = get_compile_time_arg_val(2);
constexpr uint32_t NC = get_compile_time_arg_val(3);
constexpr uint32_t GX = get_compile_time_arg_val(4);
constexpr uint32_t cb_out = get_compile_time_arg_val(5);
constexpr auto o_args = TensorAccessorArgs<6>();
constexpr uint32_t TB16 = 2048;

void kernel_main() {
    const uint32_t ci = get_absolute_logical_y() * GX + get_absolute_logical_x();
    if (ci >= NC || ci >= ITEMS) {
        return;
    }
    const auto o_acc = TensorAccessor(o_args, get_common_arg_val<uint32_t>(0), 128);
    for (uint32_t item = ci; item < ITEMS; item += NC) {
        const uint32_t n = item / (WB * 2);
        const uint32_t wb = (item / 2) % WB;
        const uint32_t half = item % 2;
        for (uint32_t s = 0; s < 16; ++s) {
            const uint32_t w = wb * 32 + half * 16 + s;
            cb_wait_front(cb_out, 4);
            const uint32_t src = get_read_ptr(cb_out);
            for (uint32_t b = 0; b < 64; ++b) {
                const uint32_t bi = b >> 5;
                const uint32_t r = b & 31;
                const uint32_t fo = (r < 16) ? r * 32 : 1024 + (r - 16) * 32;   // face 0 / 2 row
                const uint64_t dst = o_acc.get_noc_addr((n * 64 + b) * W + w);
                for (uint32_t cj = 0; cj < 2; ++cj) {
                    const uint32_t t = src + (bi * 2 + cj) * TB16 + fo;
                    noc_async_write(t, dst + cj * 64, 32);          // channels cj*32 + 0..15
                    noc_async_write(t + 512, dst + cj * 64 + 32, 32); // channels cj*32 + 16..31
                }
            }
            noc_async_write_barrier();
            cb_pop_front(cb_out, 4);
        }
    }
}
