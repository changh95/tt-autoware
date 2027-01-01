// SPDX-License-Identifier: Apache-2.0
// polar (tt/fused.py), reader. Work item = (camera n, column block wb of 32, half): the 16 image columns
// w = wb * 32 + half * 16 + s share the tile rows t = (n * H + h) * WB + wb of the depth probabilities and the context
// (bf16 TILE [N * H * W, 64]: 2 tiles per tile row), and only one 1 KB half of each tile (faces 0-1 or 2-3: tile
// rows half * 16 .. + 15). The item's halves of all H tile rows go to L1 once (H x 2 tiles x 2 maps x 1 KB), then per
// column s and chunk k of 32 rows h the column's rows are copied out of them (4 face-row segments of 32 B per map and
// h) into [32 x 64] row-major staging blocks (rows h >= H zero), the compute kernel's tilize input.
#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

constexpr uint32_t ITEMS = get_compile_time_arg_val(0);
constexpr uint32_t H = get_compile_time_arg_val(1);       // image rows (162)
constexpr uint32_t WB = get_compile_time_arg_val(2);      // column blocks of 32 per row (9)
constexpr uint32_t NC = get_compile_time_arg_val(3);
constexpr uint32_t GX = get_compile_time_arg_val(4);
constexpr uint32_t cb_scr = get_compile_time_arg_val(5);  // H * 4 half tiles (1 KB)
constexpr uint32_t cb_ps = get_compile_time_arg_val(6);   // staging, probabilities: 2 pages of 2 KB
constexpr uint32_t cb_cs = get_compile_time_arg_val(7);   // staging, context
constexpr uint32_t KCH = get_compile_time_arg_val(8);     // chunks of 32 rows (6)
constexpr auto p_args = TensorAccessorArgs<9>();
constexpr auto c_args = TensorAccessorArgs<p_args.next_compile_time_args_offset()>();
constexpr uint32_t TB16 = 2048;
constexpr uint32_t HALF = 1024;

void kernel_main() {
    const uint32_t ci = get_absolute_logical_y() * GX + get_absolute_logical_x();
    if (ci >= NC || ci >= ITEMS) {
        return;
    }
    const auto p_acc = TensorAccessor(p_args, get_common_arg_val<uint32_t>(0), TB16);
    const auto c_acc = TensorAccessor(c_args, get_common_arg_val<uint32_t>(1), TB16);
    const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
    cb_reserve_back(cb_scr, H * 4);
    const uint32_t scr = get_write_ptr(cb_scr);              // [h][map 0 = p, 1 = c][tile j] x 1 KB
    for (uint32_t item = ci; item < ITEMS; item += NC) {
        const uint32_t n = item / (WB * 2);
        const uint32_t wb = (item / 2) % WB;
        const uint32_t half = item % 2;
        for (uint32_t h = 0; h < H; ++h) {
            const uint32_t t = (n * H + h) * WB + wb;
            for (uint32_t j = 0; j < 2; ++j) {
                noc_async_read(p_acc.get_noc_addr(2 * t + j) + half * HALF, scr + ((h * 2 + 0) * 2 + j) * HALF, HALF);
                noc_async_read(c_acc.get_noc_addr(2 * t + j) + half * HALF, scr + ((h * 2 + 1) * 2 + j) * HALF, HALF);
            }
        }
        noc_async_read_barrier();
        for (uint32_t s = 0; s < 16; ++s) {
            for (uint32_t k = 0; k < KCH; ++k) {
                cb_reserve_back(cb_ps, 2);
                cb_reserve_back(cb_cs, 2);
                const uint32_t ps = get_write_ptr(cb_ps);
                const uint32_t cs = get_write_ptr(cb_cs);
                for (uint32_t hh = 0; hh < 32; ++hh) {
                    const uint32_t h = k * 32 + hh;
                    if (h < H) {
                        for (uint32_t j = 0; j < 2; ++j) {
                            const uint32_t sp = scr + ((h * 2 + 0) * 2 + j) * HALF + s * 32;
                            const uint32_t sc = scr + ((h * 2 + 1) * 2 + j) * HALF + s * 32;
                            const uint32_t dp = ps + hh * 128 + j * 64;
                            const uint32_t dc = cs + hh * 128 + j * 64;
                            noc_async_read(get_noc_addr(sp), dp, 32);           // face A: channels j*32 + 0..15
                            noc_async_read(get_noc_addr(sp + 512), dp + 32, 32); // face B: channels j*32 + 16..31
                            noc_async_read(get_noc_addr(sc), dc, 32);
                            noc_async_read(get_noc_addr(sc + 512), dc + 32, 32);
                        }
                    } else {
                        noc_async_read(zeros, ps + hh * 128, 128);
                        noc_async_read(zeros, cs + hh * 128, 128);
                    }
                }
                noc_async_read_barrier();
                cb_push_back(cb_ps, 2);
                cb_push_back(cb_cs, 2);
            }
        }
    }
}
