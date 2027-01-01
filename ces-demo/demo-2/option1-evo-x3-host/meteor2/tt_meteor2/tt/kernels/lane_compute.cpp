// SPDX-License-Identifier: Apache-2.0
// lane_argmax (tt/fused.py), compute: x = a + b in fp32 DEST (the SFPU add of ttnn.add on fp32 tiles), packed for the
// writer (rows 0..15) and the reader (rows 16..31), which take the per-row argmax.
#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/pack.h"
#include "api/compute/cb_api.h"

constexpr uint32_t NB = get_compile_time_arg_val(0);
constexpr uint32_t NC = get_compile_time_arg_val(1);
constexpr uint32_t GX = get_compile_time_arg_val(2);
constexpr uint32_t cb_a = get_compile_time_arg_val(3);
constexpr uint32_t cb_b = get_compile_time_arg_val(4);
constexpr uint32_t cb_x = get_compile_time_arg_val(5);
constexpr uint32_t cb_x2 = get_compile_time_arg_val(6);   // the same tile for the reader (rows 16..31 of the argmax)

void kernel_main() {
    const uint32_t ci = get_absolute_logical_y() * GX + get_absolute_logical_x();
    if (ci >= NC || ci >= NB) {
        return;
    }
    compute_kernel_hw_startup(cb_a, cb_x);
    for (uint32_t b = ci; b < NB; b += NC) {
        cb_wait_front(cb_a, 1);
        cb_wait_front(cb_b, 1);
        tile_regs_acquire();
        copy_tile_init(cb_a);
        copy_tile(cb_a, 0, 0);
        copy_tile_init(cb_b);
        copy_tile(cb_b, 0, 1);
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);
        tile_regs_commit();
        cb_pop_front<true>(cb_a, 1);
        cb_pop_front<true>(cb_b, 1);
        cb_reserve_back(cb_x, 1);
        cb_reserve_back(cb_x2, 1);
        tile_regs_wait();
        pack_tile(0, cb_x);
        pack_tile(0, cb_x2);
        tile_regs_release();
        cb_push_back(cb_x, 1);
        cb_push_back(cb_x2, 1);
    }
}
