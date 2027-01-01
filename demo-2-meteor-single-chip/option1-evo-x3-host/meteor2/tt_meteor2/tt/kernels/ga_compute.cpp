// SPDX-License-Identifier: Apache-2.0
// gather_add (tt/fused.py), compute: the block's gathered rows tilized ([32 x C] -> C / 32 tiles); with HAS_Z the
// tiles plus z (FPU add, fp32 DEST, one bf16 rounding when packed), else the tilized rows as they are.
#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tilize.h"
#include "api/compute/cb_api.h"

constexpr uint32_t NB = get_compile_time_arg_val(0);
constexpr uint32_t TW = get_compile_time_arg_val(1);
constexpr uint32_t NC = get_compile_time_arg_val(2);
constexpr uint32_t GX = get_compile_time_arg_val(3);
constexpr uint32_t cb_rm = get_compile_time_arg_val(4);
constexpr uint32_t cb_z = get_compile_time_arg_val(5);
constexpr uint32_t cb_x = get_compile_time_arg_val(6);
constexpr uint32_t cb_out = get_compile_time_arg_val(7);
constexpr uint32_t HAS_Z = get_compile_time_arg_val(8);
constexpr uint32_t HAS_MM = get_compile_time_arg_val(9);  // out = h W + b + x: matmuls (x through identity rows)
constexpr uint32_t ZT = get_compile_time_arg_val(10);
constexpr uint32_t WT = get_compile_time_arg_val(11);
constexpr uint32_t cb_w = get_compile_time_arg_val(12);
constexpr uint32_t cb_one = get_compile_time_arg_val(13);

void kernel_main() {
    const uint32_t ci = get_absolute_logical_y() * GX + get_absolute_logical_x();
    if (ci >= NC || ci >= NB) {
        return;
    }
    constexpr uint32_t cb_t = (HAS_Z || HAS_MM) ? cb_x : cb_out;    // tilize target
    compute_kernel_hw_startup(cb_rm, cb_t);
    if constexpr (HAS_MM) {
        cb_wait_front(cb_w, WT);
        cb_wait_front(cb_one, 1);
    }
    for (uint32_t b = ci; b < NB; b += NC) {
        pack_reconfig_data_format(cb_t);
        fast_tilize_init_with_dt(cb_rm, TW, cb_t);
        cb_wait_front(cb_rm, TW);
        cb_reserve_back(cb_t, TW);
        fast_tilize_block(cb_rm, TW, cb_t, 0, 0);
        cb_push_back(cb_t, TW);
        cb_pop_front<true>(cb_rm, TW);
        fast_tilize_uninit(cb_rm, cb_t);
        if constexpr (HAS_MM) {
            // weight tiles: h rows (ZT x TW), the bias row (TW), identity rows for x (TW x TW); tile (k, n) at k TW + n
            cb_wait_front(cb_x, TW);
            cb_wait_front(cb_z, ZT);
            reconfig_data_format(cb_w, cb_x);      // matmul: in1 -> srcA, in0 -> srcB
            mm_init_short(cb_x, cb_w);
            pack_reconfig_data_format(cb_out);
            cb_reserve_back(cb_out, TW);
            tile_regs_acquire();
            for (uint32_t n = 0; n < TW; ++n) {
                for (uint32_t k = 0; k < ZT; ++k) {
                    matmul_tiles(cb_z, cb_w, k, k * TW + n, n);
                }
                matmul_tiles(cb_one, cb_w, 0, ZT * TW + n, n);
                for (uint32_t t = 0; t < TW; ++t) {
                    matmul_tiles(cb_x, cb_w, t, (ZT + 1 + t) * TW + n, n);
                }
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t n = 0; n < TW; ++n) {
                pack_tile(n, cb_out);
            }
            tile_regs_release();
            cb_push_back(cb_out, TW);
            cb_pop_front<true>(cb_x, TW);
            cb_pop_front<true>(cb_z, ZT);
        } else if constexpr (HAS_Z) {
            cb_wait_front(cb_x, TW);
            cb_wait_front(cb_z, TW);
            cb_reserve_back(cb_out, TW);
            reconfig_data_format(cb_x, cb_z);
            add_tiles_init(cb_x, cb_z);
            for (uint32_t j = 0; j < TW; ++j) {
                tile_regs_acquire();
                add_tiles(cb_x, cb_z, j, j, 0);
                tile_regs_commit();
                tile_regs_wait();
                pack_reconfig_data_format(cb_out);
                pack_tile(0, cb_out);
                tile_regs_release();
            }
            cb_push_back(cb_out, TW);
            cb_pop_front<true>(cb_x, TW);
            cb_pop_front<true>(cb_z, TW);
        }
    }
}
