// SPDX-License-Identifier: Apache-2.0
// polar (tt/fused.py), compute: per column, the KCH chunks of [32 rows h x 64] staging blocks are tilized (P: depth
// probabilities, rows h x bins; C: context, rows h x channels), P's two tiles transposed (bins x h), then
// out = sum_k P_k^T C_k as 2 x 2 output tiles (bins x channels) accumulated over the chunks in fp32 DEST at HiFi4 and
// packed once to bf16 (what ttnn.matmul of the permuted maps does).
#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tilize.h"
#include "api/compute/transpose_wh.h"
#include "api/compute/cb_api.h"

constexpr uint32_t ITEMS = get_compile_time_arg_val(0);
constexpr uint32_t NC = get_compile_time_arg_val(1);
constexpr uint32_t GX = get_compile_time_arg_val(2);
constexpr uint32_t cb_ps = get_compile_time_arg_val(3);
constexpr uint32_t cb_cs = get_compile_time_arg_val(4);
constexpr uint32_t cb_pt = get_compile_time_arg_val(5);   // P tiles of one chunk (2)
constexpr uint32_t cb_ptt = get_compile_time_arg_val(6);  // P^T tiles of the column: chunk k, bin block bi at k * 2 + bi
constexpr uint32_t cb_ct = get_compile_time_arg_val(7);   // C tiles of the column: chunk k, channel block cj at k * 2 + cj
constexpr uint32_t cb_out = get_compile_time_arg_val(8);  // 4 output tiles: bi * 2 + cj
constexpr uint32_t KCH = get_compile_time_arg_val(9);

void kernel_main() {
    const uint32_t ci = get_absolute_logical_y() * GX + get_absolute_logical_x();
    if (ci >= NC || ci >= ITEMS) {
        return;
    }
    compute_kernel_hw_startup(cb_ps, cb_pt);
    for (uint32_t item = ci; item < ITEMS; item += NC) {
        for (uint32_t s = 0; s < 16; ++s) {
            for (uint32_t k = 0; k < KCH; ++k) {
                // P chunk -> 2 tiles (h x bins), then transposed into cb_ptt
                pack_reconfig_data_format(cb_pt);
                fast_tilize_init_with_dt(cb_ps, 2, cb_pt);
                cb_wait_front(cb_ps, 2);
                cb_reserve_back(cb_pt, 2);
                fast_tilize_block(cb_ps, 2, cb_pt, 0, 0);
                cb_push_back(cb_pt, 2);
                cb_pop_front<true>(cb_ps, 2);
                fast_tilize_uninit(cb_ps, cb_pt);
                // C chunk -> 2 tiles (h x channels) appended to cb_ct
                pack_reconfig_data_format(cb_ct);
                fast_tilize_init_with_dt(cb_cs, 2, cb_ct);
                cb_wait_front(cb_cs, 2);
                cb_reserve_back(cb_ct, 2);
                fast_tilize_block(cb_cs, 2, cb_ct, 0, 0);
                cb_push_back(cb_ct, 2);
                cb_pop_front<true>(cb_cs, 2);
                fast_tilize_uninit(cb_cs, cb_ct);
                // transpose the two P tiles
                cb_wait_front(cb_pt, 2);
                cb_reserve_back(cb_ptt, 2);
                reconfig_data_format_srca(cb_pt);
                pack_reconfig_data_format(cb_ptt);
                transpose_wh_init_short(cb_pt);
                for (uint32_t bi = 0; bi < 2; ++bi) {
                    tile_regs_acquire();
                    transpose_wh_tile(cb_pt, bi, 0);
                    tile_regs_commit();
                    tile_regs_wait();
                    pack_tile(0, cb_ptt);
                    tile_regs_release();
                }
                cb_push_back(cb_ptt, 2);
                cb_pop_front<true>(cb_pt, 2);
            }
            // out[bi][cj] = sum_k P^T[bi][k] C[k][cj]
            cb_wait_front(cb_ptt, 2 * KCH);
            cb_wait_front(cb_ct, 2 * KCH);
            cb_reserve_back(cb_out, 4);
            reconfig_data_format(cb_ct, cb_ptt);      // matmul: in1 -> srcA, in0 -> srcB
            pack_reconfig_data_format(cb_out);
            mm_init_short(cb_ptt, cb_ct);
            tile_regs_acquire();
            for (uint32_t bi = 0; bi < 2; ++bi) {
                for (uint32_t cj = 0; cj < 2; ++cj) {
                    for (uint32_t k = 0; k < KCH; ++k) {
                        matmul_tiles(cb_ptt, cb_ct, k * 2 + bi, k * 2 + cj, bi * 2 + cj);
                    }
                }
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t i = 0; i < 4; ++i) {
                pack_tile(i, cb_out);
            }
            tile_regs_release();
            cb_push_back(cb_out, 4);
            cb_pop_front<true>(cb_ptt, 2 * KCH);
            cb_pop_front<true>(cb_ct, 2 * KCH);
        }
    }
}
