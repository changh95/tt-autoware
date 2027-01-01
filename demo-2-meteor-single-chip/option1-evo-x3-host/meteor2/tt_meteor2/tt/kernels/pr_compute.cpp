// SPDX-License-Identifier: Apache-2.0
// polar_rm v2 (tt/fused.py), TRISC compute: 3-phase batched SyncHalf pipeline eliminating 12x tilize init/uninit
// thrash, 6x transpose_wh_init_short thrash, and 4x DEST sync overhead per item:
//   Phase 1: ONE fast_tilize_init_with_dt for all 2 * KCH = 12 chunks (cb_ip -> cb_pt, cb_ic -> cb_ct), 4-tile
//            batched SyncHalf DEST tilize (2 halves per 8-tile chunk instead of 8 single-tile syncs).
//   Phase 2: ONE transpose_wh_init_short for all 8 * KCH = 48 tiles (cb_pt -> cb_ptt), 4-tile batched SyncHalf
//            (12 acquires instead of 48, full MATH/PACK overlap).
//   Phase 3: ONE pack_untilize_dest_init<2, 2> + mm_block_init_short(2, 2, 1) for all 4 columns, with
//            cb_reserve_back(cb_out, 4) placed after tile_regs_commit() for full MATH/PACK overlap.
// Strictly enforces cb_pop_front<true> ([BOS-ARCH-006]) and mop_sync before phase switches.
#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/pack_untilize.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tilize.h"
#include "api/compute/transpose_wh.h"
#include "api/compute/cb_api.h"

constexpr uint32_t ITEMS  = get_compile_time_arg_val(0);
constexpr uint32_t NC     = get_compile_time_arg_val(1);
constexpr uint32_t GX     = get_compile_time_arg_val(2);
constexpr uint32_t cb_ip  = get_compile_time_arg_val(3);
constexpr uint32_t cb_ic  = get_compile_time_arg_val(4);
constexpr uint32_t cb_pt  = get_compile_time_arg_val(5);   // P tiles of the entire item (8 * KCH = 48)
constexpr uint32_t cb_ptt = get_compile_time_arg_val(6);   // P^T tiles of the entire item (8 * KCH = 48)
constexpr uint32_t cb_ct  = get_compile_time_arg_val(7);   // C tiles of the entire item (8 * KCH = 48)
constexpr uint32_t cb_out = get_compile_time_arg_val(8);   // 16 tiles = 1 full item (4 cols x 4 tiles)
constexpr uint32_t KCH    = get_compile_time_arg_val(9);

constexpr uint32_t TW = 8u;

// Tilize one 8-tile row-major chunk in two 4-tile SyncHalf DEST cycles (overlaps MATH and PACK).
ALWI void tilize_chunk_8(uint32_t icb, uint32_t ocb) {
    cb_wait_front(icb, TW);
    cb_reserve_back(ocb, TW);
    UNPACK((llk_unpack_tilize_block(icb, TW, 0)));
    for (uint32_t half = 0; half < 2u; ++half) {
        tile_regs_acquire();
        MATH((llk_math_eltwise_unary_datacopy<A2D, DST_ACCUM_MODE, BroadcastType::NONE, UnpackToDestEn>(0, icb)));
        MATH((llk_math_eltwise_unary_datacopy<A2D, DST_ACCUM_MODE, BroadcastType::NONE, UnpackToDestEn>(1, icb)));
        MATH((llk_math_eltwise_unary_datacopy<A2D, DST_ACCUM_MODE, BroadcastType::NONE, UnpackToDestEn>(2, icb)));
        MATH((llk_math_eltwise_unary_datacopy<A2D, DST_ACCUM_MODE, BroadcastType::NONE, UnpackToDestEn>(3, icb)));
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, ocb);
        pack_tile(1, ocb);
        pack_tile(2, ocb);
        pack_tile(3, ocb);
        tile_regs_release();
    }
    cb_pop_front<true>(icb, TW);
    cb_push_back(ocb, TW);
}

void kernel_main() {
    const uint32_t ci = get_absolute_logical_y() * GX + get_absolute_logical_x();
    if (ci >= NC || ci >= ITEMS) {
        return;
    }

    compute_kernel_hw_startup(cb_ip, cb_pt);

    for (uint32_t item = ci; item < ITEMS; item += NC) {
        // ---- Phase 1: ONE tilize init/uninit for all 2 * KCH = 12 chunks (cb_ip -> cb_pt, cb_ic -> cb_ct)
        MATH((mop_sync()));
        UNPACK((mop_sync()));
        PACK((mop_sync()));
        pack_reconfig_data_format(cb_pt);
        fast_tilize_init_with_dt(cb_ip, TW, cb_pt);
        for (uint32_t k = 0; k < KCH; ++k) {
            tilize_chunk_8(cb_ip, cb_pt);
            tilize_chunk_8(cb_ic, cb_ct);
        }
        MATH((mop_sync()));
        UNPACK((mop_sync()));
        PACK((mop_sync()));
        fast_tilize_uninit(cb_ip, cb_pt);

        // ---- Phase 2: ONE transpose_wh_init_short for all 8 * KCH = 48 tiles, 4-tile SyncHalf batched
        cb_wait_front(cb_pt, TW * KCH);
        cb_reserve_back(cb_ptt, TW * KCH);
        reconfig_data_format_srca(cb_pt);
        pack_reconfig_data_format(cb_ptt);
        transpose_wh_init_short(cb_pt);
        for (uint32_t t0 = 0; t0 < TW * KCH; t0 += 4u) {
            tile_regs_acquire();
            transpose_wh_tile(cb_pt, t0 + 0u, 0u);
            transpose_wh_tile(cb_pt, t0 + 1u, 1u);
            transpose_wh_tile(cb_pt, t0 + 2u, 2u);
            transpose_wh_tile(cb_pt, t0 + 3u, 3u);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0u, cb_ptt);
            pack_tile(1u, cb_ptt);
            pack_tile(2u, cb_ptt);
            pack_tile(3u, cb_ptt);
            tile_regs_release();
        }
        cb_push_back(cb_ptt, TW * KCH);
        cb_pop_front<true>(cb_pt, TW * KCH);

        // ---- Phase 3: ONE pack_untilize_dest_init + mm_block_init_short for all 4 columns
        cb_wait_front(cb_ptt, TW * KCH);
        cb_wait_front(cb_ct, TW * KCH);
        MATH((mop_sync()));
        UNPACK((mop_sync()));
        PACK((mop_sync()));
        reconfig_data_format(cb_ct, cb_ptt);  // matmul: in1 -> srcA, in0 -> srcB
        pack_untilize_dest_init<2, 2>(cb_out);
        mm_block_init_short(cb_ptt, cb_ct, 0, 2, 2, 1);
        for (uint32_t c = 0; c < 4u; ++c) {
            tile_regs_acquire();
            for (uint32_t k = 0; k < KCH; ++k) {
                matmul_block(cb_ptt, cb_ct, k * TW + c * 2u, k * TW + c * 2u, 0, 0, 2, 2, 1);
            }
            tile_regs_commit();
            cb_reserve_back(cb_out, 4u);
            tile_regs_wait();
            pack_untilize_dest<2, 2>(cb_out, 2);
            tile_regs_release();
            cb_push_back(cb_out, 4u);
        }
        PACK((mop_sync()));
        pack_untilize_uninit(cb_out);
        cb_pop_front<true>(cb_ptt, TW * KCH);
        cb_pop_front<true>(cb_ct, TW * KCH);
    }
}
