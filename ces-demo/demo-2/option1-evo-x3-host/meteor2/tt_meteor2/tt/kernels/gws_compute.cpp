// SPDX-License-Identifier: Apache-2.0
// gws v2 (tt/gws.py), TRISC compute: batched B = 2 * B_HALF blocks per tilize/matmul phase (amortizes init/uninit),
// dual-NOC input streams (cb_rm0/cb_d0/cb_m0 from BRISC + cb_rm1/cb_d1/cb_m1 from NCRISC), whole-tap sparsity
// skipping via mailbox-synchronized metadata (read_tile_value), batched TW-tile tilize, and matmul_block (ct=TW,
// rt=1, kt=1) in fp32 DEST (SyncHalf overlaps math & pack). Strictly uses cb_pop_front<true> ([BOS-ARCH-006]) and
// mop_sync before phase transitions.
#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tilize.h"
#include "api/compute/cb_api.h"

constexpr uint32_t NB     = get_compile_time_arg_val(0);
constexpr uint32_t T      = get_compile_time_arg_val(1);
constexpr uint32_t TW     = get_compile_time_arg_val(2);   // D / 32 (1 or 2)
constexpr uint32_t NC     = get_compile_time_arg_val(3);
constexpr uint32_t GX     = get_compile_time_arg_val(4);
constexpr uint32_t B_HALF = get_compile_time_arg_val(5);
constexpr uint32_t cb_rm0 = get_compile_time_arg_val(6);
constexpr uint32_t cb_rm1 = get_compile_time_arg_val(7);
constexpr uint32_t cb_d0  = get_compile_time_arg_val(8);
constexpr uint32_t cb_d1  = get_compile_time_arg_val(9);
constexpr uint32_t cb_m0  = get_compile_time_arg_val(10);
constexpr uint32_t cb_m1  = get_compile_time_arg_val(11);
constexpr uint32_t cb_x   = get_compile_time_arg_val(12);  // capacity = B * T * TW tiles
constexpr uint32_t cb_out = get_compile_time_arg_val(13);  // capacity = 2 * B * TW tiles

constexpr uint32_t B           = 2u * B_HALF;
constexpr uint32_t CAP_RM_TAPS = B_HALF * T;
constexpr uint32_t CAP_X_TAPS  = B * T;

// Tilize one active tap (TW bf16 tiles, TW <= 2) in a single SyncHalf DEST acquire/pack cycle.
ALWI void tilize_one_tap(uint32_t icb, uint32_t ocb) {
    cb_wait_front(icb, TW);
    cb_reserve_back(ocb, TW);
    UNPACK((llk_unpack_tilize_block(icb, TW, 0)));
    tile_regs_acquire();
    for (uint32_t j = 0; j < TW; ++j) {
        MATH((llk_math_eltwise_unary_datacopy<A2D, DST_ACCUM_MODE, BroadcastType::NONE, UnpackToDestEn>(j, icb)));
    }
    tile_regs_commit();
    cb_pop_front<true>(icb, TW);
    tile_regs_wait();
    for (uint32_t j = 0; j < TW; ++j) {
        pack_tile(j, ocb);
    }
    tile_regs_release();
    cb_push_back(ocb, TW);
}

void kernel_main() {
    const uint32_t ci = get_absolute_logical_y() * GX + get_absolute_logical_x();
    if (ci >= NC || ci >= NB) {
        return;
    }

    const uint32_t K_core = (NB - 1u - ci) / NC + 1u;
    const uint32_t M      = (K_core + B - 1u) / B;

    compute_kernel_hw_startup(cb_d0, cb_x, cb_out);
    pack_reconfig_data_format(cb_out);

    for (uint32_t m = 0; m < M; ++m) {
        const uint32_t k0   = m * B;
        const uint32_t k1   = (k0 + B < K_core) ? (k0 + B) : K_core;
        const uint32_t remk = k1 - k0;
        const uint32_t n0   = (remk + 1u) >> 1;  // always >= 1
        const uint32_t n1   = remk >> 1;         // may be 0 on last batch

        // Read mailbox-synchronized active tap counts for all even (cb_m0) and odd (cb_m1) blocks in batch m
        cb_wait_front(cb_m0, 1u);
        const uint32_t m0_word = read_tile_value(cb_m0, 0u, 0u);
        cb_pop_front<true>(cb_m0, 1u);

        uint32_t na0[B_HALF];
        uint32_t sum_na0 = 0u;
        for (uint32_t e = 0; e < n0; ++e) {
            na0[e] = (m0_word >> (8u * e)) & 0xFFu;
            sum_na0 += na0[e];
        }

        uint32_t na1[B_HALF];
        uint32_t sum_na1 = 0u;
        if (n1 > 0u) {
            cb_wait_front(cb_m1, 1u);
            const uint32_t m1_word = read_tile_value(cb_m1, 0u, 0u);
            cb_pop_front<true>(cb_m1, 1u);
            for (uint32_t e = 0; e < n1; ++e) {
                na1[e] = (m1_word >> (8u * e)) & 0xFFu;
                sum_na1 += na1[e];
            }
        }

        const uint32_t sum_na = sum_na0 + sum_na1;

        // ---- Phase 1: ONE tilize init/uninit for all sum_na active taps across the entire batch of B blocks
        if (sum_na > 0u) {
            MATH((mop_sync()));
            UNPACK((mop_sync()));
            PACK((mop_sync()));
            pack_reconfig_data_format(cb_x);
            fast_tilize_init_with_dt(cb_rm0, TW, cb_x);
            for (uint32_t u = 0; u < sum_na0; ++u) {
                tilize_one_tap(cb_rm0, cb_x);
            }
            for (uint32_t u = 0; u < sum_na1; ++u) {
                tilize_one_tap(cb_rm1, cb_x);
            }
            MATH((mop_sync()));
            UNPACK((mop_sync()));
            PACK((mop_sync()));
            fast_tilize_uninit(cb_rm0, cb_x);
        }

        // ---- Phase 2: ONE mm_block_init_short(ct=TW, rt=1, kt=1) for all n0 + n1 blocks in the batch
        cb_wait_front(cb_d0, CAP_RM_TAPS);
        if (n1 > 0u) {
            cb_wait_front(cb_d1, CAP_RM_TAPS);
        }
        if (sum_na > 0u) {
            cb_wait_front(cb_x, sum_na * TW);
            reconfig_data_format(cb_x, cb_d0);
            mm_block_init_short(cb_d0, cb_x, 0, TW, 1, 1);
        }
        pack_reconfig_data_format(cb_out);

        // Even blocks (cb_d0, cb_x[0 .. sum_na0 * TW - 1])
        uint32_t d_off = 0u;
        uint32_t x_off = 0u;
        for (uint32_t e = 0; e < n0; ++e) {
            const uint32_t na = na0[e];
            tile_regs_acquire();
            for (uint32_t t = 0; t < na; ++t) {
                matmul_block(cb_d0, cb_x, d_off + t, (x_off + t) * TW, 0, 0, TW, 1, 1);
            }
            tile_regs_commit();
            cb_reserve_back(cb_out, TW);
            tile_regs_wait();
            for (uint32_t j = 0; j < TW; ++j) {
                pack_tile(j, cb_out);
            }
            tile_regs_release();
            cb_push_back(cb_out, TW);
            d_off += na;
            x_off += na;
        }

        // Odd blocks (cb_d1, cb_x[sum_na0 * TW .. sum_na * TW - 1])
        d_off = 0u;
        for (uint32_t e = 0; e < n1; ++e) {
            const uint32_t na = na1[e];
            tile_regs_acquire();
            for (uint32_t t = 0; t < na; ++t) {
                matmul_block(cb_d1, cb_x, d_off + t, (x_off + t) * TW, 0, 0, TW, 1, 1);
            }
            tile_regs_commit();
            cb_reserve_back(cb_out, TW);
            tile_regs_wait();
            for (uint32_t j = 0; j < TW; ++j) {
                pack_tile(j, cb_out);
            }
            tile_regs_release();
            cb_push_back(cb_out, TW);
            d_off += na;
            x_off += na;
        }

        // Pop batch inputs and realign cb_x pointers back to fifo_base (100% wrap-safe!)
        if (sum_na > 0u) {
            cb_pop_front<true>(cb_x, sum_na * TW);
            const uint32_t rem_x = (CAP_X_TAPS - sum_na) * TW;
            if (rem_x > 0u) {
                cb_reserve_back(cb_x, rem_x);
                cb_push_back(cb_x, rem_x);
                cb_wait_front(cb_x, rem_x);
                cb_pop_front<true>(cb_x, rem_x);
            }
        }
        cb_pop_front<true>(cb_d0, CAP_RM_TAPS);
        if (n1 > 0u) {
            cb_pop_front<true>(cb_d1, CAP_RM_TAPS);
        }
    }
}
