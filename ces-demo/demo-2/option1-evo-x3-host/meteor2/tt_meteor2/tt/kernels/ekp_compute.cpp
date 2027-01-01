// SPDX-License-Identifier: Apache-2.0
// Wave 4F-1 fused ego_pool + ego_kin_bevtok + separable kin_pool compute (TRISC, HiFi4 + FP32 DEST) for BOS Eagle-N A0.
//
// 5-stage pure-FPU/SFPU FP32 pipeline across 20 cores (SyncFull: 8 FP32 DEST tiles):
//   Stage 1 (all 20 cores): ego_pool = (1/80) * sum_{dy=0..9} (M_ego_norm @ e[oh*10+dy, :, ct])
//           M_ego_norm has exact {0,1} entries (0 TF32 error) + exact 23-bit IEEE-754 FP32 SFPU scale (1/80).
//   Stage 2 (all 20 cores): tok = b1 @ W_tok^T (5 batches x RT=8 tile-rows, CT=1, KT=4 via matmul_block -> 40 FP32 tiles).
//   Stage 3 (all 20 cores): mid[y_loc] = Pw_norm^T @ tok_y[y_loc] (2 batches x 5 y-rows -> 10 FP32 tiles, Face 0 = [10, 16]).
//   Stage 4 (all 20 cores): part[q] = Ph_norm_ci @ M[q] (q=0..4 -> 5 FP32 tiles, Face 0 = b=2q, Face 1 = b=2q+1).
//   Stage 5 (cores 0..4):   kin_pool_tile = scale_kin * sum_{c=0..19} part[c][ci] + bias_eff[ci]
//           via UnpackToDestFp32 copy_tile + exact 23-bit IEEE-754 FP32 SFPU add_binary_tile / mul_unary_tile.
//
// Blackhole A0 safety invariants:
//   - Always uses cb_pop_front<true>(...) on every CB pop ([BOS-ARCH-006]).
//   - Explicit MATH/UNPACK mop_sync() before every data-format / MOP transition.
//   - Dedicated cb_red for UnpackToDestFp32 (never aliased with any matmul CB).
#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/cb_api.h"

constexpr uint32_t NC         = get_compile_time_arg_val(0);
constexpr uint32_t GX         = get_compile_time_arg_val(1);
constexpr uint32_t cb_m_ego   = get_compile_time_arg_val(2);
constexpr uint32_t cb_w_tok   = get_compile_time_arg_val(3);
constexpr uint32_t cb_pw      = get_compile_time_arg_val(4);
constexpr uint32_t cb_ph      = get_compile_time_arg_val(5);
constexpr uint32_t cb_e       = get_compile_time_arg_val(6);
constexpr uint32_t cb_b1      = get_compile_time_arg_val(7);
constexpr uint32_t cb_tok     = get_compile_time_arg_val(8);
constexpr uint32_t cb_tok_y   = get_compile_time_arg_val(9);
constexpr uint32_t cb_mid     = get_compile_time_arg_val(10);
constexpr uint32_t cb_m       = get_compile_time_arg_val(11);
constexpr uint32_t cb_part    = get_compile_time_arg_val(12);
constexpr uint32_t cb_red     = get_compile_time_arg_val(13);
constexpr uint32_t cb_out_ego = get_compile_time_arg_val(14);
constexpr uint32_t cb_out_kin = get_compile_time_arg_val(15);

// IEEE-754 float32 bit pattern for 1.0f / 80.0f = 0.0125f
constexpr uint32_t INV80_BITS = 0x3C4CCCCDu;

void kernel_main() {
    const uint32_t ci = get_absolute_logical_y() * GX + get_absolute_logical_x();
    if (ci >= NC) {
        return;
    }

    const uint32_t scale_kin_bits = get_common_arg_val<uint32_t>(0);

    // Hardware startup configured for Stage 1 matmul: SrcA = cb_e (bf16), SrcB = cb_m_ego (fp32), Pack = fp32.
    compute_kernel_hw_startup(cb_e, cb_m_ego, cb_out_ego);
    reconfig_data_format(cb_e, cb_m_ego);
    pack_reconfig_data_format(cb_out_ego);
    mm_init_short(cb_m_ego, cb_e);

    // =========================================================================
    // Stage 1: ego_pool = (1/80) * sum_{dy=0..9} M_ego_norm @ e[oh*10+dy, :, ct]
    // =========================================================================
    cb_wait_front(cb_m_ego, 1);
    cb_wait_front(cb_e, 10);
    tile_regs_acquire();
    for (uint32_t dy = 0u; dy < 10u; ++dy) {
        matmul_tiles(cb_m_ego, cb_e, 0u, dy, 0u);
    }
    MATH((mop_sync()));
    binop_with_scalar_tile_init();
    mul_unary_tile(0u, INV80_BITS);
    tile_regs_commit();
    cb_pop_front<true>(cb_m_ego, 1);
    cb_pop_front<true>(cb_e, 10);

    cb_reserve_back(cb_out_ego, 1);
    tile_regs_wait();
    pack_tile(0u, cb_out_ego);
    tile_regs_release();
    cb_push_back(cb_out_ego, 1);

    // =========================================================================
    // Stage 2: ego_kin_bevtok: tok = b1 @ W_tok^T (5 batches x RT=8, CT=1, KT=4)
    // =========================================================================
    cb_wait_front(cb_w_tok, 4);
    MATH((mop_sync()));
    UNPACK((mop_sync()));
    reconfig_data_format(cb_w_tok, cb_b1);  // in1 (cb_w_tok, fp32) -> SrcA, in0 (cb_b1, bf16) -> SrcB
    mm_block_init_short(cb_b1, cb_w_tok, 0u, 1u, 8u, 4u);

    for (uint32_t batch = 0u; batch < 5u; ++batch) {
        cb_wait_front(cb_b1, 32);
        tile_regs_acquire();
        for (uint32_t k = 0u; k < 4u; ++k) {
            matmul_block(cb_b1, cb_w_tok, k, k, 0u, 0u, 1u, 8u, 4u);
        }
        tile_regs_commit();
        cb_pop_front<true>(cb_b1, 32);

        cb_reserve_back(cb_tok, 8);
        tile_regs_wait();
        for (uint32_t r = 0u; r < 8u; ++r) {
            pack_tile(r, cb_tok);
        }
        tile_regs_release();
        cb_push_back(cb_tok, 8);
    }
    cb_pop_front<true>(cb_w_tok, 4);

    // =========================================================================
    // Stage 3: Width pooling mid[y_loc] = Pw_norm^T @ tok_y[y_loc] (2 x 5 rows)
    // =========================================================================
    cb_wait_front(cb_pw, 4);
    MATH((mop_sync()));
    UNPACK((mop_sync()));
    reconfig_data_format(cb_tok_y, cb_pw);  // in1 (cb_tok_y, fp32) -> SrcA, in0 (cb_pw, fp32) -> SrcB
    mm_init_short(cb_pw, cb_tok_y);

    for (uint32_t g = 0u; g < 2u; ++g) {
        cb_wait_front(cb_tok_y, 20);
        tile_regs_acquire();
        for (uint32_t r = 0u; r < 5u; ++r) {
            for (uint32_t k = 0u; k < 4u; ++k) {
                matmul_tiles(cb_pw, cb_tok_y, k, r * 4u + k, r);
            }
        }
        tile_regs_commit();
        cb_pop_front<true>(cb_tok_y, 20);

        cb_reserve_back(cb_mid, 5);
        tile_regs_wait();
        for (uint32_t r = 0u; r < 5u; ++r) {
            pack_tile(r, cb_mid);
        }
        tile_regs_release();
        cb_push_back(cb_mid, 5);
    }
    cb_pop_front<true>(cb_pw, 4);

    // =========================================================================
    // Stage 4: Local height contraction part[q] = Ph_norm_ci @ M[q] (q = 0..4)
    // =========================================================================
    cb_wait_front(cb_ph, 1);
    cb_wait_front(cb_m, 5);
    tile_regs_acquire();
    for (uint32_t q = 0u; q < 5u; ++q) {
        matmul_tiles(cb_ph, cb_m, 0u, q, q);
    }
    tile_regs_commit();
    cb_pop_front<true>(cb_ph, 1);
    cb_pop_front<true>(cb_m, 5);

    cb_reserve_back(cb_part, 5);
    tile_regs_wait();
    for (uint32_t q = 0u; q < 5u; ++q) {
        pack_tile(q, cb_part);
    }
    tile_regs_release();
    cb_push_back(cb_part, 5);

    // =========================================================================
    // Stage 5 (Reducer cores ci < 5): Exact 23-bit FP32 20-core sum + scale + bias
    // =========================================================================
    if (ci < 5u) {
        cb_wait_front(cb_red, 1u + NC);
        MATH((mop_sync()));
        UNPACK((mop_sync()));
        reconfig_data_format_srca(cb_red);  // UnpackToDestFp32 -> direct 32-bit FP32 into DEST
        copy_tile_init(cb_red);

        tile_regs_acquire();
        copy_tile(cb_red, 1u, 0u);  // DEST[0] = part[0][ci]
        add_binary_tile_init();
        for (uint32_t c = 1u; c < NC; ++c) {
            copy_tile(cb_red, 1u + c, 1u);
            add_binary_tile(0u, 1u, 0u);
        }
        binop_with_scalar_tile_init();
        mul_unary_tile(0u, scale_kin_bits);  // DEST[0] *= (s_h * s_w)
        copy_tile(cb_red, 0u, 1u);           // DEST[1] = bias_eff[ci]
        add_binary_tile_init();
        add_binary_tile(0u, 1u, 0u);         // DEST[0] += bias_eff[ci]
        tile_regs_commit();
        cb_pop_front<true>(cb_red, 1u + NC);

        cb_reserve_back(cb_out_kin, 1);
        tile_regs_wait();
        pack_tile(0u, cb_out_kin);
        tile_regs_release();
        cb_push_back(cb_out_kin, 1);
    }
}
