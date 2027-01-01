// SPDX-License-Identifier: Apache-2.0
// Wave 4F-1 fused ego_pool + ego_kin_bevtok + separable kin_pool reader (NCRISC) for BOS Eagle-N A0.
//
// 5x4 = 20 worker cores (ci = ly * 5 + lx in 0..19):
//   - ego_pool: core ci owns (oh = ci >> 2, ct = ci & 3) -> reads 10 BF16 tiles of e [1,1,1600,128]
//     (total 400 KiB across 20 cores, 1.00x exact DRAM read) + M_ego_norm (tile 0 of const_t).
//   - ego_kin_bevtok + kin_pool: core ci owns 10 full y-rows y in [10*ci .. 10*ci+9] of b1 [1,1,25000,128]
//     (r0 = ci * 1250, t0 = r0 >> 5, exactly 40 tile-rows = 5 batches of RT=8 tile-rows = 160 BF16 tiles
//     per core, 100% full 2048 B aligned DRAM tile reads, 6.55 MB total = 1.02x theoretical minimum).
//   - Reads W_tok^T (4 FP32 tiles), Pw_norm^T (4 FP32 tiles), and Ph_norm_ci (1 FP32 tile) from const_t
//     with bank staggering, overlapping PwT + Ph_ci reads behind Stage 2 batch 4 compute.
#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

constexpr uint32_t NC       = get_compile_time_arg_val(0);
constexpr uint32_t GX       = get_compile_time_arg_val(1);
constexpr uint32_t cb_m_ego = get_compile_time_arg_val(2);
constexpr uint32_t cb_w_tok = get_compile_time_arg_val(3);
constexpr uint32_t cb_pw    = get_compile_time_arg_val(4);
constexpr uint32_t cb_ph    = get_compile_time_arg_val(5);
constexpr uint32_t cb_e     = get_compile_time_arg_val(6);
constexpr uint32_t cb_b1    = get_compile_time_arg_val(7);
constexpr auto e_args  = TensorAccessorArgs<8>();
constexpr auto b1_args = TensorAccessorArgs<e_args.next_compile_time_args_offset()>();
constexpr auto c_args  = TensorAccessorArgs<b1_args.next_compile_time_args_offset()>();

constexpr uint32_t TB16 = 2048u;
constexpr uint32_t TB32 = 4096u;

void kernel_main() {
    const uint32_t ci = get_absolute_logical_y() * GX + get_absolute_logical_x();
    if (ci >= NC) {
        return;
    }

    const auto e_acc  = TensorAccessor(e_args,  get_common_arg_val<uint32_t>(0), TB16);
    const auto b1_acc = TensorAccessor(b1_args, get_common_arg_val<uint32_t>(1), TB16);
    const auto c_acc  = TensorAccessor(c_args,  get_common_arg_val<uint32_t>(2), TB32);

    // Phase 1: ego_pool input e (10 BF16 tiles) + M_ego_norm (const_t tile 0)
    // Core ci handles (oh = ci / 4, ct = ci % 4), reading tile-rows y = oh*10 .. oh*10+9, channel tile ct.
    const uint32_t oh = ci >> 2;
    const uint32_t ct = ci & 3u;
    cb_reserve_back(cb_m_ego, 1);
    cb_reserve_back(cb_e, 10);
    const uint32_t pm_ego = get_write_ptr(cb_m_ego);
    const uint32_t pe     = get_write_ptr(cb_e);

    noc_async_read(c_acc.get_noc_addr(0u), pm_ego, TB32);
    for (uint32_t dy = 0u; dy < 10u; ++dy) {
        const uint32_t tile_idx = (oh * 10u + dy) * 4u + ct;
        noc_async_read(e_acc.get_noc_addr(tile_idx), pe + dy * TB16, TB16);
    }
    noc_async_read_barrier();
    cb_push_back(cb_m_ego, 1);
    cb_push_back(cb_e, 10);

    // Phase 2: Load W_tok^T (const_t tiles 1..4, bank-staggered) + stream b1 batch 0 (32 BF16 tiles) together
    // while TRISC executes Stage 1 (ego_pool).
    const uint32_t t0 = (ci * 1250u) >> 5;  // exact start tile-row; nt = 40 = 5 * 8 for every ci in 0..19
    cb_reserve_back(cb_w_tok, 4);
    cb_reserve_back(cb_b1, 32);
    const uint32_t pw_tok = get_write_ptr(cb_w_tok);
    const uint32_t pb0    = get_write_ptr(cb_b1);

    for (uint32_t i = 0u; i < 4u; ++i) {
        const uint32_t k = (i + ci) & 3u;
        noc_async_read(c_acc.get_noc_addr(1u + k), pw_tok + k * TB32, TB32);
    }
    for (uint32_t r = 0u; r < 8u; ++r) {
        const uint32_t tile_base = (t0 + r) * 4u;
        for (uint32_t k = 0u; k < 4u; ++k) {
            noc_async_read(b1_acc.get_noc_addr(tile_base + k), pb0 + (r * 4u + k) * TB16, TB16);
        }
    }
    noc_async_read_barrier();
    cb_push_back(cb_w_tok, 4);
    cb_push_back(cb_b1, 32);

    // Stream remaining 4 batches (batches 1..4) of 8 tile-rows = 32 BF16 tiles each into double-buffered cb_b1
    for (uint32_t batch = 1u; batch < 5u; ++batch) {
        cb_reserve_back(cb_b1, 32);
        const uint32_t pb      = get_write_ptr(cb_b1);
        const uint32_t tr_base = t0 + batch * 8u;
        for (uint32_t r = 0u; r < 8u; ++r) {
            const uint32_t tile_base = (tr_base + r) * 4u;
            for (uint32_t k = 0u; k < 4u; ++k) {
                noc_async_read(b1_acc.get_noc_addr(tile_base + k), pb + (r * 4u + k) * TB16, TB16);
            }
        }
        noc_async_read_barrier();
        cb_push_back(cb_b1, 32);
    }

    // Phase 3: Load Pw_norm^T (const_t tiles 5..8, bank-staggered) + Ph_norm_ci (const_t tile 9 + ci).
    // Fully overlapped behind TRISC Stage 2 batch 4 compute & BRISC y-row shifting!
    cb_reserve_back(cb_pw, 4);
    cb_reserve_back(cb_ph, 1);
    const uint32_t ppw = get_write_ptr(cb_pw);
    const uint32_t pph = get_write_ptr(cb_ph);

    for (uint32_t i = 0u; i < 4u; ++i) {
        const uint32_t k = (i + ci) & 3u;
        noc_async_read(c_acc.get_noc_addr(5u + k), ppw + k * TB32, TB32);
    }
    noc_async_read(c_acc.get_noc_addr(9u + ci), pph, TB32);
    noc_async_read_barrier();
    cb_push_back(cb_pw, 4);
    cb_push_back(cb_ph, 1);
}
