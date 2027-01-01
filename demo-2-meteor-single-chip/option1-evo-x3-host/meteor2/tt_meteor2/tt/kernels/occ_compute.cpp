// SPDX-License-Identifier: Apache-2.0
// occ_post (tt/fused.py), compute: tt.model.occ_classes as one pass over the K = 10 class tiles of a block, in fp32
// DEST (8 tiles: full sync), with the SFPU operations and the order of the ttnn chain it replaces:
//   m_occ = max_{c>=1} v_c; m_all = max(m_occ, v_0); den = sum_c exp(v_c - m_all) (c = 0, 1, ...);
//   p_occ = 1 - exp(v_0 - m_all) / den; best = max_{c>=1} eq(v_c, m_occ) * (K - c); cls = K - best;
//   code = cls + 10 * ge(v_0, m_occ).
#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/rsub.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/binary_max_min.h"
#include "api/compute/binary_comp.h"
#include "api/compute/pack.h"
#include "api/compute/cb_api.h"

constexpr uint32_t NB = get_compile_time_arg_val(0);
constexpr uint32_t K = get_compile_time_arg_val(1);
constexpr uint32_t NC = get_compile_time_arg_val(2);
constexpr uint32_t GX = get_compile_time_arg_val(3);
constexpr uint32_t cb_in = get_compile_time_arg_val(4);
constexpr uint32_t cb_code = get_compile_time_arg_val(5);
constexpr uint32_t cb_p = get_compile_time_arg_val(6);

constexpr uint32_t F1 = 0x3F800000;     // 1.0f
constexpr uint32_t F10 = 0x41200000;    // 10.0f

constexpr uint32_t fbits(uint32_t n) {  // small positive integer -> float bits (exact)
    uint32_t e = 0;
    uint32_t m = n;
    while (m >= 2) { m >>= 1; ++e; }
    return ((127 + e) << 23) | ((n - (1u << e)) << (23 - e));
}

// DEST slots
constexpr uint32_t M_OCC = 0, M_ALL = 1, DEN = 2, BEST = 3, TMP = 4, PO = 5, V0 = 6;

void kernel_main() {
    const uint32_t ci = get_absolute_logical_y() * GX + get_absolute_logical_x();
    if (ci >= NC || ci >= NB) {
        return;
    }
    compute_kernel_hw_startup(cb_in, cb_code);
    copy_tile_init(cb_in);
    for (uint32_t b = ci; b < NB; b += NC) {
        cb_wait_front(cb_in, K);
        tile_regs_acquire();
        // m_occ = max over classes 1..K-1 (left fold, as ttnn.maximum(m, q))
        copy_tile(cb_in, 1, M_OCC);
        binary_max_tile_init();
        for (uint32_t c = 2; c < K; ++c) {
            copy_tile(cb_in, c, TMP);
            binary_max_tile(M_OCC, TMP, M_OCC);
        }
        // m_all = max(m_occ, v_0)
        copy_tile(cb_in, 0, V0);
        binary_max_tile(M_OCC, V0, M_ALL);
        // den = e_0 + e_1 + ... (left fold, as the ttnn chain); e_0 again for p_free (the chain recomputes it too)
        copy_tile(cb_in, 0, DEN);
        sub_binary_tile_init();
        sub_binary_tile(DEN, M_ALL, DEN);
        exp_tile_init();
        exp_tile(DEN);
        copy_tile(cb_in, 0, PO);
        sub_binary_tile_init();
        sub_binary_tile(PO, M_ALL, PO);
        exp_tile_init();
        exp_tile(PO);
        for (uint32_t c = 1; c < K; ++c) {
            copy_tile(cb_in, c, TMP);
            sub_binary_tile_init();
            sub_binary_tile(TMP, M_ALL, TMP);
            exp_tile_init();
            exp_tile(TMP);
            add_binary_tile_init();
            add_binary_tile(DEN, TMP, DEN);
        }
        // p_occ = 1 - e_0 / den
        div_binary_tile_init();
        div_binary_tile(PO, DEN, PO);
        binop_with_scalar_tile_init();
        rsub_unary_tile(PO, F1);
        // best = max_{c >= 1} eq(v_c, m_occ) * (K - c); cls = K - best
        copy_tile(cb_in, 1, BEST);
        eq_binary_tile_init();
        eq_binary_tile(BEST, M_OCC, BEST);
        binop_with_scalar_tile_init();
        mul_unary_tile(BEST, fbits(K - 1));
        for (uint32_t c = 2; c < K; ++c) {
            copy_tile(cb_in, c, TMP);
            eq_binary_tile_init();
            eq_binary_tile(TMP, M_OCC, TMP);
            binop_with_scalar_tile_init();
            mul_unary_tile(TMP, fbits(K - c));
            binary_max_tile_init();
            binary_max_tile(BEST, TMP, BEST);
        }
        binop_with_scalar_tile_init();
        rsub_unary_tile(BEST, fbits(K));
        // code = cls + 10 * ge(v_0, m_occ)
        copy_tile(cb_in, 0, TMP);
        ge_binary_tile_init();
        ge_binary_tile(TMP, M_OCC, TMP);
        binop_with_scalar_tile_init();
        mul_unary_tile(TMP, F10);
        add_binary_tile_init();
        add_binary_tile(BEST, TMP, BEST);
        tile_regs_commit();
        cb_pop_front<true>(cb_in, K);
        cb_reserve_back(cb_code, 1);
        cb_reserve_back(cb_p, 1);
        tile_regs_wait();
        pack_tile(BEST, cb_code);
        pack_tile(PO, cb_p);
        tile_regs_release();
        cb_push_back(cb_code, 1);
        cb_push_back(cb_p, 1);
        copy_tile_init(cb_in);
    }
}
