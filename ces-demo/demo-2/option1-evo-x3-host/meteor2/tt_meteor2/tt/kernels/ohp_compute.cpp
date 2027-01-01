// SPDX-License-Identifier: Apache-2.0
// occ_head_post v3d (Wave 4H-B), compute:
// - 32x16 half-tile mode when HALF_TILE=1 (z_valid <= 16):
//   * Stage 1 matmul_block runs on 32x16 weight tiles (2x fewer FPU MVMULs, 2x faster pack_tile into cb_lg).
//   * Stage 2 copy_tile unpacks 2-face 32x16 fp32 tiles, runs SFPU with VectorMode::R (2 faces), packs 2-face out.
// - Macro-batching (MACRO_RT = 16 = 4 x RT=4): 4x fewer Stage 1 <-> Stage 2 transitions.
// - K == 10 fast path (METEOR-2): single-pass 2-batch p = (den - 1) / den with 2-way interleaved exp_u2_pair_sum,
//   vConstFloatPrgm0/1/2 polynomial constants, #pragma GCC unroll 8, zero-branch 0x4B000000 | code PACK_U8.
// - General K != 10 fallback: Moroz exp_21f_neg + argmax across arbitrary K >= 2.
// - Blackhole A0 invariants:
//   * compute_kernel_hw_startup(cb_w, cb_x, cb_lg)
//   * cb_pop_front<true>(...) everywhere in TRISC ([BOS-ARCH-006])
//   * MATH((mop_sync())); UNPACK((mop_sync())); before every reconfig_data_format / init switch
//   * All SFPI dst_reg[...] offsets are compile-time constants (required by rvtt_synth_renumber)
#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/cb_api.h"

constexpr uint32_t NB        = get_compile_time_arg_val(0);
constexpr uint32_t CI        = get_compile_time_arg_val(1);
constexpr uint32_t K         = get_compile_time_arg_val(2);
constexpr uint32_t WT        = get_compile_time_arg_val(3);
constexpr uint32_t NC        = get_compile_time_arg_val(4);
constexpr uint32_t GX        = get_compile_time_arg_val(5);
constexpr uint32_t RT        = get_compile_time_arg_val(6);
constexpr uint32_t CT        = get_compile_time_arg_val(7);
constexpr uint32_t MACRO_RT  = get_compile_time_arg_val(8);
constexpr uint32_t HALF_TILE = get_compile_time_arg_val(9);
constexpr uint32_t PACK_U8   = get_compile_time_arg_val(10);
constexpr uint32_t cb_x      = get_compile_time_arg_val(11);
constexpr uint32_t cb_w      = get_compile_time_arg_val(12);
constexpr uint32_t cb_one    = get_compile_time_arg_val(13);
constexpr uint32_t cb_lg     = get_compile_time_arg_val(14);
constexpr uint32_t cb_code   = get_compile_time_arg_val(15);
constexpr uint32_t cb_p      = get_compile_time_arg_val(16);

constexpr uint32_t ONE_BLK = (RT - 1u) * CI + 1u;
constexpr int VM = HALF_TILE ? (int)VectorMode::R : (int)VectorMode::RC;

// Both K == 10 and general K != 10 paths place output code in DEST[2] and output p in DEST[3].
constexpr uint32_t D_OUT_CODE = 2;
constexpr uint32_t D_OUT_P    = 3;

// K == 10 fast-path DEST layout
constexpr uint32_t K10_L0   = 0;
constexpr uint32_t K10_MOCC = 1;
constexpr uint32_t K10_BEST = D_OUT_CODE;
constexpr uint32_t K10_DEN  = D_OUT_P;

// General K != 10 DEST layout
constexpr uint32_t GEN_MOCC = 0;
constexpr uint32_t GEN_DEN  = 0;
constexpr uint32_t GEN_MALL = 1;
constexpr uint32_t GEN_BEST = D_OUT_CODE;
constexpr uint32_t GEN_PO   = D_OUT_P;

#ifdef TRISC_MATH
using namespace sfpi;

sfpi_inline vFloat ohp_recip_fp32(vFloat x) {
    vFloat y = approx_recip(x);
    vFloat two = sFloat16b(2.0f);
    y = y * (two - x * y);
    y = y * (two - x * y);
    return y;
}

// ---------- K == 10 fast path (single-pass 2-batch p = (den - 1) / den) ----------
inline void ohp_init_prgm_consts() {
    vConstFloatPrgm0 = 1.4426950408889634f; // 1 / ln(2)
    vConstFloatPrgm1 = 0.34015f;            // c2
    vConstFloatPrgm2 = -0.02350f;           // c1
}

sfpi_inline vFloat ohp_exp_u2_pair_sum(vFloat va, vFloat vb, vFloat bias0) {
    vFloat xa = va * vConstFloatPrgm0 + bias0;
    vFloat xb = vb * vConstFloatPrgm0 + bias0;

    vFloat z0 = vConst0;
    vec_min_max(z0, xa);
    z0 = vConst0;
    vec_min_max(z0, xb);

    vFloat z1 = sFloat16b(156.0f);
    vec_min_max(xa, z1);
    z1 = sFloat16b(156.0f);
    vec_min_max(xb, z1);

    vInt ea = exexp(xa);
    vInt ma = exman8(xa);
    vInt za = reinterpret<vInt>(shft(reinterpret<vUInt>(ma), ea));

    vInt eb = exexp(xb);
    vInt mb = exman8(xb);
    vInt zb = reinterpret<vInt>(shft(reinterpret<vUInt>(mb), eb));

    vInt epa = exexp_nodebias(reinterpret<vFloat>(za));
    vFloat ua = setexp(reinterpret<vFloat>(za), 127);
    vInt epb = exexp_nodebias(reinterpret<vFloat>(zb));
    vFloat ub = setexp(reinterpret<vFloat>(zb), 127);

    vFloat pa = ua * vConstFloatPrgm1 + vConstFloatPrgm2;
    vFloat pb = ub * vConstFloatPrgm1 + vConstFloatPrgm2;
    vFloat vc0 = 0.68359375f;
    pa = pa * ua + vc0;
    pb = pb * ub + vc0;
    pa = setexp(pa, epa);
    pb = setexp(pb, epb);
    return pa + pb;
}

sfpi_inline vFloat ohp_exp_u2_single(vFloat va, vFloat bias0) {
    vFloat xa = va * vConstFloatPrgm0 + bias0;
    vFloat z0 = vConst0;
    vec_min_max(z0, xa);
    vFloat z1 = sFloat16b(156.0f);
    vec_min_max(xa, z1);
    vInt za = ckernel::sfpu::_float_to_int32_for_exp_21f_(xa);
    vInt epa = exexp_nodebias(reinterpret<vFloat>(za));
    vFloat ua = setexp(reinterpret<vFloat>(za), 127);
    vFloat pa = ua * vConstFloatPrgm1 + vConstFloatPrgm2;
    vFloat vc0 = 0.68359375f;
    pa = pa * ua + vc0;
    return setexp(pa, epa);
}

template <uint32_t PU8>
inline void ohp_k10_pass1_face(uint32_t, uint32_t, uint32_t) {
#pragma GCC unroll 8
    for (uint32_t i = 0; i < 8; ++i) {
        vFloat v0 = dst_reg[K10_L0 * 32 + i];
        vFloat bias0 = sFloat16b(127.0f) - v0 * vConstFloatPrgm0;
        vFloat den = vConst1 + ohp_exp_u2_pair_sum(dst_reg[1 * 32 + i], dst_reg[3 * 32 + i], bias0);
        den = den + ohp_exp_u2_pair_sum(dst_reg[4 * 32 + i], dst_reg[5 * 32 + i], bias0);
        den = den + ohp_exp_u2_pair_sum(dst_reg[6 * 32 + i], dst_reg[7 * 32 + i], bias0);
        dst_reg[2 * 32 + i] = den;

        vFloat m = dst_reg[1 * 32 + i];
        if constexpr (PU8) {
            vInt b = 1;
            { vFloat v = dst_reg[3 * 32 + i]; v_if(v > m) { m = v; b = 2; } v_endif; }
            { vFloat v = dst_reg[4 * 32 + i]; v_if(v > m) { m = v; b = 3; } v_endif; }
            { vFloat v = dst_reg[5 * 32 + i]; v_if(v > m) { m = v; b = 4; } v_endif; }
            { vFloat v = dst_reg[6 * 32 + i]; v_if(v > m) { m = v; b = 5; } v_endif; }
            { vFloat v = dst_reg[7 * 32 + i]; v_if(v > m) { m = v; b = 6; } v_endif; }
            vFloat den_s = dst_reg[2 * 32 + i];
            dst_reg[K10_MOCC * 32 + i] = m;
            dst_reg[K10_BEST * 32 + i] = reinterpret<vFloat>(b | 0x4B000000);
            dst_reg[K10_DEN  * 32 + i] = den_s;
        } else {
            vFloat b = vConst1;
            { vFloat v = dst_reg[3 * 32 + i]; v_if(v > m) { m = v; b = sFloat16b(2.0f); } v_endif; }
            { vFloat v = dst_reg[4 * 32 + i]; v_if(v > m) { m = v; b = sFloat16b(3.0f); } v_endif; }
            { vFloat v = dst_reg[5 * 32 + i]; v_if(v > m) { m = v; b = sFloat16b(4.0f); } v_endif; }
            { vFloat v = dst_reg[6 * 32 + i]; v_if(v > m) { m = v; b = sFloat16b(5.0f); } v_endif; }
            { vFloat v = dst_reg[7 * 32 + i]; v_if(v > m) { m = v; b = sFloat16b(6.0f); } v_endif; }
            vFloat den_s = dst_reg[2 * 32 + i];
            dst_reg[K10_MOCC * 32 + i] = m;
            dst_reg[K10_BEST * 32 + i] = b;
            dst_reg[K10_DEN  * 32 + i] = den_s;
        }
    }
}

template <uint32_t PU8>
inline void ohp_k10_pass2_face(uint32_t, uint32_t, uint32_t) {
#pragma GCC unroll 8
    for (uint32_t i = 0; i < 8; ++i) {
        vFloat v0 = dst_reg[K10_L0 * 32 + i];
        vFloat m  = dst_reg[K10_MOCC * 32 + i];
        if constexpr (PU8) {
            vFloat bf = dst_reg[K10_BEST * 32 + i];
            vInt b = reinterpret<vInt>(bf);
            { vFloat v = dst_reg[4 * 32 + i]; v_if(v > m) { m = v; b = 7; } v_endif; }
            { vFloat v = dst_reg[5 * 32 + i]; v_if(v > m) { m = v; b = 8; } v_endif; }
            { vFloat v = dst_reg[6 * 32 + i]; v_if(v > m) { m = v; b = 9; } v_endif; }
            v_if(v0 >= m) { b = b + 10; } v_endif;
            dst_reg[K10_BEST * 32 + i] = reinterpret<vFloat>(b | 0x4B000000);
        } else {
            vFloat b = dst_reg[K10_BEST * 32 + i];
            { vFloat v = dst_reg[4 * 32 + i]; v_if(v > m) { m = v; b = sFloat16b(7.0f); } v_endif; }
            { vFloat v = dst_reg[5 * 32 + i]; v_if(v > m) { m = v; b = sFloat16b(8.0f); } v_endif; }
            { vFloat v = dst_reg[6 * 32 + i]; v_if(v > m) { m = v; b = sFloat16b(9.0f); } v_endif; }
            v_if(v0 >= m) { b = b + sFloat16b(10.0f); } v_endif;
            dst_reg[K10_BEST * 32 + i] = b;
        }
        vFloat bias0 = sFloat16b(127.0f) - v0 * vConstFloatPrgm0;
        vFloat den = dst_reg[K10_DEN * 32 + i] + ohp_exp_u2_pair_sum(dst_reg[4 * 32 + i], dst_reg[5 * 32 + i], bias0);
        den = den + ohp_exp_u2_single(dst_reg[6 * 32 + i], bias0);
        dst_reg[K10_DEN * 32 + i] = (den - vConst1) * ohp_recip_fp32(den);
    }
}

// ---------- General K != 10 fallback path ----------
sfpi_inline vFloat ohp_exp21f_neg(vFloat val) {
    constexpr float ONE_LN2 = 1.4426950216293334961f;
    vFloat xlog2 = val * ONE_LN2 + 127.f;
    vFloat z0 = 0.f;
    vec_min_max(z0, xlog2);
    vInt z = ckernel::sfpu::_float_to_int32_for_exp_21f_(xlog2);
    vInt ep = exexp_nodebias(reinterpret<vFloat>(z));
    vInt fp = exman9(reinterpret<vFloat>(z));
    vFloat frac = int32_to_float(fp, 0);
    frac = ckernel::sfpu::PolynomialEvaluator::eval(
        frac, 1.0017248f, 7.839635491371155e-08f, 4.791750143340323e-15f);
    return setexp(frac, ep);
}

template <uint32_t PU8>
inline void ohp_gen_init_face(uint32_t, uint32_t, uint32_t) {
    for (uint32_t i = 0; i < 8; ++i) {
        if constexpr (PU8) {
            vInt b = 1;
            dst_reg[GEN_BEST * 32 + i] = reinterpret<vFloat>(b | 0x4B000000);
        } else {
            dst_reg[GEN_BEST * 32 + i] = 1.0f;
        }
    }
}

template <uint32_t PU8>
inline void ohp_gen_more_face(uint32_t, uint32_t, uint32_t, uint32_t c_start) {
    if constexpr (PU8) {
        const vInt vc0 = static_cast<int>(c_start);
        for (uint32_t i = 0; i < 8; ++i) {
            vFloat m = dst_reg[GEN_MOCC * 32 + i];
            vFloat bf = dst_reg[GEN_BEST * 32 + i];
            vInt b = reinterpret<vInt>(bf);
            vFloat v = dst_reg[3 * 32 + i];
            v_if(v > m) { m = v; b = vc0; } v_endif;
            dst_reg[GEN_MOCC * 32 + i] = m;
            dst_reg[GEN_BEST * 32 + i] = reinterpret<vFloat>(b | 0x4B000000);
        }
    } else {
        const float c0 = static_cast<float>(c_start);
        for (uint32_t i = 0; i < 8; ++i) {
            vFloat m = dst_reg[GEN_MOCC * 32 + i];
            vFloat b = dst_reg[GEN_BEST * 32 + i];
            vFloat v = dst_reg[3 * 32 + i];
            v_if(v > m) { m = v; b = c0; } v_endif;
            dst_reg[GEN_MOCC * 32 + i] = m;
            dst_reg[GEN_BEST * 32 + i] = b;
        }
    }
}

template <uint32_t PU8>
inline void ohp_gen_final_face(uint32_t, uint32_t, uint32_t) {
    for (uint32_t i = 0; i < 8; ++i) {
        vFloat m = dst_reg[GEN_MOCC * 32 + i];
        vFloat v0 = dst_reg[3 * 32 + i];
        vFloat m_all = m;
        if constexpr (PU8) {
            vFloat bf = dst_reg[GEN_BEST * 32 + i];
            vInt b = reinterpret<vInt>(bf);
            v_if(v0 >= m) { m_all = v0; b = b + 10; } v_endif;
            dst_reg[GEN_MALL * 32 + i] = m_all;
            dst_reg[GEN_BEST * 32 + i] = reinterpret<vFloat>(b | 0x4B000000);
        } else {
            vFloat b = dst_reg[GEN_BEST * 32 + i];
            v_if(v0 >= m) { m_all = v0; b = b + 10.0f; } v_endif;
            dst_reg[GEN_MALL * 32 + i] = m_all;
            dst_reg[GEN_BEST * 32 + i] = b;
        }
        vFloat po = ohp_exp21f_neg(v0 - m_all);
        dst_reg[GEN_PO  * 32 + i] = po;
        dst_reg[GEN_DEN * 32 + i] = po;
    }
}

template <uint32_t CNT, bool FINAL>
inline void ohp_gen_exp_acc_face(uint32_t, uint32_t, uint32_t) {
    for (uint32_t i = 0; i < 8; ++i) {
        vFloat m_all = dst_reg[GEN_MALL * 32 + i];
        vFloat den   = dst_reg[GEN_DEN  * 32 + i];
        if constexpr (CNT >= 1) { den = den + ohp_exp21f_neg(dst_reg[4 * 32 + i] - m_all); }
        if constexpr (CNT >= 2) { den = den + ohp_exp21f_neg(dst_reg[5 * 32 + i] - m_all); }
        if constexpr (CNT >= 3) { den = den + ohp_exp21f_neg(dst_reg[6 * 32 + i] - m_all); }
        if constexpr (CNT >= 4) { den = den + ohp_exp21f_neg(dst_reg[7 * 32 + i] - m_all); }
        if constexpr (FINAL) {
            vFloat po = dst_reg[GEN_PO * 32 + i];
            dst_reg[GEN_PO * 32 + i] = 1.0f - po * ohp_recip_fp32(den);
        } else {
            dst_reg[GEN_DEN * 32 + i] = den;
        }
    }
}
#endif

ALWI uint32_t lg_idx(uint32_t r, uint32_t c, uint32_t cur_rt) {
    return (c / CT) * (cur_rt * CT) + r * CT + (c % CT);
}

template <uint32_t CNT, bool FINAL>
ALWI void run_gen_exp_batch(uint32_t sub_base, uint32_t r, uint32_t c_start, uint32_t cur_rt) {
    for (uint32_t j = 0; j < CNT; ++j) {
        copy_tile(cb_lg, sub_base + lg_idx(r, c_start + j, cur_rt), 4 + j);
    }
    MATH((_llk_math_eltwise_binary_sfpu_params_<false>(ohp_gen_exp_acc_face<CNT, FINAL>, 0, 0, 0, VM)));
}

void kernel_main() {
    const uint32_t ci = get_absolute_logical_y() * GX + get_absolute_logical_x();
    if (ci >= NC) {
        return;
    }
    const uint32_t b0 = ci * NB / NC;
    const uint32_t b1 = (ci + 1u) * NB / NC;
    if (b0 >= b1) {
        return;
    }

    compute_kernel_hw_startup(cb_w, cb_x, cb_lg);
    pack_reconfig_data_format(cb_lg);
    cb_wait_front(cb_w, WT);
    cb_wait_front(cb_one, ONE_BLK);

    for (uint32_t mb = b0; mb < b1; mb += MACRO_RT) {
        const uint32_t cur_macro = (mb + MACRO_RT <= b1) ? MACRO_RT : (b1 - mb);
        const uint32_t nt_lg_macro = cur_macro * K;

        // Stage 1: macro-batched matmul_block(ct=CT, rt=cur_rt, kt=CI)
        MATH((mop_sync()));
        UNPACK((mop_sync()));
        reconfig_data_format(cb_w, cb_x);
        const uint32_t first_rt = (cur_macro >= RT) ? RT : cur_macro;
        mm_block_init_short(cb_x, cb_w, 0, CT, first_rt, CI);
        uint32_t prev_rt = first_rt;

        cb_reserve_back(cb_lg, nt_lg_macro);
        for (uint32_t sub_b = 0; sub_b < cur_macro; sub_b += RT) {
            const uint32_t cur_rt = (sub_b + RT <= cur_macro) ? RT : (cur_macro - sub_b);
            if (cur_rt != prev_rt) {
                MATH((mop_sync()));
                UNPACK((mop_sync()));
                mm_block_init_short(cb_x, cb_w, 0, CT, cur_rt, CI);
                prev_rt = cur_rt;
            }
            const uint32_t nt_x = cur_rt * CI;
            cb_wait_front(cb_x, nt_x);
            for (uint32_t c0 = 0; c0 < K; c0 += CT) {
                tile_regs_acquire();
                for (uint32_t k = 0; k < CI; ++k) {
                    matmul_block(cb_x, cb_w, k, k * K + c0, 0, 0, CT, cur_rt, CI);
                }
                matmul_block(cb_one, cb_w, 0, CI * K + c0, 0, 0, CT, cur_rt, CI);
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t j = 0; j < cur_rt * CT; ++j) {
                    pack_tile(j, cb_lg);
                }
                tile_regs_release();
            }
            cb_pop_front<true>(cb_x, nt_x);
        }
        cb_push_back(cb_lg, nt_lg_macro);

        // Stage 2: single copy_tile_init per macro-batch, push cb_code & cb_p per block for BRISC overlap
        cb_wait_front(cb_lg, nt_lg_macro);
        MATH((mop_sync()));
        UNPACK((mop_sync()));
        reconfig_data_format_srca(cb_lg);
        copy_tile_init(cb_lg);
        MATH((llk_math_eltwise_binary_sfpu_init<SfpuType::unused, APPROX>()));
        if constexpr (K == 10) {
            MATH((ohp_init_prgm_consts()));
        }

        uint32_t sub_base = 0u;
        for (uint32_t sub_b = 0; sub_b < cur_macro; sub_b += RT) {
            const uint32_t cur_rt = (sub_b + RT <= cur_macro) ? RT : (cur_macro - sub_b);
            for (uint32_t r = 0; r < cur_rt; ++r) {
                tile_regs_acquire();

                if constexpr (K == 10) {
                    copy_tile(cb_lg, sub_base + lg_idx(r, 0, cur_rt), K10_L0);
                    copy_tile(cb_lg, sub_base + lg_idx(r, 1, cur_rt), K10_MOCC);
                    copy_tile(cb_lg, sub_base + lg_idx(r, 2, cur_rt), 3);
                    copy_tile(cb_lg, sub_base + lg_idx(r, 3, cur_rt), 4);
                    copy_tile(cb_lg, sub_base + lg_idx(r, 4, cur_rt), 5);
                    copy_tile(cb_lg, sub_base + lg_idx(r, 5, cur_rt), 6);
                    copy_tile(cb_lg, sub_base + lg_idx(r, 6, cur_rt), 7);
                    MATH((_llk_math_eltwise_binary_sfpu_params_<false>(ohp_k10_pass1_face<PACK_U8>, 0, 0, 0, VM)));

                    copy_tile(cb_lg, sub_base + lg_idx(r, 7, cur_rt), 4);
                    copy_tile(cb_lg, sub_base + lg_idx(r, 8, cur_rt), 5);
                    copy_tile(cb_lg, sub_base + lg_idx(r, 9, cur_rt), 6);
                    MATH((_llk_math_eltwise_binary_sfpu_params_<false>(ohp_k10_pass2_face<PACK_U8>, 0, 0, 0, VM)));
                } else {
                    copy_tile(cb_lg, sub_base + lg_idx(r, 1, cur_rt), GEN_MOCC);
                    MATH((_llk_math_eltwise_binary_sfpu_params_<false>(ohp_gen_init_face<PACK_U8>, 0, 0, 0, VM)));
                    for (uint32_t c = 2; c < K; ++c) {
                        copy_tile(cb_lg, sub_base + lg_idx(r, c, cur_rt), 3);
                        MATH((_llk_math_eltwise_binary_sfpu_params_<false>(ohp_gen_more_face<PACK_U8>, 0, 0, 0, VM, c)));
                    }
                    copy_tile(cb_lg, sub_base + lg_idx(r, 0, cur_rt), 3);
                    MATH((_llk_math_eltwise_binary_sfpu_params_<false>(ohp_gen_final_face<PACK_U8>, 0, 0, 0, VM)));

                    uint32_t c1 = 1;
                    while (c1 + 4 < K) {
                        run_gen_exp_batch<4, false>(sub_base, r, c1, cur_rt);
                        c1 += 4;
                    }
                    if (K - c1 == 4) {
                        run_gen_exp_batch<4, true>(sub_base, r, c1, cur_rt);
                    } else if (K - c1 == 3) {
                        run_gen_exp_batch<3, true>(sub_base, r, c1, cur_rt);
                    } else if (K - c1 == 2) {
                        run_gen_exp_batch<2, true>(sub_base, r, c1, cur_rt);
                    } else if (K - c1 == 1) {
                        run_gen_exp_batch<1, true>(sub_base, r, c1, cur_rt);
                    }
                }

                tile_regs_commit();
                cb_reserve_back(cb_code, 1);
                cb_reserve_back(cb_p, 1);
                tile_regs_wait();
                pack_tile(D_OUT_CODE, cb_code);
                pack_tile(D_OUT_P, cb_p);
                tile_regs_release();
                cb_push_back(cb_code, 1);
                cb_push_back(cb_p, 1);
            }
            sub_base += cur_rt * K;
        }
        cb_pop_front<true>(cb_lg, nt_lg_macro);
    }
}
