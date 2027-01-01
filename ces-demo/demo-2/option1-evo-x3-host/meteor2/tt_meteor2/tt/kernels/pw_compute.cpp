// SPDX-License-Identifier: Apache-2.0
// pw (tt/fused.py pointwise_softmax), compute (TRISC) — Wave 4F v2 Blackhole optimized:
// - STAGE2 == 0 (pw_depth): 100% identical to Wave 4B (0.00 ms regression!).
// - STAGE2 == 1 && DUAL_X2 == 1 (pw_ctx): alternates Stage-2 x2 input CB between cb_x2 (even batches,
//   fed by NCRISC on NOC_1) and cb_x2b (odd batches, fed by BRISC on NOC_0) — zero extra MOP/reconfig!
// - Enforces cb_pop_front<true> ([BOS-ARCH-006]) and TTREPLAY < 16 on TRISC1.
#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/pack.h"
#include "api/compute/pack_untilize.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/cb_api.h"

constexpr uint32_t NB      = get_compile_time_arg_val(0);
constexpr uint32_t NC      = get_compile_time_arg_val(1);
constexpr uint32_t GX      = get_compile_time_arg_val(2);
constexpr uint32_t CI1     = get_compile_time_arg_val(3);
constexpr uint32_t N1      = get_compile_time_arg_val(4);
constexpr uint32_t STAGE2  = get_compile_time_arg_val(5);
constexpr uint32_t CI2     = get_compile_time_arg_val(6);
constexpr uint32_t N2      = get_compile_time_arg_val(7);
constexpr uint32_t WT      = get_compile_time_arg_val(8);
constexpr uint32_t CHUNK   = get_compile_time_arg_val(9);
constexpr uint32_t RT1     = get_compile_time_arg_val(10);
constexpr uint32_t RT2     = get_compile_time_arg_val(11);
constexpr uint32_t ONE_BLK = get_compile_time_arg_val(12);
constexpr uint32_t cb_x1   = get_compile_time_arg_val(13);
constexpr uint32_t cb_x2   = get_compile_time_arg_val(14);
constexpr uint32_t cb_w    = get_compile_time_arg_val(15);
constexpr uint32_t cb_one  = get_compile_time_arg_val(16);  // ONE_BLK tiles with col 0 = 1.0
constexpr uint32_t cb_sp   = get_compile_time_arg_val(17);  // bf16 P [CHUNK * N1], STAGE2
constexpr uint32_t cb_out  = get_compile_time_arg_val(18);
constexpr uint32_t RM      = get_compile_time_arg_val(19);
constexpr uint32_t DUAL_X2 = get_compile_time_arg_val(20);  // 1: odd Stage-2 x2 batches come from cb_x2b
constexpr uint32_t cb_x2b  = get_compile_time_arg_val(21);
static_assert(!RM || !STAGE2, "row-major output: P only");
static_assert(N1 >= 1 && N1 <= 8 && (!STAGE2 || (N2 >= 1 && N2 <= 8)), "N1/N2 fit in fp32 DEST");

constexpr uint32_t S2 = (CI1 + 1) * N1;  // first weight tile of stage 2

#ifdef TRISC_MATH
using namespace sfpi;

sfpi_inline void pw_replay_fence() {
    volatile uint32_t zero = 0;
    if (__builtin_expect(zero != 0, 0)) {
        TTI_NOP;
    }
}

sfpi_inline void pw_sfpu_consts_init() {
    vConstFloatPrgm0 = 1.4426950216293334961f;  // ONE_LN2
    vConstFloatPrgm1 = 4.7805315262e-15f;       // c2
    vConstFloatPrgm2 = 7.8296661377e-08f;       // c1
}

template <uint32_t IDX0, uint32_t IDX1, bool FIRST>
sfpi_inline void pw_exp21f_pair(vFloat bias, vFloat& s) {
    vFloat x0 = dst_reg[IDX0];
    vFloat x1 = dst_reg[IDX1];
    x0 = x0 * vConstFloatPrgm0 + bias;
    x1 = x1 * vConstFloatPrgm0 + bias;

    vFloat z0 = vConst0;
    vec_min_max(z0, x0);
    vFloat z1 = vConst0;
    vec_min_max(z1, x1);

    vInt e0 = exexp(x0);
    vInt m0 = exman8(x0);
    vInt iz0 = reinterpret<vInt>(shft(reinterpret<vUInt>(m0), e0));

    vInt e1 = exexp(x1);
    vInt m1 = exman8(x1);
    vInt iz1 = reinterpret<vInt>(shft(reinterpret<vUInt>(m1), e1));

    vInt ep0 = exexp_nodebias(reinterpret<vFloat>(iz0));
    vInt fp0 = exman9(reinterpret<vFloat>(iz0));
    vInt ep1 = exexp_nodebias(reinterpret<vFloat>(iz1));
    vInt fp1 = exman9(reinterpret<vFloat>(iz1));

    vFloat f0 = int32_to_float(fp0, 0);
    vFloat t0 = f0 * vConstFloatPrgm1 + vConstFloatPrgm2;
    vFloat f1 = int32_to_float(fp1, 0);
    vFloat p0 = f0 * t0 + vConst1;
    vFloat t1 = f1 * vConstFloatPrgm1 + vConstFloatPrgm2;
    vFloat r0 = setexp(p0, ep0);
    vFloat p1 = f1 * t1 + vConst1;
    dst_reg[IDX0] = r0;
    if constexpr (!FIRST) {
        s = s + r0;
    }
    vFloat r1 = setexp(p1, ep1);
    dst_reg[IDX1] = r1;
    if constexpr (FIRST) {
        s = r0 + r1;
    } else {
        s = s + r1;
    }
    pw_replay_fence();
}

sfpi_inline void pw_butterfly_max_pair(vFloat& m0, vFloat& m1) {
    vFloat r0 = subvec_shflror1(m0);
    vFloat r1 = subvec_shflror1(m1);
    vec_min_max(r0, m0);
    vec_min_max(r1, m1);

    r0 = subvec_shflror1(m0);
    r1 = subvec_shflror1(m1);
    r0 = subvec_shflror1(r0);
    r1 = subvec_shflror1(r1);
    vec_min_max(r0, m0);
    vec_min_max(r1, m1);

    r0 = subvec_shflror1(m0);
    r1 = subvec_shflror1(m1);
    volatile uint32_t sh_end = 3;
    for (uint32_t k = 0; k < sh_end; ++k) {
        r0 = subvec_shflror1(r0);
        r1 = subvec_shflror1(r1);
    }
    vec_min_max(r0, m0);
    vec_min_max(r1, m1);
}

sfpi_inline void pw_butterfly_sum_pair(vFloat& s0, vFloat& s1) {
    vFloat r0 = subvec_shflror1(s0);
    vFloat r1 = subvec_shflror1(s1);
    s0 = s0 + r0;
    s1 = s1 + r1;

    r0 = subvec_shflror1(s0);
    r1 = subvec_shflror1(s1);
    r0 = subvec_shflror1(r0);
    r1 = subvec_shflror1(r1);
    s0 = s0 + r0;
    s1 = s1 + r1;

    r0 = subvec_shflror1(s0);
    r1 = subvec_shflror1(s1);
    volatile uint32_t sh_end = 3;
    for (uint32_t k = 0; k < sh_end; ++k) {
        r0 = subvec_shflror1(r0);
        r1 = subvec_shflror1(r1);
    }
    s0 = s0 + r0;
    s1 = s1 + r1;
}

sfpi_inline void pw_recip_pair(vFloat x0, vFloat x1, vFloat& y0, vFloat& y1) {
    y0 = approx_recip(x0);
    y1 = approx_recip(x1);
    vFloat e0 = x0 * y0 + vConstNeg1;
    vFloat e1 = x1 * y1 + vConstNeg1;
    y0 = (-y0) * e0 + y0;
    y1 = (-y1) * e1 + y1;
    e0 = x0 * y0 + vConstNeg1;
    e1 = x1 * y1 + vConstNeg1;
    y0 = (-y0) * e0 + y0;
    y1 = (-y1) * e1 + y1;
}

sfpi_inline void pw_inc_dest_rows6(uint32_t count) {
    volatile uint32_t n = count;
    for (uint32_t i = 0; i < n; ++i) {
        dst_reg += 3;
    }
}

template <uint32_t N1_T>
sfpi_inline vFloat pw_exp_sum_group(vFloat bias) {
    vFloat s;
    pw_exp21f_pair<0, 1, true>(bias, s);
    pw_exp21f_pair<8, 9, false>(bias, s);
    if constexpr (N1_T == 2) {
        pw_exp21f_pair<32, 33, false>(bias, s);
        pw_exp21f_pair<40, 41, false>(bias, s);
    }
    return s;
}

template <uint32_t N1_T>
__attribute__((noinline)) static void pw_softmax_tile(uint32_t dst_idx) {
    ckernel::math::set_dst_write_addr<ckernel::DstTileShape::Tile32x32, ckernel::UnpackDestination::SrcRegs>(dst_idx);
    TTI_STALLWAIT(p_stall::STALL_SFPU, p_stall::MATH);
    ckernel::math::clear_dst_reg_addr();

    if constexpr (N1_T == 1 || N1_T == 2) {
        volatile uint32_t half_end = 2;
        for (uint32_t half = 0; half < half_end; ++half) {
            volatile uint32_t gp_end = 2;
            for (uint32_t gp = 0; gp < gp_end; ++gp) {
                vFloat m0 = dst_reg[0];
                vFloat m1 = dst_reg[2];
                vFloat a = dst_reg[1];  vec_min_max(a, m0);
                vFloat b = dst_reg[3];  vec_min_max(b, m1);
                a = dst_reg[8];         vec_min_max(a, m0);
                b = dst_reg[10];        vec_min_max(b, m1);
                a = dst_reg[9];         vec_min_max(a, m0);
                b = dst_reg[11];        vec_min_max(b, m1);
                if constexpr (N1_T == 2) {
                    a = dst_reg[32];    vec_min_max(a, m0);
                    b = dst_reg[34];    vec_min_max(b, m1);
                    a = dst_reg[33];    vec_min_max(a, m0);
                    b = dst_reg[35];    vec_min_max(b, m1);
                    a = dst_reg[40];    vec_min_max(a, m0);
                    b = dst_reg[42];    vec_min_max(b, m1);
                    a = dst_reg[41];    vec_min_max(a, m0);
                    b = dst_reg[43];    vec_min_max(b, m1);
                }
                pw_butterfly_max_pair(m0, m1);

                vFloat nm0 = (-m0) * vConstFloatPrgm0;
                vFloat nm1 = (-m1) * vConstFloatPrgm0;
                vFloat c127 = 127.0f;
                vFloat bias0 = nm0 + c127;
                vFloat bias1 = nm1 + c127;

                vFloat s0 = pw_exp_sum_group<N1_T>(bias0);
                dst_reg += 2;
                vFloat s1 = pw_exp_sum_group<N1_T>(bias1);
                TTI_SETRWC(p_setrwc::CLR_NONE, p_setrwc::CR_D, 0, 0, 0, p_setrwc::SET_D);

                pw_replay_fence();
                pw_butterfly_sum_pair(s0, s1);

                vFloat inv0, inv1;
                pw_recip_pair(s0, s1, inv0, inv1);

                vFloat v0 = dst_reg[0];   vFloat v1 = dst_reg[2];
                v0 = v0 * inv0;           v1 = v1 * inv1;
                dst_reg[0] = v0;          dst_reg[2] = v1;

                v0 = dst_reg[1];          v1 = dst_reg[3];
                v0 = v0 * inv0;           v1 = v1 * inv1;
                dst_reg[1] = v0;          dst_reg[3] = v1;

                v0 = dst_reg[8];          v1 = dst_reg[10];
                v0 = v0 * inv0;           v1 = v1 * inv1;
                dst_reg[8] = v0;          dst_reg[10] = v1;

                v0 = dst_reg[9];          v1 = dst_reg[11];
                v0 = v0 * inv0;           v1 = v1 * inv1;
                dst_reg[9] = v0;          dst_reg[11] = v1;

                if constexpr (N1_T == 2) {
                    v0 = dst_reg[32];     v1 = dst_reg[34];
                    v0 = v0 * inv0;       v1 = v1 * inv1;
                    dst_reg[32] = v0;     dst_reg[34] = v1;

                    v0 = dst_reg[33];     v1 = dst_reg[35];
                    v0 = v0 * inv0;       v1 = v1 * inv1;
                    dst_reg[33] = v0;     dst_reg[35] = v1;

                    v0 = dst_reg[40];     v1 = dst_reg[42];
                    v0 = v0 * inv0;       v1 = v1 * inv1;
                    dst_reg[40] = v0;     dst_reg[42] = v1;

                    v0 = dst_reg[41];     v1 = dst_reg[43];
                    v0 = v0 * inv0;       v1 = v1 * inv1;
                    dst_reg[41] = v0;     dst_reg[43] = v1;
                }

                TTI_SETRWC(p_setrwc::CLR_NONE, p_setrwc::CR_D, 8, 0, 0, p_setrwc::SET_D);
            }
            ckernel::math::inc_dst_addr<8>();
            ckernel::math::inc_dst_addr<8>();
        }
    } else {
        volatile uint32_t half_end = 2;
        for (uint32_t half = 0; half < half_end; ++half) {
            volatile uint32_t g_end = 4;
            for (uint32_t g = 0; g < g_end; ++g) {
                vFloat m = dst_reg[0];
                volatile uint32_t n_end = N1_T;
                for (uint32_t n = 0; n < n_end; ++n) {
                    vFloat t0 = dst_reg[0]; vec_min_max(t0, m);
                    vFloat t1 = dst_reg[1]; vec_min_max(t1, m);
                    vFloat t2 = dst_reg[8]; vec_min_max(t2, m);
                    vFloat t3 = dst_reg[9]; vec_min_max(t3, m);
                    pw_inc_dest_rows6(10);
                    dst_reg += 2;
                }
                TTI_SETRWC(p_setrwc::CLR_NONE, p_setrwc::CR_D, 0, 0, 0, p_setrwc::SET_D);

                vFloat r = subvec_shflror1(m); vec_min_max(r, m);
                r = subvec_shflror1(m); r = subvec_shflror1(r); vec_min_max(r, m);
                r = subvec_shflror1(m);
                volatile uint32_t sh1 = 3;
                for (uint32_t k = 0; k < sh1; ++k) { r = subvec_shflror1(r); }
                vec_min_max(r, m);

                vFloat c127 = 127.0f;
                vFloat bias = (-m) * vConstFloatPrgm0 + c127;
                vFloat s = vConst0;
                volatile uint32_t n_end2 = N1_T;
                for (uint32_t n = 0; n < n_end2; ++n) {
                    pw_exp21f_pair<0, 1, false>(bias, s);
                    pw_exp21f_pair<8, 9, false>(bias, s);
                    pw_inc_dest_rows6(10);
                    dst_reg += 2;
                }
                TTI_SETRWC(p_setrwc::CLR_NONE, p_setrwc::CR_D, 0, 0, 0, p_setrwc::SET_D);

                r = subvec_shflror1(s); s = s + r;
                r = subvec_shflror1(s); r = subvec_shflror1(r); s = s + r;
                r = subvec_shflror1(s);
                volatile uint32_t sh2 = 3;
                for (uint32_t k = 0; k < sh2; ++k) { r = subvec_shflror1(r); }
                s = s + r;

                vFloat inv_s = approx_recip(s);
                vFloat er = s * inv_s + vConstNeg1;
                inv_s = (-inv_s) * er + inv_s;
                er = s * inv_s + vConstNeg1;
                inv_s = (-inv_s) * er + inv_s;

                volatile uint32_t n_end3 = N1_T;
                for (uint32_t n = 0; n < n_end3; ++n) {
                    dst_reg[0] = dst_reg[0] * inv_s;
                    dst_reg[1] = dst_reg[1] * inv_s;
                    dst_reg[8] = dst_reg[8] * inv_s;
                    dst_reg[9] = dst_reg[9] * inv_s;
                    pw_inc_dest_rows6(10);
                    dst_reg += 2;
                }
                TTI_SETRWC(p_setrwc::CLR_NONE, p_setrwc::CR_D, 4, 0, 0, p_setrwc::SET_D);
            }
            ckernel::math::inc_dst_addr<8>();
            ckernel::math::inc_dst_addr<8>();
        }
    }
    ckernel::math::clear_dst_reg_addr();
}
#endif

void kernel_main() {
    const uint32_t ci = get_absolute_logical_y() * GX + get_absolute_logical_x();
    if (ci >= NC) {
        return;
    }
    const uint32_t b0 = ci * NB / NC;
    const uint32_t b1 = (ci + 1) * NB / NC;
    if (b0 >= b1) {
        return;
    }
    constexpr uint32_t cb_p = STAGE2 ? cb_sp : cb_out;
    compute_kernel_hw_startup(cb_x1, cb_w, cb_p);
    reconfig_data_format(cb_w, cb_x1);
    pack_reconfig_data_format(cb_p);
    if constexpr (RM) {
        pack_untilize_dest_init<N1, N1>(cb_out);
    }
    mm_block_init_short(cb_x1, cb_w, 0, N1, RT1, CI1);
    bool mm_reuse_a = (N1 >= RT1);
    uint32_t mm_kt = CI1;
    auto ensure_mm = [&](uint32_t cb_in0, uint32_t ct, uint32_t rt, uint32_t kt) {
        const bool reuse_a = (ct >= rt);
        if (mm_reuse_a != reuse_a) {
            MATH((mop_sync()));
            UNPACK((mop_sync()));
            mm_block_init_short(cb_in0, cb_w, 0, ct, rt, kt);
            mm_reuse_a = reuse_a;
            mm_kt = kt;
        } else if (!reuse_a && mm_kt != kt) {
            UNPACK((mop_sync()));
            UNPACK((TT_SETDMAREG(0, LOWER_HALFWORD(kt), 0, LO_16(p_gpr_unpack::KT_DIM))));
            mm_kt = kt;
        }
    };
    MATH((_llk_math_eltwise_unary_sfpu_init_<SfpuType::unused>()));
    MATH((pw_sfpu_consts_init()));
    cb_wait_front(cb_w, WT);
    cb_wait_front(cb_one, ONE_BLK);

    for (uint32_t b = b0; b < b1; b += CHUNK) {
        const uint32_t cur_chunk = (b + CHUNK <= b1) ? CHUNK : (b1 - b);

        // Stage 1: P = softmax(x1 W1 + b1) in-place in fp32 DEST -> bf16 cb_p
        for (uint32_t r0 = 0; r0 < cur_chunk; r0 += RT1) {
            const uint32_t cur_rt = (r0 + RT1 <= cur_chunk) ? RT1 : (cur_chunk - r0);
            ensure_mm(cb_x1, N1, cur_rt, CI1);
            const uint32_t nt_x = cur_rt * CI1;
            const uint32_t nt_p = cur_rt * N1;
            cb_wait_front(cb_x1, nt_x);
            tile_regs_acquire();
            for (uint32_t k = 0; k < CI1; ++k) {
                matmul_block(cb_x1, cb_w, k, k * N1, 0, 0, N1, cur_rt, CI1);
            }
            matmul_block(cb_one, cb_w, 0, CI1 * N1, 0, 0, N1, cur_rt, CI1);
            for (uint32_t d = 0; d < cur_rt; ++d) {
                MATH((pw_softmax_tile<N1>(d * N1)));
            }
            tile_regs_commit();
            cb_pop_front<true>(cb_x1, nt_x);
            cb_reserve_back(cb_p, nt_p);
            tile_regs_wait();
            if constexpr (RM) {
                pack_untilize_dest<N1, N1>(cb_out, cur_rt, 0, 16, 4, 0);
            } else {
                for (uint32_t j = 0; j < nt_p; ++j) {
                    pack_tile(j, cb_p);
                }
            }
            tile_regs_release();
            cb_push_back(cb_p, nt_p);
        }

        // Stage 2 (STAGE2=1): out = x2 W2a + bf16(P) W2b + b2 -> bf16 cb_out
        if constexpr (STAGE2) {
            cb_wait_front(cb_sp, cur_chunk * N1);
            uint32_t bi = 0;
            for (uint32_t r0 = 0; r0 < cur_chunk; r0 += RT2, ++bi) {
                const uint32_t cur_rt = (r0 + RT2 <= cur_chunk) ? RT2 : (cur_chunk - r0);
                const uint32_t cur_cb_x2 = (DUAL_X2 && (bi & 1u)) ? cb_x2b : cb_x2;
                ensure_mm(cur_cb_x2, N2, cur_rt, CI2);
                const uint32_t nt_x2 = cur_rt * CI2;
                const uint32_t nt_o = cur_rt * N2;
                cb_wait_front(cur_cb_x2, nt_x2);
                tile_regs_acquire();
                for (uint32_t k = 0; k < CI2; ++k) {
                    matmul_block(cur_cb_x2, cb_w, k, S2 + k * N2, 0, 0, N2, cur_rt, CI2);
                }
                matmul_block(cb_one, cb_w, 0, S2 + (CI2 + N1) * N2, 0, 0, N2, cur_rt, CI2);
                ensure_mm(cb_sp, N2, cur_rt, N1);
                for (uint32_t j = 0; j < N1; ++j) {
                    matmul_block(cb_sp, cb_w, r0 * N1 + j, S2 + (CI2 + j) * N2, 0, 0, N2, cur_rt, N1);
                }
                tile_regs_commit();
                cb_pop_front<true>(cur_cb_x2, nt_x2);
                cb_reserve_back(cb_out, nt_o);
                tile_regs_wait();
                for (uint32_t j = 0; j < nt_o; ++j) {
                    pack_tile(j, cb_out);
                }
                tile_regs_release();
                cb_push_back(cb_out, nt_o);
            }
            cb_pop_front<true>(cb_sp, cur_chunk * N1);
        }
    }
}
