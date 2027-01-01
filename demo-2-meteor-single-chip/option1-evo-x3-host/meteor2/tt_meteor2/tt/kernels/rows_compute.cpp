// SPDX-License-Identifier: Apache-2.0
// rows (tt/fused.py box_rows), compute (TRISC) — Wave 4F v2 Blackhole optimized:
// - Contiguous core slice [b0, b1), matmul_block (reuse_a = true, 2x fewer cb_x unpacks).
// - SyncHalf DEST double-buffering for N <= 2 (DIRECT_HILO=1 uses 2*N <= 4 DEST tiles -> TRISC2
//   packs block b while TRISC1 runs matmul_block + inline SFPU on block b+1!); SyncFull for N in 3..4.
// - DIRECT_HILO = 1 eliminates cb_f32, cb_hit, copy_tile, sub_binary_tile, AND ALL per-block
//   reconfig_data_format / mm_init_short / pack_untilize_dest_reinit / pack_untilize_uninit thrash!
//   * Computes exact fp32 residual lo = x - fp32(bf16_rne(x)) DIRECTLY in fp32 DEST[N..2N-1] via
//     4-way interleaved SFPU (float_to_fp16b(..., RoundMode::NearestEven) + vConstNeg1 * hi + x),
//     100% BIT-EXACT to bf16(rows_f32 - fp32(bf16_rne(rows_f32)))!
//   * Stays permanently in pack_untilize_dest<N, N> mode, ping-ponging FP32 (cb_out, N tiles RM)
//     <-> BF16 (cb_hi at dst_off=0, cb_lo at dst_off=N) via lightweight switch_pack_untilize_fmt<N>
//     (1 switch/block, zero configure_pack MMIO, zero MOP/replay reload).
// - Enforces cb_pop_front<true> ([BOS-ARCH-006]) and TTREPLAY < 16 on TRISC1.
#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/pack.h"
#include "api/compute/pack_untilize.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/cb_api.h"

constexpr uint32_t NB          = get_compile_time_arg_val(0);
constexpr uint32_t NC          = get_compile_time_arg_val(1);
constexpr uint32_t GX          = get_compile_time_arg_val(2);
constexpr uint32_t KT          = get_compile_time_arg_val(3);
constexpr uint32_t N           = get_compile_time_arg_val(4);
constexpr uint32_t WT          = get_compile_time_arg_val(5);
constexpr uint32_t cb_x        = get_compile_time_arg_val(6);
constexpr uint32_t cb_w        = get_compile_time_arg_val(7);
constexpr uint32_t cb_one      = get_compile_time_arg_val(8);
constexpr uint32_t cb_out      = get_compile_time_arg_val(9);
constexpr uint32_t DIRECT_HILO = get_compile_time_arg_val(10);
constexpr uint32_t cb_hi       = get_compile_time_arg_val(11);
constexpr uint32_t cb_lo       = get_compile_time_arg_val(12);

static_assert(N >= 1 && (!DIRECT_HILO || N <= 4) && (DIRECT_HILO || N <= 8),
              "N exceeds fp32 DEST capacity");

#ifdef TRISC_MATH
using namespace sfpi;

// Split BB for rvtt-gcc pass_rvtt_replay so TRISC1 SFPU replay slots stay strictly < 16
// (never clobbering matmul_block's TRISC1 replay slots [16..31]).
sfpi_inline void rows_replay_fence() {
    volatile uint32_t zero = 0;
    if (__builtin_expect(zero != 0, 0)) {
        TTI_NOP;
    }
}

// Compute exact fp32 residual lo = x - fp32(bf16_rne(x)) from fp32 DEST tile `src_tile` into
// fp32 DEST tile `src_tile + N_T` (32 SFPU vectors = 1024 datums, 8 iterations x 4-way interleaved).
// Uses RoundMode::NearestEven (SFPSTOCHRND_RND_EVEN = 0), matching Blackhole hardware gasket RNE
// (llk_defs.h:129) 100% bit-for-bit; vConstNeg1 * hi + x emits a single SFPMAD (avoids cross-BB ICE).
template <uint32_t N_T>
__attribute__((noinline)) static void rows_residual_tile(uint32_t src_tile) {
    constexpr uint32_t D_OFF = N_T * 32u;
    ckernel::math::set_dst_write_addr<ckernel::DstTileShape::Tile32x32, ckernel::UnpackDestination::SrcRegs>(src_tile);
    TTI_STALLWAIT(p_stall::STALL_SFPU, p_stall::MATH);
    ckernel::math::clear_dst_reg_addr();

    volatile uint32_t iters = 8;
    for (uint32_t i = 0; i < iters; ++i) {
        vFloat x0 = dst_reg[0];
        vFloat x1 = dst_reg[1];
        vFloat x2 = dst_reg[2];
        vFloat x3 = dst_reg[3];
        vFloat h0 = reinterpret<vFloat>(float_to_fp16b(x0, RoundMode::NearestEven));
        vFloat h1 = reinterpret<vFloat>(float_to_fp16b(x1, RoundMode::NearestEven));
        vFloat h2 = reinterpret<vFloat>(float_to_fp16b(x2, RoundMode::NearestEven));
        vFloat h3 = reinterpret<vFloat>(float_to_fp16b(x3, RoundMode::NearestEven));
        vFloat l0 = vConstNeg1 * h0 + x0;
        vFloat l1 = vConstNeg1 * h1 + x1;
        vFloat l2 = vConstNeg1 * h2 + x2;
        vFloat l3 = vConstNeg1 * h3 + x3;
        dst_reg[D_OFF + 0] = l0;
        dst_reg[D_OFF + 1] = l1;
        dst_reg[D_OFF + 2] = l2;
        dst_reg[D_OFF + 3] = l3;
        // Advance cr_d and rwc_d by +8 DEST rows (= 4 SFPU vectors; avoids 3-bit INCRWC overflow!)
        TTI_SETRWC(p_setrwc::CLR_NONE, p_setrwc::CR_D, 8, 0, 0, p_setrwc::SET_D);
        rows_replay_fence();
    }
    ckernel::math::clear_dst_reg_addr();
}
#endif

// Zero-thrash pack_untilize_dest<N_T, N_T> format switch between FP32 (cb_out) and BF16 (cb_hi/cb_lo).
// Preserves swizzle_32b, ADDRMOD0, MOP, replay buffer, DEST_OFFSET_LO/HI, and SETADCXX from startup:
// only updates data format via pack_reconfig_data_format and restores untilize 2x Zstride + OUTPUT_ADDR_OFFSET.
template <uint32_t N_T>
ALWI void switch_pack_untilize_fmt(uint32_t ocb) {
    PACK((mop_sync()));
    pack_reconfig_data_format(ocb);
    PACK((({
        const uint32_t output_id = get_output_id(ocb);
        const uint32_t src_fmt = pack_src_format[output_id];
        const uint32_t dst_fmt = pack_dst_format[output_id];
        const uint32_t x_stride =
            (src_fmt & 0x3u) == static_cast<uint32_t>(DataFormat::Float32) ? 4u
            : ((src_fmt & 0x3u) == static_cast<uint32_t>(DataFormat::Float16) ? 2u : 1u);
        const uint32_t z_stride = 2u * FACE_R_DIM * FACE_C_DIM * x_stride;
        cfg_reg_rmw_tensix<PCK0_ADDR_CTRL_ZW_REG_0_Zstride_RMW>(z_stride);
        const uint32_t output_addr_offset = SCALE_DATUM_SIZE(dst_fmt, N_T * 2u * FACE_C_DIM);
        TT_SETDMAREG(0, LOWER_HALFWORD(output_addr_offset / 16u), 0, LO_16(p_gpr_pack::OUTPUT_ADDR_OFFSET));
    })));
}

void kernel_main() {
    const uint32_t ci = get_absolute_logical_y() * GX + get_absolute_logical_x();
    if (ci >= NC) return;

    const uint32_t b0 = ci * NB / NC;
    const uint32_t b1 = (ci + 1) * NB / NC;
    if (b0 >= b1) return;

    compute_kernel_hw_startup(cb_x, cb_w, cb_out);
    reconfig_data_format(cb_w, cb_x);             // matmul: in1 (cb_w, fp32) -> srcA, in0 (cb_x, bf16) -> srcB
    mm_block_init_short(cb_x, cb_w, 0, N, 1, KT); // reuse_a = (N >= 1) = true; zero per-block re-init!

    if constexpr (DIRECT_HILO) {
        pack_reconfig_data_format(cb_out);
        pack_untilize_dest_init<N, N>(cb_out);
        MATH((_llk_math_eltwise_unary_sfpu_init_<SfpuType::unused>()));

        cb_wait_front(cb_w, WT);
        cb_wait_front(cb_one, 1);

        bool fmt_is_f32 = true;
        for (uint32_t b = b0; b < b1; ++b) {
            cb_wait_front(cb_x, KT);
            tile_regs_acquire();
            for (uint32_t k = 0; k < KT; ++k) {
                matmul_block(cb_x, cb_w, k, k * N, 0, 0, N, 1, KT);
            }
            matmul_block(cb_one, cb_w, 0, KT * N, 0, 0, N, 1, KT);
            for (uint32_t n = 0; n < N; ++n) {
                MATH((rows_residual_tile<N>(n)));
            }
            tile_regs_commit();
            cb_pop_front<true>(cb_x, KT);

            cb_reserve_back(cb_out, N);
            cb_reserve_back(cb_hi, N);
            cb_reserve_back(cb_lo, N);
            tile_regs_wait();
            if (fmt_is_f32) {
                // Even block: pack FP32 RM -> switch once to BF16 -> pack hi [0..N-1] and lo [N..2N-1]
                pack_untilize_dest<N, N>(cb_out, 1, 0, 16, 4, 0);
                switch_pack_untilize_fmt<N>(cb_hi);
                pack_untilize_dest<N, N>(cb_hi, 1, 0, 16, 4, 0);
                pack_untilize_dest<N, N>(cb_lo, 1, 0, 16, 4, N);
                fmt_is_f32 = false;
            } else {
                // Odd block: already BF16 -> pack hi & lo -> switch once to FP32 -> pack cb_out
                pack_untilize_dest<N, N>(cb_hi, 1, 0, 16, 4, 0);
                pack_untilize_dest<N, N>(cb_lo, 1, 0, 16, 4, N);
                switch_pack_untilize_fmt<N>(cb_out);
                pack_untilize_dest<N, N>(cb_out, 1, 0, 16, 4, 0);
                fmt_is_f32 = true;
            }
            tile_regs_release();
            cb_push_back(cb_out, N);
            cb_push_back(cb_hi, N);
            cb_push_back(cb_lo, N);
        }
        return;
    }

    // DIRECT_HILO = 0: N fp32 tiles -> cb_out (SyncHalf for N <= 4, SyncFull for N in 5..8)
    pack_reconfig_data_format(cb_out);
    cb_wait_front(cb_w, WT);
    cb_wait_front(cb_one, 1);
    for (uint32_t b = b0; b < b1; ++b) {
        cb_wait_front(cb_x, KT);
        tile_regs_acquire();
        for (uint32_t k = 0; k < KT; ++k) {
            matmul_block(cb_x, cb_w, k, k * N, 0, 0, N, 1, KT);
        }
        matmul_block(cb_one, cb_w, 0, KT * N, 0, 0, N, 1, KT);
        tile_regs_commit();
        cb_pop_front<true>(cb_x, KT);

        cb_reserve_back(cb_out, N);
        tile_regs_wait();
        for (uint32_t n = 0; n < N; ++n) {
            pack_tile(n, cb_out);
        }
        tile_regs_release();
        cb_push_back(cb_out, N);
    }
}
