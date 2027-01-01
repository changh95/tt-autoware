// SPDX-License-Identifier: Apache-2.0
// lane_head (tt/fused.py), compute (TRISC): g outer, y in [ya, yb) inner, sliding 4-slot window cb_x0..cb_x0+3
// (each input row shifted once by lh_reader), fp32 weights, full-sync 8-tile fp32 DEST, plus in-place SFPU exact
// tie-breaking argmax over C_VALID <= 16 columns (col 0 of Face 0 & Face 2) -> fp32 cb_out in L1.
#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/cb_api.h"

constexpr uint32_t RB = get_compile_time_arg_val(0);
constexpr uint32_t NC = get_compile_time_arg_val(1);
constexpr uint32_t GX = get_compile_time_arg_val(2);
constexpr uint32_t H = get_compile_time_arg_val(3);
constexpr uint32_t CT = get_compile_time_arg_val(4);
constexpr uint32_t RT = get_compile_time_arg_val(5);
constexpr uint32_t CI = get_compile_time_arg_val(6);
constexpr uint32_t WT = get_compile_time_arg_val(7);
constexpr uint32_t C_VALID = get_compile_time_arg_val(8);
constexpr uint32_t PACK_U8 = get_compile_time_arg_val(9);
constexpr uint32_t cb_w = get_compile_time_arg_val(10);
constexpr uint32_t cb_x0 = get_compile_time_arg_val(11);
constexpr uint32_t cb_one = get_compile_time_arg_val(12);
constexpr uint32_t cb_out = get_compile_time_arg_val(13);

constexpr uint32_t G = CT / RT;
constexpr uint32_t ROWT = 3 * CI * RT;
constexpr uint32_t ONE_BLK = (RT - 1) * 3 * CI + 1;
constexpr uint32_t W_BIAS = 9 * CI;
static_assert(C_VALID >= 1 && C_VALID <= 16, "C_VALID fits inside face 0 / face 2");

#ifdef TRISC_MATH
using namespace sfpi;

// Exact smaller-index tie-breaking argmax across columns 0..C_VALID-1 of a 16x16 face (Face 0 / Face 2).
// Result is written to column 0 of each row:
//   PACK_U8=1: 0x4B000000 | argmax (exact normal IEEE fp32 = 8388608.0f + argmax -> low byte is uint8 argmax!)
//   PACK_U8=0: float(argmax) (exact IEEE fp32 0.0f..15.0f)
template <uint32_t CV, uint32_t PU8>
[[gnu::always_inline]] static inline void lh_argmax_face() {
    vInt ie0 = vConstTileId & 14;  // {0, 2, 4, 6, 8, 10, 12, 14} in every row of the 4x8 vector
#pragma GCC unroll 4
    for (uint32_t g = 0; g < 4; ++g) {
        vInt ie = ie0;
        vInt io = ie0 + 1;         // {1, 3, 5, 7, 9, 11, 13, 15}
        vFloat ve = dst_reg[2 * g];
        vFloat vo = dst_reg[2 * g + 1];
        if constexpr (CV < 16) {
            vFloat ninf = -3.4028234e38f;
            v_if(ie >= (int)CV) { ve = ninf; } v_endif;
            v_if(io >= (int)CV) { vo = ninf; } v_endif;
        }
        // Step 1: even (2k) vs odd (2k+1); smaller index (2k) wins ties -> strict '>'
        v_if(vo > ve) {
            ve = vo;
            ie = io;
        }
        v_endif;

        // Step 2: shift right by 1 (col k -> col k+1); shifted has strictly smaller indices -> '>='
        vFloat vs = subvec_shflshr1(ve);
        vInt   is = subvec_shflshr1(ie);
        v_if(vs >= ve) {
            ve = vs;
            ie = is;
        }
        v_endif;

        // Step 3: shift right by 2 (col 1 -> 3, col 5 -> 7); shifted has strictly smaller indices -> '>='
        vs = subvec_shflshr1(ve);
        is = subvec_shflshr1(ie);
        vs = subvec_shflshr1(vs);
        is = subvec_shflshr1(is);
        v_if(vs >= ve) {
            ve = vs;
            ie = is;
        }
        v_endif;

        if constexpr (CV > 8) {
            // Step 4: shift right by 4 (col 3 -> 7); shifted has strictly smaller indices -> '>='
            vs = subvec_shflshr1(ve);
            is = subvec_shflshr1(ie);
            vs = subvec_shflshr1(vs);
            is = subvec_shflshr1(is);
            vs = subvec_shflshr1(vs);
            is = subvec_shflshr1(is);
            vs = subvec_shflshr1(vs);
            is = subvec_shflshr1(is);
            v_if(vs >= ve) {
                ve = vs;
                ie = is;
            }
            v_endif;
            // Rotate right by 1: col 7 -> col 0
            ie = subvec_shflror1(ie);
        } else {
            // CV <= 8: exact argmax is in col 3; rotate right by 5 (3 -> 0)
            ie = subvec_shflror1(ie);
            ie = subvec_shflror1(ie);
            ie = subvec_shflror1(ie);
            ie = subvec_shflror1(ie);
            ie = subvec_shflror1(ie);
        }

        if constexpr (PU8) {
            dst_reg[2 * g] = reinterpret<vFloat>(ie | 0x4B000000);
        } else {
            dst_reg[2 * g] = int32_to_float(ie, 0);
        }
    }
}
#endif

void kernel_main() {
    const uint32_t ci = get_absolute_logical_y() * GX + get_absolute_logical_x();
    if (ci >= NC) {
        return;
    }
    const uint32_t b0 = ci * RB / NC;
    const uint32_t b1 = (ci + 1) * RB / NC;
    if (b0 >= b1) {
        return;
    }
    compute_kernel_hw_startup(cb_w, cb_x0, cb_out);
    reconfig_data_format(cb_w, cb_x0);
    pack_reconfig_data_format(cb_out);
    mm_block_init_short(cb_x0, cb_w, 0, 1, RT, 3 * CI);
    MATH((_llk_math_eltwise_unary_sfpu_init_<SfpuType::unused>()));
    cb_wait_front(cb_w, WT);
    cb_wait_front(cb_one, ONE_BLK);

    const uint32_t ya = b0 * 4;
    const uint32_t yb = b1 * 4;
    const uint32_t ylo = ya ? ya - 1 : 0;
    const uint32_t yhi = yb < H ? yb : H - 1;
    uint32_t g0 = 0;
    for (uint32_t g = 0; g < G; ++g) {
        auto slot = [&](uint32_t yy) -> uint32_t { return cb_x0 + ((g0 + yy - ylo) & 3); };
        for (uint32_t y = ya; y < yb; ++y) {
            tile_regs_acquire();
            for (uint32_t dy = 0; dy < 3; ++dy) {
                if (y + dy < 1 || y + dy > H) {
                    continue;
                }
                const uint32_t cb = slot(y + dy - 1);
                cb_wait_front(cb, ROWT);
                for (uint32_t dx = 0; dx < 3; ++dx) {
                    for (uint32_t k = 0; k < CI; ++k) {
                        matmul_block(cb, cb_w, dx * CI + k, (dy * 3 + dx) * CI + k, 0, 0, 1, RT, 3 * CI);
                    }
                }
            }
            matmul_block(cb_one, cb_w, 0, W_BIAS, 0, 0, 1, RT, 3 * CI);
            // 32x16 matmul output places rows 0..15 in Face 0 (DEST 0..15) and rows 16..31 in Face 1 (DEST 16..31)
            for (uint32_t r = 0; r < RT; ++r) {
                MATH((_llk_math_eltwise_unary_sfpu_params_<false>(
                    []() __attribute__((always_inline)) { lh_argmax_face<C_VALID, PACK_U8>(); },
                    r, (int)VectorMode::R)));
            }
            tile_regs_commit();
            cb_reserve_back(cb_out, RT);
            tile_regs_wait();
            for (uint32_t r = 0; r < RT; ++r) {
                pack_tile(r, cb_out);
            }
            tile_regs_release();
            cb_push_back(cb_out, RT);
            if (y >= 1 && y - 1 >= ylo) {
                cb_pop_front<true>(slot(y - 1), ROWT);
            }
        }
        for (uint32_t yy = yb - 1; yy <= yhi; ++yy) {
            const uint32_t cb = slot(yy);
            cb_wait_front(cb, ROWT);
            cb_pop_front<true>(cb, ROWT);
        }
        g0 += yhi - ylo + 1;
    }
}
