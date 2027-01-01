// SPDX-License-Identifier: Apache-2.0
// conv3x3 v3 (Wave 4G, BOS Eagle-N A0), compute (TRISC) — shared by c3 (W % 32 == 0) and c3w (general width / dilation):
//   - Zero-cycle hardware packer ReLU via pack_relu_config(ReluType::ZERO_RELU / NO_RELU): eliminates ALL
//     SFPU batch_relu_tiles passes & STALLWAIT(STALL_SFPU, MATH) (saves ~0.8-1.1 ms on ctx0+depth0 alone!).
//     Configured AFTER pack_untilize_dest_init (for RM=1 safety) and unconditionally restored to NO_RELU before exit.
//   - Native bfloat8_b weight + cb_eye support (W_BFP8=1) via 3-arg compute_kernel_hw_startup(cb_w, cb_x0, cb_out)
//     with ZERO inner-loop SrcA reconfigs (halves SrcA unpack traffic on ctx0+depth0!).
//   - Compact 1-tile cb_one broadcast via kt=0 when ONE_BLK == 1 (100% compatible with c3w passing full ONE_BLK).
//   - Always cb_pop_front<true>(...) per [BOS-ARCH-006].
#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/pack_untilize.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/cb_api.h"

constexpr uint32_t U       = get_compile_time_arg_val(0);
constexpr uint32_t NC      = get_compile_time_arg_val(1);
constexpr uint32_t GX      = get_compile_time_arg_val(2);
constexpr uint32_t H       = get_compile_time_arg_val(3);
constexpr uint32_t CT      = get_compile_time_arg_val(4);
constexpr uint32_t CI      = get_compile_time_arg_val(5);
constexpr uint32_t CO      = get_compile_time_arg_val(6);
constexpr uint32_t cb_w    = get_compile_time_arg_val(7);
constexpr uint32_t cb_x0   = get_compile_time_arg_val(8);
constexpr uint32_t cb_res  = get_compile_time_arg_val(9);
constexpr uint32_t cb_one  = get_compile_time_arg_val(10);
constexpr uint32_t cb_out  = get_compile_time_arg_val(11);
constexpr uint32_t WT      = get_compile_time_arg_val(12);
constexpr uint32_t HAS_RES = get_compile_time_arg_val(13);
constexpr uint32_t RELU    = get_compile_time_arg_val(14);
constexpr uint32_t RT      = get_compile_time_arg_val(15);  // column tiles per unit (reader group)
constexpr uint32_t CT_     = get_compile_time_arg_val(16);  // output channel tiles per DEST block
constexpr uint32_t RM      = get_compile_time_arg_val(17);
constexpr uint32_t D       = get_compile_time_arg_val(18);  // dilation (1 or 2)
constexpr uint32_t NSL     = get_compile_time_arg_val(19);  // input row slots, power of 2 > 2*D
constexpr uint32_t RT_MM   = get_compile_time_arg_val(20);  // column tiles per matmul DEST pass (<= RT)
constexpr uint32_t USE_EYE = get_compile_time_arg_val(21);  // 1: residual via cb_eye; 0: W_IDENT (c3w)
constexpr uint32_t cb_eye  = get_compile_time_arg_val(22);
constexpr uint32_t W_BFP8  = get_compile_time_arg_val(23);  // 1: bfloat8_b weights & cb_eye (0 for c3w / bf16)
constexpr uint32_t ONE_BLK = get_compile_time_arg_val(24);  // 1 when broadcast, else (RT_MM-1)*3*CI + 1

static_assert(NSL > 2u * D && (NSL & (NSL - 1u)) == 0u, "slots");
static_assert(RT_MM >= 1u && RT_MM <= RT && RT_MM * CT_ <= 8u, "DEST fit");

constexpr uint32_t NB         = CO / CT_;
constexpr uint32_t ROWT       = 3u * CI * RT;
constexpr uint32_t BIAS_KT    = (ONE_BLK == 1u) ? 0u : (3u * CI);
constexpr uint32_t RES_BLK    = (RT - 1u) * 3u * CI + CO;
constexpr uint32_t W_BIAS     = 9u * CI * CO;
constexpr uint32_t W_IDENT    = (9u * CI + 1u) * CO;
constexpr bool     SINGLE_RES = (CT_ >= RT_MM);
constexpr uint32_t EYE_T      = SINGLE_RES ? 1u : (2u * CT_ - 1u);
constexpr uint32_t EYE_MID    = SINGLE_RES ? 0u : (CT_ - 1u);

static_assert(!RM || NB == 1u, "row-major output: one channel block");

// Compile-time constant hardware packer ReLU toggle (mandatory Blackhole TTI_SETDMAREG safety!).
static __attribute__((noinline)) void set_pack_relu_hw(bool on) {
    if (on) {
        pack_relu_config(static_cast<uint32_t>(ReluType::ZERO_RELU));
    } else {
        pack_relu_config(static_cast<uint32_t>(ReluType::NO_RELU));
    }
}

void kernel_main() {
    const uint32_t ci = get_absolute_logical_y() * GX + get_absolute_logical_x();
    if (ci >= NC) return;

    const uint32_t u0 = ci * U / NC;
    const uint32_t u1 = (ci + 1u) * U / NC;
    if (u0 >= u1) return;

    // 3-arg HW startup: SrcA = cb_w (bf16 or bfp8_b), SrcB = cb_x0 (bf16), OUT = cb_out (bf16)
    compute_kernel_hw_startup(cb_w, cb_x0, cb_out);
    reconfig_data_format(cb_w, cb_x0);
    pack_reconfig_data_format(cb_out);
    if constexpr (RM) {
        pack_untilize_dest_init<CT_, CO>(cb_out);
    }
    // MUST configure hardware packer ReLU AFTER pack_untilize_dest_init (which clears STACC_RELU_ApplyRelu to 0)!
    set_pack_relu_hw(RELU != 0u);

    // Single init covers all r0 sub-blocks (reuse_a = (CT_ >= rt_cur) is invariant across r0!)
    MATH((mop_sync()));
    UNPACK((mop_sync()));
    mm_block_init_short(cb_x0, cb_w, 0, CT_, RT_MM, 3u * CI);

    cb_wait_front(cb_w, WT);
    cb_wait_front(cb_one, ONE_BLK);
    if constexpr (USE_EYE != 0) {
        cb_wait_front(cb_eye, EYE_T);
    }

    uint32_t u  = u0;
    uint32_t g0 = 0u;

    while (u < u1) {
        const uint32_t ya = u % H;
        uint32_t yb       = H;
        if (yb - ya > u1 - u) yb = ya + (u1 - u);
        u += yb - ya;

        const uint32_t ylo = (ya >= D) ? (ya - D) : 0u;
        const uint32_t yhi = (yb - 1u + D < H) ? (yb - 1u + D) : (H - 1u);
        auto slot = [&](uint32_t yy) -> uint32_t { return cb_x0 + ((g0 + yy - ylo) & (NSL - 1u)); };

        for (uint32_t y = ya; y < yb; ++y) {
            if constexpr (HAS_RES != 0) {
                cb_wait_front(cb_res, RES_BLK);
            }
            // Wait once per valid input row y + (dy - 1)*D before all (nb, r0) passes
            for (uint32_t dy = 0; dy < 3u; ++dy) {
                if (y + dy * D < D || y + dy * D >= H + D) continue;
                cb_wait_front(slot(y + dy * D - D), ROWT);
            }

            for (uint32_t nb = 0; nb < NB; ++nb) {
                const uint32_t n0 = nb * CT_;
                for (uint32_t r0 = 0; r0 < RT; r0 += RT_MM) {
                    const uint32_t rt_cur = (r0 + RT_MM <= RT) ? RT_MM : (RT - r0);
                    const uint32_t r_off  = r0 * 3u * CI;
                    tile_regs_acquire();

                    for (uint32_t dy = 0; dy < 3u; ++dy) {
                        if (y + dy * D < D || y + dy * D >= H + D) continue;
                        const uint32_t cb = slot(y + dy * D - D);
                        for (uint32_t dx = 0; dx < 3u; ++dx) {
                            for (uint32_t k = 0; k < CI; ++k) {
                                matmul_block(cb, cb_w,
                                             r_off + dx * CI + k,
                                             ((dy * 3u + dx) * CI + k) * CO + n0,
                                             0, 0, CT_, rt_cur, 3u * CI);
                            }
                        }
                    }

                    matmul_block(cb_one, cb_w, 0, W_BIAS + n0, 0, 0, CT_, rt_cur, BIAS_KT);

                    if constexpr (HAS_RES != 0) {
                        if constexpr (USE_EYE != 0) {
                            if constexpr (SINGLE_RES) {
                                for (uint32_t r = 0; r < rt_cur; ++r) {
                                    for (uint32_t c = 0; c < CT_; ++c) {
                                        matmul_block(cb_res, cb_eye,
                                                     (r0 + r) * 3u * CI + n0 + c, EYE_MID,
                                                     r * CT_ + c, 0, 1u, 1u, 3u * CI);
                                    }
                                }
                            } else {
                                for (uint32_t c = 0; c < CT_; ++c) {
                                    matmul_block(cb_res, cb_eye,
                                                 r_off + n0 + c, EYE_MID - c,
                                                 0, 0, CT_, rt_cur, 3u * CI);
                                }
                            }
                        } else {
                            for (uint32_t c = 0; c < CT_; ++c) {
                                matmul_block(cb_res, cb_w,
                                             r_off + n0 + c, W_IDENT + (n0 + c) * CO + n0,
                                             0, 0, CT_, rt_cur, 3u * CI);
                            }
                        }
                    }

                    tile_regs_commit();

                    cb_reserve_back(cb_out, rt_cur * CT_);
                    tile_regs_wait();
                    if constexpr (RM != 0) {
                        pack_untilize_dest<CT_, CO>(cb_out, rt_cur);
                    } else {
                        for (uint32_t t = 0; t < rt_cur * CT_; ++t) {
                            pack_tile(t, cb_out);
                        }
                    }
                    tile_regs_release();
                    cb_push_back(cb_out, rt_cur * CT_);
                }
            }

            if constexpr (HAS_RES != 0) {
                cb_pop_front<true>(cb_res, RES_BLK);
            }
            if (y >= D && y - D >= ylo) {
                cb_pop_front<true>(slot(y - D), ROWT);
            }
        }

        // Segment cleanup: pop remaining input rows [max(yb - D, ylo) .. yhi]
        for (uint32_t yy = (yb >= ylo + D ? (yb - D) : ylo); yy <= yhi; ++yy) {
            const uint32_t cb = slot(yy);
            cb_wait_front(cb, ROWT);
            cb_pop_front<true>(cb, ROWT);
        }
        g0 += yhi - ylo + 1u;
    }

    // Mandatory Blackhole safety invariant: ALWAYS restore NO_RELU before kernel exit!
    set_pack_relu_hw(false);
}
