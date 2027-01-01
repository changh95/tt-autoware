// SPDX-License-Identifier: Apache-2.0
// resblock3x3 v4 (Wave 4I, BOS Eagle-N A0), compute (TRISC):
//   - Chunked Phase 1 (conv1 x HB -> cb_a_raw, pop cb_x immediately + do_conv1_halo -> cb_h_out)
//     + Phase 2 (conv2 + residual from cb_x_res -> cb_out) matching NCRISC's Zero-DRAM Streaming Halo!
//   - Frees cb_x immediately after do_conv1(y_a) so X_SLOTS = 4 works for BOTH RM=0 and RM=1,
//     while RM=1 batches up to HB=16 rows per pack_untilize_dest_reinit (2x fewer packer reconfigs vs v3!).
//   - Frees cb_x_res and cb_a[y-1] immediately after tile_regs_commit() (before waking BRISC via cb_out).
//   - Zero-cycle hardware packer ReLU, Split-Full+Split-Tail Rb3WorkIter, native bfloat8_b weight support,
//     MOP-synced dynamic mm_block_init_short, and cb_pop_front<true>(...) per [BOS-ARCH-006].
#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/pack_untilize.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/cb_api.h"
#include "rb3_c3_common.h"

constexpr uint32_t N        = get_compile_time_arg_val(0);
constexpr uint32_t NC       = get_compile_time_arg_val(1);
constexpr uint32_t GX       = get_compile_time_arg_val(2);
constexpr uint32_t H        = get_compile_time_arg_val(3);
constexpr uint32_t CT       = get_compile_time_arg_val(4);
constexpr uint32_t CI       = get_compile_time_arg_val(5);
constexpr uint32_t RT       = get_compile_time_arg_val(6);
constexpr uint32_t HB       = get_compile_time_arg_val(7);
constexpr uint32_t RBATCH   = get_compile_time_arg_val(8);
constexpr uint32_t X_SLOTS  = get_compile_time_arg_val(9);
constexpr uint32_t A_SLOTS  = get_compile_time_arg_val(10);
constexpr uint32_t WT1      = get_compile_time_arg_val(11);
constexpr uint32_t WT2      = get_compile_time_arg_val(12);
constexpr uint32_t RM       = get_compile_time_arg_val(13);
constexpr uint32_t RELU     = get_compile_time_arg_val(14);
constexpr uint32_t cb_w1    = get_compile_time_arg_val(15);
constexpr uint32_t cb_w2    = get_compile_time_arg_val(16);
constexpr uint32_t cb_one   = get_compile_time_arg_val(17);
constexpr uint32_t cb_eye   = get_compile_time_arg_val(18);
constexpr uint32_t cb_hx    = get_compile_time_arg_val(19);
constexpr uint32_t cb_h_out = get_compile_time_arg_val(20);
constexpr uint32_t cb_a_raw = get_compile_time_arg_val(21);
constexpr uint32_t cb_out   = get_compile_time_arg_val(22);
constexpr uint32_t cb_x_res = get_compile_time_arg_val(23);
constexpr uint32_t cb_x0    = get_compile_time_arg_val(24);
constexpr uint32_t cb_a0    = get_compile_time_arg_val(25);
constexpr uint32_t W_BFP8   = get_compile_time_arg_val(26);

constexpr uint32_t ROWT_X     = 3u * CI * RT;
constexpr uint32_t ROWT_A     = 3u * CI * RT;
constexpr uint32_t ARAW_SLOT  = RT * CI;
constexpr uint32_t OUT_SLOT   = RT * CI;
constexpr bool     SINGLE_RES = (CI >= RT);
constexpr uint32_t ONE_BLK    = SINGLE_RES ? 1u : ((RT - 1u) * 3u * CI + 1u);
constexpr uint32_t BIAS_KT    = SINGLE_RES ? 0u : (3u * CI);
constexpr uint32_t RES_STRIDE = SINGLE_RES ? CI : (3u * CI);
constexpr uint32_t RES_SLOT   = SINGLE_RES ? (RT * CI) : ((RT - 1u) * 3u * CI + CI);
constexpr uint32_t HX_TILES   = 9u * CI;
constexpr uint32_t W1_BIAS    = 9u * CI * CI;
constexpr uint32_t W2_BIAS    = 9u * CI * CI;
constexpr uint32_t EYE_T      = SINGLE_RES ? 1u : (2u * CI - 1u);
constexpr uint32_t EYE_MID    = SINGLE_RES ? 0u : (CI - 1u);

static_assert(RT * CI <= 8u, "RT * CI fits in 8 fp32 DEST tiles");
static_assert(X_SLOTS >= 4u && A_SLOTS >= 4u, "ring slots guarantee deadlock-free lookahead");

// Compile-time constant hardware packer ReLU toggle (mandatory Blackhole TTI_SETDMAREG safety!).
static __attribute__((noinline)) void set_pack_relu_hw(bool on) {
    if (on) {
        pack_relu_config(static_cast<uint32_t>(ReluType::ZERO_RELU));
    } else {
        pack_relu_config(static_cast<uint32_t>(ReluType::NO_RELU));
    }
}

static __attribute__((noinline)) void mm_reinit_hw(
    uint32_t in0_cb, uint32_t in1_cb, uint32_t ct, uint32_t rt, uint32_t kt) {
    MATH((mop_sync()));
    UNPACK((mop_sync()));
    mm_block_init_short(in0_cb, in1_cb, 0, ct, rt, kt);
}

template <uint32_t block_ct_dim, uint32_t full_ct_dim, ReluType relu_type>
static __attribute__((noinline)) void pack_untilize_dest_reinit_relu(uint32_t ocb) {
    PACK((mop_sync()));
    PACK((llk_pack_untilize_hw_configure_disaggregated<DST_ACCUM_MODE, false, relu_type>(ocb, 16, 4)));
    PACK((llk_pack_untilize_init<block_ct_dim, full_ct_dim, false, false, TILE_C_DIM, false>(ocb, 16, 4)));
    PACK((llk_init_packer_dest_offset_registers<true, false>()));
}

ALWI uint32_t inc_x(uint32_t s) { return (++s == X_SLOTS) ? 0u : s; }
ALWI uint32_t dec_x(uint32_t s) { return (s == 0u) ? (X_SLOTS - 1u) : (s - 1u); }
ALWI uint32_t inc_a(uint32_t s) { return (++s == A_SLOTS) ? 0u : s; }
ALWI uint32_t dec_a(uint32_t s) { return (s == 0u) ? (A_SLOTS - 1u) : (s - 1u); }

void kernel_main() {
    const uint32_t ci = get_absolute_logical_y() * GX + get_absolute_logical_x();
    if (ci >= NC) return;

    Rb3WorkIter<N, NC, H, CT, RT> iter;
    iter.init(ci);
    Rb3Seg seg;
    if (!iter.next(seg)) return;

    // 3-arg HW startup: SrcA = cb_w1 (bf16 or bfp8_b), SrcB = cb_x0 (bf16), OUT = cb_out (bf16)
    compute_kernel_hw_startup(cb_w1, cb_x0, cb_out);
    reconfig_data_format(cb_w1, cb_x0);
    pack_reconfig_data_format(cb_out);
    if constexpr (RM) {
        pack_untilize_dest_init<CI, CI>(cb_out);
        pack_untilize_uninit(cb_a_raw);
    }
    set_pack_relu_hw(false);
    bool pack_relu_on = false;

    auto ensure_pack_relu = [&](bool need_relu) {
        if (pack_relu_on != need_relu) {
            set_pack_relu_hw(need_relu);
            pack_relu_on = need_relu;
        }
    };

    mm_reinit_hw(cb_x0, cb_w1, CI, 1u, 3u * CI);
    bool mm_reuse_a = true;

    cb_wait_front(cb_w1, WT1);
    cb_wait_front(cb_w2, WT2);
    cb_wait_front(cb_one, ONE_BLK);
    cb_wait_front(cb_eye, EYE_T);

    auto ensure_mm_mode = [&](uint32_t rt_cur) {
        if constexpr (!SINGLE_RES) {
            const bool need_ra = (CI >= rt_cur);
            if (mm_reuse_a != need_ra) {
                mm_reinit_hw(cb_x0, cb_w1, CI, rt_cur, 3u * CI);
                mm_reuse_a = need_ra;
            }
        }
    };

    // ---- Packed halo conv1 (rt=1, ct=CI, NB=1; runs once per HB chunk after Phase 1 conv1 rows) ----
    auto do_conv1_halo = [&]() {
        ensure_mm_mode(1u);
        cb_wait_front(cb_hx, HX_TILES);
        tile_regs_acquire();
        for (uint32_t tap = 0; tap < 9u; ++tap) {
            for (uint32_t k = 0; k < CI; ++k) {
                matmul_block(cb_hx, cb_w1,
                             tap * CI + k,
                             (tap * CI + k) * CI,
                             0, 0, CI, 1u, 3u * CI);
            }
        }
        matmul_block(cb_one, cb_w1, 0, W1_BIAS, 0, 0, CI, 1u, BIAS_KT);
        tile_regs_commit();
        cb_pop_front<true>(cb_hx, HX_TILES);

        cb_reserve_back(cb_h_out, CI);
        ensure_pack_relu(true);
        tile_regs_wait();
        for (uint32_t t = 0; t < CI; ++t) pack_tile(t, cb_h_out);
        tile_regs_release();
        cb_push_back(cb_h_out, CI);
    };

    uint32_t gx = 0u;  // running x-row slot mod X_SLOTS
    uint32_t ga = 0u;  // running a-row slot mod A_SLOTS

    do {
        const uint32_t ya     = seg.ya;
        const uint32_t yb     = seg.yb;
        const uint32_t rt_cur = seg.rt_cur;

        const uint32_t ya_lo = ya ? (ya - 1u) : 0u;
        const uint32_t ya_hi = (yb < H) ? yb : (H - 1u);
        const uint32_t yx_lo = ya_lo ? (ya_lo - 1u) : 0u;
        const uint32_t yx_hi = (ya_hi + 1u < H) ? (ya_hi + 1u) : (H - 1u);

        uint32_t sx_a = (ya_lo > yx_lo) ? inc_x(gx) : gx;  // slot of x[y_a]
        uint32_t sa_y = (ya > ya_lo)    ? inc_a(ga) : ga;  // slot of a[y]

        // ---- Conv1 for row y_a -> cb_a_raw; immediately pops x[y_a - 1] ----
        auto do_conv1 = [&](uint32_t y_a) {
            ensure_mm_mode(rt_cur);
            tile_regs_acquire();
            for (uint32_t dy = 0; dy < 3u; ++dy) {
                if (y_a < 1u && dy == 0u) continue;
                if (y_a + 1u >= H && dy == 2u) continue;
                const uint32_t s       = (dy == 0u) ? dec_x(sx_a) : ((dy == 1u) ? sx_a : inc_x(sx_a));
                const uint32_t cb_x_dy = cb_x0 + s;
                cb_wait_front(cb_x_dy, ROWT_X);
                for (uint32_t dx = 0; dx < 3u; ++dx) {
                    for (uint32_t k = 0; k < CI; ++k) {
                        matmul_block(cb_x_dy, cb_w1,
                                     dx * CI + k,
                                     ((dy * 3u + dx) * CI + k) * CI,
                                     0, 0, CI, rt_cur, 3u * CI);
                    }
                }
            }
            matmul_block(cb_one, cb_w1, 0, W1_BIAS, 0, 0, CI, rt_cur, BIAS_KT);
            tile_regs_commit();

            // Immediately free x[y_a - 1] (residual centre tiles are preserved separately in cb_x_res!)
            if (y_a > yx_lo) {
                cb_pop_front<true>(cb_x0 + dec_x(sx_a), ROWT_X);
            }

            cb_reserve_back(cb_a_raw, ARAW_SLOT);
            ensure_pack_relu(true);
            tile_regs_wait();
            for (uint32_t t = 0; t < rt_cur * CI; ++t) pack_tile(t, cb_a_raw);
            tile_regs_release();
            cb_push_back(cb_a_raw, ARAW_SLOT);

            sx_a = inc_x(sx_a);
        };

        // ---- Conv2 + Residual (from cb_x_res) + optional hardware packer ReLU -> cb_out ----
        auto do_conv2 = [&](uint32_t y) {
            ensure_mm_mode(rt_cur);
            tile_regs_acquire();
            for (uint32_t dy = 0; dy < 3u; ++dy) {
                if (y < 1u && dy == 0u) continue;
                if (y + 1u >= H && dy == 2u) continue;
                const uint32_t s       = (dy == 0u) ? dec_a(sa_y) : ((dy == 1u) ? sa_y : inc_a(sa_y));
                const uint32_t cb_a_dy = cb_a0 + s;
                cb_wait_front(cb_a_dy, ROWT_A);
                for (uint32_t dx = 0; dx < 3u; ++dx) {
                    for (uint32_t k = 0; k < CI; ++k) {
                        matmul_block(cb_a_dy, cb_w2,
                                     dx * CI + k,
                                     ((dy * 3u + dx) * CI + k) * CI,
                                     0, 0, CI, rt_cur, 3u * CI);
                    }
                }
            }
            matmul_block(cb_one, cb_w2, 0, W2_BIAS, 0, 0, CI, rt_cur, BIAS_KT);

            // Residual add from cb_x_res (tile (r, c) sits at r * RES_STRIDE + c)
            cb_wait_front(cb_x_res, RES_SLOT);
            if (CI >= rt_cur) {
                for (uint32_t r = 0; r < rt_cur; ++r) {
                    for (uint32_t c = 0; c < CI; ++c) {
                        matmul_block(cb_x_res, cb_eye,
                                     r * RES_STRIDE + c, EYE_MID,
                                     r * CI + c, 0, 1u, 1u, 3u * CI);
                    }
                }
            } else {
                for (uint32_t c = 0; c < CI; ++c) {
                    matmul_block(cb_x_res, cb_eye,
                                 c, EYE_MID - c,
                                 0, 0, CI, rt_cur, 3u * CI);
                }
            }
            tile_regs_commit();

            // Pop cb_x_res and cb_a[y - 1] BEFORE waking BRISC via cb_out
            cb_pop_front<true>(cb_x_res, RES_SLOT);
            if (y > ya_lo) {
                cb_pop_front<true>(cb_a0 + dec_a(sa_y), ROWT_A);
            }

            cb_reserve_back(cb_out, OUT_SLOT);
            ensure_pack_relu(RELU != 0u);
            tile_regs_wait();
            if constexpr (RM) {
                pack_untilize_dest<CI, CI>(cb_out, rt_cur);
            } else {
                for (uint32_t t = 0; t < rt_cur * CI; ++t) pack_tile(t, cb_out);
            }
            tile_regs_release();
            cb_push_back(cb_out, OUT_SLOT);

            sa_y = inc_a(sa_y);
        };

        // ---- Pipelined 1-chunk-offset schedule: overlaps chunk (c-1) conv2 with chunk c conv1! ----
        // Eliminates ALL Phase 1 / Phase 2 serialization: NCRISC (DRAM reads), TRISC (conv2+conv1),
        // and BRISC (shift_a_row + 2-TRID DRAM writes) all run simultaneously in steady state!
        uint32_t ha0 = ya_lo;
        uint32_t ha1 = (ha0 + HB <= ya_hi + 1u) ? (ha0 + HB) : (ya_hi + 1u);

        // Prologue (Chunk 0): conv1 + halo -> fills cb_a_raw & cb_h_out for Chunk 0
        for (uint32_t y_a = ha0; y_a < ha1; ++y_a) {
            do_conv1(y_a);
        }
        do_conv1_halo();

        uint32_t prev_y0 = ya;
        uint32_t prev_y1 = (ha1 <= ya_hi) ? ((ha1 - 1u < yb) ? (ha1 - 1u) : yb) : yb;

        // Steady state (Chunks 1 .. M-1): interleave prev chunk conv2 with cur chunk conv1
        for (ha0 = ha1; ha0 <= ya_hi; ha0 = ha1) {
            ha1 = (ha0 + HB <= ya_hi + 1u) ? (ha0 + HB) : (ya_hi + 1u);
            const uint32_t n2 = prev_y1 - prev_y0;
            const uint32_t n1 = ha1 - ha0;

            if constexpr (!RM) {
                const uint32_t steps = (n2 > n1) ? n2 : n1;
                for (uint32_t i = 0; i < steps; ++i) {
                    if (i < n2) do_conv2(prev_y0 + i);
                    if (i < n1) do_conv1(ha0 + i);
                }
            } else {
                constexpr ReluType rm_relu = (RELU != 0u) ? ReluType::ZERO_RELU : ReluType::NO_RELU;
                uint32_t i2 = 0u, i1 = 0u;
                while (i2 < n2 || i1 < n1) {
                    if (i2 < n2) {
                        const uint32_t b2 = (n2 - i2 < RBATCH) ? (n2 - i2) : RBATCH;
                        pack_untilize_dest_reinit_relu<CI, CI, rm_relu>(cb_out);
                        pack_relu_on = (RELU != 0u);
                        for (uint32_t j = 0; j < b2; ++j) {
                            do_conv2(prev_y0 + i2 + j);
                        }
                        PACK((mop_sync()));
                        pack_untilize_uninit(cb_a_raw);
                        i2 += b2;
                    }
                    if (i1 < n1) {
                        const uint32_t b1 = (n1 - i1 < RBATCH) ? (n1 - i1) : RBATCH;
                        for (uint32_t j = 0; j < b1; ++j) {
                            do_conv1(ha0 + i1 + j);
                        }
                        i1 += b1;
                    }
                }
            }

            do_conv1_halo();
            prev_y0 = prev_y1;
            prev_y1 = (ha1 <= ya_hi) ? ((ha1 - 1u < yb) ? (ha1 - 1u) : yb) : yb;
        }

        // Epilogue (Last chunk): drain remaining conv2 rows
        if (prev_y0 < prev_y1) {
            if constexpr (RM) {
                constexpr ReluType rm_relu = (RELU != 0u) ? ReluType::ZERO_RELU : ReluType::NO_RELU;
                pack_untilize_dest_reinit_relu<CI, CI, rm_relu>(cb_out);
                pack_relu_on = (RELU != 0u);
            }
            for (uint32_t y = prev_y0; y < prev_y1; ++y) {
                do_conv2(y);
            }
            if constexpr (RM) {
                PACK((mop_sync()));
                pack_untilize_uninit(cb_a_raw);
            }
        }

        // ---- Segment cleanup: pop remaining post-segment x [ya_hi..yx_hi] and a [yb-1..ya_hi] ----
        uint32_t sx_cl = dec_x(sx_a);
        for (uint32_t yy = ya_hi; yy <= yx_hi; ++yy) {
            const uint32_t cb = cb_x0 + sx_cl;
            cb_wait_front(cb, ROWT_X);
            cb_pop_front<true>(cb, ROWT_X);
            sx_cl = inc_x(sx_cl);
        }
        gx = sx_cl;

        uint32_t sa_cl = dec_a(sa_y);
        for (uint32_t yy = yb - 1u; yy <= ya_hi; ++yy) {
            const uint32_t cb = cb_a0 + sa_cl;
            cb_wait_front(cb, ROWT_A);
            cb_pop_front<true>(cb, ROWT_A);
            sa_cl = inc_a(sa_cl);
        }
        ga = sa_cl;
    } while (iter.next(seg));

    // Mandatory Blackhole safety invariant: ALWAYS restore NO_RELU before kernel exit!
    set_pack_relu_hw(false);
}
