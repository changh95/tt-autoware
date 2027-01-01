// SPDX-License-Identifier: Apache-2.0
// Wave 4H-A fused `gipm_fuse` compute (TRISC) for BOS Eagle-N A0:
//   100% bit-exact BF16 fusion of:
//     1) pu  = up2_tile(pbev, 1, HI, WI)                          [1xHOxWOx32]  (L1 ring cb_pu0..2)
//     2) h   = relu(conv3x3(pu, w0, b0))                          [1xHOxWOx48]  (L1 row cb_h)
//     3) a13 = up2_tile(l0, 1, HI, WI) + conv1x1(h, w1, b1)       [1xHOxWOx48]  (streamed to cb_out)
//
// Blackhole A0 invariants strictly enforced:
//   - cb_pop_front<true>(...) everywhere ([BOS-ARCH-006]).
//   - MATH((mop_sync())); UNPACK((mop_sync())); before EVERY dynamic mm_block_init_short.
//   - Compile-time constant pack_relu_config(ReluType::ZERO_RELU / NO_RELU) + unconditional restore
//     to NO_RELU before kernel_main() returns.
//   - Full 8/8 FP32 DEST utilization (dst_full_sync_en=True, LoFi, fp32_dest_acc_en=True).
//   - Matches exact FP32 DEST accumulation order of _mega_gipm (Pass A) and up2_tile mode=2 (Pass B:
//     u2l first on dy_sub=0, h@w1+b1 first on dy_sub=1) for 0 bit diffs vs the 3-op reference!
#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/cb_api.h"

constexpr uint32_t HI     = get_compile_time_arg_val(0);
constexpr uint32_t WI     = get_compile_time_arg_val(1);
constexpr uint32_t NC     = get_compile_time_arg_val(2);
constexpr uint32_t GX     = get_compile_time_arg_val(3);
constexpr uint32_t RT     = get_compile_time_arg_val(4);
constexpr uint32_t cb_w0  = get_compile_time_arg_val(5);
constexpr uint32_t cb_w1  = get_compile_time_arg_val(6);
constexpr uint32_t cb_d   = get_compile_time_arg_val(7);
constexpr uint32_t cb_one = get_compile_time_arg_val(8);
constexpr uint32_t cb_eye = get_compile_time_arg_val(9);
constexpr uint32_t cb_p   = get_compile_time_arg_val(10);
constexpr uint32_t cb_l0  = get_compile_time_arg_val(11);
constexpr uint32_t cb_pu0 = get_compile_time_arg_val(12);  // cb_pu0, cb_pu0+1, cb_pu0+2
constexpr uint32_t cb_u2l = get_compile_time_arg_val(13);
constexpr uint32_t cb_h   = get_compile_time_arg_val(14);
constexpr uint32_t cb_out = get_compile_time_arg_val(15);

constexpr uint32_t WO        = 2u * WI;
constexpr uint32_t CT_I      = (WI + 31u) >> 5;
constexpr uint32_t CT_O      = (WO + 31u) >> 5;
constexpr uint32_t LAST_ODD  = (CT_O - 1u) & 1u;
constexpr uint32_t G         = (CT_O + RT - 1u) / RT;

constexpr uint32_t W0_TILES  = 20u;
constexpr uint32_t W1_TILES  = 6u;
constexpr uint32_t D_TILES   = 11u;
constexpr uint32_t EYE_TILES = 3u;
constexpr uint32_t ONE_TILES = (RT - 1u) * 3u + 1u;

constexpr uint32_t PU_TILES  = 3u * CT_O;
constexpr uint32_t U2L_TILES = 2u * CT_O;
constexpr uint32_t H_TILES   = 2u * CT_O;
constexpr uint32_t OUT_SLOT  = 2u * RT;

// Selection matrix indices inside cb_d (must match gf_reader.cpp)
constexpr uint32_t D_C_EVEN = 0u;
constexpr uint32_t D_C_ODD  = 1u;
constexpr uint32_t D_C_LAST = 2u;
constexpr uint32_t D_L0     = 3u;
constexpr uint32_t D_L_PREV = 4u;
constexpr uint32_t D_L_ODD  = 5u;
constexpr uint32_t D_L_LAST = 6u;
constexpr uint32_t D_R_EVEN = 7u;
constexpr uint32_t D_R_ODD  = 8u;
constexpr uint32_t D_R_NEXT = 9u;
constexpr uint32_t D_R_LAST = 10u;

static __attribute__((noinline)) void mm_blk(
    uint32_t in0, uint32_t in1, uint32_t i0, uint32_t i1, uint32_t dst, uint32_t ct, uint32_t rt, uint32_t kt) {
    matmul_block(in0, in1, i0, i1, dst, 0, ct, rt, kt);
}

// Compile-time constant hardware packer ReLU toggle (mandatory Blackhole TTI_SETDMAREG safety)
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

ALWI uint32_t pu_slot_cb(uint32_t yi_row) {
    return cb_pu0 + (yi_row % 3u);
}

void kernel_main() {
    const uint32_t ci = get_absolute_logical_y() * GX + get_absolute_logical_x();
    if (ci >= NC) {
        return;
    }
    const uint32_t y0 = ci * HI / NC;
    const uint32_t y1 = (ci + 1u) * HI / NC;
    if (y0 >= y1) {
        return;
    }

    // All CBs are BF16: configure data formats once at startup
    compute_kernel_hw_startup(cb_d, cb_p, cb_out);
    reconfig_data_format(cb_p, cb_d);  // matmul: in1 -> srcA, in0 -> srcB
    pack_reconfig_data_format(cb_out);
    set_pack_relu_hw(false);
    mm_reinit_hw(cb_d, cb_p, 1u, 1u, 1u);

    bool     mm_valid     = true;
    uint32_t mm_ct        = 1u;
    uint32_t mm_rt        = 1u;
    uint32_t mm_kt        = 1u;
    bool     pack_relu_on = false;

    auto set_pack_relu = [&](bool on) {
        if (pack_relu_on != on) {
            set_pack_relu_hw(on);
            pack_relu_on = on;
        }
    };

    auto ensure_mm = [&](uint32_t ct, uint32_t rt, uint32_t kt, uint32_t in0_cb, uint32_t in1_cb) {
        if (!mm_valid || mm_ct != ct || mm_rt != rt || mm_kt != kt) {
            mm_reinit_hw(in0_cb, in1_cb, ct, rt, kt);
            mm_valid = true;
            mm_ct    = ct;
            mm_rt    = rt;
            mm_kt    = kt;
        }
    };

    // Wait on persistent constant CBs once at startup
    cb_wait_front(cb_d,   D_TILES);
    cb_wait_front(cb_one, ONE_TILES);
    cb_wait_front(cb_eye, EYE_TILES);
    cb_wait_front(cb_w0,  W0_TILES);
    cb_wait_front(cb_w1,  W1_TILES);

    // Build all PU_TILES = 3 * CT_O shifted upsampled pbev tiles [j*3 + dx] into dst_cb (6 x 8-tile DEST batches)
    auto build_pu_row = [&](uint32_t dst_cb) {
        cb_wait_front(cb_p, CT_I);
        set_pack_relu(false);
        ensure_mm(1u, 1u, 1u, cb_d, cb_p);
        cb_reserve_back(dst_cb, PU_TILES);

        uint32_t j  = 0u;
        uint32_t dx = 0u;
        for (uint32_t p0 = 0; p0 < PU_TILES; p0 += 8u) {
            const uint32_t cnt = (p0 + 8u <= PU_TILES) ? 8u : (PU_TILES - p0);
            tile_regs_acquire();
            for (uint32_t d = 0; d < cnt; ++d) {
                const uint32_t t       = j >> 1;
                const bool     is_last = (j == CT_O - 1u);
                const bool     is_odd  = (j & 1u) != 0u;
                if (dx == 0u) {
                    if (is_last) {
                        if constexpr (LAST_ODD != 0u) {
                            mm_blk(cb_d, cb_p, D_L_LAST, t, d, 1u, 1u, 1u);
                        } else {
                            if (j > 0u) {
                                mm_blk(cb_d, cb_p, D_L_PREV, t - 1u, d, 1u, 1u, 1u);
                            }
                            mm_blk(cb_d, cb_p, D_L_LAST, t, d, 1u, 1u, 1u);
                        }
                    } else if (is_odd) {
                        mm_blk(cb_d, cb_p, D_L_ODD, t, d, 1u, 1u, 1u);
                    } else {
                        if (j > 0u) {
                            mm_blk(cb_d, cb_p, D_L_PREV, t - 1u, d, 1u, 1u, 1u);
                        }
                        mm_blk(cb_d, cb_p, D_L0, t, d, 1u, 1u, 1u);
                    }
                } else if (dx == 1u) {
                    const uint32_t d_idx = is_last ? D_C_LAST : (is_odd ? D_C_ODD : D_C_EVEN);
                    mm_blk(cb_d, cb_p, d_idx, t, d, 1u, 1u, 1u);
                } else {
                    if (is_last) {
                        mm_blk(cb_d, cb_p, D_R_LAST, t, d, 1u, 1u, 1u);
                    } else if (is_odd) {
                        mm_blk(cb_d, cb_p, D_R_ODD,  t,      d, 1u, 1u, 1u);
                        mm_blk(cb_d, cb_p, D_R_NEXT, t + 1u, d, 1u, 1u, 1u);
                    } else {
                        mm_blk(cb_d, cb_p, D_R_EVEN, t, d, 1u, 1u, 1u);
                    }
                }
                if (++dx == 3u) {
                    dx = 0u;
                    ++j;
                }
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t d = 0; d < cnt; ++d) {
                pack_tile(d, dst_cb);
            }
            tile_regs_release();
        }

        cb_push_back(dst_cb, PU_TILES);
        cb_pop_front<true>(cb_p, CT_I);
        cb_wait_front(dst_cb, PU_TILES);
    };

    // Build all U2L_TILES = 2 * CT_O upsampled l0 tiles [j*2 + c] into cb_u2l (4 x 8-tile DEST batches)
    auto build_u2l_row = [&]() {
        cb_wait_front(cb_l0, CT_I * 2u);
        set_pack_relu(false);
        ensure_mm(2u, 1u, 1u, cb_d, cb_l0);
        cb_reserve_back(cb_u2l, U2L_TILES);

        for (uint32_t j0 = 0; j0 < CT_O; j0 += 4u) {
            const uint32_t cnt = (j0 + 4u <= CT_O) ? 4u : (CT_O - j0);
            tile_regs_acquire();
            for (uint32_t k = 0; k < cnt; ++k) {
                const uint32_t j     = j0 + k;
                const uint32_t t     = j >> 1;
                const uint32_t d_idx = (j == CT_O - 1u) ? D_C_LAST : ((j & 1u) ? D_C_ODD : D_C_EVEN);
                mm_blk(cb_d, cb_l0, d_idx, t * 2u, k * 2u, 2u, 1u, 1u);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t d = 0; d < cnt * 2u; ++d) {
                pack_tile(d, cb_u2l);
            }
            tile_regs_release();
        }

        cb_push_back(cb_u2l, U2L_TILES);
        cb_pop_front<true>(cb_l0, CT_I * 2u);
        cb_wait_front(cb_u2l, U2L_TILES);
    };

    // Startup: prime ring with pbev[y0 - 1] (if y0 > 0) and pbev[y0]
    if (y0 > 0u) {
        build_pu_row(pu_slot_cb(y0 - 1u));
    }
    build_pu_row(pu_slot_cb(y0));

    for (uint32_t yi = y0; yi < y1; ++yi) {
        build_u2l_row();
        if (yi + 1u < HI) {
            build_pu_row(pu_slot_cb(yi + 1u));
        }

        const uint32_t cb_cur = pu_slot_cb(yi);
        const uint32_t cb_prv = (yi > 0u)      ? pu_slot_cb(yi - 1u) : cb_cur;
        const uint32_t cb_nxt = (yi + 1u < HI) ? pu_slot_cb(yi + 1u) : cb_cur;

        for (uint32_t dy_sub = 0; dy_sub < 2u; ++dy_sub) {
            const bool     has_top = (dy_sub != 0u) || (yi > 0u);
            const bool     has_bot = (dy_sub == 0u) || (yi + 1u < HI);
            const uint32_t r_top   = (dy_sub == 0u) ? cb_prv : cb_cur;
            const uint32_t r_mid   = cb_cur;
            const uint32_t r_bot   = (dy_sub == 0u) ? cb_cur : cb_nxt;

            // ---- Pass A: gipm_proj.0 (3x3 conv + bias + hardware packer ReLU -> cb_h [2*CT_O tiles])
            set_pack_relu(true);
            cb_reserve_back(cb_h, H_TILES);
            for (uint32_t g = 0; g < G; ++g) {
                const uint32_t j0     = g * RT;
                const uint32_t cur_rt = (j0 + RT <= CT_O) ? RT : (CT_O - j0);
                const uint32_t pu_off = j0 * 3u;
                ensure_mm(2u, cur_rt, 3u, cb_pu0, cb_w0);

                tile_regs_acquire();
                if (has_top) {
                    for (uint32_t dx = 0; dx < 3u; ++dx) {
                        mm_blk(r_top, cb_w0, pu_off + dx, dx * 2u, 0u, 2u, cur_rt, 3u);
                    }
                }
                for (uint32_t dx = 0; dx < 3u; ++dx) {
                    mm_blk(r_mid, cb_w0, pu_off + dx, (3u + dx) * 2u, 0u, 2u, cur_rt, 3u);
                }
                if (has_bot) {
                    for (uint32_t dx = 0; dx < 3u; ++dx) {
                        mm_blk(r_bot, cb_w0, pu_off + dx, (6u + dx) * 2u, 0u, 2u, cur_rt, 3u);
                    }
                }
                mm_blk(cb_one, cb_w0, 0u, 18u, 0u, 2u, cur_rt, 3u);

                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t t = 0; t < cur_rt * 2u; ++t) {
                    pack_tile(t, cb_h);
                }
                tile_regs_release();
            }
            cb_push_back(cb_h, H_TILES);

            // ---- Pass B: gipm_proj.1 (1x1 conv + bias) + up2(l0) -> cb_out (OUT_SLOT tiles/group)
            // Exact FP32 DEST accumulation order matches up2_tile mode=2:
            //   dy_sub == 0 (or cur_rt == 1): u2l first, then h @ w1 + b1
            //   dy_sub == 1 (and cur_rt > 1): h @ w1 + b1 first, then u2l
            cb_wait_front(cb_h, H_TILES);
            set_pack_relu(false);
            for (uint32_t g = 0; g < G; ++g) {
                const uint32_t j0     = g * RT;
                const uint32_t cur_rt = (j0 + RT <= CT_O) ? RT : (CT_O - j0);
                const uint32_t h_off  = j0 * 2u;
                ensure_mm(2u, cur_rt, 2u, cb_h, cb_w1);

                tile_regs_acquire();
                if (dy_sub == 0u || cur_rt == 1u) {
                    mm_blk(cb_u2l, cb_eye, h_off + 0u, 1u, 0u, 2u, cur_rt, 2u);
                    mm_blk(cb_u2l, cb_eye, h_off + 1u, 0u, 0u, 2u, cur_rt, 2u);
                    mm_blk(cb_h,   cb_w1,  h_off + 0u, 0u, 0u, 2u, cur_rt, 2u);
                    mm_blk(cb_h,   cb_w1,  h_off + 1u, 2u, 0u, 2u, cur_rt, 2u);
                    mm_blk(cb_one, cb_w1,  0u,         4u, 0u, 2u, cur_rt, 2u);
                } else {
                    mm_blk(cb_h,   cb_w1,  h_off + 0u, 0u, 0u, 2u, cur_rt, 2u);
                    mm_blk(cb_h,   cb_w1,  h_off + 1u, 2u, 0u, 2u, cur_rt, 2u);
                    mm_blk(cb_one, cb_w1,  0u,         4u, 0u, 2u, cur_rt, 2u);
                    mm_blk(cb_u2l, cb_eye, h_off + 0u, 1u, 0u, 2u, cur_rt, 2u);
                    mm_blk(cb_u2l, cb_eye, h_off + 1u, 0u, 0u, 2u, cur_rt, 2u);
                }

                tile_regs_commit();
                cb_reserve_back(cb_out, OUT_SLOT);
                tile_regs_wait();
                for (uint32_t t = 0; t < cur_rt * 2u; ++t) {
                    pack_tile(t, cb_out);
                }
                tile_regs_release();
                cb_push_back(cb_out, OUT_SLOT);
            }
            cb_pop_front<true>(cb_h, H_TILES);
        }

        cb_pop_front<true>(cb_u2l, U2L_TILES);
        if (yi > 0u) {
            cb_pop_front<true>(cb_prv, PU_TILES);
        }
    }

    // Drain remaining live PU ring slots
    cb_pop_front<true>(pu_slot_cb(y1 - 1u), PU_TILES);
    if (y1 < HI) {
        cb_pop_front<true>(pu_slot_cb(y1), PU_TILES);
    }

    // Unconditionally restore hardware packer ReLU state to NO_RELU before returning
    set_pack_relu(false);
}
