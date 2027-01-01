// SPDX-License-Identifier: Apache-2.0
// Persistent multi-layer megakernel compute (TRISC) for BOS Eagle-N A0 (mega_conv v4).
// Strictly enforces [BOS-ARCH-006] cb_pop_front<true>(...), MOP sync before dynamic
// mm_block_init_short / data-format switches, and single-producer/single-consumer CB separation.
//
// v4 upgrades over v3:
//   - Zero-cycle hardware packer ReLU via pack_relu_config(ReluType::ZERO_RELU / NO_RELU)
//     (eliminates all SFPU relu_tile calls & relu_tile_init overhead).
//   - Zero-thrash ensure_mm: only reprograms matmul MOP when reuse_a=(ct>=rt) changes or
//     (!reuse_a && kt changes) -> eliminates all per-row MOP reinits inside FPU_S2!
//   - Full 8/8 DEST batched FPU_S2 decimation (E+O+R for CK<=2; E+O + paired R0+R1 for CK<=4;
//     batched r-groups for K=1 S=2), automatically bounded by FULL_SYNC (4 vs 8 DEST tiles).
//   - Packed MEGA_CB_RES + 1x1 identity residual (4x fewer residual MVMULs for CT_B=4,
//     1-tile or 3-tile MEGA_CB_EYE, and W_ALL support even with residuals!).
//   - Native bfloat8_b weight support (W_BFP8=1) with zero inner-loop reconfig on SHIFT_RING/GEN.
#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/cb_api.h"
#include "mega_common.h"

constexpr uint32_t NUM_LAYERS = get_compile_time_arg_val(0);
constexpr uint32_t NC         = get_compile_time_arg_val(1);
constexpr uint32_t GX         = get_compile_time_arg_val(2);
constexpr uint32_t DESC_TILES = get_compile_time_arg_val(3);
constexpr uint32_t ONE_TILES  = get_compile_time_arg_val(4);
constexpr uint32_t EYE_TILES  = get_compile_time_arg_val(5);
constexpr uint32_t HAS_SEL    = get_compile_time_arg_val(6);
constexpr uint32_t W_SLOT     = get_compile_time_arg_val(7);
constexpr uint32_t X_SLOT     = get_compile_time_arg_val(8);
constexpr uint32_t RES_SLOT   = get_compile_time_arg_val(9);
constexpr uint32_t R_SLOT     = get_compile_time_arg_val(10);
constexpr uint32_t S2_SLOT    = get_compile_time_arg_val(11);
constexpr uint32_t OUT_SLOT   = get_compile_time_arg_val(12);
constexpr uint32_t ACC_TILES  = get_compile_time_arg_val(13);
constexpr uint32_t MODE_MASK  = get_compile_time_arg_val(14);
constexpr uint32_t W_BFP8     = get_compile_time_arg_val(15);
constexpr uint32_t FULL_SYNC  = get_compile_time_arg_val(16);

constexpr bool HAS_SR     = (MODE_MASK & MEGA_MODE_SR) != 0;
constexpr bool HAS_S2_K3  = (MODE_MASK & MEGA_MODE_S2_K3) != 0;
constexpr bool HAS_S2_K1  = (MODE_MASK & MEGA_MODE_S2_K1) != 0;
constexpr bool HAS_S2     = HAS_S2_K3 || HAS_S2_K1;
constexpr bool HAS_GEN_K3 = (MODE_MASK & MEGA_MODE_GEN_K3) != 0;
constexpr bool HAS_GEN_K1 = (MODE_MASK & MEGA_MODE_GEN_K1) != 0;
constexpr bool HAS_GEN    = HAS_GEN_K3 || HAS_GEN_K1;
constexpr uint32_t MAX_DST = (FULL_SYNC != 0) ? 8u : 4u;
constexpr uint32_t EYE_ID  = (EYE_TILES == 3u) ? 1u : 0u;  // [I] -> 0, [0, I, 0] -> 1

static __attribute__((noinline)) void mm_blk(
    uint32_t in0, uint32_t in1, uint32_t i0, uint32_t i1, uint32_t dst, uint32_t ct, uint32_t rt, uint32_t kt) {
    matmul_block(in0, in1, i0, i1, dst, 0, ct, rt, kt);
}

static __attribute__((noinline)) void pack_at(uint32_t dst_idx, uint32_t cb_id, uint32_t out_idx) {
    pack_tile<true>(dst_idx, cb_id, out_idx);
}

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

static __attribute__((noinline)) void reconfig_srca_hw(uint32_t cb_id) {
    MATH((mop_sync()));
    UNPACK((mop_sync()));
    reconfig_data_format_srca(cb_id);
}

static __attribute__((noinline)) void emit_out(uint32_t nt) {
    tile_regs_commit();
    cb_reserve_back(MEGA_CB_OUT, OUT_SLOT);
    tile_regs_wait();
    for (uint32_t t = 0; t < nt; ++t) {
        pack_tile(t, MEGA_CB_OUT);
    }
    tile_regs_release();
    cb_push_back(MEGA_CB_OUT, OUT_SLOT);
}

static __attribute__((noinline)) void emit_acc_or_out(uint32_t nt, bool l1_acc, uint32_t acc_off) {
    if constexpr (ACC_TILES > 0) {
        if (l1_acc) {
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t t = 0; t < nt; ++t) {
                pack_at(t, MEGA_CB_ACC, acc_off + t);
            }
            tile_regs_release();
            return;
        }
    }
    emit_out(nt);
}

// Add residual slice nb_in into DEST [0 .. rt_cur*CT_B - 1] with ZERO matmul MOP reconfig.
static __attribute__((noinline)) void add_residual(
    uint32_t nb_in, uint32_t rt_cur, uint32_t RT, uint32_t CT_B, uint32_t kt) {
    if constexpr (EYE_TILES != 0 && RES_SLOT > 0) {
        if (CT_B >= RT) {
            // Packed layout: r_off + r * CT_B + c; reuse_a is true (1 >= 1) -> ZERO MOP reinit!
            const uint32_t r_off = nb_in * rt_cur * CT_B;
            const uint32_t nt    = rt_cur * CT_B;
            for (uint32_t t = 0; t < nt; ++t) {
                mm_blk(MEGA_CB_RES, MEGA_CB_EYE, r_off + t, EYE_ID, t, 1u, 1u, 1u);
            }
        } else {
            // Strided layout: r_off + r * kt + c
            const uint32_t r_off = nb_in * ((RT - 1u) * kt + CT_B);
            if (rt_cur <= CT_B) {
                // Tail group where reuse_a is true
                for (uint32_t r = 0; r < rt_cur; ++r) {
                    for (uint32_t c = 0; c < CT_B; ++c) {
                        mm_blk(MEGA_CB_RES, MEGA_CB_EYE, r_off + r * kt + c, EYE_ID,
                               r * CT_B + c, 1u, 1u, 1u);
                    }
                }
            } else if (CT_B == 1u) {
                // reuse_a is false (1 < rt_cur); single matmul_block writes DEST [0..rt_cur-1]
                mm_blk(MEGA_CB_RES, MEGA_CB_EYE, r_off, EYE_ID, 0, 1u, rt_cur, kt);
            } else {
                // CT_B == 2 && rt_cur in {3, 4}: EYE_TILES == 3 ([0, I, 0]), reuse_a is false
                for (uint32_t c = 0; c < 2u; ++c) {
                    mm_blk(MEGA_CB_RES, MEGA_CB_EYE, r_off + c, 1u - c, 0, 2u, rt_cur, kt);
                }
            }
        }
    }
}

void kernel_main() {
    const uint32_t ci = get_absolute_logical_y() * GX + get_absolute_logical_x();
    if (ci >= NC) {
        return;
    }

    // SrcA = MEGA_CB_W (bf16 or bfp8_b), SrcB = MEGA_CB_ONE (bf16), OUT = MEGA_CB_OUT (bf16)
    compute_kernel_hw_startup(MEGA_CB_W, MEGA_CB_ONE, MEGA_CB_OUT);
    reconfig_data_format(MEGA_CB_W, MEGA_CB_ONE);
    pack_reconfig_data_format(MEGA_CB_OUT);
    set_pack_relu_hw(false);
    mm_reinit_hw(MEGA_CB_ONE, MEGA_CB_W, 1u, 1u, 1u);

    cb_wait_front(MEGA_CB_ONE, ONE_TILES);
    if constexpr (EYE_TILES != 0) {
        cb_wait_front(MEGA_CB_EYE, EYE_TILES);
    }
    if constexpr (HAS_SEL != 0) {
        cb_wait_front(MEGA_CB_SEL, 7u);
    }

    bool mm_valid      = true;
    bool mm_reuse_a    = true;   // initial ct=1 >= rt=1
    uint32_t mm_kt     = 1u;
    bool srca_is_w     = true;
    bool pack_relu_on  = false;

    auto set_pack_relu = [&](bool on) {
        if (pack_relu_on != on) {
            set_pack_relu_hw(on);
            pack_relu_on = on;
        }
    };

    auto set_srca_w = [&]() {
        if constexpr (W_BFP8 != 0) {
            if (!srca_is_w) {
                reconfig_srca_hw(MEGA_CB_W);
                srca_is_w = true;
            }
        }
    };

    auto set_srca_x = [&]() {
        if constexpr (W_BFP8 != 0) {
            if (srca_is_w) {
                reconfig_srca_hw(MEGA_CB_X);
                srca_is_w = false;
            }
        }
    };

    // Only reprogram matmul MOP when reuse_a changes or (!reuse_a && kt changes).
    // Eliminates ALL per-row MOP reinits inside FPU_S2 and across compatible groups!
    auto ensure_mm = [&](uint32_t ct, uint32_t rt, uint32_t kt, uint32_t in0_cb, uint32_t in1_cb) {
        const bool want_reuse_a = (ct >= rt);
        if (!mm_valid || mm_reuse_a != want_reuse_a || (!want_reuse_a && mm_kt != kt)) {
            mm_reinit_hw(in0_cb, in1_cb, ct, rt, kt);
            mm_valid   = true;
            mm_reuse_a = want_reuse_a;
            mm_kt      = kt;
        }
    };

    for (uint32_t li = 0; li < NUM_LAYERS; ++li) {
        const uint32_t w0 = get_common_arg_val<uint32_t>(3u * li + 0u);
        const uint32_t w1 = get_common_arg_val<uint32_t>(3u * li + 1u);
        const uint32_t w2 = get_common_arg_val<uint32_t>(3u * li + 2u);

        const uint32_t N     = (w0 >> 24) & 0xFFu;
        const uint32_t H_in  = (w0 >> 12) & 0xFFFu;
        const uint32_t H_out = w0 & 0xFFFu;

        const uint32_t W_out = (w1 >> 16) & 0xFFFFu;
        const uint32_t CI    = (w1 >> 8) & 0xFFu;
        const uint32_t CO    = w1 & 0xFFu;

        const uint32_t K     = (w2 >> 28) & 0xFu;
        const uint32_t S     = (w2 >> 24) & 0xFu;
        const uint32_t D     = (w2 >> 20) & 0xFu;
        const uint32_t RT    = (w2 >> 16) & 0xFu;
        const uint32_t CT_B  = (w2 >> 12) & 0xFu;
        const uint32_t CK    = (w2 >> 8) & 0xFu;
        const uint32_t flags = w2 & 0xFFu;

        MegaWorkIter base_iter;
        base_iter.init(N, H_out, W_out, RT, ci, NC);
        if (!base_iter.has_work()) {
            continue;
        }

        const uint32_t NB           = CO / CT_B;
        const uint32_t K_CHUNKS     = CI / CK;
        const uint32_t WT_BLK       = (K * K * CI + 1u) * CT_B;
        const uint32_t W_BIAS       = K * K * CI * CT_B;
        const bool has_res          = (flags & MEGA_FLAG_HAS_RES) != 0u;
        const bool relu             = (flags & MEGA_FLAG_RELU) != 0u;
        const bool shift_ring       = (flags & MEGA_FLAG_SHIFT_RING) != 0u;
        const bool fpu_s2           = (flags & MEGA_FLAG_FPU_S2) != 0u;
        const bool w_all            = (flags & MEGA_FLAG_W_ALL) != 0u;
        const bool l1_acc           = (flags & MEGA_FLAG_L1_ACC) != 0u;
        const uint32_t nb_outer_cnt = w_all ? 1u : NB;
        const uint32_t nb_inner_cnt = w_all ? NB : 1u;
        const uint32_t kc_outer_cnt = l1_acc ? K_CHUNKS : 1u;
        const uint32_t acc_stride   = RT * CT_B;

        auto drain_acc = [&]() {
            if constexpr (ACC_TILES > 0) {
                cb_push_back(MEGA_CB_ACC, ACC_TILES);
                cb_wait_front(MEGA_CB_ACC, ACC_TILES);
                pack_reconfig_l1_acc(0);
                pack_reconfig_data_format(MEGA_CB_OUT);
                set_pack_relu(relu);
                MATH((mop_sync()));
                UNPACK((mop_sync()));
                reconfig_data_format_srca(MEGA_CB_ACC);
                copy_tile_to_dst_init_short(MEGA_CB_ACC);

                uint32_t row_idx   = 0;
                MegaWorkIter dr_it = base_iter;
                MegaSeg dr_seg;
                while (dr_it.next(dr_seg)) {
                    const uint32_t nt = dr_seg.rt_cur * CT_B;
                    for (uint32_t y = dr_seg.ya; y < dr_seg.yb; ++y) {
                        tile_regs_acquire();
                        for (uint32_t t = 0; t < nt; ++t) {
                            copy_tile(MEGA_CB_ACC, row_idx * acc_stride + t, t);
                        }
                        emit_out(nt);
                        ++row_idx;
                    }
                }

                cb_pop_front<true>(MEGA_CB_ACC, ACC_TILES);
                MATH((mop_sync()));
                UNPACK((mop_sync()));
                reconfig_data_format(MEGA_CB_W, MEGA_CB_ONE);
                srca_is_w = true;
                mm_valid  = false;
            }
        };

        for (uint32_t nb_out = 0; nb_out < nb_outer_cnt; ++nb_out) {
            if constexpr (ACC_TILES > 0) {
                if (l1_acc) {
                    cb_reserve_back(MEGA_CB_ACC, ACC_TILES);
                }
            }

            for (uint32_t kc_out = 0; kc_out < kc_outer_cnt; ++kc_out) {
                cb_wait_front(MEGA_CB_W, W_SLOT);

                // =========================================================================
                // PATH 1: SHIFT_RING (K=3, S=1, D in {1,2}; optional W_ALL + has_res / L1_ACC)
                // =========================================================================
                if (shift_ring) {
                    if constexpr (HAS_SR && R_SLOT > 0) {
                        const uint32_t NSL      = (D == 1u) ? 4u : 6u;
                        const uint32_t ch_cnt   = CK;  // equals CI when !l1_acc
                        const uint32_t kt_r     = 3u * ch_cnt;
                        const uint32_t w_bias_k = 9u * ch_cnt * CT_B;
                        const bool kc_first     = (kc_out == 0u);
                        const bool kc_res       = has_res && kc_first;
                        uint32_t g0             = 0;
                        uint32_t row_idx        = 0;

                        set_srca_w();
                        if constexpr (ACC_TILES > 0) {
                            if (l1_acc) {
                                set_pack_relu(false);
                                pack_reconfig_data_format(MEGA_CB_ACC);
                                pack_reconfig_l1_acc(kc_first ? 0u : 1u);
                            } else {
                                set_pack_relu(relu);
                            }
                        } else {
                            set_pack_relu(relu);
                        }

                        MegaWorkIter seg_it = base_iter;
                        MegaSeg seg;
                        while (seg_it.next(seg)) {
                            ensure_mm(CT_B, seg.rt_cur, kt_r, MEGA_CB_ONE, MEGA_CB_W);
                            const uint32_t kt_bias = (CT_B >= seg.rt_cur) ? 0u : kt_r;

                            const uint32_t ylo = (seg.ya >= D) ? (seg.ya - D) : 0u;
                            const uint32_t yhi = (seg.yb - 1u + D < H_in) ? (seg.yb - 1u + D) : (H_in - 1u);
                            auto r_cb = [&](uint32_t yy) -> uint32_t {
                                const uint32_t idx = g0 + (yy - ylo);
                                return MEGA_CB_R0 + ((D == 1u) ? (idx & 3u) : (idx % 6u));
                            };

                            for (uint32_t y = seg.ya; y < seg.yb; ++y) {
                                if constexpr (RES_SLOT > 0) {
                                    if (kc_res) {
                                        cb_wait_front(MEGA_CB_RES, RES_SLOT);
                                    }
                                }

                                for (uint32_t nb_in = 0; nb_in < nb_inner_cnt; ++nb_in) {
                                    const uint32_t w_nb = nb_in * WT_BLK;
                                    tile_regs_acquire();

                                    for (uint32_t dy = 0; dy < 3u; ++dy) {
                                        const int32_t yin = (int32_t)y + (int32_t)dy * (int32_t)D - (int32_t)D;
                                        if (yin < 0 || yin >= (int32_t)H_in) {
                                            continue;
                                        }
                                        const uint32_t cb = r_cb((uint32_t)yin);
                                        cb_wait_front(cb, R_SLOT);
                                        for (uint32_t dx = 0; dx < 3u; ++dx) {
                                            for (uint32_t k = 0; k < ch_cnt; ++k) {
                                                matmul_block(cb, MEGA_CB_W,
                                                             dx * ch_cnt + k,
                                                             w_nb + ((dy * 3u + dx) * ch_cnt + k) * CT_B,
                                                             0, 0, CT_B, seg.rt_cur, kt_r);
                                            }
                                        }
                                    }

                                    if (kc_first) {
                                        mm_blk(MEGA_CB_ONE, MEGA_CB_W, 0, w_nb + w_bias_k,
                                               0, CT_B, seg.rt_cur, kt_bias);

                                        if (has_res) {
                                            add_residual(nb_in, seg.rt_cur, RT, CT_B, kt_r);
                                        }
                                    }

                                    emit_acc_or_out(seg.rt_cur * CT_B, l1_acc, row_idx * acc_stride);
                                }

                                if constexpr (RES_SLOT > 0) {
                                    if (kc_res) {
                                        cb_pop_front<true>(MEGA_CB_RES, RES_SLOT);
                                    }
                                }
                                if (y >= D && y - D >= ylo) {
                                    cb_pop_front<true>(r_cb(y - D), R_SLOT);
                                }
                                ++row_idx;
                            }

                            const uint32_t yy_start = (seg.yb > ylo + D) ? (seg.yb - D) : ylo;
                            for (uint32_t yy = yy_start; yy <= yhi; ++yy) {
                                const uint32_t cb = r_cb(yy);
                                cb_wait_front(cb, R_SLOT);
                                cb_pop_front<true>(cb, R_SLOT);
                            }
                            g0 = (g0 + (yhi - ylo + 1u)) % NSL;
                        }
                    }

                // =========================================================================
                // PATH 2: FPU_S2 (S=2, D=1, K in {1,3}, !has_res; optional L1_ACC)
                // Full 8/8 DEST batched decimation + zero MOP thrash!
                // =========================================================================
                } else if (fpu_s2) {
                    if constexpr (HAS_S2 && HAS_SEL != 0 && X_SLOT > 0 && S2_SLOT > 0) {
                        const uint32_t ch_cnt   = l1_acc ? CK : CI;
                        const uint32_t inner_kc = l1_acc ? 1u : K_CHUNKS;
                        const bool kc_first     = (kc_out == 0u);
                        const uint32_t w_bias_k = K * K * ch_cnt * CT_B;
                        uint32_t row_idx        = 0;

                        MegaWorkIter seg_it = base_iter;
                        MegaSeg seg;

                        if (K == 3u) {
                            if constexpr (HAS_S2_K3) {
                                const uint32_t kt_s2 = 3u * ch_cnt;
                                while (seg_it.next(seg)) {
                                    const uint32_t kt_bias = (CT_B >= seg.rt_cur) ? 0u : kt_s2;
                                    const uint32_t ylo     = (2u * seg.ya >= 1u) ? (2u * seg.ya - 1u) : 0u;
                                    const uint32_t hi      = 2u * (seg.yb - 1u) + 1u;
                                    const uint32_t yhi     = (hi < H_in) ? hi : (H_in - 1u);
                                    auto s2_cb = [&](uint32_t yy) -> uint32_t {
                                        return MEGA_CB_S2_0 + ((yy - ylo) % 3u);
                                    };
                                    uint32_t dec_next = ylo;

                                    for (uint32_t y = seg.ya; y < seg.yb; ++y) {
                                        const uint32_t need_hi = (2u * y + 1u < H_in) ? (2u * y + 1u) : (H_in - 1u);

                                        if (dec_next <= need_hi) {
                                            set_pack_relu(false);
                                            if constexpr (ACC_TILES > 0) {
                                                if (l1_acc) {
                                                    pack_reconfig_l1_acc(0);
                                                    pack_reconfig_data_format(MEGA_CB_S2_0);
                                                }
                                            }
                                            set_srca_x();
                                            ensure_mm(CK, 1u, 1u, MEGA_CB_SEL, MEGA_CB_X);

                                            while (dec_next <= need_hi) {
                                                const uint32_t cb_dst = s2_cb(dec_next);
                                                cb_reserve_back(cb_dst, S2_SLOT);
                                                for (uint32_t kc = 0; kc < inner_kc; ++kc) {
                                                    const uint32_t k0 = kc * CK;
                                                    cb_wait_front(MEGA_CB_X, X_SLOT);

                                                    if (3u * CK <= MAX_DST) {
                                                        // Batch E + O + R together in ONE DEST cycle!
                                                        for (uint32_t r = 0; r < seg.rt_cur; ++r) {
                                                            const uint32_t t0 = (2u * r) * CK;
                                                            const uint32_t t1 = (2u * r + 1u) * CK;
                                                            const uint32_t t2 = (2u * r + 2u) * CK;
                                                            tile_regs_acquire();
                                                            mm_blk(MEGA_CB_SEL, MEGA_CB_X, MEGA_SEL_E0, t0, 0,        CK, 1, 1);
                                                            mm_blk(MEGA_CB_SEL, MEGA_CB_X, MEGA_SEL_E1, t1, 0,        CK, 1, 1);
                                                            mm_blk(MEGA_CB_SEL, MEGA_CB_X, MEGA_SEL_O0, t0, CK,       CK, 1, 1);
                                                            mm_blk(MEGA_CB_SEL, MEGA_CB_X, MEGA_SEL_O1, t1, CK,       CK, 1, 1);
                                                            mm_blk(MEGA_CB_SEL, MEGA_CB_X, MEGA_SEL_R0, t0, 2u * CK,  CK, 1, 1);
                                                            mm_blk(MEGA_CB_SEL, MEGA_CB_X, MEGA_SEL_R1, t1, 2u * CK,  CK, 1, 1);
                                                            mm_blk(MEGA_CB_SEL, MEGA_CB_X, MEGA_SEL_R2, t2, 2u * CK,  CK, 1, 1);
                                                            tile_regs_commit();
                                                            tile_regs_wait();
                                                            for (uint32_t k = 0; k < CK; ++k) {
                                                                pack_at(k,           cb_dst, (r * 3u + 0u) * ch_cnt + k0 + k);
                                                                pack_at(CK + k,      cb_dst, (r * 3u + 1u) * ch_cnt + k0 + k);
                                                                pack_at(2u * CK + k, cb_dst, (r * 3u + 2u) * ch_cnt + k0 + k);
                                                            }
                                                            tile_regs_release();
                                                        }
                                                    } else if (2u * CK <= MAX_DST) {
                                                        // Batch E + O per r (8/8 DEST for CK=4), then pair R(r) + R(r+1)!
                                                        for (uint32_t r = 0; r < seg.rt_cur; ++r) {
                                                            const uint32_t t0 = (2u * r) * CK;
                                                            const uint32_t t1 = (2u * r + 1u) * CK;
                                                            tile_regs_acquire();
                                                            mm_blk(MEGA_CB_SEL, MEGA_CB_X, MEGA_SEL_E0, t0, 0,  CK, 1, 1);
                                                            mm_blk(MEGA_CB_SEL, MEGA_CB_X, MEGA_SEL_E1, t1, 0,  CK, 1, 1);
                                                            mm_blk(MEGA_CB_SEL, MEGA_CB_X, MEGA_SEL_O0, t0, CK, CK, 1, 1);
                                                            mm_blk(MEGA_CB_SEL, MEGA_CB_X, MEGA_SEL_O1, t1, CK, CK, 1, 1);
                                                            tile_regs_commit();
                                                            tile_regs_wait();
                                                            for (uint32_t k = 0; k < CK; ++k) {
                                                                pack_at(k,      cb_dst, (r * 3u + 0u) * ch_cnt + k0 + k);
                                                                pack_at(CK + k, cb_dst, (r * 3u + 1u) * ch_cnt + k0 + k);
                                                            }
                                                            tile_regs_release();
                                                        }
                                                        for (uint32_t r = 0; r < seg.rt_cur; r += 2u) {
                                                            const uint32_t r_cnt = (r + 1u < seg.rt_cur) ? 2u : 1u;
                                                            tile_regs_acquire();
                                                            for (uint32_t j = 0; j < r_cnt; ++j) {
                                                                const uint32_t rr = r + j;
                                                                const uint32_t t0 = (2u * rr) * CK;
                                                                const uint32_t t1 = (2u * rr + 1u) * CK;
                                                                const uint32_t t2 = (2u * rr + 2u) * CK;
                                                                mm_blk(MEGA_CB_SEL, MEGA_CB_X, MEGA_SEL_R0, t0, j * CK, CK, 1, 1);
                                                                mm_blk(MEGA_CB_SEL, MEGA_CB_X, MEGA_SEL_R1, t1, j * CK, CK, 1, 1);
                                                                mm_blk(MEGA_CB_SEL, MEGA_CB_X, MEGA_SEL_R2, t2, j * CK, CK, 1, 1);
                                                            }
                                                            tile_regs_commit();
                                                            tile_regs_wait();
                                                            for (uint32_t j = 0; j < r_cnt; ++j) {
                                                                const uint32_t rr = r + j;
                                                                for (uint32_t k = 0; k < CK; ++k) {
                                                                    pack_at(j * CK + k, cb_dst, (rr * 3u + 2u) * ch_cnt + k0 + k);
                                                                }
                                                            }
                                                            tile_regs_release();
                                                        }
                                                    } else {
                                                        for (uint32_t r = 0; r < seg.rt_cur; ++r) {
                                                            const uint32_t t0 = (2u * r) * CK;
                                                            const uint32_t t1 = (2u * r + 1u) * CK;
                                                            const uint32_t t2 = (2u * r + 2u) * CK;
                                                            tile_regs_acquire();
                                                            mm_blk(MEGA_CB_SEL, MEGA_CB_X, MEGA_SEL_E0, t0, 0, CK, 1, 1);
                                                            mm_blk(MEGA_CB_SEL, MEGA_CB_X, MEGA_SEL_E1, t1, 0, CK, 1, 1);
                                                            tile_regs_commit();
                                                            tile_regs_wait();
                                                            for (uint32_t k = 0; k < CK; ++k) {
                                                                pack_at(k, cb_dst, (r * 3u + 0u) * ch_cnt + k0 + k);
                                                            }
                                                            tile_regs_release();

                                                            tile_regs_acquire();
                                                            mm_blk(MEGA_CB_SEL, MEGA_CB_X, MEGA_SEL_O0, t0, 0, CK, 1, 1);
                                                            mm_blk(MEGA_CB_SEL, MEGA_CB_X, MEGA_SEL_O1, t1, 0, CK, 1, 1);
                                                            tile_regs_commit();
                                                            tile_regs_wait();
                                                            for (uint32_t k = 0; k < CK; ++k) {
                                                                pack_at(k, cb_dst, (r * 3u + 1u) * ch_cnt + k0 + k);
                                                            }
                                                            tile_regs_release();

                                                            tile_regs_acquire();
                                                            mm_blk(MEGA_CB_SEL, MEGA_CB_X, MEGA_SEL_R0, t0, 0, CK, 1, 1);
                                                            mm_blk(MEGA_CB_SEL, MEGA_CB_X, MEGA_SEL_R1, t1, 0, CK, 1, 1);
                                                            mm_blk(MEGA_CB_SEL, MEGA_CB_X, MEGA_SEL_R2, t2, 0, CK, 1, 1);
                                                            tile_regs_commit();
                                                            tile_regs_wait();
                                                            for (uint32_t k = 0; k < CK; ++k) {
                                                                pack_at(k, cb_dst, (r * 3u + 2u) * ch_cnt + k0 + k);
                                                            }
                                                            tile_regs_release();
                                                        }
                                                    }

                                                    cb_pop_front<true>(MEGA_CB_X, X_SLOT);
                                                }
                                                cb_push_back(cb_dst, S2_SLOT);
                                                ++dec_next;
                                            }

                                            set_srca_w();
                                            if constexpr (ACC_TILES > 0) {
                                                if (l1_acc) {
                                                    pack_reconfig_data_format(MEGA_CB_ACC);
                                                    pack_reconfig_l1_acc(kc_first ? 0u : 1u);
                                                    set_pack_relu(false);
                                                } else {
                                                    set_pack_relu(relu);
                                                }
                                            } else {
                                                set_pack_relu(relu);
                                            }
                                            ensure_mm(CT_B, seg.rt_cur, kt_s2, MEGA_CB_ONE, MEGA_CB_W);
                                        }

                                        for (uint32_t nb_in = 0; nb_in < nb_inner_cnt; ++nb_in) {
                                            const uint32_t w_nb = nb_in * WT_BLK;
                                            tile_regs_acquire();

                                            for (uint32_t dy = 0; dy < 3u; ++dy) {
                                                const int32_t yin = (int32_t)(2u * y) + (int32_t)dy - 1;
                                                if (yin < 0 || yin >= (int32_t)H_in) {
                                                    continue;
                                                }
                                                const uint32_t cb = s2_cb((uint32_t)yin);
                                                cb_wait_front(cb, S2_SLOT);
                                                for (uint32_t dx = 0; dx < 3u; ++dx) {
                                                    for (uint32_t k = 0; k < ch_cnt; ++k) {
                                                        mm_blk(cb, MEGA_CB_W,
                                                               dx * ch_cnt + k,
                                                               w_nb + ((dy * 3u + dx) * ch_cnt + k) * CT_B,
                                                               0, CT_B, seg.rt_cur, kt_s2);
                                                    }
                                                }
                                            }

                                            if (kc_first) {
                                                mm_blk(MEGA_CB_ONE, MEGA_CB_W, 0, w_nb + w_bias_k,
                                                       0, CT_B, seg.rt_cur, kt_bias);
                                            }

                                            emit_acc_or_out(seg.rt_cur * CT_B, l1_acc, row_idx * acc_stride);
                                        }

                                        if (2u * y >= 1u && 2u * y - 1u >= ylo) {
                                            cb_pop_front<true>(s2_cb(2u * y - 1u), S2_SLOT);
                                        }
                                        cb_pop_front<true>(s2_cb(2u * y), S2_SLOT);
                                        ++row_idx;
                                    }

                                    if (2u * (seg.yb - 1u) + 1u < H_in) {
                                        cb_pop_front<true>(s2_cb(yhi), S2_SLOT);
                                    }
                                }
                            }
                        } else {
                            if constexpr (HAS_S2_K1) {
                                const uint32_t r_step = (MAX_DST >= CK) ? (MAX_DST / CK) : 1u;
                                while (seg_it.next(seg)) {
                                    const uint32_t kt_bias = (CT_B >= seg.rt_cur) ? 0u : ch_cnt;
                                    for (uint32_t y = seg.ya; y < seg.yb; ++y) {
                                        set_pack_relu(false);
                                        if constexpr (ACC_TILES > 0) {
                                            if (l1_acc) {
                                                pack_reconfig_l1_acc(0);
                                                pack_reconfig_data_format(MEGA_CB_S2_0);
                                            }
                                        }
                                        set_srca_x();
                                        ensure_mm(CK, 1u, 1u, MEGA_CB_SEL, MEGA_CB_X);

                                        cb_reserve_back(MEGA_CB_S2_0, S2_SLOT);
                                        for (uint32_t kc = 0; kc < inner_kc; ++kc) {
                                            const uint32_t k0 = kc * CK;
                                            cb_wait_front(MEGA_CB_X, X_SLOT);
                                            for (uint32_t r = 0; r < seg.rt_cur; r += r_step) {
                                                const uint32_t r_end = (r + r_step < seg.rt_cur) ? (r + r_step) : seg.rt_cur;
                                                tile_regs_acquire();
                                                for (uint32_t rr = r; rr < r_end; ++rr) {
                                                    const uint32_t d0 = (rr - r) * CK;
                                                    mm_blk(MEGA_CB_SEL, MEGA_CB_X, MEGA_SEL_E0, (2u * rr) * CK,      d0, CK, 1, 1);
                                                    mm_blk(MEGA_CB_SEL, MEGA_CB_X, MEGA_SEL_E1, (2u * rr + 1u) * CK, d0, CK, 1, 1);
                                                }
                                                tile_regs_commit();
                                                tile_regs_wait();
                                                for (uint32_t rr = r; rr < r_end; ++rr) {
                                                    const uint32_t d0 = (rr - r) * CK;
                                                    for (uint32_t k = 0; k < CK; ++k) {
                                                        pack_at(d0 + k, MEGA_CB_S2_0, rr * ch_cnt + k0 + k);
                                                    }
                                                }
                                                tile_regs_release();
                                            }
                                            cb_pop_front<true>(MEGA_CB_X, X_SLOT);
                                        }
                                        cb_push_back(MEGA_CB_S2_0, S2_SLOT);

                                        set_srca_w();
                                        if constexpr (ACC_TILES > 0) {
                                            if (l1_acc) {
                                                pack_reconfig_data_format(MEGA_CB_ACC);
                                                pack_reconfig_l1_acc(kc_first ? 0u : 1u);
                                                set_pack_relu(false);
                                            } else {
                                                set_pack_relu(relu);
                                            }
                                        } else {
                                            set_pack_relu(relu);
                                        }
                                        ensure_mm(CT_B, seg.rt_cur, ch_cnt, MEGA_CB_ONE, MEGA_CB_W);

                                        cb_wait_front(MEGA_CB_S2_0, S2_SLOT);
                                        for (uint32_t nb_in = 0; nb_in < nb_inner_cnt; ++nb_in) {
                                            const uint32_t w_nb = nb_in * WT_BLK;
                                            tile_regs_acquire();
                                            for (uint32_t k = 0; k < ch_cnt; ++k) {
                                                mm_blk(MEGA_CB_S2_0, MEGA_CB_W,
                                                       k, w_nb + k * CT_B,
                                                       0, CT_B, seg.rt_cur, ch_cnt);
                                            }
                                            if (kc_first) {
                                                mm_blk(MEGA_CB_ONE, MEGA_CB_W, 0, w_nb + w_bias_k,
                                                       0, CT_B, seg.rt_cur, kt_bias);
                                            }
                                            emit_acc_or_out(seg.rt_cur * CT_B, l1_acc, row_idx * acc_stride);
                                        }
                                        cb_pop_front<true>(MEGA_CB_S2_0, S2_SLOT);
                                        ++row_idx;
                                    }
                                }
                            }
                        }
                    }

                // =========================================================================
                // PATH 3: General K-chunked path (D=4, K=1 S=1, fallback)
                // =========================================================================
                } else {
                    if constexpr (HAS_GEN && X_SLOT > 0) {
                        const uint32_t pad_step = (S == 1u) ? D : 1u;
                        const uint32_t kt_x     = (K == 3u ? 3u : 1u) * CK;

                        set_srca_w();
                        set_pack_relu(relu);

                        MegaWorkIter seg_it = base_iter;
                        MegaSeg seg;
                        while (seg_it.next(seg)) {
                            ensure_mm(CT_B, seg.rt_cur, kt_x, MEGA_CB_ONE, MEGA_CB_W);
                            const uint32_t kt_bias = (CT_B >= seg.rt_cur) ? 0u : kt_x;

                            for (uint32_t y = seg.ya; y < seg.yb; ++y) {
                                tile_regs_acquire();

                                if (K == 3u) {
                                    if constexpr (HAS_GEN_K3) {
                                        for (uint32_t dy = 0; dy < 3u; ++dy) {
                                            const int32_t yin =
                                                (int32_t)(S * y) + (int32_t)dy * (int32_t)pad_step - (int32_t)pad_step;
                                            if (yin < 0 || yin >= (int32_t)H_in) {
                                                continue;
                                            }
                                            for (uint32_t kc = 0; kc < K_CHUNKS; ++kc) {
                                                const uint32_t k0 = kc * CK;
                                                cb_wait_front(MEGA_CB_X, X_SLOT);
                                                for (uint32_t dx = 0; dx < 3u; ++dx) {
                                                    for (uint32_t k = 0; k < CK; ++k) {
                                                        mm_blk(MEGA_CB_X, MEGA_CB_W,
                                                               dx * CK + k,
                                                               ((dy * 3u + dx) * CI + k0 + k) * CT_B,
                                                               0, CT_B, seg.rt_cur, kt_x);
                                                    }
                                                }
                                                cb_pop_front<true>(MEGA_CB_X, X_SLOT);
                                            }
                                        }
                                    }
                                } else {
                                    if constexpr (HAS_GEN_K1) {
                                        for (uint32_t kc = 0; kc < K_CHUNKS; ++kc) {
                                            const uint32_t k0 = kc * CK;
                                            cb_wait_front(MEGA_CB_X, X_SLOT);
                                            for (uint32_t k = 0; k < CK; ++k) {
                                                mm_blk(MEGA_CB_X, MEGA_CB_W,
                                                       k, (k0 + k) * CT_B,
                                                       0, CT_B, seg.rt_cur, kt_x);
                                            }
                                            cb_pop_front<true>(MEGA_CB_X, X_SLOT);
                                        }
                                    }
                                }

                                mm_blk(MEGA_CB_ONE, MEGA_CB_W, 0, W_BIAS, 0, CT_B, seg.rt_cur, kt_bias);

                                if constexpr (EYE_TILES != 0 && RES_SLOT > 0) {
                                    if (has_res) {
                                        cb_wait_front(MEGA_CB_RES, RES_SLOT);
                                        add_residual(0u, seg.rt_cur, RT, CT_B, kt_x);
                                        cb_pop_front<true>(MEGA_CB_RES, RES_SLOT);
                                    }
                                }

                                emit_out(seg.rt_cur * CT_B);
                            }
                        }
                    }
                }

                cb_pop_front<true>(MEGA_CB_W, W_SLOT);
            }

            if constexpr (ACC_TILES > 0) {
                if (l1_acc) {
                    drain_acc();
                }
            }
        }
    }

    // Always restore hardware packer ReLU state to NO_RELU before returning (Metal Trace / next-op safety)
    set_pack_relu(false);
}
