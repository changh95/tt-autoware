// SPDX-License-Identifier: Apache-2.0
// up2 v2 (tt/fused.py up2_tile), TRISC compute:
//   1. Supports arbitrary CT (tail group cur_rt <= RT with fixed-slot CB push/pop) and HO in {2*HI, 2*HI - 1}.
//   2. Compact D_o indexing (d >> D_SHIFT).
//   3. Batched rt = cur_rt matmul_block for MODE 1 (+ z) and MODE 2 (+ h W + b with ONE_BLK col-0 ones):
//      cuts matmul_block call count by RTx (2x on img.up2_lat1 & resize_lat2/3, 4x on BEV)!
//   4. Ping-pong D@X <-> Z/H execution order across dy = 0, 1: halves dynamic mm_block_init_short switches!
//   5. Strictly enforces cb_pop_front<true> ([BOS-ARCH-006]) and mop_sync before mm_block_init_short switches.
#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/cb_api.h"

constexpr uint32_t U       = get_compile_time_arg_val(0);
constexpr uint32_t NC      = get_compile_time_arg_val(1);
constexpr uint32_t GX      = get_compile_time_arg_val(2);
constexpr uint32_t HI      = get_compile_time_arg_val(3);
constexpr uint32_t WI      = get_compile_time_arg_val(4);
constexpr uint32_t HO      = get_compile_time_arg_val(5);
constexpr uint32_t CI      = get_compile_time_arg_val(6);
constexpr uint32_t CT      = get_compile_time_arg_val(7);
constexpr uint32_t RT      = get_compile_time_arg_val(8);
constexpr uint32_t MODE    = get_compile_time_arg_val(9);
constexpr uint32_t CZ      = get_compile_time_arg_val(10);
constexpr uint32_t cb_d    = get_compile_time_arg_val(11);
constexpr uint32_t cb_x    = get_compile_time_arg_val(12);
constexpr uint32_t cb_z    = get_compile_time_arg_val(13);
constexpr uint32_t cb_w    = get_compile_time_arg_val(14);
constexpr uint32_t WT      = get_compile_time_arg_val(15);
constexpr uint32_t cb_one  = get_compile_time_arg_val(16);
constexpr uint32_t ONE_BLK = get_compile_time_arg_val(17);
constexpr uint32_t cb_out  = get_compile_time_arg_val(18);
constexpr uint32_t D_SHIFT = get_compile_time_arg_val(19);

constexpr uint32_t G       = (CT + RT - 1u) / RT;
constexpr uint32_t NXS     = (16u * RT + 30u) / 32u + 1u;
constexpr uint32_t D_TILES = 2u * (32u >> D_SHIFT);

void kernel_main() {
    const uint32_t ci = get_absolute_logical_y() * GX + get_absolute_logical_x();
    if (ci >= NC) {
        return;
    }
    const uint32_t u0 = ci * U / NC;
    const uint32_t u1 = (ci + 1u) * U / NC;
    if (u0 >= u1) {
        return;
    }

    compute_kernel_hw_startup(cb_d, cb_x, cb_out);
    reconfig_data_format(cb_x, cb_d);  // matmul: in1 -> srcA, in0 -> srcB (all bf16)
    pack_reconfig_data_format(cb_out);
    mm_block_init_short(cb_d, cb_x, 0, CI, 1, 1);

    uint32_t cur_mm_rt = 1u;
    uint32_t cur_mm_kt = 1u;
    auto ensure_mm = [&](uint32_t rt_dim, uint32_t kt_dim) {
        if (cur_mm_rt != rt_dim || cur_mm_kt != kt_dim) {
            MATH((mop_sync()));
            UNPACK((mop_sync()));
            mm_block_init_short(cb_d, cb_x, 0, CI, rt_dim, kt_dim);
            cur_mm_rt = rt_dim;
            cur_mm_kt = kt_dim;
        }
    };

    cb_wait_front(cb_d, D_TILES);
    if constexpr (MODE != 0) {
        cb_wait_front(cb_w, WT);
    }
    if constexpr (MODE == 2) {
        cb_wait_front(cb_one, ONE_BLK);
    }

    uint32_t g  = u0 % G;
    uint32_t yi = (u0 / G) % HI;
    uint32_t n  = u0 / (G * HI);

    for (uint32_t u = u0; u < u1; ++u) {
        const uint32_t c0     = g * RT;
        const uint32_t cur_rt = (c0 + RT <= CT) ? RT : (CT - c0);
        const uint32_t ndy    = (MODE == 0u) ? 1u : ((HO < 2u * HI && yi == HI - 1u) ? 1u : 2u);
        const uint32_t s      = ((n * HI + yi) * WI + 16u * c0) & 31u;

        cb_wait_front(cb_x, NXS * CI);

        for (uint32_t dy = 0; dy < ndy; ++dy) {
            if constexpr (MODE != 0) {
                cb_wait_front(cb_z, RT * CZ);
            }

            tile_regs_acquire();

            if constexpr (MODE == 0) {
                // Only D @ X (always rt=1, kt=1 -> zero init switches!)
                for (uint32_t r = 0; r < cur_rt; ++r) {
                    const uint32_t o    = s + 16u * r;
                    const uint32_t d    = o & 31u;
                    const uint32_t didx = d >> D_SHIFT;
                    const uint32_t tb   = o >> 5;
                    matmul_block(cb_d, cb_x, 2u * didx, tb * CI, r * CI, 0, CI, 1, 1);
                    if (d > 16u) {
                        matmul_block(cb_d, cb_x, 2u * didx + 1u, (tb + 1u) * CI, r * CI, 0, CI, 1, 1);
                    }
                }
            } else {
                // Ping-pong: if already configured for (cur_rt, zh_kt), run Z/H first then D@X; else D@X first then Z/H.
                // When cur_rt == 1, zh_kt = 1 matches D@X (1, 1) -> ZERO init switches on tail groups!
                const uint32_t zh_kt = (cur_rt == 1u) ? 1u : CZ;
                const bool zh_first = (cur_mm_rt == cur_rt) && (cur_mm_kt == zh_kt) && (cur_rt > 1u);

                auto run_dx = [&]() {
                    ensure_mm(1u, 1u);
                    for (uint32_t r = 0; r < cur_rt; ++r) {
                        const uint32_t o    = s + 16u * r;
                        const uint32_t d    = o & 31u;
                        const uint32_t didx = d >> D_SHIFT;
                        const uint32_t tb   = o >> 5;
                        matmul_block(cb_d, cb_x, 2u * didx, tb * CI, r * CI, 0, CI, 1, 1);
                        if (d > 16u) {
                            matmul_block(cb_d, cb_x, 2u * didx + 1u, (tb + 1u) * CI, r * CI, 0, CI, 1, 1);
                        }
                    }
                };

                auto run_zh = [&]() {
                    ensure_mm(cur_rt, zh_kt);
                    for (uint32_t k = 0; k < CZ; ++k) {
                        matmul_block(cb_z, cb_w, k, k * CI, 0, 0, CI, cur_rt, zh_kt);
                    }
                    if constexpr (MODE == 2) {
                        matmul_block(cb_one, cb_w, 0, CZ * CI, 0, 0, CI, cur_rt, zh_kt);
                    }
                };

                if (zh_first) {
                    run_zh();
                    run_dx();
                } else {
                    run_dx();
                    run_zh();
                }
            }

            tile_regs_commit();
            if constexpr (MODE != 0) {
                cb_pop_front<true>(cb_z, RT * CZ);
            }
            cb_reserve_back(cb_out, RT * CI);
            tile_regs_wait();
            for (uint32_t t = 0; t < cur_rt * CI; ++t) {
                pack_tile(t, cb_out);
            }
            tile_regs_release();
            cb_push_back(cb_out, RT * CI);
        }

        cb_pop_front<true>(cb_x, NXS * CI);

        ++g;
        if (g == G) {
            g = 0u;
            ++yi;
            if (yi == HI) {
                yi = 0u;
                ++n;
            }
        }
    }
}
