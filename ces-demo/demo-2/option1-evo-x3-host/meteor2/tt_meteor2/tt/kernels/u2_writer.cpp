// SPDX-License-Identifier: Apache-2.0
// up2 v2 (tt/fused.py up2_tile), NCRISC writer:
//   1. Supports arbitrary CT (tail group cur_rt <= RT with fixed-slot CB wait/pop) and HO in {2*HI, 2*HI - 1}.
//   2. Aligned 2 KB single-packet fast path when s == 0 && nv == 32 (4x fewer DRAM writes on img.up2_lat1,
//      40% of resize_lat2!).
//   3. Incremental (n, yi, g) loop (zero per-unit integer divisions) + noc_async_write_one_packet everywhere.
#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

constexpr uint32_t U      = get_compile_time_arg_val(0);
constexpr uint32_t NC     = get_compile_time_arg_val(1);
constexpr uint32_t GX     = get_compile_time_arg_val(2);
constexpr uint32_t HI     = get_compile_time_arg_val(3);
constexpr uint32_t WI     = get_compile_time_arg_val(4);
constexpr uint32_t HO     = get_compile_time_arg_val(5);
constexpr uint32_t CI     = get_compile_time_arg_val(6);
constexpr uint32_t CT     = get_compile_time_arg_val(7);
constexpr uint32_t RT     = get_compile_time_arg_val(8);
constexpr uint32_t MODE   = get_compile_time_arg_val(9);
constexpr uint32_t cb_out = get_compile_time_arg_val(10);
constexpr auto o_args = TensorAccessorArgs<11>();

constexpr uint32_t TB = 2048u;
constexpr uint32_t WO = 2u * WI;
constexpr uint32_t G  = (CT + RT - 1u) / RT;

FORCE_INLINE uint32_t row_off(uint32_t a) { return ((a >> 4) << 10) + ((a & 15u) << 5); }

template <typename Acc>
FORCE_INLINE void rows_wr(const Acc& acc, uint32_t src, uint32_t a, uint32_t page, uint32_t d, uint32_t n) {
    while (n) {
        uint32_t run = n;
        const uint32_t ra = 16u - (a & 15u);
        const uint32_t rd = 16u - (d & 15u);
        if (run > ra) {
            run = ra;
        }
        if (run > rd) {
            run = rd;
        }
        const uint32_t so  = row_off(a);
        const uint32_t dof = row_off(d);
        noc_async_write_one_packet(src + so,        acc.get_noc_addr(page, dof),        run * 32u);
        noc_async_write_one_packet(src + so + 512u, acc.get_noc_addr(page, dof + 512u), run * 32u);
        a += run;
        d += run;
        n -= run;
    }
}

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

    const auto o_acc = TensorAccessor(o_args, get_common_arg_val<uint32_t>(0), TB);

    uint32_t g  = u0 % G;
    uint32_t yi = (u0 / G) % HI;
    uint32_t n  = u0 / (G * HI);

    for (uint32_t u = u0; u < u1; ++u) {
        const uint32_t c0     = g * RT;
        const uint32_t cur_rt = (c0 + RT <= CT) ? RT : (CT - c0);
        const uint32_t ndy    = (HO < 2u * HI && yi == HI - 1u) ? 1u : 2u;

        for (uint32_t dy = 0; dy < ndy; ++dy) {
            if (MODE != 0u || dy == 0u) {
                cb_wait_front(cb_out, RT * CI);
            }
            const uint32_t rb = get_read_ptr(cb_out);
            const uint32_t yo = 2u * yi + dy;
            const uint32_t row_base = (n * HO + yo) * WO;

            for (uint32_t r = 0; r < cur_rt; ++r) {
                const uint32_t j  = c0 + r;
                const uint32_t nv = (WO - 32u * j < 32u) ? (WO - 32u * j) : 32u;
                const uint32_t q  = row_base + 32u * j;
                const uint32_t t0 = q >> 5;
                const uint32_t s  = q & 31u;

                if (s == 0u && nv == 32u) {
                    // Full aligned 2 KB tile write fast path (4x fewer DRAM transactions)
                    for (uint32_t c = 0; c < CI; ++c) {
                        noc_async_write_one_packet(rb + (r * CI + c) * TB, o_acc.get_noc_addr(t0 * CI + c), TB);
                    }
                } else {
                    const uint32_t n0 = (nv < 32u - s) ? nv : (32u - s);
                    for (uint32_t c = 0; c < CI; ++c) {
                        const uint32_t src = rb + (r * CI + c) * TB;
                        rows_wr(o_acc, src, 0u, t0 * CI + c, s, n0);
                        if (nv > n0) {
                            rows_wr(o_acc, src, n0, (t0 + 1u) * CI + c, 0u, nv - n0);
                        }
                    }
                }
            }

            if (MODE != 0u || dy == ndy - 1u) {
                noc_async_writes_flushed();
                cb_pop_front(cb_out, RT * CI);
            }
        }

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

    noc_async_write_barrier();
}
