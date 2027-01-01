// SPDX-License-Identifier: Apache-2.0
// Wave 4H-A fused `gipm_fuse` writer (BRISC) for BOS Eagle-N A0:
//   - Fast 100%-2KB-aligned carry-over ring stitched writer when this core owns exact 32-row aligned
//     DRAM tile ranges ((2 * y0 * WO) % 32 == 0 && (2 * y1 * WO) % 32 == 0 — true for ALL 20 cores
//     on METEOR-2 400x250 -> 800x500, 625 exact full tile rows / 1,250 tiles per core!):
//       * L1-to-L1 stitch uses noc_async_read_one_packet + noc_async_read_barrier() (read channel),
//         releasing cb_out IMMEDIATELY while DRAM writes fly asynchronously on the write channel!
//       * Emits ONLY 2048 B aligned single-packet noc_async_write_one_packet calls to DRAM
//         (theoretical minimum 25,000 packets total across the entire 800x500x48 output!).
//       * Circular ring of RING_R = 2 * RT + 2 tile rows pipelines 2 full groups between flushes.
//   - Clean fallback to 64B-aligned rows_wr_aligned (exact mod-64 matching since WO = 2*WI is even)
//     for arbitrary non-32-aligned core partitions.
#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

constexpr uint32_t HI       = get_compile_time_arg_val(0);
constexpr uint32_t WI       = get_compile_time_arg_val(1);
constexpr uint32_t NC       = get_compile_time_arg_val(2);
constexpr uint32_t GX       = get_compile_time_arg_val(3);
constexpr uint32_t RT       = get_compile_time_arg_val(4);
constexpr uint32_t cb_out   = get_compile_time_arg_val(5);
constexpr uint32_t cb_wr_st = get_compile_time_arg_val(6);
constexpr auto o_args       = TensorAccessorArgs<7>();

constexpr uint32_t TB         = 2048u;
constexpr uint32_t WO         = 2u * WI;
constexpr uint32_t CT_O       = (WO + 31u) >> 5;
constexpr uint32_t G          = (CT_O + RT - 1u) / RT;
constexpr uint32_t OUT_SLOT   = 2u * RT;
constexpr uint32_t RING_R     = 2u * RT + 2u;  // 10 tile rows = 20 tiles (+1 pad = 21 tiles)
constexpr uint32_t WR_ST_T    = RING_R * 2u + 1u;

FORCE_INLINE uint32_t row_off(uint32_t a) {
    return ((a >> 4) << 10) + ((a & 15u) << 5);
}

// L1-to-L1 row copy using BRISC's read channel (completely decoupled from DRAM write channel!)
FORCE_INLINE void lcopy_rows(uint32_t src, uint32_t a, uint32_t dst, uint32_t d, uint32_t n) {
    if (a == 0u && d == 0u && n == 32u) {
        noc_async_read_one_packet(get_noc_addr(src), dst, TB);
        return;
    }
    while (n) {
        uint32_t run      = n;
        const uint32_t ra = 16u - (a & 15u);
        const uint32_t rd = 16u - (d & 15u);
        if (run > ra) run = ra;
        if (run > rd) run = rd;
        const uint32_t so  = row_off(a);
        const uint32_t dof = row_off(d);
        if (run == 16u) {
            noc_async_read_one_packet(get_noc_addr(src + so), dst + dof, 1024u);
        } else {
            const uint32_t bytes = run << 5;
            noc_async_read_one_packet(get_noc_addr(src + so),        dst + dof,        bytes);
            noc_async_read_one_packet(get_noc_addr(src + so + 512u), dst + dof + 512u, bytes);
        }
        a += run;
        d += run;
        n -= run;
    }
}

// Direct aligned/coalesced DRAM write fallback (precondition: ((a ^ d) & 1) == 0, always true for even WO).
template <typename Acc>
static __attribute__((noinline)) void rows_wr_aligned(
    const Acc& acc, uint32_t src, uint32_t a, uint32_t page, uint32_t d, uint32_t n) {
    if (a == 0u && d == 0u && n == 32u) {
        noc_async_write_one_packet(src, acc.get_noc_addr(page), TB);
        return;
    }
    while (n) {
        uint32_t run      = n;
        const uint32_t ra = 16u - (a & 15u);
        const uint32_t rd = 16u - (d & 15u);
        if (run > ra) run = ra;
        if (run > rd) run = rd;
        const uint32_t so  = row_off(a);
        const uint32_t dof = row_off(d);
        if (run == 16u) {
            noc_async_write_one_packet(src + so, acc.get_noc_addr(page, dof), 1024u);
        } else {
            const uint32_t bytes = run << 5;
            noc_async_write_one_packet(src + so,        acc.get_noc_addr(page, dof),        bytes);
            noc_async_write_one_packet(src + so + 512u, acc.get_noc_addr(page, dof + 512u), bytes);
        }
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
    const uint32_t y0 = ci * HI / NC;
    const uint32_t y1 = (ci + 1u) * HI / NC;
    if (y0 >= y1) {
        return;
    }

    const auto o_acc  = TensorAccessor(o_args, get_common_arg_val<uint32_t>(0), TB);
    const uint32_t q0 = 2u * y0 * WO;
    const uint32_t q1 = 2u * y1 * WO;
    const bool use_stitch = ((q0 & 31u) == 0u) && ((q1 & 31u) == 0u);

    if (use_stitch) {
        // Reserve 64B-aligned circular ring of RING_R tile rows (20 tiles) for 100%-2KB DRAM writes
        cb_reserve_back(cb_wr_st, WR_ST_T);
        const uint32_t ring_base = (get_write_ptr(cb_wr_st) + 63u) & ~63u;

        uint32_t dram_t       = q0 >> 5;
        uint32_t carry        = 0u;
        uint32_t cur_slot     = 0u;
        uint32_t pending_rows = 0u;

        for (uint32_t yi = y0; yi < y1; ++yi) {
            for (uint32_t dy_sub = 0; dy_sub < 2u; ++dy_sub) {
                for (uint32_t g = 0; g < G; ++g) {
                    const uint32_t j0     = g * RT;
                    const uint32_t cur_rt = (j0 + RT <= CT_O) ? RT : (CT_O - j0);

                    cb_wait_front(cb_out, OUT_SLOT);
                    const uint32_t rb = get_read_ptr(cb_out);

                    // Ensure the up to RT+1 slots we touch do not collide with un-flushed DRAM writes
                    if (pending_rows + (RT + 1u) > RING_R) {
                        noc_async_writes_flushed();
                        pending_rows = 0u;
                    }

                    const uint32_t start_slot = cur_slot;
                    uint32_t n_done           = 0u;

                    for (uint32_t r = 0; r < cur_rt; ++r) {
                        const uint32_t j  = j0 + r;
                        const uint32_t nv = (WO - 32u * j < 32u) ? (WO - 32u * j) : 32u;
                        const uint32_t n0 = (nv < 32u - carry) ? nv : (32u - carry);

                        const uint32_t s0 = rb + (r * 2u + 0u) * TB;
                        const uint32_t s1 = s0 + TB;
                        const uint32_t d0 = ring_base + (cur_slot * 2u + 0u) * TB;
                        const uint32_t d1 = d0 + TB;

                        lcopy_rows(s0, 0u, d0, carry, n0);
                        lcopy_rows(s1, 0u, d1, carry, n0);
                        carry += n0;

                        if (carry == 32u) {
                            carry = 0u;
                            if (++cur_slot == RING_R) cur_slot = 0u;
                            ++n_done;
                            if (nv > n0) {
                                const uint32_t rem = nv - n0;
                                const uint32_t nd0 = ring_base + (cur_slot * 2u + 0u) * TB;
                                const uint32_t nd1 = nd0 + TB;
                                lcopy_rows(s0, n0, nd0, 0u, rem);
                                lcopy_rows(s1, n0, nd1, 0u, rem);
                                carry = rem;
                            }
                        }
                    }

                    // Finish L1->L1 stitch reads -> release cb_out to TRISC immediately!
                    noc_async_read_barrier();
                    cb_pop_front(cb_out, OUT_SLOT);

                    // Emit 100% 2048 B aligned single-packet DRAM writes asynchronously
                    uint32_t ws = start_slot;
                    for (uint32_t d = 0; d < n_done; ++d) {
                        const uint32_t base_s = ring_base + (ws * 2u) * TB;
                        noc_async_write_one_packet(base_s,      o_acc.get_noc_addr(dram_t * 2u + 0u), TB);
                        noc_async_write_one_packet(base_s + TB, o_acc.get_noc_addr(dram_t * 2u + 1u), TB);
                        if (++ws == RING_R) ws = 0u;
                        ++dram_t;
                    }
                    pending_rows += n_done;
                }
            }
        }
    } else {
        // Fallback: direct 64B-aligned partial writes (WO = 2*WI is always even -> s is always even)
        for (uint32_t yi = y0; yi < y1; ++yi) {
            for (uint32_t dy_sub = 0; dy_sub < 2u; ++dy_sub) {
                const uint32_t row_base = (2u * yi + dy_sub) * WO;
                for (uint32_t g = 0; g < G; ++g) {
                    const uint32_t j0     = g * RT;
                    const uint32_t cur_rt = (j0 + RT <= CT_O) ? RT : (CT_O - j0);

                    cb_wait_front(cb_out, OUT_SLOT);
                    const uint32_t rb = get_read_ptr(cb_out);

                    for (uint32_t r = 0; r < cur_rt; ++r) {
                        const uint32_t j  = j0 + r;
                        const uint32_t nv = (WO - 32u * j < 32u) ? (WO - 32u * j) : 32u;
                        const uint32_t q  = row_base + 32u * j;
                        const uint32_t t0 = q >> 5;
                        const uint32_t s  = q & 31u;
                        const uint32_t n0 = (nv < 32u - s) ? nv : (32u - s);

                        for (uint32_t c = 0; c < 2u; ++c) {
                            const uint32_t src = rb + (r * 2u + c) * TB;
                            rows_wr_aligned(o_acc, src, 0u, t0 * 2u + c, s, n0);
                            if (nv > n0) {
                                rows_wr_aligned(o_acc, src, n0, (t0 + 1u) * 2u + c, 0u, nv - n0);
                            }
                        }
                    }

                    noc_async_writes_flushed();
                    cb_pop_front(cb_out, OUT_SLOT);
                }
            }
        }
    }

    noc_async_write_barrier();
}
