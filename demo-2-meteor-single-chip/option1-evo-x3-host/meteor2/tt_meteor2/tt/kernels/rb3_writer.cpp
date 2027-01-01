// SPDX-License-Identifier: Apache-2.0
// resblock3x3 v4 (Wave 4I, BOS Eagle-N A0), writer (BRISC):
//   - Mirrors TRISC's HB-chunked Phase 1/2 schedule with 2-row lookahead (a_need = min(y + 2, ha1 - 1))
//     into A_SLOTS = 4 cb_a ring: overlaps shift_a_row(y + 2) on READ channel with both TRISC do_conv2(y)
//     and BRISC's continuous 2-TRID DRAM output writes on WRITE channel!
//   - Pops cb_h_out BEFORE pushing the chunk's last cb_a slot so cb_h_out (capacity CI) is always free
//     before TRISC starts the next chunk.
//   - Restores default trid = 0 and commits all writes before exit for Metal Trace replay safety.
#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "rb3_c3_common.h"

constexpr uint32_t N        = get_compile_time_arg_val(0);
constexpr uint32_t NC       = get_compile_time_arg_val(1);
constexpr uint32_t GX       = get_compile_time_arg_val(2);
constexpr uint32_t H        = get_compile_time_arg_val(3);
constexpr uint32_t CT       = get_compile_time_arg_val(4);
constexpr uint32_t CI       = get_compile_time_arg_val(5);
constexpr uint32_t RT       = get_compile_time_arg_val(6);
constexpr uint32_t HB       = get_compile_time_arg_val(7);
constexpr uint32_t A_SLOTS  = get_compile_time_arg_val(8);
constexpr uint32_t RM       = get_compile_time_arg_val(9);
constexpr uint32_t cb_a0    = get_compile_time_arg_val(10);
constexpr uint32_t cb_a_raw = get_compile_time_arg_val(11);
constexpr uint32_t cb_h_out = get_compile_time_arg_val(12);
constexpr uint32_t cb_out   = get_compile_time_arg_val(13);
constexpr auto out_args     = TensorAccessorArgs<14>();

constexpr uint32_t TB        = RB3_TB;
constexpr uint32_t ROWT_A    = 3u * CI * RT;
constexpr uint32_t ARAW_SLOT = RT * CI;
constexpr uint32_t OUT_SLOT  = RT * CI;
constexpr uint32_t RM_PAGE   = CI * TB;

static_assert(A_SLOTS >= 4u, "A_SLOTS >= 4 guarantees deadlock-free 2-row lookahead");
static_assert(!RM || RM_PAGE <= NOC_MAX_BURST_SIZE, "RM page fits in single NOC packet");
static_assert((RM ? RT : OUT_SLOT) <= NOC_MAX_TRANSACTION_ID_COUNT,
              "writer row exceeds Blackhole 8-bit TRID outstanding counter");

FORCE_INLINE void zero32(uint32_t dst) {
    volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst);
    for (uint32_t q = 0; q < 8u; ++q) p[q] = 0u;
}

// Compute read pointer `offset_bytes` ahead of `cb_id`'s current fifo_rd_ptr, wrapping at fifo_limit.
FORCE_INLINE uint32_t cb_next_rd_ptr(uint32_t cb_id, uint32_t offset_bytes) {
    const auto& cb = get_local_cb_interface(cb_id);
    uint32_t p = cb.fifo_rd_ptr + offset_bytes;
    if (p >= cb.fifo_limit) {
        p -= cb.fifo_size;
    }
    return p;
}

// Shift all CI channels of one conv1 row (cb_a_raw + packed halo row hi from cb_h_out) into cb_a[slot_a].
// Runs purely on BRISC's read_cmd_buf -> zero contention with 2-TRID DRAM output writes on write_cmd_buf!
static __attribute__((noinline)) void shift_a_row(
    uint32_t araw, uint32_t hout_p, uint32_t aslot,
    uint32_t hi, uint32_t rt_cur, bool has_left, bool has_right) {
    const uint32_t hoff = row_off_pair(hi);

    // Pass 1: 2048 B centre tile copies (A_C)
    noc_async_read_one_packet_set_state(get_noc_addr(0u), TB);
    for (uint32_t r = 0; r < rt_cur; ++r) {
        for (uint32_t c = 0; c < CI; ++c) {
            const uint32_t C   = araw  + (r * CI + c) * TB;
            const uint32_t A_C = aslot + ((r * 3u + 1u) * CI + c) * TB;
            noc_async_read_one_packet_with_state(C, A_C);
        }
    }

    // Pass 2: 480 B interior face shifts (A_L and A_R)
    noc_async_read_one_packet_set_state(get_noc_addr(0u), 480u);
    for (uint32_t r = 0; r < rt_cur; ++r) {
        for (uint32_t c = 0; c < CI; ++c) {
            const uint32_t C   = araw  + (r * CI + c) * TB;
            const uint32_t A_L = aslot + ((r * 3u + 0u) * CI + c) * TB;
            const uint32_t A_R = aslot + ((r * 3u + 2u) * CI + c) * TB;
            noc_async_read_one_packet_with_state(C + 0u,    A_L + 32u);
            noc_async_read_one_packet_with_state(C + 512u,  A_L + 544u);
            noc_async_read_one_packet_with_state(C + 1024u, A_L + 1056u);
            noc_async_read_one_packet_with_state(C + 1536u, A_L + 1568u);
            noc_async_read_one_packet_with_state(C + 32u,   A_R + 0u);
            noc_async_read_one_packet_with_state(C + 544u,  A_R + 512u);
            noc_async_read_one_packet_with_state(C + 1056u, A_R + 1024u);
            noc_async_read_one_packet_with_state(C + 1568u, A_R + 1536u);
        }
    }

    // Pass 3: 32 B cross-face + neighbor / packed halo copies
    noc_async_read_one_packet_set_state(get_noc_addr(0u), 32u);
    for (uint32_t r = 0; r < rt_cur; ++r) {
        for (uint32_t c = 0; c < CI; ++c) {
            const uint32_t C      = araw   + (r * CI + c) * TB;
            const uint32_t H_tile = hout_p + c * TB;
            const uint32_t A_L    = aslot  + ((r * 3u + 0u) * CI + c) * TB;
            const uint32_t A_R    = aslot  + ((r * 3u + 2u) * CI + c) * TB;

            noc_async_read_one_packet_with_state(C + 480u,  A_L + 1024u);
            noc_async_read_one_packet_with_state(C + 992u,  A_L + 1536u);
            noc_async_read_one_packet_with_state(C + 1024u, A_R + 480u);
            noc_async_read_one_packet_with_state(C + 1536u, A_R + 992u);

            if (r > 0u) {
                const uint32_t P = araw + ((r - 1u) * CI + c) * TB;
                noc_async_read_one_packet_with_state(P + 1504u, A_L + 0u);
                noc_async_read_one_packet_with_state(P + 2016u, A_L + 512u);
            } else if (has_left) {
                noc_async_read_one_packet_with_state(H_tile + hoff,        A_L + 0u);
                noc_async_read_one_packet_with_state(H_tile + hoff + 512u, A_L + 512u);
            } else {
                zero32(A_L + 0u);
                zero32(A_L + 512u);
            }

            if (r + 1u < rt_cur) {
                const uint32_t Q = araw + ((r + 1u) * CI + c) * TB;
                noc_async_read_one_packet_with_state(Q + 0u,   A_R + 1504u);
                noc_async_read_one_packet_with_state(Q + 512u, A_R + 2016u);
            } else if (has_right) {
                noc_async_read_one_packet_with_state(H_tile + hoff + 32u,  A_R + 1504u);
                noc_async_read_one_packet_with_state(H_tile + hoff + 544u, A_R + 2016u);
            } else {
                zero32(A_R + 1504u);
                zero32(A_R + 2016u);
            }
        }
    }
}

void kernel_main() {
    const uint32_t bi = get_absolute_logical_y() * GX + get_absolute_logical_x();
    if (bi >= NC) return;

    Rb3WorkIter<N, NC, H, CT, RT> iter;
    iter.init(bi);
    Rb3Seg seg;
    if (!iter.next(seg)) return;

    const auto out_acc = TensorAccessor(out_args, get_common_arg_val<uint32_t>(0), RM ? RM_PAGE : TB);

    uint32_t slot_a = 0u;

    // Continuous 2-TRID pipelined writer (trid = 3, 4; disjoint from fast-dispatch trid 0).
    bool     has_prev  = false;
    uint32_t prev_trid = 3u;
    uint32_t cur_trid  = 3u;

    do {
        const uint32_t ya        = seg.ya;
        const uint32_t yb        = seg.yb;
        const uint32_t rt_cur    = seg.rt_cur;
        const uint32_t ya_lo     = ya ? (ya - 1u) : 0u;
        const uint32_t ya_hi     = (yb < H) ? yb : (H - 1u);
        const bool     has_left  = (seg.c0 > 0u);
        const bool     has_right = (seg.c0 + rt_cur < CT);

        uint32_t a_done = ya_lo;
        uint32_t ha_rem = 0u;
        uint32_t hi     = 0u;
        uint32_t hout_p = 0u;

        auto shift_one = [&](uint32_t y_a) {
            if (ha_rem == 0u) {
                cb_wait_front(cb_h_out, CI);
                hout_p = get_read_ptr(cb_h_out);
                const uint32_t rem = ya_hi + 1u - y_a;
                ha_rem = (rem < HB) ? rem : HB;
                hi = 0u;
            }
            cb_reserve_back(cb_a0 + slot_a, ROWT_A);
            const uint32_t aslot = get_write_ptr(cb_a0 + slot_a);
            cb_wait_front(cb_a_raw, ARAW_SLOT);
            const uint32_t araw = get_read_ptr(cb_a_raw);

            shift_a_row(araw, hout_p, aslot, hi, rt_cur, has_left, has_right);
            noc_async_read_barrier();
            cb_pop_front(cb_a_raw, ARAW_SLOT);

            ++hi;
            --ha_rem;
            if (ha_rem == 0u) {
                // Pop cb_h_out BEFORE pushing cb_a so cb_h_out is freed before TRISC enters next chunk!
                cb_pop_front(cb_h_out, CI);
            }
            cb_push_back(cb_a0 + slot_a, ROWT_A);
            if (++slot_a == A_SLOTS) slot_a = 0u;
        };

        auto write_out = [&](uint32_t y) {
            const uint32_t tr0 = (seg.n * H + y) * CT + seg.c0;
            uint32_t rb;
            if (has_prev) {
                cb_wait_front(cb_out, 2u * OUT_SLOT);
                rb = cb_next_rd_ptr(cb_out, OUT_SLOT * TB);
            } else {
                cb_wait_front(cb_out, OUT_SLOT);
                rb = get_read_ptr(cb_out);
            }

            if constexpr (RM) {
                uint32_t r = bi % rt_cur;
                for (uint32_t i = 0; i < rt_cur; ++i) {
                    noc_async_write_one_packet_with_trid(
                        rb + r * RM_PAGE, out_acc.get_noc_addr(tr0 + r), RM_PAGE, cur_trid);
                    if (++r == rt_cur) r = 0u;
                }
            } else {
                const uint32_t nt = rt_cur * CI;
                uint32_t t        = bi % nt;
                for (uint32_t i = 0; i < nt; ++i) {
                    noc_async_write_one_packet_with_trid(
                        rb + t * TB, out_acc.get_noc_addr(tr0 * CI + t), TB, cur_trid);
                    if (++t == nt) t = 0u;
                }
            }

            if (has_prev) {
                noc_async_write_barrier_with_trid(prev_trid);
                cb_pop_front(cb_out, OUT_SLOT);
            }
            prev_trid = cur_trid;
            cur_trid  = (cur_trid == 3u) ? 4u : 3u;
            has_prev  = true;
        };

        // ---- Chunked schedule mirroring TRISC with 2-row lookahead into A_SLOTS = 4 ----
        uint32_t y_conv2_next = ya;
        for (uint32_t ha0 = ya_lo; ha0 <= ya_hi; ha0 += HB) {
            const uint32_t ha1 = (ha0 + HB <= ya_hi + 1u) ? (ha0 + HB) : (ya_hi + 1u);
            const uint32_t y_conv2_end = (ha1 <= ya_hi)
                ? ((ha1 - 1u < yb) ? (ha1 - 1u) : yb)
                : yb;

            for (uint32_t y = y_conv2_next; y < y_conv2_end; ++y) {
                const uint32_t a_need = (y + (A_SLOTS - 2u) < ha1) ? (y + (A_SLOTS - 2u)) : (ha1 - 1u);
                while (a_done <= a_need) {
                    shift_one(a_done);
                    ++a_done;
                }
                write_out(y);
            }
            while (a_done < ha1) {
                shift_one(a_done);
                ++a_done;
            }
            y_conv2_next = y_conv2_end;
        }
    } while (iter.next(seg));

    if (has_prev) {
        noc_async_write_barrier_with_trid(prev_trid);
        cb_pop_front(cb_out, OUT_SLOT);
    }
    // Restore default trid 0 and commit all writes before exit (Metal Trace replay safety)
    noc_async_write_set_trid(0u);
    noc_async_write_barrier();
}
