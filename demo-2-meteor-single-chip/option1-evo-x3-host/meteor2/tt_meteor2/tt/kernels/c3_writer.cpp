// SPDX-License-Identifier: Apache-2.0
// conv3x3 v3 (Wave 4G, BOS Eagle-N A0), writer (BRISC):
//   - Continuous 2-TRID pipelined DRAM writes (trid = 3, 4) with per-core rotated tile issue order for even
//     6-channel DRAM bank spread: eliminates all per-sub-block noc_async_writes_flushed() stalls!
//   - Safe for single output, SPLIT outputs (ctx0+depth0 96|96), RM=1, and both RT % RT_MM == 0 and != 0
//     (cb_out capacity is 2*RT_MM*CT_ or 2*RT*CT_, so no sub-block ever wraps across fifo_limit!).
//   - Restores default trid = 0 and drains all writes before exit for Metal Trace replay safety.
#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "rb3_c3_common.h"

constexpr uint32_t U      = get_compile_time_arg_val(0);
constexpr uint32_t NC     = get_compile_time_arg_val(1);
constexpr uint32_t GX     = get_compile_time_arg_val(2);
constexpr uint32_t H      = get_compile_time_arg_val(3);
constexpr uint32_t CT     = get_compile_time_arg_val(4);
constexpr uint32_t CO     = get_compile_time_arg_val(5);
constexpr uint32_t cb_out = get_compile_time_arg_val(6);
constexpr uint32_t RT     = get_compile_time_arg_val(7);
constexpr uint32_t CT_    = get_compile_time_arg_val(8);
constexpr uint32_t SPLIT  = get_compile_time_arg_val(9);   // channel tiles of output A (CO: single output)
constexpr uint32_t RM     = get_compile_time_arg_val(10);
constexpr uint32_t RT_MM  = get_compile_time_arg_val(11);  // column tiles per compute DEST pass (<= RT)
constexpr auto a_args     = TensorAccessorArgs<12>();
constexpr auto b_args     = TensorAccessorArgs<a_args.next_compile_time_args_offset()>();

constexpr uint32_t TB      = RB3_TB;
constexpr uint32_t RM_PAGE = CO * TB;
constexpr uint32_t NB      = CO / CT_;
constexpr uint32_t G       = CT / RT;

static_assert(!RM || RM_PAGE <= NOC_MAX_BURST_SIZE, "RM page fits in single NOC packet");
static_assert((RM ? RT_MM : RT_MM * CT_) <= NOC_MAX_TRANSACTION_ID_COUNT,
              "writer batch exceeds Blackhole 8-bit TRID outstanding counter");

FORCE_INLINE uint32_t cb_next_rd_ptr(uint32_t cb_id, uint32_t offset_bytes) {
    const auto& cb = get_local_cb_interface(cb_id);
    uint32_t p = cb.fifo_rd_ptr + offset_bytes;
    if (p >= cb.fifo_limit) {
        p -= cb.fifo_size;
    }
    return p;
}

void kernel_main() {
    const uint32_t ci = get_absolute_logical_y() * GX + get_absolute_logical_x();
    if (ci >= NC) return;

    const auto a_acc = TensorAccessor(a_args, get_common_arg_val<uint32_t>(0), RM ? RM_PAGE : TB);
    const auto b_acc = TensorAccessor(b_args, get_common_arg_val<uint32_t>(1), TB);

    const uint32_t u0 = ci * U / NC;
    const uint32_t u1 = (ci + 1u) * U / NC;
    if (u0 >= u1) return;

    // Continuous 2-TRID pipelined writer (trid = 3, 4; disjoint from fast-dispatch trid 0).
    bool     has_prev  = false;
    uint32_t prev_nt   = 0u;
    uint32_t prev_trid = 3u;
    uint32_t cur_trid  = 3u;

    for (uint32_t u = u0; u < u1; ++u) {
        const uint32_t seg = u / H;
        const uint32_t y   = u % H;
        const uint32_t n   = seg / G;
        const uint32_t g   = seg % G;
        const uint32_t tr0 = (n * H + y) * CT + g * RT;

        if constexpr (RM != 0) {
            for (uint32_t r0 = 0; r0 < RT; r0 += RT_MM) {
                const uint32_t rt_cur = (r0 + RT_MM <= RT) ? RT_MM : (RT - r0);
                const uint32_t nt     = rt_cur * CO;
                uint32_t rb;
                if (has_prev) {
                    cb_wait_front(cb_out, prev_nt + nt);
                    rb = cb_next_rd_ptr(cb_out, prev_nt * TB);
                } else {
                    cb_wait_front(cb_out, nt);
                    rb = get_read_ptr(cb_out);
                }

                uint32_t r = ci % rt_cur;
                for (uint32_t i = 0; i < rt_cur; ++i) {
                    noc_async_write_one_packet_with_trid(
                        rb + r * RM_PAGE, a_acc.get_noc_addr(tr0 + r0 + r), RM_PAGE, cur_trid);
                    if (++r == rt_cur) r = 0u;
                }

                if (has_prev) {
                    noc_async_write_barrier_with_trid(prev_trid);
                    cb_pop_front(cb_out, prev_nt);
                }
                prev_nt   = nt;
                prev_trid = cur_trid;
                cur_trid  = (cur_trid == 3u) ? 4u : 3u;
                has_prev  = true;
            }
            continue;
        }

        for (uint32_t nb = 0; nb < NB; ++nb) {
            for (uint32_t r0 = 0; r0 < RT; r0 += RT_MM) {
                const uint32_t rt_cur = (r0 + RT_MM <= RT) ? RT_MM : (RT - r0);
                const uint32_t nt     = rt_cur * CT_;
                uint32_t rb;
                if (has_prev) {
                    cb_wait_front(cb_out, prev_nt + nt);
                    rb = cb_next_rd_ptr(cb_out, prev_nt * TB);
                } else {
                    cb_wait_front(cb_out, nt);
                    rb = get_read_ptr(cb_out);
                }

                uint32_t t = ci % nt;
                uint32_t r = (RT_MM == 1u) ? 0u : (t / CT_);
                uint32_t c = (RT_MM == 1u) ? t  : (t - r * CT_);
                for (uint32_t i = 0; i < nt; ++i) {
                    const uint32_t tr  = tr0 + r0 + r;
                    const uint32_t cc  = nb * CT_ + c;
                    const uint32_t src = rb + t * TB;
                    if (cc < SPLIT) {
                        noc_async_write_one_packet_with_trid(src, a_acc.get_noc_addr(tr * SPLIT + cc), TB, cur_trid);
                    } else {
                        noc_async_write_one_packet_with_trid(
                            src, b_acc.get_noc_addr(tr * (CO - SPLIT) + cc - SPLIT), TB, cur_trid);
                    }
                    if (++t == nt) {
                        t = 0u;
                        r = 0u;
                        c = 0u;
                    } else if (++c == CT_) {
                        c = 0u;
                        ++r;
                    }
                }

                if (has_prev) {
                    noc_async_write_barrier_with_trid(prev_trid);
                    cb_pop_front(cb_out, prev_nt);
                }
                prev_nt   = nt;
                prev_trid = cur_trid;
                cur_trid  = (cur_trid == 3u) ? 4u : 3u;
                has_prev  = true;
            }
        }
    }

    if (has_prev) {
        noc_async_write_barrier_with_trid(prev_trid);
        cb_pop_front(cb_out, prev_nt);
    }
    // Restore default trid 0 and commit all writes before exit (Metal Trace replay safety)
    noc_async_write_set_trid(0u);
    noc_async_write_barrier();
}
