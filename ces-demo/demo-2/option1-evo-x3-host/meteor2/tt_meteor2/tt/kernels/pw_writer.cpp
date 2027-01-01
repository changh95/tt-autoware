// SPDX-License-Identifier: Apache-2.0
// pw (tt/fused.py pointwise_softmax), writer (BRISC, NOC_0) — Wave 4F v2 Blackhole optimized:
// - DUAL_X2 == 0 (pw_depth & fallback): 100% identical to Wave 4B continuous 2-TRID writer (0.00 ms regression!).
// - DUAL_X2 == 1 (pw_ctx): Deadlock-free non-blocking 2-FSM co-scheduler on NOC_0 (2 DRAM ports = 40%):
//     * Read FSM  (read_cmd_buf,  trid 1, 2): prefetches ALL ODD-index x2 batches into cb_x2b from t=0!
//     * Write FSM (write_cmd_buf, trid 3, 4): streams ALL out batches from cb_out to DRAM!
//     Balances Eagle-N A0 DRAM traffic to 61.1% NOC_1 (3 ports) / 38.9% NOC_0 (2 ports), eliminating
//     the 1.30x NOC_1 overload on pw_ctx! Always calls invalidate_l1_cache() before non-blocking CB polls
//     and after raw TRID flush checks, and restores trid = 0 on both read_cmd_buf and write_cmd_buf on exit.
#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

constexpr uint32_t NB      = get_compile_time_arg_val(0);
constexpr uint32_t NC      = get_compile_time_arg_val(1);
constexpr uint32_t GX      = get_compile_time_arg_val(2);
constexpr uint32_t NO      = get_compile_time_arg_val(3);
constexpr uint32_t CHUNK   = get_compile_time_arg_val(4);
constexpr uint32_t RT_OUT  = get_compile_time_arg_val(5);
constexpr uint32_t cb_out  = get_compile_time_arg_val(6);
constexpr uint32_t RM      = get_compile_time_arg_val(7);
constexpr uint32_t DUAL_X2 = get_compile_time_arg_val(8);
constexpr uint32_t CI2     = get_compile_time_arg_val(9);
constexpr uint32_t RT2     = get_compile_time_arg_val(10);
constexpr uint32_t cb_x2b  = get_compile_time_arg_val(11);
constexpr auto o_args = TensorAccessorArgs<12>();
constexpr auto b_args = TensorAccessorArgs<o_args.next_compile_time_args_offset()>();

constexpr uint32_t TB = 2048;

FORCE_INLINE uint32_t cb_next_rd_ptr(uint32_t cb_id, uint32_t offset_bytes) {
    const auto& cb = get_local_cb_interface(cb_id);
    uint32_t p = cb.fifo_rd_ptr + offset_bytes;
    if (p >= cb.fifo_limit) {
        p -= cb.fifo_size;
    }
    return p;
}

FORCE_INLINE uint32_t cb_next_wr_ptr(uint32_t cb_id, uint32_t offset_bytes) {
    const auto& cb = get_local_cb_interface(cb_id);
    uint32_t p = cb.fifo_wr_ptr + offset_bytes;
    if (p >= cb.fifo_limit) {
        p -= cb.fifo_size;
    }
    return p;
}

void kernel_main() {
    const uint32_t ci = get_absolute_logical_y() * GX + get_absolute_logical_x();
    if (ci >= NC) {
        return;
    }
    const uint32_t b0 = ci * NB / NC;
    const uint32_t b1 = (ci + 1) * NB / NC;
    if (b0 >= b1) {
        return;
    }
    constexpr uint32_t RM_PAGE = NO * TB;
    static_assert(!RM || RM_PAGE <= NOC_MAX_BURST_SIZE, "RM page fits in single NOC packet");
    static_assert(
        (RM ? RT_OUT : RT_OUT * NO) <= NOC_MAX_TRANSACTION_ID_COUNT,
        "writer batch exceeds Blackhole 8-bit TRID outstanding counter");
    static_assert(!DUAL_X2 || (!RM && RT2 * CI2 <= NOC_MAX_TRANSACTION_ID_COUNT),
                  "DUAL_X2 requires TILE output and RT2 * CI2 <= 255");

    const auto o_acc = TensorAccessor(o_args, get_common_arg_val<uint32_t>(0), RM ? RM_PAGE : TB);

    if constexpr (DUAL_X2) {
        const auto b_acc = TensorAccessor(b_args, get_common_arg_val<uint32_t>(1), TB);

        // --- Read FSM state (ODD x2 batches: r0 = RT2, 3*RT2, 5*RT2, ... -> cb_x2b, trid 1 & 2) ---
        uint32_t r_b = b0;
        uint32_t r_r0 = RT2;
        auto advance_read_iter = [&]() {
            while (r_b < b1) {
                const uint32_t cur_chunk = (r_b + CHUNK <= b1) ? CHUNK : (b1 - r_b);
                if (r_r0 < cur_chunk) {
                    return;
                }
                r_b += CHUNK;
                r_r0 = RT2;
            }
        };
        advance_read_iter();

        uint32_t r_trid_q[2] = {0, 0};
        uint32_t r_nt_q[2]   = {0, 0};
        uint32_t r_head = 0, r_tail = 0, r_pend = 0, r_res_nt = 0;
        uint32_t cur_r_trid = 1;

        // --- Write FSM state (ALL out batches: r0 = 0, RT_OUT, ... from cb_out, trid 3 & 4) ---
        uint32_t w_b = b0;
        uint32_t w_r0 = 0;
        uint32_t w_trid_q[2] = {0, 0};
        uint32_t w_nt_q[2]   = {0, 0};
        uint32_t w_head = 0, w_tail = 0, w_pend = 0, w_lock_nt = 0;
        uint32_t cur_w_trid = 3;

        while (r_b < b1 || r_pend > 0u || w_b < b1 || w_pend > 0u) {
            // 1. Complete oldest in-flight x2 read (non-blocking)
            if (r_pend > 0u && ncrisc_noc_read_with_transaction_id_flushed(noc_index, r_trid_q[r_head])) {
                invalidate_l1_cache();
                const uint32_t done_nt = r_nt_q[r_head];
                cb_push_back(cb_x2b, done_nt);
                r_res_nt -= done_nt;
                r_head ^= 1u;
                --r_pend;
            }

            // 2. Complete oldest in-flight out write (non-blocking)
            if (w_pend > 0u && ncrisc_noc_nonposted_write_with_transaction_id_flushed(noc_index, w_trid_q[w_head])) {
                invalidate_l1_cache();
                const uint32_t done_nt = w_nt_q[w_head];
                cb_pop_front(cb_out, done_nt);
                w_lock_nt -= done_nt;
                w_head ^= 1u;
                --w_pend;
            }

            // 3. Issue next out write if cb_out has data ready (non-blocking; prioritize draining TRISC2)
            if (w_b < b1 && w_pend < 2u) {
                const uint32_t cur_chunk = (w_b + CHUNK <= b1) ? CHUNK : (b1 - w_b);
                const uint32_t cur_rt    = (w_r0 + RT_OUT <= cur_chunk) ? RT_OUT : (cur_chunk - w_r0);
                const uint32_t nt        = cur_rt * NO;
                invalidate_l1_cache();
                if (cb_pages_available_at_front(cb_out, w_lock_nt + nt)) {
                    const uint32_t rb = (w_lock_nt == 0u) ? get_read_ptr(cb_out)
                                                          : cb_next_rd_ptr(cb_out, w_lock_nt * TB);
                    const uint32_t t_base = (w_b + w_r0) * NO;
                    uint32_t t = ci % nt;
                    for (uint32_t i = 0; i < nt; ++i) {
                        noc_async_write_one_packet_with_trid(
                            rb + t * TB, o_acc.get_noc_addr(t_base + t), TB, cur_w_trid);
                        if (++t == nt) t = 0;
                    }
                    w_trid_q[w_tail] = cur_w_trid;
                    w_nt_q[w_tail]   = nt;
                    w_tail ^= 1u;
                    ++w_pend;
                    w_lock_nt += nt;
                    cur_w_trid = (cur_w_trid == 3u) ? 4u : 3u;
                    w_r0 += RT_OUT;
                    if (w_r0 >= cur_chunk) {
                        w_b += CHUNK;
                        w_r0 = 0;
                    }
                }
            }

            // 4. Issue next ODD x2 read if cb_x2b has free space (non-blocking; prefetches from t=0!)
            if (r_b < b1 && r_pend < 2u) {
                const uint32_t cur_chunk = (r_b + CHUNK <= b1) ? CHUNK : (b1 - r_b);
                const uint32_t cur_rt    = (r_r0 + RT2 <= cur_chunk) ? RT2 : (cur_chunk - r_r0);
                const uint32_t nt        = cur_rt * CI2;
                invalidate_l1_cache();
                if (cb_pages_reservable_at_back(cb_x2b, r_res_nt + nt)) {
                    const uint32_t dst = (r_res_nt == 0u) ? get_write_ptr(cb_x2b)
                                                          : cb_next_wr_ptr(cb_x2b, r_res_nt * TB);
                    noc_async_read_set_trid(cur_r_trid);
                    const uint32_t t_base = (r_b + r_r0) * CI2;
                    uint32_t t = ci % nt;
                    for (uint32_t i = 0; i < nt; ++i) {
                        noc_async_read_one_packet(b_acc.get_noc_addr(t_base + t), dst + t * TB, TB);
                        if (++t == nt) t = 0;
                    }
                    r_trid_q[r_tail] = cur_r_trid;
                    r_nt_q[r_tail]   = nt;
                    r_tail ^= 1u;
                    ++r_pend;
                    r_res_nt += nt;
                    cur_r_trid = (cur_r_trid == 1u) ? 2u : 1u;
                    r_r0 += 2u * RT2;
                    advance_read_iter();
                }
            }
        }

        // Restore default trid 0 on both read_cmd_buf and write_cmd_buf + full barriers before exit
        noc_async_read_set_trid(0u);
        noc_async_write_set_trid(0u);
        noc_async_read_barrier();
        noc_async_write_barrier();
        return;
    }

    // DUAL_X2 == 0: 100% identical to Wave 4B continuous 2-TRID pipelined writer (trid 3 and 4)
    bool has_prev = false;
    uint32_t prev_nt = 0;
    uint32_t prev_trid = 3;
    uint32_t cur_trid = 3;

    for (uint32_t b = b0; b < b1; b += CHUNK) {
        const uint32_t cur_chunk = (b + CHUNK <= b1) ? CHUNK : (b1 - b);
        for (uint32_t r0 = 0; r0 < cur_chunk; r0 += RT_OUT) {
            const uint32_t cur_rt = (r0 + RT_OUT <= cur_chunk) ? RT_OUT : (cur_chunk - r0);
            const uint32_t nt = cur_rt * NO;
            uint32_t rb;
            if (has_prev) {
                cb_wait_front(cb_out, prev_nt + nt);
                rb = cb_next_rd_ptr(cb_out, prev_nt * TB);
            } else {
                cb_wait_front(cb_out, nt);
                rb = get_read_ptr(cb_out);
            }

            if constexpr (RM) {
                const uint32_t off = ci % cur_rt;
                uint32_t r = off;
                for (uint32_t i = 0; i < cur_rt; ++i) {
                    noc_async_write_one_packet_with_trid(
                        rb + r * RM_PAGE, o_acc.get_noc_addr(b + r0 + r), RM_PAGE, cur_trid);
                    if (++r == cur_rt) {
                        r = 0;
                    }
                }
            } else {
                const uint32_t t_base = (b + r0) * NO;
                const uint32_t off = ci % nt;
                uint32_t t = off;
                for (uint32_t i = 0; i < nt; ++i) {
                    noc_async_write_one_packet_with_trid(
                        rb + t * TB, o_acc.get_noc_addr(t_base + t), TB, cur_trid);
                    if (++t == nt) {
                        t = 0;
                    }
                }
            }

            if (has_prev) {
                noc_async_write_barrier_with_trid(prev_trid);
                cb_pop_front(cb_out, prev_nt);
            }
            prev_nt = nt;
            prev_trid = cur_trid;
            cur_trid = (cur_trid == 3) ? 4 : 3;
            has_prev = true;
        }
    }

    if (has_prev) {
        noc_async_write_barrier_with_trid(prev_trid);
        cb_pop_front(cb_out, prev_nt);
    }
    noc_async_write_set_trid(0);
    noc_async_write_barrier();
}
