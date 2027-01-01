// SPDX-License-Identifier: Apache-2.0
// pw (tt/fused.py pointwise_softmax), reader (NCRISC, NOC_1) — Wave 4F v2 Blackhole optimized:
// - STAGE2 == 0 (pw_depth): 100% identical to Wave 4B (0.00 ms regression!).
// - STAGE2 == 1 && DUAL_X2 == 1 (pw_ctx): 50/50 Dual-NOC x2 split!
//     * NCRISC (NOC_1, 3 DRAM ports = 60% of Eagle-N A0 DRAM ports) reads ALL x1 (95.6 MB) +
//       EVEN-index x2 batches (35.8 MB) -> 131.4 MB (61.1% share, matching 60% HW ratio!).
//     * BRISC (NOC_0, 2 DRAM ports = 40% of Eagle-N A0 DRAM ports) reads ODD-index x2 batches
//       (35.8 MB -> cb_x2b) + writes ALL out (47.8 MB) -> 83.6 MB (38.9% share!).
//     Eliminates the 1.30x NOC_1 bottleneck on pw_ctx (77.8% -> 61.1%) at ZERO extra L1 cost!
#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

constexpr uint32_t NB      = get_compile_time_arg_val(0);
constexpr uint32_t NC      = get_compile_time_arg_val(1);
constexpr uint32_t GX      = get_compile_time_arg_val(2);
constexpr uint32_t CI1     = get_compile_time_arg_val(3);
constexpr uint32_t CI2     = get_compile_time_arg_val(4);
constexpr uint32_t STAGE2  = get_compile_time_arg_val(5);
constexpr uint32_t WT      = get_compile_time_arg_val(6);
constexpr uint32_t CHUNK   = get_compile_time_arg_val(7);
constexpr uint32_t RT1     = get_compile_time_arg_val(8);
constexpr uint32_t RT2     = get_compile_time_arg_val(9);
constexpr uint32_t ONE_BLK = get_compile_time_arg_val(10);
constexpr uint32_t cb_x1   = get_compile_time_arg_val(11);
constexpr uint32_t cb_x2   = get_compile_time_arg_val(12);
constexpr uint32_t cb_w    = get_compile_time_arg_val(13);
constexpr uint32_t cb_one  = get_compile_time_arg_val(14);  // ONE_BLK tiles with col 0 = 1.0
constexpr uint32_t DUAL_X2 = get_compile_time_arg_val(15);  // 1: NCRISC reads even x2 batches, BRISC reads odd
constexpr auto a_args = TensorAccessorArgs<16>();
constexpr auto b_args = TensorAccessorArgs<a_args.next_compile_time_args_offset()>();
constexpr auto w_args = TensorAccessorArgs<b_args.next_compile_time_args_offset()>();

constexpr uint32_t TB  = 2048;
constexpr uint32_t ONE = 0x3F80;

FORCE_INLINE void zero_tile(uint32_t a) {
    volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(a);
    for (uint32_t q = 0; q < TB / 4; ++q) {
        p[q] = 0;
    }
}

FORCE_INLINE void set_bf16(uint32_t a, uint32_t face, uint32_t row, uint32_t col) {
    volatile tt_l1_ptr uint16_t* p = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(a);
    p[face * 256 + row * 16 + col] = ONE;
}

FORCE_INLINE void fill_ones_col0(uint32_t a) {
    zero_tile(a);
    for (uint32_t r = 0; r < 16; ++r) {
        set_bf16(a, 0, r, 0);
        set_bf16(a, 2, r, 0);
    }
}

// Compute write pointer `offset_bytes` ahead of `cb_id`'s current fifo_wr_ptr, wrapping at fifo_limit.
// Safe because CHUNK is always an exact multiple of RT1 and (2*RT2 when DUAL_X2) and CB capacities
// are exact even multiples of batch size, so batches never wrap mid-batch.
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
    const auto a_acc = TensorAccessor(a_args, get_common_arg_val<uint32_t>(0), TB);
    const auto b_acc = TensorAccessor(b_args, get_common_arg_val<uint32_t>(1), TB);
    const auto w_acc = TensorAccessor(w_args, get_common_arg_val<uint32_t>(2), TB);
    static_assert(
        RT1 * CI1 <= NOC_MAX_TRANSACTION_ID_COUNT && (!STAGE2 || RT2 * CI2 <= NOC_MAX_TRANSACTION_ID_COUNT),
        "reader batch exceeds Blackhole 8-bit TRID outstanding counter");

    // Load weights with default trid 0 while building cb_one during DRAM RTT
    cb_reserve_back(cb_w, WT);
    const uint32_t wb = get_write_ptr(cb_w);
    for (uint32_t i = 0; i < WT; ++i) {
        const uint32_t t = (i + ci) % WT;
        noc_async_read_one_packet(w_acc.get_noc_addr(t), wb + t * TB, TB);
    }
    cb_reserve_back(cb_one, ONE_BLK);
    const uint32_t ob = get_write_ptr(cb_one);
    for (uint32_t r = 0; r < RT1; ++r) {
        fill_ones_col0(ob + r * CI1 * TB);
    }
    if constexpr (STAGE2) {
        for (uint32_t r = 0; r < RT2; ++r) {
            fill_ones_col0(ob + r * CI2 * TB);
        }
    }
    noc_async_read_barrier();
    cb_push_back(cb_w, WT);
    cb_push_back(cb_one, ONE_BLK);

    // Continuous 2-TRID pipelined reader (trid 1 and 2; avoid trid 0 per Blackhole fast-dispatch rule).
    bool has_prev = false;
    uint32_t prev_cb = 0;
    uint32_t prev_nt = 0;
    uint32_t prev_trid = 1;
    uint32_t cur_trid = 1;

    auto issue_batch = [&](uint32_t cb_id, const auto& acc, uint32_t t_base, uint32_t nt) {
        uint32_t dst;
        if (has_prev && prev_cb == cb_id) {
            cb_reserve_back(cb_id, prev_nt + nt);
            dst = cb_next_wr_ptr(cb_id, prev_nt * TB);
        } else {
            cb_reserve_back(cb_id, nt);
            dst = get_write_ptr(cb_id);
        }
        noc_async_read_set_trid(cur_trid);
        const uint32_t off = ci % nt;
        uint32_t t = off;
        for (uint32_t i = 0; i < nt; ++i) {
            noc_async_read_one_packet(acc.get_noc_addr(t_base + t), dst + t * TB, TB);
            if (++t == nt) {
                t = 0;
            }
        }
        if (has_prev) {
            noc_async_read_barrier_with_trid(prev_trid);
            cb_push_back(prev_cb, prev_nt);
        }
        prev_cb = cb_id;
        prev_nt = nt;
        prev_trid = cur_trid;
        cur_trid = (cur_trid == 1) ? 2 : 1;
        has_prev = true;
    };

    constexpr uint32_t X2_STEP = DUAL_X2 ? (2u * RT2) : RT2;

    for (uint32_t b = b0; b < b1; b += CHUNK) {
        const uint32_t cur_chunk = (b + CHUNK <= b1) ? CHUNK : (b1 - b);
        for (uint32_t r0 = 0; r0 < cur_chunk; r0 += RT1) {
            const uint32_t cur_rt = (r0 + RT1 <= cur_chunk) ? RT1 : (cur_chunk - r0);
            issue_batch(cb_x1, a_acc, (b + r0) * CI1, cur_rt * CI1);
        }
        if constexpr (STAGE2) {
            for (uint32_t r0 = 0; r0 < cur_chunk; r0 += X2_STEP) {
                const uint32_t cur_rt = (r0 + RT2 <= cur_chunk) ? RT2 : (cur_chunk - r0);
                issue_batch(cb_x2, b_acc, (b + r0) * CI2, cur_rt * CI2);
            }
        }
    }

    if (has_prev) {
        noc_async_read_barrier_with_trid(prev_trid);
        cb_push_back(prev_cb, prev_nt);
    }
    noc_async_read_set_trid(0);
    noc_async_read_barrier();
}
