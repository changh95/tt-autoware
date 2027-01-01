// SPDX-License-Identifier: Apache-2.0
// linear_relu_rm (tt/fused.py), reader (NCRISC, NOC_1) — Wave 4F v2 Blackhole optimized:
// - Contiguous core slice [b0, b1) (eliminates cross-core striding / bank lockstep).
// - Loads weights+bias W ((CI+1)*CO tiles) bank-staggered while building RT ones tiles in cb_one.
// - Continuous 2-TRID (trid = 1, 2) double-buffered pipelined reads in batches of RD_BATCH * RT * CI
//   tiles (24 tiles = 4 x 6 DRAM banks on paint_p1x1), with per-core rotated tile issue order.
#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

constexpr uint32_t NB       = get_compile_time_arg_val(0);   // total blocks (R / (32 * RT))
constexpr uint32_t NC       = get_compile_time_arg_val(1);
constexpr uint32_t GX       = get_compile_time_arg_val(2);
constexpr uint32_t CI       = get_compile_time_arg_val(3);   // input channel tiles
constexpr uint32_t CO       = get_compile_time_arg_val(4);   // output channel tiles
constexpr uint32_t RT       = get_compile_time_arg_val(5);   // tile rows per block
constexpr uint32_t RD_BATCH = get_compile_time_arg_val(6);   // blocks per 2-TRID read batch
constexpr uint32_t cb_w     = get_compile_time_arg_val(7);
constexpr uint32_t cb_one   = get_compile_time_arg_val(8);
constexpr uint32_t cb_x     = get_compile_time_arg_val(9);
constexpr auto x_args = TensorAccessorArgs<10>();
constexpr auto w_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();

constexpr uint32_t TB      = 2048;
constexpr uint32_t ONE_VAL = 0x3F80;
constexpr uint32_t WT      = (CI + 1) * CO;
constexpr uint32_t ONE_BLK = (RT - 1) * CI + 1;
constexpr uint32_t BLK_T   = RT * CI;

static_assert(RD_BATCH >= 1 && RD_BATCH * BLK_T <= NOC_MAX_TRANSACTION_ID_COUNT,
              "p1x1 reader batch exceeds Blackhole 8-bit TRID counter");

// Write pointer `offset_bytes` ahead of `cb_id`'s fifo_wr_ptr, wrapping at fifo_limit.
// Safe because cb_x capacity is 2 * RD_BATCH * BLK_T tiles, so full batches wrap only on exact boundaries.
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
    if (ci >= NC) return;

    const uint32_t b0 = ci * NB / NC;
    const uint32_t b1 = (ci + 1) * NB / NC;
    if (b0 >= b1) return;

    const auto x_acc = TensorAccessor(x_args, get_common_arg_val<uint32_t>(0), TB);
    const auto w_acc = TensorAccessor(w_args, get_common_arg_val<uint32_t>(1), TB);

    // Load weights bank-staggered across cores while building cb_one during DRAM RTT
    cb_reserve_back(cb_w, WT);
    const uint32_t wb = get_write_ptr(cb_w);
    for (uint32_t i = 0; i < WT; ++i) {
        const uint32_t t = (i + ci) % WT;
        noc_async_read_one_packet(w_acc.get_noc_addr(t), wb + t * TB, TB);
    }

    cb_reserve_back(cb_one, ONE_BLK);
    const uint32_t ob = get_write_ptr(cb_one);
    for (uint32_t r = 0; r < RT; ++r) {
        volatile tt_l1_ptr uint32_t* p =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ob + r * CI * TB);
        for (uint32_t q = 0; q < TB / 4; ++q) p[q] = 0;
        for (uint32_t i = 0; i < 16; ++i) {
            p[i * 8] = ONE_VAL;                 // face 0 row i col 0
            p[(1024 + i * 32) / 4] = ONE_VAL;   // face 2 row i col 0
        }
    }

    noc_async_read_barrier();
    cb_push_back(cb_w, WT);
    cb_push_back(cb_one, ONE_BLK);

    // Continuous 2-TRID (trid = 1, 2) pipelined reader
    bool has_prev = false;
    uint32_t prev_nt = 0;
    uint32_t prev_trid = 1;
    uint32_t cur_trid = 1;

    for (uint32_t b = b0; b < b1; b += RD_BATCH) {
        const uint32_t cur_nb = (b + RD_BATCH <= b1) ? RD_BATCH : (b1 - b);
        const uint32_t nt = cur_nb * BLK_T;
        uint32_t dst;
        if (has_prev) {
            cb_reserve_back(cb_x, prev_nt + nt);
            dst = cb_next_wr_ptr(cb_x, prev_nt * TB);
        } else {
            cb_reserve_back(cb_x, nt);
            dst = get_write_ptr(cb_x);
        }

        noc_async_read_set_trid(cur_trid);
        const uint32_t p0 = b * BLK_T;
        uint32_t t = ci % nt;
        for (uint32_t i = 0; i < nt; ++i) {
            noc_async_read_one_packet(x_acc.get_noc_addr(p0 + t), dst + t * TB, TB);
            if (++t == nt) t = 0;
        }

        if (has_prev) {
            noc_async_read_barrier_with_trid(prev_trid);
            cb_push_back(cb_x, prev_nt);
        }
        prev_nt = nt;
        prev_trid = cur_trid;
        cur_trid = (cur_trid == 1) ? 2 : 1;
        has_prev = true;
    }

    if (has_prev) {
        noc_async_read_barrier_with_trid(prev_trid);
        cb_push_back(cb_x, prev_nt);
    }
    noc_async_read_set_trid(0);
    noc_async_read_barrier();
}
