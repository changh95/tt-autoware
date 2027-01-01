// SPDX-License-Identifier: Apache-2.0
// rows (tt/fused.py box_rows), reader (NCRISC, NOC_1) — Wave 4F v2 Blackhole optimized:
// - Contiguous core slice [b0, b1).
// - Loads fp32 weight tiles bank-staggered while building cb_one during DRAM RTT.
// - Continuous 2-TRID (trid = 1, 2) double-buffered pipelined reads in batches of RD_BATCH blocks
//   (RD_BATCH * KT = 24 tiles = 4 x 6 DRAM banks on METEOR-2 box_rows), with rotated tensor & tile
//   order across the 20 cores for even 6-channel DRAM utilization.
#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

constexpr uint32_t NB       = get_compile_time_arg_val(0);
constexpr uint32_t NC       = get_compile_time_arg_val(1);
constexpr uint32_t GX       = get_compile_time_arg_val(2);
constexpr uint32_t K0       = get_compile_time_arg_val(3);
constexpr uint32_t K1       = get_compile_time_arg_val(4);
constexpr uint32_t K2       = get_compile_time_arg_val(5);
constexpr uint32_t WT       = get_compile_time_arg_val(6);
constexpr uint32_t RD_BATCH = get_compile_time_arg_val(7);
constexpr uint32_t cb_x     = get_compile_time_arg_val(8);
constexpr uint32_t cb_w     = get_compile_time_arg_val(9);
constexpr uint32_t cb_one   = get_compile_time_arg_val(10);
constexpr auto a_args = TensorAccessorArgs<11>();
constexpr auto b_args = TensorAccessorArgs<a_args.next_compile_time_args_offset()>();
constexpr auto c_args = TensorAccessorArgs<b_args.next_compile_time_args_offset()>();
constexpr auto w_args = TensorAccessorArgs<c_args.next_compile_time_args_offset()>();

constexpr uint32_t TB = 2048;
constexpr uint32_t KT = K0 + K1 + K2;

static_assert(RD_BATCH >= 1 && RD_BATCH * KT <= NOC_MAX_TRANSACTION_ID_COUNT,
              "rows reader batch exceeds Blackhole 8-bit TRID counter");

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

    const auto a_acc = TensorAccessor(a_args, get_common_arg_val<uint32_t>(0), TB);
    const auto b_acc = TensorAccessor(b_args, get_common_arg_val<uint32_t>(1), TB);
    const auto c_acc = TensorAccessor(c_args, get_common_arg_val<uint32_t>(2), TB);
    const auto w_acc = TensorAccessor(w_args, get_common_arg_val<uint32_t>(3), 4096);

    // Load fp32 weights bank-staggered while building cb_one during DRAM RTT
    cb_reserve_back(cb_w, WT);
    const uint32_t wb = get_write_ptr(cb_w);
    for (uint32_t i = 0; i < WT; ++i) {
        const uint32_t t = (i + ci) % WT;
        noc_async_read_one_packet(w_acc.get_noc_addr(t), wb + t * 4096u, 4096u);
    }
    cb_reserve_back(cb_one, 1);
    {
        volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_one));
        for (uint32_t q = 0; q < TB / 4; ++q) p[q] = 0;
        for (uint32_t r = 0; r < 16; ++r) {
            p[r * 8] = 0x3F80;
            p[(1024 + r * 32) / 4] = 0x3F80;
        }
    }
    noc_async_read_barrier();
    cb_push_back(cb_w, WT);
    cb_push_back(cb_one, 1);

    // Continuous 2-TRID (trid = 1, 2) pipelined reader
    bool has_prev = false;
    uint32_t prev_nt = 0;
    uint32_t prev_trid = 1;
    uint32_t cur_trid = 1;
    const uint32_t first_src = ci % 3u;

    for (uint32_t b = b0; b < b1; b += RD_BATCH) {
        const uint32_t cur_nb = (b + RD_BATCH <= b1) ? RD_BATCH : (b1 - b);
        const uint32_t nt = cur_nb * KT;
        uint32_t dst;
        if (has_prev) {
            cb_reserve_back(cb_x, prev_nt + nt);
            dst = cb_next_wr_ptr(cb_x, prev_nt * TB);
        } else {
            cb_reserve_back(cb_x, nt);
            dst = get_write_ptr(cb_x);
        }

        noc_async_read_set_trid(cur_trid);
        // Rotate tensor order (a, b, c) and block order per core for even 6-channel DRAM spread
        uint32_t s = first_src;
        for (uint32_t sp = 0; sp < 3u; ++sp) {
            uint32_t bi = ci % cur_nb;
            for (uint32_t ii = 0; ii < cur_nb; ++ii) {
                const uint32_t blk = b + bi;
                const uint32_t x = dst + bi * KT * TB;
                if (s == 0u) {
                    const uint32_t p0 = blk * K0;
                    for (uint32_t k = 0; k < K0; ++k) {
                        noc_async_read_one_packet(a_acc.get_noc_addr(p0 + k), x + k * TB, TB);
                    }
                } else if (s == 1u) {
                    const uint32_t p0 = blk * K1;
                    for (uint32_t k = 0; k < K1; ++k) {
                        noc_async_read_one_packet(b_acc.get_noc_addr(p0 + k), x + (K0 + k) * TB, TB);
                    }
                } else {
                    const uint32_t p0 = blk * K2;
                    for (uint32_t k = 0; k < K2; ++k) {
                        noc_async_read_one_packet(c_acc.get_noc_addr(p0 + k), x + (K0 + K1 + k) * TB, TB);
                    }
                }
                if (++bi == cur_nb) bi = 0;
            }
            if (++s == 3u) s = 0;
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
