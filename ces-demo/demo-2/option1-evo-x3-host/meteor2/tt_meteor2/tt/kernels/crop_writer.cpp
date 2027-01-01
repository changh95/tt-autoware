// SPDX-License-Identifier: Apache-2.0
// crop_tile (tt/fused.py), writer (BRISC, NOC_0) — Wave 4F v2 Blackhole optimized:
// - Contiguous core slice [ot0, ot1).
// - Batches WB output tile rows (WB = 2 -> 6 tiles = 6 DRAM banks on occ_crop) using continuous
//   2-TRID (trid = 3, 4) pipelined writes with per-core rotated tile issue order and deep cb_out.
#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

constexpr uint32_t NB     = get_compile_time_arg_val(0);
constexpr uint32_t NC     = get_compile_time_arg_val(1);
constexpr uint32_t GX     = get_compile_time_arg_val(2);
constexpr uint32_t CI     = get_compile_time_arg_val(3);
constexpr uint32_t WB     = get_compile_time_arg_val(4);
constexpr uint32_t cb_out = get_compile_time_arg_val(5);
constexpr auto o_args = TensorAccessorArgs<6>();

constexpr uint32_t TB = 2048;

static_assert(WB >= 1 && WB * CI <= NOC_MAX_TRANSACTION_ID_COUNT,
              "crop writer batch exceeds Blackhole 8-bit TRID counter");

// Safe because cb_out capacity is an exact multiple of WB * CI tiles (4 * WB * CI),
// so full batches never wrap mid-batch.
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

    const uint32_t ot0 = ci * NB / NC;
    const uint32_t ot1 = (ci + 1) * NB / NC;
    if (ot0 >= ot1) return;

    const auto o_acc = TensorAccessor(o_args, get_common_arg_val<uint32_t>(0), TB);

    bool has_prev = false;
    uint32_t prev_nt   = 0;
    uint32_t prev_trid = 3;
    uint32_t cur_trid  = 3;

    for (uint32_t ot = ot0; ot < ot1; ot += WB) {
        const uint32_t cur_wb = (ot + WB <= ot1) ? WB : (ot1 - ot);
        const uint32_t nt = cur_wb * CI;
        uint32_t rb;
        if (has_prev) {
            cb_wait_front(cb_out, prev_nt + nt);
            rb = cb_next_rd_ptr(cb_out, prev_nt * TB);
        } else {
            cb_wait_front(cb_out, nt);
            rb = get_read_ptr(cb_out);
        }

        const uint32_t p0 = ot * CI;
        uint32_t t = ci % nt;
        for (uint32_t i = 0; i < nt; ++i) {
            noc_async_write_one_packet_with_trid(
                rb + t * TB, o_acc.get_noc_addr(p0 + t), TB, cur_trid);
            if (++t == nt) t = 0;
        }

        if (has_prev) {
            noc_async_write_barrier_with_trid(prev_trid);
            cb_pop_front(cb_out, prev_nt);
        }
        prev_nt   = nt;
        prev_trid = cur_trid;
        cur_trid  = (cur_trid == 3) ? 4 : 3;
        has_prev  = true;
    }

    if (has_prev) {
        noc_async_write_barrier_with_trid(prev_trid);
        cb_pop_front(cb_out, prev_nt);
    }
    noc_async_write_set_trid(0u);
    noc_async_write_barrier();
}
