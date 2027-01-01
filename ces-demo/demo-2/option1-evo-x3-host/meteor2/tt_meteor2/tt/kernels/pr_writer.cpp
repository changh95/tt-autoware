// SPDX-License-Identifier: Apache-2.0
// polar_rm v2 (tt/fused.py), NCRISC dual-role worker (NOC1): reads ctx into cb_ic in parallel with BRISC reading
// prob into cb_ip (2x DRAM read concurrency!) AND drains cb_out to L1 lift table with 1-item pipeline lag.
//
// Deadlock-free schedule (cb_out capacity = 16 tiles = 1 full item of 4 columns):
//   For m = 0 .. M - 1 (item = ci + m * NC):
//     Step A: Stream all KCH chunks of ctx for item m into cb_ic.
//     Step B: If m >= 1, drain all 4 columns of item m - 1 from cb_out to L1 out (overlapped with TRISC Phase 2 of m!).
//   After loop: drain final item M - 1 from cb_out + noc_async_write_barrier().
#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

constexpr uint32_t ITEMS  = get_compile_time_arg_val(0);
constexpr uint32_t H      = get_compile_time_arg_val(1);
constexpr uint32_t W      = get_compile_time_arg_val(2);
constexpr uint32_t WB     = get_compile_time_arg_val(3);
constexpr uint32_t NC     = get_compile_time_arg_val(4);
constexpr uint32_t GX     = get_compile_time_arg_val(5);
constexpr uint32_t cb_ic  = get_compile_time_arg_val(6);   // context: 8 tiles per chunk (double-buffered 16)
constexpr uint32_t cb_out = get_compile_time_arg_val(7);   // 16 tiles = 4 cols x 4 tiles
constexpr uint32_t KCH    = get_compile_time_arg_val(8);
constexpr auto c_args = TensorAccessorArgs<9>();
constexpr auto o_args = TensorAccessorArgs<c_args.next_compile_time_args_offset()>();

constexpr uint32_t PAGE = 4096u;
constexpr uint32_t ROW  = 512u;
constexpr uint32_t TW   = 8u;
constexpr uint32_t Q    = 8u;

template <typename OAcc>
FORCE_INLINE void drain_item_out(const OAcc& o_acc, uint32_t item) {
    const uint32_t n  = item / (WB * Q);
    const uint32_t w0 = (item - n * (WB * Q)) * 4u;
    const uint32_t n_base = n * 64u * W;
    for (uint32_t c = 0; c < 4u; ++c) {
        cb_wait_front(cb_out, 4u);
        const uint32_t src = get_read_ptr(cb_out);
        uint32_t out_page = n_base + (w0 + c);
        for (uint32_t b = 0; b < 64u; ++b) {
            noc_async_write_one_packet(src + b * 128u, o_acc.get_noc_addr(out_page), 128u);
            out_page += W;
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_out, 4u);
    }
}

void kernel_main() {
    const uint32_t ci = get_absolute_logical_y() * GX + get_absolute_logical_x();
    if (ci >= NC || ci >= ITEMS) {
        return;
    }

    const auto c_acc = TensorAccessor(c_args, get_common_arg_val<uint32_t>(0), PAGE);
    const auto o_acc = TensorAccessor(o_args, get_common_arg_val<uint32_t>(1), 128u);
    const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);

    uint32_t prev_item = 0u;
    bool has_prev = false;

    for (uint32_t item = ci; item < ITEMS; item += NC) {
        const uint32_t n   = item / (WB * Q);
        const uint32_t rem = item - n * (WB * Q);
        const uint32_t wb  = rem / Q;
        const uint32_t off = (rem - wb * Q) * ROW;
        uint32_t page      = n * H * WB + wb;

        // ---- Step A: stream all KCH chunks of ctx for current item into cb_ic
        for (uint32_t k = 0; k < KCH; ++k) {
            cb_reserve_back(cb_ic, TW);
            const uint32_t ic = get_write_ptr(cb_ic);
            const uint32_t h0 = k * 32u;
            const uint32_t valid = (h0 < H) ? ((H - h0 < 32u) ? (H - h0) : 32u) : 0u;

            for (uint32_t hh = 0; hh < valid; ++hh) {
                noc_async_read_one_packet(c_acc.get_noc_addr(page, off), ic + hh * ROW, ROW);
                page += WB;
            }
            for (uint32_t hh = valid; hh < 32u; ++hh) {
                noc_async_read_one_packet(zeros, ic + hh * ROW, ROW);
            }
            noc_async_read_barrier();
            cb_push_back(cb_ic, TW);
        }

        // ---- Step B: drain previous item's 4 columns from cb_out to L1 out
        if (has_prev) {
            drain_item_out(o_acc, prev_item);
        }
        prev_item = item;
        has_prev = true;
    }

    if (has_prev) {
        drain_item_out(o_acc, prev_item);
    }
    noc_async_write_barrier();
}
