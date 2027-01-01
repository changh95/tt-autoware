// SPDX-License-Identifier: Apache-2.0
// polar_rm v2 (tt/fused.py), BRISC reader (NOC0): dual-NOC DRAM split — BRISC reads ONLY prob into cb_ip while
// NCRISC (pr_writer.cpp, NOC1) simultaneously reads ctx into cb_ic and drains cb_out to L1!
// Incremental page addressing (zero inner-loop mul/branch) + noc_async_read_one_packet for 512 B row reads.
#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

constexpr uint32_t ITEMS = get_compile_time_arg_val(0);
constexpr uint32_t H     = get_compile_time_arg_val(1);   // image rows (162)
constexpr uint32_t WB    = get_compile_time_arg_val(2);   // column blocks of 32 per row (9)
constexpr uint32_t NC    = get_compile_time_arg_val(3);
constexpr uint32_t GX    = get_compile_time_arg_val(4);
constexpr uint32_t cb_ip = get_compile_time_arg_val(5);   // probabilities: 8 tiles per chunk (double-buffered 16)
constexpr uint32_t KCH   = get_compile_time_arg_val(6);   // chunks of 32 rows (6)
constexpr auto p_args = TensorAccessorArgs<7>();

constexpr uint32_t PAGE = 4096u;
constexpr uint32_t ROW  = 512u;   // 4 columns x 64 channels x 2 B
constexpr uint32_t TW   = 8u;     // tiles per chunk row
constexpr uint32_t Q    = 8u;     // column groups per block of 32

void kernel_main() {
    const uint32_t ci = get_absolute_logical_y() * GX + get_absolute_logical_x();
    if (ci >= NC || ci >= ITEMS) {
        return;
    }

    const auto p_acc = TensorAccessor(p_args, get_common_arg_val<uint32_t>(0), PAGE);
    const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);

    for (uint32_t item = ci; item < ITEMS; item += NC) {
        const uint32_t n    = item / (WB * Q);
        const uint32_t rem  = item - n * (WB * Q);
        const uint32_t wb   = rem / Q;
        const uint32_t off  = (rem - wb * Q) * ROW;
        uint32_t page       = n * H * WB + wb;

        for (uint32_t k = 0; k < KCH; ++k) {
            cb_reserve_back(cb_ip, TW);
            const uint32_t ip = get_write_ptr(cb_ip);
            const uint32_t h0 = k * 32u;
            const uint32_t valid = (h0 < H) ? ((H - h0 < 32u) ? (H - h0) : 32u) : 0u;

            for (uint32_t hh = 0; hh < valid; ++hh) {
                noc_async_read_one_packet(p_acc.get_noc_addr(page, off), ip + hh * ROW, ROW);
                page += WB;
            }
            for (uint32_t hh = valid; hh < 32u; ++hh) {
                noc_async_read_one_packet(zeros, ip + hh * ROW, ROW);
            }
            noc_async_read_barrier();
            cb_push_back(cb_ip, TW);
        }
    }
}
