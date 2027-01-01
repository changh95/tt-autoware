// SPDX-License-Identifier: Apache-2.0
// occ_head_post v2 (Wave 4H-B), reader:
// - Loads WT = (CI + 1) * K weight tiles (fp32 or bf16) once into cb_w in core-staggered order:
//   * HALF_TILE = 1 (z_valid <= 16): reads ONLY Face 0 (off=0) + Face 2 (off=2*W_FACE_B) from each 32x32 DRAM
//     weight tile into contiguous 32x16 L1 tiles (2048 B fp32 / 1024 B bf16) via noc_async_read_one_packet.
//   * HALF_TILE = 0 (16 < z_valid <= 32): reads full 32x32 DRAM weight tiles via noc_async_read_one_packet.
// - Initializes RT strided ones tiles in cb_one on NCRISC overlapped with in-flight weight DRAM reads.
// - Streams batches of up to RT blocks (cur_rt * CI bf16 tiles) of x into deep multi-buffered cb_x via
//   noc_async_read_one_packet so NCRISC prefetches ahead of TRISC Stage 1 / Stage 2 switches.
#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

constexpr uint32_t NB        = get_compile_time_arg_val(0);
constexpr uint32_t CI        = get_compile_time_arg_val(1);
constexpr uint32_t WT        = get_compile_time_arg_val(2);
constexpr uint32_t NC        = get_compile_time_arg_val(3);
constexpr uint32_t GX        = get_compile_time_arg_val(4);
constexpr uint32_t RT        = get_compile_time_arg_val(5);
constexpr uint32_t HALF_TILE = get_compile_time_arg_val(6);
constexpr uint32_t W_BF16    = get_compile_time_arg_val(7);
constexpr uint32_t cb_x      = get_compile_time_arg_val(8);
constexpr uint32_t cb_w      = get_compile_time_arg_val(9);
constexpr uint32_t cb_one    = get_compile_time_arg_val(10);
constexpr auto x_args = TensorAccessorArgs<11>();
constexpr auto w_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();

constexpr uint32_t TB16      = 2048u;
constexpr uint32_t TB32      = 4096u;
constexpr uint32_t W_DRAM_TB = W_BF16 ? TB16 : TB32;
constexpr uint32_t W_FACE_B  = W_BF16 ? 512u : 1024u;
constexpr uint32_t W_CB_TB   = HALF_TILE ? (2u * W_FACE_B) : W_DRAM_TB;
constexpr uint32_t ONE_BLK   = (RT - 1u) * CI + 1u;

void kernel_main() {
    const uint32_t ci = get_absolute_logical_y() * GX + get_absolute_logical_x();
    if (ci >= NC) {
        return;
    }
    const uint32_t b0 = ci * NB / NC;
    const uint32_t b1 = (ci + 1u) * NB / NC;
    if (b0 >= b1) {
        return;
    }

    const auto x_acc = TensorAccessor(x_args, get_common_arg_val<uint32_t>(0), TB16);
    const auto w_acc = TensorAccessor(w_args, get_common_arg_val<uint32_t>(1), W_DRAM_TB);

    cb_reserve_back(cb_w, WT);
    const uint32_t wb = get_write_ptr(cb_w);
    for (uint32_t i = 0; i < WT; ++i) {
        const uint32_t t = (i + ci) % WT;
        if constexpr (HALF_TILE) {
            // 32x16 weight tile in L1: Face 0 (rows 0..15, cols 0..15) + Face 2 (rows 16..31, cols 0..15)
            noc_async_read_one_packet(w_acc.get_noc_addr(t, 0u), wb + t * W_CB_TB, W_FACE_B);
            noc_async_read_one_packet(w_acc.get_noc_addr(t, 2u * W_FACE_B), wb + t * W_CB_TB + W_FACE_B, W_FACE_B);
        } else {
            noc_async_read_one_packet(w_acc.get_noc_addr(t), wb + t * W_CB_TB, W_DRAM_TB);
        }
    }

    // Overlap cb_one L1 init with in-flight weight DRAM reads
    cb_reserve_back(cb_one, ONE_BLK);
    const uint32_t ob = get_write_ptr(cb_one);
    for (uint32_t r = 0; r < RT; ++r) {
        volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ob + r * CI * TB16);
        for (uint32_t q = 0; q < TB16 / 4u; ++q) {
            p[q] = 0u;
        }
        for (uint32_t row = 0; row < 16u; ++row) {
            p[row * 8u] = 0x3F80u;
            p[256u + row * 8u] = 0x3F80u;
        }
    }

    noc_async_read_barrier();
    cb_push_back(cb_w, WT);
    cb_push_back(cb_one, ONE_BLK);

    uint32_t x_tile = b0 * CI;
    for (uint32_t b = b0; b < b1; b += RT) {
        const uint32_t cur_rt = (b + RT <= b1) ? RT : (b1 - b);
        const uint32_t nt = cur_rt * CI;
        cb_reserve_back(cb_x, nt);
        const uint32_t dst = get_write_ptr(cb_x);
        for (uint32_t t = 0; t < nt; ++t) {
            noc_async_read_one_packet(x_acc.get_noc_addr(x_tile + t), dst + t * TB16, TB16);
        }
        x_tile += nt;
        noc_async_read_barrier();
        cb_push_back(cb_x, nt);
    }
}
