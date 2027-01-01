// SPDX-License-Identifier: Apache-2.0
// gather_add (tt/fused.py), reader: per block of 32 output rows (strided over the cores) the block's 32 source row
// indices (uint32 ROW_MAJOR [NB, 32]), the 32 rows of x (bf16 ROW_MAJOR [R, C], C * 2 bytes each) into a [32 x C]
// row-major staging block, and (HAS_Z) the block's C / 32 tiles of z (bf16 TILE [NB * 32, C]); with HAS_MM the block's
// ZT tiles of h instead (z = h W + b on the compute core).
#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

constexpr uint32_t NB = get_compile_time_arg_val(0);
constexpr uint32_t C = get_compile_time_arg_val(1);       // channels of x / z (the TILE width is CP)
constexpr uint32_t NC = get_compile_time_arg_val(2);
constexpr uint32_t GX = get_compile_time_arg_val(3);
constexpr uint32_t cb_rm = get_compile_time_arg_val(4);
constexpr uint32_t cb_z = get_compile_time_arg_val(5);
constexpr uint32_t cb_s = get_compile_time_arg_val(6);
constexpr uint32_t HAS_Z = get_compile_time_arg_val(7);
constexpr uint32_t CP = get_compile_time_arg_val(8);      // C rounded up to 32
constexpr uint32_t HAS_MM = get_compile_time_arg_val(9);  // z = h W + b: the ZT tiles of h are read instead of z
constexpr uint32_t ZT = get_compile_time_arg_val(10);     // tiles of z (or h) per block
constexpr uint32_t WT = get_compile_time_arg_val(11);
constexpr uint32_t cb_w = get_compile_time_arg_val(12);
constexpr uint32_t cb_one = get_compile_time_arg_val(13);
constexpr auto x_args = TensorAccessorArgs<14>();
constexpr auto i_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
constexpr auto z_args = TensorAccessorArgs<i_args.next_compile_time_args_offset()>();
constexpr auto w_args = TensorAccessorArgs<z_args.next_compile_time_args_offset()>();
constexpr uint32_t ROWB = C * 2;                          // an x row
constexpr uint32_t RSTR = CP * 2;                         // a staging row (the tile width)
constexpr uint32_t TW = CP / 32;
constexpr uint32_t TB16 = 2048;

void kernel_main() {
    const uint32_t ci = get_absolute_logical_y() * GX + get_absolute_logical_x();
    if (ci >= NC || ci >= NB) {
        return;
    }
    const auto x_acc = TensorAccessor(x_args, get_common_arg_val<uint32_t>(0), ROWB);
    const auto i_acc = TensorAccessor(i_args, get_common_arg_val<uint32_t>(1), 128);
    const auto z_acc = TensorAccessor(z_args, get_common_arg_val<uint32_t>(2), TB16);
    if constexpr (HAS_MM) {          // weights (every core: start at its own page) and the ones tile (column 0)
        const auto w_acc = TensorAccessor(w_args, get_common_arg_val<uint32_t>(3), TB16);
        cb_reserve_back(cb_w, WT);
        const uint32_t wb = get_write_ptr(cb_w);
        for (uint32_t i = 0; i < WT; ++i) {
            const uint32_t t = (i + ci) % WT;
            noc_async_read(w_acc.get_noc_addr(t), wb + t * TB16, TB16);
        }
        cb_reserve_back(cb_one, 1);
        volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_one));
        for (uint32_t q = 0; q < TB16 / 4; ++q) {
            p[q] = 0;
        }
        for (uint32_t r = 0; r < 16; ++r) {
            p[r * 8] = 0x3F80;
            p[(1024 + r * 32) / 4] = 0x3F80;
        }
        noc_async_read_barrier();
        cb_push_back(cb_w, WT);
        cb_push_back(cb_one, 1);
    }
    cb_reserve_back(cb_s, 1);
    const uint32_t s_idx = get_write_ptr(cb_s);
    volatile tt_l1_ptr uint32_t* IDX = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(s_idx);
    if constexpr (C != CP) {          // the channel padding of both staging buffers stays zero (rows write C only)
        cb_reserve_back(cb_rm, 2 * TW);
        const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
        const uint32_t base = get_write_ptr(cb_rm);
        for (uint32_t o = 0; o < 2 * TW * TB16; o += MEM_ZEROS_SIZE) {
            noc_async_read(zeros, base + o, MEM_ZEROS_SIZE);
        }
        noc_async_read_barrier();
    }
    for (uint32_t b = ci; b < NB; b += NC) {
        noc_async_read(i_acc.get_noc_addr(b), s_idx, 128);
        noc_async_read_barrier();
        cb_reserve_back(cb_rm, TW);
        const uint32_t x0 = get_write_ptr(cb_rm);
        for (uint32_t r = 0; r < 32; ++r) {
            noc_async_read(x_acc.get_noc_addr(IDX[r]), x0 + r * RSTR, ROWB);
        }
        if constexpr (HAS_Z) {
            cb_reserve_back(cb_z, ZT);
            const uint32_t z0 = get_write_ptr(cb_z);
            for (uint32_t j = 0; j < ZT; ++j) {
                noc_async_read(z_acc.get_noc_addr(b * ZT + j), z0 + j * TB16, TB16);
            }
        }
        noc_async_read_barrier();
        cb_push_back(cb_rm, TW);
        if constexpr (HAS_Z) {
            cb_push_back(cb_z, ZT);
        }
    }
}
