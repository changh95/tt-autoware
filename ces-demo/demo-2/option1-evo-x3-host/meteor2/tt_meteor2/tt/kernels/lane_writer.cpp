// SPDX-License-Identifier: Apache-2.0
// lane_argmax (tt/fused.py), writer: per row of the summed fp32 tile, the lowest index of the maximum of its 32
// channels (exact: floats compared as order-preserving integers), written as fp32 to row 0 of the block's tile of the
// TILE [1, 1, 1, NB * 32] output (face 0 / face 1 of row 0 hold cells 0-15 / 16-31; the padding rows are not written).
#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

constexpr uint32_t NB = get_compile_time_arg_val(0);
constexpr uint32_t NC = get_compile_time_arg_val(1);
constexpr uint32_t GX = get_compile_time_arg_val(2);
constexpr uint32_t cb_x = get_compile_time_arg_val(3);
constexpr uint32_t cb_o = get_compile_time_arg_val(4);
constexpr uint32_t cb_hr = get_compile_time_arg_val(5);   // rows 16..31's classes from the reader
constexpr auto o_args = TensorAccessorArgs<6>();
constexpr uint32_t TB32 = 4096;

static inline int32_t okey(int32_t s) { return s < 0 ? (s ^ 0x7FFFFFFF) : s; }

constexpr uint32_t fbits(uint32_t n) {
    if (n == 0) return 0;
    uint32_t e = 0;
    uint32_t m = n;
    while (m >= 2) { m >>= 1; ++e; }
    return ((127 + e) << 23) | ((n - (1u << e)) << (23 - e));
}

void kernel_main() {
    const uint32_t ci = get_absolute_logical_y() * GX + get_absolute_logical_x();
    if (ci >= NC || ci >= NB) {
        return;
    }
    const auto o_acc = TensorAccessor(o_args, get_common_arg_val<uint32_t>(0), TB32);
    uint32_t FB[32];
    for (uint32_t i = 0; i < 32; ++i) {
        FB[i] = fbits(i);
    }
    cb_reserve_back(cb_o, 1);
    const uint32_t ob = get_write_ptr(cb_o);
    volatile tt_l1_ptr uint32_t* O = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ob);
    for (uint32_t b = ci; b < NB; b += NC) {
        cb_wait_front(cb_x, 1);
        // the tile is stable until popped: plain loads (no volatile) let the compiler pipeline them
        const int32_t* __restrict X = reinterpret_cast<const int32_t*>(get_read_ptr(cb_x));
        noc_async_write_barrier();                      // the previous block's row left O
        for (uint32_t r = 0; r < 16; ++r) {       // rows 16..31: the reader
            const int32_t* __restrict p = X + ((r >> 4) * 2) * 256 + (r & 15) * 16;
            int32_t best = okey(p[0]);
            uint32_t bi = 0;
#pragma GCC unroll 16
            for (uint32_t c = 1; c < 16; ++c) {
                const int32_t k = okey(p[c]);
                bi = k > best ? c : bi;
                best = k > best ? k : best;
            }
            const int32_t* __restrict q = p + 256;
#pragma GCC unroll 16
            for (uint32_t c = 0; c < 16; ++c) {
                const int32_t k = okey(q[c]);
                bi = k > best ? 16 + c : bi;
                best = k > best ? k : best;
            }
            O[r] = FB[bi];
        }
        cb_pop_front(cb_x, 1);
        cb_wait_front(cb_hr, 1);
        {
            volatile tt_l1_ptr uint32_t* R = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(cb_hr));
            for (uint32_t r = 0; r < 16; ++r) {
                O[16 + r] = R[r];
            }
        }
        cb_pop_front(cb_hr, 1);
        const uint64_t dst = o_acc.get_noc_addr(b);
        noc_async_write(ob, dst, 64);
        noc_async_write(ob + 64, dst + 1024, 64);
    }
    noc_async_write_barrier();
}
