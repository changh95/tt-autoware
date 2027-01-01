// SPDX-License-Identifier: Apache-2.0
// lane_argmax (tt/fused.py), reader (also the argmax of rows 16..31 of each summed tile, one block behind): block b's tile of each of the two fp32 logit maps (TILE [1, 1, NB * 32, 32]).
#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

constexpr uint32_t NB = get_compile_time_arg_val(0);
constexpr uint32_t NC = get_compile_time_arg_val(1);
constexpr uint32_t GX = get_compile_time_arg_val(2);
constexpr uint32_t cb_a = get_compile_time_arg_val(3);
constexpr uint32_t cb_b = get_compile_time_arg_val(4);
constexpr uint32_t cb_x2 = get_compile_time_arg_val(5);   // the summed tile (compute -> reader)
constexpr uint32_t cb_hr = get_compile_time_arg_val(6);   // rows 16..31's classes (reader -> writer), 16 fp32
constexpr auto a_args = TensorAccessorArgs<7>();
constexpr auto b_args = TensorAccessorArgs<a_args.next_compile_time_args_offset()>();
constexpr uint32_t TB32 = 4096;

static inline int32_t okey(int32_t s) { return s < 0 ? (s ^ 0x7FFFFFFF) : s; }

constexpr uint32_t fbits(uint32_t n) {
    if (n == 0) return 0;
    uint32_t e = 0;
    uint32_t m = n;
    while (m >= 2) { m >>= 1; ++e; }
    return ((127 + e) << 23) | ((n - (1u << e)) << (23 - e));
}

// rows 16..31 of the summed tile (face 2 / face 3): the lowest index of the maximum, exact (see lane_writer.cpp)
FORCE_INLINE void half_argmax(const uint32_t* FB) {
    cb_wait_front(cb_x2, 1);
    cb_reserve_back(cb_hr, 1);
    const int32_t* __restrict X = reinterpret_cast<const int32_t*>(get_read_ptr(cb_x2));
    volatile tt_l1_ptr uint32_t* O = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_hr));
    for (uint32_t r = 16; r < 32; ++r) {
        const int32_t* __restrict p = X + 2 * 256 + (r & 15) * 16;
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
        O[r - 16] = FB[bi];
    }
    cb_pop_front(cb_x2, 1);
    cb_push_back(cb_hr, 1);
}

void kernel_main() {
    const uint32_t ci = get_absolute_logical_y() * GX + get_absolute_logical_x();
    if (ci >= NC || ci >= NB) {
        return;
    }
    const auto a_acc = TensorAccessor(a_args, get_common_arg_val<uint32_t>(0), TB32);
    const auto b_acc = TensorAccessor(b_args, get_common_arg_val<uint32_t>(1), TB32);
    uint32_t FB[32];
    for (uint32_t i = 0; i < 32; ++i) {
        FB[i] = fbits(i);
    }
    bool pending = false;                     // a summed tile whose rows 16..31 are still due
    for (uint32_t b = ci; b < NB; b += NC) {
        cb_reserve_back(cb_a, 1);
        cb_reserve_back(cb_b, 1);
        noc_async_read(a_acc.get_noc_addr(b), get_write_ptr(cb_a), TB32);
        noc_async_read(b_acc.get_noc_addr(b), get_write_ptr(cb_b), TB32);
        noc_async_read_barrier();
        cb_push_back(cb_a, 1);
        cb_push_back(cb_b, 1);
        if (pending) {
            half_argmax(FB);
        }
        pending = true;
    }
    if (pending) {
        half_argmax(FB);
    }
}
