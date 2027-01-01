// SPDX-License-Identifier: Apache-2.0
// gather_add (tt/fused.py), writer: block b's C / 32 output tiles (bf16 TILE [1, 1, NB * 32, C], tiles b * TW + j).
#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

constexpr uint32_t NB = get_compile_time_arg_val(0);
constexpr uint32_t TW = get_compile_time_arg_val(1);
constexpr uint32_t NC = get_compile_time_arg_val(2);
constexpr uint32_t GX = get_compile_time_arg_val(3);
constexpr uint32_t cb_out = get_compile_time_arg_val(4);
constexpr auto o_args = TensorAccessorArgs<5>();
constexpr uint32_t TB16 = 2048;

void kernel_main() {
    const uint32_t ci = get_absolute_logical_y() * GX + get_absolute_logical_x();
    if (ci >= NC || ci >= NB) {
        return;
    }
    const auto o_acc = TensorAccessor(o_args, get_common_arg_val<uint32_t>(0), TB16);
    for (uint32_t b = ci; b < NB; b += NC) {
        cb_wait_front(cb_out, TW);
        const uint32_t src = get_read_ptr(cb_out);
        for (uint32_t j = 0; j < TW; ++j) {
            noc_async_write(src + j * TB16, o_acc.get_noc_addr(b * TW + j), TB16);
        }
        noc_async_write_barrier();
        cb_pop_front(cb_out, TW);
    }
}
