// SPDX-License-Identifier: Apache-2.0
// occ_post (tt/fused.py), writer: block b's code and 1 - p(free) tiles (fp32 TILE [1, 1, NB * 32, 32] each).
#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

constexpr uint32_t NB = get_compile_time_arg_val(0);
constexpr uint32_t NC = get_compile_time_arg_val(1);
constexpr uint32_t GX = get_compile_time_arg_val(2);
constexpr uint32_t cb_code = get_compile_time_arg_val(3);
constexpr uint32_t cb_p = get_compile_time_arg_val(4);
constexpr auto c_args = TensorAccessorArgs<5>();
constexpr auto p_args = TensorAccessorArgs<c_args.next_compile_time_args_offset()>();
constexpr uint32_t TB32 = 4096;

void kernel_main() {
    const uint32_t ci = get_absolute_logical_y() * GX + get_absolute_logical_x();
    if (ci >= NC || ci >= NB) {
        return;
    }
    const auto c_acc = TensorAccessor(c_args, get_common_arg_val<uint32_t>(0), TB32);
    const auto p_acc = TensorAccessor(p_args, get_common_arg_val<uint32_t>(1), TB32);
    for (uint32_t b = ci; b < NB; b += NC) {
        cb_wait_front(cb_code, 1);
        cb_wait_front(cb_p, 1);
        noc_async_write(get_read_ptr(cb_code), c_acc.get_noc_addr(b), TB32);
        noc_async_write(get_read_ptr(cb_p), p_acc.get_noc_addr(b), TB32);
        noc_async_write_barrier();
        cb_pop_front(cb_code, 1);
        cb_pop_front(cb_p, 1);
    }
}
