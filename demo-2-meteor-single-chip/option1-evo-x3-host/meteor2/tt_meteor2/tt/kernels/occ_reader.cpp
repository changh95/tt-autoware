// SPDX-License-Identifier: Apache-2.0
// occ_post (tt/fused.py), reader: per block of 32 cells (strided over the cores) the block's K class tiles of the
// slab-laid fp32 occupancy logits (TILE [1, 1, NB * 32, K * 32]: tiles b * K + c).
#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

constexpr uint32_t NB = get_compile_time_arg_val(0);
constexpr uint32_t K = get_compile_time_arg_val(1);
constexpr uint32_t NC = get_compile_time_arg_val(2);
constexpr uint32_t GX = get_compile_time_arg_val(3);
constexpr uint32_t cb_in = get_compile_time_arg_val(4);
constexpr auto x_args = TensorAccessorArgs<5>();
constexpr uint32_t TB32 = 4096;

void kernel_main() {
    const uint32_t ci = get_absolute_logical_y() * GX + get_absolute_logical_x();
    if (ci >= NC || ci >= NB) {
        return;
    }
    const auto x_acc = TensorAccessor(x_args, get_common_arg_val<uint32_t>(0), TB32);
    for (uint32_t b = ci; b < NB; b += NC) {
        cb_reserve_back(cb_in, K);
        const uint32_t dst = get_write_ptr(cb_in);
        for (uint32_t c = 0; c < K; ++c) {
            noc_async_read(x_acc.get_noc_addr(b * K + c), dst + c * TB32, TB32);
        }
        noc_async_read_barrier();
        cb_push_back(cb_in, K);
    }
}
