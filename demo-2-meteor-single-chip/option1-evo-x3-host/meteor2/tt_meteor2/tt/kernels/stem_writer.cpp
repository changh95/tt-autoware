// SPDX-License-Identifier: Apache-2.0
// stem (tt/fused.py), writer: per pool row of a segment the two output tiles (channel halves) to the bf16 TILE
// [N * OH * OW, 64] map: tile row (n OH + i) CT + cj, page = tile row * 2 + h.
#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

constexpr uint32_t U = get_compile_time_arg_val(0);
constexpr uint32_t NC = get_compile_time_arg_val(1);
constexpr uint32_t GX = get_compile_time_arg_val(2);
constexpr uint32_t OH = get_compile_time_arg_val(3);
constexpr uint32_t CT = get_compile_time_arg_val(4);
constexpr uint32_t cb_out = get_compile_time_arg_val(5);
constexpr auto o_args = TensorAccessorArgs<6>();

void kernel_main() {
    const uint32_t ci = get_absolute_logical_y() * GX + get_absolute_logical_x();
    if (ci >= NC) {
        return;
    }
    const auto o_acc = TensorAccessor(o_args, get_common_arg_val<uint32_t>(0), 2048);
    const uint32_t u0 = ci * U / NC;
    const uint32_t u1 = (ci + 1) * U / NC;
    for (uint32_t u = u0; u < u1; ++u) {
        const uint32_t seg = u / OH;
        const uint32_t i = u % OH;
        const uint32_t n = seg / CT;
        const uint32_t cj = seg % CT;
        const uint32_t tr = (n * OH + i) * CT + cj;
        cb_wait_front(cb_out, 2);
        const uint32_t rp = get_read_ptr(cb_out);
        noc_async_write(rp, o_acc.get_noc_addr(tr * 2u), 2048);
        noc_async_write(rp + 2048u, o_acc.get_noc_addr(tr * 2u + 1u), 2048);
        noc_async_writes_flushed();
        cb_pop_front(cb_out, 2);
    }
    noc_async_write_barrier();
}
