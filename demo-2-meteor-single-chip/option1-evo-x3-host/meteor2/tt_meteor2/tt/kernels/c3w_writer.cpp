// SPDX-License-Identifier: Apache-2.0
// conv3x3 (tt/fused.py) for an even width W that is not a multiple of 32, writer: per output row of a segment and per
// block of CT_ output channel tiles, each output tile (pixels x = 32 j .. 32 j + 31 of row y) to its flat pixels
// (n H + y) W + x, x < W, of the bf16 TILE [N H W, Cout] map: rows s .. 31 of one stored tile and rows 0 .. s - 1 of
// the next (s even: source and destination rows sit at the same address mod 64), in runs that stay inside a face.
// The neighbouring rows of those stored tiles belong to other output tiles (other cores): only the tile's own rows
// are written.
#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

constexpr uint32_t U = get_compile_time_arg_val(0);
constexpr uint32_t NC = get_compile_time_arg_val(1);
constexpr uint32_t GX = get_compile_time_arg_val(2);
constexpr uint32_t H = get_compile_time_arg_val(3);
constexpr uint32_t CT = get_compile_time_arg_val(4);
constexpr uint32_t CO = get_compile_time_arg_val(5);
constexpr uint32_t cb_out = get_compile_time_arg_val(6);
constexpr uint32_t RT = get_compile_time_arg_val(7);
constexpr uint32_t CT_ = get_compile_time_arg_val(8);
constexpr uint32_t W = get_compile_time_arg_val(9);
constexpr auto o_args = TensorAccessorArgs<10>();

constexpr uint32_t NB = CO / CT_;
constexpr uint32_t G = CT / RT;

FORCE_INLINE uint32_t row_off(uint32_t a) { return ((a >> 4) << 10) + ((a & 15) << 5); }

// rows a .. a + n - 1 of the L1 tile src -> rows d .. d + n - 1 of a stored tile (page); runs inside one face of both
template <typename Acc>
FORCE_INLINE void rows_wr(const Acc& acc, uint32_t src, uint32_t a, uint32_t page, uint32_t d, uint32_t n) {
    while (n) {
        uint32_t run = n;
        const uint32_t ra = 16 - (a & 15);
        const uint32_t rd = 16 - (d & 15);
        if (run > ra) {
            run = ra;
        }
        if (run > rd) {
            run = rd;
        }
        const uint32_t so = row_off(a);
        const uint32_t dof = row_off(d);
        noc_async_write(src + so, acc.get_noc_addr(page, dof), run * 32);
        noc_async_write(src + so + 512, acc.get_noc_addr(page, dof + 512), run * 32);
        a += run;
        d += run;
        n -= run;
    }
}

void kernel_main() {
    const uint32_t ci = get_absolute_logical_y() * GX + get_absolute_logical_x();
    if (ci >= NC) {
        return;
    }
    const auto o_acc = TensorAccessor(o_args, get_common_arg_val<uint32_t>(0), 2048);
    const uint32_t u0 = ci * U / NC;
    const uint32_t u1 = (ci + 1) * U / NC;
    for (uint32_t u = u0; u < u1; ++u) {
        const uint32_t seg = u / H;
        const uint32_t y = u % H;
        const uint32_t n = seg / G;
        const uint32_t g = seg % G;
        for (uint32_t nb = 0; nb < NB; ++nb) {
            cb_wait_front(cb_out, RT * CT_);
            const uint32_t rb = get_read_ptr(cb_out);
            for (uint32_t r = 0; r < RT; ++r) {
                const uint32_t j = g * RT + r;
                const uint32_t nv = W - 32 * j < 32 ? W - 32 * j : 32;     // pixels of the tile inside the row
                const uint32_t q = (n * H + y) * W + 32 * j;
                const uint32_t t0 = q >> 5;
                const uint32_t s = q & 31;
                const uint32_t n0 = nv < 32 - s ? nv : 32 - s;
                for (uint32_t c = 0; c < CT_; ++c) {
                    const uint32_t cc = nb * CT_ + c;
                    const uint32_t src = rb + (r * CT_ + c) * 2048;
                    rows_wr(o_acc, src, 0, t0 * CO + cc, s, n0);
                    if (nv > n0) {
                        rows_wr(o_acc, src, n0, (t0 + 1) * CO + cc, 0, nv - n0);
                    }
                }
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_out, RT * CT_);
        }
    }
    noc_async_write_barrier();
}
