// SPDX-License-Identifier: Apache-2.0
// lane_head (tt/fused.py), writer (BRISC): g outer, y in [ya, yb) inner; reads precomputed SFPU argmax from
// column 0 of Face 0 & Face 2 of each cb_out tile (1 load/pixel, zero scalar argmax), packs into a contiguous L1
// row buffer, and after all G groups streams 64B-aligned chunks to DRAM:
// - PACK_U8 = 0: row 0 of [1, 1, 1, H * W] fp32 TILE output (cb_out col 0 holds exact IEEE fp32 0.0f..15.0f).
// - PACK_U8 = 1: packed uint8 rows (stride STRIDE_B = ceil(W/64)*64 B) into [1, 1, pages, 1024] fp32 ROW_MAJOR output
//   (cb_out col 0 holds 0x4B000000 | argmax -> little-endian byte 0 is exact uint8 argmax!).
#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

constexpr uint32_t RB = get_compile_time_arg_val(0);
constexpr uint32_t NC = get_compile_time_arg_val(1);
constexpr uint32_t GX = get_compile_time_arg_val(2);
constexpr uint32_t H = get_compile_time_arg_val(3);
constexpr uint32_t W = get_compile_time_arg_val(4);
constexpr uint32_t CT = get_compile_time_arg_val(5);
constexpr uint32_t RT = get_compile_time_arg_val(6);
constexpr uint32_t C_VALID = get_compile_time_arg_val(7);
constexpr uint32_t cb_out = get_compile_time_arg_val(8);
constexpr uint32_t cb_o = get_compile_time_arg_val(9);
constexpr uint32_t PACK_U8 = get_compile_time_arg_val(10);
constexpr auto o_args = TensorAccessorArgs<11>();

constexpr uint32_t TB32 = 4096;
constexpr uint32_t TB32_H = 2048;  // 32x16 fp32 output tile in cb_out: Face 0 (+0) = rows 0..15, Face 1 (+1024) = rows 16..31
constexpr uint32_t G = CT / RT;
constexpr uint32_t STRIDE_B = ((W + 63u) / 64u) * 64u;
static_assert(C_VALID >= 1 && C_VALID <= 16, "C_VALID fits inside face 0 / face 1");

void kernel_main() {
    const uint32_t ci = get_absolute_logical_y() * GX + get_absolute_logical_x();
    if (ci >= NC) {
        return;
    }
    const uint32_t b0 = ci * RB / NC;
    const uint32_t b1 = (ci + 1) * RB / NC;
    if (b0 >= b1) {
        return;
    }
    cb_reserve_back(cb_o, 1);
    const uint32_t ob_base = (get_write_ptr(cb_o) + 63) & ~63u;
    const uint32_t ya = b0 * 4;
    const uint32_t yb = b1 * 4;
    const uint32_t nrows = yb - ya;

    if constexpr (PACK_U8) {
        const auto o_acc = TensorAccessor(o_args, get_common_arg_val<uint32_t>(0));
        uint8_t* __restrict O8 = reinterpret_cast<uint8_t*>(ob_base);
        const uint32_t total_b = nrows * STRIDE_B;
        if constexpr (STRIDE_B > W) {
            for (uint32_t dy = 0; dy < nrows; ++dy) {
                uint8_t* __restrict pad = O8 + dy * STRIDE_B + W;
                for (uint32_t p = 0; p < STRIDE_B - W; ++p) {
                    pad[p] = 0;
                }
            }
        }
        for (uint32_t g = 0; g < G; ++g) {
            for (uint32_t dy = 0; dy < nrows; ++dy) {
                cb_wait_front(cb_out, RT);
                const uint32_t xbase = get_read_ptr(cb_out);
                uint8_t* __restrict row_out = O8 + dy * STRIDE_B + g * RT * 32;
                for (uint32_t r = 0; r < RT; ++r) {
                    const uint32_t j = g * RT + r;
                    const uint32_t nv = W - 32 * j < 32 ? W - 32 * j : 32;
                    const uint8_t* __restrict p0 = reinterpret_cast<const uint8_t*>(xbase + r * TB32_H);
                    if (nv == 32) {
                        uint32_t* __restrict d32 = reinterpret_cast<uint32_t*>(row_out + r * 32);
                        #pragma GCC unroll 4
                        for (uint32_t q = 0; q < 4; ++q) {
                            d32[q] = (uint32_t)p0[0] | ((uint32_t)p0[64] << 8)
                                   | ((uint32_t)p0[128] << 16) | ((uint32_t)p0[192] << 24);
                            p0 += 256;
                        }
                        const uint8_t* __restrict p1 = reinterpret_cast<const uint8_t*>(xbase + r * TB32_H + 1024);
                        #pragma GCC unroll 4
                        for (uint32_t q = 4; q < 8; ++q) {
                            d32[q] = (uint32_t)p1[0] | ((uint32_t)p1[64] << 8)
                                   | ((uint32_t)p1[128] << 16) | ((uint32_t)p1[192] << 24);
                            p1 += 256;
                        }
                    } else {
                        uint8_t* __restrict dst = row_out + r * 32;
                        const uint32_t n0 = nv < 16 ? nv : 16;
                        for (uint32_t i = 0; i < n0; ++i) {
                            dst[i] = p0[i * 64];
                        }
                        if (nv > 16) {
                            const uint8_t* __restrict p1 = reinterpret_cast<const uint8_t*>(xbase + r * TB32_H + 1024);
                            for (uint32_t i = 16; i < nv; ++i) {
                                dst[i] = p1[(i - 16) * 64];
                            }
                        }
                    }
                }
                cb_pop_front(cb_out, RT);
            }
        }
        uint32_t byte_off = ya * STRIDE_B;
        uint32_t src_off = 0;
        while (src_off < total_b) {
            const uint32_t page = byte_off >> 12;
            const uint32_t poff = byte_off & 4095u;
            uint32_t chunk = total_b - src_off;
            if (chunk > 4096u - poff) {
                chunk = 4096u - poff;
            }
            noc_async_write(ob_base + src_off, o_acc.get_noc_addr(page, poff), chunk);
            src_off += chunk;
            byte_off += chunk;
        }
        noc_async_write_barrier();
        return;
    }

    const auto o_acc = TensorAccessor(o_args, get_common_arg_val<uint32_t>(0), TB32);
    uint32_t* __restrict O = reinterpret_cast<uint32_t*>(ob_base);
    for (uint32_t g = 0; g < G; ++g) {
        for (uint32_t dy = 0; dy < nrows; ++dy) {
            cb_wait_front(cb_out, RT);
            const uint32_t xbase = get_read_ptr(cb_out);
            uint32_t* __restrict row_out = O + dy * W + g * RT * 32;
            for (uint32_t r = 0; r < RT; ++r) {
                const uint32_t j = g * RT + r;
                const uint32_t nv = W - 32 * j < 32 ? W - 32 * j : 32;
                const uint32_t* __restrict p0 = reinterpret_cast<const uint32_t*>(xbase + r * TB32_H);
                uint32_t* __restrict dst = row_out + r * 32;
                const uint32_t n0 = nv < 16 ? nv : 16;
                for (uint32_t i = 0; i < n0; ++i) {
                    dst[i] = p0[i * 16];
                }
                if (nv > 16) {
                    const uint32_t* __restrict p1 = reinterpret_cast<const uint32_t*>(xbase + r * TB32_H + 1024);
                    for (uint32_t i = 16; i < nv; ++i) {
                        dst[i] = p1[(i - 16) * 16];
                    }
                }
            }
            cb_pop_front(cb_out, RT);
        }
    }
    const uint32_t chunk0 = (ya * W) >> 4;
    const uint32_t nchunks = (nrows * W) >> 4;
    for (uint32_t c = 0; c < nchunks; ++c) {
        const uint32_t ch = chunk0 + c;
        const uint32_t ot = ch >> 1;
        const uint32_t off = (ch & 1) ? 1024 : 0;
        noc_async_write(ob_base + c * 64, o_acc.get_noc_addr(ot, off), 64);
    }
    noc_async_write_barrier();
}
