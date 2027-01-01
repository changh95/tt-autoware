// SPDX-License-Identifier: Apache-2.0
// occ_head_post v2 (Wave 4H-B), writer:
// - PACK_U8 = 1 (z_valid == 16 -> HALF_TILE == 1):
//   * cb_p holds contiguous 2048 B 32x16 fp32 tile (Face 0 = rows 0..15, Face 1 = rows 16..31) -> SINGLE
//     noc_async_write_one_packet per block; pops cb_p in batches of P_BATCH (8) tiles from 2*P_BATCH CB (no wrap).
//   * cb_code holds 512 fp32 words with bit pattern 0x4B000000 | code (byte 0 == exact uint8 code) -> fast unrolled
//     byte gather into double-buffered 4096 B page scratch (cb_cpack), ZERO f32_to_u8()!
//   * Emits ONE page-batched noc_async_write_one_packet per up-to-8 blocks to code DRAM (handles partial first/last
//     pages cleanly across core boundaries with 512 B >= 64 B alignment [BOS-ARCH-001]).
// - PACK_U8 = 0, HALF_TILE = 1 (z_valid <= 16):
//   * Writes Face 0 + 1024 B zero buffer (from 64B-aligned cb_cpack, NOT MEM_ZEROS_BASE which is only 512 B on BH!)
//     + Face 1 (to DRAM Face 2 off=2048) + 1024 B zero buffer (off=3072) -> 100% bit-exact [1, 1, R, 32] TILE output.
// - PACK_U8 = 0, HALF_TILE = 0 (16 < z_valid <= 32):
//   * Writes full 4096 B 32x32 tiles via noc_async_write_one_packet with batched flushes/pops.
#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

constexpr uint32_t NB        = get_compile_time_arg_val(0);
constexpr uint32_t NC        = get_compile_time_arg_val(1);
constexpr uint32_t GX        = get_compile_time_arg_val(2);
constexpr uint32_t PACK_U8   = get_compile_time_arg_val(3);
constexpr uint32_t HALF_TILE = get_compile_time_arg_val(4);
constexpr uint32_t P_BATCH   = get_compile_time_arg_val(5);
constexpr uint32_t cb_code   = get_compile_time_arg_val(6);
constexpr uint32_t cb_p      = get_compile_time_arg_val(7);
constexpr uint32_t cb_cpack  = get_compile_time_arg_val(8);
constexpr auto c_args = TensorAccessorArgs<9>();
constexpr auto p_args = TensorAccessorArgs<c_args.next_compile_time_args_offset()>();

constexpr uint32_t TB32   = 4096u;
constexpr uint32_t TB32_H = 2048u;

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

    if constexpr (PACK_U8) {
        const auto c_acc = TensorAccessor(c_args, get_common_arg_val<uint32_t>(0));
        const auto p_acc = TensorAccessor(p_args, get_common_arg_val<uint32_t>(1));
        cb_reserve_back(cb_cpack, 2);
        const uint32_t cp_base = get_write_ptr(cb_cpack);
        // Each slot is 4160 B so cs0/cs1 are guaranteed 64B-aligned and non-overlapping for 4096 B page buffers.
        const uint32_t cs0 = (cp_base + 63u) & ~63u;
        const uint32_t cs1 = (cp_base + 4160u + 63u) & ~63u;
        uint32_t slot = 0u;
        bool slot_busy[2] = {false, false};
        uint32_t first_sub = b0 & 7u;
        uint32_t count = 0u;
        uint32_t p_inflight = 0u;

        for (uint32_t b = b0; b < b1; ++b) {
            // Issue p write first to overlap 2048 B NOC transfer with code byte-gather on BRISC.
            cb_wait_front(cb_p, p_inflight + 1u);
            const uint32_t pp = get_read_ptr(cb_p) + p_inflight * TB32_H;
            noc_async_write_one_packet(pp, p_acc.get_noc_addr(b >> 1, (b & 1u) * TB32_H), TB32_H);
            ++p_inflight;

            if (slot_busy[slot]) {
                noc_async_writes_flushed();
                slot_busy[0] = false;
                slot_busy[1] = false;
            }

            cb_wait_front(cb_code, 1u);
            const uint32_t sub = b & 7u;
            const uint32_t slot_buf = slot ? cs1 : cs0;
            const uint8_t* __restrict B = reinterpret_cast<const uint8_t*>(get_read_ptr(cb_code));
            uint32_t* __restrict S = reinterpret_cast<uint32_t*>(slot_buf + sub * 512u);
#pragma GCC unroll 4
            for (uint32_t i = 0; i < 128u; ++i) {
                const uint32_t a0 = B[16u * i];
                const uint32_t a1 = B[16u * i + 4u];
                const uint32_t a2 = B[16u * i + 8u];
                const uint32_t a3 = B[16u * i + 12u];
                S[i] = a0 | (a1 << 8) | (a2 << 16) | (a3 << 24);
            }
            cb_pop_front(cb_code, 1u);
            ++count;

            if (sub == 7u || b == b1 - 1u) {
                noc_async_write_one_packet(
                    slot_buf + first_sub * 512u,
                    c_acc.get_noc_addr(b >> 3, first_sub * 512u),
                    count * 512u);
                slot_busy[slot] = true;
                slot ^= 1u;
                first_sub = 0u;
                count = 0u;
            }

            if (p_inflight == P_BATCH || b == b1 - 1u) {
                noc_async_writes_flushed();
                cb_pop_front(cb_p, p_inflight);
                p_inflight = 0u;
                slot_busy[0] = false;
                slot_busy[1] = false;
            }
        }
        noc_async_write_barrier();
        return;
    }

    const auto c_acc = TensorAccessor(c_args, get_common_arg_val<uint32_t>(0), TB32);
    const auto p_acc = TensorAccessor(p_args, get_common_arg_val<uint32_t>(1), TB32);

    if constexpr (HALF_TILE) {
        // 64B-aligned 1024 B zero buffer for Face 1 (off=1024) & Face 3 (off=3072) of 32x32 TILE DRAM output.
        cb_reserve_back(cb_cpack, 1);
        const uint32_t zb = (get_write_ptr(cb_cpack) + 63u) & ~63u;
        volatile tt_l1_ptr uint32_t* zp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(zb);
        for (uint32_t q = 0; q < 256u; ++q) {
            zp[q] = 0u;
        }
        uint32_t inflight = 0u;
        for (uint32_t b = b0; b < b1; ++b) {
            cb_wait_front(cb_code, inflight + 1u);
            cb_wait_front(cb_p, inflight + 1u);
            const uint32_t cp = get_read_ptr(cb_code) + inflight * TB32_H;
            const uint32_t pp = get_read_ptr(cb_p) + inflight * TB32_H;

            noc_async_write_one_packet(cp,          c_acc.get_noc_addr(b, 0u),    1024u);
            noc_async_write_one_packet(zb,          c_acc.get_noc_addr(b, 1024u), 1024u);
            noc_async_write_one_packet(cp + 1024u,  c_acc.get_noc_addr(b, 2048u), 1024u);
            noc_async_write_one_packet(zb,          c_acc.get_noc_addr(b, 3072u), 1024u);

            noc_async_write_one_packet(pp,          p_acc.get_noc_addr(b, 0u),    1024u);
            noc_async_write_one_packet(zb,          p_acc.get_noc_addr(b, 1024u), 1024u);
            noc_async_write_one_packet(pp + 1024u,  p_acc.get_noc_addr(b, 2048u), 1024u);
            noc_async_write_one_packet(zb,          p_acc.get_noc_addr(b, 3072u), 1024u);

            ++inflight;
            if (inflight == P_BATCH || b == b1 - 1u) {
                noc_async_writes_flushed();
                cb_pop_front(cb_code, inflight);
                cb_pop_front(cb_p, inflight);
                inflight = 0u;
            }
        }
        noc_async_write_barrier();
        return;
    }

    uint32_t inflight = 0u;
    for (uint32_t b = b0; b < b1; ++b) {
        cb_wait_front(cb_code, inflight + 1u);
        cb_wait_front(cb_p, inflight + 1u);
        const uint32_t cp = get_read_ptr(cb_code) + inflight * TB32;
        const uint32_t pp = get_read_ptr(cb_p) + inflight * TB32;
        noc_async_write_one_packet(cp, c_acc.get_noc_addr(b), TB32);
        noc_async_write_one_packet(pp, p_acc.get_noc_addr(b), TB32);
        ++inflight;
        if (inflight == P_BATCH || b == b1 - 1u) {
            noc_async_writes_flushed();
            cb_pop_front(cb_code, inflight);
            cb_pop_front(cb_p, inflight);
            inflight = 0u;
        }
    }
    noc_async_write_barrier();
}
