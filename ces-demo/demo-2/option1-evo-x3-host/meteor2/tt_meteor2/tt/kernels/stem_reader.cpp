// SPDX-License-Identifier: Apache-2.0
// stem (tt/fused.py), reader: the 72 weight tiles once, then per input row Y of each (camera, column tile) segment
// the row's pixel span from DRAM (ROW_MAJOR [N * H, W * 12], one page per image row; either uint8 [U8=1] or bf16
// [U8=0]) into a 64 B aligned scratch half (the next row prefetched while this one is staged):
//   - U8=0 (bf16):  [32 x 96] bf16  (3 tiles, RS=192 B): slots 0..3 = [1, mask, 0, 0], slots 4..75 = 6 pixels
//     (144 B local NOC one-packet read, src and dst both 8 mod 16), slots 76..95 = 0.
//   - U8=1 (uint8): [32 x 96] uint8 (3 tiles, RS=96 B):  slots 0..3 = [1, mask, 0, 0], slots 4..75 = 6 pixels
//     (72 B local NOC one-packet read, dst 4 mod 16; even r reads sc directly [4 mod 16], odd r reads sc_shift+8
//     [12+8 = 4 mod 16]), slots 76..95 = 0.
#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

constexpr uint32_t U = get_compile_time_arg_val(0);       // work units (camera, column tile, pool row)
constexpr uint32_t NC = get_compile_time_arg_val(1);
constexpr uint32_t GX = get_compile_time_arg_val(2);
constexpr uint32_t H = get_compile_time_arg_val(3);       // input rows per camera
constexpr uint32_t W = get_compile_time_arg_val(4);       // input pixels per row
constexpr uint32_t OH = get_compile_time_arg_val(5);      // pool rows per camera
constexpr uint32_t CT = get_compile_time_arg_val(6);      // pool column tiles per row
constexpr uint32_t cb_w = get_compile_time_arg_val(7);
constexpr uint32_t cb_rm = get_compile_time_arg_val(8);
constexpr uint32_t cb_x = get_compile_time_arg_val(9);
constexpr uint32_t WT = get_compile_time_arg_val(10);     // weight tiles
constexpr uint32_t U8 = get_compile_time_arg_val(11);     // 1 = uint8 input -> uint8 cb_rm (3 tiles), 0 = bf16 (3 tiles)
constexpr uint32_t RM_RING = get_compile_time_arg_val(12); // rows in cb_rm ring
constexpr auto x_args = TensorAccessorArgs<13>();
constexpr auto w_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();

constexpr uint32_t PB = U8 ? 12u : 24u;           // bytes per input pixel
constexpr uint32_t RM_TILES = 3u;                 // tiles per staged row in cb_rm
constexpr uint32_t RS = U8 ? 96u : 192u;          // staging row stride in bytes (96 B for U8, 192 B for bf16)
constexpr uint32_t BLK = 32u * RS;                // one staged row block in bytes
constexpr uint32_t XS = 2048u;                    // one scratch slot (64 B aligned)
constexpr uint32_t ONE = 0x3F80u;                 // bf16 1.0

struct Row {          // one input row of one segment
    uint32_t page;    // DRAM page (camera row)
    uint32_t a0;      // aligned byte offset of the span in the page
    uint32_t len;     // aligned span length
    uint32_t cj;
};

void kernel_main() {
    const uint32_t ci = get_absolute_logical_y() * GX + get_absolute_logical_x();
    if (ci >= NC) {
        return;
    }
    const auto x_acc = TensorAccessor(x_args, get_common_arg_val<uint32_t>(0));   // the args' aligned page size
    const auto w_acc = TensorAccessor(w_args, get_common_arg_val<uint32_t>(1), 2048);

    // weights (resident for the whole program)
    cb_reserve_back(cb_w, WT);
    const uint32_t wb = get_write_ptr(cb_w);
    for (uint32_t i = 0; i < WT; ++i) {         // every core reads all weights: start at its own page (bank)
        const uint32_t t = (i + ci) % WT;
        noc_async_read(w_acc.get_noc_addr(t), wb + t * 2048, 2048);
    }

    // Initialize constant slots of all RM_RING staging blocks in cb_rm once
    cb_reserve_back(cb_rm, RM_RING * RM_TILES);
    const uint32_t rm0 = get_write_ptr(cb_rm);
    if constexpr (U8) {
        for (uint32_t b = 0; b < RM_RING; ++b) {
            for (uint32_t r = 0; r < 32; ++r) {
                volatile tt_l1_ptr uint32_t* p =
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rm0 + b * BLK + r * RS);
                p[0] = 0x00000001u;             // cols 0..3: [1, 0, 0, 0]
                for (uint32_t q = 19; q < 24; ++q) {
                    p[q] = 0;                   // cols 76..95 = 0 (bytes 76..95)
                }
            }
        }
    } else {
        for (uint32_t b = 0; b < RM_RING; ++b) {
            for (uint32_t r = 0; r < 32; ++r) {
                volatile tt_l1_ptr uint32_t* p =
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rm0 + b * BLK + r * RS);
                p[0] = ONE;
                p[1] = 0;
                for (uint32_t q = 38; q < 48; ++q) {
                    p[q] = 0;
                }
            }
        }
    }

    constexpr uint32_t X_SLOTS = U8 ? 3u : 2u;  // half 0, half 1, (+ sc_shift for U8)
    cb_reserve_back(cb_x, X_SLOTS);
    const uint32_t xs = (get_write_ptr(cb_x) + 63u) & ~63u;     // 64 B aligned
    const uint32_t sc_shift = xs + 2u * XS;                      // U8 odd-row +8 B shifted copy
    noc_async_read_barrier();
    cb_push_back(cb_w, WT);

    const uint32_t u0 = ci * U / NC;
    const uint32_t u1 = (ci + 1) * U / NC;
    // the rows in order: per segment (u .. end of its camera/column) the input rows y0 .. 2 ib + 2
    uint32_t u = u0;
    uint32_t seg_y = 0, seg_y1 = 0;      // current segment's next row and last row (inclusive)
    uint32_t seg_page0 = 0, seg_a0 = 0, seg_len = 0, seg_cj = 0;
    bool have = false;
    auto next = [&](Row& row) -> bool {
        if (!have || seg_y > seg_y1) {
            if (u >= u1) {
                return false;
            }
            const uint32_t seg = u / OH;
            const uint32_t ia = u % OH;
            uint32_t ib = OH;
            if (ib - ia > u1 - u) {
                ib = ia + (u1 - u);
            }
            u += ib - ia;
            const uint32_t n = seg / CT;
            seg_cj = seg % CT;
            seg_y = ia ? 2 * ia - 1 : 0;
            seg_y1 = 2 * ib + 2;
            const uint32_t p0 = seg_cj ? 64 * seg_cj - 1 : 0;
            uint32_t p1 = 64 * seg_cj + 66;
            if (p1 > W - 1) {
                p1 = W - 1;
            }
            seg_a0 = (p0 * PB) & ~63u;
            seg_len = (((p1 + 1) * PB + 63u) & ~63u) - seg_a0;
            seg_page0 = n * H;
            have = true;
        }
        row.page = seg_page0 + seg_y;
        row.a0 = seg_a0;
        row.len = seg_len;
        row.cj = seg_cj;
        ++seg_y;
        return true;
    };

    Row cur, nxt;
    if (!next(cur)) {
        return;
    }
    uint32_t half = 0;
    noc_async_read(x_acc.get_noc_addr(cur.page, cur.a0), xs, cur.len);
    noc_async_read_barrier();
    while (true) {
        const bool more = next(nxt);
        if (more) {                                   // prefetch the next row into the other half
            noc_async_read(x_acc.get_noc_addr(nxt.page, nxt.a0), xs + (half ^ 1u) * XS, nxt.len);
        }
        const uint32_t sc = xs + half * XS;
        cb_reserve_back(cb_rm, RM_TILES);
        const uint32_t blk = get_write_ptr(cb_rm);
        const uint32_t base = 64u * cur.cj;           // pixel 2 j - 1 for r = 0, plus 1

        if constexpr (U8) {
            // One +8 B shifted copy of sc so odd rows (src 12 mod 16) become 4 mod 16 (matches dst blk+r*96+4).
            const uint32_t words = cur.len >> 2u;
            const uint32_t* __restrict s_in = reinterpret_cast<const uint32_t*>(sc);
            uint32_t* __restrict s_out = reinterpret_cast<uint32_t*>(sc_shift + 8u);
            for (uint32_t i = 0; i < words; i += 4) {
                const uint32_t v0 = s_in[i];
                const uint32_t v1 = s_in[i + 1];
                const uint32_t v2 = s_in[i + 2];
                const uint32_t v3 = s_in[i + 3];
                s_out[i] = v0;
                s_out[i + 1] = v1;
                s_out[i + 2] = v2;
                s_out[i + 3] = v3;
            }
            uint32_t r0 = 0u;
            if (base == 0u) {                         // j = 0: pixel -1 = 0 (bytes 4..15), pixels 0..4 -> bytes 16..75
                volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(blk);
                p[1] = 0u;
                p[2] = 0u;
                p[3] = 0u;
                noc_async_read(get_noc_addr(sc - cur.a0), blk + 16u, 60u);
                r0 = 1u;
            }
            noc_async_read_one_packet_set_state(get_noc_addr(0), 72u);
            const uint32_t sc_base = sc - cur.a0;
            const uint32_t sh_base = sc_shift + 8u - cur.a0;
            for (uint32_t r = r0; r < 32u; ++r) {
                const uint32_t px_bytes = (base + 2u * r - 1u) * 12u;
                const uint32_t src_addr = ((r & 1u) == 0u) ? (sc_base + px_bytes) : (sh_base + px_bytes);
                noc_async_read_one_packet_with_state(src_addr, blk + r * RS + 4u);
            }
            volatile tt_l1_ptr uint32_t* p0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(blk);
            p0[0] = (cur.cj == 0u) ? 0x00000101u : 0x00000001u;
        } else {
            uint32_t r0 = 0u;
            if (base == 0u) {                         // j = 0: slot of pixel -1 = 0, mask on
                volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(blk);
                for (uint32_t q = 2; q < 8; ++q) {
                    p[q] = 0;
                }
                noc_async_read(get_noc_addr(sc - cur.a0), blk + 32u, 120u);
                r0 = 1u;
            }
            noc_async_read_one_packet_set_state(get_noc_addr(0), 144u);
            const uint32_t sc_base = sc - cur.a0;
            for (uint32_t r = r0; r < 32u; ++r) {
                const uint32_t px = base + 2u * r - 1u;
                noc_async_read_one_packet_with_state(sc_base + px * 24u, blk + r * RS + 8u);
            }
            volatile tt_l1_ptr uint32_t* p0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(blk);
            p0[0] = ONE | (cur.cj == 0u ? (ONE << 16u) : 0u);
        }

        noc_async_read_barrier();
        cb_push_back(cb_rm, RM_TILES);
        if (!more) {
            break;
        }
        cur = nxt;
        half ^= 1u;
    }
}
