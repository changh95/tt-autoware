// SPDX-License-Identifier: Apache-2.0
// Wave 4F-1 fused ego_pool + ego_kin_bevtok + separable kin_pool writer / L1 shifter / reducer (BRISC)
// for BOS Eagle-N A0 (5x4 = 20 worker cores).
//
// Responsibilities:
//   1. Reducer cores (ci < 5) preload bias_eff[ci] (const_t tile 29 + ci) into cb_red slot 0.
//   2. All 20 cores write their 4 x 32 FP32 ego_pool rows directly to out_ego [1,1,20,128] FP32 ROW_MAJOR
//      (64 B aligned writes; zero conflict across cores).
//   3. All 20 cores incrementally shift cb_tok (40 raw FP32 tiles) -> cb_tok_y (10 aligned y-rows x 4 tiles)
//      in parallel with NCRISC b1 streaming and TRISC Stage 2 matmuls (64 B/row, Face 0 & Face 2 only).
//   4. All 20 cores transpose cb_mid (10 tiles, Face 0 = [10_b, 16_o]) -> cb_m (5 tiles, Face 0 = b=2q,
//      Face 1 = b=2q+1, rows 0..9).
//   5. All 20 cores push their 5 partial tiles from cb_part into Reducer Cores 0..4 cb_red[1 + ci] via
//      ordered NOC write + atomic semaphore increment.
//   6. Reducer Cores (ci < 5) wait for all NC-1 remote partials, cleanly reset sem_red to 0 (Metal Trace
//      replay safe!), push cb_red to TRISC, then write 32 x 64 B rows to out_kin [1,1,160,16] FP32 ROW_MAJOR.
#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

constexpr uint32_t NC         = get_compile_time_arg_val(0);
constexpr uint32_t GX         = get_compile_time_arg_val(1);
constexpr uint32_t cb_tok     = get_compile_time_arg_val(2);
constexpr uint32_t cb_tok_y   = get_compile_time_arg_val(3);
constexpr uint32_t cb_mid     = get_compile_time_arg_val(4);
constexpr uint32_t cb_m       = get_compile_time_arg_val(5);
constexpr uint32_t cb_part    = get_compile_time_arg_val(6);
constexpr uint32_t cb_red     = get_compile_time_arg_val(7);
constexpr uint32_t cb_out_ego = get_compile_time_arg_val(8);
constexpr uint32_t cb_out_kin = get_compile_time_arg_val(9);
constexpr uint32_t cb_zero    = get_compile_time_arg_val(10);
constexpr uint32_t sem_red_id = get_compile_time_arg_val(11);
constexpr auto ego_args = TensorAccessorArgs<12>();
constexpr auto kin_args = TensorAccessorArgs<ego_args.next_compile_time_args_offset()>();
constexpr auto c_args   = TensorAccessorArgs<kin_args.next_compile_time_args_offset()>();

constexpr uint32_t TB32 = 4096u;

// Byte offset of row r in [0..31], cols [0..15] (Face 0 for r < 16, Face 2 for r >= 16) inside a 32x32 FP32 tile.
FORCE_INLINE uint32_t f32_row_off_f02(uint32_t r) {
    return ((r >> 4) << 11) + ((r & 15u) << 6);
}

void kernel_main() {
    const uint32_t ci = get_absolute_logical_y() * GX + get_absolute_logical_x();
    if (ci >= NC) {
        return;
    }

    const auto ego_acc = TensorAccessor(ego_args, get_common_arg_val<uint32_t>(0), 512u);
    const auto kin_acc = TensorAccessor(kin_args, get_common_arg_val<uint32_t>(1), 64u);
    const auto c_acc   = TensorAccessor(c_args,   get_common_arg_val<uint32_t>(2), TB32);

    uint32_t red_xy[5];
    for (uint32_t q = 0u; q < 5u; ++q) {
        red_xy[q] = get_common_arg_val<uint32_t>(3u + q);
    }

    const uint32_t sem_red_addr = get_semaphore(sem_red_id);
    volatile tt_l1_ptr uint32_t* sem_red_ptr =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_red_addr);

    // Initialize local 4 KiB zero tile for clean padding of unused faces / tail rows.
    cb_reserve_back(cb_zero, 1);
    const uint32_t z_base = get_write_ptr(cb_zero);
    {
        volatile tt_l1_ptr uint32_t* zp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(z_base);
        for (uint32_t i = 0u; i < TB32 / 4u; ++i) {
            zp[i] = 0u;
        }
    }

    // Identical L1 base address of cb_red across all 20 cores.
    if (ci < 5u) {
        cb_reserve_back(cb_red, 1u + NC);
    }
    const uint32_t red_base = get_write_ptr(cb_red);

    // Preload bias_eff[ci] (const_t tile 29 + ci) into cb_red slot 0 on Reducer Cores while Stage 1 runs.
    if (ci < 5u) {
        noc_async_read(c_acc.get_noc_addr(29u + ci), red_base, TB32);
    }

    // 1. Write ego_pool output (4 rows x 32 channels = 4 x 2 x 64 B, 64 B aligned) to DRAM.
    {
        const uint32_t oh = ci >> 2;
        const uint32_t ct = ci & 3u;
        cb_wait_front(cb_out_ego, 1);
        const uint32_t rb = get_read_ptr(cb_out_ego);
        for (uint32_t ow = 0u; ow < 4u; ++ow) {
            const uint32_t out_row = oh * 4u + ow;
            noc_async_write(rb + ow * 64u,         ego_acc.get_noc_addr(out_row, ct * 128u),       64u);
            noc_async_write(rb + 1024u + ow * 64u, ego_acc.get_noc_addr(out_row, ct * 128u + 64u), 64u);
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_out_ego, 1);
    }

    if (ci < 5u) {
        noc_async_read_barrier();  // ensure bias_eff[ci] DRAM read completed
    }

    const uint64_t z_noc = get_noc_addr(z_base);

    // 2. Stream-shift cb_tok (40 raw tiles) -> cb_tok_y (10 aligned y-rows x 4 tiles = 40 tiles).
    // Overlapped directly with NCRISC b1 streaming and TRISC Stage 2 matmuls!
    {
        const uint32_t r0_off = (ci * 1250u) & 31u;
        for (uint32_t y_loc = 0u; y_loc < 10u; ++y_loc) {
            const uint32_t o0         = r0_off + y_loc * 125u;
            const uint32_t need_tiles = ((o0 + 124u) >> 5) + 1u;
            cb_wait_front(cb_tok, need_tiles);
            const uint32_t tok_base = get_read_ptr(cb_tok);

            cb_reserve_back(cb_tok_y, 4);
            const uint32_t dst_base = get_write_ptr(cb_tok_y);

            // Copy 125 rows of cols 0..15 (Face 0 & Face 2, 64 B/row) in maximal face-aligned runs
            uint32_t o = o0;
            uint32_t d = 0u;
            uint32_t n = 125u;
            while (n) {
                uint32_t run      = n;
                const uint32_t ro = 16u - (o & 15u);
                const uint32_t rd = 16u - (d & 15u);
                if (run > ro) run = ro;
                if (run > rd) run = rd;
                const uint32_t sa = tok_base + (o >> 5) * TB32 + f32_row_off_f02(o & 31u);
                const uint32_t da = dst_base + (d >> 5) * TB32 + f32_row_off_f02(d & 31u);
                noc_async_read(get_noc_addr(sa), da, run << 6);
                o += run;
                d += run;
                n -= run;
            }
            // Zero padding rows 125..127 of Face 2 in tile 3 (192 B) and unused Face 1 & Face 3 of all 4 tiles
            noc_async_read(z_noc, dst_base + 3u * TB32 + 2048u + 13u * 64u, 192u);
            for (uint32_t k = 0u; k < 4u; ++k) {
                noc_async_read(z_noc, dst_base + k * TB32 + 1024u, 1024u);
                noc_async_read(z_noc, dst_base + k * TB32 + 3072u, 1024u);
            }
            noc_async_read_barrier();
            cb_push_back(cb_tok_y, 4);
        }
        cb_wait_front(cb_tok, 40);
        cb_pop_front(cb_tok, 40);
    }

    // 3. Transpose cb_mid (10 tiles: Face 0 = [10_b, 16_o]) -> cb_m (5 tiles: [10_y, 32] per pair b=2q, 2q+1).
    {
        cb_wait_front(cb_mid, 10);
        const uint32_t mid_base = get_read_ptr(cb_mid);
        cb_reserve_back(cb_m, 5);
        const uint32_t m_base = get_write_ptr(cb_m);

        for (uint32_t q = 0u; q < 5u; ++q) {
            noc_async_read(z_noc, m_base + q * TB32, TB32);
        }
        noc_async_read_barrier();

        for (uint32_t y_loc = 0u; y_loc < 10u; ++y_loc) {
            const uint32_t src_tile = mid_base + y_loc * TB32;
            for (uint32_t q = 0u; q < 5u; ++q) {
                const uint32_t dst_tile = m_base + q * TB32;
                noc_async_read(get_noc_addr(src_tile + (2u * q) * 64u),      dst_tile + y_loc * 64u,         64u);
                noc_async_read(get_noc_addr(src_tile + (2u * q + 1u) * 64u), dst_tile + 1024u + y_loc * 64u, 64u);
            }
        }
        noc_async_read_barrier();
        cb_pop_front(cb_mid, 10);
        cb_push_back(cb_m, 5);
    }

    // 4. Push 5 partial tiles from cb_part into Reducer Cores 0..4 cb_red[1 + ci].
    // Issue all remote writes first and wait for write acks before incrementing sem_red
    // so remote partials are guaranteed globally visible regardless of NoC VC routing.
    {
        cb_wait_front(cb_part, 5);
        const uint32_t part_base = get_read_ptr(cb_part);
        const uint32_t dst_slot  = red_base + (1u + ci) * TB32;
        for (uint32_t q = 0u; q < 5u; ++q) {
            const uint32_t src = part_base + q * TB32;
            if (q == ci) {
                noc_async_read(get_noc_addr(src), dst_slot, TB32);
            } else {
                const uint32_t qx = red_xy[q] >> 16;
                const uint32_t qy = red_xy[q] & 0xFFFFu;
                noc_async_write(src, get_noc_addr(qx, qy, dst_slot), TB32);
            }
        }
        if (ci < 5u) {
            noc_async_read_barrier();
        }
        noc_async_write_barrier();
        for (uint32_t q = 0u; q < 5u; ++q) {
            if (q != ci) {
                const uint32_t qx = red_xy[q] >> 16;
                const uint32_t qy = red_xy[q] & 0xFFFFu;
                noc_semaphore_inc(get_noc_addr(qx, qy, sem_red_addr), 1u);
            }
        }
        cb_pop_front(cb_part, 5);
    }

    // 5. Reducer Cores (ci < 5): wait for NC-1 remote partials, reset sem_red to 0, reduce via TRISC, write out_kin.
    if (ci < 5u) {
        noc_semaphore_wait_min(sem_red_ptr, NC - 1u);
        noc_semaphore_set(sem_red_ptr, 0u);  // Metal Trace replay safety: clean reset to 0 before exit
        cb_push_back(cb_red, 1u + NC);

        cb_wait_front(cb_out_kin, 1);
        const uint32_t rb = get_read_ptr(cb_out_kin);
        for (uint32_t a = 0u; a < 16u; ++a) {
            noc_async_write(rb + a * 64u,         kin_acc.get_noc_addr(a * 10u + 2u * ci),      64u);
            noc_async_write(rb + 1024u + a * 64u, kin_acc.get_noc_addr(a * 10u + 2u * ci + 1u), 64u);
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_out_kin, 1);
    }

    // Global completion barriers for all DRAM writes & remote atomic semaphore increments.
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
