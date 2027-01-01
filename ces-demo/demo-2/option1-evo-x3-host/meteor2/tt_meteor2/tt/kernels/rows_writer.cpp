// SPDX-License-Identifier: Apache-2.0
// rows (tt/fused.py box_rows), writer (BRISC, NOC_0) — Wave 4F v2 Blackhole optimized:
// - Contiguous core slice [b0, b1).
// - DIRECT_HILO = 1 (METEOR-2 box_rows):
//     cb_out holds N fp32 tiles/block in ROW_MAJOR layout (from pack_untilize_dest<N, N>);
//     cb_hi and cb_lo hold N bf16 tiles/block in ROW_MAJOR layout (ROW_B = N * 64 B/row).
//     Batches WR_BATCH = 4 blocks (128 rows) per super-block:
//       * Stateful write_reg_cmd_buf self-L1 loopback gather (trid = 5 for hi, trid = 6 for lo;
//         128 <= 255 each!) transposes rows by DRAM bank phase into 2-slot double-buffered cb_st,
//         OVERLAPPED with BRISC extracting hm0/hm1 (col 0 & col 1) from cb_out into 2-slot cb_h
//         AND with slot^1's in-flight DRAM bursts on write_cmd_buf (dram_trid = 3, 4)!
//       * Issues ONLY 6 hi bursts (~2.7 KiB) + 6 lo bursts (~2.7 KiB) + coalesced hm0/hm1 bursts
//         (512 B each) on write_cmd_buf -> 18.9x fewer DRAM write packets!
//       * Clean fallback for non-DRAM/sharded buffers and runtime 64-bit contiguity check ([BOS-ARCH-001]).
// - DIRECT_HILO = 0: contiguous [b0, b1), 2-TRID (trid = 3, 4) pipelined TILE + hm0/hm1 writer.
#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

constexpr uint32_t NB              = get_compile_time_arg_val(0);
constexpr uint32_t NC              = get_compile_time_arg_val(1);
constexpr uint32_t GX              = get_compile_time_arg_val(2);
constexpr uint32_t N               = get_compile_time_arg_val(3);
constexpr uint32_t WR_BATCH        = get_compile_time_arg_val(4);
constexpr uint32_t cb_out          = get_compile_time_arg_val(5);
constexpr uint32_t cb_h            = get_compile_time_arg_val(6);
constexpr uint32_t DIRECT_HILO     = get_compile_time_arg_val(7);
constexpr uint32_t PACK_ROW_BLOCKS = get_compile_time_arg_val(8);
constexpr uint32_t cb_hi           = get_compile_time_arg_val(9);
constexpr uint32_t cb_lo           = get_compile_time_arg_val(10);
constexpr uint32_t cb_st           = get_compile_time_arg_val(11);
constexpr auto o_args  = TensorAccessorArgs<12>();
constexpr auto h0_args = TensorAccessorArgs<o_args.next_compile_time_args_offset()>();
constexpr auto h1_args = TensorAccessorArgs<h0_args.next_compile_time_args_offset()>();
constexpr auto lo_args = TensorAccessorArgs<h1_args.next_compile_time_args_offset()>();

constexpr uint32_t TB16     = 2048;
constexpr uint32_t TB32     = 4096;
constexpr uint32_t ROW_B    = N * 64;             // bf16 RM row bytes (multiple of 64B!)
constexpr uint32_t ROW_W32  = N * 32;             // fp32 RM row stride in uint32_t words
constexpr uint32_t MAX_ROWS = WR_BATCH * 32;
constexpr uint32_t H_SLOT_B = WR_BATCH * 256;     // WR_BATCH * (128 B hm0 + 128 B hm1)
constexpr uint32_t ST_HALF_T = WR_BATCH * N;      // tiles per half-slot (hi or lo)
constexpr uint32_t ST_HALF_B = ST_HALF_T * TB16;  // bytes per half-slot (hi or lo)
constexpr bool DRAM_COALESCE =
    DIRECT_HILO && o_args.is_dram && !o_args.is_sharded && lo_args.is_dram && !lo_args.is_sharded &&
    (MAX_ROWS <= NOC_MAX_TRANSACTION_ID_COUNT);

static_assert(!DRAM_COALESCE || ((((MAX_ROWS + NUM_DRAM_BANKS - 1) / NUM_DRAM_BANKS) * ROW_B) <= NOC_MAX_BURST_SIZE),
              "coalesced hi/lo bank burst exceeds NOC_MAX_BURST_SIZE");

FORCE_INLINE void add_write_counters(uint32_t cnt) {
    if (cnt == 0u) return;
    if constexpr (noc_mode == DM_DYNAMIC_NOC) {
        inc_noc_counter_val<proc_type, NocBarrierType::NONPOSTED_WRITES_NUM_ISSUED>(noc_index, cnt);
        inc_noc_counter_val<proc_type, NocBarrierType::NONPOSTED_WRITES_ACKED>(noc_index, cnt);
    } else {
        noc_nonposted_writes_num_issued[noc_index] += cnt;
        noc_nonposted_writes_acked[noc_index] += cnt;
    }
}

FORCE_INLINE uint32_t cb_next_rd_ptr(uint32_t cb_id, uint32_t offset_bytes) {
    const auto& cb = get_local_cb_interface(cb_id);
    uint32_t p = cb.fifo_rd_ptr + offset_bytes;
    if (p >= cb.fifo_limit) {
        p -= cb.fifo_size;
    }
    return p;
}

template <typename Acc>
FORCE_INLINE void write_hm_range(
    const Acc& h0_acc, const Acc& h1_acc, uint32_t h0_src, uint32_t h1_src,
    uint32_t b_start, uint32_t n_blks, uint32_t trid) {
    if constexpr (PACK_ROW_BLOCKS > 0) {
        constexpr uint32_t PRB = (PACK_ROW_BLOCKS > 0) ? PACK_ROW_BLOCKS : 1u;
        uint32_t i = 0;
        while (i < n_blks) {
            const uint32_t blk = b_start + i;
            const uint32_t hp  = blk / PRB;
            const uint32_t rem_in_page = PRB - (blk % PRB);
            const uint32_t run = (n_blks - i < rem_in_page) ? (n_blks - i) : rem_in_page;
            const uint32_t ho  = (blk % PRB) * 128u;
            const uint32_t bytes = run * 128u;
            noc_async_write_one_packet_with_trid(
                h0_src + i * 128u, h0_acc.get_noc_addr(hp, ho), bytes, trid, write_cmd_buf);
            noc_async_write_one_packet_with_trid(
                h1_src + i * 128u, h1_acc.get_noc_addr(hp, ho), bytes, trid, write_cmd_buf);
            i += run;
        }
    } else {
        const uint32_t bytes = n_blks * 128u;
        noc_async_write_one_packet_with_trid(
            h0_src, h0_acc.get_noc_addr(0u, b_start * 128u), bytes, trid, write_cmd_buf);
        noc_async_write_one_packet_with_trid(
            h1_src, h1_acc.get_noc_addr(0u, b_start * 128u), bytes, trid, write_cmd_buf);
    }
}

void kernel_main() {
    const uint32_t ci = get_absolute_logical_y() * GX + get_absolute_logical_x();
    if (ci >= NC) return;

    const uint32_t b0 = ci * NB / NC;
    const uint32_t b1 = (ci + 1) * NB / NC;
    if (b0 >= b1) return;

    const auto h0_acc = TensorAccessor(h0_args, get_common_arg_val<uint32_t>(1));
    const auto h1_acc = TensorAccessor(h1_args, get_common_arg_val<uint32_t>(2));
    cb_reserve_back(cb_h, 1);
    const uint32_t hs0 = (get_write_ptr(cb_h) + 63u) & ~63u;
    const uint32_t hs1 = hs0 + H_SLOT_B;

    if constexpr (DIRECT_HILO) {
        const auto hi_acc = TensorAccessor(o_args,  get_common_arg_val<uint32_t>(0));
        const auto lo_acc = TensorAccessor(lo_args, get_common_arg_val<uint32_t>(3));

        if constexpr (DRAM_COALESCE) {
            cb_reserve_back(cb_st, 4u * ST_HALF_T);
            const uint32_t st_hi[2] = {get_write_ptr(cb_st), get_write_ptr(cb_st) + 2u * ST_HALF_B};
            const uint32_t st_lo[2] = {st_hi[0] + ST_HALF_B, st_hi[1] + ST_HALF_B};
            const uint32_t h_base[2] = {hs0, hs1};

            const uint64_t self_noc = get_noc_addr(0u);
            if constexpr (write_reg_cmd_buf != write_cmd_buf) {
                ncrisc_noc_write_set_state<false, true>(
                    noc_index, write_reg_cmd_buf, self_noc, ROW_B, NOC_UNICAST_WRITE_VC);
            }

            bool slot_busy[2] = {false, false};
            uint32_t slot = 0;
            uint32_t iter = 0;

            for (uint32_t b = b0; b < b1; b += WR_BATCH, ++iter) {
                const uint32_t cur_wb    = (b + WR_BATCH <= b1) ? WR_BATCH : (b1 - b);
                const uint32_t cur_nt    = cur_wb * N;
                const uint32_t n_rows    = cur_wb * 32u;
                const uint32_t row0      = b * 32u;
                const uint32_t dram_trid = 3u + slot;

                cb_wait_front(cb_out, cur_nt);
                cb_wait_front(cb_hi,  cur_nt);
                cb_wait_front(cb_lo,  cur_nt);
                const uint32_t rb_hm = get_read_ptr(cb_out);
                const uint32_t rb_hi = get_read_ptr(cb_hi);
                const uint32_t rb_lo = get_read_ptr(cb_lo);

                // Wait for previous DRAM bursts out of slot (from 2 iterations ago)
                if (slot_busy[slot]) {
                    noc_async_write_barrier_with_trid(dram_trid);
                    slot_busy[slot] = false;
                }

                if constexpr (write_reg_cmd_buf == write_cmd_buf) {
                    ncrisc_noc_write_set_state<false, true>(
                        noc_index, write_reg_cmd_buf, self_noc, ROW_B, NOC_UNICAST_WRITE_VC);
                }

                // Phase 1a: Kick off bank-coalesced loopback gather of hi (trid 5) and lo (trid 6)
                // on write_reg_cmd_buf (n_rows <= 128 <= 255 each!).
                uint32_t bank_off[NUM_DRAM_BANKS];
                uint32_t bank_cnt[NUM_DRAM_BANKS];
                uint32_t pos = 0;
                ncrisc_noc_set_transaction_id(noc_index, write_reg_cmd_buf, 5u);
                for (uint32_t d = 0; d < NUM_DRAM_BANKS; ++d) {
                    bank_off[d] = pos * ROW_B;
                    uint32_t cnt = 0;
                    for (uint32_t r = d; r < n_rows; r += NUM_DRAM_BANKS) {
                        ncrisc_noc_write_with_state<noc_mode, false, false, true>(
                            noc_index, write_reg_cmd_buf, rb_hi + r * ROW_B, st_hi[slot] + pos * ROW_B);
                        ++pos;
                        ++cnt;
                    }
                    bank_cnt[d] = cnt;
                }
                ncrisc_noc_set_transaction_id(noc_index, write_reg_cmd_buf, 6u);
                pos = 0;
                for (uint32_t d = 0; d < NUM_DRAM_BANKS; ++d) {
                    for (uint32_t r = d; r < n_rows; r += NUM_DRAM_BANKS) {
                        ncrisc_noc_write_with_state<noc_mode, false, false, true>(
                            noc_index, write_reg_cmd_buf, rb_lo + r * ROW_B, st_lo[slot] + pos * ROW_B);
                        ++pos;
                    }
                }
                add_write_counters(2u * n_rows);

                // Phase 1b: Extract hm0/hm1 from fp32 RM cb_out into h_base[slot] WHILE NIU runs loopback gather!
                const uint32_t h0_dst = h_base[slot];
                const uint32_t h1_dst = h0_dst + WR_BATCH * 128u;
                volatile tt_l1_ptr uint32_t* H0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(h0_dst);
                volatile tt_l1_ptr uint32_t* H1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(h1_dst);
                volatile tt_l1_ptr uint32_t* T  = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rb_hm);
                for (uint32_t r = 0; r < n_rows; ++r) {
                    const uint32_t base = r * ROW_W32;
                    H0[r] = T[base];
                    H1[r] = T[base + 1u];
                }
                cb_pop_front(cb_out, cur_nt);

                // Wait for loopback gathers to land in st_hi/st_lo[slot] -> pop cb_hi & cb_lo immediately
                noc_async_write_barrier_with_trid(5u);
                noc_async_write_barrier_with_trid(6u);
                cb_pop_front(cb_hi, cur_nt);
                cb_pop_front(cb_lo, cur_nt);

                // Phase 2: Issue coalesced hm0/hm1 + 6 hi bursts + 6 lo bursts on write_cmd_buf (rotated start bank)
                write_hm_range(h0_acc, h1_acc, h0_dst, h1_dst, b, cur_wb, dram_trid);

                uint32_t d = (ci + iter) % NUM_DRAM_BANKS;
                for (uint32_t i = 0; i < NUM_DRAM_BANKS; ++i) {
                    const uint32_t cnt = bank_cnt[d];
                    if (cnt > 0u) {
                        const uint32_t len = cnt * ROW_B;
                        const uint32_t off = bank_off[d];
                        const uint64_t hi0 = hi_acc.get_noc_addr(row0 + d);
                        const uint64_t hi1 = hi_acc.get_noc_addr(row0 + d + (cnt - 1u) * NUM_DRAM_BANKS);
                        if ((hi0 >> 32) == (hi1 >> 32) &&
                            static_cast<uint32_t>(hi1 - hi0) == (cnt - 1u) * ROW_B &&
                            len <= NOC_MAX_BURST_SIZE) {
                            noc_async_write_one_packet_with_trid(st_hi[slot] + off, hi0, len, dram_trid, write_cmd_buf);
                        } else {
                            noc_async_write_barrier_with_trid(dram_trid);
                            for (uint32_t j = 0; j < cnt; ++j) {
                                noc_async_write_one_packet_with_trid(
                                    st_hi[slot] + off + j * ROW_B,
                                    hi_acc.get_noc_addr(row0 + d + j * NUM_DRAM_BANKS),
                                    ROW_B, dram_trid, write_cmd_buf);
                            }
                            noc_async_write_barrier_with_trid(dram_trid);
                        }

                        const uint64_t lo0 = lo_acc.get_noc_addr(row0 + d);
                        const uint64_t lo1 = lo_acc.get_noc_addr(row0 + d + (cnt - 1u) * NUM_DRAM_BANKS);
                        if ((lo0 >> 32) == (lo1 >> 32) &&
                            static_cast<uint32_t>(lo1 - lo0) == (cnt - 1u) * ROW_B &&
                            len <= NOC_MAX_BURST_SIZE) {
                            noc_async_write_one_packet_with_trid(st_lo[slot] + off, lo0, len, dram_trid, write_cmd_buf);
                        } else {
                            noc_async_write_barrier_with_trid(dram_trid);
                            for (uint32_t j = 0; j < cnt; ++j) {
                                noc_async_write_one_packet_with_trid(
                                    st_lo[slot] + off + j * ROW_B,
                                    lo_acc.get_noc_addr(row0 + d + j * NUM_DRAM_BANKS),
                                    ROW_B, dram_trid, write_cmd_buf);
                            }
                            noc_async_write_barrier_with_trid(dram_trid);
                        }
                    }
                    if (++d == NUM_DRAM_BANKS) d = 0;
                }
                slot_busy[slot] = true;
                slot ^= 1u;
            }

            if (slot_busy[0]) noc_async_write_barrier_with_trid(3u);
            if (slot_busy[1]) noc_async_write_barrier_with_trid(4u);
            ncrisc_noc_set_transaction_id(noc_index, write_reg_cmd_buf, 0u);
            noc_async_write_set_trid(0u);
            noc_async_write_barrier();
            return;
        }

        // Fallback for non-DRAM/sharded DIRECT_HILO = 1: 2-TRID per-block writer
        const uint32_t h_base[2] = {hs0, hs1};
        bool has_prev = false;
        uint32_t prev_trid = 3;
        uint32_t cur_trid  = 3;
        uint32_t slot = 0;
        for (uint32_t b = b0; b < b1; ++b) {
            uint32_t rb_hm, rb_hi, rb_lo;
            if (has_prev) {
                cb_wait_front(cb_out, 2u * N);
                cb_wait_front(cb_hi,  2u * N);
                cb_wait_front(cb_lo,  2u * N);
                rb_hm = cb_next_rd_ptr(cb_out, N * TB32);
                rb_hi = cb_next_rd_ptr(cb_hi,  N * TB16);
                rb_lo = cb_next_rd_ptr(cb_lo,  N * TB16);
            } else {
                cb_wait_front(cb_out, N);
                cb_wait_front(cb_hi,  N);
                cb_wait_front(cb_lo,  N);
                rb_hm = get_read_ptr(cb_out);
                rb_hi = get_read_ptr(cb_hi);
                rb_lo = get_read_ptr(cb_lo);
            }
            const uint32_t h0_dst = h_base[slot];
            const uint32_t h1_dst = h0_dst + 128u;
            volatile tt_l1_ptr uint32_t* H0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(h0_dst);
            volatile tt_l1_ptr uint32_t* H1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(h1_dst);
            volatile tt_l1_ptr uint32_t* T  = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rb_hm);
            for (uint32_t r = 0; r < 32u; ++r) {
                H0[r] = T[r * ROW_W32];
                H1[r] = T[r * ROW_W32 + 1u];
            }
            write_hm_range(h0_acc, h1_acc, h0_dst, h1_dst, b, 1u, cur_trid);
            const uint32_t row0 = b * 32u;
            for (uint32_t r = 0; r < 32u; ++r) {
                noc_async_write_one_packet_with_trid(rb_hi + r * ROW_B, hi_acc.get_noc_addr(row0 + r), ROW_B, cur_trid);
                noc_async_write_one_packet_with_trid(rb_lo + r * ROW_B, lo_acc.get_noc_addr(row0 + r), ROW_B, cur_trid);
            }
            if (has_prev) {
                noc_async_write_barrier_with_trid(prev_trid);
                cb_pop_front(cb_out, N);
                cb_pop_front(cb_hi,  N);
                cb_pop_front(cb_lo,  N);
            }
            prev_trid = cur_trid;
            cur_trid = (cur_trid == 3) ? 4 : 3;
            slot ^= 1u;
            has_prev = true;
        }
        if (has_prev) {
            noc_async_write_barrier_with_trid(prev_trid);
            cb_pop_front(cb_out, N);
            cb_pop_front(cb_hi,  N);
            cb_pop_front(cb_lo,  N);
        }
        noc_async_write_set_trid(0u);
        noc_async_write_barrier();
        return;
    }

    // DIRECT_HILO = 0: N fp32 TILE pages -> rows + hm0/hm1 (2-TRID pipelined, contiguous [b0, b1))
    const auto o_acc = TensorAccessor(o_args, get_common_arg_val<uint32_t>(0), TB32);
    const uint32_t h_base[2] = {hs0, hs0 + 256u};
    bool has_prev = false;
    uint32_t prev_trid = 3;
    uint32_t cur_trid  = 3;
    uint32_t slot = 0;

    for (uint32_t b = b0; b < b1; ++b) {
        uint32_t rb;
        if (has_prev) {
            cb_wait_front(cb_out, 2u * N);
            rb = cb_next_rd_ptr(cb_out, N * TB32);
        } else {
            cb_wait_front(cb_out, N);
            rb = get_read_ptr(cb_out);
        }
        const uint32_t h0_dst = h_base[slot];
        const uint32_t h1_dst = h0_dst + 128u;
        volatile tt_l1_ptr uint32_t* H0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(h0_dst);
        volatile tt_l1_ptr uint32_t* H1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(h1_dst);
        volatile tt_l1_ptr uint32_t* T  = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rb);
        for (uint32_t r = 0; r < 16u; ++r) {
            H0[r]       = T[r * 16u];
            H1[r]       = T[r * 16u + 1u];
            H0[16u + r] = T[512u + r * 16u];
            H1[16u + r] = T[512u + r * 16u + 1u];
        }
        uint32_t t = ci % N;
        for (uint32_t i = 0; i < N; ++i) {
            noc_async_write_one_packet_with_trid(rb + t * TB32, o_acc.get_noc_addr(b * N + t), TB32, cur_trid);
            if (++t == N) t = 0;
        }
        write_hm_range(h0_acc, h1_acc, h0_dst, h1_dst, b, 1u, cur_trid);
        if (has_prev) {
            noc_async_write_barrier_with_trid(prev_trid);
            cb_pop_front(cb_out, N);
        }
        prev_trid = cur_trid;
        cur_trid = (cur_trid == 3) ? 4 : 3;
        slot ^= 1u;
        has_prev = true;
    }
    if (has_prev) {
        noc_async_write_barrier_with_trid(prev_trid);
        cb_pop_front(cb_out, N);
    }
    noc_async_write_set_trid(0u);
    noc_async_write_barrier();
}
