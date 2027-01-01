// SPDX-License-Identifier: Apache-2.0
// linear_relu_rm (tt/fused.py), writer (BRISC, NOC_0) — Wave 4F v2 Blackhole optimized:
// - Contiguous core slice [b0, b1).
// - For DRAM-interleaved RM output (paint_p1x1: 64 B/row, 373,248 rows):
//     Batches WR_BATCH blocks (256 rows = 16 KiB on paint_p1x1) and uses stateful self-L1 loopback
//     writes on write_reg_cmd_buf (trid = 5, 6; <= 128 writes/trid <= 255) to transpose rows by
//     DRAM bank phase into a 2-slot double-buffered L1 staging buffer cb_st, then issues ONLY
//     NUM_DRAM_BANKS (6) large contiguous ~2.7 KiB DRAM bursts on write_cmd_buf (dram_trid = 3, 4,
//     rotated start bank per core+iter)! Reduces 373,248 tiny 64B DRAM writes to 8,748 bursts (42.7x)!
//     Runtime 64-bit address contiguity guard ([BOS-ARCH-001]) auto-falls back if crossing a 4 GiB boundary.
// - For L1 or sharded outputs: clean 2-TRID (trid = 3, 4) pipelined per-row writer.
#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

constexpr uint32_t NB       = get_compile_time_arg_val(0);
constexpr uint32_t NC       = get_compile_time_arg_val(1);
constexpr uint32_t GX       = get_compile_time_arg_val(2);
constexpr uint32_t CO       = get_compile_time_arg_val(3);
constexpr uint32_t RT       = get_compile_time_arg_val(4);
constexpr uint32_t WR_BATCH = get_compile_time_arg_val(5);
constexpr uint32_t cb_out   = get_compile_time_arg_val(6);
constexpr uint32_t cb_st    = get_compile_time_arg_val(7);
constexpr auto o_args = TensorAccessorArgs<8>();

constexpr uint32_t TB        = 2048;
constexpr uint32_t ROW_BYTES = CO * 64;        // CO * 32 bf16 elements = CO * 64 B/row (multiple of 64B!)
constexpr uint32_t BLK_T     = RT * CO;
constexpr uint32_t BLK_ROWS  = RT * 32;
constexpr uint32_t MAX_ROWS  = WR_BATCH * BLK_ROWS;
constexpr uint32_t SLOT_T    = WR_BATCH * BLK_T;
constexpr uint32_t SLOT_B    = SLOT_T * TB;
constexpr bool DRAM_COALESCE = o_args.is_dram && !o_args.is_sharded && (MAX_ROWS <= 256);

static_assert(BLK_ROWS <= NOC_MAX_TRANSACTION_ID_COUNT, "block rows exceed 8-bit TRID counter");
static_assert(!DRAM_COALESCE || ((((MAX_ROWS + NUM_DRAM_BANKS - 1) / NUM_DRAM_BANKS) * ROW_BYTES) <= NOC_MAX_BURST_SIZE),
              "coalesced bank burst exceeds NOC_MAX_BURST_SIZE");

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

void kernel_main() {
    const uint32_t ci = get_absolute_logical_y() * GX + get_absolute_logical_x();
    if (ci >= NC) return;

    const uint32_t b0 = ci * NB / NC;
    const uint32_t b1 = (ci + 1) * NB / NC;
    if (b0 >= b1) return;

    const auto o_acc = TensorAccessor(o_args, get_common_arg_val<uint32_t>(0), ROW_BYTES);

    if constexpr (DRAM_COALESCE) {
        // Reserve permanent 2-slot double-buffered L1 staging buffer for bank-coalesced bursts
        cb_reserve_back(cb_st, 2 * SLOT_T);
        const uint32_t st_base[2] = {get_write_ptr(cb_st), get_write_ptr(cb_st) + SLOT_B};

        // Configure dedicated write_reg_cmd_buf once for fixed-size ROW_BYTES self-L1 loopback writes
        const uint64_t self_noc = get_noc_addr(0u);
        if constexpr (write_reg_cmd_buf != write_cmd_buf) {
            ncrisc_noc_write_set_state<false, true>(
                noc_index, write_reg_cmd_buf, self_noc, ROW_BYTES, NOC_UNICAST_WRITE_VC);
        }

        bool slot_busy[2] = {false, false};
        uint32_t slot = 0;
        uint32_t iter = 0;

        for (uint32_t b = b0; b < b1; b += WR_BATCH, ++iter) {
            const uint32_t cur_wb   = (b + WR_BATCH <= b1) ? WR_BATCH : (b1 - b);
            const uint32_t cur_nt   = cur_wb * BLK_T;
            const uint32_t n_rows   = cur_wb * BLK_ROWS;
            const uint32_t row0     = b * BLK_ROWS;
            const uint32_t dram_trid = 3u + slot;

            cb_wait_front(cb_out, cur_nt);
            const uint32_t rb = get_read_ptr(cb_out);

            // Ensure prior DRAM burst from st_base[slot] (2 iterations ago) has completed before refilling
            if (slot_busy[slot]) {
                noc_async_write_barrier_with_trid(dram_trid);
                slot_busy[slot] = false;
            }

            if constexpr (write_reg_cmd_buf == write_cmd_buf) {
                ncrisc_noc_write_set_state<false, true>(
                    noc_index, write_reg_cmd_buf, self_noc, ROW_BYTES, NOC_UNICAST_WRITE_VC);
            }

            // Phase 1: Self-L1 loopback gather into st_base[slot] grouped by DRAM bank phase d = 0..NUM_DRAM_BANKS-1.
            // Overlaps 100% with st_base[slot ^ 1]'s in-flight DRAM bursts on write_cmd_buf!
            // Split TRID at 128 rows (trid 5 then trid 6) so neither exceeds Blackhole's 8-bit TRID counter (255).
            uint32_t bank_off[NUM_DRAM_BANKS];
            uint32_t bank_cnt[NUM_DRAM_BANKS];
            uint32_t pos = 0;
            uint32_t lb_cnt = 0;
            bool used_trid6 = false;
            ncrisc_noc_set_transaction_id(noc_index, write_reg_cmd_buf, 5u);

            for (uint32_t d = 0; d < NUM_DRAM_BANKS; ++d) {
                bank_off[d] = pos * ROW_BYTES;
                uint32_t cnt = 0;
                for (uint32_t r = d; r < n_rows; r += NUM_DRAM_BANKS) {
                    if (lb_cnt == 128u) {
                        ncrisc_noc_set_transaction_id(noc_index, write_reg_cmd_buf, 6u);
                        used_trid6 = true;
                    }
                    ncrisc_noc_write_with_state<noc_mode, false, false, true>(
                        noc_index, write_reg_cmd_buf, rb + r * ROW_BYTES, st_base[slot] + pos * ROW_BYTES);
                    ++pos;
                    ++cnt;
                    ++lb_cnt;
                }
                bank_cnt[d] = cnt;
            }
            add_write_counters(lb_cnt);

            // Wait ONLY for loopback gather TRIDs (does not stall st_base[slot ^ 1]'s DRAM bursts!)
            noc_async_write_barrier_with_trid(5u);
            if (used_trid6) {
                noc_async_write_barrier_with_trid(6u);
            }
            // All bytes read out of cb_out -> pop immediately so TRISC2 keeps packing!
            cb_pop_front(cb_out, cur_nt);

            // Phase 2: Issue NUM_DRAM_BANKS (6) large contiguous DRAM bursts on write_cmd_buf with rotated start bank
            uint32_t d = (ci + iter) % NUM_DRAM_BANKS;
            for (uint32_t i = 0; i < NUM_DRAM_BANKS; ++i) {
                const uint32_t cnt = bank_cnt[d];
                if (cnt > 0u) {
                    const uint32_t src_b = st_base[slot] + bank_off[d];
                    const uint32_t len   = cnt * ROW_BYTES;
                    const uint64_t a0    = o_acc.get_noc_addr(row0 + d);
                    const uint64_t a1    = o_acc.get_noc_addr(row0 + d + (cnt - 1u) * NUM_DRAM_BANKS);
                    if ((a0 >> 32) == (a1 >> 32) &&
                        static_cast<uint32_t>(a1 - a0) == (cnt - 1u) * ROW_BYTES &&
                        len <= NOC_MAX_BURST_SIZE) {
                        noc_async_write_one_packet_with_trid(src_b, a0, len, dram_trid, write_cmd_buf);
                    } else {
                        noc_async_write_barrier_with_trid(dram_trid);
                        for (uint32_t j = 0; j < cnt; ++j) {
                            noc_async_write_one_packet_with_trid(
                                src_b + j * ROW_BYTES,
                                o_acc.get_noc_addr(row0 + d + j * NUM_DRAM_BANKS),
                                ROW_BYTES, dram_trid, write_cmd_buf);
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

    // Fallback for L1 / sharded outputs: continuous 2-TRID (trid = 3, 4) pipelined per-row writer
    bool has_prev = false;
    uint32_t prev_trid = 3;
    uint32_t cur_trid  = 3;

    for (uint32_t b = b0; b < b1; ++b) {
        uint32_t rb;
        if (has_prev) {
            cb_wait_front(cb_out, 2u * BLK_T);
            rb = cb_next_rd_ptr(cb_out, BLK_T * TB);
        } else {
            cb_wait_front(cb_out, BLK_T);
            rb = get_read_ptr(cb_out);
        }
        const uint32_t row0 = b * BLK_ROWS;
        for (uint32_t m = 0; m < BLK_ROWS; ++m) {
            noc_async_write_one_packet_with_trid(
                rb + m * ROW_BYTES, o_acc.get_noc_addr(row0 + m), ROW_BYTES, cur_trid);
        }
        if (has_prev) {
            noc_async_write_barrier_with_trid(prev_trid);
            cb_pop_front(cb_out, BLK_T);
        }
        prev_trid = cur_trid;
        cur_trid = (cur_trid == 3) ? 4 : 3;
        has_prev = true;
    }
    if (has_prev) {
        noc_async_write_barrier_with_trid(prev_trid);
        cb_pop_front(cb_out, BLK_T);
    }
    noc_async_write_set_trid(0u);
    noc_async_write_barrier();
}
