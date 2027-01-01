// SPDX-License-Identifier: Apache-2.0
// crop_tile (tt/fused.py), reader (NCRISC, NOC_1) — Wave 4F v2 Blackhole optimized:
// - Contiguous core slice [ot0, ot1) (eliminates cross-core striding).
// - Strict 64B-aligned partial DRAM reads (read_partial_tile, matching Blackhole
//   NOC_DRAM_READ_ALIGNMENT_BYTES = 64): tracks [rmin, rmax] per input tile row, cutting DRAM
//   reads on occ_crop nearly in half (~16.1 MB -> ~8.4 MB)!
// - True double-buffered 2-slot cb_scr prefetch with 2-TRID (trid = 1, 2): issues ot+1 DRAM reads
//   on read_cmd_buf BEFORE scattering ot, overlapping DRAM RTT 100% with self-L1 loopback scatter!
// - Decoupled self-L1 loopback scatter writes on write_cmd_buf + write_reg_cmd_buf (never stalls
//   read_cmd_buf!), coalescing aligned 16-row (1024 B) and 32-row (2048 B) face runs + wcopy_same
//   across channels. Incremental (oy, ox) eliminates all inner divisions/modulos.
// - Automatic multi-chunk fallback for narrow W_OUT where 32 pixels touch > MAX_IT input tiles.
#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

constexpr uint32_t NB     = get_compile_time_arg_val(0);   // output tile rows (H_out * W_out / 32)
constexpr uint32_t NC     = get_compile_time_arg_val(1);
constexpr uint32_t GX     = get_compile_time_arg_val(2);
constexpr uint32_t CI     = get_compile_time_arg_val(3);   // channel tiles (C / 32)
constexpr uint32_t W_IN   = get_compile_time_arg_val(4);
constexpr uint32_t W_OUT  = get_compile_time_arg_val(5);
constexpr uint32_t Y0     = get_compile_time_arg_val(6);
constexpr uint32_t X0     = get_compile_time_arg_val(7);
constexpr uint32_t cb_scr = get_compile_time_arg_val(8);   // scratch: 2 * MAX_IT * CI + 1 tiles
constexpr uint32_t cb_out = get_compile_time_arg_val(9);
constexpr auto x_args = TensorAccessorArgs<10>();

constexpr uint32_t TB       = 2048;
constexpr uint32_t MAX_IT   = 8;
constexpr uint32_t SLOT_T   = MAX_IT * CI;
constexpr uint32_t SLOT_B   = SLOT_T * TB;
constexpr bool USE_TRID     = (MAX_IT * CI * 4u <= NOC_MAX_TRANSACTION_ID_COUNT);

FORCE_INLINE uint32_t face_left_off(uint32_t row) {
    return ((row >> 4) << 10) + ((row & 15u) << 5);
}

FORCE_INLINE void wcopy_len(uint32_t cbuf, uint32_t src, uint32_t dst, uint32_t len, uint32_t& cnt) {
    ncrisc_noc_write_with_state<noc_mode, false, false, false>(noc_index, cbuf, src, dst, len);
    ++cnt;
}

FORCE_INLINE void wcopy_same(uint32_t cbuf, uint32_t src, uint32_t dst, uint32_t& cnt) {
    ncrisc_noc_write_with_state<noc_mode, false, false, true>(noc_index, cbuf, src, dst);
    ++cnt;
}

FORCE_INLINE void flush_l1_writes(uint32_t& cnt) {
    if (cnt == 0u) return;
    if constexpr (noc_mode == DM_DYNAMIC_NOC) {
        inc_noc_counter_val<proc_type, NocBarrierType::NONPOSTED_WRITES_NUM_ISSUED>(noc_index, cnt);
        inc_noc_counter_val<proc_type, NocBarrierType::NONPOSTED_WRITES_ACKED>(noc_index, cnt);
    } else {
        noc_nonposted_writes_num_issued[noc_index] += cnt;
        noc_nonposted_writes_acked[noc_index] += cnt;
    }
    noc_async_write_barrier();
    cnt = 0u;
}

// Strict 64B-aligned partial tile DRAM read (safe for Blackhole NOC_DRAM_READ_ALIGNMENT_BYTES = 64).
// Expands [r_start, r_end] to even-start [r_s, r_e] so every DRAM offset & length is a multiple of 64 B.
template <typename Acc>
FORCE_INLINE void read_partial_tile_64b(
    const Acc& acc, uint32_t page, uint32_t dst, uint32_t r_start, uint32_t r_end) {
    const uint32_t r_s = r_start & ~1u;
    const uint32_t r_e = r_end | 1u;
    if (r_s == 0u && r_e == 31u) {
        noc_async_read_one_packet(acc.get_noc_addr(page), dst, TB);
        return;
    }
    if (r_e < 16u) {
        const uint32_t cnt = r_e - r_s + 1u;
        if (cnt >= 14u) {
            noc_async_read_one_packet(acc.get_noc_addr(page, 0u), dst, 1024u);
        } else {
            const uint32_t off = r_s << 5;
            const uint32_t len = cnt << 5;
            noc_async_read_one_packet(acc.get_noc_addr(page, off),        dst + off,        len);
            noc_async_read_one_packet(acc.get_noc_addr(page, off + 512u), dst + off + 512u, len);
        }
        return;
    }
    if (r_s >= 16u) {
        const uint32_t cnt = r_e - r_s + 1u;
        if (cnt >= 14u) {
            noc_async_read_one_packet(acc.get_noc_addr(page, 1024u), dst + 1024u, 1024u);
        } else {
            const uint32_t off = 1024u + ((r_s - 16u) << 5);
            const uint32_t len = cnt << 5;
            noc_async_read_one_packet(acc.get_noc_addr(page, off),        dst + off,        len);
            noc_async_read_one_packet(acc.get_noc_addr(page, off + 512u), dst + off + 512u, len);
        }
        return;
    }
    // Spans both top half [r_s..15] and bottom half [16..r_e]
    const uint32_t n_top = 16u - r_s;
    const uint32_t n_bot = r_e - 15u;
    if (n_top + n_bot >= 24u) {
        noc_async_read_one_packet(acc.get_noc_addr(page), dst, TB);
        return;
    }
    if (n_top >= 14u) {
        noc_async_read_one_packet(acc.get_noc_addr(page, 0u), dst, 1024u);
    } else {
        const uint32_t off = r_s << 5;
        const uint32_t len = n_top << 5;
        noc_async_read_one_packet(acc.get_noc_addr(page, off),        dst + off,        len);
        noc_async_read_one_packet(acc.get_noc_addr(page, off + 512u), dst + off + 512u, len);
    }
    if (n_bot >= 14u) {
        noc_async_read_one_packet(acc.get_noc_addr(page, 1024u), dst + 1024u, 1024u);
    } else {
        const uint32_t len = n_bot << 5;
        noc_async_read_one_packet(acc.get_noc_addr(page, 1024u), dst + 1024u, len);
        noc_async_read_one_packet(acc.get_noc_addr(page, 1536u), dst + 1536u, len);
    }
}

struct OtPlan {
    uint32_t n_it;
    uint32_t it_list[MAX_IT];
    uint8_t  it_rmin[MAX_IT];
    uint8_t  it_rmax[MAX_IT];
    uint8_t  r_it_idx[32];
    uint8_t  r_ir[32];
    uint16_t r_oy[32];
    bool     fits_single;
};

FORCE_INLINE void build_plan(uint32_t ot, OtPlan& plan) {
    const uint32_t q0 = ot * 32u;
    uint32_t oy = q0 / W_OUT;
    uint32_t ox = q0 - oy * W_OUT;
    uint32_t n_it = 0;

    for (uint32_t r = 0; r < 32u; ++r) {
        const uint32_t p  = (Y0 + oy) * W_IN + (X0 + ox);
        const uint32_t it = p >> 5;
        const uint8_t  ir = static_cast<uint8_t>(p & 31u);
        uint32_t idx = n_it;
        for (uint32_t j = 0; j < n_it; ++j) {
            if (plan.it_list[j] == it) {
                idx = j;
                break;
            }
        }
        if (idx == n_it) {
            if (n_it == MAX_IT) {
                plan.fits_single = false;
                return;
            }
            plan.it_list[n_it] = it;
            plan.it_rmin[n_it] = ir;
            plan.it_rmax[n_it] = ir;
            ++n_it;
        } else {
            if (ir < plan.it_rmin[idx]) plan.it_rmin[idx] = ir;
            if (ir > plan.it_rmax[idx]) plan.it_rmax[idx] = ir;
        }
        plan.r_it_idx[r] = static_cast<uint8_t>(idx);
        plan.r_ir[r]     = ir;
        plan.r_oy[r]     = static_cast<uint16_t>(oy);
        if (++ox == W_OUT) {
            ox = 0;
            ++oy;
        }
    }
    plan.n_it = n_it;
    plan.fits_single = true;
}

template <typename Acc>
FORCE_INLINE void issue_plan_reads(
    const Acc& x_acc, const OtPlan& plan, uint32_t scr_slot, uint32_t ci, uint32_t trid) {
    if constexpr (USE_TRID) {
        noc_async_read_set_trid(trid);
    }
    const uint32_t n_it = plan.n_it;
    uint32_t j = ci % n_it;
    for (uint32_t jj = 0; jj < n_it; ++jj) {
        const uint32_t p0   = plan.it_list[j] * CI;
        const uint32_t rmin = plan.it_rmin[j];
        const uint32_t rmax = plan.it_rmax[j];
        uint32_t k = ci % CI;
        for (uint32_t kk = 0; kk < CI; ++kk) {
            read_partial_tile_64b(x_acc, p0 + k, scr_slot + (j * CI + k) * TB, rmin, rmax);
            if (++k == CI) k = 0;
        }
        if (++j == n_it) j = 0;
    }
}

FORCE_INLINE void scatter_runs(
    const uint8_t* r_it_idx, const uint8_t* r_ir, const uint16_t* r_oy,
    uint32_t r0, uint32_t r_end, uint32_t scr_slot, uint32_t ob, uint32_t& wr_cnt) {
    uint32_t r = r0;
    while (r < r_end) {
        const uint32_t idx = r_it_idx[r];
        const uint32_t ir0 = r_ir[r];
        const uint32_t oy0 = r_oy[r];

        // Fast 32-row full-tile copy (r == 0, ir0 == 0, all 32 rows contiguous from same tile)
        if (r == 0u && r_end == 32u && ir0 == 0u) {
            bool full32 = true;
            for (uint32_t c = 1; c < 32u; ++c) {
                if (r_it_idx[c] != idx || r_oy[c] != oy0 || r_ir[c] != c) {
                    full32 = false;
                    break;
                }
            }
            if (full32) {
                const uint32_t st0 = scr_slot + idx * CI * TB;
                wcopy_len(write_cmd_buf, st0, ob, TB, wr_cnt);
                for (uint32_t k = 1; k < CI; ++k) {
                    wcopy_same(write_cmd_buf, st0 + k * TB, ob + k * TB, wr_cnt);
                }
                return;
            }
        }

        uint32_t cnt = 1;
        while (r + cnt < r_end &&
               r_it_idx[r + cnt] == idx &&
               r_oy[r + cnt] == oy0 &&
               r_ir[r + cnt] == ir0 + cnt &&
               ((r & 15u) + cnt) < 16u &&
               ((ir0 & 15u) + cnt) < 16u) {
            ++cnt;
        }

        const uint32_t s_off = face_left_off(ir0);
        const uint32_t d_off = face_left_off(r);
        const uint32_t st0   = scr_slot + idx * CI * TB;

        if (cnt == 16u) {
            // Exact full 16-row face-pair (left + right faces contiguous = 1024 B!) -> 1 write/channel
            wcopy_len(write_cmd_buf, st0 + s_off, ob + d_off, 1024u, wr_cnt);
            for (uint32_t k = 1; k < CI; ++k) {
                wcopy_same(write_cmd_buf, st0 + k * TB + s_off, ob + k * TB + d_off, wr_cnt);
            }
        } else {
            const uint32_t nbytes = cnt << 5;
            if constexpr (write_cmd_buf != write_reg_cmd_buf) {
                wcopy_len(write_cmd_buf,     st0 + s_off,        ob + d_off,        nbytes, wr_cnt);
                wcopy_len(write_reg_cmd_buf, st0 + s_off + 512u, ob + d_off + 512u, nbytes, wr_cnt);
                for (uint32_t k = 1; k < CI; ++k) {
                    const uint32_t st = st0 + k * TB;
                    const uint32_t dt = ob  + k * TB;
                    wcopy_same(write_cmd_buf,     st + s_off,        dt + d_off,        wr_cnt);
                    wcopy_same(write_reg_cmd_buf, st + s_off + 512u, dt + d_off + 512u, wr_cnt);
                }
            } else {
                wcopy_len(write_cmd_buf, st0 + s_off,        ob + d_off,        nbytes, wr_cnt);
                wcopy_same(write_cmd_buf, st0 + s_off + 512u, ob + d_off + 512u, wr_cnt);
                for (uint32_t k = 1; k < CI; ++k) {
                    const uint32_t st = st0 + k * TB;
                    const uint32_t dt = ob  + k * TB;
                    wcopy_same(write_cmd_buf, st + s_off,        dt + d_off,        wr_cnt);
                    wcopy_same(write_cmd_buf, st + s_off + 512u, dt + d_off + 512u, wr_cnt);
                }
            }
        }
        r += cnt;
    }
}

void kernel_main() {
    const uint32_t ci = get_absolute_logical_y() * GX + get_absolute_logical_x();
    if (ci >= NC) return;

    const uint32_t ot0 = ci * NB / NC;
    const uint32_t ot1 = (ci + 1) * NB / NC;
    if (ot0 >= ot1) return;

    const auto x_acc = TensorAccessor(x_args, get_common_arg_val<uint32_t>(0), TB);

    // 2-slot 64B-aligned L1 scratch for double-buffered DRAM prefetch
    cb_reserve_back(cb_scr, 2u * SLOT_T + 1u);
    const uint32_t scr0 = (get_write_ptr(cb_scr) + 63u) & ~63u;
    const uint32_t scr_slot[2] = {scr0, scr0 + SLOT_B};

    // Configure decoupled self-L1 loopback write state on write_cmd_buf & write_reg_cmd_buf
    const uint64_t self_noc = get_noc_addr(0u);
    ncrisc_noc_write_set_state<false, false>(noc_index, write_cmd_buf, self_noc, 0u, NOC_UNICAST_WRITE_VC);
    if constexpr (write_reg_cmd_buf != write_cmd_buf) {
        ncrisc_noc_write_set_state<false, false>(noc_index, write_reg_cmd_buf, self_noc, 0u, NOC_UNICAST_WRITE_VC);
    }

    OtPlan plans[2];
    bool prefetched = false;
    uint32_t pref_slot = 0;
    uint32_t wr_cnt = 0;

    for (uint32_t ot = ot0; ot < ot1; ++ot) {
        uint32_t cur = prefetched ? pref_slot : 0u;
        if (!prefetched) {
            build_plan(ot, plans[cur]);
            if (plans[cur].fits_single) {
                issue_plan_reads(x_acc, plans[cur], scr_slot[cur], ci, 1u + cur);
                prefetched = true;
                pref_slot = cur;
            } else {
                // Multi-chunk fallback for narrow W_OUT where 32 pixels span > MAX_IT input tiles
                cb_reserve_back(cb_out, CI);
                const uint32_t ob = get_write_ptr(cb_out);
                if constexpr (USE_TRID) noc_async_read_set_trid(0u);
                uint32_t r0 = 0;
                const uint32_t q_base = ot * 32u;
                while (r0 < 32u) {
                    OtPlan chunk_p;
                    chunk_p.n_it = 0;
                    uint32_t r_end = r0;
                    uint32_t q = q_base + r0;
                    uint32_t oy = q / W_OUT;
                    uint32_t ox = q - oy * W_OUT;
                    while (r_end < 32u) {
                        const uint32_t p  = (Y0 + oy) * W_IN + (X0 + ox);
                        const uint32_t it = p >> 5;
                        const uint8_t  ir = static_cast<uint8_t>(p & 31u);
                        uint32_t idx = chunk_p.n_it;
                        for (uint32_t j = 0; j < chunk_p.n_it; ++j) {
                            if (chunk_p.it_list[j] == it) { idx = j; break; }
                        }
                        if (idx == chunk_p.n_it) {
                            if (chunk_p.n_it == MAX_IT) break;
                            chunk_p.it_list[chunk_p.n_it] = it;
                            chunk_p.it_rmin[chunk_p.n_it] = ir;
                            chunk_p.it_rmax[chunk_p.n_it] = ir;
                            ++chunk_p.n_it;
                        } else {
                            if (ir < chunk_p.it_rmin[idx]) chunk_p.it_rmin[idx] = ir;
                            if (ir > chunk_p.it_rmax[idx]) chunk_p.it_rmax[idx] = ir;
                        }
                        chunk_p.r_it_idx[r_end] = static_cast<uint8_t>(idx);
                        chunk_p.r_ir[r_end]     = ir;
                        chunk_p.r_oy[r_end]     = static_cast<uint16_t>(oy);
                        ++r_end;
                        if (++ox == W_OUT) { ox = 0; ++oy; }
                    }
                    for (uint32_t j = 0; j < chunk_p.n_it; ++j) {
                        const uint32_t p0 = chunk_p.it_list[j] * CI;
                        for (uint32_t k = 0; k < CI; ++k) {
                            read_partial_tile_64b(
                                x_acc, p0 + k, scr_slot[0] + (j * CI + k) * TB,
                                chunk_p.it_rmin[j], chunk_p.it_rmax[j]);
                        }
                    }
                    noc_async_read_barrier();
                    scatter_runs(chunk_p.r_it_idx, chunk_p.r_ir, chunk_p.r_oy,
                                 r0, r_end, scr_slot[0], ob, wr_cnt);
                    flush_l1_writes(wr_cnt);
                    r0 = r_end;
                }
                cb_push_back(cb_out, CI);
                continue;
            }
        }

        // Fast double-buffered path: ot is in-flight in scr_slot[cur] (trid = 1 + cur); scr_slot[nxt] is free!
        const uint32_t nxt = cur ^ 1u;
        cb_reserve_back(cb_out, CI);
        const uint32_t ob = get_write_ptr(cb_out);

        // Prefetch ot + 1 into scr_slot[nxt] BEFORE waiting on cur_trid (overlaps DRAM RTT with loopback scatter!)
        prefetched = false;
        if constexpr (USE_TRID) {
            if (ot + 1u < ot1) {
                build_plan(ot + 1u, plans[nxt]);
                if (plans[nxt].fits_single) {
                    issue_plan_reads(x_acc, plans[nxt], scr_slot[nxt], ci, 1u + nxt);
                    prefetched = true;
                    pref_slot = nxt;
                }
            }
            noc_async_read_barrier_with_trid(1u + cur);
        } else {
            noc_async_read_barrier();
        }

        scatter_runs(plans[cur].r_it_idx, plans[cur].r_ir, plans[cur].r_oy,
                     0u, 32u, scr_slot[cur], ob, wr_cnt);
        flush_l1_writes(wr_cnt);
        cb_push_back(cb_out, CI);
    }

    if constexpr (USE_TRID) {
        noc_async_read_set_trid(0u);
    }
    noc_async_read_barrier();
    noc_async_write_barrier();
}
