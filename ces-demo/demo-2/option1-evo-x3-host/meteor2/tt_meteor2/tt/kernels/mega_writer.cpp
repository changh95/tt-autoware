// SPDX-License-Identifier: Apache-2.0
// Persistent multi-layer megakernel writer (BRISC) for BOS Eagle-N A0 (mega_conv v4).
// v4 upgrades over v3:
//   - MEGA_FLAG_Y_ALIGNED fast path for internal row-aligned scratch buffers: 1x 2048B aligned
//     DRAM write per interior tile + exact partial tail writes (ZERO padding waste, ZERO face
//     splits, ZERO odd-width alignment stalls!).
//   - Coalesced 2048B & 1024B writes on aligned full-tile and half-tile runs of external buffers
//     (cuts external writer NOC transaction count by ~2x).
//   - Batched double-buffered 2-slot alignment staging (WR_ST_TILES = 6) for odd external W_out
//     (e.g. bev.mega_trunk b1/up_lat W=125), cutting odd-width NOC barriers by ~6x.
#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "mega_common.h"

constexpr uint32_t NUM_LAYERS  = get_compile_time_arg_val(0);
constexpr uint32_t NC          = get_compile_time_arg_val(1);
constexpr uint32_t GX          = get_compile_time_arg_val(2);
constexpr uint32_t DESC_TILES  = get_compile_time_arg_val(3);
constexpr uint32_t OUT_SLOT    = get_compile_time_arg_val(4);
constexpr uint32_t NRECT       = get_compile_time_arg_val(5);
constexpr uint32_t WR_ST_TILES = get_compile_time_arg_val(6);
constexpr auto dram_args       = TensorAccessorArgs<7>();
constexpr auto desc_args       = TensorAccessorArgs<dram_args.next_compile_time_args_offset()>();

FORCE_INLINE uint64_t safe_mcast_addr(uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1, uint32_t addr) {
    if (noc_index == 0) {
        return get_noc_multicast_addr(x0, y0, x1, y1, addr);
    }
    return get_noc_multicast_addr(x1, y1, x0, y0, addr);
}

FORCE_INLINE void lcopy(uint32_t src, uint32_t dst, uint32_t n) {
    noc_async_read(get_noc_addr(src), dst, n);
}

FORCE_INLINE uint32_t row_off(uint32_t a) {
    return ((a >> 4) << 10) + ((a & 15u) << 5);
}

struct WrStagingJob {
    uint32_t l1_addr;
    uint64_t dram_addr;
    uint32_t len;
};

// Direct aligned/coalesced write of rows a .. a + n - 1 of L1 tile src -> rows d .. d + n - 1 of DRAM page.
// Precondition: ((a ^ d) & 1u) == 0 (so every face run has matching 64B alignment).
template <typename Acc>
static __attribute__((noinline)) void rows_wr_aligned(const Acc& acc, uint32_t src, uint32_t a, uint32_t page, uint32_t d, uint32_t n) {
    if (a == 0u && d == 0u && n == 32u) {
        noc_async_write(src, acc.get_noc_addr(page), MEGA_TB);
        return;
    }
    while (n) {
        uint32_t run      = n;
        const uint32_t ra = 16u - (a & 15u);
        const uint32_t rd = 16u - (d & 15u);
        if (run > ra) run = ra;
        if (run > rd) run = rd;
        const uint32_t so  = row_off(a);
        const uint32_t dof = row_off(d);
        if (run == 16u) {
            // (a & 15) == 0 and (d & 15) == 0 -> Face 0+1 or Face 2+3 are 1024 B contiguous!
            noc_async_write(src + so, acc.get_noc_addr(page, dof), 1024u);
        } else {
            const uint32_t bytes = run << 5;
            noc_async_write(src + so,        acc.get_noc_addr(page, dof),        bytes);
            noc_async_write(src + so + 512u, acc.get_noc_addr(page, dof + 512u), bytes);
        }
        a += run;
        d += run;
        n -= run;
    }
}

// Queue all misaligned face runs of one (src, a, page, d, n) segment into a 4096 B staging slot
// (4 x 1024 B sub-slots, max 4 runs across both t0 and t0+1 pages for a single tile).
template <typename Acc>
static __attribute__((noinline)) void queue_misaligned_seg(
    const Acc& acc, uint32_t src, uint32_t a, uint32_t page, uint32_t d, uint32_t n,
    uint32_t slot_base, uint32_t& run_idx, WrStagingJob* jobs, uint32_t& n_jobs) {
    while (n) {
        uint32_t run      = n;
        const uint32_t ra = 16u - (a & 15u);
        const uint32_t rd = 16u - (d & 15u);
        if (run > ra) run = ra;
        if (run > rd) run = rd;
        const uint32_t so    = row_off(a);
        const uint32_t dof   = row_off(d);
        const uint32_t bytes = run << 5;
        if (((so ^ dof) & 63u) != 0u) {
            // Each face run <= 15 rows = 480 B; off in {0, 32}; fits cleanly in 512 B half-slot.
            const uint32_t off = dof & 63u;
            const uint32_t sb  = slot_base + (run_idx << 10);
            const uint32_t t0  = sb + off;
            const uint32_t t1  = sb + 512u + off;
            lcopy(src + so,        t0, bytes);
            lcopy(src + so + 512u, t1, bytes);
            jobs[n_jobs++] = {t0, acc.get_noc_addr(page, dof),        bytes};
            jobs[n_jobs++] = {t1, acc.get_noc_addr(page, dof + 512u), bytes};
            ++run_idx;
        } else if (run == 16u) {
            noc_async_write(src + so, acc.get_noc_addr(page, dof), 1024u);
        } else {
            noc_async_write(src + so,        acc.get_noc_addr(page, dof),        bytes);
            noc_async_write(src + so + 512u, acc.get_noc_addr(page, dof + 512u), bytes);
        }
        a += run;
        d += run;
        n -= run;
    }
}

// 20-core NOC grid barrier (monotonic gen = 1, 2, ...), using hardware multicast for go signal.
static void grid_barrier(uint32_t ci, uint32_t gen,
                         uint32_t sem_arrive_addr, volatile tt_l1_ptr uint32_t* sem_arrive_ptr,
                         uint32_t sem_go_addr, volatile tt_l1_ptr uint32_t* sem_go_ptr,
                         volatile tt_l1_ptr uint32_t* sem_local_ptr,
                         const uint32_t* core_xy,
                         const uint32_t* rx0, const uint32_t* ry0, const uint32_t* rx1, const uint32_t* ry1,
                         const uint32_t* rn, bool is_final) {
    noc_async_write_barrier();
    if constexpr (NC > 1) {
        const uint32_t c0_x = core_xy[0] >> 16;
        const uint32_t c0_y = core_xy[0] & 0xFFFFu;
        if (ci == 0) {
            noc_semaphore_wait_min(sem_arrive_ptr, gen * (NC - 1u));
            if (is_final) {
                noc_semaphore_set(sem_arrive_ptr, 0);
            }
            noc_semaphore_set(sem_go_ptr, gen);
            for (uint32_t r = 0; r < NRECT; ++r) {
                const bool inside = (c0_x >= rx0[r] && c0_x <= rx1[r] && c0_y >= ry0[r] && c0_y <= ry1[r]);
                const uint32_t nd = inside ? (rn[r] - 1u) : rn[r];
                if (nd > 0) {
                    noc_semaphore_set_multicast(
                        sem_go_addr, safe_mcast_addr(rx0[r], ry0[r], rx1[r], ry1[r], sem_go_addr), nd);
                }
            }
            if (is_final) {
                noc_async_write_barrier();
                noc_semaphore_set(sem_go_ptr, 0);
            } else {
                noc_async_writes_flushed();
                noc_semaphore_set(sem_local_ptr, gen);
            }
        } else {
            noc_semaphore_inc(get_noc_addr(c0_x, c0_y, sem_arrive_addr), 1);
            noc_semaphore_wait_min(sem_go_ptr, gen);
            if (is_final) {
                noc_semaphore_set(sem_go_ptr, 0);
            } else {
                noc_semaphore_set(sem_local_ptr, gen);
            }
        }
    } else {
        if (!is_final) {
            noc_semaphore_set(sem_local_ptr, gen);
        }
    }
}

void kernel_main() {
    const uint32_t ci = get_absolute_logical_y() * GX + get_absolute_logical_x();
    if (ci >= NC) {
        return;
    }

    const uint32_t desc_addr = get_common_arg_val<uint32_t>(0);
    uint32_t core_xy[NC];
    for (uint32_t c = 0; c < NC; ++c) {
        core_xy[c] = get_common_arg_val<uint32_t>(1u + c);
    }
    uint32_t buf_addrs[MEGA_MAX_BUFS];
    for (uint32_t b = 0; b < MEGA_MAX_BUFS; ++b) {
        buf_addrs[b] = get_common_arg_val<uint32_t>(1u + NC + b);
    }
    uint32_t rx0[4], ry0[4], rx1[4], ry1[4], rn[4];
    for (uint32_t r = 0; r < NRECT; ++r) {
        const uint32_t base = 1u + NC + MEGA_MAX_BUFS + 4u * r;
        rx0[r] = get_common_arg_val<uint32_t>(base + 0u);
        ry0[r] = get_common_arg_val<uint32_t>(base + 1u);
        rx1[r] = get_common_arg_val<uint32_t>(base + 2u);
        ry1[r] = get_common_arg_val<uint32_t>(base + 3u);
        rn[r]  = (rx1[r] - rx0[r] + 1u) * (ry1[r] - ry0[r] + 1u);
    }

    const uint32_t sem_arrive_addr = get_semaphore(MEGA_SEM_ARRIVE);
    const uint32_t sem_go_addr     = get_semaphore(MEGA_SEM_GO);
    const uint32_t sem_local_addr  = get_semaphore(MEGA_SEM_LOCAL);
    volatile tt_l1_ptr uint32_t* sem_arrive_ptr =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_arrive_addr);
    volatile tt_l1_ptr uint32_t* sem_go_ptr =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_go_addr);
    volatile tt_l1_ptr uint32_t* sem_local_ptr =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_local_addr);

    // Read descriptor table once at boot
    const auto desc_acc = TensorAccessor(desc_args, desc_addr, MEGA_DESC_BYTES);
    cb_reserve_back(MEGA_CB_DESC_WR, DESC_TILES);
    const uint32_t desc_l1 = get_write_ptr(MEGA_CB_DESC_WR);
    for (uint32_t li = 0; li < NUM_LAYERS; ++li) {
        noc_async_read(desc_acc.get_noc_addr(li), desc_l1 + li * MEGA_DESC_BYTES, MEGA_DESC_BYTES);
    }

    // Reserve WR_ST_TILES (4 when no odd external W_out: 2 align tiles + 1 zero tile + 1 pad;
    // 6 when odd external W_out: 2x2 double-buffered 4096 B align slots + 1 zero tile + 1 pad).
    constexpr uint32_t N_WR_SLOTS = (WR_ST_TILES >= 6u) ? 2u : 1u;
    cb_reserve_back(MEGA_CB_WR_ST, WR_ST_TILES);
    const uint32_t wr_base   = get_write_ptr(MEGA_CB_WR_ST);
    const uint32_t wr_st     = (wr_base + 63u) & ~63u;
    const uint32_t zero_tile = wr_st + (2u * N_WR_SLOTS) * MEGA_TB;
    volatile tt_l1_ptr uint32_t* pz = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(zero_tile);
    for (uint32_t q = 0; q < MEGA_TB / 4u; ++q) {
        pz[q] = 0;
    }
    noc_async_read_barrier();

    const volatile tt_l1_ptr MegaDesc* descs =
        reinterpret_cast<const volatile tt_l1_ptr MegaDesc*>(desc_l1);

    uint32_t barrier_gen = 0;

    for (uint32_t li = 0; li < NUM_LAYERS; ++li) {
        MegaDesc d;
        const volatile tt_l1_ptr uint32_t* src_w =
            reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(&descs[li]);
        uint32_t* dst_w = reinterpret_cast<uint32_t*>(&d);
        for (uint32_t q = 0; q < 23u; ++q) {
            dst_w[q] = src_w[q];
        }

        MegaWorkIter base_iter;
        base_iter.init(d.N, d.H_out, d.W_out, d.RT, ci, NC);

        if (base_iter.has_work()) {
            const auto y_acc       = TensorAccessor(dram_args, buf_addrs[d.y_buf], MEGA_TB);
            const uint32_t CT_out  = (d.W_out + 31u) >> 5;
            const uint32_t NB      = d.CO / d.CT_B;
            const bool aligned_w   = (d.W_out & 31u) == 0u;
            const bool y_aligned   = (d.flags & MEGA_FLAG_Y_ALIGNED) != 0u;
            const uint32_t rem_end = (d.N * d.H_out * d.W_out) & 31u;
            const bool w_all       = (d.flags & MEGA_FLAG_W_ALL) != 0u;

            auto write_block = [&](const MegaSeg& seg, uint32_t y, uint32_t nb) {
                const uint32_t c_base = nb * d.CT_B;
                cb_wait_front(MEGA_CB_OUT, OUT_SLOT);
                const uint32_t rb = get_read_ptr(MEGA_CB_OUT);

                if (y_aligned || aligned_w) {
                    const uint32_t tr0 = (seg.n * d.H_out + y) * CT_out + seg.c0;
                    for (uint32_t r = 0; r < seg.rt_cur; ++r) {
                        const uint32_t j  = seg.c0 + r;
                        const uint32_t nv = (d.W_out - 32u * j < 32u) ? (d.W_out - 32u * j) : 32u;
                        for (uint32_t c = 0; c < d.CT_B; ++c) {
                            const uint32_t src  = rb + (r * d.CT_B + c) * MEGA_TB;
                            const uint32_t page = (tr0 + r) * d.CO + c_base + c;
                            if (nv == 32u) {
                                noc_async_write(src, y_acc.get_noc_addr(page), MEGA_TB);
                            } else if (nv == 16u) {
                                noc_async_write(src, y_acc.get_noc_addr(page), 1024u);
                            } else if (nv < 16u) {
                                const uint32_t nb_lo = nv << 5;
                                noc_async_write(src,        y_acc.get_noc_addr(page, 0u),   nb_lo);
                                noc_async_write(src + 512u, y_acc.get_noc_addr(page, 512u), nb_lo);
                            } else {
                                const uint32_t nb_hi = (nv - 16u) << 5;
                                noc_async_write(src,         y_acc.get_noc_addr(page, 0u),    1024u);
                                noc_async_write(src + 1024u, y_acc.get_noc_addr(page, 1024u), nb_hi);
                                noc_async_write(src + 1536u, y_acc.get_noc_addr(page, 1536u), nb_hi);
                            }
                        }
                    }
                } else {
                    uint32_t cur_slot   = 0u;
                    bool slot_dirty[2]  = {false, false};

                    for (uint32_t r = 0; r < seg.rt_cur; ++r) {
                        const uint32_t j  = seg.c0 + r;
                        const uint32_t nv = (d.W_out - 32u * j < 32u) ? (d.W_out - 32u * j) : 32u;
                        const uint32_t q  = (seg.n * d.H_out + y) * d.W_out + 32u * j;
                        const uint32_t t0 = q >> 5;
                        const uint32_t s  = q & 31u;
                        const uint32_t n0 = (nv < 32u - s) ? nv : (32u - s);
                        const bool is_very_last =
                            (rem_end != 0u) && (seg.n == d.N - 1u) && (y == d.H_out - 1u) && (j == CT_out - 1u);

                        if ((s & 1u) == 0u) {
                            // Even shift: both n0 (0 -> s) and nv-n0 (n0 -> 0) have matching 64B alignment!
                            for (uint32_t c = 0; c < d.CT_B; ++c) {
                                const uint32_t cc  = c_base + c;
                                const uint32_t src = rb + (r * d.CT_B + c) * MEGA_TB;
                                rows_wr_aligned(y_acc, src, 0u, t0 * d.CO + cc, s, n0);
                                if (nv > n0) {
                                    rows_wr_aligned(y_acc, src, n0, (t0 + 1u) * d.CO + cc, 0u, nv - n0);
                                }
                                if (is_very_last) {
                                    const uint32_t t_end = (q + nv - 1u) >> 5;
                                    rows_wr_aligned(y_acc, zero_tile, rem_end, t_end * d.CO + cc, rem_end, 32u - rem_end);
                                }
                            }
                        } else {
                            // Odd shift: batch all misaligned face runs of each tile into 2-slot double-buffered wr_st!
                            for (uint32_t c = 0; c < d.CT_B; ++c) {
                                const uint32_t cc  = c_base + c;
                                const uint32_t src = rb + (r * d.CT_B + c) * MEGA_TB;
                                if (slot_dirty[cur_slot]) {
                                    noc_async_writes_flushed();
                                    slot_dirty[0] = false;
                                    slot_dirty[1] = false;
                                }
                                const uint32_t slot_base = wr_st + cur_slot * (2u * MEGA_TB);
                                WrStagingJob jobs[8];
                                uint32_t run_idx = 0u;
                                uint32_t n_jobs  = 0u;
                                queue_misaligned_seg(y_acc, src, 0u, t0 * d.CO + cc, s, n0,
                                                     slot_base, run_idx, jobs, n_jobs);
                                if (nv > n0) {
                                    queue_misaligned_seg(y_acc, src, n0, (t0 + 1u) * d.CO + cc, 0u, nv - n0,
                                                         slot_base, run_idx, jobs, n_jobs);
                                }
                                if (n_jobs > 0u) {
                                    noc_async_read_barrier();
                                    for (uint32_t k = 0; k < n_jobs; ++k) {
                                        noc_async_write(jobs[k].l1_addr, jobs[k].dram_addr, jobs[k].len);
                                    }
                                    slot_dirty[cur_slot] = true;
                                    if constexpr (N_WR_SLOTS == 2u) {
                                        cur_slot ^= 1u;
                                    }
                                }
                                if (is_very_last) {
                                    const uint32_t t_end = (q + nv - 1u) >> 5;
                                    rows_wr_aligned(y_acc, zero_tile, rem_end, t_end * d.CO + cc, rem_end, 32u - rem_end);
                                }
                            }
                        }
                    }
                }

                noc_async_writes_flushed();
                cb_pop_front(MEGA_CB_OUT, OUT_SLOT);
            };

            if (w_all) {
                MegaWorkIter seg_it = base_iter;
                MegaSeg seg;
                while (seg_it.next(seg)) {
                    for (uint32_t y = seg.ya; y < seg.yb; ++y) {
                        for (uint32_t nb = 0; nb < NB; ++nb) {
                            write_block(seg, y, nb);
                        }
                    }
                }
            } else {
                for (uint32_t nb = 0; nb < NB; ++nb) {
                    MegaWorkIter seg_it = base_iter;
                    MegaSeg seg;
                    while (seg_it.next(seg)) {
                        for (uint32_t y = seg.ya; y < seg.yb; ++y) {
                            write_block(seg, y, nb);
                        }
                    }
                }
            }
        }

        // Synchronize all 20 cores via on-chip NOC barrier before layer li + 1
        if (li + 1u < NUM_LAYERS && (d.flags & MEGA_FLAG_BARRIER)) {
            ++barrier_gen;
            grid_barrier(ci, barrier_gen,
                         sem_arrive_addr, sem_arrive_ptr,
                         sem_go_addr, sem_go_ptr, sem_local_ptr,
                         core_xy, rx0, ry0, rx1, ry1, rn, false);
        }
    }

    // Final barrier + clean semaphore reset to 0 (safe for Metal Trace replay)
    ++barrier_gen;
    grid_barrier(ci, barrier_gen,
                 sem_arrive_addr, sem_arrive_ptr,
                 sem_go_addr, sem_go_ptr, sem_local_ptr,
                 core_xy, rx0, ry0, rx1, ry1, rn, true);
}
