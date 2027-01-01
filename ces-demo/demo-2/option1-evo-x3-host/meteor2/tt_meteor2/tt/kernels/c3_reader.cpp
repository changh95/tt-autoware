// SPDX-License-Identifier: Apache-2.0
// conv3x3 v3 (Wave 4G, BOS Eagle-N A0), reader (NCRISC):
//   - Decoupled L1-to-L1 NOC loopback writes (ncrisc_noc_write_with_state ping-ponging write_cmd_buf +
//     write_reg_cmd_buf) eliminating read-channel contention with DRAM prefetch AND pushing cur to TRISC
//     immediately after flush_l1_writes while nxt's DRAM prefetch stays in flight!
//   - Native bfloat8_b weight + cb_eye support (W_BFP8=1 -> W_TB=1088 B, 64B-aligned COOP_W 2D ring allgather).
//   - Compact 1-tile cb_one when ONE_BLK == 1 (CT_ >= RT_MM).
//   - Cold helpers marked static __attribute__((noinline)) to keep binary size well under 70 KiB.
#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "rb3_c3_common.h"

constexpr uint32_t U       = get_compile_time_arg_val(0);
constexpr uint32_t NC      = get_compile_time_arg_val(1);
constexpr uint32_t GX      = get_compile_time_arg_val(2);
constexpr uint32_t GY      = get_compile_time_arg_val(3);
constexpr uint32_t H       = get_compile_time_arg_val(4);
constexpr uint32_t CT      = get_compile_time_arg_val(5);
constexpr uint32_t CI      = get_compile_time_arg_val(6);
constexpr uint32_t CO      = get_compile_time_arg_val(7);
constexpr uint32_t cb_w    = get_compile_time_arg_val(8);
constexpr uint32_t cb_x0   = get_compile_time_arg_val(9);   // 4 consecutive CBs
constexpr uint32_t cb_res  = get_compile_time_arg_val(10);
constexpr uint32_t cb_one  = get_compile_time_arg_val(11);
constexpr uint32_t cb_e    = get_compile_time_arg_val(12);  // edge scratch, 2 x 2 KB
constexpr uint32_t cb_eye  = get_compile_time_arg_val(13);  // compact identity CB (used iff USE_EYE == 1)
constexpr uint32_t WT      = get_compile_time_arg_val(14);  // weight tiles loaded into cb_w
constexpr uint32_t HAS_RES = get_compile_time_arg_val(15);
constexpr uint32_t USE_EYE = get_compile_time_arg_val(16);
constexpr uint32_t RT      = get_compile_time_arg_val(17);  // column tiles per unit (reader/shift group)
constexpr uint32_t RT_MM   = get_compile_time_arg_val(18);  // column tiles per compute DEST pass (<= RT)
constexpr uint32_t CT_     = get_compile_time_arg_val(19);  // output channel tiles per compute DEST pass
constexpr uint32_t COOP_W  = get_compile_time_arg_val(20);
constexpr uint32_t NRECT   = get_compile_time_arg_val(21);
constexpr uint32_t W_BFP8  = get_compile_time_arg_val(22);  // 1: bfloat8_b weights & cb_eye (1088 B/tile)
constexpr uint32_t ONE_BLK = get_compile_time_arg_val(23);  // 1 if CT_ >= RT_MM else (RT_MM-1)*3*CI + 1
constexpr auto x_args      = TensorAccessorArgs<24>();
constexpr auto w_args      = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
constexpr auto r_args      = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
constexpr auto eye_args    = TensorAccessorArgs<r_args.next_compile_time_args_offset()>();

constexpr uint32_t TB         = RB3_TB;
constexpr uint32_t W_TB       = (W_BFP8 != 0u) ? RB3_TB_BFP8 : RB3_TB;
constexpr uint32_t ONE        = RB3_ONE_VAL;
constexpr uint32_t G          = CT / RT;
constexpr uint32_t ROWT       = 3u * CI * RT;
constexpr uint32_t RES_BLK    = (RT - 1u) * 3u * CI + CO;
constexpr bool     SINGLE_RES = (CT_ >= RT_MM);
constexpr uint32_t EYE_T      = SINGLE_RES ? 1u : (2u * CT_ - 1u);

FORCE_INLINE uint64_t safe_mcast_addr(uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1, uint32_t addr) {
    if (noc_index == 0) {
        return get_noc_multicast_addr(x0, y0, x1, y1, addr);
    }
    return get_noc_multicast_addr(x1, y1, x0, y0, addr);
}

FORCE_INLINE void lcopy(uint32_t src, uint32_t dst, uint32_t n) {
    noc_async_read(get_noc_addr(src), dst, n);
}

FORCE_INLINE void wcopy_len(uint32_t cbuf, uint32_t src, uint32_t dst, uint32_t n, uint32_t& cnt) {
    ncrisc_noc_write_with_state<noc_mode, false, false, false>(noc_index, cbuf, src, dst, n);
    ++cnt;
}

FORCE_INLINE void wcopy_same(uint32_t cbuf, uint32_t src, uint32_t dst, uint32_t& cnt) {
    ncrisc_noc_write_with_state<noc_mode, false, false, true>(noc_index, cbuf, src, dst);
    ++cnt;
}

FORCE_INLINE void flush_l1_writes(uint32_t& cnt) {
    if (cnt == 0u) {
        return;
    }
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

static __attribute__((noinline)) void init_self_write_state() {
    const uint64_t self_noc_addr = get_noc_addr(0u);
    ncrisc_noc_write_set_state<false, false>(noc_index, write_cmd_buf, self_noc_addr, 0u, NOC_UNICAST_WRITE_VC);
    if constexpr (write_reg_cmd_buf != write_cmd_buf) {
        ncrisc_noc_write_set_state<false, false>(
            noc_index, write_reg_cmd_buf, self_noc_addr, 0u, NOC_UNICAST_WRITE_VC);
    }
}

FORCE_INLINE void zero32(uint32_t dst) {
    volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst);
    for (uint32_t q = 0; q < 8u; ++q) p[q] = 0u;
}

static __attribute__((noinline)) void zero_tile(uint32_t dst) {
    volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst);
    for (uint32_t q = 0; q < TB / 4u; ++q) p[q] = 0u;
}

FORCE_INLINE void set_tile_bf16(uint32_t tile_base, uint32_t row, uint32_t col, uint16_t val) {
    const uint32_t face = ((row >> 4) << 1) | (col >> 4);
    const uint32_t idx  = (face << 8) + ((row & 15u) << 4) + (col & 15u);
    volatile tt_l1_ptr uint16_t* p = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(tile_base);
    p[idx] = val;
}

// Build L and R tiles for RT centre column tiles via decoupled dual-cmd_buf L1 loopback writes.
static __attribute__((noinline)) void build_row_shifts(uint32_t c0, uint32_t base, uint32_t es, uint32_t& cnt) {
    const bool has_left  = (c0 > 0u);
    const bool has_right = (c0 + RT < CT);

    // Pass 1: 480 B interior face shifts
    bool p480 = false;
    for (uint32_t r = 0; r < RT; ++r) {
        for (uint32_t k = 0; k < CI; ++k) {
            const uint32_t L = base + ((r * 3u + 0u) * CI + k) * TB;
            const uint32_t C = base + ((r * 3u + 1u) * CI + k) * TB;
            const uint32_t R = base + ((r * 3u + 2u) * CI + k) * TB;
            if (!p480) {
                wcopy_len(write_cmd_buf,     C + 0u,   L + 32u,  480u, cnt);
                wcopy_len(write_reg_cmd_buf, C + 512u, L + 544u, 480u, cnt);
                p480 = true;
            } else {
                wcopy_same(write_cmd_buf,     C + 0u,   L + 32u,  cnt);
                wcopy_same(write_reg_cmd_buf, C + 512u, L + 544u, cnt);
            }
            wcopy_same(write_cmd_buf,     C + 1024u, L + 1056u, cnt);
            wcopy_same(write_reg_cmd_buf, C + 1536u, L + 1568u, cnt);
            wcopy_same(write_cmd_buf,     C + 32u,   R + 0u,    cnt);
            wcopy_same(write_reg_cmd_buf, C + 544u,  R + 512u,  cnt);
            wcopy_same(write_cmd_buf,     C + 1056u, R + 1024u, cnt);
            wcopy_same(write_reg_cmd_buf, C + 1568u, R + 1536u, cnt);
        }
    }

    // Pass 2: 32 B cross-face + neighbor/edge loopback writes
    bool p32 = false;
    for (uint32_t r = 0; r < RT; ++r) {
        for (uint32_t k = 0; k < CI; ++k) {
            const uint32_t L = base + ((r * 3u + 0u) * CI + k) * TB;
            const uint32_t C = base + ((r * 3u + 1u) * CI + k) * TB;
            const uint32_t R = base + ((r * 3u + 2u) * CI + k) * TB;
            const uint32_t e = es + k * 256u;

            if (!p32) {
                wcopy_len(write_cmd_buf,     C + 480u, L + 1024u, 32u, cnt);
                wcopy_len(write_reg_cmd_buf, C + 992u, L + 1536u, 32u, cnt);
                p32 = true;
            } else {
                wcopy_same(write_cmd_buf,     C + 480u, L + 1024u, cnt);
                wcopy_same(write_reg_cmd_buf, C + 992u, L + 1536u, cnt);
            }
            wcopy_same(write_cmd_buf,     C + 1024u, R + 480u, cnt);
            wcopy_same(write_reg_cmd_buf, C + 1536u, R + 992u, cnt);

            if (r > 0u) {
                const uint32_t P = base + (((r - 1u) * 3u + 1u) * CI + k) * TB;
                wcopy_same(write_cmd_buf,     P + 1504u, L + 0u,   cnt);
                wcopy_same(write_reg_cmd_buf, P + 2016u, L + 512u, cnt);
            } else if (has_left) {
                wcopy_same(write_cmd_buf,     e + 160u, L + 0u,   cnt);
                wcopy_same(write_reg_cmd_buf, e + 224u, L + 512u, cnt);
            } else {
                zero32(L + 0u);
                zero32(L + 512u);
            }

            if (r + 1u < RT) {
                const uint32_t Q = base + (((r + 1u) * 3u + 1u) * CI + k) * TB;
                wcopy_same(write_cmd_buf,     Q + 0u,   R + 1504u, cnt);
                wcopy_same(write_reg_cmd_buf, Q + 512u, R + 2016u, cnt);
            } else if (has_right) {
                wcopy_same(write_cmd_buf,     e + 0u,  R + 1504u, cnt);
                wcopy_same(write_reg_cmd_buf, e + 64u, R + 2016u, cnt);
            } else {
                zero32(R + 1504u);
                zero32(R + 2016u);
            }
        }
    }
}

struct Row {
    uint32_t slot;
    uint32_t page0;
    uint32_t c0;
    uint32_t y;
    uint32_t n;
    uint32_t seg_ya, seg_yb;
};

void kernel_main() {
    const uint32_t lx = get_absolute_logical_x();
    const uint32_t ly = get_absolute_logical_y();
    const uint32_t ci = ly * GX + lx;
    if (ci >= NC) return;

    const auto x_acc   = TensorAccessor(x_args,   get_common_arg_val<uint32_t>(0), TB);
    const auto w_acc   = TensorAccessor(w_args,   get_common_arg_val<uint32_t>(1), W_TB);
    const auto r_acc   = TensorAccessor(r_args,   get_common_arg_val<uint32_t>(2), TB);
    const auto eye_acc = TensorAccessor(eye_args, get_common_arg_val<uint32_t>(3), W_TB);

    cb_reserve_back(cb_w, WT);
    const uint32_t wb = get_write_ptr(cb_w);

    auto init_constants = [&]() {
        // Ones tiles: 1 tile when ONE_BLK == 1, else RT_MM tiles at stride 3*CI
        cb_reserve_back(cb_one, ONE_BLK);
        const uint32_t ob = get_write_ptr(cb_one);
        zero_tile(ob);
        volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ob);
        for (uint32_t r = 0; r < 16u; ++r) {
            p[r * 8u]                 = ONE;  // face 0 row r, col 0
            p[(1024u + r * 32u) / 4u] = ONE;  // face 2 row r, col 0
        }
        if constexpr (ONE_BLK > 1u) {
            for (uint32_t t = 1u; t < RT_MM; ++t) {
                lcopy(ob, ob + t * 3u * CI * TB, TB);
            }
        }

        if constexpr (USE_EYE != 0) {
            cb_reserve_back(cb_eye, EYE_T);
            const uint32_t eyeb = get_write_ptr(cb_eye);
            if constexpr (W_BFP8 != 0u) {
                for (uint32_t t = 0; t < EYE_T; ++t) {
                    noc_async_read(eye_acc.get_noc_addr(t), eyeb + t * W_TB, W_TB);
                }
            } else if constexpr (SINGLE_RES) {
                zero_tile(eyeb);
                for (uint32_t r = 0; r < 32u; ++r) {
                    set_tile_bf16(eyeb, r, r, (uint16_t)ONE);
                }
            } else {
                const uint32_t mid = CT_ - 1u;
                zero_tile(eyeb);
                if (mid != 0u) zero_tile(eyeb + mid * TB);
                for (uint32_t r = 0; r < 32u; ++r) {
                    set_tile_bf16(eyeb + mid * TB, r, r, (uint16_t)ONE);
                }
                for (uint32_t t = 1u; t < EYE_T; ++t) {
                    if (t == mid) continue;
                    lcopy(eyeb, eyeb + t * TB, TB);
                }
            }
        }
    };

    // ---- Load W (all NC cores participate in COOP_W before checking u0 >= u1!) ----
    if constexpr (COOP_W != 0 && NC > 1) {
        uint32_t core_xy[NC];
        for (uint32_t c = 0; c < NC; ++c) {
            core_xy[c] = get_common_arg_val<uint32_t>(4u + c);
        }
        uint32_t rx0[4], ry0[4], rx1[4], ry1[4], rn[4];
        for (uint32_t r = 0; r < NRECT; ++r) {
            const uint32_t b = 4u + NC + 4u * r;
            rx0[r] = get_common_arg_val<uint32_t>(b + 0u);
            ry0[r] = get_common_arg_val<uint32_t>(b + 1u);
            rx1[r] = get_common_arg_val<uint32_t>(b + 2u);
            ry1[r] = get_common_arg_val<uint32_t>(b + 3u);
            rn[r]  = (rx1[r] - rx0[r] + 1u) * (ry1[r] - ry0[r] + 1u);
        }

        const uint32_t c0_x       = core_xy[0] >> 16;
        const uint32_t c0_y       = core_xy[0] & 0xFFFFu;
        const uint32_t col_nxt_y  = (noc_index == 0) ? ((ly + 1u) % GY) : ((ly + GY - 1u) % GY);
        const uint32_t row_nxt_x  = (noc_index == 0) ? ((lx + 1u) % GX) : ((lx + GX - 1u) % GX);
        const uint32_t col_nxt_xy = core_xy[col_nxt_y * GX + lx];
        const uint32_t row_nxt_xy = core_xy[ly * GX + row_nxt_x];
        const uint32_t cn_x       = col_nxt_xy >> 16;
        const uint32_t cn_y       = col_nxt_xy & 0xFFFFu;
        const uint32_t rn_x       = row_nxt_xy >> 16;
        const uint32_t rn_y       = row_nxt_xy & 0xFFFFu;

        const uint32_t sem_w_arr_addr = get_semaphore(SEM_W_ARR);
        const uint32_t sem_w_go_addr  = get_semaphore(SEM_W_GO);
        const uint32_t sem_w_col_addr = get_semaphore(SEM_W_COL);
        const uint32_t sem_w_row_addr = get_semaphore(SEM_W_ROW);
        volatile tt_l1_ptr uint32_t* sem_w_arr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_w_arr_addr);
        volatile tt_l1_ptr uint32_t* sem_w_go  = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_w_go_addr);
        volatile tt_l1_ptr uint32_t* sem_w_col = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_w_col_addr);
        volatile tt_l1_ptr uint32_t* sem_w_row = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_w_row_addr);

        auto w_barrier = [&](uint32_t gen, bool is_final) {
            if (ci == 0u) {
                noc_semaphore_wait_min(sem_w_arr, gen * (NC - 1u));
                if (is_final) noc_semaphore_set(sem_w_arr, 0u);
                noc_semaphore_set(sem_w_go, gen);
                for (uint32_t r = 0; r < NRECT; ++r) {
                    const bool inside = (c0_x >= rx0[r] && c0_x <= rx1[r] && c0_y >= ry0[r] && c0_y <= ry1[r]);
                    const uint32_t nd = inside ? (rn[r] - 1u) : rn[r];
                    if (nd > 0u) {
                        noc_semaphore_set_multicast(
                            sem_w_go_addr, safe_mcast_addr(rx0[r], ry0[r], rx1[r], ry1[r], sem_w_go_addr), nd);
                    }
                }
                if (is_final) {
                    noc_async_write_barrier();
                    noc_semaphore_set(sem_w_go, 0u);
                } else {
                    noc_async_writes_flushed();
                }
            } else {
                noc_semaphore_inc(get_noc_addr(c0_x, c0_y, sem_w_arr_addr), 1u);
                noc_semaphore_wait_min(sem_w_go, gen);
                if (is_final) noc_semaphore_set(sem_w_go, 0u);
            }
        };

        auto col_t0 = [](uint32_t x) -> uint32_t { return x * WT / GX; };
        auto cell_t0 = [](uint32_t x, uint32_t y) -> uint32_t {
            const uint32_t c0 = x * WT / GX;
            const uint32_t c1 = (x + 1u) * WT / GX;
            return c0 + y * (c1 - c0) / GY;
        };
        auto cell_t1 = [](uint32_t x, uint32_t y) -> uint32_t {
            const uint32_t c0 = x * WT / GX;
            const uint32_t c1 = (x + 1u) * WT / GX;
            return c0 + (y + 1u) * (c1 - c0) / GY;
        };

        for (uint32_t t = cell_t0(lx, ly); t < cell_t1(lx, ly); ++t) {
            noc_async_read(w_acc.get_noc_addr(t), wb + t * W_TB, W_TB);
        }
        init_constants();
        noc_async_read_barrier();
        w_barrier(1u, false);

        uint32_t cur_y = ly;
        for (uint32_t s = 0; s < GY - 1u; ++s) {
            const uint32_t t0 = cell_t0(lx, cur_y);
            const uint32_t t1 = cell_t1(lx, cur_y);
            if (t1 > t0) {
                const uint32_t a = wb + t0 * W_TB;
                noc_async_write(a, get_noc_addr(cn_x, cn_y, a), (t1 - t0) * W_TB);
            }
            noc_semaphore_inc(get_noc_addr(cn_x, cn_y, sem_w_col_addr), 1u);
            noc_semaphore_wait_min(sem_w_col, s + 1u);
            cur_y = (noc_index == 0) ? ((cur_y + GY - 1u) % GY) : ((cur_y + 1u) % GY);
        }

        uint32_t cur_x = lx;
        for (uint32_t s = 0; s < GX - 1u; ++s) {
            const uint32_t t0 = col_t0(cur_x);
            const uint32_t t1 = col_t0(cur_x + 1u);
            if (t1 > t0) {
                const uint32_t a = wb + t0 * W_TB;
                noc_async_write(a, get_noc_addr(rn_x, rn_y, a), (t1 - t0) * W_TB);
            }
            noc_semaphore_inc(get_noc_addr(rn_x, rn_y, sem_w_row_addr), 1u);
            noc_semaphore_wait_min(sem_w_row, s + 1u);
            cur_x = (noc_index == 0) ? ((cur_x + GX - 1u) % GX) : ((cur_x + 1u) % GX);
        }

        noc_async_write_barrier();
        noc_async_atomic_barrier();
        noc_semaphore_set(sem_w_col, 0u);
        noc_semaphore_set(sem_w_row, 0u);
        w_barrier(2u, true);
    } else {
        for (uint32_t i = 0; i < WT; ++i) {
            const uint32_t t = (i + ci) % WT;
            noc_async_read(w_acc.get_noc_addr(t), wb + t * W_TB, W_TB);
        }
        init_constants();
        noc_async_read_barrier();
    }

    // Program self-write cmd_buf state AFTER COOP_W!
    init_self_write_state();

    cb_push_back(cb_w, WT);
    cb_push_back(cb_one, ONE_BLK);
    if constexpr (USE_EYE != 0) {
        cb_push_back(cb_eye, EYE_T);
    }

    cb_reserve_back(cb_e, 2);
    const uint32_t eb = (get_write_ptr(cb_e) + 63u) & ~63u;

    const uint32_t u0 = ci * U / NC;
    const uint32_t u1 = (ci + 1u) * U / NC;
    if (u0 >= u1) return;

    uint32_t u = u0;
    uint32_t seg_n = 0u, seg_g = 0u, ya = 0u, yb = 0u, ylo = 0u, yhi = 0u, ynext = 0u;
    uint32_t gcount = 0u;
    bool have = false;

    auto next = [&](Row& row) -> bool {
        if (!have || ynext > yhi) {
            if (u >= u1) return false;
            const uint32_t seg = u / H;
            ya = u % H;
            yb = H;
            if (yb - ya > u1 - u) yb = ya + (u1 - u);
            u += yb - ya;
            seg_n = seg / G;
            seg_g = seg % G;
            ylo   = ya ? (ya - 1u) : 0u;
            yhi   = (yb < H) ? yb : (H - 1u);
            ynext = ylo;
            have  = true;
        }
        row.y      = ynext;
        row.slot   = gcount++ & 3u;
        row.n      = seg_n;
        row.c0     = seg_g * RT;
        row.page0  = ((seg_n * H + ynext) * CT + seg_g * RT) * CI;
        row.seg_ya = ya;
        row.seg_yb = yb;
        ++ynext;
        return true;
    };

    auto issue = [&](const Row& row, uint32_t es) -> uint32_t {
        const uint32_t cb = cb_x0 + row.slot;
        cb_reserve_back(cb, ROWT);
        const uint32_t base = get_write_ptr(cb);
        for (uint32_t r = 0; r < RT; ++r) {
            for (uint32_t k = 0; k < CI; ++k) {
                noc_async_read(x_acc.get_noc_addr(row.page0 + r * CI + k),
                               base + ((r * 3u + 1u) * CI + k) * TB, TB);
            }
        }
        for (uint32_t k = 0; k < CI; ++k) {
            if (row.c0 > 0u) {
                const uint32_t lp = row.page0 - CI + k;
                noc_async_read(x_acc.get_noc_addr(lp, 1504u), es + k * 256u + 160u, 32u);
                noc_async_read(x_acc.get_noc_addr(lp, 2016u), es + k * 256u + 224u, 32u);
            }
            if (row.c0 + RT < CT) {
                const uint32_t rp = row.page0 + RT * CI + k;
                noc_async_read(x_acc.get_noc_addr(rp, 0u),   es + k * 256u + 0u,  32u);
                noc_async_read(x_acc.get_noc_addr(rp, 512u), es + k * 256u + 64u, 32u);
            }
        }
        return base;
    };

    Row cur, nxt;
    if (!next(cur)) return;

    uint32_t half = 0u;
    uint32_t base = issue(cur, eb);
    noc_async_read_barrier();

    while (true) {
        const bool more = next(nxt);
        uint32_t nbase  = 0u;
        if (more) {
            nbase = issue(nxt, eb + (half ^ 1u) * TB);
        }

        uint32_t nres = 0u;
        if constexpr (HAS_RES != 0) {
            if (cur.y >= cur.seg_ya && cur.y < cur.seg_yb) {
                nres = 1u;
                cb_reserve_back(cb_res, RES_BLK);
                const uint32_t rb = get_write_ptr(cb_res);
                const uint32_t rp = ((cur.n * H + cur.y) * CT + cur.c0) * CO;
                for (uint32_t r = 0; r < RT; ++r) {
                    for (uint32_t k = 0; k < CO; ++k) {
                        noc_async_read(r_acc.get_noc_addr(rp + r * CO + k),
                                       rb + (r * 3u * CI + k) * TB, TB);
                    }
                }
            }
        }

        // Shift cur on WRITE channel while nxt's DRAM prefetch stays in flight on READ channel!
        uint32_t l_cnt = 0u;
        build_row_shifts(cur.c0, base, eb + half * TB, l_cnt);
        flush_l1_writes(l_cnt);

        // Immediately wake TRISC for cur BEFORE waiting for nxt's DRAM reads!
        cb_push_back(cb_x0 + cur.slot, ROWT);

        if (!more) {
            if constexpr (HAS_RES != 0) {
                if (nres) {
                    noc_async_read_barrier();
                    cb_push_back(cb_res, RES_BLK);
                }
            }
            break;
        }

        noc_async_read_barrier();
        if constexpr (HAS_RES != 0) {
            if (nres) cb_push_back(cb_res, RES_BLK);
        }

        cur  = nxt;
        base = nbase;
        half ^= 1u;
    }
}
