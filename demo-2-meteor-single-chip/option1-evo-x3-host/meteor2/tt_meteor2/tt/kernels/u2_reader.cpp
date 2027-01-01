// SPDX-License-Identifier: Apache-2.0
// up2 v2 (tt/fused.py up2_tile), BRISC reader:
//   1. Supports arbitrary CT (tail group cur_rt <= RT with fixed-slot CB push/pop) and HO in {2*HI, 2*HI - 1}.
//   2. Compact selection-matrix table cb_d (only 2 * (32 >> D_SHIFT) tiles: 4 tiles on WI=144 instead of 64!).
//   3. Exact nt_x read + 1-tile L1 carry-over cache (cb_xc): cuts x DRAM traffic from 4.0x down to 1.0x!
//   4. Zero-copy aligned fast path when sz == 0 (100% of img.up2_lat1, 50% of resize_lat2): reads z/h directly into
//      cb_z and fuses x + z[dy=0] reads under ONE read barrier (5 barriers -> 2 barriers per 2-tile unit!).
//   5. Double-buffered cb_st when sz != 0: overlaps z[dy=1] DRAM read with z[dy=0] seq_cp under one barrier!
//   6. Incremental (n, yi, g) loop (zero per-unit integer divisions) + noc_async_read_one_packet everywhere.
#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

constexpr uint32_t U       = get_compile_time_arg_val(0);   // total work units N * HI * G
constexpr uint32_t NC      = get_compile_time_arg_val(1);
constexpr uint32_t GX      = get_compile_time_arg_val(2);
constexpr uint32_t HI      = get_compile_time_arg_val(3);
constexpr uint32_t WI      = get_compile_time_arg_val(4);
constexpr uint32_t HO      = get_compile_time_arg_val(5);   // 2 * HI or 2 * HI - 1
constexpr uint32_t CI      = get_compile_time_arg_val(6);   // channel tiles of x and output
constexpr uint32_t CT      = get_compile_time_arg_val(7);   // output column tiles per row = ceil(2*WI / 32)
constexpr uint32_t RT      = get_compile_time_arg_val(8);   // max output column tiles per unit
constexpr uint32_t MODE    = get_compile_time_arg_val(9);   // 0: up2(x), 1: + z, 2: + h W + b
constexpr uint32_t CZ      = get_compile_time_arg_val(10);  // channel tiles of z (= CI) / h
constexpr uint32_t TTX     = get_compile_time_arg_val(11);  // stored tile rows of x
constexpr uint32_t TTZ     = get_compile_time_arg_val(12);  // stored tile rows of z / h
constexpr uint32_t cb_d    = get_compile_time_arg_val(13);  // 2 * NUM_D tiles
constexpr uint32_t cb_x    = get_compile_time_arg_val(14);  // 2 * NXS * CI tiles
constexpr uint32_t cb_xc   = get_compile_time_arg_val(15);  // CI tiles: 1-tile L1 carry-over cache for x
constexpr uint32_t cb_z    = get_compile_time_arg_val(16);  // 2 * RT * CZ tiles
constexpr uint32_t cb_st   = get_compile_time_arg_val(17);  // 1 tile (WO%32==0) or 2 * (RT+1) * CZ + 1 tiles
constexpr uint32_t cb_w    = get_compile_time_arg_val(18);  // WT tiles
constexpr uint32_t WT      = get_compile_time_arg_val(19);
constexpr uint32_t cb_one  = get_compile_time_arg_val(20);  // MODE 2: ONE_BLK tiles (tiles r*CZ have col 0 = 1.0)
constexpr uint32_t ONE_BLK = get_compile_time_arg_val(21);
constexpr uint32_t XR      = get_compile_time_arg_val(22);  // valid rows of x's last stored tile (0: all 32)
constexpr uint32_t D_SHIFT = get_compile_time_arg_val(23);  // log2(gcd(WI, 16)) in 0..4
constexpr auto x_args = TensorAccessorArgs<24>();
constexpr auto z_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
constexpr auto w_args = TensorAccessorArgs<z_args.next_compile_time_args_offset()>();

constexpr uint32_t TB         = 2048u;
constexpr uint32_t ONE        = 0x3F80u;
constexpr uint32_t WO         = 2u * WI;
constexpr uint32_t G          = (CT + RT - 1u) / RT;
constexpr uint32_t NXS        = (16u * RT + 30u) / 32u + 1u;
constexpr uint32_t D_STEP     = 1u << D_SHIFT;
constexpr uint32_t NUM_D      = 32u >> D_SHIFT;
constexpr uint32_t D_TILES    = 2u * NUM_D;
constexpr bool     ALIGNED_WO = (WO % 32u) == 0u;
constexpr uint32_t ST_HALF    = (RT + 1u) * CZ;

FORCE_INLINE void lcopy(uint32_t src, uint32_t dst, uint32_t n) {
    noc_async_read_one_packet(get_noc_addr(src), dst, n);
}

FORCE_INLINE void zero_tile_noc(uint64_t zeros, uint32_t dst) {
    for (uint32_t q = 0; q < TB; q += 512u) {
        noc_async_read_one_packet(zeros, dst + q, 512u);
    }
}

FORCE_INLINE uint32_t row_off(uint32_t a) { return ((a >> 4) << 10) + ((a & 15u) << 5); }

FORCE_INLINE void seq_cp(uint32_t sb, uint32_t o, uint32_t dst, uint32_t d, uint32_t n) {
    while (n) {
        uint32_t run = n;
        const uint32_t ro = 16u - (o & 15u);
        const uint32_t rd = 16u - (d & 15u);
        if (run > ro) {
            run = ro;
        }
        if (run > rd) {
            run = rd;
        }
        const uint32_t sa = sb + (o >> 5) * TB + row_off(o & 31u);
        const uint32_t da = dst + row_off(d);
        lcopy(sa, da, run * 32u);
        lcopy(sa + 512u, da + 512u, run * 32u);
        o += run;
        d += run;
        n -= run;
    }
}

FORCE_INLINE void set_one(uint32_t tile, uint32_t row, uint32_t col) {
    volatile tt_l1_ptr uint16_t* p = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(tile);
    p[((row >> 4) * 2u + (col >> 4)) * 256u + (row & 15u) * 16u + (col & 15u)] = ONE;
}

template <typename ZAcc>
FORCE_INLINE void read_z_direct(const ZAcc& z_acc, uint64_t zeros, uint32_t z0, uint32_t cur_rt, uint32_t zb) {
    for (uint32_t r = 0; r < cur_rt; ++r) {
        const uint32_t t_idx = z0 + r;
        for (uint32_t k = 0; k < CZ; ++k) {
            const uint32_t dst = zb + (r * CZ + k) * TB;
            if (t_idx < TTZ) {
                noc_async_read_one_packet(z_acc.get_noc_addr(t_idx * CZ + k), dst, TB);
            } else {
                zero_tile_noc(zeros, dst);
            }
        }
    }
}

template <typename ZAcc>
FORCE_INLINE void read_z_staged(const ZAcc& z_acc, uint64_t zeros, uint32_t z0, uint32_t cur_rt, uint32_t stb) {
    // Staging layout [k][t] for k = 0..CZ-1, t = 0..cur_rt (RT+1 stride per channel tile)
    for (uint32_t k = 0; k < CZ; ++k) {
        const uint32_t sb = stb + k * (RT + 1u) * TB;
        for (uint32_t t = 0; t <= cur_rt; ++t) {
            const uint32_t t_idx = z0 + t;
            if (t_idx < TTZ) {
                noc_async_read_one_packet(z_acc.get_noc_addr(t_idx * CZ + k), sb + t * TB, TB);
            } else {
                zero_tile_noc(zeros, sb + t * TB);
            }
        }
    }
}

void kernel_main() {
    const uint32_t ci = get_absolute_logical_y() * GX + get_absolute_logical_x();
    if (ci >= NC) {
        return;
    }
    const uint32_t u0 = ci * U / NC;
    const uint32_t u1 = (ci + 1u) * U / NC;
    if (u0 >= u1) {
        return;
    }

    const auto x_acc = TensorAccessor(x_args, get_common_arg_val<uint32_t>(0), TB);
    const auto z_acc = TensorAccessor(z_args, get_common_arg_val<uint32_t>(1), TB);
    const auto w_acc = TensorAccessor(w_args, get_common_arg_val<uint32_t>(2), TB);
    const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);

    // ---- Startup: compact D_o selection matrices (2 * NUM_D tiles), weights (WT tiles), col-0 ones (ONE_BLK tiles)
    cb_reserve_back(cb_d, D_TILES);
    const uint32_t db = get_write_ptr(cb_d);
    for (uint32_t q = 0; q < D_TILES * TB; q += 512u) {
        noc_async_read_one_packet(zeros, db + q, 512u);
    }
    if constexpr (MODE != 0) {
        cb_reserve_back(cb_w, WT);
        const uint32_t wb = get_write_ptr(cb_w);
        for (uint32_t i = 0; i < WT; ++i) {
            const uint32_t t = (i + ci) % WT;
            noc_async_read_one_packet(w_acc.get_noc_addr(t), wb + t * TB, TB);
        }
    }
    uint32_t ob = 0u;
    if constexpr (MODE == 2) {
        cb_reserve_back(cb_one, ONE_BLK);
        ob = get_write_ptr(cb_one);
        zero_tile_noc(zeros, ob);
    }
    noc_async_read_barrier();

    for (uint32_t idx = 0; idx < NUM_D; ++idx) {
        const uint32_t o = idx << D_SHIFT;
        for (uint32_t i = 0; i < 32u; ++i) {
            const uint32_t g_row = o + (i >> 1);
            set_one(db + (2u * idx + (g_row >> 5)) * TB, i, g_row & 31u);
        }
    }
    cb_push_back(cb_d, D_TILES);

    if constexpr (MODE == 2) {
        for (uint32_t r = 0; r < 32u; ++r) {
            set_one(ob, r, 0u);
        }
        if constexpr (RT > 1u) {
            for (uint32_t r = 1u; r < RT; ++r) {
                lcopy(ob, ob + (r * CZ) * TB, TB);
            }
            noc_async_read_barrier();
        }
        cb_push_back(cb_one, ONE_BLK);
    }
    if constexpr (MODE != 0) {
        cb_push_back(cb_w, WT);
    }

    // Carry-over 1-tile L1 cache for x
    cb_reserve_back(cb_xc, CI);
    const uint32_t xc_base = get_write_ptr(cb_xc);
    uint32_t cached_tx = 0xFFFFFFFFu;
    bool xc_pending = false;

    // Double-buffered z/h staging (only needed when WO % 32 != 0)
    uint32_t stb0 = 0u, stb1 = 0u;
    if constexpr (MODE != 0 && !ALIGNED_WO) {
        cb_reserve_back(cb_st, 2u * ST_HALF + 1u);
        stb0 = (get_write_ptr(cb_st) + 63u) & ~63u;
        stb1 = stb0 + ST_HALF * TB;
    }

    uint32_t g  = u0 % G;
    uint32_t yi = (u0 / G) % HI;
    uint32_t n  = u0 / (G * HI);

    for (uint32_t u = u0; u < u1; ++u) {
        const uint32_t c0     = g * RT;
        const uint32_t cur_rt = (c0 + RT <= CT) ? RT : (CT - c0);
        const uint32_t ndy    = (HO < 2u * HI && yi == HI - 1u) ? 1u : 2u;

        // Advance coordinates for peek at next unit (zero divisions)
        uint32_t ng = g + 1u, nyi = yi, nn = n;
        if (ng == G) {
            ng = 0u;
            ++nyi;
            if (nyi == HI) {
                nyi = 0u;
                ++nn;
            }
        }

        // Exact number of stored x tiles accessed by D_o across r = 0 .. cur_rt - 1
        const uint32_t qi    = (n * HI + yi) * WI + 16u * c0;
        const uint32_t t0    = qi >> 5;
        const uint32_t s     = qi & 31u;
        const uint32_t o_max = s + 16u * (cur_rt - 1u);
        const uint32_t d_max = o_max & 31u;
        const uint32_t nt_x  = (o_max >> 5) + (d_max > 16u ? 2u : 1u);

        if (xc_pending) {
            noc_async_read_barrier();
            xc_pending = false;
        }

        cb_reserve_back(cb_x, NXS * CI);
        const uint32_t xb = get_write_ptr(cb_x);

        bool read_last_tile_from_dram = false;
        for (uint32_t t = 0; t < nt_x; ++t) {
            const uint32_t tx = t0 + t;
            if (tx == cached_tx) {
                for (uint32_t k = 0; k < CI; ++k) {
                    lcopy(xc_base + k * TB, xb + (t * CI + k) * TB, TB);
                }
            } else if (tx < TTX) {
                if constexpr (XR != 0) {
                    if (tx == TTX - 1u) {
                        read_last_tile_from_dram = true;
                    }
                }
                for (uint32_t k = 0; k < CI; ++k) {
                    noc_async_read_one_packet(x_acc.get_noc_addr(tx * CI + k), xb + (t * CI + k) * TB, TB);
                }
            } else {
                for (uint32_t k = 0; k < CI; ++k) {
                    zero_tile_noc(zeros, xb + (t * CI + k) * TB);
                }
            }
        }

        // Compute whether next unit reuses our last x tile
        const uint32_t last_tx = t0 + nt_x - 1u;
        bool want_cache = false;
        if (u + 1u < u1 && last_tx != cached_tx) {
            const uint32_t next_t0 = ((nn * HI + nyi) * WI + 16u * ng * RT) >> 5;
            want_cache = (next_t0 == last_tx);
        }

        if constexpr (MODE == 0) {
            noc_async_read_barrier();
            if constexpr (XR != 0) {
                if (read_last_tile_from_dram) {
                    const uint32_t t_rel = TTX - 1u - t0;
                    for (uint32_t k = 0; k < CI; ++k) {
                        volatile tt_l1_ptr uint32_t* p =
                            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(xb + (t_rel * CI + k) * TB);
                        for (uint32_t r = XR; r < 32u; ++r) {
                            const uint32_t w0 = row_off(r) >> 2;
                            for (uint32_t q = 0; q < 8u; ++q) {
                                p[w0 + q] = 0u;
                                p[w0 + 128u + q] = 0u;
                            }
                        }
                    }
                }
            }
            cb_push_back(cb_x, NXS * CI);
            if (want_cache) {
                for (uint32_t k = 0; k < CI; ++k) {
                    lcopy(xb + ((nt_x - 1u) * CI + k) * TB, xc_base + k * TB, TB);
                }
                cached_tx = last_tx;
                xc_pending = true;
            }
        } else {
            // Fuse z[dy=0] DRAM reads with x reads under ONE barrier!
            const uint32_t qo0 = (n * HO + 2u * yi) * WO + 32u * c0;
            const uint32_t z0_0 = qo0 >> 5;
            const uint32_t sz0  = ALIGNED_WO ? 0u : (qo0 & 31u);

            uint32_t zb0 = 0u;
            if (sz0 == 0u) {
                cb_reserve_back(cb_z, RT * CZ);
                zb0 = get_write_ptr(cb_z);
                read_z_direct(z_acc, zeros, z0_0, cur_rt, zb0);
            } else {
                read_z_staged(z_acc, zeros, z0_0, cur_rt, stb0);
            }

            noc_async_read_barrier();

            if constexpr (XR != 0) {
                if (read_last_tile_from_dram) {
                    const uint32_t t_rel = TTX - 1u - t0;
                    for (uint32_t k = 0; k < CI; ++k) {
                        volatile tt_l1_ptr uint32_t* p =
                            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(xb + (t_rel * CI + k) * TB);
                        for (uint32_t r = XR; r < 32u; ++r) {
                            const uint32_t w0 = row_off(r) >> 2;
                            for (uint32_t q = 0; q < 8u; ++q) {
                                p[w0 + q] = 0u;
                                p[w0 + 128u + q] = 0u;
                            }
                        }
                    }
                }
            }
            cb_push_back(cb_x, NXS * CI);

            // Launch L1 carry-over copy asynchronously (overlaps with z[dy=1] / seq_cp barrier -> 0 extra barriers!)
            if (want_cache) {
                for (uint32_t k = 0; k < CI; ++k) {
                    lcopy(xb + ((nt_x - 1u) * CI + k) * TB, xc_base + k * TB, TB);
                }
                cached_tx = last_tx;
                xc_pending = true;
            }

            if (sz0 == 0u) {
                cb_push_back(cb_z, RT * CZ);
                if (ndy == 2u) {
                    const uint32_t qo1  = qo0 + WO;
                    const uint32_t z0_1 = qo1 >> 5;
                    const uint32_t sz1  = ALIGNED_WO ? 0u : (qo1 & 31u);
                    if (sz1 == 0u) {
                        cb_reserve_back(cb_z, RT * CZ);
                        const uint32_t zb1 = get_write_ptr(cb_z);
                        read_z_direct(z_acc, zeros, z0_1, cur_rt, zb1);
                        noc_async_read_barrier();
                        xc_pending = false;
                        cb_push_back(cb_z, RT * CZ);
                    } else {
                        read_z_staged(z_acc, zeros, z0_1, cur_rt, stb1);
                        noc_async_read_barrier();
                        xc_pending = false;
                        cb_reserve_back(cb_z, RT * CZ);
                        const uint32_t zb1 = get_write_ptr(cb_z);
                        for (uint32_t r = 0; r < cur_rt; ++r) {
                            for (uint32_t k = 0; k < CZ; ++k) {
                                seq_cp(stb1 + k * (RT + 1u) * TB, sz1 + 32u * r, zb1 + (r * CZ + k) * TB, 0u, 32u);
                            }
                        }
                        noc_async_read_barrier();
                        cb_push_back(cb_z, RT * CZ);
                    }
                }
            } else {
                // sz0 != 0: run dy=0 seq_cp (stb0 -> cb_z) AND overlap dy=1 DRAM read (into stb1) when sz1 != 0!
                const uint32_t qo1  = qo0 + WO;
                const uint32_t z0_1 = qo1 >> 5;
                const uint32_t sz1  = qo1 & 31u;
                const bool overlap_dy1 = (ndy == 2u) && (sz1 != 0u);

                cb_reserve_back(cb_z, RT * CZ);
                zb0 = get_write_ptr(cb_z);
                for (uint32_t r = 0; r < cur_rt; ++r) {
                    for (uint32_t k = 0; k < CZ; ++k) {
                        seq_cp(stb0 + k * (RT + 1u) * TB, sz0 + 32u * r, zb0 + (r * CZ + k) * TB, 0u, 32u);
                    }
                }
                if (overlap_dy1) {
                    read_z_staged(z_acc, zeros, z0_1, cur_rt, stb1);
                }
                noc_async_read_barrier();
                xc_pending = false;
                cb_push_back(cb_z, RT * CZ);

                if (ndy == 2u) {
                    cb_reserve_back(cb_z, RT * CZ);
                    const uint32_t zb1 = get_write_ptr(cb_z);
                    if (overlap_dy1) {
                        for (uint32_t r = 0; r < cur_rt; ++r) {
                            for (uint32_t k = 0; k < CZ; ++k) {
                                seq_cp(stb1 + k * (RT + 1u) * TB, sz1 + 32u * r, zb1 + (r * CZ + k) * TB, 0u, 32u);
                            }
                        }
                    } else {
                        read_z_direct(z_acc, zeros, z0_1, cur_rt, zb1);
                    }
                    noc_async_read_barrier();
                    cb_push_back(cb_z, RT * CZ);
                }
            }
        }

        g  = ng;
        yi = nyi;
        n  = nn;
    }

    if (xc_pending) {
        noc_async_read_barrier();
    }
}
