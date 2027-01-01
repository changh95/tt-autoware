// SPDX-License-Identifier: Apache-2.0
// conv3x3 (tt/fused.py) for an even width W that is not a multiple of 32 (the BEV maps: 250, 500), reader. As
// c3_reader.cpp, but an image row starts inside a TILE row: the flat pixel of (n, y, x) is (n H + y) W + x and column
// tile j of a row (pixels x = 32 j .. 32 j + 31) is rows s .. 31 of one stored tile and rows 0 .. s - 1 of the next
// (s = the group's first pixel mod 32, even for an even W). Per input row of a group the RT stored tiles from the
// group's first pixel on are read whole (aligned 2 KB DRAM reads) and the next one's rows 0 .. s (same offsets) into
// a staging area (two, alternating: the next row's reads are in flight while this row is copied); C (row i = pixel
// x0 + i), L (x0 + i - 1) and R (x0 + i + 1) are then copied out of it in L1 (runs inside one face), so no copy waits
// for another. L's pixel x = 32 c0 - 1 when s = 0 comes from the stored tile before (two 32 B reads), 0 at x = -1;
// in the last column tile of a row R's pixels x + 1 >= W are 0 (the rest past the row end only feeds outputs the
// writer drops). The residual tiles of an output row are staged and copied the same way. Dilation D (1 or 2): L / R
// are the pixels x -+ D, the stored tile before gives D pixels, the rows go to NSL slots (see c3_compute.cpp).
#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

constexpr uint32_t U = get_compile_time_arg_val(0);       // units (camera, group, output row)
constexpr uint32_t NC = get_compile_time_arg_val(1);
constexpr uint32_t GX = get_compile_time_arg_val(2);
constexpr uint32_t H = get_compile_time_arg_val(3);
constexpr uint32_t CT = get_compile_time_arg_val(4);      // column tiles per image row (ceil(W / 32))
constexpr uint32_t CI = get_compile_time_arg_val(5);      // input channel tiles
constexpr uint32_t CO = get_compile_time_arg_val(6);      // output channel tiles
constexpr uint32_t cb_w = get_compile_time_arg_val(7);
constexpr uint32_t cb_x0 = get_compile_time_arg_val(8);   // 4 consecutive CBs
constexpr uint32_t cb_res = get_compile_time_arg_val(9);
constexpr uint32_t cb_one = get_compile_time_arg_val(10);
constexpr uint32_t cb_e = get_compile_time_arg_val(11);   // edge scratch, 2 x 2 KB
constexpr uint32_t WT = get_compile_time_arg_val(12);
constexpr uint32_t HAS_RES = get_compile_time_arg_val(13);
constexpr uint32_t RT = get_compile_time_arg_val(14);     // column tiles per unit
constexpr uint32_t W = get_compile_time_arg_val(15);      // image width (even)
constexpr uint32_t TT = get_compile_time_arg_val(16);     // stored tile rows of the maps (N H W / 32)
constexpr uint32_t cb_st = get_compile_time_arg_val(17);  // staging: 2 x (CI + CO) x (RT + 1) tiles + 1 (alignment)
constexpr uint32_t D = get_compile_time_arg_val(18);      // dilation
constexpr uint32_t NSL = get_compile_time_arg_val(19);    // input row slots
constexpr auto x_args = TensorAccessorArgs<20>();
constexpr auto w_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
constexpr auto r_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();

constexpr uint32_t TB = 2048;
constexpr uint32_t ONE = 0x3F80;
constexpr uint32_t G = CT / RT;                           // groups per image row
constexpr uint32_t ROWT = 3 * CI * RT;                    // tiles of one input row
constexpr uint32_t ONE_BLK = (RT - 1) * 3 * CI + 1;
constexpr uint32_t RES_BLK = (RT - 1) * 3 * CI + CO;
constexpr uint32_t WL = W - 32 * (CT - 1);               // valid pixels of the last column tile
constexpr uint32_t SX = CI * (RT + 1);                    // staged tiles of x per row
constexpr uint32_t SR = HAS_RES ? CO * (RT + 1) : 0;      // staged tiles of the residual per row
static_assert(W % 2 == 0 && WL >= 2 && WL <= 32, "even width, CT = ceil(W / 32)");
static_assert(D == 1 || D == 2, "dilation 1 or 2 (s is even: s < D only for s = 0)");

FORCE_INLINE void lcopy(uint32_t src, uint32_t dst, uint32_t n) { noc_async_read(get_noc_addr(src), dst, n); }

FORCE_INLINE void zero32(uint32_t dst) {
    volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst);
    for (uint32_t q = 0; q < 8; ++q) {
        p[q] = 0;
    }
}

FORCE_INLINE uint32_t row_off(uint32_t a) { return ((a >> 4) << 10) + ((a & 15) << 5); }   // left half of tile row a

// rows o .. o + n - 1 of the staged tile sequence at sb -> rows d .. d + n - 1 of the L1 tile dst (runs inside a face)
FORCE_INLINE void seq_cp(uint32_t sb, uint32_t o, uint32_t dst, uint32_t d, uint32_t n) {
    while (n) {
        uint32_t run = n;
        const uint32_t ro = 16 - (o & 15);
        const uint32_t rd = 16 - (d & 15);
        if (run > ro) {
            run = ro;
        }
        if (run > rd) {
            run = rd;
        }
        const uint32_t sa = sb + (o >> 5) * TB + row_off(o & 31);
        const uint32_t da = dst + row_off(d);
        lcopy(sa, da, run * 32);
        lcopy(sa + 512, da + 512, run * 32);
        o += run;
        d += run;
        n -= run;
    }
}

// stage the RT stored tiles from tile t0 on (channel tile k of NK) whole, and rows 0 .. s + D - 1 of the next one
template <typename Acc>
FORCE_INLINE void stage(const Acc& acc, uint32_t t0, uint32_t s, uint32_t k, uint32_t nk, uint32_t sb) {
    for (uint32_t r = 0; r < RT; ++r) {
        if (t0 + r < TT) {
            noc_async_read(acc.get_noc_addr((t0 + r) * nk + k), sb + r * TB, TB);
        }
    }
    const uint32_t t = t0 + RT;
    if (t < TT) {
        const uint32_t page = t * nk + k;
        const uint32_t n = s + D;
        const uint32_t a = n < 16 ? n : 16;                 // rows 0 .. min(n, 16) - 1: faces 0 / 1
        noc_async_read(acc.get_noc_addr(page, 0), sb + RT * TB, a * 32);
        noc_async_read(acc.get_noc_addr(page, 512), sb + RT * TB + 512, a * 32);
        if (n > 16) {                                       // rows 16 .. n - 1: faces 2 / 3
            noc_async_read(acc.get_noc_addr(page, 1024), sb + RT * TB + 1024, (n - 16) * 32);
            noc_async_read(acc.get_noc_addr(page, 1536), sb + RT * TB + 1536, (n - 16) * 32);
        }
    }
}

struct Row {
    uint32_t slot;
    uint32_t q0;       // flat pixel of the group's first column: (n H + y) W + 32 c0
    uint32_t c0;       // first column tile of the group
    uint32_t y;
    uint32_t n;
    uint32_t seg_ya, seg_yb;
    bool out;          // an output row of its segment (HAS_RES: its residual is staged)
};

void kernel_main() {
    const uint32_t ci = get_absolute_logical_y() * GX + get_absolute_logical_x();
    if (ci >= NC) {
        return;
    }
    const auto x_acc = TensorAccessor(x_args, get_common_arg_val<uint32_t>(0), TB);
    const auto w_acc = TensorAccessor(w_args, get_common_arg_val<uint32_t>(1), TB);
    const auto r_acc = TensorAccessor(r_args, get_common_arg_val<uint32_t>(2), TB);

    cb_reserve_back(cb_w, WT);
    const uint32_t wb = get_write_ptr(cb_w);
    for (uint32_t i = 0; i < WT; ++i) {
        const uint32_t t = (i + ci) % WT;
        noc_async_read(w_acc.get_noc_addr(t), wb + t * TB, TB);
    }
    cb_reserve_back(cb_one, ONE_BLK);
    const uint32_t ob = get_write_ptr(cb_one);
    for (uint32_t t = 0; t < RT; ++t) {
        volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ob + t * 3 * CI * TB);
        for (uint32_t q = 0; q < TB / 4; ++q) {
            p[q] = 0;
        }
        for (uint32_t r = 0; r < 16; ++r) {
            p[r * 8] = ONE;
            p[(1024 + r * 32) / 4] = ONE;
        }
    }
    cb_reserve_back(cb_e, 2);
    const uint32_t eb = (get_write_ptr(cb_e) + 63) & ~63u;
    cb_reserve_back(cb_st, 2 * (SX + SR) + 1);
    const uint32_t stb = (get_write_ptr(cb_st) + 63) & ~63u;  // staging half h at stb + h (SX + SR) TB
    noc_async_read_barrier();
    cb_push_back(cb_w, WT);
    cb_push_back(cb_one, ONE_BLK);

    const uint32_t u0 = ci * U / NC;
    const uint32_t u1 = (ci + 1) * U / NC;
    uint32_t u = u0;
    uint32_t seg_n = 0, seg_g = 0, ya = 0, yb = 0, ylo = 0, yhi = 0, ynext = 0;
    uint32_t gcount = 0;
    bool have = false;
    auto next = [&](Row& row) -> bool {
        if (!have || ynext > yhi) {
            if (u >= u1) {
                return false;
            }
            const uint32_t seg = u / H;
            ya = u % H;
            yb = H;
            if (yb - ya > u1 - u) {
                yb = ya + (u1 - u);
            }
            u += yb - ya;
            seg_n = seg / G;
            seg_g = seg % G;
            ylo = ya >= D ? ya - D : 0;
            yhi = yb - 1 + D < H ? yb - 1 + D : H - 1;
            ynext = ylo;
            have = true;
        }
        row.y = ynext;
        row.slot = gcount++ & (NSL - 1);
        row.n = seg_n;
        row.c0 = seg_g * RT;
        row.q0 = (seg_n * H + ynext) * W + seg_g * RT * 32;
        row.seg_ya = ya;
        row.seg_yb = yb;
        row.out = ynext >= ya && ynext < yb;
        ++ynext;
        return true;
    };
    // the DRAM reads of a row into staging half h: x (and, for an output row, the residual), the left edge pixel
    auto issue = [&](const Row& row, uint32_t h) {
        const uint32_t sb = stb + h * (SX + SR) * TB;
        const uint32_t es = eb + h * TB;
        const uint32_t t0 = row.q0 >> 5;
        const uint32_t s = row.q0 & 31;
        for (uint32_t k = 0; k < CI; ++k) {
            stage(x_acc, t0, s, k, CI, sb + k * (RT + 1) * TB);
            if (s == 0 && row.c0 > 0) {         // pixels x = 32 c0 - D ..: rows 32 - D .. 31 of the stored tile before
                const uint32_t so = 1024 + (16 - D) * 32;   // (dst at the same address mod 64)
                noc_async_read(x_acc.get_noc_addr((t0 - 1) * CI + k, so), es + k * 256 + 128 + (2 - D) * 32, D * 32);
                noc_async_read(x_acc.get_noc_addr((t0 - 1) * CI + k, so + 512), es + k * 256 + 192 + (2 - D) * 32,
                               D * 32);
            }
        }
        if constexpr (HAS_RES) {
            if (row.out) {
                for (uint32_t k = 0; k < CO; ++k) {
                    stage(r_acc, t0, s, k, CO, sb + (SX + k * (RT + 1)) * TB);
                }
            }
        }
    };

    Row cur, nxt;
    if (!next(cur)) {
        return;
    }
    uint32_t half = 0;
    issue(cur, 0);
    noc_async_read_barrier();
    while (true) {
        const bool more = next(nxt);
        if (more) {
            issue(nxt, half ^ 1);
        }
        const uint32_t sb = stb + half * (SX + SR) * TB;
        const uint32_t es = eb + half * TB;
        const uint32_t s = cur.q0 & 31;
        const uint32_t cb = cb_x0 + cur.slot;
        cb_reserve_back(cb, ROWT);
        const uint32_t base = get_write_ptr(cb);
        for (uint32_t r = 0; r < RT; ++r) {
            const bool last = cur.c0 + r == CT - 1;
            for (uint32_t k = 0; k < CI; ++k) {
                const uint32_t xs = sb + k * (RT + 1) * TB;
                const uint32_t L = base + ((r * 3) * CI + k) * TB;
                const uint32_t C = base + ((r * 3 + 1) * CI + k) * TB;
                const uint32_t R = base + ((r * 3 + 2) * CI + k) * TB;
                const uint32_t o = s + 32 * r;
                seq_cp(xs, o, C, 0, 32);
                if (r == 0 && cur.c0 == 0) {        // x = -D .. -1: the zero padding (whatever s is)
                    for (uint32_t i = 0; i < D; ++i) {
                        zero32(L + row_off(i));
                        zero32(L + row_off(i) + 512);
                    }
                    seq_cp(xs, o, L, D, 32 - D);
                } else if (o == 0) {                // x = 32 c0 - D .. 32 c0 - 1 in the stored tile before (s = 0)
                    lcopy(es + k * 256 + 128 + (2 - D) * 32, L + 0, D * 32);
                    lcopy(es + k * 256 + 192 + (2 - D) * 32, L + 512, D * 32);
                    seq_cp(xs, 0, L, D, 32 - D);
                } else {
                    seq_cp(xs, o - D, L, 0, 32);
                }
                if (last) {                         // x + D >= W: 0
                    seq_cp(xs, o + D, R, 0, WL - D);
                    for (uint32_t i = WL - D; i < 32; ++i) {
                        zero32(R + row_off(i));
                        zero32(R + row_off(i) + 512);
                    }
                } else {
                    seq_cp(xs, o + D, R, 0, 32);
                }
            }
        }
        if constexpr (HAS_RES) {
            if (cur.out) {
                cb_reserve_back(cb_res, RES_BLK);
                const uint32_t rb = get_write_ptr(cb_res);
                for (uint32_t r = 0; r < RT; ++r) {
                    for (uint32_t k = 0; k < CO; ++k) {
                        seq_cp(sb + (SX + k * (RT + 1)) * TB, s + 32 * r, rb + (r * 3 * CI + k) * TB, 0, 32);
                    }
                }
            }
        }
        noc_async_read_barrier();
        cb_push_back(cb, ROWT);
        if constexpr (HAS_RES) {
            if (cur.out) {
                cb_push_back(cb_res, RES_BLK);
            }
        }
        if (!more) {
            break;
        }
        cur = nxt;
        half ^= 1;
    }
}
