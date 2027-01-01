// SPDX-License-Identifier: Apache-2.0
// lane_head (tt/fused.py), reader (NCRISC): g outer, y in [ya, yb) inner (each input row shifted ONCE into cb_x0..3,
// double-buffered DRAM prefetch overlapped with L1 seq_cp — c3w_reader's exact pipeline over two inputs a13 and s).
#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

constexpr uint32_t RB = get_compile_time_arg_val(0);       // 4-row blocks (H / 4)
constexpr uint32_t NC = get_compile_time_arg_val(1);
constexpr uint32_t GX = get_compile_time_arg_val(2);
constexpr uint32_t H = get_compile_time_arg_val(3);
constexpr uint32_t W = get_compile_time_arg_val(4);        // even, 4*W % 16 == 0, H*W % 32 == 0
constexpr uint32_t CT = get_compile_time_arg_val(5);       // ceil(W / 32)
constexpr uint32_t RT = get_compile_time_arg_val(6);       // column tiles per group (divides CT)
constexpr uint32_t CI_A = get_compile_time_arg_val(7);     // channel tiles of a13 (2 for 48 ch)
constexpr uint32_t CI_S = get_compile_time_arg_val(8);     // channel tiles of s (1 for 32 ch)
constexpr uint32_t CA = get_compile_time_arg_val(9);       // exact channel count of a13 (48 -> last tile uses Face 0+2 only)
constexpr uint32_t WT = get_compile_time_arg_val(10);      // fp32 weight tiles (9*(CI_A+CI_S)+1)
constexpr uint32_t TT = get_compile_time_arg_val(11);      // stored tile rows (H * W / 32)
constexpr uint32_t cb_w = get_compile_time_arg_val(12);
constexpr uint32_t cb_x0 = get_compile_time_arg_val(13);   // 4 consecutive row-slot CBs (cb_x0 .. cb_x0+3)
constexpr uint32_t cb_one = get_compile_time_arg_val(14);
constexpr uint32_t cb_e = get_compile_time_arg_val(15);    // edge scratch, 2 x 2 KB
constexpr uint32_t cb_st = get_compile_time_arg_val(16);   // staging: 2 x CI x (RT + 1) + 1 tiles
constexpr auto a_args = TensorAccessorArgs<17>();
constexpr auto s_args = TensorAccessorArgs<a_args.next_compile_time_args_offset()>();
constexpr auto w_args = TensorAccessorArgs<s_args.next_compile_time_args_offset()>();

constexpr uint32_t TB16 = 2048;
constexpr uint32_t TB32 = 4096;
constexpr uint32_t ONE = 0x3F80;
constexpr uint32_t CI = CI_A + CI_S;
constexpr uint32_t G = CT / RT;
constexpr uint32_t WL = W - 32 * (CT - 1);
constexpr uint32_t ROWT = 3 * CI * RT;
constexpr uint32_t ONE_BLK = (RT - 1) * 3 * CI + 1;
constexpr uint32_t SX = CI * (RT + 1);
constexpr bool HALF_A_LAST = (CA % 32 > 0) && (CA % 32 <= 16);
static_assert(W % 2 == 0 && (4 * W) % 16 == 0 && WL >= 2 && WL <= 32, "lane_head width");

FORCE_INLINE void wcopy_len(uint32_t cbuf, uint32_t src, uint32_t dst, uint32_t n, uint32_t& cnt) {
    ncrisc_noc_write_with_state<noc_mode, false, false, false>(noc_index, cbuf, src, dst, n);
    ++cnt;
}

FORCE_INLINE void wcopy_same(uint32_t cbuf, uint32_t src, uint32_t dst, uint32_t& cnt) {
    ncrisc_noc_write_with_state<noc_mode, false, false, true>(noc_index, cbuf, src, dst);
    ++cnt;
}

FORCE_INLINE void zero32(uint32_t dst) {
    volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst);
    for (uint32_t q = 0; q < 8; ++q) {
        p[q] = 0;
    }
}

FORCE_INLINE uint32_t row_off(uint32_t a) { return ((a >> 4) << 10) + ((a & 15) << 5); }

template <bool HALF_F>
FORCE_INLINE void seq_cp(uint32_t sb, uint32_t o, uint32_t dst, uint32_t d, uint32_t n, uint32_t& cnt) {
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
        const uint32_t sa = sb + (o >> 5) * TB16 + row_off(o & 31);
        const uint32_t da = dst + row_off(d);
        wcopy_len(write_cmd_buf, sa, da, run << 5, cnt);
        if constexpr (!HALF_F) {
            wcopy_len(write_reg_cmd_buf, sa + 512, da + 512, run << 5, cnt);
        }
        o += run;
        d += run;
        n -= run;
    }
}

// Fast branchless 32-row tile copy (d == 0, n == 32): ping-pongs write_cmd_buf (len=a) and write_reg_cmd_buf (len=b)
// so AT_LEN_BE is written only once per length and consecutive commands never stall on the same cmd_buf.
template <bool HALF_F>
FORCE_INLINE void seq_cp32(uint32_t sb, uint32_t o, uint32_t dst, uint32_t& cnt) {
    const uint32_t u = o & 15;
    const uint32_t p0 = sb + (o >> 5) * TB16 + (((o >> 4) & 1) << 10);
    if (u == 0) {
        if constexpr (!HALF_F) {
            if ((o & 31) == 0) {
                wcopy_len(write_cmd_buf, p0, dst, 2048, cnt);
                return;
            }
            const uint32_t o1 = o + 16;
            const uint32_t p1 = sb + (o1 >> 5) * TB16 + (((o1 >> 4) & 1) << 10);
            wcopy_len(write_cmd_buf, p0, dst, 1024, cnt);
            wcopy_len(write_reg_cmd_buf, p1, dst + 1024, 1024, cnt);
        } else {
            const uint32_t o1 = o + 16;
            const uint32_t p1 = sb + (o1 >> 5) * TB16 + (((o1 >> 4) & 1) << 10);
            wcopy_len(write_cmd_buf, p0, dst, 512, cnt);
            wcopy_len(write_reg_cmd_buf, p1, dst + 1024, 512, cnt);
        }
        return;
    }
    const uint32_t o1 = o + 16;
    const uint32_t o2 = o + 32;
    const uint32_t p1 = sb + (o1 >> 5) * TB16 + (((o1 >> 4) & 1) << 10);
    const uint32_t p2 = sb + (o2 >> 5) * TB16 + (((o2 >> 4) & 1) << 10);
    const uint32_t a = (16 - u) << 5;
    const uint32_t b = u << 5;
    wcopy_len(write_cmd_buf, p0 + b, dst, a, cnt);
    wcopy_len(write_reg_cmd_buf, p1, dst + a, b, cnt);
    wcopy_same(write_cmd_buf, p1 + b, dst + 1024, cnt);
    wcopy_same(write_reg_cmd_buf, p2, dst + 1024 + a, cnt);
    if constexpr (!HALF_F) {
        wcopy_same(write_cmd_buf, p0 + b + 512, dst + 512, cnt);
        wcopy_same(write_reg_cmd_buf, p1 + 512, dst + 512 + a, cnt);
        wcopy_same(write_cmd_buf, p1 + b + 512, dst + 1536, cnt);
        wcopy_same(write_reg_cmd_buf, p2 + 512, dst + 1536 + a, cnt);
    }
}

template <typename Acc>
FORCE_INLINE void stage(const Acc& acc, uint32_t t0, uint32_t s, uint32_t k, uint32_t nk, uint32_t sb) {
    for (uint32_t r = 0; r < RT; ++r) {
        if (t0 + r < TT) {
            noc_async_read(acc.get_noc_addr((t0 + r) * nk + k), sb + r * TB16, TB16);
        }
    }
    const uint32_t t = t0 + RT;
    if (t < TT) {
        const uint32_t page = t * nk + k;
        noc_async_read(acc.get_noc_addr(page), sb + RT * TB16, (s < 15) ? 1024 : TB16);
    }
}

struct Row {
    uint32_t slot;
    uint32_t q0;
    uint32_t c0;
};

void kernel_main() {
    const uint32_t ci = get_absolute_logical_y() * GX + get_absolute_logical_x();
    if (ci >= NC) {
        return;
    }
    const uint32_t b0 = ci * RB / NC;
    const uint32_t b1 = (ci + 1) * RB / NC;
    if (b0 >= b1) {
        return;
    }
    const auto a_acc = TensorAccessor(a_args, get_common_arg_val<uint32_t>(0), TB16);
    const auto s_acc = TensorAccessor(s_args, get_common_arg_val<uint32_t>(1), TB16);
    const auto w_acc = TensorAccessor(w_args, get_common_arg_val<uint32_t>(2), TB32);

    cb_reserve_back(cb_w, WT);
    const uint32_t wb = get_write_ptr(cb_w);
    constexpr uint32_t TB32_H = 2048;  // 32x16 fp32 weight tile in L1 (Face 0 + Face 2 from DRAM 32x32 tile)
    for (uint32_t i = 0; i < WT; ++i) {
        const uint32_t t = (i + ci) % WT;
        noc_async_read(w_acc.get_noc_addr(t, 0), wb + t * TB32_H, 1024);
        noc_async_read(w_acc.get_noc_addr(t, 2048), wb + t * TB32_H + 1024, 1024);
    }
    cb_reserve_back(cb_one, ONE_BLK);
    const uint32_t ob = get_write_ptr(cb_one);
    for (uint32_t t = 0; t < RT; ++t) {
        volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ob + t * 3 * CI * TB16);
        for (uint32_t q = 0; q < TB16 / 4; ++q) {
            p[q] = 0;
        }
        for (uint32_t r = 0; r < 16; ++r) {
            p[r * 8] = ONE;
            p[(1024 + r * 32) / 4] = ONE;
        }
    }
    cb_reserve_back(cb_e, 2);
    const uint32_t eb = (get_write_ptr(cb_e) + 63) & ~63u;
    cb_reserve_back(cb_st, 2 * SX + 1);
    const uint32_t stb = (get_write_ptr(cb_st) + 63) & ~63u;
    const uint64_t self_noc_addr = get_noc_addr(0);
    ncrisc_noc_write_set_state<false, false>(noc_index, write_cmd_buf, self_noc_addr);
    ncrisc_noc_write_set_state<false, false>(noc_index, write_reg_cmd_buf, self_noc_addr);
    if constexpr (HALF_A_LAST) {
        // Zero unused Face 1 & Face 3 (cols 16..31) of the last `a` channel tile once at startup
        // via fast NOC loopback writes from a single 512 B zero buffer (overlapped with weight DRAM load).
        volatile tt_l1_ptr uint32_t* zp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(stb);
        for (uint32_t q = 0; q < 128; ++q) {
            zp[q] = 0;
        }
        constexpr uint32_t kh = CI_A - 1;
        uint32_t z_cnt = 0;
        bool first_z = true;
        for (uint32_t sl = 0; sl < 4; ++sl) {
            const uint32_t base = get_write_ptr(cb_x0 + sl);
            for (uint32_t r = 0; r < RT; ++r) {
                for (uint32_t dx = 0; dx < 3; ++dx) {
                    const uint32_t tb = base + ((r * 3 + dx) * CI + kh) * TB16;
                    if (first_z) {
                        wcopy_len(write_cmd_buf, stb, tb + 512, 512, z_cnt);
                        wcopy_len(write_reg_cmd_buf, stb, tb + 1536, 512, z_cnt);
                        first_z = false;
                    } else {
                        wcopy_same(write_cmd_buf, stb, tb + 512, z_cnt);
                        wcopy_same(write_reg_cmd_buf, stb, tb + 1536, z_cnt);
                    }
                }
            }
        }
        if constexpr (noc_mode == DM_DYNAMIC_NOC) {
            inc_noc_counter_val<proc_type, NocBarrierType::NONPOSTED_WRITES_NUM_ISSUED>(noc_index, z_cnt);
            inc_noc_counter_val<proc_type, NocBarrierType::NONPOSTED_WRITES_ACKED>(noc_index, z_cnt);
        } else {
            noc_nonposted_writes_num_issued[noc_index] += z_cnt;
            noc_nonposted_writes_acked[noc_index] += z_cnt;
        }
        noc_async_write_barrier();
    }
    noc_async_read_barrier();
    cb_push_back(cb_w, WT);
    cb_push_back(cb_one, ONE_BLK);

    auto shift_chan = [&](auto half_tag, uint32_t xs, uint32_t es, uint32_t L, uint32_t C, uint32_t R,
                          uint32_t o, uint32_t k, uint32_t r, uint32_t c0, bool last, uint32_t nv, uint32_t& cnt) {
        constexpr bool HALF_F = decltype(half_tag)::value;
        if (!last) {
            seq_cp32<HALF_F>(xs, o, C, cnt);
            if (r == 0 && c0 == 0) {
                zero32(L);
                if constexpr (!HALF_F) zero32(L + 512);
                seq_cp<HALF_F>(xs, o, L, 1, 31, cnt);
            } else if (o == 0) {
                wcopy_len(write_cmd_buf, es + k * 256 + 160, L, 32, cnt);
                if constexpr (!HALF_F) wcopy_len(write_reg_cmd_buf, es + k * 256 + 224, L + 512, 32, cnt);
                seq_cp<HALF_F>(xs, 0, L, 1, 31, cnt);
            } else {
                seq_cp32<HALF_F>(xs, o - 1, L, cnt);
            }
            seq_cp32<HALF_F>(xs, o + 1, R, cnt);
        } else {
            seq_cp<HALF_F>(xs, o, C, 0, nv, cnt);
            if (r == 0 && c0 == 0) {
                zero32(L);
                if constexpr (!HALF_F) zero32(L + 512);
                seq_cp<HALF_F>(xs, o, L, 1, nv - 1, cnt);
            } else if (o == 0) {
                wcopy_len(write_cmd_buf, es + k * 256 + 160, L, 32, cnt);
                if constexpr (!HALF_F) wcopy_len(write_reg_cmd_buf, es + k * 256 + 224, L + 512, 32, cnt);
                seq_cp<HALF_F>(xs, 0, L, 1, nv - 1, cnt);
            } else {
                seq_cp<HALF_F>(xs, o - 1, L, 0, nv, cnt);
            }
            seq_cp<HALF_F>(xs, o + 1, R, 0, WL - 1, cnt);
            for (uint32_t i = WL - 1; i < 32; ++i) {
                zero32(R + row_off(i));
                if constexpr (!HALF_F) zero32(R + row_off(i) + 512);
            }
            for (uint32_t i = WL; i < 32; ++i) {
                zero32(C + row_off(i));
                zero32(L + row_off(i));
                if constexpr (!HALF_F) {
                    zero32(C + row_off(i) + 512);
                    zero32(L + row_off(i) + 512);
                }
            }
        }
    };

    const uint32_t ya = b0 * 4;
    const uint32_t yb = b1 * 4;
    const uint32_t ylo = ya ? ya - 1 : 0;
    const uint32_t yhi = yb < H ? yb : H - 1;
    uint32_t g = 0, ynext = ylo, gcount = 0;
    auto next = [&](Row& row) -> bool {
        if (ynext > yhi) {
            if (++g >= G) {
                return false;
            }
            ynext = ylo;
        }
        row.slot = gcount++ & 3;
        row.c0 = g * RT;
        row.q0 = ynext * W + row.c0 * 32;
        ++ynext;
        return true;
    };
    auto issue = [&](const Row& row, uint32_t h) {
        const uint32_t sb = stb + h * SX * TB16;
        const uint32_t es = eb + h * TB16;
        const uint32_t t0 = row.q0 >> 5;
        const uint32_t s = row.q0 & 31;
        for (uint32_t k = 0; k < CI_A; ++k) {
            stage(a_acc, t0, s, k, CI_A, sb + k * (RT + 1) * TB16);
            if (s == 0 && row.c0 > 0) {
                noc_async_read(a_acc.get_noc_addr((t0 - 1) * CI_A + k, 1504), es + k * 256 + 160, 32);
                if (!HALF_A_LAST || k != CI_A - 1) {
                    noc_async_read(a_acc.get_noc_addr((t0 - 1) * CI_A + k, 2016), es + k * 256 + 224, 32);
                }
            }
        }
        for (uint32_t k = 0; k < CI_S; ++k) {
            const uint32_t ck = CI_A + k;
            stage(s_acc, t0, s, k, CI_S, sb + ck * (RT + 1) * TB16);
            if (s == 0 && row.c0 > 0) {
                noc_async_read(s_acc.get_noc_addr((t0 - 1) * CI_S + k, 1504), es + ck * 256 + 160, 32);
                noc_async_read(s_acc.get_noc_addr((t0 - 1) * CI_S + k, 2016), es + ck * 256 + 224, 32);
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
        const uint32_t sb = stb + half * SX * TB16;
        const uint32_t es = eb + half * TB16;
        const uint32_t s = cur.q0 & 31;
        const uint32_t cb = cb_x0 + cur.slot;
        cb_reserve_back(cb, ROWT);
        const uint32_t base = get_write_ptr(cb);
        uint32_t l_cnt = 0;
        for (uint32_t r = 0; r < RT; ++r) {
            const bool last = cur.c0 + r == CT - 1;
            const uint32_t nv = last ? WL : 32;
            const uint32_t o = s + 32 * r;
            for (uint32_t k = 0; k < CI; ++k) {
                const uint32_t xs = sb + k * (RT + 1) * TB16;
                const uint32_t L = base + ((r * 3) * CI + k) * TB16;
                const uint32_t C = base + ((r * 3 + 1) * CI + k) * TB16;
                const uint32_t R = base + ((r * 3 + 2) * CI + k) * TB16;
                if (HALF_A_LAST && k == CI_A - 1) {
                    shift_chan(std::true_type{}, xs, es, L, C, R, o, k, r, cur.c0, last, nv, l_cnt);
                } else {
                    shift_chan(std::false_type{}, xs, es, L, C, R, o, k, r, cur.c0, last, nv, l_cnt);
                }
            }
        }
        if constexpr (noc_mode == DM_DYNAMIC_NOC) {
            inc_noc_counter_val<proc_type, NocBarrierType::NONPOSTED_WRITES_NUM_ISSUED>(noc_index, l_cnt);
            inc_noc_counter_val<proc_type, NocBarrierType::NONPOSTED_WRITES_ACKED>(noc_index, l_cnt);
        } else {
            noc_nonposted_writes_num_issued[noc_index] += l_cnt;
            noc_nonposted_writes_acked[noc_index] += l_cnt;
        }
        noc_async_write_barrier();
        noc_async_read_barrier();
        cb_push_back(cb, ROWT);
        if (!more) {
            break;
        }
        cur = nxt;
        half ^= 1;
    }
}
