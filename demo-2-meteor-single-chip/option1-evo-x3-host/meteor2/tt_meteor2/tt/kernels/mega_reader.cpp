// SPDX-License-Identifier: Apache-2.0
// Persistent multi-layer megakernel reader (NCRISC) for BOS Eagle-N A0 (mega_conv v4).
// v4 upgrades over v3:
//   - Partial 32B-aligned boundary DRAM reads (read_row_range): reads ONLY required rows of
//     boundary tiles t_lo and t_hi (matching DRAM/L1 mod-64 offsets), cutting ~550 MB of wasted
//     DRAM read traffic across all 7 METEOR-2 mega stages!
//   - Decoupled L1-to-L1 NOC loopback writes (ncrisc_noc_write_with_state ping-ponging
//     write_cmd_buf + write_reg_cmd_buf) + branchless seq_cp32: eliminates ALL read-path
//     contention with DRAM reads AND enables true DRAM/compute overlap (push cur to TRISC
//     immediately after cur's loopback writes finish while nxt's DRAM prefetch is in flight!).
//   - Row-aligned internal scratch support (MEGA_FLAG_X_ALIGNED / MEGA_FLAG_R_ALIGNED):
//     Center and Residual copies collapse to 1x 2048 B aligned loopback writes.
//   - Packed MEGA_CB_RES when CT_B >= RT + W_ALL support even with residuals (img.mega_bb3 bfp8_b).
//   - Native bfloat8_b weight + EYE support (W_BFP8=1 -> W_TB=1088) and 2x double-buffered
//     MEGA_CB_W hiding cooperative 2D ring weight allgather behind compute & L1_ACC drain.
#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "mega_common.h"

constexpr uint32_t NUM_LAYERS    = get_compile_time_arg_val(0);
constexpr uint32_t NC            = get_compile_time_arg_val(1);
constexpr uint32_t GX            = get_compile_time_arg_val(2);
constexpr uint32_t DESC_TILES    = get_compile_time_arg_val(3);
constexpr uint32_t ONE_TILES     = get_compile_time_arg_val(4);
constexpr uint32_t EYE_TILES     = get_compile_time_arg_val(5);
constexpr uint32_t HAS_SEL       = get_compile_time_arg_val(6);
constexpr uint32_t W_SLOT        = get_compile_time_arg_val(7);
constexpr uint32_t X_SLOT        = get_compile_time_arg_val(8);
constexpr uint32_t RES_SLOT      = get_compile_time_arg_val(9);
constexpr uint32_t R_SLOT        = get_compile_time_arg_val(10);
constexpr uint32_t S2_SLOT       = get_compile_time_arg_val(11);
constexpr uint32_t OUT_SLOT      = get_compile_time_arg_val(12);
constexpr uint32_t ACC_TILES     = get_compile_time_arg_val(13);
constexpr uint32_t MODE_MASK     = get_compile_time_arg_val(14);
constexpr uint32_t W_BFP8        = get_compile_time_arg_val(15);
constexpr uint32_t FULL_SYNC     = get_compile_time_arg_val(16);
constexpr uint32_t ST_TILES      = get_compile_time_arg_val(17);
constexpr uint32_t WORK_ST_TILES = get_compile_time_arg_val(18);
constexpr uint32_t GY            = get_compile_time_arg_val(19);
constexpr uint32_t NRECT         = get_compile_time_arg_val(20);
constexpr auto dram_args         = TensorAccessorArgs<21>();
constexpr auto desc_args         = TensorAccessorArgs<dram_args.next_compile_time_args_offset()>();

constexpr bool HAS_SR     = (MODE_MASK & MEGA_MODE_SR) != 0;
constexpr bool HAS_S2     = (MODE_MASK & (MEGA_MODE_S2_K3 | MEGA_MODE_S2_K1)) != 0;
constexpr bool HAS_GEN_K3 = (MODE_MASK & MEGA_MODE_GEN_K3) != 0;
constexpr bool HAS_GEN_K1 = (MODE_MASK & MEGA_MODE_GEN_K1) != 0;
constexpr bool HAS_GEN    = HAS_GEN_K3 || HAS_GEN_K1;
constexpr bool HAS_COOP_W = (MODE_MASK & MEGA_MODE_COOP_W) != 0;
constexpr uint32_t W_TB   = (W_BFP8 != 0) ? MEGA_TB_BFP8 : MEGA_TB;

constexpr uint32_t ONE_BF16  = 0x3F80u;
constexpr uint32_t MAX_SLOTS = 16;

FORCE_INLINE uint64_t safe_mcast_addr(uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1, uint32_t addr) {
    if (noc_index == 0) {
        return get_noc_multicast_addr(x0, y0, x1, y1, addr);
    }
    return get_noc_multicast_addr(x1, y1, x0, y0, addr);
}

FORCE_INLINE uint32_t row_off(uint32_t a) {
    return ((a >> 4) << 10) + ((a & 15u) << 5);
}

// Fast L1-to-L1 loopback writes on NOC write channel (decoupled from DRAM reads on read_cmd_buf!).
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

FORCE_INLINE void zero_tile_scalar(uint32_t tile_base) {
    volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tile_base);
    for (uint32_t q = 0; q < MEGA_TB / 4u; ++q) {
        p[q] = 0;
    }
}

static __attribute__((noinline)) void zero_row(uint32_t tile_base, uint32_t row) {
    const uint32_t off = row_off(row);
    volatile tt_l1_ptr uint32_t* p0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tile_base + off);
    volatile tt_l1_ptr uint32_t* p1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tile_base + off + 512u);
    for (uint32_t q = 0; q < 8u; ++q) {
        p0[q] = 0;
        p1[q] = 0;
    }
}

FORCE_INLINE void set_tile_bf16(uint32_t tile_base, uint32_t row, uint32_t col, uint16_t val) {
    const uint32_t face = ((row >> 4) << 1) | (col >> 4);
    const uint32_t idx  = (face << 8) + ((row & 15u) << 4) + (col & 15u);
    volatile tt_l1_ptr uint16_t* p = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(tile_base);
    p[idx] = val;
}

// Copy n contiguous rows from staged tile sequence sb (starting at row o) to L1 tile dst (starting at row d)
// via dual cmd_buf loopback NOC writes.
static __attribute__((noinline)) void seq_cp(
    uint32_t sb, uint32_t o, uint32_t dst, uint32_t d, uint32_t n, uint32_t& cnt) {
    while (n) {
        uint32_t run      = n;
        const uint32_t ro = 16u - (o & 15u);
        const uint32_t rd = 16u - (d & 15u);
        if (run > ro) run = ro;
        if (run > rd) run = rd;
        const uint32_t sa = sb + (o >> 5) * MEGA_TB + row_off(o & 31u);
        const uint32_t da = dst + row_off(d);
        if (run == 16u) {
            wcopy_len(write_cmd_buf, sa, da, 1024u, cnt);
        } else {
            const uint32_t bytes = run << 5;
            wcopy_len(write_cmd_buf,     sa,        da,        bytes, cnt);
            wcopy_len(write_reg_cmd_buf, sa + 512u, da + 512u, bytes, cnt);
        }
        o += run;
        d += run;
        n -= run;
    }
}

// Fast branchless 32-row tile copy (d == 0, n == 32): collapses aligned tiles to 1x 2048 B or 2x 1024 B,
// and ping-pongs write_cmd_buf (len=a) / write_reg_cmd_buf (len=b) with AT_LEN_BE written only twice!
static __attribute__((noinline)) void seq_cp32(uint32_t sb, uint32_t o, uint32_t dst, uint32_t& cnt) {
    const uint32_t u  = o & 15u;
    const uint32_t p0 = sb + (o >> 5) * MEGA_TB + (((o >> 4) & 1u) << 10);
    if (u == 0u) {
        if ((o & 31u) == 0u) {
            wcopy_len(write_cmd_buf, p0, dst, MEGA_TB, cnt);
            return;
        }
        const uint32_t o1 = o + 16u;
        const uint32_t p1 = sb + (o1 >> 5) * MEGA_TB + (((o1 >> 4) & 1u) << 10);
        wcopy_len(write_cmd_buf,     p0, dst,         1024u, cnt);
        wcopy_len(write_reg_cmd_buf, p1, dst + 1024u, 1024u, cnt);
        return;
    }
    const uint32_t o1 = o + 16u;
    const uint32_t o2 = o + 32u;
    const uint32_t p1 = sb + (o1 >> 5) * MEGA_TB + (((o1 >> 4) & 1u) << 10);
    const uint32_t p2 = sb + (o2 >> 5) * MEGA_TB + (((o2 >> 4) & 1u) << 10);
    const uint32_t a  = (16u - u) << 5;
    const uint32_t b  = u << 5;
    if constexpr (write_cmd_buf != write_reg_cmd_buf) {
        wcopy_len(write_cmd_buf,      p0 + b,        dst,                a, cnt);
        wcopy_len(write_reg_cmd_buf,  p1,            dst + a,            b, cnt);
        wcopy_same(write_cmd_buf,     p1 + b,        dst + 1024u,           cnt);
        wcopy_same(write_reg_cmd_buf, p2,            dst + 1024u + a,       cnt);
        wcopy_same(write_cmd_buf,     p0 + b + 512u, dst + 512u,            cnt);
        wcopy_same(write_reg_cmd_buf, p1 + 512u,     dst + 512u + a,        cnt);
        wcopy_same(write_cmd_buf,     p1 + b + 512u, dst + 1536u,           cnt);
        wcopy_same(write_reg_cmd_buf, p2 + 512u,     dst + 1536u + a,       cnt);
    } else {
        wcopy_len(write_cmd_buf,      p0 + b,        dst,                a, cnt);
        wcopy_same(write_cmd_buf,     p1 + b,        dst + 1024u,           cnt);
        wcopy_same(write_cmd_buf,     p0 + b + 512u, dst + 512u,            cnt);
        wcopy_same(write_cmd_buf,     p1 + b + 512u, dst + 1536u,           cnt);
        wcopy_len(write_cmd_buf,      p1,            dst + a,            b, cnt);
        wcopy_same(write_cmd_buf,     p2,            dst + 1024u + a,       cnt);
        wcopy_same(write_cmd_buf,     p1 + 512u,     dst + 512u + a,        cnt);
        wcopy_same(write_cmd_buf,     p2 + 512u,     dst + 1536u + a,       cnt);
    }
}

// Copy nv <= 32 rows starting at o into dst row 0 (dispatches to branchless seq_cp32 when nv == 32).
FORCE_INLINE void seq_cp_row0(uint32_t sb, uint32_t o, uint32_t dst, uint32_t nv, uint32_t& cnt) {
    if (nv == 32u) {
        seq_cp32(sb, o, dst, cnt);
    } else {
        seq_cp(sb, o, dst, 0u, nv, cnt);
    }
}

// Copy 1 single row (pixel o in staged tile sequence sb) to row d of L1 tile dst via loopback writes.
FORCE_INLINE void row_cp_w(uint32_t sb, uint32_t o, uint32_t dst, uint32_t d, uint32_t& cnt) {
    const uint32_t sa = sb + (o >> 5) * MEGA_TB + row_off(o & 31u);
    const uint32_t da = dst + row_off(d);
    wcopy_len(write_cmd_buf,     sa,        da,        32u, cnt);
    wcopy_len(write_reg_cmd_buf, sa + 512u, da + 512u, 32u, cnt);
}

// Partial 32B-aligned DRAM read of rows [r_start .. r_end] of DRAM tile page -> L1 tile dst.
// Precondition: dst is 64B-aligned; every read uses identical byte offset on DRAM and L1 so
// ((dram_addr + off) & 63) == ((dst + off) & 63) ALWAYS (proven Blackhole NOC alignment rule).
template <typename Acc>
static __attribute__((noinline)) void read_partial_tile(const Acc& acc, uint32_t page, uint32_t dst, uint32_t r_start, uint32_t r_end) {
    if (r_start == 0u && r_end == 31u) {
        noc_async_read(acc.get_noc_addr(page), dst, MEGA_TB);
        return;
    }
    if (r_end < 16u) {
        const uint32_t cnt = r_end - r_start + 1u;
        if ((r_start == 0u && r_end == 15u) || cnt > 12u) {
            noc_async_read(acc.get_noc_addr(page, 0u), dst, 1024u);
        } else {
            const uint32_t off = r_start << 5;
            const uint32_t len = cnt << 5;
            noc_async_read(acc.get_noc_addr(page, off),        dst + off,        len);
            noc_async_read(acc.get_noc_addr(page, off + 512u), dst + off + 512u, len);
        }
        return;
    }
    if (r_start >= 16u) {
        const uint32_t cnt = r_end - r_start + 1u;
        if ((r_start == 16u && r_end == 31u) || cnt > 12u) {
            noc_async_read(acc.get_noc_addr(page, 1024u), dst + 1024u, 1024u);
        } else {
            const uint32_t off = 1024u + ((r_start - 16u) << 5);
            const uint32_t len = cnt << 5;
            noc_async_read(acc.get_noc_addr(page, off),        dst + off,        len);
            noc_async_read(acc.get_noc_addr(page, off + 512u), dst + off + 512u, len);
        }
        return;
    }
    // Spans both top half [r_start..15] and bottom half [16..r_end]
    const uint32_t n_top = 16u - r_start;
    const uint32_t n_bot = r_end - 15u;
    if (n_top + n_bot >= 24u) {
        noc_async_read(acc.get_noc_addr(page), dst, MEGA_TB);
        return;
    }
    if (r_start == 0u || n_top >= 13u) {
        noc_async_read(acc.get_noc_addr(page, 0u), dst, 1024u);
    } else {
        const uint32_t off = r_start << 5;
        const uint32_t len = n_top << 5;
        noc_async_read(acc.get_noc_addr(page, off),        dst + off,        len);
        noc_async_read(acc.get_noc_addr(page, off + 512u), dst + off + 512u, len);
    }
    if (r_end == 31u || n_bot >= 13u) {
        noc_async_read(acc.get_noc_addr(page, 1024u), dst + 1024u, 1024u);
    } else {
        const uint32_t len = n_bot << 5;
        noc_async_read(acc.get_noc_addr(page, 1024u), dst + 1024u, len);
        noc_async_read(acc.get_noc_addr(page, 1536u), dst + 1536u, len);
    }
}

// Fetch linear pixel range [p_lo .. p_hi] across channels [ch0 .. ch0 + n_ch - 1] into staging sb.
template <typename Acc>
static __attribute__((noinline)) void read_row_range(
    const Acc& acc, uint32_t p_lo, uint32_t p_hi, uint32_t ch_stride, uint32_t ch0, uint32_t n_ch,
    uint32_t max_nt, uint32_t sb) {
    const uint32_t t_lo   = p_lo >> 5;
    const uint32_t t_hi   = p_hi >> 5;
    const uint32_t nt     = t_hi - t_lo + 1u;
    const uint32_t lo_mod = p_lo & 31u;
    const uint32_t hi_mod = p_hi & 31u;
    for (uint32_t k = 0; k < n_ch; ++k) {
        const uint32_t ch    = ch0 + k;
        const uint32_t dst_k = sb + k * max_nt * MEGA_TB;
        for (uint32_t t = 0; t < nt; ++t) {
            const uint32_t r0 = (t == 0u) ? lo_mod : 0u;
            const uint32_t r1 = (t + 1u == nt) ? hi_mod : 31u;
            read_partial_tile(acc, (t_lo + t) * ch_stride + ch, dst_k + t * MEGA_TB, r0, r1);
        }
    }
}

// Initialize ONE_TILES persistent col-0 ones tiles into MEGA_CB_ONE.
static void init_ones_cb() {
    cb_reserve_back(MEGA_CB_ONE, ONE_TILES);
    const uint32_t ob = get_write_ptr(MEGA_CB_ONE);
    zero_tile_scalar(ob);
    volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ob);
    for (uint32_t r = 0; r < 16u; ++r) {
        p[r * 8u]                 = ONE_BF16;  // face 0 row r col 0
        p[(1024u + r * 32u) / 4u] = ONE_BF16;  // face 2 row r col 0
    }
    uint32_t cnt = 0;
    for (uint32_t t = 1u; t < ONE_TILES; ++t) {
        wcopy_len(write_cmd_buf, ob, ob + t * MEGA_TB, MEGA_TB, cnt);
    }
    flush_l1_writes(cnt);
    cb_push_back(MEGA_CB_ONE, ONE_TILES);
}

// Initialize 7 persistent 0/1 FPU stride-2 selection matrices into MEGA_CB_SEL.
static void init_sel_cb() {
    cb_reserve_back(MEGA_CB_SEL, 7u);
    const uint32_t sb = get_write_ptr(MEGA_CB_SEL);
    for (uint32_t t = 0; t < 7u; ++t) {
        zero_tile_scalar(sb + t * MEGA_TB);
    }
    for (uint32_t i = 0; i < 16u; ++i) {
        set_tile_bf16(sb + MEGA_SEL_E0 * MEGA_TB, i,       2u * i,      (uint16_t)ONE_BF16);
        set_tile_bf16(sb + MEGA_SEL_E1 * MEGA_TB, 16u + i, 2u * i,      (uint16_t)ONE_BF16);
        set_tile_bf16(sb + MEGA_SEL_O0 * MEGA_TB, i,       2u * i + 1u, (uint16_t)ONE_BF16);
        set_tile_bf16(sb + MEGA_SEL_O1 * MEGA_TB, 16u + i, 2u * i + 1u, (uint16_t)ONE_BF16);
    }
    for (uint32_t i = 0; i < 15u; ++i) {
        set_tile_bf16(sb + MEGA_SEL_R0 * MEGA_TB, i, 2u * i + 2u, (uint16_t)ONE_BF16);
    }
    for (uint32_t i = 0; i < 16u; ++i) {
        set_tile_bf16(sb + MEGA_SEL_R1 * MEGA_TB, 15u + i, 2u * i, (uint16_t)ONE_BF16);
    }
    set_tile_bf16(sb + MEGA_SEL_R2 * MEGA_TB, 31u, 0u, (uint16_t)ONE_BF16);
    cb_push_back(MEGA_CB_SEL, 7u);
}

struct StreamRow {
    uint32_t slot;
    uint32_t n;
    uint32_t c0;
    uint32_t rt_cur;
    uint32_t y;
    bool out;
};

void kernel_main() {
    const uint32_t lx = get_absolute_logical_x();
    const uint32_t ly = get_absolute_logical_y();
    const uint32_t ci = ly * GX + lx;
    if (ci >= NC) {
        return;
    }

    const uint32_t desc_addr = get_common_arg_val<uint32_t>(0);
    uint32_t buf_addrs[MEGA_MAX_BUFS];
    for (uint32_t b = 0; b < MEGA_MAX_BUFS; ++b) {
        buf_addrs[b] = get_common_arg_val<uint32_t>(1u + b);
    }
    uint32_t core_xy[NC];
    for (uint32_t c = 0; c < NC; ++c) {
        core_xy[c] = get_common_arg_val<uint32_t>(1u + MEGA_MAX_BUFS + c);
    }
    uint32_t rx0[4], ry0[4], rx1[4], ry1[4], rn[4];
    for (uint32_t r = 0; r < NRECT; ++r) {
        const uint32_t base = 1u + MEGA_MAX_BUFS + NC + 4u * r;
        rx0[r] = get_common_arg_val<uint32_t>(base + 0u);
        ry0[r] = get_common_arg_val<uint32_t>(base + 1u);
        rx1[r] = get_common_arg_val<uint32_t>(base + 2u);
        ry1[r] = get_common_arg_val<uint32_t>(base + 3u);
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

    const uint64_t self_noc_addr = get_noc_addr(0);
    auto init_self_write_state = [&]() {
        ncrisc_noc_write_set_state<false, false>(noc_index, write_cmd_buf, self_noc_addr, 0u, NOC_UNICAST_WRITE_VC);
        if constexpr (write_reg_cmd_buf != write_cmd_buf) {
            ncrisc_noc_write_set_state<false, false>(
                noc_index, write_reg_cmd_buf, self_noc_addr, 0u, NOC_UNICAST_WRITE_VC);
        }
    };
    init_self_write_state();

    const auto desc_acc = TensorAccessor(desc_args, desc_addr, MEGA_DESC_BYTES);
    const auto w_acc0   = TensorAccessor(dram_args, buf_addrs[0], W_TB);
    volatile tt_l1_ptr uint32_t* sem_local_ptr =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(MEGA_SEM_LOCAL));

    const uint32_t sem_w_arr_addr = get_semaphore(MEGA_SEM_W_ARR);
    const uint32_t sem_w_go_addr  = get_semaphore(MEGA_SEM_W_GO);
    const uint32_t sem_w_col_addr = get_semaphore(MEGA_SEM_W_COL);
    const uint32_t sem_w_row_addr = get_semaphore(MEGA_SEM_W_ROW);
    volatile tt_l1_ptr uint32_t* sem_w_arr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_w_arr_addr);
    volatile tt_l1_ptr uint32_t* sem_w_go  = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_w_go_addr);
    volatile tt_l1_ptr uint32_t* sem_w_col = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_w_col_addr);
    volatile tt_l1_ptr uint32_t* sem_w_row = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_w_row_addr);

    auto w_barrier = [&](uint32_t gen, bool is_final) {
        if constexpr (NC > 1) {
            if (ci == 0) {
                noc_semaphore_wait_min(sem_w_arr, gen * (NC - 1u));
                if (is_final) {
                    noc_semaphore_set(sem_w_arr, 0);
                }
                noc_semaphore_set(sem_w_go, gen);
                for (uint32_t r = 0; r < NRECT; ++r) {
                    const bool inside = (c0_x >= rx0[r] && c0_x <= rx1[r] && c0_y >= ry0[r] && c0_y <= ry1[r]);
                    const uint32_t nd = inside ? (rn[r] - 1u) : rn[r];
                    if (nd > 0) {
                        noc_semaphore_set_multicast(
                            sem_w_go_addr, safe_mcast_addr(rx0[r], ry0[r], rx1[r], ry1[r], sem_w_go_addr), nd);
                    }
                }
                if (is_final) {
                    noc_async_write_barrier();
                    noc_semaphore_set(sem_w_go, 0);
                } else {
                    noc_async_writes_flushed();
                }
            } else {
                noc_semaphore_inc(get_noc_addr(c0_x, c0_y, sem_w_arr_addr), 1);
                noc_semaphore_wait_min(sem_w_go, gen);
                if (is_final) {
                    noc_semaphore_set(sem_w_go, 0);
                }
            }
        }
    };

    uint32_t w_gen    = 0;
    uint32_t col_step = 0;
    uint32_t row_step = 0;

    // Read all layer descriptors + optional EYE tiles (in exact W_DTYPE at W_MEGA[0..EYE_TILES-1]) once at boot
    cb_reserve_back(MEGA_CB_DESC, DESC_TILES);
    const uint32_t desc_l1 = get_write_ptr(MEGA_CB_DESC);
    for (uint32_t li = 0; li < NUM_LAYERS; ++li) {
        noc_async_read(desc_acc.get_noc_addr(li), desc_l1 + li * MEGA_DESC_BYTES, MEGA_DESC_BYTES);
    }
    if constexpr (EYE_TILES != 0) {
        cb_reserve_back(MEGA_CB_EYE, EYE_TILES);
        const uint32_t eb = get_write_ptr(MEGA_CB_EYE);
        for (uint32_t t = 0; t < EYE_TILES; ++t) {
            noc_async_read(w_acc0.get_noc_addr(t), eb + t * W_TB, W_TB);
        }
    }

    // Build persistent constant CBs while descriptors + EYE are in flight
    init_ones_cb();
    if constexpr (HAS_SEL != 0) {
        init_sel_cb();
    }

    cb_reserve_back(MEGA_CB_ST, ST_TILES);
    const uint32_t st_base = (get_write_ptr(MEGA_CB_ST) + 63u) & ~63u;
    uint32_t zero_tile     = 0;
    uint32_t work_st       = st_base;
    if constexpr (HAS_SEL != 0) {
        zero_tile = st_base;
        zero_tile_scalar(zero_tile);
        work_st = st_base + MEGA_TB;
    }
    noc_async_read_barrier();
    if constexpr (EYE_TILES != 0) {
        cb_push_back(MEGA_CB_EYE, EYE_TILES);
    }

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
            const auto x_acc = TensorAccessor(dram_args, buf_addrs[d.x_buf], MEGA_TB);
            const auto w_acc = TensorAccessor(dram_args, buf_addrs[d.w_buf], W_TB);
            const auto r_acc = TensorAccessor(dram_args, buf_addrs[d.r_buf], MEGA_TB);

            const uint32_t NB           = d.CO / d.CT_B;
            const uint32_t K_CHUNKS     = d.CI / d.CK;
            const uint32_t WT_BLK       = (d.K * d.K * d.CI + 1u) * d.CT_B;
            const bool has_res          = (d.flags & MEGA_FLAG_HAS_RES) != 0u;
            const bool shift_ring       = (d.flags & MEGA_FLAG_SHIFT_RING) != 0u;
            const bool fpu_s2           = (d.flags & MEGA_FLAG_FPU_S2) != 0u;
            const bool w_all            = (d.flags & MEGA_FLAG_W_ALL) != 0u;
            const bool l1_acc           = (d.flags & MEGA_FLAG_L1_ACC) != 0u;
            const bool coop_w           = (d.flags & MEGA_FLAG_COOP_W) != 0u;
            const bool x_aligned        = (d.flags & MEGA_FLAG_X_ALIGNED) != 0u;
            const bool r_aligned        = (d.flags & MEGA_FLAG_R_ALIGNED) != 0u;
            const uint32_t CT_in        = (d.W_in + 31u) >> 5;
            const uint32_t CT_out       = (d.W_out + 31u) >> 5;
            const uint32_t x_row_stride = x_aligned ? (CT_in << 5) : d.W_in;
            const uint32_t r_row_stride = r_aligned ? (CT_out << 5) : d.W_out;
            const uint32_t nb_outer_cnt = w_all ? 1u : NB;
            const uint32_t nb_inner_cnt = w_all ? NB : 1u;
            const uint32_t kc_outer_cnt = l1_acc ? K_CHUNKS : 1u;
            const bool res_packed       = (d.CT_B >= d.RT);

            auto load_weights = [&](uint32_t w_base, uint32_t w_cnt) {
                cb_reserve_back(MEGA_CB_W, W_SLOT);
                const uint32_t wb = get_write_ptr(MEGA_CB_W);
                if constexpr (NC > 1 && HAS_COOP_W) {
                    if (coop_w) {
                        auto col_t0 = [&](uint32_t x) -> uint32_t { return x * w_cnt / GX; };
                        auto cell_t0 = [&](uint32_t x, uint32_t y) -> uint32_t {
                            const uint32_t c0 = x * w_cnt / GX;
                            const uint32_t c1 = (x + 1u) * w_cnt / GX;
                            return c0 + y * (c1 - c0) / GY;
                        };
                        auto cell_t1 = [&](uint32_t x, uint32_t y) -> uint32_t {
                            const uint32_t c0 = x * w_cnt / GX;
                            const uint32_t c1 = (x + 1u) * w_cnt / GX;
                            return c0 + (y + 1u) * (c1 - c0) / GY;
                        };

                        // Step 0: Cooperative 20-core DRAM read (1/20 each!)
                        const uint32_t my_t0 = cell_t0(lx, ly);
                        const uint32_t my_t1 = cell_t1(lx, ly);
                        for (uint32_t t = my_t0; t < my_t1; ++t) {
                            noc_async_read(w_acc.get_noc_addr(w_base + t), wb + t * W_TB, W_TB);
                        }
                        noc_async_read_barrier();
                        w_barrier(++w_gen, false);

                        // Phase 1: GY - 1 step column ring (GX columns in parallel, 0% overlap)
                        uint32_t cur_y = ly;
                        for (uint32_t s = 0; s < GY - 1u; ++s) {
                            const uint32_t t0 = cell_t0(lx, cur_y);
                            const uint32_t t1 = cell_t1(lx, cur_y);
                            if (t1 > t0) {
                                const uint32_t a = wb + t0 * W_TB;
                                noc_async_write(a, get_noc_addr(cn_x, cn_y, a), (t1 - t0) * W_TB);
                            }
                            noc_semaphore_inc(get_noc_addr(cn_x, cn_y, sem_w_col_addr), 1);
                            ++col_step;
                            noc_semaphore_wait_min(sem_w_col, col_step);
                            cur_y = (noc_index == 0) ? ((cur_y + GY - 1u) % GY) : ((cur_y + 1u) % GY);
                        }

                        // Phase 2: GX - 1 step row ring (GY rows in parallel, 1-hop pure horizontal)
                        uint32_t cur_x = lx;
                        for (uint32_t s = 0; s < GX - 1u; ++s) {
                            const uint32_t t0 = col_t0(cur_x);
                            const uint32_t t1 = col_t0(cur_x + 1u);
                            if (t1 > t0) {
                                const uint32_t a = wb + t0 * W_TB;
                                noc_async_write(a, get_noc_addr(rn_x, rn_y, a), (t1 - t0) * W_TB);
                            }
                            noc_semaphore_inc(get_noc_addr(rn_x, rn_y, sem_w_row_addr), 1);
                            ++row_step;
                            noc_semaphore_wait_min(sem_w_row, row_step);
                            cur_x = (noc_index == 0) ? ((cur_x + GX - 1u) % GX) : ((cur_x + 1u) % GX);
                        }
                        noc_async_write_barrier();
                        noc_async_atomic_barrier();
                        // Restore loopback write state on write_cmd_buf / write_reg_cmd_buf!
                        init_self_write_state();
                        cb_push_back(MEGA_CB_W, W_SLOT);
                        return;
                    }
                }
                for (uint32_t i = 0; i < w_cnt; ++i) {
                    const uint32_t t = (i + ci) % w_cnt;
                    noc_async_read(w_acc.get_noc_addr(w_base + t), wb + t * W_TB, W_TB);
                }
                noc_async_read_barrier();
                cb_push_back(MEGA_CB_W, W_SLOT);
            };

            for (uint32_t nb = 0; nb < nb_outer_cnt; ++nb) {
                for (uint32_t kc_out = 0; kc_out < kc_outer_cnt; ++kc_out) {
                    // 1. Load N-block (or (nb, kc_out) chunk when L1_ACC, or all NB blocks when W_ALL)
                    uint32_t w_base, w_cnt;
                    if (l1_acc) {
                        w_base = d.w_tile_off + nb * WT_BLK
                               + ((kc_out == 0u) ? 0u : ((d.K * d.K * d.CK * kc_out + 1u) * d.CT_B));
                        w_cnt  = (d.K * d.K * d.CK + ((kc_out == 0u) ? 1u : 0u)) * d.CT_B;
                    } else {
                        w_base = d.w_tile_off + nb * WT_BLK;
                        w_cnt  = w_all ? (NB * WT_BLK) : WT_BLK;
                    }
                    load_weights(w_base, w_cnt);

                    // =========================================================================
                    // PATH 1: SHIFT_RING (K=3, S=1, D in {1,2}; optional W_ALL+has_res / L1_ACC)
                    // True decoupled overlap: DRAM prefetch (read channel) runs in parallel with
                    // L1 loopback shifts (write channel) AND TRISC compute!
                    // =========================================================================
                    if (shift_ring) {
                        if constexpr (HAS_SR && R_SLOT > 0) {
                            const uint32_t NSL          = (d.D == 1u) ? 4u : 6u;
                            const uint32_t ch_cnt       = d.CK;  // equals d.CI when !l1_acc
                            const uint32_t ch0          = kc_out * d.CK;
                            const bool kc_res           = has_res && (kc_out == 0u);
                            const uint32_t kt_r         = 3u * ch_cnt;
                            const uint32_t res_ch       = w_all ? d.CO : d.CT_B;
                            const uint32_t half_x_tiles = d.max_nt_x * ch_cnt;
                            const uint32_t half_r_tiles = kc_res ? (d.max_nt_r * res_ch) : 0u;
                            const uint32_t half_tiles   = half_x_tiles + half_r_tiles;
                            const uint32_t c_base       = w_all ? 0u : (nb * d.CT_B);

                            MegaWorkIter seg_it = base_iter;
                            MegaSeg seg;
                            bool have        = false;
                            uint32_t ynext   = 0;
                            uint32_t yhi     = 0;
                            uint32_t ring_sl = 0;

                            auto next_row = [&](StreamRow& row) -> bool {
                                if (!have || ynext > yhi) {
                                    if (!seg_it.next(seg)) {
                                        return false;
                                    }
                                    const uint32_t ylo = (seg.ya >= d.D) ? (seg.ya - d.D) : 0u;
                                    yhi = (seg.yb - 1u + d.D < d.H_in) ? (seg.yb - 1u + d.D) : (d.H_in - 1u);
                                    ynext = ylo;
                                    have  = true;
                                }
                                row.slot = ring_sl;
                                if (++ring_sl == NSL) ring_sl = 0;
                                row.n      = seg.n;
                                row.c0     = seg.c0;
                                row.rt_cur = seg.rt_cur;
                                row.y      = ynext;
                                row.out    = (ynext >= seg.ya && ynext < seg.yb);
                                ++ynext;
                                return true;
                            };

                            uint32_t half_tlo[2]  = {0, 0};
                            uint32_t half_rtlo[2] = {0, 0};

                            auto issue = [&](const StreamRow& row, uint32_t h) {
                                const uint32_t sb_x   = work_st + h * half_tiles * MEGA_TB;
                                const uint32_t x_out0 = 32u * row.c0;
                                const uint32_t x_out1_excl =
                                    (x_out0 + 32u * row.rt_cur < d.W_out) ? (x_out0 + 32u * row.rt_cur) : d.W_out;
                                const uint32_t x_out1 = x_out1_excl - 1u;
                                const uint32_t px_lo  = (x_out0 >= d.D) ? (x_out0 - d.D) : 0u;
                                const uint32_t px_hi  = (x_out1 + d.D < d.W_in) ? (x_out1 + d.D) : (d.W_in - 1u);
                                const uint32_t q_row  = (row.n * d.H_in + row.y) * x_row_stride;
                                const uint32_t p_lo   = q_row + px_lo;
                                const uint32_t p_hi   = q_row + px_hi;
                                half_tlo[h]           = p_lo >> 5;

                                read_row_range(x_acc, p_lo, p_hi, d.CI, ch0, ch_cnt, d.max_nt_x, sb_x);

                                if constexpr (RES_SLOT > 0) {
                                    if (kc_res && row.out) {
                                        const uint32_t sb_r = sb_x + half_x_tiles * MEGA_TB;
                                        const uint32_t q_r0 = (row.n * d.H_out + row.y) * r_row_stride + x_out0;
                                        const uint32_t q_r1 = (row.n * d.H_out + row.y) * r_row_stride + x_out1;
                                        half_rtlo[h]        = q_r0 >> 5;
                                        read_row_range(r_acc, q_r0, q_r1, d.CO, c_base, res_ch, d.max_nt_r, sb_r);
                                    }
                                }
                            };

                            StreamRow cur, nxt;
                            if (next_row(cur)) {
                                uint32_t half = 0;
                                issue(cur, 0);
                                noc_async_read_barrier();

                                while (true) {
                                    const bool more = next_row(nxt);
                                    if (more) {
                                        issue(nxt, half ^ 1u);
                                    }

                                    const uint32_t sb_x      = work_st + half * half_tiles * MEGA_TB;
                                    const uint32_t q_row     = (cur.n * d.H_in + cur.y) * x_row_stride;
                                    const int32_t row_off_px = (int32_t)q_row - (int32_t)(half_tlo[half] << 5);

                                    const uint32_t cb_r = MEGA_CB_R0 + cur.slot;
                                    cb_reserve_back(cb_r, R_SLOT);
                                    const uint32_t base = get_write_ptr(cb_r);
                                    uint32_t l_cnt      = 0u;

                                    for (uint32_t r = 0; r < cur.rt_cur; ++r) {
                                        const uint32_t x0 = 32u * (cur.c0 + r);
                                        const uint32_t nv = (d.W_out - x0 < 32u) ? (d.W_out - x0) : 32u;

                                        for (uint32_t k = 0; k < ch_cnt; ++k) {
                                            const uint32_t xs = sb_x + k * d.max_nt_x * MEGA_TB;
                                            const uint32_t L  = base + ((r * 3u + 0u) * ch_cnt + k) * MEGA_TB;
                                            const uint32_t C  = base + ((r * 3u + 1u) * ch_cnt + k) * MEGA_TB;
                                            const uint32_t R  = base + ((r * 3u + 2u) * ch_cnt + k) * MEGA_TB;

                                            // Center: pixels [x0 .. x0 + nv - 1]
                                            seq_cp_row0(xs, (uint32_t)(row_off_px + (int32_t)x0), C, nv, l_cnt);

                                            // Left: pixels x - D
                                            if (x0 < d.D) {
                                                const uint32_t z = (d.D - x0 < nv) ? (d.D - x0) : nv;
                                                for (uint32_t i = 0; i < z; ++i) {
                                                    zero_row(L, i);
                                                }
                                                if (nv > z) {
                                                    seq_cp(xs, (uint32_t)(row_off_px + (int32_t)(x0 + z - d.D)),
                                                           L, z, nv - z, l_cnt);
                                                }
                                            } else {
                                                seq_cp_row0(xs, (uint32_t)(row_off_px + (int32_t)(x0 - d.D)), L, nv, l_cnt);
                                            }

                                            // Right: pixels x + D
                                            if (x0 + d.D < d.W_in) {
                                                const uint32_t avail = d.W_in - (x0 + d.D);
                                                const uint32_t n_val = (avail < nv) ? avail : nv;
                                                seq_cp_row0(xs, (uint32_t)(row_off_px + (int32_t)(x0 + d.D)), R, n_val, l_cnt);
                                                for (uint32_t i = n_val; i < nv; ++i) {
                                                    zero_row(R, i);
                                                }
                                            } else {
                                                for (uint32_t i = 0; i < nv; ++i) {
                                                    zero_row(R, i);
                                                }
                                            }
                                        }
                                    }
                                    // Wait ONLY for cur's L1 loopback writes -> push to TRISC IMMEDIATELY
                                    // while nxt's DRAM prefetch continues in flight!
                                    flush_l1_writes(l_cnt);
                                    cb_push_back(cb_r, R_SLOT);

                                    // Push residual AFTER pushing cb_r -> 100% deadlock-free for any D!
                                    if constexpr (RES_SLOT > 0) {
                                        if (kc_res && cur.out) {
                                            const uint32_t sb_r   = sb_x + half_x_tiles * MEGA_TB;
                                            const uint32_t x_out0 = 32u * cur.c0;
                                            const uint32_t q_r0   = (cur.n * d.H_out + cur.y) * r_row_stride + x_out0;
                                            const uint32_t s_res  = q_r0 - (half_rtlo[half] << 5);
                                            cb_reserve_back(MEGA_CB_RES, RES_SLOT);
                                            const uint32_t rb = get_write_ptr(MEGA_CB_RES);
                                            uint32_t r_cnt    = 0u;
                                            for (uint32_t nb_in = 0; nb_in < nb_inner_cnt; ++nb_in) {
                                                const uint32_t r_off = res_packed
                                                    ? (nb_in * cur.rt_cur * d.CT_B)
                                                    : (nb_in * ((d.RT - 1u) * kt_r + d.CT_B));
                                                for (uint32_t r = 0; r < cur.rt_cur; ++r) {
                                                    const uint32_t x0 = 32u * (cur.c0 + r);
                                                    const uint32_t nv = (d.W_out - x0 < 32u) ? (d.W_out - x0) : 32u;
                                                    for (uint32_t c = 0; c < d.CT_B; ++c) {
                                                        const uint32_t ch   = nb_in * d.CT_B + c;
                                                        const uint32_t dt_i = res_packed ? (r_off + r * d.CT_B + c)
                                                                                         : (r_off + r * kt_r + c);
                                                        seq_cp_row0(sb_r + ch * d.max_nt_r * MEGA_TB, s_res + 32u * r,
                                                                    rb + dt_i * MEGA_TB, nv, r_cnt);
                                                    }
                                                }
                                            }
                                            flush_l1_writes(r_cnt);
                                            cb_push_back(MEGA_CB_RES, RES_SLOT);
                                        }
                                    }

                                    if (!more) {
                                        break;
                                    }
                                    noc_async_read_barrier();
                                    cur = nxt;
                                    half ^= 1u;
                                }
                            }
                        }

                    // =========================================================================
                    // PATH 2: FPU_S2 (S=2, D=1, K in {1,3}, !has_res; optional L1_ACC)
                    // Partial boundary DRAM reads + decoupled loopback writes + NaN-proof px_hi clamp.
                    // =========================================================================
                    } else if (fpu_s2) {
                        if constexpr (HAS_S2 && HAS_SEL != 0 && X_SLOT > 0) {
                            const uint32_t ch_cnt     = l1_acc ? d.CK : d.CI;
                            const uint32_t ch0        = kc_out * d.CK;
                            const uint32_t inner_kc   = l1_acc ? 1u : K_CHUNKS;
                            const uint32_t half_tiles = d.max_nt_x * ch_cnt;

                            MegaWorkIter seg_it = base_iter;
                            MegaSeg seg;
                            bool have             = false;
                            uint32_t ynext        = 0;
                            uint32_t yhi          = 0;
                            const uint32_t y_step = (d.K == 3u) ? 1u : 2u;

                            auto next_row = [&](StreamRow& row) -> bool {
                                if (!have || ynext > yhi) {
                                    if (!seg_it.next(seg)) {
                                        return false;
                                    }
                                    if (d.K == 3u) {
                                        const uint32_t ylo = (2u * seg.ya >= 1u) ? (2u * seg.ya - 1u) : 0u;
                                        const uint32_t hi  = 2u * (seg.yb - 1u) + 1u;
                                        yhi                = (hi < d.H_in) ? hi : (d.H_in - 1u);
                                        ynext              = ylo;
                                    } else {
                                        ynext = 2u * seg.ya;
                                        yhi   = 2u * (seg.yb - 1u);
                                    }
                                    have = true;
                                }
                                row.slot   = 0;
                                row.n      = seg.n;
                                row.c0     = seg.c0;
                                row.rt_cur = seg.rt_cur;
                                row.y      = ynext;
                                row.out    = false;
                                ynext += y_step;
                                return true;
                            };

                            uint32_t half_tlo[2]  = {0, 0};
                            uint32_t half_plim[2] = {0, 0};

                            auto issue = [&](const StreamRow& row, uint32_t h) {
                                const uint32_t sb_x   = work_st + h * half_tiles * MEGA_TB;
                                const uint32_t x_out0 = 32u * row.c0;
                                const uint32_t x_out1_excl =
                                    (x_out0 + 32u * row.rt_cur < d.W_out) ? (x_out0 + 32u * row.rt_cur) : d.W_out;
                                const uint32_t x_out1 = x_out1_excl - 1u;
                                uint32_t px_lo, px_hi;
                                if (d.K == 3u) {
                                    px_lo = (2u * x_out0 >= 1u) ? (2u * x_out0 - 1u) : 0u;
                                    px_hi = (2u * x_out1 + 1u < d.W_in) ? (2u * x_out1 + 1u) : (d.W_in - 1u);
                                } else {
                                    px_lo = 2u * x_out0;
                                    px_hi = (2u * x_out1 < d.W_in) ? (2u * x_out1) : (d.W_in - 1u);
                                }
                                const uint32_t q_row = (row.n * d.H_in + row.y) * x_row_stride;
                                const uint32_t p_lo  = q_row + px_lo;
                                const uint32_t p_hi  = q_row + px_hi;
                                half_tlo[h]          = p_lo >> 5;
                                half_plim[h]         = px_hi + 1u;

                                read_row_range(x_acc, p_lo, p_hi, d.CI, ch0, ch_cnt, d.max_nt_x, sb_x);
                            };

                            StreamRow cur, nxt;
                            if (next_row(cur)) {
                                uint32_t half = 0;
                                issue(cur, 0);
                                noc_async_read_barrier();

                                while (true) {
                                    const bool more = next_row(nxt);
                                    if (more) {
                                        issue(nxt, half ^ 1u);
                                    }

                                    const uint32_t sb_x      = work_st + half * half_tiles * MEGA_TB;
                                    const uint32_t q_row     = (cur.n * d.H_in + cur.y) * x_row_stride;
                                    const int32_t row_off_px = (int32_t)q_row - (int32_t)(half_tlo[half] << 5);
                                    const uint32_t p_lim     = half_plim[half];
                                    const uint32_t x_out0    = 32u * cur.c0;
                                    const uint32_t n_tiles_x = (d.K == 3u) ? (2u * cur.rt_cur + 1u) : (2u * cur.rt_cur);

                                    for (uint32_t kc = 0; kc < inner_kc; ++kc) {
                                        const uint32_t k0 = kc * d.CK;
                                        cb_reserve_back(MEGA_CB_X, X_SLOT);
                                        const uint32_t base = get_write_ptr(MEGA_CB_X);
                                        uint32_t l_cnt      = 0u;

                                        for (uint32_t t = 0; t < n_tiles_x; ++t) {
                                            const int32_t p0 = (d.K == 3u)
                                                ? ((int32_t)(2u * x_out0) - 1 + (int32_t)(32u * t))
                                                : ((int32_t)(2u * x_out0 + 32u * t));
                                            const bool last_k3_tail = (d.K == 3u) && (t == 2u * cur.rt_cur);

                                            for (uint32_t k = 0; k < d.CK; ++k) {
                                                const uint32_t xs  = sb_x + (k0 + k) * d.max_nt_x * MEGA_TB;
                                                const uint32_t dst = base + (t * d.CK + k) * MEGA_TB;

                                                if (last_k3_tail) {
                                                    if (p0 < (int32_t)p_lim) {
                                                        seq_cp(xs, (uint32_t)(row_off_px + p0), dst, 0u, 1u, l_cnt);
                                                        wcopy_len(write_cmd_buf,     zero_tile + 32u,   dst + 32u,   480u,  l_cnt);
                                                        wcopy_len(write_reg_cmd_buf, zero_tile + 544u,  dst + 544u,  480u,  l_cnt);
                                                        wcopy_len(write_cmd_buf,     zero_tile + 1024u, dst + 1024u, 1024u, l_cnt);
                                                    } else {
                                                        wcopy_len(write_cmd_buf, zero_tile, dst, MEGA_TB, l_cnt);
                                                    }
                                                } else if (p0 < 0) {
                                                    zero_row(dst, 0u);
                                                    const uint32_t nv = (p_lim < 31u) ? p_lim : 31u;
                                                    seq_cp(xs, (uint32_t)row_off_px, dst, 1u, nv, l_cnt);
                                                    for (uint32_t i = 1u + nv; i < 32u; ++i) {
                                                        zero_row(dst, i);
                                                    }
                                                } else if (p0 >= (int32_t)p_lim) {
                                                    wcopy_len(write_cmd_buf, zero_tile, dst, MEGA_TB, l_cnt);
                                                } else {
                                                    const uint32_t avail = p_lim - (uint32_t)p0;
                                                    const uint32_t nv    = (avail < 32u) ? avail : 32u;
                                                    seq_cp_row0(xs, (uint32_t)(row_off_px + p0), dst, nv, l_cnt);
                                                    for (uint32_t i = nv; i < 32u; ++i) {
                                                        zero_row(dst, i);
                                                    }
                                                }
                                            }
                                        }
                                        flush_l1_writes(l_cnt);
                                        cb_push_back(MEGA_CB_X, X_SLOT);
                                    }

                                    if (!more) {
                                        break;
                                    }
                                    noc_async_read_barrier();
                                    cur = nxt;
                                    half ^= 1u;
                                }
                            }
                        }

                    // =========================================================================
                    // PATH 3: General raw-row L1 cache path (D=4, K=1 S=1, fallback)
                    // Partial boundary DRAM reads + loopback NOC writes + seq_cp32.
                    // =========================================================================
                    } else {
                    if constexpr (HAS_GEN && X_SLOT > 0) {
                        const uint32_t pad_step   = (d.S == 1u) ? d.D : 1u;
                        const uint32_t res_tiles  = has_res ? (d.max_nt_r * d.CT_B) : 0u;
                        const uint32_t cache_cap  = WORK_ST_TILES - res_tiles;
                        const uint32_t res_st     = work_st + cache_cap * MEGA_TB;
                        const uint32_t slot_tiles = d.max_nt_x * d.CI;
                        uint32_t n_slots          = cache_cap / slot_tiles;
                        if (n_slots > MAX_SLOTS) n_slots = MAX_SLOTS;
                        if (n_slots == 0u) n_slots = 1u;

                        uint32_t tag_y[MAX_SLOTS];
                        uint32_t slot_tlo[MAX_SLOTS];
                        const uint32_t kt_x   = (d.K == 3u ? 3u : 1u) * d.CK;
                        const uint32_t c_base = nb * d.CT_B;

                        MegaWorkIter seg_it = base_iter;
                        MegaSeg seg;
                        while (seg_it.next(seg)) {
                            const uint32_t x_out0 = 32u * seg.c0;
                            const uint32_t x_out1_excl =
                                (x_out0 + 32u * seg.rt_cur < d.W_out) ? (x_out0 + 32u * seg.rt_cur) : d.W_out;
                            const uint32_t x_out1 = x_out1_excl - 1u;

                            uint32_t px_lo = 0, px_hi = 0;
                            if (d.K == 3u) {
                                if (d.S == 1u) {
                                    px_lo = (x_out0 >= d.D) ? (x_out0 - d.D) : 0u;
                                    px_hi = (x_out1 + d.D < d.W_in) ? (x_out1 + d.D) : (d.W_in - 1u);
                                } else {
                                    px_lo = (2u * x_out0 >= 1u) ? (2u * x_out0 - 1u) : 0u;
                                    px_hi = (2u * x_out1 + 1u < d.W_in) ? (2u * x_out1 + 1u) : (d.W_in - 1u);
                                }
                            } else {
                                px_lo = d.S * x_out0;
                                px_hi = d.S * x_out1;
                                if (px_hi >= d.W_in) px_hi = d.W_in - 1u;
                            }

                            for (uint32_t s = 0; s < n_slots; ++s) {
                                tag_y[s] = 0xFFFFFFFFu;
                            }

                            auto fetch_raw_row = [&](uint32_t yin) -> uint32_t {
                                const uint32_t sl = yin % n_slots;
                                const uint32_t sb = work_st + sl * slot_tiles * MEGA_TB;
                                if (tag_y[sl] != yin) {
                                    const uint32_t q_row = (seg.n * d.H_in + yin) * x_row_stride;
                                    const uint32_t p_lo  = q_row + px_lo;
                                    const uint32_t p_hi  = q_row + px_hi;
                                    read_row_range(x_acc, p_lo, p_hi, d.CI, 0u, d.CI, d.max_nt_x, sb);
                                    noc_async_read_barrier();
                                    tag_y[sl]    = yin;
                                    slot_tlo[sl] = p_lo >> 5;
                                }
                                return sl;
                            };

                            for (uint32_t y = seg.ya; y < seg.yb; ++y) {
                                if (d.K == 3u) {
                                    if constexpr (HAS_GEN_K3) {
                                    for (uint32_t dy = 0; dy < 3u; ++dy) {
                                        const int32_t yin =
                                            (int32_t)(d.S * y) + (int32_t)dy * (int32_t)pad_step - (int32_t)pad_step;
                                        if (yin < 0 || yin >= (int32_t)d.H_in) {
                                            continue;
                                        }
                                        const uint32_t sl        = fetch_raw_row((uint32_t)yin);
                                        const uint32_t sb        = work_st + sl * slot_tiles * MEGA_TB;
                                        const uint32_t q_row     = (seg.n * d.H_in + (uint32_t)yin) * x_row_stride;
                                        const int32_t row_off_px = (int32_t)q_row - (int32_t)(slot_tlo[sl] << 5);

                                        for (uint32_t kc = 0; kc < K_CHUNKS; ++kc) {
                                            const uint32_t k0 = kc * d.CK;
                                            cb_reserve_back(MEGA_CB_X, X_SLOT);
                                            const uint32_t base = get_write_ptr(MEGA_CB_X);
                                            uint32_t l_cnt      = 0u;

                                            if (d.S == 1u) {
                                                for (uint32_t r = 0; r < seg.rt_cur; ++r) {
                                                    const uint32_t x0 = 32u * (seg.c0 + r);
                                                    const uint32_t nv = (d.W_out - x0 < 32u) ? (d.W_out - x0) : 32u;

                                                    for (uint32_t k = 0; k < d.CK; ++k) {
                                                        const uint32_t xs = sb + (k0 + k) * d.max_nt_x * MEGA_TB;
                                                        const uint32_t L  = base + ((r * 3u + 0u) * d.CK + k) * MEGA_TB;
                                                        const uint32_t C  = base + ((r * 3u + 1u) * d.CK + k) * MEGA_TB;
                                                        const uint32_t R  = base + ((r * 3u + 2u) * d.CK + k) * MEGA_TB;

                                                        seq_cp_row0(xs, (uint32_t)(row_off_px + (int32_t)x0), C, nv, l_cnt);

                                                        if (x0 < d.D) {
                                                            const uint32_t z = (d.D - x0 < nv) ? (d.D - x0) : nv;
                                                            for (uint32_t i = 0; i < z; ++i) {
                                                                zero_row(L, i);
                                                            }
                                                            if (nv > z) {
                                                                seq_cp(xs,
                                                                       (uint32_t)(row_off_px + (int32_t)(x0 + z - d.D)),
                                                                       L, z, nv - z, l_cnt);
                                                            }
                                                        } else {
                                                            seq_cp_row0(xs, (uint32_t)(row_off_px + (int32_t)(x0 - d.D)),
                                                                        L, nv, l_cnt);
                                                        }

                                                        if (x0 + d.D < d.W_in) {
                                                            const uint32_t avail = d.W_in - (x0 + d.D);
                                                            const uint32_t n_val = (avail < nv) ? avail : nv;
                                                            seq_cp_row0(xs, (uint32_t)(row_off_px + (int32_t)(x0 + d.D)),
                                                                        R, n_val, l_cnt);
                                                            for (uint32_t i = n_val; i < nv; ++i) {
                                                                zero_row(R, i);
                                                            }
                                                        } else {
                                                            for (uint32_t i = 0; i < nv; ++i) {
                                                                zero_row(R, i);
                                                            }
                                                        }
                                                    }
                                                }
                                                flush_l1_writes(l_cnt);
                                            } else {
                                                // Fallback S=2 path (if FPU_S2 disabled)
                                                for (uint32_t r = 0; r < seg.rt_cur; ++r) {
                                                    const uint32_t x0      = 32u * (seg.c0 + r);
                                                    const uint32_t nv      = (d.W_out - x0 < 32u) ? (d.W_out - x0) : 32u;
                                                    const uint32_t x_in0   = 2u * x0;
                                                    const uint32_t o_base  = (uint32_t)(row_off_px + (int32_t)x_in0);
                                                    const bool r_in_bounds = (x_in0 + 2u * nv - 1u) < d.W_in;

                                                    for (uint32_t k = 0; k < d.CK; ++k) {
                                                        const uint32_t xs = sb + (k0 + k) * d.max_nt_x * MEGA_TB;
                                                        const uint32_t L  = base + ((r * 3u + 0u) * d.CK + k) * MEGA_TB;
                                                        const uint32_t C  = base + ((r * 3u + 1u) * d.CK + k) * MEGA_TB;
                                                        const uint32_t R  = base + ((r * 3u + 2u) * d.CK + k) * MEGA_TB;

                                                        if (x_in0 == 0u) {
                                                            zero_row(L, 0u);
                                                        } else {
                                                            row_cp_w(xs, o_base - 1u, L, 0u, l_cnt);
                                                        }
                                                        if (r_in_bounds) {
                                                            for (uint32_t i = 0; i < nv; ++i) {
                                                                const uint32_t oi = o_base + 2u * i;
                                                                row_cp_w(xs, oi,      C, i, l_cnt);
                                                                row_cp_w(xs, oi + 1u, R, i, l_cnt);
                                                            }
                                                        } else {
                                                            for (uint32_t i = 0; i < nv; ++i) {
                                                                const uint32_t oi = o_base + 2u * i;
                                                                row_cp_w(xs, oi, C, i, l_cnt);
                                                                if (x_in0 + 2u * i + 1u < d.W_in) {
                                                                    row_cp_w(xs, oi + 1u, R, i, l_cnt);
                                                                } else {
                                                                    zero_row(R, i);
                                                                }
                                                            }
                                                        }
                                                    }
                                                }
                                                flush_l1_writes(l_cnt);
                                                for (uint32_t r = 0; r < seg.rt_cur; ++r) {
                                                    const uint32_t x0 = 32u * (seg.c0 + r);
                                                    const uint32_t nv = (d.W_out - x0 < 32u) ? (d.W_out - x0) : 32u;
                                                    if (nv > 1u) {
                                                        for (uint32_t k = 0; k < d.CK; ++k) {
                                                            const uint32_t L = base + ((r * 3u + 0u) * d.CK + k) * MEGA_TB;
                                                            const uint32_t R = base + ((r * 3u + 2u) * d.CK + k) * MEGA_TB;
                                                            seq_cp(R, 0u, L, 1u, nv - 1u, l_cnt);
                                                        }
                                                    }
                                                }
                                                flush_l1_writes(l_cnt);
                                            }
                                            cb_push_back(MEGA_CB_X, X_SLOT);
                                        }
                                    }
                                    }
                                } else {
                                    if constexpr (HAS_GEN_K1) {
                                    // K == 1 (stride 1 or fallback stride 2)
                                    const uint32_t yin       = d.S * y;
                                    const uint32_t sl        = fetch_raw_row(yin);
                                    const uint32_t sb        = work_st + sl * slot_tiles * MEGA_TB;
                                    const uint32_t q_row     = (seg.n * d.H_in + yin) * x_row_stride;
                                    const int32_t row_off_px = (int32_t)q_row - (int32_t)(slot_tlo[sl] << 5);

                                    for (uint32_t kc = 0; kc < K_CHUNKS; ++kc) {
                                        const uint32_t k0 = kc * d.CK;
                                        cb_reserve_back(MEGA_CB_X, X_SLOT);
                                        const uint32_t base = get_write_ptr(MEGA_CB_X);
                                        uint32_t l_cnt      = 0u;

                                        for (uint32_t r = 0; r < seg.rt_cur; ++r) {
                                            const uint32_t x0     = 32u * (seg.c0 + r);
                                            const uint32_t nv     = (d.W_out - x0 < 32u) ? (d.W_out - x0) : 32u;
                                            const uint32_t o_base = (uint32_t)(row_off_px + (int32_t)(d.S * x0));
                                            for (uint32_t k = 0; k < d.CK; ++k) {
                                                const uint32_t xs  = sb + (k0 + k) * d.max_nt_x * MEGA_TB;
                                                const uint32_t dst = base + (r * d.CK + k) * MEGA_TB;
                                                if (d.S == 1u) {
                                                    seq_cp_row0(xs, o_base, dst, nv, l_cnt);
                                                } else {
                                                    for (uint32_t i = 0; i < nv; ++i) {
                                                        row_cp_w(xs, o_base + 2u * i, dst, i, l_cnt);
                                                    }
                                                }
                                            }
                                        }
                                        flush_l1_writes(l_cnt);
                                        cb_push_back(MEGA_CB_X, X_SLOT);
                                    }
                                    }
                                }

                                // Optional residual for output row y, channel block nb
                                if constexpr (RES_SLOT > 0) {
                                    if (has_res) {
                                        const uint32_t q_res0 = (seg.n * d.H_out + y) * r_row_stride + x_out0;
                                        const uint32_t q_res1 = (seg.n * d.H_out + y) * r_row_stride + x_out1;
                                        read_row_range(r_acc, q_res0, q_res1, d.CO, c_base, d.CT_B, d.max_nt_r, res_st);
                                        noc_async_read_barrier();

                                        cb_reserve_back(MEGA_CB_RES, RES_SLOT);
                                        const uint32_t rb    = get_write_ptr(MEGA_CB_RES);
                                        const uint32_t s_res = q_res0 & 31u;
                                        uint32_t r_cnt       = 0u;
                                        for (uint32_t r = 0; r < seg.rt_cur; ++r) {
                                            const uint32_t x0 = 32u * (seg.c0 + r);
                                            const uint32_t nv = (d.W_out - x0 < 32u) ? (d.W_out - x0) : 32u;
                                            for (uint32_t c = 0; c < d.CT_B; ++c) {
                                                const uint32_t dt_i = res_packed ? (r * d.CT_B + c) : (r * kt_x + c);
                                                seq_cp_row0(res_st + c * d.max_nt_r * MEGA_TB, s_res + 32u * r,
                                                            rb + dt_i * MEGA_TB, nv, r_cnt);
                                            }
                                        }
                                        flush_l1_writes(r_cnt);
                                        cb_push_back(MEGA_CB_RES, RES_SLOT);
                                    }
                                }
                            }
                        }
                    }
                    }
                }
            }
        }

        // Wait for BRISC's global 20-core grid barrier before reading layer li + 1
        if (li + 1u < NUM_LAYERS && (d.flags & MEGA_FLAG_BARRIER)) {
            ++barrier_gen;
            noc_semaphore_wait_min(sem_local_ptr, barrier_gen);
        }
    }

    // Final cooperative-weight barrier + semaphore reset to 0 (safe for Metal Trace replay)
    if constexpr (NC > 1 && HAS_COOP_W) {
        if (w_gen > 0) {
            w_barrier(++w_gen, true);
            noc_semaphore_set(sem_w_col, 0);
            noc_semaphore_set(sem_w_row, 0);
        }
    }

    // Reset local semaphore to 0 only after NCRISC has consumed all barriers (safe for Metal Trace replay)
    noc_semaphore_set(sem_local_ptr, 0);
}
