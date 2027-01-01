// SPDX-License-Identifier: Apache-2.0
// Wave 4H-A fused `gipm_fuse` reader (NCRISC) for BOS Eagle-N A0:
//   Replaces up2_tile(pbev) + _mega_gipm(gipm_proj.0, 3x3 ReLU) + up2_tile(l0, h, gipm_proj.1)
//   with ONE fused kernel reading pbev (1x HI x WI x 32) and l0 (1x HI x WI x 48) directly from DRAM.
//
// Features:
//   - Partial 32B-aligned boundary DRAM reads (read_partial_tile / read_row_range) matching DRAM/L1
//     mod-64 byte offsets ([BOS-ARCH-001]) -> ~1.0x minimum DRAM read traffic.
//   - Double-buffered DRAM staging (cb_st) overlapped with decoupled L1-to-L1 NOC loopback writes
//     (write_cmd_buf / write_reg_cmd_buf ping-pong + branchless seq_cp32): pushes cur to TRISC
//     immediately while nxt's DRAM prefetch remains in flight.
//   - Builds all constant CBs in L1 while w0 (20 tiles), w1 (6 tiles), and the first input row
//     stream from DRAM:
//       * cb_d   (11 tiles): exact {0, 1} BF16 selection matrices for pbev -> pu(L,C,R) & l0 -> up2(l0)
//       * cb_one (ONE_TILES): col-0 ones tiles for bias matmuls (shared across kt=3 and kt=2!)
//       * cb_eye (3 tiles):  [0, I_32, 0] identity tiles for ct=2, rt<=4, kt=2 residual add.
#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

constexpr uint32_t HI     = get_compile_time_arg_val(0);
constexpr uint32_t WI     = get_compile_time_arg_val(1);
constexpr uint32_t NC     = get_compile_time_arg_val(2);
constexpr uint32_t GX     = get_compile_time_arg_val(3);
constexpr uint32_t RT     = get_compile_time_arg_val(4);
constexpr uint32_t MAX_NT = get_compile_time_arg_val(5);
constexpr uint32_t cb_w0  = get_compile_time_arg_val(6);
constexpr uint32_t cb_w1  = get_compile_time_arg_val(7);
constexpr uint32_t cb_d   = get_compile_time_arg_val(8);
constexpr uint32_t cb_one = get_compile_time_arg_val(9);
constexpr uint32_t cb_eye = get_compile_time_arg_val(10);
constexpr uint32_t cb_p   = get_compile_time_arg_val(11);
constexpr uint32_t cb_l0  = get_compile_time_arg_val(12);
constexpr uint32_t cb_st  = get_compile_time_arg_val(13);

constexpr auto p_args  = TensorAccessorArgs<14>();
constexpr auto l0_args = TensorAccessorArgs<p_args.next_compile_time_args_offset()>();
constexpr auto w0_args = TensorAccessorArgs<l0_args.next_compile_time_args_offset()>();
constexpr auto w1_args = TensorAccessorArgs<w0_args.next_compile_time_args_offset()>();

constexpr uint32_t TB        = 2048u;
constexpr uint32_t ONE_BF16  = 0x3F80u;
constexpr uint32_t W0_TILES  = 20u;
constexpr uint32_t W1_TILES  = 6u;
constexpr uint32_t D_TILES   = 11u;
constexpr uint32_t EYE_TILES = 3u;
constexpr uint32_t ONE_TILES = (RT - 1u) * 3u + 1u;

constexpr uint32_t WO        = 2u * WI;
constexpr uint32_t CT_I      = (WI + 31u) >> 5;
constexpr uint32_t WL_I      = WI - 32u * (CT_I - 1u);
constexpr uint32_t CT_O      = (WO + 31u) >> 5;
constexpr uint32_t WL_O      = WO - 32u * (CT_O - 1u);
constexpr uint32_t LAST_ODD  = (CT_O - 1u) & 1u;
constexpr uint32_t BASE_LAST = LAST_ODD ? 16u : 0u;

constexpr uint32_t HALF_ST_TILES = 2u * MAX_NT;
constexpr uint32_t ST_TILES      = 2u * HALF_ST_TILES + 1u;

// Selection matrix tile indices inside cb_d (11 tiles)
constexpr uint32_t D_C_EVEN = 0u;
constexpr uint32_t D_C_ODD  = 1u;
constexpr uint32_t D_C_LAST = 2u;
constexpr uint32_t D_L0     = 3u;
constexpr uint32_t D_L_PREV = 4u;
constexpr uint32_t D_L_ODD  = 5u;
constexpr uint32_t D_L_LAST = 6u;
constexpr uint32_t D_R_EVEN = 7u;
constexpr uint32_t D_R_ODD  = 8u;
constexpr uint32_t D_R_NEXT = 9u;
constexpr uint32_t D_R_LAST = 10u;

FORCE_INLINE uint32_t row_off(uint32_t a) {
    return ((a >> 4) << 10) + ((a & 15u) << 5);
}

// Decoupled L1-to-L1 loopback writes on NOC write channel (zero contention with DRAM read channel!)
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
    for (uint32_t q = 0; q < TB / 4u; ++q) {
        p[q] = 0u;
    }
}

static __attribute__((noinline)) void zero_row(uint32_t tile_base, uint32_t row) {
    const uint32_t off = row_off(row);
    volatile tt_l1_ptr uint32_t* p0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tile_base + off);
    volatile tt_l1_ptr uint32_t* p1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tile_base + off + 512u);
    for (uint32_t q = 0; q < 8u; ++q) {
        p0[q] = 0u;
        p1[q] = 0u;
    }
}

FORCE_INLINE void set_tile_bf16(uint32_t tile_base, uint32_t row, uint32_t col, uint16_t val) {
    const uint32_t face = ((row >> 4) << 1) | (col >> 4);
    const uint32_t idx  = (face << 8) + ((row & 15u) << 4) + (col & 15u);
    volatile tt_l1_ptr uint16_t* p = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(tile_base);
    p[idx] = val;
}

static __attribute__((noinline)) void seq_cp(
    uint32_t sb, uint32_t o, uint32_t dst, uint32_t d, uint32_t n, uint32_t& cnt) {
    while (n) {
        uint32_t run      = n;
        const uint32_t ro = 16u - (o & 15u);
        const uint32_t rd = 16u - (d & 15u);
        if (run > ro) run = ro;
        if (run > rd) run = rd;
        const uint32_t sa = sb + (o >> 5) * TB + row_off(o & 31u);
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

// Branchless 32-row tile copy (d == 0, n == 32) ping-ponging write_cmd_buf & write_reg_cmd_buf.
static __attribute__((noinline)) void seq_cp32(uint32_t sb, uint32_t o, uint32_t dst, uint32_t& cnt) {
    const uint32_t u  = o & 15u;
    const uint32_t p0 = sb + (o >> 5) * TB + (((o >> 4) & 1u) << 10);
    if (u == 0u) {
        if ((o & 31u) == 0u) {
            wcopy_len(write_cmd_buf, p0, dst, TB, cnt);
            return;
        }
        const uint32_t o1 = o + 16u;
        const uint32_t p1 = sb + (o1 >> 5) * TB + (((o1 >> 4) & 1u) << 10);
        wcopy_len(write_cmd_buf,     p0, dst,         1024u, cnt);
        wcopy_len(write_reg_cmd_buf, p1, dst + 1024u, 1024u, cnt);
        return;
    }
    const uint32_t o1 = o + 16u;
    const uint32_t o2 = o + 32u;
    const uint32_t p1 = sb + (o1 >> 5) * TB + (((o1 >> 4) & 1u) << 10);
    const uint32_t p2 = sb + (o2 >> 5) * TB + (((o2 >> 4) & 1u) << 10);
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

FORCE_INLINE void seq_cp_row0(uint32_t sb, uint32_t o, uint32_t dst, uint32_t nv, uint32_t& cnt) {
    if (nv == 32u) {
        seq_cp32(sb, o, dst, cnt);
    } else {
        seq_cp(sb, o, dst, 0u, nv, cnt);
    }
}

// Partial 32B-aligned DRAM read of rows [r_start .. r_end] of DRAM tile page -> L1 tile dst.
// Precondition: dst is 64B-aligned; identical byte offset on DRAM & L1 satisfies [BOS-ARCH-001] ALWAYS.
template <typename Acc>
static __attribute__((noinline)) void read_partial_tile(
    const Acc& acc, uint32_t page, uint32_t dst, uint32_t r_start, uint32_t r_end) {
    if (r_start == 0u && r_end == 31u) {
        noc_async_read_one_packet(acc.get_noc_addr(page), dst, TB);
        return;
    }
    if (r_end < 16u) {
        const uint32_t cnt = r_end - r_start + 1u;
        if ((r_start == 0u && r_end == 15u) || cnt > 12u) {
            noc_async_read_one_packet(acc.get_noc_addr(page, 0u), dst, 1024u);
        } else {
            const uint32_t off = r_start << 5;
            const uint32_t len = cnt << 5;
            noc_async_read_one_packet(acc.get_noc_addr(page, off),        dst + off,        len);
            noc_async_read_one_packet(acc.get_noc_addr(page, off + 512u), dst + off + 512u, len);
        }
        return;
    }
    if (r_start >= 16u) {
        const uint32_t cnt = r_end - r_start + 1u;
        if ((r_start == 16u && r_end == 31u) || cnt > 12u) {
            noc_async_read_one_packet(acc.get_noc_addr(page, 1024u), dst + 1024u, 1024u);
        } else {
            const uint32_t off = 1024u + ((r_start - 16u) << 5);
            const uint32_t len = cnt << 5;
            noc_async_read_one_packet(acc.get_noc_addr(page, off),        dst + off,        len);
            noc_async_read_one_packet(acc.get_noc_addr(page, off + 512u), dst + off + 512u, len);
        }
        return;
    }
    const uint32_t n_top = 16u - r_start;
    const uint32_t n_bot = r_end - 15u;
    if (n_top + n_bot >= 24u) {
        noc_async_read_one_packet(acc.get_noc_addr(page), dst, TB);
        return;
    }
    if (r_start == 0u || n_top >= 13u) {
        noc_async_read_one_packet(acc.get_noc_addr(page, 0u), dst, 1024u);
    } else {
        const uint32_t off = r_start << 5;
        const uint32_t len = n_top << 5;
        noc_async_read_one_packet(acc.get_noc_addr(page, off),        dst + off,        len);
        noc_async_read_one_packet(acc.get_noc_addr(page, off + 512u), dst + off + 512u, len);
    }
    if (r_end == 31u || n_bot >= 13u) {
        noc_async_read_one_packet(acc.get_noc_addr(page, 1024u), dst + 1024u, 1024u);
    } else {
        const uint32_t len = n_bot << 5;
        noc_async_read_one_packet(acc.get_noc_addr(page, 1024u), dst + 1024u, len);
        noc_async_read_one_packet(acc.get_noc_addr(page, 1536u), dst + 1536u, len);
    }
}

template <typename Acc>
static __attribute__((noinline)) void read_row_range(
    const Acc& acc, uint32_t p_lo, uint32_t p_hi, uint32_t n_ch, uint32_t sb) {
    const uint32_t t_lo   = p_lo >> 5;
    const uint32_t t_hi   = p_hi >> 5;
    const uint32_t nt     = t_hi - t_lo + 1u;
    const uint32_t lo_mod = p_lo & 31u;
    const uint32_t hi_mod = p_hi & 31u;
    for (uint32_t k = 0; k < n_ch; ++k) {
        const uint32_t dst_k = sb + k * MAX_NT * TB;
        for (uint32_t t = 0; t < nt; ++t) {
            const uint32_t r0 = (t == 0u) ? lo_mod : 0u;
            const uint32_t r1 = (t + 1u == nt) ? hi_mod : 31u;
            read_partial_tile(acc, (t_lo + t) * n_ch + k, dst_k + t * TB, r0, r1);
        }
    }
}

static void init_d_cb() {
    cb_reserve_back(cb_d, D_TILES);
    const uint32_t db = get_write_ptr(cb_d);
    for (uint32_t t = 0; t < D_TILES; ++t) {
        zero_tile_scalar(db + t * TB);
    }
    // Center selection matrices
    for (uint32_t r = 0; r < 32u; ++r) {
        set_tile_bf16(db + D_C_EVEN * TB, r, r >> 1,        (uint16_t)ONE_BF16);
        set_tile_bf16(db + D_C_ODD  * TB, r, 16u + (r >> 1), (uint16_t)ONE_BF16);
    }
    for (uint32_t r = 0; r < WL_O; ++r) {
        set_tile_bf16(db + D_C_LAST * TB, r, BASE_LAST + (r >> 1), (uint16_t)ONE_BF16);
    }
    // Left-shift selection matrices
    for (uint32_t r = 1u; r < 32u; ++r) {
        set_tile_bf16(db + D_L0 * TB, r, (r - 1u) >> 1, (uint16_t)ONE_BF16);
    }
    set_tile_bf16(db + D_L_PREV * TB, 0u, 31u, (uint16_t)ONE_BF16);
    set_tile_bf16(db + D_L_ODD  * TB, 0u, 15u, (uint16_t)ONE_BF16);
    for (uint32_t r = 1u; r < 32u; ++r) {
        set_tile_bf16(db + D_L_ODD * TB, r, 16u + ((r - 1u) >> 1), (uint16_t)ONE_BF16);
    }
    if constexpr (LAST_ODD != 0u) {
        set_tile_bf16(db + D_L_LAST * TB, 0u, 15u, (uint16_t)ONE_BF16);
        for (uint32_t r = 1u; r < WL_O; ++r) {
            set_tile_bf16(db + D_L_LAST * TB, r, 16u + ((r - 1u) >> 1), (uint16_t)ONE_BF16);
        }
    } else {
        for (uint32_t r = 1u; r < WL_O; ++r) {
            set_tile_bf16(db + D_L_LAST * TB, r, (r - 1u) >> 1, (uint16_t)ONE_BF16);
        }
    }
    // Right-shift selection matrices
    for (uint32_t r = 0; r < 31u; ++r) {
        set_tile_bf16(db + D_R_EVEN * TB, r, (r + 1u) >> 1,         (uint16_t)ONE_BF16);
        set_tile_bf16(db + D_R_ODD  * TB, r, 16u + ((r + 1u) >> 1), (uint16_t)ONE_BF16);
    }
    set_tile_bf16(db + D_R_EVEN * TB, 31u, 16u, (uint16_t)ONE_BF16);
    set_tile_bf16(db + D_R_NEXT * TB, 31u, 0u,  (uint16_t)ONE_BF16);
    for (uint32_t r = 0; r + 1u < WL_O; ++r) {
        set_tile_bf16(db + D_R_LAST * TB, r, BASE_LAST + ((r + 1u) >> 1), (uint16_t)ONE_BF16);
    }
    cb_push_back(cb_d, D_TILES);
}

static void init_ones_cb() {
    cb_reserve_back(cb_one, ONE_TILES);
    const uint32_t ob = get_write_ptr(cb_one);
    zero_tile_scalar(ob);
    volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ob);
    for (uint32_t r = 0; r < 16u; ++r) {
        p[r * 8u]                 = ONE_BF16;  // face 0 row r col 0
        p[(1024u + r * 32u) / 4u] = ONE_BF16;  // face 2 row r col 0
    }
    uint32_t cnt = 0u;
    for (uint32_t t = 1u; t < ONE_TILES; ++t) {
        wcopy_len(write_cmd_buf, ob, ob + t * TB, TB, cnt);
    }
    flush_l1_writes(cnt);
    cb_push_back(cb_one, ONE_TILES);
}

static void init_eye_cb() {
    cb_reserve_back(cb_eye, EYE_TILES);
    const uint32_t eb = get_write_ptr(cb_eye);
    for (uint32_t t = 0; t < EYE_TILES; ++t) {
        zero_tile_scalar(eb + t * TB);
    }
    const uint32_t mid = eb + TB;  // [0, I_32, 0]
    for (uint32_t r = 0; r < 32u; ++r) {
        set_tile_bf16(mid, r, r, (uint16_t)ONE_BF16);
    }
    cb_push_back(cb_eye, EYE_TILES);
}

struct FetchItem {
    uint32_t y;
    bool     is_l0;  // false: pbev row -> cb_p (1 ch); true: l0 row -> cb_l0 (2 ch)
};

// Exact 1-to-1 stream generator matching gf_compute.cpp consumption order:
//   [optional (P, y0-1)], (P, y0), then for yi = y0..y1-1: (L, yi), [if yi+1<HI: (P, yi+1)].
struct FetchStream {
    uint32_t y0;
    uint32_t y1;
    uint32_t yi;
    uint32_t state;  // 0: y0-1 P, 1: y0 P, 2: yi L, 3: yi+1 P, 4: done

    FORCE_INLINE void init(uint32_t y0_, uint32_t y1_) {
        y0    = y0_;
        y1    = y1_;
        yi    = y0_;
        state = (y0_ > 0u) ? 0u : 1u;
    }

    FORCE_INLINE bool next(FetchItem& out) {
        if (state == 0u) {
            out   = {y0 - 1u, false};
            state = 1u;
            return true;
        }
        if (state == 1u) {
            out   = {y0, false};
            state = 2u;
            return true;
        }
        if (state == 2u) {
            if (yi >= y1) {
                state = 4u;
                return false;
            }
            out   = {yi, true};
            state = (yi + 1u < HI) ? 3u : 2u;
            if (state == 2u) {
                ++yi;
            }
            return true;
        }
        if (state == 3u) {
            out = {yi + 1u, false};
            ++yi;
            state = 2u;
            return true;
        }
        return false;
    }
};

void kernel_main() {
    const uint32_t ci = get_absolute_logical_y() * GX + get_absolute_logical_x();
    if (ci >= NC) {
        return;
    }
    const uint32_t y0 = ci * HI / NC;
    const uint32_t y1 = (ci + 1u) * HI / NC;
    if (y0 >= y1) {
        return;
    }

    const auto p_acc  = TensorAccessor(p_args,  get_common_arg_val<uint32_t>(0), TB);
    const auto l0_acc = TensorAccessor(l0_args, get_common_arg_val<uint32_t>(1), TB);
    const auto w0_acc = TensorAccessor(w0_args, get_common_arg_val<uint32_t>(2), TB);
    const auto w1_acc = TensorAccessor(w1_args, get_common_arg_val<uint32_t>(3), TB);

    // Arm decoupled self-L1 loopback NOC write state once for the entire kernel
    const uint64_t self_noc_addr = get_noc_addr(0);
    ncrisc_noc_write_set_state<false, false>(noc_index, write_cmd_buf, self_noc_addr, 0u, NOC_UNICAST_WRITE_VC);
    if constexpr (write_reg_cmd_buf != write_cmd_buf) {
        ncrisc_noc_write_set_state<false, false>(
            noc_index, write_reg_cmd_buf, self_noc_addr, 0u, NOC_UNICAST_WRITE_VC);
    }

    // Reserve private double-buffered staging CB (64B-aligned base for [BOS-ARCH-001])
    cb_reserve_back(cb_st, ST_TILES);
    const uint32_t st_base = (get_write_ptr(cb_st) + 63u) & ~63u;

    auto issue_item = [&](const FetchItem& it, uint32_t half) {
        const uint32_t sb   = st_base + half * HALF_ST_TILES * TB;
        const uint32_t p_lo = it.y * WI;
        const uint32_t p_hi = p_lo + WI - 1u;
        if (it.is_l0) {
            read_row_range(l0_acc, p_lo, p_hi, 2u, sb);
        } else {
            read_row_range(p_acc, p_lo, p_hi, 1u, sb);
        }
    };

    // Issue w0 (20 tiles), w1 (6 tiles), and first input row DRAM reads BEFORE building L1 constants!
    cb_reserve_back(cb_w0, W0_TILES);
    const uint32_t w0_l1 = get_write_ptr(cb_w0);
    for (uint32_t i = 0; i < W0_TILES; ++i) {
        const uint32_t t = (i + ci) % W0_TILES;
        noc_async_read_one_packet(w0_acc.get_noc_addr(t), w0_l1 + t * TB, TB);
    }

    cb_reserve_back(cb_w1, W1_TILES);
    const uint32_t w1_l1 = get_write_ptr(cb_w1);
    for (uint32_t i = 0; i < W1_TILES; ++i) {
        const uint32_t t = (i + ci) % W1_TILES;
        noc_async_read_one_packet(w1_acc.get_noc_addr(t), w1_l1 + t * TB, TB);
    }

    FetchStream stream;
    stream.init(y0, y1);
    FetchItem cur, nxt;
    const bool has_first = stream.next(cur);
    if (has_first) {
        issue_item(cur, 0u);
    }

    // Build constant CBs in L1 while w0, w1, and cur are flying from DRAM
    init_d_cb();
    init_ones_cb();
    init_eye_cb();

    // Single startup DRAM barrier for w0 + w1 + cur
    noc_async_read_barrier();
    cb_push_back(cb_w0, W0_TILES);
    cb_push_back(cb_w1, W1_TILES);

    if (!has_first) {
        return;
    }

    uint32_t half = 0u;
    while (true) {
        const bool more = stream.next(nxt);
        if (more) {
            issue_item(nxt, half ^ 1u);
        }

        const uint32_t sb     = st_base + half * HALF_ST_TILES * TB;
        const uint32_t lo_mod = (cur.y * WI) & 31u;
        const uint32_t n_ch   = cur.is_l0 ? 2u : 1u;
        const uint32_t dst_cb = cur.is_l0 ? cb_l0 : cb_p;
        const uint32_t n_t    = cur.is_l0 ? (CT_I * 2u) : CT_I;

        cb_reserve_back(dst_cb, n_t);
        const uint32_t base = get_write_ptr(dst_cb);
        uint32_t l_cnt      = 0u;

        for (uint32_t t = 0; t < CT_I; ++t) {
            const uint32_t nv = (t + 1u == CT_I) ? WL_I : 32u;
            const uint32_t o  = lo_mod + 32u * t;
            for (uint32_t k = 0; k < n_ch; ++k) {
                const uint32_t xs  = sb + k * MAX_NT * TB;
                const uint32_t dst = base + (t * n_ch + k) * TB;
                seq_cp_row0(xs, o, dst, nv, l_cnt);
                if (nv < 32u) {
                    for (uint32_t r = nv; r < 32u; ++r) {
                        zero_row(dst, r);
                    }
                }
            }
        }

        // Push cur to TRISC immediately after L1 loopback writes complete while nxt's DRAM read flies!
        flush_l1_writes(l_cnt);
        cb_push_back(dst_cb, n_t);

        if (!more) {
            break;
        }
        noc_async_read_barrier();
        cur = nxt;
        half ^= 1u;
    }
}
