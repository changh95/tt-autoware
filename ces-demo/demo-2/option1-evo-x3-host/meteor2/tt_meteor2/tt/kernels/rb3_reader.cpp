// SPDX-License-Identifier: Apache-2.0
// resblock3x3 v4 (Wave 4I, BOS Eagle-N A0), reader (NCRISC):
//   - Zero-DRAM Streaming Halo: eliminates ALL build_halo_chunk DRAM reads (241,920 tiny reads/call on f_x!)
//     and ALL stall_prefetch pipeline stalls!
//   - issue() reads 64B-aligned 64 B edge strips (lp off 1472, 1984; rp off 0, 512) — exact same 4 edge reads/ch
//     as v3 while fixing v3's 32B-aligned 1504/2016 reads ([BOS-ARCH-001]) and capturing every halo edge pixel
//     into an L1 circular (HB + 2)-row heb ring via decoupled L1 loopback writes.
//   - Copies output rows' centre tiles C into cb_x_res in the same L1 write flush so cb_x stays at X_SLOTS = 4
//     for BOTH RM=0 and RM=1 (total 18 CBs <= 32).
//   - Packs cb_hx purely from L1 heb ring when cur.y reaches each chunk's y_trig = min(ha1, H - 1).
#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "rb3_c3_common.h"

constexpr uint32_t N       = get_compile_time_arg_val(0);
constexpr uint32_t NC      = get_compile_time_arg_val(1);
constexpr uint32_t GX      = get_compile_time_arg_val(2);
constexpr uint32_t GY      = get_compile_time_arg_val(3);
constexpr uint32_t H       = get_compile_time_arg_val(4);
constexpr uint32_t CT      = get_compile_time_arg_val(5);
constexpr uint32_t CI      = get_compile_time_arg_val(6);
constexpr uint32_t RT      = get_compile_time_arg_val(7);
constexpr uint32_t HB      = get_compile_time_arg_val(8);   // halo chunk height (2..16)
constexpr uint32_t X_SLOTS = get_compile_time_arg_val(9);   // cb_x ring slots (4)
constexpr uint32_t WT1     = get_compile_time_arg_val(10);  // (9*CI+1)*CI tiles
constexpr uint32_t WT2     = get_compile_time_arg_val(11);  // (9*CI+1)*CI tiles
constexpr uint32_t cb_w1   = get_compile_time_arg_val(12);
constexpr uint32_t cb_w2   = get_compile_time_arg_val(13);
constexpr uint32_t cb_one  = get_compile_time_arg_val(14);
constexpr uint32_t cb_eye  = get_compile_time_arg_val(15);
constexpr uint32_t cb_e    = get_compile_time_arg_val(16);  // 2 main ping-pong tiles + (HB+2)*CI*384 B L1 heb ring
constexpr uint32_t cb_hx   = get_compile_time_arg_val(17);  // 9*CI packed halo input tiles (dy=0,1,2 x dx=0,1,2)
constexpr uint32_t cb_x_res = get_compile_time_arg_val(18); // unshifted centre tiles C for conv2 residual
constexpr uint32_t cb_x0   = get_compile_time_arg_val(19);  // X_SLOTS consecutive CBs
constexpr uint32_t E_T     = get_compile_time_arg_val(20);  // total tiles in cb_e
constexpr uint32_t COOP_W  = get_compile_time_arg_val(21);  // 1: 2D ring weight broadcast across NC cores
constexpr uint32_t NRECT   = get_compile_time_arg_val(22);  // physical multicast rects (1..4 when COOP_W=1)
constexpr uint32_t W_BFP8  = get_compile_time_arg_val(23);  // 1: bfloat8_b weights & cb_eye (1088 B/tile)
constexpr auto x_args      = TensorAccessorArgs<24>();
constexpr auto w1_args     = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
constexpr auto w2_args     = TensorAccessorArgs<w1_args.next_compile_time_args_offset()>();
constexpr auto eye_args    = TensorAccessorArgs<w2_args.next_compile_time_args_offset()>();

constexpr uint32_t TB         = RB3_TB;
constexpr uint32_t W_TB       = (W_BFP8 != 0u) ? RB3_TB_BFP8 : RB3_TB;
constexpr uint32_t ONE_VAL    = RB3_ONE_VAL;
constexpr uint32_t ROWT_X     = 3u * CI * RT;
constexpr bool     SINGLE_RES = (CI >= RT);
constexpr uint32_t ONE_BLK    = SINGLE_RES ? 1u : ((RT - 1u) * 3u * CI + 1u);
constexpr uint32_t EYE_T      = SINGLE_RES ? 1u : (2u * CI - 1u);
constexpr uint32_t RES_STRIDE = SINGLE_RES ? CI : (3u * CI);
constexpr uint32_t RES_SLOT   = SINGLE_RES ? (RT * CI) : ((RT - 1u) * 3u * CI + CI);
constexpr uint32_t HX_TILES   = 9u * CI;
constexpr uint32_t HE_STRIDE  = 384u;  // 64B-aligned per (row, channel) halo edge tuple
constexpr uint32_t HEB_SLOTS  = HB + 2u;

static_assert(HB >= 2u && HB <= 16u, "HB in [2, 16] fits in 16 row pairs = 32 tile rows");
static_assert(X_SLOTS >= 4u, "X_SLOTS >= 4 guarantees deadlock-free continuous DRAM prefetch");

FORCE_INLINE uint64_t safe_mcast_addr(uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1, uint32_t addr) {
    if (noc_index == 0) {
        return get_noc_multicast_addr(x0, y0, x1, y1, addr);
    }
    return get_noc_multicast_addr(x1, y1, x0, y0, addr);
}

FORCE_INLINE void lcopy(uint32_t src, uint32_t dst, uint32_t n) {
    noc_async_read(get_noc_addr(src), dst, n);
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

FORCE_INLINE void zero64(uint32_t dst) {
    volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst);
    for (uint32_t q = 0; q < 16u; ++q) p[q] = 0u;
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

struct Row {
    uint32_t slot;
    uint32_t n;
    uint32_t c0;
    uint32_t rt_cur;
    uint32_t y;
    uint32_t page0;
    uint32_t seg_ya;
    uint32_t seg_yb;
    uint32_t seg_ya_lo;
    uint32_t seg_ya_hi;
    bool     is_seg_start;
};

// Write one pair of halo rows (2*pair_i = x_L, 2*pair_i+1 = x_R) into hl/hc/hr using dual write cmd_bufs (32 B).
static __attribute__((noinline)) void write_halo_pair_32(
    uint32_t hl, uint32_t hc, uint32_t hr, uint32_t pair_i,
    uint32_t he, bool has_left, bool has_right, bool& p32, uint32_t& cnt) {
    const uint32_t off = row_off_pair(pair_i);
    if (has_left) {
        if (!p32) {
            wcopy_len(write_cmd_buf,     he + 0u,   hl + off,        32u, cnt);
            wcopy_len(write_reg_cmd_buf, he + 64u,  hl + off + 512u, 32u, cnt);
            p32 = true;
        } else {
            wcopy_same(write_cmd_buf,     he + 0u,   hl + off,        cnt);
            wcopy_same(write_reg_cmd_buf, he + 64u,  hl + off + 512u, cnt);
        }
        wcopy_same(write_cmd_buf,     he + 32u,  hc + off,        cnt);
        wcopy_same(write_reg_cmd_buf, he + 96u,  hc + off + 512u, cnt);
        wcopy_same(write_cmd_buf,     he + 128u, hr + off,        cnt);
        wcopy_same(write_reg_cmd_buf, he + 192u, hr + off + 512u, cnt);
    } else {
        zero32(hl + off); zero32(hl + off + 512u);
        zero32(hc + off); zero32(hc + off + 512u);
        zero32(hr + off); zero32(hr + off + 512u);
    }
    if (has_right) {
        if (!p32) {
            wcopy_len(write_cmd_buf,     he + 160u, hl + off + 32u,  32u, cnt);
            wcopy_len(write_reg_cmd_buf, he + 224u, hl + off + 544u, 32u, cnt);
            p32 = true;
        } else {
            wcopy_same(write_cmd_buf,     he + 160u, hl + off + 32u,  cnt);
            wcopy_same(write_reg_cmd_buf, he + 224u, hl + off + 544u, cnt);
        }
        wcopy_same(write_cmd_buf,     he + 256u, hc + off + 32u,  cnt);
        wcopy_same(write_reg_cmd_buf, he + 320u, hc + off + 544u, cnt);
        wcopy_same(write_cmd_buf,     he + 288u, hr + off + 32u,  cnt);
        wcopy_same(write_reg_cmd_buf, he + 352u, hr + off + 544u, cnt);
    } else {
        zero32(hl + off + 32u); zero32(hl + off + 544u);
        zero32(hc + off + 32u); zero32(hc + off + 544u);
        zero32(hr + off + 32u); zero32(hr + off + 544u);
    }
}

// Build L and R tiles for rt_cur centre column tiles via decoupled dual-cmd_buf L1 loopback writes.
// Edge buffer layout per channel k (e = es + k*256):
//   +  0 (64B): lp f2 r30, r31   (+32 = r31)     + 64 (64B): lp f3 r30, r31  (+96 = r31)
//   +128 (64B): rp f0 r0,  r1    (+128 = r0)     +192 (64B): rp f1 r0,  r1   (+192 = r0)
static __attribute__((noinline)) void build_row_shifts(
    uint32_t c0, uint32_t rt_cur, uint32_t base, uint32_t es, uint32_t& cnt) {
    const bool has_left  = (c0 > 0u);
    const bool has_right = (c0 + rt_cur < CT);

    // Pass 1: 480 B interior face shifts (8 stateful loopback writes per (r, k))
    bool p480 = false;
    for (uint32_t r = 0; r < rt_cur; ++r) {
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
    for (uint32_t r = 0; r < rt_cur; ++r) {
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
                wcopy_same(write_cmd_buf,     e + 32u, L + 0u,   cnt);
                wcopy_same(write_reg_cmd_buf, e + 96u, L + 512u, cnt);
            } else {
                zero32(L + 0u);
                zero32(L + 512u);
            }

            if (r + 1u < rt_cur) {
                const uint32_t Q = base + (((r + 1u) * 3u + 1u) * CI + k) * TB;
                wcopy_same(write_cmd_buf,     Q + 0u,   R + 1504u, cnt);
                wcopy_same(write_reg_cmd_buf, Q + 512u, R + 2016u, cnt);
            } else if (has_right) {
                wcopy_same(write_cmd_buf,     e + 128u, R + 1504u, cnt);
                wcopy_same(write_reg_cmd_buf, e + 192u, R + 2016u, cnt);
            } else {
                zero32(R + 1504u);
                zero32(R + 2016u);
            }
        }
    }
}

// Capture one row's 384 B/ch halo edge tuple purely from L1 (es + cb_x[slot] centre tiles) into heb_row.
// Target he layout per channel k (identical to write_halo_pair_32):
//   +  0 (128B): e+0..127   (lp f2 r30,r31; lp f3 r30,r31)
//   +128 ( 32B): C0 f0 r0   +160 ( 32B): CLast f2 r31
//   +192 ( 32B): C0 f1 r0   +224 ( 32B): CLast f3 r31
//   +256 (128B): e+128..255 (rp f0 r0,r1; rp f1 r0,r1)
static __attribute__((noinline)) void capture_halo_edge(
    uint32_t c0, uint32_t rt_cur, uint32_t base, uint32_t es, uint32_t heb_row, uint32_t& cnt) {
    const bool has_left  = (c0 > 0u);
    const bool has_right = (c0 + rt_cur < CT);
    if (!has_left && !has_right) return;

    // Note: caller ran build_row_shifts right before us, so both write cmd_bufs are already at 32 B!
    // Still program length explicitly to keep helper self-contained and safe under any call order.
    bool p32 = false;
    for (uint32_t k = 0; k < CI; ++k) {
        const uint32_t he = heb_row + k * HE_STRIDE;
        if (has_left) {
            const uint32_t C0 = base + (1u * CI + k) * TB;
            if (!p32) {
                wcopy_len(write_cmd_buf,     C0 + 0u,   he + 128u, 32u, cnt);
                wcopy_len(write_reg_cmd_buf, C0 + 512u, he + 192u, 32u, cnt);
                p32 = true;
            } else {
                wcopy_same(write_cmd_buf,     C0 + 0u,   he + 128u, cnt);
                wcopy_same(write_reg_cmd_buf, C0 + 512u, he + 192u, cnt);
            }
        }
        if (has_right) {
            const uint32_t CL = base + (((rt_cur - 1u) * 3u + 1u) * CI + k) * TB;
            if (!p32) {
                wcopy_len(write_cmd_buf,     CL + 1504u, he + 160u, 32u, cnt);
                wcopy_len(write_reg_cmd_buf, CL + 2016u, he + 224u, 32u, cnt);
                p32 = true;
            } else {
                wcopy_same(write_cmd_buf,     CL + 1504u, he + 160u, cnt);
                wcopy_same(write_reg_cmd_buf, CL + 2016u, he + 224u, cnt);
            }
        }
    }

    // 128 B contiguous copies from es (lp and/or rp)
    bool p128_0 = false;
    bool p128_1 = false;
    for (uint32_t k = 0; k < CI; ++k) {
        const uint32_t e  = es + k * 256u;
        const uint32_t he = heb_row + k * HE_STRIDE;
        if (has_left) {
            if (!p128_0) {
                wcopy_len(write_cmd_buf, e + 0u, he + 0u, 128u, cnt);
                p128_0 = true;
            } else {
                wcopy_same(write_cmd_buf, e + 0u, he + 0u, cnt);
            }
        }
        if (has_right) {
            if (!p128_1) {
                wcopy_len(write_reg_cmd_buf, e + 128u, he + 256u, 128u, cnt);
                p128_1 = true;
            } else {
                wcopy_same(write_reg_cmd_buf, e + 128u, he + 256u, cnt);
            }
        }
    }
}

// Copy rt_cur * CI unshifted centre tiles C from cb_x[slot] into cb_x_res via dual-cmd_buf 2048 B loopback writes.
static __attribute__((noinline)) void copy_center_to_res(
    uint32_t rt_cur, uint32_t base, uint32_t res_base, uint32_t& cnt) {
    uint32_t idx = 0u;
    for (uint32_t r = 0; r < rt_cur; ++r) {
        for (uint32_t k = 0; k < CI; ++k) {
            const uint32_t src = base + ((r * 3u + 1u) * CI + k) * TB;
            const uint32_t dst = res_base + (r * RES_STRIDE + k) * TB;
            if (idx == 0u) {
                wcopy_len(write_cmd_buf, src, dst, TB, cnt);
            } else if (idx == 1u) {
                wcopy_len(write_reg_cmd_buf, src, dst, TB, cnt);
            } else if ((idx & 1u) == 0u) {
                wcopy_same(write_cmd_buf, src, dst, cnt);
            } else {
                wcopy_same(write_reg_cmd_buf, src, dst, cnt);
            }
            ++idx;
        }
    }
}

// Pack halo chunk [ha0, ha1) into cb_hx PURELY from L1 circular heb ring (ZERO DRAM reads!).
static __attribute__((noinline)) void pack_halo_chunk_from_heb(
    uint32_t c0, uint32_t rt_cur, uint32_t ha0, uint32_t ha1, uint32_t heb) {
    const uint32_t hlen  = ha1 - ha0;
    const bool has_left  = (c0 > 0u);
    const bool has_right = (c0 + rt_cur < CT);

    cb_reserve_back(cb_hx, HX_TILES);
    const uint32_t hxb = get_write_ptr(cb_hx);

    if (!has_left && !has_right) {
        for (uint32_t t = 0; t < HX_TILES; ++t) {
            zero_tile(hxb + t * TB);
        }
        cb_push_back(cb_hx, HX_TILES);
        return;
    }

    // Pass 1: Build dy = 1 (3*CI tiles) directly from L1 heb ring via stateful 32 B loopback writes
    uint32_t h_cnt = 0u;
    bool p32       = false;
    for (uint32_t i = 0; i < hlen; ++i) {
        const uint32_t slot_r = (ha0 + i) % HEB_SLOTS;
        for (uint32_t k = 0; k < CI; ++k) {
            const uint32_t hl = hxb + (3u * CI + 0u * CI + k) * TB;
            const uint32_t hc = hxb + (3u * CI + 1u * CI + k) * TB;
            const uint32_t hr = hxb + (3u * CI + 2u * CI + k) * TB;
            const uint32_t he = heb + (slot_r * CI + k) * HE_STRIDE;
            write_halo_pair_32(hl, hc, hr, i, he, has_left, has_right, p32, h_cnt);
        }
    }
    // Flush Pass 1 before Pass 2 reads from dy = 1 tiles
    flush_l1_writes(h_cnt);

    // Pass 2: Derive dy = 0 (shifted down 2 rows) and dy = 2 (shifted up 2 rows) from dy = 1
    const uint32_t n0 = (hlen > 1u) ? (((hlen < 8u) ? hlen : 8u) - 1u) : 0u;
    const uint32_t n2 = (hlen > 9u) ? (hlen - 9u) : 0u;
    for (uint32_t t = 0; t < 3u * CI; ++t) {
        const uint32_t src1 = hxb + (3u * CI + t) * TB;
        const uint32_t dst0 = hxb + (0u * CI + t) * TB;
        const uint32_t dst2 = hxb + (6u * CI + t) * TB;
        if (n0 > 0u) {
            const uint32_t nb0 = n0 * 64u;
            wcopy_len(write_cmd_buf,     src1 + 0u,   dst0 + 64u,  nb0, h_cnt);
            wcopy_len(write_reg_cmd_buf, src1 + 512u, dst0 + 576u, nb0, h_cnt);
            wcopy_same(write_cmd_buf,     src1 + 64u,  dst2 + 0u,   h_cnt);
            wcopy_same(write_reg_cmd_buf, src1 + 576u, dst2 + 512u, h_cnt);
        }
        if (hlen > 8u) {
            wcopy_len(write_cmd_buf,     src1 + 448u,  dst0 + 1024u, 64u, h_cnt);
            wcopy_len(write_reg_cmd_buf, src1 + 960u,  dst0 + 1536u, 64u, h_cnt);
            wcopy_same(write_cmd_buf,     src1 + 1024u, dst2 + 448u,  h_cnt);
            wcopy_same(write_reg_cmd_buf, src1 + 1536u, dst2 + 960u,  h_cnt);
        }
        if (n2 > 0u) {
            const uint32_t nb2 = n2 * 64u;
            wcopy_len(write_cmd_buf,     src1 + 1024u, dst0 + 1088u, nb2, h_cnt);
            wcopy_len(write_reg_cmd_buf, src1 + 1536u, dst0 + 1600u, nb2, h_cnt);
            wcopy_same(write_cmd_buf,     src1 + 1088u, dst2 + 1024u, h_cnt);
            wcopy_same(write_reg_cmd_buf, src1 + 1600u, dst2 + 1536u, h_cnt);
        }
    }

    // Fill boundary row pair 0 of dy = 0 (y = ha0 - 1) and pair hlen - 1 of dy = 2 (y = ha1)
    p32 = false;
    const uint32_t slot_top = (ha0 > 0u) ? ((ha0 - 1u) % HEB_SLOTS) : 0u;
    const uint32_t slot_bot = (ha1 < H)  ? (ha1 % HEB_SLOTS)        : 0u;
    for (uint32_t k = 0; k < CI; ++k) {
        const uint32_t hl0 = hxb + (0u * CI + k) * TB;
        const uint32_t hc0 = hxb + (1u * CI + k) * TB;
        const uint32_t hr0 = hxb + (2u * CI + k) * TB;
        if (ha0 > 0u) {
            write_halo_pair_32(hl0, hc0, hr0, 0u, heb + (slot_top * CI + k) * HE_STRIDE,
                               has_left, has_right, p32, h_cnt);
        } else {
            zero64(hl0); zero64(hl0 + 512u);
            zero64(hc0); zero64(hc0 + 512u);
            zero64(hr0); zero64(hr0 + 512u);
        }

        const uint32_t hl2 = hxb + (6u * CI + k) * TB;
        const uint32_t hc2 = hxb + (7u * CI + k) * TB;
        const uint32_t hr2 = hxb + (8u * CI + k) * TB;
        if (ha1 < H) {
            write_halo_pair_32(hl2, hc2, hr2, hlen - 1u, heb + (slot_bot * CI + k) * HE_STRIDE,
                               has_left, has_right, p32, h_cnt);
        } else {
            const uint32_t off = row_off_pair(hlen - 1u);
            zero64(hl2 + off); zero64(hl2 + off + 512u);
            zero64(hc2 + off); zero64(hc2 + off + 512u);
            zero64(hr2 + off); zero64(hr2 + off + 512u);
        }
    }
    flush_l1_writes(h_cnt);
    cb_push_back(cb_hx, HX_TILES);
}

void kernel_main() {
    const uint32_t lx = get_absolute_logical_x();
    const uint32_t ly = get_absolute_logical_y();
    const uint32_t ci = ly * GX + lx;
    if (ci >= NC) return;

    const auto x_acc   = TensorAccessor(x_args,   get_common_arg_val<uint32_t>(0), TB);
    const auto w1_acc  = TensorAccessor(w1_args,  get_common_arg_val<uint32_t>(1), W_TB);
    const auto w2_acc  = TensorAccessor(w2_args,  get_common_arg_val<uint32_t>(2), W_TB);
    const auto eye_acc = TensorAccessor(eye_args, get_common_arg_val<uint32_t>(3), W_TB);

    // ---- Build constant CBs (cb_one, cb_eye) and reserve cb_w1, cb_w2 ----
    cb_reserve_back(cb_w1, WT1);
    const uint32_t w1b = get_write_ptr(cb_w1);
    cb_reserve_back(cb_w2, WT2);
    const uint32_t w2b = get_write_ptr(cb_w2);

    auto init_constants = [&]() {
        cb_reserve_back(cb_one, ONE_BLK);
        const uint32_t ob = get_write_ptr(cb_one);
        zero_tile(ob);
        volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ob);
        for (uint32_t r = 0; r < 16u; ++r) {
            p[r * 8u]                 = ONE_VAL;  // face 0 row r col 0
            p[(1024u + r * 32u) / 4u] = ONE_VAL;  // face 2 row r col 0
        }
        if constexpr (!SINGLE_RES) {
            for (uint32_t t = 1u; t < RT; ++t) {
                lcopy(ob, ob + t * 3u * CI * TB, TB);
            }
        }

        cb_reserve_back(cb_eye, EYE_T);
        const uint32_t eyeb = get_write_ptr(cb_eye);
        if constexpr (W_BFP8 != 0u) {
            for (uint32_t t = 0; t < EYE_T; ++t) {
                noc_async_read(eye_acc.get_noc_addr(t), eyeb + t * W_TB, W_TB);
            }
        } else if constexpr (SINGLE_RES) {
            zero_tile(eyeb);
            for (uint32_t r = 0; r < 32u; ++r) {
                set_tile_bf16(eyeb, r, r, (uint16_t)ONE_VAL);
            }
        } else {
            const uint32_t mid = CI - 1u;
            zero_tile(eyeb);
            if (mid != 0u) zero_tile(eyeb + mid * TB);
            for (uint32_t r = 0; r < 32u; ++r) {
                set_tile_bf16(eyeb + mid * TB, r, r, (uint16_t)ONE_VAL);
            }
            for (uint32_t t = 1u; t < EYE_T; ++t) {
                if (t == mid) continue;
                lcopy(eyeb, eyeb + t * TB, TB);
            }
        }

        // Zero cb_hx once at startup so rows >= 2*hlen never contain uninitialized NaN bit patterns
        cb_reserve_back(cb_hx, HX_TILES);
        const uint32_t hxb0 = get_write_ptr(cb_hx);
        for (uint32_t t = 0; t < HX_TILES; ++t) {
            zero_tile(hxb0 + t * TB);
        }
    };

    // ---- Load W1 & W2 (all NC cores participate in COOP_W before any early return!) ----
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

        auto col_t0 = [](uint32_t w_cnt, uint32_t x) -> uint32_t { return x * w_cnt / GX; };
        auto cell_t0 = [](uint32_t w_cnt, uint32_t x, uint32_t y) -> uint32_t {
            const uint32_t c0 = x * w_cnt / GX;
            const uint32_t c1 = (x + 1u) * w_cnt / GX;
            return c0 + y * (c1 - c0) / GY;
        };
        auto cell_t1 = [](uint32_t w_cnt, uint32_t x, uint32_t y) -> uint32_t {
            const uint32_t c0 = x * w_cnt / GX;
            const uint32_t c1 = (x + 1u) * w_cnt / GX;
            return c0 + (y + 1u) * (c1 - c0) / GY;
        };

        for (uint32_t t = cell_t0(WT1, lx, ly); t < cell_t1(WT1, lx, ly); ++t) {
            noc_async_read(w1_acc.get_noc_addr(t), w1b + t * W_TB, W_TB);
        }
        for (uint32_t t = cell_t0(WT2, lx, ly); t < cell_t1(WT2, lx, ly); ++t) {
            noc_async_read(w2_acc.get_noc_addr(t), w2b + t * W_TB, W_TB);
        }

        init_constants();
        noc_async_read_barrier();
        w_barrier(1u, false);

        uint32_t cur_y = ly;
        for (uint32_t s = 0; s < GY - 1u; ++s) {
            const uint32_t t1a = cell_t0(WT1, lx, cur_y);
            const uint32_t t1b = cell_t1(WT1, lx, cur_y);
            if (t1b > t1a) {
                const uint32_t a = w1b + t1a * W_TB;
                noc_async_write(a, get_noc_addr(cn_x, cn_y, a), (t1b - t1a) * W_TB);
            }
            const uint32_t t2a = cell_t0(WT2, lx, cur_y);
            const uint32_t t2b = cell_t1(WT2, lx, cur_y);
            if (t2b > t2a) {
                const uint32_t a = w2b + t2a * W_TB;
                noc_async_write(a, get_noc_addr(cn_x, cn_y, a), (t2b - t2a) * W_TB);
            }
            noc_semaphore_inc(get_noc_addr(cn_x, cn_y, sem_w_col_addr), 1u);
            noc_semaphore_wait_min(sem_w_col, s + 1u);
            cur_y = (noc_index == 0) ? ((cur_y + GY - 1u) % GY) : ((cur_y + 1u) % GY);
        }

        uint32_t cur_x = lx;
        for (uint32_t s = 0; s < GX - 1u; ++s) {
            const uint32_t t1a = col_t0(WT1, cur_x);
            const uint32_t t1b = col_t0(WT1, cur_x + 1u);
            if (t1b > t1a) {
                const uint32_t a = w1b + t1a * W_TB;
                noc_async_write(a, get_noc_addr(rn_x, rn_y, a), (t1b - t1a) * W_TB);
            }
            const uint32_t t2a = col_t0(WT2, cur_x);
            const uint32_t t2b = col_t0(WT2, cur_x + 1u);
            if (t2b > t2a) {
                const uint32_t a = w2b + t2a * W_TB;
                noc_async_write(a, get_noc_addr(rn_x, rn_y, a), (t2b - t2a) * W_TB);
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
        for (uint32_t i = 0; i < WT1; ++i) {
            const uint32_t t = (i + ci) % WT1;
            noc_async_read(w1_acc.get_noc_addr(t), w1b + t * W_TB, W_TB);
        }
        for (uint32_t i = 0; i < WT2; ++i) {
            const uint32_t t = (i + ci) % WT2;
            noc_async_read(w2_acc.get_noc_addr(t), w2b + t * W_TB, W_TB);
        }
        init_constants();
        noc_async_read_barrier();
    }

    init_self_write_state();

    cb_push_back(cb_w1, WT1);
    cb_push_back(cb_w2, WT2);
    cb_push_back(cb_one, ONE_BLK);
    cb_push_back(cb_eye, EYE_T);

    // ---- Edge scratch: 2 * 2 KB main ping-pong + (HB + 2) * CI * 384 B L1 heb ring, 64B-aligned ----
    cb_reserve_back(cb_e, E_T);
    const uint32_t eb  = (get_write_ptr(cb_e) + 63u) & ~63u;
    const uint32_t heb = eb + 2u * TB;

    // ---- Split-Full + Split-Tail Work Iterator ----
    Rb3WorkIter<N, NC, H, CT, RT> iter;
    iter.init(ci);

    Rb3Seg seg;
    uint32_t ya_lo = 0u, ya_hi = 0u, yx_lo = 0u, yx_hi = 0u, ynext = 0u;
    uint32_t slot_x = 0u;
    bool have = false;

    auto next_row = [&](Row& row) -> bool {
        if (!have || ynext > yx_hi) {
            if (!iter.next(seg)) return false;
            ya_lo = seg.ya ? (seg.ya - 1u) : 0u;
            ya_hi = (seg.yb < H) ? seg.yb : (H - 1u);
            yx_lo = ya_lo ? (ya_lo - 1u) : 0u;
            yx_hi = (ya_hi + 1u < H) ? (ya_hi + 1u) : (H - 1u);
            ynext = yx_lo;
            have  = true;
        }
        row.slot         = slot_x;
        if (++slot_x == X_SLOTS) slot_x = 0u;
        row.n            = seg.n;
        row.c0           = seg.c0;
        row.rt_cur       = seg.rt_cur;
        row.y            = ynext;
        row.page0        = ((seg.n * H + ynext) * CT + seg.c0) * CI;
        row.seg_ya       = seg.ya;
        row.seg_yb       = seg.yb;
        row.seg_ya_lo    = ya_lo;
        row.seg_ya_hi    = ya_hi;
        row.is_seg_start = (ynext == yx_lo);
        ++ynext;
        return true;
    };

    // ---- Issue 100% 64B-aligned DRAM reads for one input row (centre tiles + 64 B left/right edges) ----
    auto issue = [&](const Row& row, uint32_t es) -> uint32_t {
        const uint32_t cb = cb_x0 + row.slot;
        cb_reserve_back(cb, ROWT_X);
        const uint32_t base = get_write_ptr(cb);
        for (uint32_t r = 0; r < row.rt_cur; ++r) {
            for (uint32_t k = 0; k < CI; ++k) {
                noc_async_read(x_acc.get_noc_addr(row.page0 + r * CI + k),
                               base + ((r * 3u + 1u) * CI + k) * TB, TB);
            }
        }
        for (uint32_t k = 0; k < CI; ++k) {
            const uint32_t e = es + k * 256u;
            if (row.c0 > 0u) {
                const uint32_t lp = row.page0 - CI + k;
                noc_async_read(x_acc.get_noc_addr(lp, 1472u), e + 0u,  64u);
                noc_async_read(x_acc.get_noc_addr(lp, 1984u), e + 64u, 64u);
            }
            if (row.c0 + row.rt_cur < CT) {
                const uint32_t rp = row.page0 + row.rt_cur * CI + k;
                noc_async_read(x_acc.get_noc_addr(rp, 0u),   e + 128u, 64u);
                noc_async_read(x_acc.get_noc_addr(rp, 512u), e + 192u, 64u);
            }
        }
        return base;
    };

    // ---- Main continuous double-buffered pipeline (ZERO stall_prefetch, ZERO halo DRAM reads!) ----
    Row cur, nxt;
    if (!next_row(cur)) return;

    uint32_t half = 0u;
    uint32_t base = issue(cur, eb);
    noc_async_read_barrier();

    uint32_t cur_ha0 = cur.seg_ya_lo;

    while (true) {
        const bool more = next_row(nxt);
        uint32_t nbase  = 0u;
        if (more) {
            nbase = issue(nxt, eb + (half ^ 1u) * TB);
        }

        // Perform all L1 loopback writes for cur on WRITE channel while nxt's DRAM prefetch stays in flight!
        uint32_t l_cnt        = 0u;
        const uint32_t es_cur = eb + half * TB;
        build_row_shifts(cur.c0, cur.rt_cur, base, es_cur, l_cnt);

        const uint32_t heb_row = heb + (cur.y % HEB_SLOTS) * CI * HE_STRIDE;
        capture_halo_edge(cur.c0, cur.rt_cur, base, es_cur, heb_row, l_cnt);

        const bool is_out_row = (cur.y >= cur.seg_ya && cur.y < cur.seg_yb);
        if (is_out_row) {
            cb_reserve_back(cb_x_res, RES_SLOT);
            const uint32_t res_base = get_write_ptr(cb_x_res);
            copy_center_to_res(cur.rt_cur, base, res_base, l_cnt);
        }

        flush_l1_writes(l_cnt);
        if (is_out_row) {
            cb_push_back(cb_x_res, RES_SLOT);
        }
        cb_push_back(cb_x0 + cur.slot, ROWT_X);

        // Pack any halo chunk(s) completed by cur.y purely from L1 heb ring (while nxt DRAM read runs!)
        while (cur_ha0 <= cur.seg_ya_hi) {
            const uint32_t ha1    = (cur_ha0 + HB <= cur.seg_ya_hi + 1u) ? (cur_ha0 + HB) : (cur.seg_ya_hi + 1u);
            const uint32_t y_trig = (ha1 < H) ? ha1 : (H - 1u);
            if (cur.y != y_trig) break;
            pack_halo_chunk_from_heb(cur.c0, cur.rt_cur, cur_ha0, ha1, heb);
            cur_ha0 = ha1;
        }

        if (!more) break;

        noc_async_read_barrier();
        cur  = nxt;
        base = nbase;
        half ^= 1u;
        if (cur.is_seg_start) {
            cur_ha0 = cur.seg_ya_lo;
        }
    }
}
