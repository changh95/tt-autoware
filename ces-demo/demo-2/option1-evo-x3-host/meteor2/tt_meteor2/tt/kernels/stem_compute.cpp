// SPDX-License-Identifier: Apache-2.0
// stem v2 (tt/fused.py), compute: conv 4x4 (12 -> 64 channels) + bias + ReLU + max pool 3x3 / s2 / p1 on chunks of
// B = 8 pool rows (16 conv rows) to amortize tilize/matmul/copy init 16x and run both channel halves together:
//   Phase 1: Tilize all new input rows of the chunk into 4 round-robin bf16 CBs cb_t0..cb_t3 (y & 3):
//            - U8=1: tilize 2 uint16 tiles (U0 -> DEST 0, U1 -> DEST 2), in-place SFPU split U0 -> (T0, T1) in
//              DEST 0,1 and U1 -> T2 in DEST 2 (100% elementwise -> commutes with Blackhole packer tilize!),
//              pack 3 bf16 tiles to cb_t.
//            - U8=0: tilize 3 bf16 tiles in one DEST acquire/commit.
//   Phase 2: ONE mm_block_init_short(ct=6, rt=1, kt=3) for all conv rows of the chunk! Each conv row runs both
//            channel halves together (12 matmul_block calls instead of 24!), in-place SFPU max3 across both halves
//            (DEST 0=max(0,1,2), DEST 3=max(3,4,5)), packs 2 bf16 tiles to cb_h (bf16 rounding is monotone so
//            relu(max(bf16(a), bf16(b), bf16(c))) == bf16(relu(max(a, b, c))), bit-exact with zero fp32 thrash!).
//   Phase 3: ONE copy_tile_init(cb_h) for all B pool rows of the chunk! Copies H_{2i-1}, H_{2i}, H_{2i+1} (popping
//            as it goes -> tile_index always 0,1, zero CB wraparound!), in-place SFPU vertical max + ReLU, packs
//            2 bf16 tiles to cb_out.
#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tilize.h"
#include "api/compute/cb_api.h"

constexpr uint32_t U = get_compile_time_arg_val(0);
constexpr uint32_t NC = get_compile_time_arg_val(1);
constexpr uint32_t GX = get_compile_time_arg_val(2);
constexpr uint32_t OH = get_compile_time_arg_val(3);
constexpr uint32_t CT = get_compile_time_arg_val(4);
constexpr uint32_t cb_rm = get_compile_time_arg_val(5);
constexpr uint32_t cb_w = get_compile_time_arg_val(6);
constexpr uint32_t cb_t0 = get_compile_time_arg_val(7);    // 4 consecutive bf16 CBs for T_Y (Y & 3)
constexpr uint32_t cb_h = get_compile_time_arg_val(8);     // bf16 horizontal-pooled rows H_y (2 tiles/row)
constexpr uint32_t cb_out = get_compile_time_arg_val(9);
constexpr uint32_t WT = get_compile_time_arg_val(10);
constexpr uint32_t U8 = get_compile_time_arg_val(11);
constexpr uint32_t CHUNK_P = get_compile_time_arg_val(12); // pool rows per chunk (e.g. 8)

constexpr uint32_t RM_TILES = 3u;

ALWI uint32_t tcb(uint32_t y) { return cb_t0 + (y & 3u); }

#ifdef TRISC_MATH
using namespace sfpi;

// Convert 3 tilized uint8 tiles in DEST[0..2] (landed as INT32 0..255 via unsigned ELWADD) -> FP32 in-place.
// Loop bounds use volatile uint32_t so rvtt-gcc never emits replay >= 16.
__attribute__((noinline)) static void stem_u8_to_fp32() {
    ckernel::math::set_dst_write_addr<ckernel::DstTileShape::Tile32x32, ckernel::UnpackDestination::SrcRegs>(0);
    TTI_STALLWAIT(p_stall::STALL_SFPU, p_stall::MATH);
    ckernel::math::clear_dst_reg_addr();

    volatile uint32_t n = 32;
    for (uint32_t d = 0; d < n; ++d) {
        TTI_SFPLOAD(p_sfpu::LREG0, InstrModLoadStore::INT32, ADDR_MOD_7, 0);
        TTI_SFPLOAD(p_sfpu::LREG1, InstrModLoadStore::INT32, ADDR_MOD_7, 64);
        TTI_SFPLOAD(p_sfpu::LREG2, InstrModLoadStore::INT32, ADDR_MOD_7, 128);
        TTI_SFPCAST(p_sfpu::LREG0, p_sfpu::LREG0, 0);
        TTI_SFPCAST(p_sfpu::LREG1, p_sfpu::LREG1, 0);
        TTI_SFPCAST(p_sfpu::LREG2, p_sfpu::LREG2, 0);
        TTI_SFPSTORE(p_sfpu::LREG0, InstrModLoadStore::FP32, ADDR_MOD_7, 0);
        TTI_SFPSTORE(p_sfpu::LREG1, InstrModLoadStore::FP32, ADDR_MOD_7, 64);
        TTI_SFPSTORE(p_sfpu::LREG2, InstrModLoadStore::FP32, ADDR_MOD_7, 128);
        dst_reg++;
    }
    ckernel::math::clear_dst_reg_addr();
    TTI_STALLWAIT(p_stall::STALL_MATH | p_stall::STALL_CFG, p_stall::WAIT_SFPU);
}

// Horizontal max3 across both channel halves in DEST (position-major: [p0_h0, p0_h1, p1_h0, p1_h1, p2_h0, p2_h1]):
//   DEST[0] = max(DEST[0], DEST[2], DEST[4])
//   DEST[1] = max(DEST[1], DEST[3], DEST[5])
__attribute__((noinline)) static void stem_max3_pair() {
    ckernel::math::set_dst_write_addr<ckernel::DstTileShape::Tile32x32, ckernel::UnpackDestination::SrcRegs>(0);
    TTI_STALLWAIT(p_stall::STALL_SFPU, p_stall::MATH);
    ckernel::math::clear_dst_reg_addr();

    volatile uint32_t n = 32;
    for (uint32_t d = 0; d < n; ++d) {
        vFloat a0 = dst_reg[0];
        vFloat b0 = dst_reg[32];
        vFloat a1 = dst_reg[64];
        vFloat b1 = dst_reg[96];
        vec_min_max(a1, a0);
        vec_min_max(b1, b0);
        vFloat a2 = dst_reg[128];
        vFloat b2 = dst_reg[160];
        vec_min_max(a2, a0);
        vec_min_max(b2, b0);
        dst_reg[0] = a0;
        dst_reg[32] = b0;
        dst_reg++;
    }
    ckernel::math::clear_dst_reg_addr();
}

// Vertical max (+ ReLU) across both channel halves in DEST:
//   HAS_PREV=true:  DEST[0] = relu(max(DEST[0], DEST[1], DEST[2])), DEST[3] = relu(max(DEST[3], DEST[4], DEST[5]))
//   HAS_PREV=false: DEST[0] = relu(max(DEST[0], DEST[1])),          DEST[3] = relu(max(DEST[3], DEST[4]))
template <bool HAS_PREV>
__attribute__((noinline)) static void stem_vert_max_relu() {
    ckernel::math::set_dst_write_addr<ckernel::DstTileShape::Tile32x32, ckernel::UnpackDestination::SrcRegs>(0);
    TTI_STALLWAIT(p_stall::STALL_SFPU, p_stall::MATH);
    ckernel::math::clear_dst_reg_addr();

    volatile uint32_t n = 32;
    for (uint32_t d = 0; d < n; ++d) {
        vFloat a0 = dst_reg[0];
        vFloat b0 = dst_reg[96];
        vFloat a1 = dst_reg[32];
        vFloat b1 = dst_reg[128];
        vec_min_max(a1, a0);
        vec_min_max(b1, b0);
        if constexpr (HAS_PREV) {
            vFloat a2 = dst_reg[64];
            vFloat b2 = dst_reg[160];
            vec_min_max(a2, a0);
            vec_min_max(b2, b0);
        }
        vFloat za = vConst0;
        vFloat zb = vConst0;
        vec_min_max(za, a0);
        vec_min_max(zb, b0);
        dst_reg[0] = a0;
        dst_reg[96] = b0;
        dst_reg++;
    }
    ckernel::math::clear_dst_reg_addr();
}
#endif

ALWI void tilize_one_row(uint32_t y) {
    const uint32_t cb = tcb(y);
    cb_wait_front(cb_rm, RM_TILES);
    cb_reserve_back(cb, 3);
    UNPACK((llk_unpack_tilize_block(cb_rm, RM_TILES, 0)));
    tile_regs_acquire();
    MATH((llk_math_eltwise_unary_datacopy<A2D, DST_ACCUM_MODE, BroadcastType::NONE, UnpackToDestEn>(0, cb_rm)));
    MATH((llk_math_eltwise_unary_datacopy<A2D, DST_ACCUM_MODE, BroadcastType::NONE, UnpackToDestEn>(1, cb_rm)));
    MATH((llk_math_eltwise_unary_datacopy<A2D, DST_ACCUM_MODE, BroadcastType::NONE, UnpackToDestEn>(2, cb_rm)));
    if constexpr (U8) {
        MATH((stem_u8_to_fp32()));
    }
    tile_regs_commit();
    cb_pop_front<true>(cb_rm, RM_TILES);
    tile_regs_wait();
    pack_tile(0, cb);
    pack_tile(1, cb);
    pack_tile(2, cb);
    tile_regs_release();
    cb_push_back(cb, 3);
}

void kernel_main() {
    const uint32_t ci = get_absolute_logical_y() * GX + get_absolute_logical_x();
    if (ci >= NC) {
        return;
    }
    const uint32_t u0 = ci * U / NC;
    const uint32_t u1 = (ci + 1) * U / NC;
    if (u0 >= u1) {
        return;
    }

    compute_kernel_hw_startup(cb_t0, cb_w, cb_out);
    reconfig_data_format(cb_w, cb_t0);
    pack_reconfig_data_format(cb_out);
    MATH((_llk_math_eltwise_unary_sfpu_init_<SfpuType::unused>()));
    cb_wait_front(cb_w, WT);

    uint32_t u = u0;
    while (u < u1) {
        const uint32_t ia = u % OH;
        uint32_t ib = OH;
        if (ib - ia > u1 - u) {
            ib = ia + (u1 - u);
        }
        u += ib - ia;

        uint32_t ynext = ia ? 2u * ia - 1u : 0u;

        for (uint32_t i0 = ia; i0 < ib; i0 += CHUNK_P) {
            const uint32_t i1 = (i0 + CHUNK_P <= ib) ? (i0 + CHUNK_P) : ib;
            const uint32_t cy0 = (i0 == ia) ? (ia ? 2u * ia - 1u : 0u) : (2u * i0);
            const uint32_t cy1 = 2u * i1;
            const uint32_t y_need = cy1 + 3u;

            // ---- Phase 1: Tilize (+ uint8 -> fp32 cast) all new input rows for this chunk
            if constexpr (U8) {
#ifdef TRISC_UNPACK
                llk_unpack_reconfig_data_format<DST_ACCUM_MODE, true>(cb_rm, cb_rm);
                TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::CFGEXU | p_stall::TRISC_CFG);
#endif
            }
            fast_tilize_init_with_dt(cb_rm, RM_TILES, cb_t0);
            if constexpr (U8) {
#ifdef TRISC_MATH
                TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::CFGEXU | p_stall::TRISC_CFG);
#endif
            }
            while (ynext < y_need) {
                tilize_one_row(ynext++);
            }
            MATH((mop_sync()));
            UNPACK((mop_sync()));
            tilize_uninit_with_dt(cb_rm, cb_w, cb_t0);
            if constexpr (U8) {
#ifdef TRISC_UNPACK
                llk_unpack_reconfig_data_format<DST_ACCUM_MODE, true>(cb_w, cb_t0);
                TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::CFGEXU | p_stall::TRISC_CFG);
#endif
#ifdef TRISC_MATH
                llk_math_reconfig_data_format<DST_ACCUM_MODE, true>(cb_w, cb_t0);
                TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::CFGEXU | p_stall::TRISC_CFG);
#endif
            }
            reconfig_data_format(cb_w, cb_t0);

            // ---- Phase 2: Conv 4x4 (position-major: [p0_h0,p0_h1,p1_h0,p1_h1,p2_h0,p2_h1]) + horiz max3 -> cb_h
            // k=0: ct=6 -> DEST[0..5]; k=1: ct=6 -> DEST[0..5]; k=2: ct=2 (p=2 only!) -> DEST[4..5] (-22.2% MVMULs!)
            mm_block_init_short(cb_t0, cb_w, 0, 6, 1, 3);
            for (uint32_t y = cy0; y < cy1; ++y) {
                tile_regs_acquire();
                if constexpr (U8) {
                    if (y == cy0) {
                        // Workaround: first MVMUL #0 after 8-bit tilize returns 0 on Blackhole A0 silicon.
                        // One matched ct=1 dummy matmul_block + ZEROACC(CLR_ALL) once per chunk clears state (~0.04%).
                        cb_wait_front(tcb(y), 3);
                        matmul_block(tcb(y), cb_w, 0, 0, 0, 0, 1, 1, 3);
#ifdef TRISC_MATH
                        TTI_ZEROACC(p_zeroacc::CLR_ALL, 1, 0, ADDR_MOD_1, 0);
                        ckernel::math::reset_counters(p_setrwc::SET_ABD_F);
#endif
                    }
                }
                for (uint32_t dy = 0; dy < 4; ++dy) {
                    const uint32_t cb = tcb(y + dy);
                    cb_wait_front(cb, 3);
                    const uint32_t wb = dy * 14u;
                    matmul_block(cb, cb_w, 0, wb,       0, 0, 6, 1, 3);
                    matmul_block(cb, cb_w, 1, wb + 6u,  0, 0, 6, 1, 3);
                    matmul_block(cb, cb_w, 2, wb + 12u, 4, 0, 2, 1, 3);
                }
                MATH((stem_max3_pair()));
                tile_regs_commit();
                cb_pop_front<true>(tcb(y), 3);
                cb_reserve_back(cb_h, 2);
                tile_regs_wait();
                pack_tile(0, cb_h);
                pack_tile(1, cb_h);
                tile_regs_release();
                cb_push_back(cb_h, 2);
            }

            // ---- Phase 3: Vertical max + ReLU over the chunk's pool rows -> cb_out
            MATH((mop_sync()));
            UNPACK((mop_sync()));
            copy_tile_init(cb_h);
            for (uint32_t i = i0; i < i1; ++i) {
                tile_regs_acquire();
                if (i == 0u) {
                    cb_wait_front(cb_h, 2);
                    copy_tile(cb_h, 0, 0);
                    copy_tile(cb_h, 1, 3);
                    cb_pop_front<true>(cb_h, 2);
                    cb_wait_front(cb_h, 2);
                    copy_tile(cb_h, 0, 1);
                    copy_tile(cb_h, 1, 4);
                    MATH((stem_vert_max_relu<false>()));
                } else {
                    cb_wait_front(cb_h, 2);
                    copy_tile(cb_h, 0, 0);
                    copy_tile(cb_h, 1, 3);
                    cb_pop_front<true>(cb_h, 2);
                    cb_wait_front(cb_h, 2);
                    copy_tile(cb_h, 0, 1);
                    copy_tile(cb_h, 1, 4);
                    cb_pop_front<true>(cb_h, 2);
                    cb_wait_front(cb_h, 2);
                    copy_tile(cb_h, 0, 2);
                    copy_tile(cb_h, 1, 5);
                    MATH((stem_vert_max_relu<true>()));
                }
                tile_regs_commit();
                cb_reserve_back(cb_out, 2);
                tile_regs_wait();
                pack_tile(0, cb_out);
                pack_tile(3, cb_out);
                tile_regs_release();
                cb_push_back(cb_out, 2);
            }
            MATH((mop_sync()));
            UNPACK((mop_sync()));
        }

        // Segment leftovers: 3 input rows T_{2*ib .. 2*ib+2} and last horizontal row H_{2*ib-1}
        for (uint32_t y = 2u * ib; y < ynext; ++y) {
            cb_wait_front(tcb(y), 3);
            cb_pop_front<true>(tcb(y), 3);
        }
        cb_wait_front(cb_h, 2);
        cb_pop_front<true>(cb_h, 2);
    }
}
