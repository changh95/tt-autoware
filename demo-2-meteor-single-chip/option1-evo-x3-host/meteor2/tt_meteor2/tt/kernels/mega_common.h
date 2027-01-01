// SPDX-License-Identifier: Apache-2.0
// Shared definitions for the BOS Eagle-N A0 persistent multi-layer megakernel (mega_conv v4).
#pragma once

#include <stdint.h>

constexpr uint32_t MEGA_TB         = 2048;  // bytes per bf16 32x32 tile
constexpr uint32_t MEGA_TB_BFP8    = 1088;  // bytes per bfp8_b 32x32 tile (64B exps + 1024B mant)
constexpr uint32_t MEGA_TB_FP32    = 4096;  // bytes per fp32 32x32 tile
constexpr uint32_t MEGA_DESC_WORDS = 32;    // 128 bytes per layer descriptor
constexpr uint32_t MEGA_DESC_BYTES = MEGA_DESC_WORDS * 4;
constexpr uint32_t MEGA_MAX_LAYERS = 32;    // fits in <= 2 tiles (4096 B)
constexpr uint32_t MEGA_MAX_BUFS   = 16;    // runtime DRAM buffer table slots (Metal Trace safe)

// Descriptor flags (low 8 bits shared with TRISC compact common args; bits 8..15 reader/writer only)
constexpr uint32_t MEGA_FLAG_HAS_RES    = 1u << 0;
constexpr uint32_t MEGA_FLAG_RELU       = 1u << 1;
constexpr uint32_t MEGA_FLAG_BARRIER    = 1u << 2;
constexpr uint32_t MEGA_FLAG_SHIFT_RING = 1u << 3;  // K=3, S=1, D in {1,2}: pre-shifted row-slot ring + 2x prefetch
constexpr uint32_t MEGA_FLAG_FPU_S2     = 1u << 4;  // S=2, D=1: FPU 0/1 selection matmul decimation + 2x prefetch
constexpr uint32_t MEGA_FLAG_W_ALL      = 1u << 5;  // Load all NB weight blocks once, loop nb inside y
constexpr uint32_t MEGA_FLAG_L1_ACC     = 1u << 6;  // K-chunked FP32 L1 packer accumulation via MEGA_CB_ACC
constexpr uint32_t MEGA_FLAG_COOP_W     = 1u << 7;  // 20-core cooperative DRAM read + 2D 7-step ring weight allgather
constexpr uint32_t MEGA_FLAG_X_ALIGNED  = 1u << 8;  // Input buffer uses row-aligned tile layout (stride = CT_in * 32)
constexpr uint32_t MEGA_FLAG_R_ALIGNED  = 1u << 9;  // Residual buffer uses row-aligned tile layout (stride = CT_out * 32)
constexpr uint32_t MEGA_FLAG_Y_ALIGNED  = 1u << 10; // Output buffer uses row-aligned tile layout (stride = CT_out * 32)

// Compile-time stage mode mask (dead-code eliminates unused paths to keep Tensix binary well under 70 KiB)
constexpr uint32_t MEGA_MODE_SR     = 1u << 0;  // SHIFT_RING path used
constexpr uint32_t MEGA_MODE_S2_K3  = 1u << 1;  // FPU_S2 K=3 path used
constexpr uint32_t MEGA_MODE_S2_K1  = 1u << 2;  // FPU_S2 K=1 path used
constexpr uint32_t MEGA_MODE_GEN_K3 = 1u << 3;  // General K=3 path used
constexpr uint32_t MEGA_MODE_GEN_K1 = 1u << 4;  // General K=1 path used
constexpr uint32_t MEGA_MODE_COOP_W = 1u << 5;  // Cooperative 2D ring weight allgather used

// Fixed persistent CB indices (strict single producer & single consumer per CB across entire stage!)
constexpr uint32_t MEGA_CB_DESC    = 0;   // DESC_TILES (1 or 2): NCRISC descriptor table
constexpr uint32_t MEGA_CB_DESC_WR = 1;   // DESC_TILES (1 or 2): BRISC descriptor table
constexpr uint32_t MEGA_CB_ONE     = 2;   // ONE_TILES: persistent col-0 ones tiles (1 tile when all layers CT_B >= RT)
constexpr uint32_t MEGA_CB_EYE     = 3;   // EYE_TILES (0, 1=[I], or 3=[0,I,0]): identity tiles in W_DTYPE for residual
constexpr uint32_t MEGA_CB_W       = 4;   // N_W_SLOTS * W_SLOT tiles (1x or 2x double-buffered): weights + bias
constexpr uint32_t MEGA_CB_X       = 5;   // 2 * X_SLOT tiles (if X_SLOT > 0): NCRISC -> TRISC0
constexpr uint32_t MEGA_CB_RES     = 6;   // N_RES_SLOTS * RES_SLOT tiles (if RES_SLOT > 0): NCRISC -> TRISC0
constexpr uint32_t MEGA_CB_ST      = 7;   // ST_TILES: NCRISC staging / raw-row cache (+ optional zero tile)
constexpr uint32_t MEGA_CB_WR_ST   = 8;   // WR_ST_TILES (4 or 6): BRISC alignment/zero scratch
constexpr uint32_t MEGA_CB_SEL     = 9;   // 7 tiles (if HAS_SEL): FPU S=2 selection matrices
constexpr uint32_t MEGA_CB_R0      = 10;  // 10..15: SHIFT_RING row-slot CBs (R_SLOT tiles each, NCRISC -> TRISC0)
constexpr uint32_t MEGA_CB_OUT     = 16;  // 2 * OUT_SLOT tiles: TRISC2 -> BRISC
constexpr uint32_t MEGA_CB_S2_0    = 17;  // 17..19: FPU_S2 decimation ring CBs (S2_SLOT tiles each, TRISC2 -> TRISC0)
constexpr uint32_t MEGA_CB_ACC     = 20;  // ACC_TILES fp32 tiles (if ACC_TILES > 0): TRISC2 -> TRISC0 L1_ACC

// Selection tile indices inside MEGA_CB_SEL (7 tiles)
constexpr uint32_t MEGA_SEL_E0 = 0;  // rows 0..15  <- even cols 0,2..30 of T0
constexpr uint32_t MEGA_SEL_E1 = 1;  // rows 16..31 <- even cols 0,2..30 of T1
constexpr uint32_t MEGA_SEL_O0 = 2;  // rows 0..15  <- odd  cols 1,3..31 of T0
constexpr uint32_t MEGA_SEL_O1 = 3;  // rows 16..31 <- odd  cols 1,3..31 of T1
constexpr uint32_t MEGA_SEL_R0 = 4;  // rows 0..14  <- even cols 2,4..30 of T0
constexpr uint32_t MEGA_SEL_R1 = 5;  // rows 15..30 <- even cols 0,2..30 of T1
constexpr uint32_t MEGA_SEL_R2 = 6;  // row  31     <- col  0            of T2

// Semaphore IDs (0..2 = BRISC/NCRISC layer barrier, 3..6 = NCRISC cooperative weight ring)
constexpr uint32_t MEGA_SEM_ARRIVE = 0;
constexpr uint32_t MEGA_SEM_GO     = 1;
constexpr uint32_t MEGA_SEM_LOCAL  = 2;
constexpr uint32_t MEGA_SEM_W_ARR  = 3;
constexpr uint32_t MEGA_SEM_W_GO   = 4;
constexpr uint32_t MEGA_SEM_W_COL  = 5;
constexpr uint32_t MEGA_SEM_W_ROW  = 6;

struct MegaDesc {
    uint32_t x_buf;        // 0: input buffer slot in buf_addrs[0..MEGA_MAX_BUFS-1]
    uint32_t w_buf;        // 1: packed W_MEGA buffer slot
    uint32_t r_buf;        // 2: residual buffer slot (ignored if !HAS_RES)
    uint32_t y_buf;        // 3: output buffer slot
    uint32_t w_tile_off;   // 4: starting tile offset inside W_MEGA
    uint32_t N;            // 5: batch size
    uint32_t H_in;         // 6: input height
    uint32_t W_in;         // 7: input width (even or odd)
    uint32_t H_out;        // 8: output height
    uint32_t W_out;        // 9: output width (even or odd)
    uint32_t CI;           // 10: input channel tiles (1..16)
    uint32_t CO;           // 11: output channel tiles (1..16)
    uint32_t K;            // 12: kernel size (1 or 3)
    uint32_t S;            // 13: stride (1 or 2)
    uint32_t D;            // 14: dilation (1, 2, or 4)
    uint32_t RT;           // 15: max output col tiles per group (1..8)
    uint32_t CT_B;         // 16: output channel tiles per N-block (1..4, divides CO)
    uint32_t CK;           // 17: input channel tiles per K-chunk (divides CI)
    uint32_t flags;        // 18: MEGA_FLAG_*
    uint32_t TT_in;        // 19: stored tile rows of X
    uint32_t TT_out;       // 20: stored tile rows of Y
    uint32_t max_nt_x;     // 21: exact max stored tile rows per input row fetch
    uint32_t max_nt_r;     // 22: exact max stored tile rows per residual row fetch
    uint32_t pad[9];       // 23..31: padding to 128 B
};

static_assert(sizeof(MegaDesc) == MEGA_DESC_BYTES, "MegaDesc must be 128 bytes");

// Exact weighted-row work partitioner shared identically across NCRISC, TRISC, and BRISC.
// Partitions W_tot = N * CT_out * H_out tile-rows evenly across cores so every core executes
// within <= 1 tile-row of every other core even when CT_out % RT != 0 (e.g., CT=3, 5, 7).
struct MegaSeg {
    uint32_t n;
    uint32_t g;
    uint32_t c0;
    uint32_t rt_cur;
    uint32_t ya;
    uint32_t yb;
};

struct MegaWorkIter {
    uint32_t N;
    uint32_t H_out;
    uint32_t CT_out;
    uint32_t RT;
    uint32_t G;
    uint32_t w0;
    uint32_t w1;
    uint32_t cur_n;
    uint32_t cur_g;
    uint32_t seg_lo;

    __attribute__((always_inline)) inline void init(
        uint32_t N_, uint32_t H_out_, uint32_t W_out_, uint32_t RT_, uint32_t ci, uint32_t NC) {
        N      = N_;
        H_out  = H_out_;
        CT_out = (W_out_ + 31u) >> 5;
        RT     = RT_;
        G      = (CT_out + RT - 1u) / RT;
        const uint32_t W_tot = N * CT_out * H_out;
        w0 = ci * W_tot / NC;
        w1 = (ci + 1u) * W_tot / NC;
        if (w0 < w1) {
            const uint32_t batch_w = CT_out * H_out;
            cur_n                  = w0 / batch_w;
            const uint32_t rem     = w0 - cur_n * batch_w;
            cur_g                  = rem / (RT * H_out);
            seg_lo                 = (cur_n * CT_out + cur_g * RT) * H_out;
        } else {
            cur_n  = N;
            cur_g  = 0;
            seg_lo = W_tot;
        }
    }

    __attribute__((always_inline)) inline bool next(MegaSeg& out) {
        while (cur_n < N && seg_lo < w1) {
            const uint32_t c0     = cur_g * RT;
            const uint32_t rt_cur = (c0 + RT <= CT_out) ? RT : (CT_out - c0);
            const uint32_t seg_w  = rt_cur * H_out;
            const uint32_t ya     = (w0 <= seg_lo) ? 0u : ((w0 - seg_lo + rt_cur - 1u) / rt_cur);
            uint32_t yb           = (w1 - seg_lo + rt_cur - 1u) / rt_cur;
            if (yb > H_out) {
                yb = H_out;
            }

            const uint32_t n_ret = cur_n;
            const uint32_t g_ret = cur_g;
            seg_lo += seg_w;
            ++cur_g;
            if (cur_g == G) {
                cur_g = 0;
                ++cur_n;
            }
            if (ya < yb) {
                out.n      = n_ret;
                out.g      = g_ret;
                out.c0     = c0;
                out.rt_cur = rt_cur;
                out.ya     = ya;
                out.yb     = yb;
                return true;
            }
        }
        return false;
    }

    __attribute__((always_inline)) inline bool has_work() const {
        MegaWorkIter tmp = *this;
        MegaSeg dummy;
        return tmp.next(dummy);
    }
};
