// SPDX-License-Identifier: Apache-2.0
// Shared definitions & Split-Full + Split-Tail work iterator for rb3 v3 and c3 v3 (Wave 4G, BOS Eagle-N A0).
#pragma once

#include <stdint.h>

constexpr uint32_t RB3_TB      = 2048u;  // bytes per bf16 32x32 tile
constexpr uint32_t RB3_TB_BFP8 = 1088u;  // bytes per bfloat8_b 32x32 tile (64B exps + 1024B mant)
constexpr uint32_t RB3_ONE_VAL = 0x3F80u;

// Cooperative 2D weight ring semaphore IDs (all 4 cleanly reset to 0 before kernel exit for Metal Trace replay safety)
constexpr uint32_t SEM_W_ARR = 0u;
constexpr uint32_t SEM_W_GO  = 1u;
constexpr uint32_t SEM_W_COL = 2u;
constexpr uint32_t SEM_W_ROW = 3u;

// Byte offset of row 2*i (left half, Face 0 or Face 2) inside a 32x32 bf16 tile (i in 0..15).
// Row 2*i+1 sits at +32, right halves sit at +512 and +544.
inline uint32_t row_off_pair(uint32_t i) {
    return ((i >> 3) << 10) + ((i & 7u) << 6);
}

// Segment descriptor shared across rb3 reader (NCRISC), compute (TRISC), and writer (BRISC).
struct Rb3Seg {
    uint32_t n;
    uint32_t c0;
    uint32_t rt_cur;
    uint32_t ya;
    uint32_t yb;
};

// Split-Full + Split-Tail Work Partitioner (Wave 4G):
//   - Phase 0 partitions all full RT-wide strips U_full = N * (CT / RT) * H evenly across NC cores.
//   - Phase 1 (iff CT % RT != 0) partitions the tail (CT % RT)-wide strip U_tail = N * H evenly across NC cores.
// Eliminates the +27.9% worst-core DEST / matmul_block / x-row imbalance of v2's weighted-row partitioner
// at CT = 9, RT = 2 (f_x, depth_x: max DEST 774 -> 676 (-12.7%), imbalance 27.9% -> 0.75%) while guaranteeing
// exact 1-to-1 coverage of every (n, c, y) tile with zero overlap and identical order across all 3 RISC cores.
template <uint32_t N, uint32_t NC, uint32_t H, uint32_t CT, uint32_t RT>
struct Rb3WorkIter {
    static_assert(RT >= 1u && RT <= CT, "RT must satisfy 1 <= RT <= CT");

    static constexpr uint32_t G_full  = CT / RT;
    static constexpr uint32_t rt_tail = CT % RT;
    static constexpr uint32_t U_full  = N * G_full * H;
    static constexpr uint32_t U_tail  = (rt_tail != 0u) ? (N * H) : 0u;

    uint32_t u;
    uint32_t u1;
    uint32_t t;
    uint32_t t1;

    inline void init(uint32_t ci_core) {
        u  = ci_core * U_full / NC;
        u1 = (ci_core + 1u) * U_full / NC;
        if constexpr (rt_tail != 0u) {
            t  = ci_core * U_tail / NC;
            t1 = (ci_core + 1u) * U_tail / NC;
        } else {
            t  = 0u;
            t1 = 0u;
        }
    }

    inline bool next(Rb3Seg& out) {
        if (u < u1) {
            const uint32_t seg_id = u / H;
            const uint32_t ya     = u % H;
            uint32_t yb           = H;
            if (yb - ya > u1 - u) yb = ya + (u1 - u);
            u += yb - ya;

            out.n      = seg_id / G_full;
            out.c0     = (seg_id % G_full) * RT;
            out.rt_cur = RT;
            out.ya     = ya;
            out.yb     = yb;
            return true;
        }
        if constexpr (rt_tail != 0u) {
            if (t < t1) {
                const uint32_t n  = t / H;
                const uint32_t ya = t % H;
                uint32_t yb       = H;
                if (yb - ya > t1 - t) yb = ya + (t1 - t);
                t += yb - ya;

                out.n      = n;
                out.c0     = G_full * RT;
                out.rt_cur = rt_tail;
                out.ya     = ya;
                out.yb     = yb;
                return true;
            }
        }
        return false;
    }
};
