// SPDX-License-Identifier: Apache-2.0
// gws v2 (tt/gws.py), BRISC reader (NOC0): dual-NOC even/odd block split, whole-tap & row sentinel/zero-weight
// skipping, double-buffered idx/w DRAM prefetch, and wrap-safe cb_rm0 streaming.
//
// Core ci owns strided blocks b(k) = ci + k * NC for k = 0 .. K_core - 1, grouped into batches of B = 2 * B_HALF:
//   - BRISC (this kernel, NOC0) handles the even blocks in each batch: k0 + 2*e (e = 0 .. n0 - 1, n0 >= 1).
//   - NCRISC (gws_writer.cpp, NOC1) handles the odd blocks in each batch: k0 + 2*e + 1 (e = 0 .. n1 - 1), AND drains
//     cb_out in parallel!
// Strictly single-producer / single-consumer CBs: BRISC produces only cb_rm0, cb_d0, cb_m0 (private scratch cb_s0).
#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

constexpr uint32_t NB     = get_compile_time_arg_val(0);   // blocks of 32 cells
constexpr uint32_t T      = get_compile_time_arg_val(1);   // taps (<= 255)
constexpr uint32_t R      = get_compile_time_arg_val(2);   // table rows
constexpr uint32_t D      = get_compile_time_arg_val(3);   // channels (32 or 64)
constexpr uint32_t NC     = get_compile_time_arg_val(4);   // cores
constexpr uint32_t GX     = get_compile_time_arg_val(5);
constexpr uint32_t B_HALF = get_compile_time_arg_val(6);   // blocks per RISC per batch (1..4)
constexpr uint32_t G      = get_compile_time_arg_val(7);   // max active taps per read barrier
constexpr uint32_t cb_rm  = get_compile_time_arg_val(8);   // CB_RM0: B_HALF * T * TW tiles
constexpr uint32_t cb_d   = get_compile_time_arg_val(9);   // CB_D0: 2 * B_HALF * T tiles
constexpr uint32_t cb_m   = get_compile_time_arg_val(10);  // CB_M0: 2 pages x 64 B (packed active counts)
constexpr uint32_t cb_s   = get_compile_time_arg_val(11);  // CB_S0: 2 pages x S_PAGE (double-buffered idx/w)
constexpr uint32_t S_PAGE = get_compile_time_arg_val(12);  // 64 B aligned bytes per scratch slot
constexpr auto t_args = TensorAccessorArgs<13>();
constexpr auto i_args = TensorAccessorArgs<t_args.next_compile_time_args_offset()>();
constexpr auto w_args = TensorAccessorArgs<i_args.next_compile_time_args_offset()>();

constexpr uint32_t B           = 2u * B_HALF;
constexpr uint32_t ROWB        = D * 2u;
constexpr uint32_t TW          = D / 32u;
constexpr uint32_t TB16        = 2048u;
constexpr uint32_t CAP_RM_TAPS = B_HALF * T;
constexpr uint32_t IDX_BYTES   = B_HALF * T * 128u;

template <typename IAcc, typename WAcc>
FORCE_INLINE void prefetch_even_batch(
    const IAcc& i_acc,
    const WAcc& w_acc,
    uint32_t ci,
    uint32_t k0,
    uint32_t n0,
    uint32_t s_base) {
    const uint32_t s_idx = s_base;
    const uint32_t s_w   = s_base + IDX_BYTES;
    for (uint32_t e = 0; e < n0; ++e) {
        const uint32_t blk = ci + (k0 + 2u * e) * NC;
        const uint32_t off_slot = e * T;
        for (uint32_t t = 0; t < T; ++t) {
            const uint32_t page = t * NB + blk;
            noc_async_read_one_packet(i_acc.get_noc_addr(page), s_idx + (off_slot + t) * 128u, 128u);
            noc_async_read_one_packet(w_acc.get_noc_addr(page), s_w   + (off_slot + t) * 64u,  64u);
        }
    }
}

void kernel_main() {
    const uint32_t ci = get_absolute_logical_y() * GX + get_absolute_logical_x();
    if (ci >= NC || ci >= NB) {
        return;
    }

    const auto t_acc = TensorAccessor(t_args, get_common_arg_val<uint32_t>(0), ROWB);
    const auto i_acc = TensorAccessor(i_args, get_common_arg_val<uint32_t>(1), 128u);
    const auto w_acc = TensorAccessor(w_args, get_common_arg_val<uint32_t>(2), 64u);
    const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);

    const uint32_t K_core = (NB - 1u - ci) / NC + 1u;
    const uint32_t M      = (K_core + B - 1u) / B;

    // Startup: zero all pages of cb_d0 (off-diagonals stay 0 forever) and cb_rm0 (sentinel rows stay finite 0.0)
    cb_reserve_back(cb_d, 2u * CAP_RM_TAPS);
    {
        const uint32_t base = get_write_ptr(cb_d);
        for (uint32_t o = 0; o < 2u * CAP_RM_TAPS * TB16; o += MEM_ZEROS_SIZE) {
            noc_async_read_one_packet(zeros, base + o, MEM_ZEROS_SIZE);
        }
    }
    cb_reserve_back(cb_rm, CAP_RM_TAPS * TW);
    {
        const uint32_t base = get_write_ptr(cb_rm);
        for (uint32_t o = 0; o < CAP_RM_TAPS * TW * TB16; o += MEM_ZEROS_SIZE) {
            noc_async_read_one_packet(zeros, base + o, MEM_ZEROS_SIZE);
        }
    }

    // Double-buffered scratch for idx / w prefetch
    cb_reserve_back(cb_s, 2u);
    const uint32_t s_base = get_write_ptr(cb_s);
    const uint32_t s_buf[2] = {s_base, s_base + S_PAGE};

    // Overlap batch 0's idx/w DRAM reads with startup zeroing under one barrier
    {
        const uint32_t k1_0 = (B < K_core) ? B : K_core;
        const uint32_t n0_0 = (k1_0 + 1u) >> 1;
        prefetch_even_batch(i_acc, w_acc, ci, 0u, n0_0, s_buf[0]);
    }
    noc_async_read_barrier();

    uint32_t rm_pos = 0u;  // write cursor in cb_rm (in taps, 0 .. CAP_RM_TAPS - 1)
    uint16_t act_slot[CAP_RM_TAPS];
    uint32_t act_mask[CAP_RM_TAPS];

    for (uint32_t m = 0; m < M; ++m) {
        const uint32_t k0   = m * B;
        const uint32_t k1   = (k0 + B < K_core) ? (k0 + B) : K_core;
        const uint32_t remk = k1 - k0;
        const uint32_t n0   = (remk + 1u) >> 1;  // always >= 1

        const uint32_t cur_s = s_buf[m & 1u];
        const volatile tt_l1_ptr uint32_t* IDX = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(cur_s);
        const volatile tt_l1_ptr uint16_t* W   = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(cur_s + IDX_BYTES);

        // Scan idx/w, skip all-sentinel / all-zero-weight taps, write only active diagonal tiles into cb_d0
        cb_reserve_back(cb_d, CAP_RM_TAPS);
        const uint32_t dbase = get_write_ptr(cb_d);

        uint32_t sum_na = 0u;
        uint32_t packed_na = 0u;
        for (uint32_t e = 0; e < n0; ++e) {
            uint32_t na_e = 0u;
            for (uint32_t t = 0; t < T; ++t) {
                const uint32_t slot = e * T + t;
                const volatile tt_l1_ptr uint32_t* idx_p = IDX + slot * 32u;
                const volatile tt_l1_ptr uint16_t* w_p   = W   + slot * 32u;

                uint32_t mask = 0u;
                for (uint32_t r = 0; r < 32u; ++r) {
                    const uint32_t idx_v = idx_p[r];
                    const uint16_t w_v   = w_p[r];
                    if (idx_v < R && (w_v & 0x7FFFu) != 0u) {
                        mask |= (1u << r);
                    }
                }
                if (mask == 0u) {
                    continue;
                }

                // Write active diagonal tile (branchless Face 0 + Face 3; sentinel/zero cells forced to +0.0)
                volatile tt_l1_ptr uint16_t* dt0 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(dbase + sum_na * TB16);
                uint32_t m_bits = mask;
                for (uint32_t r = 0; r < 16u; ++r) {
                    dt0[r * 17u] = (m_bits & 1u) ? w_p[r] : 0u;
                    m_bits >>= 1;
                }
                volatile tt_l1_ptr uint16_t* dt3 = dt0 + 768u;
                for (uint32_t r = 0; r < 16u; ++r) {
                    dt3[r * 17u] = (m_bits & 1u) ? w_p[16u + r] : 0u;
                    m_bits >>= 1;
                }

                act_slot[sum_na] = static_cast<uint16_t>(slot);
                act_mask[sum_na] = mask;
                ++sum_na;
                ++na_e;
            }
            packed_na |= (na_e << (8u * e));
        }
        cb_push_back(cb_d, CAP_RM_TAPS);

        cb_reserve_back(cb_m, 1u);
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_m)) = packed_na;
        cb_push_back(cb_m, 1u);

        const bool has_next = (m + 1u < M);
        const uint32_t next_k0 = (m + 1u) * B;
        const uint32_t next_k1 = (next_k0 + B < K_core) ? (next_k0 + B) : K_core;
        const uint32_t next_n0 = has_next ? ((next_k1 - next_k0 + 1u) >> 1) : 0u;

        if (sum_na == 0u) {
            if (has_next) {
                prefetch_even_batch(i_acc, w_acc, ci, next_k0, next_n0, s_buf[(m + 1u) & 1u]);
                noc_async_read_barrier();
            }
            continue;
        }

        // Stream active taps into cb_rm0 in wrap-safe groups of g <= G taps; hide next batch's idx/w prefetch
        // behind the last group's read barrier.
        for (uint32_t u = 0; u < sum_na;) {
            uint32_t g = sum_na - u;
            if (g > G) {
                g = G;
            }
            const uint32_t room = CAP_RM_TAPS - rm_pos;
            if (g > room) {
                g = room;
            }

            cb_reserve_back(cb_rm, g * TW);
            const uint32_t x0 = get_write_ptr(cb_rm);
            for (uint32_t j = 0; j < g; ++j) {
                const uint32_t x = x0 + j * TW * TB16;
                const volatile tt_l1_ptr uint32_t* idx_p = IDX + static_cast<uint32_t>(act_slot[u + j]) * 32u;
                uint32_t m_bits = act_mask[u + j];
                if (m_bits == 0xFFFFFFFFu) {
                    for (uint32_t r = 0; r < 32u; ++r) {
                        noc_async_read_one_packet(t_acc.get_noc_addr(idx_p[r]), x + r * ROWB, ROWB);
                    }
                } else {
                    for (uint32_t r = 0; m_bits != 0u; ++r, m_bits >>= 1) {
                        if (m_bits & 1u) {
                            noc_async_read_one_packet(t_acc.get_noc_addr(idx_p[r]), x + r * ROWB, ROWB);
                        }
                    }
                }
            }

            if (has_next && (u + g == sum_na)) {
                prefetch_even_batch(i_acc, w_acc, ci, next_k0, next_n0, s_buf[(m + 1u) & 1u]);
            }
            noc_async_read_barrier();
            cb_push_back(cb_rm, g * TW);

            rm_pos += g;
            if (rm_pos == CAP_RM_TAPS) {
                rm_pos = 0u;
            }
            u += g;
        }
    }
}
