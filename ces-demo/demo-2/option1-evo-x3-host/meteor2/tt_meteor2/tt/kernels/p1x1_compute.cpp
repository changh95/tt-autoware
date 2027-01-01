// SPDX-License-Identifier: Apache-2.0
// linear_relu_rm (tt/fused.py), compute (TRISC) — Wave 4F v2 Blackhole optimized:
// - Contiguous core slice [b0, b1).
// - SyncHalf DEST double-buffering for CO <= 4 (RT * CO <= 4 -> TRISC2 packs block b while TRISC1
//   computes block b+1!); automatic SyncFull fallback for CO in 5..8 (RT * CO <= 8).
// - Zero-cycle hardware packer ReLU via pack_relu_config(ReluType::ZERO_RELU) after
//   pack_untilize_dest_init (eliminates SFPU relu_tile loop completely!), always restored to
//   ReluType::NO_RELU after PACK(mop_sync()) before kernel exit.
// - Enforces cb_pop_front<true> ([BOS-ARCH-006]).
#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/pack_untilize.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/cb_api.h"

constexpr uint32_t NB     = get_compile_time_arg_val(0);
constexpr uint32_t NC     = get_compile_time_arg_val(1);
constexpr uint32_t GX     = get_compile_time_arg_val(2);
constexpr uint32_t CI     = get_compile_time_arg_val(3);
constexpr uint32_t CO     = get_compile_time_arg_val(4);
constexpr uint32_t RT     = get_compile_time_arg_val(5);
constexpr uint32_t RELU   = get_compile_time_arg_val(6);
constexpr uint32_t cb_w   = get_compile_time_arg_val(7);
constexpr uint32_t cb_one = get_compile_time_arg_val(8);
constexpr uint32_t cb_x   = get_compile_time_arg_val(9);
constexpr uint32_t cb_out = get_compile_time_arg_val(10);

constexpr uint32_t WT      = (CI + 1) * CO;
constexpr uint32_t ONE_BLK = (RT - 1) * CI + 1;
static_assert(RT * CO <= 8, "fits in fp32 DEST");
static_assert(CO > 4 || RT * CO <= 4, "SyncHalf fits in 4 fp32 DEST tiles when CO <= 4");

void kernel_main() {
    const uint32_t ci = get_absolute_logical_y() * GX + get_absolute_logical_x();
    if (ci >= NC) return;

    const uint32_t b0 = ci * NB / NC;
    const uint32_t b1 = (ci + 1) * NB / NC;
    if (b0 >= b1) return;

    compute_kernel_hw_startup(cb_x, cb_out);
    reconfig_data_format(cb_w, cb_x);
    pack_reconfig_data_format(cb_out);
    pack_untilize_dest_init<CO, CO>(cb_out);
    // pack_untilize_dest_init calls configure_pack with relu_config = 0 (NO_RELU);
    // enable zero-cycle hardware packer ReLU AFTER pack_untilize_dest_init!
    if constexpr (RELU) {
        pack_relu_config(static_cast<uint32_t>(ReluType::ZERO_RELU));
    }
    mm_block_init_short(cb_x, cb_w, 0, CO, RT, CI);

    cb_wait_front(cb_w, WT);
    cb_wait_front(cb_one, ONE_BLK);

    for (uint32_t b = b0; b < b1; ++b) {
        cb_wait_front(cb_x, RT * CI);
        tile_regs_acquire();
        for (uint32_t k = 0; k < CI; ++k) {
            matmul_block(cb_x, cb_w, k, k * CO, 0, 0, CO, RT, CI);
        }
        matmul_block(cb_one, cb_w, 0, CI * CO, 0, 0, CO, RT, CI);
        tile_regs_commit();
        cb_pop_front<true>(cb_x, RT * CI);

        cb_reserve_back(cb_out, RT * CO);
        tile_regs_wait();
        pack_untilize_dest<CO, CO>(cb_out, RT);
        tile_regs_release();
        cb_push_back(cb_out, RT * CO);
    }

    // Mandatory Blackhole invariant: always restore NO_RELU before kernel exit
    if constexpr (RELU) {
        PACK((mop_sync()));
        pack_relu_config(static_cast<uint32_t>(ReluType::NO_RELU));
    }
}
