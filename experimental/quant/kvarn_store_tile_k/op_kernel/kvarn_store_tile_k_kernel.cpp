#include "kernel_operator.h"
#include "lib/matmul_intf.h"
#include "tensorutils.h"
#include "kvarn_store_tile_k_kernel_tiling_data.h"
#include "kvarn_store_tile_k_kernel_tiling_key.h"
#include "kvarn_store_tile_k_kernel_vec.h"
#include "kvarn_store_tile_kd256_kernel_vec.h"

template <uint32_t widthMode>
__global__ __aicore__ void kvarn_store_tile_k_kernel(GM_ADDR k_tile_rotated, GM_ADDR q_packed, GM_ADDR s_col_k,
                                                      GM_ADDR zp_k, GM_ADDR s_row_k, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(KvarnStoreTileKKernelTilingData);
    GET_TILING_DATA_WITH_STRUCT(KvarnStoreTileKKernelTilingData, tiling_data, tiling);
    PipeBarrier<PIPE_ALL>();
    if ASCEND_IS_AIV {
        if constexpr (widthMode == KVARN_STORE_TILE_K_D128) {
            kvarn_store_tile_k_kernel_vec(k_tile_rotated, q_packed, s_col_k, zp_k, s_row_k, workspace,
                                          tiling_data.bits, tiling_data.sinkhorn_iters, tiling_data.tile_count,
                                          tiling_data.packed_group);
        } else if constexpr (widthMode == KVARN_STORE_TILE_K_D256) {
            kvarn_store_tile_kd256_kernel_vec(k_tile_rotated, q_packed, s_col_k, zp_k, s_row_k, workspace,
                                              tiling_data.bits, tiling_data.sinkhorn_iters, tiling_data.tile_count,
                                              tiling_data.packed_group);
        }
    }
}
