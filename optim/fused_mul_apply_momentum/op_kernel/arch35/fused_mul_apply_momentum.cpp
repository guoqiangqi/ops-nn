/**
 * FusedMulApplyMomentum Kernel entry
 * RANK comes from TilingKey, DTYPE comes from CANN framework (def registered Input("var") type)
 */
#include "kernel_operator.h"
#include "fused_mul_apply_momentum_kernel.h"
#include "fused_mul_apply_momentum_tiling_struct.h"

using TilingData4 = FusedMulApplyMomentumTilingData<4>;
using TilingData8 = FusedMulApplyMomentumTilingData<8>;

template<int64_t RANK>
__global__ __aicore__ void fused_mul_apply_momentum(
    GM_ADDR var, GM_ADDR accum, GM_ADDR lr, GM_ADDR x1,
    GM_ADDR momentum, GM_ADDR x2,
    GM_ADDR out_var, GM_ADDR out_accum,
    GM_ADDR workspace, GM_ADDR tiling)
{
    GM_ADDR ins[6]  = {var, accum, lr, x1, momentum, x2};
    GM_ADDR outs[2] = {out_var, out_accum};

    REGISTER_NONE_TILING;
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);

    if constexpr (RANK == 4) {
        GET_TILING_DATA_WITH_STRUCT(TilingData4, td, tiling);
        FusedMulApplyMomentumKernel<DTYPE_VAR, 4> kernel;
        kernel.Init(ins, outs, &td);
        kernel.Process();
    } else {
        GET_TILING_DATA_WITH_STRUCT(TilingData8, td, tiling);
        FusedMulApplyMomentumKernel<DTYPE_VAR, 8> kernel;
        kernel.Init(ins, outs, &td);
        kernel.Process();
    }
}
