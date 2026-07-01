/**
 * SoftplusV2Grad Kernel 入口
 * RANK 来自 TilingKey, DTYPE 来自 CANN 框架 (def 注册的 Input("gradOutput") 类型)
 */
#include "kernel_operator.h"
#include "arch35/softplus_v2_grad_kernel.h"
#include "arch35/softplus_v2_grad_tiling_struct.h"

using TilingData4 = SoftplusV2GradTilingData<4>;
using TilingData8 = SoftplusV2GradTilingData<8>;

template<int RANK>
__global__ __aicore__ void softplus_v2_grad(
    GM_ADDR gradOutput, GM_ADDR self,
    GM_ADDR gradInput,
    GM_ADDR workspace, GM_ADDR tiling)
{
    GM_ADDR ins[2]  = {gradOutput, self};
    GM_ADDR outs[1] = {gradInput};

    REGISTER_NONE_TILING;
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);

    if constexpr (RANK == 4) {
        GET_TILING_DATA_WITH_STRUCT(TilingData4, td, tiling);
        SoftplusV2GradKernel<DTYPE_GRADOUTPUT, 4> kernel;
        kernel.Init(ins, outs, &td);
        kernel.Process();
    } else {
        GET_TILING_DATA_WITH_STRUCT(TilingData8, td, tiling);
        SoftplusV2GradKernel<DTYPE_GRADOUTPUT, 8> kernel;
        kernel.Init(ins, outs, &td);
        kernel.Process();
    }
}
