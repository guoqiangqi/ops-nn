#include "kernel_operator.h"
#include "arch35/deep_norm_grad_regbase_tiling_data.h"
#include "arch35/deep_norm_grad_regbase.h"
#include "arch35/deep_norm_grad_regbase_tiling_key.h"

using TilingData4 = DeepNormGradRegbaseTilingData<4>;
using TilingData8 = DeepNormGradRegbaseTilingData<8>;

template <typename DT, int RANK, bool isTailR>
using DngKernel = NsDeepNormGradRegbase::DeepNormGradRegbaseKernel<DT, RANK, isTailR>;

// isTailR 二档别名（模板实例化锚点；H12 建议）。
using DngKernelR4TailT = NsDeepNormGradRegbase::DeepNormGradRegbaseKernel<DTYPE_DY, 4, true>;
using DngKernelR4TailF = NsDeepNormGradRegbase::DeepNormGradRegbaseKernel<DTYPE_DY, 4, false>;

template <bool isRank8, bool isTailR>
__global__ __aicore__ void deep_norm_grad(
    GM_ADDR dy, GM_ADDR x, GM_ADDR gx, GM_ADDR gamma, GM_ADDR mean, GM_ADDR rstd,
    GM_ADDR dx, GM_ADDR dgx, GM_ADDR dbeta, GM_ADDR dgamma,
    GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_NONE_TILING;
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);

    GM_ADDR ins[kMaxInputSlots]  = {dy, x, gx, gamma, mean, rstd};
    GM_ADDR outs[kMaxOutputSlots] = {dx, dgx, dbeta, dgamma};

    if constexpr (!isRank8) {                                   // RANK=4 档
        GET_TILING_DATA_WITH_STRUCT(TilingData4, td, tiling);
        DngKernel<DTYPE_DY, 4, isTailR> op;
        if (td.templateType == 1) {                            // group（RSTATE gn/gt）
            op.InitGroup(ins, outs, workspace, &td);
            op.ProcessGroup();
        } else {                                               // normal（RSTATE n/t/e）
            op.Init(ins, outs, &td);
            op.Process();
        }
    } else {                                                   // RANK=8 档
        GET_TILING_DATA_WITH_STRUCT(TilingData8, td, tiling);
        DngKernel<DTYPE_DY, 8, isTailR> op;
        if (td.templateType == 1) {
            op.InitGroup(ins, outs, workspace, &td);
            op.ProcessGroup();
        } else {
            op.Init(ins, outs, &td);
            op.Process();
        }
    }
}
