/* deep_norm_grad_v2 kernel 入口（apt 注册 + TilingKey 模板分派）。
 *
 * ⚠️ 命名一致铁律（错则上板 561108 / kernel 查找失败）：
 *   文件名 == deep_norm_grad_v2.cpp（op_kernel/CMakeLists 的 KERNEL_FILE）；
 *   __global__ 入口函数名 == snake(DeepNormGradV2) == deep_norm_grad_v2 == OpDef opFile.value。
 *
 * 复合 TilingKey（design/04-tiling §D1）：
 *   - isRank8（BOOL）：0→RANK=4 / 1→RANK=8（broadcast key 维，建模为 bool 避免 reduce 禁 UINT_DECL 门）。
 *   - isTailR（BOOL）：REDUCE-A 是否 tail R（reduce key 维）。
 *   - dtype：DTYPE_DY 框架按 OpDef Input(0)=dy 注入（不进模板参数，trap-019）。
 *   - templateType（normal/group）：运行期由 td_->templateType 分派 Process / ProcessGroup（RSTATE gn/gt）。
 *
 * 入口宏：REGISTER_NONE_TILING + KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY)
 *   —— 纯 Vector + 多 GET_TILING_DATA_WITH_STRUCT 分档，禁 REGISTER_TILING_DEFAULT（多次触发 EB0500）。
 */
#include "kernel_operator.h"
#include "arch35/deep_norm_grad_v2_tiling_struct.h"
#include "arch35/deep_norm_grad_v2_kernel.h"
#include "arch35/deep_norm_grad_v2_struct.h"

using TilingData4 = DeepNormGradV2TilingData<4>;
using TilingData8 = DeepNormGradV2TilingData<8>;

template <typename DT, int RANK, bool isTailR>
using DngKernel = NsDeepNormGradV2::DeepNormGradV2Kernel<DT, RANK, isTailR>;

// isTailR 二档别名（模板实例化锚点；H12 建议）。
using DngKernelR4TailT = NsDeepNormGradV2::DeepNormGradV2Kernel<DTYPE_DY, 4, true>;
using DngKernelR4TailF = NsDeepNormGradV2::DeepNormGradV2Kernel<DTYPE_DY, 4, false>;

template <bool isRank8, bool isTailR>
__global__ __aicore__ void deep_norm_grad_v2(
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
