/* gemma_rms_norm_v2 — kernel 入口分发（APT entry）。
 *
 * 复合算子 class=broadcast+reduce / Ascend950 / arch35 / RegBase / NpuArch=3510。
 *
 * ⚠ 命名硬约束（错即 561108 / kernel 查找失败）：
 *   - 文件名 == gemma_rms_norm_v2.cpp（op_kernel/CMakeLists KERNEL_FILE）。
 *   - __global__ 入口函数名 == gemma_rms_norm_v2（= snake(GemmaRmsNormV2) = OP_SNAKE，opc 据 OP_TYPE 定位）。
 *
 * 模板参数（与 _struct.h::ASCENDC_TPL_ARGS_DECL 同名同序）：
 *   RANK（UINT 4/8，进 TilingKey）+ isEmptyTensor（BOOL）+ isTailR（BOOL）。
 *   DTYPE 走 DTYPE_X 框架注入编译期实例化（fp32/fp16/bf16 自动生成 3 份），禁入 TilingKey（trap-019）。
 *   binary 实例数 = RANK(2) × {normal isTailR∈{0,1} + empty} × DTYPE(3) = 18（04-tiling BINARY:18）。
 *
 * 入口宏（BRC-H8 / RED-H12，复合两类必选）：
 *   REGISTER_NONE_TILING + KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY)
 *   （禁默认 tiling 注册宏——多 GET_TILING_DATA_WITH_STRUCT 会触发 EB0500）。
 *   RANK 模板分发（GemmaRmsNormV2TilingData<4>/<8> 两份独立 POD，禁 kRankMax padding，H12）。
 */
#include "kernel_operator.h"
#include "arch35/gemma_rms_norm_v2_tiling_struct.h"
#include "arch35/gemma_rms_norm_v2_kernel.h"
#include "arch35/gemma_rms_norm_v2_struct.h"

using TilingData4 = GemmaRmsNormV2TilingData<4>;
using TilingData8 = GemmaRmsNormV2TilingData<8>;

template <int RANK, bool isEmptyTensor, bool isTailR>
__global__ __aicore__ void gemma_rms_norm_v2(
    GM_ADDR x, GM_ADDR gamma, GM_ADDR y, GM_ADDR rstd,
    GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_NONE_TILING;
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);

    GM_ADDR ins[kMaxInputSlots]  = {x, gamma};
    GM_ADDR outs[kMaxOutputSlots] = {y, rstd};

    if constexpr (RANK == 4) {
        GET_TILING_DATA_WITH_STRUCT(TilingData4, td, tiling);
        NsGemmaRmsNormV2::GemmaRmsNormV2Kernel<DTYPE_X, 4, isTailR> kernel;
        kernel.Init(ins, outs, &td);
        kernel.Process();
    } else {
        GET_TILING_DATA_WITH_STRUCT(TilingData8, td, tiling);
        NsGemmaRmsNormV2::GemmaRmsNormV2Kernel<DTYPE_X, 8, isTailR> kernel;
        kernel.Init(ins, outs, &td);
        kernel.Process();
    }
    (void)isEmptyTensor;   // 空 Tensor 短路在 Process() 内判 td.isEmptyTensor（kernel 不另开 empty 类）
    (void)workspace;
}
