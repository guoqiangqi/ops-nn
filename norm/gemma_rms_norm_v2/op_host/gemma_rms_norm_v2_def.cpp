/* gemma_rms_norm_v2 OpDef（Phase 6 framework 对接，developer 填实）。
 *
 * 复合算子 class=broadcast+reduce / Ascend950 / arch35 / RegBase / NpuArch=3510。
 *
 * ⚠️ 命名硬约束（错则上板 561108 / kernel 查找失败）：
 *   - OP_ADD(GemmaRmsNormV2) 的 OP_TYPE == op_kernel/CMakeLists 的 npu_op_kernel_sources OP_TYPE。
 *   - ExtendCfgInfo("opFile.value", "gemma_rms_norm_v2") == snake(GemmaRmsNormV2) == kernel __global__ 入口名。
 *
 * dtype 矩阵（opdef_dtype_list K2，逐 input 显式列，两类并集）：
 *   x / gamma / y：{DT_FLOAT16, DT_BF16, DT_FLOAT}（fp16/bf16/fp32 同源对齐）
 *   rstd：恒 DT_FLOAT（fp32），与 x/gamma/y dtype 无关
 *   format：ND
 *
 * attr：epsilon(Float, 默认 1e-6)。
 *
 * ⚠️ 禁 inplace（inplace X5/J1：复合含 reduce 轴 → output shape ≠ input shape → 固定禁 inplace）：
 *   不声明 output ref input，不复用 input 内存为 output。
 *
 * OpAICoreConfig 硬约束：DynamicRankSupportFlag(true) + DynamicShapeSupportFlag(true) 二者必同时 true。
 */
#include "register/op_def_registry.h"

namespace ops {
class GemmaRmsNormV2 : public OpDef {
public:
    explicit GemmaRmsNormV2(const char* name) : OpDef(name)
    {
        // ── 输入 x：fp16/bf16/fp32 三者同源 ──
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_BF16, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();
        // ── 输入 gamma：与 x 同 dtype（同源） ──
        this->Input("gamma")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_BF16, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();
        // ── 输出 y：与 x 同 dtype（shape-preserving 保形） ──
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_BF16, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();
        // ── 输出 rstd：恒 fp32（消减型；dtype 与 x 浮动无关，三档均列 DT_FLOAT） ──
        this->Output("rstd")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();

        // ── attr：epsilon（mean+eps，ASSUMPTION-2 默认 1e-6） ──
        this->Attr("epsilon").AttrType(OPTIONAL).Float(1e-6f);

        OpAICoreConfig config_ascend950;
        config_ascend950.Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_BF16, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();
        config_ascend950.Input("gamma")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_BF16, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();
        config_ascend950.Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_BF16, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();
        config_ascend950.Output("rstd")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();

        // DynamicShape/DynamicRank 全开（硬约束，任一 false 触发 opc 跳过编译）。
        config_ascend950.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(false)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            // 精度策略（01-semantics §1.1）：升精度计算，允许 b16 容差 → 开降精度标志。
            .PrecisionReduceFlag(true)
            // 必须 == snake(GemmaRmsNormV2) == kernel __global__ 入口名（561108 守卫）。
            .ExtendCfgInfo("opFile.value", "gemma_rms_norm_v2");
        this->AICore().AddConfig("ascend950", config_ascend950);
    }
};
OP_ADD(GemmaRmsNormV2);
} // namespace ops
