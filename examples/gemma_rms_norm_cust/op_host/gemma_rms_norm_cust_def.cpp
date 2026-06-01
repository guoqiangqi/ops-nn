/*
 * gemma_rms_norm_cust_def.cpp
 *
 * Phase 6 — OpDef 算子原型注册（broadcast + reduce 复合算子）
 *
 * - OpType = GemmaRmsNormCust（避免与上库 GemmaRmsNorm 符号冲突）
 * - 输入: x (FP32/FP16/BF16, ND), gamma (同 x dtype, ND)
 * - 属性: epsilon (float)
 * - 输出: y (同 x dtype, ND), rstd (FP32, ND)
 * - DynamicShape = true, DynamicRank = true（broadcast 类硬约束）
 * - 不注册 DOUBLE
 */
#include "register/op_def_registry.h"

namespace ops {

class GemmaRmsNormCust : public OpDef {
public:
    explicit GemmaRmsNormCust(const char* name) : OpDef(name) {
        // ---- inputs ----
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();

        this->Input("gamma")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();

        // ---- attr ----
        this->Attr("epsilon").AttrType(OPTIONAL).Float(1e-6f);

        // ---- outputs ----
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();

        this->Output("rstd")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT})  // rstd 恒 FP32
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();

        // ---- AI Core 配置 ----
        OpAICoreConfig aicoreConfig;
        aicoreConfig.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(false)
            .DynamicRankSupportFlag(true)        // broadcast 硬约束
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(true)
            .ExtendCfgInfo("opFile.value", "gemma_rms_norm_cust");

        this->AICore().AddConfig("ascend950", aicoreConfig);
    }
};

OP_ADD(GemmaRmsNormCust);

}  // namespace ops
