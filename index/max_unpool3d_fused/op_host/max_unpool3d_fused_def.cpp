/*!
 * \file max_unpool3d_fused_def.cpp
 * \brief OpDef for the fused pure-NPU MaxUnpool3d scatter (collision = last-write-wins).
 *        值按位宽 reinterpret 成整型由 wrapper 完成；此处 v1 仅注册 int16（bf16/fp16 大 case）。
 */
#include "register/op_def_registry.h"

namespace ops {
class MaxUnpool3dFused : public OpDef {
public:
    explicit MaxUnpool3dFused(const char* name) : OpDef(name)
    {
        this->Input("self")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("indices")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();
        this->Output("out")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();
        this->Attr("outLen").AttrType(REQUIRED).Int();

        OpAICoreConfig aicoreConfig;
        aicoreConfig.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(false)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(true)
            .ExtendCfgInfo("opFile.value", "max_unpool3d_fused");
        this->AICore().AddConfig("ascend910b", aicoreConfig);
    }
};
OP_ADD(MaxUnpool3dFused);
} // namespace ops
