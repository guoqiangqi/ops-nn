/**
 * \file foreach_div_scalar_def.cpp
 * \brief ForeachDivScalar operator definition
 *
 * Inputs:
 *   - x (DYNAMIC_INPUT): TensorList of tensors to divide -- IR index 0
 *   - scalar (INPUT): Scalar tensor (single element) -- IR index 1
 * Outputs:
 *   - y (DYNAMIC_OUTPUT): TensorList of divided results
 */
#include "register/op_def_registry.h"

namespace ops {
class ForeachDivScalar : public OpDef {
public:
    explicit ForeachDivScalar(const char* name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(DYNAMIC)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("scalar")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_DOUBLE})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Output("y")
            .ParamType(DYNAMIC)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});

        OpAICoreConfig aicoreConfig;
        aicoreConfig.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(false)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(true)
            .ExtendCfgInfo("opFile.value", "foreach_div_scalar_apt");
        this->AICore().AddConfig("ascend950", aicoreConfig);
    }
};
OP_ADD(ForeachDivScalar);
} // namespace ops
