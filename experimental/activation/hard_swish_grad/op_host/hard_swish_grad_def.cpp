/*!
 * \file hard_swish_grad_def.cpp
 * \brief HardSwishGrad 算子定义
 */
#include "register/op_def_registry.h"

namespace ops {
class HardSwishGrad : public OpDef {
public:
    explicit HardSwishGrad(const char* name) : OpDef(name)
    {
        this->Input("grad")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT,
                       ge::DT_BF16, ge::DT_BF16, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_NC1HWC0, ge::FORMAT_FRACTAL_NZ, ge::FORMAT_ND,
                     ge::FORMAT_NC1HWC0, ge::FORMAT_FRACTAL_NZ, ge::FORMAT_ND, ge::FORMAT_NC1HWC0,
                     ge::FORMAT_FRACTAL_NZ})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_NC1HWC0, ge::FORMAT_FRACTAL_NZ, ge::FORMAT_ND,
                                 ge::FORMAT_NC1HWC0, ge::FORMAT_FRACTAL_NZ, ge::FORMAT_ND,
                                 ge::FORMAT_NC1HWC0, ge::FORMAT_FRACTAL_NZ});
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT,
                       ge::DT_BF16, ge::DT_BF16, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_NC1HWC0, ge::FORMAT_FRACTAL_NZ, ge::FORMAT_ND,
                     ge::FORMAT_NC1HWC0, ge::FORMAT_FRACTAL_NZ, ge::FORMAT_ND, ge::FORMAT_NC1HWC0,
                     ge::FORMAT_FRACTAL_NZ})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_NC1HWC0, ge::FORMAT_FRACTAL_NZ, ge::FORMAT_ND,
                                 ge::FORMAT_NC1HWC0, ge::FORMAT_FRACTAL_NZ, ge::FORMAT_ND,
                                 ge::FORMAT_NC1HWC0, ge::FORMAT_FRACTAL_NZ});
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT,
                       ge::DT_BF16, ge::DT_BF16, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_NC1HWC0, ge::FORMAT_FRACTAL_NZ, ge::FORMAT_ND,
                     ge::FORMAT_NC1HWC0, ge::FORMAT_FRACTAL_NZ, ge::FORMAT_ND, ge::FORMAT_NC1HWC0,
                     ge::FORMAT_FRACTAL_NZ})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_NC1HWC0, ge::FORMAT_FRACTAL_NZ, ge::FORMAT_ND,
                                 ge::FORMAT_NC1HWC0, ge::FORMAT_FRACTAL_NZ, ge::FORMAT_ND,
                                 ge::FORMAT_NC1HWC0, ge::FORMAT_FRACTAL_NZ});

        OpAICoreConfig aicoreConfig;
        aicoreConfig.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(false)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(true)
            .ExtendCfgInfo("opFile.value", "hard_swish_grad");
        this->AICore().AddConfig("ascend910b", aicoreConfig);
        this->AICore().AddConfig("ascend910_93", aicoreConfig);
    }
};
OP_ADD(HardSwishGrad);
} // namespace ops
