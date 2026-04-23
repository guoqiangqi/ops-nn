/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * CANN Open Software License Agreement Version 2.0
 */

#include "register/op_def_registry.h"

namespace ops {
class FakeQuantWithMinMaxArgs : public OpDef {
public:
    explicit FakeQuantWithMinMaxArgs(const char* name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();
        this->Attr("min").Float(-6.0f);
        this->Attr("max").Float(6.0f);
        this->Attr("num_bits").Int(8);
        this->Attr("narrow_range").Bool(false);

        OpAICoreConfig aicoreConfig950;
        aicoreConfig950.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(false)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(true)
            .ExtendCfgInfo("opFile.value", "fake_quant_with_min_max_args");
        this->AICore().AddConfig("ascend950", aicoreConfig950);
    }
};
OP_ADD(FakeQuantWithMinMaxArgs);
} // namespace ops
