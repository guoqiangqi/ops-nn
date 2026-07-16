/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 *
 * Host-side operator definition for MuonBmmScaleAdd.
 */
#include "register/op_def_registry.h"

namespace ops {

class MuonBmmScaleAdd : public OpDef {
public:
    explicit MuonBmmScaleAdd(const char* name) : OpDef(name)
    {
        this->Input("x1")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("x2")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("bias")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();

        this->Attr("alpha").AttrType(REQUIRED).Float(1.0F);
        this->Attr("beta").AttrType(REQUIRED).Float(1.0F);
        this->Attr("has_beta").AttrType(REQUIRED).Bool(false);

        OpAICoreConfig aiCoreConfig;
        aiCoreConfig.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(false)
            .DynamicRankSupportFlag(false)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(false);
        this->AICore().AddConfig("ascend950", aiCoreConfig);
    }
};

OP_ADD(MuonBmmScaleAdd);

} // namespace ops
