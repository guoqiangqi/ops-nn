/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under CANN Open Software License Agreement Version 2.0.
 */
/*! \file max_pool3d_def.cpp
 *  \brief Framework definition for MaxPool3D.
 */

#include "register/op_def_registry.h"

namespace ops {
class MaxPool3d : public OpDef {
public:
    explicit MaxPool3d(const char *name) : OpDef(name)
    {
        const std::vector<ge::DataType> dataTypes = {
            ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16};
        const std::vector<ge::Format> formats = {
            ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND};

        this->Input("x")
            .ParamType(REQUIRED)
            .DataType(dataTypes)
            .Format(formats)
            .UnknownShapeFormat(formats)
            .AutoContiguous();
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType(dataTypes)
            .Format(formats)
            .UnknownShapeFormat(formats)
            .AutoContiguous();

        this->Attr("ksize").AttrType(REQUIRED).ListInt();
        this->Attr("strides").AttrType(REQUIRED).ListInt();
        this->Attr("padding").AttrType(REQUIRED).String();
        this->Attr("pads").AttrType(OPTIONAL).ListInt({0, 0, 0, 0, 0, 0});
        this->Attr("dilation").AttrType(OPTIONAL).ListInt({1, 1, 1, 1, 1});
        this->Attr("ceil_mode").AttrType(OPTIONAL).Int(0);
        this->Attr("data_format").AttrType(OPTIONAL).String("NDHWC");

        OpAICoreConfig config;
        config.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(false)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(true)
            .ExtendCfgInfo("opFile.value", "max_pool3d");
        this->AICore().AddConfig("ascend910b", config);
    }
};

OP_ADD(MaxPool3d);
}  // namespace ops
