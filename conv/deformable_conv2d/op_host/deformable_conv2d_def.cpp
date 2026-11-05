/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file deformable_conv2d.cpp
 * \brief
 */
#include "register/op_def_registry.h"

namespace ops {
class DeformableConv2d : public OpDef {
public:
    explicit DeformableConv2d(const char* name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("weight")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("offset")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("bias")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});

        this->Output("out")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Output("deform_out")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});

        this->Attr("kernel_size").AttrType(REQUIRED).ListInt();
        this->Attr("stride").AttrType(REQUIRED).ListInt();
        this->Attr("padding").AttrType(REQUIRED).ListInt();
        this->Attr("dilation").AttrType(OPTIONAL).ListInt({1, 1, 1, 1});
        this->Attr("groups").AttrType(OPTIONAL).Int(1);
        this->Attr("deformable_groups").AttrType(OPTIONAL).Int(1);
        this->Attr("modulated").AttrType(OPTIONAL).Bool(true);
        this->AICore().AddConfig("ascend910b");
        this->AICore().AddConfig("ascend910_93");
    }
};
OP_ADD(DeformableConv2d);

// dtype and format pairs for the graph-interface DeformableConv2D, declared per SoC on the
// AICore config below: the legacy surface (dtype float16/float independent of the per-input
// format set) is encoded as the full cross product, the same style as DepthwiseConv2D.
static const std::vector<ge::DataType> dfmHwDtypes = {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_BF16,
                                                      ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_BF16};
static const std::vector<ge::DataType> dfmBiasDtypes = {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_BF16,
                                                        ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_BF16};
static const std::vector<ge::Format> dfmXFormats = {ge::FORMAT_NCHW, ge::FORMAT_NCHW, ge::FORMAT_NCHW,
                                                    ge::FORMAT_NHWC, ge::FORMAT_NHWC, ge::FORMAT_NHWC};
static const std::vector<ge::Format> dfmFilterFormats = {ge::FORMAT_NCHW, ge::FORMAT_NCHW, ge::FORMAT_NCHW,
                                                         ge::FORMAT_HWCN, ge::FORMAT_HWCN, ge::FORMAT_HWCN};
static const std::vector<ge::Format> dfmNdFormats = {ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
                                                     ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND};

class DeformableConv2D : public OpDef {
public:
    explicit DeformableConv2D(const char* name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_MAX})
            .Format({ge::FORMAT_END})
            .UnknownShapeFormat({ge::FORMAT_END});
        this->Input("filter")
            .ParamType(REQUIRED)
            .DataType({ge::DT_MAX})
            .Format({ge::FORMAT_END})
            .UnknownShapeFormat({ge::FORMAT_END});
        this->Input("offsets")
            .ParamType(REQUIRED)
            .DataType({ge::DT_MAX})
            .Format({ge::FORMAT_END})
            .UnknownShapeFormat({ge::FORMAT_END});
        this->Input("bias")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_MAX})
            .Format({ge::FORMAT_END})
            .UnknownShapeFormat({ge::FORMAT_END});
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_MAX})
            .Format({ge::FORMAT_END})
            .UnknownShapeFormat({ge::FORMAT_END});

        this->Attr("strides").AttrType(REQUIRED).ListInt();
        this->Attr("pads").AttrType(REQUIRED).ListInt();
        this->Attr("dilations").AttrType(OPTIONAL).ListInt({1, 1, 1, 1});
        this->Attr("groups").AttrType(OPTIONAL).Int(1);
        this->Attr("data_format").AttrType(OPTIONAL).String("NHWC");
        this->Attr("deformable_groups").AttrType(OPTIONAL).Int(1);
        this->Attr("modulated").AttrType(OPTIONAL).Bool(true);

        OpAICoreConfig aicoreConfig;
        aicoreConfig.DynamicCompileStaticFlag(true)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .PrecisionReduceFlag(true);
        SetAscendConfig(aicoreConfig, "ascend950");
        this->AICore().AddConfig("ascend350", aicoreConfig);
    }

private:
    void SetAscendConfig(OpAICoreConfig& aicoreConfig, const char* version)
    {
        aicoreConfig.Input("x")
            .ParamType(REQUIRED)
            .DataType(dfmHwDtypes)
            .Format(dfmXFormats)
            .UnknownShapeFormat(dfmXFormats);
        aicoreConfig.Input("filter")
            .ParamType(REQUIRED)
            .DataType(dfmHwDtypes)
            .Format(dfmFilterFormats)
            .UnknownShapeFormat(dfmFilterFormats);
        aicoreConfig.Input("offsets")
            .ParamType(REQUIRED)
            .DataType(dfmHwDtypes)
            .Format(dfmXFormats)
            .UnknownShapeFormat(dfmXFormats);
        aicoreConfig.Input("bias")
            .ParamType(OPTIONAL)
            .DataType(dfmBiasDtypes)
            .Format(dfmNdFormats)
            .UnknownShapeFormat(dfmNdFormats);
        aicoreConfig.Output("y")
            .ParamType(REQUIRED)
            .DataType(dfmHwDtypes)
            .Format(dfmXFormats)
            .UnknownShapeFormat(dfmXFormats);

        this->AICore().AddConfig(version, aicoreConfig);
    }
};

OP_ADD(DeformableConv2D);

} // namespace ops
