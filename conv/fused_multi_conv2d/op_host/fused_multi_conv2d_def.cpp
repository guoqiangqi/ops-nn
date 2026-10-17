/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// Two serial convolutions. Auxiliary lists retain two instances, including placeholders.
// x/y use NCHW; filters preserve logical origin shape and use FRACTAL_Z storage.
#include "register/op_def_registry.h"

namespace ops {
class FusedMultiConv2d : public OpDef {
public:
    explicit FusedMultiConv2d(const char* name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_INT8, ge::DT_INT8, ge::DT_FLOAT16})
            .Format({ge::FORMAT_NCHW, ge::FORMAT_NCHW, ge::FORMAT_NCHW, ge::FORMAT_NCHW})
            .UnknownShapeFormat({ge::FORMAT_NCHW, ge::FORMAT_NCHW, ge::FORMAT_NCHW, ge::FORMAT_NCHW});
        this->Input("filters")
            .ParamType(DYNAMIC)
            .DataType({ge::DT_FLOAT16, ge::DT_INT8, ge::DT_INT8, ge::DT_INT8})
            .Format({ge::FORMAT_FRACTAL_Z, ge::FORMAT_FRACTAL_Z, ge::FORMAT_FRACTAL_Z, ge::FORMAT_FRACTAL_Z})
            .UnknownShapeFormat({ge::FORMAT_FRACTAL_Z, ge::FORMAT_FRACTAL_Z, ge::FORMAT_FRACTAL_Z, ge::FORMAT_FRACTAL_Z});
        this->Input("bias")
            .ParamType(DYNAMIC)
            .DataType({ge::DT_FLOAT16, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("scale")
            .ParamType(DYNAMIC)
            .DataType({ge::DT_UINT64, ge::DT_UINT64, ge::DT_UINT64, ge::DT_UINT64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("relu_weight")
            .ParamType(DYNAMIC)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_INT8, ge::DT_FLOAT16, ge::DT_FLOAT16})
            .Format({ge::FORMAT_NCHW, ge::FORMAT_NCHW, ge::FORMAT_NCHW, ge::FORMAT_NCHW})
            .UnknownShapeFormat({ge::FORMAT_NCHW, ge::FORMAT_NCHW, ge::FORMAT_NCHW, ge::FORMAT_NCHW});
        // Required attributes precede optional attributes. Keep attrs.h in this order.
        this->Attr("bias_mask").AttrType(REQUIRED).ListBool();
        this->Attr("dtype").AttrType(OPTIONAL).Int(-1);
        // [H1,W1,H2,W2]; each convolution currently requires H == W.
        this->Attr("strides").AttrType(OPTIONAL).ListInt({1, 1, 1, 1});
        // [top1,bottom1,left1,right1,top2,bottom2,left2,right2]; symmetric per axis.
        this->Attr("pads").AttrType(OPTIONAL).ListInt({0, 0, 0, 0, 0, 0, 0, 0});
        this->Attr("dilations").AttrType(OPTIONAL).ListInt({1, 1, 1, 1, 1, 1, 1, 1});
        this->Attr("groups").AttrType(OPTIONAL).ListInt({1, 1});
        // Per-layer enum mappings are defined in fused_multi_conv2d_attrs.h; only [0,0] is supported.
        this->Attr("data_format").AttrType(OPTIONAL).ListInt({0, 0});
        this->Attr("offset_x").AttrType(OPTIONAL).ListInt({0, 0});
        this->Attr("round_mode").AttrType(OPTIONAL).ListInt({0, 0});
        this->Attr("pad_mode").AttrType(OPTIONAL).ListInt({0, 0});
        this->Attr("enable_hf32").AttrType(OPTIONAL).ListBool({false, false});
        // Hardware ReluMode: only NO_RELU (0) and NORMAL_RELU (1) are implemented.
        this->Attr("enable_relu").AttrType(OPTIONAL).ListInt({1, 1});
        // fixed_shift_value is registered privately by the inference implementation.
        OpAICoreConfig aicoreConfig;
        aicoreConfig.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(true)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(true)
            .ExtendCfgInfo("opFile.value", "fused_multi_conv2d")
            .ExtendCfgInfo("opInterface.value", "fused_multi_conv2d")
            .ExtendCfgInfo("jitCompile.flag", "false");

        // mc62 only. 该 kernel 为 AIC_ONLY；Dn2Nz、MMAD 和 Fixpipe 均在 Cube
        // 流水完成。dav-510r2 的相关 MMAD 形态都以 int32 L0C 为目的地。
        this->AICore().AddConfig("mc62", aicoreConfig);
    }
};

OP_ADD(FusedMultiConv2d);
} // namespace ops
