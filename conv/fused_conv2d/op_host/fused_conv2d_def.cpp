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
 * \file fused_conv2d_def.cpp
 * \brief operator registration for the fused conv1+conv2 operator
 *
 * Every tensor is declared ND and the kernel reads the raw buffer. That is
 * deliberate: the kernel's img2col wants the feature map already in NC1HWC0
 * and the weights already in (c1, kh, kw, c0) K-order, so declaring NCHW here
 * would invite CANN to insert a transform that undoes the layout the kernel
 * requires. ND says "these are the bytes, do not touch them", and the expected
 * layouts are documented per input below.
 *
 * Layouts, for a caller:
 *   x        [C1*Hi*Wi, C0] fp16  -- NC1HWC0 flattened, C1 = Cin/16
 *   filter1  [Cout, K]      fp16  -- K = C1*kh*kw*C0, K-major (c1, kh, kw, c0)
 *   bias1    [Cout]         fp32
 *   filter2  [Cout, K]      fp16  -- same K-order as filter1
 *   bias2    [Cout]         fp32
 *   y        [Ho*Wo, Cout]  fp32  -- M-major, i.e. NHWC with N = 1
 */

#include "register/op_def_registry.h"

namespace ops {
class FusedConv2D : public OpDef {
public:
    explicit FusedConv2D(const char* name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("filter1")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("bias1")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("filter2")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("bias2")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        OpAICoreConfig aicoreConfig;
        aicoreConfig.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(true)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(true)
            .ExtendCfgInfo("opFile.value", "fused_conv2d")
            .ExtendCfgInfo("opInterface.value", "fused_conv2d")
            .ExtendCfgInfo("jitCompile.flag", "false");

        this->AICore().AddConfig("ascend950", aicoreConfig);
    }
};

OP_ADD(FusedConv2D);
} // namespace ops
