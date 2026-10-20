/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file conv2d_demo_def.cpp
 * \brief Conv2DDemo: a minimal teaching operator that shows the complete AscendC conv2d
 *        pipeline (fmap/weight GM->L1 by dn2nz, im2col L1->L0A by LoadData3D, Mmad, Fixpipe).
 *        Only the fp16/NCHW shape on ascend950 is supported.
 */

#include <cstring>
#include "register/op_def_registry.h"

namespace ops {
class Conv2DDemo : public OpDef {
public:
    explicit Conv2DDemo(const char *name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_NCHW})
            .UnknownShapeFormat({ge::FORMAT_NCHW});
        this->Input("filter")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_NCHW})
            .UnknownShapeFormat({ge::FORMAT_NCHW});
        this->Input("bias")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_NCHW})
            .UnknownShapeFormat({ge::FORMAT_NCHW});
        this->Attr("strides").AttrType(REQUIRED).ListInt();
        this->Attr("pads").AttrType(OPTIONAL).ListInt({0, 0, 0, 0});
        this->Attr("dilations").AttrType(OPTIONAL).ListInt({1, 1, 1, 1});
        OpAICoreConfig aicoreConfig;
        aicoreConfig.DynamicCompileStaticFlag(true)
                    .DynamicFormatFlag(true)
                    .DynamicRankSupportFlag(true)
                    .DynamicShapeSupportFlag(true)
                    .NeedCheckSupportFlag(false)
                    .PrecisionReduceFlag(true)
                    .ExtendCfgInfo("opFile.value", "conv2d_demo")
                    .ExtendCfgInfo("opInterface.value", "Conv2dDemo")
                    .ExtendCfgInfo("jitCompile.flag", "false");
        this->AICore().AddConfig("ascend950", aicoreConfig);
    }
};
OP_ADD(Conv2DDemo);
} // namespace ops
