/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "register/op_config_registry.h"

namespace ops {

// mc62算子信息库的dtype/format/unknownshapeFormat置空，组合全量由OpSelectFormat下发
REGISTER_OP_AICORE_CONFIG(Conv2DV2, mc62, []() {
    OpAICoreConfig aicoreConfig("mc62");
    aicoreConfig.Input("x")
        .ParamType(REQUIRED)
        .DataType({})
        .Format({})
        .UnknownShapeFormat({});
    aicoreConfig.Input("filter")
        .ParamType(REQUIRED)
        .DataType({})
        .Format({})
        .UnknownShapeFormat({});
    aicoreConfig.Input("bias")
        .ParamType(OPTIONAL)
        .DataType({})
        .Format({})
        .UnknownShapeFormat({});
    aicoreConfig.Input("offset_w")
        .ParamType(OPTIONAL)
        .DataType({})
        .Format({})
        .UnknownShapeFormat({});
    aicoreConfig.Output("y")
        .ParamType(REQUIRED)
        .DataType({})
        .Format({})
        .UnknownShapeFormat({});
    aicoreConfig.DynamicCompileStaticFlag(true)
                .DynamicFormatFlag(true)
                .DynamicRankSupportFlag(true)
                .DynamicShapeSupportFlag(true)
                .NeedCheckSupportFlag(false)
                .PrecisionReduceFlag(true)
                .ExtendCfgInfo("opFile.value", "conv2d_v2")
                .ExtendCfgInfo("opInterface.value", "conv2dv2")
                .ExtendCfgInfo("aclnnSupport.value", "support_aclnn")
                .ExtendCfgInfo("jitCompile.flag", "false");

    return aicoreConfig;
});

} // namespace ops
