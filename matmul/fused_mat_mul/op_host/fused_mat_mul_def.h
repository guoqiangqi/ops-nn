/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

#include <vector>
#include "register/op_def_registry.h"

namespace ops {
template <typename T>
inline void SetFusedMatMulNdParams(T& config)
{
    const std::vector<ge::DataType> types = {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_BF16, ge::DT_BF16, ge::DT_FLOAT};
    const std::vector<ge::DataType> biasTypes = {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT};
    const std::vector<ge::Format> formats(types.size(), ge::FORMAT_ND);
    config.Input("x1").ParamType(REQUIRED).DataType(types).Format(formats).UnknownShapeFormat(formats);
    config.Input("x2").ParamType(REQUIRED).DataType(types).Format(formats).UnknownShapeFormat(formats);
    config.Input("bias").ParamType(OPTIONAL).DataType(biasTypes).Format(formats).UnknownShapeFormat(formats);
    config.Input("x3").ParamType(OPTIONAL).DataType(types).Format(formats).UnknownShapeFormat(formats);
    config.Output("y").ParamType(REQUIRED).DataType(types).Format(formats).UnknownShapeFormat(formats);
}

inline void SetFusedMatMulCommonConfig(OpDef& op, OpAICoreConfig& aicConfig)
{
    op.Attr("transpose_x1").AttrType(OPTIONAL).Bool(false);
    op.Attr("transpose_x2").AttrType(OPTIONAL).Bool(false);
    op.Attr("enable_hf32").AttrType(OPTIONAL).Bool(false);
    op.Attr("fused_op_type").AttrType(OPTIONAL).String("");
    op.Attr("inner_precise").AttrType(OPTIONAL).Int(1);
    op.Attr("alpha").AttrType(OPTIONAL).Float(1.0f);
    op.Attr("beta").AttrType(OPTIONAL).Float(1.0f);

    aicConfig.DynamicCompileStaticFlag(true)
        .DynamicFormatFlag(true)
        .DynamicRankSupportFlag(true)
        .DynamicShapeSupportFlag(true)
        .NeedCheckSupportFlag(false)
        .PrecisionReduceFlag(true);
}
} // namespace ops
