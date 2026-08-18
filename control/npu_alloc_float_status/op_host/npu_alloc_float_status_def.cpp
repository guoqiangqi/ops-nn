/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file npu_alloc_float_status_def.cpp
 * \brief NPUAllocFloatStatus operator definition: no input, 1 float32 output of shape (8,)
 */

#include "register/op_def_registry.h"

namespace ops {
class NPUAllocFloatStatus : public OpDef {
public:
    explicit NPUAllocFloatStatus(const char* name) : OpDef(name)
    {
        // 算子无输入，仅1个输出（SE §6.2 REG_OP: OUTPUT(data, TensorType({DT_FLOAT}))）
        this->Output("data")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT}) // 固定 float32（SE §5.3）
            .Format({ge::FORMAT_ND})  // ND 格式（SE §5.3）
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();

        OpAICoreConfig aicoreConfig;
        aicoreConfig
            .DynamicCompileStaticFlag(true) // 启用 DTYPE_ 宏自动实例化
            .DynamicFormatFlag(false)
            .DynamicRankSupportFlag(false) // 输出 shape 固定，不支持动态 rank
            .DynamicShapeSupportFlag(true) // 仓库惯例：需为true才能通过opc info生成
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(true)
            .ExtendCfgInfo("opFile.value",
                           "npu_alloc_float_status_apt"); // 对应 kernel 入口文件名
        this->AICore().AddConfig("ascend950", aicoreConfig);
    }
};
OP_ADD(NPUAllocFloatStatus);
} // namespace ops
