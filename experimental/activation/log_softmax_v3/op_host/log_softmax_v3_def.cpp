/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND,
 * either express or implied, including but not limited to non-infringement, merchantability,
 * or fitness for a particular purpose.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file log_softmax_v3_def.cpp
 * \brief LogSoftmaxV3 op definition (host)
 */

#include "register/op_def_registry.h"

namespace ops {
class LogSoftmaxV3 : public OpDef {
public:
    explicit LogSoftmaxV3(const char *name) : OpDef(name)
    {
        this->Input("logits")
            .ParamType(REQUIRED)
            .DataType({ ge::DT_FLOAT16, ge::DT_FLOAT /*, ge::DT_BF16*/ })
            .Format({ ge::FORMAT_ND, ge::FORMAT_ND /*, ge::FORMAT_ND*/ })
            .UnknownShapeFormat({ ge::FORMAT_ND, ge::FORMAT_ND /*, ge::FORMAT_ND*/ })
            .AutoContiguous();

        this->Output("logsoftmax")
            .ParamType(REQUIRED)
            .DataType({ ge::DT_FLOAT16, ge::DT_FLOAT /*, ge::DT_BF16*/ })
            .Format({ ge::FORMAT_ND, ge::FORMAT_ND /*, ge::FORMAT_ND*/ })
            .UnknownShapeFormat({ ge::FORMAT_ND, ge::FORMAT_ND /*, ge::FORMAT_ND*/ })
            .AutoContiguous();

        // ✅ 对齐 aclnnLogSoftmax 的接口：用 dim，而不是 axes(listint)
        // 默认 -1：最后一维
        this->Attr("dim")
            .AttrType(OPTIONAL)
            .Int(-1);

        this->AICore().AddConfig("ascend910b");
    }
};

OP_ADD(LogSoftmaxV3);
} // namespace ops
