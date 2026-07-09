/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "register/op_def_registry.h"
#include "../../../common/inc/aicpu/aicpu_op_def.h"

namespace ops {
class ScatterElements : public OpDef {
public:
    explicit ScatterElements(const char* name) : OpDef(name)
    {
        const std::vector<ge::DataType> data_types = {ge::DT_FLOAT16, ge::DT_BF16,      ge::DT_FLOAT,     ge::DT_DOUBLE,
                                                      ge::DT_INT8,    ge::DT_INT16,     ge::DT_INT32,     ge::DT_INT64,
                                                      ge::DT_UINT8,   ge::DT_UINT16,    ge::DT_UINT32,    ge::DT_UINT64,
                                                      ge::DT_BOOL,    ge::DT_COMPLEX64, ge::DT_COMPLEX128};
        this->Input("data").ParamType(REQUIRED).DataType(data_types);
        // [PERF] 仅注册 int64 索引：使 int32 索引回退 stock CANN 9.0.0 的 AICPU ScatterElements
        // （其 int32 路径比本仓朴素 kernel 快约 2x）。配合 L2 把 int64 索引 Cast 成 int32（空间偏移
        // <2^31 位安全），MaxUnpool3d 的大张量 scatter 全部命中 stock 的快 int32 路径、反超 int64
        // baseline（stock int32 比 int64 快 1.2~2.2x）。本 custom int64 kernel 实际被旁路——注册它
        // 仅为满足构建（merge_aicpu_json 需 ≥1 个已注册 dtype）；小张量仍走本仓 AICORE ScatterElementsV2。
        this->Input("indices").ParamType(REQUIRED).DataType({ge::DT_INT64});
        this->Input("updates").ParamType(REQUIRED).DataType(data_types);
        this->Output("y").ParamType(REQUIRED).DataType(data_types);

        ApplyNnAicpuDefaultCfg(*this);
    }
};

OP_ADD(ScatterElements);
} // namespace ops
