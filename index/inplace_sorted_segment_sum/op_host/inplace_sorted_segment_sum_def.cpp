/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <vector>

#include "register/op_def_registry.h"

namespace ops {
class InplaceSortedSegmentSum : public OpDef {
public:
    explicit InplaceSortedSegmentSum(const char* name) : OpDef(name)
    {
        const std::vector<ge::DataType> valueTypes{
            ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_BF16, ge::DT_BF16};
        const std::vector<ge::DataType> indexTypes{
            ge::DT_INT32, ge::DT_INT64, ge::DT_INT32, ge::DT_INT64, ge::DT_INT32, ge::DT_INT64};
        const std::vector<ge::Format> formats(valueTypes.size(), ge::FORMAT_ND);
        this->Input("var")
            .ParamType(REQUIRED)
            .DataType(valueTypes)
            .Format(formats)
            .UnknownShapeFormat(formats);
        this->Input("value")
            .ParamType(REQUIRED)
            .DataType(valueTypes)
            .Format(formats)
            .UnknownShapeFormat(formats);
        this->Input("sorted_indices")
            .ParamType(REQUIRED)
            .DataType(indexTypes)
            .Format(formats)
            .UnknownShapeFormat(formats);
        this->Output("var")
            .ParamType(REQUIRED)
            .DataType(valueTypes)
            .Format(formats)
            .UnknownShapeFormat(formats);

        OpAICoreConfig config;
        config.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(true)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false);
        this->AICore().AddConfig("ascend950", config);
    }
};

OP_ADD(InplaceSortedSegmentSum);
} // namespace ops
