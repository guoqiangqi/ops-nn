/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "lp_norm_reduce_proto.h"
#include "graph/utils/type_utils.h"
#include "op_common/log/log.h"

namespace ge {
// Check declarations before inference replaces output descriptors. Shape and
// attribute inference are provided by the Runtime 2.0 callbacks.
IMPLEMT_VERIFIER(LpNormReduce, VerifyLpNormReduce)
{
    const auto x = op.GetInputDesc("x");
    const auto y = op.GetOutputDesc("y");
    const std::string nodeName = op.GetName();
    if (x.GetDataType() != DT_FLOAT16 && x.GetDataType() != DT_FLOAT && x.GetDataType() != DT_BF16) {
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(nodeName.c_str(), "x", TypeUtils::DataTypeToSerialString(x.GetDataType()),
                                              "x must use float16, float32 or bfloat16");
        return GRAPH_FAILED;
    }
    // FORMAT_RESERVED means the graph has not selected a format yet. The
    // selected storage format must be ND before kernel compilation.
    if (x.GetFormat() != FORMAT_ND && x.GetFormat() != FORMAT_RESERVED) {
        OP_LOGE_FOR_INVALID_FORMAT_WITH_REASON(nodeName.c_str(), "x", TypeUtils::FormatToSerialString(x.GetFormat()),
                                               "x must use ND format once the graph selects a format");
        return GRAPH_FAILED;
    }
    if (y.GetDataType() != DT_UNDEFINED && y.GetDataType() != x.GetDataType()) {
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(nodeName.c_str(), "y", TypeUtils::DataTypeToSerialString(y.GetDataType()),
                                              "declared y dtype must match x dtype");
        return GRAPH_FAILED;
    }
    return GRAPH_SUCCESS;
}
VERIFY_FUNC_REG(LpNormReduce, VerifyLpNormReduce);
} // namespace ge
