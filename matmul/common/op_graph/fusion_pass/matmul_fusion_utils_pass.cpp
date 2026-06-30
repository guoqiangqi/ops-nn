/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "matmul_fusion_utils_pass.h"

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

#include "common/inc/error_util.h"
#include "graph/operator.h"

using namespace ge;
using namespace fe;

namespace ops {
namespace {

constexpr int64_t kX1InputIdx = 0;
constexpr int64_t kX2InputIdx = 1;

bool CopyAscendStringAttr(const GNode& matchedNode, GNode& v3Node, const char* attrName, const std::string& passName)
{
    AscendString attrValue;
    if (matchedNode.GetAttr(attrName, attrValue) == GRAPH_SUCCESS) {
        if (v3Node.SetAttr(attrName, attrValue) != GRAPH_SUCCESS) {
            OPS_LOG_E(passName.c_str(), "Set %s failed.", attrName);
            return false;
        }
    }
    return true;
}

} // namespace

bool IsSupportL12BtBf16(const PlatformInfo& platformInfo)
{
    auto iter = platformInfo.ai_core_intrinsic_dtype_map.find("Intrinsic_data_move_l12bt");
    if (iter == platformInfo.ai_core_intrinsic_dtype_map.end()) {
        return false;
    }
    return std::find(iter->second.begin(), iter->second.end(), "bf16") != iter->second.end();
}

bool CheckInputDtype(const GNode& nodeMatmul)
{
    TensorDesc x1Desc;
    TensorDesc x2Desc;
    nodeMatmul.GetInputDesc(kX1InputIdx, x1Desc);
    nodeMatmul.GetInputDesc(kX2InputIdx, x2Desc);
    DataType x1Dtype = x1Desc.GetDataType();
    DataType x2Dtype = x2Desc.GetDataType();
    const std::vector<DataType> allowedDtypes = {DT_FLOAT16, DT_FLOAT, DT_BF16, DT_INT8};
    return std::find(allowedDtypes.begin(), allowedDtypes.end(), x1Dtype) != allowedDtypes.end() &&
           std::find(allowedDtypes.begin(), allowedDtypes.end(), x2Dtype) != allowedDtypes.end();
}

bool CopyOtherAttrs(const GNode& matchedNode, GNode& v3Node, const std::string& passName)
{
    int64_t opImplModeEnum = 0;
    if (matchedNode.GetAttr("_op_impl_mode_enum", opImplModeEnum) == GRAPH_SUCCESS) {
        if (v3Node.SetAttr("_op_impl_mode_enum", opImplModeEnum) != GRAPH_SUCCESS) {
            OPS_LOG_E(passName.c_str(), "Set _op_impl_mode_enum failed.");
            return false;
        }
    }

    if (!CopyAscendStringAttr(matchedNode, v3Node, "_user_stream_label", passName)) {
        return false;
    }
    if (!CopyAscendStringAttr(matchedNode, v3Node, "_user_stream_priority", passName)) {
        return false;
    }
    if (!CopyAscendStringAttr(matchedNode, v3Node, "_super_kernel_scope", passName)) {
        return false;
    }
    if (!CopyAscendStringAttr(matchedNode, v3Node, "_super_kernel_options", passName)) {
        return false;
    }
    if (!CopyAscendStringAttr(matchedNode, v3Node, "_op_aicore_num", passName)) {
        return false;
    }
    if (!CopyAscendStringAttr(matchedNode, v3Node, "_op_vectorcore_num", passName)) {
        return false;
    }

    return true;
}

} // namespace ops
