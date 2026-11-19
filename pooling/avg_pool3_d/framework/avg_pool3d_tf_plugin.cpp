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
 * \file avg_pool3d_tf_plugin.cpp
 * \brief
 */
#include <string>
#include <vector>

#include "register/register.h"
#include "framework/plugin_util.h"
#include "error_util.h"
#include "log/log.h"

extern "C" {
typedef int32_t rtError_t;
static const int32_t RT_ERROR_NONE = 0;
rtError_t rtGetSocVersion(char* version, const uint32_t maxLen);
}

namespace domi {
static bool IsRegBasePlatform()
{
    char socVersion[256] = {0};
    if (rtGetSocVersion(socVersion, sizeof(socVersion)) != RT_ERROR_NONE) {
        OP_LOGE("AvgPool3D", "Get soc version failed, fallback to all-zero pads.");
        return false;
    }
    const std::string socStr(socVersion);
    return socStr.find("Ascend950") != std::string::npos || socStr.find("Ascend350") != std::string::npos ||
           socStr.find("Ascend960DT") != std::string::npos || socStr.find("Ascend960PR") != std::string::npos ||
           socStr.find("Ascend5162") != std::string::npos || socStr.find("MC62") != std::string::npos;
}

// Replace ge ParseParams fuction to process graph conv2d node attrs
static Status ParseParamsAvgPool3D(const ge::Operator& op_src, ge::Operator& op)
{
    ge::AscendString op_name;
    OP_LOGE_IF(op_src.GetName(op_name) != ge::GRAPH_SUCCESS, FAILED, "", "failed to get op_name");

    // Convert original tf graph avg_pool3d attrs to GE graph attrs
    if (AutoMappingByOpFn(op_src, op) != SUCCESS) {
        OP_LOGE(GetOpName(op).c_str(), "AutoMappingFn failed.");
        return FAILED;
    }

    // Escape GE require attr [pads] check here
    std::vector<int32_t> padList = {0, 0, 0, 0, 0, 0};
    std::string padding;
    if (op.GetAttr("padding", padding) == ge::GRAPH_SUCCESS && padding == "SAME" && IsRegBasePlatform()) {
        padList.assign(padList.size(), -1);
    }
    (void)op.SetAttr("pads", padList);
    (void)op.SetAttr("count_include_pad", false);
    return SUCCESS;
}

REGISTER_CUSTOM_OP("AvgPool3D")
    .FrameworkType(TENSORFLOW)
    .OriginOpType("AvgPool3D")
    .ParseParamsByOperatorFn(ParseParamsAvgPool3D)
    .ImplyType(ImplyType::TVM);
} // namespace domi
