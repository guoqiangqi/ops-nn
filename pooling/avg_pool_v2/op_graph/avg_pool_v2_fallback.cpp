/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstring>
#include <vector>

#include "op_fallback.h"

#ifdef __cplusplus
extern "C" {
#endif

namespace fallback {

using namespace ge;
using namespace gert;

constexpr size_t X_INDEX = 0;
constexpr size_t Y_INDEX = 0;

constexpr size_t ATTR_KSIZE = 0;
constexpr size_t ATTR_STRIDES = 1;
constexpr size_t ATTR_PADDING_MODE = 2;
constexpr size_t ATTR_PADS = 3;
constexpr size_t ATTR_DATA_FORMAT = 4;
constexpr size_t ATTR_GLOBAL_POOLING = 5;
constexpr size_t ATTR_CEIL_MODE = 6;
constexpr size_t ATTR_EXCLUSIVE = 7;
constexpr size_t ATTR_DIVISOR_OVERRIDE = 8;

using _aclCreateIntArray = aclIntArray* (*)(const int64_t* value, uint64_t size);
using _aclDestroyIntArray = aclnnStatus (*)(const aclIntArray* array);

static graphStatus AvgPoolV2HostExecuteFunc(OpExecuteContext* host_api_ctx)
{
    OP_CHECK_IF(host_api_ctx == nullptr, OP_LOGE(host_api_ctx->GetNodeName(), "host_api_ctx is null"), return GRAPH_FAILED);
    OP_LOGD(host_api_ctx->GetNodeName(), "Enter AvgPoolV2 fallback.");

    auto x = host_api_ctx->GetInputTensor(X_INDEX);
    OP_CHECK_IF(x == nullptr, OP_LOGE(host_api_ctx->GetNodeName(), "x is null"), return GRAPH_FAILED);

    auto y = host_api_ctx->GetOutputTensor(Y_INDEX);
    OP_CHECK_IF(y == nullptr, OP_LOGE(host_api_ctx->GetNodeName(), "y is null"), return GRAPH_FAILED);

    auto attrs = host_api_ctx->GetAttrs();
    OP_CHECK_IF(attrs == nullptr, OP_LOGE(host_api_ctx->GetNodeName(), "attrs is null"), return GRAPH_FAILED);

    // data_format 是可选属性（缺省 NCHW），只支持 NCHW/NHWC（与 TBE 校验一致）
    const char* dataFormat = attrs->GetStr(ATTR_DATA_FORMAT);
    const bool isNchw = (dataFormat == nullptr) || (strcmp(dataFormat, "NHWC") != 0);
    if (dataFormat != nullptr && strcmp(dataFormat, "NCHW") != 0 && strcmp(dataFormat, "NHWC") != 0) {
        OP_LOGE(host_api_ctx->GetNodeName(), "unsupported data_format: %s", dataFormat);
        return GRAPH_FAILED;
    }
    const size_t hDim = isNchw ? 2 : 1;
    const size_t wDim = isNchw ? 3 : 2;

    // ksize: TBE 要求严格 4 元素（[N, C, H, W] 或 [N, H, W, C]），按 data_format 提取 [kH, kW]
    const auto* ksizeAttr = attrs->GetListInt(ATTR_KSIZE);
    OP_CHECK_IF(ksizeAttr == nullptr, OP_LOGE(host_api_ctx->GetNodeName(), "ksize is null"), return GRAPH_FAILED);
    OP_CHECK_IF(ksizeAttr->GetSize() != 4, OP_LOGE(host_api_ctx->GetNodeName(), "invalid ksize size: %zu",
                                                   ksizeAttr->GetSize()),
                return GRAPH_FAILED);
    const std::vector<int64_t> ksize = {ksizeAttr->GetData()[hDim], ksizeAttr->GetData()[wDim]};

    // strides: TBE 要求严格 4 元素，按 data_format 提取 [sH, sW]
    const auto* stridesAttr = attrs->GetListInt(ATTR_STRIDES);
    OP_CHECK_IF(stridesAttr == nullptr, OP_LOGE(host_api_ctx->GetNodeName(), "strides is null"), return GRAPH_FAILED);
    OP_CHECK_IF(stridesAttr->GetSize() != 4, OP_LOGE(host_api_ctx->GetNodeName(), "invalid strides size: %zu",
                                                     stridesAttr->GetSize()),
                return GRAPH_FAILED);
    const std::vector<int64_t> strides = {stridesAttr->GetData()[hDim], stridesAttr->GetData()[wDim]};

    const auto inputShape = x->GetStorageShape();
    const int64_t inputH = inputShape.GetDim(hDim);
    const int64_t inputW = inputShape.GetDim(wDim);

    // 与 910B TBE 行为一致：不支持 global_pooling，为 true 时直接失败
    const bool* globalPooling = attrs->GetAttrPointer<bool>(ATTR_GLOBAL_POOLING);
    OP_CHECK_IF(globalPooling == nullptr, OP_LOGE(host_api_ctx->GetNodeName(), "global_pooling is null"),
                return GRAPH_FAILED);
    OP_CHECK_IF(*globalPooling, OP_LOGE(host_api_ctx->GetNodeName(), "Don't support global_pooling!"),
                return GRAPH_FAILED);

    // aclnnAvgPool2d 的 paddings 采用对称 [padH, padW] 形式（padH 作用于上下，padW 作用于左右）
    std::vector<int64_t> pads = {0, 0};
    const char* paddingMode = attrs->GetStr(ATTR_PADDING_MODE);
    if (paddingMode != nullptr && strcmp(paddingMode, "SAME") == 0) {
        // SAME 模式：根据输出尺寸推导对称 pad
        const auto outShape = y->GetStorageShape();
        const int64_t outH = outShape.GetDim(hDim);
        const int64_t outW = outShape.GetDim(wDim);
        const int64_t hPadNeed =
            ((outH - 1) * strides[0] + ksize[0] - inputH > 0) ? (outH - 1) * strides[0] + ksize[0] - inputH : 0;
        const int64_t wPadNeed =
            ((outW - 1) * strides[1] + ksize[1] - inputW > 0) ? (outW - 1) * strides[1] + ksize[1] - inputW : 0;
        // aclnn 只支持对称 pad，奇数 pad 无法表达（TBE 会把余数补到一侧），直接失败
        OP_CHECK_IF((hPadNeed % 2 != 0) || (wPadNeed % 2 != 0),
                    OP_LOGE(host_api_ctx->GetNodeName(), "SAME mode requires even pad, hPadNeed: %ld, wPadNeed: %ld",
                            hPadNeed, wPadNeed),
                    return GRAPH_FAILED);
        pads = {hPadNeed / 2, wPadNeed / 2};
    } else if (paddingMode == nullptr || strcmp(paddingMode, "CALCULATED") == 0) {
        // CALCULATED 模式：pads 属性为 [top, bottom, left, right]，TBE 要求 4 元素，取对称部分 [top, left]
        const auto* padsAttr = attrs->GetListInt(ATTR_PADS);
        OP_CHECK_IF(padsAttr == nullptr, OP_LOGE(host_api_ctx->GetNodeName(), "pads is null"), return GRAPH_FAILED);
        OP_CHECK_IF(padsAttr->GetSize() != 4, OP_LOGE(host_api_ctx->GetNodeName(), "invalid pads size: %zu",
                                                      padsAttr->GetSize()),
                    return GRAPH_FAILED);
        // aclnn 只支持对称 pad，非对称 pad（bottom≠top 或 right≠left）无法表达，直接失败
        OP_CHECK_IF((padsAttr->GetData()[0] != padsAttr->GetData()[1]) ||
                        (padsAttr->GetData()[2] != padsAttr->GetData()[3]),
                    OP_LOGE(host_api_ctx->GetNodeName(),
                            "CALCULATED mode requires symmetric pads, pads: [%ld, %ld, %ld, %ld]",
                            padsAttr->GetData()[0], padsAttr->GetData()[1], padsAttr->GetData()[2],
                            padsAttr->GetData()[3]),
                    return GRAPH_FAILED);
        pads = {padsAttr->GetData()[0], padsAttr->GetData()[2]};
    }
    // VALID 模式：pads 保持 {0, 0}

    const bool* ceilMode = attrs->GetAttrPointer<bool>(ATTR_CEIL_MODE);
    OP_CHECK_IF(ceilMode == nullptr, OP_LOGE(host_api_ctx->GetNodeName(), "ceil_mode is null"), return GRAPH_FAILED);

    // exclusive 为 true 表示忽略 padding 区域，对应 countIncludePad = false
    const bool* exclusive = attrs->GetAttrPointer<bool>(ATTR_EXCLUSIVE);
    OP_CHECK_IF(exclusive == nullptr, OP_LOGE(host_api_ctx->GetNodeName(), "exclusive is null"), return GRAPH_FAILED);
    const bool countIncludePad = !(*exclusive);

    const int64_t* divisorOverride = attrs->GetInt(ATTR_DIVISOR_OVERRIDE);
    OP_CHECK_IF(divisorOverride == nullptr, OP_LOGE(host_api_ctx->GetNodeName(), "divisor_override is null"),
                return GRAPH_FAILED);

    // cubeMathType = 0：保持输入数据类型参与计算
    const int8_t cubeMathType = 0;

    // 将 int64 向量转换为 aclnn 所需的 aclIntArray
    static const auto aclCreateIntArray = GET_OP_API_FUNC(aclCreateIntArray);
    OP_CHECK_IF(aclCreateIntArray == nullptr, OP_LOGE(host_api_ctx->GetNodeName(), "aclCreateIntArray not found"),
                return GRAPH_FAILED);
    aclIntArray* kernelSize = aclCreateIntArray(ksize.data(), ksize.size());
    OP_CHECK_IF(kernelSize == nullptr, OP_LOGE(host_api_ctx->GetNodeName(), "kernelSize is null"), return GRAPH_FAILED);
    aclIntArray* stride = aclCreateIntArray(strides.data(), strides.size());
    OP_CHECK_IF(stride == nullptr, OP_LOGE(host_api_ctx->GetNodeName(), "stride is null"), return GRAPH_FAILED);
    aclIntArray* padding = aclCreateIntArray(pads.data(), pads.size());
    OP_CHECK_IF(padding == nullptr, OP_LOGE(host_api_ctx->GetNodeName(), "padding is null"), return GRAPH_FAILED);

    // execute opapi
    auto apiRet = EXEC_OPAPI_CMD(aclnnAvgPool2d, x, kernelSize, stride, padding, *ceilMode,
                                              countIncludePad, *divisorOverride, cubeMathType, y);
    static const auto aclDestroyIntArray = GET_OP_API_FUNC(aclDestroyIntArray);
    if (aclDestroyIntArray != nullptr) {
        aclDestroyIntArray(kernelSize);
        aclDestroyIntArray(stride);
        aclDestroyIntArray(padding);
    }
    OP_CHECK_IF(apiRet != GRAPH_SUCCESS, OP_LOGE(host_api_ctx->GetNodeName(), "apiRet failed:%d", apiRet),
                return GRAPH_FAILED);

    OP_LOGD(host_api_ctx->GetNodeName(), "End AvgPoolV2 fallback.");
    return GRAPH_SUCCESS;
}

IMPL_OP(AvgPoolV2).OpExecuteFunc(AvgPoolV2HostExecuteFunc);

} // namespace fallback

#ifdef __cplusplus
}
#endif
