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
 * \file map_index_infershape.cpp
 * \brief
 */

#include "log/log.h"
#include "register/op_impl_registry.h"
#include "platform/platform_info.h"
#include "op_common/op_host/util/op_const_def.h"

using namespace ge;
namespace ops {

static constexpr int64_t X_MAX_LEN_DEFAULT = 400;
static constexpr int64_t X_MAX_LEN_3510 = 24000;
static constexpr int64_t MAX_GEAR_DEFAULT = 100;
static constexpr int64_t MAX_GEAR_3510 = 256;

static bool Is3510Arch(const fe::PlatformInfo& platformInfo)
{
    return platformInfo.soc_info.arch_type == static_cast<int32_t>(Ops::Base::DAV_3510);
}

// 对齐 1.0 的 IsUnKnownShape/IsUnknownRankShape：任一 dim < 0（含 -1 unknown dim 与 -2 unknown rank）
static bool IsLevelIndexUnknown(const gert::Shape* levelIndexShape)
{
    if (levelIndexShape == nullptr || levelIndexShape->GetDimNum() == 0) {
        return false;
    }
    for (size_t i = 0; i < levelIndexShape->GetDimNum(); i++) {
        if (levelIndexShape->GetDim(i) < 0) {
            return true;
        }
    }
    return false;
}

static ge::graphStatus InferShape4MapIndex(gert::InferShapeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do MapIndexInferShape");
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optionalInfo;
    OP_CHECK_IF((fe::PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(platformInfo, optionalInfo) !=
                 ge::GRAPH_SUCCESS),
                OP_LOGE(context->GetNodeName(), "Cannot get platform info!"), return ge::GRAPH_FAILED);
    const bool is3510 = Is3510Arch(platformInfo);
    int64_t maxLen = is3510 ? X_MAX_LEN_3510 : X_MAX_LEN_DEFAULT;
    int64_t maxGear = is3510 ? MAX_GEAR_3510 : MAX_GEAR_DEFAULT;

    const gert::Shape* xShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
    const gert::Shape* dataSeqShape = context->GetInputShape(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, dataSeqShape);
    const gert::Shape* levelIndexShape = context->GetOptionalInputShape(2);

    OP_CHECK_IF(xShape->GetDimNum() != 1,
                OP_LOGE(context->GetNodeName(), "x shape is empty, or shape size is not equal to 1"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(dataSeqShape->GetDimNum() != 1,
                OP_LOGE(context->GetNodeName(), "data_seq shape is empty, or shape size is not equal to 1"),
                return ge::GRAPH_FAILED);

    const int64_t xLength = xShape->GetDim(0);
    const int64_t dataSeqLength = dataSeqShape->GetDim(0);

    if (is3510) {
        OP_CHECK_IF(xLength == 0,
                    OP_LOGE(context->GetNodeName(), "the length of x should not be 0, but it is currently %ld",
                            xLength),
                    return ge::GRAPH_FAILED);
        if (levelIndexShape != nullptr && levelIndexShape->GetDimNum() != 0 &&
            !IsLevelIndexUnknown(levelIndexShape)) {
            const int64_t levelIndexLength = levelIndexShape->GetDim(0);
            OP_CHECK_IF(levelIndexLength != (dataSeqLength / xLength),
                        OP_LOGE(context->GetNodeName(),
                                "the length of level_index must be equal to the length of data_seq divided by "
                                "the length of x"),
                        return ge::GRAPH_FAILED);
        }
    } else {
        OP_CHECK_IF(xLength <= 0,
                    OP_LOGE(context->GetNodeName(),
                            "the length of x should be greater than 0, but it is currently %ld", xLength),
                    return ge::GRAPH_FAILED);
        if (levelIndexShape != nullptr && levelIndexShape->GetDimNum() != 0) {
            const int64_t levelIndexLength = levelIndexShape->GetDim(0);
            OP_CHECK_IF(levelIndexLength != (dataSeqLength / xLength),
                        OP_LOGE(context->GetNodeName(),
                                "the length of level_index must be equal to the length of data_seq divided by "
                                "the length of x"),
                        return ge::GRAPH_FAILED);
        }
    }

    OP_CHECK_IF(xLength > maxLen,
                OP_LOGE(context->GetNodeName(), "the length of x %ld should be less than or equal to %ld", xLength,
                        maxLen),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(dataSeqLength % xLength != 0,
                OP_LOGE(context->GetNodeName(), "the length of data_seq must be multiple of the length of x"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(dataSeqLength / xLength > maxGear,
                OP_LOGE(context->GetNodeName(), "data_seq_length / x_length should be less than or equal to %ld",
                        maxGear),
                return ge::GRAPH_FAILED);

    gert::Shape* outputShape = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, outputShape);
    outputShape->SetDimNum(0);
    OP_LOGD(context->GetNodeName(), "End to do MapIndexInferShape");
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType4MapIndex(gert::InferDataTypeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do MapIndexInferDataType");
    context->SetOutputDataType(0, ge::DT_INT32);
    OP_LOGD(context->GetNodeName(), "End to do MapIndexInferDataType");
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(MapIndex).InferShape(InferShape4MapIndex).InferDataType(InferDataType4MapIndex);
} // namespace ops
