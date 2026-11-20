/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file group_norm_grad_infershape.cpp
 * \brief
 */
#include "op_common/op_host/util/op_const_def.h"
#include "log/log.h"
#include "register/op_impl_registry.h"
#include "platform/platform_info.h"
#include "platform/platform_infos_def.h"
#include "platform/soc_spec.h"
#include <cstdlib>
#include <string>

using namespace ge;
namespace ops {
static constexpr size_t GROUPNORMGRAD_IDX_IN_DY = 0;
static constexpr size_t GROUPNORMGRAD_IDX_IN_MEAN = 1;
static constexpr size_t GROUPNORMGRAD_IDX_IN_GAMMA = 4;
static constexpr size_t GROUPNORMGRAD_IDX_OUT_DX = 0;
static constexpr size_t GROUPNORMGRAD_IDX_OUT_DGAMMA = 1;
static constexpr size_t GROUPNORMGRAD_IDX_OUT_DBETA = 2;

static ge::graphStatus IsRegbaseArch(bool& isRegbase)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optionalInfo;
    if (fe::PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(platformInfo, optionalInfo) !=
        ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    int32_t npuArch = platformInfo.soc_info.arch_type;
    if (npuArch == -1) {
        // 图编译上下文 soc_info.arch_type 可能为默认值-1，从 ini 数据的 [version] NpuArch 兜底获取
        fe::PlatFormInfos platformInfos;
        fe::OptionalInfos optionalInfos;
        if (fe::PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(platformInfos, optionalInfos) ==
            ge::GRAPH_SUCCESS) {
            std::string npuArchStr;
            if (platformInfos.GetPlatformRes("version", "NpuArch", npuArchStr)) {
                npuArch = static_cast<int32_t>(std::strtol(npuArchStr.c_str(), nullptr, 10));
            }
        }
    }
    isRegbase = (npuArch == static_cast<int32_t>(Ops::Base::DAV_3510) ||
                 npuArch == static_cast<int32_t>(Ops::Base::DAV_9201) ||
                 npuArch == static_cast<int32_t>(Ops::Base::DAV_9202));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GroupNormGradInferShape(gert::InferShapeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do GroupNormGradInferShape");

    // get input shapes
    const gert::Shape* dy_shape = context->GetInputShape(GROUPNORMGRAD_IDX_IN_DY);
    OP_CHECK_NULL_WITH_CONTEXT(context, dy_shape);
    const gert::Shape* gamma_shape = context->GetInputShape(GROUPNORMGRAD_IDX_IN_GAMMA);
    OP_CHECK_NULL_WITH_CONTEXT(context, gamma_shape);
    // get output shapes
    gert::Shape* dx_shape = context->GetOutputShape(GROUPNORMGRAD_IDX_OUT_DX);
    OP_CHECK_NULL_WITH_CONTEXT(context, dx_shape);
    gert::Shape* dgamma_shape = context->GetOutputShape(GROUPNORMGRAD_IDX_OUT_DGAMMA);
    OP_CHECK_NULL_WITH_CONTEXT(context, dgamma_shape);
    gert::Shape* dbeta_shape = context->GetOutputShape(GROUPNORMGRAD_IDX_OUT_DBETA);
    OP_CHECK_NULL_WITH_CONTEXT(context, dbeta_shape);

    *dx_shape = *dy_shape;
    *dgamma_shape = *gamma_shape;
    *dbeta_shape = *gamma_shape;

    OP_LOGD(context->GetNodeName(), "End to do GroupNormGradInferShape");
    return ge::GRAPH_SUCCESS;
}

static graphStatus GroupNormGradInferDtype(gert::InferDataTypeContext* context)
{
    OP_LOGD(context->GetNodeName(), "GroupNormGradInferDtype enter");
    // Get input tout
    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    auto inputDtype = context->GetInputDataType(GROUPNORMGRAD_IDX_IN_DY);
    auto meanDtype = context->GetInputDataType(GROUPNORMGRAD_IDX_IN_MEAN);
    // dx 与 dy/x 保持同 dtype
    context->SetOutputDataType(GROUPNORMGRAD_IDX_OUT_DX, inputDtype);

    bool isRegbaseArch = false;
    if (IsRegbaseArch(isRegbaseArch) != ge::GRAPH_SUCCESS) {
        OP_LOGE(context->GetNodeName(), "GroupNormGrad cannot get platform info.");
        return ge::GRAPH_FAILED;
    }
    bool meanDtypeValid = (meanDtype != ge::DT_UNDEFINED) && (meanDtype != ge::DT_MAX);
    if (isRegbaseArch && meanDtypeValid) {
        context->SetOutputDataType(GROUPNORMGRAD_IDX_OUT_DGAMMA, meanDtype);
        context->SetOutputDataType(GROUPNORMGRAD_IDX_OUT_DBETA, meanDtype);
    } else {
        context->SetOutputDataType(GROUPNORMGRAD_IDX_OUT_DGAMMA, inputDtype);
        context->SetOutputDataType(GROUPNORMGRAD_IDX_OUT_DBETA, inputDtype);
    }

    OP_LOGD(context->GetNodeName(), "GroupNormGradInferDtype end");

    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(GroupNormGrad).InferShape(GroupNormGradInferShape).InferDataType(GroupNormGradInferDtype);
} // namespace ops
