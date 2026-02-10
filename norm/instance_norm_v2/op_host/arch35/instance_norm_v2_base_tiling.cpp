/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file instance_norm_v2_base_tiling.cpp
 * \brief InstanceNorm V2 base tiling implementation
 */

#include "instance_norm_v2_tiling.h"
#include "op_util.h"
#include "tiling_base/tiling_templates_registry.h"
#include <graph/utils/type_utils.h>
#include "tiling/platform/platform_ascendc.h"
#include "kernel_tiling/kernel_tiling.h"
#include "log/log.h"
#include <iostream>
#include "op_common/op_host/util/platform_util.h"
#include "register/op_impl_registry.h"

using namespace Ops::Base;
using namespace AscendC;

namespace optiling
{

const gert::Shape g_vec_1_shape = {1};

inline const gert::Shape &EnsureNotScalar(const gert::Shape &in_shape) {
    if (in_shape.IsScalar()) {
        return g_vec_1_shape;
    }
    return in_shape;
}

ge::graphStatus InstanceNormV2TilingBase::GetAndCheckDtypes()
{
    auto xDesc = context_->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, xDesc);
    xDtype_ = xDesc->GetDataType();

    auto gammaDesc = context_->GetInputDesc(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, gammaDesc);
    gammaDtype_ = gammaDesc->GetDataType();

    auto betaDesc = context_->GetInputDesc(2);
    OP_CHECK_NULL_WITH_CONTEXT(context_, betaDesc);
    betaDtype_ = betaDesc->GetDataType();

    auto yDesc = context_->GetOutputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, yDesc);
    yDtype_ = yDesc->GetDataType();

    OP_CHECK_IF(xDtype_ != ge::DT_FLOAT16 && xDtype_ != ge::DT_FLOAT && xDtype_ != ge::DT_BF16,
                    OP_LOGE(context_->GetNodeName(),
                            "Input x dtype is [%s], only support ge::DT_FLOAT16, ge::DT_FLOAT or ge::DT_BF16.",
                            ge::TypeUtils::DataTypeToSerialString(xDtype_).c_str()),
                    return ge::GRAPH_FAILED);

    OP_CHECK_IF(gammaDtype_ != ge::DT_FLOAT16 && gammaDtype_ != ge::DT_FLOAT && gammaDtype_ != ge::DT_BF16,
                    OP_LOGE(context_->GetNodeName(),
                            "Input gamma dtype is [%s], only support ge::DT_FLOAT16, ge::DT_FLOAT or ge::DT_BF16.",
                            ge::TypeUtils::DataTypeToSerialString(gammaDtype_).c_str()),
                    return ge::GRAPH_FAILED);

    OP_CHECK_IF(betaDtype_ != gammaDtype_,
                    OP_LOGE(context_->GetNodeName(),
                            "Gamma dtype [%s] and beta dtype [%s] should be same.",
                            ge::TypeUtils::DataTypeToSerialString(gammaDtype_).c_str(),
                            ge::TypeUtils::DataTypeToSerialString(betaDtype_).c_str()),
                    return ge::GRAPH_FAILED);

    OP_CHECK_IF(yDtype_ != xDtype_,
                    OP_LOGE(context_->GetNodeName(),
                            "Input x dtype [%s] and Output y dtype [%s] should be same.",
                            ge::TypeUtils::DataTypeToSerialString(xDtype_).c_str(),
                            ge::TypeUtils::DataTypeToSerialString(yDtype_).c_str()),
                    return ge::GRAPH_FAILED);

    if (xDtype_ == ge::DT_FLOAT) {
        xDtypeSize_ = FLOAT32_BYTES;
    } else if (xDtype_ == ge::DT_FLOAT16 || xDtype_ == ge::DT_BF16) {
        xDtypeSize_ = FLOAT16_BYTES;
    }

    if (gammaDtype_ == ge::DT_FLOAT) {
        gammaDtypeSize_ = FLOAT32_BYTES;
    } else if (gammaDtype_ == ge::DT_FLOAT16 || gammaDtype_ == ge::DT_BF16) {
        gammaDtypeSize_ = FLOAT16_BYTES;
    }

    if (yDtype_ == ge::DT_FLOAT) {
        yDtypeSize_ = FLOAT32_BYTES;
    } else if (yDtype_ == ge::DT_FLOAT16 || yDtype_ == ge::DT_BF16) {
        yDtypeSize_ = FLOAT16_BYTES;
    }

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InstanceNormV2TilingBase::GetDimsAndCheckShapeValid()
{
    auto xShape = context_->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, xShape);
    auto xStorageShape = EnsureNotScalar(xShape->GetStorageShape());
    xShapeSize_ = xStorageShape.GetDimNum();

    auto yShape = context_->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, yShape);
    auto yStorageShape = EnsureNotScalar(yShape->GetStorageShape());
    int64_t yShapeSize = yStorageShape.GetDimNum();

    OP_CHECK_IF(xShapeSize_ != yShapeSize,
                    OP_LOGE(context_->GetNodeName(),
                            "Input X dim size [%ld] and Output Y dim size [%ld] should be same",
                            xShapeSize_, yShapeSize),
                    return ge::GRAPH_FAILED);

    OP_CHECK_IF(xShapeSize_ > MAX_DIMS,
                    OP_LOGE(context_->GetNodeName(), "Input X dim size [%ld] is larger than 8.", xShapeSize_),
                    return ge::GRAPH_FAILED);
    OP_CHECK_IF(xShapeSize_ == 0,
                    OP_LOGE(context_->GetNodeName(), "Input X dim size is zero, not support empty tensor."),
                    return ge::GRAPH_FAILED);

    xShape_.resize(xShapeSize_);
    for (int i = 0; i < xShapeSize_; i++) {
        OP_CHECK_IF(xStorageShape.GetDim(i) != yStorageShape.GetDim(i),
                    OP_LOGE(context_->GetNodeName(),
                            "Input X dim[%d] is: %ld and Output Y dim[%d] is: %ld, which should be same.",
                            i, xStorageShape.GetDim(i), i, yStorageShape.GetDim(i)),
                    return ge::GRAPH_FAILED);
        OP_CHECK_IF(xStorageShape.GetDim(i) <= 0,
                    OP_LOGE(context_->GetNodeName(), "Not support input X dim[%d]: %ld.", i,
                            xStorageShape.GetDim(i)),
                    return ge::GRAPH_FAILED);
        xShape_[i] = xStorageShape.GetDim(i);
    }

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InstanceNormV2TilingBase::GetShapeAttrsInfo()
{
    OP_CHECK_IF(context_ == nullptr, OP_LOGE("InstanceNormV2TilingBase", "context is nullptr."),
                    return ge::GRAPH_FAILED);

    OP_CHECK_IF(GetAndCheckDtypes() != ge::GRAPH_SUCCESS, ,
                    return ge::GRAPH_FAILED);
    OP_CHECK_IF(GetDimsAndCheckShapeValid() != ge::GRAPH_SUCCESS, ,
                    return ge::GRAPH_FAILED);

    // Get data format
    auto attrs = context_->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context_, attrs);

    // Get epsilon
    const float* epsilon = attrs->GetFloat(0);
    epsilon_ = (epsilon == nullptr) ? 1e-6 : *epsilon;

    // Get data format
    std::string formatStr = "NCHW";
    const char* dataFormat = attrs->GetString(0);
    if (dataFormat != nullptr) {
        formatStr = std::string(dataFormat);
    }

    if (formatStr == "NCHW") {
        dataFormat_ = ge::FORMAT_NCHW;
    } else if (formatStr == "NHWC") {
        dataFormat_ = ge::FORMAT_NHWC;
    } else {
        OP_LOGE(context_->GetNodeName(), "Unsupported data format: %s", formatStr.c_str());
        return ge::GRAPH_FAILED;
    }

    // 合轴 (a1_, r_, a0_)
    if (dataFormat_ == ge::FORMAT_NCHW) {
        // NCHW format: [N, C, H, W]
        // Instance norm reduces over H, W dimensions [2,3]
        a1_ = xShape_[0] * xShape_[1];  // N * C
        r_ = xShape_[2] * xShape_[3];    // H * W
        a0_ = DIM_NUM_ONE;
    } else {
        // NHWC format: [N, H, W, C]
        // Instance norm reduces over H, W dimensions [1,2]
        a1_ = xShape_[0];  // N
        r_ = xShape_[1] * xShape_[2];  // H * W
        a0_ = xShape_[3];  // C
    }

    if (r_ == DIM_NUM_ONE) {
        a0_ = a1_ * a0_;
        a1_ = 1;
    }

    OP_LOGD(context_->GetNodeName(),
            "Input original shape is: (%ld, %ld, %ld, %ld), format: %s, epsilon: %f, fused shape is: (%ld, %ld, %ld)",
            (xShapeSize_ >= 4) ? xShape_[0] : 0,
            (xShapeSize_ >= 4) ? xShape_[1] : 0,
            (xShapeSize_ >= 4) ? xShape_[2] : 0,
            (xShapeSize_ >= 4) ? xShape_[3] : 0,
            (dataFormat_ == ge::FORMAT_NCHW) ? "NCHW" : "NHWC",
            epsilon_,
            a1_, r_, a0_);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InstanceNormV2TilingBase::GetPlatformInfo()
{
    auto compileInfo = reinterpret_cast<const InstanceNormV2CompileInfo*>(context_->GetCompileInfo());
    OP_CHECK_NULL_WITH_CONTEXT(context_, compileInfo);
    blockSize_ = static_cast<uint64_t>(compileInfo->blockSize);
    vlFp32_ = static_cast<uint64_t>(compileInfo->vlFp32);
    vlFp16_ = static_cast<uint64_t>(compileInfo->vlFp16);

    auto platformInfoPtr = context_->GetPlatformInfo();
    if (platformInfoPtr == nullptr) {
        OP_LOGD(context_->GetNodeName(), "Entering into get core num from compile info.");
        aicoreParams_.numBlocks = static_cast<int32_t>(compileInfo->coreNum);
        aicoreParams_.ubSize = static_cast<int64_t>(compileInfo->ubSize);
    } else {
        OP_LOGD(context_->GetNodeName(), "Entering into get core num from platform.");
        auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
        aicoreParams_.numBlocks = static_cast<int64_t>(ascendcPlatform.GetCoreNumAiv());
        uint64_t ubSizeTemp = 0;
        ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSizeTemp);
        aicoreParams_.ubSize = static_cast<int64_t>(ubSizeTemp);
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingPrepareForInstanceNormV2AscendC(gert::TilingParseContext* context)
{
    OP_LOGD(context->GetNodeName(), "TilingPrepareForInstanceNormV2AscendC enter.");

    auto compileInfoPtr = context->GetCompiledInfo<InstanceNormV2CompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfoPtr);

    compileInfoPtr->blockSize = Ops::Base::GetUbBlockSize(context);
    compileInfoPtr->vlFp32 = Ops::Base::GetVRegSize(context) / FLOAT32_BYTES;
    compileInfoPtr->vlFp16 = Ops::Base::GetVRegSize(context) / FLOAT16_BYTES;

    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_IF(platformInfoPtr == nullptr,
                OP_LOGE(context->GetNodeName(), "platformInfoPtr is null"), return ge::GRAPH_FAILED);

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    compileInfoPtr->coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF((compileInfoPtr->coreNum <= 0),
                    OP_LOGE(context->GetNodeName(), "Get core num failed, core num: %u",
                    static_cast<uint32_t>(compileInfoPtr->coreNum)),
                    return ge::GRAPH_FAILED);
    uint64_t ubSizeTemp = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSizeTemp);
    compileInfoPtr->ubSize = static_cast<int64_t>(ubSizeTemp);
    OP_CHECK_IF((compileInfoPtr->ubSize <= 0),
                    OP_LOGE(context->GetNodeName(), "Get ub size failed, ub size: %u",
                    static_cast<uint32_t>(compileInfoPtr->ubSize)),
                    return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingForInstanceNormV2(gert::TilingContext* context)
{
    if (context == nullptr) {
        OP_LOGE("InstanceNormV2TilingBase", "Tiling context is nullptr");
        return ge::GRAPH_FAILED;
    }
    OP_LOGD(context->GetNodeName(), "TilingForInstanceNormV2 enter");
    auto compileInfo = reinterpret_cast<const InstanceNormV2CompileInfo*>(context->GetCompileInfo());
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);
    OP_LOGD(context->GetNodeName(), "InstanceNormV2TilingBase Ascendc enter");
    return TilingRegistry::GetInstance().DoTilingImpl(context);
}

ge::graphStatus TilingPrepareForInstanceNormV2(gert::TilingParseContext* context)
{
    if (context == nullptr) {
        OP_LOGE("TilingPrepareForInstanceNormV2", "Tiling context is nullptr");
        return ge::GRAPH_FAILED;
    }
    OP_LOGD(context->GetNodeName(), "TilingPrepareForInstanceNormV2 enter.");

    auto compileInfoPtr = context->GetCompiledInfo<InstanceNormV2CompileInfo>();
    OP_CHECK_IF(compileInfoPtr == nullptr,
                OP_LOGE(context->GetNodeName(), "compileInfoPtr is null"),
                return ge::GRAPH_FAILED);
    OP_LOGD(context, "TilingPrepareForInstanceNormV2AscendC enter");
    return TilingPrepareForInstanceNormV2AscendC(context);
}

IMPL_OP_OPTILING(InstanceNormV2).Tiling(TilingForInstanceNormV2).TilingParse<InstanceNormV2CompileInfo>(TilingPrepareForInstanceNormV2);

}  // namespace optiling