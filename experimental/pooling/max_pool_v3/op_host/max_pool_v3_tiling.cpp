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
 * \file max_pool_v3_tiling.cpp
 * \brief max_pool_v3 tiling implementation
 */

#include "log/log.h"
#include "util/math_util.h"
#include "util/platform_util.h"
#include "op_host/tiling_util.h"
#include "op_host/tiling_templates_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "register/op_impl_registry.h"
#include "max_pool_v3/op_kernel/max_pool_v3_tiling_data.h"
#include "max_pool_v3/op_kernel/max_pool_v3_tiling_key.h"
#include "max_pool_v3_util.h"

namespace optiling {

struct MaxPoolV3CompileInfo {};

// Compute per-core distribution for output elements.
static inline uint64_t ComputeCoreDistribution(
    uint64_t totalElements, uint64_t coreNum, uint64_t tileDataNum,
    MaxPoolV3TilingData* tiling)
{
    uint64_t usedCoreNum = (coreNum < totalElements) ? coreNum : totalElements;
    if (usedCoreNum < 1) { usedCoreNum = 1; }
    uint64_t formerNum = totalElements % usedCoreNum;
    uint64_t formerLength = (totalElements + usedCoreNum - 1) / usedCoreNum;
    uint64_t tailLength = totalElements / usedCoreNum;
    uint64_t bigCoreDataNum = formerLength;
    uint64_t smallCoreDataNum = tailLength;
    uint64_t smallTileNum = smallCoreDataNum / tileDataNum;
    uint64_t finalSmallTileNum = (smallCoreDataNum % tileDataNum == 0) ? smallTileNum : smallTileNum + 1;
    uint64_t smallTailDataNum = smallCoreDataNum - tileDataNum * smallTileNum;
    smallTailDataNum = (smallTailDataNum == 0) ? tileDataNum : smallTailDataNum;
    uint64_t bigTileNum = bigCoreDataNum / tileDataNum;
    uint64_t finalBigTileNum = (bigCoreDataNum % tileDataNum == 0) ? bigTileNum : bigTileNum + 1;
    uint64_t bigTailDataNum = bigCoreDataNum - tileDataNum * bigTileNum;
    bigTailDataNum = (bigTailDataNum == 0) ? tileDataNum : bigTailDataNum;
    tiling->smallCoreDataNum = static_cast<uint32_t>(smallCoreDataNum);
    tiling->bigCoreDataNum = static_cast<uint32_t>(bigCoreDataNum);
    tiling->tileDataNum = static_cast<uint32_t>(tileDataNum);
    tiling->smallTailDataNum = static_cast<uint32_t>(smallTailDataNum);
    tiling->bigTailDataNum = static_cast<uint32_t>(bigTailDataNum);
    tiling->finalSmallTileNum = static_cast<uint32_t>(finalSmallTileNum);
    tiling->finalBigTileNum = static_cast<uint32_t>(finalBigTileNum);
    tiling->tailBlockNum = static_cast<uint32_t>(formerNum);
    return usedCoreNum;
}

static inline void PopulateTilingFields(
    MaxPoolV3TilingData* tiling, int64_t n, int64_t c, int64_t hIn, int64_t wIn,
    int64_t hOut, int64_t wOut, int64_t kH, int64_t kW, int64_t sH, int64_t sW,
    int64_t padT, int64_t padL)
{
    tiling->n = static_cast<uint32_t>(n);
    tiling->c = static_cast<uint32_t>(c);
    tiling->hIn = static_cast<uint32_t>(hIn);
    tiling->wIn = static_cast<uint32_t>(wIn);
    tiling->hOut = static_cast<uint32_t>(hOut);
    tiling->wOut = static_cast<uint32_t>(wOut);
    tiling->kH = static_cast<uint32_t>(kH);
    tiling->kW = static_cast<uint32_t>(kW);
    tiling->sH = static_cast<uint32_t>(sH);
    tiling->sW = static_cast<uint32_t>(sW);
    tiling->padT = static_cast<uint32_t>(padT);
    tiling->padL = static_cast<uint32_t>(padL);
    tiling->inHW = static_cast<uint32_t>(hIn * wIn);
    tiling->outHW = static_cast<uint32_t>(hOut * wOut);
}

static constexpr int64_t UNKNOWN_DIM_VALUE = -1LL;
static constexpr size_t INDEX_KSIZE = 0;
static constexpr size_t INDEX_STRIDES = 1;
static constexpr size_t INDEX_PADS = 2;
static constexpr size_t INDEX_CEIL_MODE = 3;
static constexpr size_t PAD_TOP = 0;
static constexpr size_t PAD_BOTTOM = 1;
static constexpr size_t PAD_LEFT = 2;
static constexpr size_t PAD_RIGHT = 3;

static ge::graphStatus MaxPoolV3TilingFunc(gert::TilingContext* context)
{
    uint64_t blockSize = Ops::Base::GetUbBlockSize(context);
    OP_CHECK_IF(blockSize == 0, OP_LOGE(context, "blockSize is 0"), return ge::GRAPH_FAILED);

    MaxPoolV3TilingData* tiling = context->GetTilingData<MaxPoolV3TilingData>();
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    uint64_t ubSize = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    auto coreNum = ascendcPlatform.GetCoreNum();
    auto socVersion = ascendcPlatform.GetSocVersion();

    // BF16 only supported on 910B / 310B
    if (socVersion != platform_ascendc::SocVersion::ASCEND910B &&
        socVersion != platform_ascendc::SocVersion::ASCEND310B &&
        context->GetInputDesc(0)->GetDataType() == ge::DT_BF16) {
        OP_LOGE(context, "BF16 not supported on this SoC version.");
        return ge::GRAPH_FAILED;
    }

    // Get input shape and type
    auto inputShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);
    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    ge::DataType dataType = inputDesc->GetDataType();
    uint32_t typeLength = 0;
    ge::TypeUtils::GetDataTypeLength(dataType, typeLength);

    // Parse input shape (4D NCHW) via StorageShape -> Shape -> GetDim
    auto originShape = inputShape->GetOriginShape();
    int64_t n = originShape.GetDim(0);
    int64_t c = originShape.GetDim(1);
    int64_t hIn = originShape.GetDim(2);
    int64_t wIn = originShape.GetDim(3);

    // Parse attributes
    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);

    auto ksizeAttr = attrs->GetAttrPointer<gert::ContinuousVector>(INDEX_KSIZE);
    OP_CHECK_NULL_WITH_CONTEXT(context, ksizeAttr);
    auto ksizeData = static_cast<const int64_t*>(ksizeAttr->GetData());

    auto stridesAttr = attrs->GetAttrPointer<gert::ContinuousVector>(INDEX_STRIDES);
    OP_CHECK_NULL_WITH_CONTEXT(context, stridesAttr);
    auto stridesData = static_cast<const int64_t*>(stridesAttr->GetData());

    auto padsAttr = attrs->GetAttrPointer<gert::ContinuousVector>(INDEX_PADS);
    OP_CHECK_NULL_WITH_CONTEXT(context, padsAttr);
    auto padsData = static_cast<const int64_t*>(padsAttr->GetData());

    auto ceilModeAttr = attrs->GetAttrPointer<bool>(INDEX_CEIL_MODE);
    bool ceilMode = (ceilModeAttr != nullptr) ? *ceilModeAttr : false;

    // NCHW layout: h_dim=2, w_dim=3
    int64_t kH = ksizeData[2];
    int64_t kW = ksizeData[3];
    int64_t sH = stridesData[2];
    int64_t sW = stridesData[3];
    int64_t padT = padsData[PAD_TOP];
    int64_t padB = padsData[PAD_BOTTOM];
    int64_t padL = padsData[PAD_LEFT];
    int64_t padR = padsData[PAD_RIGHT];

    // Validate ksize and strides spatial dims > 0 (fixes Issue #2: prevents
    // negative -> uint64_t overflow in windowElements computation below)
    if (!ValidateSpatialDims(ksizeData, stridesData, 2, 3, "MaxPoolV3", "")) {
        return ge::GRAPH_FAILED;
    }

    // Compute output spatial dimensions
    int64_t hOut = CalculateUpdateDim(kH, padT, padB, sH, ceilMode, hIn);
    int64_t wOut = CalculateUpdateDim(kW, padL, padR, sW, ceilMode, wIn);

    // Validate output dimensions
    if (hOut == UNKNOWN_DIM_VALUE || wOut == UNKNOWN_DIM_VALUE ||
        n == UNKNOWN_DIM_VALUE || c == UNKNOWN_DIM_VALUE) {
        OP_LOGE(context, "Dynamic shape not fully resolved.");
        return ge::GRAPH_FAILED;
    }
    if (hOut <= 0 || wOut <= 0) {
        OP_LOGE(context, "Invalid output dimensions: hOut=%ld, wOut=%ld", hOut, wOut);
        return ge::GRAPH_FAILED;
    }

    // Total output elements
    uint64_t totalElements = static_cast<uint64_t>(n) * c * hOut * wOut;
    OP_CHECK_IF(totalElements == 0, OP_LOGE(context, "totalElements is 0"), return ge::GRAPH_FAILED);

    // For max pooling, tileDataNum = 1 (one output element per tile)
    // The window buffer (kH * kW) is sized separately in the kernel
    uint64_t windowElements = static_cast<uint64_t>(kH) * kW;
    uint64_t tileDataNum = 1;

    // Check if window fits in UB
    uint64_t ubDataNumber = (dataType == ge::DT_FLOAT) ? 2 : 4;
    uint64_t tileBlockNum = (ubSize / blockSize / MAX_POOL_V3_BUFFER_NUM) / ubDataNumber;
    uint64_t maxUbElements = (tileBlockNum * blockSize) / typeLength;
    OP_CHECK_IF(windowElements > maxUbElements,
                OP_LOGE(context, "Kernel window too large for UB: %lu > %lu", windowElements, maxUbElements),
                return ge::GRAPH_FAILED);

    // Pooling tiling: distribute output ELEMENTS directly across cores
    uint64_t usedCoreNum = ComputeCoreDistribution(totalElements, coreNum, tileDataNum, tiling);
    PopulateTilingFields(tiling, n, c, hIn, wIn, hOut, wOut, kH, kW, sH, sW, padT, padL);

    context->SetBlockDim(usedCoreNum);
    context->SetTilingKey(GET_TPL_TILING_KEY(TPL_SCH_MODE_0));
    uint32_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = sysWorkspaceSize;

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForMaxPoolV3([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(MaxPoolV3).Tiling(MaxPoolV3TilingFunc).TilingParse<MaxPoolV3CompileInfo>(TilingParseForMaxPoolV3);
} // namespace optiling
