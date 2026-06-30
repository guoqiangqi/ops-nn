/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "exe_graph/runtime/runtime_attrs.h"
#include "tiling/platform/platform_ascendc.h"
#include "../../op_kernel/arch35/renorm_tiling_data.h"
#include "../../op_kernel/arch35/renorm_tiling_key.h"

#include <cmath>
#include <set>

namespace optiling {

using Ops::Base::CeilDiv;
using Ops::Base::FloorDiv;
using Ops::Base::FloorAlign;
using Ops::Base::GetUbBlockSize;

constexpr size_t WS_SYS_SIZE = 0U;
constexpr int64_t BUFFER_NUM = 2;  // dataBuf + workBuf
constexpr int64_t MIN_UB_ALIGN = 32;  // 32 字节对齐

// normMode 常量
constexpr int32_t NORM_MODE_P_POSITIVE = 0;
constexpr int32_t NORM_MODE_P_ZERO = 1;
constexpr int32_t NORM_MODE_P_INF = 2;
constexpr int32_t NORM_MODE_MAXNORM_ZERO = 3;

static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum)
{
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum == 0, OP_LOGE(context, "coreNum is 0"), return ge::GRAPH_FAILED);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize == 0, OP_LOGE(context, "ubSize is 0"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetShapeAttrsInfo(
    gert::TilingContext* context, int64_t& totalElements, int64_t& dimPositive,
    int64_t& sliceCount, int64_t& blockSize, int64_t& numBlocks, ge::DataType& dataType)
{
    auto inputShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);
    auto storageShape = inputShape->GetStorageShape();
    int64_t dimNum = static_cast<int64_t>(storageShape.GetDimNum());
    OP_CHECK_IF(dimNum < 2, OP_LOGE(context, "Renorm: dim num must be >= 2, got %lld", dimNum),
        return ge::GRAPH_FAILED);

    totalElements = storageShape.GetShapeSize();
    OP_CHECK_IF(totalElements <= 0, OP_LOGE(context, "Renorm: totalElements must be > 0"),
        return ge::GRAPH_FAILED);

    // 获取 attrs: p (float), dim (int64_t), maxnorm (float)
    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const float* pPtr = attrs->GetAttrPointer<float>(0);
    const int64_t* dimPtr = attrs->GetAttrPointer<int64_t>(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, pPtr);
    OP_CHECK_NULL_WITH_CONTEXT(context, dimPtr);

    int64_t dim = *dimPtr;
    // 归一化 dim（负值 → 正值）
    if (dim < 0) {
        dim += dimNum;
    }
    OP_CHECK_IF(dim < 0 || dim >= dimNum,
        OP_LOGE(context, "Renorm: dim out of range, dim=%lld, dimNum=%lld", dim, dimNum),
        return ge::GRAPH_FAILED);
    dimPositive = dim;

    sliceCount = storageShape.GetDim(dim);
    OP_CHECK_IF(sliceCount <= 0, OP_LOGE(context, "Renorm: sliceCount must be > 0"),
        return ge::GRAPH_FAILED);

    // blockSize = prod(shape[dim+1:])
    blockSize = 1;
    for (int64_t i = dim + 1; i < dimNum; ++i) {
        blockSize *= storageShape.GetDim(i);
    }

    // numBlocks = prod(shape[:dim])
    numBlocks = 1;
    for (int64_t i = 0; i < dim; ++i) {
        numBlocks *= storageShape.GetDim(i);
    }

    // 校验 totalElements == sliceCount * blockSize * numBlocks
    OP_CHECK_IF(totalElements != sliceCount * blockSize * numBlocks,
        OP_LOGE(context, "Renorm: shape mismatch, totalElements=%lld, expected=%lld",
            totalElements, sliceCount * blockSize * numBlocks),
        return ge::GRAPH_FAILED);

    // 获取 dtype
    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    dataType = inputDesc->GetDataType();

    const std::set<ge::DataType> supportedDtype = {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16};
    if (supportedDtype.count(dataType) == 0) {
        OP_LOGE(context, "Renorm: unsupported dtype");
        return ge::GRAPH_FAILED;
    }

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetScalarParams(
    gert::TilingContext* context, float& p, float& maxNorm, int32_t& normMode)
{
    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const float* pPtr = attrs->GetAttrPointer<float>(0);
    const float* maxnormPtr = attrs->GetAttrPointer<float>(2);
    OP_CHECK_NULL_WITH_CONTEXT(context, pPtr);
    OP_CHECK_NULL_WITH_CONTEXT(context, maxnormPtr);

    p = *pPtr;
    maxNorm = *maxnormPtr;

    OP_CHECK_IF(p < 0.0f, OP_LOGE(context, "Renorm: p must be >= 0, got %f", p),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(maxNorm < 0.0f, OP_LOGE(context, "Renorm: maxNorm must be >= 0, got %f", maxNorm),
        return ge::GRAPH_FAILED);

    // 确定 normMode
    if (maxNorm == 0.0f) {
        normMode = NORM_MODE_MAXNORM_ZERO;
    } else if (p == 0.0f) {
        normMode = NORM_MODE_P_ZERO;
    } else if (std::isinf(p)) {
        normMode = NORM_MODE_P_INF;
    } else {
        normMode = NORM_MODE_P_POSITIVE;
    }

    return ge::GRAPH_SUCCESS;
}

static float GetEpsByDtype(ge::DataType dataType)
{
    switch (dataType) {
        case ge::DT_FLOAT:
            return 1e-12f;
        case ge::DT_FLOAT16:
            return 1e-7f;
        case ge::DT_BF16:
            return 1e-5f;
        default:
            return 1e-12f;
    }
}

static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
{
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = WS_SYS_SIZE;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus RenormTilingFunc(gert::TilingContext* context)
{
    uint64_t ubSize;
    int64_t coreNum;
    OP_CHECK_IF(GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetPlatformInfo error"), return ge::GRAPH_FAILED);

    int64_t totalElements;
    int64_t dimPositive;
    int64_t sliceCount;
    int64_t blockSize;
    int64_t numBlocks;
    ge::DataType dataType;
    OP_CHECK_IF(GetShapeAttrsInfo(context, totalElements, dimPositive,
        sliceCount, blockSize, numBlocks, dataType) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetShapeAttrsInfo error"), return ge::GRAPH_FAILED);

    float p;
    float maxNorm;
    int32_t normMode;
    OP_CHECK_IF(GetScalarParams(context, p, maxNorm, normMode) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetScalarParams error"), return ge::GRAPH_FAILED);

    OP_CHECK_IF(GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetWorkspaceSize error"), return ge::GRAPH_FAILED);

    RenormTilingData* tiling = context->GetTilingData<RenormTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_IF(memset_s(tiling, sizeof(RenormTilingData), 0, sizeof(RenormTilingData)) != EOK,
        OP_LOGE(context, "set tiling data error"), return ge::GRAPH_FAILED);

    // 填充 tiling 数据
    tiling->totalElements = totalElements;
    tiling->dim = dimPositive;
    tiling->sliceCount = sliceCount;
    tiling->blockSize = blockSize;
    tiling->numBlocks = numBlocks;
    tiling->p = p;
    tiling->maxNorm = maxNorm;
    tiling->eps = GetEpsByDtype(dataType);
    tiling->normMode = normMode;

    // 多核切分：沿 dim 轴切分
    int64_t usedCoreNum = std::min(sliceCount, coreNum);
    if (usedCoreNum <= 0) {
        usedCoreNum = 1;
    }
    tiling->slicesPerCore = CeilDiv(sliceCount, usedCoreNum);
    usedCoreNum = CeilDiv(sliceCount, tiling->slicesPerCore);
    context->SetBlockDim(usedCoreNum);

    // 计算 tileLength（chunk 大小）
    int64_t typeSize = ge::GetSizeByDataType(dataType);
    int64_t ubBlockSize = GetUbBlockSize(context);
    if (typeSize <= 0 || ubBlockSize <= 0) {
        OP_LOGE(context, "Renorm: invalid typeSize=%lld or ubBlockSize=%lld",
            static_cast<long long>(typeSize), static_cast<long long>(ubBlockSize));
        return ge::GRAPH_FAILED;
    }

    // Buffer 规划：dataBuf(typeSize) + workBuf(fp32=4) + maskBuf(1) + zerosBuf(4) + onesBuf(4) + reduceBuf(32) + scaleBuf(32)
    // tileLength * (typeSize + 4 + 1 + 4 + 4) + 32 + 32 <= ubSize
    int64_t overhead = 64;  // reduceBuf + scaleBuf
    int64_t availableUb = static_cast<int64_t>(ubSize) - overhead;
    int64_t bytesPerElement = typeSize + 4 + 1 + 4 + 4;  // dataBuf + workBuf + maskBuf + zerosBuf + onesBuf
    int64_t tileLength = availableUb / bytesPerElement;
    tileLength = FloorAlign(tileLength, ubBlockSize);
    if (tileLength <= 0) {
        OP_LOGE(context, "Renorm: invalid tileLength=%lld, ubSize=%u, typeSize=%lld",
            static_cast<long long>(tileLength), ubSize, static_cast<long long>(typeSize));
        return ge::GRAPH_FAILED;
    }
    // tileLength 不超过 blockSize（一个连续段的大小）
    if (tileLength > blockSize && blockSize > 0) {
        tileLength = FloorAlign(blockSize, ubBlockSize);
        if (tileLength <= 0) {
            tileLength = blockSize;  // blockSize 小于对齐要求，直接用 blockSize
        }
    }
    tiling->tileLength = tileLength;

    // 设置 APT 模板参数
    uint32_t dType = static_cast<uint32_t>(dataType);
    ASCENDC_TPL_SEL_PARAM(context, dType);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForRenorm([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct RenormCompileInfo {};

IMPL_OP_OPTILING(Renorm).Tiling(RenormTilingFunc).TilingParse<RenormCompileInfo>(TilingParseForRenorm);

} // namespace optiling
