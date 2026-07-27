/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "dualmatmuladd_tiling.h"
#include "dualmatmuladd_tiling_key.h"
#include "error_util.h"
#include <cmath>

namespace {
static constexpr uint32_t INDEX_X = 0;
static constexpr uint32_t INDEX_W_HIGH = 1;
static constexpr uint32_t INDEX_W_LOW = 2;
static constexpr uint32_t INDEX_Y = 0;
static constexpr uint32_t INDEX_ATTR_W_LOW_SCALE = 0;
static constexpr uint32_t INDEX_ATTR_TRANS_X = 1;
static constexpr uint32_t INDEX_ATTR_TRANS_W = 2;
static constexpr uint32_t INDEX_ATTR_Y_DTYPE = 3;
static constexpr int32_t Y_DTYPE_FP32 = 0;
static constexpr uint64_t DATA_SIZE_BF16 = 2UL;
static constexpr uint64_t DATA_SIZE_FP32 = 4UL;
static constexpr uint64_t DB_SIZE = 2UL;
static constexpr uint64_t BASIC_BLOCK_SIZE_16 = 16UL;

static uint64_t CeilDiv(uint64_t a, uint64_t b) { return (a + b - 1) / b; }
static uint64_t Align(uint64_t a, uint64_t b) { return CeilDiv(a, b) * b; }
static uint64_t FloorAlign(uint64_t a, uint64_t b) { return (a / b) * b; }
} // namespace

namespace optiling {
namespace dual_matmul_add {

bool DualMatmulAddTiling::IsCapable()
{
    // 当前仅有一个模板
    return true;
}

ge::graphStatus DualMatmulAddTiling::GetPlatformInfo()
{
    auto platformInfo = context_->GetPlatformInfo();
    OP_TILING_CHECK(platformInfo == nullptr, CUBE_INNER_ERR_REPORT(context_->GetNodeName(), "platformInfo is null"),
                    return ge::GRAPH_FAILED);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    auto socVersion = ascendcPlatform.GetSocVersion();
    OP_TILING_CHECK(socVersion != platform_ascendc::SocVersion::ASCEND950,
                    CUBE_INNER_ERR_REPORT(context_->GetNodeName(),
                                          "DualMatmulAdd only supports Ascend950, current socVersion is %d",
                                          static_cast<int32_t>(socVersion)),
                    return ge::GRAPH_FAILED);
    aicNum_ = ascendcPlatform.GetCoreNumAic();
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L1, l1Size_);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_A, l0aSize_);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_B, l0bSize_);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_C, l0cSize_);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize_);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus DualMatmulAddTiling::GetShapeAttrsInfo()
{
    ge::DataType dtypeX = context_->GetInputDesc(INDEX_X)->GetDataType();
    ge::DataType dtypeWHigh = context_->GetInputDesc(INDEX_W_HIGH)->GetDataType();
    ge::DataType dtypeWLow = context_->GetInputDesc(INDEX_W_LOW)->GetDataType();
    ge::DataType dtypeY = context_->GetOutputDesc(INDEX_Y)->GetDataType();

    auto attrs = context_->GetAttrs();
    OP_TILING_CHECK(attrs == nullptr, CUBE_INNER_ERR_REPORT(context_->GetNodeName(), "attrs is null"),
                    return ge::GRAPH_FAILED);
    const int32_t* yDtypePtr = attrs->GetAttrPointer<int32_t>(INDEX_ATTR_Y_DTYPE);
    yDtype_ = (yDtypePtr != nullptr) ? *yDtypePtr : Y_DTYPE_FP32;
    OP_TILING_CHECK(yDtype_ != Y_DTYPE_FP32,
                    CUBE_INNER_ERR_REPORT(context_->GetNodeName(), "y_dtype only supports 0 (FP32), got %d", yDtype_),
                    return ge::GRAPH_FAILED);

    ge::DataType expectedOutDtype = ge::DT_FLOAT;
    OP_TILING_CHECK(
        dtypeX != ge::DT_BF16 || dtypeWHigh != ge::DT_BF16 || dtypeWLow != ge::DT_BF16 || dtypeY != expectedOutDtype,
        CUBE_INNER_ERR_REPORT(context_->GetNodeName(),
                              "DualMatmulAdd only supports BF16 input and FP32 output, "
                              "got x=%d, w_high=%d, w_low=%d, y=%d",
                              static_cast<int32_t>(dtypeX), static_cast<int32_t>(dtypeWHigh),
                              static_cast<int32_t>(dtypeWLow), static_cast<int32_t>(dtypeY)),
        return ge::GRAPH_FAILED);

    auto formatX = ge::GetPrimaryFormat(context_->GetInputDesc(INDEX_X)->GetStorageFormat());
    auto formatWHigh = ge::GetPrimaryFormat(context_->GetInputDesc(INDEX_W_HIGH)->GetStorageFormat());
    auto formatWLow = ge::GetPrimaryFormat(context_->GetInputDesc(INDEX_W_LOW)->GetStorageFormat());
    auto formatY = ge::GetPrimaryFormat(context_->GetOutputDesc(INDEX_Y)->GetStorageFormat());
    OP_TILING_CHECK(formatX != ge::FORMAT_ND || formatWHigh != ge::FORMAT_ND || formatWLow != ge::FORMAT_ND ||
                        formatY != ge::FORMAT_ND,
                    CUBE_INNER_ERR_REPORT(context_->GetNodeName(),
                                          "DualMatmulAdd only supports ND format, got x=%d, w_high=%d, w_low=%d, y=%d",
                                          static_cast<int32_t>(formatX), static_cast<int32_t>(formatWHigh),
                                          static_cast<int32_t>(formatWLow), static_cast<int32_t>(formatY)),
                    return ge::GRAPH_FAILED);

    scale_ = *(attrs->GetAttrPointer<float>(INDEX_ATTR_W_LOW_SCALE));
    constexpr float EXPECTED_SCALE = 0.00390625f;
    OP_TILING_CHECK(
        std::fabs(scale_ - EXPECTED_SCALE) > 1e-7f,
        CUBE_INNER_ERR_REPORT(context_->GetNodeName(), "w_low_scale only supports 1/256 (0.00390625), got %f", scale_),
        return ge::GRAPH_FAILED);
    const bool* transXPtr = attrs->GetAttrPointer<bool>(INDEX_ATTR_TRANS_X);
    transX_ = (transXPtr != nullptr) ? *transXPtr : false;
    const bool* transWPtr = attrs->GetAttrPointer<bool>(INDEX_ATTR_TRANS_W);
    transW_ = (transWPtr != nullptr) ? *transWPtr : false;

    auto xShape = context_->GetInputShape(INDEX_X)->GetOriginShape();
    auto wHighShape = context_->GetInputShape(INDEX_W_HIGH)->GetOriginShape();
    auto wLowShape = context_->GetInputShape(INDEX_W_LOW)->GetOriginShape();

    // 校验输入全部2D
    OP_TILING_CHECK(xShape.GetDimNum() != 2 || wHighShape.GetDimNum() != 2 || wLowShape.GetDimNum() != 2,
                    CUBE_INNER_ERR_REPORT(context_->GetNodeName(), "all inputs must be 2D"), return ge::GRAPH_FAILED);

    m_ = transX_ ? static_cast<uint64_t>(xShape.GetDim(1)) : static_cast<uint64_t>(xShape.GetDim(0));
    k_ = transX_ ? static_cast<uint64_t>(xShape.GetDim(0)) : static_cast<uint64_t>(xShape.GetDim(1));
    uint64_t wHighK = transW_ ? static_cast<uint64_t>(wHighShape.GetDim(1)) :
                                static_cast<uint64_t>(wHighShape.GetDim(0));
    n_ = transW_ ? static_cast<uint64_t>(wHighShape.GetDim(0)) : static_cast<uint64_t>(wHighShape.GetDim(1));
    uint64_t wLowK = transW_ ? static_cast<uint64_t>(wLowShape.GetDim(1)) : static_cast<uint64_t>(wLowShape.GetDim(0));
    uint64_t wLowN = transW_ ? static_cast<uint64_t>(wLowShape.GetDim(0)) : static_cast<uint64_t>(wLowShape.GetDim(1));

    OP_TILING_CHECK(m_ == 0 || m_ > static_cast<uint64_t>(INT32_MAX) || n_ == 0 ||
                        n_ > static_cast<uint64_t>(INT32_MAX) || k_ == 0 || k_ > static_cast<uint64_t>(INT32_MAX),
                    CUBE_INNER_ERR_REPORT(context_->GetNodeName(),
                                          "m, k, n of x, w must be within the range (0, INT32_MAX], "
                                          "got m=%lu, k=%lu, n=%lu",
                                          m_, k_, n_),
                    return ge::GRAPH_FAILED);

    OP_TILING_CHECK(k_ != wHighK,
                    CUBE_INNER_ERR_REPORT(context_->GetNodeName(), "x K(%lu) must match w_high K(%lu)", k_, wHighK),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(k_ != wLowK,
                    CUBE_INNER_ERR_REPORT(context_->GetNodeName(), "x K(%lu) must match w_low K(%lu)", k_, wLowK),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(n_ != wLowN,
                    CUBE_INNER_ERR_REPORT(context_->GetNodeName(), "w_high N(%lu) must match w_low N(%lu)", n_, wLowN),
                    return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus DualMatmulAddTiling::DoOpTiling()
{
    uint64_t mAlign = Align(m_, BASIC_BLOCK_SIZE_16);
    uint64_t nAlign = Align(n_, BASIC_BLOCK_SIZE_16);
    uint64_t kAlign = Align(k_, BASIC_BLOCK_SIZE_16);

    uint64_t usedCoreNum = std::min(aicNum_, CeilDiv(m_, BASIC_BLOCK_SIZE_16));
    if (usedCoreNum == 0)
        usedCoreNum = 1;

    // baseM and baseN are hardcoded per kernel design:
    // L0C holds (baseM, 2*baseN) combined result in FP32 = 256*224*4 = 224KB < 256KB
    constexpr uint64_t HARDCODED_BASE_M = 256UL;
    constexpr uint64_t HARDCODED_BASE_N = 112UL;
    uint64_t baseM = std::min(mAlign, HARDCODED_BASE_M);
    baseM = Align(baseM, BASIC_BLOCK_SIZE_16);
    uint64_t baseN = std::min(nAlign, HARDCODED_BASE_N);
    baseN = Align(baseN, BASIC_BLOCK_SIZE_16);
    if (baseN == 0)
        baseN = BASIC_BLOCK_SIZE_16;

    uint64_t mTileNum = CeilDiv(m_, baseM);
    uint64_t nTileNum = CeilDiv(n_, baseN);
    uint64_t totalTiles = mTileNum * nTileNum;
    usedCoreNum = std::min(usedCoreNum, totalTiles);
    if (usedCoreNum == 0)
        usedCoreNum = 1;

    uint64_t l0aBudget = l0aSize_ / DB_SIZE / DATA_SIZE_BF16;
    uint64_t baseKMaxL0A = (baseM == 0) ? kAlign : FloorAlign(l0aBudget / baseM, BASIC_BLOCK_SIZE_16);
    // L0B holds combined W (w_low + w_high) with N = 2*baseN
    uint64_t l0bBudget = l0bSize_ / DB_SIZE / DATA_SIZE_BF16;
    uint64_t baseKMaxL0B = (baseN == 0) ? kAlign : FloorAlign(l0bBudget / (2UL * baseN), BASIC_BLOCK_SIZE_16);
    uint64_t baseK = std::min({kAlign, baseKMaxL0A, baseKMaxL0B});
    if (baseK == 0)
        baseK = BASIC_BLOCK_SIZE_16;

    uint64_t aL1OneBuffer = baseM * baseK * DATA_SIZE_BF16;
    uint64_t bL1OneBuffer = baseN * baseK * DATA_SIZE_BF16;
    // L1: X DB(2 buffers) + W_combined DB(2 buffers, each = w_low + w_high = 2*bL1OneBuffer)
    // Total = 2 * aL1OneBuffer + 4 * bL1OneBuffer
    uint64_t totalL1 = 2UL * aL1OneBuffer + 4UL * bL1OneBuffer;
    uint64_t stepK = (totalL1 == 0) ? 1 : (l1Size_ / totalL1);
    if (stepK == 0)
        stepK = 1;
    uint64_t kL1 = std::min(kAlign, baseK * stepK);
    kL1 = std::max(kL1, baseK);
    kL1 = FloorAlign(kL1, BASIC_BLOCK_SIZE_16);
    if (kL1 == 0)
        kL1 = baseK;

    // L0C is split into two halves for high/low results, so L0C DB is always 1
    uint64_t dbL0c = 1UL;

    tilingData_.m = static_cast<uint32_t>(m_);
    tilingData_.n = static_cast<uint32_t>(n_);
    tilingData_.k = static_cast<uint32_t>(k_);
    tilingData_.baseM = static_cast<uint32_t>(baseM);
    tilingData_.baseN = static_cast<uint32_t>(baseN);
    tilingData_.baseK = static_cast<uint32_t>(baseK);
    tilingData_.kL1 = static_cast<uint32_t>(kL1);
    tilingData_.usedCoreNum = static_cast<uint32_t>(usedCoreNum);
    tilingData_.l0cDB = static_cast<uint8_t>(dbL0c);
    tilingData_.transX = static_cast<uint8_t>(transX_);
    tilingData_.transW = static_cast<uint8_t>(transW_);
    tilingData_.yDtype = static_cast<uint8_t>(yDtype_);
    tilingData_.scale = scale_;

    DualMatmulAddTilingKey tilingKeyObj;
    tilingKeyObj.SetTrans(transX_, transW_);
    tilingKey_ = tilingKeyObj.GetTilingKey();
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus DualMatmulAddTiling::DoLibApiTiling() { return ge::GRAPH_SUCCESS; }

uint64_t DualMatmulAddTiling::GetTilingKey() const { return tilingKey_; }

ge::graphStatus DualMatmulAddTiling::GetWorkspaceSize()
{
    workspaceSize_ = 0;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus DualMatmulAddTiling::PostTiling()
{
    size_t sizeTilingData = sizeof(DualMatmulAddTilingData);
    OP_TILING_CHECK(sizeTilingData % sizeof(uint64_t) != 0,
                    OP_LOGE(context_->GetNodeName(), "tiling data size[%zu] is not aligned to 8", sizeTilingData),
                    return ge::GRAPH_FAILED);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, context_->GetRawTilingData());
    context_->GetRawTilingData()->SetDataSize(sizeTilingData);
    context_->SetBlockDim(tilingData_.usedCoreNum);

    size_t* workspaces = context_->GetWorkspaceSizes(1);
    OP_TILING_CHECK(workspaces == nullptr, CUBE_INNER_ERR_REPORT(context_->GetNodeName(), "workspaces is null"),
                    return ge::GRAPH_FAILED);
    workspaces[0] = workspaceSize_;

    auto tilingPtr = static_cast<DualMatmulAddTilingData*>(context_->GetRawTilingData()->GetData());
    *tilingPtr = tilingData_;
    return ge::GRAPH_SUCCESS;
}

} // namespace dual_matmul_add
} // namespace optiling
