/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "batchmatmul_to_batchmatmulv3_fusion_pass.h"

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <sstream>
#include <string>
#include <vector>

#include "es_nn_ops.h"
#include "ge/ge_utils.h"
#include "ge/compliant_node_builder.h"
#include "platform/platform_info.h"
#include "common/inc/error_util.h"

using namespace ge;
using namespace ge::fusion;
using namespace fe;

namespace ops {

namespace {
constexpr char kPassName[] = "BatchMatMulToBatchMatmulV3FusionPass";
constexpr char kOpTypeBatchMatMul[] = "BatchMatMul";
constexpr char kOpTypeBatchMatMulV2[] = "BatchMatMulV2";
constexpr char kOpTypeBatchMatMulV3[] = "BatchMatMulV3";
constexpr int64_t kCaptureTensorIdx = 0;
constexpr int64_t kX1InputIdx = 0;
constexpr int64_t kX2InputIdx = 1;
constexpr size_t kNumTwo = 2;
constexpr int64_t kBlockByteSize = 32L;
constexpr int64_t kBlockCube = 16L;
constexpr int64_t kCacheLine = 512L;
constexpr uint64_t kBasicAlign16 = 16UL;
constexpr uint64_t kMultiBatchThres = 4UL;
constexpr int32_t kFp32Flag = 0;
constexpr int32_t kHf32Flag = 64;
constexpr int32_t kFp16Flag = 1;
constexpr int kFullSizeShape = 6;
constexpr int kBaseNodeNum = 2;

const std::vector<uint64_t> kSupportNd2nzGm2l0Without32b = {64, 96, 128, 160, 192, 224, 256, 384};

const std::vector<std::string> kWhitelist = {
    "1_1_1_5120_1024_73_1_1_1_5120_73_8_0_0_0_1_20", "1_1_1_5120_73_1024_1_1_1_5120_1024_8_0_0_0_1_20",
    "1_1_1_256_4096_8_1_1_1_256_8_73_0_0_0_1_20", "1_1_1_256_1024_73_1_1_1_256_73_8_0_0_0_1_20",
    "1_1_1_256_256_73_1_1_1_256_73_8_0_0_0_1_20", "1_1_1_256_73_256_1_1_1_256_256_8_0_0_0_1_20",
    "1_1_1_256_73_8_1_1_1_256_8_64_0_0_0_1_20", "1_1_1_256_64_73_1_1_1_256_73_8_0_0_0_1_20",
    "1_1_1_256_64_73_1_1_1_256_64_8_1_0_0_27_20", "1_1_1_256_64_73_1_1_1_256_64_8_1_0_0_27_20",
    "1_1_1_256_256_73_1_1_1_256_73_8_0_0_0_27_20", "1_1_1_256_256_73_1_1_1_256_256_8_1_0_0_27_20",
    "1_1_1_256_1024_73_1_1_1_256_73_8_0_0_0_27_20", "1_1_1_256_1024_73_1_1_1_256_1024_8_1_0_0_27_20",
    "1_1_1_5120_1024_73_1_1_1_5120_73_8_0_0_0_27_20", "1_1_1_5120_1024_73_1_1_1_5120_1_73_0_1_0_27_20",
    "1_1_1_5120_1024_73_1_1_1_5120_1024_8_1_0_0_27_20",
    "1_1_1_2400_1024_300_1_1_1_2400_300_128_0_0_0_0_20", "1_1_1_1_1024_300_1_1_1_1_300_128_0_0_1_0_20",
    "1_1_1_128_1523_4_1_1_1_128_1_4_0_1_0_0_24", "1_1_1_128_1523_4_1_1_1_128_1_4_0_1_0_0_20",
    "1_1_1_1024_211_211_1_1_1_1024_211_32_0_0_0_0_24", "1_1_1_1024_211_211_1_1_1_1024_32_211_0_1_0_0_24",
    "1_1_1_1024_211_211_1_1_1_1024_211_32_0_0_0_0_20", "1_1_1_1024_211_211_1_1_1_1024_32_211_0_1_0_0_20",
    "1_1_1_2048_83_6_1_1_1_2048_6_6_0_0_0_1_24", "1_1_1_2048_83_6_1_1_1_2048_83_6_1_0_0_1_24",
    "1_1_1_2048_83_6_1_1_1_2048_6_6_0_1_0_1_24", "1_1_1_1500_1_512_1_1_1_1500_512_128_0_0_0_0_24",
    "1_1_1_1500_1_128_1_1_1_1500_512_128_0_1_0_0_24", "1_1_1_2048_1_16_1_1_1_2048_30_16_0_1_0_1_24",
    "1_1_1_2048_1_30_1_1_1_2048_30_16_0_0_0_1_24", "1_1_1_2048_1_60_1_1_1_2048_60_16_0_0_0_1_24",
    "1_1_1_2048_1_16_1_1_1_2048_60_16_0_1_0_1_24"
};

struct BatchMatmulShapeInfo {
    std::string shapeStr = "";
    uint64_t l1Size = 512UL * 1024UL;
    uint64_t l2Size = 192UL * 1024UL * 1024UL;
    int32_t dtypeFlag = 0;
    bool haveBias = false;
    bool transX1 = false;
    bool transX2 = false;
    bool notFp16 = false;
    bool notBf16 = false;
    bool isDynamic = false;
    bool notNdFormat = false;
    bool notFp32 = false;
    bool nd2nzA = false;
    bool nd2nzB = false;
};

struct BatchMatmulShapeDtypeInfo {
    int64_t mDim = 1;
    int64_t kDim = 1;
    int64_t nDim = 1;
    int64_t dtypeASize = 2;
    int64_t dtypeBSize = 2;
    int64_t dtypeCSize = 2;
    int64_t innerA = 1;
    int64_t innerB = 1;
};

int64_t CeilAlign(int64_t value, int64_t align)
{
    return ((value + align - 1) / align) * align;
}

uint64_t CeilAlignU(uint64_t value, uint64_t align)
{
    return ((value + align - 1) / align) * align;
}

int64_t FloorDiv(int64_t a, int64_t b)
{
    return a / b;
}

uint64_t FloorDivU(uint64_t a, uint64_t b)
{
    return a / b;
}

uint64_t FloorAlign(uint64_t value, uint64_t align)
{
    return (value / align) * align;
}

int64_t GetDataTypeSize(DataType dtype)
{
    return static_cast<int64_t>(ge::GetSizeByDataType(dtype));
}

int64_t GetBatchAllDim(const Shape& shape)
{
    const size_t dimNum = shape.GetDimNum();
    int64_t batch = 1L;
    for (size_t i = 0; i + kNumTwo < dimNum; i++) {
        batch *= shape.GetDim(i);
    }
    return batch;
}

bool IsL1FullLoad(const TensorDesc& x1, const TensorDesc& x2,
                  const BatchMatmulShapeDtypeInfo& shapeDtypeInfo, int32_t coreNum,
                  const BatchMatmulShapeInfo& shapeInfo)
{
    const Shape& shapeX1 = x1.GetShape();
    const Shape& shapeX2 = x2.GetShape();
    const int64_t aBatch = GetBatchAllDim(shapeX1);
    const int64_t bBatch = GetBatchAllDim(shapeX2);
    const bool aNoBatch = aBatch <= 1L;
    const bool bNoBatch = bBatch <= 1L;
    if (aNoBatch == bNoBatch) {
        return false;
    }
    const int64_t c0 = kBlockByteSize / shapeDtypeInfo.dtypeASize;
    auto getMatrixArea = [c0](int64_t batch, const Shape& shape, int64_t dtypeSize) -> uint64_t {
        const size_t dimNum = shape.GetDimNum();
        return static_cast<uint64_t>(dtypeSize * std::max(1L, batch) *
                                     CeilAlign(shape.GetDim(dimNum - 2), kBlockCube) *
                                     CeilAlign(shape.GetDim(dimNum - 1), c0));
    };
    const uint64_t aSize = getMatrixArea(aBatch, shapeX1, shapeDtypeInfo.dtypeASize);
    const uint64_t bSize = getMatrixArea(bBatch, shapeX2, shapeDtypeInfo.dtypeBSize);
    const uint64_t l1Size = shapeInfo.l1Size;
    bool isAL1FullLoad = (shapeDtypeInfo.innerB != c0 && (aNoBatch && (aSize * kNumTwo <= l1Size) &&
        (bSize >= l1Size * static_cast<uint64_t>(coreNum) || bBatch >= 4L * coreNum)));
    bool isBL1FullLoad = (shapeDtypeInfo.innerA != c0 && (bNoBatch && (bSize * kNumTwo <= l1Size) &&
        (aSize >= l1Size * static_cast<uint64_t>(coreNum) || aBatch >= 4L * coreNum)));
    bool isBmmToMm = (shapeX1.GetDimNum() > kNumTwo) && (shapeX2.GetDimNum() == kNumTwo) && (!shapeInfo.transX1);
    return isAL1FullLoad || (isBL1FullLoad && !isBmmToMm);
}

bool IsOnTheWay(Format matFormat, uint64_t innerSize, uint64_t dtypeSize)
{
    if (matFormat == FORMAT_ND) {
        return (std::find(kSupportNd2nzGm2l0Without32b.begin(), kSupportNd2nzGm2l0Without32b.end(),
                innerSize * dtypeSize) != kSupportNd2nzGm2l0Without32b.end());
    }
    return false;
}

bool Is256BAlign(int64_t base, uint64_t dtypeSize)
{
    return (base * dtypeSize % 256 == 0);
}

bool IsBatchEqual(const Shape& aShape, const Shape& bShape)
{
    const size_t dimNumA = aShape.GetDimNum();
    const size_t dimNumB = bShape.GetDimNum();
    if (dimNumA != dimNumB) {
        return false;
    }
    for (size_t i = 0; i + kNumTwo < dimNumA; i++) {
        if (aShape.GetDim(i) != bShape.GetDim(i)) {
            return false;
        }
    }
    return true;
}

bool IsSupportL12BtBf16(const PlatformInfo& platformInfo)
{
    auto iter = platformInfo.ai_core_intrinsic_dtype_map.find("Intrinsic_data_move_l12bt");
    if (iter == platformInfo.ai_core_intrinsic_dtype_map.end()) {
        return false;
    }
    return std::find(iter->second.begin(), iter->second.end(), "bf16") != iter->second.end();
}

bool CheckNotMeetV3ConditionBf16MEqual1(bool transX1, bool transX2, int64_t mDim, int64_t kDim, int64_t nDim)
{
    if (!transX1 && !transX2 && mDim == 1 &&
        (60 <= kDim && kDim <= 300 && kDim % 16 != 0) && nDim == 16) {
        return false;
    }
    if (!transX1 && transX2 && mDim == 1 &&
        kDim == 16 && (60 <= nDim && nDim <= 300 && nDim % 16 != 0)) {
        return false;
    }
    return true;
}

bool CheckNotMeetV3ConditionBf16(int64_t batch, BatchMatmulShapeInfo& shapeInfo, int64_t mDim, int64_t kDim, int64_t nDim)
{
    if (2048 <= batch && batch <= 4096) {
        if (!shapeInfo.transX1 && (64 <= mDim && mDim <= 128) &&
            (2 <= kDim && kDim <= 9) && (2 <= nDim && nDim <= 9)) {
            return false;
        }
        if (shapeInfo.transX1 && (2 <= mDim && mDim <= 9) &&
            (64 <= kDim && kDim <= 128) && (2 <= nDim && nDim <= 9)) {
            return false;
        }
        return CheckNotMeetV3ConditionBf16MEqual1(shapeInfo.transX1, shapeInfo.transX2, mDim, kDim, nDim);
    }
    return true;
}

bool CheckNotMeetV3ConditionFp32(int64_t batch, bool transX1, int64_t mDim, int64_t kDim, int64_t nDim)
{
    if (1500 <= batch && batch <= 6000) {
        if (!transX1 && mDim == 1 &&
            (128 <= kDim && kDim <= 1024) && (128 <= nDim && nDim <= 1024) &&
            ((kDim % 512 == 0 && nDim % 128 == 0) || (kDim % 128 == 0 && nDim % 512 == 0))) {
            return false;
        }
    }
    return true;
}

bool CheckMeetV3ConditionBf16(int64_t batch, BatchMatmulShapeInfo& shapeInfo,
                              BatchMatmulShapeDtypeInfo& shapeDtypeInfo)
{
    bool transX1 = shapeInfo.transX1;
    bool transX2 = shapeInfo.transX2;
    int64_t mDim = shapeDtypeInfo.mDim;
    int64_t kDim = shapeDtypeInfo.kDim;
    int64_t nDim = shapeDtypeInfo.nDim;
    bool baseRuleM = (mDim % 256 == 0) && (mDim >= 1536) && (mDim <= 8192);
    bool baseRuleK = (kDim % 256 == 0) && (kDim >= 1536) && (kDim <= 8192);
    bool baseRuleN = (nDim % 512 == 0) && (nDim >= 2048) && (nDim <= 8192);
    if (batch == 8 && baseRuleM && baseRuleK && baseRuleN &&
        !(transX1 && !transX2 && kDim != 1536) && !(!transX1 && transX2 && nDim >= 3072)) {
        return true;
    }
    return false;
}

bool CheckHitMultiBatchUnAligned(BatchMatmulShapeDtypeInfo& shapeDtypeInfo, BatchMatmulShapeInfo& shapeInfo)
{
    int64_t innerADim = shapeInfo.transX1 ? shapeDtypeInfo.mDim : shapeDtypeInfo.kDim;
    int64_t innerBDim = shapeInfo.transX2 ? shapeDtypeInfo.kDim : shapeDtypeInfo.nDim;
    int64_t outerADim = shapeInfo.transX1 ? shapeDtypeInfo.kDim : shapeDtypeInfo.mDim;
    int64_t outerBDim = shapeInfo.transX2 ? shapeDtypeInfo.nDim : shapeDtypeInfo.kDim;
    int64_t dtypeASize = shapeDtypeInfo.dtypeASize;
    int64_t dtypeBSize = shapeDtypeInfo.dtypeBSize;
    bool innerAlignA = Is256BAlign(innerADim, dtypeASize);
    bool innerAlignB = Is256BAlign(innerBDim, dtypeBSize);
    bool supportNd2nzOnTheFlyA = IsOnTheWay(FORMAT_ND, innerADim, dtypeASize);
    bool supportNd2nzOnTheFlyB = IsOnTheWay(FORMAT_ND, innerBDim, dtypeBSize);
    shapeInfo.nd2nzA = !innerAlignA && !supportNd2nzOnTheFlyA && outerADim > 4;
    shapeInfo.nd2nzA = shapeInfo.nd2nzA && (innerADim > 1) && (innerADim * dtypeASize <= 192 ||
        (innerADim * dtypeASize <= 384 && innerADim % 2 == 0) ||
        (innerADim * dtypeASize <= kCacheLine && innerADim % 4 == 0));
    shapeInfo.nd2nzB = !innerAlignB && !supportNd2nzOnTheFlyB && outerBDim > 4;
    shapeInfo.nd2nzB = shapeInfo.nd2nzB && (innerBDim > 1) && (innerBDim * dtypeBSize <= 192 ||
        (innerBDim * dtypeBSize <= 384 && innerBDim % 2 == 0) ||
        (innerBDim * dtypeBSize <= kCacheLine && innerBDim % 4 == 0));
    return ((shapeInfo.nd2nzA || shapeInfo.nd2nzB) &&
        shapeDtypeInfo.innerA != kBlockByteSize / dtypeASize &&
        shapeDtypeInfo.innerB != kBlockByteSize / dtypeBSize);
}

bool CheckHitMultiBatch(BatchMatmulShapeDtypeInfo& shapeDtypeInfo, uint64_t batchCNum, int coreNum, uint64_t l1Size)
{
    uint64_t shapeM = CeilAlignU(static_cast<uint64_t>(shapeDtypeInfo.mDim), kBlockCube);
    uint64_t shapeN = CeilAlignU(static_cast<uint64_t>(shapeDtypeInfo.nDim), kBlockCube);
    uint64_t shapeK = CeilAlignU(static_cast<uint64_t>(shapeDtypeInfo.kDim), kBlockCube);
    uint64_t iterBatch = FloorDivU(l1Size, ((shapeM * shapeK + shapeK * shapeN) * shapeDtypeInfo.dtypeASize));
    if (iterBatch > FloorAlign(static_cast<uint64_t>(UINT32_MAX), kBasicAlign16)) {
        return false;
    }
    uint64_t preCoreBatch = FloorDivU(batchCNum, static_cast<uint64_t>(coreNum));
    iterBatch = std::max(std::min(iterBatch, preCoreBatch), 1UL);
    uint64_t loopIndex = FloorDivU(batchCNum, iterBatch);
    return (iterBatch > 1 && loopIndex > coreNum * kMultiBatchThres);
}

bool CheckHitMultiBatchAL1FullLoad(BatchMatmulShapeDtypeInfo& shapeDtypeInfo, const TensorDesc& x1,
                                   const TensorDesc& x2, uint64_t batchCNum, int coreNum)
{
    if ((x1.GetDataType() != DT_FLOAT || x2.GetDataType() != DT_FLOAT) || shapeDtypeInfo.mDim != 1) {
        return false;
    }
    uint64_t shapeM = CeilAlignU(static_cast<uint64_t>(shapeDtypeInfo.mDim), kBlockCube);
    uint64_t shapeN = CeilAlignU(static_cast<uint64_t>(shapeDtypeInfo.nDim), kBlockCube);
    uint64_t shapeK = CeilAlignU(static_cast<uint64_t>(shapeDtypeInfo.kDim), kBlockCube);
    uint64_t maxElements = 131008;
    uint64_t bBatch = maxElements / (shapeM * shapeK + shapeK * shapeN);
    if (bBatch != 1UL) {
        return false;
    }
    uint64_t aBatch = (maxElements - (shapeK * shapeN)) / (shapeM * shapeK);
    uint64_t preCoreBatch = FloorDivU(batchCNum, static_cast<uint64_t>(coreNum));
    aBatch = std::max(std::min(aBatch, preCoreBatch), 1UL);
    return aBatch >= 2UL;
}

bool CheckNotMeetV3Condition(const Shape& aShape, const Shape& bShape, int32_t coreNum,
                             BatchMatmulShapeInfo& shapeInfo, BatchMatmulShapeDtypeInfo& shapeDtypeInfo)
{
    if (!IsBatchEqual(aShape, bShape)) {
        return true;
    }
    if (coreNum != 24) {
        return true;
    }
    int64_t batch = GetBatchAllDim(aShape);
    bool perfBenefits = false;
    if (!shapeInfo.notBf16) {
        perfBenefits = !CheckNotMeetV3ConditionBf16(batch, shapeInfo, shapeDtypeInfo.mDim,
                                                     shapeDtypeInfo.kDim, shapeDtypeInfo.nDim);
    }
    if (!perfBenefits && !shapeInfo.notFp32) {
        perfBenefits = !CheckNotMeetV3ConditionFp32(batch, shapeInfo.transX1,
                                                     shapeDtypeInfo.mDim, shapeDtypeInfo.kDim, shapeDtypeInfo.nDim);
    }
    if (perfBenefits) {
        return false;
    }
    return true;
}

void MakeShapeStr(const GNode& nodeMatmul, BatchMatmulShapeInfo& shapeInfo, int32_t coreNum, std::string& shapeStr)
{
    TensorDesc x1Desc;
    TensorDesc x2Desc;
    nodeMatmul.GetInputDesc(kX1InputIdx, x1Desc);
    nodeMatmul.GetInputDesc(kX2InputIdx, x2Desc);
    std::vector<int64_t> aShape = x1Desc.GetShape().GetDims();
    std::vector<int64_t> bShape = x2Desc.GetShape().GetDims();
    std::vector<int64_t> aShapeFull(kFullSizeShape);
    std::vector<int64_t> bShapeFull(kFullSizeShape);
    int ai = aShape.size();
    int bi = bShape.size();
    for (int i = 5; i >= 0; i--) {
        aShapeFull[i] = (--ai) >= 0 ? aShape[ai] : 1;
        bShapeFull[i] = (--bi) >= 0 ? bShape[bi] : 1;
    }
    std::stringstream ss;
    std::copy(aShapeFull.begin(), aShapeFull.end(), std::ostream_iterator<int64_t>(ss, "_"));
    std::copy(bShapeFull.begin(), bShapeFull.end(), std::ostream_iterator<int64_t>(ss, "_"));
    shapeStr = ss.str();
    shapeStr += std::to_string(shapeInfo.transX1) + "_" + std::to_string(shapeInfo.transX2) + "_" +
                std::to_string(shapeInfo.haveBias) + "_" +
                std::to_string(shapeInfo.dtypeFlag) + "_" + std::to_string(coreNum);
}

bool CheckShapeIsInWhiteList(const std::string& shapeStr)
{
    return std::find(kWhitelist.begin(), kWhitelist.end(), shapeStr) != kWhitelist.end();
}

bool CheckShapeModeEnum(const GNode& nodeMatmul, BatchMatmulShapeInfo& shapeInfo, int coreNum)
{
    TensorDesc inputX1Tensor;
    TensorDesc inputX2Tensor;
    TensorDesc outputTensor;
    nodeMatmul.GetInputDesc(kX1InputIdx, inputX1Tensor);
    nodeMatmul.GetInputDesc(kX2InputIdx, inputX2Tensor);
    nodeMatmul.GetOutputDesc(0, outputTensor);
    const Shape& aShape = inputX1Tensor.GetShape();
    const Shape& bShape = inputX2Tensor.GetShape();
    int aSize = aShape.GetDimNum();
    int bSize = bShape.GetDimNum();
    int64_t innerADim = aShape.GetDim(aSize - 1);
    int64_t innerBDim = bShape.GetDim(bSize - 1);
    int64_t outerADim = aShape.GetDim(aSize - kNumTwo);
    int64_t outerBDim = bShape.GetDim(bSize - kNumTwo);
    BatchMatmulShapeDtypeInfo shapeDtypeInfo;
    shapeDtypeInfo.innerA = innerADim;
    shapeDtypeInfo.innerB = innerBDim;
    shapeDtypeInfo.mDim = shapeInfo.transX1 ? innerADim : outerADim;
    shapeDtypeInfo.kDim = shapeInfo.transX1 ? outerADim : innerADim;
    shapeDtypeInfo.nDim = shapeInfo.transX2 ? outerBDim : innerBDim;
    shapeDtypeInfo.dtypeASize = GetDataTypeSize(inputX1Tensor.GetDataType());
    shapeDtypeInfo.dtypeBSize = GetDataTypeSize(inputX1Tensor.GetDataType());

    if (IsL1FullLoad(inputX1Tensor, inputX2Tensor, shapeDtypeInfo, coreNum, shapeInfo)) {
        return false;
    }

    if (shapeInfo.haveBias) {
        return true;
    }

    if (IsBatchEqual(aShape, bShape) &&
        CheckHitMultiBatch(shapeDtypeInfo, GetBatchAllDim(aShape), coreNum, shapeInfo.l1Size) &&
        CheckHitMultiBatchUnAligned(shapeDtypeInfo, shapeInfo)) {
        return false;
    }
    if (IsBatchEqual(aShape, bShape) && (!shapeInfo.transX1 && !shapeInfo.transX2) && coreNum == 24 &&
        CheckHitMultiBatchAL1FullLoad(shapeDtypeInfo, inputX1Tensor, inputX2Tensor,
                                      GetBatchAllDim(aShape), coreNum)) {
        return false;
    }
    if (!shapeInfo.notBf16 && coreNum == 24) {
        int64_t batch = GetBatchAllDim(aShape);
        if (CheckMeetV3ConditionBf16(batch, shapeInfo, shapeDtypeInfo)) {
            return false;
        }
    }
    return CheckNotMeetV3Condition(aShape, bShape, coreNum, shapeInfo, shapeDtypeInfo);
}

bool CheckFormatDtypes(const GNode& nodeMatmul, BatchMatmulShapeInfo& shapeInfo)
{
    TensorDesc inputX1Tensor;
    TensorDesc inputX2Tensor;
    TensorDesc outputTensor;
    nodeMatmul.GetInputDesc(kX1InputIdx, inputX1Tensor);
    nodeMatmul.GetInputDesc(kX2InputIdx, inputX2Tensor);
    nodeMatmul.GetOutputDesc(0, outputTensor);

    Format aFormat = static_cast<Format>(GetPrimaryFormat(inputX1Tensor.GetFormat()));
    Format bFormat = static_cast<Format>(GetPrimaryFormat(inputX2Tensor.GetFormat()));
    Format cFormat = static_cast<Format>(GetPrimaryFormat(outputTensor.GetFormat()));

    shapeInfo.isDynamic = (inputX1Tensor.GetShape().GetShapeSize() == -1 ||
                           inputX2Tensor.GetShape().GetShapeSize() == -1 ||
                           outputTensor.GetShape().GetShapeSize() == -1);
    shapeInfo.notNdFormat = (aFormat == FORMAT_FRACTAL_NZ) || (aFormat == FORMAT_FRACTAL_Z) ||
                            (bFormat == FORMAT_FRACTAL_NZ) || (bFormat == FORMAT_FRACTAL_Z) ||
                            (cFormat == FORMAT_FRACTAL_NZ) || (cFormat == FORMAT_FRACTAL_Z);

    shapeInfo.haveBias = nodeMatmul.GetInputsSize() > kBaseNodeNum;
    if ((inputX1Tensor.GetDataType() != outputTensor.GetDataType()) ||
        (inputX2Tensor.GetDataType() != outputTensor.GetDataType())) {
        return true;
    }

    int64_t opImplModeEnum = -1;
    nodeMatmul.GetAttr("_op_impl_mode_enum", opImplModeEnum);
    shapeInfo.dtypeFlag = (inputX1Tensor.GetDataType() == DT_FLOAT) ? kFp32Flag : kFp16Flag;

    shapeInfo.notFp16 = (inputX1Tensor.GetDataType() != DT_FLOAT16) || (outputTensor.GetDataType() != DT_FLOAT16);
    shapeInfo.notBf16 = (inputX1Tensor.GetDataType() != DT_BF16) || (outputTensor.GetDataType() != DT_BF16);
    shapeInfo.notFp32 = (inputX1Tensor.GetDataType() != DT_FLOAT) || (outputTensor.GetDataType() != DT_FLOAT);
    if (shapeInfo.isDynamic || shapeInfo.notNdFormat || (shapeInfo.notFp16 && shapeInfo.notBf16 && shapeInfo.notFp32)) {
        return true;
    }
    return false;
}

void GetShapeInfo(const GNode& nodeMatmul, const PlatformInfo& platformInfo, int32_t coreNum,
                  BatchMatmulShapeInfo& shapeInfo)
{
    bool transX1 = false;
    bool transX2 = false;
    nodeMatmul.GetAttr("adj_x1", transX1);
    nodeMatmul.GetAttr("adj_x2", transX2);
    shapeInfo.transX1 = transX1;
    shapeInfo.transX2 = transX2;
    shapeInfo.l1Size = platformInfo.ai_core_spec.l1_size;
    shapeInfo.l2Size = platformInfo.soc_info.l2_size;

    std::string shapeStr;
    MakeShapeStr(nodeMatmul, shapeInfo, coreNum, shapeStr);
    shapeInfo.shapeStr = shapeStr;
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

bool CheckShape(const GNode& nodeMatmul, int32_t coreNum, const PlatformInfo& platformInfo)
{
    BatchMatmulShapeInfo shapeInfo;
    if (CheckFormatDtypes(nodeMatmul, shapeInfo)) {
        return true;
    }
    GetShapeInfo(nodeMatmul, platformInfo, coreNum, shapeInfo);
    if (CheckShapeIsInWhiteList(shapeInfo.shapeStr)) {
        return false;
    }
    if (!CheckShapeModeEnum(nodeMatmul, shapeInfo, coreNum)) {
        return false;
    }
    return true;
}

void GetInputsInfo(const std::vector<ge::fusion::SubgraphInput>& subgraphInputs,
                   std::vector<Shape>& inputShapes,
                   std::vector<DataType>& inputDtypes,
                   std::vector<Format>& inputFormats)
{
    for (const auto& subgraphInput : subgraphInputs) {
        auto matchNode = subgraphInput.GetAllInputs().at(0);
        TensorDesc tensorDesc;
        matchNode.node.GetInputDesc(matchNode.index, tensorDesc);
        inputShapes.emplace_back(tensorDesc.GetShape());
        inputDtypes.emplace_back(tensorDesc.GetDataType());
        inputFormats.emplace_back(tensorDesc.GetFormat());
    }
}

Status InferShape(const std::unique_ptr<ge::Graph>& replaceGraph,
                  const std::vector<ge::fusion::SubgraphInput>& subgraphInputs)
{
    std::vector<Shape> inputShapes;
    for (const auto& subgraphInput : subgraphInputs) {
        auto matchNode = subgraphInput.GetAllInputs().at(0);
        TensorDesc tensorDesc;
        matchNode.node.GetInputDesc(matchNode.index, tensorDesc);
        inputShapes.emplace_back(tensorDesc.GetShape());
    }
    return GeUtils::InferShape(*replaceGraph, inputShapes);
}

} // namespace

std::vector<PatternUniqPtr> BatchMatMulToBatchMatmulV3FusionPass::Patterns()
{
    std::vector<PatternUniqPtr> patternGraphs;

    auto graphBuilder1 = es::EsGraphBuilder("pattern_batchmatmul");
    auto x1 = graphBuilder1.CreateInput(0);
    auto x2 = graphBuilder1.CreateInput(1);
    auto y = es::BatchMatMul(x1, x2, false, false);
    auto graph1 = graphBuilder1.BuildAndReset();
    auto pattern1 = std::make_unique<Pattern>(std::move(*graph1));
    pattern1->CaptureTensor({*y.GetProducer(), kCaptureTensorIdx});
    patternGraphs.emplace_back(std::move(pattern1));

    auto graphBuilder2 = es::EsGraphBuilder("pattern_batchmatmulv2");
    auto* graph2Ptr = graphBuilder2.GetCGraphBuilder()->GetGraph();
    auto x1V2 = graphBuilder2.CreateInput(0);
    auto x2V2 = graphBuilder2.CreateInput(1);
    auto bmmV2Node = es::CompliantNodeBuilder(graph2Ptr)
        .OpType("BatchMatMulV2")
        .Name("batch_matmul_v2")
        .IrDefInputs({
            {"x1", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"x2", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
        })
        .IrDefOutputs({
            {"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""},
        })
        .IrDefAttrs({
            {"adj_x1", es::CompliantNodeBuilder::kEsAttrRequired, "Bool", es::CreateFrom(false)},
            {"adj_x2", es::CompliantNodeBuilder::kEsAttrRequired, "Bool", es::CreateFrom(false)},
        })
        .Build();
    es::AddEdgeAndUpdatePeerDesc(*graph2Ptr, *x1V2.GetProducer(), x1V2.GetProducerOutIndex(), bmmV2Node, 0);
    es::AddEdgeAndUpdatePeerDesc(*graph2Ptr, *x2V2.GetProducer(), x2V2.GetProducerOutIndex(), bmmV2Node, 1);
    auto yV2 = es::EsTensorHolder(graphBuilder2.GetCGraphBuilder()->GetTensorHolderFromNode(bmmV2Node, 0));
    auto graph2 = graphBuilder2.BuildAndReset({yV2});
    auto pattern2 = std::make_unique<Pattern>(std::move(*graph2));
    pattern2->CaptureTensor({bmmV2Node, kCaptureTensorIdx});
    patternGraphs.emplace_back(std::move(pattern2));

    return patternGraphs;
}

bool BatchMatMulToBatchMatmulV3FusionPass::MeetRequirements(
    const std::unique_ptr<MatchResult>& matchResult)
{
    NodeIo nodeIo;
    if (matchResult->GetCapturedTensor(kCaptureTensorIdx, nodeIo) != SUCCESS) {
        OPS_LOG_E(kPassName, "Failed to get captured tensor.");
        return false;
    }
    GNode matchedNode = nodeIo.node;

    AscendString nodeType;
    if (matchedNode.GetType(nodeType) != SUCCESS) {
        OPS_LOG_E(kPassName, "Failed to get node type.");
        return false;
    }
    std::string typeStr = nodeType.GetString();
    if (typeStr == kOpTypeBatchMatMulV3) {
        return false;
    }
    if (typeStr != kOpTypeBatchMatMul && typeStr != kOpTypeBatchMatMulV2) {
        return false;
    }

    PlatformInfo platformInfo;
    OptionalInfo optionalInfo;
    if (PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(platformInfo, optionalInfo) != SUCCESS) {
        OPS_LOG_E(kPassName, "Failed to get platform info.");
        return false;
    }
    uint32_t coreNum = platformInfo.soc_info.ai_core_cnt;
    bool supportL0c2Out = platformInfo.ai_core_intrinsic_dtype_map.find("Intrinsic_fix_pipe_l0c2out") !=
                          platformInfo.ai_core_intrinsic_dtype_map.end();
    bool supportOut2L1Nd2Nz = platformInfo.ai_core_intrinsic_dtype_map.find("Intrinsic_data_move_out2l1_nd2nz") !=
                              platformInfo.ai_core_intrinsic_dtype_map.end();
    bool supportL0c2Ub = platformInfo.ai_core_intrinsic_dtype_map.find("Intrinsic_data_move_l0c2ub") !=
                         platformInfo.ai_core_intrinsic_dtype_map.end();
    bool supportFixPipeL0c2Ub = platformInfo.ai_core_intrinsic_dtype_map.find("Intrinsic_fix_pipe_l0c2ub") !=
                                platformInfo.ai_core_intrinsic_dtype_map.end();
    bool supportL12btBf16 = IsSupportL12BtBf16(platformInfo);

    if (!supportL12btBf16) {
        if (CheckShape(matchedNode, coreNum, platformInfo)) {
            OPS_LOG_D(kPassName, "Dyn shape or this shape does not need to change.");
            return false;
        }
        if (!supportL0c2Out || !supportOut2L1Nd2Nz || supportL0c2Ub || supportFixPipeL0c2Ub) {
            OPS_LOG_D(kPassName, "Bmm to bmmv3 does not support in this platform.");
            return false;
        }
    }

    if (!CheckInputDtype(matchedNode)) {
        OPS_LOG_D(kPassName, "Input dtype must be FP16, BF16, FP32 or INT8.");
        return false;
    }

    return true;
}

std::unique_ptr<Graph> BatchMatMulToBatchMatmulV3FusionPass::Replacement(
    const std::unique_ptr<MatchResult>& matchResult)
{
    NodeIo nodeIo;
    if (matchResult->GetCapturedTensor(kCaptureTensorIdx, nodeIo) != SUCCESS) {
        OPS_LOG_E(kPassName, "Failed to get captured tensor in Replacement.");
        return nullptr;
    }
    GNode matchedNode = nodeIo.node;

    std::vector<ge::fusion::SubgraphInput> subgraphInputs;
    matchResult->ToSubgraphBoundary()->GetAllInputs(subgraphInputs);

    std::vector<Shape> inputShapes;
    std::vector<DataType> inputDtypes;
    std::vector<Format> inputFormats;
    GetInputsInfo(subgraphInputs, inputShapes, inputDtypes, inputFormats);

    bool transX1 = false;
    bool transX2 = false;
    matchedNode.GetAttr("adj_x1", transX1);
    matchedNode.GetAttr("adj_x2", transX2);

    bool enableHf32 = false;
    int64_t opImplModeEnum = 0;
    if (matchedNode.GetAttr("_op_impl_mode_enum", opImplModeEnum) == SUCCESS) {
        enableHf32 = (static_cast<uint64_t>(opImplModeEnum) & 0x40UL) != 0UL;
    }

    auto replaceGraphBuilder = es::EsGraphBuilder("replacement");
    auto* graph = replaceGraphBuilder.GetCGraphBuilder()->GetGraph();

    auto rX1 = replaceGraphBuilder.CreateInput(0, "x1", inputDtypes[0], inputFormats[0],
                                                inputShapes[0].GetDims());
    auto rX2 = replaceGraphBuilder.CreateInput(1, "x2", inputDtypes[1], inputFormats[1],
                                                inputShapes[1].GetDims());

    auto v3Node = es::CompliantNodeBuilder(graph)
        .OpType("BatchMatMulV3")
        .Name("batchmatmul_v3")
        .IrDefInputs({
            {"x1", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"x2", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
        })
        .IrDefOutputs({
            {"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""},
        })
        .IrDefAttrs({
            {"adj_x1", es::CompliantNodeBuilder::kEsAttrRequired, "Bool", es::CreateFrom(false)},
            {"adj_x2", es::CompliantNodeBuilder::kEsAttrRequired, "Bool", es::CreateFrom(false)},
            {"offset_x", es::CompliantNodeBuilder::kEsAttrRequired, "Int", es::CreateFrom(static_cast<int64_t>(0))},
            {"enable_hf32", es::CompliantNodeBuilder::kEsAttrRequired, "Bool", es::CreateFrom(false)},
        })
        .Build();

    es::AddEdgeAndUpdatePeerDesc(*graph, *rX1.GetProducer(), rX1.GetProducerOutIndex(), v3Node, 0);
    es::AddEdgeAndUpdatePeerDesc(*graph, *rX2.GetProducer(), rX2.GetProducerOutIndex(), v3Node, 1);

    TensorDesc x1Desc;
    TensorDesc x2Desc;
    TensorDesc outputDesc;
    matchedNode.GetInputDesc(kX1InputIdx, x1Desc);
    matchedNode.GetInputDesc(kX2InputIdx, x2Desc);
    matchedNode.GetOutputDesc(0, outputDesc);
    v3Node.UpdateInputDesc(kX1InputIdx, x1Desc);
    v3Node.UpdateInputDesc(kX2InputIdx, x2Desc);
    v3Node.UpdateOutputDesc(0, outputDesc);

    bool adjX1 = transX1;
    bool adjX2 = transX2;
    int64_t offsetX = 0;
    bool attrEnableHf32 = enableHf32;
    v3Node.SetAttr("adj_x1", adjX1);
    v3Node.SetAttr("adj_x2", adjX2);
    v3Node.SetAttr("offset_x", offsetX);
    v3Node.SetAttr("enable_hf32", attrEnableHf32);

    auto rY = es::EsTensorHolder(replaceGraphBuilder.GetCGraphBuilder()->GetTensorHolderFromNode(v3Node, 0));
    std::unique_ptr<Graph> replaceGraph = replaceGraphBuilder.BuildAndReset({rY});
    if (InferShape(replaceGraph, subgraphInputs) != SUCCESS) {
        OPS_LOG_E(kPassName, "InferShape failed.");
        return nullptr;
    }

    return std::move(replaceGraph);
}

REG_FUSION_PASS(BatchMatMulToBatchMatmulV3FusionPass).Stage(CustomPassStage::kCompatibleInherited);

} // namespace ops