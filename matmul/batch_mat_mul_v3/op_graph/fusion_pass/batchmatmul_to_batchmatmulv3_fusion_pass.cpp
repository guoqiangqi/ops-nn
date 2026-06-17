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
#include <type_traits>
#include <vector>

#include "common/op_host/math_util.h"
#include "es_nn_ops.h"

#include "runtime/base.h"
#include "platform/platform_info.h"
#include "common/inc/error_util.h"
#include "ge/ge_utils.h"

using namespace ge;
using namespace ge::fusion;
using namespace fe;

namespace ops {
namespace {

#define FUSION_PASS_CHECK(condition, log_func, return_expr)                                                      \
    static_assert(std::is_same<bool, std::decay<decltype(condition)>::type>::value, "condition should be bool"); \
    do {                                                                                                         \
        if (condition) {                                                                                         \
            log_func;                                                                                            \
            return_expr;                                                                                         \
        }                                                                                                        \
    } while (0)

constexpr char kPassName[] = "BatchMatMulToBatchMatmulV3FusionPass";
constexpr char kOpTypeBatchMatMul[] = "BatchMatMul";
constexpr char kOpTypeBatchMatMulV2[] = "BatchMatMulV2";
constexpr char kOpTypeBatchMatMulV3[] = "BatchMatMulV3";
constexpr int64_t kCaptureTensorIdx = 0;
constexpr int64_t kX1InputIdx = 0;
constexpr int64_t kX2InputIdx = 1;
constexpr int64_t kBiasInputIdx = 2;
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
constexpr uint32_t maxNpuArchLen = 32U;

const std::vector<uint64_t> kSupportNd2nzGm2l0Without32b = {64, 96, 128, 160, 192, 224, 256, 384};

const std::vector<std::string> kWhitelist = {
    // fp16 whitelist
    "1_1_1_5120_1024_73_1_1_1_5120_73_8_0_0_0_1_20", "1_1_1_5120_73_1024_1_1_1_5120_1024_8_0_0_0_1_20",
    "1_1_1_256_4096_8_1_1_1_256_8_73_0_0_0_1_20", "1_1_1_256_1024_73_1_1_1_256_73_8_0_0_0_1_20",
    "1_1_1_256_256_73_1_1_1_256_73_8_0_0_0_1_20", "1_1_1_256_73_256_1_1_1_256_256_8_0_0_0_1_20",
    "1_1_1_256_73_8_1_1_1_256_8_64_0_0_0_1_20", "1_1_1_256_64_73_1_1_1_256_73_8_0_0_0_1_20",
    // bf16 whitelist
    "1_1_1_256_64_73_1_1_1_256_73_8_0_0_0_27_20", "1_1_1_256_64_73_1_1_1_256_64_8_1_0_0_27_20",
    "1_1_1_256_256_73_1_1_1_256_73_8_0_0_0_27_20", "1_1_1_256_256_73_1_1_1_256_256_8_1_0_0_27_20",
    "1_1_1_256_1024_73_1_1_1_256_73_8_0_0_0_27_20", "1_1_1_256_1024_73_1_1_1_256_1024_8_1_0_0_27_20",
    "1_1_1_5120_1024_73_1_1_1_5120_73_8_0_0_0_27_20", "1_1_1_5120_1024_73_1_1_1_5120_1_73_0_1_0_27_20",
    "1_1_1_5120_1024_73_1_1_1_5120_1024_8_1_0_0_27_20",
    // for test(fp32)
    "1_1_1_2400_1024_300_1_1_1_2400_300_128_0_0_0_0_20", "1_1_1_1_1024_300_1_1_1_1_300_128_0_0_1_0_20",
    // jd百亿补贴，shape过小且左右矩阵差距大，无法泛化放开
    "1_1_1_128_1523_4_1_1_1_128_1_4_0_1_0_0_24", "1_1_1_128_1523_4_1_1_1_128_1_4_0_1_0_0_20",
    // 生成式网络case，多batch模板，当前不开放
    "1_1_1_1024_211_211_1_1_1_1024_211_32_0_0_0_0_24", "1_1_1_1024_211_211_1_1_1_1024_32_211_0_1_0_0_24",
    "1_1_1_1024_211_211_1_1_1_1024_211_32_0_0_0_0_20", "1_1_1_1024_211_211_1_1_1_1024_32_211_0_1_0_0_20",
    // for MOE
    "1_1_1_2048_83_6_1_1_1_2048_6_6_0_0_0_1_24", "1_1_1_2048_83_6_1_1_1_2048_83_6_1_0_0_1_24",
    "1_1_1_2048_83_6_1_1_1_2048_6_6_0_1_0_1_24", "1_1_1_1500_1_512_1_1_1_1500_512_128_0_0_0_0_24",
    "1_1_1_1500_1_128_1_1_1_1500_512_128_0_1_0_0_24", "1_1_1_2048_1_16_1_1_1_2048_30_16_0_1_0_1_24",
    "1_1_1_2048_1_30_1_1_1_2048_30_16_0_0_0_1_24", "1_1_1_2048_1_60_1_1_1_2048_60_16_0_0_0_1_24",
    "1_1_1_2048_1_16_1_1_1_2048_60_16_0_1_0_1_24"
};

bool IsTargetPlatform(){
    char npuArch[maxNpuArchLen] ={0};
    const auto ret = rtGetSocSpec("version", "NpuArch", npuArch, sizeof(npuArch));
    if(ret != RT_ERROR_NONE) {
        OPS_LOG_W(kPassName, "call rtGetSocSpec failed");
        return false;
    }
    return (std::string(npuArch) == "3510");
}

int64_t GetDataTypeSize(DataType dtype)
{
    return static_cast<int64_t>(ge::GetSizeByDataType(dtype));
}

bool CopyOtherAttrs(const GNode& matchedNode, GNode& v3Node)
{
    int64_t opImplModeEnum = 0;
    if (matchedNode.GetAttr("_op_impl_mode_enum", opImplModeEnum) == GRAPH_SUCCESS) {
        FUSION_PASS_CHECK(v3Node.SetAttr("_op_impl_mode_enum", opImplModeEnum) != GRAPH_SUCCESS,
                          OPS_LOG_E(kPassName, "Set _op_impl_mode_enum failed."), return false);
    } else {
        OPS_LOG_W(kPassName, "Get _op_impl_mode_enum failed.");
    }

    AscendString userLabel;
    if (matchedNode.GetAttr("_user_stream_label", userLabel) == GRAPH_SUCCESS) {
        FUSION_PASS_CHECK(v3Node.SetAttr("_user_stream_label", userLabel) != GRAPH_SUCCESS,
                          OPS_LOG_E(kPassName, "Set _user_stream_label failed."), return false);
    }

    AscendString streamPriority;
    if (matchedNode.GetAttr("_user_stream_priority", streamPriority) == GRAPH_SUCCESS) {
        FUSION_PASS_CHECK(v3Node.SetAttr("_user_stream_priority", streamPriority) != GRAPH_SUCCESS,
                          OPS_LOG_E(kPassName, "Set _user_stream_priority failed."), return false);
    }

    AscendString scopeId;
    if (matchedNode.GetAttr("_super_kernel_scope", scopeId) == GRAPH_SUCCESS) {
        FUSION_PASS_CHECK(v3Node.SetAttr("_super_kernel_scope", scopeId) != GRAPH_SUCCESS,
                          OPS_LOG_E(kPassName, "Set _super_kernel_scope failed."), return false);
    }

    AscendString optionsValue;
    if (matchedNode.GetAttr("_super_kernel_options", optionsValue) == GRAPH_SUCCESS) {
        FUSION_PASS_CHECK(v3Node.SetAttr("_super_kernel_options", optionsValue) != GRAPH_SUCCESS,
                          OPS_LOG_E(kPassName, "Set _super_kernel_options failed."), return false);
    }

    AscendString aicoreNum;
    if (matchedNode.GetAttr("_op_aicore_num", aicoreNum) == GRAPH_SUCCESS) {
        FUSION_PASS_CHECK(v3Node.SetAttr("_op_aicore_num", aicoreNum) != GRAPH_SUCCESS,
                          OPS_LOG_E(kPassName, "Set _op_aicore_num failed."), return false);
    }

    AscendString vectorCoreNum;
    if (matchedNode.GetAttr("_op_vectorcore_num", vectorCoreNum) == GRAPH_SUCCESS) {
        FUSION_PASS_CHECK(v3Node.SetAttr("_op_vectorcore_num", vectorCoreNum) != GRAPH_SUCCESS,
                          OPS_LOG_E(kPassName, "Set _op_vectorcore_num failed."), return false);
    }

    return true;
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
    FUSION_PASS_CHECK(aNoBatch == bNoBatch, OPS_LOG_I(kPassName, "aBatch[%ld], bBatch[%ld]", aBatch, bBatch), return false);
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
    OPS_LOG_I(kPassName, "aSize[%lu], bSize[%lu], l1Size[%lu], coreNum[%i]", aSize, bSize, l1Size, coreNum);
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
    uint64_t shapeM = CeilAlign(shapeDtypeInfo.mDim, kBlockCube);
    uint64_t shapeN = CeilAlign(shapeDtypeInfo.nDim, kBlockCube);
    uint64_t shapeK = CeilAlign(shapeDtypeInfo.kDim, kBlockCube);
    uint64_t iterBatch = FloorDiv(l1Size, ((shapeM * shapeK + shapeK * shapeN) * shapeDtypeInfo.dtypeASize));
    FUSION_PASS_CHECK(iterBatch > FloorAlign(static_cast<uint64_t>(UINT32_MAX), kBasicAlign16),
                  OPS_LOG_I(kPassName, "iterBatch size is greater than floorAlign(UINT32_MAX, 16) or less than 0"), return false);
    uint64_t preCoreBatch = FloorDiv(batchCNum, static_cast<uint64_t>(coreNum));
    iterBatch = std::max(std::min(iterBatch, preCoreBatch), 1UL);
    uint64_t loopIndex = FloorDiv(batchCNum, iterBatch);
    return (iterBatch > 1 && loopIndex > coreNum * kMultiBatchThres);
}

bool CheckHitMultiBatchAL1FullLoad(BatchMatmulShapeDtypeInfo& shapeDtypeInfo, const TensorDesc& x1,
                                   const TensorDesc& x2, uint64_t batchCNum, int coreNum)
{
    if ((x1.GetDataType() != DT_FLOAT || x2.GetDataType() != DT_FLOAT) || shapeDtypeInfo.mDim != 1) {
        return false;
    }
    uint64_t shapeM = CeilAlign(shapeDtypeInfo.mDim, kBlockCube);
    uint64_t shapeN = CeilAlign(shapeDtypeInfo.nDim, kBlockCube);
    uint64_t shapeK = CeilAlign(shapeDtypeInfo.kDim, kBlockCube);
    uint64_t maxElements = 131008;
    uint64_t bBatch = maxElements / (shapeM * shapeK + shapeK * shapeN);
    if (bBatch != 1UL) {
        return false;
    }
    uint64_t aBatch = (maxElements - (shapeK * shapeN)) / (shapeM * shapeK);
    uint64_t preCoreBatch = FloorDiv(batchCNum, static_cast<uint64_t>(coreNum));
    aBatch = std::max(std::min(aBatch, preCoreBatch), 1UL);
    return aBatch >= 2UL;
}

bool CheckNotMeetV3Condition(const Shape& aShape, const Shape& bShape, int32_t coreNum,
                             BatchMatmulShapeInfo& shapeInfo, BatchMatmulShapeDtypeInfo& shapeDtypeInfo)
{
    FUSION_PASS_CHECK(!IsBatchEqual(aShape, bShape), OPS_LOG_I(kPassName, "The batchsizes are different."), return true);
    FUSION_PASS_CHECK(coreNum != 24, OPS_LOG_I(kPassName, "BMMV3 condition do not support the current SOC."), return true);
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
    FUSION_PASS_CHECK(perfBenefits, OPS_LOG_I(kPassName, "Hit batch_mat_mul_v3 shape of perf benefit."), return false);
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
    OPS_LOG_I(kPassName, "jgx_8 CheckShapeModeEnum entry, haveBias=%i", shapeInfo.haveBias); // jgx_del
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

    FUSION_PASS_CHECK(IsL1FullLoad(inputX1Tensor, inputX2Tensor, shapeDtypeInfo, coreNum, shapeInfo),
                  OPS_LOG_I(kPassName, "Hit batch_mat_mul_v3 l1 full-load"), return false);

    FUSION_PASS_CHECK(shapeInfo.haveBias, OPS_LOG_I(kPassName, "batch_mat_mul_v3 case does not support bias yet"),
                      return true);

    FUSION_PASS_CHECK(IsBatchEqual(aShape, bShape) &&
                      CheckHitMultiBatch(shapeDtypeInfo, GetBatchAllDim(aShape), coreNum, shapeInfo.l1Size) &&
                      CheckHitMultiBatchUnAligned(shapeDtypeInfo, shapeInfo),
                      OPS_LOG_I(kPassName, "Hit batch_mat_mul_v3 multi batch unAligned."), return false);
    FUSION_PASS_CHECK(IsBatchEqual(aShape, bShape) && (!shapeInfo.transX1 && !shapeInfo.transX2) && coreNum == 24 &&
                      CheckHitMultiBatchAL1FullLoad(shapeDtypeInfo, inputX1Tensor, inputX2Tensor,
                                                    GetBatchAllDim(aShape), coreNum),
                      OPS_LOG_I(kPassName, "Hit batch_mat_mul_v3 multi batch AL1 fullLoad."), return false);
    if (!shapeInfo.notBf16 && coreNum == 24) {
        int64_t batch = GetBatchAllDim(aShape);
        if (CheckMeetV3ConditionBf16(batch, shapeInfo, shapeDtypeInfo)) {
            return false;
        }
    }
    return CheckNotMeetV3Condition(aShape, bShape, coreNum, shapeInfo, shapeDtypeInfo);
}

bool IsUnknownShape(const Shape& shape)
{
    const auto dims = shape.GetDims();
    return std::any_of(dims.begin(), dims.end(), [](const int64_t dim) {
        return dim == ge::UNKNOWN_DIM || dim == ge::UNKNOWN_DIM_NUM || dim < 0;
    });
}

bool CheckFormatDtypes(const GNode& nodeMatmul, BatchMatmulShapeInfo& shapeInfo)
{
    OPS_LOG_I(kPassName, "jgx_6 CheckFormatDtypes entry"); // jgx_del
    TensorDesc inputX1Tensor;
    TensorDesc inputX2Tensor;
    TensorDesc outputTensor;
    nodeMatmul.GetInputDesc(kX1InputIdx, inputX1Tensor);
    nodeMatmul.GetInputDesc(kX2InputIdx, inputX2Tensor);
    nodeMatmul.GetOutputDesc(0, outputTensor);

    Format aFormat = static_cast<Format>(GetPrimaryFormat(inputX1Tensor.GetFormat()));
    Format bFormat = static_cast<Format>(GetPrimaryFormat(inputX2Tensor.GetFormat()));
    Format cFormat = static_cast<Format>(GetPrimaryFormat(outputTensor.GetFormat()));

    shapeInfo.isDynamic = (IsUnknownShape(inputX1Tensor.GetShape()) ||
                           IsUnknownShape(inputX2Tensor.GetShape()) ||
                           IsUnknownShape(outputTensor.GetShape()));
    shapeInfo.notNdFormat = (aFormat == FORMAT_FRACTAL_NZ) || (aFormat == FORMAT_FRACTAL_Z) ||
                            (bFormat == FORMAT_FRACTAL_NZ) || (bFormat == FORMAT_FRACTAL_Z) ||
                            (cFormat == FORMAT_FRACTAL_NZ) || (cFormat == FORMAT_FRACTAL_Z);

    shapeInfo.haveBias = nodeMatmul.GetInputsSize() > kBaseNodeNum;
    FUSION_PASS_CHECK(inputX1Tensor.GetDataType() != outputTensor.GetDataType() ||
                      inputX2Tensor.GetDataType() != outputTensor.GetDataType(),
                      OPS_LOG_I(kPassName, "bmm input dtypes are not the same which can not support batch_mat_mul_v3."),
                      return true);

    int64_t opImplModeEnum = -1;
    if (nodeMatmul.GetAttr("_op_impl_mode_enum", opImplModeEnum) != SUCCESS) {
        OPS_LOG_D(kPassName, "can't get opImplModeEnum.");
    }
    shapeInfo.dtypeFlag = (inputX1Tensor.GetDataType() == DT_FLOAT) ? kFp32Flag : kFp16Flag;

    shapeInfo.notFp16 = (inputX1Tensor.GetDataType() != DT_FLOAT16) || (outputTensor.GetDataType() != DT_FLOAT16);
    shapeInfo.notBf16 = (inputX1Tensor.GetDataType() != DT_BF16) || (outputTensor.GetDataType() != DT_BF16);
    shapeInfo.notFp32 = (inputX1Tensor.GetDataType() != DT_FLOAT) || (outputTensor.GetDataType() != DT_FLOAT);
    OPS_LOG_I(kPassName, "bmm input info, isDynamic: %i, haveBias: %i, notNdFormat: %i, notFp32: %i",
              shapeInfo.isDynamic, shapeInfo.haveBias, shapeInfo.notNdFormat, shapeInfo.notFp32);
    FUSION_PASS_CHECK(shapeInfo.isDynamic || shapeInfo.notNdFormat ||
                      (shapeInfo.notFp16 && shapeInfo.notBf16 && shapeInfo.notFp32),
                      OPS_LOG_I(kPassName, "bmm input info can not support batch_mat_mul_v3."), return true);
    return false;
}

void GetShapeInfo(const GNode& nodeMatmul, const PlatformInfo& platformInfo, int32_t coreNum,
                  BatchMatmulShapeInfo& shapeInfo)
{
    nodeMatmul.GetAttr("adj_x1", shapeInfo.transX1);
    nodeMatmul.GetAttr("adj_x2", shapeInfo.transX2);
    shapeInfo.l1Size = platformInfo.ai_core_spec.l1_size;
    shapeInfo.l2Size = platformInfo.soc_info.l2_size;

    std::string shapeStr;
    MakeShapeStr(nodeMatmul, shapeInfo, coreNum, shapeStr);
    shapeInfo.shapeStr = shapeStr;
    OPS_LOG_I(kPassName, "Shape string is %s.", shapeStr.c_str());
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
    OPS_LOG_I(kPassName, "jgx_7 CheckShape entry"); // jgx_del
    BatchMatmulShapeInfo shapeInfo;
    if (CheckFormatDtypes(nodeMatmul, shapeInfo)) {
        return true;
    }
    GetShapeInfo(nodeMatmul, platformInfo, coreNum, shapeInfo);
    FUSION_PASS_CHECK(CheckShapeIsInWhiteList(shapeInfo.shapeStr),
                  OPS_LOG_I(kPassName, "Hit batch_mat_mul_v3 case channel."), return false);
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

Status InferShape(const std::unique_ptr<Graph>& replaceGraph,
                 const std::vector<SubgraphInput>& subgraphInputs)
{
    OPS_LOG_D(kPassName, "Begin infershape for replacement.");
    std::vector<Shape> inputShapes;
    for (const auto& subgraphInput : subgraphInputs) {
        auto matchNode = subgraphInput.GetAllInputs().at(0);
        TensorDesc tensorDesc;
        matchNode.node.GetInputDesc(matchNode.index, tensorDesc);
        inputShapes.emplace_back(tensorDesc.GetShape());
    }
    return GeUtils::InferShape(*replaceGraph, inputShapes);
}

PatternUniqPtr BuildBatchMatMulPattern(const char* patternName)
{
    auto graphBuilder = es::EsGraphBuilder(patternName);
    auto x1 = graphBuilder.CreateInput(0);
    auto x2 = graphBuilder.CreateInput(1);

    es::EsTensorHolder y = es::BatchMatMul(x1, x2, false, false);

    auto graph = graphBuilder.BuildAndReset({y});
    auto pattern = std::make_unique<Pattern>(std::move(*graph));
    pattern->CaptureTensor({*y.GetProducer(), kCaptureTensorIdx});
    return pattern;
}

PatternUniqPtr BuildBatchMatMulV2Pattern(const char* patternName)
{
    auto graphBuilder = es::EsGraphBuilder(patternName);
    auto x1 = graphBuilder.CreateInput(0);
    auto x2 = graphBuilder.CreateInput(1);

    es::EsTensorHolder y = es::BatchMatMulV2(x1, x2, nullptr, false, false);

    auto graph = graphBuilder.BuildAndReset({y});
    auto pattern = std::make_unique<Pattern>(std::move(*graph));
    pattern->CaptureTensor({*y.GetProducer(), kCaptureTensorIdx});
    return pattern;
}

PatternUniqPtr BuildBatchMatMulV2WithBiasPattern(const char* patternName)
{
    auto graphBuilder = es::EsGraphBuilder(patternName);
    auto x1 = graphBuilder.CreateInput(0);
    auto x2 = graphBuilder.CreateInput(1);
    auto bias = graphBuilder.CreateInput(2);

    es::EsTensorHolder y = es::BatchMatMulV2(x1, x2, bias, false, false);

    auto graph = graphBuilder.BuildAndReset({y});
    auto pattern = std::make_unique<Pattern>(std::move(*graph));
    pattern->CaptureTensor({*y.GetProducer(), kCaptureTensorIdx});
    return pattern;
}

} // namespace

std::vector<PatternUniqPtr> BatchMatMulToBatchMatmulV3FusionPass::Patterns()
{
    OPS_LOG_I(kPassName, "jgx_1 Patterns entry"); // jgx_del
    std::vector<PatternUniqPtr> patternGraphs;
    patternGraphs.emplace_back(BuildBatchMatMulPattern("pattern_batchmatmul"));
    patternGraphs.emplace_back(BuildBatchMatMulV2Pattern("pattern_batchmatmulv2"));
    patternGraphs.emplace_back(BuildBatchMatMulV2WithBiasPattern("pattern_batchmatmulv2_bias"));
    return patternGraphs;
}

bool BatchMatMulToBatchMatmulV3FusionPass::MeetRequirements(
    const std::unique_ptr<MatchResult>& matchResult)
{
    FUSION_PASS_CHECK(!IsTargetPlatform(),
                    OPS_LOG_I(kPassName, "Not target platform."), return false);
    OPS_LOG_I(kPassName, "jgx_2 MeetRequirements entry"); // jgx_del
    NodeIo nodeIo;
    FUSION_PASS_CHECK(matchResult->GetCapturedTensor(kCaptureTensorIdx, nodeIo) != SUCCESS,
                      OPS_LOG_E(kPassName, "Failed to get captured tensor."), return false);
    GNode matchedNode = nodeIo.node;

    PlatformInfo platformInfo;
    OptionalInfo optionalInfo;
    FUSION_PASS_CHECK(PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(platformInfo, optionalInfo) != SUCCESS,
                      OPS_LOG_I(kPassName, "Can't get platformInfo."), return false);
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
    OPS_LOG_I(kPassName, "jgx_3 coreNum=%u supportL12btBf16=%i", coreNum, supportL12btBf16); // jgx_del

    bool haveBias = matchedNode.GetInputsSize() > kBaseNodeNum;

    if (!supportL12btBf16) {
        OPS_LOG_I(kPassName, "jgx_4 !supportL12btBf16 branch, haveBias=%i", haveBias); // jgx_del
        if (haveBias) {
            TensorDesc biasDesc;
            matchedNode.GetInputDesc(kBiasInputIdx, biasDesc);
            const Shape& biasShape = biasDesc.GetShape();
            int64_t biasSize = biasShape.GetDimNum();
            FUSION_PASS_CHECK(biasSize != 3, OPS_LOG_I(kPassName, "batch_mat_mul_v3 expects bias dimension to be 3."),
                        return false);
        } else {
            FUSION_PASS_CHECK(CheckShape(matchedNode, coreNum, platformInfo),
                      OPS_LOG_I(kPassName, "dyn shape or this shape do not need to change."), return false);
        }
        FUSION_PASS_CHECK(!supportL0c2Out || !supportOut2L1Nd2Nz || supportL0c2Ub || supportFixPipeL0c2Ub,
                      OPS_LOG_I(kPassName, "bmm to bmmv3 does not support in this platform."), return false);
    }

    FUSION_PASS_CHECK(!CheckInputDtype(matchedNode),
                      OPS_LOG_W(kPassName, "Input data type must be FP16, BF16, FP32 or INT8 when TransferOpTypeV1V2ToV3."),
                      return false);

    OPS_LOG_I(kPassName, "jgx_5 MeetRequirements return true, will do Replacement"); // jgx_del
    return true;
}

std::unique_ptr<Graph> BatchMatMulToBatchMatmulV3FusionPass::Replacement(
    const std::unique_ptr<MatchResult>& matchResult)
{
    NodeIo nodeIo;
    FUSION_PASS_CHECK(matchResult->GetCapturedTensor(kCaptureTensorIdx, nodeIo) != SUCCESS,
                      OPS_LOG_E(kPassName, "Failed to get captured tensor in Replacement."), return nullptr);
    GNode matchedNode = nodeIo.node;

    std::vector<ge::fusion::SubgraphInput> subgraphInputs;
    matchResult->ToSubgraphBoundary()->GetAllInputs(subgraphInputs);

    std::vector<Shape> inputShapes;
    std::vector<DataType> inputDtypes;
    std::vector<Format> inputFormats;
    GetInputsInfo(subgraphInputs, inputShapes, inputDtypes, inputFormats);

    bool transX1 = false;
    bool transX2 = false;
    FUSION_PASS_CHECK(matchedNode.GetAttr("adj_x1", transX1) != GRAPH_SUCCESS,
                      OPS_LOG_E(kPassName, "Get adj_x1 from BatchMatMul failed."), return nullptr);
    FUSION_PASS_CHECK(matchedNode.GetAttr("adj_x2", transX2) != GRAPH_SUCCESS,
                      OPS_LOG_E(kPassName, "Get adj_x2 from BatchMatMul failed."), return nullptr);

    bool enableHf32 = false;
    int64_t opImplModeEnum = 0;
    if (matchedNode.GetAttr("_op_impl_mode_enum", opImplModeEnum) == SUCCESS) {
        enableHf32 = (static_cast<uint64_t>(opImplModeEnum) & 0x40UL) != 0UL;
    }

    bool haveBias = matchedNode.GetInputsSize() > kBaseNodeNum;
    OPS_LOG_I(kPassName, "jgx_9 Replacement entry, transX1=%i transX2=%i haveBias=%i enableHf32=%i",
              transX1, transX2, haveBias, enableHf32); // jgx_del

    auto replaceGraphBuilder = es::EsGraphBuilder("replacement");

    auto rX1 = replaceGraphBuilder.CreateInput(0, "x1", inputDtypes[0], inputFormats[0],
                                                inputShapes[0].GetDims());
    auto rX2 = replaceGraphBuilder.CreateInput(1, "x2", inputDtypes[1], inputFormats[1],
                                                inputShapes[1].GetDims());

    int64_t offsetX = 0;
    es::EsTensorHolder rY;
    if (haveBias) {
        auto rBias = replaceGraphBuilder.CreateInput(kBiasInputIdx, "bias", inputDtypes[kBiasInputIdx],
                                                     inputFormats[kBiasInputIdx],
                                                     inputShapes[kBiasInputIdx].GetDims());
        rY = es::BatchMatMulV3(rX1, rX2, rBias, nullptr, transX1, transX2, offsetX, enableHf32);
    } else {
        rY = es::BatchMatMulV3(rX1, rX2, nullptr, nullptr, transX1, transX2, offsetX, enableHf32);
    }

    GNode v3Node = *rY.GetProducer();
    TensorDesc inputDesc;
    int32_t inputSize = static_cast<int32_t>(matchedNode.GetInputsSize());
    for (int32_t i = 0; i < inputSize; i++) {
        if (matchedNode.GetInputDesc(i, inputDesc) == GRAPH_SUCCESS) {
            v3Node.UpdateInputDesc(i, inputDesc);
        }
    }

    TensorDesc outputDesc;
    FUSION_PASS_CHECK(matchedNode.GetOutputDesc(0, outputDesc) != GRAPH_SUCCESS,
                      OPS_LOG_E(kPassName, "Get output tensor desc failed."), return nullptr);
    FUSION_PASS_CHECK(v3Node.UpdateOutputDesc(0, outputDesc) != GRAPH_SUCCESS,
                      OPS_LOG_E(kPassName, "Update output tensor desc failed."), return nullptr);

    FUSION_PASS_CHECK(!CopyOtherAttrs(matchedNode, v3Node),
                      OPS_LOG_E(kPassName, "Copy other attrs failed."), return nullptr);

    std::unique_ptr<Graph> replaceGraph = replaceGraphBuilder.BuildAndReset({rY});

    if (InferShape(replaceGraph, subgraphInputs) != SUCCESS) {
        OPS_LOG_E(kPassName, "Infershape for replacement failed.");
        return nullptr;
    }

    return std::move(replaceGraph);
}

REG_FUSION_PASS(BatchMatMulToBatchMatmulV3FusionPass).Stage(IsTargetPlatform() ? 
                CustomPassStage::kCompatibleInherited :CustomPassStage::kInvalid);
} // namespace ops