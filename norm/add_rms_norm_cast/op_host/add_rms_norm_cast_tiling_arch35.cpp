/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file add_rms_norm_cast_regbase_tiling.cpp
 * \brief
 */

#include <limits>

#include "add_rms_norm_cast_tiling.h"
#include "norm/norm_common/op_host/norm_tiling_check_common.h"

namespace optiling {
using namespace NormCheck;

constexpr uint64_t X1_INDEX = 0;
constexpr uint64_t X2_INDEX = 1;
constexpr uint64_t GAMMA_INDEX = 2;
constexpr uint64_t Y1_INDEX = 0;
constexpr uint64_t Y2_INDEX = 1;
constexpr uint64_t RSTD_INDEX = 2;
constexpr uint64_t X_INDEX = 3;
constexpr uint64_t EPS_ATTR_INDEX = 0;

constexpr uint32_t LOG_2 = 2;
constexpr uint32_t NUM_TWO = 2;
constexpr uint32_t MAX_DIM_CNT = 8;
constexpr uint32_t WORKSPACE_COUNT = 1;
constexpr uint32_t ALING_FACTOR_512 = 512;
constexpr uint32_t DEFAULT_SYS_WORKSPACE = 16 * 1024 * 1024;
constexpr uint32_t UB_RESERVE_FOR_RSTDALIGN = 1024;
constexpr uint32_t DOUBLE_BUFFER_NUM = 2;
constexpr uint32_t ULONG_BIT_LEN = 64;

constexpr uint32_t QUE_MODE_NORMAL_NUM = 4;
constexpr uint32_t LEVEL_BUFFER_CNT = 3;
constexpr uint32_t MULTI_FACTOR_2 = 2;
constexpr uint32_t SMOOTH_SCALE1_BIN_OFFSET = 1;
constexpr uint32_t NDDMA_BETTER_STAGE = 512;

ge::graphStatus AddRmsNormCastRegbaseTiling::CheckDtypeVaild(ge::DataType& srcDtype,
                                                             std::vector<ge::DataType>& supportDtypeList,
                                                             string srcName)
{
    for (const auto& supportedDtype : supportDtypeList) {
        if (supportedDtype == srcDtype) {
            return ge::GRAPH_SUCCESS;
        }
    }
    OP_LOGE(nodeName.c_str(), "Dtype check invalid, %s dtype is %s, not in supportDtypeList.", srcName.c_str(),
            Ops::Base::ToString(srcDtype).c_str());
    return ge::GRAPH_FAILED;
}

bool AddRmsNormCastRegbaseTiling::CheckShapeNull()
{
    OP_LOGD(nodeName.c_str(), "Enter AddRmsNormCastRegbaseTiling CheckShapeNull.");
    const gert::StorageShape* x1Shape = context_->GetInputShape(X1_INDEX);
    const gert::StorageShape* x2Shape = context_->GetInputShape(X2_INDEX);
    const gert::StorageShape* gammaShape = context_->GetInputShape(GAMMA_INDEX);
    const gert::StorageShape* y1Shape = context_->GetOutputShape(Y1_INDEX);
    const gert::StorageShape* y2Shape = context_->GetOutputShape(Y2_INDEX);
    const gert::StorageShape* rstdShape = context_->GetOutputShape(RSTD_INDEX);
    const gert::StorageShape* xShape = context_->GetOutputShape(X_INDEX);

    OP_CHECK_IF((nullptr == x1Shape) || (nullptr == x2Shape) || (nullptr == gammaShape) || (nullptr == y1Shape) ||
                    (nullptr == y2Shape) || (nullptr == rstdShape) || (nullptr == xShape),
                , return false);
    return true;
}

bool AddRmsNormCastRegbaseTiling::CheckInputShapeDim()
{
    OP_LOGD(nodeName.c_str(), "Enter AddRmsNormCastRegbaseTiling CheckInputShapeDim.");
    const gert::StorageShape* x1Shape = context_->GetInputShape(X1_INDEX);
    const gert::StorageShape* x2Shape = context_->GetInputShape(X2_INDEX);

    // Check rank and negative dimensions.
    size_t x1DimNum = x1Shape->GetStorageShape().GetDimNum();
    size_t x2DimNum = x2Shape->GetStorageShape().GetDimNum();
    OP_CHECK_IF(
        (x1DimNum > MAX_DIM_CNT) || (x2DimNum > MAX_DIM_CNT),
        OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON(
            nodeName.c_str(), "x1 and x2", (std::to_string(x1DimNum) + " and " + std::to_string(x2DimNum)).c_str(),
            "The shape dims of x1 and x2 should be less than or equal to 8"),
        return false);
    OP_CHECK_IF(!CheckDimBiggerZero(x1Shape, x1DimNum, nodeName, "x1"), , return false);
    OP_CHECK_IF(!CheckDimBiggerZero(x2Shape, x2DimNum, nodeName, "x2"), , return false);
    return true;
}

bool AddRmsNormCastRegbaseTiling::CheckInputShapeValue()
{
    OP_LOGD(nodeName.c_str(), "Enter AddRmsNormCastRegbaseTiling CheckInputShapeValue.");
    const gert::StorageShape* x1Shape = context_->GetInputShape(X1_INDEX);
    const gert::StorageShape* x2Shape = context_->GetInputShape(X2_INDEX);
    const gert::StorageShape* gammaShape = context_->GetInputShape(GAMMA_INDEX);
    const gert::StorageShape* y1Shape = context_->GetOutputShape(Y1_INDEX);
    const gert::StorageShape* y2Shape = context_->GetOutputShape(Y2_INDEX);
    const gert::StorageShape* xShape = context_->GetOutputShape(X_INDEX);

    // Check x1&x2&y1&y2&x's shape should be equal
    if (!NormCheck::CheckShapeSame(x1Shape, x2Shape, nodeName, "x1", "x2")) {
        return false;
    };
    if (!NormCheck::CheckShapeSame(x1Shape, y1Shape, nodeName, "x1", "y1")) {
        return false;
    };
    if (!NormCheck::CheckShapeSame(x1Shape, y2Shape, nodeName, "x1", "y2")) {
        return false;
    };
    if (!NormCheck::CheckShapeSame(x1Shape, xShape, nodeName, "x1", "x")) {
        return false;
    };

    // Check gamma should be last few dim of x
    if (!NormCheck::CheckShapeBC(x1Shape, gammaShape, nodeName, "x1", "gamma")) {
        return false;
    };

    // When the norm dims (covered by gamma) of x1 contain 0, rstd is the only valid output:
    // one NaN is written per row, so its shape size must equal the row num of x1.
    const gert::StorageShape* rstdShape = context_->GetOutputShape(RSTD_INDEX);
    size_t x1DimNum = x1Shape->GetStorageShape().GetDimNum();
    size_t gammaDimNum = gammaShape->GetStorageShape().GetDimNum();
    bool normDimZero = false;
    for (size_t i = x1DimNum - gammaDimNum; i < x1DimNum; i++) {
        if (x1Shape->GetStorageShape().GetDim(i) == 0) {
            normDimZero = true;
            break;
        }
    }
    if (normDimZero) {
        // Bound the FP32 output byte size before multiplying or narrowing to int64_t.
        constexpr uint64_t MAX_RSTD_ELEMENTS = static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) /
                                               sizeof(float);
        uint64_t numM = 1;
        for (size_t i = 0; i < x1DimNum - gammaDimNum; i++) {
            const int64_t dim = x1Shape->GetStorageShape().GetDim(i);
            OP_CHECK_IF(dim < 0 || (numM != 0 && static_cast<uint64_t>(dim) > MAX_RSTD_ELEMENTS / numM),
                        OP_LOGE(nodeName.c_str(), "Empty reduction rstd byte size exceeds the int64_t limit."),
                        return false);
            numM *= static_cast<uint64_t>(dim);
        }
        OP_CHECK_IF(static_cast<uint64_t>(rstdShape->GetStorageShape().GetShapeSize()) != numM,
                    OP_LOGE(nodeName.c_str(),
                            "Shape size check invalid, rstd shape size is %lu, should be equal to the row num of x1 "
                            "%lu when the norm dims of x1 are 0.",
                            static_cast<uint64_t>(rstdShape->GetStorageShape().GetShapeSize()), numM),
                    return false);
    }

    return true;
}

bool AddRmsNormCastRegbaseTiling::CheckInputDtype()
{
    OP_LOGD(nodeName.c_str(), "Enter AddRmsNormCastRegbaseTiling CheckInputDtype.");
    std::vector<ge::DataType> supportedXGammaDtypes = {ge::DataType::DT_FLOAT16, ge::DataType::DT_BF16,
                                                       ge::DataType::DT_FLOAT};

    ge::DataType x1Dtype = context_->GetInputTensor(X1_INDEX)->GetDataType();
    ge::DataType x2Dtype = context_->GetInputTensor(X2_INDEX)->GetDataType();
    ge::DataType gammaDtype = context_->GetInputTensor(GAMMA_INDEX)->GetDataType();
    if ((x1Dtype != x2Dtype) || (x1Dtype != gammaDtype)) {
        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(nodeName.c_str(), "x1, x2 and gamma",
                                               (Ops::Base::ToString(x1Dtype) + ", " + Ops::Base::ToString(x2Dtype) +
                                                " and " + Ops::Base::ToString(gammaDtype))
                                                   .c_str(),
                                               "The dtypes of x1, x2 and gamma should be the same");
        return false;
    }

    return true;
}

ge::graphStatus AddRmsNormCastRegbaseTiling::SetInputParams()
{
    OP_LOGD(nodeName.c_str(), "Enter AddRmsNormCastRegbaseTiling SetInputParams.");
    // Set input dim
    const gert::Shape x1Shape = context_->GetInputShape(X1_INDEX)->GetStorageShape();
    const gert::Shape gammaShape = context_->GetInputShape(GAMMA_INDEX)->GetStorageShape();
    size_t x1DimNum = x1Shape.GetDimNum();
    size_t gammaDimNum = gammaShape.GetDimNum();
    uint64_t numM = 1;
    uint64_t numN = 1;
    for (size_t i = 0; i < x1DimNum - gammaDimNum; i++) {
        numM *= x1Shape.GetDim(i);
    }
    for (size_t i = 0; i < gammaDimNum; i++) {
        numN *= gammaShape.GetDim(i);
    }
    tilingParams.numM = numM;
    tilingParams.numN = numN;

    // Set input dtype
    auto xDataType = context_->GetInputTensor(X1_INDEX)->GetDataType();
    tilingParams.xDtypeSize = GetSizeByDataType(xDataType);
    tilingParams.ubBlockSize = Ops::Base::GetUbBlockSize(context_);
    tilingParams.b32BlockNum = tilingParams.ubBlockSize / sizeof(float);
    tilingParams.xDtypeAlignNum = tilingParams.ubBlockSize / tilingParams.xDtypeSize;
    tilingParams.xReduceAlignNum = ALING_FACTOR_512 / tilingParams.xDtypeSize;
    tilingParams.vecLength = Ops::Base::GetVRegSize(context_) / sizeof(float);

    // Set input attr
    auto attrs = context_->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context_, attrs);
    const float* epsilon = attrs->GetFloat(EPS_ATTR_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, epsilon);
    tilingParams.epsilon = *epsilon;
    tilingParams.needRun = true;
    // 空张量(reduce empty):归一化维为 0 且行数 > 0,仅需按行向 rstd 填 NaN,y1/y2/x 为空不写
    if ((0 == numN) && (0 < numM)) {
        tilingParams.isReduceEmpty = true;
    }
    // numM == 0: all outputs are empty, no need to run.
    if (0 == numM) {
        tilingParams.needRun = false;
    }
    tilingParams.avgFactor = (0 == numN) ? 0.0f : 1.0f / static_cast<float>(numN);
    tilingParams.isNddma = numN >= NDDMA_BETTER_STAGE ? 0 : 1;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AddRmsNormCastRegbaseTiling::GetShapeAttrsInfo()
{
    OP_LOGD(nodeName.c_str(), "Enter AddRmsNormCastRegbaseTiling GetShapeAttrsInfo.");
    OP_CHECK_IF(!CheckShapeNull(), OP_LOGE(nodeName.c_str(), "The not optional input is null."),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(!CheckInputShapeDim(), OP_LOGE(nodeName.c_str(), "The input shape dim is invalid."),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(!CheckInputShapeValue(), OP_LOGE(nodeName.c_str(), "The input shape relationship is invalid."),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(!CheckInputDtype(), OP_LOGE(nodeName.c_str(), "The input dtype is invalid."), return ge::GRAPH_FAILED);
    OP_CHECK_IF(ge::GRAPH_SUCCESS != SetInputParams(), OP_LOGE(nodeName.c_str(), "Set input shape failed."),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AddRmsNormCastRegbaseTiling::GetPlatformInfo()
{
    OP_LOGD(nodeName.c_str(), "Enter AddRmsNormCastRegbaseTiling GetPlatformInfo.");
    auto compileInfo = reinterpret_cast<const AddRmsNormCastCompileInfo*>(context_->GetCompileInfo());
    if (compileInfo == nullptr) {
        OP_LOGD(nodeName.c_str(), "GetPlatformInfo return nullptr, need re get later.");
        tilingParams.needGetCompileInfo = true;
    } else {
        tilingParams.totalCoreNum = compileInfo->totalCoreNum;
        tilingParams.maxUbSize = compileInfo->totalUbSize;
        tilingParams.needGetCompileInfo = false;
    }
    return ge::GRAPH_SUCCESS;
}

bool AddRmsNormCastRegbaseTiling::IsCapable() { return true; }

/* *
 * @brief: Cal base UB total size
 * @param M dim Num
 * @param N dim Num
 * @return Bytes of UBSize
 */
uint64_t AddRmsNormCastRegbaseTiling::CalUBTotalSize(uint64_t baseM, uint64_t baseN,
                                                     const uint32_t tilingType = TILING_TYPE_NORMAL)
{
    uint64_t baseMB32Align = Ops::Base::CeilAlign(baseM, tilingParams.b32BlockNum);
    uint64_t baseNReduceAlign = Ops::Base::CeilAlign(baseN, tilingParams.xReduceAlignNum);
    uint64_t baseNDtypeAlign = Ops::Base::CeilAlign(baseN, tilingParams.xDtypeAlignNum);
    uint64_t reduceSumBufLen = baseNReduceAlign / (2 * tilingParams.vecLength);
    uint64_t reduceSumBufLenAlign = Ops::Base::CeilAlign(reduceSumBufLen, tilingParams.b32BlockNum);
    // 每个 level 缓冲的 fp32 元素数取 kernel 侧 RmsNorm::ONCE_VECTOR_SIZE(=256 @ 950)，
    // 与 LevelMergeRstd 的 count 参数及 level1/2/3Buf_ 分配保持严格一致；该数值与 GetVRegSize()(=256B) 相同，
    // 故用平台接口直接表达，而非按 vreg 个数推算。
    uint64_t onceVectorSize = Ops::Base::GetVRegSize(context_);

    uint64_t totalSize;

    if (TILING_TYPE_NORMAL == tilingType) {
        totalSize = LEVEL_BUFFER_CNT * baseM * baseNReduceAlign * tilingParams.xDtypeSize + // x1/x2/xout
                    1 * baseM * baseNReduceAlign * sizeof(float) +           // xoutTmp(alloc bigger than use)
                    1 * reduceSumBufLenAlign * sizeof(float) +               // reduceBuf
                    1 * baseNReduceAlign * tilingParams.xDtypeSize +         // gamma(alloc bigger than use)
                    1 * baseM * baseNReduceAlign * sizeof(float) +           // y1(alloc bigger than use)
                    1 * baseM * baseNReduceAlign * tilingParams.xDtypeSize + // y2(alloc bigger than use)
                    1 * baseMB32Align * sizeof(float);                       // rstd
    } else {
        totalSize = LEVEL_BUFFER_CNT * baseNReduceAlign * tilingParams.xDtypeSize + // x1/x2/xout
                    1 * baseNReduceAlign * sizeof(float) +                          // xoutTmp(alloc bigger than use)
                    1 * reduceSumBufLenAlign * sizeof(float) +                      // reduceBuf
                    1 * baseNDtypeAlign * tilingParams.xDtypeSize +                 // gamma
                    1 * baseNDtypeAlign * sizeof(float) +                           // y1(alloc bigger than use)
                    1 * baseNDtypeAlign * tilingParams.xDtypeSize +                 // y2
                    1 * tilingParams.b32BlockNum * sizeof(float) +                  // rstd
                    LEVEL_BUFFER_CNT * onceVectorSize * sizeof(float) +             // levelbuf
                    1 * tilingParams.vecLength * sizeof(float);                     // tempBuf
    }

    return totalSize;
}

ge::graphStatus AddRmsNormCastRegbaseTiling::SetTilingParams()
{
    OP_LOGD(nodeName.c_str(), "Enter AddRmsNormCastRegbaseTiling SetTilingParams.");
    uint64_t tmpUBSize;
    // Full Load with High-Performance Sum
    tilingParams.baseN = tilingParams.numN;
    tilingParams.baseNDtypeAlign = Ops::Base::CeilAlign(tilingParams.baseN, tilingParams.xDtypeAlignNum);
    tmpUBSize = tilingParams.maxUbSize - UB_RESERVE_FOR_RSTDALIGN -
                (tilingParams.baseNDtypeAlign * tilingParams.xDtypeSize);

    // Calculate with binary add
    uint64_t binAddQuotient = tilingParams.baseNDtypeAlign == 0 ?
                                  1 :
                                  (1L << (ULONG_BIT_LEN - 1 - __builtin_clzl(tilingParams.baseNDtypeAlign)));
    binAddQuotient = (binAddQuotient == tilingParams.baseNDtypeAlign) ? binAddQuotient / NUM_TWO : binAddQuotient;
    uint64_t binAddBufferOneline = Ops::Base::CeilAlign(
        (binAddQuotient + tilingParams.vecLength - 1) / tilingParams.vecLength, tilingParams.b32BlockNum);

    // binary add 阈值由 VL 派生：VL_FP32 * VL_FP32 * 2 * 2 (= 16384 @ 950)
    uint64_t fullLoadRMax = tilingParams.vecLength * tilingParams.vecLength * NUM_TWO * NUM_TWO;
    if (tmpUBSize > 0 && tilingParams.baseNDtypeAlign <= fullLoadRMax) {
        tilingParams.baseM = tmpUBSize /
                             (tilingParams.baseNDtypeAlign * tilingParams.xDtypeSize * DOUBLE_BUFFER_NUM *
                                  QUE_MODE_NORMAL_NUM +
                              tilingParams.baseNDtypeAlign * sizeof(float) * DOUBLE_BUFFER_NUM +
                              tilingParams.baseNDtypeAlign * sizeof(float) + sizeof(float) * (DOUBLE_BUFFER_NUM + 1) +
                              binAddBufferOneline * sizeof(float));
    }
    if (tilingParams.baseM >= 1 && tilingParams.mPerCore > 1) { // Meets hign performance && Meets no single_n
        tilingParams.baseM = std::min(tilingParams.baseM, tilingParams.mPerCore);
        tilingParams.powerSplit = binAddQuotient;
        tilingParams.tilingType = TILING_TYPE_HIGN_PERFORMANCE;
        return ge::GRAPH_SUCCESS;
    }

    // 1. No cut
    tmpUBSize = CalUBTotalSize(tilingParams.mPerCore, tilingParams.numN);
    if (tmpUBSize < tilingParams.maxUbSize) {
        tilingParams.baseM = tilingParams.mPerCore;
        tilingParams.baseN = tilingParams.numN;
        tilingParams.tilingType = (tilingParams.mPerCore > 1) ? TILING_TYPE_NORMAL : TILING_TYPE_MAGIC_AND_WONDERFUL;
        return ge::GRAPH_SUCCESS;
    }

    // 2. Cut m
    tmpUBSize = CalUBTotalSize(1, tilingParams.numN);
    if (tmpUBSize <= tilingParams.maxUbSize) {
        tilingParams.baseN = tilingParams.numN;
        uint64_t justNUBSize = CalUBTotalSize(0, tilingParams.baseN);
        uint64_t rstdCount = 1; // rstd
        uint64_t rstdRemainUBSize = rstdCount * tilingParams.ubBlockSize;
        // Note: CalUBTotalSize(M, N) can be see as:
        //       CalUBTotalSize(M, N) = rstdCount*AlignB32(M) + b*Align1(N) + c*M*Align2(N)
        //       CalUBTotalSize(1, N) = rstdCount*BLOCK_SIZE + b*Align1(N) + c*Align2(N)
        //       CalUBTotalSize(0, N) = b*Align1(N)
        // Note:
        //       rstdCount*M*sizeof(float) + b*Align1(N) + c*M*Align2(N) ~= UBSize - rstdCount*BLOCK_SIZE
        //       baseM ~= (UBSize - rstdCount*BLOCK_SIZE - b*Align1(N)) / (c*Align2(N) + rstdCount*sizeof(float))
        //       baseM ~= (UBSize - rstdCount*BLOCK_SIZE - CalUBTotalSize(0, N)) /
        //                (CalUBTotalSize(1, N) - rstdCount*BLOCK_SIZE - CalUBTotalSize(0, N) + rstdCount*sizeof(float))
        tilingParams.baseM = 1;
        if (rstdRemainUBSize + justNUBSize <= tilingParams.maxUbSize) {
            tilingParams.baseM = (tilingParams.maxUbSize - rstdRemainUBSize - justNUBSize) /
                                 (tmpUBSize - rstdRemainUBSize - justNUBSize + rstdCount * sizeof(float));
        }
        tilingParams.tilingType = (tilingParams.mPerCore > 1) ? TILING_TYPE_NORMAL : TILING_TYPE_MAGIC_AND_WONDERFUL;
        return ge::GRAPH_SUCCESS;
    }

    // 3. Cut n
    tilingParams.powerLoop = 1;
    tmpUBSize = CalUBTotalSize(1, tilingParams.xReduceAlignNum, TILING_TYPE_SPILT);
    if (tmpUBSize <= tilingParams.maxUbSize) {
        uint64_t tmpPower = tilingParams.xReduceAlignNum;
        while (CalUBTotalSize(1, tmpPower * MULTI_FACTOR_2, TILING_TYPE_SPILT) <= tilingParams.maxUbSize) {
            tmpPower *= MULTI_FACTOR_2;
        }
        tilingParams.powerSplit = tmpPower;
        uint64_t tmpLoop = 1;
        while (tmpLoop * MULTI_FACTOR_2 * tilingParams.powerSplit <= tilingParams.numN) {
            tmpLoop *= MULTI_FACTOR_2;
        }
        tilingParams.powerLoop = tmpLoop;
        tilingParams.baseM = 1;
        tilingParams.baseN = tilingParams.powerSplit;
        tilingParams.tilingType = TILING_TYPE_SPILT;
        return ge::GRAPH_SUCCESS;
    }

    OP_LOGE(nodeName.c_str(), "Can not find one tiling.");
    return ge::GRAPH_FAILED;
}

ge::graphStatus AddRmsNormCastRegbaseTiling::DoOpTiling()
{
    OP_LOGD(nodeName.c_str(), "Enter AddRmsNormCastRegbaseTiling DoOpTiling.");
    if (tilingParams.needGetCompileInfo) {
        auto ascendcPlatform = platform_ascendc::PlatformAscendC(context_->GetPlatformInfo());
        ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, tilingParams.maxUbSize);
        tilingParams.totalCoreNum = ascendcPlatform.GetCoreNumAiv();
    }

    if (tilingParams.isReduceEmpty) {
        // 空张量(reduce empty)兜底:把 rstd 当一维 numM 个 fp32,host 多核切分 + 定每循环元素数,
        // kernel 侧按行填 NaN(Duplicate 一次、循环复用 buffer 搬出)
        constexpr int64_t SINGLE_CORE_MIN_BYTES = 32 * 1024; // 每核活量不满 32KB 不单独开,封顶物理核数
        int64_t rows = static_cast<int64_t>(tilingParams.numM);
        constexpr int64_t SINGLE_CORE_MIN_ELEMENTS = SINGLE_CORE_MIN_BYTES / sizeof(float);
        // ceil(rows / elementsPerCore), without a potentially overflowing byte product or addition.
        int64_t blockNum = rows / SINGLE_CORE_MIN_ELEMENTS + (rows % SINGLE_CORE_MIN_ELEMENTS != 0);
        if (blockNum > static_cast<int64_t>(tilingParams.totalCoreNum)) {
            blockNum = static_cast<int64_t>(tilingParams.totalCoreNum);
        }
        if (blockNum < 1) {
            blockNum = 1;
        }
        tilingParams.usedCoreNum = static_cast<uint64_t>(blockNum);
        tilingParams.mPerCore = static_cast<uint64_t>(rows / blockNum + (rows % blockNum != 0));
        tilingParams.mLastCore = static_cast<uint64_t>(rows -
                                                       (blockNum - 1) * static_cast<int64_t>(tilingParams.mPerCore));
        int64_t perLoopMax = static_cast<int64_t>(tilingParams.maxUbSize - UB_RESERVE_FOR_RSTDALIGN) /
                             static_cast<int64_t>(sizeof(float));
        int64_t chunk = (perLoopMax < static_cast<int64_t>(tilingParams.mPerCore)) ?
                            perLoopMax :
                            static_cast<int64_t>(tilingParams.mPerCore);
        int64_t elemsPerBlock = static_cast<int64_t>(tilingParams.b32BlockNum);
        int64_t rowsPerLoop = chunk / elemsPerBlock * elemsPerBlock;
        if (rowsPerLoop < 1) {
            rowsPerLoop = static_cast<int64_t>(tilingParams.mPerCore);
        }
        tilingParams.rowsPerLoop = static_cast<uint64_t>(rowsPerLoop);
        SetTilingData();
        return ge::GRAPH_SUCCESS;
    }

    tilingParams.mPerCore = Ops::Base::CeilDiv(tilingParams.numM, tilingParams.totalCoreNum);
    tilingParams.usedCoreNum = Ops::Base::CeilDiv(tilingParams.numM, tilingParams.mPerCore);
    tilingParams.mLastCore = tilingParams.numM - (tilingParams.usedCoreNum - 1) * tilingParams.mPerCore;

    ge::graphStatus res = SetTilingParams();
    OP_CHECK_IF(ge::GRAPH_SUCCESS != res, , return res);

    // Set align params
    tilingParams.baseNDtypeAlign = Ops::Base::CeilAlign(tilingParams.baseN, tilingParams.xDtypeAlignNum);
    tilingParams.baseNReduceAlign = Ops::Base::CeilAlign(tilingParams.baseN, tilingParams.xReduceAlignNum);

    if (TILING_TYPE_NORMAL == tilingParams.tilingType || TILING_TYPE_MAGIC_AND_WONDERFUL == tilingParams.tilingType) {
        uint64_t tmpPower = std::floor(std::log(tilingParams.baseNReduceAlign) / std::log(LOG_2));
        tilingParams.powerSplit = std::pow(LOG_2, tmpPower);
    }

    SetTilingData();
    PrintTilingData();
    return ge::GRAPH_SUCCESS;
}

void AddRmsNormCastRegbaseTiling::SetTilingData()
{
    tilingData.set_numM(tilingParams.numM);
    tilingData.set_numN(tilingParams.numN);
    tilingData.set_baseM(tilingParams.baseM);
    tilingData.set_baseN(tilingParams.baseN);
    tilingData.set_baseNDtypeAlign(tilingParams.baseNDtypeAlign);
    tilingData.set_baseNReduceAlign(tilingParams.baseNReduceAlign);
    tilingData.set_powerSplit(tilingParams.powerSplit);
    tilingData.set_powerLoop(tilingParams.powerLoop);
    tilingData.set_mPerCore(tilingParams.mPerCore);
    tilingData.set_mLastCore(tilingParams.mLastCore);
    tilingData.set_epsilon(tilingParams.epsilon);
    tilingData.set_avgFactor(tilingParams.avgFactor);
    tilingData.set_isNddma(tilingParams.isNddma);
    tilingData.set_rowsPerLoop(tilingParams.rowsPerLoop);
}

void AddRmsNormCastRegbaseTiling::PrintTilingData()
{
    OP_LOGI(nodeName.c_str(),
            "TilingData numM: %lu, numN: %lu, baseM: %lu, baseN: %lu, "
            "baseNDtypeAlign: %lu, baseNReduceAlign: %lu, powerSplit: %lu, powerLoop: %lu, "
            "mPerCore: %lu, mLastCore: %lu, "
            "epsilon: %f, avgFactor: %f, isNddma: %u.",
            tilingData.get_numM(), tilingData.get_numN(), tilingData.get_baseM(), tilingData.get_baseN(),
            tilingData.get_baseNDtypeAlign(), tilingData.get_baseNReduceAlign(), tilingData.get_powerSplit(),
            tilingData.get_powerLoop(), tilingData.get_mPerCore(), tilingData.get_mLastCore(), tilingData.get_epsilon(),
            tilingData.get_avgFactor(), tilingData.get_isNddma());
}

ge::graphStatus AddRmsNormCastRegbaseTiling::DoLibApiTiling() { return ge::GRAPH_SUCCESS; }

ge::graphStatus AddRmsNormCastRegbaseTiling::GetWorkspaceSize()
{
    tilingParams.workspaceSize = 0;
    if (TILING_TYPE_SPILT == tilingParams.tilingType) {
        const uint64_t workspaceCount = WORKSPACE_COUNT;
        const uint64_t usedCoreNum = tilingParams.usedCoreNum;
        const uint64_t numN = tilingParams.numN;

        // check： workspaceCount * usedCoreNum * numN * sizeof(float) < UINT64_MAX
        const uint64_t maxAllowed = std::numeric_limits<uint64_t>::max() / workspaceCount / usedCoreNum / sizeof(float);
        if (numN > maxAllowed) {
            OP_LOGE(nodeName.c_str(), "Overflow detected: numN is %lu.", numN);
            return ge::GRAPH_FAILED;
        }
        tilingParams.workspaceSize = WORKSPACE_COUNT * tilingParams.usedCoreNum * tilingParams.numN * sizeof(float);
    } else if (TILING_TYPE_MAGIC_AND_WONDERFUL == tilingParams.tilingType) {
        tilingParams.workspaceSize = tilingParams.usedCoreNum * MIGIC_AND_WONDERFUL_BYTES;
    }

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AddRmsNormCastRegbaseTiling::PostTiling()
{
    if (tilingParams.tilingType == TILING_TYPE_MAGIC_AND_WONDERFUL && tilingParams.needRun) {
        context_->SetScheduleMode(1);
        OP_LOGD(nodeName.c_str(), "SetScheduleMode = 1.");
    }
    OP_LOGD(nodeName.c_str(), "Tiling usedCoreNum is %lu.", tilingParams.usedCoreNum);
    context_->SetBlockDim(tilingParams.usedCoreNum);
    tilingData.SaveToBuffer(context_->GetRawTilingData()->GetData(), context_->GetRawTilingData()->GetCapacity());
    context_->GetRawTilingData()->SetDataSize(tilingData.GetDataSize());
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context_->GetPlatformInfo());

    OP_LOGW(nodeName.c_str(), "Tiling usrWorkspaceSize is %lu.", tilingParams.workspaceSize);

    size_t usrWorkspaceSize = tilingParams.workspaceSize;
    size_t sysWorkSpaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    size_t* currentWorkspace = context_->GetWorkspaceSizes(1);
    currentWorkspace[0] = usrWorkspaceSize + sysWorkSpaceSize;
    return ge::GRAPH_SUCCESS;
}

uint64_t AddRmsNormCastRegbaseTiling::GetTilingKey() const
{
    if (tilingParams.isReduceEmpty) {
        OP_LOGI(nodeName.c_str(), "TilingKey is %lu.", TILING_KEY_REDUCE_EMPTY);
        return TILING_KEY_REDUCE_EMPTY;
    }
    uint64_t tilingKey = TILING_OFFSET_REGBASE;
    tilingKey += tilingParams.tilingType;

    if (!tilingParams.needRun) {
        tilingKey = TILING_KEY_UNRUN;
    }
    OP_LOGI(nodeName.c_str(), "TilingKey is %lu.", tilingKey);
    return tilingKey;
}
} // namespace optiling
