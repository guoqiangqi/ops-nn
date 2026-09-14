/* *
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file swiglu_group_quant_grad_with_dual_axis_regbase.h
 * \brief Fused SwiGLU + grouped dual-axis MX quantization kernel for Ascend950 (regbase)
 */

#ifndef OPS_NN_SWIGLU_GROUP_QUANT_GRAD_WITH_DUAL_AXIS_REGBASE_H
#define OPS_NN_SWIGLU_GROUP_QUANT_GRAD_WITH_DUAL_AXIS_REGBASE_H

#define FLOAT_OVERFLOW_MODE_CTRL 60

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "../inc/platform.h"
#include "../inc/kernel_utils.h"
#include "swiglu_group_quant_grad_with_dual_axis_tilingdata.h"

namespace SwigluGroupQuantGradWithDualAxisMx {
using namespace AscendC;

constexpr int64_t DB_BUFFER = 2;
constexpr int64_t DIGIT_TWO = 2;
constexpr int64_t DIGIT_THREE = 3;
constexpr uint16_t NAN_CUSTOMIZATION = 0x7f81;

constexpr uint32_t MAX_EXP_FOR_FP32 = 0x7f800000;
constexpr int16_t SHR_NUM_FOR_BF16 = 7;
constexpr int16_t SHR_NUM_FOR_FP32 = 23;
constexpr uint32_t FP8_E4M3_MAX = 0x3b124925;
constexpr uint32_t FP8_E5M2_MAX = 0x37924925;
constexpr float FLOAT_MAX = 3.402823466e38F;

constexpr uint16_t ABS_MASK_FOR_16BIT = 0x7fff;
constexpr uint32_t MAN_MASK_FLOAT = 0x007fffff;
constexpr uint32_t FP32_EXP_BIAS_CUBLAS = 0x00007f00;
constexpr uint32_t MAX_EXP_FOR_FP8_IN_FP32 = 0x000000ff;
constexpr uint32_t EXP_254 = 0x000000fe;
constexpr uint32_t HALF_FOR_MAN = 0x00400000;
constexpr uint32_t VF_LEN_FP32 = platform::GetVRegSize() / sizeof(float);
constexpr uint32_t VF_LEN_B16 = platform::GetVRegSize() / sizeof(half);
constexpr uint32_t VF_LEN_B16_DOUBLE = VF_LEN_B16 * DIGIT_TWO;
constexpr int64_t BLOCK_SIZE = 32;
constexpr int64_t DOUBLE_BLOCK_SIZE = 64;
constexpr int64_t TILE_N = 128;
constexpr int64_t TILE_M = 64;
constexpr int64_t UB_BLOCK_SIZE = platform::GetUbBlockSize();
constexpr int64_t FP32_BLOCK_ELEMENTS = 8;
constexpr int64_t NUMPY_PAIRWISE_LEAF_SIZE = 128;
constexpr int64_t SIMD_PAIRWISE_VECTOR_MIN_COUNT = 512;
constexpr int64_t MAX_PAIRWISE_DEPTH = 16;
constexpr int64_t GRAD_WEIGHT_CHUNK = 2048;

static constexpr Reg::CastTrait CAST_X_TO_FP32_ZERO = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                                                       Reg::MaskMergeMode::ZEROING, AscendC::RoundMode::UNKNOWN};
static constexpr Reg::CastTrait CAST_X_TO_FP32_ONE = {Reg::RegLayout::ONE, Reg::SatMode::UNKNOWN,
                                                      Reg::MaskMergeMode::ZEROING, AscendC::RoundMode::UNKNOWN};

static constexpr Reg::CastTrait CAST_FP32_TO_FP16_BF16 = {Reg::RegLayout::ZERO, Reg::SatMode::NO_SAT,
                                                          Reg::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};
static constexpr AscendC::Reg::CastTrait CAST_32_TO_80 = {AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::SAT,
                                                          AscendC::Reg::MaskMergeMode::ZEROING,
                                                          AscendC::RoundMode::CAST_RINT};
static constexpr AscendC::Reg::CastTrait CAST_32_TO_81 = {AscendC::Reg::RegLayout::ONE, AscendC::Reg::SatMode::SAT,
                                                          AscendC::Reg::MaskMergeMode::ZEROING,
                                                          AscendC::RoundMode::CAST_RINT};
static constexpr AscendC::Reg::CastTrait CAST_32_TO_82 = {AscendC::Reg::RegLayout::TWO, AscendC::Reg::SatMode::SAT,
                                                          AscendC::Reg::MaskMergeMode::ZEROING,
                                                          AscendC::RoundMode::CAST_RINT};
static constexpr AscendC::Reg::CastTrait CAST_32_TO_83 = {AscendC::Reg::RegLayout::THREE, AscendC::Reg::SatMode::SAT,
                                                          AscendC::Reg::MaskMergeMode::ZEROING,
                                                          AscendC::RoundMode::CAST_RINT};

template <typename xDtype, typename y1Dtype, uint64_t hasGroupIndex, uint64_t hasWeight,
          uint64_t hasYOrigin, uint64_t hasClampLimit>
class SwigluGroupQuantGradWithDualAxisMxBase {

public:
    __aicore__ inline SwigluGroupQuantGradWithDualAxisMxBase(
        const SwigluGroupQuantGradWithDualAxisMxTilingData* tilingData, TPipe* pipe)
        : tilingData_(tilingData), pipe_(pipe){};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR yGrad, GM_ADDR weight, GM_ADDR yOrigin, GM_ADDR groupIndex,
                                GM_ADDR gradX, GM_ADDR gradWeight, GM_ADDR y1, GM_ADDR mxScale1, GM_ADDR y2, GM_ADDR mxScale2);
    __aicore__ inline void Process();

private:
    __aicore__ inline void InitParams();
    static __aicore__ inline void SplitBlocks(int64_t blockCount, int64_t coreIdx, int64_t coreCount,
                                               int64_t &loopCount, int64_t &blockOffset);
    __aicore__ inline void CopyIn(int64_t absRowStart, int64_t colOffsetAB, int64_t calcRow, int64_t calcColAB);
    __aicore__ inline void CopyInYGrad(int64_t absRowStart, int64_t colOffsetAB, int64_t calcRow, int64_t calcColAB);
    __aicore__ inline void CopyInWeight(int64_t absRowStart, int64_t calcRow);
    __aicore__ inline void ComputeSwigluBackward(uint16_t dataLenAB, uint16_t blockCount, __ubuf__ xDtype* actAddr,
                                                 __ubuf__ xDtype* gateAddr, __ubuf__ xDtype* yGradAddr,
                                                 __ubuf__ float* weightAddr, __ubuf__ xDtype* gradXAddr,
                                                 uint32_t rowWidth);
    __aicore__ inline void ProcessGradWeight();
    static __aicore__ inline void ComputeGradWeightProduct(__ubuf__ xDtype* gradYAddr,
                                                             __ubuf__ xDtype* yOriginAddr,
                                                             __ubuf__ float* productAddr, uint32_t count);
    static __aicore__ inline void ComputePairwiseLeafVf(__ubuf__ float* dataAddr, int64_t start, int64_t count);
    static __aicore__ inline float NumpyPairwiseSumLeaf(__ubuf__ float* dataAddr, int64_t start, int64_t count);
    static __aicore__ inline float NumpyPairwiseSumVectorized(__ubuf__ float* dataAddr, int64_t count);
    static __aicore__ inline float NumpyPairwiseSum(__ubuf__ float* dataAddr, int64_t count);
    template <HardEvent event>
    static __aicore__ inline void Synchronize()
    {
        TEventID eventId = GetTPipePtr()->AllocEventID<event>();
        SetFlag<event>(eventId);
        WaitFlag<event>(eventId);
        GetTPipePtr()->ReleaseEventID<event>(eventId);
    }
    __aicore__ inline void PadZeroM(__ubuf__ xDtype* gradXAddr, uint32_t num);
    __aicore__ inline void ComputeScaleCuBLAS(uint16_t dataLen, uint16_t blockCount, __ubuf__ xDtype* xAddr,
                                              __ubuf__ uint8_t* mxScaleA1Addr, __ubuf__ uint8_t* mxScaleA2Addr,
                                              __ubuf__ uint16_t* mxScale1ReciprocalAddr, __ubuf__ uint8_t* mxScale2Addr,
                                              __ubuf__ uint16_t* mxScale2ReciprocalAddr, int64_t dataLenAB,
                                              __ubuf__ uint8_t* y1Addr);
    __aicore__ inline void ComputeScaleCuBLASSecondLast(uint16_t dataLen, uint32_t localInvDtypeMax,
                                                        __ubuf__ uint16_t* mxScale2ReciprocalAddr,
                                                        __ubuf__ uint8_t* mxScale2Addr);
    __aicore__ inline void ComputeScaleCuBLASForSlot(
        __ubuf__ uint16_t* maxReadAddr, __ubuf__ uint16_t* reciprocalWriteAddr, Reg::RegTensor<uint8_t>& scale8,
        Reg::RegTensor<uint32_t>& invMax, Reg::RegTensor<uint32_t>& manMaskReg, Reg::RegTensor<uint32_t>& expMaskReg,
        Reg::RegTensor<uint32_t>& zero32Reg, Reg::RegTensor<uint32_t>& scaleBiasReg, Reg::RegTensor<uint32_t>& nan32Reg,
        Reg::RegTensor<uint32_t>& fp8Nan32Reg, Reg::MaskReg& maskAll, Reg::MaskReg& maskAll32, Reg::MaskReg& maskB16);
    __aicore__ inline void ComputeY2ToFP8(uint16_t dataLen, uint16_t blockCount, __ubuf__ xDtype* xAddr,
                                          __ubuf__ uint16_t* mxScale2ReciprocalAddr, __ubuf__ uint8_t* y2Addr);
    __aicore__ inline void CopyQuantOutput(GlobalTensor<uint8_t>& output, LocalTensor<uint8_t>& local,
                                                   int64_t offsetA, int64_t offsetB, int64_t blockCount,
                                                   int64_t dataLenAB, int64_t rowWidth);
    __aicore__ inline void CopyOut(int64_t yOffsetA, int64_t yOffsetB, int64_t scale1OutOffset,
                                   int64_t scale2OutOffsetA, int64_t scale2OutOffsetB, int64_t blockCount,
                                   int64_t blockCountAlign, int64_t dataLenAB, int64_t rowWidth);

protected:
    static constexpr Reg::CastTrait castTraitFp32toYdtype = {Reg::RegLayout::ZERO, Reg::SatMode::SAT,
                                                             Reg::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};
    static constexpr Reg::CastTrait castTraitFp32toYdtypeOne = {Reg::RegLayout::ONE, Reg::SatMode::SAT,
                                                                Reg::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};
    static constexpr Reg::CastTrait castTraitFp32toYdtypeTwo = {Reg::RegLayout::TWO, Reg::SatMode::SAT,
                                                                Reg::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};
    static constexpr Reg::CastTrait castTraitFp32toYdtypeThree = {Reg::RegLayout::THREE, Reg::SatMode::SAT,
                                                                  Reg::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};

private:
    const SwigluGroupQuantGradWithDualAxisMxTilingData* tilingData_;

    TPipe* pipe_;
    TQue<QuePosition::VECIN, 1> inQueue_;
    TQue<QuePosition::VECIN, 1> yGradQueue_;
    TQue<QuePosition::VECIN, 1> weightQueue_;
    TBuf<TPosition::VECCALC> gradXBuf_;
    TQue<QuePosition::VECOUT, 1> outQueue1_;
    TQue<QuePosition::VECOUT, 1> outQueue2_;
    TQue<QuePosition::VECOUT, 1> mxScaleQueue1_;
    TQue<QuePosition::VECOUT, 1> mxScaleQueue2_;
    TBuf<TPosition::VECCALC> mxScale1ReciprocalBuf_;
    TBuf<TPosition::VECCALC> mxScale2ReciprocalBuf_;

    GlobalTensor<xDtype> xGm_;
    GlobalTensor<xDtype> yGradGm_;
    GlobalTensor<xDtype> yOriginGm_;
    GlobalTensor<float> weightGm_;
    GlobalTensor<float> gradWeightGm_;
    GlobalTensor<int64_t> groupIndexGm_;
    GlobalTensor<uint8_t> yGm1_;
    GlobalTensor<uint8_t> mxScaleGm1_;
    GlobalTensor<uint8_t> yGm2_;
    GlobalTensor<uint8_t> mxScaleGm2_;

    int64_t blockIdx_ = 0;
    int64_t ubRowLen_ = 0;
    int64_t ubRowLenTail_ = 0;
    int64_t ubRowCount_ = 0;
    int64_t dimNeg1ScaleNum_ = 0;
    float alpha_ = 1.702f;
    float limit_ = 7.0f;
    float bias_ = 1.0f;
    int64_t inHalfSize_ = 0;
    int64_t dimN_ = 0;
    int64_t dimGradX_ = 0;

    int64_t oneBlockCountB16_ = UB_BLOCK_SIZE / sizeof(xDtype);
};

template <typename xDtype, typename y1Dtype, uint64_t hasGroupIndex, uint64_t hasWeight,
          uint64_t hasYOrigin, uint64_t hasClampLimit>
__aicore__ inline void
SwigluGroupQuantGradWithDualAxisMxBase<xDtype, y1Dtype, hasGroupIndex, hasWeight, hasYOrigin, hasClampLimit>::InitParams()
{
    blockIdx_ = GetBlockIdx();
    ubRowLen_ = tilingData_->tileN;
    ubRowLenTail_ = tilingData_->dimN % ubRowLen_ == 0 ? ubRowLen_ : tilingData_->dimN % ubRowLen_;
    ubRowCount_ = tilingData_->tileM;
    alpha_ = tilingData_->alpha;
    if constexpr (hasClampLimit == static_cast<uint64_t>(1)) {
        limit_ = tilingData_->clampLimit;
    }
    bias_ = tilingData_->bias;
    dimN_ = tilingData_->dimN;
    dimGradX_ = dimN_ * DIGIT_TWO;

}

template <typename xDtype, typename y1Dtype, uint64_t hasGroupIndex, uint64_t hasWeight,
          uint64_t hasYOrigin, uint64_t hasClampLimit>
__aicore__ inline void
SwigluGroupQuantGradWithDualAxisMxBase<xDtype, y1Dtype, hasGroupIndex, hasWeight, hasYOrigin, hasClampLimit>::Init(
    GM_ADDR x, GM_ADDR yGrad, GM_ADDR weight, GM_ADDR yOrigin, GM_ADDR groupIndex, GM_ADDR gradX,
    GM_ADDR gradWeight, GM_ADDR y1, GM_ADDR mxScale1, GM_ADDR y2, GM_ADDR mxScale2)
{
    (void)gradX;
#if (__NPU_ARCH__ == 3510)
    AscendC::SetCtrlSpr<FLOAT_OVERFLOW_MODE_CTRL, FLOAT_OVERFLOW_MODE_CTRL>(0);
#endif

    InitParams();

    xGm_.SetGlobalBuffer((__gm__ xDtype*)(x));
    yGradGm_.SetGlobalBuffer((__gm__ xDtype*)(yGrad));
    if constexpr (hasWeight == static_cast<uint64_t>(1)) {
        weightGm_.SetGlobalBuffer((__gm__ float*)(weight));
        weightGm_.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    }
    if constexpr (hasYOrigin == static_cast<uint64_t>(1)) {
        yOriginGm_.SetGlobalBuffer((__gm__ xDtype*)(yOrigin));
        yOriginGm_.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    }
    if constexpr (hasWeight == static_cast<uint64_t>(1) && hasYOrigin == static_cast<uint64_t>(1)) {
        gradWeightGm_.SetGlobalBuffer((__gm__ float*)(gradWeight));
    }
    if constexpr (hasGroupIndex == static_cast<uint64_t>(1)) {
        groupIndexGm_.SetGlobalBuffer((__gm__ int64_t*)(groupIndex));
        groupIndexGm_.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    }
    xGm_.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    yGradGm_.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    yGm1_.SetGlobalBuffer((__gm__ uint8_t*)(y1));
    mxScaleGm1_.SetGlobalBuffer((__gm__ uint8_t*)(mxScale1));
    yGm2_.SetGlobalBuffer((__gm__ uint8_t*)(y2));
    mxScaleGm2_.SetGlobalBuffer((__gm__ uint8_t*)(mxScale2));

    inHalfSize_ = ubRowLen_ * ubRowCount_;
    int64_t inBufferSize = inHalfSize_ * static_cast<int64_t>(sizeof(xDtype));
    int64_t gradXBufferSize = inHalfSize_ * DIGIT_TWO * static_cast<int64_t>(sizeof(xDtype));
    // Four DIST_INTLV_B8 stores start at 0/128/256/384 and each may cover 512 bytes.
    int64_t mxScale2BufferSize = (ubRowLen_ * DIGIT_TWO) * ((ubRowCount_ / DOUBLE_BLOCK_SIZE) * DIGIT_THREE) +
                                 DIGIT_TWO * VF_LEN_FP32;
    int64_t mxScale1BufferSize = ubRowCount_ * UB_BLOCK_SIZE;
    int64_t tmpScale2BufferSize = (ubRowLen_ * DIGIT_TWO) * ((ubRowCount_ / DOUBLE_BLOCK_SIZE) * DIGIT_TWO) *
                                  static_cast<int64_t>(sizeof(xDtype));
    pipe_->InitBuffer(inQueue_, DB_BUFFER, inBufferSize * DIGIT_TWO);
    pipe_->InitBuffer(yGradQueue_, DB_BUFFER, inBufferSize);
    if constexpr (hasWeight == static_cast<uint64_t>(1)) {
        pipe_->InitBuffer(weightQueue_, DB_BUFFER, ubRowCount_ * static_cast<int64_t>(sizeof(float)));
    }
    pipe_->InitBuffer(gradXBuf_, gradXBufferSize);
    pipe_->InitBuffer(outQueue1_, DB_BUFFER, inHalfSize_ * DIGIT_TWO);
    pipe_->InitBuffer(outQueue2_, DB_BUFFER, inHalfSize_ * DIGIT_TWO);
    pipe_->InitBuffer(mxScaleQueue1_, DB_BUFFER, mxScale1BufferSize * DIGIT_TWO);
    pipe_->InitBuffer(mxScaleQueue2_, DB_BUFFER, mxScale2BufferSize);
    pipe_->InitBuffer(mxScale1ReciprocalBuf_, mxScale1BufferSize);
    pipe_->InitBuffer(mxScale2ReciprocalBuf_, tmpScale2BufferSize);
}

template <typename xDtype, typename y1Dtype, uint64_t hasGroupIndex, uint64_t hasWeight,
          uint64_t hasYOrigin, uint64_t hasClampLimit>
__aicore__ inline void
SwigluGroupQuantGradWithDualAxisMxBase<xDtype, y1Dtype, hasGroupIndex, hasWeight, hasYOrigin, hasClampLimit>::SplitBlocks(
    int64_t blockCount, int64_t coreIdx, int64_t coreCount, int64_t &loopCount, int64_t &blockOffset)
{
    int64_t activeCores = blockCount < coreCount ? blockCount : coreCount;
    if (coreIdx >= activeCores) {
        return;
    }
    int64_t headCores = blockCount % activeCores;
    int64_t blocksPerCore = blockCount / activeCores;
    loopCount = blocksPerCore + (coreIdx < headCores ? 1 : 0);
    blockOffset = coreIdx * blocksPerCore + (coreIdx < headCores ? coreIdx : headCores);
}

template <typename xDtype, typename y1Dtype, uint64_t hasGroupIndex, uint64_t hasWeight,
          uint64_t hasYOrigin, uint64_t hasClampLimit>
__aicore__ inline void
SwigluGroupQuantGradWithDualAxisMxBase<xDtype, y1Dtype, hasGroupIndex, hasWeight, hasYOrigin, hasClampLimit>::Process()
{
    const int64_t numGroups = hasGroupIndex == 1 ? tilingData_->numGroups : 1;
    const int64_t keepRows = tilingData_->keepRows;
    dimNeg1ScaleNum_ = ops::CeilDiv(dimGradX_, DOUBLE_BLOCK_SIZE) * DIGIT_TWO;
    const int64_t dimNBlockNum = tilingData_->nTiles;
    const int64_t totalCoreNum = tilingData_->usedCoreNum;
    if (blockIdx_ >= totalCoreNum) {
        return;
    }

    int64_t coreRotateOffset = 0;
    for (int64_t g = 0; g < numGroups; ++g) {
        int64_t groupStart = 0;
        int64_t groupEnd = keepRows;
        if constexpr (hasGroupIndex == 1) {
            groupStart = g > 0 ? groupIndexGm_.GetValue(g - 1) : 0;
            groupEnd = groupIndexGm_.GetValue(g);
        }
        const int64_t groupRows = groupEnd - groupStart;
        if (groupRows <= 0) {
            continue;
        }
        const int64_t scale2GmRowOffset =
            (hasGroupIndex == 1 ? groupStart / DOUBLE_BLOCK_SIZE + g : 0) * DIGIT_TWO;
        const int64_t dimMSplitG = ops::CeilDiv(groupRows, ubRowCount_);
        const int64_t blockCountG = dimMSplitG * dimNBlockNum;

        int64_t loopPerCoreG = 0;
        int64_t blockOffsetG = 0;
        int64_t coreIdxInGroup = blockIdx_;
        const int64_t activeCores = blockCountG < totalCoreNum ? blockCountG : totalCoreNum;
        if constexpr (hasGroupIndex == 1) {
            coreIdxInGroup = blockIdx_ - coreRotateOffset;
            if (coreIdxInGroup < 0) {
                coreIdxInGroup += totalCoreNum;
            }
            coreRotateOffset = (coreRotateOffset + activeCores) % totalCoreNum;
        }
        SplitBlocks(blockCountG, coreIdxInGroup, totalCoreNum, loopPerCoreG, blockOffsetG);
        const int64_t dimMTailG = groupRows % ubRowCount_ == 0 ? ubRowCount_ : groupRows % ubRowCount_;

        for (int64_t i = 0; i < loopPerCoreG; ++i) {
            const int64_t blockInGroup = blockOffsetG + i;
            const int64_t rowBlockIdx = blockInGroup / dimNBlockNum;
            const int64_t colBlockIdx = blockInGroup % dimNBlockNum;
            const int64_t calcColAB = colBlockIdx == dimNBlockNum - 1 ? ubRowLenTail_ : ubRowLen_;
            const int64_t calcRow = rowBlockIdx == dimMSplitG - 1 ? dimMTailG : ubRowCount_;
            const int64_t absRowStart = groupStart + rowBlockIdx * ubRowCount_;
            const int64_t colOffsetAB = colBlockIdx * ubRowLen_;
            const int64_t colOffsetGradX = colOffsetAB * DIGIT_TWO;

            CopyIn(absRowStart, colOffsetAB, calcRow, calcColAB);
            CopyInYGrad(absRowStart, colOffsetAB, calcRow, calcColAB);
            if constexpr (hasWeight == 1) {
                CopyInWeight(absRowStart, calcRow);
            }

            LocalTensor<xDtype> xLocal = inQueue_.template DeQue<xDtype>();
            LocalTensor<xDtype> yGradLocal = yGradQueue_.template DeQue<xDtype>();
            LocalTensor<xDtype> gradXLocal = gradXBuf_.template Get<xDtype>();
            auto actAddr = (__ubuf__ xDtype*)xLocal.GetPhyAddr();
            auto gateAddr = (__ubuf__ xDtype*)xLocal[inHalfSize_].GetPhyAddr();
            auto yGradAddr = (__ubuf__ xDtype*)yGradLocal.GetPhyAddr();
            LocalTensor<float> weightLocal;
            __ubuf__ float* weightAddr = nullptr;
            if constexpr (hasWeight == 1) {
                weightLocal = weightQueue_.template DeQue<float>();
                weightAddr = (__ubuf__ float*)weightLocal.GetPhyAddr();
            }
            auto gradXAddr = (__ubuf__ xDtype*)gradXLocal.GetPhyAddr();
            const uint32_t calcPadRowAlign = ops::CeilDiv(calcRow, DOUBLE_BLOCK_SIZE) * DOUBLE_BLOCK_SIZE;
            const uint32_t rowWidth = ops::CeilDiv(calcColAB * DIGIT_TWO,
                                                   static_cast<int64_t>(VF_LEN_B16)) * VF_LEN_B16;
            ComputeSwigluBackward(static_cast<uint16_t>(calcColAB), static_cast<uint16_t>(calcRow), actAddr,
                                  gateAddr, yGradAddr, weightAddr, gradXAddr, rowWidth);
            inQueue_.template FreeTensor(xLocal);
            yGradQueue_.template FreeTensor(yGradLocal);
            if constexpr (hasWeight == 1) {
                weightQueue_.template FreeTensor(weightLocal);
            }

            const int64_t outOffsetA = absRowStart * dimGradX_ + colOffsetAB;
            const int64_t outOffsetB = absRowStart * dimGradX_ + dimN_ + colOffsetAB;
            if (calcRow % DOUBLE_BLOCK_SIZE != 0) {
                const uint32_t padRows = calcPadRowAlign - calcRow;
                PadZeroM(gradXAddr + calcRow * rowWidth, padRows * rowWidth);
            }
            LocalTensor<uint8_t> mxScale1 = mxScaleQueue1_.template AllocTensor<uint8_t>();
            LocalTensor<uint8_t> mxScale2 = mxScaleQueue2_.template AllocTensor<uint8_t>();
            LocalTensor<uint8_t> y1 = outQueue1_.template AllocTensor<uint8_t>();
            LocalTensor<uint8_t> y2 = outQueue2_.template AllocTensor<uint8_t>();
            LocalTensor<uint16_t> scale1Reciprocal = mxScale1ReciprocalBuf_.template Get<uint16_t>();
            LocalTensor<uint16_t> scale2Reciprocal = mxScale2ReciprocalBuf_.template Get<uint16_t>();
            auto y1Addr = (__ubuf__ uint8_t*)y1.GetPhyAddr();
            auto y2Addr = (__ubuf__ uint8_t*)y2.GetPhyAddr();
            auto scaleA1Addr = (__ubuf__ uint8_t*)mxScale1.GetPhyAddr();
            auto scaleB1Addr = (__ubuf__ uint8_t*)mxScale1[ubRowCount_ * UB_BLOCK_SIZE].GetPhyAddr();
            auto scale2Addr = (__ubuf__ uint8_t*)mxScale2.GetPhyAddr();
            auto scale1RecipAddr = (__ubuf__ uint16_t*)scale1Reciprocal.GetPhyAddr();
            auto scale2RecipAddr = (__ubuf__ uint16_t*)scale2Reciprocal.GetPhyAddr();

            ComputeScaleCuBLAS(static_cast<uint16_t>(rowWidth), static_cast<uint16_t>(calcPadRowAlign), gradXAddr,
                               scaleA1Addr, scaleB1Addr, scale1RecipAddr, scale2Addr, scale2RecipAddr,
                               calcColAB, y1Addr);
            for (int64_t blk = 0; blk < calcPadRowAlign / BLOCK_SIZE; ++blk) {
                const int64_t offset = blk * BLOCK_SIZE * rowWidth;
                ComputeY2ToFP8(static_cast<uint16_t>(rowWidth), static_cast<uint16_t>(BLOCK_SIZE),
                               gradXAddr + offset, scale2RecipAddr + blk * rowWidth, y2Addr + offset);
            }
            mxScaleQueue1_.template EnQue(mxScale1);
            mxScaleQueue2_.template EnQue(mxScale2);
            outQueue1_.template EnQue(y1);
            outQueue2_.template EnQue(y2);

            const int64_t scale1Offset = absRowStart * dimNeg1ScaleNum_ + colOffsetAB / BLOCK_SIZE;
            const int64_t scale2RowIdx = scale2GmRowOffset + rowBlockIdx * ubRowCount_ / BLOCK_SIZE;
            const int64_t scale2OffsetA = scale2RowIdx * dimGradX_ + colOffsetGradX;
            const int64_t scale2OffsetB = scale2OffsetA + dimN_ * DIGIT_TWO;
            CopyOut(outOffsetA, outOffsetB, scale1Offset, scale2OffsetA, scale2OffsetB, calcRow,
                    calcPadRowAlign, calcColAB, rowWidth);
        }
    }
    if constexpr (hasWeight == 1 && hasYOrigin == 1) {
        ProcessGradWeight();
    }
}

template <typename xDtype, typename y1Dtype, uint64_t hasGroupIndex, uint64_t hasWeight,
          uint64_t hasYOrigin, uint64_t hasClampLimit>
__aicore__ inline void SwigluGroupQuantGradWithDualAxisMxBase<xDtype, y1Dtype, hasGroupIndex, hasWeight, hasYOrigin, hasClampLimit>::CopyIn(int64_t absRowStart,
                                                                                 int64_t colOffsetAB, int64_t calcRow,
                                                                                 int64_t calcColAB)
{
    int64_t xRowStride = DIGIT_TWO * dimN_;

    LocalTensor<xDtype> xLocal = inQueue_.template AllocTensor<xDtype>();

    DataCopyExtParams copyParams = {0, 0, 0, 0, 0};
    DataCopyPadExtParams<xDtype> padParams = {false, 0, 0, 0};
    copyParams.blockCount = static_cast<uint16_t>(calcRow);
    copyParams.blockLen = static_cast<uint32_t>(calcColAB * static_cast<int64_t>(sizeof(xDtype)));
    copyParams.srcStride = static_cast<uint32_t>((xRowStride - calcColAB) * static_cast<int64_t>(sizeof(xDtype)));

    int64_t leftGmOffset = absRowStart * xRowStride + colOffsetAB;
    DataCopyPad(xLocal, xGm_[leftGmOffset], copyParams, padParams);

    int64_t rightGmOffset = leftGmOffset + dimN_;
    DataCopyPad(xLocal[inHalfSize_], xGm_[rightGmOffset], copyParams, padParams);

    inQueue_.template EnQue(xLocal);
}

template <typename xDtype, typename y1Dtype, uint64_t hasGroupIndex, uint64_t hasWeight,
          uint64_t hasYOrigin, uint64_t hasClampLimit>
__aicore__ inline void
SwigluGroupQuantGradWithDualAxisMxBase<xDtype, y1Dtype, hasGroupIndex, hasWeight, hasYOrigin, hasClampLimit>::CopyInYGrad(
    int64_t absRowStart, int64_t colOffsetAB, int64_t calcRow, int64_t calcColAB)
{
    int64_t yGradRowStride = dimN_;

    LocalTensor<xDtype> yGradLocal = yGradQueue_.template AllocTensor<xDtype>();

    DataCopyExtParams copyParams = {0, 0, 0, 0, 0};
    DataCopyPadExtParams<xDtype> padParams = {false, 0, 0, 0};
    copyParams.blockCount = static_cast<uint16_t>(calcRow);
    copyParams.blockLen = static_cast<uint32_t>(calcColAB * static_cast<int64_t>(sizeof(xDtype)));
    copyParams.srcStride = static_cast<uint32_t>((yGradRowStride - calcColAB) * static_cast<int64_t>(sizeof(xDtype)));

    int64_t yGradGmOffset = absRowStart * yGradRowStride + colOffsetAB;
    DataCopyPad(yGradLocal, yGradGm_[yGradGmOffset], copyParams, padParams);

    yGradQueue_.template EnQue(yGradLocal);
}

template <typename xDtype, typename y1Dtype, uint64_t hasGroupIndex, uint64_t hasWeight,
          uint64_t hasYOrigin, uint64_t hasClampLimit>
__aicore__ inline void
SwigluGroupQuantGradWithDualAxisMxBase<xDtype, y1Dtype, hasGroupIndex, hasWeight, hasYOrigin, hasClampLimit>::CopyInWeight(int64_t absRowStart, int64_t calcRow)
{
    LocalTensor<float> weightLocal = weightQueue_.template AllocTensor<float>();
    DataCopyExtParams copyParams = {1, static_cast<uint32_t>(calcRow * static_cast<int64_t>(sizeof(float))), 0, 0, 0};
    DataCopyPadExtParams<float> padParams = {false, 0, 0, 0.0f};
    DataCopyPad(weightLocal, weightGm_[absRowStart], copyParams, padParams);
    weightQueue_.template EnQue(weightLocal);
}

template <typename xDtype, typename y1Dtype, uint64_t hasGroupIndex, uint64_t hasWeight,
          uint64_t hasYOrigin, uint64_t hasClampLimit>
__aicore__ inline void
SwigluGroupQuantGradWithDualAxisMxBase<xDtype, y1Dtype, hasGroupIndex, hasWeight, hasYOrigin, hasClampLimit>::ComputeSwigluBackward(
    uint16_t dataLenAB, uint16_t blockCount, __ubuf__ xDtype* actAddr, __ubuf__ xDtype* gateAddr,
    __ubuf__ xDtype* yGradAddr, __ubuf__ float* weightAddr, __ubuf__ xDtype* gradXAddr, uint32_t rowWidth)
{
    uint32_t localOneBlockNum = oneBlockCountB16_;
    uint32_t outAllNum = rowWidth;
    uint32_t validRowWidth = dataLenAB * DIGIT_TWO;
    uint32_t paddingLen = outAllNum - validRowWidth;

    uint16_t dim0VfTimes = blockCount;
    uint32_t localVfLenFp32 = VF_LEN_FP32;
    uint16_t dim1VfTimes = static_cast<uint16_t>(dataLenAB / VF_LEN_FP32);
    uint32_t dim1Tail = dataLenAB % localVfLenFp32;
    uint16_t dim1TailTimes = (dim1Tail > 0) ? 1 : 0;
    uint32_t alignDim1In = ((dataLenAB + localOneBlockNum - 1) / localOneBlockNum) * localOneBlockNum;

    float scalarOne = 1.0f;
    float scalarZero = 0.0f;
    float clampLimit = limit_;
    float negClampLimit = -limit_;
    float gluAlpha = alpha_;
    float negAlpha = -alpha_;
    float gluBias = bias_;

    __VEC_SCOPE__
    {
        Reg::RegTensor<xDtype> regHalf;
        Reg::RegTensor<float> regA;
        Reg::RegTensor<float> regB;
        Reg::RegTensor<float> regGrad;
        Reg::RegTensor<float> regWeight;
        Reg::RegTensor<float> regSig;
        Reg::RegTensor<float> regTmp;
        Reg::RegTensor<float> regDa;
        Reg::RegTensor<float> regDb;
        Reg::RegTensor<float> regOne;
        Reg::RegTensor<float> regLimit;
        Reg::RegTensor<float> regNegLimit;
        Reg::RegTensor<float> regZero;

        Reg::MaskReg mask;
        Reg::MaskReg maskA;
        Reg::MaskReg maskB;
        Reg::MaskReg maskBn;
        if constexpr (hasClampLimit == static_cast<uint64_t>(1)) {
            Reg::Duplicate(regLimit, clampLimit);
            Reg::Duplicate(regNegLimit, negClampLimit);
            Reg::Duplicate(regZero, scalarZero);
        }

        const uint16_t dim1LoopCount = static_cast<uint16_t>(dim1VfTimes + dim1TailTimes);
        for (uint16_t dim0vfLoopIdx = 0; dim0vfLoopIdx < dim0VfTimes; dim0vfLoopIdx++) {
            if constexpr (hasWeight == static_cast<uint64_t>(1)) {
                Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(regWeight, weightAddr + dim0vfLoopIdx);
            }
            uint32_t length = dataLenAB;
            for (uint16_t dim1vfLoopIdx = 0; dim1vfLoopIdx < dim1LoopCount; dim1vfLoopIdx++) {
                mask = Reg::UpdateMask<float>(length);
                Reg::AddrReg srcIdxOffset = Reg::CreateAddrReg<xDtype>(dim0vfLoopIdx, alignDim1In, dim1vfLoopIdx,
                                                                       VF_LEN_FP32);
                Reg::DataCopy<xDtype, Reg::LoadDist::DIST_UNPACK_B16>(regHalf, actAddr, srcIdxOffset);
                Reg::Cast<float, xDtype, CAST_X_TO_FP32_ZERO>(regA, regHalf, mask);
                Reg::DataCopy<xDtype, Reg::LoadDist::DIST_UNPACK_B16>(regHalf, gateAddr, srcIdxOffset);
                Reg::Cast<float, xDtype, CAST_X_TO_FP32_ZERO>(regB, regHalf, mask);
                Reg::DataCopy<xDtype, Reg::LoadDist::DIST_UNPACK_B16>(regHalf, yGradAddr, srcIdxOffset);
                Reg::Cast<float, xDtype, CAST_X_TO_FP32_ZERO>(regGrad, regHalf, mask);
                if constexpr (hasWeight == static_cast<uint64_t>(1)) {
                    Reg::Mul(regGrad, regGrad, regWeight, mask);
                }

                if constexpr (hasClampLimit == static_cast<uint64_t>(1)) {
                    Reg::Compare<float, CMPMODE::LE>(maskA, regA, regLimit, mask);
                    Reg::Compare<float, CMPMODE::LE>(maskB, regB, regLimit, mask);
                    Reg::Compare<float, CMPMODE::GE>(maskBn, regB, regNegLimit, mask);
                    Reg::Mins(regA, regA, clampLimit, mask);
                }
                Reg::Muls(regSig, regA, negAlpha, mask);
                Reg::Exp(regSig, regSig, mask);
                Reg::Adds(regSig, regSig, scalarOne, mask);
                Reg::Duplicate(regOne, scalarOne, mask);
                Reg::Div(regSig, regOne, regSig, mask);

                if constexpr (hasClampLimit == static_cast<uint64_t>(1)) {
                    Reg::Mins(regB, regB, clampLimit, mask);
                    Reg::Maxs(regB, regB, negClampLimit, mask);
                }
                Reg::Adds(regB, regB, gluBias, mask);

                Reg::Mul(regDb, regGrad, regA, mask);
                Reg::Mul(regDb, regDb, regSig, mask);
                if constexpr (hasClampLimit == static_cast<uint64_t>(1)) {
                    Reg::Select<float>(regDb, regDb, regZero, maskB);
                    Reg::Select<float>(regDb, regDb, regZero, maskBn);
                }

                Reg::Muls(regTmp, regSig, -1.0f, mask);
                Reg::Adds(regTmp, regTmp, scalarOne, mask);
                Reg::Mul(regTmp, regTmp, regA, mask);
                Reg::Muls(regTmp, regTmp, gluAlpha, mask);
                Reg::Adds(regTmp, regTmp, scalarOne, mask);
                Reg::Mul(regDa, regGrad, regB, mask);
                Reg::Mul(regDa, regDa, regSig, mask);
                Reg::Mul(regDa, regDa, regTmp, mask);
                if constexpr (hasClampLimit == static_cast<uint64_t>(1)) {
                    Reg::Select<float>(regDa, regDa, regZero, maskA);
                }

                Reg::AddrReg outOffsetA = Reg::CreateAddrReg<xDtype>(dim0vfLoopIdx, outAllNum, dim1vfLoopIdx,
                                                                     VF_LEN_FP32);
                Reg::Cast<xDtype, float, CAST_FP32_TO_FP16_BF16>(regHalf, regDa, mask);
                DataCopy<xDtype, Reg::StoreDist::DIST_PACK_B32>(gradXAddr, regHalf, outOffsetA, mask);
                Reg::Cast<xDtype, float, CAST_FP32_TO_FP16_BF16>(regHalf, regDb, mask);
                DataCopy<xDtype, Reg::StoreDist::DIST_PACK_B32>(gradXAddr + dataLenAB, regHalf, outOffsetA, mask);
            }
        }

        if (paddingLen > 0) {
            Reg::Duplicate(regHalf, static_cast<xDtype>(0));
            mask = Reg::UpdateMask<xDtype>(paddingLen);
            for (uint16_t rowIdx = 0; rowIdx < dim0VfTimes; rowIdx++) {
                Reg::AddrReg paddingOffset = Reg::CreateAddrReg<xDtype>(rowIdx, outAllNum);
                Reg::DataCopy<xDtype>(gradXAddr + validRowWidth, regHalf, paddingOffset, mask);
            }
        }
    }
}

template <typename xDtype, typename y1Dtype, uint64_t hasGroupIndex, uint64_t hasWeight,
          uint64_t hasYOrigin, uint64_t hasClampLimit>
__aicore__ inline void
SwigluGroupQuantGradWithDualAxisMxBase<xDtype, y1Dtype, hasGroupIndex, hasWeight, hasYOrigin, hasClampLimit>::ComputeGradWeightProduct(
    __ubuf__ xDtype* gradYAddr, __ubuf__ xDtype* yOriginAddr, __ubuf__ float* productAddr, uint32_t count)
{
    __VEC_SCOPE__
    {
        Reg::RegTensor<xDtype> packed;
        Reg::RegTensor<float> gradY;
        Reg::RegTensor<float> yOrigin;
        Reg::RegTensor<float> product;
        Reg::MaskReg mask;
        uint16_t repeats = static_cast<uint16_t>((count + VF_LEN_FP32 - 1) / VF_LEN_FP32);
        uint32_t remaining = count;
        for (uint16_t i = 0; i < repeats; ++i) {
            mask = Reg::UpdateMask<float>(remaining);
            Reg::AddrReg offset16 = Reg::CreateAddrReg<xDtype>(i, VF_LEN_FP32);
            Reg::DataCopy<xDtype, Reg::LoadDist::DIST_UNPACK_B16>(packed, gradYAddr, offset16);
            Reg::Cast<float, xDtype, CAST_X_TO_FP32_ZERO>(gradY, packed, mask);
            Reg::DataCopy<xDtype, Reg::LoadDist::DIST_UNPACK_B16>(packed, yOriginAddr, offset16);
            Reg::Cast<float, xDtype, CAST_X_TO_FP32_ZERO>(yOrigin, packed, mask);
            Reg::Mul(product, gradY, yOrigin, mask);
            Reg::StoreAlign(productAddr + i * VF_LEN_FP32, product, mask);
        }
    }
}

template <typename xDtype, typename y1Dtype, uint64_t hasGroupIndex, uint64_t hasWeight,
          uint64_t hasYOrigin, uint64_t hasClampLimit>
__aicore__ inline void
SwigluGroupQuantGradWithDualAxisMxBase<xDtype, y1Dtype, hasGroupIndex, hasWeight, hasYOrigin, hasClampLimit>::ComputePairwiseLeafVf(
    __ubuf__ float* dataAddr, int64_t start, int64_t count)
{
    __VEC_SCOPE__
    {
        uint32_t count8 = 8;
        uint32_t count4 = 4;
        uint32_t count2 = 2;
        uint32_t count1 = 1;
        Reg::MaskReg mask8 = Reg::UpdateMask<float>(count8);
        Reg::MaskReg mask4 = Reg::UpdateMask<float>(count4);
        Reg::MaskReg mask2 = Reg::UpdateMask<float>(count2);
        Reg::MaskReg mask1 = Reg::UpdateMask<float>(count1);
        Reg::RegTensor<float> accumulator;
        Reg::RegTensor<float> current;
        Reg::RegTensor<float> reduced4;
        Reg::RegTensor<float> reduced2;
        Reg::RegTensor<float> reduced1;
        Reg::LoadAlign<float, Reg::DataCopyMode::DATA_BLOCK_COPY>(accumulator, dataAddr + start, 1, mask8);
        const uint16_t blockCount = static_cast<uint16_t>(count / FP32_BLOCK_ELEMENTS);
        for (uint16_t blockIdx = 1; blockIdx < blockCount; ++blockIdx) {
            const int64_t offset = static_cast<int64_t>(blockIdx) * FP32_BLOCK_ELEMENTS;
            Reg::LoadAlign<float, Reg::DataCopyMode::DATA_BLOCK_COPY>(current, dataAddr + start + offset, 1, mask8);
            Reg::Add(accumulator, accumulator, current, mask8);
        }
        Reg::PairReduceElem<Reg::PairReduce::SUM>(reduced4, accumulator, mask8);
        Reg::PairReduceElem<Reg::PairReduce::SUM>(reduced2, reduced4, mask4);
        Reg::PairReduceElem<Reg::PairReduce::SUM>(reduced1, reduced2, mask2);
        Reg::StoreAlign(dataAddr + start, reduced1, mask1);
    }
}

template <typename xDtype, typename y1Dtype, uint64_t hasGroupIndex, uint64_t hasWeight,
          uint64_t hasYOrigin, uint64_t hasClampLimit>
__aicore__ inline float
SwigluGroupQuantGradWithDualAxisMxBase<xDtype, y1Dtype, hasGroupIndex, hasWeight, hasYOrigin, hasClampLimit>::NumpyPairwiseSumLeaf(
    __ubuf__ float* dataAddr, int64_t start, int64_t count)
{
    __ubuf__ float* values = dataAddr + start;
    if (count < FP32_BLOCK_ELEMENTS) {
        float result = -0.0f;
        for (int64_t i = 0; i < count; ++i) {
            result += values[i];
        }
        return result;
    }
    float acc0 = values[0];
    float acc1 = values[1];
    float acc2 = values[2];
    float acc3 = values[3];
    float acc4 = values[4];
    float acc5 = values[5];
    float acc6 = values[6];
    float acc7 = values[7];
    int64_t i = FP32_BLOCK_ELEMENTS;
    int64_t alignedCount = count - count % FP32_BLOCK_ELEMENTS;
    for (; i < alignedCount; i += FP32_BLOCK_ELEMENTS) {
        acc0 += values[i];
        acc1 += values[i + 1];
        acc2 += values[i + 2];
        acc3 += values[i + 3];
        acc4 += values[i + 4];
        acc5 += values[i + 5];
        acc6 += values[i + 6];
        acc7 += values[i + 7];
    }
    float result = ((acc0 + acc1) + (acc2 + acc3)) + ((acc4 + acc5) + (acc6 + acc7));
    for (; i < count; ++i) {
        result += values[i];
    }
    return result;
}

template <typename xDtype, typename y1Dtype, uint64_t hasGroupIndex, uint64_t hasWeight,
          uint64_t hasYOrigin, uint64_t hasClampLimit>
__aicore__ inline float
SwigluGroupQuantGradWithDualAxisMxBase<xDtype, y1Dtype, hasGroupIndex, hasWeight, hasYOrigin, hasClampLimit>::NumpyPairwiseSumVectorized(
    __ubuf__ float* dataAddr, int64_t count)
{
    int64_t starts[MAX_PAIRWISE_DEPTH];
    int64_t counts[MAX_PAIRWISE_DEPTH];
    uint8_t states[MAX_PAIRWISE_DEPTH];
    Synchronize<HardEvent::S_V>();
    int32_t top = 0;
    starts[0] = 0;
    counts[0] = count;
    states[0] = 0;
    while (top >= 0) {
        int64_t currentCount = counts[top];
        if (currentCount <= NUMPY_PAIRWISE_LEAF_SIZE) {
            if (currentCount >= FP32_BLOCK_ELEMENTS) {
                ComputePairwiseLeafVf(dataAddr, starts[top], currentCount);
            }
            --top;
            continue;
        }
        int64_t split = currentCount / 2;
        split -= split % FP32_BLOCK_ELEMENTS;
        if (states[top] == 0) {
            states[top] = 1;
            int64_t left = starts[top];
            ++top;
            starts[top] = left;
            counts[top] = split;
            states[top] = 0;
        } else if (states[top] == 1) {
            states[top] = 2;
            int64_t right = starts[top] + split;
            int64_t rightCount = currentCount - split;
            ++top;
            starts[top] = right;
            counts[top] = rightCount;
            states[top] = 0;
        } else {
            --top;
        }
    }
    Synchronize<HardEvent::V_S>();

    float leftValues[MAX_PAIRWISE_DEPTH];
    top = 0;
    starts[0] = 0;
    counts[0] = count;
    states[0] = 0;
    float currentValue = -0.0f;
    while (top >= 0) {
        int64_t currentStart = starts[top];
        int64_t currentCount = counts[top];
        if (currentCount <= NUMPY_PAIRWISE_LEAF_SIZE) {
            if (currentCount < FP32_BLOCK_ELEMENTS) {
                currentValue = NumpyPairwiseSumLeaf(dataAddr, currentStart, currentCount);
            } else {
                currentValue = dataAddr[currentStart];
                int64_t tailStart = currentCount - currentCount % FP32_BLOCK_ELEMENTS;
                for (int64_t i = tailStart; i < currentCount; ++i) {
                    currentValue += dataAddr[currentStart + i];
                }
            }
            --top;
            while (true) {
                if (top < 0) {
                    return currentValue;
                }
                if (states[top] == 1) {
                    leftValues[top] = currentValue;
                    states[top] = 2;
                    int64_t split = counts[top] / 2;
                    split -= split % FP32_BLOCK_ELEMENTS;
                    int64_t right = starts[top] + split;
                    int64_t rightCount = counts[top] - split;
                    ++top;
                    starts[top] = right;
                    counts[top] = rightCount;
                    states[top] = 0;
                    break;
                }
                currentValue = leftValues[top] + currentValue;
                --top;
            }
        } else {
            int64_t split = currentCount / 2;
            split -= split % FP32_BLOCK_ELEMENTS;
            states[top] = 1;
            ++top;
            starts[top] = currentStart;
            counts[top] = split;
            states[top] = 0;
        }
    }
    return currentValue;
}

template <typename xDtype, typename y1Dtype, uint64_t hasGroupIndex, uint64_t hasWeight,
          uint64_t hasYOrigin, uint64_t hasClampLimit>
__aicore__ inline float
SwigluGroupQuantGradWithDualAxisMxBase<xDtype, y1Dtype, hasGroupIndex, hasWeight, hasYOrigin, hasClampLimit>::NumpyPairwiseSum(
    __ubuf__ float* dataAddr, int64_t count)
{
    if (count <= 0) {
        return -0.0f;
    }
    if (count >= SIMD_PAIRWISE_VECTOR_MIN_COUNT) {
        return NumpyPairwiseSumVectorized(dataAddr, count);
    }
    int64_t starts[MAX_PAIRWISE_DEPTH];
    int64_t counts[MAX_PAIRWISE_DEPTH];
    uint8_t states[MAX_PAIRWISE_DEPTH];
    float leftValues[MAX_PAIRWISE_DEPTH];
    int32_t top = 0;
    starts[0] = 0;
    counts[0] = count;
    states[0] = 0;
    float currentValue = -0.0f;
    while (top >= 0) {
        if (counts[top] <= NUMPY_PAIRWISE_LEAF_SIZE) {
            currentValue = NumpyPairwiseSumLeaf(dataAddr, starts[top], counts[top]);
            --top;
            while (true) {
                if (top < 0) {
                    return currentValue;
                }
                if (states[top] == 1) {
                    leftValues[top] = currentValue;
                    states[top] = 2;
                    int64_t split = counts[top] / 2;
                    split -= split % FP32_BLOCK_ELEMENTS;
                    int64_t right = starts[top] + split;
                    int64_t rightCount = counts[top] - split;
                    ++top;
                    starts[top] = right;
                    counts[top] = rightCount;
                    states[top] = 0;
                    break;
                }
                currentValue = leftValues[top] + currentValue;
                --top;
            }
        } else {
            int64_t split = counts[top] / 2;
            split -= split % FP32_BLOCK_ELEMENTS;
            int64_t left = starts[top];
            states[top] = 1;
            ++top;
            starts[top] = left;
            counts[top] = split;
            states[top] = 0;
        }
    }
    return currentValue;
}

template <typename xDtype, typename y1Dtype, uint64_t hasGroupIndex, uint64_t hasWeight,
          uint64_t hasYOrigin, uint64_t hasClampLimit>
__aicore__ inline void
SwigluGroupQuantGradWithDualAxisMxBase<xDtype, y1Dtype, hasGroupIndex, hasWeight, hasYOrigin, hasClampLimit>::ProcessGradWeight()
{
    PipeBarrier<PIPE_ALL>();
    LocalTensor<xDtype> inputLocal = gradXBuf_.template Get<xDtype>();
    LocalTensor<float> floatLocal = gradXBuf_.template Get<float>();
    constexpr int64_t productFloatOffset = GRAD_WEIGHT_CHUNK * sizeof(xDtype) * DIGIT_TWO / sizeof(float);
    __ubuf__ xDtype* gradYAddr = (__ubuf__ xDtype*)inputLocal.GetPhyAddr();
    __ubuf__ xDtype* yOriginAddr = gradYAddr + GRAD_WEIGHT_CHUNK;
    __ubuf__ float* productAddr = (__ubuf__ float*)floatLocal[productFloatOffset].GetPhyAddr();
    __ubuf__ float* partialAddr = productAddr + GRAD_WEIGHT_CHUNK;
    int64_t totalRows = tilingData_->keepRows;
    int64_t chunks = ops::CeilDiv(dimN_, GRAD_WEIGHT_CHUNK);
    DataCopyPadExtParams<xDtype> noPad = {false, 0, 0, 0};
    for (int64_t row = blockIdx_; row < totalRows; row += tilingData_->usedCoreNum) {
        for (int64_t chunk = 0; chunk < chunks; ++chunk) {
            int64_t offset = chunk * GRAD_WEIGHT_CHUNK;
            int64_t count = (dimN_ - offset > GRAD_WEIGHT_CHUNK) ? GRAD_WEIGHT_CHUNK : dimN_ - offset;
            DataCopyExtParams copyParams = {1, static_cast<uint32_t>(count * static_cast<int64_t>(sizeof(xDtype))),
                                            0, 0, 0};
            int64_t gmOffset = row * dimN_ + offset;
            DataCopyPad(inputLocal, yGradGm_[gmOffset], copyParams, noPad);
            DataCopyPad(inputLocal[GRAD_WEIGHT_CHUNK], yOriginGm_[gmOffset], copyParams, noPad);
            Synchronize<HardEvent::MTE2_V>();
            ComputeGradWeightProduct(gradYAddr, yOriginAddr, productAddr, static_cast<uint32_t>(count));
            Synchronize<HardEvent::V_S>();
            partialAddr[chunk] = NumpyPairwiseSum(productAddr, count);
        }
        float gradWeight = NumpyPairwiseSum(partialAddr, chunks);
        productAddr[0] = gradWeight;
        Synchronize<HardEvent::S_MTE3>();
        DataCopyExtParams copyOut = {1, static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
        DataCopyPad(gradWeightGm_[row], floatLocal[productFloatOffset], copyOut);
        Synchronize<HardEvent::MTE3_V>();
    }
}

template <typename xDtype, typename y1Dtype, uint64_t hasGroupIndex, uint64_t hasWeight,
          uint64_t hasYOrigin, uint64_t hasClampLimit>
__aicore__ inline void SwigluGroupQuantGradWithDualAxisMxBase<xDtype, y1Dtype, hasGroupIndex, hasWeight, hasYOrigin, hasClampLimit>::PadZeroM(__ubuf__ xDtype* swigluOutAddr,
                                                                                   uint32_t num)
{
    uint16_t times = CeilDivision(num, 128);
    uint32_t size = num;
    __VEC_SCOPE__
    {
        Reg::RegTensor<xDtype> zeroReg;
        AscendC::Reg::MaskReg mask;
        Reg::Duplicate(zeroReg, 0);
        for (uint16_t i = 0; i < times; i++) {
            mask = AscendC::Reg::UpdateMask<xDtype>(size);
            Reg::AddrReg offset = Reg::CreateAddrReg<xDtype>(i, 128);
            AscendC::Reg::DataCopy(swigluOutAddr, zeroReg, offset, mask);
        }
    }
}

template <typename xDtype, typename y1Dtype, uint64_t hasGroupIndex, uint64_t hasWeight,
          uint64_t hasYOrigin, uint64_t hasClampLimit>
__aicore__ inline void SwigluGroupQuantGradWithDualAxisMxBase<xDtype, y1Dtype, hasGroupIndex, hasWeight, hasYOrigin, hasClampLimit>::
    ComputeScaleCuBLASForSlot(__ubuf__ uint16_t* maxReadAddr, __ubuf__ uint16_t* reciprocalWriteAddr,
                              Reg::RegTensor<uint8_t>& scale8, Reg::RegTensor<uint32_t>& invMax,
                              Reg::RegTensor<uint32_t>& manMaskReg, Reg::RegTensor<uint32_t>& expMaskReg,
                              Reg::RegTensor<uint32_t>& zero32Reg, Reg::RegTensor<uint32_t>& scaleBiasReg,
                              Reg::RegTensor<uint32_t>& nan32Reg, Reg::RegTensor<uint32_t>& fp8Nan32Reg,
                              Reg::MaskReg& maskAll, Reg::MaskReg& maskAll32, Reg::MaskReg& maskB16)
{
    Reg::RegTensor<uint16_t> max16Reg;
    Reg::RegTensor<uint32_t> max32Reg;
    Reg::RegTensor<uint32_t> exp32Reg;
    Reg::RegTensor<uint32_t> man32Reg;
    Reg::RegTensor<uint32_t> expOne32Reg;
    Reg::RegTensor<uint32_t> extractExp;
    Reg::RegTensor<uint32_t> halfScale;
    Reg::RegTensor<uint16_t> scale16;
    Reg::RegTensor<uint16_t> recip16;
    Reg::MaskReg cmpResult;
    Reg::MaskReg zeroMask;
    Reg::MaskReg p0;
    Reg::MaskReg p1;

    Reg::DataCopy<uint16_t, Reg::PostLiteral::POST_MODE_UPDATE, Reg::LoadDist::DIST_UNPACK_B16>(max16Reg, maxReadAddr,
                                                                                                VF_LEN_FP32);
    Reg::Cast<float, xDtype, CAST_X_TO_FP32_ZERO>((Reg::RegTensor<float>&)max32Reg, (Reg::RegTensor<xDtype>&)max16Reg,
                                                  maskAll);
    Reg::Compare<uint32_t, CMPMODE::LT>(cmpResult, max32Reg, expMaskReg, maskAll32);
    Reg::Compare<uint32_t, CMPMODE::NE>(zeroMask, max32Reg, zero32Reg, maskAll32);
    Reg::Mul((Reg::RegTensor<float>&)max32Reg, (Reg::RegTensor<float>&)max32Reg, (Reg::RegTensor<float>&)invMax,
             maskAll32);
    Reg::ShiftRights(exp32Reg, max32Reg, SHR_NUM_FOR_FP32, maskAll32);
    Reg::And(man32Reg, max32Reg, manMaskReg, maskAll32);
    Reg::CompareScalar<uint32_t, CMPMODE::GT>(p0, exp32Reg, static_cast<uint32_t>(0), maskAll32);
    Reg::CompareScalar<uint32_t, CMPMODE::LT>(p0, exp32Reg, EXP_254, p0);
    Reg::CompareScalar<uint32_t, CMPMODE::GT>(p0, man32Reg, static_cast<uint32_t>(0), p0);
    Reg::CompareScalar<uint32_t, CMPMODE::EQ>(p1, exp32Reg, static_cast<uint32_t>(0), maskAll32);
    Reg::CompareScalar<uint32_t, CMPMODE::GT>(p1, man32Reg, HALF_FOR_MAN, p1);
    Reg::MaskOr(p0, p0, p1, maskAll32);
    Reg::Adds(expOne32Reg, exp32Reg, 1, maskAll32);
    Reg::Select(extractExp, expOne32Reg, exp32Reg, p0);
    Reg::Select<uint32_t>(extractExp, extractExp, fp8Nan32Reg, cmpResult);
    Reg::Select<uint32_t>(extractExp, extractExp, zero32Reg, zeroMask);
    Reg::Pack<uint16_t, uint32_t, Reg::HighLowPart::LOWEST>(scale16, extractExp);
    Reg::Pack<uint8_t, uint16_t, Reg::HighLowPart::LOWEST>(scale8, scale16);

    Reg::ShiftLefts(extractExp, extractExp, SHR_NUM_FOR_BF16, maskAll32);
    Reg::Sub(halfScale, scaleBiasReg, extractExp, maskAll32);
    Reg::Select<uint32_t>(halfScale, halfScale, nan32Reg, cmpResult);
    Reg::Select<uint32_t>(halfScale, halfScale, zero32Reg, zeroMask);
    Reg::Pack<uint16_t, uint32_t, Reg::HighLowPart::LOWEST>(recip16, halfScale);
    Reg::DataCopy<uint16_t, Reg::PostLiteral::POST_MODE_UPDATE>(reciprocalWriteAddr, recip16, VF_LEN_FP32, maskB16);
}

template <typename xDtype, typename y1Dtype, uint64_t hasGroupIndex, uint64_t hasWeight,
          uint64_t hasYOrigin, uint64_t hasClampLimit>
__aicore__ inline void SwigluGroupQuantGradWithDualAxisMxBase<xDtype, y1Dtype, hasGroupIndex, hasWeight, hasYOrigin, hasClampLimit>::
    ComputeScaleCuBLASSecondLast(uint16_t dataLen, uint32_t localInvDtypeMax, __ubuf__ uint16_t* mxScale2ReciprocalAddr,
                                 __ubuf__ uint8_t* mxScale2Addr)
{
    uint16_t times = dataLen / VF_LEN_FP32;
    __VEC_SCOPE__
    {
        Reg::RegTensor<uint32_t> invMax;
        Reg::RegTensor<uint32_t> manMaskReg;
        Reg::RegTensor<uint32_t> expMaskReg;
        Reg::RegTensor<uint32_t> zero32Reg;
        Reg::RegTensor<uint32_t> scaleBiasReg;
        Reg::RegTensor<uint32_t> nan32Reg;
        Reg::RegTensor<uint32_t> fp8Nan32Reg;
        Reg::RegTensor<uint8_t> scale8Slot0;
        Reg::RegTensor<uint8_t> scale8Slot1;
        Reg::MaskReg maskAll = Reg::CreateMask<xDtype, Reg::MaskPattern::ALL>();
        Reg::MaskReg maskAll32 = Reg::CreateMask<uint32_t, Reg::MaskPattern::ALL>();
        Reg::MaskReg maskB16 = Reg::CreateMask<uint16_t, Reg::MaskPattern::VL64>();
        Reg::MaskReg interleaveMask = Reg::CreateMask<uint8_t, Reg::MaskPattern::ALL>();

        Reg::Duplicate(scaleBiasReg, FP32_EXP_BIAS_CUBLAS);
        Reg::Duplicate(expMaskReg, MAX_EXP_FOR_FP32);
        Reg::Duplicate(zero32Reg, static_cast<uint32_t>(0));
        Reg::Duplicate(invMax, localInvDtypeMax);
        Reg::Duplicate(manMaskReg, MAN_MASK_FLOAT);
        Reg::Duplicate(fp8Nan32Reg, MAX_EXP_FOR_FP8_IN_FP32);
        Reg::Duplicate(nan32Reg, static_cast<uint32_t>(NAN_CUSTOMIZATION));

        for (uint16_t i = 0; i < times; i++) {
            uint16_t colOffset = i * VF_LEN_FP32;
            __ubuf__ uint16_t* slot0Addr = mxScale2ReciprocalAddr + colOffset;
            __ubuf__ uint16_t* slot1Addr = mxScale2ReciprocalAddr + dataLen + colOffset;
            ComputeScaleCuBLASForSlot(slot0Addr, slot0Addr, scale8Slot0, invMax, manMaskReg, expMaskReg, zero32Reg,
                                      scaleBiasReg, nan32Reg, fp8Nan32Reg, maskAll, maskAll32, maskB16);
            ComputeScaleCuBLASForSlot(slot1Addr, slot1Addr, scale8Slot1, invMax, manMaskReg, expMaskReg, zero32Reg,
                                      scaleBiasReg, nan32Reg, fp8Nan32Reg, maskAll, maskAll32, maskB16);
            Reg::DataCopy<uint8_t, Reg::StoreDist::DIST_INTLV_B8>(mxScale2Addr + DIGIT_TWO * colOffset, scale8Slot0,
                                                                  scale8Slot1, interleaveMask);
        }
    }
}

template <typename xDtype, typename y1Dtype, uint64_t hasGroupIndex, uint64_t hasWeight,
          uint64_t hasYOrigin, uint64_t hasClampLimit>
__aicore__ inline void
SwigluGroupQuantGradWithDualAxisMxBase<xDtype, y1Dtype, hasGroupIndex, hasWeight, hasYOrigin, hasClampLimit>::ComputeScaleCuBLAS(
    uint16_t dataLen, uint16_t blockCount, __ubuf__ xDtype* xAddr, __ubuf__ uint8_t* mxScaleA1Addr,
    __ubuf__ uint8_t* mxScaleA2Addr, __ubuf__ uint16_t* mxScale1ReciprocalAddr, __ubuf__ uint8_t* mxScale2Addr,
    __ubuf__ uint16_t* mxScale2ReciprocalAddr, int64_t dataLenAB, __ubuf__ uint8_t* y1Addr)
{
    uint32_t localInvDtypeMax = FP8_E4M3_MAX;
    if constexpr (IsSameType<y1Dtype, fp8_e5m2_t>::value) {
        localInvDtypeMax = FP8_E5M2_MAX;
    }
    uint32_t scale1BIdx = ops::CeilDiv(dataLenAB, BLOCK_SIZE);

    __VEC_SCOPE__
    {
        Reg::RegTensor<xDtype> regA;
        Reg::RegTensor<xDtype> regB;
        Reg::RegTensor<uint16_t> regU16_0;
        Reg::RegTensor<uint16_t> regU16_1;
        Reg::RegTensor<uint16_t> regU16_2;
        Reg::RegTensor<uint16_t> absMax1Dim2;
        Reg::RegTensor<uint16_t> absMax2Dim2;

        Reg::RegTensor<uint32_t> expAddOne32;
        Reg::RegTensor<uint32_t> extractExp;
        Reg::RegTensor<uint32_t> halfScale;
        Reg::RegTensor<uint32_t> invMax;
        Reg::RegTensor<uint32_t> manMaskReg;
        Reg::RegTensor<uint32_t> expMaskReg;
        Reg::RegTensor<uint32_t> zeroReg32;
        Reg::RegTensor<uint32_t> scaleBiasReg;
        Reg::RegTensor<uint32_t> nanReg32;
        Reg::RegTensor<uint32_t> fp8NanReg32;

        Reg::RegTensor<uint8_t> scale8Reg;
        Reg::RegTensor<uint8_t> scale8Row;
        Reg::RegTensor<uint8_t> scale8Swapped;
        Reg::RegTensor<uint16_t> recip16Row;
        Reg::RegTensor<int8_t> indexShiftS8;
        Reg::RegTensor<int8_t> extractIdx;
        Reg::RegTensor<uint16_t> absMask;

        Reg::MaskReg cmpResult;
        Reg::MaskReg zeroMask;
        Reg::MaskReg p0;
        Reg::MaskReg p1;
        Reg::MaskReg maskAll = Reg::CreateMask<xDtype, Reg::MaskPattern::ALL>();
        Reg::MaskReg maskAll32 = Reg::CreateMask<uint32_t, Reg::MaskPattern::ALL>();
        Reg::MaskReg maskReduceB8 = Reg::CreateMask<uint8_t, Reg::MaskPattern::VL8>();
        Reg::MaskReg maskReduceB16 = Reg::CreateMask<uint16_t, Reg::MaskPattern::VL16>();
        Reg::UnalignReg ureg;

        Reg::Duplicate(absMask, ABS_MASK_FOR_16BIT);
        Reg::Duplicate(invMax, localInvDtypeMax);
        Reg::Duplicate(manMaskReg, MAN_MASK_FLOAT);
        Reg::Duplicate(expMaskReg, MAX_EXP_FOR_FP32);
        Reg::Duplicate(zeroReg32, static_cast<uint32_t>(0));
        Reg::Duplicate(scaleBiasReg, FP32_EXP_BIAS_CUBLAS);
        Reg::Duplicate(nanReg32, static_cast<uint32_t>(NAN_CUSTOMIZATION));
        Reg::Duplicate(fp8NanReg32, MAX_EXP_FOR_FP8_IN_FP32);
        Reg::Arange(indexShiftS8, static_cast<int8_t>(scale1BIdx));

        constexpr uint16_t blockSize = static_cast<uint16_t>(BLOCK_SIZE);
        const uint16_t slotCount = blockCount / blockSize;
        for (uint16_t slotIdx = 0; slotIdx < slotCount; slotIdx++) {
            __ubuf__ uint16_t* slotScale2Addr = mxScale2ReciprocalAddr + slotIdx * dataLen;
            __ubuf__ uint16_t* tempMaxAddr = slotScale2Addr;
            __ubuf__ xDtype* xAddrBase = xAddr;
            __ubuf__ uint16_t* recipBase = mxScale1ReciprocalAddr;

            Reg::Duplicate(absMax1Dim2, static_cast<uint16_t>(0));
            Reg::Duplicate(absMax2Dim2, static_cast<uint16_t>(0));

            for (uint16_t i = 0; i < blockSize; i++) {
                Reg::DataCopy<xDtype, Reg::PostLiteral::POST_MODE_UPDATE, Reg::LoadDist::DIST_DINTLV_B16>(
                    regA, regB, xAddr, dataLen);

                Reg::And(regU16_0, (Reg::RegTensor<uint16_t>&)regA, absMask, maskAll);
                Reg::And(regU16_1, (Reg::RegTensor<uint16_t>&)regB, absMask, maskAll);

                Reg::Max(regU16_2, regU16_0, regU16_1, maskAll);
                Reg::ReduceMaxWithDataBlock(regU16_2, regU16_2, maskAll);
                // 8: 每次循环scale1偏移8个元素
                Reg::StoreUnAlign<uint16_t, Reg::PostLiteral::POST_MODE_UPDATE>(tempMaxAddr, regU16_2, ureg, 8);

                Reg::Max(absMax1Dim2, absMax1Dim2, regU16_0, maskAll);
                Reg::Max(absMax2Dim2, absMax2Dim2, regU16_1, maskAll);
            }
            Reg::StoreUnAlignPost(tempMaxAddr, ureg, 0);

            __ubuf__ uint16_t* readMaxAddr = slotScale2Addr;
            // 8: 每次处理的数据元素个数=32 * 8
            uint16_t batchCount = ops::CeilDiv(static_cast<uint16_t>(BLOCK_SIZE * 8),
                                               static_cast<uint16_t>(VF_LEN_FP32));

            for (uint16_t j = 0; j < batchCount; j++) {
                Reg::DataCopy<uint16_t, Reg::PostLiteral::POST_MODE_UPDATE, Reg::LoadDist::DIST_UNPACK_B16>(
                    regU16_0, readMaxAddr, VF_LEN_FP32);
                Reg::Cast<float, xDtype, CAST_X_TO_FP32_ZERO>((Reg::RegTensor<float>&)regA,
                                                              (Reg::RegTensor<xDtype>&)regU16_0, maskAll);

                Reg::Compare<uint32_t, CMPMODE::LT>(cmpResult, (Reg::RegTensor<uint32_t>&)regA, expMaskReg, maskAll32);
                Reg::Compare<uint32_t, CMPMODE::NE>(zeroMask, (Reg::RegTensor<uint32_t>&)regA, zeroReg32, maskAll32);
                Reg::Mul((Reg::RegTensor<float>&)regA, (Reg::RegTensor<float>&)regA, (Reg::RegTensor<float>&)invMax,
                         maskAll32);
                Reg::ShiftRights((Reg::RegTensor<uint32_t>&)regB, (Reg::RegTensor<uint32_t>&)regA, SHR_NUM_FOR_FP32,
                                 maskAll32);
                Reg::And((Reg::RegTensor<uint32_t>&)regU16_1, (Reg::RegTensor<uint32_t>&)regA, manMaskReg, maskAll32);

                Reg::CompareScalar<uint32_t, CMPMODE::GT>(p0, (Reg::RegTensor<uint32_t>&)regB, static_cast<uint32_t>(0),
                                                          maskAll32);
                Reg::CompareScalar<uint32_t, CMPMODE::LT>(p0, (Reg::RegTensor<uint32_t>&)regB, EXP_254, p0);
                Reg::CompareScalar<uint32_t, CMPMODE::GT>(p0, (Reg::RegTensor<uint32_t>&)regU16_1,
                                                          static_cast<uint32_t>(0), p0);
                Reg::CompareScalar<uint32_t, CMPMODE::EQ>(p1, (Reg::RegTensor<uint32_t>&)regB, static_cast<uint32_t>(0),
                                                          maskAll32);
                Reg::CompareScalar<uint32_t, CMPMODE::GT>(p1, (Reg::RegTensor<uint32_t>&)regU16_1, HALF_FOR_MAN, p1);
                Reg::MaskOr(p0, p0, p1, maskAll32);

                Reg::Adds(expAddOne32, (Reg::RegTensor<uint32_t>&)regB, 1, maskAll32);
                Reg::Select(extractExp, expAddOne32, (Reg::RegTensor<uint32_t>&)regB, p0);
                Reg::Select<uint32_t>(extractExp, extractExp, fp8NanReg32, cmpResult);
                Reg::Select<uint32_t>(extractExp, extractExp, zeroReg32, zeroMask);

                Reg::Pack<uint16_t, uint32_t, Reg::HighLowPart::LOWEST>(regU16_2, extractExp);
                Reg::Pack<uint8_t, uint16_t, Reg::HighLowPart::LOWEST>(scale8Reg, regU16_2);

                Reg::ShiftLefts(extractExp, extractExp, SHR_NUM_FOR_BF16, maskAll32);
                Reg::Sub(halfScale, scaleBiasReg, extractExp, maskAll32);
                Reg::Select<uint32_t>(halfScale, halfScale, nanReg32, cmpResult);
                Reg::Select<uint32_t>(halfScale, halfScale, zeroReg32, zeroMask);
                Reg::Pack<uint16_t, uint32_t, Reg::HighLowPart::LOWEST>(regU16_2, halfScale);

                // 8: 一个RegTensor可容纳64个fp32元素，每次循环处理8个元素
                for (uint16_t k = 0; k < 8; k++) {
                    // 8: scale1的搬运, 每次循环索引值的更新步长为8
                    Reg::Arange(extractIdx, static_cast<int8_t>(k * 8));
                    Reg::Gather(scale8Row, scale8Reg, (Reg::RegTensor<uint8_t>&)extractIdx);
                    Reg::Gather(scale8Swapped, scale8Row, (Reg::RegTensor<uint8_t>&)indexShiftS8);

                    // 32: 偏移32字节
                    Reg::DataCopy<uint8_t, Reg::PostLiteral::POST_MODE_UPDATE>(mxScaleA1Addr, scale8Row, 32,
                                                                               maskReduceB8);
                    Reg::DataCopy<uint8_t, Reg::PostLiteral::POST_MODE_UPDATE>(mxScaleA2Addr, scale8Swapped, 32,
                                                                               maskReduceB8);

                    // 16: 1/scale1的搬运, 每次循环索引值的更新步长为16
                    Reg::Arange(extractIdx, static_cast<int8_t>(k * 16));
                    Reg::Gather((Reg::RegTensor<uint8_t>&)recip16Row, (Reg::RegTensor<uint8_t>&)regU16_2,
                                (Reg::RegTensor<uint8_t>&)extractIdx);
                    Reg::DataCopy<uint16_t, Reg::PostLiteral::POST_MODE_UPDATE>(mxScale1ReciprocalAddr, recip16Row, 16,
                                                                                maskReduceB16);
                }
            }

            Reg::MaskReg maskAllB8 = Reg::CreateMask<uint8_t, Reg::MaskPattern::ALL>();
            Reg::RegTensor<uint16_t> scaleForMulFP16;
            Reg::RegTensor<float> scaleForMulFP32;
            Reg::RegTensor<float> x0ZeroFP32;
            Reg::RegTensor<float> x0OneFP32;
            Reg::RegTensor<float> x1ZeroFP32;
            Reg::RegTensor<float> x1OneFP32;
            Reg::RegTensor<y1Dtype> fp8Part0;
            Reg::RegTensor<y1Dtype> fp8Part1;
            Reg::RegTensor<y1Dtype> fp8Part2;
            Reg::RegTensor<y1Dtype> fp8Part3;

            __ubuf__ xDtype* xReadAddr = xAddrBase;
            __ubuf__ uint16_t* recipReadAddr = recipBase;

            Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
            for (uint16_t i = 0; i < blockSize; i++) {
                Reg::DataCopy<xDtype, Reg::PostLiteral::POST_MODE_UPDATE, Reg::LoadDist::DIST_DINTLV_B16>(
                    regA, regB, xReadAddr, dataLen);
                Reg::DataCopy<uint16_t, Reg::PostLiteral::POST_MODE_UPDATE, Reg::LoadDist::DIST_E2B_B16>(
                    scaleForMulFP16, recipReadAddr, 16); // 1/scale1每次偏移16个元素

                if constexpr (IsSameType<xDtype, half>::value) {
                    Reg::Cast<float, xDtype, CAST_X_TO_FP32_ZERO>(x0ZeroFP32, regA, maskAll);
                    Reg::Cast<float, xDtype, CAST_X_TO_FP32_ONE>(x0OneFP32, regA, maskAll);
                    Reg::Cast<float, bfloat16_t, CAST_X_TO_FP32_ZERO>(
                        scaleForMulFP32, (Reg::RegTensor<bfloat16_t>&)scaleForMulFP16, maskAll);
                    Reg::Mul(x0ZeroFP32, x0ZeroFP32, scaleForMulFP32, maskAll);
                    Reg::Mul(x0OneFP32, x0OneFP32, scaleForMulFP32, maskAll);
                    Reg::Cast<float, xDtype, CAST_X_TO_FP32_ZERO>(x1ZeroFP32, regB, maskAll);
                    Reg::Cast<float, xDtype, CAST_X_TO_FP32_ONE>(x1OneFP32, regB, maskAll);
                    Reg::Mul(x1ZeroFP32, x1ZeroFP32, scaleForMulFP32, maskAll);
                    Reg::Mul(x1OneFP32, x1OneFP32, scaleForMulFP32, maskAll);
                } else {
                    Reg::Mul(regA, regA, (Reg::RegTensor<xDtype>&)scaleForMulFP16, maskAll);
                    Reg::Mul(regB, regB, (Reg::RegTensor<xDtype>&)scaleForMulFP16, maskAll);
                    Reg::Cast<float, xDtype, CAST_X_TO_FP32_ZERO>(x0ZeroFP32, regA, maskAll);
                    Reg::Cast<float, xDtype, CAST_X_TO_FP32_ONE>(x0OneFP32, regA, maskAll);
                    Reg::Cast<float, xDtype, CAST_X_TO_FP32_ZERO>(x1ZeroFP32, regB, maskAll);
                    Reg::Cast<float, xDtype, CAST_X_TO_FP32_ONE>(x1OneFP32, regB, maskAll);
                }
                AscendC::Reg::Cast<y1Dtype, float, CAST_32_TO_80>(fp8Part0, x0ZeroFP32, maskAll);
                AscendC::Reg::Cast<y1Dtype, float, CAST_32_TO_82>(fp8Part1, x0OneFP32, maskAll);
                AscendC::Reg::Cast<y1Dtype, float, CAST_32_TO_81>(fp8Part2, x1ZeroFP32, maskAll);
                AscendC::Reg::Cast<y1Dtype, float, CAST_32_TO_83>(fp8Part3, x1OneFP32, maskAll);
                AscendC::Reg::Add((Reg::RegTensor<uint8_t>&)fp8Part0, (Reg::RegTensor<uint8_t>&)fp8Part0,
                                  (Reg::RegTensor<uint8_t>&)fp8Part1, maskAllB8);
                AscendC::Reg::Add((Reg::RegTensor<uint8_t>&)fp8Part0, (Reg::RegTensor<uint8_t>&)fp8Part0,
                                  (Reg::RegTensor<uint8_t>&)fp8Part2, maskAllB8);
                AscendC::Reg::Add((Reg::RegTensor<uint8_t>&)fp8Part0, (Reg::RegTensor<uint8_t>&)fp8Part0,
                                  (Reg::RegTensor<uint8_t>&)fp8Part3, maskAllB8);
                AscendC::Reg::DataCopy<uint8_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                       AscendC::Reg::StoreDist::DIST_NORM_B8>(
                    y1Addr, (Reg::RegTensor<uint8_t>&)fp8Part0, dataLen, maskAllB8);
            }

            Reg::DataCopy<uint16_t, Reg::StoreDist::DIST_INTLV_B16>(slotScale2Addr, absMax1Dim2, absMax2Dim2, maskAll);
        }
    }
    ComputeScaleCuBLASSecondLast(dataLen, localInvDtypeMax, mxScale2ReciprocalAddr, mxScale2Addr);
}

template <typename xDtype, typename y1Dtype, uint64_t hasGroupIndex, uint64_t hasWeight,
          uint64_t hasYOrigin, uint64_t hasClampLimit>
__aicore__ inline void
SwigluGroupQuantGradWithDualAxisMxBase<xDtype, y1Dtype, hasGroupIndex, hasWeight, hasYOrigin, hasClampLimit>::ComputeY2ToFP8(
    uint16_t dataLen, uint16_t blockCount, __ubuf__ xDtype* xAddr, __ubuf__ uint16_t* mxScale2ReciprocalAddr,
    __ubuf__ uint8_t* y2Addr)
{
    int64_t localUbRowLen = dataLen;

    if (dataLen == VF_LEN_B16_DOUBLE) {
        __VEC_SCOPE__
        {
            Reg::RegTensor<xDtype> xEven;
            Reg::RegTensor<xDtype> xOdd;
            Reg::RegTensor<uint16_t> reciprocalEven;
            Reg::RegTensor<uint16_t> reciprocalOdd;
            Reg::RegTensor<float> reciprocalEvenFP32Layout0;
            Reg::RegTensor<float> reciprocalEvenFP32Layout1;
            Reg::RegTensor<float> reciprocalOddFP32Layout0;
            Reg::RegTensor<float> reciprocalOddFP32Layout1;
            Reg::RegTensor<float> xEvenFP32Layout0;
            Reg::RegTensor<float> xEvenFP32Layout1;
            Reg::RegTensor<float> xOddFP32Layout0;
            Reg::RegTensor<float> xOddFP32Layout1;
            Reg::RegTensor<y1Dtype> yEvenFP8Layout0;
            Reg::RegTensor<y1Dtype> yEvenFP8Layout2;
            Reg::RegTensor<y1Dtype> yOddFP8Layout1;
            Reg::RegTensor<y1Dtype> yOddFP8Layout3;

            Reg::MaskReg pregAll8 = Reg::CreateMask<uint8_t, Reg::MaskPattern::ALL>();
            Reg::MaskReg pregAll16 = Reg::CreateMask<uint16_t, Reg::MaskPattern::ALL>();
            Reg::MaskReg pregAll32 = Reg::CreateMask<uint32_t, Reg::MaskPattern::ALL>();

            __ubuf__ uint16_t* reciprocalCursor = mxScale2ReciprocalAddr;
            Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
            Reg::DataCopy<uint16_t, Reg::PostLiteral::POST_MODE_UPDATE, Reg::LoadDist::DIST_DINTLV_B16>(
                reciprocalEven, reciprocalOdd, reciprocalCursor, VF_LEN_B16_DOUBLE);
            if constexpr (IsSameType<xDtype, half>::value) {
                Reg::Cast<float, bfloat16_t, CAST_X_TO_FP32_ZERO>(
                    reciprocalEvenFP32Layout0, (Reg::RegTensor<bfloat16_t>&)reciprocalEven, pregAll16);
                Reg::Cast<float, bfloat16_t, CAST_X_TO_FP32_ONE>(
                    reciprocalEvenFP32Layout1, (Reg::RegTensor<bfloat16_t>&)reciprocalEven, pregAll16);
                Reg::Cast<float, bfloat16_t, CAST_X_TO_FP32_ZERO>(
                    reciprocalOddFP32Layout0, (Reg::RegTensor<bfloat16_t>&)reciprocalOdd, pregAll16);
                Reg::Cast<float, bfloat16_t, CAST_X_TO_FP32_ONE>(reciprocalOddFP32Layout1,
                                                                 (Reg::RegTensor<bfloat16_t>&)reciprocalOdd, pregAll16);
            }

            __ubuf__ xDtype* xCursor = xAddr;
            for (uint16_t j = 0; j < blockCount; j++) {
                Reg::DataCopy<xDtype, Reg::PostLiteral::POST_MODE_UPDATE, Reg::LoadDist::DIST_DINTLV_B16>(
                    xEven, xOdd, xCursor, VF_LEN_B16_DOUBLE);
                if constexpr (IsSameType<xDtype, half>::value) {
                    Reg::Cast<float, xDtype, CAST_X_TO_FP32_ZERO>(xEvenFP32Layout0, xEven, pregAll16);
                    Reg::Cast<float, xDtype, CAST_X_TO_FP32_ONE>(xEvenFP32Layout1, xEven, pregAll16);
                    Reg::Cast<float, xDtype, CAST_X_TO_FP32_ZERO>(xOddFP32Layout0, xOdd, pregAll16);
                    Reg::Cast<float, xDtype, CAST_X_TO_FP32_ONE>(xOddFP32Layout1, xOdd, pregAll16);
                    Reg::Mul(xEvenFP32Layout0, xEvenFP32Layout0, reciprocalEvenFP32Layout0, pregAll32);
                    Reg::Mul(xEvenFP32Layout1, xEvenFP32Layout1, reciprocalEvenFP32Layout1, pregAll32);
                    Reg::Mul(xOddFP32Layout0, xOddFP32Layout0, reciprocalOddFP32Layout0, pregAll32);
                    Reg::Mul(xOddFP32Layout1, xOddFP32Layout1, reciprocalOddFP32Layout1, pregAll32);
                } else {
                    Reg::Mul(xEven, xEven, (Reg::RegTensor<xDtype>&)reciprocalEven, pregAll16);
                    Reg::Mul(xOdd, xOdd, (Reg::RegTensor<xDtype>&)reciprocalOdd, pregAll16);
                    Reg::Cast<float, xDtype, CAST_X_TO_FP32_ZERO>(xEvenFP32Layout0, xEven, pregAll16);
                    Reg::Cast<float, xDtype, CAST_X_TO_FP32_ONE>(xEvenFP32Layout1, xEven, pregAll16);
                    Reg::Cast<float, xDtype, CAST_X_TO_FP32_ZERO>(xOddFP32Layout0, xOdd, pregAll16);
                    Reg::Cast<float, xDtype, CAST_X_TO_FP32_ONE>(xOddFP32Layout1, xOdd, pregAll16);
                }

                Reg::Cast<y1Dtype, float, castTraitFp32toYdtype>(yEvenFP8Layout0, xEvenFP32Layout0, pregAll32);
                Reg::Cast<y1Dtype, float, castTraitFp32toYdtypeTwo>(yEvenFP8Layout2, xEvenFP32Layout1, pregAll32);
                Reg::Cast<y1Dtype, float, castTraitFp32toYdtypeOne>(yOddFP8Layout1, xOddFP32Layout0, pregAll32);
                Reg::Cast<y1Dtype, float, castTraitFp32toYdtypeThree>(yOddFP8Layout3, xOddFP32Layout1, pregAll32);
                Reg::Add((Reg::RegTensor<uint8_t>&)yEvenFP8Layout0, (Reg::RegTensor<uint8_t>&)yEvenFP8Layout0,
                         (Reg::RegTensor<uint8_t>&)yEvenFP8Layout2, pregAll8);
                Reg::Add((Reg::RegTensor<uint8_t>&)yOddFP8Layout1, (Reg::RegTensor<uint8_t>&)yOddFP8Layout1,
                         (Reg::RegTensor<uint8_t>&)yOddFP8Layout3, pregAll8);
                Reg::Add((Reg::RegTensor<uint8_t>&)yEvenFP8Layout0, (Reg::RegTensor<uint8_t>&)yEvenFP8Layout0,
                         (Reg::RegTensor<uint8_t>&)yOddFP8Layout1, pregAll8);
                Reg::DataCopy<uint8_t, Reg::PostLiteral::POST_MODE_UPDATE, Reg::StoreDist::DIST_NORM_B8>(
                    y2Addr, (Reg::RegTensor<uint8_t>&)yEvenFP8Layout0, VF_LEN_B16_DOUBLE, pregAll8);
            }
        }
        return;
    }
    __VEC_SCOPE__
    {
        Reg::RegTensor<xDtype> x;
        Reg::RegTensor<bfloat16_t> xBF16;
        Reg::RegTensor<float> x0FP32;
        Reg::RegTensor<float> x1FP32;
        Reg::RegTensor<uint16_t> reversedShareExp;
        Reg::RegTensor<float> reversedShareExp0FP32;
        Reg::RegTensor<float> reversedShareExp1FP32;
        Reg::RegTensor<y1Dtype> yZeroFP8;
        Reg::RegTensor<y1Dtype> yOneFP8;

        Reg::MaskReg pregAll8 = Reg::CreateMask<uint8_t, Reg::MaskPattern::ALL>();
        Reg::MaskReg pregAll16 = Reg::CreateMask<uint16_t, Reg::MaskPattern::ALL>();
        Reg::MaskReg pregAll32 = Reg::CreateMask<uint32_t, Reg::MaskPattern::ALL>();

        Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
        Reg::DataCopy<uint16_t, Reg::LoadDist::DIST_NORM>(reversedShareExp, mxScale2ReciprocalAddr);
        if constexpr (IsSameType<xDtype, half>::value) {
            Reg::Cast<float, bfloat16_t, CAST_X_TO_FP32_ZERO>(reversedShareExp0FP32,
                                                              (Reg::RegTensor<bfloat16_t>&)reversedShareExp, pregAll16);
            Reg::Cast<float, bfloat16_t, CAST_X_TO_FP32_ONE>(reversedShareExp1FP32,
                                                             (Reg::RegTensor<bfloat16_t>&)reversedShareExp, pregAll16);
        }

        for (uint16_t j = 0; j < blockCount; j++) {
            Reg::DataCopy<xDtype, Reg::LoadDist::DIST_NORM>(x, xAddr + j * localUbRowLen);
            if constexpr (IsSameType<xDtype, half>::value) {
                Reg::Cast<float, xDtype, CAST_X_TO_FP32_ZERO>(x0FP32, x, pregAll16);
                Reg::Cast<float, xDtype, CAST_X_TO_FP32_ONE>(x1FP32, x, pregAll16);
                Reg::Mul(x0FP32, x0FP32, reversedShareExp0FP32, pregAll32);
                Reg::Mul(x1FP32, x1FP32, reversedShareExp1FP32, pregAll32);
            } else {
                Reg::Mul(xBF16, x, (Reg::RegTensor<bfloat16_t>&)reversedShareExp, pregAll16);
                Reg::Cast<float, bfloat16_t, CAST_X_TO_FP32_ZERO>(x0FP32, xBF16, pregAll16);
                Reg::Cast<float, bfloat16_t, CAST_X_TO_FP32_ONE>(x1FP32, xBF16, pregAll16);
            }

            Reg::Cast<y1Dtype, float, castTraitFp32toYdtype>(yZeroFP8, (Reg::RegTensor<float>&)x0FP32, pregAll32);
            Reg::Pack<uint16_t, uint32_t, Reg::HighLowPart::LOWEST>((Reg::RegTensor<uint16_t>&)yZeroFP8,
                                                                    (Reg::RegTensor<uint32_t>&)yZeroFP8);

            Reg::Cast<y1Dtype, float, castTraitFp32toYdtype>(yOneFP8, (Reg::RegTensor<float>&)x1FP32, pregAll32);
            Reg::Pack<uint16_t, uint32_t, Reg::HighLowPart::LOWEST>((Reg::RegTensor<uint16_t>&)yOneFP8,
                                                                    (Reg::RegTensor<uint32_t>&)yOneFP8);

            Reg::Interleave((Reg::RegTensor<uint16_t>&)yZeroFP8, (Reg::RegTensor<uint16_t>&)yOneFP8,
                            (Reg::RegTensor<uint16_t>&)yZeroFP8, (Reg::RegTensor<uint16_t>&)yOneFP8);

            Reg::Pack<uint8_t, uint16_t, Reg::HighLowPart::LOWEST>((Reg::RegTensor<uint8_t>&)yZeroFP8,
                                                                   (Reg::RegTensor<uint16_t>&)yZeroFP8);

            DataCopy(y2Addr + (j * localUbRowLen), (Reg::RegTensor<uint8_t>&)yZeroFP8, pregAll8);
        }
    }
}

template <typename xDtype, typename y1Dtype, uint64_t hasGroupIndex, uint64_t hasWeight,
          uint64_t hasYOrigin, uint64_t hasClampLimit>
__aicore__ inline void
SwigluGroupQuantGradWithDualAxisMxBase<xDtype, y1Dtype, hasGroupIndex, hasWeight, hasYOrigin, hasClampLimit>::CopyQuantOutput(
    GlobalTensor<uint8_t>& output, LocalTensor<uint8_t>& local, int64_t offsetA, int64_t offsetB,
    int64_t blockCount, int64_t dataLenAB, int64_t rowWidth)
{
    uint16_t burst = static_cast<uint16_t>(blockCount);
    uint32_t blockLen = static_cast<uint32_t>(dataLenAB);
    uint32_t rowPitch = static_cast<uint32_t>(rowWidth);
    uint32_t gradBOffset = static_cast<uint32_t>(dataLenAB);
    if ((rowPitch - blockLen) % UB_BLOCK_SIZE != 0) {
        DataCopyExtParams rowParams = {1, blockLen, 0, 0, 0};
        for (int64_t row = 0; row < blockCount; ++row) {
            DataCopyPad(output[offsetA + row * dimGradX_], local[row * rowPitch], rowParams);
            DataCopyPad(output[offsetB + row * dimGradX_], local[row * rowPitch + gradBOffset], rowParams);
        }
        return;
    }
    uint32_t srcStride = (rowPitch - blockLen) / UB_BLOCK_SIZE;
    uint32_t dstStride = static_cast<uint32_t>(dimGradX_ - dataLenAB);
    DataCopyExtParams copyParams = {burst, blockLen, srcStride, dstStride, 0};
    DataCopyPad(output[offsetA], local, copyParams);
    DataCopyPad(output[offsetB], local[gradBOffset], copyParams);
}

template <typename xDtype, typename y1Dtype, uint64_t hasGroupIndex, uint64_t hasWeight,
          uint64_t hasYOrigin, uint64_t hasClampLimit>
__aicore__ inline void
SwigluGroupQuantGradWithDualAxisMxBase<xDtype, y1Dtype, hasGroupIndex, hasWeight, hasYOrigin, hasClampLimit>::CopyOut(
    int64_t yOffsetA, int64_t yOffsetB, int64_t scale1OutOffset, int64_t scale2OutOffsetA, int64_t scale2OutOffsetB,
    int64_t blockCount, int64_t blockCountAlign, int64_t dataLenAB, int64_t rowWidth)
{
    uint16_t outBurst = static_cast<uint16_t>(blockCount);

    uint32_t scale1OutLen = ops::CeilDiv(dataLenAB, BLOCK_SIZE);
    DataCopyExtParams scale1CopyOutParams = {
        outBurst, static_cast<uint32_t>(scale1OutLen * sizeof(uint8_t)), static_cast<uint32_t>(0),
        static_cast<uint32_t>(ops::CeilAlign(dimGradX_, DOUBLE_BLOCK_SIZE) / BLOCK_SIZE - scale1OutLen),
        static_cast<uint32_t>(0)};

    uint32_t scale2BlockLen = dataLenAB * DIGIT_TWO * sizeof(uint8_t);
    uint32_t scale2GroupSize = scale2BlockLen * DIGIT_TWO;
    uint32_t scale2SrcStride = (scale2GroupSize - scale2BlockLen) / UB_BLOCK_SIZE;
    uint32_t scale2DstStride = (dimGradX_ - dataLenAB * DIGIT_TWO) * sizeof(uint8_t);

    DataCopyExtParams scale2CopyOutParamsA = {static_cast<uint16_t>(blockCountAlign / DOUBLE_BLOCK_SIZE),
                                              scale2BlockLen, scale2SrcStride, scale2DstStride,
                                              static_cast<uint32_t>(0)};

    LocalTensor<uint8_t> y1Local = outQueue1_.template DeQue<uint8_t>();
    CopyQuantOutput(yGm1_, y1Local, yOffsetA, yOffsetB, blockCount, dataLenAB, rowWidth);
    outQueue1_.FreeTensor(y1Local);

    LocalTensor<uint8_t> y2Local = outQueue2_.template DeQue<uint8_t>();
    CopyQuantOutput(yGm2_, y2Local, yOffsetA, yOffsetB, blockCount, dataLenAB, rowWidth);
    outQueue2_.FreeTensor(y2Local);

    LocalTensor<uint8_t> mxScale1Local = mxScaleQueue1_.template DeQue<uint8_t>();
    int64_t scale1BOffset = ubRowCount_ * UB_BLOCK_SIZE;
    DataCopyPad(mxScaleGm1_[scale1OutOffset], mxScale1Local, scale1CopyOutParams);
    DataCopyPad(mxScaleGm1_[scale1OutOffset + dimN_ / BLOCK_SIZE], mxScale1Local[scale1BOffset],
                scale1CopyOutParams);
    mxScaleQueue1_.FreeTensor(mxScale1Local);

    LocalTensor<uint8_t> mxScale2Local = mxScaleQueue2_.template DeQue<uint8_t>();
    DataCopyPad(mxScaleGm2_[scale2OutOffsetA], mxScale2Local, scale2CopyOutParamsA);
    DataCopyPad(mxScaleGm2_[scale2OutOffsetB], mxScale2Local[scale2BlockLen], scale2CopyOutParamsA);

    mxScaleQueue2_.FreeTensor(mxScale2Local);
}
} // namespace SwigluGroupQuantGradWithDualAxisMx

#endif // OPS_NN_SWIGLU_GROUP_QUANT_GRAD_WITH_DUAL_AXIS_REGBASE_H
