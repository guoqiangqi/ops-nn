/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file swiglu_group_grad_fixed.h
 * \brief SwigluGroupGrad kernel — arch35 Ascend950 (RegBase MicroAPI + __simd_vf__, non-scalar DataCopyExt pad32elem)
 */

#ifndef OPP_SWIGLU_GROUP_GRAD_H
#define OPP_SWIGLU_GROUP_GRAD_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "op_kernel/platform_util.h"
#include "swiglu_group_grad_tiling_key.h"

namespace SwigluGroupGradOps {
using namespace AscendC;
using namespace AscendC::MicroAPI;

constexpr int64_t FP32_ALIGN = 8;
constexpr int64_t FP32_BYTES = sizeof(float);
constexpr uint32_t VL_FP32 = Ops::Base::GetVRegSize() / sizeof(float);
constexpr int64_t VEC_ALIGN = static_cast<int64_t>(VL_FP32);
// Keep the reduction order identical to NumPy FLOAT_pairwise_sum.
constexpr int64_t NUMPY_PAIRWISE_BLOCK_SIZE = 128;
constexpr int32_t NUMPY_PAIRWISE_STACK_DEPTH = 64;

constexpr CastTrait castTraitB162B32 = {
    RegLayout::ZERO,
    SatMode::UNKNOWN,
    MaskMergeMode::ZEROING,
    RoundMode::UNKNOWN,
};

constexpr CastTrait castTraitB322B16 = {
    RegLayout::ZERO,
    SatMode::NO_SAT,
    MaskMergeMode::ZEROING,
    RoundMode::CAST_RINT,
};

template <typename inType, uint64_t HC, uint64_t HTK, uint64_t HYO, uint64_t HAT>
class SwigluGroupGradBase {
public:
    __aicore__ inline SwigluGroupGradBase() {}
    __aicore__ inline void Init(
        GM_ADDR grad_y, GM_ADDR x, GM_ADDR weight, GM_ADDR y_origin, GM_ADDR group_index, GM_ADDR grad_x,
        GM_ADDR grad_weight, GM_ADDR workspace, const SwigluGroupGradTilingData* td);
    __aicore__ inline void Process();

private:
    static __aicore__ inline int64_t AlignUp(int64_t n, int64_t a) { return ((n + a - 1) / a) * a; }

    __aicore__ inline int64_t B0_ComputeRealBs();
    __aicore__ inline float LoadGradWeightProduct(int64_t rowIdx, int64_t hiddenIdx);
    __aicore__ inline float NumpyPairwiseBlockSum(int64_t rowIdx, int64_t start, int64_t count);
    __aicore__ inline float NumpyPairwiseSum(int64_t rowIdx);
    static __aicore__ inline float NumpyPairwiseBlockSumFromUB(
        __ubuf__ float* dyRowAddr, __ubuf__ float* yoRowAddr, int64_t start, int64_t count);
    static __aicore__ inline float NumpyPairwiseSumFromUB(
        __ubuf__ float* dyRowAddr, __ubuf__ float* yoRowAddr, int64_t rowLen);

    __aicore__ inline float GetMrVal(int64_t rowIdx, int64_t realBs);
    __aicore__ inline void ProcessNormal(int64_t effLen, int64_t realBs);
    __aicore__ inline void ProcessChunk(int64_t effLen, int64_t realBs);

    __aicore__ inline void CopyIn(int64_t rows, int64_t rowsA, int64_t cH, int64_t c2H, int64_t gmOff);
    __aicore__ inline void CastAndSplit(int64_t rows, int64_t rowsA, int64_t cH, int64_t c2H);
    __aicore__ inline void CopyOut(LocalTensor<inType>& dxOutLocal, int64_t rows, int64_t gmOff);
    __aicore__ inline void CopyInChunk(int64_t r, int64_t chunkOffset, int64_t chunkCount);
    __aicore__ inline void CopyOutChunk(int64_t r, int64_t chunkOffset, int64_t chunkCount);

    static __simd_callee__ inline void ClampMask(
        MaskReg& cmpMaskOut, RegTensor<float>& vG, float clampLimit, MaskReg& pregMask);

    static __simd_callee__ inline void SelectMask(
        RegTensor<float>& vMaskOut, MaskReg& cmpMask, RegTensor<float>& vOnes, RegTensor<float>& vZeros,
        MaskReg& pregMask);

    static __simd_callee__ inline void ClipMask(
        MaskReg& cmpUleOut, MaskReg& cmpNegUleOut, RegTensor<float>& vNegU, RegTensor<float>& vU, float clampLimit,
        MaskReg& pregMask);

    static __simd_callee__ inline void ClampClip(
        RegTensor<float>& vG, RegTensor<float>& vU, float clampLimit, MaskReg& pregMask);

    static __simd_callee__ inline void Sigmoid(
        RegTensor<float>& vS, RegTensor<float>& vG, RegTensor<float>& vOnes, MaskReg& pregMask);

    static __simd_callee__ inline void Silu(
        RegTensor<float>& vG, RegTensor<float>& vS, RegTensor<float>& vZeros, MaskReg& pregMask);

    static __simd_callee__ inline void SiluPrime(
        RegTensor<float>& vSP, RegTensor<float>& vFS, RegTensor<float>& vS, RegTensor<float>& vF,
        RegTensor<float>& vOnes, MaskReg& pregMask);

    static __simd_callee__ inline void Dg(
        RegTensor<float>& vDg, RegTensor<float>& vDy, RegTensor<float>& vSP, RegTensor<float>& vU,
        RegTensor<float>& vWt, RegTensor<float>& vMg, float mrVal, MaskReg& pregMask);

    static __simd_callee__ inline void Du(
        RegTensor<float>& vDu, RegTensor<float>& vDy, RegTensor<float>& vF, RegTensor<float>& vWt,
        RegTensor<float>& vMu, float mrVal, MaskReg& pregMask);

    static __simd_vf__ inline void ProcessRowVf(
        __ubuf__ float* dyRowAddr, __ubuf__ float* gRowAddr, __ubuf__ float* uRowAddr, __ubuf__ float* tkRowAddr,
        __ubuf__ float* dgRowAddr, __ubuf__ float* duRowAddr, float clampLimit, float mrVal, uint32_t calCount);

    static __simd_vf__ inline void CastOutRowVf(
        __ubuf__ float* dgRowPtr, __ubuf__ float* duRowPtr, __ubuf__ inType* dxOutGatePtr, __ubuf__ inType* dxOutUpPtr,
        uint32_t rowLen);

    GlobalTensor<inType> gradYGm_, xGm_, dxOutGm_, yOriginGm_;
    GlobalTensor<float> weightGm_, gradWeightOutGm_;
    GlobalTensor<int64_t> groupIndexGm_;

    TPipe pipe_;
    TQue<QuePosition::VECIN, 2> dyQ_, xQ_;
    TQue<QuePosition::VECIN, 1> weightQ_;
    TQue<QuePosition::VECOUT, 1> dxOutQ_, dwOutQ_;
    TBuf<TPosition::VECCALC> dyDgBuf_, xDxOutBuf_, yOriginFBuf_;

    const SwigluGroupGradTilingData* td_ = nullptr;
    int64_t H_ = 0, dim2H_ = 0, HA_ = 0, dim2HA_ = 0, blkHA_ = 0;
    int64_t splitHidden_ = 0, ubChunkH_ = 0, numChunksPerRow_ = 0;
    float c_ = 0.0f;
    int64_t bOff_ = 0, bLen_ = 0, ubF_ = 0;
};

template <typename inType, uint64_t HC, uint64_t HTK, uint64_t HYO, uint64_t HAT>
__aicore__ inline void SwigluGroupGradBase<inType, HC, HTK, HYO, HAT>::Init(
    GM_ADDR grad_y, GM_ADDR x, GM_ADDR weight, GM_ADDR y_origin, GM_ADDR group_index, GM_ADDR grad_x,
    GM_ADDR grad_weight, GM_ADDR workspace, const SwigluGroupGradTilingData* td)
{
    td_ = td;
    H_ = td->H;
    dim2H_ = H_ * 2;
    c_ = td->clampLimit;
    HA_ = AlignUp(H_, VEC_ALIGN);
    dim2HA_ = HA_ * 2;
    splitHidden_ = td->splitHidden;
    ubChunkH_ = td->ubChunkH;
    numChunksPerRow_ = td->numChunksPerRow;

    if (td->totalRows == 0 || td->blkH == 0) {
        bOff_ = 0;
        bLen_ = 0;
        return;
    }

    int64_t blockFactor = td->blockFactor;
    if (blockFactor <= 0) {
        blockFactor = td->blkH;
    }
    bOff_ = GetBlockIdx() * blockFactor;
    int64_t rem = td->totalRows - bOff_;
    if (rem <= 0) {
        bLen_ = 0;
        return;
    }

    bLen_ = (rem > blockFactor) ? blockFactor : rem;
    ubF_ = td->blkH;
    blkHA_ = ubF_;

    gradYGm_.SetGlobalBuffer((__gm__ inType*)grad_y);
    xGm_.SetGlobalBuffer((__gm__ inType*)x);
    dxOutGm_.SetGlobalBuffer((__gm__ inType*)grad_x);
    if constexpr (HTK && HYO) {
        yOriginGm_.SetGlobalBuffer((__gm__ inType*)y_origin);
    }
    if constexpr (HTK) {
        weightGm_.SetGlobalBuffer((__gm__ float*)weight);
        gradWeightOutGm_.SetGlobalBuffer((__gm__ float*)grad_weight);
    }
    if constexpr (HAT) {
        groupIndexGm_.SetGlobalBuffer((__gm__ int64_t*)group_index);
    }

    int64_t dt = sizeof(inType);

    if (splitHidden_ == 0) {
        int64_t cH = blkHA_ * HA_;
        int64_t c2H = blkHA_ * dim2HA_;
        int64_t dyBytes = cH * dt;
        int64_t xBytes = c2H * dt;
        int64_t dxBytes = c2H * dt;
        int64_t dyFBytes = cH * FP32_BYTES;
        int64_t xFBytes = c2H * FP32_BYTES;
        int64_t wtBytes = AlignUp(blkHA_ * FP32_BYTES, 32);
        int64_t dwBytes = AlignUp(blkHA_ * FP32_BYTES, 32);

        pipe_.InitBuffer(dyQ_, 2, dyBytes);
        pipe_.InitBuffer(xQ_, 2, xBytes);
        pipe_.InitBuffer(dxOutQ_, 1, dxBytes);
        if constexpr (!IsSameType<inType, float>::value) {
            pipe_.InitBuffer(dyDgBuf_, dyFBytes);
            pipe_.InitBuffer(xDxOutBuf_, xFBytes);
            if constexpr (HTK && HYO) {
                pipe_.InitBuffer(yOriginFBuf_, dyFBytes);
            }
        }
        if constexpr (HTK) {
            pipe_.InitBuffer(weightQ_, 1, wtBytes);
            pipe_.InitBuffer(dwOutQ_, 1, dwBytes);
        }
    } else {
        int64_t chunkH = ubChunkH_;
        int64_t chunk2H = 2 * ubChunkH_;
        int64_t dyBytes = chunkH * dt;
        int64_t xBytes = chunk2H * dt;
        int64_t dxBytes = chunk2H * dt;
        int64_t dyFBytes = chunkH * FP32_BYTES;
        int64_t xFBytes = chunk2H * FP32_BYTES;
        int64_t wtBytes = AlignUp(1, FP32_ALIGN) * FP32_BYTES;
        int64_t dwBytes = AlignUp(1, FP32_ALIGN) * FP32_BYTES;

        pipe_.InitBuffer(dyQ_, 1, dyBytes);
        pipe_.InitBuffer(xQ_, 1, xBytes);
        pipe_.InitBuffer(dxOutQ_, 1, dxBytes);
        if constexpr (!IsSameType<inType, float>::value) {
            pipe_.InitBuffer(dyDgBuf_, dyFBytes);
            pipe_.InitBuffer(xDxOutBuf_, xFBytes);
            if constexpr (HTK && HYO) {
                pipe_.InitBuffer(yOriginFBuf_, dyFBytes);
            }
        }
        if constexpr (HTK) {
            pipe_.InitBuffer(weightQ_, 1, wtBytes);
            pipe_.InitBuffer(dwOutQ_, 1, dwBytes);
        }
    }
}

template <typename inType, uint64_t HC, uint64_t HTK, uint64_t HYO, uint64_t HAT>
__aicore__ inline int64_t SwigluGroupGradBase<inType, HC, HTK, HYO, HAT>::B0_ComputeRealBs()
{
    int64_t realBs = td_->totalRows;
    if constexpr (HAT) {
        realBs = 0;
        for (int64_t g = 0; g < td_->groupIndexG; g++) {
            int64_t cur = groupIndexGm_.GetValue(g);
            realBs += cur;
        }
        if (realBs > td_->totalRows)
            realBs = td_->totalRows;
        if (realBs < 0)
            realBs = 0;
    }
    return realBs;
}

template <typename inType, uint64_t HC, uint64_t HTK, uint64_t HYO, uint64_t HAT>
__aicore__ inline void SwigluGroupGradBase<inType, HC, HTK, HYO, HAT>::CopyIn(
    int64_t rows, int64_t rowsA, int64_t cH, int64_t c2H, int64_t gmOff)
{
    uint32_t rowBytes = static_cast<uint32_t>(H_ * sizeof(inType));
    uint32_t rowPadBytes = AlignUp(rowBytes, 32) - rowBytes;
    uint8_t rightPad = static_cast<uint8_t>(rowPadBytes / sizeof(inType));
    DataCopyExtParams oneP = {1, rowBytes, 0, 0, 0};
    DataCopyPadExtParams<inType> padP = {true, 0, rightPad, static_cast<inType>(0)};

    LocalTensor<inType> dyD = dyQ_.AllocTensor<inType>();
    LocalTensor<inType> xD = xQ_.AllocTensor<inType>();

    for (int64_t r = 0; r < rows; r++) {
        DataCopyPad(dyD[r * HA_], gradYGm_[(gmOff + r) * H_], oneP, padP);
        DataCopyPad(xD[r * dim2HA_], xGm_[(gmOff + r) * dim2H_], oneP, padP);
        DataCopyPad(xD[r * dim2HA_ + HA_], xGm_[(gmOff + r) * dim2H_ + H_], oneP, padP);
    }
    dyQ_.EnQue(dyD);
    xQ_.EnQue(xD);

    if constexpr (HTK && HYO) {
        LocalTensor<inType> yoD = dyQ_.AllocTensor<inType>();
        for (int64_t r = 0; r < rows; r++) {
            DataCopyPad(yoD[r * HA_], yOriginGm_[(gmOff + r) * H_], oneP, padP);
        }
        dyQ_.EnQue(yoD);
    }

    if constexpr (HTK) {
        uint32_t weightBytes = static_cast<uint32_t>(rows * FP32_BYTES);
        uint32_t weightPadBytes = AlignUp(weightBytes, 32) - weightBytes;
        uint8_t weightRightPad = static_cast<uint8_t>(weightPadBytes / FP32_BYTES);
        DataCopyExtParams tkP = {1, weightBytes, 0, 0, 0};
        DataCopyPadExtParams<float> tkPadP = {true, 0, weightRightPad, 0.0f};
        LocalTensor<float> tkD = weightQ_.AllocTensor<float>();
        DataCopyPad(tkD, weightGm_[gmOff], tkP, tkPadP);
        weightQ_.EnQue(tkD);
    }
}

template <typename inType, uint64_t HC, uint64_t HTK, uint64_t HYO, uint64_t HAT>
__aicore__ inline void SwigluGroupGradBase<inType, HC, HTK, HYO, HAT>::CastAndSplit(
    int64_t rows, int64_t rowsA, int64_t cH, int64_t c2H)
{
    LocalTensor<inType> dyD = dyQ_.DeQue<inType>();
    LocalTensor<inType> xD = xQ_.DeQue<inType>();
    LocalTensor<float> dyF = dyDgBuf_.Get<float>();
    LocalTensor<float> xF = xDxOutBuf_.Get<float>();

    for (int64_t r = 0; r < rows; r++) {
        Cast(dyF[r * HA_], dyD[r * HA_], RoundMode::CAST_NONE, H_);
    }
    PipeBarrier<PIPE_V>();
    for (int64_t r = 0; r < rows; r++) {
        Cast(xF[r * dim2HA_], xD[r * dim2HA_], RoundMode::CAST_NONE, H_);
        Cast(xF[r * dim2HA_ + HA_], xD[r * dim2HA_ + HA_], RoundMode::CAST_NONE, H_);
    }
    PipeBarrier<PIPE_V>();
    dyQ_.FreeTensor(dyD);
    xQ_.FreeTensor(xD);
}

template <typename inType, uint64_t HC, uint64_t HTK, uint64_t HYO, uint64_t HAT>
__simd_callee__ inline void SwigluGroupGradBase<inType, HC, HTK, HYO, HAT>::ClampMask(
    MaskReg& cmpMaskOut, RegTensor<float>& vG, float clampLimit, MaskReg& pregMask)
{
    CompareScalar<float, CMPMODE::LT>(cmpMaskOut, vG, clampLimit, pregMask);
}

template <typename inType, uint64_t HC, uint64_t HTK, uint64_t HYO, uint64_t HAT>
__simd_callee__ inline void SwigluGroupGradBase<inType, HC, HTK, HYO, HAT>::SelectMask(
    RegTensor<float>& vMaskOut, MaskReg& cmpMask, RegTensor<float>& vOnes, RegTensor<float>& vZeros, MaskReg& pregMask)
{
    Select<float>(vMaskOut, vOnes, vZeros, cmpMask);
}

template <typename inType, uint64_t HC, uint64_t HTK, uint64_t HYO, uint64_t HAT>
__simd_callee__ inline void SwigluGroupGradBase<inType, HC, HTK, HYO, HAT>::ClipMask(
    MaskReg& cmpUleOut, MaskReg& cmpNegUleOut, RegTensor<float>& vNegU, RegTensor<float>& vU, float clampLimit,
    MaskReg& pregMask)
{
    CompareScalar<float, CMPMODE::LT>(cmpUleOut, vU, clampLimit, pregMask);
    Muls(vNegU, vU, float(-1.0), pregMask);
    CompareScalar<float, CMPMODE::LT>(cmpNegUleOut, vNegU, clampLimit, pregMask);
}

template <typename inType, uint64_t HC, uint64_t HTK, uint64_t HYO, uint64_t HAT>
__simd_callee__ inline void SwigluGroupGradBase<inType, HC, HTK, HYO, HAT>::ClampClip(
    RegTensor<float>& vG, RegTensor<float>& vU, float clampLimit, MaskReg& pregMask)
{
    Mins(vG, vG, clampLimit, pregMask);
    Mins(vU, vU, clampLimit, pregMask);
    Maxs(vU, vU, float(-clampLimit), pregMask);
}

template <typename inType, uint64_t HC, uint64_t HTK, uint64_t HYO, uint64_t HAT>
__simd_callee__ inline void SwigluGroupGradBase<inType, HC, HTK, HYO, HAT>::Sigmoid(
    RegTensor<float>& vS, RegTensor<float>& vG, RegTensor<float>& vOnes, MaskReg& pregMask)
{
    RegTensor<float> vNegG;
    RegTensor<float> vExpNegG;
    RegTensor<float> vOnePlusExp;
    Muls(vNegG, vG, float(-1.0), pregMask);
    Exp(vExpNegG, vNegG, pregMask);
    Adds(vOnePlusExp, vExpNegG, float(1.0), pregMask);
    Div(vS, vOnes, vOnePlusExp, pregMask);
}

template <typename inType, uint64_t HC, uint64_t HTK, uint64_t HYO, uint64_t HAT>
__simd_callee__ inline void SwigluGroupGradBase<inType, HC, HTK, HYO, HAT>::Silu(
    RegTensor<float>& vG, RegTensor<float>& vS, RegTensor<float>& vZeros, MaskReg& pregMask)
{
    MaskReg negInfMask;
    RegTensor<float> vRawF;
    CompareScalar<float, CMPMODE::EQ>(negInfMask, vG, -__builtin_inff(), pregMask);
    Mul(vRawF, vG, vS, pregMask);
    Select<float>(vG, vZeros, vRawF, negInfMask);
}

template <typename inType, uint64_t HC, uint64_t HTK, uint64_t HYO, uint64_t HAT>
__simd_callee__ inline void SwigluGroupGradBase<inType, HC, HTK, HYO, HAT>::SiluPrime(
    RegTensor<float>& vSP, RegTensor<float>& vFS, RegTensor<float>& vS, RegTensor<float>& vF, RegTensor<float>& vOnes,
    MaskReg& pregMask)
{
    MaskReg posInfMask;
    RegTensor<float> vRawSP;
    CompareScalar<float, CMPMODE::EQ>(posInfMask, vF, __builtin_inff(), pregMask);

    Mul(vFS, vF, vS, pregMask);
    Add(vRawSP, vS, vF, pregMask);
    Sub(vRawSP, vRawSP, vFS, pregMask);
    Select<float>(vSP, vOnes, vRawSP, posInfMask);
}

template <typename inType, uint64_t HC, uint64_t HTK, uint64_t HYO, uint64_t HAT>
__simd_callee__ inline void SwigluGroupGradBase<inType, HC, HTK, HYO, HAT>::Dg(
    RegTensor<float>& vDg, RegTensor<float>& vDy, RegTensor<float>& vSP, RegTensor<float>& vU, RegTensor<float>& vWt,
    RegTensor<float>& vMg, float mrVal, MaskReg& pregMask)
{
    Mul(vDg, vDy, vSP, pregMask);
    Mul(vDg, vDg, vU, pregMask);
    if constexpr (HTK) {
        Mul(vDg, vDg, vWt, pregMask);
    }
    if constexpr (HC) {
        Mul(vDg, vDg, vMg, pregMask);
    }
    Muls(vDg, vDg, mrVal, pregMask);
}

template <typename inType, uint64_t HC, uint64_t HTK, uint64_t HYO, uint64_t HAT>
__simd_callee__ inline void SwigluGroupGradBase<inType, HC, HTK, HYO, HAT>::Du(
    RegTensor<float>& vDu, RegTensor<float>& vDy, RegTensor<float>& vF, RegTensor<float>& vWt, RegTensor<float>& vMu,
    float mrVal, MaskReg& pregMask)
{
    Mul(vDu, vDy, vF, pregMask);
    if constexpr (HTK) {
        Mul(vDu, vDu, vWt, pregMask);
    }
    if constexpr (HC) {
        Mul(vDu, vDu, vMu, pregMask);
    }
    Muls(vDu, vDu, mrVal, pregMask);
}

template <typename inType, uint64_t HC, uint64_t HTK, uint64_t HYO, uint64_t HAT>
__aicore__ inline float SwigluGroupGradBase<inType, HC, HTK, HYO, HAT>::LoadGradWeightProduct(
    int64_t rowIdx, int64_t hiddenIdx)
{
    if constexpr (!IsSameType<inType, float>::value) {
        return 0.0f;
    } else {
        float dyValue = static_cast<float>(gradYGm_.GetValue(rowIdx * H_ + hiddenIdx));
        float yOriginValue = static_cast<float>(yOriginGm_.GetValue(rowIdx * H_ + hiddenIdx));
        return dyValue * yOriginValue;
    }
}

template <typename inType, uint64_t HC, uint64_t HTK, uint64_t HYO, uint64_t HAT>
// NumPy uses eight independent accumulators for blocks no larger than 128.
__aicore__ inline float SwigluGroupGradBase<inType, HC, HTK, HYO, HAT>::NumpyPairwiseBlockSum(
    int64_t rowIdx, int64_t start, int64_t count)
{
    if constexpr (!IsSameType<inType, float>::value) {
        return 0.0f;
    } else {
    if (count < 8) {
        float result = -0.0f;
        for (int64_t i = 0; i < count; i++) {
            result += LoadGradWeightProduct(rowIdx, start + i);
        }
        return result;
    }

    float r0 = LoadGradWeightProduct(rowIdx, start);
    float r1 = LoadGradWeightProduct(rowIdx, start + 1);
    float r2 = LoadGradWeightProduct(rowIdx, start + 2);
    float r3 = LoadGradWeightProduct(rowIdx, start + 3);
    float r4 = LoadGradWeightProduct(rowIdx, start + 4);
    float r5 = LoadGradWeightProduct(rowIdx, start + 5);
    float r6 = LoadGradWeightProduct(rowIdx, start + 6);
    float r7 = LoadGradWeightProduct(rowIdx, start + 7);

    int64_t i = 8;
    int64_t alignedCount = count - count % 8;
    for (; i < alignedCount; i += 8) {
        r0 += LoadGradWeightProduct(rowIdx, start + i);
        r1 += LoadGradWeightProduct(rowIdx, start + i + 1);
        r2 += LoadGradWeightProduct(rowIdx, start + i + 2);
        r3 += LoadGradWeightProduct(rowIdx, start + i + 3);
        r4 += LoadGradWeightProduct(rowIdx, start + i + 4);
        r5 += LoadGradWeightProduct(rowIdx, start + i + 5);
        r6 += LoadGradWeightProduct(rowIdx, start + i + 6);
        r7 += LoadGradWeightProduct(rowIdx, start + i + 7);
    }

    float result = ((r0 + r1) + (r2 + r3)) + ((r4 + r5) + (r6 + r7));
    for (; i < count; i++) {
        result += LoadGradWeightProduct(rowIdx, start + i);
    }
    return result;
    }
}

template <typename inType, uint64_t HC, uint64_t HTK, uint64_t HYO, uint64_t HAT>
// Use an explicit stack to reproduce NumPy's recursive pairwise split without device recursion.
__aicore__ inline float SwigluGroupGradBase<inType, HC, HTK, HYO, HAT>::NumpyPairwiseSum(int64_t rowIdx)
{
    if constexpr (!(HTK && HYO) || !IsSameType<inType, float>::value) {
        return 0.0f;
    } else {

    if (H_ <= 0) {
        return 0.0f;
    }
    if (H_ <= NUMPY_PAIRWISE_BLOCK_SIZE) {
        return NumpyPairwiseBlockSum(rowIdx, 0, H_);
    }

    int64_t startStack[NUMPY_PAIRWISE_STACK_DEPTH];
    int64_t countStack[NUMPY_PAIRWISE_STACK_DEPTH];
    int32_t stateStack[NUMPY_PAIRWISE_STACK_DEPTH];
    float leftResultStack[NUMPY_PAIRWISE_STACK_DEPTH];

    int32_t top = 0;
    startStack[0] = 0;
    countStack[0] = H_;
    stateStack[0] = 0;

    while (top >= 0) {
        int64_t currentStart = startStack[top];
        int64_t currentCount = countStack[top];

        if (currentCount <= NUMPY_PAIRWISE_BLOCK_SIZE) {
            float result = NumpyPairwiseBlockSum(rowIdx, currentStart, currentCount);
            top--;

            while (true) {
                if (top < 0) {
                    return result;
                }

                if (stateStack[top] == 1) {
                    leftResultStack[top] = result;
                    stateStack[top] = 2;

                    int64_t parentCount = countStack[top];
                    int64_t leftCount = parentCount / 2;
                    leftCount -= leftCount % 8;

                    top++;
                    startStack[top] = startStack[top - 1] + leftCount;
                    countStack[top] = parentCount - leftCount;
                    stateStack[top] = 0;
                    break;
                }

                result = leftResultStack[top] + result;
                top--;
            }
            continue;
        }

        stateStack[top] = 1;
        int64_t leftCount = currentCount / 2;
        leftCount -= leftCount % 8;

        top++;
        startStack[top] = currentStart;
        countStack[top] = leftCount;
        stateStack[top] = 0;
    }

    return 0.0f;
    }
}

template <typename inType, uint64_t HC, uint64_t HTK, uint64_t HYO, uint64_t HAT>
__aicore__ inline float SwigluGroupGradBase<inType, HC, HTK, HYO, HAT>::NumpyPairwiseBlockSumFromUB(
    __ubuf__ float* dyRowAddr, __ubuf__ float* yoRowAddr, int64_t start, int64_t count)
{
    if (count < 8) {
        float result = -0.0f;
        for (int64_t i = 0; i < count; i++) {
            result += dyRowAddr[start + i] * yoRowAddr[start + i];
        }
        return result;
    }

    float r0 = dyRowAddr[start] * yoRowAddr[start];
    float r1 = dyRowAddr[start + 1] * yoRowAddr[start + 1];
    float r2 = dyRowAddr[start + 2] * yoRowAddr[start + 2];
    float r3 = dyRowAddr[start + 3] * yoRowAddr[start + 3];
    float r4 = dyRowAddr[start + 4] * yoRowAddr[start + 4];
    float r5 = dyRowAddr[start + 5] * yoRowAddr[start + 5];
    float r6 = dyRowAddr[start + 6] * yoRowAddr[start + 6];
    float r7 = dyRowAddr[start + 7] * yoRowAddr[start + 7];

    int64_t i = 8;
    int64_t alignedCount = count - count % 8;
    for (; i < alignedCount; i += 8) {
        r0 += dyRowAddr[start + i] * yoRowAddr[start + i];
        r1 += dyRowAddr[start + i + 1] * yoRowAddr[start + i + 1];
        r2 += dyRowAddr[start + i + 2] * yoRowAddr[start + i + 2];
        r3 += dyRowAddr[start + i + 3] * yoRowAddr[start + i + 3];
        r4 += dyRowAddr[start + i + 4] * yoRowAddr[start + i + 4];
        r5 += dyRowAddr[start + i + 5] * yoRowAddr[start + i + 5];
        r6 += dyRowAddr[start + i + 6] * yoRowAddr[start + i + 6];
        r7 += dyRowAddr[start + i + 7] * yoRowAddr[start + i + 7];
    }

    float result = ((r0 + r1) + (r2 + r3)) + ((r4 + r5) + (r6 + r7));
    for (; i < count; i++) {
        result += dyRowAddr[start + i] * yoRowAddr[start + i];
    }
    return result;
}

template <typename inType, uint64_t HC, uint64_t HTK, uint64_t HYO, uint64_t HAT>
__aicore__ inline float SwigluGroupGradBase<inType, HC, HTK, HYO, HAT>::NumpyPairwiseSumFromUB(
    __ubuf__ float* dyRowAddr, __ubuf__ float* yoRowAddr, int64_t rowLen)
{
    if (rowLen <= 0) {
        return 0.0f;
    }
    if (rowLen <= NUMPY_PAIRWISE_BLOCK_SIZE) {
        return NumpyPairwiseBlockSumFromUB(dyRowAddr, yoRowAddr, 0, rowLen);
    }

    int64_t startStack[NUMPY_PAIRWISE_STACK_DEPTH];
    int64_t countStack[NUMPY_PAIRWISE_STACK_DEPTH];
    int32_t stateStack[NUMPY_PAIRWISE_STACK_DEPTH];
    float leftResultStack[NUMPY_PAIRWISE_STACK_DEPTH];

    int32_t top = 0;
    startStack[0] = 0;
    countStack[0] = rowLen;
    stateStack[0] = 0;

    while (top >= 0) {
        int64_t currentStart = startStack[top];
        int64_t currentCount = countStack[top];

        if (currentCount <= NUMPY_PAIRWISE_BLOCK_SIZE) {
            float result = NumpyPairwiseBlockSumFromUB(dyRowAddr, yoRowAddr, currentStart, currentCount);
            top--;

            while (true) {
                if (top < 0) {
                    return result;
                }

                if (stateStack[top] == 1) {
                    leftResultStack[top] = result;
                    stateStack[top] = 2;

                    int64_t parentCount = countStack[top];
                    int64_t leftCount = parentCount / 2;
                    leftCount -= leftCount % 8;

                    top++;
                    startStack[top] = startStack[top - 1] + leftCount;
                    countStack[top] = parentCount - leftCount;
                    stateStack[top] = 0;
                    break;
                }

                result = leftResultStack[top] + result;
                top--;
            }
            continue;
        }

        stateStack[top] = 1;
        int64_t leftCount = currentCount / 2;
        leftCount -= leftCount % 8;

        top++;
        startStack[top] = currentStart;
        countStack[top] = leftCount;
        stateStack[top] = 0;
    }

    return 0.0f;
}

template <typename inType, uint64_t HC, uint64_t HTK, uint64_t HYO, uint64_t HAT>
__simd_vf__ inline void SwigluGroupGradBase<inType, HC, HTK, HYO, HAT>::ProcessRowVf(
    __ubuf__ float* dyRowAddr, __ubuf__ float* gRowAddr, __ubuf__ float* uRowAddr, __ubuf__ float* tkRowAddr,
    __ubuf__ float* dgRowAddr, __ubuf__ float* duRowAddr, float clampLimit, float mrVal, uint32_t calCount)
{
    MaskReg mask;
    MaskReg pregAll = CreateMask<float, MaskPattern::ALL>();

    RegTensor<float> vOnes;
    RegTensor<float> vZeros;
    Duplicate(vOnes, float(1.0), pregAll);
    Duplicate(vZeros, float(0.0), pregAll);

    RegTensor<float> vWt;
    if constexpr (HTK) {
        LoadAlign<float, LoadDist::DIST_BRC_B32>(vWt, tkRowAddr);
    }

    RegTensor<float> vDy;
    RegTensor<float> vG;
    RegTensor<float> vU;
    RegTensor<float> vS;
    RegTensor<float> vSP;
    RegTensor<float> vFS;
    RegTensor<float> vDg;
    RegTensor<float> vDu;
    RegTensor<float> vMg;
    RegTensor<float> vMu;

    uint16_t repeatTimes = static_cast<uint16_t>((calCount + VL_FP32 - 1) / VL_FP32);

    for (uint16_t i = 0; i < repeatTimes; i++) {
        uint32_t offset = i * VL_FP32;
        uint32_t curCount = (calCount - offset > VL_FP32) ? VL_FP32 : (calCount - offset);
        mask = UpdateMask<float>(curCount);

        LoadAlign(vDy, dyRowAddr + offset);
        LoadAlign(vG, gRowAddr + offset);
        LoadAlign(vU, uRowAddr + offset);

        if constexpr (HC) {
            MaskReg cmpMaskG;
            ClampMask(cmpMaskG, vG, clampLimit, mask);
            SelectMask(vMg, cmpMaskG, vOnes, vZeros, mask);

            MaskReg cmpULt;
            MaskReg cmpNegULt;
            RegTensor<float> vNegU;
            ClipMask(cmpULt, cmpNegULt, vNegU, vU, clampLimit, mask);

            RegTensor<float> vMuLt;
            RegTensor<float> vMuGt;
            SelectMask(vMuLt, cmpULt, vOnes, vZeros, mask);
            SelectMask(vMuGt, cmpNegULt, vOnes, vZeros, mask);
            Mul(vMu, vMuLt, vMuGt, mask);

            ClampClip(vG, vU, clampLimit, mask);
        }

        Sigmoid(vS, vG, vOnes, mask);
        Silu(vG, vS, vZeros, mask);
        SiluPrime(vSP, vFS, vS, vG, vOnes, mask);
        Dg(vDg, vDy, vSP, vU, vWt, vMg, mrVal, mask);
        Du(vDu, vDy, vG, vWt, vMu, mrVal, mask);

        StoreAlign(dgRowAddr + offset, vDg, mask);
        StoreAlign(duRowAddr + offset, vDu, mask);
    }
}

template <typename inType, uint64_t HC, uint64_t HTK, uint64_t HYO, uint64_t HAT>
__simd_vf__ inline void SwigluGroupGradBase<inType, HC, HTK, HYO, HAT>::CastOutRowVf(
    __ubuf__ float* dgRowPtr, __ubuf__ float* duRowPtr, __ubuf__ inType* dxOutGatePtr, __ubuf__ inType* dxOutUpPtr,
    uint32_t rowLen)
{
    MaskReg mask;

    uint16_t repeatTimes = static_cast<uint16_t>((rowLen + VL_FP32 - 1) / VL_FP32);

    if constexpr (IsSameType<inType, float>::value) {
        RegTensor<float> vDg;
        RegTensor<float> vDu;

        for (uint16_t j = 0; j < repeatTimes; j++) {
            uint32_t vlOff = j * VL_FP32;
            uint32_t curCount = (rowLen - vlOff > VL_FP32) ? VL_FP32 : (rowLen - vlOff);
            mask = UpdateMask<float>(curCount);
            LoadAlign(vDg, dgRowPtr + vlOff);
            StoreAlign(dxOutGatePtr + vlOff, vDg, mask);
            LoadAlign(vDu, duRowPtr + vlOff);
            StoreAlign(dxOutUpPtr + vlOff, vDu, mask);
        }
    } else {
        RegTensor<float> vDg;
        RegTensor<float> vDu;
        RegTensor<inType> vDgB;
        RegTensor<inType> vDuB;

        for (uint16_t j = 0; j < repeatTimes; j++) {
            uint32_t vlOff = j * VL_FP32;
            uint32_t curCount = (rowLen - vlOff > VL_FP32) ? VL_FP32 : (rowLen - vlOff);
            mask = UpdateMask<float>(curCount);
            LoadAlign(vDg, dgRowPtr + vlOff);
            Cast<inType, float, castTraitB322B16>(vDgB, vDg, mask);
            DataCopy<inType, StoreDist::DIST_PACK_B32>(dxOutGatePtr + vlOff, vDgB, mask);
            LoadAlign(vDu, duRowPtr + vlOff);
            Cast<inType, float, castTraitB322B16>(vDuB, vDu, mask);
            DataCopy<inType, StoreDist::DIST_PACK_B32>(dxOutUpPtr + vlOff, vDuB, mask);
        }
    }
}

template <typename inType, uint64_t HC, uint64_t HTK, uint64_t HYO, uint64_t HAT>
__aicore__ inline void SwigluGroupGradBase<inType, HC, HTK, HYO, HAT>::CopyOut(
    LocalTensor<inType>& dxOutLocal, int64_t rows, int64_t gmOff)
{
    dxOutLocal = dxOutQ_.DeQue<inType>();
    DataCopyExtParams dxP = {1, static_cast<uint32_t>(H_ * sizeof(inType)), 0, 0, 0};
    for (int64_t r = 0; r < rows; r++) {
        DataCopyPad(dxOutGm_[(gmOff + r) * dim2H_], dxOutLocal[r * dim2HA_], dxP);
        DataCopyPad(dxOutGm_[(gmOff + r) * dim2H_ + H_], dxOutLocal[r * dim2HA_ + HA_], dxP);
    }
    dxOutQ_.FreeTensor(dxOutLocal);

    if constexpr (HTK) {
        LocalTensor<float> dwOutLocal = dwOutQ_.DeQue<float>();
        DataCopyExtParams dwP = {1, static_cast<uint32_t>(rows * FP32_BYTES), 0, 0, 0};
        DataCopyPad(gradWeightOutGm_[gmOff], dwOutLocal, dwP);
        dwOutQ_.FreeTensor(dwOutLocal);
    }
}

template <typename inType, uint64_t HC, uint64_t HTK, uint64_t HYO, uint64_t HAT>
__aicore__ inline float SwigluGroupGradBase<inType, HC, HTK, HYO, HAT>::GetMrVal(int64_t rowIdx, int64_t realBs)
{
    return HAT ? (rowIdx < realBs ? 1.0f : 0.0f) : 1.0f;
}

template <typename inType, uint64_t HC, uint64_t HTK, uint64_t HYO, uint64_t HAT>
__aicore__ inline void SwigluGroupGradBase<inType, HC, HTK, HYO, HAT>::Process()
{
    if (bLen_ <= 0) {
        return;
    }

    int64_t realBs = B0_ComputeRealBs();
    if (splitHidden_ == 0) {
        ProcessNormal(bLen_, realBs);
    } else {
        ProcessChunk(bLen_, realBs);
    }
}

template <typename inType, uint64_t HC, uint64_t HTK, uint64_t HYO, uint64_t HAT>
__aicore__ inline void SwigluGroupGradBase<inType, HC, HTK, HYO, HAT>::ProcessNormal(int64_t effLen, int64_t realBs)
{
    int64_t loops = (effLen + ubF_ - 1) / ubF_;
    uint32_t rowLenU32 = static_cast<uint32_t>(H_);

    for (int64_t li = 0; li < loops; li++) {
        int64_t off = li * ubF_;
        int64_t rows = (li == loops - 1) ? (effLen - off) : ubF_;
        int64_t rowsA = AlignUp(rows, FP32_ALIGN);
        int64_t gmOff = bOff_ + off;

        CopyIn(rows, rowsA, rowsA * HA_, rowsA * dim2HA_, gmOff);

        LocalTensor<float> tkF;
        __ubuf__ float* tkAddr = nullptr;
        if constexpr (HTK) {
            tkF = weightQ_.DeQue<float>();
            tkAddr = (__ubuf__ float*)tkF.GetPhyAddr();
        }

        LocalTensor<float> dwOutLocal;
        __ubuf__ float* dwOutAddr = nullptr;
        if constexpr (HTK) {
            dwOutLocal = dwOutQ_.AllocTensor<float>();
            dwOutAddr = (__ubuf__ float*)dwOutLocal.GetPhyAddr();
            if constexpr (!HYO) {
                for (int64_t r = 0; r < rows; r++) {
                    *(dwOutAddr + r) = 0.0f;
                }
            }
        }

        LocalTensor<inType> dxOutLocal = dxOutQ_.AllocTensor<inType>();

        if constexpr (IsSameType<inType, float>::value) {
            LocalTensor<float> dyD = dyQ_.DeQue<float>();
            __ubuf__ float* dyAddr = (__ubuf__ float*)dyD.GetPhyAddr();

            if constexpr (HTK && HYO) {
                LocalTensor<float> yoD = dyQ_.DeQue<float>();
                __ubuf__ float* yoAddr = (__ubuf__ float*)yoD.GetPhyAddr();
                for (int64_t r = 0; r < rows; r++) {
                    *(dwOutAddr + r) = NumpyPairwiseSumFromUB(dyAddr + r * HA_, yoAddr + r * HA_, H_);
                }
                dyQ_.FreeTensor(yoD);
            }

            LocalTensor<float> xD = xQ_.DeQue<float>();
            __ubuf__ float* xAddr = (__ubuf__ float*)xD.GetPhyAddr();
            __ubuf__ float* dxOutAddr = (__ubuf__ float*)dxOutLocal.GetPhyAddr();

            PipeBarrier<PIPE_V>();
            for (int64_t r = 0; r < rows; r++) {
                int64_t globalRow = gmOff + r;
                ProcessRowVf(
                    dyAddr + r * HA_, xAddr + r * dim2HA_, xAddr + r * dim2HA_ + HA_, tkAddr ? tkAddr + r : nullptr,
                    dxOutAddr + r * dim2HA_, dxOutAddr + r * dim2HA_ + HA_, c_, GetMrVal(globalRow, realBs), rowLenU32);
            }
            PipeBarrier<PIPE_V>();
            dyQ_.FreeTensor(dyD);
            xQ_.FreeTensor(xD);
        } else {
            CastAndSplit(rows, rowsA, rowsA * HA_, rowsA * dim2HA_);
            LocalTensor<float> dyDgF = dyDgBuf_.Get<float>();
            LocalTensor<float> xDxOutF = xDxOutBuf_.Get<float>();
            __ubuf__ float* dyDgAddr = (__ubuf__ float*)dyDgF.GetPhyAddr();
            __ubuf__ float* xDxOutAddr = (__ubuf__ float*)xDxOutF.GetPhyAddr();

            if constexpr (HTK && HYO) {
                LocalTensor<inType> yOD = dyQ_.DeQue<inType>();
                LocalTensor<float> yOF = yOriginFBuf_.Get<float>();
                for (int64_t r = 0; r < rows; r++) {
                    AscendC::Cast(yOF[r * HA_], yOD[r * HA_], AscendC::RoundMode::CAST_NONE, H_);
                }
                PipeBarrier<PIPE_V>();
                dyQ_.FreeTensor(yOD);
                __ubuf__ float* yOFAddr = (__ubuf__ float*)yOF.GetPhyAddr();
                for (int64_t r = 0; r < rows; r++) {
                    *(dwOutAddr + r) = NumpyPairwiseSumFromUB(dyDgAddr + r * HA_, yOFAddr + r * HA_, H_);
                }
            }

            PipeBarrier<PIPE_V>();
            for (int64_t r = 0; r < rows; r++) {
                int64_t globalRow = gmOff + r;
                ProcessRowVf(
                    dyDgAddr + r * HA_, xDxOutAddr + r * dim2HA_, xDxOutAddr + r * dim2HA_ + HA_,
                    tkAddr ? tkAddr + r : nullptr, dyDgAddr + r * HA_, xDxOutAddr + r * dim2HA_ + HA_, c_,
                    GetMrVal(globalRow, realBs), rowLenU32);
            }
            PipeBarrier<PIPE_V>();

            __ubuf__ inType* dxOutAddr = (__ubuf__ inType*)dxOutLocal.GetPhyAddr();
            for (int64_t r = 0; r < rows; r++) {
                CastOutRowVf(
                    dyDgAddr + r * HA_, xDxOutAddr + r * dim2HA_ + HA_, dxOutAddr + r * dim2HA_,
                    dxOutAddr + r * dim2HA_ + HA_, rowLenU32);
            }
            PipeBarrier<PIPE_V>();
        }

        dxOutQ_.EnQue(dxOutLocal);
        if constexpr (HTK) {
            dwOutQ_.EnQue(dwOutLocal);
            weightQ_.FreeTensor(tkF);
        }
        CopyOut(dxOutLocal, rows, gmOff);
    }
}

template <typename inType, uint64_t HC, uint64_t HTK, uint64_t HYO, uint64_t HAT>
__aicore__ inline void SwigluGroupGradBase<inType, HC, HTK, HYO, HAT>::ProcessChunk(int64_t effLen, int64_t realBs)
{
    DataCopyPadExtParams<float> padP = {false, 0, 0, 0.0f};

    for (int64_t r = bOff_; r < bOff_ + effLen; r++) {
        float mrVal = GetMrVal(r, realBs);

        LocalTensor<float> tkF;
        __ubuf__ float* tkAddr = nullptr;
        if constexpr (HTK) {
            DataCopyExtParams tkP = {1, static_cast<uint32_t>(FP32_BYTES), 0, 0, 0};
            tkF = weightQ_.AllocTensor<float>();
            DataCopyPad(tkF, weightGm_[r], tkP, padP);
            weightQ_.EnQue(tkF);
            tkF = weightQ_.DeQue<float>();
            tkAddr = (__ubuf__ float*)tkF.GetPhyAddr();
        }

        float dwAccum = 0.0f;
        for (int64_t c = 0; c < numChunksPerRow_; c++) {
            int64_t chunkOffset = c * ubChunkH_;
            if (chunkOffset >= H_) {
                break;
            }

            int64_t remainH = H_ - chunkOffset;
            int64_t chunkCount = (remainH > ubChunkH_) ? ubChunkH_ : remainH;
            uint32_t chunkCountU32 = static_cast<uint32_t>(chunkCount);

            CopyInChunk(r, chunkOffset, chunkCount);

            if constexpr (IsSameType<inType, float>::value) {
                LocalTensor<float> dyD = dyQ_.DeQue<float>();
                LocalTensor<float> xD = xQ_.DeQue<float>();
                __ubuf__ float* dyAddr = (__ubuf__ float*)dyD.GetPhyAddr();
                __ubuf__ float* xAddr = (__ubuf__ float*)xD.GetPhyAddr();

                LocalTensor<float> dxOutLocal = dxOutQ_.AllocTensor<float>();
                __ubuf__ float* dxOutAddr = (__ubuf__ float*)dxOutLocal.GetPhyAddr();

                PipeBarrier<PIPE_V>();
                ProcessRowVf(
                    dyAddr, xAddr, xAddr + ubChunkH_, tkAddr, dxOutAddr, dxOutAddr + ubChunkH_, c_, mrVal,
                    chunkCountU32);
                PipeBarrier<PIPE_V>();

                dyQ_.FreeTensor(dyD);
                xQ_.FreeTensor(xD);
                dxOutQ_.EnQue(dxOutLocal);
            } else {
                LocalTensor<inType> dyD = dyQ_.DeQue<inType>();
                LocalTensor<inType> xD = xQ_.DeQue<inType>();
                LocalTensor<float> dyF = dyDgBuf_.Get<float>();
                LocalTensor<float> xF = xDxOutBuf_.Get<float>();

                Cast(dyF, dyD, RoundMode::CAST_NONE, chunkCount);
                PipeBarrier<PIPE_V>();
                Cast(xF, xD, RoundMode::CAST_NONE, chunkCount);
                PipeBarrier<PIPE_V>();
                Cast(xF[ubChunkH_], xD[ubChunkH_], RoundMode::CAST_NONE, chunkCount);
                PipeBarrier<PIPE_V>();
                dyQ_.FreeTensor(dyD);
                xQ_.FreeTensor(xD);

                __ubuf__ float* dyFAddr = (__ubuf__ float*)dyF.GetPhyAddr();
                __ubuf__ float* gAddr = (__ubuf__ float*)xF.GetPhyAddr();
                __ubuf__ float* uAddr = (__ubuf__ float*)xF.GetPhyAddr() + ubChunkH_;

                if constexpr (HTK && HYO) {
                    uint32_t cBytes = static_cast<uint32_t>(chunkCount * sizeof(inType));
                    uint32_t cPad = AlignUp(cBytes, 32) - cBytes;
                    uint8_t cRpad = static_cast<uint8_t>(cPad / sizeof(inType));
                    DataCopyExtParams yoP = {1, cBytes, 0, 0, 0};
                    DataCopyPadExtParams<inType> yoPadP = {true, 0, cRpad, static_cast<inType>(0)};

                    LocalTensor<inType> yoD = dyQ_.AllocTensor<inType>();
                    DataCopyPad(yoD, yOriginGm_[r * H_ + chunkOffset], yoP, yoPadP);
                    dyQ_.EnQue(yoD);
                    yoD = dyQ_.DeQue<inType>();

                    LocalTensor<float> yoF = yOriginFBuf_.Get<float>();
                    AscendC::Cast(yoF, yoD, AscendC::RoundMode::CAST_NONE, chunkCount);
                    PipeBarrier<PIPE_V>();
                    dyQ_.FreeTensor(yoD);

                    __ubuf__ float* yoFAddr = (__ubuf__ float*)yoF.GetPhyAddr();
                    dwAccum += NumpyPairwiseBlockSumFromUB(dyFAddr, yoFAddr, 0, chunkCount);
                }

                PipeBarrier<PIPE_V>();
                ProcessRowVf(dyFAddr, gAddr, uAddr, tkAddr, dyFAddr, uAddr, c_, mrVal, chunkCountU32);
                PipeBarrier<PIPE_V>();

                LocalTensor<inType> dxOutLocal = dxOutQ_.AllocTensor<inType>();
                __ubuf__ inType* dxOutAddr = (__ubuf__ inType*)dxOutLocal.GetPhyAddr();
                CastOutRowVf(dyFAddr, uAddr, dxOutAddr, dxOutAddr + ubChunkH_, chunkCountU32);
                PipeBarrier<PIPE_V>();
                dxOutQ_.EnQue(dxOutLocal);
            }

            CopyOutChunk(r, chunkOffset, chunkCount);
        }

        if constexpr (HTK) {
            weightQ_.FreeTensor(tkF);

            LocalTensor<float> dwOutLocal = dwOutQ_.AllocTensor<float>();
            __ubuf__ float* dwOutAddr = (__ubuf__ float*)dwOutLocal.GetPhyAddr();
            if constexpr (IsSameType<inType, float>::value) {
                *dwOutAddr = NumpyPairwiseSum(r);
            } else {
                *dwOutAddr = dwAccum;
            }

            dwOutQ_.EnQue(dwOutLocal);
            LocalTensor<float> dwOutFinal = dwOutQ_.DeQue<float>();

            DataCopyExtParams dwP = {1, static_cast<uint32_t>(FP32_BYTES), 0, 0, 0};
            DataCopyPad(gradWeightOutGm_[r], dwOutFinal, dwP);
            dwOutQ_.FreeTensor(dwOutFinal);
        }
    }
}

template <typename inType, uint64_t HC, uint64_t HTK, uint64_t HYO, uint64_t HAT>
__aicore__ inline void SwigluGroupGradBase<inType, HC, HTK, HYO, HAT>::CopyInChunk(
    int64_t r, int64_t chunkOffset, int64_t chunkCount)
{
    uint32_t chunkBytes = static_cast<uint32_t>(chunkCount * sizeof(inType));
    uint32_t chunkPadBytes = AlignUp(chunkBytes, 32) - chunkBytes;
    uint8_t rightPad = static_cast<uint8_t>(chunkPadBytes / sizeof(inType));
    DataCopyExtParams copyP = {1, chunkBytes, 0, 0, 0};
    DataCopyPadExtParams<inType> padP = {true, 0, rightPad, static_cast<inType>(0)};

    LocalTensor<inType> dyD = dyQ_.AllocTensor<inType>();
    DataCopyPad(dyD, gradYGm_[r * H_ + chunkOffset], copyP, padP);
    dyQ_.EnQue(dyD);

    LocalTensor<inType> xD = xQ_.AllocTensor<inType>();
    DataCopyPad(xD, xGm_[r * dim2H_ + chunkOffset], copyP, padP);
    DataCopyPad(xD[ubChunkH_], xGm_[r * dim2H_ + H_ + chunkOffset], copyP, padP);
    xQ_.EnQue(xD);
}

template <typename inType, uint64_t HC, uint64_t HTK, uint64_t HYO, uint64_t HAT>
__aicore__ inline void SwigluGroupGradBase<inType, HC, HTK, HYO, HAT>::CopyOutChunk(
    int64_t r, int64_t chunkOffset, int64_t chunkCount)
{
    DataCopyExtParams copyP = {1, static_cast<uint32_t>(chunkCount * sizeof(inType)), 0, 0, 0};

    LocalTensor<inType> dxOutLocal = dxOutQ_.DeQue<inType>();
    DataCopyPad(dxOutGm_[r * dim2H_ + chunkOffset], dxOutLocal, copyP);
    DataCopyPad(dxOutGm_[r * dim2H_ + H_ + chunkOffset], dxOutLocal[ubChunkH_], copyP);
    dxOutQ_.FreeTensor(dxOutLocal);
}

} // namespace SwigluGroupGradOps
#endif // OPP_SWIGLU_GROUP_GRAD_H
