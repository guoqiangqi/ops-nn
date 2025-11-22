/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file quant_batch_matmul_v3_pertoken.h
 * \brief
 */
#ifndef QUANT_BATCH_MATMUL_V3_V100_H
#define QUANT_BATCH_MATMUL_V3_V100_H

#include "quant_batch_matmul_v3_base.h"

namespace AscendC {

constexpr uint32_t UB_BLOCK_UNIT_SIZE = 32;  // 32: a block has 32 bytes data
constexpr uint32_t BROADCAST_DIM = 2;
constexpr uint32_t FP32_PER_REPEAT = 64;
constexpr uint32_t FP16_PER_REPEAT = 128;
constexpr uint32_t FP16_BLOCK_VAL_NUM = 16;
constexpr uint32_t FP32_BLOCK_VAL_NUM = 8;
constexpr uint32_t BLOCK_BYTE = 32;
constexpr uint32_t CUBE_SIZE = 256;
constexpr uint32_t REPEAT_BLOCK_NUM = 8;

// MC2 输出fp16/bf16 + A pertoken也调用该接口，注意接口修改
/**
 * 1.MC2 输出bf16 + A pertensor 也调用该接口，注意接口修改
 * 2.MC2涉及接口的核函数文件（其模板.h文件请根据核函数接口进入）有：
 *  2.1 matmul_all_reduce.cpp
 */
template <typename xType, typename wType, int fFormat, int wFormat, typename scaleType, typename yType, bool aTrans, bool bTrans,
          bool isPerTokenQuant = false>
class BmmDequantPertokenV100 {
public:
    __aicore__ inline BmmDequantPertokenV100() {}
    __aicore__ inline void Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR bias, GM_ADDR scale, GM_ADDR pertokenScale, GM_ADDR y,
                                GM_ADDR workSpace, const QuantBatchMatmulV3TilingData *__restrict tilingData,
                                TPipe *tPipe)
    {
        blockIdx_ = GetBlockIdx();

        InitTilingData(tilingData);
        if (blockIdx_ >= usedCoreNum_) {
            return;
        }
        pipe_ = tPipe;
        mm.Init(&(tilingData->matmulTiling), tPipe);
        // init global buffer
        UpdateGlobalAddr(x1, x2, bias, scale, pertokenScale, y, workSpace);

        // init ub local buffer
        pipe_->InitBuffer(vecQueSrc_, 1, baseM_ * baseN_ * sizeof(int32_t));
        pipe_->InitBuffer(vecQueOut_, 2, ubCalcM_ * ubCalcN_ * sizeof(yType));
        uint32_t scaleSize = ubCalcN_ * sizeof(scaleType);
        if (isPerTokenQuant) {
            scaleSize += ubCalcM_ * sizeof(float);
        }
        pipe_->InitBuffer(vecQueScale_, 2, scaleSize);

        pipe_->InitBuffer(ubBuf, ubTmpBuffer_);
        LocalTensor<uint8_t> buf = ubBuf.template Get<uint8_t>();
        mm.SetLocalWorkspace(buf);

        if (isPerTokenQuant) {
            uint32_t pertokenBrcbSize = ubCalcM_ * 32;
            uint32_t offsetByte = ubTmpBuffer_ - pertokenBrcbSize * 2;
            pertokenBrcbLocal = ubBuf.GetWithOffset<half>(pertokenBrcbSize, offsetByte);
        }
    }

    __aicore__ inline void UpdateGlobalAddr(GM_ADDR x1, GM_ADDR x2, GM_ADDR bias, GM_ADDR scale, GM_ADDR pertokenScale,
                                            GM_ADDR y, GM_ADDR workSpace)
    {
        xGm_.SetGlobalBuffer((__gm__ xType *)x1);
        weightGm_.SetGlobalBuffer((__gm__ wType *)x2);
        yGm_.SetGlobalBuffer((__gm__ yType *)y);
        scaleGm_.SetGlobalBuffer((__gm__ scaleType *)scale);
        pertokenScaleGm_.SetGlobalBuffer((__gm__ float *)pertokenScale);
        if (hasBias_) {
            biasGmInt32_.SetGlobalBuffer((__gm__ int32_t *)bias);
        }
    }

    /** main logical function
     */
    __aicore__ inline void Process()
    {
        uint32_t batchDim = DequantBmm::CeilDiv(batch_, singleCoreBatch_);
        uint32_t mDim = DequantBmm::CeilDiv(m_, singleCoreM_);
        uint32_t nDim = DequantBmm::CeilDiv(n_, singleCoreN_);
        if (blockIdx_ >= usedCoreNum_) {
            return;
        }

        uint32_t divideBatchcoreNum = usedCoreNum_ / batchDim;

        uint32_t mCoreIndx = (blockIdx_ % divideBatchcoreNum) % mDim;  // 必须沿着N 轴方向输出
        uint32_t nCoreIndx = (blockIdx_ % divideBatchcoreNum) / mDim;
        uint32_t batchCoreIndx = blockIdx_ / divideBatchcoreNum;

        uint32_t gmUseBatch = batch_ - batchCoreIndx * singleCoreBatch_;
        uint32_t singleCoreBatchUpdate = gmUseBatch < singleCoreBatch_ ? gmUseBatch : singleCoreBatch_;
        uint32_t gmUseM = m_ - mCoreIndx * singleCoreM_;
        uint32_t singleCoreMUpdate = gmUseM < singleCoreM_ ? gmUseM : singleCoreM_;

        uint32_t gmUseN = n_ - nCoreIndx * singleCoreN_;
        uint32_t singleCoreNUpdate = gmUseN < singleCoreN_ ? gmUseN : singleCoreN_;

        mm.SetOrgShape(m_, n_, k_);
        uint32_t mLoops = DequantBmm::CeilDiv(singleCoreMUpdate, singleTimeM_);
        uint32_t nLoops = DequantBmm::CeilDiv(singleCoreNUpdate, singleTimeN_);
        for (uint32_t i = 0; i < singleCoreBatchUpdate; ++i) {
            CalcOffset(i, batchCoreIndx, mCoreIndx, nCoreIndx);
            for (uint32_t j = 0; j < mLoops; ++j) {
                uint32_t singleM = j == mLoops - 1 ? singleCoreMUpdate - (mLoops - 1) * singleTimeM_ : singleTimeM_;
                CalcMAxisOffset(j, nLoops);
                for (uint32_t k = 0; k < nLoops; ++k) {
                    uint32_t singleN = k == nLoops - 1 ? singleCoreNUpdate - (nLoops - 1) * singleTimeN_ : singleTimeN_;
                    CalcNAxisOffset(k);
                    MMDequantCompute(singleM, singleN);
                }
            }
        }
    }

    // define matmul
    static constexpr CubeFormat aFormat = DequantBmm::GetFormat(fFormat);
    static constexpr CubeFormat bFormat = DequantBmm::GetFormat(wFormat);

    using AMatmulType = matmul::MatmulType<TPosition::GM, aFormat, xType, aTrans>;
    using BMatmulType = matmul::MatmulType<TPosition::GM, CubeFormat::NZ, wType, bTrans>;
    using BiasMatmulType = matmul::MatmulType<TPosition::GM, CubeFormat::ND, int32_t>;
    // notice: the tpos of ctype must be ub given by mm api when iterate<false>, but actually we can move data to gm
    // then to ub.
    using CMatmulType = matmul::MatmulType<TPosition::VECIN, CubeFormat::ND, int32_t>;
    matmul::Matmul<AMatmulType, BMatmulType, CMatmulType, BiasMatmulType, BMM_DEQUANT_MDL_CFG> mm;

protected:
    GlobalTensor<xType> xGm_;
    GlobalTensor<wType> weightGm_;
    GlobalTensor<int32_t> biasGmInt32_;
    GlobalTensor<yType> yGm_;
    GlobalTensor<scaleType> scaleGm_;
    GlobalTensor<float> pertokenScaleGm_;
    // LocalTensor<scaleType> scaleInUb;
    LocalTensor<half> pertokenBrcbLocal;

    TPipe *pipe_;
    // define the que
    TQue<QuePosition::VECIN, 1> vecQueSrc_;
    TQue<QuePosition::VECIN, 1> vecQueScale_;
    // TQue<QuePosition::VECIN, 1> vecQuePertokenScale_;
    TQue<QuePosition::VECOUT, 1> vecQueOut_;
    TBuf<TPosition::VECCALC> ubBuf;

    // uint32_t curBlockIdx_;
    uint32_t blockIdx_;

    uint32_t hasBias_;
    uint32_t biasDtype_ = 0;
    uint32_t biasDtypeSize_ = 0;
    // scaleType scaleScalar_;
    uint64_t offsetM_;
    uint64_t offsetN_;
    uint64_t offsetA_;
    uint64_t offsetB_;
    uint64_t offsetC_;
    uint64_t offsetBias_;
    uint64_t offsetScale_;
    uint64_t offsetPertokenScale_;

    // tiling data
    uint32_t biasThreeDim_;
    uint32_t batch_;
    uint32_t batchA_;
    uint32_t batchB_;
    uint32_t singleCoreBatch_;
    uint32_t m_;
    uint32_t n_;
    uint32_t k_;
    uint32_t singleCoreM_;
    uint32_t singleCoreN_;
    uint32_t singleTimeM_;
    uint32_t singleTimeN_;
    uint32_t singleCoreK_;
    uint32_t usedCoreNum_;
    uint32_t baseM_;
    uint32_t baseN_;

    // vector
    uint32_t ubCalcM_;
    uint32_t ubCalcN_;
    uint32_t ubTmpBuffer_;

    /** init function for TilingData of mm1
     */
    __aicore__ inline void InitTilingData(const QuantBatchMatmulV3TilingData *tilingData)
    {
        hasBias_ = tilingData->matmulTiling.isBias;
        // isPerTensor_ = tilingData->params.isPerTensor;
        biasDtype_ = tilingData->params.biasDtype;
        if (biasDtype_ == DT_INT32 || biasDtype_ == DT_FLOAT) {
            biasDtypeSize_ = sizeof(int32_t);
        } else {
            biasDtypeSize_ = sizeof(half);
        }
        batchA_ = tilingData->params.batchA;
        batchB_ = tilingData->params.batchB;
        batch_ = tilingData->params.batchC;
        singleCoreBatch_ = tilingData->params.singleCoreBatch;
        biasThreeDim_ = tilingData->params.biasThreeDim;
        m_ = tilingData->matmulTiling.M;
        n_ = tilingData->matmulTiling.N;
        k_ = tilingData->matmulTiling.Ka;
        singleCoreM_ = tilingData->params.realSingleCoreM;    // calcM of each core
        singleCoreN_ = tilingData->params.realSingleCoreN;    // calcN of each core
        singleTimeM_ = tilingData->matmulTiling.singleCoreM;  // calcM of each mm iterate
        singleTimeN_ = tilingData->matmulTiling.singleCoreN;  // calcN of each mm iterate
        singleCoreK_ = tilingData->matmulTiling.singleCoreK;
        usedCoreNum_ = tilingData->matmulTiling.usedCoreNum;

        baseM_ = tilingData->matmulTiling.baseM;
        baseN_ = tilingData->matmulTiling.baseN;
        // isMouter_ = tilingData->matmulTiling.iterateOrder == 0;
        ubCalcM_ = tilingData->params.ubCalcM;
        ubCalcN_ = tilingData->params.ubCalcN;
        ubTmpBuffer_ = tilingData->params.needUbBuffer;
    }

    __aicore__ inline void CalcOffset(uint32_t &batchIndex, uint32_t &batchCoreIndx, uint32_t &mCoreIndx,
                                      uint32_t &nCoreIndx)
    {
        uint64_t batchAOffset = static_cast<uint64_t>((batchCoreIndx * (singleCoreBatch_) + batchIndex) % batchA_);
        uint64_t batchBOffset = static_cast<uint64_t>((batchCoreIndx * (singleCoreBatch_) + batchIndex) % batchB_);
        uint64_t batchCOffset = static_cast<uint64_t>(batchCoreIndx * (singleCoreBatch_) + batchIndex);
        uint64_t mOffset = static_cast<uint64_t>(mCoreIndx * singleCoreM_);
        uint64_t nOffset = static_cast<uint64_t>(nCoreIndx * singleCoreN_);
        if constexpr (AMatmulType::format == CubeFormat::ND) {
            offsetA_ = (aTrans > 0) ? mOffset : mOffset * k_;
            offsetA_ = batchAOffset * static_cast<uint64_t>(k_ * m_) + offsetA_;
        } else if constexpr (AMatmulType::format == CubeFormat::NZ) {
            if constexpr (aTrans) {
                // m1, k1, k0, m0
                offsetA_ =
                    DequantBmm::Align(k_, BMM_BLOCK_NUM) * DequantBmm::Align(mOffset, K0_INT8) +
                    batchAOffset * DequantBmm::Align(k_, BMM_BLOCK_NUM) *
                        DequantBmm::Align(m_, K0_INT8);
            } else {
                // k1, m1, m0, k0
                offsetA_ = DequantBmm::Align(mOffset, BMM_BLOCK_NUM) * K0_INT8 +
                           batchAOffset * DequantBmm::Align(k_, K0_INT8) *
                               DequantBmm::Align(m_, BMM_BLOCK_NUM);
            }
        }

        if constexpr (BMatmulType::format == CubeFormat::ND) {
            offsetB_ = (bTrans > 0) ? nOffset * k_ : nOffset;
            offsetB_ = batchBOffset * static_cast<uint64_t>(k_ * n_) + offsetB_;
        } else if constexpr (BMatmulType::format == CubeFormat::NZ) {
            if constexpr (bTrans) {
                // k1, n1, n0, k0
                offsetB_ = DequantBmm::Align(nOffset, BMM_BLOCK_NUM) * K0_INT8 +
                           batchBOffset * DequantBmm::Align(n_, BMM_BLOCK_NUM) *
                               DequantBmm::Align(k_, K0_INT8);
            } else {
                // n1, k1, k0, n0
                offsetB_ =
                    DequantBmm::Align(nOffset, K0_INT8) * DequantBmm::Align(k_, BMM_BLOCK_NUM) +
                    batchBOffset * DequantBmm::Align(n_, K0_INT8) *
                        DequantBmm::Align(k_, BMM_BLOCK_NUM);
            }
        }

        // the output of mm only support ND/ND_ALIGN for vector
        offsetC_ = batchCOffset * static_cast<uint64_t>(m_ * n_) + mOffset * n_ + nOffset;

        offsetPertokenScale_ = mOffset;
        offsetBias_ = nOffset;
        offsetScale_ = offsetBias_;
        if (biasThreeDim_) {
            offsetBias_ = batchCOffset * n_ + offsetBias_;
        }
    }

    __aicore__ inline void CalcMAxisOffset(uint32_t loopIdx, uint32_t nLoops)
    {
        if (loopIdx == 0) {
            return;
        }
        if constexpr (AMatmulType::format == CubeFormat::ND) {
            offsetA_ += (aTrans > 0) ? singleTimeM_ : singleTimeM_ * k_;
        } else if constexpr (AMatmulType::format == CubeFormat::NZ) {
            offsetA_ += (aTrans > 0) ? singleTimeM_ * k_ : singleTimeM_ * K0_INT8;
        }
        offsetPertokenScale_ += singleTimeM_;

        // clear n offset and add m offset
        // -----------------
        // |     |     | m |
        // -----------------
        // |m + 1|     |   |
        // -----------------
        uint64_t nOffset = singleTimeN_ * (nLoops - 1);
        offsetC_ = offsetC_ - nOffset + singleTimeM_ * n_;
        if (nLoops > 1) {
            if constexpr (BMatmulType::format == CubeFormat::ND) {
                offsetB_ -= (bTrans > 0) ? nOffset * k_ : nOffset;
            } else if constexpr (BMatmulType::format == CubeFormat::NZ) {
                if constexpr (bTrans) {
                    offsetB_ -= DequantBmm::Align(nOffset, BMM_BLOCK_NUM) * K0_INT8;
                } else {
                    offsetB_ -=
                        DequantBmm::Align(nOffset, K0_INT8) * DequantBmm::Align(k_, BMM_BLOCK_NUM);
                }
            }
            offsetBias_ -= nOffset;
            offsetScale_ -= nOffset;
        }
    }

    __aicore__ inline void CalcNAxisOffset(uint32_t loopIdx)
    {
        if (loopIdx == 0) {
            return;
        }
        if constexpr (BMatmulType::format == CubeFormat::ND) {
            offsetB_ += (bTrans > 0) ? singleTimeN_ * k_ : singleTimeN_;
        } else if constexpr (BMatmulType::format == CubeFormat::NZ) {
            if constexpr (bTrans) {
                offsetB_ += DequantBmm::Align(singleTimeN_, BMM_BLOCK_NUM) * K0_INT8;
            } else {
                offsetB_ +=
                    DequantBmm::Align(singleTimeN_, K0_INT8) * DequantBmm::Align(k_, BMM_BLOCK_NUM);
            }
        }

        offsetC_ += singleTimeN_;
        offsetBias_ += singleTimeN_;
        offsetScale_ += singleTimeN_;
    }

    /** mm computation function
     */
    __aicore__ inline void MMCompute(uint32_t singleM, uint32_t singleN)
    {
        mm.SetSingleShape(singleM, singleN, singleCoreK_);
        mm.SetTensorA(xGm_[offsetA_], aTrans);
        mm.SetTensorB(weightGm_[offsetB_], bTrans);
        if (hasBias_ != 0 && biasDtype_ == DT_INT32) {
            mm.SetBias(biasGmInt32_[offsetBias_]);
        }
        LocalTensor<int32_t> srcLocal = vecQueSrc_.AllocTensor<int32_t>();
        mm.Iterate();
        mm.GetTensorC(srcLocal, 0, true);
        vecQueSrc_.EnQue(srcLocal);
    }

    __aicore__ inline void DequantCompute(LocalTensor<int32_t> &mmOutInUb, uint32_t curVecBaseM, uint32_t curVecBaseN) {
        LocalTensor<float> mmOutLocalFp32 = mmOutInUb.template ReinterpretCast<float>();
        Cast(mmOutLocalFp32, mmOutInUb, RoundMode::CAST_NONE, curVecBaseM * curVecBaseN);
        uint32_t loopTime = curVecBaseN / FP32_PER_REPEAT;
        uint32_t tailLen = curVecBaseN - loopTime * FP32_PER_REPEAT;
        uint32_t repeatTimes = curVecBaseM;

        BinaryRepeatParams repeatParams;

        repeatParams.dstRepStride = curVecBaseN / FP32_BLOCK_VAL_NUM;
        repeatParams.src0RepStride = curVecBaseN / FP32_BLOCK_VAL_NUM;
        repeatParams.src1RepStride = 0;
        LocalTensor<scaleType> scaleInUb = vecQueScale_.DeQue<scaleType>();
        for (uint32_t i = 0; i < loopTime; ++i) {
            uint32_t offset = i * FP32_PER_REPEAT;
            Mul(mmOutLocalFp32[offset], mmOutLocalFp32[offset], scaleInUb[offset], FP32_PER_REPEAT, repeatTimes, repeatParams);
        }
        uint32_t offset = curVecBaseN - tailLen;
        if (tailLen != 0) {
            Mul(mmOutLocalFp32[offset], mmOutLocalFp32[offset], scaleInUb[offset], tailLen, repeatTimes, repeatParams);
        }
        PipeBarrier<PIPE_V>();
        vecQueScale_.EnQue(scaleInUb);
    }

    __aicore__ inline void PerTokenQuant(LocalTensor<int32_t> &mmOutInUb, uint32_t curBaseM, uint32_t alignBaseN, uint32_t offsetM)
    {
        uint32_t alignBaseM = DequantBmm::Align(curBaseM, static_cast<uint32_t>(UB_BLOCK_UNIT_SIZE / sizeof(float)));
        LocalTensor<yType> yLocalInUb = vecQueOut_.AllocTensor<yType>();
        // copyIn
        DataCopyPerToken(curBaseM, offsetM);

        LocalTensor<float> scaleInUb = vecQueScale_.DeQue<float>();
        LocalTensor<float> perTokenScaleLocal = scaleInUb[ubCalcN_];
        // brac
        LocalTensor<half> perTokenScaleLocalFp16 = perTokenScaleLocal.template ReinterpretCast<half>();
        Cast(perTokenScaleLocalFp16, perTokenScaleLocal, RoundMode::CAST_NONE, alignBaseM);
        Duplicate(pertokenBrcbLocal, (half)0, alignBaseM * BLOCK_BYTE);
        uint8_t repeatTime = alignBaseM / FP16_BLOCK_VAL_NUM;
        uint8_t tailRepeatTime = alignBaseM - repeatTime * FP16_BLOCK_VAL_NUM;

        if (repeatTime == 0) {
            repeatTime = tailRepeatTime;
            tailRepeatTime = 0;
        }

        uint8_t repeatStride = static_cast<uint8_t>(REPEAT_BLOCK_NUM) * 2;
        Add(pertokenBrcbLocal, pertokenBrcbLocal, perTokenScaleLocalFp16,
            FP16_PER_REPEAT, repeatTime, {1, 1, 0, repeatStride, repeatStride, 1});
        Add(pertokenBrcbLocal[FP16_PER_REPEAT], pertokenBrcbLocal[FP16_PER_REPEAT],
            perTokenScaleLocalFp16, FP16_PER_REPEAT, repeatTime, {1, 1, 0, repeatStride, repeatStride, 1});
        PipeBarrier<PIPE_V>();
        for (uint32_t i = 0; i < repeatTime; ++i) {
            Transpose(pertokenBrcbLocal[CUBE_SIZE * i], pertokenBrcbLocal[CUBE_SIZE * i]);
        }
        PipeBarrier<PIPE_V>();

        if (tailRepeatTime != 0) {
            uint32_t srcOffset = repeatTime * repeatStride;
            uint32_t dstOffset = FP16_BLOCK_VAL_NUM * FP16_BLOCK_VAL_NUM * repeatTime;
            Add(pertokenBrcbLocal[dstOffset], pertokenBrcbLocal[dstOffset], perTokenScaleLocalFp16[srcOffset],
                FP16_PER_REPEAT, tailRepeatTime, {1, 1, 0, repeatStride, repeatStride, 1});
            Add(pertokenBrcbLocal[dstOffset + FP16_PER_REPEAT], pertokenBrcbLocal[dstOffset + FP16_PER_REPEAT],
                perTokenScaleLocalFp16[srcOffset], FP16_PER_REPEAT, tailRepeatTime, {1, 1, 0, repeatStride, repeatStride, 1});
            PipeBarrier<PIPE_V>();
            for (uint32_t i = 0; i < tailRepeatTime; ++i) {
                Transpose(pertokenBrcbLocal[dstOffset + CUBE_SIZE * i], pertokenBrcbLocal[dstOffset + CUBE_SIZE * i]);
            }
            PipeBarrier<PIPE_V>();
        }

        // mul perToken
        LocalTensor<float> mmOutLocalFp32 = mmOutInUb.template ReinterpretCast<float>();
        LocalTensor<half> mmOutLocalFp16 = mmOutInUb.template ReinterpretCast<half>();
        Cast(mmOutLocalFp16, mmOutLocalFp32, RoundMode::CAST_NONE, curBaseM * alignBaseN);
        repeatStride = alignBaseN * sizeof(half) / UB_BLOCK_UNIT_SIZE;
        uint32_t tailNum = alignBaseN % FP16_PER_REPEAT;
        uint64_t alignedN = alignBaseN - tailNum;
        uint64_t perchannelResOffset = 0;
        while (perchannelResOffset < alignedN) {
            Mul(yLocalInUb[perchannelResOffset], mmOutLocalFp16[perchannelResOffset],
                pertokenBrcbLocal, FP16_PER_REPEAT, curBaseM, {1, 1, 0, repeatStride, repeatStride, 1});
            perchannelResOffset += FP16_PER_REPEAT;
        }
        if (tailNum != 0) {
            Mul(yLocalInUb[alignedN], mmOutLocalFp16[alignedN], pertokenBrcbLocal, tailNum, curBaseM, {1, 1, 0, repeatStride, repeatStride, 1});
        }

        PipeBarrier<PIPE_V>();
        vecQueScale_.EnQue(scaleInUb);
        vecQueOut_.EnQue(yLocalInUb);
        // vecQuePertokenScale_.FreeTensor(perTokenScaleLocal);
    }

    __aicore__ inline void DequantComputeImpl(LocalTensor<int32_t> &mmOutInUb,
        uint32_t curVecBaseM, uint32_t alignBaseN, uint32_t curVecBaseN, uint32_t offsetM) {

        DequantCompute(mmOutInUb, curVecBaseM, alignBaseN);
        if (isPerTokenQuant) {
            PerTokenQuant(mmOutInUb, curVecBaseM, alignBaseN, offsetM);
        } else {
            LocalTensor<yType> yLocalInUb = vecQueOut_.AllocTensor<yType>();
            LocalTensor<float> mmOutLocalFp32 = mmOutInUb.template ReinterpretCast<float>();
            Cast(yLocalInUb, mmOutLocalFp32, RoundMode::CAST_NONE, curVecBaseM * alignBaseN);
            PipeBarrier<PIPE_V>();
            vecQueOut_.EnQue(yLocalInUb);
        }

    }

    __aicore__ inline void DequantNOuterSplit(uint32_t curCubeSingleM, uint32_t curCubeSingleN, uint32_t vecBaseM,
                                              uint32_t vecBaseN)
    {

        uint32_t curVecBaseN = vecBaseN;
        LocalTensor<int32_t> mmOutInUb = vecQueSrc_.DeQue<int32_t>();
        for (uint32_t offsetN = 0; offsetN < curCubeSingleN; offsetN += vecBaseN) {
            if (unlikely(offsetN + vecBaseN >= curCubeSingleN)) { curVecBaseN = curCubeSingleN - offsetN; }
            uint32_t alignBaseN = DequantBmm::Align(curVecBaseN, static_cast<uint32_t>(UB_BLOCK_UNIT_SIZE / sizeof(int32_t)));
            DataCopyScale(curVecBaseN, alignBaseN, offsetN);
            uint32_t curVecBaseM = vecBaseM;
            for (uint32_t offsetM = 0; offsetM < curCubeSingleM; offsetM += vecBaseM) {
                if (unlikely(offsetM + vecBaseM >= curCubeSingleM)) { 
                    curVecBaseM = curCubeSingleM - offsetM; 
                }
                DequantComputeImpl(mmOutInUb, curVecBaseM, alignBaseN, curVecBaseN, offsetM);
                uint64_t outOffset = offsetC_ + offsetN + offsetM * n_;
                DataCopyOut(curVecBaseM, curVecBaseN, alignBaseN, outOffset);
            }
            LocalTensor<scaleType> scaleInUb = vecQueScale_.DeQue<scaleType>();
            vecQueScale_.FreeTensor(scaleInUb);
        }

        vecQueSrc_.FreeTensor(mmOutInUb);
    }

    __aicore__ inline void DataCopyOut(uint32_t curVecBaseM,
                                       uint32_t curVecBaseN, uint32_t alignBaseN,
                                       uint64_t outOffset) {
        LocalTensor<yType> yLocal = vecQueOut_.DeQue<yType>();

        DataCopyParams params;
        params.blockCount = curVecBaseM;
        params.blockLen = curVecBaseN * sizeof(yType) / UB_BLOCK_UNIT_SIZE;
        params.srcStride = static_cast<uint32_t>((alignBaseN - curVecBaseN) * sizeof(yType) / UB_BLOCK_UNIT_SIZE);
        params.dstStride = (n_ - curVecBaseN) * sizeof(yType) / UB_BLOCK_UNIT_SIZE;
        DataCopy(yGm_[outOffset], yLocal, params);

        vecQueOut_.FreeTensor(yLocal);
    }

    __aicore__ inline void DataCopyScale(uint32_t curBaseN, uint32_t alignBaseN, uint64_t offsetN)
    {
        // GM copy scale
        DataCopyParams scaleParams;
        scaleParams.blockLen = 1;
        scaleParams.blockCount = curBaseN * sizeof(scaleType) / 32;
        scaleParams.srcStride = 0;
        scaleParams.dstStride = 0;
        LocalTensor<scaleType> scaleLocal = vecQueScale_.AllocTensor<scaleType>();
        DataCopy(scaleLocal, scaleGm_[offsetScale_ + offsetN], scaleParams);
        vecQueScale_.EnQue(scaleLocal);
    }

    __aicore__ inline void DataCopyPerToken(uint32_t curBaseM, uint64_t offsetM) {
        // GM copy perToken
        LocalTensor<float> scaleInUb = vecQueScale_.DeQue<float>();
        LocalTensor<float> perTokenLocal = scaleInUb[ubCalcN_];
        uint32_t alignBaseM = DequantBmm::Align(curBaseM, static_cast<uint32_t>(UB_BLOCK_UNIT_SIZE / sizeof(float)));
        uint64_t perTokenScaleOffset = offsetPertokenScale_ + offsetM;
        DataCopy(perTokenLocal, pertokenScaleGm_[perTokenScaleOffset], alignBaseM);
        vecQueScale_.EnQue(scaleInUb);
    }

    __aicore__ inline void MMDequantCompute(uint32_t singleM, uint32_t singleN)
    {
        MMCompute(singleM, singleN);
        DequantNOuterSplit(singleM, singleN, ubCalcM_, ubCalcN_);
    }
};
}  // namespace AscendC

#endif  // QUANT_BATCH_MATMUL_V3_PERTOKEN_H