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
 * \file quant_batch_matmul_v3_pertoken_basic_api.h
 * \brief Per-token quant batch matmul using basic MM APIs and an integrated vector epilogue.
 */

#ifndef QUANT_BATCH_MATMUL_V3_PERTOKEN_BASIC_API_H
#define QUANT_BATCH_MATMUL_V3_PERTOKEN_BASIC_API_H

#include "quant_batch_matmul_v3_base.h"
#include "kernel_operator.h"
#include "kernel_operator_intf.h"

namespace AscendC {

template <typename xType, typename wType, int fFormat, int wFormat, typename scaleType, typename yType, bool aTrans,
          bool bTrans>
class BmmDequantPertokenBasicApi {
    static constexpr CubeFormat aFormat = DequantBmm::GetFormat(fFormat);
    static constexpr CubeFormat bFormat = DequantBmm::GetFormat(wFormat);
    static constexpr uint32_t BLOCK_SIZE = 16;
    static constexpr uint32_t C0_INT8 = 32;
    static constexpr uint32_t FRACTAL_ELEMENTS_INT8 = BLOCK_SIZE * C0_INT8;
    static constexpr uint32_t STRIDE_LIMIT = 65536;
    static constexpr uint32_t DOUBLE_BUFFER_NUM = 2;
    static constexpr uint32_t L0AB_HALF_ELEMENTS = 32 * 1024;
    static constexpr uint32_t L0C_HALF_ELEMENTS = TOTAL_L0C_SIZE / DOUBLE_BUFFER_NUM / sizeof(int32_t);
    static constexpr uint32_t BIAS_BT_ELEMENTS = 256;
    static constexpr uint16_t B_L1_EVENT_BASE = EVENT_ID0;
    static constexpr uint16_t A_L1_READY_EVENT = EVENT_ID2;
    static constexpr uint16_t L0_EVENT_BASE = EVENT_ID3;
    static constexpr uint16_t BIAS_L1_EVENT = EVENT_ID4;

public:
    __aicore__ inline BmmDequantPertokenBasicApi() {}

    __aicore__ inline void Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR bias, GM_ADDR scale, GM_ADDR pertokenScale, GM_ADDR y,
                                GM_ADDR workSpace, const QuantBatchMatmulV3TilingData* __restrict tilingData,
                                TPipe* tPipe)
    {
        static_assert(IsSameType<xType, int8_t>::value && IsSameType<wType, int8_t>::value,
                      "The pertoken basic-api template only supports int8 inputs.");
        static_assert(aFormat == CubeFormat::ND, "The pertoken basic-api template only supports ND A.");
        static_assert((bTrans && bFormat == CubeFormat::ND) || (!bTrans && bFormat == CubeFormat::NZ),
                      "The pertoken basic-api template only supports transposed ND B or non-transposed NZ B.");
        static_assert(!aTrans, "The pertoken basic-api template does not support transposed A.");

        blockIdx_ = GetBlockIdx() / GetTaskRation();
        InitTilingData(tilingData);
        if (blockIdx_ >= usedCoreNum_) {
            return;
        }
        pipe_ = tPipe;
        UpdateGlobalAddr(x1, x2, bias, scale, pertokenScale, y, workSpace);
        InitVectorBuffers();
        baseK_ = tilingData->matmulTiling.baseK;
        uint32_t stepKb = tilingData->matmulTiling.stepKb;
        kL1_ = (stepKb == 0U ? 1U : stepKb) * baseK_;
        if ASCEND_IS_AIC {
            InitCubeBuffers();
            InitCubeEvents();
        }
    }

    __aicore__ inline void Process()
    {
        uint32_t batchDim = DequantBmm::CeilDiv(batch_, singleCoreBatch_);
        uint32_t mDim = DequantBmm::CeilDiv(m_, singleCoreM_);
        uint32_t nDim = DequantBmm::CeilDiv(n_, singleCoreN_);
        if (blockIdx_ >= usedCoreNum_) {
            return;
        }

        uint32_t divideBatchcoreNum = usedCoreNum_ / batchDim;
        uint32_t mCoreIndx = (blockIdx_ % divideBatchcoreNum) % mDim;
        uint32_t nCoreIndx = (blockIdx_ % divideBatchcoreNum) / mDim;
        uint32_t batchCoreIndx = blockIdx_ / divideBatchcoreNum;

        uint32_t gmUseBatch = batch_ - batchCoreIndx * singleCoreBatch_;
        uint32_t singleCoreBatchUpdate = gmUseBatch < singleCoreBatch_ ? gmUseBatch : singleCoreBatch_;
        uint32_t gmUseM = m_ - mCoreIndx * singleCoreM_;
        uint32_t singleCoreMUpdate = gmUseM < singleCoreM_ ? gmUseM : singleCoreM_;
        uint32_t gmUseN = n_ - nCoreIndx * singleCoreN_;
        uint32_t singleCoreNUpdate = gmUseN < singleCoreN_ ? gmUseN : singleCoreN_;

        uint32_t mLoops = DequantBmm::CeilDiv(singleCoreMUpdate, baseM_);
        uint32_t nLoops = DequantBmm::CeilDiv(singleCoreNUpdate, baseN_);
        for (uint32_t batchIdx = 0; batchIdx < singleCoreBatchUpdate; ++batchIdx) {
            CalcOffset(batchIdx, batchCoreIndx, mCoreIndx, nCoreIndx);
            for (uint32_t mIdx = 0; mIdx < mLoops; ++mIdx) {
                uint32_t singleM = mIdx == mLoops - 1 ? singleCoreMUpdate - (mLoops - 1) * baseM_ : baseM_;
                CalcMAxisOffset(mIdx, nLoops);
                if ASCEND_IS_AIV {
                    if (GetSubBlockIdx() == 0) {
                        PertokenGm2Ub(singleM);
                    }
                }
                bool isNotFirst = batchIdx != 0 || mIdx != 0;
                bool isNotLast = mIdx != mLoops - 1 || batchIdx != singleCoreBatchUpdate - 1;
                MMDequantCompute(singleM, singleCoreNUpdate, isNotFirst, isNotLast);
            }
        }

        if ASCEND_IS_AIC {
            EndCubeEvents();
        }
        if ASCEND_IS_AIV {
            vecQuePertokenScale_.FreeTensor(pertokenScaleLocal_);
        }
    }

private:
    __aicore__ inline uint32_t Align16(uint32_t value) const
    {
        return (value + BLOCK_SIZE - 1) / BLOCK_SIZE * BLOCK_SIZE;
    }
    __aicore__ inline uint32_t Align32(uint32_t value) const { return (value + C0_INT8 - 1) / C0_INT8 * C0_INT8; }
    __aicore__ inline uint32_t Align256Bytes(uint32_t value) const { return (value + 255U) / 256U * 256U; }

    __aicore__ inline void InitTilingData(const QuantBatchMatmulV3TilingData* tilingData)
    {
        hasBias_ = tilingData->matmulTiling.isBias;
        isPerTensor_ = tilingData->params.isPerTensor;
        biasDtype_ = tilingData->params.biasDtype;
        biasDtypeSize_ = (biasDtype_ == DT_INT32 || biasDtype_ == DT_FLOAT) ? sizeof(int32_t) : sizeof(half);
        batchA_ = tilingData->params.batchA;
        batchB_ = tilingData->params.batchB;
        batch_ = tilingData->params.batchC;
        singleCoreBatch_ = tilingData->params.singleCoreBatch;
        biasThreeDim_ = tilingData->params.biasThreeDim;
        m_ = tilingData->matmulTiling.M;
        n_ = tilingData->matmulTiling.N;
        k_ = tilingData->matmulTiling.Ka;
        singleCoreM_ = tilingData->params.realSingleCoreM;
        singleCoreN_ = tilingData->params.realSingleCoreN;
        singleCoreK_ = tilingData->matmulTiling.singleCoreK;
        usedCoreNum_ = tilingData->matmulTiling.usedCoreNum;
        baseM_ = tilingData->matmulTiling.baseM;
        baseN_ = tilingData->matmulTiling.baseN;
        ubCalcM_ = tilingData->params.ubCalcM;
        ubCalcN_ = tilingData->params.ubCalcN;
    }

    __aicore__ inline void UpdateGlobalAddr(GM_ADDR x1, GM_ADDR x2, GM_ADDR bias, GM_ADDR scale, GM_ADDR pertokenScale,
                                            GM_ADDR y, GM_ADDR workSpace)
    {
        xGm_.SetGlobalBuffer((__gm__ xType*)x1);
        weightGm_.SetGlobalBuffer((__gm__ wType*)x2);
        if (m_ <= baseM_) {
            weightGm_.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        }
        if (biasDtype_ == DT_BF16) {
            biasGmBf16_.SetGlobalBuffer((__gm__ bfloat16_t*)bias);
        } else if (biasDtype_ == DT_FLOAT16) {
            biasGmFp16_.SetGlobalBuffer((__gm__ half*)bias);
        } else if (biasDtype_ == DT_FLOAT) {
            biasGmFp32_.SetGlobalBuffer((__gm__ float*)bias);
        } else if (hasBias_ != 0U) {
            biasGmInt32_.SetGlobalBuffer((__gm__ int32_t*)bias);
        }
        yGm_.SetGlobalBuffer((__gm__ yType*)y);
        scaleGm_.SetGlobalBuffer((__gm__ scaleType*)scale);
        if (isPerTensor_) {
            if constexpr (IsSameType<scaleType, bfloat16_t>::value) {
                scaleScalar_ = ToFloat(scaleGm_.GetValue(0));
            } else {
                scaleScalar_ = scaleGm_.GetValue(0);
            }
        }
        pertokenScaleGm_.SetGlobalBuffer((__gm__ float*)pertokenScale);
        uint64_t singleCoreOffset = static_cast<uint64_t>(baseM_) * DequantBmm::Align(singleCoreN_, baseN_);
        mmOutGm_.SetGlobalBuffer((__gm__ int32_t*)workSpace, usedCoreNum_ * singleCoreOffset);
    }

    __aicore__ inline void InitVectorBuffers()
    {
        pipe_->InitBuffer(vecQueSrc_, BUFFER_NUM, ubCalcM_ * ubCalcN_ * sizeof(int32_t));
        pipe_->InitBuffer(vecQueOut_, BUFFER_NUM, ubCalcM_ * ubCalcN_ * sizeof(yType));
        pipe_->InitBuffer(vecFp32Src_, ubCalcM_ * ubCalcN_ * sizeof(float));
        if (biasDtype_ != DT_INT32) {
            pipe_->InitBuffer(biasFp32Tmp_, ubCalcN_ * sizeof(float));
            pipe_->InitBuffer(vecQueBias_, BUFFER_NUM, ubCalcN_ * biasDtypeSize_);
        }
        if (!isPerTensor_) {
            pipe_->InitBuffer(vecQueScale_, BUFFER_NUM, ubCalcN_ * sizeof(scaleType));
            if constexpr (IsSameType<scaleType, bfloat16_t>::value) {
                pipe_->InitBuffer(vecFp32Scale_, ubCalcN_ * sizeof(float));
            }
        }
        pipe_->InitBuffer(vecQuePertokenScale_, 1, DequantBmm::Align(baseM_, 8U) * sizeof(float));
        pipe_->InitBuffer(broadcastFp32Tmp_, baseM_ * ubCalcN_ * sizeof(float));
        pertokenScaleLocal_ = vecQuePertokenScale_.AllocTensor<float>();
    }

    __aicore__ inline void CalcOffset(uint32_t batchIndex, uint32_t batchCoreIndx, uint32_t mCoreIndx,
                                      uint32_t nCoreIndx)
    {
        uint64_t batchAOffset = static_cast<uint64_t>((batchCoreIndx * singleCoreBatch_ + batchIndex) % batchA_);
        uint64_t batchBOffset = static_cast<uint64_t>((batchCoreIndx * singleCoreBatch_ + batchIndex) % batchB_);
        uint64_t batchCOffset = static_cast<uint64_t>(batchCoreIndx * singleCoreBatch_ + batchIndex);
        uint64_t nOffset = static_cast<uint64_t>(nCoreIndx) * singleCoreN_;
        uint64_t mOffset = static_cast<uint64_t>(mCoreIndx) * singleCoreM_;

        if constexpr (aFormat == CubeFormat::ND) {
            offsetA_ = aTrans ? batchAOffset * static_cast<uint64_t>(k_) * m_ + mOffset :
                                batchAOffset * static_cast<uint64_t>(k_) * m_ + mOffset * k_;
        } else if constexpr (aTrans) {
            offsetA_ = batchAOffset * DequantBmm::Align(k_, BMM_BLOCK_NUM) * DequantBmm::Align(m_, K0_INT8) +
                       DequantBmm::Align(mOffset, K0_INT8) * DequantBmm::Align(k_, BMM_BLOCK_NUM);
        } else {
            offsetA_ = batchAOffset * DequantBmm::Align(m_, BMM_BLOCK_NUM) * DequantBmm::Align(k_, K0_INT8) +
                       DequantBmm::Align(mOffset, BMM_BLOCK_NUM) * K0_INT8;
        }

        if constexpr (bFormat == CubeFormat::ND) {
            offsetB_ = batchBOffset * static_cast<uint64_t>(k_) * n_ + (bTrans ? nOffset * k_ : nOffset);
        } else if constexpr (bTrans) {
            offsetB_ = DequantBmm::Align(nOffset, BMM_BLOCK_NUM) * K0_INT8 +
                       batchBOffset * DequantBmm::Align(n_, BMM_BLOCK_NUM) * DequantBmm::Align(k_, K0_INT8);
        } else {
            offsetB_ = nOffset * DequantBmm::Align(k_, BMM_BLOCK_NUM) +
                       batchBOffset * DequantBmm::Align(n_, K0_INT8) * DequantBmm::Align(k_, BMM_BLOCK_NUM);
        }

        offsetC_ = static_cast<uint64_t>(blockIdx_) * baseM_ * DequantBmm::Align(singleCoreN_, baseN_);
        offsetY_ = batchCOffset * static_cast<uint64_t>(m_) * n_ + mOffset * n_ + nOffset;
        offsetBias_ = nOffset;
        offsetScale_ = nOffset;
        offsetPertokenScale_ = mOffset;
        if (biasThreeDim_) {
            offsetBias_ += batchCOffset * n_;
        }
    }

    __aicore__ inline void CalcMAxisOffset(uint32_t loopIdx, uint32_t nLoops)
    {
        if (loopIdx == 0) {
            return;
        }
        if constexpr (aFormat == CubeFormat::ND) {
            offsetA_ += aTrans ? baseM_ : baseM_ * k_;
        } else {
            offsetA_ += aTrans ? baseM_ * k_ : baseM_ * K0_INT8;
        }
        offsetPertokenScale_ += baseM_;

        uint64_t nOffset = static_cast<uint64_t>(baseN_) * (nLoops - 1);
        offsetY_ = offsetY_ - nOffset + static_cast<uint64_t>(baseM_) * n_;
        if (nLoops > 1) {
            if constexpr (bFormat == CubeFormat::ND) {
                offsetB_ -= bTrans ? nOffset * k_ : nOffset;
            } else if constexpr (bTrans) {
                offsetB_ -= DequantBmm::Align(nOffset, BMM_BLOCK_NUM) * K0_INT8;
            } else {
                offsetB_ -= nOffset * DequantBmm::Align(k_, BMM_BLOCK_NUM);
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
        if constexpr (bFormat == CubeFormat::ND) {
            offsetB_ += bTrans ? static_cast<uint64_t>(baseN_) * k_ : baseN_;
        } else if constexpr (bTrans) {
            offsetB_ += DequantBmm::Align(baseN_, BMM_BLOCK_NUM) * K0_INT8;
        } else {
            offsetB_ += static_cast<uint64_t>(baseN_) * DequantBmm::Align(k_, BMM_BLOCK_NUM);
        }
        offsetC_ += static_cast<uint64_t>(baseM_) * baseN_;
        offsetY_ += baseN_;
        offsetBias_ += baseN_;
        offsetScale_ += baseN_;
    }

    __aicore__ inline void InitCubeBuffers()
    {
        uint32_t aL1Bytes = Align256Bytes(baseM_ * Align32(singleCoreK_) * sizeof(xType));
        bL1BufferElements_ = Align256Bytes(baseN_ * kL1_ * sizeof(wType)) / sizeof(wType);
        uint32_t bL1Bytes = bL1BufferElements_ * sizeof(wType) * DOUBLE_BUFFER_NUM;
        l1A_ = LocalTensor<xType>(TPosition::A1, 0, aL1Bytes / sizeof(xType));
        l1B_ = LocalTensor<wType>(TPosition::A1, aL1Bytes, bL1Bytes / sizeof(wType));
        l1Bias_ = LocalTensor<int32_t>(TPosition::A1, aL1Bytes + bL1Bytes, baseN_);
        l0A_ = LocalTensor<xType>(TPosition::A2, 0, L0AB_HALF_ELEMENTS * DOUBLE_BUFFER_NUM);
        l0B_ = LocalTensor<wType>(TPosition::B2, 0, L0AB_HALF_ELEMENTS * DOUBLE_BUFFER_NUM);
        l0C_ = LocalTensor<int32_t>(TPosition::CO1, 0, L0C_HALF_ELEMENTS * DOUBLE_BUFFER_NUM);
    }

    __aicore__ inline void InitCubeEvents()
    {
        SetFlag<HardEvent::MTE1_MTE2>(B_L1_EVENT_BASE);
        SetFlag<HardEvent::MTE1_MTE2>(B_L1_EVENT_BASE + 1U);
        SetFlag<HardEvent::MTE1_MTE2>(BIAS_L1_EVENT);
        SetFlag<HardEvent::M_MTE1>(L0_EVENT_BASE);
        SetFlag<HardEvent::M_MTE1>(L0_EVENT_BASE + 1U);
        // Each half of L0C can be consumed by M only after its previous Fixpipe has completed.
        SetFlag<HardEvent::FIX_M>(EVENT_ID0);
        SetFlag<HardEvent::FIX_M>(EVENT_ID1);
    }

    __aicore__ inline void EndCubeEvents()
    {
        WaitFlag<HardEvent::M_MTE1>(L0_EVENT_BASE);
        WaitFlag<HardEvent::M_MTE1>(L0_EVENT_BASE + 1U);
        WaitFlag<HardEvent::MTE1_MTE2>(B_L1_EVENT_BASE);
        WaitFlag<HardEvent::MTE1_MTE2>(B_L1_EVENT_BASE + 1U);
        WaitFlag<HardEvent::MTE1_MTE2>(BIAS_L1_EVENT);
        WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
        WaitFlag<HardEvent::FIX_M>(EVENT_ID1);
    }

    __aicore__ inline void CopyFullA(const GlobalTensor<xType>& src, uint32_t mActual, uint32_t mAlign)
    {
        CopyNdToNz(l1A_, src, mActual, mAlign, singleCoreK_, k_);
        SetFlag<HardEvent::MTE2_MTE1>(A_L1_READY_EVENT);
        WaitFlag<HardEvent::MTE2_MTE1>(A_L1_READY_EVENT);
    }

    __aicore__ inline void CopyTileB(const LocalTensor<wType>& dst, const GlobalTensor<wType>& src, uint32_t nActual,
                                     uint32_t nAlign, uint32_t kActual, uint32_t kAlign)
    {
        if constexpr (bTrans) {
            // transB maps the logical N x K tile directly to NZ in one Nd2Nz DataCopy whenever the hardware stride
            // is representable. This mirrors CMCT and avoids decomposing the common path into K instructions.
            CopyNdToNz(dst, src, nActual, nAlign, kActual, k_);
        } else {
            // B[K, N] is already NZ: (n1, k1, k0, n0). Copy one K-L1 tile from every 32-column N block and pad
            // the L1 K stride from the NZ K alignment (16) to the int8 cube alignment (32).
            uint32_t kNzAlign = Align16(kActual);
            uint32_t srcKAlign = Align16(k_);
            uint32_t nBlockCount = nAlign / C0_INT8;
            uint32_t srcStrideBytes = (srcKAlign - kNzAlign) * C0_INT8;
            DataCopyExtParams copyParams;
            copyParams.blockLen = kNzAlign * C0_INT8;
            DataCopyPadExtParams<wType> padParams{false, 0, 0, 0};
            if (srcStrideBytes < STRIDE_LIMIT) {
                copyParams.blockCount = static_cast<uint16_t>(nBlockCount);
                copyParams.srcStride = srcStrideBytes;
                copyParams.dstStride = kAlign - kNzAlign;
                DataCopyPad(dst, src, copyParams, padParams);
                return;
            }

            // The MTE2 source-stride field is only 16 bits. Split by one 32-column N block when the stride between
            // adjacent NZ blocks cannot be represented; transposed ND B keeps using the single Nd2Nz instruction.
            copyParams.blockCount = 1;
            copyParams.srcStride = 0;
            copyParams.dstStride = 0;
            for (uint32_t nBlockIdx = 0; nBlockIdx < nBlockCount; ++nBlockIdx) {
                uint32_t dstOffset = nBlockIdx * kAlign * C0_INT8;
                uint64_t srcOffset = static_cast<uint64_t>(nBlockIdx) * srcKAlign * C0_INT8;
                DataCopyPad(dst[dstOffset], src[srcOffset], copyParams, padParams);
            }
        }
    }

    template <typename dataType>
    __aicore__ inline void CopyNdToNz(const LocalTensor<dataType>& dst, const GlobalTensor<dataType>& src,
                                      uint32_t rowActual, uint32_t rowAlign, uint32_t columnActual,
                                      uint32_t srcRowStride)
    {
        if (srcRowStride < STRIDE_LIMIT) {
            DataCopy(dst, src, Nd2NzParams(1, rowActual, columnActual, 0, srcRowStride, rowAlign, 1, 0));
            return;
        }
        for (uint32_t rowIdx = 0; rowIdx < rowActual; ++rowIdx) {
            DataCopy(dst[rowIdx * C0_INT8], src[rowIdx * srcRowStride],
                     Nd2NzParams(1, 1, columnActual, 0, 0, rowAlign, 0, 0));
        }
    }

    __aicore__ inline void LoadTileA(const LocalTensor<xType>& dst, uint32_t mAlign, uint32_t kAlign, uint32_t kOffset)
    {
        uint32_t srcKOffset = kOffset / C0_INT8 * mAlign * C0_INT8;
        for (uint32_t mBlockIdx = 0; mBlockIdx < mAlign / BLOCK_SIZE; ++mBlockIdx) {
            LoadData(dst[mBlockIdx * kAlign / C0_INT8 * FRACTAL_ELEMENTS_INT8],
                     l1A_[srcKOffset + mBlockIdx * FRACTAL_ELEMENTS_INT8],
                     LoadData2dParams(0, static_cast<uint16_t>(kAlign / C0_INT8), mAlign / BLOCK_SIZE, 0, 0, false, 0));
        }
    }

    __aicore__ inline void LoadTileB(const LocalTensor<wType>& dst, const LocalTensor<wType>& src, uint32_t nAlign,
                                     uint32_t kAlign, uint32_t kL1Align, uint32_t kOffsetInL1)
    {
        LoadData2DParamsV2 params;
        if constexpr (bTrans) {
            // The ND-to-NZ GM copy lays B out as (k1, n1, n0, k0). Select one baseK slice from the larger BL1
            // tile with a single non-transposed LoadData, matching CMCT's transposed-B path.
            params.mStartPosition = 0;
            params.kStartPosition = kOffsetInL1 / C0_INT8;
            params.mStep = nAlign / BLOCK_SIZE;
            params.kStep = kAlign / C0_INT8;
            params.srcStride = params.mStep;
            params.dstStride = params.mStep;
            params.ifTranspose = false;
        } else {
            // Convert the NZ weight layout (n1, k1, k0, n0) to the L0B layout in one transposed LoadData, matching
            // CMCT's non-transposed weight-NZ path.
            params.mStartPosition = kOffsetInL1 / BLOCK_SIZE;
            params.kStartPosition = 0;
            params.mStep = kAlign / BLOCK_SIZE;
            params.kStep = nAlign / C0_INT8;
            params.srcStride = kL1Align / BLOCK_SIZE;
            params.dstStride = nAlign / BLOCK_SIZE;
            params.ifTranspose = true;
        }
        LoadData(dst, src, params);
    }

    __aicore__ inline void CopyBiasToBt(uint32_t nActual, uint32_t nAlign, uint32_t btOffset)
    {
        WaitFlag<HardEvent::MTE1_MTE2>(BIAS_L1_EVENT);
        DataCopyParams gmToL1Params{1, static_cast<uint16_t>(nActual * sizeof(int32_t)), 0, 0};
        DataCopyPadParams padParams;
        DataCopyPad(l1Bias_, biasGmInt32_[offsetBias_], gmToL1Params, padParams);
        SetFlag<HardEvent::MTE2_MTE1>(BIAS_L1_EVENT);
        WaitFlag<HardEvent::MTE2_MTE1>(BIAS_L1_EVENT);
        uint16_t burstLength = static_cast<uint16_t>(((nAlign / 8U) + 1U) / 2U * 2U);
        DataCopy(biasBt_[btOffset], l1Bias_, DataCopyParams{1, burstLength, 0, 0});
        SetFlag<HardEvent::MTE1_MTE2>(BIAS_L1_EVENT);
    }

    __aicore__ inline void PrefetchTileB(uint32_t kL1Idx, uint32_t nActual, uint32_t nAlign)
    {
        uint32_t kL1Loops = DequantBmm::CeilDiv(singleCoreK_, kL1_);
        uint32_t kL1Actual = kL1Idx == kL1Loops - 1U ? singleCoreK_ - (kL1Loops - 1U) * kL1_ : kL1_;
        uint32_t kL1Align = Align32(kL1Actual);
        uint64_t kOffset = static_cast<uint64_t>(kL1Idx) * kL1_;
        uint64_t bOffset = bTrans ? kOffset : kOffset * C0_INT8;
        uint16_t bL1BufferId = kL1Idx & 1U;
        uint16_t bL1Event = B_L1_EVENT_BASE + bL1BufferId;
        LocalTensor<wType> bL1Tile = l1B_[bL1BufferId * bL1BufferElements_];

        WaitFlag<HardEvent::MTE1_MTE2>(bL1Event);
        CopyTileB(bL1Tile, weightGm_[offsetB_ + bOffset], nActual, nAlign, kL1Actual, kL1Align);
        SetFlag<HardEvent::MTE2_MTE1>(bL1Event);
    }

    __aicore__ inline void BasicApiMMCompute(uint32_t singleM, uint32_t singleN)
    {
        uint32_t mAlign = Align16(singleM);
        uint32_t nAlign = bTrans ? Align16(singleN) : Align32(singleN);
        uint32_t kL1Loops = DequantBmm::CeilDiv(singleCoreK_, kL1_);
        uint16_t l0cEvent = l0cPingPong_ & 1U;
        uint32_t l0cOffset = l0cEvent * L0C_HALF_ELEMENTS;
        uint32_t biasBtOffset = l0cEvent * baseN_;
        bool withInt32Bias = hasBias_ != 0U && biasDtype_ == DT_INT32;

        WaitFlag<HardEvent::FIX_M>(l0cEvent);
        if (withInt32Bias) {
            CopyBiasToBt(singleN, nAlign, biasBtOffset);
        }

        PrefetchTileB(0, singleN, nAlign);
        uint32_t globalKLoopIdx = 0;
        // Outer K loop: move stepKb * baseK from GM to one of the two BL1 buffers.
        for (uint32_t kL1Idx = 0; kL1Idx < kL1Loops; ++kL1Idx) {
            uint32_t kL1Actual = kL1Idx == kL1Loops - 1U ? singleCoreK_ - (kL1Loops - 1U) * kL1_ : kL1_;
            uint32_t kL1Align = Align32(kL1Actual);
            uint32_t kL0Loops = DequantBmm::CeilDiv(kL1Actual, baseK_);
            uint16_t bL1BufferId = kL1Idx & 1U;
            uint16_t bL1Event = B_L1_EVENT_BASE + bL1BufferId;
            LocalTensor<wType> bL1Tile = l1B_[bL1BufferId * bL1BufferElements_];

            if (kL1Idx + 1U < kL1Loops) {
                PrefetchTileB(kL1Idx + 1U, singleN, nAlign);
            }
            WaitFlag<HardEvent::MTE2_MTE1>(bL1Event);
            // Inner K loop: split the resident BL1 tile into baseK blocks and move AL1/BL1 to L0A/L0B.
            for (uint32_t kL0Idx = 0; kL0Idx < kL0Loops; ++kL0Idx, ++globalKLoopIdx) {
                uint32_t kOffsetInL1 = kL0Idx * baseK_;
                uint32_t kActual = kL0Idx == kL0Loops - 1U ? kL1Actual - kOffsetInL1 : baseK_;
                uint32_t kAlign = Align32(kActual);
                uint32_t kOffset = kL1Idx * kL1_ + kOffsetInL1;
                uint16_t l0BufferId = globalKLoopIdx & 1U;
                uint16_t l0Event = L0_EVENT_BASE + l0BufferId;
                LocalTensor<xType> l0ATile = l0A_[l0BufferId * L0AB_HALF_ELEMENTS];
                LocalTensor<wType> l0BTile = l0B_[l0BufferId * L0AB_HALF_ELEMENTS];

                WaitFlag<HardEvent::M_MTE1>(l0Event);
                LoadTileA(l0ATile, mAlign, kAlign, kOffset);
                LoadTileB(l0BTile, bL1Tile, nAlign, kAlign, kL1Align, kOffsetInL1);
                if (kL0Idx == kL0Loops - 1U) {
                    SetFlag<HardEvent::MTE1_MTE2>(bL1Event);
                }
                SetFlag<HardEvent::MTE1_M>(l0Event);
                WaitFlag<HardEvent::MTE1_M>(l0Event);

                bool firstK = kL1Idx == 0U && kL0Idx == 0U;
                MmadParams params;
                params.m = singleM;
                params.n = bTrans ? singleN : nAlign;
                params.k = kActual;
                // L0C is double buffered and its lifetime is guarded explicitly by M_FIX/FIX_M. Unit flag uses a
                // single implicit accumulation dependency and must stay disabled for this ping-pong protocol.
                params.unitFlag = 0;
                params.cmatrixSource = firstK && withInt32Bias;
                params.cmatrixInitVal = firstK && !withInt32Bias;
                if (firstK && withInt32Bias) {
                    Mmad(l0C_[l0cOffset], l0ATile, l0BTile, biasBt_[biasBtOffset], params);
                } else {
                    Mmad(l0C_[l0cOffset], l0ATile, l0BTile, params);
                }
                SetFlag<HardEvent::M_MTE1>(l0Event);
            }
        }

        SetFlag<HardEvent::M_FIX>(l0cEvent);
        WaitFlag<HardEvent::M_FIX>(l0cEvent);
        FixpipeParamsV220 fixpipeParams(singleN, singleM, mAlign, singleN, false);
        fixpipeParams.quantPre = QuantMode_t::NoQuant;
        fixpipeParams.unitFlag = 0;
        Fixpipe<int32_t, int32_t, CFG_ROW_MAJOR>(mmOutGm_[offsetC_], l0C_[l0cOffset], fixpipeParams);
        SetFlag<HardEvent::FIX_M>(l0cEvent);
        ++l0cPingPong_;
    }

    __aicore__ inline void PertokenGm2Ub(uint32_t singleM)
    {
        DataCopyParams copyParams{1, static_cast<uint16_t>(singleM * sizeof(float)), 0, 0};
        DataCopyPadParams padParams;
        DataCopyPad(pertokenScaleLocal_, pertokenScaleGm_[offsetPertokenScale_], copyParams, padParams);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID5);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID5);
    }

    __aicore__ inline void ScaleGm2Ub(uint32_t curAivN)
    {
        LocalTensor<scaleType> scaleLocal = vecQueScale_.AllocTensor<scaleType>();
        DataCopyParams copyParams{1, static_cast<uint16_t>(curAivN * sizeof(scaleType)), 0, 0};
        DataCopyPadParams padParams;
        DataCopyPad(scaleLocal, scaleGm_[offsetScale_], copyParams, padParams);
        vecQueScale_.EnQue<scaleType>(scaleLocal);
    }

    __aicore__ inline void BiasGm2Ub(uint32_t curAivN)
    {
        DataCopyParams copyParams{1, static_cast<uint16_t>(curAivN * biasDtypeSize_), 0, 0};
        DataCopyPadParams padParams;
        if (biasDtype_ == DT_BF16) {
            LocalTensor<bfloat16_t> biasLocal = vecQueBias_.AllocTensor<bfloat16_t>();
            DataCopyPad(biasLocal, biasGmBf16_[offsetBias_], copyParams, padParams);
            vecQueBias_.EnQue<bfloat16_t>(biasLocal);
        } else if (biasDtype_ == DT_FLOAT16) {
            LocalTensor<half> biasLocal = vecQueBias_.AllocTensor<half>();
            DataCopyPad(biasLocal, biasGmFp16_[offsetBias_], copyParams, padParams);
            vecQueBias_.EnQue<half>(biasLocal);
        } else if (biasDtype_ == DT_FLOAT) {
            LocalTensor<float> biasLocal = vecQueBias_.AllocTensor<float>();
            DataCopyPad(biasLocal, biasGmFp32_[offsetBias_], copyParams, padParams);
            vecQueBias_.EnQue<float>(biasLocal);
        }
    }

    __aicore__ inline void CastBiasToFp32(LocalTensor<float>& biasFp32, uint32_t computedAivN)
    {
        if (biasDtype_ == DT_INT32) {
            return;
        }
        biasFp32 = biasFp32Tmp_.Get<float>();
        if (biasDtype_ == DT_BF16) {
            LocalTensor<bfloat16_t> biasLocal = vecQueBias_.DeQue<bfloat16_t>();
            Cast(biasFp32, biasLocal, RoundMode::CAST_NONE, computedAivN);
            PipeBarrier<PIPE_V>();
            vecQueBias_.FreeTensor(biasLocal);
        } else if (biasDtype_ == DT_FLOAT16) {
            LocalTensor<half> biasLocal = vecQueBias_.DeQue<half>();
            Cast(biasFp32, biasLocal, RoundMode::CAST_NONE, computedAivN);
            PipeBarrier<PIPE_V>();
            vecQueBias_.FreeTensor(biasLocal);
        } else if (biasDtype_ == DT_FLOAT) {
            LocalTensor<float> biasLocal = vecQueBias_.DeQue<float>();
            biasFp32 = biasLocal;
            PipeBarrier<PIPE_V>();
            vecQueBias_.FreeTensor(biasLocal);
        }
    }

    __aicore__ inline void AddBias(const LocalTensor<float>& dstLocal, const LocalTensor<float>& biasLocal,
                                   uint32_t curAivM, uint32_t computedAivN)
    {
        for (uint32_t mIdx = 0; mIdx < curAivM; ++mIdx) {
            Add(dstLocal[mIdx * computedAivN], dstLocal[mIdx * computedAivN], biasLocal, computedAivN);
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void MulPertokenAndScale(LocalTensor<float>& broadcastFp32,
                                               const LocalTensor<float>& scaleLocalFp32,
                                               const uint32_t (&broadcastShape)[M_N_TWO_DIMS], uint32_t calCount)
    {
        uint32_t singleM = broadcastShape[0];
        uint32_t computedAivN = broadcastShape[1];
        for (uint32_t mIdx = 0; mIdx < singleM; ++mIdx) {
            Mul(broadcastFp32[computedAivN * mIdx], broadcastFp32[computedAivN * mIdx], scaleLocalFp32, calCount);
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void BroadcastPertoken(LocalTensor<float>& broadcastFp32, uint32_t singleM, uint32_t computedAivN)
    {
        const uint32_t dstShape[M_N_TWO_DIMS] = {singleM, computedAivN};
        const uint32_t srcShape[M_N_TWO_DIMS] = {singleM, 1};
        BroadCast<float, M_N_TWO_DIMS, 1>(broadcastFp32, pertokenScaleLocal_, dstShape, srcShape);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void PreUbProcess(LocalTensor<float>& broadcastFp32, uint32_t singleM, uint32_t curAicN)
    {
        uint32_t computedAivN = DequantBmm::Align(curAicN);
        const uint32_t broadcastShape[M_N_TWO_DIMS] = {singleM, computedAivN};
        BroadcastPertoken(broadcastFp32, singleM, computedAivN);

        if (isPerTensor_) {
            Muls(broadcastFp32, broadcastFp32, scaleScalar_, singleM * computedAivN);
            PipeBarrier<PIPE_V>();
        } else {
            ScaleGm2Ub(curAicN);
            LocalTensor<scaleType> scaleLocal = vecQueScale_.DeQue<scaleType>();
            if constexpr (IsSameType<scaleType, bfloat16_t>::value) {
                LocalTensor<float> scaleLocalFp32 = vecFp32Scale_.Get<float>();
                Cast(scaleLocalFp32, scaleLocal, RoundMode::CAST_NONE, computedAivN);
                PipeBarrier<PIPE_V>();
                MulPertokenAndScale(broadcastFp32, scaleLocalFp32, broadcastShape, DequantBmm::Align(curAicN));
            } else {
                MulPertokenAndScale(broadcastFp32, scaleLocal, broadcastShape, DequantBmm::Align(curAicN, 8U));
            }
            vecQueScale_.FreeTensor(scaleLocal);
        }
        if (biasDtype_ != DT_INT32) {
            BiasGm2Ub(curAicN);
        }
    }

    __aicore__ inline void PostUbProcess(LocalTensor<float>& resFp32, uint32_t curAicM, uint32_t curAicN)
    {
        LocalTensor<float> biasFp32;
        uint32_t curAivM = DequantBmm::Min(ubCalcM_, curAicM);
        uint32_t mUbLoops = DequantBmm::CeilDiv(curAicM, ubCalcM_);
        DataCopyParams gmToUbParams{static_cast<uint16_t>(curAivM), static_cast<uint16_t>(curAicN * sizeof(int32_t)), 0,
                                    0};
        DataCopyExtParams ubToGmParams{static_cast<uint16_t>(curAivM), static_cast<uint32_t>(curAicN * sizeof(yType)),
                                       0, static_cast<uint32_t>((n_ - curAicN) * sizeof(yType)), 0};
        DataCopyPadParams padParams;
        uint32_t computedAivN = DequantBmm::Align(curAicN);
        if (computedAivN != DequantBmm::Align(curAicN, 8U)) {
            gmToUbParams.dstStride = 1;
        }
        CastBiasToFp32(biasFp32, computedAivN);

        for (uint32_t mUbLoopIdx = 0; mUbLoopIdx < mUbLoops; ++mUbLoopIdx) {
            if (mUbLoopIdx != 0 && mUbLoopIdx == mUbLoops - 1) {
                curAivM = curAicM - ubCalcM_ * (mUbLoops - 1);
                gmToUbParams.blockCount = curAivM;
                ubToGmParams.blockCount = curAivM;
            }
            LocalTensor<int32_t> srcLocal = vecQueSrc_.AllocTensor<int32_t>();
            LocalTensor<float> srcFp32 = vecFp32Src_.AllocTensor<float>();
            LocalTensor<yType> dstLocal = vecQueOut_.AllocTensor<yType>();

            uint64_t srcOffset = offsetC_ + static_cast<uint64_t>(mUbLoopIdx) * ubCalcM_ * curAicN;
            DataCopyPad(srcLocal, mmOutGm_[srcOffset], gmToUbParams, padParams);
            vecQueSrc_.EnQue<int32_t>(srcLocal);
            srcLocal = vecQueSrc_.DeQue<int32_t>();
            Cast(srcFp32, srcLocal, RoundMode::CAST_RINT, curAivM * computedAivN);
            PipeBarrier<PIPE_V>();

            uint32_t scaleOffset = mUbLoopIdx * ubCalcM_ * computedAivN;
            LocalTensor<float> curResFp32 = resFp32[scaleOffset];
            Mul(curResFp32, curResFp32, srcFp32, curAivM * computedAivN);
            PipeBarrier<PIPE_V>();
            if (biasDtype_ != DT_INT32) {
                AddBias(curResFp32, biasFp32, curAivM, computedAivN);
            }

            Cast(dstLocal, curResFp32, RoundMode::CAST_RINT, curAivM * computedAivN);
            vecQueOut_.EnQue<yType>(dstLocal);
            vecQueSrc_.FreeTensor(srcLocal);
            uint64_t yOffset = offsetY_ + static_cast<uint64_t>(mUbLoopIdx) * ubCalcM_ * n_;
            dstLocal = vecQueOut_.DeQue<yType>();
            DataCopyPad(yGm_[yOffset], dstLocal, ubToGmParams);
            vecQueOut_.FreeTensor(dstLocal);
        }
    }

    __aicore__ inline void MMDequantCompute(uint32_t singleM, uint32_t singleN, bool isNotFirstBatch,
                                            bool isNotLastBatch)
    {
        uint32_t fixpNTimes = DequantBmm::CeilDiv(singleN, baseN_);
        uint32_t curAicN = baseN_;
        uint32_t fixpNInnerTimes = 15;
        uint32_t fixpNOuterTimes = DequantBmm::CeilDiv(fixpNTimes, fixpNInnerTimes);
        uint32_t realFixpInnerIdx = 0;
        for (uint32_t fixpOuterIdx = 0; fixpOuterIdx < fixpNOuterTimes; ++fixpOuterIdx) {
            if ASCEND_IS_AIC {
                if (isNotFirstBatch || fixpOuterIdx > 0) {
                    WaitEvent(0x5);
                }
                if (fixpOuterIdx == 0) {
                    // The previous M/batch has completed the C/V handshake before AL1 is overwritten. AL1 then
                    // remains read-only for every N and K tile of the current M block.
                    CopyFullA(xGm_[offsetA_], singleM, Align16(singleM));
                }
            }

            for (uint32_t fixpInnerIdx = 0; fixpInnerIdx < fixpNInnerTimes; ++fixpInnerIdx) {
                if (realFixpInnerIdx == fixpNTimes - 1) {
                    curAicN = singleN - baseN_ * (fixpNTimes - 1);
                    fixpNInnerTimes = fixpInnerIdx;
                }
                CalcNAxisOffset(realFixpInnerIdx);
                if ASCEND_IS_AIC {
                    BasicApiMMCompute(singleM, curAicN);
                    NotifyEvent<PIPE_FIX>(0x4);
                }

                if ASCEND_IS_AIV {
                    LocalTensor<float> broadcastFp32 = broadcastFp32Tmp_.Get<float>();
                    if (GetSubBlockIdx() == 0) {
                        PreUbProcess(broadcastFp32, singleM, curAicN);
                    }
                    WaitEvent(0x4);
                    if (GetSubBlockIdx() == 0) {
                        PostUbProcess(broadcastFp32, singleM, curAicN);
                    }
                }
                ++realFixpInnerIdx;
            }

            if ASCEND_IS_AIV {
                if (isNotLastBatch || fixpOuterIdx != fixpNOuterTimes - 1) {
                    NotifyEvent<PIPE_MTE2>(0x5);
                }
            }
        }
    }

private:
    GlobalTensor<xType> xGm_;
    GlobalTensor<wType> weightGm_;
    GlobalTensor<int32_t> biasGmInt32_;
    GlobalTensor<bfloat16_t> biasGmBf16_;
    GlobalTensor<half> biasGmFp16_;
    GlobalTensor<float> biasGmFp32_;
    GlobalTensor<yType> yGm_;
    GlobalTensor<scaleType> scaleGm_;
    GlobalTensor<float> pertokenScaleGm_;
    GlobalTensor<int32_t> mmOutGm_;

    TPipe* pipe_;
    TQue<QuePosition::VECIN, 1> vecQueSrc_;
    TQue<QuePosition::VECIN, 1> vecQueScale_;
    TQue<QuePosition::VECIN, 1> vecQuePertokenScale_;
    TQue<QuePosition::VECIN, 1> vecQueBias_;
    TQue<QuePosition::VECOUT, 1> vecQueOut_;
    TBuf<TPosition::VECCALC> vecFp32Src_;
    TBuf<TPosition::VECCALC> broadcastFp32Tmp_;
    TBuf<TPosition::VECCALC> vecFp32Scale_;
    TBuf<TPosition::VECCALC> biasFp32Tmp_;
    LocalTensor<float> pertokenScaleLocal_;

    uint32_t blockIdx_{0};
    uint32_t hasBias_{0};
    uint32_t biasDtype_{0};
    uint32_t biasDtypeSize_{0};
    float scaleScalar_{0.0F};
    uint64_t offsetA_{0};
    uint64_t offsetB_{0};
    uint64_t offsetC_{0};
    uint64_t offsetY_{0};
    uint64_t offsetBias_{0};
    uint64_t offsetScale_{0};
    uint64_t offsetPertokenScale_{0};

    uint32_t isPerTensor_{0};
    uint32_t biasThreeDim_{0};
    uint32_t batch_{0};
    uint32_t batchA_{0};
    uint32_t batchB_{0};
    uint32_t singleCoreBatch_{0};
    uint32_t m_{0};
    uint32_t n_{0};
    uint32_t k_{0};
    uint32_t singleCoreM_{0};
    uint32_t singleCoreN_{0};
    uint32_t singleCoreK_{0};
    uint32_t usedCoreNum_{0};
    uint32_t baseM_{0};
    uint32_t baseN_{0};
    uint32_t ubCalcM_{0};
    uint32_t ubCalcN_{0};

    LocalTensor<xType> l1A_;
    LocalTensor<wType> l1B_;
    LocalTensor<int32_t> l1Bias_;
    LocalTensor<xType> l0A_;
    LocalTensor<wType> l0B_;
    LocalTensor<int32_t> l0C_;
    LocalTensor<int32_t> biasBt_{TPosition::C2, 0, BIAS_BT_ELEMENTS};
    uint32_t baseK_{0};
    uint32_t kL1_{0};
    uint32_t bL1BufferElements_{0};
    uint32_t l0cPingPong_{0};
};
} // namespace AscendC

#endif // QUANT_BATCH_MATMUL_V3_PERTOKEN_BASIC_API_H
