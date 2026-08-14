/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef ADD_RMS_NORM_REGBASE_TRANS_H
#define ADD_RMS_NORM_REGBASE_TRANS_H
#include "add_rms_norm_regbase_common.h"
#include "../../rms_norm/rms_norm_base.h"
#include "../inc/platform.h"
#include "kernel_operator.h"
#include "../../norm_common/reduce_common_regbase.h"

namespace AddRmsNorm {
using namespace AscendC;
using namespace AscendC::MicroAPI;

constexpr int32_t TRANS_CONST_TWO = 2;
constexpr int64_t TRANS_DATA_BLOCK_COUNT = 16;
constexpr int64_t TRANS_DATA_BLOCK_COUNT_HALF = 8;
constexpr uint32_t TRANS_VL_FP32 = platform::GetVRegSize() / sizeof(float);

constexpr static AscendC::MicroAPI::CastTrait castTraitB16ToFp32 = {
    AscendC::MicroAPI::RegLayout::ZERO,
    AscendC::MicroAPI::SatMode::UNKNOWN,
    AscendC::MicroAPI::MaskMergeMode::ZEROING,
    AscendC::RoundMode::UNKNOWN,
};

constexpr static AscendC::MicroAPI::CastTrait castTraitFp32ToB16 = {
    AscendC::MicroAPI::RegLayout::ZERO,
    AscendC::MicroAPI::SatMode::NO_SAT,
    AscendC::MicroAPI::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT,
};

template <typename T>
class KernelAddRmsNormRegBaseTrans {
    static constexpr int32_t BUFFER_NUM = 2;
    static constexpr uint32_t BLOCK_SIZE = platform::GetUbBlockSize();

    static constexpr AscendC::RoundMode CAST_DOWN = IsSameType<T, bfloat16_t>::value ? AscendC::RoundMode::CAST_RINT :
                                                                                       AscendC::RoundMode::CAST_NONE;
    static constexpr AscendC::RoundMode CAST_UP = AscendC::RoundMode::CAST_NONE;

public:
    __aicore__ inline KernelAddRmsNormRegBaseTrans(TPipe* pipe) { pPipe = pipe; }

    __aicore__ inline void Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR gamma, GM_ADDR y, GM_ADDR rstd, GM_ADDR x,
                                const AddRMSNormRegbaseTransTilingData* tiling)
    {
        ASSERT(GetBlockNum() != 0 && "Block dim can not be zero!");
        tl_ = tiling;
        numRow = tiling->numRow;
        numCol = tiling->numCol;
        rAligned = tiling->rAligned;
        rTileBase = tiling->rTileBase;
        tileA0Len = tiling->tileA0Len;
        tileA0Tail = tiling->tileA0Tail;
        totalTiles = tiling->totalTiles;
        tilesPerCore = tiling->tilesPerCore;
        epsilon = tiling->epsilon;
        avgFactor = tiling->avgFactor;

        xGm1.SetGlobalBuffer((__gm__ T*)x1);
        xGm2.SetGlobalBuffer((__gm__ T*)x2);
        gammaGm.SetGlobalBuffer((__gm__ T*)gamma);
        yGm.SetGlobalBuffer((__gm__ T*)y);
        rstdGm.SetGlobalBuffer((__gm__ float*)rstd);
        xOutGm.SetGlobalBuffer((__gm__ T*)x);

        uint64_t xShapeLen = tileA0Len * rAligned;
        pPipe->InitBuffer(x1Queue_, BUFFER_NUM, xShapeLen * sizeof(T));
        pPipe->InitBuffer(x2Queue_, BUFFER_NUM, xShapeLen * sizeof(T));
        pPipe->InitBuffer(yQueue_, BUFFER_NUM, xShapeLen * sizeof(T));
        pPipe->InitBuffer(xOutQueue_, BUFFER_NUM, xShapeLen * sizeof(T));
        pPipe->InitBuffer(gammaQueue_, 1, rAligned * sizeof(T));
        pPipe->InitBuffer(xAddBuf_, BUFFER_NUM * xShapeLen * sizeof(float));
        pPipe->InitBuffer(sqBuf_, BUFFER_NUM * xShapeLen * sizeof(float));
        pPipe->InitBuffer(tmpBuf_, xShapeLen * sizeof(float));
        pPipe->InitBuffer(sumBuf_, tileA0Len * sizeof(float));
        pPipe->InitBuffer(rstdBuf_, tileA0Len * sizeof(float));
        pPipe->InitBuffer(gammaPaddedBuf_, TRANS_DATA_BLOCK_COUNT * TRANS_VL_FP32 * sizeof(float));
        pPipe->InitBuffer(yFp32Buf_, tileA0Len * rAligned * sizeof(float));
        pPipe->InitBuffer(xAddOutBuf_, tileA0Len * rAligned * sizeof(float));
    }

    __aicore__ inline void Process()
    {
        int64_t blockIdx = GetBlockIdx();
        int64_t beginIdx = blockIdx * tilesPerCore;
        int64_t endIdx = beginIdx + tilesPerCore;
        endIdx = endIdx > static_cast<int64_t>(totalTiles) ? static_cast<int64_t>(totalTiles) : endIdx;

        CopyInGamma();
        LocalTensor<T> gammaLocal = gammaQueue_.DeQue<T>();

        // gamma cast 到 fp32 并读标量到数组
        LocalTensor<float> gammaFp32 = tmpBuf_.Get<float>();
        Cast(gammaFp32, gammaLocal, CAST_UP, numCol);
        PipeBarrier<PIPE_V>();
        event_t event_v_s = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
        SetFlag<HardEvent::V_S>(event_v_s);
        WaitFlag<HardEvent::V_S>(event_v_s);
        float gammaVals[16];
        for (uint32_t i = 0; i < numCol && i < 16; i++) {
            gammaVals[i] = gammaFp32.GetValue(i);
        }

        for (int64_t curIdx = beginIdx; curIdx < endIdx; curIdx++) {
            uint32_t curTileA0Len = (curIdx == static_cast<int64_t>(totalTiles) - 1) ? tileA0Tail : tileA0Len;
            int64_t xOffset = curIdx * tileA0Len * numCol;
            CopyInX(xOffset, curTileA0Len);
            Compute(curTileA0Len, gammaVals);
            CopyOutY(xOffset, curTileA0Len);
            PipeBarrier<PIPE_MTE3>();
            CopyOutX(xOffset, curTileA0Len);
            CopyOutRstd(curIdx * tileA0Len, curTileA0Len);
        }
        gammaQueue_.FreeTensor(gammaLocal);
    }

private:
    __aicore__ inline void CopyInGamma()
    {
        LocalTensor<T> gammaLocal = gammaQueue_.AllocTensor<T>();
        DataCopyExtParams params;
        params.blockCount = 1;
        params.blockLen = numCol * sizeof(T);
        DataCopyPadExtParams<T> padParams;
        padParams.isPad = false;
        DataCopyPad(gammaLocal, gammaGm, params, padParams);
        gammaQueue_.EnQue(gammaLocal);
    }

    __aicore__ inline void CopyInX(int64_t xGmOffset, uint32_t curTileA0Len)
    {
        // MultiCopy 转置搬入: GM (A0,R) -> UB (R,A0)
        static constexpr MultiCopyConfig config = {false};
        MultiCopyLoopInfo<TRANS_CONST_TWO> copyLoopInfo;
        copyLoopInfo.loopSrcStride[0] = 1;
        copyLoopInfo.loopSrcStride[1] = numCol;
        copyLoopInfo.loopDstStride[0] = tileA0Len;
        copyLoopInfo.loopDstStride[1] = 1;
        copyLoopInfo.loopSize[0] = numCol;
        copyLoopInfo.loopSize[1] = curTileA0Len;
        MultiCopyParams<T, TRANS_CONST_TWO> params = {copyLoopInfo, 0};

        LocalTensor<T> x1Local = x1Queue_.AllocTensor<T>();
        DataCopy<T, TRANS_CONST_TWO, config>(x1Local, xGm1[xGmOffset], params);
        x1Queue_.EnQue(x1Local);

        LocalTensor<T> x2Local = x2Queue_.AllocTensor<T>();
        DataCopy<T, TRANS_CONST_TWO, config>(x2Local, xGm2[xGmOffset], params);
        x2Queue_.EnQue(x2Local);
    }

    __aicore__ inline void Compute(uint32_t curTileA0Len, const float* gammaVals)
    {
        LocalTensor<T> x1Local = x1Queue_.DeQue<T>();
        LocalTensor<T> x2Local = x2Queue_.DeQue<T>();
        LocalTensor<float> xAdd = xAddBuf_.Get<float>();
        LocalTensor<float> sq = sqBuf_.Get<float>();

        uint32_t totalLen = static_cast<uint32_t>(tileA0Len * rAligned);
        if constexpr (IsSameType<T, float>::value) {
            Add(xAdd, x1Local, x2Local, totalLen);
            PipeBarrier<PIPE_V>();
        } else {
            LocalTensor<float> x1Fp32 = tmpBuf_.Get<float>();
            Cast(x1Fp32, x1Local, CAST_UP, totalLen);
            PipeBarrier<PIPE_V>();
            LocalTensor<float> x2Fp32 = sqBuf_.Get<float>();
            Cast(x2Fp32, x2Local, CAST_UP, totalLen);
            PipeBarrier<PIPE_V>();
            Add(xAdd, x1Fp32, x2Fp32, totalLen);
            PipeBarrier<PIPE_V>();
        }
        Mul(sq, xAdd, xAdd, totalLen);
        PipeBarrier<PIPE_V>();
        if (curTileA0Len < tileA0Len) {
            uint32_t padLen = static_cast<uint32_t>(tileA0Len - curTileA0Len);
            for (uint32_t i = 0; i < numCol; i++) {
                Duplicate(sq[i * tileA0Len + curTileA0Len], 0.0f, padLen);
                Duplicate(xAdd[i * tileA0Len + curTileA0Len], 0.0f, padLen);
            }
            PipeBarrier<PIPE_V>();
        }
        // zero-pad sq 的 padding R 行（numCol 到 rAligned-1），避免未初始化数据影响 ReduceSum
        if (rAligned > numCol) {
            uint32_t padRows = static_cast<uint32_t>(rAligned - numCol);
            for (uint32_t i = 0; i < padRows; i++) {
                Duplicate(sq[(numCol + i) * tileA0Len], 0.0f, static_cast<uint32_t>(tileA0Len));
            }
            PipeBarrier<PIPE_V>();
        }

        x1Queue_.FreeTensor(x1Local);
        x2Queue_.FreeTensor(x2Local);

        LocalTensor<float> sumLocal = sumBuf_.Get<float>();
        uint32_t srcShape[2] = {static_cast<uint32_t>(numCol), static_cast<uint32_t>(tileA0Len)};
        AscendC::ReduceSum<float, Pattern::Reduce::RA, true>(sumLocal, sq, srcShape, false);
        PipeBarrier<PIPE_V>();

        LocalTensor<float> rstdLocal = rstdBuf_.Get<float>();
        ComputeRstd(sumLocal, rstdLocal, static_cast<uint32_t>(tileA0Len));

        // gamma 从数组读取标量
        LocalTensor<T> yLocal = yQueue_.AllocTensor<T>();
        LocalTensor<T> xOutLocal = xOutQueue_.AllocTensor<T>();
        for (uint32_t i = 0; i < numCol; i++) {
            uint32_t offset = i * tileA0Len;
            float gammaVal = gammaVals[i];
            LocalTensor<float> yFp32 = sqBuf_.Get<float>();
            Muls(yFp32, xAdd[offset], gammaVal, static_cast<uint32_t>(tileA0Len));
            PipeBarrier<PIPE_V>();
            Mul(yFp32, yFp32, rstdLocal, static_cast<uint32_t>(tileA0Len));
            PipeBarrier<PIPE_V>();
            if constexpr (IsSameType<T, float>::value) {
                DataCopy(yLocal[offset], yFp32, static_cast<uint32_t>(tileA0Len));
                DataCopy(xOutLocal[offset], xAdd[offset], static_cast<uint32_t>(tileA0Len));
            } else {
                Cast(yLocal[offset], yFp32, CAST_DOWN, static_cast<uint32_t>(tileA0Len));
                Cast(xOutLocal[offset], xAdd[offset], CAST_DOWN, static_cast<uint32_t>(tileA0Len));
            }
            PipeBarrier<PIPE_V>();
        }
        if (curTileA0Len < tileA0Len) {
            uint32_t padLen = static_cast<uint32_t>(tileA0Len - curTileA0Len);
            for (uint32_t i = 0; i < numCol; i++) {
                uint32_t off = static_cast<uint32_t>(i * tileA0Len + curTileA0Len);
                Duplicate(yLocal[off], static_cast<T>(0), padLen);
                Duplicate(xOutLocal[off], static_cast<T>(0), padLen);
            }
            PipeBarrier<PIPE_V>();
        }
        if (rAligned > numCol) {
            uint32_t padRows = static_cast<uint32_t>(rAligned - numCol);
            for (uint32_t i = 0; i < padRows; i++) {
                uint32_t off = (numCol + i) * tileA0Len;
                Duplicate(yLocal[off], static_cast<T>(0), tileA0Len);
                Duplicate(xOutLocal[off], static_cast<T>(0), tileA0Len);
            }
            PipeBarrier<PIPE_V>();
        }
        yQueue_.EnQue<T>(yLocal);
        xOutQueue_.EnQue<T>(xOutLocal);
    }

    __aicore__ inline void ComputeRstd(LocalTensor<float>& sumLocal, LocalTensor<float>& rstdLocal,
                                       uint32_t curTileA0Len)
    {
        Muls(sumLocal, sumLocal, avgFactor, curTileA0Len);
        PipeBarrier<PIPE_V>();
        Adds(sumLocal, sumLocal, epsilon, curTileA0Len);
        PipeBarrier<PIPE_V>();
        Sqrt(sumLocal, sumLocal, curTileA0Len);
        PipeBarrier<PIPE_V>();
        LocalTensor<float> oneLocal = tmpBuf_.Get<float>();
        Duplicate(oneLocal, float(1.0), curTileA0Len);
        PipeBarrier<PIPE_V>();
        Div(rstdLocal, oneLocal, sumLocal, curTileA0Len);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void CopyOutY(int64_t yGmOffset, uint32_t curTileA0Len)
    {
        LocalTensor<T> yLocal = yQueue_.DeQue<T>();
        // yLocal 是 (R,A0) 排布，转置为 (A0,R) 后搬出
        LocalTensor<T> yTrans = xAddBuf_.Get<T>();
        if constexpr (IsSameType<T, float>::value) {
            CalcTransposeFp32(yLocal, yTrans, curTileA0Len);
        } else {
            CalcTransposeFp16(yLocal, yTrans, curTileA0Len);
        }
        PipeBarrier<PIPE_V>();
        DataCopyExtParams params;
        params.blockCount = curTileA0Len;
        params.blockLen = numCol * sizeof(T);
        uint64_t srcAlignLen = (numCol * sizeof(T) + BLOCK_SIZE - 1) / BLOCK_SIZE * BLOCK_SIZE;
        params.srcStride = (rAligned * sizeof(T) - srcAlignLen) / BLOCK_SIZE;
        params.dstStride = 0;
        DataCopyPad(yGm[yGmOffset], yTrans, params);
        yQueue_.FreeTensor(yLocal);
    }

    __aicore__ inline void CopyOutX(int64_t xGmOffset, uint32_t curTileA0Len)
    {
        LocalTensor<T> xOutLocal = xOutQueue_.DeQue<T>();
        // xOutLocal 是 (R,A0) 排布，转置为 (A0,R) 后搬出
        LocalTensor<T> xTrans = xAddBuf_.Get<T>();
        if constexpr (IsSameType<T, float>::value) {
            CalcTransposeFp32(xOutLocal, xTrans, curTileA0Len);
        } else {
            CalcTransposeFp16(xOutLocal, xTrans, curTileA0Len);
        }
        PipeBarrier<PIPE_V>();
        DataCopyExtParams params;
        params.blockCount = curTileA0Len;
        params.blockLen = numCol * sizeof(T);
        uint64_t srcAlignLen = (numCol * sizeof(T) + BLOCK_SIZE - 1) / BLOCK_SIZE * BLOCK_SIZE;
        params.srcStride = (rAligned * sizeof(T) - srcAlignLen) / BLOCK_SIZE;
        params.dstStride = 0;
        DataCopyPad(xOutGm[xGmOffset], xTrans, params);
        xOutQueue_.FreeTensor(xOutLocal);
    }

    // fp32 转置，当前准入条件已排除 fp32，此函数不可达
    __aicore__ inline void CalcTransposeFp32(LocalTensor<T>& src, LocalTensor<T>& dst, uint32_t curTileA0Len)
    {
        int rRepeartTimes = ops::CeilDiv(static_cast<int64_t>(rAligned), TRANS_DATA_BLOCK_COUNT_HALF);
        for (int i = 0; i < rRepeartTimes; i++) {
            TransDataTo5HDParams params;
            LocalTensor<T> srcLocalList[TRANS_DATA_BLOCK_COUNT];
            LocalTensor<T> dstLocalList[TRANS_DATA_BLOCK_COUNT];

            uint32_t aRepeartTimes = ops::CeilDiv(curTileA0Len, uint32_t(TRANS_DATA_BLOCK_COUNT));
            params.repeatTimes = aRepeartTimes;
            params.srcRepStride = aRepeartTimes == 1 ? 0 : TRANS_CONST_TWO;
            params.dstRepStride = aRepeartTimes == 1 ? 0 : TRANS_DATA_BLOCK_COUNT * rRepeartTimes;
            for (int j = 0; j < TRANS_DATA_BLOCK_COUNT_HALF; j++) {
                uint32_t offset = TRANS_DATA_BLOCK_COUNT_HALF * tileA0Len * i + tileA0Len * j;
                srcLocalList[j] = src[offset];
                srcLocalList[j + TRANS_DATA_BLOCK_COUNT_HALF] = src[offset + TRANS_DATA_BLOCK_COUNT_HALF];
            }
            for (int j = 0; j < TRANS_DATA_BLOCK_COUNT_HALF; j++) {
                uint32_t offset = TRANS_DATA_BLOCK_COUNT_HALF * i + TRANS_DATA_BLOCK_COUNT_HALF * rRepeartTimes * j;
                dstLocalList[j * TRANS_CONST_TWO] = dst[offset];
                dstLocalList[j * TRANS_CONST_TWO + 1] = dst[offset + TRANS_DATA_BLOCK_COUNT_HALF *
                                                                         TRANS_DATA_BLOCK_COUNT_HALF * rRepeartTimes];
            }
            AscendC::TransDataTo5HD(dstLocalList, srcLocalList, params);
        }
    }

    __aicore__ inline void CalcTransposeFp16(LocalTensor<T>& src, LocalTensor<T>& dst, uint32_t curTileA0Len)
    {
        int rRepeartTimes = ops::CeilDiv(static_cast<int64_t>(rAligned), static_cast<int64_t>(rTileBase));
        int64_t aRepeartTimes = ops::CeilDiv(static_cast<int64_t>(tileA0Len), static_cast<int64_t>(rTileBase));
        for (int i = 0; i < rRepeartTimes; i++) {
            TransDataTo5HDParams params;
            params.repeatTimes = aRepeartTimes;
            params.srcRepStride = aRepeartTimes == 1 ? 0 : 1;
            params.dstRepStride = aRepeartTimes == 1 ? 0 : (rTileBase * rRepeartTimes);
            LocalTensor<T> srcLocalList[TRANS_DATA_BLOCK_COUNT];
            LocalTensor<T> dstLocalList[TRANS_DATA_BLOCK_COUNT];
            for (int j = 0; j < TRANS_DATA_BLOCK_COUNT; j++) {
                uint32_t offset = rTileBase * tileA0Len * i + tileA0Len * j;
                srcLocalList[j] = src[offset];
            }
            for (int j = 0; j < TRANS_DATA_BLOCK_COUNT; j++) {
                uint32_t offset = rTileBase * i + rAligned * j;
                dstLocalList[j] = dst[offset];
            }
            AscendC::TransDataTo5HD<T>(dstLocalList, srcLocalList, params);
        }
    }

    __aicore__ inline void CopyOutRstd(int64_t rstdOffset, uint32_t curTileA0Len)
    {
        LocalTensor<float> rstdLocal = rstdBuf_.Get<float>();
        DataCopyExtParams params;
        params.blockCount = 1;
        params.blockLen = curTileA0Len * sizeof(float);
        params.srcStride = 0;
        params.dstStride = 0;
        DataCopyPad(rstdGm[rstdOffset], rstdLocal, params);
    }

private:
    const AddRMSNormRegbaseTransTilingData* tl_;
    TPipe* pPipe;

    TQue<QuePosition::VECIN, BUFFER_NUM> x1Queue_;
    TQue<QuePosition::VECIN, BUFFER_NUM> x2Queue_;
    TQue<QuePosition::VECIN, 1> gammaQueue_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> yQueue_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> xOutQueue_;
    TBuf<TPosition::VECCALC> xAddBuf_;
    TBuf<TPosition::VECCALC> sqBuf_;
    TBuf<TPosition::VECCALC> tmpBuf_;
    TBuf<TPosition::VECCALC> sumBuf_;
    TBuf<TPosition::VECCALC> rstdBuf_;
    TBuf<TPosition::VECCALC> gammaPaddedBuf_;
    TBuf<TPosition::VECCALC> yFp32Buf_;
    TBuf<TPosition::VECCALC> xAddOutBuf_;

    GlobalTensor<T> xGm1;
    GlobalTensor<T> xGm2;
    GlobalTensor<T> gammaGm;
    GlobalTensor<T> yGm;
    GlobalTensor<T> xOutGm;
    GlobalTensor<float> rstdGm;

    uint64_t numRow;
    uint64_t numCol;
    uint64_t rAligned;
    uint64_t rTileBase;
    uint64_t tileA0Len;
    uint64_t tileA0Tail;
    uint64_t totalTiles;
    uint64_t tilesPerCore;
    float epsilon;
    float avgFactor;
};
} // namespace AddRmsNorm
#endif // ADD_RMS_NORM_REGBASE_TRANS_H
