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
using NormCommon::NormCommonRegbase::LoadRegForDtype;
using NormCommon::NormCommonRegbase::StoreRegForDtype;

constexpr int32_t TRANS_CONST_TWO = 2;
constexpr int64_t TRANS_DATA_BLOCK_COUNT = 16;
constexpr int64_t TRANS_DATA_BLOCK_COUNT_HALF = 8;
constexpr uint32_t MAX_NUM_COL = 16;

template <typename T>
class KernelAddRmsNormRegBaseTrans {
    static constexpr int32_t BUFFER_NUM = 2;
    static constexpr uint32_t BLOCK_SIZE = platform::GetUbBlockSize();
    static constexpr uint32_t VL_FP32 = platform::GetVRegSize() / sizeof(float);

    static constexpr AscendC::RoundMode CAST_DOWN = IsSameType<T, bfloat16_t>::value ? AscendC::RoundMode::CAST_RINT :
                                                                                       AscendC::RoundMode::CAST_NONE;
    static constexpr AscendC::RoundMode CAST_UP = AscendC::RoundMode::CAST_NONE;

public:
    __aicore__ inline KernelAddRmsNormRegBaseTrans(TPipe* pipe) { pPipe = pipe; }

    __aicore__ inline void Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR gamma, GM_ADDR y, GM_ADDR rstd, GM_ADDR x,
                                const AddRMSNormRegbaseTransTilingData* tiling)
    {
        ASSERT(GetBlockNum() != 0 && "Block dim can not be zero!");
        numRow = tiling->numRow;
        numCol = tiling->numCol;
        rAligned = tiling->rAligned;
        rTileBase = tiling->rTileBase;
        tileALen = tiling->tileALen;
        tileATail = tiling->tileATail;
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

        uint64_t xShapeLen = tileALen * rAligned;
        pPipe->InitBuffer(x1Queue_, BUFFER_NUM, xShapeLen * sizeof(T));
        pPipe->InitBuffer(x2Queue_, BUFFER_NUM, xShapeLen * sizeof(T));
        pPipe->InitBuffer(yQueue_, BUFFER_NUM, xShapeLen * sizeof(T));
        pPipe->InitBuffer(xOutQueue_, BUFFER_NUM, xShapeLen * sizeof(T));
        pPipe->InitBuffer(gammaQueue_, 1, rAligned * sizeof(T));
        pPipe->InitBuffer(xAddBuf_, xShapeLen * sizeof(float));
        pPipe->InitBuffer(sqBuf_, xShapeLen * sizeof(float));
        pPipe->InitBuffer(tmpBuf_, xShapeLen * sizeof(float));
        pPipe->InitBuffer(sumBuf_, tileALen * sizeof(float));
        pPipe->InitBuffer(rstdBuf_, tileALen * sizeof(float));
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
        if constexpr (IsSameType<T, float>::value) {
            Adds(gammaFp32, gammaLocal, 0.0f, numCol);
        } else {
            Cast(gammaFp32, gammaLocal, CAST_UP, numCol);
        }
        PipeBarrier<PIPE_V>();
        event_t event_v_s = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
        SetFlag<HardEvent::V_S>(event_v_s);
        WaitFlag<HardEvent::V_S>(event_v_s);
        float gammaVals[MAX_NUM_COL];
        for (uint32_t i = 0; i < numCol && i < MAX_NUM_COL; i++) {
            gammaVals[i] = gammaFp32.GetValue(i);
        }

        for (int64_t curIdx = beginIdx; curIdx < endIdx; curIdx++) {
            uint32_t curTileALen = (curIdx == static_cast<int64_t>(totalTiles) - 1) ? tileATail : tileALen;
            int64_t xOffset = curIdx * tileALen * numCol;
            CopyInX(xOffset, curTileALen);
            Compute(curTileALen, gammaVals);
            CopyOutY(xOffset, curTileALen);
            PipeBarrier<PIPE_MTE3>();
            CopyOutX(xOffset, curTileALen);
            CopyOutRstd(curIdx * tileALen, curTileALen);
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

    __aicore__ inline void CopyInX(int64_t xGmOffset, uint32_t curTileALen)
    {
        // MultiCopy 转置搬入: GM (A,R) -> UB (R,A)
        static constexpr MultiCopyConfig config = {false};
        MultiCopyLoopInfo<TRANS_CONST_TWO> copyLoopInfo;
        copyLoopInfo.loopSrcStride[0] = 1;
        copyLoopInfo.loopSrcStride[1] = numCol;
        copyLoopInfo.loopDstStride[0] = tileALen;
        copyLoopInfo.loopDstStride[1] = 1;
        copyLoopInfo.loopSize[0] = numCol;
        copyLoopInfo.loopSize[1] = curTileALen;
        MultiCopyParams<T, TRANS_CONST_TWO> params = {copyLoopInfo, 0};

        LocalTensor<T> x1Local = x1Queue_.AllocTensor<T>();
        DataCopy<T, TRANS_CONST_TWO, config>(x1Local, xGm1[xGmOffset], params);
        x1Queue_.EnQue(x1Local);

        LocalTensor<T> x2Local = x2Queue_.AllocTensor<T>();
        DataCopy<T, TRANS_CONST_TWO, config>(x2Local, xGm2[xGmOffset], params);
        x2Queue_.EnQue(x2Local);
    }

    __aicore__ inline void Compute(uint32_t curTileALen, const float* gammaVals)
    {
        LocalTensor<T> x1Local = x1Queue_.DeQue<T>();
        LocalTensor<T> x2Local = x2Queue_.DeQue<T>();
        LocalTensor<float> xAdd = xAddBuf_.Get<float>();
        LocalTensor<float> sumLocal = sumBuf_.Get<float>();
        LocalTensor<T> yLocal = yQueue_.AllocTensor<T>();
        LocalTensor<T> xOutLocal = xOutQueue_.AllocTensor<T>();

        __local_mem__ T* x1InUb = (__local_mem__ T*)x1Local.GetPhyAddr();
        __local_mem__ T* x2InUb = (__local_mem__ T*)x2Local.GetPhyAddr();
        __local_mem__ T* xOutInUb = (__local_mem__ T*)xOutLocal.GetPhyAddr();
        __local_mem__ T* yInUb = (__local_mem__ T*)yLocal.GetPhyAddr();
        __local_mem__ float* xAddTmp = (__local_mem__ float*)xAdd.GetPhyAddr();
        __local_mem__ float* sumTmp = (__local_mem__ float*)sumLocal.GetPhyAddr();

        uint32_t sreg = static_cast<uint32_t>(tileALen);
        uint16_t aChunks = (sreg + VL_FP32 - 1) / VL_FP32;
        uint16_t numRows = static_cast<uint16_t>(numCol);

        __VEC_SCOPE__
        {
            RegTensor<float> x1Reg, x2Reg, xSumReg, sqReg, sumReg;
            MaskReg pregLoop;
            for (uint16_t a = 0; a < aChunks; ++a) {
                uint32_t aOff = a * VL_FP32;
                uint32_t remain = sreg - aOff;
                remain = remain > VL_FP32 ? VL_FP32 : remain;
                pregLoop = UpdateMask<float>(remain);
                Duplicate(sumReg, float(0.0), pregLoop);
                for (uint16_t r = 0; r < numRows; ++r) {
                    uint32_t rowOff = r * tileALen + aOff;
                    LoadRegForDtype<T>(x1InUb, x1Reg, pregLoop, rowOff);
                    LoadRegForDtype<T>(x2InUb, x2Reg, pregLoop, rowOff);
                    Add(xSumReg, x1Reg, x2Reg, pregLoop);
                    StoreRegForDtype<T>(xOutInUb, xSumReg, pregLoop, rowOff);
                    DataCopy<float, StoreDist::DIST_NORM_B32>(xAddTmp + rowOff, xSumReg, pregLoop);
                    Mul(sqReg, xSumReg, xSumReg, pregLoop);
                    Add(sumReg, sumReg, sqReg, pregLoop);
                }
                DataCopy<float, StoreDist::DIST_NORM_B32>(sumTmp + aOff, sumReg, pregLoop);
            }
        }

        x1Queue_.FreeTensor(x1Local);
        x2Queue_.FreeTensor(x2Local);

        LocalTensor<float> rstdLocal = rstdBuf_.Get<float>();
        ComputeRstd(sumLocal, rstdLocal, static_cast<uint32_t>(tileALen));

        event_t evV2S = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
        SetFlag<HardEvent::V_S>(evV2S);
        WaitFlag<HardEvent::V_S>(evV2S);
        for (uint32_t i = 0; i < numCol && i < MAX_NUM_COL; i++) {
            sumLocal.SetValue(i, gammaVals[i]);
        }
        event_t evS2V = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_V));
        SetFlag<HardEvent::S_V>(evS2V);
        WaitFlag<HardEvent::S_V>(evS2V);

        __local_mem__ float* rstdTmp = (__local_mem__ float*)rstdLocal.GetPhyAddr();
        __local_mem__ float* gammaFp32Tmp = (__local_mem__ float*)sumLocal.GetPhyAddr();

        __VEC_SCOPE__
        {
            RegTensor<float> xReg, gammaReg, yReg, rstdReg;
            MaskReg pregLoop;
            for (uint16_t a = 0; a < aChunks; ++a) {
                uint32_t aOff = a * VL_FP32;
                uint32_t remain = sreg - aOff;
                remain = remain > VL_FP32 ? VL_FP32 : remain;
                pregLoop = UpdateMask<float>(remain);
                DataCopy(rstdReg, rstdTmp + aOff);
                for (uint16_t r = 0; r < numRows; ++r) {
                    uint32_t rowOff = r * tileALen + aOff;
                    DataCopy(xReg, xAddTmp + rowOff);
                    DataCopy<float, LoadDist::DIST_BRC_B32>(gammaReg, gammaFp32Tmp + r);
                    Mul(yReg, xReg, gammaReg, pregLoop);
                    Mul(yReg, yReg, rstdReg, pregLoop);
                    StoreRegForDtype<T>(yInUb, yReg, pregLoop, rowOff);
                    StoreRegForDtype<T>(xOutInUb, xReg, pregLoop, rowOff);
                }
            }
        }

        yQueue_.EnQue<T>(yLocal);
        xOutQueue_.EnQue<T>(xOutLocal);
    }

    __aicore__ inline void ComputeRstd(LocalTensor<float>& sumLocal, LocalTensor<float>& rstdLocal,
                                       uint32_t curTileALen)
    {
        __local_mem__ float* sumTmp = (__local_mem__ float*)sumLocal.GetPhyAddr();
        __local_mem__ float* rstdTmp = (__local_mem__ float*)rstdLocal.GetPhyAddr();
        __local_mem__ float* oneTmp = (__local_mem__ float*)tmpBuf_.Get<float>().GetPhyAddr();

        uint32_t sreg = curTileALen;
        uint16_t loopCount = (sreg + VL_FP32 - 1) / VL_FP32;

        __VEC_SCOPE__
        {
            RegTensor<float> sumReg, oneReg, rstdReg;
            MaskReg pregLoop;
            for (uint16_t i = 0; i < loopCount; ++i) {
                uint32_t offset = i * VL_FP32;
                uint32_t remain = sreg - offset;
                remain = remain > VL_FP32 ? VL_FP32 : remain;
                pregLoop = UpdateMask<float>(remain);
                DataCopy(sumReg, sumTmp + offset);
                Muls(sumReg, sumReg, avgFactor, pregLoop);
                Adds(sumReg, sumReg, epsilon, pregLoop);
                Sqrt(sumReg, sumReg, pregLoop);
                Duplicate(oneReg, float(1.0), pregLoop);
                Div(rstdReg, oneReg, sumReg, pregLoop);
                DataCopy<float, StoreDist::DIST_NORM_B32>(rstdTmp + offset, rstdReg, pregLoop);
            }
        }
    }

    __aicore__ inline void CopyOutY(int64_t yGmOffset, uint32_t curTileALen)
    {
        LocalTensor<T> yLocal = yQueue_.DeQue<T>();
        // yLocal 是 (R,A) 排布，转置为 (A,R) 后搬出
        // 复用 yQueue_ 做转置输出，EnQue/DeQue 提供 V→MTE3 同步
        LocalTensor<T> yTrans = yQueue_.AllocTensor<T>();
        if constexpr (IsSameType<T, float>::value) {
            CalcTransposeFp32(yLocal, yTrans, curTileALen);
        } else {
            CalcTransposeFp16(yLocal, yTrans, curTileALen);
        }
        PipeBarrier<PIPE_V>();
        yQueue_.FreeTensor(yLocal);
        yQueue_.EnQue<T>(yTrans);
        LocalTensor<T> yTransOut = yQueue_.DeQue<T>();
        DataCopyExtParams params;
        params.blockCount = curTileALen;
        params.blockLen = numCol * sizeof(T);
        uint64_t srcAlignLen = (numCol * sizeof(T) + BLOCK_SIZE - 1) / BLOCK_SIZE * BLOCK_SIZE;
        params.srcStride = (rAligned * sizeof(T) - srcAlignLen) / BLOCK_SIZE;
        params.dstStride = 0;
        DataCopyPad(yGm[yGmOffset], yTransOut, params);
        yQueue_.FreeTensor(yTransOut);
    }

    __aicore__ inline void CopyOutX(int64_t xGmOffset, uint32_t curTileALen)
    {
        LocalTensor<T> xOutLocal = xOutQueue_.DeQue<T>();
        // xOutLocal 是 (R,A) 排布，转置为 (A,R) 后搬出
        LocalTensor<T> xTrans = xOutQueue_.AllocTensor<T>();
        if constexpr (IsSameType<T, float>::value) {
            CalcTransposeFp32(xOutLocal, xTrans, curTileALen);
        } else {
            CalcTransposeFp16(xOutLocal, xTrans, curTileALen);
        }
        PipeBarrier<PIPE_V>();
        xOutQueue_.FreeTensor(xOutLocal);
        xOutQueue_.EnQue<T>(xTrans);
        LocalTensor<T> xTransOut = xOutQueue_.DeQue<T>();
        DataCopyExtParams params;
        params.blockCount = curTileALen;
        params.blockLen = numCol * sizeof(T);
        uint64_t srcAlignLen = (numCol * sizeof(T) + BLOCK_SIZE - 1) / BLOCK_SIZE * BLOCK_SIZE;
        params.srcStride = (rAligned * sizeof(T) - srcAlignLen) / BLOCK_SIZE;
        params.dstStride = 0;
        DataCopyPad(xOutGm[xGmOffset], xTransOut, params);
        xOutQueue_.FreeTensor(xTransOut);
    }

    // fp32 转置：TransDataTo5HD 每次 8 行（fp32 元素 4 字节，32B/4B=8）
    __aicore__ inline void CalcTransposeFp32(LocalTensor<T>& src, LocalTensor<T>& dst, uint32_t curTileALen)
    {
        int rRepeartTimes = ops::CeilDiv(static_cast<int64_t>(rAligned), TRANS_DATA_BLOCK_COUNT_HALF);
        for (int i = 0; i < rRepeartTimes; i++) {
            TransDataTo5HDParams params;
            LocalTensor<T> srcLocalList[TRANS_DATA_BLOCK_COUNT];
            LocalTensor<T> dstLocalList[TRANS_DATA_BLOCK_COUNT];

            uint32_t aRepeartTimes = ops::CeilDiv(curTileALen, uint32_t(TRANS_DATA_BLOCK_COUNT));
            params.repeatTimes = aRepeartTimes;
            params.srcRepStride = aRepeartTimes == 1 ? 0 : TRANS_CONST_TWO;
            params.dstRepStride = aRepeartTimes == 1 ? 0 : TRANS_DATA_BLOCK_COUNT * rRepeartTimes;
            for (int j = 0; j < TRANS_DATA_BLOCK_COUNT_HALF; j++) {
                uint32_t offset = TRANS_DATA_BLOCK_COUNT_HALF * tileALen * i + tileALen * j;
                srcLocalList[j] = src[offset];
                srcLocalList[j + TRANS_DATA_BLOCK_COUNT_HALF] = src[offset + TRANS_DATA_BLOCK_COUNT_HALF];
            }
            for (int j = 0; j < TRANS_DATA_BLOCK_COUNT_HALF; j++) {
                uint32_t offset = TRANS_DATA_BLOCK_COUNT_HALF * i + TRANS_DATA_BLOCK_COUNT_HALF * rRepeartTimes * j;
                dstLocalList[j * TRANS_CONST_TWO] = dst[offset];
                dstLocalList[j * TRANS_CONST_TWO + 1] = dst[offset + TRANS_DATA_BLOCK_COUNT_HALF *
                                                                         TRANS_DATA_BLOCK_COUNT_HALF * rRepeartTimes];
            }
            AscendC::TransDataTo5HD<T>(dstLocalList, srcLocalList, params);
        }
    }

    __aicore__ inline void CalcTransposeFp16(LocalTensor<T>& src, LocalTensor<T>& dst, uint32_t curTileALen)
    {
        int rRepeartTimes = ops::CeilDiv(static_cast<int64_t>(rAligned), static_cast<int64_t>(rTileBase));
        int64_t aRepeartTimes = ops::CeilDiv(static_cast<int64_t>(tileALen), static_cast<int64_t>(rTileBase));
        for (int i = 0; i < rRepeartTimes; i++) {
            TransDataTo5HDParams params;
            params.repeatTimes = aRepeartTimes;
            params.srcRepStride = aRepeartTimes == 1 ? 0 : 1;
            params.dstRepStride = aRepeartTimes == 1 ? 0 : (rTileBase * rRepeartTimes);
            LocalTensor<T> srcLocalList[TRANS_DATA_BLOCK_COUNT];
            LocalTensor<T> dstLocalList[TRANS_DATA_BLOCK_COUNT];
            for (int j = 0; j < TRANS_DATA_BLOCK_COUNT; j++) {
                uint32_t offset = rTileBase * tileALen * i + tileALen * j;
                srcLocalList[j] = src[offset];
            }
            for (int j = 0; j < TRANS_DATA_BLOCK_COUNT; j++) {
                uint32_t offset = rTileBase * i + rAligned * j;
                dstLocalList[j] = dst[offset];
            }
            AscendC::TransDataTo5HD<T>(dstLocalList, srcLocalList, params);
        }
    }

    __aicore__ inline void CopyOutRstd(int64_t rstdOffset, uint32_t curTileALen)
    {
        // rstdBuf_ 由 Compute 的 V 管线写入，CopyOutY 的 TQue EnQue 已提供 V→MTE3 同步
        // 跨迭代安全：当前准入条件下 tilesPerCore 恒为 1，无跨迭代 MTE3→V 竞争
        LocalTensor<float> rstdLocal = rstdBuf_.Get<float>();
        DataCopyExtParams params;
        params.blockCount = 1;
        params.blockLen = curTileALen * sizeof(float);
        params.srcStride = 0;
        params.dstStride = 0;
        DataCopyPad(rstdGm[rstdOffset], rstdLocal, params);
    }

private:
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
    uint64_t tileALen;
    uint64_t tileATail;
    uint64_t totalTiles;
    uint64_t tilesPerCore;
    float epsilon;
    float avgFactor;
};
} // namespace AddRmsNorm
#endif // ADD_RMS_NORM_REGBASE_TRANS_H
