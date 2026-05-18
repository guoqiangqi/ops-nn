/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file radix_top_k.h
 * \brief Radix TopK kernel implementation
 */

#include "kernel_operator.h"
#include "radix_top_k_struct.h"
#include "../inc/platform.h"
#include "kernel_tiling/kernel_tiling.h"

namespace RadixTopK {
using namespace AscendC;

static const uint32_t BLOCK_SIZE = platform::GetUbBlockSize();
static const uint32_t REPEAT_SIZE = 256;
static const uint32_t BYTE_SIZE = 8;
static const uint32_t TWO_BIT = 2;
static const uint32_t NUM_VALUE_2BIT = 4;
static const uint32_t INT32_NUM_PER_REPEAT = 64;
static const int32_t XOR_OP_VALUE = 0x80000000;
static const int16_t XOR_OP_VALUE_16 = 0x8000;
static const uint32_t HALF_SAFE_MAX = 2048;
static const uint32_t BUFFER_NUM = 1;

template <typename T, bool largest>
class RadixTopKLarge {
public:
    __aicore__ inline RadixTopKLarge(TPipe &tpipe, const RadixTopKTilingData &tilingData) : tpipe_(tpipe), tiling_(tilingData){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR k, GM_ADDR values, GM_ADDR indices, GM_ADDR workspace)
    {
        InitParams();
        this->xGm_.SetGlobalBuffer((__gm__ T*)x);
        this->valueGm_.SetGlobalBuffer((__gm__ T*)values);
        this->indexGm_.SetGlobalBuffer((__gm__ int32_t*)indices);
        // Workspace
        this->globalHistGm_.SetGlobalBuffer((__gm__ int32_t*)workspace);
        // 每个核内等于边界值的元素数的累计和（包括前序核）
        this->boundaryBinCumSumGm_.SetGlobalBuffer((__gm__ int32_t*)workspace + 4 * 48);
        this->coreTopKGm_.SetGlobalBuffer((__gm__ int32_t*)workspace + 4 * 48 + coreNum_);
        InitBuffers();
    }

    __aicore__ inline void InitParams()
    {
        blockIdx_ = GetBlockIdx();
        xAlign_ = BLOCK_SIZE / sizeof(T);
        coreNum_ = tiling_.coreNum;
        formerCoreNum_ = tiling_.formerCoreNum;
        formerTileNum_ = tiling_.formerTileNum;
        tailTileNum_ = tiling_.tailTileNum;
        formerTileLen_ = tiling_.formerTileLen;
        tailTileLen_ = blockIdx_ != coreNum_ - 1 ? formerTileLen_ : tiling_.tailTileLen;
        batch_ = tiling_.batch;
        sortLen_ = tiling_.sortLen;
        tileNum_ = blockIdx_ < formerCoreNum_ ? formerTileNum_ : tailTileNum_;
        tileLen_ = formerTileLen_;
        tileNumAlign_ = ops::CeilAlign(tileNum_, BLOCK_SIZE / sizeof(int32_t));
        round_ = sizeof(T) == TWO_BIT ? 8 : 16;
        kValue_ = tiling_.kValue;
        // topkTiling_ = tiling_.topkTiling;
    }

    __aicore__ inline void InitBuffers()
    {
        // TODO:ALIGN
        tpipe_.InitBuffer(xQue_, BUFFER_NUM, tileLen_ * sizeof(float));
        tpipe_.InitBuffer(tileTopKBuf_, tileNumAlign_ * sizeof(int32_t));
        uint32_t tileHistSize = NUM_VALUE_2BIT * tileNumAlign_ * sizeof(int32_t);
        uint32_t cmpMaskSize = tileLen_ * sizeof(uint8_t) / BYTE_SIZE;
        uint32_t tempBufSize = AscendC::Std::max(tileHistSize, cmpMaskSize);
        tpipe_.InitBuffer(tempBuf_, tempBufSize);

        tpipe_.InitBuffer(globalHistQue_, 1, NUM_VALUE_2BIT * sizeof(int32_t));
        tpipe_.InitBuffer(outValueQue_, BUFFER_NUM, tileLen_ * sizeof(float));
        tpipe_.InitBuffer(outIndexQue_, BUFFER_NUM, tileLen_ * sizeof(int32_t));
    }

    __aicore__ inline void Process()
    {
        for (int32_t batchId = 0; batchId < batch_; batchId++) {
            SubProcess(batchId);
        }
    }

    __aicore__ inline void SubProcess(uint64_t batchId)
    {
        
        involvedMask_ = 0;
        involvedMask16_ = 0;
        andMask_ = 0xC0000000;
        andMask16_ = 0xC000;
        totalDefinitelyInTopK_ = 0;
        boundaryBin = 0;
        boundaryBinPrev = 1;
        globalHistBoundaryNum_ = tileNum_ * tileLen_;
        remainK_ = kValue_;
        uint64_t blockOffset = batchId * sortLen_;
        if (blockIdx_ < formerCoreNum_) {
            blockOffset += blockIdx_ * formerTileNum_ * formerTileLen_;
        } else {
            blockOffset += formerCoreNum_ * formerTileNum_ * formerTileLen_ +
                          (blockIdx_ - formerCoreNum_) * tailTileNum_ * formerTileLen_;
        }
        ClearTileTopK();
        LocalTensor<int32_t> globalHist = globalHistQue_.AllocTensor<int32_t>();
        globalHistQue_.EnQue<int32_t>(globalHist);

        bool earlyExit = false;
        for (int32_t roundId = round_ - 1; roundId >= 0; roundId--) {
            // TODO: 如果这个核上一轮global是0，本轮可以跳过
            CopyOut2Ws<true>(NUM_VALUE_2BIT, blockIdx_ * NUM_VALUE_2BIT);
            ClearHist(roundId);
            // TODO: 优化思路————跨核处理tileId，提高l2 cache命中率，tilelen需512B对齐
            for (int32_t tileId = 0; tileId < tileNum_; tileId++) {
                uint64_t xOffset = blockOffset + tileId * tileLen_;
                uint64_t curTileLen = tileId == tileNum_ - 1 ? tailTileLen_ : tileLen_;
                CopyIn(curTileLen, xOffset);
                if constexpr (sizeof(T) == TWO_BIT) {
                    TwiddleInB16(curTileLen);
                    DoAndMask(curTileLen);
                    CalcCumsumHistogram16(roundId, tileId, curTileLen);
                } else {
                    TwiddleInFp32(curTileLen);
                    DoAndMask(curTileLen);
                    CalcCumsumHistogram(roundId, tileId, curTileLen);
                }
            }
            CopyOut2Ws<false>(NUM_VALUE_2BIT, blockIdx_ * NUM_VALUE_2BIT);
            SyncAll();
            earlyExit = Update(roundId);
            andMask_ >>= TWO_BIT; // 每次右移两位，从高位到低位匹配
            andMask16_ >>= TWO_BIT;
            if (earlyExit) {
                break;
            }
        }

        globalHist = globalHistQue_.DeQue<int32_t>();
        globalHistQue_.FreeTensor<int32_t>(globalHist);
        SyncAll();
        TopKPerTileNew(batchId, blockOffset);
    }

    __aicore__ inline void ClearTileTopK()
    {
        LocalTensor<int32_t> tileTopK = tileTopKBuf_.Get<int32_t>();
        Duplicate<int32_t>(tileTopK, 0, tileNum_);
    }

    template <typename CT>
    __aicore__ inline void CopyData(const LocalTensor<CT> &dstTensor, const LocalTensor<CT> &srcTensor, const uint64_t &dataNum)
    {
        uint64_t numPerRepeat = REPEAT_SIZE / sizeof(CT);
        uint64_t repeatTimes = dataNum / numPerRepeat;
        uint64_t remain = dataNum % numPerRepeat;
        if (repeatTimes > 0) {
            Copy(dstTensor, srcTensor, numPerRepeat, repeatTimes, {1, 1, 8, 8});
        }
        if (remain > 0) {
            Copy(dstTensor[repeatTimes * numPerRepeat], srcTensor[repeatTimes * numPerRepeat], remain, 1, {1, 1, 8, 8});
        }
    }

    template <typename CT>
    __aicore__ inline void CreateVecIndexData(const LocalTensor<CT> &dstTensor, const CT &firstValue, const uint32_t &dataNum, const uint32_t &baseDataNum)
    {
        CreateVecIndex(dstTensor, firstValue, baseDataNum);
        if (dataNum == baseDataNum) return;
        uint32_t repeatTimes = dataNum / baseDataNum;
        uint32_t remain = dataNum % baseDataNum;
        for (int i = 1; i < repeatTimes; i++) {
            Adds(dstTensor[i * baseDataNum], dstTensor, static_cast<CT>(i * baseDataNum), static_cast<int32_t>(baseDataNum));
        }
        if (remain > 0) {
            Adds(dstTensor[repeatTimes * baseDataNum], dstTensor, static_cast<CT>(repeatTimes * baseDataNum), static_cast<int32_t>(remain));
        }
    }

    template <typename CT>
    __aicore__ inline void CreateVecIndexPerf(const LocalTensor<CT> &dstTensor, const CT &firstValue, const uint32_t &dataNum)
    {
        if (dataNum < 32) {
            CreateVecIndexData<CT>(dstTensor, firstValue, dataNum, dataNum);
        } else if (dataNum < 256) {
            CreateVecIndexData<CT>(dstTensor, firstValue, dataNum, 32);
        } else if (dataNum < 2048) {
            CreateVecIndexData<CT>(dstTensor, firstValue, dataNum, 256);
        } else if (dataNum < 7680) {
            CreateVecIndexData<CT>(dstTensor, firstValue, dataNum, 512);
        } else {
            CreateVecIndexData<CT>(dstTensor, firstValue, dataNum, 1024);
        }
    }

    __aicore__ inline void ClearHist(const int32_t &roundId)
    {
        LocalTensor<int32_t> tileHist = tempBuf_.Get<int32_t>();
        LocalTensor<int32_t> globalHist = globalHistQue_.DeQue<int32_t>();
        if (roundId == round_ - 1) {
            Duplicate<int32_t>(tileHist, tileLen_, tileNum_);
            if (tailTileLen_ != tileLen_) {
                tileHist.SetValue(tileNum_ - 1, tailTileLen_);
            }
            globalHistBoundaryNum_ = (tileNum_ - 1) * tileLen_ + tailTileLen_;
        } else {
            if (boundaryBin < NUM_VALUE_2BIT - 1) {
                Sub(tileHist, tileHist[boundaryBin * tileNumAlign_], tileHist[boundaryBinPrev * tileNumAlign_], tileNum_);
            } else {
                CopyData<int32_t>(tileHist, tileHist[boundaryBin * tileNumAlign_], tileNum_);
            }
        }
        globalHist.SetValue(0, globalHistBoundaryNum_);
        Duplicate<int32_t>(tileHist[tileNumAlign_], 0, (NUM_VALUE_2BIT - 1) * tileNumAlign_);
        // tileHistQue_.EnQue<int32_t>(tileHist);
        globalHistQue_.EnQue<int32_t>(globalHist);
    }

    __aicore__ inline void CopyIn(const uint64_t &dataNum, const uint64_t &xOffset)
    {
        LocalTensor<T> xLocal = xQue_.AllocTensor<T>();
        int32_t ubOffset = 0;
        if constexpr (sizeof(T) == TWO_BIT) {
            ubOffset = tileLen_;
        }
        uint8_t xPadNum = (xAlign_ - dataNum % xAlign_) % xAlign_;
        DataCopyExtParams xCopyParams{
            static_cast<uint16_t>(1), static_cast<uint32_t>(sizeof(T) * dataNum),
            static_cast<uint32_t>((sortLen_ - dataNum) * sizeof(T)), 0, 0};
        DataCopyPadExtParams<T> xPadParams{true, 0, xPadNum, 0};
        DataCopyPad(xLocal[ubOffset], xGm_[xOffset], xCopyParams, xPadParams);
        if (!largest) {
            MTE2ToVSync();
            if constexpr (IsSameType<T, bfloat16_t>::value) {
                Muls(xLocal[ubOffset].template ReinterpretCast<half>(), xLocal[ubOffset].template ReinterpretCast<half>(), (half)-1, dataNum);
            } else {
                Muls(xLocal[ubOffset], xLocal[ubOffset], (T)-1, dataNum);
            }
        }
        
        xQue_.EnQue<T>(xLocal);
    }

    __aicore__ inline void TwiddleInB16(const uint64_t &curTileLen)
    {
        LocalTensor<T> xLocalB16 = xQue_.DeQue<T>();
        LocalTensor<int16_t> xLocalInt16 = xLocalB16[tileLen_].template ReinterpretCast<int16_t>();
        LocalTensor<int16_t> signMaskTensor = outValueQue_.AllocTensor<int16_t>();
        LocalTensor<int16_t> tempTensor = outIndexQue_.AllocTensor<int16_t>();

        uint64_t calcLen = curTileLen * (sizeof(T) / sizeof(int16_t));
        uint64_t curTileLenAlign = ops::CeilAlign(curTileLen, BLOCK_SIZE / sizeof(int16_t));
        LocalTensor<int16_t> temp1 = tempTensor[curTileLenAlign];

        ShiftRight(tempTensor, xLocalInt16, (int16_t)15, curTileLen);
        Duplicate<int16_t>(signMaskTensor, XOR_OP_VALUE_16, curTileLen);
        Or(tempTensor, tempTensor, signMaskTensor, calcLen);
        
        // Xor: a ^ b = ~(a & b) & (a | b)
        And(temp1, xLocalInt16, tempTensor, calcLen);
        Or(xLocalInt16, xLocalInt16, tempTensor, calcLen);
        Not(temp1, temp1, calcLen);
        And(xLocalInt16, xLocalInt16, temp1, calcLen);
        xQue_.EnQue<T>(xLocalB16);
        outValueQue_.FreeTensor<int16_t>(signMaskTensor);
        outIndexQue_.FreeTensor<int16_t>(tempTensor);
    }

    __aicore__ inline void TwiddleInFp32(const uint64_t &curTileLen)
    {
        LocalTensor<float> xLocalFp32 = xQue_.DeQue<float>();
        LocalTensor<int16_t> xLocalInt16 = xLocalFp32.ReinterpretCast<int16_t>();
        LocalTensor<int32_t> signMaskTensor = outValueQue_.AllocTensor<int32_t>();
        LocalTensor<int32_t> tempTensor = outIndexQue_.AllocTensor<int32_t>();
        
        uint64_t calcLen = curTileLen * (sizeof(T) / sizeof(int16_t));
        LocalTensor<int16_t> temp1 = tempBuf_.GetWithOffset<int16_t>(calcLen, NUM_VALUE_2BIT * tileNumAlign_ * sizeof(int32_t));

        ShiftRight(tempTensor, xLocalFp32.ReinterpretCast<int32_t>(), (int32_t)31, curTileLen);
        Duplicate<int32_t>(signMaskTensor, XOR_OP_VALUE, curTileLen);
        Or(tempTensor.ReinterpretCast<int16_t>(), tempTensor.ReinterpretCast<int16_t>(), signMaskTensor.ReinterpretCast<int16_t>(), calcLen);
        
        // Xor
        And(temp1, xLocalInt16, tempTensor.ReinterpretCast<int16_t>(), calcLen);
        Or(xLocalInt16, xLocalInt16, tempTensor.ReinterpretCast<int16_t>(), calcLen);
        Not(temp1, temp1, calcLen);
        And(xLocalInt16, xLocalInt16, temp1, calcLen);
        xQue_.EnQue<float>(xLocalFp32);
        outValueQue_.FreeTensor<int32_t>(signMaskTensor);
        outIndexQue_.FreeTensor<int32_t>(tempTensor);
    }

    __aicore__ inline void DoAndMask(const uint64_t &curTileLen)
    {
        LocalTensor<int16_t> xLocalInt16 = xQue_.DeQue<int16_t>(); // 视为int16
        uint64_t calcLen = curTileLen * (sizeof(T) / sizeof(int16_t));
        LocalTensor<int32_t> maskTensor = outValueQue_.AllocTensor<int32_t>();
        if constexpr (sizeof(T) == TWO_BIT) {
            Duplicate<int16_t>(maskTensor.ReinterpretCast<int16_t>(), andMask16_, curTileLen);
            And(xLocalInt16[tileLen_], xLocalInt16[tileLen_], maskTensor.ReinterpretCast<int16_t>(), calcLen);
        } else {
            Duplicate<int32_t>(maskTensor, andMask_, curTileLen);
            And(xLocalInt16, xLocalInt16, maskTensor.ReinterpretCast<int16_t>(), calcLen);
        }
        xQue_.EnQue<int16_t>(xLocalInt16);
        outValueQue_.FreeTensor<int32_t>(maskTensor);
    }

    __aicore__ inline void CalcCumsumHistogram16(const int32_t &roundId, const int32_t &tileId, const uint64_t &curTileLen)
    {
        LocalTensor<int16_t> xLocalInt16 = xQue_.DeQue<int16_t>(); // 视为int16
        // TODO:注意空间要求，限制tileNum不要超UB
        LocalTensor<int32_t> xLocalInt32 = xLocalInt16.ReinterpretCast<int32_t>();
        LocalTensor<float> xLocalFp32 = xLocalInt16.ReinterpretCast<float>();
        Cast(xLocalFp32, xLocalInt16[tileLen_], RoundMode::CAST_NONE, curTileLen);
        Cast(xLocalInt32, xLocalFp32, RoundMode::CAST_RINT, curTileLen);

        LocalTensor<half> tempHalf = outValueQue_.AllocTensor<half>();
        LocalTensor<uint8_t> cmpMaskTensor = outIndexQue_.AllocTensor<uint8_t>();
        LocalTensor<int32_t> tileHist = tempBuf_.Get<int32_t>();
        LocalTensor<int32_t> globalHist = globalHistQue_.DeQue<int32_t>();
        
        int32_t cumSumOne = 0;
        for (int16_t binMask = NUM_VALUE_2BIT - 1; binMask > 0; binMask--) {
            int32_t involvedMaskTemp = static_cast<int32_t>(involvedMask16_ | static_cast<int16_t>(binMask << (roundId * TWO_BIT)));  
            uint32_t curTileLenAlign = ops::CeilAlign(curTileLen, REPEAT_SIZE / sizeof(int32_t)); // Compares要求count为256B的整数倍
            Compares<int32_t, uint8_t>(
                cmpMaskTensor,
                xLocalInt32,
                involvedMaskTemp,
                AscendC::CMPMODE::EQ,
                curTileLenAlign);
            uint64_t rsvdCnt = 0;
            GatherMask(tempHalf, tempHalf, cmpMaskTensor.ReinterpretCast<uint16_t>(), true, curTileLenAlign, {1, 1, 0, 0}, rsvdCnt);
            VToSSync();
            cumSumOne += rsvdCnt;
            tileHist[binMask * tileNumAlign_].SetValue(tileId, cumSumOne);
            globalHist.SetValue(binMask, globalHist.GetValue(binMask) + cumSumOne);
        }
        xQue_.FreeTensor<int16_t>(xLocalInt16);
        outValueQue_.FreeTensor<half>(tempHalf);
        outIndexQue_.FreeTensor<uint8_t>(cmpMaskTensor);
        globalHistQue_.EnQue<int32_t>(globalHist);
    }

    __aicore__ inline void CalcCumsumHistogram(const int32_t &roundId, const int32_t &tileId, const uint64_t &curTileLen)
    {
        LocalTensor<int32_t> xLocalInt32 = xQue_.DeQue<int32_t>(); // 视为int32
        LocalTensor<half> cmpMask16 = tempBuf_.GetWithOffset<half>(curTileLen, NUM_VALUE_2BIT * tileNumAlign_ * sizeof(int32_t));
        LocalTensor<int32_t> tileHist = tempBuf_.Get<int32_t>();
        LocalTensor<int32_t> globalHist = globalHistQue_.DeQue<int32_t>();
        int32_t cumSumOne = 0;
        for (int32_t binMask = NUM_VALUE_2BIT - 1; binMask >= 0; binMask--) {
            int32_t involvedMaskTemp = involvedMask_ | (binMask << (roundId * TWO_BIT));
            // TODO: curTileLen需向上对齐为8的整数倍
            LocalTensor<uint8_t> cmpMaskTensor = tempBuf_.GetWithOffset<uint8_t>(curTileLen / 8, NUM_VALUE_2BIT * tileNumAlign_ * sizeof(int32_t) + tileLen_ * sizeof(half));
        
            // TODO: 优化思路————按int64_t查表
            Compares<int32_t, uint8_t>(
                cmpMaskTensor,
                xLocalInt32,
                involvedMaskTemp,
                AscendC::CMPMODE::EQ,
                curTileLen);
            Duplicate<half>(cmpMask16, 1, curTileLen);
            Select(cmpMask16, cmpMaskTensor, cmpMask16, static_cast<half>(0), SELMODE::VSEL_TENSOR_SCALAR_MODE, curTileLen);
            for (uint64_t offset = 0; offset < curTileLen; offset += HALF_SAFE_MAX) {
                uint64_t chunkSize = (curTileLen - offset > HALF_SAFE_MAX) ? HALF_SAFE_MAX : (curTileLen - offset);
                LocalTensor<half> subTensor = cmpMask16[offset];
                ReduceSum(subTensor, subTensor, subTensor, chunkSize);
                cumSumOne += static_cast<int32_t>(subTensor.GetValue(0));
            }
            tileHist[binMask * tileNumAlign_].SetValue(tileId, cumSumOne);
            globalHist.SetValue(binMask, globalHist.GetValue(binMask) + cumSumOne);
        }
        xQue_.FreeTensor<int32_t>(xLocalInt32);
        globalHistQue_.EnQue<int32_t>(globalHist);
    }

    template<bool isInit>
    __aicore__ inline void CopyOut2Ws(const uint64_t &maskLen, const uint64_t &gmOffset)
    {
        LocalTensor<int32_t> globalHist = globalHistQue_.DeQue<int32_t>();
        if constexpr (isInit) {
            globalHistBoundaryNum_ = globalHist.GetValue(boundaryBin);
            if (boundaryBin < NUM_VALUE_2BIT - 1) {
                globalHistBoundaryNum_ -= globalHist.GetValue(boundaryBinPrev);
            }
            SToVSync();
            Duplicate<int32_t>(globalHist, 0, maskLen);
            VToMTE3Sync();
        }
        DataCopyExtParams globalHistParams{
            static_cast<uint16_t>(1), static_cast<uint32_t>(sizeof(int32_t) * maskLen), 0, 0, 0};
        DataCopyPad(globalHistGm_[gmOffset], globalHist, globalHistParams);
        globalHistQue_.EnQue<int32_t>(globalHist);
    }

    __aicore__ inline bool Update(const int32_t &roundId)
    {
        LocalTensor<int32_t> tileHist = tempBuf_.Get<int32_t>();
        LocalTensor<int32_t> resTensor = outIndexQue_.AllocTensor<int32_t>();
        LocalTensor<int32_t> globalHist = resTensor;
        DataCopyExtParams copyParams{
            static_cast<uint16_t>(1), static_cast<uint32_t>(sizeof(int32_t) * NUM_VALUE_2BIT * coreNum_),
            0, 0, 0};
        DataCopyPadExtParams<int32_t> padParams{true, 0, 0, 0};
        // 因为无法获得AtomicAdd结束同步信号，需要存储所有核的globalHist，再update中累加获得全局直方图
        DataCopyPad(globalHist, globalHistGm_, copyParams, padParams);
        // for (int32_t binMask = 0; binMask < NUM_VALUE_2BIT; binMask++) {
        //     for (int32_t coreId = 1; coreId < coreNum_; coreId++) {
        //         globalHist.SetValue(binMask, globalHist(binMask) + globalHist(coreId * NUM_VALUE_2BIT + binMask));
        //     }
        // }
        MTE2ToVSync();
        Add(globalHist, globalHist, globalHist[32 * NUM_VALUE_2BIT], 16 * NUM_VALUE_2BIT);
        Add(globalHist, globalHist, globalHist[16 * NUM_VALUE_2BIT], 16 * NUM_VALUE_2BIT);
        Add(globalHist, globalHist, globalHist[8 * NUM_VALUE_2BIT], 8 * NUM_VALUE_2BIT);
        Add(globalHist, globalHist, globalHist[4 * NUM_VALUE_2BIT], 4 * NUM_VALUE_2BIT);
        Add(globalHist, globalHist, globalHist[2 * NUM_VALUE_2BIT], 2 * NUM_VALUE_2BIT);
        VToSSync();
        for (int32_t binMask = 0; binMask < NUM_VALUE_2BIT; binMask++) {
            globalHist.SetValue(binMask, globalHist(binMask) + globalHist(NUM_VALUE_2BIT + binMask));
        }

        boundaryBin = -1;
        boundaryBinPrev = -1;
        for (int32_t binMask = NUM_VALUE_2BIT - 1; binMask >= 0; binMask--) {
            if (globalHist(binMask) >= remainK_) { // 找到边界值
                boundaryBin = binMask;
                boundaryBinPrev = binMask + 1;
                break;
            }
        }
        // 更新匹配Mask
        if constexpr (sizeof(T) == TWO_BIT) {
            involvedMask16_ = involvedMask16_ | (static_cast<int16_t>(boundaryBin) << (roundId * TWO_BIT));
        } else {
            involvedMask_ = involvedMask_ | (boundaryBin << (roundId * TWO_BIT));
        }

        // 更新tileTopK贡献度
        LocalTensor<int32_t> tileTopK = tileTopKBuf_.Get<int32_t>();
        // 大于等于边界值的元素数恰好等于k
        if (globalHist(boundaryBin) == remainK_) {
            Add(tileTopK, tileTopK, tileHist[boundaryBin * tileNumAlign_], tileNum_);
            totalDefinitelyInTopK_ += globalHist(boundaryBin);
        } else if (boundaryBinPrev < NUM_VALUE_2BIT) {
            Add(tileTopK, tileTopK, tileHist[boundaryBinPrev * tileNumAlign_], tileNum_);
            totalDefinitelyInTopK_ += globalHist(boundaryBinPrev);
        }

        remainK_ = kValue_ - totalDefinitelyInTopK_;
        LocalTensor<int32_t> ReduceSumInt32 = tileHist[(boundaryBin + 2) % NUM_VALUE_2BIT * tileNumAlign_];
        LocalTensor<float> tileHistFp32 = ReduceSumInt32.template ReinterpretCast<float>();
        if (roundId == 0 && remainK_ > 0) {
            // 计算核内等于边界值的元素
            if (boundaryBinPrev < NUM_VALUE_2BIT) {
                Sub(ReduceSumInt32, tileHist[boundaryBin * tileNumAlign_], tileHist[boundaryBinPrev * tileNumAlign_], tileNum_);
                Cast(tileHistFp32, ReduceSumInt32, RoundMode::CAST_NONE, tileNum_);
            } else {
                Cast(tileHistFp32, tileHist[boundaryBin * tileNumAlign_], RoundMode::CAST_NONE, tileNum_);
            }
            // TODO:一次累加值最大控制在16777216.否则存在累加精度误差风险
            ReduceSum(tileHistFp32, tileHistFp32, tileHistFp32, tileNum_);
            Cast(resTensor, tileHistFp32, RoundMode::CAST_RINT, 1);
            // 更新全局等于边界值的元素数（不包括前序核）,Scalar操作会存在cache一致性问题
            VToMTE3Sync();
            DataCopyExtParams boundaryBinSumCopyParams{
                static_cast<uint16_t>(1), static_cast<uint32_t>(sizeof(int32_t) * 1), 0, 0, 0};
            DataCopyPad(boundaryBinCumSumGm_[blockIdx_], resTensor, boundaryBinSumCopyParams);
            // int32_t boundaryBinCountInCore = static_cast<int32_t>(tileHistFp32.GetValue(0));
            // boundaryBinCumSumGm_.SetValue(blockIdx_, boundaryBinCountInCore);
            SyncAll();
            // if (blockIdx_ == 0) { // 累计前序核边界值数
            //     // TODO: 性能优化--遍历每个核scalar操作，可能不如向量运算+atomicAdd
            //     int32_t cumSumValue = 0;
            //     for (int32_t coreId = 0; coreId <= blockIdx_; coreId++) {
            //         int32_t curCoreNum = boundaryBinCumSumGm_.GetValue(coreId);
            //         cumSumValue += curCoreNum;
            //         boundaryBinCumSumGm_.SetValue(coreId, cumSumValue);
            //     }
            // }
            // 累计前序核边界值数
            DataCopyExtParams copyInParams{
                static_cast<uint16_t>(1), static_cast<uint32_t>(sizeof(int32_t) * coreNum_),
                0, 0, 0};
            DataCopyPad(ReduceSumInt32, boundaryBinCumSumGm_, copyInParams, padParams);
            int32_t cumSumValuePrev = 0;
            for (int32_t coreId = 0; coreId < blockIdx_; coreId++) {
                int32_t curCoreNum = ReduceSumInt32.GetValue(coreId);
                cumSumValuePrev += curCoreNum;
            }
            int32_t remainCoreBoundaryNum = remainK_ - cumSumValuePrev;
            if (remainCoreBoundaryNum > 0) {
                for (int32_t tileId = 0; tileId < tileNum_; tileId++) {
                    int32_t curTileBoundaryNum = tileHist[boundaryBin * tileNumAlign_].GetValue(tileId);
                    if (boundaryBinPrev < NUM_VALUE_2BIT) {
                        curTileBoundaryNum -= tileHist[boundaryBinPrev * tileNumAlign_].GetValue(tileId);
                    }
                    if (curTileBoundaryNum < remainCoreBoundaryNum) {
                        remainCoreBoundaryNum -= curTileBoundaryNum;
                        tileTopK.SetValue(tileId, tileTopK.GetValue(tileId) + curTileBoundaryNum);
                    } else {
                        tileTopK.SetValue(tileId, tileTopK.GetValue(tileId) + remainCoreBoundaryNum);
                        remainCoreBoundaryNum = 0;
                        break;
                    }
                }
            }
        }

        Cast(tileHistFp32, tileTopK, RoundMode::CAST_NONE, tileNum_);
        ReduceSum(tileHistFp32, tileHistFp32, tileHistFp32, tileNum_);
        Cast(resTensor, tileHistFp32, RoundMode::CAST_RINT, 1);
        // CopyOutCoreTopK
        VToMTE3Sync();
        DataCopyExtParams coreTopKParams{
            static_cast<uint16_t>(1), static_cast<uint32_t>(sizeof(int32_t) * 1), 0, 0, 0};
        DataCopyPad(coreTopKGm_[blockIdx_], resTensor, coreTopKParams);
        outIndexQue_.FreeTensor<int32_t>(resTensor);

        return (remainK_ == 0 || roundId == 0);
    }

    __aicore__ inline void TopKPerTileNew(const uint64_t &batchId, const uint64_t &blockOffset)
    {
        LocalTensor<int32_t> tileTopK = tileTopKBuf_.Get<int32_t>();
        int32_t coreTopKOffset = CopyInCoreTopK();
        uint64_t batchIndexOffset = batchId * kValue_;
        coreTopKOffset += batchIndexOffset;

        for (uint64_t tileId = 0; tileId < tileNum_; tileId++) {
            int32_t curTileK = tileTopK.GetValue(tileId);
            if (curTileK <= 0) {
                continue;
            }

            uint64_t xOffset = blockOffset + tileId * tileLen_;
            uint64_t curTileLen = tileId == tileNum_ - 1 ? tailTileLen_ : tileLen_;
            CopyIn(curTileLen, xOffset);

            LocalTensor<T> xLocal = xQue_.DeQue<T>();

            if constexpr (IsSameType<T, bfloat16_t>::value) {
                LocalTensor<float> xLocalFp32 = xLocal.template ReinterpretCast<float>();
                Cast(xLocalFp32, xLocal[tileLen_], RoundMode::CAST_NONE, curTileLen);
                // 边界值twiddleOut
                int16_t boundaryNumber16 = involvedMask16_ ^ ((~(involvedMask16_ >> 15)) | 0x8000);
                bfloat16_t boundaryBf16 = *reinterpret_cast<bfloat16_t*>(&boundaryNumber16);
                float boundaryNumber = AscendC::Cast(boundaryBf16);
                
                // 处理大于边界值部分（全搬出）
                SubTopKAndCopyOut<AscendC::CMPMODE::GT>(xLocalFp32, boundaryNumber, curTileLen, curTileK, coreTopKOffset);

                // 处理等于边界值部分（按顺序部分搬出）
                SubTopKAndCopyOut<AscendC::CMPMODE::EQ>(xLocalFp32, boundaryNumber, curTileLen, curTileK, coreTopKOffset);
            } else if constexpr (IsSameType<T, half>::value) {
                // TODO: twiddleOut
                int16_t boundaryNumber16 = involvedMask16_ ^ ((~(involvedMask16_ >> 15)) | 0x8000);
                half boundaryNumber = *reinterpret_cast<half*>(&boundaryNumber16);
                LocalTensor<half> xLocalHalf = xLocal[tileLen_];
                // AscendC::TopK<half, false, false, false, AscendC::TopKMode::TOPK_NORMAL>(
                //     outValueLocal, outIndexLocal, xLocalHalf, srcIndexLocal,
                //     finishLocal, tmpLocal, curTileK, topkTiling, topKInfo, true);
            } else {
                // AscendC::TopK<T, false, false, false, AscendC::TopKMode::TOPK_NORMAL>(
                //     outValueLocal, outIndexLocal, xLocal, srcIndexLocal,
                //     finishLocal, tmpLocal, curTileK, topkTiling, topKInfo, true);
            }
            xQue_.FreeTensor<T>(xLocal);
        }
    }

    template <AscendC::CMPMODE cmpMode>
    __aicore__ inline void SubTopKAndCopyOut(
        LocalTensor<float> &xLocalFp32, const float &boundaryNumber,
        const uint64_t &curTileLen, int32_t &curTileK, int32_t &coreTopKOffset) {
        if (curTileK <= 0) {
            return;
        }
        LocalTensor<T> outValueLocal = outValueQue_.AllocTensor<T>();
        LocalTensor<float> outValueLocalFp32 = outValueLocal.template ReinterpretCast<float>();
        LocalTensor<int32_t> outIndexLocal = outIndexQue_.AllocTensor<int32_t>();
        LocalTensor<uint8_t> cmpMaskTensor = tempBuf_.Get<uint8_t>(); // 占用curTileLenAlign / 8 * sizeof(uint8_t)
        
        uint64_t curTileLenAlign = ops::CeilAlign(curTileLen, REPEAT_SIZE / sizeof(float));

        Compares<float, uint8_t>(
            cmpMaskTensor,
            xLocalFp32,
            boundaryNumber,
            cmpMode,
            curTileLenAlign);
        uint64_t rsvdCntV = 0;
        uint64_t rsvdCntI = 0;
        CreateVecIndexPerf(outIndexLocal, 0, curTileLen);
        GatherMask(outValueLocalFp32, xLocalFp32, cmpMaskTensor.ReinterpretCast<uint32_t>(), true, curTileLen, {1, 1, 0, 0}, rsvdCntV);
        GatherMask(outIndexLocal, outIndexLocal, cmpMaskTensor.ReinterpretCast<uint32_t>(), true, curTileLen, {1, 1, 0, 0}, rsvdCntI);
        VToSSync();
        uint32_t count = 0;
        if constexpr (cmpMode == AscendC::CMPMODE::GT) {
            count = rsvdCntV;
        } else {
            count = curTileK;
        }
        Cast(outValueLocal, outValueLocalFp32, RoundMode::CAST_RINT, count);
        if constexpr (!largest) {
            if constexpr (IsSameType<T, bfloat16_t>::value) {
                Muls(outValueLocal.template ReinterpretCast<half>(), outValueLocal.template ReinterpretCast<half>(), (half)-1, curTileK);
            } else {
                Muls(outValueLocal, outValueLocal, (T)-1, curTileK);
            }
        }

        outValueQue_.EnQue<T>(outValueLocal);
        outIndexQue_.EnQue<int32_t>(outIndexLocal);

        CopyOutResult(count, coreTopKOffset);
        curTileK -= count;
        coreTopKOffset += count;
    }

    __aicore__ inline void CopyOutResult(const int32_t &count, const int32_t &coreTopKOffset)
    {
        LocalTensor<T> outValueLocal = outValueQue_.DeQue<T>();
        LocalTensor<int32_t> outIndexLocal = outIndexQue_.DeQue<int32_t>();

        DataCopyExtParams valueCopyParams{
            static_cast<uint16_t>(1), static_cast<uint32_t>(sizeof(T) * count), 0, 0, 0};
        DataCopyPad(valueGm_[coreTopKOffset], outValueLocal, valueCopyParams);

        DataCopyExtParams indexCopyParams{
            static_cast<uint16_t>(1), static_cast<uint32_t>(sizeof(int32_t) * count), 0, 0, 0};
        DataCopyPad(indexGm_[coreTopKOffset], outIndexLocal, indexCopyParams);

        outValueQue_.FreeTensor<T>(outValueLocal);
        outIndexQue_.FreeTensor<int32_t>(outIndexLocal);
    }

    __aicore__ inline int32_t CopyInCoreTopK()
    {
        int32_t coreTopKOffset = 0;
        LocalTensor<int32_t> tmpLocal = tempBuf_.Get<int32_t>(); // 临时占用48 * sizeof(int32_t)
        if (blockIdx_) {
            DataCopyExtParams copyParams{
                static_cast<uint16_t>(1), static_cast<uint32_t>(sizeof(int32_t) * blockIdx_),
                0, 0, 0};
            DataCopyPadExtParams<int32_t> padParams{true, 0, 0, 0};
            DataCopyPad(tmpLocal, coreTopKGm_, copyParams, padParams);
            MTE2ToSSync();
            for (int32_t coreId = 0; coreId < blockIdx_; coreId++) {
                coreTopKOffset += tmpLocal.GetValue(coreId);
            }          
        }

        return coreTopKOffset;
    }

    __aicore__ inline void MTE3ToMTE2Sync()
    {
        event_t eventIDMTE3ToMTE2 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_MTE2));
        SetFlag<HardEvent::MTE3_MTE2>(eventIDMTE3ToMTE2);
        WaitFlag<HardEvent::MTE3_MTE2>(eventIDMTE3ToMTE2);
    }

    __aicore__ inline void VToMTE2Sync()
    {
        event_t eventIDVToMTE2 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE2));
        SetFlag<HardEvent::V_MTE2>(eventIDVToMTE2);
        WaitFlag<HardEvent::V_MTE2>(eventIDVToMTE2);
    }

    __aicore__ inline void VToMTE3Sync()
    {
        event_t eventIDVToMTE3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
        SetFlag<HardEvent::V_MTE3>(eventIDVToMTE3);
        WaitFlag<HardEvent::V_MTE3>(eventIDVToMTE3);
    }

    __aicore__ inline void VToSSync()
    {
        event_t eventIDVToS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
        SetFlag<HardEvent::V_S>(eventIDVToS);
        WaitFlag<HardEvent::V_S>(eventIDVToS);
    }

    __aicore__ inline void SToVSync()
    {
        event_t eventIDSToV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_V));
        SetFlag<HardEvent::S_V>(eventIDSToV);
        WaitFlag<HardEvent::S_V>(eventIDSToV);
    }
    
    __aicore__ inline void MTE2ToVSync()
    {
        event_t eventIDMTE2ToV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
        SetFlag<HardEvent::MTE2_V>(eventIDMTE2ToV);
        WaitFlag<HardEvent::MTE2_V>(eventIDMTE2ToV);
    }

    __aicore__ inline void MTE2ToSSync()
    {
        event_t eventIDMTE2ToS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_S));
        SetFlag<HardEvent::MTE2_S>(eventIDMTE2ToS);
        WaitFlag<HardEvent::MTE2_S>(eventIDMTE2ToS);
    }

    __aicore__ inline void MTE3ToVSync()
    {
        event_t eventIDMTE3ToV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_V));
        SetFlag<HardEvent::MTE3_V>(eventIDMTE3ToV);
        WaitFlag<HardEvent::MTE3_V>(eventIDMTE3ToV);
    }


private:
    TPipe& tpipe_;
    // tilingData
    const RadixTopKTilingData &tiling_;

    // 核内参数
    uint64_t blockIdx_;
    uint64_t xAlign_;
    uint64_t tileLen_;
    uint64_t tileNum_;
    uint64_t formerCoreNum_;
    uint64_t formerTileNum_;
    uint64_t tailTileNum_;
    uint64_t formerTileLen_;
    uint64_t tailTileLen_;
    uint64_t tileNumAlign_;
    uint64_t round_;
    int32_t involvedMask_;
    int16_t involvedMask16_;
    int32_t andMask_;
    int16_t andMask16_;
    int32_t boundaryBin;
    int32_t boundaryBinPrev;
    int32_t globalHistBoundaryNum_;
    TopkTiling topkTiling_;

    // 全局参数
    int32_t coreNum_;
    uint64_t totalTileNum_;
    uint64_t batch_;
    uint64_t sortLen_;
    uint64_t kValue_;
    uint64_t totalDefinitelyInTopK_;
    uint64_t remainK_;

    TQue<QuePosition::VECIN, 1> xQue_;
    TQue<QuePosition::VECOUT, 1> outValueQue_; // 输出value
    TQue<QuePosition::VECOUT, 1> outIndexQue_; // 输出index
    TQue<QuePosition::VECOUT, 1> tileHistQue_; // bin-major
    TQue<QuePosition::VECOUT, 1> globalHistQue_;

    GlobalTensor<T> xGm_;
    GlobalTensor<T> valueGm_;
    GlobalTensor<int32_t> indexGm_;
    GlobalTensor<int32_t> tileHistGm_;
    GlobalTensor<int32_t> globalHistGm_;
    GlobalTensor<int32_t> boundaryBinCumSumGm_;
    GlobalTensor<int32_t> coreTopKGm_;

    TBuf<TPosition::VECCALC> tileTopKBuf_;
    TBuf<TPosition::VECCALC> tempBuf_;
    TBuf<TPosition::VECCALC> bitCountMapBuf_;
};
} // namespace RadixTopK
