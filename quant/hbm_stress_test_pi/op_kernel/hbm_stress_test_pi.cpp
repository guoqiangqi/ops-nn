/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "kernel_operator.h"

using namespace std;
using namespace AscendC;

constexpr int MAX_MODE_NUM_ARR_LEN = 1024;
constexpr int MAX_COMBINATION_MODE_LEN = 15;
constexpr int MAX_MODE_LEN = 512;
constexpr int TWO_DIVISOR = 2;
constexpr int8_t W00 = 0;
constexpr int8_t W01 = 1;
constexpr int8_t W10 = 2;
constexpr int8_t W11 = 3;
constexpr int8_t R00 = 4;
constexpr int8_t R01 = 5;

// kernel代码//
class HbmStressTestPi {
public:
    __aicore__ inline HbmStressTestPi() {}

    __aicore__ inline void Init(GM_ADDR inputX, GM_ADDR outputY, const HbmStressTestPiTilingData* tilingData,
                                int8_t* modesNum, int64_t rwShapeTimes)
    {
        if (GetBlockNum() == 0) {
            return;
        }
        this->blockNum = GetBlockNum();
        this->inputSize = tilingData->inputSize;   // input中数据(int64_t)个数
        this->outputSize = tilingData->outputSize; // output中数据(int64_t)个数
        const int dtypeByteSize = 8;               // 单个dtype(int64_t)所占空间的大小
        const int blockByteSize = 32;              // 32B
        this->dataNumEachBlock = blockByteSize / dtypeByteSize;
        this->unitWriteTimes = 1;
        this->unitReadTimes = 1;
        const uint32_t rwUnitByte = 1024 * 128;                          // 131072B(128KB)
        uint32_t unitDataNum = rwUnitByte / dtypeByteSize;               // 16384个数据(128KB)
        this->halfUnitDataNum = unitDataNum / TWO_DIVISOR;               // 64KB
        this->halfHalfUnitDataNum = this->halfUnitDataNum / TWO_DIVISOR; // 32KB
        this->rwShapeTimes = rwShapeTimes;
        for (int i = 0; i < MAX_MODE_NUM_ARR_LEN; i++) {
            ((int8_t*)this->modesNum)[i] = modesNum[i];
            if (modesNum[i] == -1) {
                break;
            }
        }
        this->mteTime = tilingData->mteTime; // 一个周期内MTE的近似时间(ns)
        this->nopTime = tilingData->nopTime; // 一个周期内NOP的近似时间(ns)
        GetMteTimesInPeriod();
        this->blockInLoopForEachCore = 1;
        this->loop = this->outputSize / (this->halfUnitDataNum * this->blockNum) / this->blockInLoopForEachCore;
        this->jumpType = tilingData->jumpType;
        this->operationCount = 0;
        this->operationTotalLength = MAX_MODE_NUM_ARR_LEN;
        inputGm.SetGlobalBuffer((__gm__ DTYPE_INPUT_GM*)inputX);
        outputGm.SetGlobalBuffer((__gm__ DTYPE_OUTPUT_GM*)outputY);
        pipe.InitBuffer(inQueue, 1, this->inputSize * sizeof(DTYPE_INPUT_GM));
        ubTensor = inQueue.AllocTensor<DTYPE_INPUT_GM>();
    }

    __aicore__ inline void Process()
    {
        uint16_t burstLen = this->halfUnitDataNum / this->dataNumEachBlock;
        DataCopyParams repeatParams = CreateDataCopyParams(burstLen);
        DataCopy(ubTensor, inputGm, repeatParams);
        PipeBarrier<PIPE_MTE2>();
        CrossCoreSetFlag<0x0, PIPE_MTE2>(0x3);
        CrossCoreWaitFlag(0x3);

        for (uint32_t i = 0; i < this->rwShapeTimes; i++) {
            RW();
        }
    }

    __aicore__ inline void Finish() { inQueue.FreeTensor(ubTensor); }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, 1> inQueue;

    GlobalTensor<DTYPE_INPUT_GM> inputGm;
    GlobalTensor<DTYPE_OUTPUT_GM> outputGm;
    LocalTensor<DTYPE_INPUT_GM> ubTensor;

    int64_t inputSize = 0;
    int64_t outputSize = 0;
    uint32_t dataNumEachBlock = 0;
    uint32_t unitWriteTimes = 0;
    uint32_t unitReadTimes = 0;
    uint32_t blockNum = 0;
    uint32_t halfUnitDataNum = 0;
    uint32_t halfHalfUnitDataNum = 0;
    int64_t rwShapeTimes = 0;
    int8_t modesNum[MAX_MODE_NUM_ARR_LEN] = {-1};
    int64_t mteTime = 0;
    int64_t nopTime = 0;
    uint32_t mteTimesInPeriod = 0; // 单个周期内进行多少次mte(近似)

    uint64_t loop = 0;
    int16_t jumpType = 0;
    uint32_t blockInLoopForEachCore = 0;
    int64_t operationCount = 0;
    int64_t operationTotalLength = 0;

    __aicore__ inline uint64_t DoHalfBankJump(uint64_t loopIdxOrg)
    {
        /*
            do half bank jump through calculate:
            calculate rules:
            even: result = loopIdxOrg // 2
            odd:  result = loopIdxOrg // 2 + loop // 2
            eg:
                loop_idx_org result
                0            0
                1            loop//2+0
                2            1
                3            loop//2+1
                ......
        */
        return (loopIdxOrg / TWO_DIVISOR + this->loop / TWO_DIVISOR * (loopIdxOrg % TWO_DIVISOR));
    }

    __aicore__ inline uint64_t DoNewButterflyJump(uint64_t loopIdxOrg)
    {
        /*
            do new butterfly jump through calculate:
            calculate rules:
            even: result = loopIdxOrg // 2
            odd:  result = loop - loopIdxOrg // 2 - 1
            eg:
                loop_idx_org result
                0            0
                1            loop-0-1
                2            1
                3            loop-1-1
                ......
        */
        const int negativeDivisor = -2;
        int idxOrderType = (loopIdxOrg % TWO_DIVISOR) * (negativeDivisor) + 1;
        return (loopIdxOrg / TWO_DIVISOR * idxOrderType + (this->loop - 1) * (loopIdxOrg % TWO_DIVISOR));
    }

    __aicore__ inline uint64_t DoLoopIdxJump(uint64_t loopIdxOrg)
    {
        const int16_t halfBankJump = 1;
        const int16_t newButterflyJump = 2;
        if (this->jumpType == halfBankJump) {
            return DoHalfBankJump(loopIdxOrg);
        }
        if (this->jumpType == newButterflyJump) {
            return DoNewButterflyJump(loopIdxOrg);
        }
        return loopIdxOrg;
    }

    __aicore__ inline DataCopyParams CreateDataCopyParams(uint16_t burstLen)
    {
        DataCopyParams repeatParams = {1, burstLen, 0, 0};
        return repeatParams;
    }

    __aicore__ inline void NopDelayNs() // 执行t*120次nop(总时长约为this->nopTime ns)
    {
        const uint32_t times = 120;
        for (uint32_t j = 0; j < this->nopTime; j++) {
            for (uint32_t i = 0; i < times; i++) {
                asm volatile("\n\tNOP\n\t");
            }
        }
    }

    __aicore__ inline void GetMteTimesInPeriod()
    {
        const uint32_t mteOnceTime = 1;
        uint32_t GetMteTimesInPeriod = this->mteTime / mteOnceTime;
        if (mteTimesInPeriod == 0) {
            mteTimesInPeriod = 1;
        }
        this->mteTimesInPeriod = mteTimesInPeriod;
    }

    __aicore__ inline void CreateMteNopPeriod()
    {
        if (this->operationCount ==
            this->operationTotalLength * this->rwShapeTimes * this->loop * this->blockInLoopForEachCore) {
            PipeBarrier<PIPE_MTE2>();
            PipeBarrier<PIPE_MTE3>();
            CrossCoreSetFlag<0, PIPE_MTE2>(0x1);
            CrossCoreSetFlag<0, PIPE_MTE3>(0x2);
            CrossCoreWaitFlag(0x1);
            CrossCoreWaitFlag(0x2);
            return;
        }
        if ((this->operationCount) % this->mteTimesInPeriod == 0) {
            PipeBarrier<PIPE_MTE2>();
            PipeBarrier<PIPE_MTE3>();
            CrossCoreSetFlag<0, PIPE_MTE2>(0x1);
            CrossCoreSetFlag<0, PIPE_MTE3>(0x2);
            CrossCoreWaitFlag(0x1);
            CrossCoreWaitFlag(0x2);
            NopDelayNs();
        }
    }

    __aicore__ inline void DoDataCopyInLoop(uint64_t ubOffset, uint64_t loopIdx, int8_t rwType)
    {
        const int8_t wNum = 0;
        const int8_t rNum = 1;
        int blockId = GetBlockIdx();
        uint64_t blockOffset = blockId * this->halfUnitDataNum;
        uint64_t loopOffset = loopIdx * this->blockInLoopForEachCore * this->halfUnitDataNum * this->blockNum;
        for (uint32_t loopInnerIdx = 0; loopInnerIdx < this->blockInLoopForEachCore; loopInnerIdx++) {
            uint64_t loopInnerOffset = loopInnerIdx * this->halfUnitDataNum * this->blockNum;
            uint64_t gmOffset = loopOffset + loopInnerOffset + blockOffset;
            if (rwType == wNum) {
                uint16_t burstLen = this->halfHalfUnitDataNum / this->dataNumEachBlock;
                DataCopyParams repeatParams = CreateDataCopyParams(burstLen);
                DataCopy(outputGm[gmOffset], ubTensor[ubOffset], repeatParams);
                DataCopy(outputGm[gmOffset + this->halfHalfUnitDataNum], ubTensor[ubOffset], repeatParams);
            }
            if (rwType == rNum) {
                uint16_t burstLen = this->halfUnitDataNum / this->dataNumEachBlock;
                DataCopyParams repeatParams = CreateDataCopyParams(burstLen);
                DataCopy(ubTensor[ubOffset], outputGm[this->halfUnitDataNum], repeatParams);
            }
            this->operationCount++;
            CreateMteNopPeriod();
        }
    }

    __aicore__ inline void WUni(uint64_t ubOffset, bool reverse = false)
    {
        for (uint64_t loopIdxOrg = 0; loopIdxOrg < this->loop; loopIdxOrg++) {
            uint64_t loopIdx = DoLoopIdxJump(loopIdxOrg);
            if (reverse) {
                loopIdx = this->loop - 1 - loopIdx;
            }
            for (uint32_t unitWriteTime = 0; unitWriteTime < this->unitWriteTimes; unitWriteTime++) {
                DoDataCopyInLoop(ubOffset, loopIdx, 0);
            }
        }
    }

    __aicore__ inline void RUni(bool reverse = false)
    {
        for (uint64_t loopIdxOrg = 0; loopIdxOrg < this->loop; loopIdxOrg++) {
            uint64_t loopIdx = DoLoopIdxJump(loopIdxOrg);
            if (reverse) {
                loopIdx = this->loop - 1 - loopIdx;
            }
            for (uint32_t unitReadTime = 0; unitReadTime < this->unitReadTimes; unitReadTime++) {
                DoDataCopyInLoop(0, loopIdx, 1);
            }
        }
    }

    __aicore__ inline void RWUni(int8_t modeNum)
    {
        if (modeNum == W00) {
            WUni(0);
        }
        if (modeNum == W01) {
            WUni(0, true);
        }
        if (modeNum == W10) {
            WUni(this->halfHalfUnitDataNum);
        }
        if (modeNum == W11) {
            WUni(this->halfHalfUnitDataNum, true);
        }
        if (modeNum == R00) {
            RUni();
        }
        if (modeNum == R01) {
            RUni(true);
        }
    }

    __aicore__ inline void WMulti(uint64_t ubOffset, uint64_t loopIdxOrg, bool reverse = false)
    {
        uint64_t loopIdx = DoLoopIdxJump(loopIdxOrg);
        if (reverse) {
            loopIdx = this->loop - 1 - loopIdx;
        }
        for (uint32_t unitWriteTime = 0; unitWriteTime < this->unitWriteTimes; unitWriteTime++) {
            DoDataCopyInLoop(ubOffset, loopIdx, 0);
        }
    }

    __aicore__ inline void RMulti(uint64_t loopIdxOrg, bool reverse = false)
    {
        uint64_t loopIdx = DoLoopIdxJump(loopIdxOrg);
        if (reverse) {
            loopIdx = this->loop - 1 - loopIdx;
        }
        for (uint32_t unitReadTime = 0; unitReadTime < this->unitReadTimes; unitReadTime++) {
            DoDataCopyInLoop(0, loopIdx, 1);
        }
    }

    __aicore__ inline void RWMulti(int8_t* modesNumTmp)
    {
        for (uint64_t loopIdxOrg = 0; loopIdxOrg < this->loop; loopIdxOrg++) {
            for (int modeIdx = 0; modeIdx < MAX_MODE_NUM_ARR_LEN; modeIdx++) {
                int8_t modeNum = modesNumTmp[modeIdx];
                if (modeNum == -1) {
                    break;
                }
                if (modeNum == W00) {
                    WMulti(0, loopIdxOrg);
                }
                if (modeNum == W01) {
                    WMulti(0, loopIdxOrg, true);
                }
                if (modeNum == W10) {
                    WMulti(this->halfHalfUnitDataNum, loopIdxOrg);
                }
                if (modeNum == W11) {
                    WMulti(this->halfHalfUnitDataNum, loopIdxOrg, true);
                }
                if (modeNum == R00) {
                    RMulti(loopIdxOrg);
                }
                if (modeNum == R01) {
                    RMulti(loopIdxOrg, true);
                }
            }
        }
    }

    __aicore__ inline void RW()
    {
        int startIdx = 0;
        const int numsFor3DigBiNum = 8;
        while (this->modesNum[startIdx] != -1) {
            int8_t modesNumTmp[MAX_MODE_NUM_ARR_LEN];
            for (int modeIdx = startIdx; modeIdx < MAX_MODE_NUM_ARR_LEN; modeIdx++) {
                if (this->modesNum[modeIdx] >= numsFor3DigBiNum) {
                    modesNumTmp[modeIdx - startIdx] = this->modesNum[modeIdx] - numsFor3DigBiNum;
                    continue;
                }
                modesNumTmp[modeIdx - startIdx] = this->modesNum[modeIdx];
                modesNumTmp[modeIdx - startIdx + 1] = -1;
                startIdx = modeIdx + 1;
                break;
            }
            if (this->modesNum[startIdx] == -1) {
                this->operationTotalLength = startIdx;
            }
            if (modesNumTmp[1] == -1) {
                RWUni(modesNumTmp[0]);
            } else {
                RWMulti(modesNumTmp);
            }
        }
    }
};

extern "C" __global__ __aicore__ void hbm_stress_test_pi(GM_ADDR inputX, GM_ADDR outputY, GM_ADDR workspace,
                                                         GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
    // 此处将tilingData中的modesNum一维数组转为modesNum二维数组
    // tilingData中的modesLen保存每个子数组的长度
    // k为modesNum二维数组中，每个子数组的下标
    int k = 0;
    int lastModeLen = 0;
    int ModesLenListSize = 0;
    int8_t modesNum[MAX_COMBINATION_MODE_LEN][MAX_MODE_LEN] = {-1};
    for (int i = 0; i < MAX_MODE_NUM_ARR_LEN; i++) {
        if (i >= (tilingData.modesLen[ModesLenListSize] + lastModeLen)) {
            modesNum[ModesLenListSize][k] = -1;
            lastModeLen += tilingData.modesLen[ModesLenListSize];
            ModesLenListSize++;
            k = 0;
        }
        modesNum[ModesLenListSize][k] = tilingData.modesNum[i];
        k++;
        if (tilingData.modesNum[i] == -1) {
            break;
        }
    }
    int64_t systemCycleBefore = AscendC::GetSystemCycle();
    for (int i = 0; i < ModesLenListSize; i++) {
        HbmStressTestPi op;
        op.Init(inputX, outputY, &tilingData, modesNum[i], tilingData.modesRwShapeTimes[i]);
        op.Process();
        op.Finish();
        int64_t systemCycleAfter = AscendC::GetSystemCycle();
        int64_t GetBlockNumCycle = systemCycleAfter - systemCycleBefore;
        // 将系统的cycle数转为时间，需除以频率：50MHz
        const int64_t CycleToTimeBase = 50;
        int64_t GetBlockNumTime = GetBlockNumCycle / CycleToTimeBase;
        // 系统cycle转换为的时间单位为us
        const int64_t timeBase = 1000;
        if ((GetBlockNumTime / timeBase / timeBase) > tilingData.duration) {
            break;
        }
    }
}
