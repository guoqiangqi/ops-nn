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
 * \file gru_fp32_init.h
 * \brief
 */

__aicore__ inline void SyncM2toV()
{
    event_t eventId = static_cast<event_t>(this->pipe.FetchEventID(HardEvent::MTE2_V));
    SetFlag<HardEvent::MTE2_V>(eventId);
    WaitFlag<HardEvent::MTE2_V>(eventId);
}

__aicore__ inline void SyncVtoM3()
{
    event_t eventId = static_cast<event_t>(this->pipe.FetchEventID(HardEvent::V_MTE3));
    SetFlag<HardEvent::V_MTE3>(eventId);
    WaitFlag<HardEvent::V_MTE3>(eventId);
}
__aicore__ inline void SyncVtoM2()
{
    event_t eventId = static_cast<event_t>(this->pipe.FetchEventID(HardEvent::V_MTE2));
    SetFlag<HardEvent::V_MTE2>(eventId);
    WaitFlag<HardEvent::V_MTE2>(eventId);
}
__aicore__ inline void SyncM3toV()
{
    event_t eventId = static_cast<event_t>(this->pipe.FetchEventID(HardEvent::MTE3_V));
    SetFlag<HardEvent::MTE3_V>(eventId);
    WaitFlag<HardEvent::MTE3_V>(eventId);
}
__aicore__ inline void SyncM3toM2()
{
    event_t eventId = static_cast<event_t>(this->pipe.FetchEventID(HardEvent::MTE3_MTE2));
    SetFlag<HardEvent::MTE3_MTE2>(eventId);
    WaitFlag<HardEvent::MTE3_MTE2>(eventId);
}
__aicore__ inline void SyncVtoS()
{
    event_t eventId = static_cast<event_t>(this->pipe.FetchEventID(HardEvent::V_S));
    SetFlag<HardEvent::V_S>(eventId);
    WaitFlag<HardEvent::V_S>(eventId);
}
__aicore__ inline void SyncM2toS()
{
    event_t eventId = static_cast<event_t>(this->pipe.FetchEventID(HardEvent::MTE2_S));
    SetFlag<HardEvent::MTE2_S>(eventId);
    WaitFlag<HardEvent::MTE2_S>(eventId);
}
__aicore__ inline int64_t Ceil(int64_t x, int64_t y)
{
    if (y == 0) {
        return x;
    }
    return (x + y - 1) / y;
}
//  计算所有数据分给所有核
__aicore__ inline void CalcGMOffset(TCubeTiling& param, TRnnOffsets& offset, tailSize& mmTail, int32_t kSize)
{
    //  计算M、N方向上的核数
    mmTail.mCoreLoop = this->Ceil(param.M, param.singleCoreM);
    mmTail.nCoreLoop = this->Ceil(param.N, param.singleCoreN);

    int64_t blockIdx = GetBlockIdx();
    //  计算当前core在M、N上的索引 N优先
    mmTail.mCoreIndx = blockIdx / mmTail.nCoreLoop;
    mmTail.nCoreIndx = blockIdx % mmTail.nCoreLoop;

    //  尾核大小
    mmTail.tailSingleCoreM = param.M - (mmTail.mCoreLoop - 1) * param.singleCoreM;
    mmTail.tailSingleCoreN = param.N - (mmTail.nCoreLoop - 1) * param.singleCoreN;

    //  尾核判断用索引
    mmTail.notTailMCoreCount = mmTail.mCoreLoop - 1;
    mmTail.notTailNCoreCount = mmTail.nCoreLoop - 1;

    //  行号*每行元素数*每块行数 [M,K]上core的偏移元素数
    offset.AOffset = mmTail.mCoreIndx * kSize * param.singleCoreM;
    //  列号*每块列数 [K,N]上core的偏移元素数
    offset.BOffset = mmTail.nCoreIndx * param.singleCoreN;
    offset.BiasOffset = mmTail.nCoreIndx * param.singleCoreN;

    offset.COffset = mmTail.mCoreIndx * param.N * param.singleCoreM + mmTail.nCoreIndx * param.singleCoreN;
}

__aicore__ inline void InitGlobalBuffers(GM_ADDR x, GM_ADDR wi, GM_ADDR wh, GM_ADDR bi, GM_ADDR bh, GM_ADDR batch_sizes,
                                         GM_ADDR init_h, GM_ADDR y, GM_ADDR output_h, GM_ADDR r, GM_ADDR z, GM_ADDR n,
                                         GM_ADDR n_h, GM_ADDR workspace)
{
    this->CalcGMOffset(this->inputMMTiling, this->inputOffsets, this->inputTail,
                       static_cast<int32_t>(this->tiling->inputSize));
    this->CalcGMOffset(this->hiddenMMTiling, this->hiddenOffsets, this->hiddenTail,
                       static_cast<int32_t>(this->tiling->hiddenSize));

    this->calBlockSize = ALIGN_32_BYTES / sizeof(T);
    this->floatCalBlockSize = ALIGN_32_BYTES / sizeof(float);
    //  1个时刻的h状态大小
    this->oneCellSize = this->tiling->batch * this->tiling->hiddenSize;
    this->allCellSize = this->oneCellSize * GRU_GATE_SIZE;

    //  备份hidden偏移
    this->oriHiddenOffsets = this->hiddenOffsets;

    //  绑定输入
    this->inputGm.xGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x),
                                      this->tiling->totalSteps * this->tiling->inputSize);
    this->inputGm.weightInputGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(wi),
                                                this->tiling->inputSize * GRU_GATE_SIZE * this->tiling->hiddenSize);
    this->inputGm.weightHiddenGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(wh),
                                                 this->tiling->hiddenSize * GRU_GATE_SIZE * this->tiling->hiddenSize);
    if (this->tiling->isBias == 1) {
        this->inputGm.biasInputGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(bi),
                                                  GRU_GATE_SIZE * this->tiling->hiddenSize);
        this->inputGm.biasHiddenGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(bh),
                                                   GRU_GATE_SIZE * this->tiling->hiddenSize);
    }

    if (this->tiling->isInith == 1) {
        this->inputGm.initHGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(init_h),
                                              this->tiling->batch * this->tiling->hiddenSize);
    }

    if (this->tiling->isSeqLength != 0) {
        this->inputGm.batchSizesGm.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(batch_sizes),
                                                   this->tiling->timeStep);
    }

    //  绑定输出
    this->outputGm.outYGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y),
                                          this->tiling->totalSteps * this->tiling->hiddenSize);
    if (this->tiling->isSeqLength != 0) {
        this->outputGm.outHGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(output_h),
                                              this->tiling->batch * this->tiling->hiddenSize);
    } else {
        this->outputGm.outHGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(output_h),
                                              this->tiling->timeStep * this->tiling->batch * this->tiling->hiddenSize);
    }

    if (this->tiling->isTraining == 1) {
        this->outputGm.outRGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(r),
                                              this->tiling->totalSteps * this->tiling->hiddenSize);
        this->outputGm.outZGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(z),
                                              this->tiling->totalSteps * this->tiling->hiddenSize);
        this->outputGm.outNGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(n),
                                              this->tiling->totalSteps * this->tiling->hiddenSize);
        this->outputGm.outNHGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(n_h),
                                               this->tiling->totalSteps * this->tiling->hiddenSize);
    }

    int64_t totalMMSize = this->tiling->totalSteps * GRU_GATE_SIZE * this->tiling->hiddenSize;
    this->outputGm.inputMMWorkspace.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workspace), totalMMSize);
    this->outputGm.hiddenMMWorkspace.SetGlobalBuffer(
        reinterpret_cast<__gm__ float*>(workspace) + totalMMSize,
        this->tiling->timeStep * this->tiling->batch * GRU_GATE_SIZE * this->tiling->hiddenSize);
}

__aicore__ inline void InitVectorBuf()
{
    auto size = this->tiling->baseM * this->Ceil(this->tiling->baseN, this->calBlockSize) * this->calBlockSize *
                FLOAT_BYTES;

    this->pipe.Reset();
    this->pipe.InitBuffer(buf1, size);
    this->pipe.InitBuffer(buf2, size);
    this->pipe.InitBuffer(buf3, size);
    this->pipe.InitBuffer(buf4, size);
    this->pipe.InitBuffer(buf5, size);

    this->ubLocal1 = buf1.Get<float>();
    this->ubLocal2 = buf2.Get<float>();
    this->ubLocal3 = buf3.Get<float>();
    this->ubLocal4 = buf4.Get<float>();
    this->ubLocal5 = buf5.Get<float>();

    if constexpr (std::is_same_v<T, half>) {
        this->pipe.InitBuffer(buf6, size / FLOAT_HALF_SIZE_RATIO);
        this->ubFp16 = buf6.Get<half>();
    }
}

__aicore__ inline void PrefillInitHGmOut()
{
    if (this->tiling->direction != 1 || this->tiling->isSeqLength == 0) {
        return;
    }
    int64_t rows = this->tiling->batch;
    int64_t launchCore = (this->tiling->usedCoreNum + 1) / 2;
    if (launchCore <= 0) {
        return;
    }
    int64_t rowsPerCore = this->Ceil(rows, launchCore);
    int64_t startRow = GetBlockIdx() * rowsPerCore;
    if (startRow >= rows) {
        return;
    }
    int64_t endRow = (startRow + rowsPerCore > rows) ? rows : startRow + rowsPerCore;

    int64_t nBlk = this->Ceil(this->tiling->hiddenSize, this->tiling->baseN);
    //  initHGm [numDir*layer, batch, hidden] -> 单层单向下，batch步长 batch*hiddenSize
    int64_t initHGmBatchStride = this->tiling->batch * this->tiling->hiddenSize;
    for (int64_t r = startRow; r < endRow; ++r) {
        for (int64_t nb = 0; nb < nBlk; ++nb) {
            int64_t allStartN = nb * this->tiling->baseN;
            int64_t calcN = (allStartN + this->tiling->baseN > this->tiling->hiddenSize) ?
                                (this->tiling->hiddenSize - allStartN) :
                                this->tiling->baseN;
            int64_t offset = r * this->tiling->hiddenSize + allStartN;
            if (this->tiling->isInith == 1) {
                //  有初始隐态：从init_h拷贝到outHGm
                this->CopyFormHGm(this->ubLocal1, this->inputGm.initHGm, offset, 1, calcN, initHGmBatchStride);
                PipeBarrier<PIPE_ALL>();
            } else {
                //  无初始隐态：置0
                int64_t alignedCalcN = this->Ceil(calcN, this->calBlockSize) * this->calBlockSize;
                Duplicate(this->ubLocal1, 0.0f, alignedCalcN);
                PipeBarrier<PIPE_V>();
            }

            this->CopyToOutput(this->outputGm.outHGm, this->ubLocal1, offset, 1, calcN, this->tiling->hiddenSize);
            PipeBarrier<PIPE_ALL>();
        }
    }
}
__aicore__ inline void ProcessInputMM()
{
    if (GetBlockIdx() < this->inputMMTiling.usedCoreNum) {
        this->inputMM.SetTensorA(this->inputGm.xGm[this->inputOffsets.AOffset]);
        this->inputMM.SetTensorB(this->inputGm.weightInputGm[this->inputOffsets.BOffset]);
        if (this->tiling->isBias == 1) {
            this->inputMM.SetBias(this->inputGm.biasInputGm[this->inputOffsets.BiasOffset]);
        }

        //  尾块处理
        if (this->inputTail.nCoreIndx == this->inputTail.notTailNCoreCount &&
            this->inputTail.mCoreIndx == this->inputTail.notTailMCoreCount) {
            //  M和N同时是尾部
            this->inputMM.SetTail(this->inputTail.tailSingleCoreM, this->inputTail.tailSingleCoreN);
        } else if (this->inputTail.nCoreIndx == this->inputTail.notTailNCoreCount) {
            //  仅N维度是尾部
            this->inputMM.SetTail(this->inputMMTiling.singleCoreM, this->inputTail.tailSingleCoreN);
        } else if (this->inputTail.mCoreIndx == this->inputTail.notTailMCoreCount) {
            //  仅N维度是尾部
            this->inputMM.SetTail(this->inputTail.tailSingleCoreM, this->inputMMTiling.singleCoreN);
        }

        // 执行矩阵乘
        this->inputMM.IterateAll(this->outputGm.inputMMWorkspace[this->inputOffsets.COffset], false);
    }
}

__aicore__ inline void ProcessHiddenMM(int64_t tIdx)
{
    if (GetBlockIdx() < this->hiddenMMTiling.usedCoreNum) {
        if (this->tiling->direction == 1) {
            this->hiddenOffsets.COffset = this->oriHiddenOffsets.COffset +
                                          (this->tiling->timeStep - 1 - tIdx) * this->allCellSize;
        } else {
            this->hiddenOffsets.COffset = this->oriHiddenOffsets.COffset + tIdx * this->allCellSize;
        }

        this->hiddenMM.SetTensorA(this->inputGm.initHGm[this->hiddenOffsets.AOffset]);
        this->hiddenMM.SetTensorB(this->inputGm.weightHiddenGm[this->hiddenOffsets.BOffset]);
        if (this->tiling->isBias == 1) {
            this->hiddenMM.SetBias(this->inputGm.biasHiddenGm[this->hiddenOffsets.BiasOffset]);
        }

        //  不定长
        if (this->tiling->isSeqLength != 0) {
            int64_t seqIdx = (this->tiling->direction == 1) ? (this->tiling->timeStep - 1 - tIdx) : tIdx;
            int64_t curBatch = this->inputGm.batchSizesGm.GetValue(seqIdx);
            int64_t coreStartM = this->hiddenTail.mCoreIndx * this->hiddenMMTiling.singleCoreM;
            if (coreStartM >= curBatch) {
                return;
            }
            int64_t actualM = this->hiddenMMTiling.singleCoreM;
            if (coreStartM + actualM > curBatch) {
                actualM = curBatch - coreStartM;
            }
            int64_t tailN = (this->hiddenTail.nCoreIndx == this->hiddenTail.notTailNCoreCount) ?
                                this->hiddenTail.tailSingleCoreN :
                                this->hiddenMMTiling.singleCoreN;
            this->hiddenMM.SetTail(actualM, tailN);
        } else {
            if (this->hiddenTail.nCoreIndx == this->hiddenTail.notTailNCoreCount &&
                this->hiddenTail.mCoreIndx == this->hiddenTail.notTailMCoreCount) {
                this->hiddenMM.SetTail(this->hiddenTail.tailSingleCoreM, this->hiddenTail.tailSingleCoreN);
            } else if (this->hiddenTail.nCoreIndx == this->hiddenTail.notTailNCoreCount) {
                this->hiddenMM.SetTail(this->hiddenMMTiling.singleCoreM, this->hiddenTail.tailSingleCoreN);
            } else if (this->hiddenTail.mCoreIndx == this->hiddenTail.notTailMCoreCount) {
                this->hiddenMM.SetTail(this->hiddenTail.tailSingleCoreM, this->hiddenMMTiling.singleCoreN);
            }
        }

        this->hiddenMM.IterateAll(this->outputGm.hiddenMMWorkspace[this->hiddenOffsets.COffset], false);
    }
}

//  处理初试时间步
__aicore__ inline void ProcessInitHZero()
{
    auto coreIndex = GetBlockIdx();
    int64_t vecMIndx = coreIndex / this->tiling->nCnt;
    int64_t vecNIndx = coreIndex % this->tiling->nCnt;
    if (vecMIndx >= this->tiling->mCnt || vecNIndx >= this->tiling->nCnt) {
        return;
    }

    //  判断是否是M、N方向上的尾块
    bool isTailM = (vecMIndx == this->tiling->mCnt - 1);
    bool isTailN = (vecNIndx == this->tiling->nCnt - 1);

    //  当前核处理的M、N
    auto curCoreM = isTailM ? this->tiling->singleCoreMTail : this->tiling->singleCoreM;
    auto curCoreN = isTailN ? this->tiling->singleCoreNTail : this->tiling->singleCoreN;

    //  核内切UB的次数
    int64_t coreLoopM = this->Ceil(curCoreM, this->tiling->baseM);
    int64_t coreLoopN = this->Ceil(curCoreN, this->tiling->baseN);

    for (int64_t j = 0; j < coreLoopM; ++j) {
        for (int64_t k = 0; k < coreLoopN; ++k) {
            this->ProcessVectorInitH(j, k, vecMIndx, vecNIndx);
        }
    }
}

// --------------------------------------------------------------------------------------------
// TanhAdaptive：自适应精度 tanh。3510 代际（Ascend950）使用
// adv_api/math TanhConfig{SUBSECTION_COMPENSATION} 分段补偿算法——basic Tanh（INTRINSIC）
// 有 ~1e-8 绝对精度底，n 门值衰减到 ~2e-5 时相对误差达 50%，经 (1-z)·δn 注入 h 形成恒定
// 输出噪声底，小值域精度不足；补偿版 |x|≤0.55 走 x·P(x²) minimax 拟合，其余走
// (e^2x-1)/(e^2x+1)，Compare+Select 硬切换。其余代际（910b/910_93 等）TanhConfig 不可用，
// 走通用 Tanh 实现（与 adv_api/math/tanh.h 门控一致）。
// ⚠ 补偿版要求 dst 与 src 不重叠（调用点源写 ubLocal1，输出写 ubNewGate）；
// AIC 上为空操作（本调用位于 AIV 向量段）。
// --------------------------------------------------------------------------------------------
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
static constexpr AscendC::TanhConfig GG_TANH_HP_CFG = {AscendC::TanhAlgo::SUBSECTION_COMPENSATION};

__aicore__ inline void TanhAdaptive(LocalTensor<float>& dst, LocalTensor<float>& src, int64_t n)
{
    Tanh<float, false, GG_TANH_HP_CFG>(dst, src, static_cast<uint32_t>(n));
}
#else
__aicore__ inline void TanhAdaptive(LocalTensor<float>& dst, LocalTensor<float>& src, int64_t n)
{
    Tanh<float, false>(dst, src, static_cast<uint32_t>(n));
}
#endif
