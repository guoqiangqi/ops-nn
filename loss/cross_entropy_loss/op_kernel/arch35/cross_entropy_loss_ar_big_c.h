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
 * \file cross_entropy_loss_ar_big_c.h
 * \brief
 */

#ifndef CROSS_ENTROPY_LOSS_BIG_C_H
#define CROSS_ENTROPY_LOSS_BIG_C_H
#include "kernel_operator.h"
#include "../inc/platform.h"
#include "kernel_tiling/kernel_tiling.h"

namespace CrossEntropyLoss {
using namespace AscendC;
using AscendC::Reg::AddrReg;
using AscendC::Reg::CastTrait;
using AscendC::Reg::CreateMask;
using AscendC::Reg::LoadDist;
using AscendC::Reg::MaskPattern;
using AscendC::Reg::MaskReg;
using AscendC::Reg::RegTensor;
using AscendC::Reg::StoreDist;
using AscendC::Reg::UpdateMask;

static constexpr int32_t VF_LEN_B32 = platform::GetVRegSize() / sizeof(float);
static constexpr int32_t ONE_BLOCK_SIZE = platform::GetUbBlockSize();
static constexpr int32_t ONE_BLOCK_NUM_B32 = ONE_BLOCK_SIZE / sizeof(float);
static constexpr uint32_t REDUCE_NUM = 24; // loss weight smooth都需要reduce成1个数，所以需要预留 3*8=24这么多数
static constexpr int32_t CONST_3 = 3;   // loss weight smooth各1个数，总共3个
static constexpr int32_t CONST_32 = 32; // 避免出发cacheline 128 / 4 = 32
static constexpr int32_t CONST_64 = 64; // N方向固定成64
static constexpr int32_t CONST_96 = 96; // loss weight smooth reduce后的结果ub大小，3*8*4=96
static constexpr float MIN_FP32 = -3.402823466e+38;

constexpr static CastTrait castB32ToB16 = {AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::NO_SAT,
                                           AscendC::Reg::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};
constexpr static CastTrait castB16ToB32 = {AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::UNKNOWN,
                                           AscendC::Reg::MaskMergeMode::ZEROING, AscendC::RoundMode::UNKNOWN};

template <typename T1, typename T2, uint64_t reduction, uint64_t isWeight, uint64_t labelS, uint64_t ignorex>
class CrossEntropyLossBigC {
public:
    __aicore__ inline CrossEntropyLossBigC(){};
    __aicore__ inline void Init(GM_ADDR input, GM_ADDR target, GM_ADDR weight, GM_ADDR loss, GM_ADDR logProb,
                                GM_ADDR zloss, GM_ADDR lseForZloss, GM_ADDR workspace,
                                const CrossEntropyLossRegBaseTilingData* __restrict tilingData, TPipe* pipe);
    __aicore__ inline void Process();

private:
    __aicore__ inline void ComputeSubLast(LocalTensor<T1>& inputUB, LocalTensor<float>& tmpUb,
                                          LocalTensor<float>& maxUb, LocalTensor<float>& cacheUb, int32_t onceC);
    __aicore__ inline void GatherLoss(int32_t j, int32_t kk, int32_t onceC, LocalTensor<float>& yLocal,
                                      LocalTensor<T2>& targetUb);
    __aicore__ inline void ComputeMul(int32_t nSize, LocalTensor<T2>& targetUb, LocalTensor<float>& lossUb);
    __aicore__ inline void DataCopyTarget(int32_t nOnceCore, int64_t nOffset, LocalTensor<T2>& targetUb);
    __aicore__ inline void DataCopyInputx(int32_t onceC, int64_t offset, LocalTensor<T1>& inputUB);
    __aicore__ inline void DataCopyWeight(int32_t onceC, int64_t offset, LocalTensor<float>& inputUB);
    __aicore__ inline void ComputeReduceTail(int64_t nOffset, int32_t j, LocalTensor<float>& maxUb,
                                             LocalTensor<float>& tmpUb, LocalTensor<float>& sumUb);
    __aicore__ inline void ComputeReduceAfter(int64_t nOffset, int32_t j, LocalTensor<float>& maxUb,
                                              LocalTensor<float>& tmpUb, LocalTensor<float>& sumUb);
    __aicore__ inline void DataCopyOut1(int32_t onceC, int64_t offset, LocalTensor<T1>& yLocal);
    __aicore__ inline void ComputeSubAndLoss(int64_t nOffset, int32_t j, LocalTensor<float>& maxUb,
                                             LocalTensor<float>& tmpUb, LocalTensor<T2>& targetUb);
    __aicore__ inline void DataCopyOut0(int32_t nOnceCore, int64_t nOffset, LocalTensor<T1>& lossUbB16);
    __aicore__ inline void ComputeReduceN(LocalTensor<float>& lossUb, int32_t nOnce);
    __aicore__ inline void DataCopyWorkspace(int32_t offset);
    __aicore__ inline void ReductionSum(LocalTensor<float>& cleanUb, LocalTensor<T1>& cleanUbB16);
    __aicore__ inline void ReductionMean(LocalTensor<float>& cleanUb, LocalTensor<T1>& cleanUbB16);
    __aicore__ inline void ComputeMulAfterSum(LocalTensor<float>& cleanUb, LocalTensor<T1>& cleanUbB16);
    __aicore__ inline void ComputeNLast(LocalTensor<float>& tmpUb);
    __aicore__ inline void ComputeSubSmooth(LocalTensor<T1>& inputUB, LocalTensor<float>& tmpUb,
                                            LocalTensor<float>& weightUb, LocalTensor<float>& outUb, int32_t onceC);
    __aicore__ inline void ComputeEfSoftmaxTail(int64_t nOffset, int32_t j, LocalTensor<float>& tmpUb,
                                                LocalTensor<float>& tmpUb1, LocalTensor<T2>& targetUb);
    __aicore__ inline void ComputeEfSoftmaxAfter(int64_t nOffset, int32_t j, LocalTensor<float>& maxUb,
                                                 LocalTensor<float>& tmpUb, LocalTensor<T2>& targetUb);
    __aicore__ inline void ComputeMulAdd(LocalTensor<float>& lossUb, LocalTensor<float>& smoothUb,
                                         LocalTensor<T1>& lossUbT1, int32_t nOnceCore);
    __aicore__ inline void ParserTilingData();
    __aicore__ inline void ComputeMax(int64_t nOffset, int32_t j, LocalTensor<float>& maxUb);
    __aicore__ inline void ComputeSoftAndSmooth(int64_t nOffset, int32_t j, LocalTensor<float>& maxUb,
                                                LocalTensor<float>& tmpUb, LocalTensor<T2>& targetUb);
    // labelS==0 两遍式路径：pass1 在线融合 max+sumexp（逐块 m_k/s_k 缩放），pass2 输出 logProb，行批后单次标量段 gather
    __aicore__ inline void ComputeOnlineMaxSum(int64_t nOffset, int32_t j, LocalTensor<float>& maxUb,
                                               LocalTensor<float>& tmpUb, LocalTensor<float>& sumUb);
    __aicore__ inline void ComputeLseEpilogue(int32_t j, LocalTensor<float>& maxUb);
    __aicore__ inline void ComputeLogProbOut(int64_t nOffset, int32_t j, LocalTensor<float>& maxUb);
    __aicore__ inline void GatherLossBatch(int32_t nOnceCore, int64_t nOffset, LocalTensor<T2>& targetUb);
    // labelS==0 行段 UB 驻留 v2：16KB 粒度滚动填充（行间预取）、chunk 寄存器折页统计、原地输出
    __aicore__ inline void FillResidentBlocks(int64_t rowBase, int32_t firstBlock, int32_t numBlocks);
    __aicore__ inline void EmitResidentFillQuota(int64_t nextRowBase, int32_t quota);
    __aicore__ inline void ChunkFoldStats(LocalTensor<T1>& xUb, int32_t off, int32_t elems, int32_t slot);
    __aicore__ inline void MergeChunkStats(int32_t count, LocalTensor<float>& maxUb);
    __aicore__ inline void ComputeLogProbChunk(LocalTensor<T1>& xUb, int32_t srcOff, int32_t elems, int32_t dstOff,
                                               LocalTensor<T1>& yUb, LocalTensor<float>& maxUb);
    __aicore__ inline int32_t TmpUbElems() const;
    __aicore__ inline int32_t ResidentCapElems() const;
    __aicore__ inline int32_t ResidentElems() const;
    __aicore__ inline int32_t StreamChunkElems() const;

private:
    GlobalTensor<T1> inputGm_;
    GlobalTensor<T2> targetGm_;
    GlobalTensor<float> weightGm_;
    GlobalTensor<T1> lossGm_;
    GlobalTensor<T1> logProbGm_;
    GlobalTensor<float> workspaceGm_;
    TPipe* pipe_;
    const CrossEntropyLossRegBaseTilingData* tilingData_;
    constexpr static int32_t bufferNum = 2;
    TQue<QuePosition::VECIN, 1> inputQueue_;
    TQue<QuePosition::VECIN, 1> targetInQueue_;
    TQue<QuePosition::VECIN, 1> weightQueue_;
    TQue<QuePosition::VECOUT, 1> outQueue_;

    TBuf<QuePosition::VECCALC> tmpUb_;  // tmpub 二分累加时需要
    TBuf<QuePosition::VECCALC> tmpUb1_; // smooth场景下需要多一块ub
    TBuf<QuePosition::VECCALC> maxUb_;
    TBuf<QuePosition::VECCALC> sumUb_;
    TBuf<QuePosition::VECCALC> cacheUb_; // 做二分累加缓存更新时需要
    TBuf<QuePosition::VECCALC> lossUb_;
    TBuf<QuePosition::VECCALC> smoothUb_;
    TBuf<QuePosition::VECCALC> clearUb_;
    TBuf<QuePosition::VECCALC> weightUb_; // 此ub存放weight gather后的结果
    // labelS==0 行段 UB 驻留预算：950:0018 reported 253,952B 保守口径（0209 分配器上界 262,144B 不用于放宽），
    // 预算内 = inputQueue 2×STREAM_CHUNK_BYTES + tmpUb(ComputeNLast 口径 realCoreNum*3*32B) + 小缓冲预留
    // + 驻留前缀（RES，512B 对齐下取整）。推导只读 tiling 的 realCoreNum_ 与 sizeof(T1)，无 SKU/型号判断。
    static constexpr int32_t UB_BUDGET_BYTES = 253952;
    static constexpr int32_t STREAM_CHUNK_BYTES = 16384;
    static constexpr int32_t SMALL_BUF_RESERVE_BYTES = 4096;
    static constexpr int32_t RES_ALIGN_BYTES = 512;
    static constexpr int32_t MAX_STAT_CHUNKS = VF_LEN_B32; // 折页统计槽数 = 行末合并批上限（64 对/批）
    static constexpr int32_t FILL_GROUP_BLOCKS = 4;        // 驻留填充事件组粒度（RES 上界 14 块 → 4 组）
    static constexpr int32_t FILL_EVT_NUM = 4;
    TBuf<QuePosition::VECCALC> residentUb_;   // labelS==0 驻留前缀（贯穿 pass1 统计与 pass2 原地输出）
    TBuf<QuePosition::VECCALC> chunkStatsUb_; // labelS==0 折页统计槽：m[0..MAX-1] + s[MAX..2*MAX-1]
    int64_t residentIssuedRowBase_ = -1; // 驻留填充状态所属行基址（-1=无；!=rowBase 表示需由 pass1 补发）
    int32_t residentIssuedBlocks_ = 0;   // 已发出的驻留填充块数（针对 residentIssuedRowBase_）
    int32_t batchRows_ = 0;              // 本批行数（行间预取上界，Process 行循环内写入）
    event_t fillEvt_[FILL_EVT_NUM];      // 驻留填充组 MTE2->V 事件（每 FILL_GROUP_BLOCKS 块一组）
    event_t streamReuseEvt_[2];          // 流区 buffer 复用 MTE3->MTE2 事件（原地输出，行内 chunk 奇偶乒乓）
    int32_t c_ = 0;
    int32_t blockIdx_ = 0;
    int32_t nLoopNum_ = 0;
    int32_t nOnceCore_ = 0;
    int32_t nOnceCoreTail_ = 0;
    int32_t cLoopTimes_ = 0;
    int32_t cTail_ = 0;
    int32_t onceC_ = 0;
    int64_t nOffsetStart_ = 0;
    int32_t kTimesTail_ = 0;
    int32_t kTimes_ = 0;
    int32_t realCoreNum_ = 0;
    T2 ignoreData_ = 0;
    int32_t cacheStart_ = 0;
    float label1_ = 0.0f; // 1-labelsmoothing
    float labelc_ = 0.0f; // labelsmoothing/c

    DataCopyPadExtParams<T1> padParams_{false, 0, 0, 0};
    DataCopyPadExtParams<float> padParamsF_{false, 0, 0, 0};
    DataCopyExtParams copyParams{1, 32, 0, 0, 0};
};

template <typename T1, typename T2, uint64_t reduction, uint64_t isWeight, uint64_t labelS, uint64_t ignorex>
__aicore__ inline void CrossEntropyLossBigC<T1, T2, reduction, isWeight, labelS, ignorex>::ParserTilingData()
{
    c_ = tilingData_->C;
    if (blockIdx_ < tilingData_->frontCoreNum) {
        nLoopNum_ = tilingData_->nLoopTimesB;
        nOnceCoreTail_ = tilingData_->nTailNumB;
        nOnceCore_ = tilingData_->onceNSize;
        nOffsetStart_ = blockIdx_ * (tilingData_->frontCoreNSize + 1);
    } else {
        nLoopNum_ = tilingData_->nLoopTimesT;
        nOnceCoreTail_ = tilingData_->nTailNumT;
        nOnceCore_ = tilingData_->onceNSizeT;
        nOffsetStart_ = blockIdx_ * tilingData_->frontCoreNSize + tilingData_->frontCoreNum;
    }
    cLoopTimes_ = tilingData_->cLoopTimes;
    cTail_ = tilingData_->cOnceNumTail;
    onceC_ = tilingData_->cOnceNum;
    kTimesTail_ = tilingData_->kTimesTail;
    kTimes_ = tilingData_->kTimes;
    realCoreNum_ = tilingData_->realCoreNum;
    ignoreData_ = tilingData_->ignoreIndex;
    cacheStart_ = tilingData_->cacheStart;
    label1_ = tilingData_->labelSmooth1;
    labelc_ = tilingData_->labelSmoothC;
}

template <typename T1, typename T2, uint64_t reduction, uint64_t isWeight, uint64_t labelS, uint64_t ignorex>
__aicore__ inline void CrossEntropyLossBigC<T1, T2, reduction, isWeight, labelS, ignorex>::Init(
    GM_ADDR input, GM_ADDR target, GM_ADDR weight, GM_ADDR loss, GM_ADDR logProb, GM_ADDR zloss, GM_ADDR lseForZloss,
    GM_ADDR workspace, const CrossEntropyLossRegBaseTilingData* __restrict tilingData, TPipe* pipe)
{
    blockIdx_ = GetBlockIdx();
    pipe_ = pipe;
    tilingData_ = tilingData;
    inputGm_.SetGlobalBuffer((__gm__ T1*)input);
    targetGm_.SetGlobalBuffer((__gm__ T2*)target);
    if constexpr (isWeight == 1) {
        weightGm_.SetGlobalBuffer((__gm__ float*)weight);
    }
    lossGm_.SetGlobalBuffer((__gm__ T1*)loss);
    logProbGm_.SetGlobalBuffer((__gm__ T1*)logProb);
    ParserTilingData();
    // labelS==0 行段 UB 驻留 v2 布局：流区 inputQueue 2×16KB（队列深度 2，950:0019 深度不占 UB）、无 outQueue
    //（原地输出把 32KB 还给驻留区）、tmpUb 仅保留 ComputeNLast 需求、驻留前缀 RES 与折页统计槽；
    // labelS!=0 实例化保持原 onceC_ 尺寸路径逐字不变。
    if constexpr (labelS == 0) {
        pipe_->InitBuffer(inputQueue_, bufferNum, STREAM_CHUNK_BYTES);
        pipe_->InitBuffer(residentUb_, ResidentCapElems() * sizeof(T1));
        pipe_->InitBuffer(chunkStatsUb_, 2 * MAX_STAT_CHUNKS * sizeof(float));
        for (int32_t e = 0; e < FILL_EVT_NUM; e++) {
            fillEvt_[e] = static_cast<event_t>(GetTPipePtr()->AllocEventID<HardEvent::MTE2_V>());
        }
        streamReuseEvt_[0] = static_cast<event_t>(GetTPipePtr()->AllocEventID<HardEvent::MTE3_MTE2>());
        streamReuseEvt_[1] = static_cast<event_t>(GetTPipePtr()->AllocEventID<HardEvent::MTE3_MTE2>());
    } else {
        pipe_->InitBuffer(inputQueue_, bufferNum, onceC_ * sizeof(T1));
        pipe_->InitBuffer(outQueue_, 1, onceC_ * sizeof(float));
    }
    pipe_->InitBuffer(targetInQueue_, 1, CONST_64 * sizeof(T2));
    if constexpr (isWeight == 1 && labelS != 0) {
        pipe_->InitBuffer(weightQueue_, 1, onceC_ * sizeof(float));
    }
    if constexpr ((isWeight == 1) || (reduction == 1 && isWeight == 0)) {
        pipe_->InitBuffer(weightUb_, CONST_64 * sizeof(float));
    }
    pipe_->InitBuffer(maxUb_, ONE_BLOCK_SIZE);
    if constexpr (labelS == 0) {
        pipe_->InitBuffer(tmpUb_, TmpUbElems() * sizeof(float)); // 仅 ComputeNLast + 折页尾段/合并 scratch
    } else {
        pipe_->InitBuffer(tmpUb_, onceC_ * sizeof(float));
    }
    pipe_->InitBuffer(sumUb_, ONE_BLOCK_SIZE);
    pipe_->InitBuffer(cacheUb_, (cacheStart_ + 1) * ONE_BLOCK_NUM_B32 * sizeof(float));
    pipe_->InitBuffer(lossUb_, CONST_64 * sizeof(float));
    if constexpr (labelS != 0) {
        pipe_->InitBuffer(smoothUb_, CONST_64 * sizeof(float));
        pipe_->InitBuffer(tmpUb1_, onceC_ * sizeof(float));
    }
    if constexpr (reduction != 0) {
        workspaceGm_.SetGlobalBuffer((__gm__ float*)workspace);
        pipe_->InitBuffer(clearUb_, CONST_96);
    }
}

__aicore__ inline void CleanMaxUb(LocalTensor<float>& maxUb)
{
    auto maxUbAddr = (__ubuf__ float*)maxUb.GetPhyAddr();
    float minValue = MIN_FP32;
    __VEC_SCOPE__
    {
        MaskReg preg = CreateMask<float, MaskPattern::VL8>();
        RegTensor<float> srcReg0;
        AscendC::Reg::Duplicate(srcReg0, minValue);
        AscendC::Reg::StoreAlign(maxUbAddr, srcReg0, preg);
    }
}

__aicore__ inline void VToMte3()
{
    event_t eventIdVToMTE3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
    SetFlag<HardEvent::V_MTE3>(eventIdVToMTE3);
    WaitFlag<HardEvent::V_MTE3>(eventIdVToMTE3);
}

__aicore__ inline void SToV()
{
    event_t eventIdSToV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_V));
    SetFlag<HardEvent::S_V>(eventIdSToV);
    WaitFlag<HardEvent::S_V>(eventIdSToV);
}

__aicore__ inline void Mte2ToV()
{
    event_t eventIdMTE2ToV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
    SetFlag<HardEvent::MTE2_V>(eventIdMTE2ToV);
    WaitFlag<HardEvent::MTE2_V>(eventIdMTE2ToV);
}

__aicore__ inline void VToS()
{
    event_t eventIdVToS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
    SetFlag<HardEvent::V_S>(eventIdVToS);
    WaitFlag<HardEvent::V_S>(eventIdVToS);
}

template <typename T1>
__aicore__ inline void GetRowMax(int32_t onceC, LocalTensor<float>& maxUb, LocalTensor<T1>& inputUb)
{
    auto maxUbAddr = (__ubuf__ float*)maxUb.GetPhyAddr();
    auto inputUbAddr = (__ubuf__ T1*)inputUb.GetPhyAddr();
    int32_t vfLen = platform::GetVRegSize() / sizeof(T1);
    uint16_t repeatTimes1 = onceC / vfLen;
    uint32_t tailNum = onceC % vfLen;
    T1 minValue = MIN_FP32;
    if constexpr (IsSameType<T1, half>::value) {
        minValue = -65504;
    }
    __VEC_SCOPE__
    {
        RegTensor<T1> maxReg;
        RegTensor<T1> maxRegT;
        RegTensor<T1> srcReg;
        RegTensor<T1> srcRegT;
        RegTensor<T1> maxLowReg;
        RegTensor<float> maxLowRegFp32;
        RegTensor<T1> maxHighReg;
        RegTensor<float> maxHighRegFp32;
        RegTensor<float> maxRegFp32;
        RegTensor<float> maxRegLast;
        RegTensor<float> maxUbReg;
        RegTensor<float> maxUbRegLast;
        AscendC::Reg::Duplicate(maxReg, minValue);
        MaskReg preg = CreateMask<T1, MaskPattern::ALL>();
        MaskReg preg2 = CreateMask<float, MaskPattern::ALL>();
        for (uint16_t jj = 0; jj < repeatTimes1; jj++) {
            AddrReg srcOffset = AscendC::Reg::CreateAddrReg<T1>(jj, vfLen);
            AscendC::Reg::LoadAlign(srcReg, inputUbAddr, srcOffset);
            AscendC::Reg::Max(maxReg, srcReg, maxReg, preg);
        }
        MaskReg preg1 = UpdateMask<T1>(tailNum);
        AscendC::Reg::LoadAlign(srcRegT, inputUbAddr + repeatTimes1 * vfLen);
        AscendC::Reg::Max(maxRegT, maxReg, srcRegT, preg1);
        AscendC::Reg::Move<T1, AscendC::Reg::MaskMergeMode::MERGING>(maxReg, maxRegT, preg1);
        if constexpr (sizeof(T1) == sizeof(half)) {
            // 再做reducemax操作，因为bf16不支持vcmax, FP32不用做这个unpack操作
            AscendC::Reg::UnPack<int32_t, int16_t, AscendC::Reg::HighLowPart::LOWEST>((RegTensor<int32_t>&)maxLowReg,
                                                                                      (RegTensor<int16_t>&)maxReg);
            AscendC::Reg::UnPack<int32_t, int16_t, AscendC::Reg::HighLowPart::HIGHEST>((RegTensor<int32_t>&)maxHighReg,
                                                                                       (RegTensor<int16_t>&)maxReg);
            AscendC::Reg::Cast<float, T1, castB16ToB32>(maxLowRegFp32, maxLowReg, preg2);
            AscendC::Reg::Cast<float, T1, castB16ToB32>(maxHighRegFp32, maxHighReg, preg2);
            AscendC::Reg::Max(maxRegFp32, maxLowRegFp32, maxHighRegFp32, preg2);
            AscendC::Reg::Reduce<AscendC::Reg::ReduceType::MAX>(maxRegLast, maxRegFp32, preg2);
        } else {
            AscendC::Reg::Reduce<AscendC::Reg::ReduceType::MAX>((RegTensor<T1>&)maxRegLast, maxReg, preg);
        }
        // 再和上一次max做比较
        AscendC::Reg::LoadAlign(maxUbReg, maxUbAddr);
        AscendC::Reg::Max(maxUbRegLast, maxRegLast, maxUbReg, preg2);
        MaskReg maskOne = CreateMask<float, MaskPattern::VL1>();
        AscendC::Reg::StoreAlign(maxUbAddr, maxUbRegLast, maskOne);
    }
}

template <typename T1>
__aicore__ inline void ComputeSubExp(LocalTensor<T1>& x1Local, LocalTensor<float>& maxUb, LocalTensor<float>& tmpUb,
                                     int32_t onceC)
{
    auto maxUbAddr = (__ubuf__ float*)maxUb.GetPhyAddr();
    auto inputUbAddr = (__ubuf__ T1*)x1Local.GetPhyAddr();
    auto tmpUbAddr = (__ubuf__ float*)tmpUb.GetPhyAddr();
    int32_t vfLenB32 = VF_LEN_B32;
    uint16_t repeatTimes = CeilDivision(onceC, vfLenB32);
    uint32_t num = onceC;
    __VEC_SCOPE__
    {
        MaskReg preg;
        MaskReg preg1;
        MaskReg preg2;
        RegTensor<T1> vreg0;
        RegTensor<float> srcRegfp32;
        RegTensor<float> maxReg;
        RegTensor<float> subReg;
        RegTensor<float> expReg;
        AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(maxReg, maxUbAddr);
        for (uint16_t jj = 0; jj < repeatTimes; jj++) {
            preg = UpdateMask<float>(num);
            AddrReg srcOffset = AscendC::Reg::CreateAddrReg<T1>(jj, vfLenB32);
            AddrReg outOffset = AscendC::Reg::CreateAddrReg<float>(jj, vfLenB32);
            if constexpr (sizeof(T1) == 2) {
                AscendC::Reg::LoadAlign<T1, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(vreg0, inputUbAddr, srcOffset);
                AscendC::Reg::Cast<float, T1, castB16ToB32>(srcRegfp32, vreg0, preg);
            } else {
                AscendC::Reg::LoadAlign((RegTensor<T1>&)srcRegfp32, inputUbAddr, srcOffset);
            }
            AscendC::Reg::Sub(subReg, srcRegfp32, maxReg, preg);
            AscendC::Reg::Exp(expReg, subReg, preg);
            AscendC::Reg::StoreAlign(tmpUbAddr, expReg, outOffset, preg);
        }
    }
}

template <typename T1>
__aicore__ inline void ComputeSubExpTail(LocalTensor<T1>& x1Local, LocalTensor<float>& maxUb, LocalTensor<float>& tmpUb,
                                         int32_t onceC, int32_t alignC)
{
    auto maxUbAddr = (__ubuf__ float*)maxUb.GetPhyAddr();
    auto inputUbAddr = (__ubuf__ T1*)x1Local.GetPhyAddr();
    auto tmpUbAddr = (__ubuf__ float*)tmpUb.GetPhyAddr();
    int32_t vfLenB32 = VF_LEN_B32;
    uint16_t repeatTimes = onceC / vfLenB32;
    uint32_t tailNumAlign = alignC - repeatTimes * vfLenB32;
    uint32_t tailNum = onceC % vfLenB32;
    uint32_t num = onceC;
    __VEC_SCOPE__
    {
        MaskReg preg = UpdateMask<float>(tailNum);
        MaskReg preg1 = UpdateMask<float>(tailNumAlign);
        RegTensor<T1> vreg0;
        RegTensor<float> srcRegfp32;
        RegTensor<float> maxReg;
        RegTensor<float> subReg;
        RegTensor<float> expReg;
        MaskReg copyOutReg = CreateMask<float, MaskPattern::ALL>();
        AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(maxReg, maxUbAddr);
        for (uint16_t jj = 0; jj < repeatTimes; jj++) {
            AddrReg srcOffset = AscendC::Reg::CreateAddrReg<T1>(jj, vfLenB32);
            AddrReg outOffset = AscendC::Reg::CreateAddrReg<float>(jj, vfLenB32);
            if constexpr (sizeof(T1) == 2) {
                AscendC::Reg::LoadAlign<T1, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(vreg0, inputUbAddr, srcOffset);
                AscendC::Reg::Cast<float, T1, castB16ToB32>(srcRegfp32, vreg0, copyOutReg);
            } else {
                AscendC::Reg::LoadAlign((RegTensor<T1>&)srcRegfp32, inputUbAddr, srcOffset);
            }
            AscendC::Reg::Sub(subReg, srcRegfp32, maxReg, copyOutReg);
            AscendC::Reg::Exp(expReg, subReg, copyOutReg);
            AscendC::Reg::StoreAlign(tmpUbAddr, expReg, outOffset, copyOutReg);
        }
        if constexpr (sizeof(T1) == 2) {
            AscendC::Reg::LoadAlign<T1, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(vreg0,
                                                                                 inputUbAddr + repeatTimes * vfLenB32);
            AscendC::Reg::Cast<float, T1, castB16ToB32>(srcRegfp32, vreg0, preg);
        } else {
            AscendC::Reg::LoadAlign((RegTensor<T1>&)srcRegfp32, inputUbAddr + repeatTimes * vfLenB32);
        }

        AscendC::Reg::Sub(subReg, srcRegfp32, maxReg, preg);
        AscendC::Reg::Exp(expReg, subReg, preg);
        AscendC::Reg::StoreAlign(tmpUbAddr + repeatTimes * vfLenB32, expReg, preg1);
    }
}

__aicore__ inline void FoldAddVF(LocalTensor<float>& tmpUb, LocalTensor<float>& tmpUb1, int32_t tailC)
{
    auto tmpUbAddr = (__ubuf__ float*)tmpUb.GetPhyAddr();
    auto tmpUb1Addr = (__ubuf__ float*)tmpUb1.GetPhyAddr();
    int32_t vfLenB32 = VF_LEN_B32;
    uint16_t repeatTimes = CeilDivision(tailC, vfLenB32);
    uint32_t num = tailC;
    __VEC_SCOPE__
    {
        MaskReg preg;
        MaskReg preg1;
        MaskReg preg2;
        RegTensor<float> vreg0;
        RegTensor<float> vreg1;
        RegTensor<float> addReg;
        RegTensor<float> subReg;
        RegTensor<float> expReg;
        for (uint16_t jj = 0; jj < repeatTimes; jj++) {
            preg = UpdateMask<float>(num);
            AddrReg srcOffset = AscendC::Reg::CreateAddrReg<float>(jj, vfLenB32);
            AscendC::Reg::LoadAlign(vreg0, tmpUbAddr, srcOffset);
            AscendC::Reg::LoadAlign(vreg1, tmpUb1Addr, srcOffset);
            AscendC::Reg::Add(addReg, vreg0, vreg1, preg);
            AscendC::Reg::StoreAlign(tmpUbAddr, addReg, srcOffset, preg);
        }
    }
}

__aicore__ inline void UpdateCache(LocalTensor<float>& srcUb, LocalTensor<float>& dstUb, int32_t index)
{
    const int64_t cacheID = ScalarGetCountOfValue<1>(index ^ (index + 1)) - 1;
    int32_t stride = ONE_BLOCK_NUM_B32;
    auto dstUbAddr = (__ubuf__ float*)dstUb.GetPhyAddr();
    auto cahUbAddr = (__ubuf__ float*)dstUb.GetPhyAddr() + cacheID * stride;
    auto srcUbAddr = (__ubuf__ float*)srcUb.GetPhyAddr();

    const uint16_t innerLoopTimes = static_cast<uint16_t>(cacheID);

    __VEC_SCOPE__
    {
        RegTensor<float> aReg, bReg;
        MaskReg pMask = CreateMask<float, MaskPattern::VL1>();
        AscendC::Reg::LoadAlign(aReg, srcUbAddr);
        for (uint16_t j = 0; j < innerLoopTimes; ++j) {
            AddrReg srcOffsetJ = AscendC::Reg::CreateAddrReg<float>(j, stride);
            AscendC::Reg::LoadAlign(bReg, dstUbAddr, srcOffsetJ);
            AscendC::Reg::Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(aReg, aReg, bReg, pMask);
        }
        AscendC::Reg::StoreAlign(cahUbAddr, aReg, pMask);
    }
}

template <typename T1, typename T2, uint64_t reduction, uint64_t isWeight, uint64_t labelS, uint64_t ignorex>
__aicore__ inline void CrossEntropyLossBigC<T1, T2, reduction, isWeight, labelS, ignorex>::ComputeSubLast(
    LocalTensor<T1>& inputUB, LocalTensor<float>& tmpUb, LocalTensor<float>& maxUb, LocalTensor<float>& cacheUb,
    int32_t onceC)
{
    int32_t vfLenB32 = VF_LEN_B32;
    uint16_t repeatTimes = CeilDivision(onceC, vfLenB32);
    uint32_t sreg = onceC;
    auto xMaxPtr = (__ubuf__ float*)maxUb.GetPhyAddr();
    auto xSumPtr = (__ubuf__ float*)cacheUb.GetPhyAddr() + cacheStart_ * ONE_BLOCK_NUM_B32;
    auto srcUbAddr = (__ubuf__ T1*)inputUB.GetPhyAddr();
    auto yAddr = (__ubuf__ float*)tmpUb.GetPhyAddr();
    __VEC_SCOPE__
    {
        RegTensor<float> maxReg, sumReg, logReg, srcRegFp32, subMaxReg, dstReg;
        RegTensor<T1> srcReg, dstRegB16;
        MaskReg maskAll = Reg::CreateMask<float, MaskPattern::ALL>();
        AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(maxReg, xMaxPtr);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(sumReg, xSumPtr);
        AscendC::Reg::Log(logReg, sumReg, maskAll);
        MaskReg pMask;
        for (uint16_t j = 0; j < repeatTimes; ++j) {
            pMask = UpdateMask<float>(sreg);
            AddrReg srcOffsetJ = AscendC::Reg::CreateAddrReg<T1>(j, vfLenB32);
            AddrReg srcOffsety = AscendC::Reg::CreateAddrReg<float>(j, vfLenB32);
            if constexpr (sizeof(T1) == 2) {
                AscendC::Reg::LoadAlign<T1, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(srcReg, srcUbAddr, srcOffsetJ);
                AscendC::Reg::Cast<float, T1, castB16ToB32>(srcRegFp32, srcReg, pMask);
            } else {
                AscendC::Reg::LoadAlign((RegTensor<T1>&)srcRegFp32, srcUbAddr, srcOffsetJ);
            }
            AscendC::Reg::Sub(subMaxReg, srcRegFp32, maxReg, pMask);
            AscendC::Reg::Sub(dstReg, subMaxReg, logReg, pMask);
            AscendC::Reg::StoreAlign(yAddr, dstReg, srcOffsety, pMask);
        }
    }
}

template <typename T1, typename T2, uint64_t reduction, uint64_t isWeight, uint64_t labelS, uint64_t ignorex>
__aicore__ inline void CrossEntropyLossBigC<T1, T2, reduction, isWeight, labelS, ignorex>::GatherLoss(
    int32_t j, int32_t kk, int32_t onceC, LocalTensor<float>& yLocal, LocalTensor<T2>& targetUb)
{
    LocalTensor<float> lossUb = lossUb_.Get<float>();
    VToS();
    T2 index = targetUb.GetValue(j);
    ASSERT((0 <= index && index < c_) && "Target is not in [0, C)");
    if constexpr (isWeight == 1) {
        LocalTensor<float> weightUb = weightUb_.Get<float>();
        float weightValue = weightGm_.GetValue(index);
        if (index == ignoreData_) {
            weightValue = 0.0f;
        }
        weightUb.SetValue(j, weightValue); // weight Gather的结果
    }
    if constexpr (reduction == 1 && isWeight == 0) {
        float weightValue = 1.0f;
        LocalTensor<float> weightUb = weightUb_.Get<float>();
        if (index == ignoreData_) {
            weightValue = 0.0f;
        }
        weightUb.SetValue(j, weightValue);
    }
    if (index >= onceC_ * kk && index < onceC_ * kk + onceC) {
        float cValue = yLocal.GetValue(index - onceC_ * kk);
        lossUb.SetValue(j, cValue);
    }
    SToV();
}

template <typename T1, typename T2, uint64_t reduction, uint64_t isWeight, uint64_t labelS, uint64_t ignorex>
__aicore__ inline void CrossEntropyLossBigC<T1, T2, reduction, isWeight, labelS, ignorex>::ComputeMul(
    int32_t nSize, LocalTensor<T2>& targetUb, LocalTensor<float>& lossUb)
{
    auto targetUbAddr = (__ubuf__ T2*)targetUb.GetPhyAddr();
    auto lossOutUbAddr = (__ubuf__ float*)lossUb.GetPhyAddr();
    auto smoothUbAddr = lossOutUbAddr;
    if constexpr (labelS != 0) {
        LocalTensor<float> smoothUb = smoothUb_.Get<float>();
        smoothUbAddr = (__ubuf__ float*)smoothUb.GetPhyAddr();
    }
    auto weightInUbAddr = lossOutUbAddr;
    if constexpr (isWeight == 1) {
        LocalTensor<float> weightUb = weightUb_.Get<float>();
        weightInUbAddr = (__ubuf__ float*)weightUb.GetPhyAddr();
    }
    auto lossOutUbAddrB16 = (__ubuf__ T1*)lossUb.GetPhyAddr();
    uint32_t nSize2 = nSize;
    int32_t vfLen = platform::GetVRegSize() / sizeof(int64_t);
    if constexpr (sizeof(T2) == sizeof(float) || ignorex == 0) {
        vfLen = VF_LEN_B32;
    }
    T2 ignoreData = ignoreData_;
    uint16_t repeatTimes1 = CeilDivision(nSize, vfLen);
    __VEC_SCOPE__
    {
        MaskReg dstMask, dstMask1, preg1;
        RegTensor<T2> targetReg;
        RegTensor<float> srcReg0;
        MaskReg ignoreMaskReg;
        RegTensor<float> lossMulReg;
        RegTensor<float> smoothMulReg;
        RegTensor<float> weightReg0;
        RegTensor<float> lossMulReg1;
        RegTensor<float> lossMulRegS1;
        RegTensor<T1> lossMulRegB16;
        RegTensor<float> lossReg0;
        RegTensor<float> smoothReg0;
        RegTensor<float> weightReg;
        MaskReg preg = CreateMask<float, MaskPattern::ALL>();
        if constexpr (sizeof(T2) == sizeof(int64_t) && ignorex == 1) {
            preg = CreateMask<float, MaskPattern::VL32>();
        }
        if constexpr (ignorex == 1) {
            AscendC::Reg::Duplicate(srcReg0, 0.0f);
        }
        for (uint16_t j = 0; j < repeatTimes1; j++) {
            AddrReg srcOffset = AscendC::Reg::CreateAddrReg<float>(j, vfLen);
            AscendC::Reg::LoadAlign(lossReg0, lossOutUbAddr, srcOffset);
            AscendC::Reg::Muls(lossMulReg, lossReg0, -1.0f, preg);
            if constexpr (isWeight == 1) {
                AscendC::Reg::LoadAlign(weightReg0, weightInUbAddr, srcOffset);
                AscendC::Reg::Mul(lossMulReg, lossMulReg, weightReg0, preg);
            }
            if constexpr (labelS != 0) {
                AscendC::Reg::LoadAlign(smoothReg0, smoothUbAddr, srcOffset);
                AscendC::Reg::Muls(smoothMulReg, smoothReg0, -1.0f, preg);
            }
            if constexpr (ignorex == 1) {
                preg1 = UpdateMask<T2>(nSize2);
                AddrReg maskOffset = AscendC::Reg::CreateAddrReg<T2>(j, vfLen);
                AscendC::Reg::LoadAlign(targetReg, targetUbAddr, maskOffset);
                AscendC::Reg::Compares<T2, CMPMODE::NE>(dstMask, targetReg, ignoreData, preg1);
                if constexpr (sizeof(T2) == sizeof(int64_t)) {
                    AscendC::Reg::Pack(dstMask1, dstMask);
                    AscendC::Reg::Select(lossMulReg1, lossMulReg, srcReg0, dstMask1);
                    if constexpr (labelS != 0) {
                        AscendC::Reg::Select(lossMulRegS1, smoothMulReg, srcReg0, dstMask1);
                    }
                } else {
                    AscendC::Reg::Select(lossMulReg1, lossMulReg, srcReg0, dstMask);
                    if constexpr (labelS != 0) {
                        AscendC::Reg::Select(lossMulRegS1, smoothMulReg, srcReg0, dstMask);
                    }
                }
                if constexpr (sizeof(T1) == sizeof(half) && reduction == 0 && labelS == 0) {
                    AddrReg outOffset = AscendC::Reg::CreateAddrReg<T1>(j, vfLen);
                    AscendC::Reg::Cast<T1, float, castB32ToB16>(lossMulRegB16, lossMulReg1, preg);
                    AscendC::Reg::StoreAlign<T1, StoreDist::DIST_PACK_B32>(lossOutUbAddrB16, lossMulRegB16, outOffset,
                                                                           preg);
                } else {
                    AscendC::Reg::StoreAlign(lossOutUbAddr, lossMulReg1, srcOffset, preg);
                    if constexpr (labelS != 0) {
                        AscendC::Reg::StoreAlign(smoothUbAddr, lossMulRegS1, srcOffset, preg);
                    }
                }
            } else {
                if constexpr (sizeof(T1) == sizeof(half) && reduction == 0 && labelS == 0) {
                    AddrReg outOffset = AscendC::Reg::CreateAddrReg<T1>(j, vfLen);
                    AscendC::Reg::Cast<T1, float, castB32ToB16>(lossMulRegB16, lossMulReg, preg);
                    AscendC::Reg::StoreAlign<T1, StoreDist::DIST_PACK_B32>(lossOutUbAddrB16, lossMulRegB16, outOffset,
                                                                           preg);
                } else {
                    AscendC::Reg::StoreAlign(lossOutUbAddr, lossMulReg, srcOffset, preg);
                    if constexpr (labelS != 0) {
                        AscendC::Reg::StoreAlign(smoothUbAddr, smoothMulReg, srcOffset, preg);
                    }
                }
            }
        }
    }
}

template <typename T1, typename T2, uint64_t reduction, uint64_t isWeight, uint64_t labelS, uint64_t ignorex>
__aicore__ inline void CrossEntropyLossBigC<T1, T2, reduction, isWeight, labelS, ignorex>::DataCopyTarget(
    int32_t nOnceCore, int64_t nOffset, LocalTensor<T2>& targetUb)
{
    copyParams.blockLen = nOnceCore * sizeof(T2);
    DataCopyPadExtParams<T2> padParams1{false, 0, 0, 0};
    AscendC::DataCopyPad(targetUb, targetGm_[nOffset], copyParams, padParams1);
}

template <typename T1, typename T2, uint64_t reduction, uint64_t isWeight, uint64_t labelS, uint64_t ignorex>
__aicore__ inline void CrossEntropyLossBigC<T1, T2, reduction, isWeight, labelS, ignorex>::DataCopyInputx(
    int32_t onceC, int64_t offset, LocalTensor<T1>& inputUB)
{
    copyParams.blockLen = onceC * sizeof(T1);
    AscendC::DataCopyPad(inputUB, inputGm_[offset], copyParams, padParams_);
}
template <typename T1, typename T2, uint64_t reduction, uint64_t isWeight, uint64_t labelS, uint64_t ignorex>
__aicore__ inline void CrossEntropyLossBigC<T1, T2, reduction, isWeight, labelS, ignorex>::DataCopyWeight(
    int32_t onceC, int64_t offset, LocalTensor<float>& inputUB)
{
    copyParams.blockLen = onceC * sizeof(float);
    AscendC::DataCopyPad(inputUB, weightGm_[offset], copyParams, padParamsF_);
}

template <typename T1, typename T2, uint64_t reduction, uint64_t isWeight, uint64_t labelS, uint64_t ignorex>
__aicore__ inline void CrossEntropyLossBigC<T1, T2, reduction, isWeight, labelS, ignorex>::ComputeReduceTail(
    int64_t nOffset, int32_t j, LocalTensor<float>& maxUb, LocalTensor<float>& tmpUb, LocalTensor<float>& sumUb)
{
    LocalTensor<float> cacheUb = cacheUb_.Get<float>();
    for (int32_t ll = 0; ll < kTimesTail_; ++ll) { // 需要首尾块相加的地方
        int64_t offset = (nOffset + j) * c_ + ll * onceC_;
        int64_t offset1 = offset + kTimes_ * onceC_;
        int32_t tailC = (ll == (kTimesTail_ - 1) && cTail_ > 0) ? cTail_ : onceC_;
        LocalTensor<T1> x1Local = inputQueue_.AllocTensor<T1>();
        DataCopyInputx(onceC_, offset, x1Local);
        inputQueue_.EnQue<T1>(x1Local);
        x1Local = inputQueue_.DeQue<T1>();
        ComputeSubExp<T1>(x1Local, maxUb, tmpUb, onceC_);
        inputQueue_.FreeTensor(x1Local);

        // 加尾块部分
        LocalTensor<T1> x2Local = inputQueue_.AllocTensor<T1>();
        LocalTensor<float> tmpUb1 = outQueue_.AllocTensor<float>();
        DataCopyInputx(tailC, offset1, x2Local);

        inputQueue_.EnQue<T1>(x2Local);
        x2Local = inputQueue_.DeQue<T1>();
        ComputeSubExp<T1>(x2Local, maxUb, tmpUb1, tailC);
        FoldAddVF(tmpUb, tmpUb1, tailC); // ub做累加 结果放在tmpUb
        inputQueue_.FreeTensor(x2Local);
        outQueue_.FreeTensor(tmpUb1);
        uint32_t srcShape[2] = {1, static_cast<uint32_t>(onceC_)};
        AscendC::ReduceSum<float, AscendC::Pattern::Reduce::AR, true>(sumUb, tmpUb, srcShape, false);
        UpdateCache(sumUb, cacheUb, ll);
    }
}

template <typename T1, typename T2, uint64_t reduction, uint64_t isWeight, uint64_t labelS, uint64_t ignorex>
__aicore__ inline void CrossEntropyLossBigC<T1, T2, reduction, isWeight, labelS, ignorex>::ComputeReduceAfter(
    int64_t nOffset, int32_t j, LocalTensor<float>& maxUb, LocalTensor<float>& tmpUb, LocalTensor<float>& sumUb)
{
    LocalTensor<float> cacheUb = cacheUb_.Get<float>();
    for (int32_t ci = kTimesTail_; ci < kTimes_; ++ci) {
        int64_t offset = (nOffset + j) * c_ + ci * onceC_;
        int32_t tailC = (ci == (kTimes_ - 1) && kTimesTail_ == 0 && cTail_ != 0) ? cTail_ : onceC_;
        int32_t alignC = ((tailC + ONE_BLOCK_NUM_B32 - 1) / ONE_BLOCK_NUM_B32) * ONE_BLOCK_NUM_B32;
        LocalTensor<T1> x3Local = inputQueue_.AllocTensor<T1>();
        DataCopyInputx(tailC, offset, x3Local);

        inputQueue_.EnQue<T1>(x3Local);
        x3Local = inputQueue_.DeQue<T1>();
        ComputeSubExpTail<T1>(x3Local, maxUb, tmpUb, tailC, alignC);
        inputQueue_.FreeTensor(x3Local);
        uint32_t srcShape[2] = {1, static_cast<uint32_t>(alignC)};
        AscendC::ReduceSum<float, AscendC::Pattern::Reduce::AR, true>(sumUb, tmpUb, srcShape, false);
        UpdateCache(sumUb, cacheUb, ci);
    }
}

template <typename T1, typename T2, uint64_t reduction, uint64_t isWeight, uint64_t labelS, uint64_t ignorex>
__aicore__ inline void CrossEntropyLossBigC<T1, T2, reduction, isWeight, labelS, ignorex>::DataCopyOut1(
    int32_t onceC, int64_t offset, LocalTensor<T1>& yLocal)
{
    copyParams.blockLen = onceC * sizeof(T1);
    DataCopyPad(logProbGm_[offset], yLocal, copyParams);
}

template <typename T1, typename T2, uint64_t reduction, uint64_t isWeight, uint64_t labelS, uint64_t ignorex>
__aicore__ inline void CrossEntropyLossBigC<T1, T2, reduction, isWeight, labelS, ignorex>::ComputeSubAndLoss(
    int64_t nOffset, int32_t j, LocalTensor<float>& maxUb, LocalTensor<float>& tmpUb, LocalTensor<T2>& targetUb)
{
    LocalTensor<float> cacheUb = cacheUb_.Get<float>();
    for (int32_t kk = 0; kk < cLoopTimes_; kk++) {
        int32_t onceC = (kk == (cLoopTimes_ - 1) && cTail_ != 0) ? cTail_ : onceC_;
        int64_t offset = (nOffset + j) * c_ + kk * onceC_;
        LocalTensor<T1> inputUB = inputQueue_.AllocTensor<T1>();
        DataCopyInputx(onceC, offset, inputUB);
        inputQueue_.EnQue(inputUB);
        inputUB = inputQueue_.DeQue<T1>();
        if constexpr (sizeof(T1) == sizeof(float)) {
            LocalTensor<T1> yLocal = outQueue_.AllocTensor<T1>();
            LocalTensor<float> yLocalB32 = yLocal.template ReinterpretCast<float>();
            ComputeSubLast(inputUB, yLocalB32, maxUb, cacheUb, onceC);
            inputQueue_.FreeTensor(inputUB);
            GatherLoss(j, kk, onceC, yLocal, targetUb);
            outQueue_.EnQue<T1>(yLocal);
            yLocal = outQueue_.DeQue<T1>();
            DataCopyOut1(onceC, offset, yLocal);
            outQueue_.FreeTensor(yLocal);
        } else {
            ComputeSubLast(inputUB, tmpUb, maxUb, cacheUb, onceC);
            inputQueue_.FreeTensor(inputUB);
            GatherLoss(j, kk, onceC, tmpUb, targetUb);
            LocalTensor<T1> yLocal = outQueue_.AllocTensor<T1>();
            AscendC::Cast(yLocal, tmpUb, AscendC::RoundMode::CAST_RINT, onceC);
            outQueue_.EnQue<T1>(yLocal);
            yLocal = outQueue_.DeQue<T1>();
            DataCopyOut1(onceC, offset, yLocal);
            outQueue_.FreeTensor(yLocal);
        }
    }
}

__aicore__ inline void CleanRUb(LocalTensor<float>& clearUb)
{
    uint32_t aa = REDUCE_NUM;
    auto clearUbAddr = (__ubuf__ float*)clearUb.GetPhyAddr();
    __VEC_SCOPE__
    {
        RegTensor<float> srcReg0;
        MaskReg preg = UpdateMask<float>(aa);
        AscendC::Reg::Duplicate(srcReg0, 0.0f);
        AscendC::Reg::StoreAlign(clearUbAddr, srcReg0, preg);
    }
}
template <typename T1, typename T2, uint64_t reduction, uint64_t isWeight, uint64_t labelS, uint64_t ignorex>
__aicore__ inline void CrossEntropyLossBigC<T1, T2, reduction, isWeight, labelS, ignorex>::DataCopyOut0(
    int32_t nOnceCore, int64_t nOffset, LocalTensor<T1>& lossUbB16)
{
    VToMte3();
    copyParams.blockLen = nOnceCore * sizeof(T1);
    AscendC::DataCopyPad(lossGm_[nOffset], lossUbB16, copyParams);
}

__aicore__ inline void ReduceSumOne(MaskReg& preg, MaskReg& preg2, __ubuf__ float* clearAddr,
                                    __ubuf__ float* lossUbAddr)
{
    RegTensor<float> regClean;
    RegTensor<float> srcRegLoss;
    RegTensor<float> srcRegLossSum;
    AscendC::Reg::LoadAlign(regClean, clearAddr);
    AscendC::Reg::LoadAlign(srcRegLoss, lossUbAddr);
    AscendC::Reg::Reduce<AscendC::Reg::ReduceType::SUM>(srcRegLossSum, srcRegLoss, preg);
    AscendC::Reg::Add(srcRegLoss, srcRegLossSum, regClean, preg2);
    AscendC::Reg::StoreAlign(clearAddr, srcRegLoss, preg2);
}
template <typename T1, typename T2, uint64_t reduction, uint64_t isWeight, uint64_t labelS, uint64_t ignorex>
__aicore__ inline void CrossEntropyLossBigC<T1, T2, reduction, isWeight, labelS, ignorex>::ComputeReduceN(
    LocalTensor<float>& lossUb, int32_t nOnce)
{
    LocalTensor<float> clearUb = clearUb_.Get<float>();
    auto clearAddr = (__ubuf__ float*)clearUb.GetPhyAddr();
    auto lossUbAddr = (__ubuf__ float*)lossUb.GetPhyAddr();
    auto weightAddr = lossUbAddr;
    auto smoothAddr = lossUbAddr;
    if constexpr (reduction == 1) {
        LocalTensor<float> weightUb = weightUb_.Get<float>();
        weightAddr = (__ubuf__ float*)weightUb.GetPhyAddr();
    }
    if constexpr (labelS != 0) {
        LocalTensor<float> smoothUb = smoothUb_.Get<float>();
        smoothAddr = (__ubuf__ float*)smoothUb.GetPhyAddr();
    }
    uint32_t nSize = nOnce;

    __VEC_SCOPE__
    {
        MaskReg preg = UpdateMask<float>(nSize);
        MaskReg preg2 = CreateMask<float, MaskPattern::VL1>();

        ReduceSumOne(preg, preg2, clearAddr, lossUbAddr);
        if constexpr (reduction == 1) {
            ReduceSumOne(preg, preg2, clearAddr + 8, weightAddr);
        }
        if constexpr (labelS != 0) {
            ReduceSumOne(preg, preg2, clearAddr + 16, smoothAddr);
        }
    }
}
template <typename T1, typename T2, uint64_t reduction, uint64_t isWeight, uint64_t labelS, uint64_t ignorex>
__aicore__ inline void CrossEntropyLossBigC<T1, T2, reduction, isWeight, labelS, ignorex>::DataCopyWorkspace(
    int32_t offset)
{
    LocalTensor<float> clearUb = clearUb_.Get<float>();
    DataCopyExtParams copyParams3;
    copyParams3.blockCount = CONST_3;
    copyParams3.blockLen = sizeof(float);
    copyParams3.srcStride = 0;
    copyParams3.dstStride = (realCoreNum_ * CONST_32 - 1) * sizeof(float);
    DataCopyPad(workspaceGm_[offset], clearUb, copyParams3);
}
__aicore__ inline void DataCopyAdd(RegTensor<float>& srcReg0, RegTensor<float>& srcReg1, MaskReg& regAllFp32,
                                   __ubuf__ float* srcAddr, AddrReg& srcOffset)
{
    AscendC::Reg::LoadAlign(srcReg1, srcAddr, srcOffset);
    AscendC::Reg::Add(srcReg0, srcReg1, srcReg0, regAllFp32);
}

__aicore__ inline void DataCopyAddSumT(RegTensor<float>& srcReg0, RegTensor<float>& srcReg1, RegTensor<float>& srcRegT,
                                       MaskReg& preg, MaskReg& regAllFp32, MaskReg& preg2, uint16_t repeatTimes1,
                                       uint32_t vfLen, __ubuf__ float* srcAddr, __ubuf__ float* dstAddr)
{
    AscendC::Reg::LoadAlign(srcReg1, srcAddr + repeatTimes1 * vfLen);
    AscendC::Reg::Add(srcRegT, srcReg1, srcReg0, preg);
    AscendC::Reg::Move<float, AscendC::Reg::MaskMergeMode::MERGING>(srcReg0, srcRegT, preg);
    AscendC::Reg::Reduce<AscendC::Reg::ReduceType::SUM>(srcRegT, srcReg0, regAllFp32);
    AscendC::Reg::StoreAlign(dstAddr, srcRegT, preg2);
}

template <uint64_t reduction, uint64_t labelS>
__aicore__ inline void VfAllSum(int32_t size, LocalTensor<float>& allReduceUb, LocalTensor<float>& cleanUb)
{
    int32_t vfLen = VF_LEN_B32;
    auto allReduceUbLddr = (__ubuf__ float*)allReduceUb.GetPhyAddr();
    auto allReduceUbWddr = (__ubuf__ float*)allReduceUb.GetPhyAddr() + size;
    auto allReduceUbSddr = (__ubuf__ float*)allReduceUb.GetPhyAddr() + size * 2;
    auto cleanAddr = (__ubuf__ float*)cleanUb.GetPhyAddr();
    uint16_t repeatTimes1 = (size) / vfLen;
    uint32_t tail = size % vfLen;
    __VEC_SCOPE__
    {
        MaskReg preg;
        RegTensor<float> srcReg0;
        RegTensor<float> srcReg1;
        RegTensor<float> srcRegT;
        RegTensor<float> sumReg;

        RegTensor<float> srcRegW0;
        RegTensor<float> srcRegW1;
        RegTensor<float> srcRegTW;
        RegTensor<float> sumRegW;

        RegTensor<float> srcRegS0;
        RegTensor<float> srcRegS1;
        RegTensor<float> srcRegTS;
        RegTensor<float> sumRegS;

        MaskReg regAllFp32 = CreateMask<float, MaskPattern::ALL>();
        preg = UpdateMask<float>(tail);
        MaskReg preg2 = CreateMask<float, MaskPattern::VL1>();

        AscendC::Reg::Duplicate(srcReg0, 0.0f);
        if constexpr (reduction == 1) {
            AscendC::Reg::Duplicate(srcRegW0, 0.0f);
        }
        if constexpr (labelS != 0) {
            AscendC::Reg::Duplicate(srcRegS0, 0.0f);
        }
        for (uint16_t j = 0; j < repeatTimes1; j++) {
            AddrReg srcOffset = AscendC::Reg::CreateAddrReg<float>(j, vfLen);
            DataCopyAdd(srcReg0, srcReg1, regAllFp32, allReduceUbLddr, srcOffset);
            if constexpr (reduction == 1) {
                DataCopyAdd(srcRegW0, srcRegW1, regAllFp32, allReduceUbWddr, srcOffset);
            }
            if constexpr (labelS != 0) {
                DataCopyAdd(srcRegS0, srcRegS1, regAllFp32, allReduceUbSddr, srcOffset);
            }
        }

        DataCopyAddSumT(srcReg0, srcReg1, srcRegT, preg, regAllFp32, preg2, repeatTimes1, vfLen, allReduceUbLddr,
                        cleanAddr);
        if constexpr (reduction == 1) {
            DataCopyAddSumT(srcRegW0, srcRegW1, srcRegTW, preg, regAllFp32, preg2, repeatTimes1, vfLen, allReduceUbWddr,
                            cleanAddr + 8);
        }
        if constexpr (labelS != 0) {
            DataCopyAddSumT(srcRegS0, srcRegS1, srcRegTS, preg, regAllFp32, preg2, repeatTimes1, vfLen, allReduceUbSddr,
                            cleanAddr + 16);
        }
    }
}

template <typename T1, typename T2, uint64_t reduction, uint64_t isWeight, uint64_t labelS, uint64_t ignorex>
__aicore__ inline void CrossEntropyLossBigC<T1, T2, reduction, isWeight, labelS, ignorex>::ReductionSum(
    LocalTensor<float>& clearUb, LocalTensor<T1>& cleanUbT1)
{
    auto srcAddr = (__ubuf__ float*)clearUb.GetPhyAddr();
    auto dstAddr = (__ubuf__ T1*)cleanUbT1.GetPhyAddr();
    float labelS1 = label1_;
    float labelSc = labelc_;

    __VEC_SCOPE__
    {
        RegTensor<float> srcReg0;
        RegTensor<float> srcReg1;
        RegTensor<float> srcRegMul;
        RegTensor<float> srcRegMulS;
        RegTensor<float> srcRegAdd;
        RegTensor<T1> srcRegAddT1;
        MaskReg preg = CreateMask<float, MaskPattern::VL1>();
        AscendC::Reg::LoadAlign(srcReg0, srcAddr);
        AscendC::Reg::LoadAlign(srcReg1, srcAddr + 16);
        AscendC::Reg::Muls(srcRegMul, srcReg0, labelS1, preg);
        AscendC::Reg::Muls(srcRegMulS, srcReg1, labelSc, preg);
        AscendC::Reg::Add(srcRegAdd, srcRegMul, srcRegMulS, preg);
        if constexpr (sizeof(T1) == sizeof(half)) {
            AscendC::Reg::Cast<T1, float, castB32ToB16>(srcRegAddT1, srcRegAdd, preg);
            AscendC::Reg::StoreAlign<T1, StoreDist::DIST_PACK_B32>(dstAddr, srcRegAddT1, preg);
        } else {
            AscendC::Reg::StoreAlign(dstAddr, (RegTensor<T1>&)srcRegAdd, preg);
        }
    }
}

template <typename T1, typename T2, uint64_t reduction, uint64_t isWeight, uint64_t labelS, uint64_t ignorex>
__aicore__ inline void CrossEntropyLossBigC<T1, T2, reduction, isWeight, labelS, ignorex>::ReductionMean(
    LocalTensor<float>& clearUb, LocalTensor<T1>& cleanUbB16)
{
    auto srcAddr = (__ubuf__ float*)clearUb.GetPhyAddr();
    auto dstAddr = (__ubuf__ T1*)cleanUbB16.GetPhyAddr();
    float label1 = label1_;
    float labelc = labelc_;

    __VEC_SCOPE__
    {
        RegTensor<float> srcReg0;
        RegTensor<float> srcReg1;
        RegTensor<float> srcReg2;
        RegTensor<float> srcRegDiv;
        RegTensor<float> srcRegDiv1;
        RegTensor<float> srcRegMuls1;
        RegTensor<float> srcRegMulsc;
        RegTensor<T1> srcRegAddT1;
        MaskReg preg = CreateMask<float, MaskPattern::VL1>();
        AscendC::Reg::LoadAlign(srcReg0, srcAddr);
        AscendC::Reg::LoadAlign(srcReg1, srcAddr + 8);
        if constexpr (labelS != 0) {
            AscendC::Reg::LoadAlign(srcReg2, srcAddr + 16);
            AscendC::Reg::Div(srcRegDiv1, srcReg2, srcReg1, preg);
        }
        AscendC::Reg::Div(srcRegDiv, srcReg0, srcReg1, preg);
        if constexpr (labelS != 0) {
            AscendC::Reg::Muls(srcRegMuls1, srcRegDiv, label1, preg);
            AscendC::Reg::Muls(srcRegMulsc, srcRegDiv1, labelc, preg);
            AscendC::Reg::Add(srcRegDiv, srcRegMuls1, srcRegMulsc, preg);
        }
        if constexpr (sizeof(T1) == sizeof(half)) {
            AscendC::Reg::Cast<T1, float, castB32ToB16>(srcRegAddT1, srcRegDiv, preg);
            AscendC::Reg::StoreAlign<T1, StoreDist::DIST_PACK_B32>(dstAddr, srcRegAddT1, preg);
        } else {
            AscendC::Reg::StoreAlign(dstAddr, (RegTensor<T1>&)srcRegDiv, preg);
        }
    }
}

template <typename T1, typename T2, uint64_t reduction, uint64_t isWeight, uint64_t labelS, uint64_t ignorex>
__aicore__ inline void CrossEntropyLossBigC<T1, T2, reduction, isWeight, labelS, ignorex>::ComputeMulAfterSum(
    LocalTensor<float>& cleanUb, LocalTensor<T1>& cleanUbB16)
{
    if constexpr (reduction == 2 && labelS != 0) {
        ReductionSum(cleanUb, cleanUbB16);
        VToMte3();
        DataCopyOut0(1, 0, cleanUbB16);
    }
    if constexpr (reduction == 2 && labelS == 0) {
        if constexpr (sizeof(T1) == sizeof(half)) {
            AscendC::Cast(cleanUbB16, cleanUb, AscendC::RoundMode::CAST_RINT, 1);
        }
        VToMte3();
        DataCopyOut0(1, 0, cleanUbB16);
    }
    if constexpr (reduction == 1) {
        ReductionMean(cleanUb, cleanUbB16);
        VToMte3();
        DataCopyOut0(1, 0, cleanUbB16);
    }
}

template <typename T1, typename T2, uint64_t reduction, uint64_t isWeight, uint64_t labelS, uint64_t ignorex>
__aicore__ inline void CrossEntropyLossBigC<T1, T2, reduction, isWeight, labelS, ignorex>::ComputeNLast(
    LocalTensor<float>& tmpUb)
{
    if (blockIdx_ == 0) {
        DataCopyExtParams copyParams4;
        copyParams4.blockCount = realCoreNum_ * CONST_3;
        copyParams4.blockLen = sizeof(float);
        copyParams4.srcStride = (CONST_32 - 1) * sizeof(float);
        copyParams4.dstStride = 0;
        DataCopyPadExtParams<float> padParams2;
        padParams2.isPad = true;
        padParams2.leftPadding = 0;
        padParams2.rightPadding = (ONE_BLOCK_NUM_B32 - 1);
        padParams2.paddingValue = 0.0f;
        AscendC::DataCopyPad(tmpUb, workspaceGm_[0], copyParams4, padParams2);
        Mte2ToV();
        int32_t num = realCoreNum_ * ONE_BLOCK_NUM_B32;
        LocalTensor<float> cleanUb = clearUb_.Get<float>();
        LocalTensor<T1> cleanUbT1 = clearUb_.Get<T1>();
        // clearUb的0位置放loss，8位置放weight, 16位置放smooth
        VfAllSum<reduction, labelS>(num, tmpUb, cleanUb);
        ComputeMulAfterSum(cleanUb, cleanUbT1);
    }
}
template <typename T1, typename T2, uint64_t reduction, uint64_t isWeight, uint64_t labelS, uint64_t ignorex>
__aicore__ inline void CrossEntropyLossBigC<T1, T2, reduction, isWeight, labelS, ignorex>::ComputeSubSmooth(
    LocalTensor<T1>& inputUB, LocalTensor<float>& tmpUb, LocalTensor<float>& weightUb, LocalTensor<float>& outUb,
    int32_t onceC)
{
    int32_t vfLenB32 = VF_LEN_B32;
    uint16_t repeatTimes = onceC / vfLenB32;
    uint32_t alignC = (onceC + ONE_BLOCK_NUM_B32 - 1) / ONE_BLOCK_NUM_B32 * ONE_BLOCK_NUM_B32;
    uint32_t sreg = onceC % vfLenB32;
    uint32_t sreg1 = alignC - repeatTimes * vfLenB32;
    LocalTensor<float> maxUb = maxUb_.Get<float>();
    auto xMaxPtr = (__ubuf__ float*)maxUb.GetPhyAddr();
    LocalTensor<float> cacheUb = cacheUb_.Get<float>();
    auto xSumPtr = (__ubuf__ float*)cacheUb.GetPhyAddr() + cacheStart_ * ONE_BLOCK_NUM_B32;
    auto srcUbAddr = (__ubuf__ T1*)inputUB.GetPhyAddr();
    auto srcUbAddrB32 = (__ubuf__ float*)inputUB.GetPhyAddr();
    auto tmpUbAddr = (__ubuf__ float*)tmpUb.GetPhyAddr();
    auto yAddr = (__ubuf__ float*)outUb.GetPhyAddr();
    auto weightUbAddr = (__ubuf__ float*)weightUb.GetPhyAddr();

    __VEC_SCOPE__
    {
        RegTensor<float> maxReg, sumReg, logReg, srcRegFp32, subMaxReg, dstReg, weightReg;
        RegTensor<T1> srcReg, dstRegB16;
        MaskReg maskAll = Reg::CreateMask<float, MaskPattern::ALL>();
        AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(maxReg, xMaxPtr);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(sumReg, xSumPtr);
        AscendC::Reg::Log(logReg, sumReg, maskAll);
        MaskReg pMask = UpdateMask<float>(sreg);
        for (uint16_t j = 0; j < repeatTimes; ++j) {
            AddrReg srcOffsetJ = AscendC::Reg::CreateAddrReg<T1>(j, vfLenB32);
            AddrReg srcOffsety = AscendC::Reg::CreateAddrReg<float>(j, vfLenB32);
            if constexpr (sizeof(T1) == sizeof(half)) {
                AscendC::Reg::LoadAlign<T1, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(srcReg, srcUbAddr, srcOffsetJ);
                AscendC::Reg::Cast<float, T1, castB16ToB32>(srcRegFp32, srcReg, maskAll);
            } else {
                AscendC::Reg::LoadAlign(srcRegFp32, srcUbAddrB32, srcOffsety);
            }
            AscendC::Reg::Sub(subMaxReg, srcRegFp32, maxReg, maskAll);
            AscendC::Reg::Sub(dstReg, subMaxReg, logReg, maskAll);
            if constexpr (isWeight == 1) {
                AscendC::Reg::LoadAlign(weightReg, weightUbAddr, srcOffsety);
                AscendC::Reg::Mul(weightReg, dstReg, weightReg, maskAll);
                AscendC::Reg::StoreAlign(tmpUbAddr, weightReg, srcOffsety, maskAll);
            } else {
                AscendC::Reg::StoreAlign(tmpUbAddr, dstReg, srcOffsety, maskAll);
            }

            AscendC::Reg::StoreAlign(yAddr, dstReg, srcOffsety, maskAll);
        }
        MaskReg pMask1 = UpdateMask<float>(sreg1);
        if constexpr (sizeof(T1) == sizeof(half)) {
            AscendC::Reg::LoadAlign<T1, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(srcReg,
                                                                                 srcUbAddr + repeatTimes * vfLenB32);
            AscendC::Reg::Cast<float, T1, castB16ToB32>(srcRegFp32, srcReg, pMask);
        } else {
            AscendC::Reg::LoadAlign(srcRegFp32, srcUbAddrB32 + repeatTimes * vfLenB32);
        }
        AscendC::Reg::Sub(subMaxReg, srcRegFp32, maxReg, pMask);
        AscendC::Reg::Sub(dstReg, subMaxReg, logReg, pMask);
        if constexpr (isWeight == 1) {
            AscendC::Reg::LoadAlign(weightReg, weightUbAddr + repeatTimes * vfLenB32);
            AscendC::Reg::Mul(weightReg, dstReg, weightReg, pMask);
            AscendC::Reg::StoreAlign(tmpUbAddr + repeatTimes * vfLenB32, weightReg, pMask1);
        } else {
            AscendC::Reg::StoreAlign(tmpUbAddr + repeatTimes * vfLenB32, dstReg, pMask1);
        }
        AscendC::Reg::StoreAlign(yAddr + repeatTimes * vfLenB32, dstReg, pMask);
    }
}

template <typename T1, typename T2, uint64_t reduction, uint64_t isWeight, uint64_t labelS, uint64_t ignorex>
__aicore__ inline void CrossEntropyLossBigC<T1, T2, reduction, isWeight, labelS, ignorex>::ComputeEfSoftmaxTail(
    int64_t nOffset, int32_t j, LocalTensor<float>& tmpUb, LocalTensor<float>& tmpUb1, LocalTensor<T2>& targetUb)
{
    LocalTensor<float> cacheUb = cacheUb_.Get<float>();
    LocalTensor<float> sumUb = sumUb_.Get<float>();
    for (int32_t ll = 0; ll < kTimesTail_; ++ll) { // 需要首尾块相加的地方
        int64_t offsetW = ll * onceC_;
        int64_t offset = (nOffset + j) * c_ + offsetW;
        int64_t offset1 = offset + kTimes_ * onceC_;
        int32_t tailC = (ll == (kTimesTail_ - 1) && cTail_ > 0) ? cTail_ : onceC_;
        LocalTensor<T1> x1Local = inputQueue_.AllocTensor<T1>();
        DataCopyInputx(onceC_, offset, x1Local);
        inputQueue_.EnQue<T1>(x1Local);
        x1Local = inputQueue_.DeQue<T1>();

        LocalTensor<T1> outUb = outQueue_.AllocTensor<T1>();
        LocalTensor<float> outUbB32 = outUb.template ReinterpretCast<float>();
        if constexpr (isWeight == 1) {
            LocalTensor<float> weightLocal = weightQueue_.AllocTensor<float>();
            DataCopyWeight(onceC_, offsetW, weightLocal);
            weightQueue_.EnQue<float>(weightLocal);
            weightLocal = weightQueue_.DeQue<float>();
            ComputeSubSmooth(x1Local, tmpUb, weightLocal, outUbB32, onceC_);
            weightQueue_.FreeTensor(weightLocal);
        } else {
            ComputeSubSmooth(x1Local, tmpUb, tmpUb, outUbB32, onceC_);
        }

        inputQueue_.FreeTensor(x1Local);
        GatherLoss(j, ll, onceC_, outUbB32, targetUb);
        if constexpr (sizeof(T1) == sizeof(half)) {
            AscendC::Cast(outUb, outUbB32, AscendC::RoundMode::CAST_RINT, onceC_);
        }
        outQueue_.EnQue<T1>(outUb);
        outUb = outQueue_.DeQue<T1>();
        DataCopyOut1(onceC_, offset, outUb);
        outQueue_.FreeTensor(outUb);

        // 加尾块部分
        LocalTensor<T1> x2Local = inputQueue_.AllocTensor<T1>();
        DataCopyInputx(tailC, offset1, x2Local);
        inputQueue_.EnQue<T1>(x2Local);
        x2Local = inputQueue_.DeQue<T1>();
        LocalTensor<T1> outUb2 = outQueue_.AllocTensor<T1>();
        LocalTensor<float> outUb2B32 = outUb2.template ReinterpretCast<float>();
        if constexpr (isWeight == 1) {
            LocalTensor<float> weightLocal2 = weightQueue_.AllocTensor<float>();
            int64_t offsetW1 = offsetW + kTimes_ * onceC_;
            DataCopyWeight(tailC, offsetW1, weightLocal2);
            weightQueue_.EnQue<float>(weightLocal2);
            weightLocal2 = weightQueue_.DeQue<float>();
            ComputeSubSmooth(x2Local, tmpUb1, weightLocal2, outUb2B32, tailC);
            weightQueue_.FreeTensor(weightLocal2);
        } else {
            ComputeSubSmooth(x2Local, tmpUb1, tmpUb1, outUb2B32, tailC);
        }
        inputQueue_.FreeTensor(x2Local);
        GatherLoss(j, ll + kTimes_, tailC, outUb2B32, targetUb);
        if constexpr (sizeof(T1) == sizeof(half)) {
            AscendC::Cast(outUb2, outUb2B32, AscendC::RoundMode::CAST_RINT, tailC);
        }
        outQueue_.EnQue<T1>(outUb2);
        outUb2 = outQueue_.DeQue<T1>();
        DataCopyOut1(tailC, offset1, outUb2);
        outQueue_.FreeTensor(outUb2);
        FoldAddVF(tmpUb, tmpUb1, tailC);
        uint32_t srcShape[2] = {1, static_cast<uint32_t>(onceC_)};
        AscendC::ReduceSum<float, AscendC::Pattern::Reduce::AR, true>(sumUb, tmpUb, srcShape, false);
        UpdateCache(sumUb, cacheUb, ll);
    }
}
template <typename T1, typename T2, uint64_t reduction, uint64_t isWeight, uint64_t labelS, uint64_t ignorex>
__aicore__ inline void CrossEntropyLossBigC<T1, T2, reduction, isWeight, labelS, ignorex>::ComputeEfSoftmaxAfter(
    int64_t nOffset, int32_t j, LocalTensor<float>& maxUb, LocalTensor<float>& tmpUb, LocalTensor<T2>& targetUb)
{
    LocalTensor<float> cacheUb = cacheUb_.Get<float>();
    LocalTensor<float> sumUb = sumUb_.Get<float>();
    for (int32_t ci = kTimesTail_; ci < kTimes_; ++ci) {
        int64_t offsetW1 = ci * onceC_;
        int64_t offset = (nOffset + j) * c_ + ci * onceC_;
        int32_t tailC = (ci == (kTimes_ - 1) && kTimesTail_ == 0 && cTail_ != 0) ? cTail_ : onceC_;
        int32_t alignC = ((tailC + ONE_BLOCK_NUM_B32 - 1) / ONE_BLOCK_NUM_B32) * ONE_BLOCK_NUM_B32;
        LocalTensor<T1> x3Local = inputQueue_.AllocTensor<T1>();
        DataCopyInputx(tailC, offset, x3Local);
        inputQueue_.EnQue<T1>(x3Local);
        x3Local = inputQueue_.DeQue<T1>();

        LocalTensor<T1> outUb = outQueue_.AllocTensor<T1>();
        LocalTensor<float> outUbB32 = outUb.template ReinterpretCast<float>();
        if constexpr (isWeight == 1) {
            LocalTensor<float> weightLocal2 = weightQueue_.AllocTensor<float>();
            DataCopyWeight(tailC, offsetW1, weightLocal2);
            weightQueue_.EnQue<float>(weightLocal2);
            weightLocal2 = weightQueue_.DeQue<float>();
            ComputeSubSmooth(x3Local, tmpUb, weightLocal2, outUbB32, tailC);
            weightQueue_.FreeTensor(weightLocal2);
        } else {
            ComputeSubSmooth(x3Local, tmpUb, tmpUb, outUbB32, tailC);
        }
        inputQueue_.FreeTensor(x3Local);
        GatherLoss(j, ci, tailC, outUbB32, targetUb);
        if constexpr (sizeof(T1) == sizeof(half)) {
            AscendC::Cast(outUb, outUbB32, AscendC::RoundMode::CAST_RINT, tailC);
        }
        outQueue_.EnQue<T1>(outUb);
        outUb = outQueue_.DeQue<T1>();
        DataCopyOut1(tailC, offset, outUb);
        outQueue_.FreeTensor(outUb);

        uint32_t srcShape[2] = {1, static_cast<uint32_t>(alignC)};
        AscendC::ReduceSum<float, AscendC::Pattern::Reduce::AR, true>(sumUb, tmpUb, srcShape, false);
        UpdateCache(sumUb, cacheUb, ci);
    }
}

template <typename T1, typename T2, uint64_t reduction, uint64_t isWeight, uint64_t labelS, uint64_t ignorex>
__aicore__ inline void CrossEntropyLossBigC<T1, T2, reduction, isWeight, labelS, ignorex>::ComputeMulAdd(
    LocalTensor<float>& lossUb, LocalTensor<float>& smoothUb, LocalTensor<T1>& lossUbT1, int32_t nOnceCore)
{
    auto lossAddr = (__ubuf__ float*)lossUb.GetPhyAddr();
    auto lossAddrT1 = (__ubuf__ T1*)lossUbT1.GetPhyAddr();
    auto smoothAddr = (__ubuf__ float*)smoothUb.GetPhyAddr();
    float label1 = label1_;
    float labelc = labelc_;
    int32_t vfLenB32 = VF_LEN_B32;
    uint16_t times = CeilDivision(nOnceCore, vfLenB32);
    uint32_t size = nOnceCore;

    __VEC_SCOPE__
    {
        MaskReg preg;
        RegTensor<float> srcReg0;
        RegTensor<float> srcReg1;
        RegTensor<float> srcReg2;
        RegTensor<float> srcReg3;
        RegTensor<float> srcRegAdd;
        RegTensor<T1> srcRegAddT1;
        for (uint16_t t = 0; t < times; t++) {
            preg = UpdateMask<float>(size);
            AddrReg srcOffset = AscendC::Reg::CreateAddrReg<float>(t, vfLenB32);
            AscendC::Reg::LoadAlign(srcReg0, lossAddr, srcOffset);
            AscendC::Reg::LoadAlign(srcReg1, smoothAddr, srcOffset);
            AscendC::Reg::Muls(srcReg2, srcReg0, label1, preg);
            AscendC::Reg::Muls(srcReg3, srcReg1, labelc, preg);
            AscendC::Reg::Add(srcRegAdd, srcReg2, srcReg3, preg);
            if constexpr (sizeof(T1) == sizeof(half)) {
                AscendC::Reg::Cast<T1, float, castB32ToB16>(srcRegAddT1, srcRegAdd, preg);
                AddrReg dstOffset = AscendC::Reg::CreateAddrReg<T1>(t, vfLenB32);
                AscendC::Reg::StoreAlign<T1, StoreDist::DIST_PACK_B32>(lossAddrT1, srcRegAddT1, dstOffset, preg);
            } else {
                AscendC::Reg::StoreAlign(lossAddr, srcRegAdd, srcOffset, preg);
            }
        }
    }
}

template <typename T1, typename T2, uint64_t reduction, uint64_t isWeight, uint64_t labelS, uint64_t ignorex>
__aicore__ inline void CrossEntropyLossBigC<T1, T2, reduction, isWeight, labelS, ignorex>::ComputeMax(
    int64_t nOffset, int32_t j, LocalTensor<float>& maxUb)
{
    for (int32_t k = 0; k < cLoopTimes_; k++) {
        int32_t onceC = (k == (cLoopTimes_ - 1) && (cTail_ != 0)) ? cTail_ : onceC_;
        int64_t offset = (nOffset + j) * c_ + k * onceC_;
        LocalTensor<T1> inputUB = inputQueue_.AllocTensor<T1>();
        DataCopyInputx(onceC, offset, inputUB);
        inputQueue_.EnQue(inputUB);
        inputUB = inputQueue_.DeQue<T1>();
        GetRowMax<T1>(onceC, maxUb, inputUB);
        inputQueue_.FreeTensor(inputUB);
    }
}

// labelS==0 pass1（v2 行段驻留）：驻留前缀 [0,RES)（RES=min(c_,ResidentCapElems())）按 STREAM_CHUNK_ELEMS
// 粒度滚动填充——行 j 的填充由行 j-1 的 pass2b 预取发出（residentIssuedRowBase_ 判重，未预取时本处补发），
// 逐块等待 MTE2->V 后交 ChunkFoldStats 寄存器折页求 (m_k,s_k)；流区 [RES,C) 按同一 chunk 粒度双缓冲恰好
// 1 遍 GM 读。行末按 <=MAX_STAT_CHUNKS 对一批 MergeChunkStats 合并出运行 (M,S)：M 写入 maxUb_、
// S=Σ_k s_k*exp(m_k−M) 写入 cacheStart_ 槽（pass2 输出读取同一槽），全程只写该运行槽与其前一槽之外的地址。
template <typename T1, typename T2, uint64_t reduction, uint64_t isWeight, uint64_t labelS, uint64_t ignorex>
__aicore__ inline void CrossEntropyLossBigC<T1, T2, reduction, isWeight, labelS, ignorex>::ComputeOnlineMaxSum(
    int64_t nOffset, int32_t j, LocalTensor<float>& maxUb, LocalTensor<float>& tmpUb, LocalTensor<float>& sumUb)
{
    LocalTensor<float> cacheUb = cacheUb_.Get<float>();
    LocalTensor<T1> residentUb = residentUb_.Get<T1>();
    auto sSlot = (__ubuf__ float*)cacheUb.GetPhyAddr() + cacheStart_ * ONE_BLOCK_NUM_B32;
    const int32_t resElems = ResidentElems();
    const int32_t chunkElems = StreamChunkElems();
    const int32_t nResBlocks = (resElems + chunkElems - 1) / chunkElems;
    const int64_t rowBase = (nOffset + j) * c_;
    {
        __VEC_SCOPE__
        {
            RegTensor<float> initReg;
            MaskReg pOne = CreateMask<float, MaskPattern::VL1>();
            AscendC::Reg::Duplicate(initReg, 0.0f);
            AscendC::Reg::StoreAlign(sSlot, initReg, pOne);
        }
    }
    if (residentIssuedRowBase_ != rowBase) { // 该行未由上一行 pass2b 预取：本处补发全部填充块
        residentIssuedRowBase_ = rowBase;
        residentIssuedBlocks_ = 0;
    }
    if (residentIssuedBlocks_ < nResBlocks) {
        FillResidentBlocks(rowBase, residentIssuedBlocks_, nResBlocks - residentIssuedBlocks_);
        residentIssuedBlocks_ = nResBlocks;
    }
    int32_t slots = 0;
    for (int32_t k = 0; k < nResBlocks; k++) {
        if (k % FILL_GROUP_BLOCKS == 0) { // 逐组 MTE2->V 等待：首块即可开工，行界暴露退化为首块延迟
            WaitFlag<HardEvent::MTE2_V>(fillEvt_[k / FILL_GROUP_BLOCKS]);
        }
        int32_t off = k * chunkElems;
        int32_t elems = resElems - off >= chunkElems ? chunkElems : resElems - off;
        ChunkFoldStats(residentUb, off, elems, slots++);
        if (slots == MAX_STAT_CHUNKS) {
            MergeChunkStats(slots, maxUb);
            slots = 0;
        }
    }
    const int32_t streamElems = c_ - resElems;
    const int32_t nChunks = (streamElems + chunkElems - 1) / chunkElems;
    if (nChunks > 0) {
        const int64_t streamBase = rowBase + resElems;
        { // 跨行 buffer 复用：上一行 pass2b 的全部 MTE3 写回完成前不得重填（一次同步覆盖整行）
            event_t eventIdStreamCross = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_MTE2));
            SetFlag<HardEvent::MTE3_MTE2>(eventIdStreamCross);
            WaitFlag<HardEvent::MTE3_MTE2>(eventIdStreamCross);
            LocalTensor<T1> inputUB = inputQueue_.AllocTensor<T1>();
            DataCopyInputx(streamElems < chunkElems ? streamElems : chunkElems, streamBase, inputUB);
            inputQueue_.EnQue(inputUB);
        }
        for (int32_t ck = 0; ck < nChunks; ck++) {
            int32_t off = ck * chunkElems;
            int32_t elems = streamElems - off >= chunkElems ? chunkElems : streamElems - off;
            LocalTensor<T1> inputUB = inputQueue_.DeQue<T1>();
            if (ck + 1 < nChunks) { // 先发下一 chunk 的 copy 再算当前 chunk（950:0042/950:0052 发射次序）
                int32_t remain = streamElems - (ck + 1) * chunkElems;
                LocalTensor<T1> nextUB = inputQueue_.AllocTensor<T1>();
                DataCopyInputx(remain >= chunkElems ? chunkElems : remain, streamBase + (ck + 1) * chunkElems, nextUB);
                inputQueue_.EnQue(nextUB);
            }
            ChunkFoldStats(inputUB, 0, elems, slots++);
            if (slots == MAX_STAT_CHUNKS) {
                MergeChunkStats(slots, maxUb);
                slots = 0;
            }
            inputQueue_.FreeTensor(inputUB);
        }
    }
    if (slots > 0) {
        MergeChunkStats(slots, maxUb);
    }
}

// labelS==0 行尾 epilogue：S 已就位于 cacheStart_ 槽（供 pass2 的 ComputeSubLast 广播读取），
// 此处仅向 lossUb[j] 暂存该行 lse = m + log(S)，供行批末尾标量段 gather 使用。
template <typename T1, typename T2, uint64_t reduction, uint64_t isWeight, uint64_t labelS, uint64_t ignorex>
__aicore__ inline void CrossEntropyLossBigC<T1, T2, reduction, isWeight, labelS, ignorex>::ComputeLseEpilogue(
    int32_t j, LocalTensor<float>& maxUb)
{
    LocalTensor<float> cacheUb = cacheUb_.Get<float>();
    LocalTensor<float> lossUb = lossUb_.Get<float>();
    auto cacheUbAddr = (__ubuf__ float*)cacheUb.GetPhyAddr();
    auto maxUbAddr = (__ubuf__ float*)maxUb.GetPhyAddr();
    auto lossUbAddr = (__ubuf__ float*)lossUb.GetPhyAddr();
    __ubuf__ float* sSlot = cacheUbAddr + cacheStart_ * ONE_BLOCK_NUM_B32;
    __VEC_SCOPE__
    {
        RegTensor<float> sReg, mReg, logReg, lseReg;
        MaskReg pOne = CreateMask<float, MaskPattern::VL1>();
        AscendC::Reg::LoadAlign(sReg, sSlot);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(mReg, maxUbAddr);
        AscendC::Reg::Log(logReg, sReg, pOne);
        AscendC::Reg::Add(lseReg, mReg, logReg, pOne);
        // lossUb+j 为 4B 粒度任意偏移，StoreAlign 要求 32B 对齐（否则 AI Core errcode 340），
        // 改用非对齐 Store（vstu）写 1 个元素。
        AscendC::Reg::Store(lossUbAddr + j, lseReg, 1);
    }
}

// labelS==0 pass2（v2 原地输出，取消 outQueue）：pass2a 驻留段 [0,RES) 由 residentUb_ 原地重算 (x−M)−logS
// 并写回同一 UB 区，按 FILL_GROUP_BLOCKS 块一组做一次 V->MTE3 后连续写回 GM -> 唯一一次 V->MTE2 排空 +
// 驻留区填充前的 MTE3->MTE2 等待 -> pass2b 流区 [RES,C) 重读 GM（第 2 遍）原地重算写回输入 buffer 并按
// chunk 写回，buffer 复用前以 MTE3->MTE2 乒乓事件隔离；pass2b 循环体内按配额（2 块/迭代）发出行 j+1 的
// 驻留填充（行间流水，预取行号受本批行数 batchRows_ 约束）。输出内存序 [0,C) 升序连续保持。
template <typename T1, typename T2, uint64_t reduction, uint64_t isWeight, uint64_t labelS, uint64_t ignorex>
__aicore__ inline void CrossEntropyLossBigC<T1, T2, reduction, isWeight, labelS, ignorex>::ComputeLogProbOut(
    int64_t nOffset, int32_t j, LocalTensor<float>& maxUb)
{
    const int64_t rowBase = (nOffset + j) * c_;
    const int32_t resElems = ResidentElems();
    const int32_t chunkElems = StreamChunkElems();
    const int32_t nResBlocks = (resElems + chunkElems - 1) / chunkElems;
    LocalTensor<T1> residentUb = residentUb_.Get<T1>();
    // pass2a：驻留段原地输出（每 FILL_GROUP_BLOCKS 块一次 V->MTE3 + 一次连续 GM 写回）
    for (int32_t g = 0; g < nResBlocks; g += FILL_GROUP_BLOCKS) {
        int32_t nBlk = nResBlocks - g < FILL_GROUP_BLOCKS ? nResBlocks - g : FILL_GROUP_BLOCKS;
        for (int32_t b = g; b < g + nBlk; b++) {
            int32_t off = b * chunkElems;
            int32_t elems = resElems - off >= chunkElems ? chunkElems : resElems - off;
            ComputeLogProbChunk(residentUb, off, elems, off, residentUb, maxUb);
        }
        VToMte3();
        int32_t off0 = g * chunkElems;
        int32_t nElems = (g + nBlk) * chunkElems - off0;
        nElems = nElems > resElems - off0 ? resElems - off0 : nElems;
        LocalTensor<T1> yView = residentUb[off0];
        DataCopyOut1(nElems, rowBase + off0, yView);
    }
    { // 唯一一次 V->MTE2 排空（驻留区即将被下一行填充复用，round3 行批内跨行竞争事故点）
        event_t eventIdVToMte2 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE2));
        SetFlag<HardEvent::V_MTE2>(eventIdVToMte2);
        WaitFlag<HardEvent::V_MTE2>(eventIdVToMte2);
    }
    { // 驻留区填充前显式 MTE3->MTE2：驻留段原地输出写回完成前不得重填 residentUb_
        event_t eventIdMte3ToMte2 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_MTE2));
        SetFlag<HardEvent::MTE3_MTE2>(eventIdMte3ToMte2);
        WaitFlag<HardEvent::MTE3_MTE2>(eventIdMte3ToMte2);
    }
    // pass2b：流区重读 + 原地输出 + 行间驻留预取
    const int32_t streamElems = c_ - resElems;
    const int32_t nChunks = (streamElems + chunkElems - 1) / chunkElems;
    if (nChunks > 0) {
        const int64_t streamBase = rowBase + resElems;
        { // 本行 buffer 的跨行复用已由 pass1 起点屏障覆盖（本行 pass1 读+首块 MTE3 之后无跨行写残留）
            LocalTensor<T1> inputUB = inputQueue_.AllocTensor<T1>();
            DataCopyInputx(streamElems < chunkElems ? streamElems : chunkElems, streamBase, inputUB);
            inputQueue_.EnQue(inputUB);
        }
        for (int32_t ck = 0; ck < nChunks; ck++) {
            int32_t off = ck * chunkElems;
            int32_t elems = streamElems - off >= chunkElems ? chunkElems : streamElems - off;
            LocalTensor<T1> inputUB = inputQueue_.DeQue<T1>();
            ComputeLogProbChunk(inputUB, 0, elems, 0, inputUB, maxUb);
            if (ck + 1 < nChunks) {
                if (ck + 1 >= 2) { // 行内 buffer 复用前显式 MTE3->MTE2（chunk ck+1 与 ck-1 同 buffer）
                    WaitFlag<HardEvent::MTE3_MTE2>(streamReuseEvt_[(ck + 1) & 1]);
                }
                int32_t remain = streamElems - (ck + 1) * chunkElems;
                LocalTensor<T1> nextUB = inputQueue_.AllocTensor<T1>();
                DataCopyInputx(remain >= chunkElems ? chunkElems : remain, streamBase + (ck + 1) * chunkElems, nextUB);
                inputQueue_.EnQue(nextUB);
            }
            if (j + 1 < batchRows_) { // 行间流水：行 j+1 驻留填充，2 块/迭代，不得越过本批末行
                EmitResidentFillQuota((nOffset + j + 1) * c_, 2);
            }
            VToMte3();
            LocalTensor<T1> yView = inputUB;
            DataCopyOut1(elems, streamBase + off, yView);
            if (ck + 2 < nChunks) { // 与行内 chunk ck+2 的 Wait 精确配对（避免残留 Set 累积饱和）
                SetFlag<HardEvent::MTE3_MTE2>(streamReuseEvt_[ck & 1]);
            }
            inputQueue_.FreeTensor(inputUB);
        }
    }
}

// labelS==0 驻留容量推导（单点推导，pass1/pass2 同源）：
// RES_BYTES = align_down_512(UB_BUDGET − 2*STREAM_CHUNK_BYTES − TmpLastBytes − SMALL_BUF_RESERVE)，
// bf16/fp16 @64 核 = 253,952 − 32,768 − 6,144 − 4,096 = 210,944B（=105,472 elems，68.10% 行）；
// fp32 @64 核同字节口径 = 52,736 elems。推导内无 SKU/型号判断、无运行时环境读取。
template <typename T1, typename T2, uint64_t reduction, uint64_t isWeight, uint64_t labelS, uint64_t ignorex>
__aicore__ inline int32_t CrossEntropyLossBigC<T1, T2, reduction, isWeight, labelS, ignorex>::TmpUbElems() const
{
    const int32_t nlastElems = realCoreNum_ * CONST_3 * ONE_BLOCK_NUM_B32; // ComputeNLast 复用需求
    const int32_t floorElems = 128; // 折页尾段 exp 暂存(<=80) + 行末合并 scratch 下限
    return nlastElems > floorElems ? nlastElems : floorElems;
}

template <typename T1, typename T2, uint64_t reduction, uint64_t isWeight, uint64_t labelS, uint64_t ignorex>
__aicore__ inline int32_t CrossEntropyLossBigC<T1, T2, reduction, isWeight, labelS, ignorex>::ResidentCapElems() const
{
    const int32_t capBytes = UB_BUDGET_BYTES - 2 * STREAM_CHUNK_BYTES - TmpUbElems() * static_cast<int32_t>(sizeof(float)) -
                             SMALL_BUF_RESERVE_BYTES;
    const int32_t resBytes = capBytes / RES_ALIGN_BYTES * RES_ALIGN_BYTES;
    return resBytes / static_cast<int32_t>(sizeof(T1));
}

template <typename T1, typename T2, uint64_t reduction, uint64_t isWeight, uint64_t labelS, uint64_t ignorex>
__aicore__ inline int32_t CrossEntropyLossBigC<T1, T2, reduction, isWeight, labelS, ignorex>::ResidentElems() const
{
    const int32_t cap = ResidentCapElems();
    return c_ < cap ? c_ : cap; // c_<=RES 时整行驻留（小 C 功能用例 pass2 零 GM 重读）
}

template <typename T1, typename T2, uint64_t reduction, uint64_t isWeight, uint64_t labelS, uint64_t ignorex>
__aicore__ inline int32_t CrossEntropyLossBigC<T1, T2, reduction, isWeight, labelS, ignorex>::StreamChunkElems() const
{
    return STREAM_CHUNK_BYTES / static_cast<int32_t>(sizeof(T1));
}

// labelS==0 驻留前缀滚动填充：按 STREAM_CHUNK_ELEMS 粒度逐块 GM->UB（每块 blockLen<=STREAM_CHUNK_BYTES，
// 末块为剩余元素*sizeof(T1) 且更小），目的地 residentUb_[off] 互不相同故无需写前排空；每满 FILL_GROUP_BLOCKS
// 块（或末块）后 SetFlag<MTE2_V>，供 pass1 按组等待（组内块由 MTE2 顺序完成语义覆盖）。
template <typename T1, typename T2, uint64_t reduction, uint64_t isWeight, uint64_t labelS, uint64_t ignorex>
__aicore__ inline void CrossEntropyLossBigC<T1, T2, reduction, isWeight, labelS, ignorex>::FillResidentBlocks(
    int64_t rowBase, int32_t firstBlock, int32_t numBlocks)
{
    LocalTensor<T1> residentUb = residentUb_.Get<T1>();
    const int32_t resElems = ResidentElems();
    const int32_t chunkElems = StreamChunkElems();
    const int32_t nResBlocks = (resElems + chunkElems - 1) / chunkElems;
    for (int32_t b = firstBlock; b < firstBlock + numBlocks; b++) {
        int32_t off = b * chunkElems;
        int32_t elems = resElems - off >= chunkElems ? chunkElems : resElems - off;
        LocalTensor<T1> dst = residentUb[off];
        copyParams.blockLen = elems * sizeof(T1);
        AscendC::DataCopyPad(dst, inputGm_[rowBase + off], copyParams, padParams_);
        if (b % FILL_GROUP_BLOCKS == FILL_GROUP_BLOCKS - 1 || b == nResBlocks - 1) {
            SetFlag<HardEvent::MTE2_V>(fillEvt_[b / FILL_GROUP_BLOCKS]);
        }
    }
}

// labelS==0 行间流水：行 j 的 pass2b 流区循环体内按配额（2 块/迭代）发出行 j+1 的驻留填充，使其与行 j
// pass2 余部 + 行 j+1 pass1 前段重叠；块序全局递增（0..CeilDiv(RES,CHUNK)-1），pass1 据此续发剩余块。
template <typename T1, typename T2, uint64_t reduction, uint64_t isWeight, uint64_t labelS, uint64_t ignorex>
__aicore__ inline void CrossEntropyLossBigC<T1, T2, reduction, isWeight, labelS, ignorex>::EmitResidentFillQuota(
    int64_t nextRowBase, int32_t quota)
{
    const int32_t chunkElems = StreamChunkElems();
    const int32_t nResBlocks = (ResidentElems() + chunkElems - 1) / chunkElems;
    if (residentIssuedRowBase_ != nextRowBase) {
        residentIssuedRowBase_ = nextRowBase;
        residentIssuedBlocks_ = 0;
    }
    const int32_t remain = nResBlocks - residentIssuedBlocks_;
    if (remain <= 0) {
        return;
    }
    const int32_t n = remain < quota ? remain : quota;
    FillResidentBlocks(nextRowBase, residentIssuedBlocks_, n);
    residentIssuedBlocks_ += n;
}

// labelS==0 chunk 统计（寄存器折页）：先归约出 chunk 内 m_k（满 VReg 段 + 尾段掩码 max 并用 MERGING 合入），
// 再第二遍对满 VReg 段以双累加器折页 Σexp(x−m_k) 并树形合并，只把 (m_k,s_k) 两个 fp32 写入 chunkStats 槽
// （m[slot] / s[MAX_STAT_CHUNKS+slot]，非 32B 对齐故用 vstu 单元素 Store）。两个 VEC 段之间的 m_k 经 32B
// 对齐 scratch 传递：dav_3510 上同一 __VEC_SCOPE__ 内的 Store->Load 不保证读到刚写值（实测取到旧值），
// 故 m_k 广播读取必须跨段（与 GetRowMax/ComputeSubExpTail 已验证的跨段 maxUb 传递同型）。
// 不足 VF_LEN_B32 的尾段不经折页：m_k 已覆盖尾段，尾段 Σexp 转经已验证的 ComputeSubExpTail+ReduceSum
// 路径（round3 掩码尾段教训），结果与折页和相加后写槽。
template <typename T1, typename T2, uint64_t reduction, uint64_t isWeight, uint64_t labelS, uint64_t ignorex>
__aicore__ inline void CrossEntropyLossBigC<T1, T2, reduction, isWeight, labelS, ignorex>::ChunkFoldStats(
    LocalTensor<T1>& xUb, int32_t off, int32_t elems, int32_t slot)
{
    LocalTensor<float> statsUb = chunkStatsUb_.Get<float>();
    LocalTensor<float> tmpUb = tmpUb_.Get<float>();
    auto statsAddr = (__ubuf__ float*)statsUb.GetPhyAddr();
    auto tmpAddr = (__ubuf__ float*)tmpUb.GetPhyAddr();
    auto srcAddr = (__ubuf__ T1*)xUb.GetPhyAddr() + off;
    const int32_t nFull = elems / VF_LEN_B32;
    const int32_t tail = elems - nFull * VF_LEN_B32;
    const bool hasTail = tail > 0;
    uint32_t tailCount = static_cast<uint32_t>(tail);
    // 段 1：chunk 最大值 m_k（满 VReg 段 + 尾段掩码 max），落 32B 对齐 scratch 与统计槽
    __VEC_SCOPE__
    {
        RegTensor<float> vMax, maxTail, srcRegFp32, mReg;
        RegTensor<T1> srcRegT1;
        MaskReg pAll = Reg::CreateMask<float, MaskPattern::ALL>();
        MaskReg pOne = CreateMask<float, MaskPattern::VL1>();
        AscendC::Reg::Duplicate(vMax, MIN_FP32);
        for (uint16_t t = 0; t < (uint16_t)nFull; ++t) {
            AddrReg srcOffset = AscendC::Reg::CreateAddrReg<T1>(t, VF_LEN_B32);
            if constexpr (sizeof(T1) == 2) {
                AscendC::Reg::LoadAlign<T1, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(srcRegT1, srcAddr, srcOffset);
                AscendC::Reg::Cast<float, T1, castB16ToB32>(srcRegFp32, srcRegT1, pAll);
            } else {
                AscendC::Reg::LoadAlign((RegTensor<T1>&)srcRegFp32, srcAddr, srcOffset);
            }
            AscendC::Reg::Max(vMax, srcRegFp32, vMax, pAll);
        }
        if (hasTail) { // 尾段 max：掩码 Max 到临时寄存器后用 MERGING Move 合入（同 GetRowMax 已验证形态）
            MaskReg pTail = UpdateMask<float>(tailCount);
            if constexpr (sizeof(T1) == 2) {
                AscendC::Reg::LoadAlign<T1, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(srcRegT1,
                                                                                     srcAddr + nFull * VF_LEN_B32);
                AscendC::Reg::Cast<float, T1, castB16ToB32>(srcRegFp32, srcRegT1, pTail);
            } else {
                AscendC::Reg::LoadAlign((RegTensor<T1>&)srcRegFp32, srcAddr + nFull * VF_LEN_B32);
            }
            AscendC::Reg::Max(maxTail, vMax, srcRegFp32, pTail);
            AscendC::Reg::Move<float, AscendC::Reg::MaskMergeMode::MERGING>(vMax, maxTail, pTail);
        }
        AscendC::Reg::Reduce<AscendC::Reg::ReduceType::MAX>(mReg, vMax, pAll);
        AscendC::Reg::StoreAlign(tmpAddr, mReg, pOne);
        AscendC::Reg::Store(statsAddr + slot, mReg, 1);
    }
    // 段 2：满 VReg 段双累加器折页 Σexp(x−m_k) + 树形合并，s_fold 落 scratch 与统计槽
    __VEC_SCOPE__
    {
        RegTensor<float> mBrc, srcRegFp32, subReg, expReg, acc0, acc1, sumReg, sFold;
        RegTensor<T1> srcRegT1;
        MaskReg pAll = Reg::CreateMask<float, MaskPattern::ALL>();
        MaskReg pOne = CreateMask<float, MaskPattern::VL1>();
        AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(mBrc, tmpAddr);
        AscendC::Reg::Duplicate(acc0, 0.0f);
        AscendC::Reg::Duplicate(acc1, 0.0f);
        for (uint16_t t = 0; t < (uint16_t)nFull; ++t) {
            AddrReg srcOffset = AscendC::Reg::CreateAddrReg<T1>(t, VF_LEN_B32);
            if constexpr (sizeof(T1) == 2) {
                AscendC::Reg::LoadAlign<T1, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(srcRegT1, srcAddr, srcOffset);
                AscendC::Reg::Cast<float, T1, castB16ToB32>(srcRegFp32, srcRegT1, pAll);
            } else {
                AscendC::Reg::LoadAlign((RegTensor<T1>&)srcRegFp32, srcAddr, srcOffset);
            }
            AscendC::Reg::Sub(subReg, srcRegFp32, mBrc, pAll);
            AscendC::Reg::Exp(expReg, subReg, pAll);
            if ((t & 1) == 0) {
                AscendC::Reg::Add(acc0, acc0, expReg, pAll);
            } else {
                AscendC::Reg::Add(acc1, acc1, expReg, pAll);
            }
        }
        AscendC::Reg::Add(sumReg, acc0, acc1, pAll); // 双累加器树形合并
        AscendC::Reg::Reduce<AscendC::Reg::ReduceType::SUM>(sFold, sumReg, pAll);
        AscendC::Reg::StoreAlign(tmpAddr + ONE_BLOCK_NUM_B32, sFold, pOne);
        if (!hasTail) {
            AscendC::Reg::Store(statsAddr + MAX_STAT_CHUNKS + slot, sFold, 1);
        }
    }
    if (hasTail) { // 尾段 [nFull*VF_LEN_B32, elems)：已验证路径求 Σexp(x−m_k)，与折页和相加后写槽
        const int32_t alignTail = (tail + ONE_BLOCK_NUM_B32 - 1) / ONE_BLOCK_NUM_B32 * ONE_BLOCK_NUM_B32;
        LocalTensor<T1> tailView = xUb[off + nFull * VF_LEN_B32];
        LocalTensor<float> maxView = tmpUb[0];
        LocalTensor<float> expView = tmpUb[2 * ONE_BLOCK_NUM_B32];
        LocalTensor<float> tailSumView = tmpUb[11 * ONE_BLOCK_NUM_B32];
        // 先把 exp scratch 的 [0, alignTail) 清零：ComputeSubExpTail 以精确 tail 掩码写入，若按 alignTail
        // 掩码写则填充 lane 会带入尾块外的数据（其内容随 UB 残留变化，实测量级可达 exp(+50) 级污染 logS）
        uint32_t alignCount = static_cast<uint32_t>(alignTail);
        __VEC_SCOPE__
        {
            RegTensor<float> zeroReg;
            MaskReg pAlign = UpdateMask<float>(alignCount);
            AscendC::Reg::Duplicate(zeroReg, 0.0f);
            AscendC::Reg::StoreAlign((__ubuf__ float*)expView.GetPhyAddr(), zeroReg, pAlign);
        }
        ComputeSubExpTail<T1>(tailView, maxView, expView, tail, tail);
        uint32_t srcShape[2] = {1, static_cast<uint32_t>(alignTail)};
        AscendC::ReduceSum<float, AscendC::Pattern::Reduce::AR, true>(tailSumView, expView, srcShape, false);
        const uint32_t tailSumAddr = 11 * ONE_BLOCK_NUM_B32;
        __VEC_SCOPE__
        {
            RegTensor<float> sFoldReg, sTailReg, sOutReg;
            MaskReg pOne = CreateMask<float, MaskPattern::VL1>();
            AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(sFoldReg,
                                                                                 tmpAddr + ONE_BLOCK_NUM_B32);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(sTailReg,
                                                                                 tmpAddr + tailSumAddr);
            AscendC::Reg::Add(sOutReg, sFoldReg, sTailReg, pOne);
            AscendC::Reg::Store(statsAddr + MAX_STAT_CHUNKS + slot, sOutReg, 1);
        }
    }
}

// labelS==0 行末统计合并（<=MAX_STAT_CHUNKS 对为一批，寄存器内完成）：M1=max_k m_k、
// S1=Σ_k s_k*exp(m_k−M1)，再与运行 (M0,S0) 合并 M=max(M0,M1)、S=S0*exp(M0−M)+S1*exp(M1−M)；
// M 写 maxUb_、S 写 cacheStart_ 槽。批数 = CeilDiv(总 chunk 数, MAX_STAT_CHUNKS)。M1 的广播读取跨段
// （段内 Store->Load 不保证可见），S1 只在 lane 0 使用故无需广播。
template <typename T1, typename T2, uint64_t reduction, uint64_t isWeight, uint64_t labelS, uint64_t ignorex>
__aicore__ inline void CrossEntropyLossBigC<T1, T2, reduction, isWeight, labelS, ignorex>::MergeChunkStats(
    int32_t count, LocalTensor<float>& maxUb)
{
    LocalTensor<float> statsUb = chunkStatsUb_.Get<float>();
    LocalTensor<float> tmpUb = tmpUb_.Get<float>();
    LocalTensor<float> cacheUb = cacheUb_.Get<float>();
    auto statsAddr = (__ubuf__ float*)statsUb.GetPhyAddr();
    auto tmpAddr = (__ubuf__ float*)tmpUb.GetPhyAddr();
    auto maxUbAddr = (__ubuf__ float*)maxUb.GetPhyAddr();
    auto sSlot = (__ubuf__ float*)cacheUb.GetPhyAddr() + cacheStart_ * ONE_BLOCK_NUM_B32;
    uint32_t countLanes1 = static_cast<uint32_t>(count); // UpdateMask 为 POST_UPDATE，每次消费需独立副本
    uint32_t countLanes2 = static_cast<uint32_t>(count);
    {
        // 段 1：批内最大值 M1
        __VEC_SCOPE__
        {
            RegTensor<float> mReg, mBatch;
            MaskReg pCount = UpdateMask<float>(countLanes1);
            MaskReg pOne = CreateMask<float, MaskPattern::VL1>();
            AscendC::Reg::LoadAlign(mReg, statsAddr);
            AscendC::Reg::Reduce<AscendC::Reg::ReduceType::MAX>(mBatch, mReg, pCount);
            AscendC::Reg::StoreAlign(tmpAddr + ONE_BLOCK_NUM_B32, mBatch, pOne);
        }
    }
    __VEC_SCOPE__
    {
        RegTensor<float> mReg, sReg, mBrc, m0Reg, s0Reg, sBatch;
        RegTensor<float> dReg, eReg, tReg, t2Reg, mMerged, sMerged;
        MaskReg pCount = UpdateMask<float>(countLanes2);
        MaskReg pOne = CreateMask<float, MaskPattern::VL1>();
        AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(mBrc, tmpAddr + ONE_BLOCK_NUM_B32);
        AscendC::Reg::LoadAlign(mReg, statsAddr);
        AscendC::Reg::LoadAlign(sReg, statsAddr + MAX_STAT_CHUNKS);
        AscendC::Reg::Sub(dReg, mReg, mBrc, pCount);
        AscendC::Reg::Exp(eReg, dReg, pCount);
        AscendC::Reg::Mul(tReg, sReg, eReg, pCount);
        AscendC::Reg::Reduce<AscendC::Reg::ReduceType::SUM>(sBatch, tReg, pCount);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(m0Reg, maxUbAddr);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(s0Reg, sSlot);
        AscendC::Reg::Max(mMerged, m0Reg, mBrc, pOne);
        AscendC::Reg::Sub(dReg, m0Reg, mMerged, pOne);
        AscendC::Reg::Exp(eReg, dReg, pOne);
        AscendC::Reg::Mul(tReg, s0Reg, eReg, pOne);
        AscendC::Reg::Sub(dReg, mBrc, mMerged, pOne);
        AscendC::Reg::Exp(eReg, dReg, pOne);
        AscendC::Reg::Mul(t2Reg, sBatch, eReg, pOne); // S1 已在 lane 0，无需广播
        AscendC::Reg::Add(sMerged, tReg, t2Reg, pOne);
        AscendC::Reg::StoreAlign(maxUbAddr, mMerged, pOne);
        AscendC::Reg::StoreAlign(sSlot, sMerged, pOne);
    }
}

// labelS==0 chunk 原地输出：逐元素 (x−M)−log(S)（次序与冻结 ComputeSubLast 一致：先减行 max 再减 logS），
// b16 在寄存器内 Cast(RINT) 后以 DIST_PACK_B32 折叠写回该 chunk 输入所在 UB 区（dstOff 与 srcOff 同址即
// 原地），fp32 直接写回；逐元素读后写不改变语义与输出内存序。
template <typename T1, typename T2, uint64_t reduction, uint64_t isWeight, uint64_t labelS, uint64_t ignorex>
__aicore__ inline void CrossEntropyLossBigC<T1, T2, reduction, isWeight, labelS, ignorex>::ComputeLogProbChunk(
    LocalTensor<T1>& xUb, int32_t srcOff, int32_t elems, int32_t dstOff, LocalTensor<T1>& yUb,
    LocalTensor<float>& maxUb)
{
    LocalTensor<float> cacheUb = cacheUb_.Get<float>();
    const int32_t vfLenB32 = VF_LEN_B32;
    uint16_t repeatTimes = CeilDivision(elems, vfLenB32);
    uint32_t sreg = static_cast<uint32_t>(elems);
    auto xMaxPtr = (__ubuf__ float*)maxUb.GetPhyAddr();
    auto xSumPtr = (__ubuf__ float*)cacheUb.GetPhyAddr() + cacheStart_ * ONE_BLOCK_NUM_B32;
    auto srcUbAddr = (__ubuf__ T1*)xUb.GetPhyAddr() + srcOff;
    auto yAddrT1 = (__ubuf__ T1*)yUb.GetPhyAddr() + dstOff;
    auto yAddrF32 = (__ubuf__ float*)yUb.GetPhyAddr() + dstOff;
    __VEC_SCOPE__
    {
        RegTensor<float> maxReg, sumReg, logReg, srcRegFp32, subMaxReg, dstReg;
        RegTensor<T1> srcReg, dstRegB16;
        MaskReg maskAll = Reg::CreateMask<float, MaskPattern::ALL>();
        AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(maxReg, xMaxPtr);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(sumReg, xSumPtr);
        AscendC::Reg::Log(logReg, sumReg, maskAll);
        MaskReg pMask;
        for (uint16_t t = 0; t < repeatTimes; ++t) {
            pMask = UpdateMask<float>(sreg);
            AddrReg srcOffsetJ = AscendC::Reg::CreateAddrReg<T1>(t, vfLenB32);
            if constexpr (sizeof(T1) == 2) {
                AscendC::Reg::LoadAlign<T1, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(srcReg, srcUbAddr, srcOffsetJ);
                AscendC::Reg::Cast<float, T1, castB16ToB32>(srcRegFp32, srcReg, pMask);
            } else {
                AscendC::Reg::LoadAlign((RegTensor<T1>&)srcRegFp32, srcUbAddr, srcOffsetJ);
            }
            AscendC::Reg::Sub(subMaxReg, srcRegFp32, maxReg, pMask);
            AscendC::Reg::Sub(dstReg, subMaxReg, logReg, pMask);
            AddrReg dstOffset = AscendC::Reg::CreateAddrReg<T1>(t, vfLenB32);
            if constexpr (sizeof(T1) == 2) {
                AscendC::Reg::Cast<T1, float, castB32ToB16>(dstRegB16, dstReg, pMask);
                AscendC::Reg::StoreAlign<T1, AscendC::Reg::StoreDist::DIST_PACK_B32>(yAddrT1, dstRegB16, dstOffset,
                                                                                    pMask);
            } else {
                AscendC::Reg::StoreAlign(yAddrF32, dstReg, dstOffset, pMask);
            }
        }
    }
}

// labelS==0 行批末尾单次标量段：一次 VToS 读 targetUb 与 lossUb 中暂存的各行 lse，每行一次 inputGm_ 标量读
// x[row,t_j]，得 loss = x - lse 后写回 lossUb；weight/ignore 权重同段写回 weightUb；一次 SToV 返回向量域。
// 取代旧 GatherLoss 的每(行,块) VToS/SToV 对。
template <typename T1, typename T2, uint64_t reduction, uint64_t isWeight, uint64_t labelS, uint64_t ignorex>
__aicore__ inline void CrossEntropyLossBigC<T1, T2, reduction, isWeight, labelS, ignorex>::GatherLossBatch(
    int32_t nOnceCore, int64_t nOffset, LocalTensor<T2>& targetUb)
{
    LocalTensor<float> lossUb = lossUb_.Get<float>();
    VToS();
    for (int32_t jj = 0; jj < nOnceCore; jj++) {
        T2 index = targetUb.GetValue(jj);
        ASSERT((0 <= index && index < c_) && "Target is not in [0, C)");
        if constexpr (isWeight == 1) {
            LocalTensor<float> weightUb = weightUb_.Get<float>();
            float weightValue = 0.0f;
            if (index != ignoreData_) {
                weightValue = weightGm_.GetValue(index);
            }
            weightUb.SetValue(jj, weightValue);
        }
        if constexpr (reduction == 1 && isWeight == 0) {
            LocalTensor<float> weightUb = weightUb_.Get<float>();
            float weightValue = 1.0f;
            if (index == ignoreData_) {
                weightValue = 0.0f;
            }
            weightUb.SetValue(jj, weightValue);
        }
        if (index != ignoreData_) {
            int64_t xOffset = (nOffset + jj) * c_ + index;
            float xValue = 0.0f;
            if constexpr (std::is_same_v<T1, float>) {
                xValue = inputGm_.GetValue(xOffset);
            } else if constexpr (std::is_same_v<T1, half>) {
                xValue = static_cast<float>(inputGm_.GetValue(xOffset));
            } else {
                // BF16 位转换：后端不支持 bf16→fp32 标量 cast（"not support bf16 type cast"），
                // bfloat16_t 即等价 fp32 的高 16 位（与仓内 apply_centered_rms_prop 同模式）。
                auto bf16ToF32 = [](bfloat16_t v) -> float {
                    union {
                        uint16_t u;
                        bfloat16_t b;
                    } src;
                    src.b = v;
                    union {
                        uint32_t u;
                        float f;
                    } dst;
                    dst.u = static_cast<uint32_t>(src.u) << 16;
                    return dst.f;
                };
                xValue = bf16ToF32(inputGm_.GetValue(xOffset));
            }
            float lseValue = lossUb.GetValue(jj);
            lossUb.SetValue(jj, xValue - lseValue);
        }
    }
    SToV();
}

template <typename T1, typename T2, uint64_t reduction, uint64_t isWeight, uint64_t labelS, uint64_t ignorex>
__aicore__ inline void CrossEntropyLossBigC<T1, T2, reduction, isWeight, labelS, ignorex>::ComputeSoftAndSmooth(
    int64_t nOffset, int32_t j, LocalTensor<float>& maxUb, LocalTensor<float>& tmpUb, LocalTensor<T2>& targetUb)
{
    if constexpr (labelS == 0) {
        ComputeSubAndLoss(nOffset, j, maxUb, tmpUb, targetUb);
    } else {
        LocalTensor<float> tmpUb1 = tmpUb1_.Get<float>();
        ComputeEfSoftmaxTail(nOffset, j, tmpUb, tmpUb1, targetUb);
        ComputeEfSoftmaxAfter(nOffset, j, maxUb, tmpUb, targetUb);
    }
    if constexpr (labelS != 0) {
        VToS();
        LocalTensor<float> cacheUb = cacheUb_.Get<float>();
        float sumSmooth = cacheUb.GetValue(cacheStart_ * ONE_BLOCK_NUM_B32);
        LocalTensor<float> smoothUb = smoothUb_.Get<float>();
        smoothUb.SetValue(j, sumSmooth);
    }
}

template <typename T1, typename T2, uint64_t reduction, uint64_t isWeight, uint64_t labelS, uint64_t ignorex>
__aicore__ inline void CrossEntropyLossBigC<T1, T2, reduction, isWeight, labelS, ignorex>::Process()
{
    if (blockIdx_ > realCoreNum_) {
        return;
    }
    if constexpr (reduction != 0) {
        LocalTensor<float> clearUb = clearUb_.Get<float>();
        CleanRUb(clearUb);
    }
    LocalTensor<float> tmpUb = tmpUb_.Get<float>();
    LocalTensor<float> maxUb = maxUb_.Get<float>();
    LocalTensor<float> sumUb = sumUb_.Get<float>();
    LocalTensor<float> lossUb = lossUb_.Get<float>();
    LocalTensor<T1> lossUbT1 = lossUb_.Get<T1>();
    for (int32_t i = 0; i < nLoopNum_; i++) {
        int32_t nOnceCore = (i == (nLoopNum_ - 1) && (nOnceCoreTail_ != 0)) ? nOnceCoreTail_ : nOnceCore_;
        LocalTensor<T2> targetUb = targetInQueue_.AllocTensor<T2>();
        int64_t nOffset = nOffsetStart_ + i * nOnceCore_;
        DataCopyTarget(nOnceCore, nOffset, targetUb);
        targetInQueue_.EnQue(targetUb);
        targetUb = targetInQueue_.DeQue<T2>();
        for (int32_t j = 0; j < nOnceCore; j++) {
            if constexpr (labelS == 0) {
                batchRows_ = nOnceCore; // 行间驻留预取的本批行数上界（仅传参，不改行循环迭代空间）
            }
            CleanMaxUb(maxUb);
            if constexpr (labelS == 0) {
                // 两遍式：pass1 在线 max+sumexp（x 第 1 遍 GM 读）→ 行尾 lse epilogue → pass2 logProb 输出（x 第 2 遍 GM 读）
                ComputeOnlineMaxSum(nOffset, j, maxUb, tmpUb, sumUb);
                ComputeLseEpilogue(j, maxUb);
                ComputeLogProbOut(nOffset, j, maxUb);
            } else {
                ComputeMax(nOffset, j, maxUb);
                ComputeReduceTail(nOffset, j, maxUb, tmpUb, sumUb);
                ComputeReduceAfter(nOffset, j, maxUb, tmpUb, sumUb);
                ComputeSoftAndSmooth(nOffset, j, maxUb, tmpUb, targetUb);
            }
        }
        if constexpr (labelS == 0) {
            GatherLossBatch(nOnceCore, nOffset, targetUb);
        }
        if constexpr (labelS != 0) {
            SToV();
        }
        ComputeMul(nOnceCore, targetUb, lossUb);
        targetInQueue_.FreeTensor(targetUb);
        if constexpr (reduction != 0) {
            ComputeReduceN(lossUb, nOnceCore);
        } else {
            if constexpr (labelS != 0) {
                LocalTensor<float> smoothUb = smoothUb_.Get<float>();
                ComputeMulAdd(lossUb, smoothUb, lossUbT1, nOnceCore);
            }
            VToMte3();
            DataCopyOut0(nOnceCore, nOffset, lossUbT1);
        }
    }
    if constexpr (reduction != 0) {
        int32_t offsetWorkSpace = blockIdx_ * CONST_32;
        VToMte3();
        DataCopyWorkspace(offsetWorkSpace);
        SyncAll();
        ComputeNLast(tmpUb);
    }
}
} // namespace CrossEntropyLoss
#endif // namespace CrossEntropyLossBigC
