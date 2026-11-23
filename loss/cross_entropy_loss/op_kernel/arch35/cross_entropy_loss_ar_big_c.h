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
    // labelS==0 行段化 UB 驻留：驻留前缀装载（GM->UB 直拷）、chunk 粒度在线统计与 chunk 输出 helper
    __aicore__ inline void PrefetchResidentSeg(int64_t rowBase);
    __aicore__ inline void LoadResidentSeg(int64_t rowBase);
    __aicore__ inline void ResidentMaxSum(LocalTensor<T1>& xUb, int32_t elems, LocalTensor<float>& maxUb);
    __aicore__ inline void ChunkMaxSum(LocalTensor<T1>& xUb, int32_t off, int32_t elems, LocalTensor<float>& maxUb,
                                       LocalTensor<float>& tmpUb, LocalTensor<float>& sumUb);
    __aicore__ inline void ComputeLogProbChunk(LocalTensor<T1>& xUb, int32_t off, int32_t elems,
                                               LocalTensor<float>& maxUb, LocalTensor<T1>& yLocal);
    __aicore__ inline int32_t TmpUbElems() const;
    __aicore__ inline int32_t ResidentCapElems() const;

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
    // 行段 UB 驻留预算（book-950 950:0018 reported 口径 253,952B，保守于 0209 分配器上界 262,144B）：推导不读运行
    // 环境、无 SKU/型号判断；fp32/fp16 实例化按 sizeof(T1) 自动降/同驻留比例。
    static constexpr int32_t UB_BUDGET_BYTES = 253952;
    static constexpr int32_t SMALL_BUF_RESERVE_BYTES = 2048; // max/sum/cache/loss/target/weight/clear 等小缓冲预留
    static constexpr int32_t CHUNK_ELEMS = 4096; // 流区 chunk：32B 对齐，64 个满 VReg 段（fp32 VL=64）
    static constexpr int32_t ALIGN32_ELEMS = ONE_BLOCK_SIZE / static_cast<int32_t>(sizeof(T1));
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
    TBuf<QuePosition::VECCALC> residentUb_; // labelS==0: 行前缀驻留缓冲，贯穿 pass1 统计与 pass2 输出
    TBuf<QuePosition::VECCALC> mPrevUb_; // labelS==0: chunk 递推 m_prev 暂存槽（GetRowMax 前自 maxUb 读出）
    int64_t residentIssuedRowBase_ = -1; // labelS==0: residentUb_ 当前已装载/在途的行基址（-1=无）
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
    // labelS==0 行段化 UB 驻留：流区 CHUNK 双缓冲（inputQueue_/outQueue_ 深度 2）+ 驻留前缀 RES=min(c_,
    // ResidentCapElems())（c_<=RES 时整行驻留，pass2 零 GM 重读）+ mPrev 递推槽；tmpUb 取 CHUNK 与 ComputeNLast
    // 复用需求的较大者（见 TmpUbElems）。labelS!=0 实例化保持原 onceC_ 尺寸路径（兄弟分支字节不变）。
    if constexpr (labelS == 0) {
        pipe_->InitBuffer(inputQueue_, bufferNum, CHUNK_ELEMS * sizeof(T1));
        pipe_->InitBuffer(outQueue_, bufferNum, CHUNK_ELEMS * sizeof(T1));
        const int32_t resElems = c_ < ResidentCapElems() ? c_ : ResidentCapElems();
        pipe_->InitBuffer(residentUb_, resElems * sizeof(T1));
        pipe_->InitBuffer(mPrevUb_, ONE_BLOCK_SIZE);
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
        pipe_->InitBuffer(tmpUb_, TmpUbElems() * sizeof(float)); // chunk exp 暂存 + ComputeNLast 复用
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

// labelS==0 chunk 级 exp 暂存尺寸：取 CHUNK_ELEMS 与 ComputeNLast 复用需求（reduction!=0 时 Process 尾段经冻结
// 的 ComputeNLast(tmpUb) 以 realCoreNum_*3 个 32B 槽布局复用该缓冲）的较大者；reduction==0 时恒为 CHUNK_ELEMS。
template <typename T1, typename T2, uint64_t reduction, uint64_t isWeight, uint64_t labelS, uint64_t ignorex>
__aicore__ inline int32_t CrossEntropyLossBigC<T1, T2, reduction, isWeight, labelS, ignorex>::TmpUbElems() const
{
    int32_t tmpElems = CHUNK_ELEMS;
    if constexpr (reduction != 0) {
        const int32_t nlastElems = realCoreNum_ * ONE_BLOCK_NUM_B32 * 3;
        if (nlastElems > tmpElems) {
            tmpElems = nlastElems;
        }
    }
    return tmpElems;
}

// labelS==0 驻留容量推导：RES 上限 = (UB_BUDGET_BYTES − 流区footprint − 小缓冲预留)/sizeof(T1) 按 32B 对齐下取整。
// 流区footprint = inputQueue(2×CHUNK)+outQueue(2×CHUNK)+tmpUb（TmpUbElems），除 tmpUb 的 ComputeNLast 复用项外
// 全部为编译期推导；推导内无 SKU/型号判断。c_ <= RES 时整行驻留（pass2 零 GM 重读，覆盖冻结功能子集小 C 用例）。
template <typename T1, typename T2, uint64_t reduction, uint64_t isWeight, uint64_t labelS, uint64_t ignorex>
__aicore__ inline int32_t CrossEntropyLossBigC<T1, T2, reduction, isWeight, labelS, ignorex>::ResidentCapElems() const
{
    const int32_t streamBytes =
        CHUNK_ELEMS * 4 * static_cast<int32_t>(sizeof(T1)) + TmpUbElems() * static_cast<int32_t>(sizeof(float));
    const int32_t cap = (UB_BUDGET_BYTES - streamBytes - SMALL_BUF_RESERVE_BYTES) / static_cast<int32_t>(sizeof(T1));
    return cap / ALIGN32_ELEMS * ALIGN32_ELEMS;
}

// labelS==0 驻留段装载（预取形式）：行前缀 [0,resElems) 一次 GM->UB 直拷，仅发出不等待（文件内 ComputeNLast 同
// 模式的 DataCopyPad）。residentUb_ 为裸 TBuf（无 TQue 自动跨管道同步），重写前须显式等待向量侧历史读完成
// （V->MTE2 drain，与 TQue freeBufEvt 同语义），否则行批内下一行装载会与本行 pass2 的驻留读竞争（实测输出行错位
// 一行/混写）。预取时机选在 pass2 流区尾段，使拷贝与流区尾 chunk 计算/标量 gather 段重叠，消除行界 MTE2 空泡。
template <typename T1, typename T2, uint64_t reduction, uint64_t isWeight, uint64_t labelS, uint64_t ignorex>
__aicore__ inline void CrossEntropyLossBigC<T1, T2, reduction, isWeight, labelS, ignorex>::PrefetchResidentSeg(
    int64_t rowBase)
{
    const int32_t resCap = ResidentCapElems();
    const int32_t resElems = c_ < resCap ? c_ : resCap;
    LocalTensor<T1> residentUb = residentUb_.Get<T1>();
    event_t eventIdVToMte2 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE2));
    SetFlag<HardEvent::V_MTE2>(eventIdVToMte2);
    WaitFlag<HardEvent::V_MTE2>(eventIdVToMte2);
    copyParams.blockLen = resElems * sizeof(T1);
    AscendC::DataCopyPad(residentUb, inputGm_[rowBase], copyParams, padParams_);
    residentIssuedRowBase_ = rowBase;
}

// labelS==0 驻留段装载（同步形式）：预取 + Mte2ToV 等待拷贝完成后再交向量侧使用。
template <typename T1, typename T2, uint64_t reduction, uint64_t isWeight, uint64_t labelS, uint64_t ignorex>
__aicore__ inline void CrossEntropyLossBigC<T1, T2, reduction, isWeight, labelS, ignorex>::LoadResidentSeg(
    int64_t rowBase)
{
    if (residentIssuedRowBase_ != rowBase) {
        PrefetchResidentSeg(rowBase);
    }
    Mte2ToV();
}

// labelS==0 chunk 统计：m_prev 在 GetRowMax 之前自 maxUb 读出暂存（GetRowMax 后 maxUb 即 m_cur），块内以
// exp(x-m_cur) 求 s_k（ReduceSum AR）后做在线递推 S = S*exp(m_prev-m_cur)+s_k；S 仅驻 cacheStart_ 槽（恒有效），
// 不访问其前一槽（ONE_BLOCK_NUM_B32 间隔），单 chunk 行算术上退化为 S=s_0（0*exp(MIN-m_0)+s_0）。
template <typename T1, typename T2, uint64_t reduction, uint64_t isWeight, uint64_t labelS, uint64_t ignorex>
__aicore__ inline void CrossEntropyLossBigC<T1, T2, reduction, isWeight, labelS, ignorex>::ChunkMaxSum(
    LocalTensor<T1>& xUb, int32_t off, int32_t elems, LocalTensor<float>& maxUb, LocalTensor<float>& tmpUb,
    LocalTensor<float>& sumUb)
{
    LocalTensor<float> cacheUb = cacheUb_.Get<float>();
    LocalTensor<float> mPrevUb = mPrevUb_.Get<float>();
    __ubuf__ float* sSlot = (__ubuf__ float*)cacheUb.GetPhyAddr() + cacheStart_ * ONE_BLOCK_NUM_B32;
    __ubuf__ float* mPrevAddr = (__ubuf__ float*)mPrevUb.GetPhyAddr();
    __ubuf__ float* maxUbAddr = (__ubuf__ float*)maxUb.GetPhyAddr();
    __ubuf__ float* sumUbAddr = (__ubuf__ float*)sumUb.GetPhyAddr();
    LocalTensor<T1> xView = xUb[off];
    int32_t alignC = (elems + ONE_BLOCK_NUM_B32 - 1) / ONE_BLOCK_NUM_B32 * ONE_BLOCK_NUM_B32;
    {
        __VEC_SCOPE__
        {
            RegTensor<float> mPrevReg;
            MaskReg pOne = CreateMask<float, MaskPattern::VL1>();
            AscendC::Reg::LoadAlign(mPrevReg, maxUbAddr);
            AscendC::Reg::StoreAlign(mPrevAddr, mPrevReg, pOne);
        }
    }
    GetRowMax<T1>(elems, maxUb, xView);
    ComputeSubExpTail<T1>(xView, maxUb, tmpUb, elems, alignC);
    uint32_t srcShape[2] = {1, static_cast<uint32_t>(alignC)};
    AscendC::ReduceSum<float, AscendC::Pattern::Reduce::AR, true>(sumUb, tmpUb, srcShape, false);
    __VEC_SCOPE__
    {
        RegTensor<float> sReg, mPrevReg, mCurReg, sNewReg, subReg, expReg, mulReg, addReg;
        MaskReg pOne = CreateMask<float, MaskPattern::VL1>();
        AscendC::Reg::LoadAlign(sNewReg, sumUbAddr);
        AscendC::Reg::LoadAlign(mPrevReg, mPrevAddr);
        AscendC::Reg::LoadAlign(mCurReg, maxUbAddr);
        AscendC::Reg::LoadAlign(sReg, sSlot);
        AscendC::Reg::Sub(subReg, mPrevReg, mCurReg, pOne);
        AscendC::Reg::Exp(expReg, subReg, pOne);
        AscendC::Reg::Mul(mulReg, sReg, expReg, pOne);
        AscendC::Reg::Add(addReg, mulReg, sNewReg, pOne);
        AscendC::Reg::StoreAlign(sSlot, addReg, pOne);
    }
}

// labelS==0 驻留段统计：整段一次 GetRowMax 求段内最大值 m_res 后，按满 VReg 段在寄存器内折页累加
// Σ exp(x−m_res)（免 chunk 级 exp 暂存/ReduceSum/在线递推开销），结果累入 cacheStart_ 槽；不足一个 VReg 的
// 尾段不经本折叠（掩码尾段语义未验），由调用方转经已验证的 ChunkMaxSum 路径处理。流区在线递推自 maxUb(=m_res)
// 续算，S 代数上等价于逐 chunk 在线递推（仅 fp32 求和序变化，与冻结契约同类已验收口径）。
template <typename T1, typename T2, uint64_t reduction, uint64_t isWeight, uint64_t labelS, uint64_t ignorex>
__aicore__ inline void CrossEntropyLossBigC<T1, T2, reduction, isWeight, labelS, ignorex>::ResidentMaxSum(
    LocalTensor<T1>& xUb, int32_t elems, LocalTensor<float>& maxUb)
{
    LocalTensor<float> cacheUb = cacheUb_.Get<float>();
    __ubuf__ float* sSlot = (__ubuf__ float*)cacheUb.GetPhyAddr() + cacheStart_ * ONE_BLOCK_NUM_B32;
    auto maxUbAddr = (__ubuf__ float*)maxUb.GetPhyAddr();
    auto srcUbAddr = (__ubuf__ T1*)xUb.GetPhyAddr();
    int32_t vfLenB32 = VF_LEN_B32;
    uint16_t fullRepeats = static_cast<uint16_t>(elems / vfLenB32); // 仅满 VReg 段，全宽掩码
    GetRowMax<T1>(elems, maxUb, xUb);
    __VEC_SCOPE__
    {
        RegTensor<float> maxReg, srcRegFp32, subReg, expReg, accReg, sReg, sumReg;
        RegTensor<T1> srcReg;
        MaskReg maskAll = Reg::CreateMask<float, MaskPattern::ALL>();
        MaskReg pOne = CreateMask<float, MaskPattern::VL1>();
        AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(maxReg, maxUbAddr);
        AscendC::Reg::Duplicate(accReg, 0.0f);
        for (uint16_t t = 0; t < fullRepeats; ++t) {
            AddrReg srcOffsetJ = AscendC::Reg::CreateAddrReg<T1>(t, vfLenB32);
            if constexpr (sizeof(T1) == 2) {
                AscendC::Reg::LoadAlign<T1, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(srcReg, srcUbAddr, srcOffsetJ);
                AscendC::Reg::Cast<float, T1, castB16ToB32>(srcRegFp32, srcReg, maskAll);
            } else {
                AscendC::Reg::LoadAlign((RegTensor<T1>&)srcRegFp32, srcUbAddr, srcOffsetJ);
            }
            AscendC::Reg::Sub(subReg, srcRegFp32, maxReg, maskAll);
            AscendC::Reg::Exp(expReg, subReg, maskAll);
            AscendC::Reg::Add(accReg, accReg, expReg, maskAll);
        }
        AscendC::Reg::Reduce<AscendC::Reg::ReduceType::SUM>(sumReg, accReg, maskAll);
        AscendC::Reg::LoadAlign(sReg, sSlot);
        AscendC::Reg::Add(sReg, sReg, sumReg, pOne);
        AscendC::Reg::StoreAlign(sSlot, sReg, pOne);
    }
}

// labelS==0 pass1：行段化在线融合 max+sumexp。驻留前缀 [0,RES)（RES=min(c_,ResidentCapElems())）整段经
// LoadResidentSeg 一次装载 UB 贯穿两阶段，统计时不发起 GM 读；流区 [RES,C) 按 CHUNK 双缓冲恰好 1 遍 GM 读
// （MTE2 拷贝与 VEC 统计按 chunk 交替）。x 流区每元素仅读一次，驻留段全程零 GM 读。
template <typename T1, typename T2, uint64_t reduction, uint64_t isWeight, uint64_t labelS, uint64_t ignorex>
__aicore__ inline void CrossEntropyLossBigC<T1, T2, reduction, isWeight, labelS, ignorex>::ComputeOnlineMaxSum(
    int64_t nOffset, int32_t j, LocalTensor<float>& maxUb, LocalTensor<float>& tmpUb, LocalTensor<float>& sumUb)
{
    LocalTensor<float> cacheUb = cacheUb_.Get<float>();
    __ubuf__ float* sSlot = (__ubuf__ float*)cacheUb.GetPhyAddr() + cacheStart_ * ONE_BLOCK_NUM_B32;
    const int32_t resCap = ResidentCapElems();
    const int32_t resElems = c_ < resCap ? c_ : resCap;
    {
        __VEC_SCOPE__
        {
            RegTensor<float> initReg;
            MaskReg pOne = CreateMask<float, MaskPattern::VL1>();
            AscendC::Reg::Duplicate(initReg, 0.0f);
            AscendC::Reg::StoreAlign(sSlot, initReg, pOne);
        }
    }
    LoadResidentSeg((nOffset + j) * c_);
    LocalTensor<T1> residentUb = residentUb_.Get<T1>();
    {
        // 驻留段：满 VReg 段走寄存器折页累加，不足一个 VReg 的尾段转经已验证的 ChunkMaxSum 路径
        const int32_t vfLenB32 = VF_LEN_B32;
        const int32_t foldElems = resElems / vfLenB32 * vfLenB32;
        ResidentMaxSum(residentUb, resElems, maxUb); // GetRowMax 覆盖整段, 折页仅累计满段
        if (resElems > foldElems) {
            ChunkMaxSum(residentUb, foldElems, resElems - foldElems, maxUb, tmpUb, sumUb);
        }
    }
    const int32_t streamElems = c_ - resElems;
    const int32_t nChunks = (streamElems + CHUNK_ELEMS - 1) / CHUNK_ELEMS;
    if (nChunks > 0) {
        const int64_t streamBase = (nOffset + j) * c_ + resElems;
        {
            LocalTensor<T1> inputUB = inputQueue_.AllocTensor<T1>();
            DataCopyInputx(streamElems < CHUNK_ELEMS ? streamElems : CHUNK_ELEMS, streamBase, inputUB);
            inputQueue_.EnQue(inputUB);
        }
        for (int32_t ck = 0; ck < nChunks; ck++) {
            int32_t off = ck * CHUNK_ELEMS;
            int32_t elems = streamElems - off >= CHUNK_ELEMS ? CHUNK_ELEMS : streamElems - off;
            LocalTensor<T1> inputUB = inputQueue_.DeQue<T1>();
            if (ck + 1 < nChunks) { // 预取下一 chunk：MTE2 拷贝与 VEC 统计按 chunk 交替（950:0012）
                int32_t remain = streamElems - (ck + 1) * CHUNK_ELEMS;
                LocalTensor<T1> nextUB = inputQueue_.AllocTensor<T1>();
                DataCopyInputx(remain >= CHUNK_ELEMS ? CHUNK_ELEMS : remain, streamBase + (ck + 1) * CHUNK_ELEMS,
                               nextUB);
                inputQueue_.EnQue(nextUB);
            }
            ChunkMaxSum(inputUB, 0, elems, maxUb, tmpUb, sumUb);
            inputQueue_.FreeTensor(inputUB);
        }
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

// labelS==0 b16 chunk 输出：驻留/流区共用的逐元素 (x-max)-log(S) 计算，寄存器内 Cast(RINT) 后以
// DIST_PACK_B32 折叠写入输出队列 chunk，取消独立 AscendC::Cast 的 UB 往返；运算次序与冻结的 ComputeSubLast 一致。
template <typename T1, typename T2, uint64_t reduction, uint64_t isWeight, uint64_t labelS, uint64_t ignorex>
__aicore__ inline void CrossEntropyLossBigC<T1, T2, reduction, isWeight, labelS, ignorex>::ComputeLogProbChunk(
    LocalTensor<T1>& xUb, int32_t off, int32_t elems, LocalTensor<float>& maxUb, LocalTensor<T1>& yLocal)
{
    LocalTensor<float> cacheUb = cacheUb_.Get<float>();
    int32_t vfLenB32 = VF_LEN_B32;
    uint16_t repeatTimes = CeilDivision(elems, vfLenB32);
    uint32_t sreg = elems;
    auto xMaxPtr = (__ubuf__ float*)maxUb.GetPhyAddr();
    auto xSumPtr = (__ubuf__ float*)cacheUb.GetPhyAddr() + cacheStart_ * ONE_BLOCK_NUM_B32;
    auto srcUbAddr = (__ubuf__ T1*)xUb.GetPhyAddr() + off;
    auto yAddrT1 = (__ubuf__ T1*)yLocal.GetPhyAddr();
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
            AscendC::Reg::LoadAlign<T1, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(srcReg, srcUbAddr, srcOffsetJ);
            AscendC::Reg::Cast<float, T1, castB16ToB32>(srcRegFp32, srcReg, pMask);
            AscendC::Reg::Sub(subMaxReg, srcRegFp32, maxReg, pMask);
            AscendC::Reg::Sub(dstReg, subMaxReg, logReg, pMask);
            AscendC::Reg::Cast<T1, float, castB32ToB16>(dstRegB16, dstReg, pMask);
            AddrReg dstOffset = AscendC::Reg::CreateAddrReg<T1>(t, vfLenB32);
            AscendC::Reg::StoreAlign<T1, AscendC::Reg::StoreDist::DIST_PACK_B32>(yAddrT1, dstRegB16, dstOffset,
                                                                                pMask);
        }
    }
}

// labelS==0 pass2：行段化输出。驻留段 [0,RES) 数据源为 UB 驻留缓冲直接重算（零 GM 重读，驻留段无 DataCopyInputx
// 调用），流区 [RES,C) 恰好重读 1 遍 GM（第 2 遍）按 CHUNK 双缓冲流过；输出内存序 [0,C) 升序保持（驻留段先写、
// 流区后写）。fp32 直接经冻结的 ComputeSubLast 写输出队列；b16 经 ComputeLogProbChunk 寄存器折叠写入。
template <typename T1, typename T2, uint64_t reduction, uint64_t isWeight, uint64_t labelS, uint64_t ignorex>
__aicore__ inline void CrossEntropyLossBigC<T1, T2, reduction, isWeight, labelS, ignorex>::ComputeLogProbOut(
    int64_t nOffset, int32_t j, LocalTensor<float>& maxUb)
{
    const int64_t rowBase = (nOffset + j) * c_;
    const int32_t resCap = ResidentCapElems();
    const int32_t resElems = c_ < resCap ? c_ : resCap;
    LocalTensor<T1> residentUb = residentUb_.Get<T1>();
    LocalTensor<float> cacheUb = cacheUb_.Get<float>();
    for (int32_t off = 0; off < resElems; off += CHUNK_ELEMS) {
        int32_t elems = resElems - off >= CHUNK_ELEMS ? CHUNK_ELEMS : resElems - off;
        LocalTensor<T1> yLocal = outQueue_.AllocTensor<T1>();
        if constexpr (sizeof(T1) == sizeof(float)) {
            LocalTensor<float> yLocalB32 = yLocal.template ReinterpretCast<float>();
            LocalTensor<T1> xView = residentUb[off];
            ComputeSubLast(xView, yLocalB32, maxUb, cacheUb, elems);
        } else {
            ComputeLogProbChunk(residentUb, off, elems, maxUb, yLocal);
        }
        outQueue_.EnQue<T1>(yLocal);
        yLocal = outQueue_.DeQue<T1>();
        DataCopyOut1(elems, rowBase + off, yLocal);
        outQueue_.FreeTensor(yLocal);
    }
    const int32_t streamElems = c_ - resElems;
    const int32_t nChunks = (streamElems + CHUNK_ELEMS - 1) / CHUNK_ELEMS;
    if (nChunks > 0) {
        const int64_t streamBase = rowBase + resElems;
        {
            LocalTensor<T1> inputUB = inputQueue_.AllocTensor<T1>();
            DataCopyInputx(streamElems < CHUNK_ELEMS ? streamElems : CHUNK_ELEMS, streamBase, inputUB);
            inputQueue_.EnQue(inputUB);
        }
        for (int32_t ck = 0; ck < nChunks; ck++) {
            int32_t off = ck * CHUNK_ELEMS;
            int32_t elems = streamElems - off >= CHUNK_ELEMS ? CHUNK_ELEMS : streamElems - off;
            LocalTensor<T1> inputUB = inputQueue_.DeQue<T1>();
            if (ck + 1 < nChunks) { // 预取下一 chunk：MTE2 拷贝与 VEC 输出计算按 chunk 交替（950:0012）
                int32_t remain = streamElems - (ck + 1) * CHUNK_ELEMS;
                LocalTensor<T1> nextUB = inputQueue_.AllocTensor<T1>();
                DataCopyInputx(remain >= CHUNK_ELEMS ? CHUNK_ELEMS : remain, streamBase + (ck + 1) * CHUNK_ELEMS,
                               nextUB);
                inputQueue_.EnQue(nextUB);
            } else if (j + 1 < nOnceCore_) {
                // 行尾预取下一行驻留段：拷贝在 MTE2 队列中位于全部流区拷贝之后，与流区尾 chunk 计算及批尾
                // 标量 gather 段重叠，消除行界驻留装载的 MTE2 空泡
                PrefetchResidentSeg((nOffset + j + 1) * c_);
            }
            LocalTensor<T1> yLocal = outQueue_.AllocTensor<T1>();
            if constexpr (sizeof(T1) == sizeof(float)) {
                LocalTensor<float> yLocalB32 = yLocal.template ReinterpretCast<float>();
                ComputeSubLast(inputUB, yLocalB32, maxUb, cacheUb, elems);
            } else {
                ComputeLogProbChunk(inputUB, 0, elems, maxUb, yLocal);
            }
            outQueue_.EnQue<T1>(yLocal);
            yLocal = outQueue_.DeQue<T1>();
            DataCopyOut1(elems, streamBase + off, yLocal);
            outQueue_.FreeTensor(yLocal);
            inputQueue_.FreeTensor(inputUB);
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
