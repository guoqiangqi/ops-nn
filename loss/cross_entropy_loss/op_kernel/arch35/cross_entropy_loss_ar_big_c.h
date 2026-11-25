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

template <typename T1, typename T2, uint64_t reduction, uint64_t isWeight, uint64_t labelS, uint64_t ignorex, uint64_t legacyOnly = 0>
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
    // labelS==0 行段 UB 驻留 v3.1：24KB 粒度滚动填充（行间预取）、GetRowMax running max + 单累加器折页统计
    // （驻留区按 STAT_GROUP_CHUNKS=2 个连续 chunk 为一个统计单元）、原地输出
    __aicore__ inline void FillResidentBlocks(int64_t rowBase, int32_t firstBlock, int32_t numBlocks);
    __aicore__ inline void EmitResidentFillQuota(int64_t nextRowBase, int32_t quota);
    __aicore__ inline void ChunkFoldStats(LocalTensor<T1>& xUb, int32_t off, int32_t elems, int32_t slot);
    __aicore__ inline void MergeChunkStats(int32_t count, LocalTensor<float>& maxUb);
    __aicore__ inline void ComputeLogProbChunk(LocalTensor<T1>& xUb, int32_t srcOff, int32_t elems, int32_t dstOff,
                                               LocalTensor<T1>& yUb, LocalTensor<float>& maxUb);
    // labelS==0 小 C 回退路由：整行不跨 chunk（cLoopTimes<=1）时驻留/流式结构没有字节收益、每行固定开销更高，
    // 回退基线三遍式实现（原语义/原 onceC_ 尺寸 UB 布局）。谓词只读运行期 tiling（C/cOnceNum/cLoopTimes），
    // 不含 case/shape 白名单、SKU 或运行环境判断；不满足时一律走优化路径。
    __aicore__ inline bool LegacySmallCRoute() const;
    // 行循环体（批内）：legacy = 基线三遍式；optimized = labelS==0 两遍式。抽成函数使 constexpr 变体
    // （legacyOnly=1，host 路由到 schId=3）的行循环内没有任何路由分支。
    __aicore__ inline void RunLegacyRows(int64_t nOffset, int32_t nOnceCore, LocalTensor<float>& maxUb,
                                         LocalTensor<float>& tmpUb, LocalTensor<float>& sumUb,
                                         LocalTensor<T2>& targetUb);
    __aicore__ inline void RunOptimizedRows(int64_t nOffset, int32_t nOnceCore, LocalTensor<float>& maxUb,
                                            LocalTensor<float>& tmpUb, LocalTensor<float>& sumUb);
    __aicore__ inline int32_t TmpUbElems() const;
    __aicore__ inline int32_t ResidentCapElems() const;
    __aicore__ inline int32_t ResidentElems() const;
    __aicore__ inline int32_t StreamChunkElems() const;
    // labelS==0 v4.1：行跨核切分（2 核/行、半行整驻留 12 槽环、pair-local tagged 单 8B 交换、2-chunk 单元）
    __aicore__ inline bool V41Eligible() const;
    __aicore__ inline int32_t V41Rows() const;
    __aicore__ inline int32_t V41Pairs() const;
    __aicore__ inline int32_t V41Rounds() const;
    __aicore__ inline int32_t V41ChunkElems() const;
    __aicore__ inline int32_t V41ChunkLen(int32_t k) const;
    __aicore__ inline int32_t V41SlotOf(int32_t chunk) const;
    __aicore__ inline LocalTensor<T1> V41SlotTensor(int32_t slot, LocalTensor<T1>& resUb, LocalTensor<T1>& aux0,
                                                    LocalTensor<T1>& aux1) const;
    __aicore__ inline void V41FillUnit(int32_t g, LocalTensor<T1>& resUb, LocalTensor<T1>& aux0,
                                       LocalTensor<T1>& aux1);
    __aicore__ inline void V41StatsUnit(int32_t t, int32_t u, int32_t& slots, LocalTensor<T1>& resUb,
                                        LocalTensor<T1>& aux0, LocalTensor<T1>& aux1);
    __aicore__ inline void V41OutUnit(int32_t t, int32_t u, int32_t totalUnits, LocalTensor<float>& maxUb,
                                      LocalTensor<T1>& resUb, LocalTensor<T1>& aux0, LocalTensor<T1>& aux1);
    __aicore__ inline void V41Exchange(int32_t t, float mOwn, float sOwn, __gm__ uint64_t* myExch,
                                       __gm__ uint64_t* partExch, LocalTensor<float>& statsUb);
    __aicore__ inline void V41MergeHalf(LocalTensor<float>& maxUb);
    __aicore__ inline void GatherLossV41(int32_t nOwned, int32_t firstOwnedPos, LocalTensor<T2>& targetUb);
    __aicore__ inline void RunHalfRowV41();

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
    // v3 折页统计不需要 exp fp32 scratch（UB 账与 v2 逐字节一致）。
    // 预算内 = inputQueue 2×STREAM_CHUNK_BYTES + tmpUb(ComputeNLast 口径 realCoreNum*3*32B) + 小缓冲预留
    // + 驻留前缀（RES，512B 对齐下取整）。推导只读 tiling 的 realCoreNum_ 与 sizeof(T1)，无 SKU/型号判断。
    static constexpr int32_t UB_BUDGET_BYTES = 253952;
    static constexpr int32_t STREAM_CHUNK_BYTES = 24576; // v3.1 粒度 24KB（16KB×深度2 是 1:1 读写唯一低谷点）
    static constexpr int32_t SMALL_BUF_RESERVE_BYTES = 4096;
    static constexpr int32_t RES_ALIGN_BYTES = 512;
    static constexpr int32_t MAX_STAT_CHUNKS = VF_LEN_B32; // 折页统计槽数 = 行末合并批上限（64 对/批）
    static constexpr int32_t STAT_GROUP_CHUNKS = 2;        // 驻留区统计单元 = 连续 2 个 chunk（residentUb_ 内连续）
    static constexpr int32_t FILL_GROUP_BLOCKS = 4;        // 驻留填充事件组粒度（RES 上界 14 块 → 4 组）
    static constexpr int32_t FILL_EVT_NUM = 6;
    TBuf<QuePosition::VECCALC> residentUb_;   // labelS==0 驻留前缀（贯穿 pass1 统计与 pass2 原地输出）
    TBuf<QuePosition::VECCALC> chunkStatsUb_; // labelS==0 折页统计槽：m[0..MAX-1] + s[MAX..2*MAX-1]
    // labelS==0 v4.1 布局常量：12 槽全局环，槽宽 19,360B（12*19,360=232,320B = residentUb_ 10 槽 193,600B +
    // inputQueue_ 2 槽 38,720B，v3.1 才用 inputQueue_，运行期互斥）；半行 = c_/2 元素、nChunks<=8（偶数，2-chunk 单元
    // 与轮对齐）。交换槽：(m,s) 单条 8B 旁路写/读，**128B 槽距**（独占 1 条 DCache line；G0 实测 64B 槽距陈旧），
    // tag 占 m 的 fp32 位型低 13 位（sizeof(T1)==2 时恒零），载荷与标志同一事务 ⇒ 无 DSB/无栅栏。
    static constexpr int32_t V41_CHUNK_BYTES = 19360;
    static constexpr int32_t V41_SLOTS = 12;
    static constexpr int32_t V41_RESIDENT_SLOTS = 10;    // residentUb_ 内槽数（其余 2 槽取 inputQueue_ 两个 buffer）
    static constexpr int32_t V41_CHUNKS_MAX = 8;         // 半行 chunk 数上限（须为偶数）
    static constexpr int32_t V41_UNIT_CHUNKS = 2;        // 2-chunk 统计/输出单元
    static constexpr int32_t V41_UNITS_PER_ROUND = 4;    // = V41_CHUNKS_MAX / V41_UNIT_CHUNKS
    static constexpr int32_t V41_EVT_LAG_UNITS = 6;      // 槽复用相位：6 单元 = 12 chunk = 1.5 轮
    static constexpr int32_t V41_FILL_LAG_UNITS = 5;     // 填充单元 g 在单元 g-5 的写回点发出（门禁事件为 g-6 的写回）
    static constexpr int32_t V41_TAG_BITS = 13;
    static constexpr uint32_t V41_TAG_MASK = 0x1FFFu;
    static constexpr int32_t V41_MIN_HALF_BYTES = 65536;
    static constexpr int32_t V41_LOSS_BATCH_ROUNDS = 64; // loss 收集批长（轮）
    static constexpr int32_t V41_EXCH_BASE_FLOATS = 4;   // 交换槽基址（避开 reduction 平面 c*32 的 4B 槽）
    static constexpr int32_t V41_EXCH_STRIDE_FLOATS = 32; // 128B 槽距（=1 条 DCache line）
    static constexpr int32_t V41_EXCH_SCRATCH = 72;       // 伙伴 (m,s) 落 chunkStats 尾部 32B（槽只用 [0,70]）
    static constexpr int32_t V41_XSCRATCH = 80;           // (x 摊平标量槽) 落 chunkStats 空闲区 [80,111]（<=32 行批）
    event_t wbEvt_[V41_EVT_LAG_UNITS];                    // 单元写回 MTE3->MTE2 事件（6 个，与环相位同周期）
    int32_t v41Rounds_ = 0;                               // 轮内不变量（RunHalfRowV41 入口一次求值，helper 不再重算）
    int32_t v41RowBegin_ = 0;
    int32_t v41HalfOff_ = 0;
    int32_t v41Elems_ = 0;
    int32_t v41ChunkElems_ = 0;
    int32_t v41NChunks_ = 0;
    int32_t v41UnitsPerRound_ = 0;
    int64_t residentIssuedRowBase_ = -1; // 驻留填充状态所属行基址（-1=无；!=rowBase 表示需由 pass1 补发）
    int32_t residentIssuedBlocks_ = 0;   // 已发出的驻留填充块数（针对 residentIssuedRowBase_）
    int32_t batchRows_ = 0;              // 本批行数（行间预取上界，Process 行循环内写入）
    event_t fillEvt_[FILL_EVT_NUM];      // 驻留填充组 MTE2->V 事件（每 FILL_GROUP_BLOCKS 块一组）
    event_t streamReuseEvt_[2];          // 流区 buffer 复用 MTE3->MTE2 事件（原地输出，行内 chunk 奇偶乒乓）
    int32_t legacySmallC_ = 0;           // labelS==0 小 C 回退（Init 内按 tiling 求值，Process 只读）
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

template <typename T1, typename T2, uint64_t reduction, uint64_t isWeight, uint64_t labelS, uint64_t ignorex, uint64_t legacyOnly>
__aicore__ inline void CrossEntropyLossBigC<T1, T2, reduction, isWeight, labelS, ignorex, legacyOnly>::ParserTilingData()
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

template <typename T1, typename T2, uint64_t reduction, uint64_t isWeight, uint64_t labelS, uint64_t ignorex, uint64_t legacyOnly>
__aicore__ inline void CrossEntropyLossBigC<T1, T2, reduction, isWeight, labelS, ignorex, legacyOnly>::Init(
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
    // labelS==0 行段 UB 驻留 v3.1 布局：流区 inputQueue 2×24KB（队列深度 2，950:0019 深度不占 UB）、无 outQueue
    //（原地输出把 32KB 还给驻留区）、tmpUb 仅保留 ComputeNLast 需求、驻留前缀 RES 与折页统计槽；
    // labelS!=0 实例化保持原 onceC_ 尺寸路径逐字不变。
    if constexpr (labelS == 0) {
        if constexpr (legacyOnly != 0) {
            // schId=3（host 路由的小 C 变体）：只含基线三遍式布局，编译期不再保留任何运行期路由分支。
            legacySmallC_ = 1;
            pipe_->InitBuffer(inputQueue_, bufferNum, onceC_ * sizeof(T1));
            pipe_->InitBuffer(outQueue_, 1, onceC_ * sizeof(float));
        } else if (LegacySmallCRoute()) {
            legacySmallC_ = 1;
            // 小 C 回退布局：与基线 Init 逐项一致（inputQueue bufferNum×onceC、outQueue 1×onceC），
            // 不分配驻留区/折页统计槽/填充事件（三遍式路径不使用）。UB 总量由 host tiling 的 cOnceNum 保证。
            pipe_->InitBuffer(inputQueue_, bufferNum, onceC_ * sizeof(T1));
            pipe_->InitBuffer(outQueue_, 1, onceC_ * sizeof(float));
        } else {
            pipe_->InitBuffer(inputQueue_, bufferNum, STREAM_CHUNK_BYTES);
            pipe_->InitBuffer(residentUb_, ResidentCapElems() * sizeof(T1));
            pipe_->InitBuffer(chunkStatsUb_, 2 * MAX_STAT_CHUNKS * sizeof(float));
            for (int32_t e = 0; e < FILL_EVT_NUM; e++) {
                fillEvt_[e] = static_cast<event_t>(GetTPipePtr()->AllocEventID<HardEvent::MTE2_V>());
            }
            // MTE3->MTE2 事件池 6 个：v4.1 按单元写回置位；v3.1 回退路径复用其中前 3 个（运行期分支互斥）
            for (int32_t e = 0; e < V41_EVT_LAG_UNITS; e++) {
                wbEvt_[e] = static_cast<event_t>(GetTPipePtr()->AllocEventID<HardEvent::MTE3_MTE2>());
            }
            streamReuseEvt_[0] = wbEvt_[0];
            streamReuseEvt_[1] = wbEvt_[1];
        }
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
        if constexpr (legacyOnly != 0) {
            pipe_->InitBuffer(tmpUb_, onceC_ * sizeof(float)); // 三遍式 ComputeReduceTail/After 需要 onceC_ 暂存
        } else if (legacySmallC_ != 0) {
            pipe_->InitBuffer(tmpUb_, onceC_ * sizeof(float)); // 三遍式 ComputeReduceTail/After 需要 onceC_ 暂存
        } else {
            pipe_->InitBuffer(tmpUb_, TmpUbElems() * sizeof(float)); // 仅 ComputeNLast + 折页尾段/合并 scratch
        }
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

template <typename T1, typename T2, uint64_t reduction, uint64_t isWeight, uint64_t labelS, uint64_t ignorex, uint64_t legacyOnly>
__aicore__ inline void CrossEntropyLossBigC<T1, T2, reduction, isWeight, labelS, ignorex, legacyOnly>::ComputeSubLast(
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

template <typename T1, typename T2, uint64_t reduction, uint64_t isWeight, uint64_t labelS, uint64_t ignorex, uint64_t legacyOnly>
__aicore__ inline void CrossEntropyLossBigC<T1, T2, reduction, isWeight, labelS, ignorex, legacyOnly>::GatherLoss(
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

template <typename T1, typename T2, uint64_t reduction, uint64_t isWeight, uint64_t labelS, uint64_t ignorex, uint64_t legacyOnly>
__aicore__ inline void CrossEntropyLossBigC<T1, T2, reduction, isWeight, labelS, ignorex, legacyOnly>::ComputeMul(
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

template <typename T1, typename T2, uint64_t reduction, uint64_t isWeight, uint64_t labelS, uint64_t ignorex, uint64_t legacyOnly>
__aicore__ inline void CrossEntropyLossBigC<T1, T2, reduction, isWeight, labelS, ignorex, legacyOnly>::DataCopyTarget(
    int32_t nOnceCore, int64_t nOffset, LocalTensor<T2>& targetUb)
{
    copyParams.blockLen = nOnceCore * sizeof(T2);
    DataCopyPadExtParams<T2> padParams1{false, 0, 0, 0};
    AscendC::DataCopyPad(targetUb, targetGm_[nOffset], copyParams, padParams1);
}

template <typename T1, typename T2, uint64_t reduction, uint64_t isWeight, uint64_t labelS, uint64_t ignorex, uint64_t legacyOnly>
__aicore__ inline void CrossEntropyLossBigC<T1, T2, reduction, isWeight, labelS, ignorex, legacyOnly>::DataCopyInputx(
    int32_t onceC, int64_t offset, LocalTensor<T1>& inputUB)
{
    copyParams.blockLen = onceC * sizeof(T1);
    AscendC::DataCopyPad(inputUB, inputGm_[offset], copyParams, padParams_);
}
template <typename T1, typename T2, uint64_t reduction, uint64_t isWeight, uint64_t labelS, uint64_t ignorex, uint64_t legacyOnly>
__aicore__ inline void CrossEntropyLossBigC<T1, T2, reduction, isWeight, labelS, ignorex, legacyOnly>::DataCopyWeight(
    int32_t onceC, int64_t offset, LocalTensor<float>& inputUB)
{
    copyParams.blockLen = onceC * sizeof(float);
    AscendC::DataCopyPad(inputUB, weightGm_[offset], copyParams, padParamsF_);
}

template <typename T1, typename T2, uint64_t reduction, uint64_t isWeight, uint64_t labelS, uint64_t ignorex, uint64_t legacyOnly>
__aicore__ inline void CrossEntropyLossBigC<T1, T2, reduction, isWeight, labelS, ignorex, legacyOnly>::ComputeReduceTail(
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

template <typename T1, typename T2, uint64_t reduction, uint64_t isWeight, uint64_t labelS, uint64_t ignorex, uint64_t legacyOnly>
__aicore__ inline void CrossEntropyLossBigC<T1, T2, reduction, isWeight, labelS, ignorex, legacyOnly>::ComputeReduceAfter(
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

template <typename T1, typename T2, uint64_t reduction, uint64_t isWeight, uint64_t labelS, uint64_t ignorex, uint64_t legacyOnly>
__aicore__ inline void CrossEntropyLossBigC<T1, T2, reduction, isWeight, labelS, ignorex, legacyOnly>::DataCopyOut1(
    int32_t onceC, int64_t offset, LocalTensor<T1>& yLocal)
{
    copyParams.blockLen = onceC * sizeof(T1);
    DataCopyPad(logProbGm_[offset], yLocal, copyParams);
}

template <typename T1, typename T2, uint64_t reduction, uint64_t isWeight, uint64_t labelS, uint64_t ignorex, uint64_t legacyOnly>
__aicore__ inline void CrossEntropyLossBigC<T1, T2, reduction, isWeight, labelS, ignorex, legacyOnly>::ComputeSubAndLoss(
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
template <typename T1, typename T2, uint64_t reduction, uint64_t isWeight, uint64_t labelS, uint64_t ignorex, uint64_t legacyOnly>
__aicore__ inline void CrossEntropyLossBigC<T1, T2, reduction, isWeight, labelS, ignorex, legacyOnly>::DataCopyOut0(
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
template <typename T1, typename T2, uint64_t reduction, uint64_t isWeight, uint64_t labelS, uint64_t ignorex, uint64_t legacyOnly>
__aicore__ inline void CrossEntropyLossBigC<T1, T2, reduction, isWeight, labelS, ignorex, legacyOnly>::ComputeReduceN(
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
template <typename T1, typename T2, uint64_t reduction, uint64_t isWeight, uint64_t labelS, uint64_t ignorex, uint64_t legacyOnly>
__aicore__ inline void CrossEntropyLossBigC<T1, T2, reduction, isWeight, labelS, ignorex, legacyOnly>::DataCopyWorkspace(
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

template <typename T1, typename T2, uint64_t reduction, uint64_t isWeight, uint64_t labelS, uint64_t ignorex, uint64_t legacyOnly>
__aicore__ inline void CrossEntropyLossBigC<T1, T2, reduction, isWeight, labelS, ignorex, legacyOnly>::ReductionSum(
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

template <typename T1, typename T2, uint64_t reduction, uint64_t isWeight, uint64_t labelS, uint64_t ignorex, uint64_t legacyOnly>
__aicore__ inline void CrossEntropyLossBigC<T1, T2, reduction, isWeight, labelS, ignorex, legacyOnly>::ReductionMean(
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

template <typename T1, typename T2, uint64_t reduction, uint64_t isWeight, uint64_t labelS, uint64_t ignorex, uint64_t legacyOnly>
__aicore__ inline void CrossEntropyLossBigC<T1, T2, reduction, isWeight, labelS, ignorex, legacyOnly>::ComputeMulAfterSum(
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

template <typename T1, typename T2, uint64_t reduction, uint64_t isWeight, uint64_t labelS, uint64_t ignorex, uint64_t legacyOnly>
__aicore__ inline void CrossEntropyLossBigC<T1, T2, reduction, isWeight, labelS, ignorex, legacyOnly>::ComputeNLast(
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
template <typename T1, typename T2, uint64_t reduction, uint64_t isWeight, uint64_t labelS, uint64_t ignorex, uint64_t legacyOnly>
__aicore__ inline void CrossEntropyLossBigC<T1, T2, reduction, isWeight, labelS, ignorex, legacyOnly>::ComputeSubSmooth(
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

template <typename T1, typename T2, uint64_t reduction, uint64_t isWeight, uint64_t labelS, uint64_t ignorex, uint64_t legacyOnly>
__aicore__ inline void CrossEntropyLossBigC<T1, T2, reduction, isWeight, labelS, ignorex, legacyOnly>::ComputeEfSoftmaxTail(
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
template <typename T1, typename T2, uint64_t reduction, uint64_t isWeight, uint64_t labelS, uint64_t ignorex, uint64_t legacyOnly>
__aicore__ inline void CrossEntropyLossBigC<T1, T2, reduction, isWeight, labelS, ignorex, legacyOnly>::ComputeEfSoftmaxAfter(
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

template <typename T1, typename T2, uint64_t reduction, uint64_t isWeight, uint64_t labelS, uint64_t ignorex, uint64_t legacyOnly>
__aicore__ inline void CrossEntropyLossBigC<T1, T2, reduction, isWeight, labelS, ignorex, legacyOnly>::ComputeMulAdd(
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

template <typename T1, typename T2, uint64_t reduction, uint64_t isWeight, uint64_t labelS, uint64_t ignorex, uint64_t legacyOnly>
__aicore__ inline void CrossEntropyLossBigC<T1, T2, reduction, isWeight, labelS, ignorex, legacyOnly>::ComputeMax(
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

// labelS==0 pass1（v3.1 行段驻留）：驻留前缀 [0,RES)（RES=min(c_,ResidentCapElems())）按 STREAM_CHUNK_ELEMS
// 粒度滚动填充——行 j 的填充由行 j-1 的 pass2b 预取发出（residentIssuedRowBase_ 判重，未预取时本处补发），
// 逐组等待 MTE2->V 后交 ChunkFoldStats 求 (m_run,s_k)：驻留区每 STAT_GROUP_CHUNKS 个连续 chunk 为一个统计单元
// （residentUb_ 单块，构造上连续 ⇒ 单元内一次 GetRowMax 并入行运行 max、一次单累加器折页），流区保持单 chunk
// （inputQueue_ 两 buffer 不假定物理相邻）双缓冲恰好 1 遍 GM 读。GetRowMax 为 native T1 粒度、跨单元单调不减，
// 折页为单累加器 Σexp(x−m_run)。行末按 <=MAX_STAT_CHUNKS 对一批 MergeChunkStats 合并出运行 (M,S)：M 写入 maxUb_、
// S=Σ_k s_k*exp(m_k−M) 写入 cacheStart_ 槽（pass2 输出读取同一槽），全程只写该运行槽与其前一槽之外的地址。
template <typename T1, typename T2, uint64_t reduction, uint64_t isWeight, uint64_t labelS, uint64_t ignorex, uint64_t legacyOnly>
__aicore__ inline void CrossEntropyLossBigC<T1, T2, reduction, isWeight, labelS, ignorex, legacyOnly>::ComputeOnlineMaxSum(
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
    for (int32_t g = 0; g < nResBlocks; g += STAT_GROUP_CHUNKS) { // 驻留区每 STAT_GROUP_CHUNKS 个连续 chunk 一个统计单元
        if (g % FILL_GROUP_BLOCKS == 0) { // 逐组 MTE2->V 等待：首块即可开工，行界暴露退化为首块延迟
            WaitFlag<HardEvent::MTE2_V>(fillEvt_[g / FILL_GROUP_BLOCKS]);
        }
        int32_t nGroupBlk = nResBlocks - g < STAT_GROUP_CHUNKS ? nResBlocks - g : STAT_GROUP_CHUNKS;
        int32_t off = g * chunkElems;
        int32_t groupElems = nGroupBlk * chunkElems;
        int32_t elems = resElems - off >= groupElems ? groupElems : resElems - off;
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
template <typename T1, typename T2, uint64_t reduction, uint64_t isWeight, uint64_t labelS, uint64_t ignorex, uint64_t legacyOnly>
__aicore__ inline void CrossEntropyLossBigC<T1, T2, reduction, isWeight, labelS, ignorex, legacyOnly>::ComputeLseEpilogue(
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
template <typename T1, typename T2, uint64_t reduction, uint64_t isWeight, uint64_t labelS, uint64_t ignorex, uint64_t legacyOnly>
__aicore__ inline void CrossEntropyLossBigC<T1, T2, reduction, isWeight, labelS, ignorex, legacyOnly>::ComputeLogProbOut(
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

// ===== labelS==0 v4.1：行跨核切分（2 核/行、半行整驻留 12 槽环、pair-local tagged 单 8B 交换、2-chunk 单元）=====
// 路由谓词（纯结构，无 case/shape 白名单）：labelS==0 && reduction!=0 && sizeof(T1)==2（bf16/fp16 行 max 的 fp32
// 位型低 13 位恒零，tag 可无损嵌入）&& c_ 为偶数（左右半元素数相同，槽序号/单元边界才对齐）&& M=realCoreNum_>=2 &&
// halfBytes=(c_/2)*sizeof(T1)>=65,536 && nChunks=CeilDiv(halfBytes,19,360)<=8 且为偶数（2-chunk 单元与轮对齐）
// && rounds=CeilDiv(N,M/2)<=8191（13-bit tag 不别名）&& 12 槽环容量 <= residentUb_ + inputQueue_ 字节。
// 不满足 -> 既有 v3.1 逐行路径（同一 TilingKey 内运行期分支，函数体逐字不变）。
template <typename T1, typename T2, uint64_t reduction, uint64_t isWeight, uint64_t labelS, uint64_t ignorex, uint64_t legacyOnly>
__aicore__ inline bool CrossEntropyLossBigC<T1, T2, reduction, isWeight, labelS, ignorex, legacyOnly>::V41Eligible() const
{
    if constexpr (labelS != 0 || reduction == 0) {
        return false;
    } else {
        const int32_t rows = static_cast<int32_t>(tilingData_->realCoreNum * tilingData_->frontCoreNSize) +
                             static_cast<int32_t>(tilingData_->frontCoreNum);
        const int32_t pairs = (realCoreNum_ & ~1) >> 1;
        const int32_t rounds = pairs > 0 ? (rows + pairs - 1) / pairs : 0;
        const int32_t halfElems = (c_ / 2) + (c_ & 1); // 右半元素数（c_ 奇时比左半多 1，故须 c_ 为偶数才路由）
        const int32_t halfBytes = halfElems * static_cast<int32_t>(sizeof(T1));
        const int32_t nChunks = (halfBytes + V41_CHUNK_BYTES - 1) / V41_CHUNK_BYTES;
        const int32_t ringBytes = ResidentCapElems() * static_cast<int32_t>(sizeof(T1)) + 2 * STREAM_CHUNK_BYTES;
        return sizeof(T1) == 2 && c_ % 2 == 0 && realCoreNum_ >= 2 && halfBytes >= V41_MIN_HALF_BYTES &&
               nChunks <= V41_CHUNKS_MAX && nChunks % V41_UNIT_CHUNKS == 0 && rounds > 0 &&
               rounds <= (1 << V41_TAG_BITS) - 1 && ringBytes >= V41_SLOTS * V41_CHUNK_BYTES;
    }
}

// 行数由 tilingData 反推（N = realCoreNum*frontCoreNSize + frontCoreNum），不改 op_host/TilingData/TilingKey。
template <typename T1, typename T2, uint64_t reduction, uint64_t isWeight, uint64_t labelS, uint64_t ignorex, uint64_t legacyOnly>
__aicore__ inline int32_t CrossEntropyLossBigC<T1, T2, reduction, isWeight, labelS, ignorex, legacyOnly>::V41Rows() const
{
    return static_cast<int32_t>(tilingData_->realCoreNum * tilingData_->frontCoreNSize + tilingData_->frontCoreNum);
}

template <typename T1, typename T2, uint64_t reduction, uint64_t isWeight, uint64_t labelS, uint64_t ignorex, uint64_t legacyOnly>
__aicore__ inline int32_t CrossEntropyLossBigC<T1, T2, reduction, isWeight, labelS, ignorex, legacyOnly>::V41Pairs() const
{
    return (realCoreNum_ & ~1) >> 1; // M'=M&~1：M 为奇数时最后一个 block 不参与任何握手（进入前 return）
}

// pair p 拥有行块 [p*R, min((p+1)*R, N))：pair 的两核在每一轮处理同一行的左右半 ⇒ 轮数表达式相同。
template <typename T1, typename T2, uint64_t reduction, uint64_t isWeight, uint64_t labelS, uint64_t ignorex, uint64_t legacyOnly>
__aicore__ inline int32_t CrossEntropyLossBigC<T1, T2, reduction, isWeight, labelS, ignorex, legacyOnly>::V41Rounds() const
{
    const int32_t pairs = V41Pairs();
    return pairs > 0 ? (V41Rows() + pairs - 1) / pairs : 0;
}

template <typename T1, typename T2, uint64_t reduction, uint64_t isWeight, uint64_t labelS, uint64_t ignorex, uint64_t legacyOnly>
__aicore__ inline int32_t CrossEntropyLossBigC<T1, T2, reduction, isWeight, labelS, ignorex, legacyOnly>::V41ChunkElems() const
{
    return V41_CHUNK_BYTES / static_cast<int32_t>(sizeof(T1));
}

// 本核半行第 k 个 chunk 的元素数（左半 c_/2、右半 c_-c_/2；末 chunk 为剩余元素，DataCopyPad 逐块字节边界）
template <typename T1, typename T2, uint64_t reduction, uint64_t isWeight, uint64_t labelS, uint64_t ignorex, uint64_t legacyOnly>
__aicore__ inline int32_t CrossEntropyLossBigC<T1, T2, reduction, isWeight, labelS, ignorex, legacyOnly>::V41ChunkLen(
    int32_t k) const
{
    const int32_t off = k * v41ChunkElems_;
    return v41Elems_ - off >= v41ChunkElems_ ? v41ChunkElems_ : v41Elems_ - off;
}

// 槽映射（全局 chunk 序号 i = t*nChunks + k）：slot(i) = 2*((i>>1) mod 6) + (i&1)，同一 2-chunk 单元的两槽恒相邻
// （0..9 在 residentUb_ 内连续、10/11 为 inputQueue_ 两个 24,576B buffer），槽复用周期 = 12 chunk = 6 单元 = 1.5 轮。
template <typename T1, typename T2, uint64_t reduction, uint64_t isWeight, uint64_t labelS, uint64_t ignorex, uint64_t legacyOnly>
__aicore__ inline int32_t CrossEntropyLossBigC<T1, T2, reduction, isWeight, labelS, ignorex, legacyOnly>::V41SlotOf(
    int32_t chunk) const
{
    return 2 * ((chunk >> 1) % (V41_SLOTS / 2)) + (chunk & 1);
}

// 槽视图：slot<10 -> residentUb_[slot*chunkElems]；slot 10/11 -> inputQueue_ 的两个 24,576B buffer（不 EnQue/Free）
template <typename T1, typename T2, uint64_t reduction, uint64_t isWeight, uint64_t labelS, uint64_t ignorex, uint64_t legacyOnly>
__aicore__ inline LocalTensor<T1> CrossEntropyLossBigC<T1, T2, reduction, isWeight, labelS, ignorex, legacyOnly>::V41SlotTensor(
    int32_t slot, LocalTensor<T1>& resUb, LocalTensor<T1>& aux0, LocalTensor<T1>& aux1) const
{
    if (slot < V41_RESIDENT_SLOTS) {
        return resUb[slot * V41ChunkElems()];
    }
    return slot == V41_RESIDENT_SLOTS ? aux0 : aux1;
}

// 填充单元 g（2 chunk）：先等该单元两槽上一次写回（单元 g-6，Set/Wait 相位差恒 6 单元），再发 2 个 GM->UB 块
// （blockLen<=19,360B），最后 SetFlag<MTE2_V> 供本单元统计等待。冷启动前 6 单元无门禁（槽首次使用）。
template <typename T1, typename T2, uint64_t reduction, uint64_t isWeight, uint64_t labelS, uint64_t ignorex, uint64_t legacyOnly>
__aicore__ inline void CrossEntropyLossBigC<T1, T2, reduction, isWeight, labelS, ignorex, legacyOnly>::V41FillUnit(
    int32_t g, LocalTensor<T1>& resUb, LocalTensor<T1>& aux0, LocalTensor<T1>& aux1)
{
    if (g >= V41_EVT_LAG_UNITS) {
        WaitFlag<HardEvent::MTE3_MTE2>(wbEvt_[g % V41_EVT_LAG_UNITS]);
    }
    const int32_t t = g / v41UnitsPerRound_;
    const int32_t u = g % v41UnitsPerRound_;
    const int64_t rowBase = static_cast<int64_t>(v41RowBegin_ + t) * c_ + v41HalfOff_;
    for (int32_t k = V41_UNIT_CHUNKS * u; k < V41_UNIT_CHUNKS * (u + 1); k++) {
        const int32_t i = t * v41NChunks_ + k; // 全局 chunk 序号
        LocalTensor<T1> dst = V41SlotTensor(V41SlotOf(i), resUb, aux0, aux1);
        copyParams.blockLen = V41ChunkLen(k) * static_cast<int32_t>(sizeof(T1));
        AscendC::DataCopyPad(dst, inputGm_[rowBase + static_cast<int64_t>(k) * v41ChunkElems_], copyParams, padParams_);
    }
    SetFlag<HardEvent::MTE2_V>(fillEvt_[g % FILL_EVT_NUM]);
}

// phase1 单元：等本单元填充完成后按 2-chunk 连续段调用既有 ChunkFoldStats（槽 10/11 分属两个 buffer 时退化为两次
// 单 chunk 调用），每单元 GetRowMax 1 次/段；行末 MergeChunkStats 不变。
template <typename T1, typename T2, uint64_t reduction, uint64_t isWeight, uint64_t labelS, uint64_t ignorex, uint64_t legacyOnly>
__aicore__ inline void CrossEntropyLossBigC<T1, T2, reduction, isWeight, labelS, ignorex, legacyOnly>::V41StatsUnit(
    int32_t t, int32_t u, int32_t& slots, LocalTensor<T1>& resUb, LocalTensor<T1>& aux0, LocalTensor<T1>& aux1)
{
    const int32_t g = t * v41UnitsPerRound_ + u;
    WaitFlag<HardEvent::MTE2_V>(fillEvt_[g % FILL_EVT_NUM]);
    const int32_t i0 = 2 * g; // 单元首 chunk 的全局序号
    const int32_t k0 = V41_UNIT_CHUNKS * u;
    const int32_t slot0 = V41SlotOf(i0);
    const bool pairContig = (k0 + 1 < v41NChunks_) && (slot0 < V41_RESIDENT_SLOTS - 1);
    LocalTensor<T1> xView = V41SlotTensor(slot0, resUb, aux0, aux1);
    if (pairContig) {
        ChunkFoldStats(xView, 0, V41ChunkLen(k0) + V41ChunkLen(k0 + 1), slots++);
    } else {
        ChunkFoldStats(xView, 0, V41ChunkLen(k0), slots++);
        if (k0 + 1 < v41NChunks_) {
            LocalTensor<T1> xView1 = V41SlotTensor(V41SlotOf(i0 + 1), resUb, aux0, aux1);
            ChunkFoldStats(xView1, 0, V41ChunkLen(k0 + 1), slots++);
        }
    }
}

// phase2 单元：原地 (x−M)−logS 后 V->MTE3 + 一次连续（或两次）写回，随后 SetFlag<MTE3_MTE2>(wbEvt[g%6]) 释放槽。
template <typename T1, typename T2, uint64_t reduction, uint64_t isWeight, uint64_t labelS, uint64_t ignorex, uint64_t legacyOnly>
__aicore__ inline void CrossEntropyLossBigC<T1, T2, reduction, isWeight, labelS, ignorex, legacyOnly>::V41OutUnit(
    int32_t t, int32_t u, int32_t totalUnits, LocalTensor<float>& maxUb, LocalTensor<T1>& resUb,
    LocalTensor<T1>& aux0, LocalTensor<T1>& aux1)
{
    const int32_t g = t * v41UnitsPerRound_ + u;
    const int32_t i0 = 2 * g;
    const int32_t k0 = V41_UNIT_CHUNKS * u;
    const int32_t slot0 = V41SlotOf(i0);
    const int64_t rowBase = static_cast<int64_t>(v41RowBegin_ + t) * c_ + v41HalfOff_;
    LocalTensor<T1> yView = V41SlotTensor(slot0, resUb, aux0, aux1);
    const bool pairContig = (k0 + 1 < v41NChunks_) && (slot0 < V41_RESIDENT_SLOTS - 1);
    if (pairContig) {
        const int32_t twoLen = V41ChunkLen(k0) + V41ChunkLen(k0 + 1);
        ComputeLogProbChunk(yView, 0, twoLen, 0, yView, maxUb); // (x-M)-logS，次序与 v3.1 一致
        VToMte3();
        DataCopyOut1(twoLen, rowBase + static_cast<int64_t>(k0) * v41ChunkElems_, yView);
    } else {
        const int32_t len0 = V41ChunkLen(k0);
        ComputeLogProbChunk(yView, 0, len0, 0, yView, maxUb);
        VToMte3();
        DataCopyOut1(len0, rowBase + static_cast<int64_t>(k0) * v41ChunkElems_, yView);
        if (k0 + 1 < v41NChunks_) {
            LocalTensor<T1> yView1 = V41SlotTensor(V41SlotOf(i0 + 1), resUb, aux0, aux1);
            const int32_t len1 = V41ChunkLen(k0 + 1);
            ComputeLogProbChunk(yView1, 0, len1, 0, yView1, maxUb);
            VToMte3();
            DataCopyOut1(len1, rowBase + static_cast<int64_t>(k0 + 1) * v41ChunkElems_, yView1);
        }
    }
    if (g + V41_EVT_LAG_UNITS < totalUnits) { // 该槽会被 6 单元后的填充复用，才需要写回事件
        SetFlag<HardEvent::MTE3_MTE2>(wbEvt_[g % V41_EVT_LAG_UNITS]);
    }
}

// 跨核 (m,s) 交换（F5）：单条 8B 旁路写，tag=(t+1)&0x1FFF 嵌在 m 的 fp32 位型恒零低 13 位 ⇒ 载荷与标志同一事务，
// 无 DSB/无栅栏/无 SyncAll；对端以 ld_dev 轮询同槽（2 槽按轮次奇偶乒乓 + 先生后读的反压保证不覆盖未消费值）。
template <typename T1, typename T2, uint64_t reduction, uint64_t isWeight, uint64_t labelS, uint64_t ignorex, uint64_t legacyOnly>
__aicore__ inline void CrossEntropyLossBigC<T1, T2, reduction, isWeight, labelS, ignorex, legacyOnly>::V41Exchange(
    int32_t t, float mOwn, float sOwn, __gm__ uint64_t* myExch, __gm__ uint64_t* partExch,
    LocalTensor<float>& statsUb)
{
    const uint32_t tag = (static_cast<uint32_t>(t) + 1u) & V41_TAG_MASK;
    union {
        float f[2];
        uint64_t u;
    } pack;
    pack.f[0] = mOwn;
    pack.f[1] = sOwn;
    const uint64_t publish = (pack.u & ~static_cast<uint64_t>(V41_TAG_MASK)) | static_cast<uint64_t>(tag);
    AscendC::WriteGmBypassDCache<uint64_t>(myExch + (t & 1), publish); // fire-and-forget，无 DSB
    uint64_t v = 0;
    do { // 轮询在循环体内（不得被提升出循环）
        v = AscendC::ReadGmBypassDCache<uint64_t>(partExch + (t & 1));
    } while ((v & static_cast<uint64_t>(V41_TAG_MASK)) != static_cast<uint64_t>(tag));
    union {
        uint32_t u;
        float f;
    } mPart, sPart;
    mPart.u = static_cast<uint32_t>(v & 0xFFFFFFFFu) & ~V41_TAG_MASK; // m 按位掩码无损还原
    sPart.u = static_cast<uint32_t>(v >> 32);                        // s 全 32 位透传
    statsUb.SetValue(V41_EXCH_SCRATCH, mPart.f);
    statsUb.SetValue(V41_EXCH_SCRATCH + 1, sPart.f);
}

// 两半 (m,s) 合并：M=max(m0,m1)、S=s0*exp(m0-M)+s1*exp(m1-M)；M->maxUb_ lane0、S->cacheStart_ 槽 lane0。
template <typename T1, typename T2, uint64_t reduction, uint64_t isWeight, uint64_t labelS, uint64_t ignorex, uint64_t legacyOnly>
__aicore__ inline void CrossEntropyLossBigC<T1, T2, reduction, isWeight, labelS, ignorex, legacyOnly>::V41MergeHalf(
    LocalTensor<float>& maxUb)
{
    LocalTensor<float> cacheUb = cacheUb_.Get<float>();
    LocalTensor<float> statsUb = chunkStatsUb_.Get<float>();
    auto maxUbAddr = (__ubuf__ float*)maxUb.GetPhyAddr();
    auto sSlot = (__ubuf__ float*)cacheUb.GetPhyAddr() + cacheStart_ * ONE_BLOCK_NUM_B32;
    auto statsAddr = (__ubuf__ float*)statsUb.GetPhyAddr();
    __VEC_SCOPE__
    {
        RegTensor<float> mOwnR, sOwnR, mPartR, sPartR, mMerged, dReg, eReg, tReg, t2Reg, sMerged;
        MaskReg pOne = CreateMask<float, MaskPattern::VL1>();
        AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(mOwnR, maxUbAddr);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(sOwnR, sSlot);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(mPartR, statsAddr + V41_EXCH_SCRATCH);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(sPartR, statsAddr + V41_EXCH_SCRATCH + 1);
        AscendC::Reg::Max(mMerged, mOwnR, mPartR, pOne);
        AscendC::Reg::Sub(dReg, mOwnR, mMerged, pOne);
        AscendC::Reg::Exp(eReg, dReg, pOne);
        AscendC::Reg::Mul(tReg, sOwnR, eReg, pOne);
        AscendC::Reg::Sub(dReg, mPartR, mMerged, pOne);
        AscendC::Reg::Exp(eReg, dReg, pOne);
        AscendC::Reg::Mul(t2Reg, sPartR, eReg, pOne);
        AscendC::Reg::Add(sMerged, tReg, t2Reg, pOne);
        AscendC::Reg::StoreAlign(maxUbAddr, mMerged, pOne);
        AscendC::Reg::StoreAlign(sSlot, sMerged, pOne);
    }
}

// v4.2 行批标量段：x[row,target] 已由 owner 轮摊平读入 chunkStatsUb_[V41_XSCRATCH+jj]（GM bf16/fp16 原值->fp32，
// 与 GatherLossBatch 同一取数口径）；此处只做 UB 标量段——紧凑化 target 供 ComputeMul 的 ignore 掩码使用，
// 并按 GatherLossBatch 同一语义求 loss = x - lse（lse 已由 ComputeLseEpilogue 写入 lossUb[jj]）。
template <typename T1, typename T2, uint64_t reduction, uint64_t isWeight, uint64_t labelS, uint64_t ignorex, uint64_t legacyOnly>
__aicore__ inline void CrossEntropyLossBigC<T1, T2, reduction, isWeight, labelS, ignorex, legacyOnly>::GatherLossV41(
    int32_t nOwned, int32_t firstOwnedPos, LocalTensor<T2>& targetUb)
{
    LocalTensor<float> lossUb = lossUb_.Get<float>();
    LocalTensor<float> statsUb = chunkStatsUb_.Get<float>();
    VToS();
    for (int32_t jj = 0; jj < nOwned; jj++) {
        T2 index = targetUb.GetValue(firstOwnedPos + 2 * jj);
        ASSERT((0 <= index && index < c_) && "Target is not in [0, C)");
        targetUb.SetValue(jj, index);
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
        if (index != ignoreData_) { // x 已在 owner 轮取数（V41_XSCRATCH + jj），此处只做 UB 标量减法
            lossUb.SetValue(jj, statsUb.GetValue(V41_XSCRATCH + jj) - lossUb.GetValue(jj));
        }
    }
    SToV();
}

// v4.2 主循环：round t 处理行 pair*R+t 的本半（core 2p 左半 / 2p+1 右半）。phase1 按 2-chunk 单元折页统计得本半
// (m,s) -> 单条 8B 带 tag 旁路发布 -> 对端同槽轮询（无 SyncAll/DSB/栅栏）-> VEC 合并整行 (M,S) -> phase2 原地
// 写回；填充按单元推进（单元 g 在单元 g-5 写回点发出，门禁为 g-6 的写回），环余量 = 12-8 = 4 chunk。
// loss 拥有者按轮次奇偶 = 核奇偶判定（每行恰一次）：x[row,target] 的 GM 标量读摊到 owner 轮的既有 VToS 之前，
// 批末只做 UB 标量段；target 索引 DMA 提前一批（批首发、批末预取）。每 64 轮一批 ComputeMul + ComputeReduceN。
template <typename T1, typename T2, uint64_t reduction, uint64_t isWeight, uint64_t labelS, uint64_t ignorex, uint64_t legacyOnly>
__aicore__ inline void CrossEntropyLossBigC<T1, T2, reduction, isWeight, labelS, ignorex, legacyOnly>::RunHalfRowV41()
{
    LocalTensor<float> maxUb = maxUb_.Get<float>();
    LocalTensor<float> cacheUb = cacheUb_.Get<float>();
    LocalTensor<float> lossUb = lossUb_.Get<float>();
    LocalTensor<float> statsUb = chunkStatsUb_.Get<float>();
    const int32_t rounds = V41Rounds();
    const int32_t rowBegin = (blockIdx_ >> 1) * rounds;
    const int32_t lastRows = V41Rows() - (blockIdx_ >> 1) * rounds; // 本核 pair 的行数上界（核身份守卫）
    if (lastRows <= 0) { // 无行 pair：进入任何分配/填充/交换/轮询之前返回（不参与握手，返回前无 Alloc/Set/Wait）
        return;
    }
    const int32_t validRounds = lastRows < rounds ? lastRows : rounds;
    // B4：轮内不变量一次求值（v4.1 helper 内不再重算 V41Rounds/V41Rows/除法/64-bit 乘加）
    v41Rounds_ = rounds;
    v41RowBegin_ = rowBegin;
    v41HalfOff_ = (blockIdx_ & 1) != 0 ? (c_ >> 1) : 0;
    v41Elems_ = (blockIdx_ & 1) != 0 ? (c_ - (c_ >> 1)) : (c_ >> 1);
    v41ChunkElems_ = V41ChunkElems();
    v41NChunks_ = (v41Elems_ + v41ChunkElems_ - 1) / v41ChunkElems_;
    v41UnitsPerRound_ = v41NChunks_ / V41_UNIT_CHUNKS;
    LocalTensor<T1> residentUb = residentUb_.Get<T1>();
    // 槽 10/11 借用 v4 路径未使用的 inputQueue_ 两个 24,576B buffer（不 EnQue/Free；与 v3.1 分支运行期互斥）
    LocalTensor<T1> aux0 = inputQueue_.AllocTensor<T1>();
    LocalTensor<T1> aux1 = inputQueue_.AllocTensor<T1>();
    auto sSlot = (__ubuf__ float*)cacheUb.GetPhyAddr() + cacheStart_ * ONE_BLOCK_NUM_B32;
    auto myExch = reinterpret_cast<__gm__ uint64_t*>(
        workspaceGm_.GetPhyAddr(V41_EXCH_BASE_FLOATS + blockIdx_ * V41_EXCH_STRIDE_FLOATS));
    auto partExch = reinterpret_cast<__gm__ uint64_t*>(
        workspaceGm_.GetPhyAddr(V41_EXCH_BASE_FLOATS + (blockIdx_ ^ 1) * V41_EXCH_STRIDE_FLOATS));
    const int32_t unitsPerRound = v41UnitsPerRound_;
    const int32_t totalUnits = validRounds * unitsPerRound;
    // B2：target 索引 DMA 提前一批——首批在冷启动 fill 之前发出（排 MTE2 队首），批首 DeQue 其结果
    int32_t batchStart = 0;
    int32_t batchRounds = validRounds < V41_LOSS_BATCH_ROUNDS ? validRounds : V41_LOSS_BATCH_ROUNDS;
    int32_t firstOwnedPos = ((blockIdx_ & 1) ^ (batchStart & 1)) & 1;
    int32_t nOwnedBatch = firstOwnedPos < batchRounds ? (batchRounds - firstOwnedPos + 1) / 2 : 0;
    LocalTensor<T2> targetUb;
    bool targetHeld = false;     // 当前批 target 已 DeQue（owner 轮可读）
    bool targetInflight = false; // 已 EnQue、待下一批批首 DeQue
    if (nOwnedBatch > 0) {
        targetUb = targetInQueue_.AllocTensor<T2>();
        DataCopyTarget(batchRounds, static_cast<int64_t>(rowBegin) + batchStart, targetUb);
        targetInQueue_.EnQue<T2>(targetUb);
        targetInflight = true;
    }
    for (int32_t g = 0; g < V41_FILL_LAG_UNITS && g < totalUnits; g++) { // 冷启动：铺满 6 单元 = 12 chunk 环
        V41FillUnit(g, residentUb, aux0, aux1);
    }
    if (targetInflight) { // 首批批首 DeQue（DMA 已排在 6 个冷启动 fill 之前）
        targetUb = targetInQueue_.DeQue<T2>();
        targetHeld = true;
        targetInflight = false;
    }
    int32_t lossIdx = 0;
    for (int32_t t = 0; t < validRounds; t++) {
        if (targetInflight && t == batchStart) { // 后续批批首 DeQue（禁止 EnQue 后立即 DeQue）
            targetUb = targetInQueue_.DeQue<T2>();
            targetHeld = true;
            targetInflight = false;
        }
        CleanMaxUb(maxUb); // 行运行 max 初值（合并写回本槽）
        {
            __VEC_SCOPE__
            {
                RegTensor<float> initReg;
                MaskReg pOne = CreateMask<float, MaskPattern::VL1>();
                AscendC::Reg::Duplicate(initReg, 0.0f);
                AscendC::Reg::StoreAlign(sSlot, initReg, pOne);
            }
        }
        int32_t slots = 0;
        for (int32_t u = 0; u < unitsPerRound; u++) { // phase1：逐 2-chunk 单元等填充 + 折页统计
            V41StatsUnit(t, u, slots, residentUb, aux0, aux1);
        }
        MergeChunkStats(slots, maxUb); // 本半 (m,s)：M->maxUb_ lane0、S->cacheStart_ 槽 lane0
        // B2：owner 轮把本行 x[row,target] 的 GM 标量读摊到既有 VToS 之前（每 owner 轮恰 1 次，读取延迟被后续
        // VEC 合并/输出覆盖；ignore 行不取数，xFetch 置 0）
        float xFetch = 0.0f;
        if ((blockIdx_ & 1) == (t & 1)) {
            const T2 index = targetUb.GetValue(t - batchStart);
            ASSERT((0 <= index && index < c_) && "Target is not in [0, C)");
            if (index != ignoreData_) {
                const int64_t xOffset = (static_cast<int64_t>(rowBegin) + t) * c_ + index;
                if constexpr (std::is_same_v<T1, float>) {
                    xFetch = inputGm_.GetValue(xOffset);
                } else if constexpr (std::is_same_v<T1, half>) {
                    xFetch = static_cast<float>(inputGm_.GetValue(xOffset));
                } else {
                    // BF16 位转换：后端不支持 bf16->fp32 标量 cast（bfloat16_t 即 fp32 高 16 位，与 GatherLossBatch 同源）
                    union {
                        uint16_t u;
                        bfloat16_t b;
                    } src;
                    union {
                        uint32_t u;
                        float f;
                    } dst;
                    src.b = inputGm_.GetValue(xOffset);
                    dst.u = static_cast<uint32_t>(src.u) << 16;
                    xFetch = dst.f;
                }
            }
        }
        VToS();
        const float mOwn = maxUb.GetValue(0);
        const float sOwn = cacheUb.GetValue(cacheStart_ * ONE_BLOCK_NUM_B32);
        V41Exchange(t, mOwn, sOwn, myExch, partExch, statsUb); // pair-local tagged 8B（无全局屏障）
        SToV();
        V41MergeHalf(maxUb); // 整行 (M,S)
        if ((blockIdx_ & 1) == (t & 1)) { // loss 拥有者（每行恰一次，两半核按轮次平衡）
            ComputeLseEpilogue(lossIdx, maxUb);
            statsUb.SetValue(V41_XSCRATCH + lossIdx, xFetch); // VToS 之后落 UB 标量槽（供批末 GatherLossV41）
            lossIdx++;
        }
        for (int32_t u = 0; u < unitsPerRound; u++) { // phase2：原地输出 + 写回 + 按 5 单元 lag 填下一环
            V41OutUnit(t, u, totalUnits, maxUb, residentUb, aux0, aux1);
            const int32_t nf = t * unitsPerRound + u + V41_FILL_LAG_UNITS;
            if (nf < totalUnits) {
                V41FillUnit(nf, residentUb, aux0, aux1);
            }
        }
        if (((t + 1) % V41_LOSS_BATCH_ROUNDS == 0) || (t + 1 == validRounds)) { // loss 行批收尾
            // 两半核各收自己拥有（(blockIdx&1)==(t&1)）的行：不按拥有者奇偶过滤（否则丢一半行）
            if (targetHeld) {
                GatherLossV41(nOwnedBatch, firstOwnedPos, targetUb);
                ComputeMul(nOwnedBatch, targetUb, lossUb);
                ComputeReduceN(lossUb, nOwnedBatch);
                targetInQueue_.FreeTensor(targetUb);
                targetHeld = false;
            }
            batchStart = t + 1;
            lossIdx = 0;
            if (batchStart < validRounds) { // 预取下一批（批首 DeQue）
                const int32_t restRounds = validRounds - batchStart;
                batchRounds = restRounds < V41_LOSS_BATCH_ROUNDS ? restRounds : V41_LOSS_BATCH_ROUNDS;
                firstOwnedPos = ((blockIdx_ & 1) ^ (batchStart & 1)) & 1;
                nOwnedBatch = firstOwnedPos < batchRounds ? (batchRounds - firstOwnedPos + 1) / 2 : 0;
                if (nOwnedBatch > 0) {
                    targetUb = targetInQueue_.AllocTensor<T2>();
                    DataCopyTarget(batchRounds, static_cast<int64_t>(rowBegin) + batchStart, targetUb);
                    targetInQueue_.EnQue<T2>(targetUb);
                    targetInflight = true;
                }
            }
        }
    }
    { // 尾排空：末尾 6 单元不再被填充复用（Set 已在 V41OutUnit 内按 g+6<totalUnits 条件发出），
      // 此处用一对自配对事件把 MTE3 写回全部排空（等价且强于逐个等待末 6 个事件）
        event_t evt = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_MTE2));
        SetFlag<HardEvent::MTE3_MTE2>(evt);
        WaitFlag<HardEvent::MTE3_MTE2>(evt);
    }
    { // 交换读为 no-cache 标量 load：与后续 MTE3（DataCopyWorkspace）配对，避免旁路读写与收尾写交叉
        event_t evt = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_MTE3));
        SetFlag<HardEvent::S_MTE3>(evt);
        WaitFlag<HardEvent::S_MTE3>(evt);
    }
}

// labelS==0 驻留容量推导（单点推导，pass1/pass2 同源）：
// RES_BYTES = align_down_512(UB_BUDGET − 2*STREAM_CHUNK_BYTES − TmpLastBytes − SMALL_BUF_RESERVE)，
// bf16/fp16 @64 核 = 253,952 − 32,768 − 6,144 − 4,096 = 210,944B（=105,472 elems，68.10% 行）；
// fp32 @64 核同字节口径 = 52,736 elems。推导内无 SKU/型号判断、无运行时环境读取。
// labelS==0 小 C 回退谓词（纯运行期 tiling，无白名单）：cLoopTimes=CeilDiv(C, cOnceNum) 由 host tiling 给出，
// cLoopTimes<=1 表示整行一次载入（行宽 <= cOnceNum），此时驻留前缀/流式分块没有 DRAM 字节收益（工作集通常已能被
// L2 吸收），而每行的驻留填充/折页/事件簿记是纯新增开销 ⇒ 路由回基线三遍式。cLoopTimes>=2 的宽行仍走优化路径
// （v4.1 行跨核切分或 v3.1 驻留+流式）。空/零形状由 schId=1 的 Empty 分支处理，到达本类时 c_/onceC_ 均为正。
template <typename T1, typename T2, uint64_t reduction, uint64_t isWeight, uint64_t labelS, uint64_t ignorex, uint64_t legacyOnly>
__aicore__ inline bool CrossEntropyLossBigC<T1, T2, reduction, isWeight, labelS, ignorex, legacyOnly>::LegacySmallCRoute() const
{
    if constexpr (labelS != 0) {
        return false;
    } else {
        return cLoopTimes_ <= 1 && c_ > 0 && onceC_ > 0;
    }
}

template <typename T1, typename T2, uint64_t reduction, uint64_t isWeight, uint64_t labelS, uint64_t ignorex, uint64_t legacyOnly>
__aicore__ inline int32_t CrossEntropyLossBigC<T1, T2, reduction, isWeight, labelS, ignorex, legacyOnly>::TmpUbElems() const
{
    const int32_t nlastElems = realCoreNum_ * CONST_3 * ONE_BLOCK_NUM_B32; // ComputeNLast 复用需求
    const int32_t floorElems = 128; // 折页尾段 exp 暂存(<=80) + 行末合并 scratch 下限
    return nlastElems > floorElems ? nlastElems : floorElems;
}

template <typename T1, typename T2, uint64_t reduction, uint64_t isWeight, uint64_t labelS, uint64_t ignorex, uint64_t legacyOnly>
__aicore__ inline int32_t CrossEntropyLossBigC<T1, T2, reduction, isWeight, labelS, ignorex, legacyOnly>::ResidentCapElems() const
{
    const int32_t capBytes = UB_BUDGET_BYTES - 2 * STREAM_CHUNK_BYTES - TmpUbElems() * static_cast<int32_t>(sizeof(float)) -
                             SMALL_BUF_RESERVE_BYTES;
    const int32_t resBytes = capBytes / RES_ALIGN_BYTES * RES_ALIGN_BYTES;
    return resBytes / static_cast<int32_t>(sizeof(T1));
}

template <typename T1, typename T2, uint64_t reduction, uint64_t isWeight, uint64_t labelS, uint64_t ignorex, uint64_t legacyOnly>
__aicore__ inline int32_t CrossEntropyLossBigC<T1, T2, reduction, isWeight, labelS, ignorex, legacyOnly>::ResidentElems() const
{
    const int32_t cap = ResidentCapElems();
    return c_ < cap ? c_ : cap; // c_<=RES 时整行驻留（小 C 功能用例 pass2 零 GM 重读）
}

template <typename T1, typename T2, uint64_t reduction, uint64_t isWeight, uint64_t labelS, uint64_t ignorex, uint64_t legacyOnly>
__aicore__ inline int32_t CrossEntropyLossBigC<T1, T2, reduction, isWeight, labelS, ignorex, legacyOnly>::StreamChunkElems() const
{
    return STREAM_CHUNK_BYTES / static_cast<int32_t>(sizeof(T1));
}

// labelS==0 驻留前缀滚动填充：按 STREAM_CHUNK_ELEMS 粒度逐块 GM->UB（每块 blockLen<=STREAM_CHUNK_BYTES，
// 末块为剩余元素*sizeof(T1) 且更小），目的地 residentUb_[off] 互不相同故无需写前排空；每满 FILL_GROUP_BLOCKS
// 块（或末块）后 SetFlag<MTE2_V>，供 pass1 按组等待（组内块由 MTE2 顺序完成语义覆盖）。
template <typename T1, typename T2, uint64_t reduction, uint64_t isWeight, uint64_t labelS, uint64_t ignorex, uint64_t legacyOnly>
__aicore__ inline void CrossEntropyLossBigC<T1, T2, reduction, isWeight, labelS, ignorex, legacyOnly>::FillResidentBlocks(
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
template <typename T1, typename T2, uint64_t reduction, uint64_t isWeight, uint64_t labelS, uint64_t ignorex, uint64_t legacyOnly>
__aicore__ inline void CrossEntropyLossBigC<T1, T2, reduction, isWeight, labelS, ignorex, legacyOnly>::EmitResidentFillQuota(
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

// labelS==0 chunk 统计（v3 微基准胜者）：每 chunk 先以文件内既有 GetRowMax（native T1 粒度、行运行 max，
// maxUb 跨 chunk 单调不减）把本 chunk 并入 m_run，再用单个 __VEC_SCOPE__ 对满 VReg 段做
// UNPACK_B16+Cast+Sub(·−m_run)+Exp 折入**恰好 1 个**累加器寄存器，Reg::Reduce<SUM> 一次后把 (m_run,s_k)
// 两个 fp32 写入 chunkStats 槽（m[slot] / s[MAX_STAT_CHUNKS+slot]，非 32B 对齐故用 vstu 单元素 Store）。
// 折页循环体内无任何条件累加器选择（v2 的 if((t&1)) 双累加器形态经 round6 VEC-only 微基准实测使循环失去
// 软件流水、慢 5.06x：47.125 vs 9.308us/行），且不需要 exp fp32 scratch（UB 账与 v2 逐字节一致）。
// m_run 由 GetRowMax 落 maxUb_ 后跨 VEC 段读取（dav_3510 同一 __VEC_SCOPE__ 内 Store->Load 不保证读到
// 刚写值，实测取到旧值），与锚已验证的 GetRowMax->ComputeSubExpTail 跨段 maxUb 传递同型。
// 不足 VF_LEN_B32 的尾段不经折页：m_run 已覆盖尾段，尾段 Σexp 转经已验证的 ComputeSubExpTail+ReduceSum
// 路径（round3 掩码尾段教训），结果加回 s 槽。
template <typename T1, typename T2, uint64_t reduction, uint64_t isWeight, uint64_t labelS, uint64_t ignorex, uint64_t legacyOnly>
__aicore__ inline void CrossEntropyLossBigC<T1, T2, reduction, isWeight, labelS, ignorex, legacyOnly>::ChunkFoldStats(
    LocalTensor<T1>& xUb, int32_t off, int32_t elems, int32_t slot)
{
    LocalTensor<float> statsUb = chunkStatsUb_.Get<float>();
    LocalTensor<float> tmpUb = tmpUb_.Get<float>();
    LocalTensor<float> maxUb = maxUb_.Get<float>();
    auto statsAddr = (__ubuf__ float*)statsUb.GetPhyAddr();
    auto tmpAddr = (__ubuf__ float*)tmpUb.GetPhyAddr();
    auto maxUbAddr = (__ubuf__ float*)maxUb.GetPhyAddr();
    auto srcAddr = (__ubuf__ T1*)xUb.GetPhyAddr() + off;
    const int32_t nFull = elems / VF_LEN_B32;
    const int32_t tail = elems - nFull * VF_LEN_B32;
    const bool hasTail = tail > 0;
    LocalTensor<T1> chunkView = xUb[off];
    GetRowMax<T1>(elems, maxUb, chunkView); // 行运行最大值（native T1 粒度，跨 chunk 单调不减）
    // 满 VReg 段单累加器折页 Σexp(x−m_run)：循环体内无 if/条件累加器（类型分派在循环外）
    __VEC_SCOPE__
    {
        RegTensor<float> mBrc, srcRegFp32, subReg, expReg, acc0, sFold;
        RegTensor<T1> srcRegT1;
        MaskReg pAll = Reg::CreateMask<float, MaskPattern::ALL>();
        MaskReg pOne = CreateMask<float, MaskPattern::VL1>();
        AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(mBrc, maxUbAddr);
        AscendC::Reg::Duplicate(acc0, 0.0f);
        if constexpr (sizeof(T1) == 2) {
            for (uint16_t t = 0; t < (uint16_t)nFull; ++t) {
                AddrReg srcOffset = AscendC::Reg::CreateAddrReg<T1>(t, VF_LEN_B32);
                AscendC::Reg::LoadAlign<T1, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(srcRegT1, srcAddr, srcOffset);
                AscendC::Reg::Cast<float, T1, castB16ToB32>(srcRegFp32, srcRegT1, pAll);
                AscendC::Reg::Sub(subReg, srcRegFp32, mBrc, pAll);
                AscendC::Reg::Exp(expReg, subReg, pAll);
                AscendC::Reg::Add(acc0, acc0, expReg, pAll);
            }
        } else {
            for (uint16_t t = 0; t < (uint16_t)nFull; ++t) {
                AddrReg srcOffset = AscendC::Reg::CreateAddrReg<T1>(t, VF_LEN_B32);
                AscendC::Reg::LoadAlign((RegTensor<T1>&)srcRegFp32, srcAddr, srcOffset);
                AscendC::Reg::Sub(subReg, srcRegFp32, mBrc, pAll);
                AscendC::Reg::Exp(expReg, subReg, pAll);
                AscendC::Reg::Add(acc0, acc0, expReg, pAll);
            }
        }
        AscendC::Reg::Reduce<AscendC::Reg::ReduceType::SUM>(sFold, acc0, pAll);
        AscendC::Reg::Store(statsAddr + MAX_STAT_CHUNKS + slot, sFold, 1);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(mBrc, maxUbAddr);
        AscendC::Reg::Store(statsAddr + slot, mBrc, 1);
    }
    if (hasTail) { // 尾段 [nFull*VF_LEN_B32, elems)：已验证路径求 Σexp(x−m_run)，加回 s 槽
        const int32_t alignTail = (tail + ONE_BLOCK_NUM_B32 - 1) / ONE_BLOCK_NUM_B32 * ONE_BLOCK_NUM_B32;
        LocalTensor<T1> tailView = xUb[off + nFull * VF_LEN_B32];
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
        ComputeSubExpTail<T1>(tailView, maxUb, expView, tail, tail);
        uint32_t srcShape[2] = {1, static_cast<uint32_t>(alignTail)};
        AscendC::ReduceSum<float, AscendC::Pattern::Reduce::AR, true>(tailSumView, expView, srcShape, false);
        const uint32_t tailSumAddr = 11 * ONE_BLOCK_NUM_B32;
        __VEC_SCOPE__
        {
            RegTensor<float> sFoldReg, sTailReg, sOutReg;
            MaskReg pOne = CreateMask<float, MaskPattern::VL1>();
            AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(sFoldReg,
                                                                                 statsAddr + MAX_STAT_CHUNKS + slot);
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
template <typename T1, typename T2, uint64_t reduction, uint64_t isWeight, uint64_t labelS, uint64_t ignorex, uint64_t legacyOnly>
__aicore__ inline void CrossEntropyLossBigC<T1, T2, reduction, isWeight, labelS, ignorex, legacyOnly>::MergeChunkStats(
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
template <typename T1, typename T2, uint64_t reduction, uint64_t isWeight, uint64_t labelS, uint64_t ignorex, uint64_t legacyOnly>
__aicore__ inline void CrossEntropyLossBigC<T1, T2, reduction, isWeight, labelS, ignorex, legacyOnly>::ComputeLogProbChunk(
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
template <typename T1, typename T2, uint64_t reduction, uint64_t isWeight, uint64_t labelS, uint64_t ignorex, uint64_t legacyOnly>
__aicore__ inline void CrossEntropyLossBigC<T1, T2, reduction, isWeight, labelS, ignorex, legacyOnly>::GatherLossBatch(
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

template <typename T1, typename T2, uint64_t reduction, uint64_t isWeight, uint64_t labelS, uint64_t ignorex, uint64_t legacyOnly>
__aicore__ inline void CrossEntropyLossBigC<T1, T2, reduction, isWeight, labelS, ignorex, legacyOnly>::ComputeSoftAndSmooth(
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

template <typename T1, typename T2, uint64_t reduction, uint64_t isWeight, uint64_t labelS, uint64_t ignorex, uint64_t legacyOnly>
__aicore__ inline void CrossEntropyLossBigC<T1, T2, reduction, isWeight, labelS, ignorex, legacyOnly>::RunLegacyRows(
    int64_t nOffset, int32_t nOnceCore, LocalTensor<float>& maxUb, LocalTensor<float>& tmpUb,
    LocalTensor<float>& sumUb, LocalTensor<T2>& targetUb)
{
    // 基线三遍式行体（ComputeMax → ReduceTail → ReduceAfter → SubAndLoss），与基线 43312e178 逐字一致。
    for (int32_t j = 0; j < nOnceCore; j++) {
        CleanMaxUb(maxUb);
        ComputeMax(nOffset, j, maxUb);
        ComputeReduceTail(nOffset, j, maxUb, tmpUb, sumUb);
        ComputeReduceAfter(nOffset, j, maxUb, tmpUb, sumUb);
        ComputeSoftAndSmooth(nOffset, j, maxUb, tmpUb, targetUb);
    }
}

template <typename T1, typename T2, uint64_t reduction, uint64_t isWeight, uint64_t labelS, uint64_t ignorex, uint64_t legacyOnly>
__aicore__ inline void CrossEntropyLossBigC<T1, T2, reduction, isWeight, labelS, ignorex, legacyOnly>::RunOptimizedRows(
    int64_t nOffset, int32_t nOnceCore, LocalTensor<float>& maxUb, LocalTensor<float>& tmpUb,
    LocalTensor<float>& sumUb)
{
    // labelS==0 两遍式行体：pass1 在线 max+sumexp → 行尾 lse epilogue → pass2 logProb 输出。
    for (int32_t j = 0; j < nOnceCore; j++) {
        CleanMaxUb(maxUb);
        ComputeOnlineMaxSum(nOffset, j, maxUb, tmpUb, sumUb);
        ComputeLseEpilogue(j, maxUb);
        ComputeLogProbOut(nOffset, j, maxUb);
    }
}

template <typename T1, typename T2, uint64_t reduction, uint64_t isWeight, uint64_t labelS, uint64_t ignorex, uint64_t legacyOnly>
__aicore__ inline void CrossEntropyLossBigC<T1, T2, reduction, isWeight, labelS, ignorex, legacyOnly>::Process()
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
    int32_t rowLoopNum = nLoopNum_;
    bool legacySmallC = false;
    if constexpr (labelS == 0) {
        if constexpr (legacyOnly == 0) { // legacyOnly 变体不含 v3.1/v4.1 代码，编译期排除
            legacySmallC = legacySmallC_ != 0;
            if (!legacySmallC) {
                if constexpr (reduction != 0) {
                    if (V41Eligible()) { // v4.1：行跨核切分（2 核/行、半行整驻留 12 槽环、pair-local tagged 8B）
                        RunHalfRowV41();
                        rowLoopNum = 0;
                    }
                }
            }
        }
    }
    for (int32_t i = 0; i < rowLoopNum; i++) {
        int32_t nOnceCore = (i == (nLoopNum_ - 1) && (nOnceCoreTail_ != 0)) ? nOnceCoreTail_ : nOnceCore_;
        LocalTensor<T2> targetUb = targetInQueue_.AllocTensor<T2>();
        int64_t nOffset = nOffsetStart_ + i * nOnceCore_;
        DataCopyTarget(nOnceCore, nOffset, targetUb);
        targetInQueue_.EnQue(targetUb);
        targetUb = targetInQueue_.DeQue<T2>();
        if constexpr (labelS == 0) {
            if constexpr (legacyOnly != 0) {
                RunLegacyRows(nOffset, nOnceCore, maxUb, tmpUb, sumUb, targetUb);
            } else if (legacySmallC) {
                RunLegacyRows(nOffset, nOnceCore, maxUb, tmpUb, sumUb, targetUb);
            } else {
                batchRows_ = nOnceCore; // 行间驻留预取的本批行数上界（仅传参，不改行循环迭代空间）
                RunOptimizedRows(nOffset, nOnceCore, maxUb, tmpUb, sumUb);
                // 三遍式的 ComputeSubAndLoss 已逐行写 loss，只有两遍式需要批 gather
                GatherLossBatch(nOnceCore, nOffset, targetUb);
            }
        } else {
            RunLegacyRows(nOffset, nOnceCore, maxUb, tmpUb, sumUb, targetUb);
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
