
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
 * \file group_norm_grad_big_ng_recompute_cperg_hw.h
 * \brief bigNG重计算模板（BigNGRecomputeCpergHW）kernel（tilingKey 621~625）：NG分核、
 * 单核完整持有各组CperG、HW/CperG分块重计算（stage1~stage4四段计算）。独立模板实现
 * （与small_hw/big_hw完全隔开：不共用基类，用户决策后续再考虑收敛优化）；相同静态函数
 * （stage1两个VF与ComputeDxRows）复用group_norm_grad_common公共件，stage4复用
 * group_norm_grad_nlase_reduce_common。
 * 代码结构/命名参考 layer_norm_grad_v3 transpose_regbase（dgamma/dbeta）模板：
 * Process直接呈现四个stage的分核派发与SyncAll层级；stage1~stage3的Init用GET_TILING_DATA_MEMBER
 * 自加载子tilingdata，核号相关（尾核判定/GM起点offset）全部收敛在各stage Init；
 * StageXProcess处理loop、持久化tensor申请与gm offset，切到单块数据时交给StageXCompute
 * 完整处理，VF处理Reg层级的数据；buffer采用TBufPool（各stage共享basePool区域，
 * Reset收敛在各stage Init内部）；统一搬运CopyIn/CopyOut与LastReduceSum/UpdateCache/VectorAdd/
 * CopyUB2UB等均为group_norm_grad_common公共件，本模板直接复用。
 * stage1: reduce HW 得 ds/db（NC分核、单核处理完整HW；完整HW按HwFactor分块，主块/折叠块
 *         配对累加+UpdataCache二分树，整体复用big_hw方案，结果直接从cache层搬出GM）
 * stage2: NC reduce 成 NG（sum1/sum2）+ dgamma中间量（NG分核：单核按序处理其各组完整CperG，
 *         组内CperG按factor分块=轮复用主/折叠+UpdataCache机构；dgamma用原始ds/db按组标量
 *         计算；组末cache结果行LastReduceSum直接落sum行[本核组数]；单核完整持有一个CperG
 *         故无partial GM、无OneCore跨核reduce）
 * stage3: 计算 dx（NG分核：单核按序处理其各组，组内CperG按factor分块——每块载入固定gamma
 *         切片，块内HW方向内循环；直接嵌套循环无tile序号解码定位；gamma与sum1/sum2派生
 *         标量组内各分块共享，仅最内层搬运/计算按分块进行）
 * stage4: NC reduce 成 C（复用 group_norm_grad_nlase_reduce_common：tiling解析/init/buffer
 *         分配/执行核数包裹由其自管理，mode1/mode2与buffer细节对主kernel不可见）
 */
#ifndef GROUP_NORM_GRAD_BIG_NG_RECOMPUTE_CPERG_HW_H
#define GROUP_NORM_GRAD_BIG_NG_RECOMPUTE_CPERG_HW_H

#pragma once

#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"
#include "group_norm_grad_base.h"
#include "group_norm_grad_common.h"
#include "group_norm_grad_nlase_reduce_common.h"

namespace GroupNormGrad {
using namespace AscendC;

template <typename T, typename U>
class GroupNormGradBigNGRecomputeCpergHw : public GroupNormGradBase {
public:
    __aicore__ inline GroupNormGradBigNGRecomputeCpergHw() : GroupNormGradBase(){};
    __aicore__ inline ~GroupNormGradBigNGRecomputeCpergHw(){};

    __aicore__ inline void Init(GM_ADDR dy, GM_ADDR mean, GM_ADDR rstd, GM_ADDR x, GM_ADDR gamma, GM_ADDR dx,
                                GM_ADDR dgamma, GM_ADDR dbeta, GM_ADDR workspace, GM_ADDR tilingData, TPipe* pipeIn);
    __aicore__ inline void Process();

private:
    // 总体
    __aicore__ inline void BigNGBaseInit();
    // stage1（HW分块：主块/折叠块+UpdataCache二分树，整体复用big_hw方案）
    __aicore__ inline void BigNGStage1Init();
    __aicore__ inline void BigNGStage1Process();
    // 单个HW分块计算：搬入[ncOff起curRows行]x[hwOff起curHw列]（dy与x，按行pitch=HwAlign对齐
    // 搬入），分块内两个VF覆盖curHw<=VL与curHw>VL（整长分块与HW尾块各用其口径的折叠参数）
    __aicore__ inline void BigNGStage1ComputeChunk(int64_t ncOff, int64_t hwOff, int64_t curRows, int64_t curHw,
                                                   const LocalTensor<float>& binaryTmp, const LocalTensor<float>& dsOut,
                                                   const LocalTensor<float>& dbOut);
    // 二分树结果cache层经outQue搬出到GM（CopyUB2UB过渡到Que tensor，EnQue/DeQue管理V->MTE3同步）
    __aicore__ inline void BigNGStage1CopyOutResult(TQue<QuePosition::VECOUT, 2>& outQueue,
                                                    const GlobalTensor<float>& dstGM,
                                                    const LocalTensor<float>& cacheRow, int64_t curRows);
    // stage2（NG分核：单核按序处理其各组完整CperG）
    __aicore__ inline void BigNGStage2Init();
    __aicore__ inline void BigNGStage2Process();
    // 单组处理：组内CperG按factor分块=轮（主/折叠配对+UpdataCache二分树），组末cache结果行
    // LastReduceSum直接落sum行[localGroup]
    __aicore__ inline void BigNGStage2ComputeGroup(
        int64_t globalNg, int64_t localGroup, float meanV, float rstdV, const LocalTensor<float>& dsMain,
        const LocalTensor<float>& dbMain, const LocalTensor<float>& dsFold, const LocalTensor<float>& dbFold,
        const LocalTensor<float>& dsCache, const LocalTensor<float>& dbCache, const LocalTensor<float>& gammaF32,
        const LocalTensor<float>& reduceSumTmp, const LocalTensor<float>& sum1Row, const LocalTensor<float>& sum2Row);
    // 单块计算：ds/db/gamma分块搬入，dgamma中间量（原始ds/db按组标量），dx路径乘gammaF32物化
    // 到partial行 + 折叠块配对VectorAdd + UpdataCache
    __aicore__ inline void BigNGStage2ComputeChunk(int64_t globalNg, int64_t gIdx, int64_t cOff, int64_t curFactor,
                                                   float meanV, float rstdV, const LocalTensor<float>& dsOut,
                                                   const LocalTensor<float>& dbOut, const LocalTensor<float>& gammaF32);
    // dgamma中间量：out[c] = (ds[c] - db[c]*mean) * rstd（按组标量，与家族公式逐序一致）
    __aicore__ inline void ComputeDgammaChunkScalar(const LocalTensor<float>& dsBlk, const LocalTensor<float>& dbBlk,
                                                    const LocalTensor<float>& outBlk, uint32_t curFactor, float meanV,
                                                    float rstdV);
    // dst[0..curFactor) = src[0..curFactor) * gammaF32[0..curFactor)（乘gamma物化，保持与GPU一致）
    __aicore__ inline void MulRowByGammaF32(const LocalTensor<float>& dstRow, const LocalTensor<float>& srcRow,
                                            const LocalTensor<float>& gammaF32, uint32_t curFactor);
    // 本核sum行经outQue搬出到GM（CopyUB2UB过渡到Que tensor，EnQue/DeQue管理V->MTE3同步）
    __aicore__ inline void BigNGStage2CopyOutSums(const GlobalTensor<float>& dstGM, const LocalTensor<float>& rowTensor,
                                                  int64_t groups);
    // 组标量读取（mean/rstd按GM标量读，NG可超核数不做[NG]全载）
    __aicore__ inline void LoadGroupScalars(int64_t ngIdx, float& meanOut, float& rstdOut);
    // stage3（NG分核：单核按序处理其各组，组内CperG/HW分块嵌套循环）
    __aicore__ inline void BigNGStage3Init();
    __aicore__ inline void BigNGStage3Process();
    __aicore__ inline void BigNGStage3Compute(int64_t gmOffset, int64_t cStart, int64_t curC, float rstdScalar,
                                              float c2, float c3);
    __aicore__ inline void LoadNgScalars(int64_t ngIdx, float& rstdOut, float& c2Out, float& c3Out);

private:
    TPipe* pipe_ = nullptr;
    int32_t curBlockIdx_ = 0;
    GM_ADDR tilingDataAddr_ = nullptr;
    GM_ADDR workspaceAddr_ = nullptr;
    // base
    int64_t N = 0;
    int64_t C = 0;
    int64_t G = 0;
    int64_t CPerG = 0;
    int64_t HxW = 1;
    int64_t NG = 0;
    int64_t allEleNum = 0;
    uint32_t ubSize = 0;
    bool dxIsRequire = true;
    bool dgammaIsRequire = true;
    bool dbetaIsRequire = true;
    // 各stage使用核数（Process派发守卫先于各stage Init执行，从base tilingdata解析）
    uint32_t stage1UsedCoreNum = 0;
    uint32_t stage2UsedCoreNum = 0;
    uint32_t stage3UsedCoreNum = 0;
    // stage1（NC分核循环 + HW分块切分量，与big_hw一致；二分折叠参数为“本次载入行”的折叠参数）
    uint32_t stage1Factor = 0;
    uint32_t stage1HwAlign = 0;            // dy/x HW分块行pitch（行首32B对齐）
    uint32_t stage1BinaryQuotient = 0;     // 整长分块二分折叠前半段长度（HW>VLen）
    uint32_t stage1BinaryK = 0;            // 整长分块二分折叠层数
    uint32_t stage1BinaryLastNum = 0;      // 整长分块二分折叠最终尾段长度
    uint32_t stage1HwFactor = 0;           // HW轴分块长度（元素）
    uint32_t stage1BinaryTailQuotient = 0; // HW尾块二分折叠前半段长度
    uint32_t stage1BinaryTailK = 0;        // HW尾块二分折叠层数
    uint32_t stage1BinaryTailLastNum = 0;  // HW尾块二分折叠最终尾段长度
    int64_t stage1BasicBlockLoop = 0;      // 主块轮数（二分树，轮数<=1时为0）
    int64_t stage1MainFoldCount = 0;       // 整长折叠块配对数
    int64_t currentStage1HwLoop = 0;       // HW整分块轮数（HW/HwFactor）
    int64_t stage1HwTail = 0;              // HW尾块长度（HW%HwFactor）
    int64_t stage1ResultCacheId = 0;       // 二分树最终结果所在cache层
    uint32_t stage1CacheBufferCount = 0;   // UpdataCache二分树cache层数
    uint32_t stage1RowsAlign = 0;          // partial/cache/outQue行pitch（factor按fp32块32B对齐）
    int64_t currentStage1Loop = 0;         // 本核主块数
    int64_t currentStage1Tail = 0;         // 本核尾块行数
    // stage2（NG分核 + 组内CperG分块切分量）
    uint32_t stage2Factor = 0;
    uint32_t stage2FactorAlign = 0;      // 分块行pitch（元素，32B对齐，tiling提供）
    uint32_t stage2CacheBufferCount = 0; // 组内UpdataCache二分树cache层数
    int64_t currentStage2Groups = 0;     // 本核NG组数
    int64_t currentStage2GroupStart = 0; // 本核起始NG组序号
    int64_t currentStage2Loop = 0;       // 组内整分块轮数（CPerG/factor）
    int64_t currentStage2Tail = 0;       // 组内尾块长度（CPerG%factor）
    int64_t basicBlockLoop = 0;          // 组内二分累加的主块轮数
    int64_t mainFoldCount = 0;           // 组内二分折叠块数
    int64_t resultCacheID = 0;           // 组内二分树最终结果所在cache层
    int64_t stage2BlocksPerG = 0;        // 组内数据块数（ceil(CPerG/factor)）
    // stage3（NG分核 + 组内CperG/HW分块切分量）
    uint32_t stage3Factor = 0;
    uint32_t stage3HwAlign = 0;          // dy/x/dx HW分块行pitch（行首32B对齐）
    uint32_t stage3HwFactor = 0;         // HW轴分块长度（元素）
    int64_t stage3BlocksPerG = 0;        // 每组的数据块数
    int64_t stage3TailC = 0;             // 每组尾块的C数量
    int64_t currentStage3Groups = 0;     // 本核NG组数
    int64_t currentStage3GroupStart = 0; // 本核起始NG组序号
    // stage4
    GroupNormGradNlaseReduceCommon<U> nlaseReduce_;
    // GM：全局输入输出
    GlobalTensor<T> dyInTensorGM;
    GlobalTensor<T> xInTensorGM;
    GlobalTensor<T> dxOutTensorGM;
    GlobalTensor<U> meanInTensorGM;
    GlobalTensor<U> rstdInTensorGM;
    GlobalTensor<U> gammaInTensorGM;
    GlobalTensor<U> dgammaOutTensorGM;
    GlobalTensor<U> dbetaOutTensorGM;
    // GM：共享workspace（float元素）：wsDs[NC] | wsDb[NC] | wsDgamma[NC] | sum1[NG] | sum2[NG]
    // （对比small/big无partial段：单核完整持有一个CperG无跨核同步；sum为[NG]两行，
    // 本核连续段一次搬出，stage3按组标量读回）
    GlobalTensor<float> dbWorkspaceGM;
    GlobalTensor<float> dsWorkspaceGM;
    GlobalTensor<float> dgammaWorkspaceGM;
    GlobalTensor<float> sum1GM;
    GlobalTensor<float> sum2GM;
    // GM：stage1本核视图（Init内按核起点offset，Compute不感知核号）
    GlobalTensor<T> dyInTensorGMStage1;
    GlobalTensor<T> xInTensorGMStage1;
    GlobalTensor<float> dsWorkspaceGMStage1;
    GlobalTensor<float> dbWorkspaceGMStage1;
    // buffer pool：base持有整个UB区域，各stage共用一个pool（各stage Init内reset后重新分配）
    NlaseReduceBufPool baseBufPool;
    NlaseReduceBufPool stageBufPool;
    // stage1 buffer
    TQue<QuePosition::VECIN, 2> inQueueDy;
    TQue<QuePosition::VECIN, 2> inQueueX;
    TQue<QuePosition::VECOUT, 2> outQueueDs;
    TQue<QuePosition::VECOUT, 2> outQueueDb;
    TBuf<TPosition::VECCALC> binaryFoldBuf;
    // stage1 专属buffer：主/折叠块partial与ds/db二分树cache（与big_hw一致）
    TBuf<TPosition::VECCALC> dsPartialBuf;
    TBuf<TPosition::VECCALC> dbPartialBuf;
    TBuf<TPosition::VECCALC> dsFoldBuf;
    TBuf<TPosition::VECCALC> dbFoldBuf;
    TBuf<TPosition::VECCALC> dsCacheBuf;
    TBuf<TPosition::VECCALC> dbCacheBuf;
    // stage2 buffer：ds/db/gamma分块搬入 + dgamma搬出 + 组内partial/fold/cache + sum行
    TQue<QuePosition::VECIN, 2> inQueueDs;
    TQue<QuePosition::VECIN, 2> inQueueDb;
    TQue<QuePosition::VECIN, 2> inQueueGamma;
    TQue<QuePosition::VECOUT, 2> outQueueDgamma;
    TBuf<TPosition::VECCALC> gammaF32Buf;
    TBuf<TPosition::VECCALC> dsPartialBuf2;
    TBuf<TPosition::VECCALC> dbPartialBuf2;
    TBuf<TPosition::VECCALC> dsFoldBuf2;
    TBuf<TPosition::VECCALC> dbFoldBuf2;
    TBuf<TPosition::VECCALC> dsCacheBuf2;
    TBuf<TPosition::VECCALC> dbCacheBuf2;
    TBuf<TPosition::VECCALC> sum1RowBuf;
    TBuf<TPosition::VECCALC> sum2RowBuf;
    TBuf<TPosition::VECCALC> reduceSumTmpBuf;
    TQue<QuePosition::VECOUT, 1> outQueueSum;
    // stage3 buffer
    TQue<QuePosition::VECIN, 2> inQueueDy3;
    TQue<QuePosition::VECIN, 2> inQueueX3;
    TQue<QuePosition::VECOUT, 2> outQueueDx;
    // gamma双buffer：组内相邻数据块的gamma搬入与上一块的搬出流动
    TQue<QuePosition::VECIN, 2> inQueueGamma3;
    TBuf<TPosition::VECCALC> gammaF32Buf3;

    constexpr static int64_t ONE_BUFFER = 1;
    constexpr static int64_t DOUBLE_BUFFER = 2;
    constexpr static int64_t CONST_ZERO = 0;
    constexpr static int64_t CONST_ONE = 1;
    constexpr static int64_t CONST_TWO = 2;
    constexpr static int64_t CONST_FOUR = 4;
};

// ============================ 总体 ============================
template <typename T, typename U>
__aicore__ inline void GroupNormGradBigNGRecomputeCpergHw<T, U>::BigNGBaseInit()
{
    GET_TILING_DATA_MEMBER(GroupNormGradBigNGRecomputeCpergHwTilingData, cPerGBase, baseTd, tilingDataAddr_);
    N = baseTd.N;
    C = baseTd.C;
    G = baseTd.G;
    CPerG = baseTd.CPerG;
    HxW = baseTd.HW;
    ubSize = static_cast<uint32_t>(baseTd.ubSize);
    dxIsRequire = (baseTd.dxIsRequire != 0);
    dgammaIsRequire = (baseTd.dgammaIsRequire != 0);
    dbetaIsRequire = (baseTd.dbetaIsRequire != 0);
    stage1UsedCoreNum = baseTd.stage1UsedCoreNum;
    stage2UsedCoreNum = baseTd.stage2UsedCoreNum;
    stage3UsedCoreNum = baseTd.stage3UsedCoreNum;
    NG = N * G;
    allEleNum = N * C * HxW;
    // base pool持有整个UB区域，供各stage pool共享
    pipe_->InitBufPool(baseBufPool, ubSize);
}

template <typename T, typename U>
__aicore__ inline void GroupNormGradBigNGRecomputeCpergHw<T, U>::Init(GM_ADDR dy, GM_ADDR mean, GM_ADDR rstd, GM_ADDR x,
                                                                      GM_ADDR gamma, GM_ADDR dx, GM_ADDR dgamma,
                                                                      GM_ADDR dbeta, GM_ADDR workspace,
                                                                      GM_ADDR tilingData, TPipe* pipeIn)
{
    ASSERT(GetBlockNum() != 0 && "block dim can not be zero!");
    pipe_ = pipeIn;
    curBlockIdx_ = GetBlockIdx();
    tilingDataAddr_ = tilingData;
    workspaceAddr_ = workspace;
    BigNGBaseInit();

    dyInTensorGM.SetGlobalBuffer((__gm__ T*)dy, allEleNum);
    xInTensorGM.SetGlobalBuffer((__gm__ T*)x, allEleNum);
    dxOutTensorGM.SetGlobalBuffer((__gm__ T*)dx, allEleNum);
    meanInTensorGM.SetGlobalBuffer((__gm__ U*)mean, NG);
    rstdInTensorGM.SetGlobalBuffer((__gm__ U*)rstd, NG);
    gammaInTensorGM.SetGlobalBuffer((__gm__ U*)gamma, C);
    dgammaOutTensorGM.SetGlobalBuffer((__gm__ U*)dgamma, C);
    dbetaOutTensorGM.SetGlobalBuffer((__gm__ U*)dbeta, C);
    // workspace布局（float元素）：wsDs[NC] | wsDb[NC] | wsDgamma[NC] | sum1[NG] | sum2[NG]
    // （无partial段；sum两行全核可见：stage2按本核连续段写入，stage3按组标量读回）
    __gm__ float* wsBase = (__gm__ float*)workspaceAddr_;
    int64_t nc = N * C;
    dsWorkspaceGM.SetGlobalBuffer(wsBase, nc);
    dbWorkspaceGM.SetGlobalBuffer(wsBase + nc, nc);
    dgammaWorkspaceGM.SetGlobalBuffer(wsBase + 2 * nc, nc);
    sum1GM.SetGlobalBuffer(wsBase + 3 * nc, NG);
    sum2GM.SetGlobalBuffer(wsBase + 3 * nc + NG, NG);
}

template <typename T, typename U>
__aicore__ inline void GroupNormGradBigNGRecomputeCpergHw<T, U>::Process()
{
    // stage1：reduce HW得ds/db（NC分核、单核处理完整HW；HW按HwFactor分块，主块/折叠块
    // 配对累加+UpdataCache二分树，结果直接从cache层搬出GM；整体复用big_hw方案）
    if (curBlockIdx_ < static_cast<int32_t>(stage1UsedCoreNum)) {
        BigNGStage1Init();
        BigNGStage1Process();
    }
    SyncAll();

    // stage2：NC reduce成NG（sum1/sum2）+ dgamma中间量（NG分核：单核按序处理其各组完整CperG，
    // 无partial GM、无OneCore跨核reduce——单核完整持有一个CperG）
    // dx或dgamma计算才走stage2完整代码，否则跳过；SyncAll需全核参与，故置于核数判断之外
    // （require开关为全核一致条件）
    if (dxIsRequire || dgammaIsRequire) {
        if (curBlockIdx_ < static_cast<int32_t>(stage2UsedCoreNum)) {
            BigNGStage2Init();
            BigNGStage2Process();
        }
        SyncAll();
    }

    // stage3：计算dx（NG分核：单核按序处理其各组，组内CperG/HW分块嵌套循环）
    if (dxIsRequire) {
        // stage3前置SyncAll（实测必要行为，与small_hw/big_hw一致）：无此屏障时stage3首块搬入
        // 交付不完整；推测stage2尾部SyncAll的pipe drain时机差异是stage3首个MTE2搬入的必要前提
        SyncAll();
        if (curBlockIdx_ < static_cast<int32_t>(stage3UsedCoreNum)) {
            BigNGStage3Init();
            BigNGStage3Process();
        }
    }

    // stage4：NC reduce成C（dgamma/dbeta），复用NlaseReduce（tiling解析、buffer分配与执行
    // 核数包裹均由其Init/Process自管理，mode1/mode2对主kernel不可见）
    if (!dgammaIsRequire && !dbetaIsRequire) {
        return;
    }
    // 前置屏障：stage2/stage3的buffer/queue未释放（free/reset收敛在stage4的Init），需等
    // 全部搬出落地后才能进入pool reset，同时隔离相邻stage的MTE并发；SyncAll需全核参与
    SyncAll();
    GET_TILING_DATA_MEMBER(GroupNormGradBigNGRecomputeCpergHwTilingData, raReduceCommon, stage4Td, tilingDataAddr_);
    nlaseReduce_.Init(&stage4Td, pipe_, ubSize, baseBufPool);
    if (dgammaIsRequire) {
        nlaseReduce_.Process(dgammaWorkspaceGM, dgammaOutTensorGM);
    }
    if (dbetaIsRequire) {
        nlaseReduce_.Process(dbWorkspaceGM, dbetaOutTensorGM);
    }
}

// ============================ stage1: reduce HW 得 ds/db（HW分块，整体复用big_hw方案） ============================
template <typename T, typename U>
__aicore__ inline void GroupNormGradBigNGRecomputeCpergHw<T, U>::BigNGStage1Init()
{
    GET_TILING_DATA_MEMBER(GroupNormGradBigNGRecomputeCpergHwTilingData, cPerGStage1, stage1Td, tilingDataAddr_);
    stage1Factor = stage1Td.stage1Factor;
    stage1HwAlign = stage1Td.stage1HwAlign;
    stage1BinaryQuotient = stage1Td.stage1BinaryQuotient;
    stage1BinaryK = stage1Td.stage1BinaryK;
    stage1BinaryLastNum = stage1Td.stage1BinaryLastNum;
    stage1HwFactor = stage1Td.stage1HwFactor;
    stage1BinaryTailQuotient = stage1Td.stage1BinaryTailQuotient;
    stage1BinaryTailK = stage1Td.stage1BinaryTailK;
    stage1BinaryTailLastNum = stage1Td.stage1BinaryTailLastNum;

    // 本核NC范围（perCore/tailCore仅此处使用，compute只感知loop/tail；单核处理其NC行的
    // 完整HW，HW不再跨核切分）
    uint32_t perCore = stage1Td.stage1PerCore;
    uint32_t tailCore = stage1Td.stage1TailCore;
    bool isTailCore = (curBlockIdx_ == static_cast<int32_t>(stage1UsedCoreNum - 1));
    uint32_t currentStage1BlockFactor = isTailCore ? tailCore : perCore;
    currentStage1Loop = currentStage1BlockFactor / stage1Factor;
    currentStage1Tail = currentStage1BlockFactor % stage1Factor;
    // GM按本核NC起点offset，compute不感知核号
    int64_t ncOffset = static_cast<int64_t>(curBlockIdx_) * perCore;
    dyInTensorGMStage1.SetGlobalBuffer(dyInTensorGM.GetPhyAddr(ncOffset * HxW),
                                       static_cast<int64_t>(currentStage1BlockFactor) * HxW);
    xInTensorGMStage1.SetGlobalBuffer(xInTensorGM.GetPhyAddr(ncOffset * HxW),
                                      static_cast<int64_t>(currentStage1BlockFactor) * HxW);
    dsWorkspaceGMStage1.SetGlobalBuffer(dsWorkspaceGM.GetPhyAddr(ncOffset), currentStage1BlockFactor);
    dbWorkspaceGMStage1.SetGlobalBuffer(dbWorkspaceGM.GetPhyAddr(ncOffset), currentStage1BlockFactor);

    // HW分块轮数派生（Init内计算不下发）：currentStage1HwLoop为整分块轮数，stage1HwTail为
    // 尾块长度，折叠块与主块配对关系与stage2一致
    stage1BasicBlockLoop = stage1Td.stage1BasicBlock;
    stage1ResultCacheId = stage1Td.stage1ResultCacheId;
    stage1CacheBufferCount = stage1Td.stage1CacheBufferCount;
    currentStage1HwLoop = HxW / stage1HwFactor;
    stage1HwTail = HxW % stage1HwFactor;
    stage1MainFoldCount = currentStage1HwLoop - stage1BasicBlockLoop;
    stage1RowsAlign = CeilAlign(stage1Factor, static_cast<uint32_t>(BLOCK_BYTES / sizeof(float)));

    stageBufPool.Reset();
    pipe_->InitBufPool(stageBufPool, ubSize, baseBufPool);
    // dy/x按HW分块行pitch（行首32B对齐），双buffer使折叠块搬入与主块计算流动
    uint32_t chunkBufSize = stage1Factor * stage1HwAlign * sizeof(T);
    stageBufPool.InitBuffer(inQueueDy, DOUBLE_BUFFER, chunkBufSize);
    stageBufPool.InitBuffer(inQueueX, DOUBLE_BUFFER, chunkBufSize);
    // ds/db结果搬出（二分树cache层->GM过渡，行宽按rowsAlign吸收块对齐拷贝）
    stageBufPool.InitBuffer(outQueueDs, DOUBLE_BUFFER, stage1RowsAlign * sizeof(float));
    stageBufPool.InitBuffer(outQueueDb, DOUBLE_BUFFER, stage1RowsAlign * sizeof(float));
    stageBufPool.InitBuffer(binaryFoldBuf, stage1Td.stage1BinaryFoldSize);
    // 主块/折叠块partial各一对（ds/db），行宽按rowsAlign计
    stageBufPool.InitBuffer(dsPartialBuf, stage1RowsAlign * sizeof(float));
    stageBufPool.InitBuffer(dbPartialBuf, stage1RowsAlign * sizeof(float));
    stageBufPool.InitBuffer(dsFoldBuf, stage1RowsAlign * sizeof(float));
    stageBufPool.InitBuffer(dbFoldBuf, stage1RowsAlign * sizeof(float));
    // ds/db二分树cache：[cacheBufferCount][rowsAlign]
    stageBufPool.InitBuffer(dsCacheBuf, stage1CacheBufferCount * stage1RowsAlign * sizeof(float));
    stageBufPool.InitBuffer(dbCacheBuf, stage1CacheBufferCount * stage1RowsAlign * sizeof(float));
}

// UB切分层：NC块外层loop + 主块轮内层loop（折叠块配对累加+二分树），单块交给ComputeChunk完整处理
template <typename T, typename U>
__aicore__ inline void GroupNormGradBigNGRecomputeCpergHw<T, U>::BigNGStage1Process()
{
    LocalTensor<float> binaryTmp = binaryFoldBuf.Get<float>();
    LocalTensor<float> dsMain = dsPartialBuf.Get<float>();
    LocalTensor<float> dbMain = dbPartialBuf.Get<float>();
    LocalTensor<float> dsFold = dsFoldBuf.Get<float>();
    LocalTensor<float> dbFold = dbFoldBuf.Get<float>();
    LocalTensor<float> dsCache = dsCacheBuf.Get<float>();
    LocalTensor<float> dbCache = dbCacheBuf.Get<float>();
    int64_t ncLoopCnt = currentStage1Loop + ((currentStage1Tail != 0) ? 1 : 0);
    int64_t hwLoopCnt = (stage1BasicBlockLoop != 0) ? stage1BasicBlockLoop : 1;
    for (int64_t ncLoopIdx = 0; ncLoopIdx < ncLoopCnt; ncLoopIdx++) {
        int64_t curRows = (ncLoopIdx == currentStage1Loop && currentStage1Tail != 0) ? currentStage1Tail : stage1Factor;
        int64_t ncOff = ncLoopIdx * stage1Factor; // 本核视图内NC行偏移
        for (int64_t hwRound = 0; hwRound < hwLoopCnt; hwRound++) {
            // 主块：第hwRound个HW分块
            BigNGStage1ComputeChunk(ncOff, hwRound * stage1HwFactor, curRows, stage1HwFactor, binaryTmp, dsMain,
                                    dbMain);
            // 折叠块：与主块配对（整长折叠块或HW尾块），partial加到主块partial上
            bool hasFold = (stage1BasicBlockLoop != 0) &&
                           ((hwRound < stage1MainFoldCount) ||
                            (hwRound == stage1MainFoldCount && stage1HwTail > 0 && currentStage1HwLoop != 0));
            if (hasFold) {
                int64_t foldLen = (hwRound < stage1MainFoldCount) ? stage1HwFactor : stage1HwTail;
                int64_t foldHwOff = (hwRound + stage1BasicBlockLoop) * stage1HwFactor;
                BigNGStage1ComputeChunk(ncOff, foldHwOff, curRows, foldLen, binaryTmp, dsFold, dbFold);
                VectorAdd(dsMain, dsMain, dsFold, 1, curRows, curRows);
                VectorAdd(dbMain, dbMain, dbFold, 1, curRows, curRows);
            }
            // 轮间UpdataCache二分树累加
            UpdateCache(dsCache, dsMain, GetCacheId(hwRound), stage1RowsAlign, curRows);
            UpdateCache(dbCache, dbMain, GetCacheId(hwRound), stage1RowsAlign, curRows);
        }
        // 单核持有完整HW，无需多核同步：直接取二分树结果cache层搬出到GM
        BigNGStage1CopyOutResult(outQueueDs, dsWorkspaceGMStage1[ncOff], dsCache[stage1ResultCacheId * stage1RowsAlign],
                                 curRows);
        BigNGStage1CopyOutResult(outQueueDb, dbWorkspaceGMStage1[ncOff], dbCache[stage1ResultCacheId * stage1RowsAlign],
                                 curRows);
    }
}

// 单个HW分块计算：搬入[ncOff起curRows行]x[hwOff起curHw列]，两个VF得到每行的ds/db partial
template <typename T, typename U>
__aicore__ inline void GroupNormGradBigNGRecomputeCpergHw<T, U>::BigNGStage1ComputeChunk(
    int64_t ncOff, int64_t hwOff, int64_t curRows, int64_t curHw, const LocalTensor<float>& binaryTmp,
    const LocalTensor<float>& dsOut, const LocalTensor<float>& dbOut)
{
    int64_t gmOffset = ncOff * HxW + hwOff;
    LocalTensor<T> dyTensor = inQueueDy.AllocTensor<T>();
    CopyIn(dyTensor, dyInTensorGMStage1[gmOffset], curRows, curHw, stage1HwAlign, HxW);
    inQueueDy.EnQue(dyTensor);
    LocalTensor<T> xTensor = inQueueX.AllocTensor<T>();
    CopyIn(xTensor, xInTensorGMStage1[gmOffset], curRows, curHw, stage1HwAlign, HxW);
    inQueueX.EnQue(xTensor);
    dyTensor = inQueueDy.DeQue<T>();
    xTensor = inQueueX.DeQue<T>();
    // 分块内两个VF覆盖全部分块长度场景（b16搬入reg时cast到fp32）；整长分块与HW尾块
    // 各用其口径的二分折叠参数（尾块!=HwFactor时必为尾块口径）
    if (curHw <= VecLen_) {
        VFComputeDbetaDsRegFullLoad(xTensor, dyTensor, dbOut, dsOut, static_cast<uint32_t>(curHw), stage1HwAlign,
                                    VecLen_, static_cast<uint16_t>(curRows));
    } else {
        bool isFullChunk = (curHw == stage1HwFactor);
        uint32_t binaryQuotient = isFullChunk ? stage1BinaryQuotient : stage1BinaryTailQuotient;
        uint32_t binaryK = isFullChunk ? stage1BinaryK : stage1BinaryTailK;
        uint32_t binaryLastNum = isFullChunk ? stage1BinaryLastNum : stage1BinaryTailLastNum;
        VFComputeDbetaDsUBFullLoad(xTensor, dyTensor, dbOut, dsOut, binaryTmp, 0, static_cast<uint32_t>(curRows),
                                   static_cast<uint32_t>(curHw), stage1HwAlign, binaryQuotient, binaryK, binaryLastNum);
    }
    inQueueDy.FreeTensor(dyTensor);
    inQueueX.FreeTensor(xTensor);
}

// 二分树结果cache层经outQue搬出到GM（CopyUB2UB过渡到Que tensor，EnQue/DeQue管理V->MTE3同步）
template <typename T, typename U>
__aicore__ inline void GroupNormGradBigNGRecomputeCpergHw<T, U>::BigNGStage1CopyOutResult(
    TQue<QuePosition::VECOUT, 2>& outQueue, const GlobalTensor<float>& dstGM, const LocalTensor<float>& cacheRow,
    int64_t curRows)
{
    LocalTensor<float> outT = outQueue.AllocTensor<float>();
    CopyUB2UB(outT, cacheRow, curRows);
    outQueue.EnQue(outT);
    outT = outQueue.DeQue<float>();
    CopyOut(dstGM, outT, curRows);
    outQueue.FreeTensor(outT);
}

// ============================ stage2: NC reduce成NG + dgamma中间量（NG分核） ============================
template <typename T, typename U>
__aicore__ inline void GroupNormGradBigNGRecomputeCpergHw<T, U>::BigNGStage2Init()
{
    GET_TILING_DATA_MEMBER(GroupNormGradBigNGRecomputeCpergHwTilingData, cPerGStage2, stage2Td, tilingDataAddr_);
    stage2Factor = stage2Td.stage2Factor;
    stage2FactorAlign = stage2Td.stage2FactorAlign;
    stage2CacheBufferCount = stage2Td.stage2CacheBufferCount;

    // 本核NG组范围（groupsPerCore/groupsTailCore仅此处使用；各组CperG相同，主/尾核共用
    // 同一套组内切分参数）
    uint32_t groupsPerCore = stage2Td.stage2GroupsPerCore;
    uint32_t groupsTailCore = stage2Td.stage2GroupsTailCore;
    bool isTailCore = (curBlockIdx_ == static_cast<int32_t>(stage2UsedCoreNum - 1));
    currentStage2Groups = isTailCore ? static_cast<int64_t>(groupsTailCore) : static_cast<int64_t>(groupsPerCore);
    currentStage2GroupStart = static_cast<int64_t>(curBlockIdx_) * groupsPerCore;

    // 组内轮数派生（Init内计算不下发）：currentStage2Loop为整分块轮数，currentStage2Tail为
    // 尾块长度（尾块必落折叠侧：bb<rounds恒成立），折叠块与主块配对关系与stage1一致
    basicBlockLoop = static_cast<int64_t>(stage2Td.stage2BasicBlock);
    resultCacheID = static_cast<int64_t>(stage2Td.stage2ResultCacheId);
    currentStage2Loop = CPerG / stage2Factor;
    currentStage2Tail = CPerG % stage2Factor;
    mainFoldCount = currentStage2Loop - basicBlockLoop;
    stage2BlocksPerG = CeilDiv(CPerG, static_cast<int64_t>(stage2Factor));

    stageBufPool.Reset();
    pipe_->InitBufPool(stageBufPool, ubSize, baseBufPool);
    // ds/db分块搬入（单行[curFactor]，行宽按factorAlign计）
    stageBufPool.InitBuffer(inQueueDs, DOUBLE_BUFFER, stage2FactorAlign * sizeof(float));
    stageBufPool.InitBuffer(inQueueDb, DOUBLE_BUFFER, stage2FactorAlign * sizeof(float));
    if (dxIsRequire) {
        stageBufPool.InitBuffer(inQueueGamma, DOUBLE_BUFFER, stage2FactorAlign * sizeof(U));
        // 组内主块/折叠块partial各一对（ds/db）+ 二分树cache + LastReduceSum折叠临时
        // （U=fp32时gamma直接ReinterpretCast复用搬入tensor，无需gammaF32Buf）
        if constexpr (!IsSameType<U, float>::value) {
            stageBufPool.InitBuffer(gammaF32Buf, stage2FactorAlign * sizeof(float));
        }
        stageBufPool.InitBuffer(dsPartialBuf2, stage2FactorAlign * sizeof(float));
        stageBufPool.InitBuffer(dbPartialBuf2, stage2FactorAlign * sizeof(float));
        stageBufPool.InitBuffer(dsFoldBuf2, stage2FactorAlign * sizeof(float));
        stageBufPool.InitBuffer(dbFoldBuf2, stage2FactorAlign * sizeof(float));
        stageBufPool.InitBuffer(dsCacheBuf2, stage2CacheBufferCount * stage2FactorAlign * sizeof(float));
        stageBufPool.InitBuffer(dbCacheBuf2, stage2CacheBufferCount * stage2FactorAlign * sizeof(float));
        // sum1/sum2结果行[本核组数]（行宽按8元素对齐吸收CopyUB2UB块对齐拷贝）
        int64_t sumRowAlign = CeilAlign(static_cast<int64_t>(currentStage2Groups),
                                        static_cast<int64_t>(BLOCK_BYTES / sizeof(float)));
        stageBufPool.InitBuffer(sum1RowBuf, static_cast<uint32_t>(sumRowAlign) * sizeof(float));
        stageBufPool.InitBuffer(sum2RowBuf, static_cast<uint32_t>(sumRowAlign) * sizeof(float));
        // LastReduceSum折叠临时：foldPoint=FindNearestPower2(CeilDiv(factor,VL))，行宽按8对齐
        int64_t foldPoint = FindNearestPower2(
            CeilDiv(static_cast<int64_t>(stage2Factor), static_cast<int64_t>(VecLen_)));
        int64_t reduceTmpAlign = CeilAlign(foldPoint, static_cast<int64_t>(BLOCK_BYTES / sizeof(float)));
        stageBufPool.InitBuffer(reduceSumTmpBuf, static_cast<uint32_t>(reduceTmpAlign) * sizeof(float));
        stageBufPool.InitBuffer(outQueueSum, ONE_BUFFER, static_cast<uint32_t>(sumRowAlign) * sizeof(float));
    }
    if (dgammaIsRequire) {
        stageBufPool.InitBuffer(outQueueDgamma, DOUBLE_BUFFER, stage2FactorAlign * sizeof(float));
    }
}

// UB切分层：本核各组loop（组标量按组加载），单组交给ComputeGroup完整处理；组间串行
template <typename T, typename U>
__aicore__ inline void GroupNormGradBigNGRecomputeCpergHw<T, U>::BigNGStage2Process()
{
    if (!dxIsRequire && !dgammaIsRequire) {
        return;
    }
    if (dxIsRequire) {
        LocalTensor<float> dsMain = dsPartialBuf2.Get<float>();
        LocalTensor<float> dbMain = dbPartialBuf2.Get<float>();
        LocalTensor<float> dsFold = dsFoldBuf2.Get<float>();
        LocalTensor<float> dbFold = dbFoldBuf2.Get<float>();
        LocalTensor<float> dsCache = dsCacheBuf2.Get<float>();
        LocalTensor<float> dbCache = dbCacheBuf2.Get<float>();
        LocalTensor<float> gammaF32 = gammaF32Buf.Get<float>();
        LocalTensor<float> reduceSumTmp = reduceSumTmpBuf.Get<float>();
        LocalTensor<float> sum1Row = sum1RowBuf.Get<float>();
        LocalTensor<float> sum2Row = sum2RowBuf.Get<float>();
        for (int64_t localGroup = 0; localGroup < currentStage2Groups; localGroup++) {
            int64_t globalNg = currentStage2GroupStart + localGroup;
            float meanV = 0.0f;
            float rstdV = 0.0f;
            LoadGroupScalars(globalNg, meanV, rstdV);
            BigNGStage2ComputeGroup(globalNg, localGroup, meanV, rstdV, dsMain, dbMain, dsFold, dbFold, dsCache,
                                    dbCache, gammaF32, reduceSumTmp, sum1Row, sum2Row);
        }
        // 本核sum行连续段一次搬出（DataCopyPad支持非32B长度/地址，家族stage1已实证）
        BigNGStage2CopyOutSums(sum1GM[currentStage2GroupStart], sum1Row, currentStage2Groups);
        BigNGStage2CopyOutSums(sum2GM[currentStage2GroupStart], sum2Row, currentStage2Groups);
        return;
    }
    // dgamma-only路径：不做sum累加，仅按组按块计算dgamma中间量并搬出（partial/fold/gamma
    // 均为占位不消费，与家族DgammaOnly路径一致）
    LocalTensor<float> dsPlaceholder;    // dgamma-only路径不写partial，仅占位
    LocalTensor<float> dbPlaceholder;    // dgamma-only路径不写partial，仅占位
    LocalTensor<float> gammaPlaceholder; // dgamma-only路径不搬gamma，仅占位
    for (int64_t localGroup = 0; localGroup < currentStage2Groups; localGroup++) {
        int64_t globalNg = currentStage2GroupStart + localGroup;
        float meanV = 0.0f;
        float rstdV = 0.0f;
        LoadGroupScalars(globalNg, meanV, rstdV);
        int64_t loopCnt = (basicBlockLoop != 0) ? basicBlockLoop : 1;
        int64_t curFactor = (currentStage2Loop != 0) ? stage2Factor : currentStage2Tail;
        for (int64_t ubLoopIdx = 0; ubLoopIdx < loopCnt; ubLoopIdx++) {
            int64_t cOff = ubLoopIdx * stage2Factor;
            BigNGStage2ComputeChunk(globalNg, globalNg % G, cOff, curFactor, meanV, rstdV, dsPlaceholder, dbPlaceholder,
                                    gammaPlaceholder);
            bool hasFold = (basicBlockLoop != 0) &&
                           ((ubLoopIdx < mainFoldCount) ||
                            (ubLoopIdx == mainFoldCount && currentStage2Tail > 0 && currentStage2Loop != 0));
            if (hasFold) {
                int64_t foldFactor = (ubLoopIdx < mainFoldCount) ? stage2Factor : currentStage2Tail;
                int64_t foldCOff = (ubLoopIdx + basicBlockLoop) * stage2Factor;
                BigNGStage2ComputeChunk(globalNg, globalNg % G, foldCOff, foldFactor, meanV, rstdV, dsPlaceholder,
                                        dbPlaceholder, gammaPlaceholder);
            }
        }
    }
}

// 单组处理：组内CperG按factor分块=轮（主/折叠配对+UpdataCache二分树），组末cache结果行
// LastReduceSum直接落sum行[localGroup]（StoreUnAlign支持非对齐dst，全向量化写无标量UB store）
template <typename T, typename U>
__aicore__ inline void GroupNormGradBigNGRecomputeCpergHw<T, U>::BigNGStage2ComputeGroup(
    int64_t globalNg, int64_t localGroup, float meanV, float rstdV, const LocalTensor<float>& dsMain,
    const LocalTensor<float>& dbMain, const LocalTensor<float>& dsFold, const LocalTensor<float>& dbFold,
    const LocalTensor<float>& dsCache, const LocalTensor<float>& dbCache, const LocalTensor<float>& gammaF32,
    const LocalTensor<float>& reduceSumTmp, const LocalTensor<float>& sum1Row, const LocalTensor<float>& sum2Row)
{
    int64_t gIdx = globalNg % G;
    int64_t loopCnt = (basicBlockLoop != 0) ? basicBlockLoop : 1;
    int64_t curFactor = (currentStage2Loop != 0) ? stage2Factor : currentStage2Tail;
    for (int64_t ubLoopIdx = 0; ubLoopIdx < loopCnt; ubLoopIdx++) {
        int64_t cOff = ubLoopIdx * stage2Factor;
        BigNGStage2ComputeChunk(globalNg, gIdx, cOff, curFactor, meanV, rstdV, dsMain, dbMain, gammaF32);
        // 折叠块：与主块配对（整长折叠块或组内尾块，配对关系与stage1一致），partial加到主块上
        bool hasFold = (basicBlockLoop != 0) &&
                       ((ubLoopIdx < mainFoldCount) ||
                        (ubLoopIdx == mainFoldCount && currentStage2Tail > 0 && currentStage2Loop != 0));
        if (hasFold) {
            int64_t foldFactor = (ubLoopIdx < mainFoldCount) ? stage2Factor : currentStage2Tail;
            int64_t foldCOff = (ubLoopIdx + basicBlockLoop) * stage2Factor;
            BigNGStage2ComputeChunk(globalNg, gIdx, foldCOff, foldFactor, meanV, rstdV, dsFold, dbFold, gammaF32);
            VectorAdd(dsMain, dsMain, dsFold, 1, foldFactor, stage2FactorAlign);
            VectorAdd(dbMain, dbMain, dbFold, 1, foldFactor, stage2FactorAlign);
        }
        // 轮间UpdataCache二分树累加
        UpdateCache(dsCache, dsMain, GetCacheId(ubLoopIdx), stage2FactorAlign, curFactor);
        UpdateCache(dbCache, dbMain, GetCacheId(ubLoopIdx), stage2FactorAlign, curFactor);
    }
    // 组末：二分树结果行reduce成标量直接落sum行[localGroup]
    // 末轮reduce rSize：多轮时各主块均为整长factor（尾块必落折叠侧），单轮时为CPerG
    int64_t finalRSize = (stage2BlocksPerG > 1) ? stage2Factor : CPerG;
    LastReduceSum(sum1Row[localGroup], dsCache[resultCacheID * stage2FactorAlign], reduceSumTmp, 1, finalRSize,
                  stage2FactorAlign);
    LastReduceSum(sum2Row[localGroup], dbCache[resultCacheID * stage2FactorAlign], reduceSumTmp, 1, finalRSize,
                  stage2FactorAlign);
}

// 单块计算：ds/db/gamma分块搬入（wsDs/wsDb行=globalNg*CPerG+cOff，gamma行=gIdx*CPerG+cOff），
// dgamma中间量用原始ds/db按组标量先行计算搬出；dx路径乘gammaF32物化到partial行
template <typename T, typename U>
__aicore__ inline void GroupNormGradBigNGRecomputeCpergHw<T, U>::BigNGStage2ComputeChunk(
    int64_t globalNg, int64_t gIdx, int64_t cOff, int64_t curFactor, float meanV, float rstdV,
    const LocalTensor<float>& dsOut, const LocalTensor<float>& dbOut, const LocalTensor<float>& gammaF32)
{
    int64_t wsOff = globalNg * CPerG + cOff;
    LocalTensor<float> dsBlk = inQueueDs.AllocTensor<float>();
    CopyIn(dsBlk, dsWorkspaceGM[wsOff], curFactor);
    inQueueDs.EnQue(dsBlk);
    LocalTensor<float> dbBlk = inQueueDb.AllocTensor<float>();
    CopyIn(dbBlk, dbWorkspaceGM[wsOff], curFactor);
    inQueueDb.EnQue(dbBlk);
    LocalTensor<U> gammaBlk;
    if (dxIsRequire) {
        gammaBlk = inQueueGamma.AllocTensor<U>();
        CopyIn(gammaBlk, gammaInTensorGM[gIdx * CPerG + cOff], curFactor);
        inQueueGamma.EnQue(gammaBlk);
        gammaBlk = inQueueGamma.DeQue<U>();
    }
    dsBlk = inQueueDs.DeQue<float>();
    dbBlk = inQueueDb.DeQue<float>();

    // dgamma中间量：用原始ds/db先行计算搬出（按组标量广播，公式与家族逐序一致）
    if (dgammaIsRequire) {
        LocalTensor<float> dgammaOut = outQueueDgamma.AllocTensor<float>();
        ComputeDgammaChunkScalar(dsBlk, dbBlk, dgammaOut, static_cast<uint32_t>(curFactor), meanV, rstdV);
        outQueueDgamma.EnQue(dgammaOut);
        dgammaOut = outQueueDgamma.DeQue<float>();
        CopyOut(dgammaWorkspaceGM[wsOff], dgammaOut, curFactor);
        outQueueDgamma.FreeTensor(dgammaOut);
    }
    // 计算(ds x gamma)和(db x gamma)（物化乘积到partial行，reduce阶段纯求和，保持和GPU一致）
    if (dxIsRequire) {
        // U=fp32时CastToFp32From为空操作，必须ReinterpretCast直接复用gamma搬入tensor
        // （与家族stage3同范式），否则gammaF32Buf为未初始化垃圾值导致sum1/sum2错误
        LocalTensor<float> gammaF32Used;
        if constexpr (IsSameType<U, float>::value) {
            gammaF32Used = gammaBlk.template ReinterpretCast<float>();
        } else {
            gammaF32Used = gammaF32;
            CastToFp32From(gammaF32Used, gammaBlk, curFactor);
        }
        MulRowByGammaF32(dsOut, dsBlk, gammaF32Used, static_cast<uint32_t>(curFactor));
        MulRowByGammaF32(dbOut, dbBlk, gammaF32Used, static_cast<uint32_t>(curFactor));
        inQueueGamma.FreeTensor(gammaBlk);
    }
    inQueueDs.FreeTensor(dsBlk);
    inQueueDb.FreeTensor(dbBlk);
}

// dgamma中间量：out[c] = (ds[c] - db[c]*mean) * rstd（按组标量Muls/Sub，与家族BRC版逐序一致）
template <typename T, typename U>
__aicore__ inline void GroupNormGradBigNGRecomputeCpergHw<T, U>::ComputeDgammaChunkScalar(
    const LocalTensor<float>& dsBlk, const LocalTensor<float>& dbBlk, const LocalTensor<float>& outBlk,
    uint32_t curFactor, float meanV, float rstdV)
{
    __ubuf__ float* ubDs = (__ubuf__ float*)dsBlk.GetPhyAddr();
    __ubuf__ float* ubDb = (__ubuf__ float*)dbBlk.GetPhyAddr();
    __ubuf__ float* ubOut = (__ubuf__ float*)outBlk.GetPhyAddr();
    uint16_t chunkCnt = static_cast<uint16_t>((curFactor + VecLen_ - 1) / VecLen_);
    __VEC_SCOPE__
    {
        RegTensor<float> vregDs;
        RegTensor<float> vregDb;
        RegTensor<float> vregT;
        uint32_t sreg = curFactor;
        for (uint16_t i = 0; i < chunkCnt; i++) {
            MaskReg preg = UpdateMask<float>(sreg);
            LoadAlign(vregDs, ubDs + i * VecLen_);
            LoadAlign(vregDb, ubDb + i * VecLen_);
            Muls(vregT, vregDb, meanV, preg);
            Sub(vregT, vregDs, vregT, preg);
            Muls(vregT, vregT, rstdV, preg);
            StoreAlign(ubOut + i * VecLen_, vregT, preg);
        }
    }
}

// dst[0..curFactor) = src[0..curFactor) * gammaF32[0..curFactor)（乘gamma物化）
template <typename T, typename U>
__aicore__ inline void GroupNormGradBigNGRecomputeCpergHw<T, U>::MulRowByGammaF32(const LocalTensor<float>& dstRow,
                                                                                  const LocalTensor<float>& srcRow,
                                                                                  const LocalTensor<float>& gammaF32,
                                                                                  uint32_t curFactor)
{
    __ubuf__ float* ubDst = (__ubuf__ float*)dstRow.GetPhyAddr();
    __ubuf__ float* ubSrc = (__ubuf__ float*)srcRow.GetPhyAddr();
    __ubuf__ float* ubGamma = (__ubuf__ float*)gammaF32.GetPhyAddr();
    uint16_t chunkCnt = static_cast<uint16_t>((curFactor + VecLen_ - 1) / VecLen_);
    __VEC_SCOPE__
    {
        RegTensor<float> vreg;
        RegTensor<float> gammaReg;
        uint32_t sreg = curFactor;
        for (uint16_t i = 0; i < chunkCnt; i++) {
            MaskReg preg = UpdateMask<float>(sreg);
            LoadAlign(vreg, ubSrc + i * VecLen_);
            LoadAlign(gammaReg, ubGamma + i * VecLen_);
            Mul(vreg, vreg, gammaReg, preg);
            StoreAlign(ubDst + i * VecLen_, vreg, preg);
        }
    }
}

// 本核sum行经outQue搬出到GM（CopyUB2UB过渡到Que tensor，EnQue/DeQue管理V->MTE3同步）
template <typename T, typename U>
__aicore__ inline void GroupNormGradBigNGRecomputeCpergHw<T, U>::BigNGStage2CopyOutSums(
    const GlobalTensor<float>& dstGM, const LocalTensor<float>& rowTensor, int64_t groups)
{
    LocalTensor<float> outT = outQueueSum.AllocTensor<float>();
    CopyUB2UB(outT, rowTensor, groups);
    outQueueSum.EnQue(outT);
    outT = outQueueSum.DeQue<float>();
    CopyOut(dstGM, outT, groups);
    outQueueSum.FreeTensor(outT);
}

// 组标量读取（mean/rstd按GM标量读并cast到fp32；NG可超核数不做[NG]全载）
template <typename T, typename U>
__aicore__ inline void GroupNormGradBigNGRecomputeCpergHw<T, U>::LoadGroupScalars(int64_t ngIdx, float& meanOut,
                                                                                  float& rstdOut)
{
    if constexpr (IsSameType<U, bfloat16_t>::value) {
        meanOut = ToFloat(meanInTensorGM.GetValue(ngIdx));
        rstdOut = ToFloat(rstdInTensorGM.GetValue(ngIdx));
    } else if constexpr (IsSameType<U, half>::value) {
        meanOut = static_cast<float>(meanInTensorGM.GetValue(ngIdx));
        rstdOut = static_cast<float>(rstdInTensorGM.GetValue(ngIdx));
    } else {
        meanOut = meanInTensorGM.GetValue(ngIdx);
        rstdOut = rstdInTensorGM.GetValue(ngIdx);
    }
}

// ============================ stage3: 计算dx（NG分核） ============================
template <typename T, typename U>
__aicore__ inline void GroupNormGradBigNGRecomputeCpergHw<T, U>::BigNGStage3Init()
{
    GET_TILING_DATA_MEMBER(GroupNormGradBigNGRecomputeCpergHwTilingData, cPerGStage3, stage3Td, tilingDataAddr_);
    stage3Factor = stage3Td.stage3Factor;
    stage3HwAlign = stage3Td.stage3HwAlign;
    stage3HwFactor = stage3Td.stage3HwFactor;
    // 每组的数据块数与尾块C数（compute只感知块序号与shape）
    stage3BlocksPerG = CeilDiv(CPerG, static_cast<int64_t>(stage3Factor));
    stage3TailC = CPerG % stage3Factor;

    // 本核NG组范围（groupsPerCore/groupsTailCore仅此处使用）
    uint32_t groupsPerCore = stage3Td.stage3GroupsPerCore;
    uint32_t groupsTailCore = stage3Td.stage3GroupsTailCore;
    bool isTailCore = (curBlockIdx_ == static_cast<int32_t>(stage3UsedCoreNum - 1));
    currentStage3Groups = isTailCore ? static_cast<int64_t>(groupsTailCore) : static_cast<int64_t>(groupsPerCore);
    currentStage3GroupStart = static_cast<int64_t>(curBlockIdx_) * groupsPerCore;

    stageBufPool.Reset();
    pipe_->InitBufPool(stageBufPool, ubSize, baseBufPool);
    // 行pitch为HW分块pitch（行首32B对齐），buffer大小由factor*HwAlign*sizeof(T)直接算出
    uint32_t dxBufSize = stage3Factor * stage3HwAlign * sizeof(T);
    stageBufPool.InitBuffer(inQueueDy3, DOUBLE_BUFFER, dxBufSize);
    stageBufPool.InitBuffer(inQueueX3, DOUBLE_BUFFER, dxBufSize);
    stageBufPool.InitBuffer(outQueueDx, DOUBLE_BUFFER, dxBufSize);
    // gamma搬入GM源无对齐限制，但UB目的地址要求32B对齐：先按BLOCK_BYTES算出
    // 对齐字节数再申请（不依赖TBufPool内部取整）；双buffer使组内相邻数据块的gamma搬入
    // 与上一块计算/搬出流动
    int64_t gammaAlignBytes = Aligned(static_cast<int64_t>(stage3Factor) * static_cast<int64_t>(sizeof(U)),
                                      static_cast<int64_t>(BLOCK_BYTES));
    int64_t gammaF32AlignBytes = Aligned(static_cast<int64_t>(stage3Factor) * static_cast<int64_t>(sizeof(float)),
                                         static_cast<int64_t>(BLOCK_BYTES));
    stageBufPool.InitBuffer(inQueueGamma3, DOUBLE_BUFFER, static_cast<uint32_t>(gammaAlignBytes));
    stageBufPool.InitBuffer(gammaF32Buf3, static_cast<uint32_t>(gammaF32AlignBytes));
}

// 加载第ngIdx组的标量并计算dx公式的C2/C3（mean只参与C2/C3计算，元素值通过API接口获取）
template <typename T, typename U>
__aicore__ inline void GroupNormGradBigNGRecomputeCpergHw<T, U>::LoadNgScalars(int64_t ngIdx, float& rstdOut,
                                                                               float& c2Out, float& c3Out)
{
    float meanV;
    float rstdV;
    if constexpr (IsSameType<U, bfloat16_t>::value) {
        meanV = ToFloat(meanInTensorGM.GetValue(ngIdx));
        rstdV = ToFloat(rstdInTensorGM.GetValue(ngIdx));
    } else if constexpr (IsSameType<U, half>::value) {
        meanV = static_cast<float>(meanInTensorGM.GetValue(ngIdx));
        rstdV = static_cast<float>(rstdInTensorGM.GetValue(ngIdx));
    } else {
        meanV = meanInTensorGM.GetValue(ngIdx);
        rstdV = rstdInTensorGM.GetValue(ngIdx);
    }
    float sum1 = sum1GM.GetValue(ngIdx);
    float sum2 = sum2GM.GetValue(ngIdx);
    // 参考补括号和0的方案，控制FMA
    float d = static_cast<float>(CPerG * HxW);
    float s = 1.0f / d;
    float c2 = (sum2 * meanV + (0.0f - sum1)) * rstdV * rstdV * rstdV * s;
    float c3 = (0.0f - c2) * meanV + (0.0f - sum2 * rstdV * s);
    rstdOut = rstdV;
    c2Out = c2;
    c3Out = c3;
}

// UB切分层：本核各组loop（直接嵌套循环无tile序号解码定位），组内数据块loop，单块交给Compute
template <typename T, typename U>
__aicore__ inline void GroupNormGradBigNGRecomputeCpergHw<T, U>::BigNGStage3Process()
{
    for (int64_t localGroup = 0; localGroup < currentStage3Groups; localGroup++) {
        int64_t ngIdx = currentStage3GroupStart + localGroup;
        float rstdScalar = 0.0f;
        float c2 = 0.0f;
        float c3 = 0.0f;
        // 组标量仅按组加载一次（组内各数据块/HW分块共享）
        LoadNgScalars(ngIdx, rstdScalar, c2, c3);
        int64_t nIdx = ngIdx / G;
        int64_t gIdx = ngIdx % G;
        for (int64_t blkIdxInG = 0; blkIdxInG < stage3BlocksPerG; blkIdxInG++) {
            int64_t curC = (blkIdxInG == stage3BlocksPerG - 1 && stage3TailC != 0) ? stage3TailC : stage3Factor;
            int64_t cStart = gIdx * CPerG + blkIdxInG * stage3Factor;
            int64_t gmOffset = (nIdx * C + cStart) * HxW;
            BigNGStage3Compute(gmOffset, cStart, curC, rstdScalar, c2, c3);
        }
    }
}

// 单块计算：gamma搬入cast（块内共享）+ 数据块内HW方向内循环（dy/x分块搬入+ComputeDxRows+dx分块搬出）
template <typename T, typename U>
__aicore__ inline void GroupNormGradBigNGRecomputeCpergHw<T, U>::BigNGStage3Compute(int64_t gmOffset, int64_t cStart,
                                                                                    int64_t curC, float rstdScalar,
                                                                                    float c2, float c3)
{
    // 搬入stage3_factor的数据(gamma)并cast到fp32（同一数据块各HW分块共享，即“单核取几个
    // 固定的gamma”）
    LocalTensor<U> gammaU = inQueueGamma3.AllocTensor<U>();
    CopyIn(gammaU, gammaInTensorGM[cStart], curC);
    inQueueGamma3.EnQue(gammaU);
    gammaU = inQueueGamma3.DeQue<U>();
    LocalTensor<float> gammaF32;
    if constexpr (IsSameType<U, float>::value) {
        gammaF32 = gammaU.template ReinterpretCast<float>();
    } else {
        gammaF32 = gammaF32Buf3.Get<float>();
        CastToFp32From(gammaF32, gammaU, curC);
    }
    // HW方向内循环：同一数据块各HW分块共享gamma与sum1/sum2派生标量（c2/c3），
    // 仅最内层搬运/计算按分块进行
    int64_t hwLoopCnt = CeilDiv(HxW, static_cast<int64_t>(stage3HwFactor));
    int64_t hwTail = HxW % stage3HwFactor;
    for (int64_t hwIdx = 0; hwIdx < hwLoopCnt; hwIdx++) {
        int64_t curHw = (hwIdx == hwLoopCnt - 1 && hwTail != 0) ? hwTail : stage3HwFactor;
        int64_t chunkOffset = gmOffset + hwIdx * stage3HwFactor;
        // 搬入stage3_factor x curHw的数据(dy和x，按行pitch=stage3HwAlign对齐搬入，GM行距整行HxW)
        LocalTensor<T> dyTensor = inQueueDy3.AllocTensor<T>();
        CopyIn(dyTensor, dyInTensorGM[chunkOffset], curC, curHw, stage3HwAlign, HxW);
        inQueueDy3.EnQue(dyTensor);
        LocalTensor<T> xTensor = inQueueX3.AllocTensor<T>();
        CopyIn(xTensor, xInTensorGM[chunkOffset], curC, curHw, stage3HwAlign, HxW);
        inQueueX3.EnQue(xTensor);
        dyTensor = inQueueDy3.DeQue<T>();
        xTensor = inQueueX3.DeQue<T>();
        // 按element wise+broadcast计算出dx
        LocalTensor<T> dxTensor = outQueueDx.AllocTensor<T>();
        ComputeDxRows(dxTensor, dyTensor, xTensor, gammaF32, static_cast<uint32_t>(curC), static_cast<uint32_t>(curHw),
                      stage3HwAlign, rstdScalar, c2, c3);
        inQueueDy3.FreeTensor(dyTensor);
        inQueueX3.FreeTensor(xTensor);
        outQueueDx.EnQue(dxTensor);
        dxTensor = outQueueDx.DeQue<T>();
        // 搬出stage3_factor x curHw到gm（多行一次搬出：GM行距整行HxW，UB行距分块pitch）
        CopyOut(dxOutTensorGM[chunkOffset], dxTensor, curC, curHw, HxW, stage3HwAlign);
        outQueueDx.FreeTensor(dxTensor);
    }
    inQueueGamma3.FreeTensor(gammaU);
}

} // namespace GroupNormGrad
#endif // GROUP_NORM_GRAD_BIG_NG_RECOMPUTE_CPERG_HW_H
