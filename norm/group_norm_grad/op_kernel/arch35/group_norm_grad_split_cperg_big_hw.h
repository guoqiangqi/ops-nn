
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
 * \file group_norm_grad_split_cperg_big_hw.h
 * \brief split_cperg big_hw 模板 kernel（tilingKey 611~615）：NG全载、CperG分核、HW分块非全载
 * （stage1~stage4四段计算）。独立模板实现（与small_hw完全隔开：不共用基类，用户决策后续
 * 再考虑收敛优化）；相同静态函数（stage1两个VF与ComputeDxRows）复用group_norm_grad_common
 * 公共件，stage4复用group_norm_grad_nlase_reduce_common
 * 代码结构/命名参考 layer_norm_grad_v3 transpose_regbase（dgamma/dbeta）模板：
 * Process直接呈现四个stage的分核派发与SyncAll层级；stage1~stage3的Init用GET_TILING_DATA_MEMBER
 * 自加载子tilingdata，核号相关（尾核判定/GM起点offset/折叠点）全部收敛在各stage Init；
 * StageXProcess处理loop、持久化tensor申请与gm offset，切到单块数据时交给StageXCompute
 * 完整处理，VF处理Reg层级的数据；buffer采用TBufPool（各stage共享basePool区域，
 * Reset收敛在各stage Init内部）；lngv3 base提取件与统一搬运CopyIn/CopyOut（softmax_v2
 * 样式：1D连续与2D按行两种，内部只做搬运参数配置与dtype适配）均为
 * group_norm_grad_common公共件，本模板直接复用。
 * stage1: reduce HW 得 ds/db（NC分核、单核处理完整HW；完整HW按HwFactor分块，主块/折叠块
 *         配对累加+UpdataCache二分树，单核持有完整HW无需多核同步，结果直接从cache层搬出GM）
 * stage2: NC reduce 成 NG + dgamma中间量（主块折叠块+UpdataCache，LastReduceSum/NlastReduceSum）；
 *         第二阶段单核最终reduce：sum1/sum2落UB行后搬入mean/rstd直接向量计算c2/c3（Neg+MulAddDst
 *         显式FMA，括号与标量版一致）并搬出GM
 * stage3: 计算 dx（CperG切分数据块，块内HW方向内循环；c2/c3整行搬入按ngIdx取元素BRC广播，
 *         gamma与rstd标量块内各HW分块共享，仅最内层搬运/计算按分块进行）
 * stage4: NC reduce 成 C（复用 group_norm_grad_nlase_reduce_common：tiling解析/init/buffer
 *         分配/执行核数包裹由其自管理，mode1/mode2与buffer细节对主kernel不可见）
 */
#ifndef GROUP_NORM_GRAD_SPLIT_CPERG_BIG_HW_H
#define GROUP_NORM_GRAD_SPLIT_CPERG_BIG_HW_H

#pragma once

#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"
#include "group_norm_grad_base.h"
#include "group_norm_grad_common.h"
#include "group_norm_grad_nlase_reduce_common.h"

namespace GroupNormGrad {
using namespace AscendC;

template <typename T, typename U>
class GroupNormGradSplitCPerGBigHw : public GroupNormGradBase {
public:
    __aicore__ inline GroupNormGradSplitCPerGBigHw() : GroupNormGradBase(){};
    __aicore__ inline ~GroupNormGradSplitCPerGBigHw(){};

    __aicore__ inline void Init(GM_ADDR dy, GM_ADDR mean, GM_ADDR rstd, GM_ADDR x, GM_ADDR gamma, GM_ADDR dx,
                                GM_ADDR dgamma, GM_ADDR dbeta, GM_ADDR workspace, GM_ADDR tilingData, TPipe* pipeIn);
    __aicore__ inline void Process();

private:
    // 总体
    __aicore__ inline void SplitCPerGBaseInit();
    // stage1（HW分块：主块/折叠块+UpdataCache二分树）
    __aicore__ inline void SplitCPerGStage1Init();
    __aicore__ inline void SplitCPerGStage1Process();
    // 单个HW分块计算：搬入[ncOff起curRows行]x[hwOff起curHw列]（dy与x，按行pitch=HwAlign对齐
    // 搬入），分块内两个VF覆盖curHw<=VL与curHw>VL（整长分块与HW尾块各用其口径的折叠参数）
    __aicore__ inline void SplitCPerGStage1ComputeChunk(int64_t ncOff, int64_t hwOff, int64_t curRows, int64_t curHw,
                                                        const LocalTensor<float>& binaryTmp,
                                                        const LocalTensor<float>& dsOut,
                                                        const LocalTensor<float>& dbOut);
    // 二分树结果cache层经outQue搬出到GM（CopyUB2UB过渡到Que tensor，EnQue/DeQue管理V->MTE3同步）
    __aicore__ inline void SplitCPerGStage1CopyOutResult(TQue<QuePosition::VECOUT, 2>& outQueue,
                                                         const GlobalTensor<float>& dstGM,
                                                         const LocalTensor<float>& cacheRow, int64_t curRows);
    // stage2
    __aicore__ inline void SplitCPerGStage2Init();
    __aicore__ inline void SplitCPerGStage2CopyInBlock(int64_t cOff, int64_t curFactor, LocalTensor<float>& dsBlk,
                                                       LocalTensor<float>& dbBlk, LocalTensor<U>& gammaBlk);
    __aicore__ inline void SplitCPerGStage2ComputeDgammaOut(int64_t cOff, int64_t curFactor,
                                                            const LocalTensor<float>& dsBlk,
                                                            const LocalTensor<float>& dbBlk);
    __aicore__ inline void SplitCPerGStage2Process();
    __aicore__ inline void SplitCPerGStage2Compute(int64_t cOff, int64_t curFactor, int64_t ubLoopIdx,
                                                   const LocalTensor<float>& sumRound,
                                                   const LocalTensor<float>& sum1Cache,
                                                   const LocalTensor<float>& sum2Cache,
                                                   const LocalTensor<float>& reduceSumTmp);
    __aicore__ inline void SplitCPerGStage2DgammaOnlyProcess();
    __aicore__ inline void SplitCPerGStage2DgammaCompute(int64_t cOff, int64_t curFactor, int64_t ubLoopIdx);
    __aicore__ inline void SplitCPerGStage2CopyOutPartial(const GlobalTensor<float>& partialGM,
                                                          const LocalTensor<float>& cacheTensor);
    __aicore__ inline void SplitCPerGStage2OneCoreInit();
    __aicore__ inline void SplitCPerGStage2OneCoreProcess();
    // 单个sum partial的跨核RA reduce（结果落UB行，不再经GM中转）
    __aicore__ inline void SplitCPerGStage2ReducePartialToRow(const GlobalTensor<float>& partialGM,
                                                              const LocalTensor<float>& sumRes);
    // 结果行经outQue搬出到GM（CopyUB2UB过渡到Que tensor，EnQue/DeQue管理V->MTE3同步）
    __aicore__ inline void SplitCPerGStage2CopyOutRow(const GlobalTensor<float>& dstGM,
                                                      const LocalTensor<float>& rowTensor);
    __aicore__ inline void ComputeDgammaPartial(const LocalTensor<float>& dsBlk, const LocalTensor<float>& dbBlk,
                                                const LocalTensor<float>& outBlk, uint32_t curFactor);
    __aicore__ inline void MulBlockByGamma(LocalTensor<float>& block, const LocalTensor<U>& gammaBlk,
                                           uint32_t curFactor);
    // stage3
    __aicore__ inline void SplitCPerGStage3Init();
    __aicore__ inline void SplitCPerGStage3Process();
    __aicore__ inline void SplitCPerGStage3Compute(int64_t gmOffset, int64_t cStart, int64_t curC, int64_t ngIdx,
                                                   float rstdScalar);
    __aicore__ inline void LoadRstdScalar(int64_t ngIdx, float& rstdOut);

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
    // stage1（NC分核循环 + HW分块切分量；HwAlign为HW分块行pitch，二分折叠参数为
    // “本次载入行”的折叠参数；loop/tail类派生量参考stage2在Init内计算不下发）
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
    // stage2
    uint32_t stage2Factor = 0;
    uint32_t stage2FactorAlign = 0; // [NG][factor]块行pitch（元素，32B对齐，tiling提供）
    uint32_t stage2NGAlign = 0;
    uint32_t stage2CacheBufferCount = 0;
    int64_t currentStage2Loop = 0; // 本核主块数
    int64_t currentStage2Tail = 0; // 本核尾块CperG数量
    int64_t basicBlockLoop = 0;    // 二分累加的主块轮数
    int64_t mainFoldCount = 0;     // 二分折叠块数
    int64_t resultCacheID = 0;     // 二分树最终结果所在cache层
    // stage3（数据块切分 + HW分块切分量；HwAlign为HW分块行pitch）
    uint32_t stage3Factor = 0;
    uint32_t stage3HwAlign = 0;         // dy/x/dx HW分块行pitch（行首32B对齐）
    uint32_t stage3HwFactor = 0;        // HW轴分块长度（元素）
    int64_t stage3BlocksPerG = 0;       // 每G的CperG数据块数
    int64_t stage3TailC = 0;            // 每G尾块的C数量
    int64_t currentStage3Loop = 0;      // 本核数据块数
    int64_t currentStage3TileStart = 0; // 本核起始数据块序号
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
    // GM：共享workspace（float元素）：wsDs[NC] | wsDb[NC] | wsDgamma[NC]
    GlobalTensor<float> dbWorkspaceGM;
    GlobalTensor<float> dsWorkspaceGM;
    GlobalTensor<float> dgammaWorkspaceGM;
    // GM：stage1本核视图（Init内按核起点offset，Compute不感知核号）
    GlobalTensor<T> dyInTensorGMStage1;
    GlobalTensor<T> xInTensorGMStage1;
    GlobalTensor<float> dsWorkspaceGMStage1;
    GlobalTensor<float> dbWorkspaceGMStage1;
    // GM：stage2本核视图与sum段（[used2][NGAlign] partial + [NGAlign] c2/c3结果行）
    GlobalTensor<float> dsWorkspaceGMStage2;
    GlobalTensor<float> dbWorkspaceGMStage2;
    GlobalTensor<float> dgammaWorkspaceGMStage2;
    GlobalTensor<U> gammaInTensorGMStage2;
    GlobalTensor<float> sum1PartialGM;
    GlobalTensor<float> sum2PartialGM;
    GlobalTensor<float> c2GM;
    GlobalTensor<float> c3GM;
    // stage2常驻tensor：mean/rstd（Init经Que搬入后cast到fp32）
    LocalTensor<float> meanTensor;
    LocalTensor<float> rstdTensor;
    // stage2第二阶段（单核最终reduce）常驻tensor：mean/rstd（搬入后cast到fp32）
    LocalTensor<float> meanTensorOc;
    LocalTensor<float> rstdTensorOc;
    // buffer pool：base持有整个UB区域，各stage共用一个pool（各stage Init内reset后重新分配）
    NlaseReduceBufPool baseBufPool;
    NlaseReduceBufPool stageBufPool;
    // stage1 buffer
    TQue<QuePosition::VECIN, 2> inQueueDy;
    TQue<QuePosition::VECIN, 2> inQueueX;
    TQue<QuePosition::VECOUT, 2> outQueueDs;
    TQue<QuePosition::VECOUT, 2> outQueueDb;
    TBuf<TPosition::VECCALC> binaryFoldBuf;
    // stage1 big_hw专属buffer：主/折叠块partial与ds/db二分树cache
    TBuf<TPosition::VECCALC> dsPartialBuf;
    TBuf<TPosition::VECCALC> dbPartialBuf;
    TBuf<TPosition::VECCALC> dsFoldBuf;
    TBuf<TPosition::VECCALC> dbFoldBuf;
    TBuf<TPosition::VECCALC> dsCacheBuf;
    TBuf<TPosition::VECCALC> dbCacheBuf;
    // stage2 buffer
    TQue<QuePosition::VECIN, 3> inQueueDs;
    TQue<QuePosition::VECIN, 3> inQueueDb;
    TQue<QuePosition::VECIN, 2> inQueueGamma;
    TQue<QuePosition::VECOUT, 2> outQueueDgamma;
    TQue<QuePosition::VECIN, 1> inQueueMean;
    TQue<QuePosition::VECIN, 1> inQueueRstd;
    TBuf<TPosition::VECCALC> meanBuf;
    TBuf<TPosition::VECCALC> rstdBuf;
    TBuf<TPosition::VECCALC> sum1CacheBuf;
    TBuf<TPosition::VECCALC> sum2CacheBuf;
    TBuf<TPosition::VECCALC> sumRoundBuf;
    TBuf<TPosition::VECCALC> reduceSumTmpBuf;
    TQue<QuePosition::VECOUT, 1> outQueueSumPartial;
    // stage2 reduce buffer（第二阶段单核：partial搬入/reduce临时/结果行/c2/c3搬出）
    TQue<QuePosition::VECIN, 1> inQueueSum;
    TQue<QuePosition::VECOUT, 1> outQueueSum;
    TBuf<TPosition::VECCALC> sumTmpBuf;
    TBuf<TPosition::VECCALC> sum1ResBuf;
    TBuf<TPosition::VECCALC> sum2ResBuf;
    TBuf<TPosition::VECCALC> c2ResBuf;
    TBuf<TPosition::VECCALC> c3ResBuf;
    // 第二阶段mean/rstd搬入（b16先搬入再cast）
    TQue<QuePosition::VECIN, 1> inQueueMeanOc;
    TQue<QuePosition::VECIN, 1> inQueueRstdOc;
    TBuf<TPosition::VECCALC> meanBufOc;
    TBuf<TPosition::VECCALC> rstdBufOc;
    // stage3 buffer
    TQue<QuePosition::VECIN, 2> inQueueDy3;
    TQue<QuePosition::VECIN, 2> inQueueX3;
    TQue<QuePosition::VECOUT, 2> outQueueDx;
    // gamma双buffer：相邻数据块的gamma搬入与上一块的搬出流动
    TQue<QuePosition::VECIN, 2> inQueueGamma3;
    TBuf<TPosition::VECCALC> gammaF32Buf;
    // c2/c3完整行搬入（一次搬入全程复用，按ngIdx取元素BRC广播）
    TQue<QuePosition::VECIN, 1> inQueueC2;
    TQue<QuePosition::VECIN, 1> inQueueC3;
    LocalTensor<float> c2Tensor;
    LocalTensor<float> c3Tensor;

    constexpr static int64_t ONE_BUFFER = 1;
    constexpr static int64_t DOUBLE_BUFFER = 2;
    constexpr static int64_t TRIPLE_BUFFER = 3;
    constexpr static int64_t CONST_ZERO = 0;
    constexpr static int64_t CONST_ONE = 1;
    constexpr static int64_t CONST_TWO = 2;
    constexpr static int64_t CONST_FOUR = 4;
    constexpr static int64_t CONST_SIXTY_THREE = 63;
};

// ============================ 总体 ============================
template <typename T, typename U>
__aicore__ inline void GroupNormGradSplitCPerGBigHw<T, U>::SplitCPerGBaseInit()
{
    GET_TILING_DATA_MEMBER(GroupNormGradSplitCPerGBigHwTilingData, cPerGBase, baseTd, tilingDataAddr_);
    N = baseTd.N;
    stage2NGAlign = baseTd.NGAlign;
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
__aicore__ inline void GroupNormGradSplitCPerGBigHw<T, U>::Init(GM_ADDR dy, GM_ADDR mean, GM_ADDR rstd, GM_ADDR x,
                                                                GM_ADDR gamma, GM_ADDR dx, GM_ADDR dgamma,
                                                                GM_ADDR dbeta, GM_ADDR workspace, GM_ADDR tilingData,
                                                                TPipe* pipeIn)
{
    ASSERT(GetBlockNum() != 0 && "block dim can not be zero!");
    pipe_ = pipeIn;
    curBlockIdx_ = GetBlockIdx();
    tilingDataAddr_ = tilingData;
    workspaceAddr_ = workspace;
    SplitCPerGBaseInit();

    dyInTensorGM.SetGlobalBuffer((__gm__ T*)dy, allEleNum);
    xInTensorGM.SetGlobalBuffer((__gm__ T*)x, allEleNum);
    dxOutTensorGM.SetGlobalBuffer((__gm__ T*)dx, allEleNum);
    meanInTensorGM.SetGlobalBuffer((__gm__ U*)mean, NG);
    rstdInTensorGM.SetGlobalBuffer((__gm__ U*)rstd, NG);
    gammaInTensorGM.SetGlobalBuffer((__gm__ U*)gamma, C);
    dgammaOutTensorGM.SetGlobalBuffer((__gm__ U*)dgamma, C);
    dbetaOutTensorGM.SetGlobalBuffer((__gm__ U*)dbeta, C);
    // workspace布局（float元素）：wsDs[NC] | wsDb[NC] | wsDgamma[NC]
    // | sum1Partial[used2*NGAlign] | sum2Partial[used2*NGAlign] | c2[NGAlign] | c3[NGAlign]
    // （c2/c3由stage2第二阶段单核reduce后直接算好，stage3各核完整搬运复用；该段必须全核设置：
    // stage3所在核可能未参与stage2，其也要读c2/c3）
    __gm__ float* wsBase = (__gm__ float*)workspaceAddr_;
    int64_t nc = N * C;
    dsWorkspaceGM.SetGlobalBuffer(wsBase, nc);
    dbWorkspaceGM.SetGlobalBuffer(wsBase + nc, nc);
    dgammaWorkspaceGM.SetGlobalBuffer(wsBase + 2 * nc, nc);
    int64_t used2Ng = static_cast<int64_t>(stage2UsedCoreNum) * stage2NGAlign;
    sum1PartialGM.SetGlobalBuffer(wsBase + 3 * nc, used2Ng);
    sum2PartialGM.SetGlobalBuffer(wsBase + 3 * nc + used2Ng, used2Ng);
    c2GM.SetGlobalBuffer(wsBase + 3 * nc + 2 * used2Ng, stage2NGAlign);
    c3GM.SetGlobalBuffer(wsBase + 3 * nc + 2 * used2Ng + stage2NGAlign, stage2NGAlign);
}

template <typename T, typename U>
__aicore__ inline void GroupNormGradSplitCPerGBigHw<T, U>::Process()
{
    // stage1：reduce HW得ds/db（NC分核不变、单核处理完整HW；HW按HwFactor分块，
    // 主块/折叠块配对累加+UpdataCache二分树，结果直接从cache层搬出GM）
    if (curBlockIdx_ < static_cast<int32_t>(stage1UsedCoreNum)) {
        SplitCPerGStage1Init();
        SplitCPerGStage1Process();
    }
    SyncAll();

    // stage2：NC reduce成NG（sum1/sum2）+ dgamma中间量
    // dx或dgamma计算才走stage2完整代码，否则跳过（切分等用同一套逻辑）；
    // SyncAll需全核参与，故置于核数判断之外（require开关为全核一致条件）
    if (dxIsRequire || dgammaIsRequire) {
        if (curBlockIdx_ < static_cast<int32_t>(stage2UsedCoreNum)) {
            SplitCPerGStage2Init();
            if (dxIsRequire) {
                SplitCPerGStage2Process();
            } else {
                SplitCPerGStage2DgammaOnlyProcess();
            }
        }
        SyncAll();
    }
    if (dxIsRequire) {
        if (curBlockIdx_ == 0) {
            SplitCPerGStage2OneCoreInit();
            SplitCPerGStage2OneCoreProcess();
        }
        SyncAll();
    }

    // stage3：计算dx（CperG切分数据块不变；数据块内HW方向内循环，gamma与sum1/sum2派生
    // 标量块内各HW分块共享）
    if (dxIsRequire) {
        // stage3前置SyncAll（实测必要行为）：无此屏障时stage3首块搬入交付不完整（VEC_ERROR/
        // AIV error，e20与本轮A5实验两次复现）；stage2尾部SyncAll不可替代，推测其pipe drain
        // 时机差异是stage3首个MTE2搬入的必要前提，SyncAll需全核参与置于核数判断之外
        SyncAll();
        if (curBlockIdx_ < static_cast<int32_t>(stage3UsedCoreNum)) {
            SplitCPerGStage3Init();
            SplitCPerGStage3Process();
        }
    }

    // stage4：NC reduce成C（dgamma/dbeta），复用NlaseReduce（tiling解析、buffer分配与执行
    // 核数包裹均由其Init/Process自管理，mode1/mode2对主kernel不可见；切分量tiling时已全部
    // 算好，主kernel只提供tilingdata指针与复用的pipe/basePool/GM tensor）
    if (!dgammaIsRequire && !dbetaIsRequire) {
        return;
    }
    // 前置屏障：stage2/stage3的buffer/queue未释放（free/reset收敛在stage4的Init），需等
    // 全部搬出落地后才能进入pool reset，同时隔离相邻stage的MTE并发；SyncAll需全核参与
    // （require开关为全核一致条件）
    SyncAll();
    GET_TILING_DATA_MEMBER(GroupNormGradSplitCPerGBigHwTilingData, raReduceCommon, stage4Td, tilingDataAddr_);
    nlaseReduce_.Init(&stage4Td, pipe_, ubSize, baseBufPool);
    if (dgammaIsRequire) {
        nlaseReduce_.Process(dgammaWorkspaceGM, dgammaOutTensorGM);
    }
    if (dbetaIsRequire) {
        nlaseReduce_.Process(dbWorkspaceGM, dbetaOutTensorGM);
    }
}

// ============================ stage1: reduce HW 得 ds/db（HW分块） ============================
template <typename T, typename U>
__aicore__ inline void GroupNormGradSplitCPerGBigHw<T, U>::SplitCPerGStage1Init()
{
    GET_TILING_DATA_MEMBER(GroupNormGradSplitCPerGBigHwTilingData, cPerGStage1, stage1Td, tilingDataAddr_);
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

    // HW分块轮数派生（参考stage2在Init内计算，不下发）：currentStage1HwLoop为整分块轮数，
    // stage1HwTail为尾块长度，折叠块与主块配对关系与stage2一致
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
__aicore__ inline void GroupNormGradSplitCPerGBigHw<T, U>::SplitCPerGStage1Process()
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
            SplitCPerGStage1ComputeChunk(ncOff, hwRound * stage1HwFactor, curRows, stage1HwFactor, binaryTmp, dsMain,
                                         dbMain);
            // 折叠块：与主块配对（整长折叠块或HW尾块，配对关系与stage2一致），partial加到主块partial上
            bool hasFold = (stage1BasicBlockLoop != 0) &&
                           ((hwRound < stage1MainFoldCount) ||
                            (hwRound == stage1MainFoldCount && stage1HwTail > 0 && currentStage1HwLoop != 0));
            if (hasFold) {
                int64_t foldLen = (hwRound < stage1MainFoldCount) ? stage1HwFactor : stage1HwTail;
                int64_t foldHwOff = (hwRound + stage1BasicBlockLoop) * stage1HwFactor;
                SplitCPerGStage1ComputeChunk(ncOff, foldHwOff, curRows, foldLen, binaryTmp, dsFold, dbFold);
                VectorAdd(dsMain, dsMain, dsFold, 1, curRows, curRows);
                VectorAdd(dbMain, dbMain, dbFold, 1, curRows, curRows);
            }
            // 轮间UpdataCache二分树累加
            UpdateCache(dsCache, dsMain, GetCacheId(hwRound), stage1RowsAlign, curRows);
            UpdateCache(dbCache, dbMain, GetCacheId(hwRound), stage1RowsAlign, curRows);
        }
        // 单核持有完整HW，无需多核同步：直接取二分树结果cache层搬出到GM
        SplitCPerGStage1CopyOutResult(outQueueDs, dsWorkspaceGMStage1[ncOff],
                                      dsCache[stage1ResultCacheId * stage1RowsAlign], curRows);
        SplitCPerGStage1CopyOutResult(outQueueDb, dbWorkspaceGMStage1[ncOff],
                                      dbCache[stage1ResultCacheId * stage1RowsAlign], curRows);
    }
}

// 单个HW分块计算：搬入[ncOff起curRows行]x[hwOff起curHw列]，两个VF得到每行的ds/db partial
template <typename T, typename U>
__aicore__ inline void GroupNormGradSplitCPerGBigHw<T, U>::SplitCPerGStage1ComputeChunk(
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
__aicore__ inline void GroupNormGradSplitCPerGBigHw<T, U>::SplitCPerGStage1CopyOutResult(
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

// ============================ stage2: NC reduce成NG + dgamma中间量 ============================
template <typename T, typename U>
__aicore__ inline void GroupNormGradSplitCPerGBigHw<T, U>::SplitCPerGStage2Init()
{
    GET_TILING_DATA_MEMBER(GroupNormGradSplitCPerGBigHwTilingData, cPerGStage2, stage2Td, tilingDataAddr_);
    stage2Factor = stage2Td.stage2Factor;
    stage2FactorAlign = stage2Td.stage2FactorAlign;
    stage2CacheBufferCount = stage2Td.stage2CacheBufferCount;

    // 本核CperG范围（perCore/tailCore仅此处使用，compute只感知loop/tail）
    uint32_t perCore = stage2Td.stage2PerCore;
    uint32_t tailCore = stage2Td.stage2TailCore;
    bool isTailCore = (curBlockIdx_ == static_cast<int32_t>(stage2UsedCoreNum - 1));
    int64_t currentStage2BlockFactor = isTailCore ? static_cast<int64_t>(tailCore) : static_cast<int64_t>(perCore);
    currentStage2Loop = currentStage2BlockFactor / stage2Factor;
    currentStage2Tail = currentStage2BlockFactor % stage2Factor;
    // basicBlock: 二分累加的主块轮数; resultCacheID: 二分树最终结果所在cache层
    basicBlockLoop = isTailCore ? static_cast<int64_t>(stage2Td.stage2TailCoreBasicBlock) :
                                  static_cast<int64_t>(stage2Td.stage2MainCoreBasicBlock);
    resultCacheID = isTailCore ? static_cast<int64_t>(stage2Td.stage2TailResultCacheId) :
                                 static_cast<int64_t>(stage2Td.stage2MainResultCacheId);
    mainFoldCount = currentStage2Loop - basicBlockLoop;

    // GM按本核CperG起点offset（GM行pitch仍为CperG），compute不感知核号
    int64_t cBase = static_cast<int64_t>(curBlockIdx_) * perCore;
    int64_t wsLen = (NG - 1) * CPerG + currentStage2BlockFactor;
    dsWorkspaceGMStage2.SetGlobalBuffer(dsWorkspaceGM.GetPhyAddr(cBase), wsLen);
    dbWorkspaceGMStage2.SetGlobalBuffer(dbWorkspaceGM.GetPhyAddr(cBase), wsLen);
    dgammaWorkspaceGMStage2.SetGlobalBuffer(dgammaWorkspaceGM.GetPhyAddr(cBase), wsLen);
    gammaInTensorGMStage2.SetGlobalBuffer(gammaInTensorGM.GetPhyAddr(cBase),
                                          (G - 1) * CPerG + currentStage2BlockFactor);
    stageBufPool.Reset();
    pipe_->InitBufPool(stageBufPool, ubSize, baseBufPool);
    uint32_t blkBytes = static_cast<uint32_t>(NG) * stage2FactorAlign * sizeof(float);
    stageBufPool.InitBuffer(inQueueDs, TRIPLE_BUFFER, blkBytes);
    stageBufPool.InitBuffer(inQueueDb, TRIPLE_BUFFER, blkBytes);
    stageBufPool.InitBuffer(inQueueGamma, DOUBLE_BUFFER, static_cast<uint32_t>(G) * stage2FactorAlign * sizeof(U));
    if (dgammaIsRequire) {
        stageBufPool.InitBuffer(outQueueDgamma, DOUBLE_BUFFER, blkBytes);
    }
    stageBufPool.InitBuffer(inQueueMean, ONE_BUFFER, stage2NGAlign * sizeof(U));
    stageBufPool.InitBuffer(inQueueRstd, ONE_BUFFER, stage2NGAlign * sizeof(U));
    if constexpr (!IsSameType<U, float>::value) {
        // b16的mean/rstd cast目标
        stageBufPool.InitBuffer(meanBuf, stage2NGAlign * sizeof(float));
        stageBufPool.InitBuffer(rstdBuf, stage2NGAlign * sizeof(float));
    }
    if (dxIsRequire) {
        stageBufPool.InitBuffer(sum1CacheBuf, stage2CacheBufferCount * stage2NGAlign * sizeof(float));
        stageBufPool.InitBuffer(sum2CacheBuf, stage2CacheBufferCount * stage2NGAlign * sizeof(float));
        stageBufPool.InitBuffer(sumRoundBuf, stage2NGAlign * sizeof(float));
        stageBufPool.InitBuffer(reduceSumTmpBuf, static_cast<uint32_t>(NG) * stage2FactorAlign * sizeof(float));
        stageBufPool.InitBuffer(outQueueSumPartial, ONE_BUFFER, stage2NGAlign * sizeof(float));
    }

    // mean/rstd完整搬入（Que管理MTE2->V同步，buffer按NGAlign计以吸收32B块对齐写；b16先搬入再cast）
    LocalTensor<U> meanU = inQueueMean.AllocTensor<U>();
    CopyIn(meanU, meanInTensorGM, NG);
    inQueueMean.EnQue(meanU);
    meanU = inQueueMean.DeQue<U>();
    LocalTensor<U> rstdU = inQueueRstd.AllocTensor<U>();
    CopyIn(rstdU, rstdInTensorGM, NG);
    inQueueRstd.EnQue(rstdU);
    rstdU = inQueueRstd.DeQue<U>();
    if constexpr (IsSameType<U, float>::value) {
        meanTensor = meanU;
        rstdTensor = rstdU;
    } else {
        meanTensor = meanBuf.Get<float>();
        rstdTensor = rstdBuf.Get<float>();
        CastToFp32From(meanTensor, meanU, NG);
        CastToFp32From(rstdTensor, rstdU, NG);
    }
}

// [NG][curFactor]块搬入：ds/db必搬入，gamma仅dx路径搬入（统一CopyIn，UB行pitch=stage2FactorAlign）
template <typename T, typename U>
__aicore__ inline void GroupNormGradSplitCPerGBigHw<T, U>::SplitCPerGStage2CopyInBlock(int64_t cOff, int64_t curFactor,
                                                                                       LocalTensor<float>& dsBlk,
                                                                                       LocalTensor<float>& dbBlk,
                                                                                       LocalTensor<U>& gammaBlk)
{
    dsBlk = inQueueDs.AllocTensor<float>();
    CopyIn(dsBlk, dsWorkspaceGMStage2[cOff], NG, curFactor, stage2FactorAlign, CPerG);
    inQueueDs.EnQue(dsBlk);
    dbBlk = inQueueDb.AllocTensor<float>();
    CopyIn(dbBlk, dbWorkspaceGMStage2[cOff], NG, curFactor, stage2FactorAlign, CPerG);
    inQueueDb.EnQue(dbBlk);
    if (dxIsRequire) {
        gammaBlk = inQueueGamma.AllocTensor<U>();
        CopyIn(gammaBlk, gammaInTensorGMStage2[cOff], G, curFactor, stage2FactorAlign, CPerG);
        inQueueGamma.EnQue(gammaBlk);
        gammaBlk = inQueueGamma.DeQue<U>();
    }
    dsBlk = inQueueDs.DeQue<float>();
    dbBlk = inQueueDb.DeQue<float>();
}

// dgamma中间量：out[r][c] = (ds[r][c] - db[r][c]*mean[r]) * rstd[r]（用原始ds/db，BRC广播纯向量）
template <typename T, typename U>
__aicore__ inline void GroupNormGradSplitCPerGBigHw<T, U>::ComputeDgammaPartial(const LocalTensor<float>& dsBlk,
                                                                                const LocalTensor<float>& dbBlk,
                                                                                const LocalTensor<float>& outBlk,
                                                                                uint32_t curFactor)
{
    __ubuf__ float* ubDs = (__ubuf__ float*)dsBlk.GetPhyAddr();
    __ubuf__ float* ubDb = (__ubuf__ float*)dbBlk.GetPhyAddr();
    __ubuf__ float* ubOut = (__ubuf__ float*)outBlk.GetPhyAddr();
    __ubuf__ float* ubMean = (__ubuf__ float*)meanTensor.GetPhyAddr();
    __ubuf__ float* ubRstd = (__ubuf__ float*)rstdTensor.GetPhyAddr();
    uint16_t chunkCnt = static_cast<uint16_t>((curFactor + VecLen_ - 1) / VecLen_);
    __VEC_SCOPE__
    {
        RegTensor<float> vregDs;
        RegTensor<float> vregDb;
        RegTensor<float> vregT;
        RegTensor<float> meanReg;
        RegTensor<float> rstdReg;
        for (uint16_t r = 0; r < static_cast<uint16_t>(NG); r++) {
            __ubuf__ float* rowDs = ubDs + r * stage2FactorAlign;
            __ubuf__ float* rowDb = ubDb + r * stage2FactorAlign;
            __ubuf__ float* rowOut = ubOut + r * stage2FactorAlign;
            LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(meanReg, ubMean + r);
            LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(rstdReg, ubRstd + r);
            uint32_t sreg = curFactor;
            for (uint16_t i = 0; i < chunkCnt; i++) {
                MaskReg preg = UpdateMask<float>(sreg);
                LoadAlign(vregDs, rowDs + i * VecLen_);
                LoadAlign(vregDb, rowDb + i * VecLen_);
                Mul(vregT, vregDb, meanReg, preg);
                Sub(vregT, vregDs, vregT, preg);
                Mul(vregT, vregT, rstdReg, preg);
                StoreAlign(rowOut + i * VecLen_, vregT, preg);
            }
        }
    }
}

// dgamma中间量计算+搬出（dx路径内联使用，也供dgamma-only路径使用）
template <typename T, typename U>
__aicore__ inline void GroupNormGradSplitCPerGBigHw<T, U>::SplitCPerGStage2ComputeDgammaOut(
    int64_t cOff, int64_t curFactor, const LocalTensor<float>& dsBlk, const LocalTensor<float>& dbBlk)
{
    LocalTensor<float> dgammaOut = outQueueDgamma.AllocTensor<float>();
    ComputeDgammaPartial(dsBlk, dbBlk, dgammaOut, static_cast<uint32_t>(curFactor));
    outQueueDgamma.EnQue(dgammaOut);
    dgammaOut = outQueueDgamma.DeQue<float>();
    // GM行pitch为CperG，多行一次搬出
    CopyOut(dgammaWorkspaceGMStage2[cOff], dgammaOut, NG, curFactor, CPerG, stage2FactorAlign);
    outQueueDgamma.FreeTensor(dgammaOut);
}

// 块逐行乘gamma（原地）：block[r][c] *= gamma[(r%G)][c]（先物化乘法结果，reduce阶段纯求和，保持和GPU一致）
template <typename T, typename U>
__aicore__ inline void GroupNormGradSplitCPerGBigHw<T, U>::MulBlockByGamma(LocalTensor<float>& block,
                                                                           const LocalTensor<U>& gammaBlk,
                                                                           uint32_t curFactor)
{
    __ubuf__ float* ubBlk = (__ubuf__ float*)block.GetPhyAddr();
    __ubuf__ U* ubGamma = (__ubuf__ U*)gammaBlk.GetPhyAddr();
    uint16_t chunkCnt = static_cast<uint16_t>((curFactor + VecLen_ - 1) / VecLen_);
    __VEC_SCOPE__
    {
        RegTensor<float> vreg;
        RegTensor<float> gammaReg;
        for (uint16_t g = 0; g < static_cast<uint16_t>(G); g++) {
            __ubuf__ U* rowGamma = ubGamma + g * stage2FactorAlign;
            for (uint16_t n = 0; n < static_cast<uint16_t>(N); n++) {
                uint32_t r = static_cast<uint32_t>(n) * static_cast<uint32_t>(G) + g;
                __ubuf__ float* rowBlk = ubBlk + r * stage2FactorAlign;
                uint32_t sreg = curFactor;
                for (uint16_t i = 0; i < chunkCnt; i++) {
                    MaskReg preg = UpdateMask<float>(sreg);
                    LoadOneTensorForDtypeT<U>(rowGamma, gammaReg, preg, i * VecLen_);
                    LoadAlign(vreg, rowBlk + i * VecLen_);
                    Mul(vreg, vreg, gammaReg, preg);
                    StoreAlign(rowBlk + i * VecLen_, vreg, preg);
                }
            }
        }
    }
}

// sum partial经outQue搬出（CopyUB2UB过渡到Que tensor，EnQue/DeQue管理V->MTE3同步）
template <typename T, typename U>
__aicore__ inline void GroupNormGradSplitCPerGBigHw<T, U>::SplitCPerGStage2CopyOutPartial(
    const GlobalTensor<float>& partialGM, const LocalTensor<float>& cacheTensor)
{
    LocalTensor<float> outT = outQueueSumPartial.AllocTensor<float>();
    CopyUB2UB(outT, cacheTensor, stage2NGAlign);
    outQueueSumPartial.EnQue(outT);
    outT = outQueueSumPartial.DeQue<float>();
    CopyOut(partialGM, outT, stage2NGAlign);
    outQueueSumPartial.FreeTensor(outT);
}

// UB切分层：持久化tensor申请、loop与gm offset计算，单块（含配对折叠块）交给Compute完整处理
template <typename T, typename U>
__aicore__ inline void GroupNormGradSplitCPerGBigHw<T, U>::SplitCPerGStage2Process()
{
    // 持久化tensor（sumRound无需预清0：有效区(<NG)由LastReduceSum逐轮覆盖写，NG对齐pad区
    // 的UB残值只流入cache/partial/GM的pad lane，RA reduce按列独立、有效结果lane永不被读回）
    LocalTensor<float> sumRound = sumRoundBuf.Get<float>();
    LocalTensor<float> sum1Cache = sum1CacheBuf.Get<float>();
    LocalTensor<float> sum2Cache = sum2CacheBuf.Get<float>();
    LocalTensor<float> reduceSumTmp = reduceSumTmpBuf.Get<float>();
    int64_t loopCnt = (basicBlockLoop != 0) ? basicBlockLoop : 1;
    int64_t curFactor = (currentStage2Loop != 0) ? stage2Factor : currentStage2Tail;
    for (int64_t ubLoopIdx = 0; ubLoopIdx < loopCnt; ubLoopIdx++) {
        int64_t cOff = ubLoopIdx * stage2Factor;
        SplitCPerGStage2Compute(cOff, curFactor, ubLoopIdx, sumRound, sum1Cache, sum2Cache, reduceSumTmp);
    }
    // 搬出二分树最终累加值到GM（outQue管理同步）
    int64_t partialOff = static_cast<int64_t>(curBlockIdx_) * stage2NGAlign;
    SplitCPerGStage2CopyOutPartial(sum1PartialGM[partialOff], sum1Cache[resultCacheID * stage2NGAlign]);
    SplitCPerGStage2CopyOutPartial(sum2PartialGM[partialOff], sum2Cache[resultCacheID * stage2NGAlign]);
}

// 单块计算：[NG][curFactor]主块+配对折叠块的完整处理（dgamma中间量、乘gamma、AR reduce、UpdataCache）
template <typename T, typename U>
__aicore__ inline void GroupNormGradSplitCPerGBigHw<T, U>::SplitCPerGStage2Compute(
    int64_t cOff, int64_t curFactor, int64_t ubLoopIdx, const LocalTensor<float>& sumRound,
    const LocalTensor<float>& sum1Cache, const LocalTensor<float>& sum2Cache, const LocalTensor<float>& reduceSumTmp)
{
    LocalTensor<float> dsMain;
    LocalTensor<float> dbMain;
    LocalTensor<U> gammaMain;
    SplitCPerGStage2CopyInBlock(cOff, curFactor, dsMain, dbMain, gammaMain);
    if (dgammaIsRequire) {
        // dgamma中间量：用原始ds/db先行计算搬出
        SplitCPerGStage2ComputeDgammaOut(cOff, curFactor, dsMain, dbMain);
    }
    // 计算(ds x gamma)和(db x gamma)（原地物化乘积）
    MulBlockByGamma(dsMain, gammaMain, static_cast<uint32_t>(curFactor));
    MulBlockByGamma(dbMain, gammaMain, static_cast<uint32_t>(curFactor));
    // 折叠块相同方案计算，并逐元素加到主块上
    bool hasFold = (basicBlockLoop != 0) &&
                   ((ubLoopIdx < mainFoldCount) ||
                    (ubLoopIdx == mainFoldCount && currentStage2Tail > 0 && currentStage2Loop != 0));
    if (hasFold) {
        int64_t foldFactor = (ubLoopIdx < mainFoldCount) ? stage2Factor : currentStage2Tail;
        int64_t foldCOff = (ubLoopIdx + basicBlockLoop) * stage2Factor;
        LocalTensor<float> dsFold;
        LocalTensor<float> dbFold;
        LocalTensor<U> gammaFold;
        SplitCPerGStage2CopyInBlock(foldCOff, foldFactor, dsFold, dbFold, gammaFold);
        if (dgammaIsRequire) {
            SplitCPerGStage2ComputeDgammaOut(foldCOff, foldFactor, dsFold, dbFold);
        }
        MulBlockByGamma(dsFold, gammaFold, static_cast<uint32_t>(foldFactor));
        MulBlockByGamma(dbFold, gammaFold, static_cast<uint32_t>(foldFactor));
        VectorAdd(dsMain, dsMain, dsFold, NG, foldFactor, stage2FactorAlign);
        VectorAdd(dbMain, dbMain, dbFold, NG, foldFactor, stage2FactorAlign);
        inQueueDs.FreeTensor(dsFold);
        inQueueDb.FreeTensor(dbFold);
        inQueueGamma.FreeTensor(gammaFold);
    }
    // AR reduce NG x curFactor 得NG，UpdataCache更新最新累加值
    LastReduceSum(sumRound, dsMain, reduceSumTmp, NG, curFactor, stage2FactorAlign);
    UpdateCache(sum1Cache, sumRound, GetCacheId(ubLoopIdx), stage2NGAlign, stage2NGAlign);
    LastReduceSum(sumRound, dbMain, reduceSumTmp, NG, curFactor, stage2FactorAlign);
    UpdateCache(sum2Cache, sumRound, GetCacheId(ubLoopIdx), stage2NGAlign, stage2NGAlign);
    inQueueDs.FreeTensor(dsMain);
    inQueueDb.FreeTensor(dbMain);
    inQueueGamma.FreeTensor(gammaMain);
}

// dgamma-only路径的UB切分层：loop与gm offset计算，单块交给Compute完整处理
template <typename T, typename U>
__aicore__ inline void GroupNormGradSplitCPerGBigHw<T, U>::SplitCPerGStage2DgammaOnlyProcess()
{
    int64_t loopCnt = (basicBlockLoop != 0) ? basicBlockLoop : 1;
    int64_t curFactor = (currentStage2Loop != 0) ? stage2Factor : currentStage2Tail;
    for (int64_t ubLoopIdx = 0; ubLoopIdx < loopCnt; ubLoopIdx++) {
        int64_t cOff = ubLoopIdx * stage2Factor;
        SplitCPerGStage2DgammaCompute(cOff, curFactor, ubLoopIdx);
    }
}

// dgamma-only路径单块计算：只计算dgamma中间量并搬出（不搬gamma、不做sum累加）
template <typename T, typename U>
__aicore__ inline void GroupNormGradSplitCPerGBigHw<T, U>::SplitCPerGStage2DgammaCompute(int64_t cOff,
                                                                                         int64_t curFactor,
                                                                                         int64_t ubLoopIdx)
{
    LocalTensor<float> dsMain;
    LocalTensor<float> dbMain;
    LocalTensor<U> gammaMain; // dgamma路径不搬gamma，仅占位
    SplitCPerGStage2CopyInBlock(cOff, curFactor, dsMain, dbMain, gammaMain);
    SplitCPerGStage2ComputeDgammaOut(cOff, curFactor, dsMain, dbMain);
    bool hasFold = (basicBlockLoop != 0) &&
                   ((ubLoopIdx < mainFoldCount) ||
                    (ubLoopIdx == mainFoldCount && currentStage2Tail > 0 && currentStage2Loop != 0));
    if (hasFold) {
        int64_t foldFactor = (ubLoopIdx < mainFoldCount) ? stage2Factor : currentStage2Tail;
        int64_t foldCOff = (ubLoopIdx + basicBlockLoop) * stage2Factor;
        LocalTensor<float> dsFold;
        LocalTensor<float> dbFold;
        LocalTensor<U> gammaFold;
        SplitCPerGStage2CopyInBlock(foldCOff, foldFactor, dsFold, dbFold, gammaFold);
        SplitCPerGStage2ComputeDgammaOut(foldCOff, foldFactor, dsFold, dbFold);
        inQueueDs.FreeTensor(dsFold);
        inQueueDb.FreeTensor(dbFold);
    }
    inQueueDs.FreeTensor(dsMain);
    inQueueDb.FreeTensor(dbMain);
}

// 第二阶段（单核最终reduce）的buffer：partial搬入/reduce临时/sum与c2/c3结果行/mean与rstd搬入
template <typename T, typename U>
__aicore__ inline void GroupNormGradSplitCPerGBigHw<T, U>::SplitCPerGStage2OneCoreInit()
{
    stageBufPool.Reset();
    pipe_->InitBufPool(stageBufPool, ubSize, baseBufPool);
    uint32_t totalBytes = stage2UsedCoreNum * stage2NGAlign * sizeof(float);
    stageBufPool.InitBuffer(inQueueSum, ONE_BUFFER, totalBytes);
    stageBufPool.InitBuffer(outQueueSum, ONE_BUFFER, stage2NGAlign * sizeof(float));
    stageBufPool.InitBuffer(sumTmpBuf, totalBytes);
    stageBufPool.InitBuffer(sum1ResBuf, stage2NGAlign * sizeof(float));
    stageBufPool.InitBuffer(sum2ResBuf, stage2NGAlign * sizeof(float));
    stageBufPool.InitBuffer(c2ResBuf, stage2NGAlign * sizeof(float));
    stageBufPool.InitBuffer(c3ResBuf, stage2NGAlign * sizeof(float));
    stageBufPool.InitBuffer(inQueueMeanOc, ONE_BUFFER, stage2NGAlign * sizeof(U));
    stageBufPool.InitBuffer(inQueueRstdOc, ONE_BUFFER, stage2NGAlign * sizeof(U));
    if constexpr (!IsSameType<U, float>::value) {
        // b16的mean/rstd cast目标
        stageBufPool.InitBuffer(meanBufOc, stage2NGAlign * sizeof(float));
        stageBufPool.InitBuffer(rstdBufOc, stage2NGAlign * sizeof(float));
    }

    // mean/rstd完整搬入（Que管理MTE2->V同步；b16先搬入再cast）
    LocalTensor<U> meanU = inQueueMeanOc.AllocTensor<U>();
    CopyIn(meanU, meanInTensorGM, NG);
    inQueueMeanOc.EnQue(meanU);
    meanU = inQueueMeanOc.DeQue<U>();
    LocalTensor<U> rstdU = inQueueRstdOc.AllocTensor<U>();
    CopyIn(rstdU, rstdInTensorGM, NG);
    inQueueRstdOc.EnQue(rstdU);
    rstdU = inQueueRstdOc.DeQue<U>();
    if constexpr (IsSameType<U, float>::value) {
        meanTensorOc = meanU;
        rstdTensorOc = rstdU;
    } else {
        meanTensorOc = meanBufOc.Get<float>();
        rstdTensorOc = rstdBufOc.Get<float>();
        CastToFp32From(meanTensorOc, meanU, NG);
        CastToFp32From(rstdTensorOc, rstdU, NG);
    }
}

// 单核最终reduce：sum1/sum2 partial跨核RA reduce后，搬入mean/rstd直接向量计算c2/c3并搬出GM
template <typename T, typename U>
__aicore__ inline void GroupNormGradSplitCPerGBigHw<T, U>::SplitCPerGStage2OneCoreProcess()
{
    LocalTensor<float> sum1Res = sum1ResBuf.Get<float>();
    LocalTensor<float> sum2Res = sum2ResBuf.Get<float>();
    LocalTensor<float> c2Res = c2ResBuf.Get<float>();
    LocalTensor<float> c3Res = c3ResBuf.Get<float>();
    // sum1/sum2两个partial分别跨核RA reduce（结果落UB行，不再经GM中转）
    SplitCPerGStage2ReducePartialToRow(sum1PartialGM, sum1Res);
    SplitCPerGStage2ReducePartialToRow(sum2PartialGM, sum2Res);
    // 直接向量计算c2/c3（显式Neg+MulAddDst构成FMA，括号结构与标量版一致）
    float s = 1.0f / static_cast<float>(CPerG * HxW);
    ComputeC2C3Rows(sum1Res, sum2Res, meanTensorOc, rstdTensorOc, c2Res, c3Res, NG, s);
    // c2/c3搬出到GM（stage3各核完整搬运复用）
    SplitCPerGStage2CopyOutRow(c2GM, c2Res);
    SplitCPerGStage2CopyOutRow(c3GM, c3Res);
}

// 单个sum partial的跨核RA reduce（结果落UB行，不再经GM中转）
template <typename T, typename U>
__aicore__ inline void GroupNormGradSplitCPerGBigHw<T, U>::SplitCPerGStage2ReducePartialToRow(
    const GlobalTensor<float>& partialGM, const LocalTensor<float>& sumRes)
{
    LocalTensor<float> inT = inQueueSum.AllocTensor<float>();
    CopyIn(inT, partialGM, static_cast<int64_t>(stage2UsedCoreNum) * stage2NGAlign);
    inQueueSum.EnQue(inT);
    inT = inQueueSum.DeQue<float>();
    LocalTensor<float> tmpT = sumTmpBuf.Get<float>();
    NlastReduceSum(sumRes, inT, tmpT, stage2UsedCoreNum, stage2NGAlign, stage2NGAlign);
    inQueueSum.FreeTensor(inT);
}

// 结果行经outQue搬出到GM（CopyUB2UB过渡到Que tensor，EnQue/DeQue管理V->MTE3同步）
template <typename T, typename U>
__aicore__ inline void GroupNormGradSplitCPerGBigHw<T, U>::SplitCPerGStage2CopyOutRow(
    const GlobalTensor<float>& dstGM, const LocalTensor<float>& rowTensor)
{
    LocalTensor<float> outT = outQueueSum.AllocTensor<float>();
    CopyUB2UB(outT, rowTensor, stage2NGAlign);
    outQueueSum.EnQue(outT);
    outT = outQueueSum.DeQue<float>();
    CopyOut(dstGM, outT, stage2NGAlign);
    outQueueSum.FreeTensor(outT);
}

// 加载第ngIdx行的rstd标量（mean只参与c2/c3计算，已前移至stage2第二阶段；元素值通过API接口获取）
template <typename T, typename U>
__aicore__ inline void GroupNormGradSplitCPerGBigHw<T, U>::LoadRstdScalar(int64_t ngIdx, float& rstdOut)
{
    if constexpr (IsSameType<U, bfloat16_t>::value) {
        rstdOut = ToFloat(rstdInTensorGM.GetValue(ngIdx));
    } else if constexpr (IsSameType<U, half>::value) {
        rstdOut = static_cast<float>(rstdInTensorGM.GetValue(ngIdx));
    } else {
        rstdOut = rstdInTensorGM.GetValue(ngIdx);
    }
}

// UB切分层：loop数据块、ng变化才重载标量、计算本核GM视图offset，单块交给Compute完整处理
template <typename T, typename U>
__aicore__ inline void GroupNormGradSplitCPerGBigHw<T, U>::SplitCPerGStage3Process()
{
    int64_t lastNgIdx = -1;
    float rstdScalar = 0.0f;
    for (int64_t ubLoopIdx = 0; ubLoopIdx < currentStage3Loop; ubLoopIdx++) {
        int64_t tileIdx = currentStage3TileStart + ubLoopIdx; // 数据块全局序号
        int64_t ngIdx = tileIdx / stage3BlocksPerG;           // 数据块所属NG行
        int64_t blkIdxInG = tileIdx % stage3BlocksPerG;       // 组内数据块序号
        int64_t curC = (blkIdxInG == stage3BlocksPerG - 1 && stage3TailC != 0) ? stage3TailC : stage3Factor;
        // ng行变化才重新加载rstd标量（c2/c3从UB行按ngIdx取元素BRC广播，无须重载）
        if (ngIdx != lastNgIdx) {
            LoadRstdScalar(ngIdx, rstdScalar);
            lastNgIdx = ngIdx;
        }
        int64_t nIdx = ngIdx / G;
        int64_t gIdx = ngIdx % G;
        int64_t cStart = gIdx * CPerG + blkIdxInG * stage3Factor;
        int64_t gmOffset = (nIdx * C + cStart) * HxW;
        SplitCPerGStage3Compute(gmOffset, cStart, curC, ngIdx, rstdScalar);
    }
}

template <typename T, typename U>
__aicore__ inline void GroupNormGradSplitCPerGBigHw<T, U>::SplitCPerGStage3Init()
{
    GET_TILING_DATA_MEMBER(GroupNormGradSplitCPerGBigHwTilingData, cPerGStage3, stage3Td, tilingDataAddr_);
    stage3Factor = stage3Td.stage3Factor;
    stage3HwAlign = stage3Td.stage3HwAlign;
    stage3HwFactor = stage3Td.stage3HwFactor;
    // 每G的数据块数与尾块C数（compute只感知块序号与shape）
    stage3BlocksPerG = CeilDiv(CPerG, static_cast<int64_t>(stage3Factor));
    stage3TailC = CPerG % stage3Factor;

    // 本核数据块范围（perCore/tailCore仅此处使用，compute不感知核号）
    uint32_t perCore = stage3Td.stage3PerCore;
    uint32_t tailCore = stage3Td.stage3TailCore;
    bool isTailCore = (curBlockIdx_ == static_cast<int32_t>(stage3UsedCoreNum - 1));
    currentStage3Loop = isTailCore ? static_cast<int64_t>(tailCore) : static_cast<int64_t>(perCore);
    currentStage3TileStart = static_cast<int64_t>(curBlockIdx_) * perCore;

    stageBufPool.Reset();
    pipe_->InitBufPool(stageBufPool, ubSize, baseBufPool);
    // 行pitch为HW分块pitch（行首32B对齐），buffer大小由factor*HwAlign*sizeof(T)直接算出
    uint32_t dxBufSize = stage3Factor * stage3HwAlign * sizeof(T);
    stageBufPool.InitBuffer(inQueueDy3, DOUBLE_BUFFER, dxBufSize);
    stageBufPool.InitBuffer(inQueueX3, DOUBLE_BUFFER, dxBufSize);
    stageBufPool.InitBuffer(outQueueDx, DOUBLE_BUFFER, dxBufSize);
    // gamma搬入GM源无对齐限制，但UB目的地址要求32B对齐：先按BLOCK_BYTES算出
    // 对齐字节数再申请（不依赖TBufPool内部取整）；双buffer使相邻数据块的gamma搬入与上一块计算/搬出流动
    int64_t gammaAlignBytes = Aligned(static_cast<int64_t>(stage3Factor) * static_cast<int64_t>(sizeof(U)),
                                      static_cast<int64_t>(BLOCK_BYTES));
    int64_t gammaF32AlignBytes = Aligned(static_cast<int64_t>(stage3Factor) * static_cast<int64_t>(sizeof(float)),
                                         static_cast<int64_t>(BLOCK_BYTES));
    stageBufPool.InitBuffer(inQueueGamma3, DOUBLE_BUFFER, static_cast<uint32_t>(gammaAlignBytes));
    stageBufPool.InitBuffer(gammaF32Buf, static_cast<uint32_t>(gammaF32AlignBytes));
    // c2/c3完整行搬入（stage2第二阶段已算好；本核一次搬入全程复用，按ngIdx取元素BRC广播）
    stageBufPool.InitBuffer(inQueueC2, ONE_BUFFER, stage2NGAlign * sizeof(float));
    stageBufPool.InitBuffer(inQueueC3, ONE_BUFFER, stage2NGAlign * sizeof(float));
    LocalTensor<float> c2T = inQueueC2.AllocTensor<float>();
    CopyIn(c2T, c2GM, stage2NGAlign);
    inQueueC2.EnQue(c2T);
    c2Tensor = inQueueC2.DeQue<float>();
    LocalTensor<float> c3T = inQueueC3.AllocTensor<float>();
    CopyIn(c3T, c3GM, stage2NGAlign);
    inQueueC3.EnQue(c3T);
    c3Tensor = inQueueC3.DeQue<float>();
}

// 单块计算：gamma搬入cast（块内共享）+ 数据块内HW方向内循环（dy/x分块搬入+ComputeDxRowsBrc
// 的c2/c3 BRC广播+dx分块搬出）
template <typename T, typename U>
__aicore__ inline void GroupNormGradSplitCPerGBigHw<T, U>::SplitCPerGStage3Compute(int64_t gmOffset, int64_t cStart,
                                                                                   int64_t curC, int64_t ngIdx,
                                                                                   float rstdScalar)
{
    // 搬入stage3_factor的数据(gamma)并cast到fp32（同一数据块各HW分块共享）
    LocalTensor<U> gammaU = inQueueGamma3.AllocTensor<U>();
    CopyIn(gammaU, gammaInTensorGM[cStart], curC);
    inQueueGamma3.EnQue(gammaU);
    gammaU = inQueueGamma3.DeQue<U>();
    LocalTensor<float> gammaF32;
    if constexpr (IsSameType<U, float>::value) {
        gammaF32 = gammaU.template ReinterpretCast<float>();
    } else {
        gammaF32 = gammaF32Buf.Get<float>();
        CastToFp32From(gammaF32, gammaU, curC);
    }
    // HW方向内循环：同一数据块各HW分块共享gamma与sum1/sum2派生标量（c1/c2/c3），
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
        ComputeDxRowsBrc(dxTensor, dyTensor, xTensor, gammaF32, c2Tensor, c3Tensor, ngIdx, static_cast<uint32_t>(curC),
                         static_cast<uint32_t>(curHw), stage3HwAlign, rstdScalar);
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
#endif
