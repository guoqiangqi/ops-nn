/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file group_norm_grad_batch_group_full_load.h
 * \brief BatchGroupFullLoad模板kernel（FuseStage123新方案，tilingKey 641~645；只适配 cpg×hw 全载域）
 *
 * 域（由 tiling 精确口径判定，放不下即拒绝回落 batch_group_recompute(120)/mix(200)）：
 * 单 g 的 (Cpg, HW) 全载——dy/x/dx 各一份 tile（dy/x/dx 深度 2 流水）、ds 物化 tile、ds/db 块与
 * gamma/mean/rstd/sum/c2/c3 行、HW/Cpg 折叠临时全部可入 UB，且 gFactor>=1（每块至少 1 个 g）。
 *
 * 分核：NG 方向均分——N×ceil(G/gFactor) 个数据块按主核/尾核均分（块序号取余/取商定位 g/n），
 * 块内一遍完成 stage1~3，块间无跨核依赖，全程无 SyncAll；stage4（NC reduce 成 C）复用
 * ra_reduce_common 公共件，FuseStage 与 stage4 之间一道 SyncAll（N==1 时整体跳过）。
 *
 * 单个数据块（gFactor 个 g，可见块由 tiling 下发；G 尾块 g 数由 gLoopCnt/gTailBlockLen 定位）：
 *   stage1：搬入 (gFactor,Cpg,HW) 的 dy/x → VF 物化 ds=x·dy → LastReduceSum 分别对 HW 归约得
 *           [gFactor,Cpg] 的 ds/db 块（HW==1 无 HW 归约：行和=元素本身，elementwise 直写块）
 *           批级搬入 gamma[gFactor,Cpg] 与 mean/rstd[gFactor]（与 stage1 计算重叠推进）
 *   stage2：dgamma=(ds-db*mean)*rstd 与 dbeta=db 搬出到 workspace（N==1 直出输出、不落 ws）；
 *           dx 侧 ds/db 块原位乘 gamma → LastReduceSum 跨 Cpg 得 sum1/sum2 → 结合 mean/rstd 得 c2/c3
 *   stage3：dx = x*c2 + dy*(rstd*gamma) + c3，dy/x 复用 stage1 驻留 tile（不再读 GM），dx 搬出
 * stage4：NC reduce 成 C（dgamma/dbeta，复用 NlaseReduce 公共件；dgamma/dbeta 均不需要时跳过）
 *
 * 数值公式与 g_full_load/batch_group_recompute 家族逐序对齐（raw x 形式，均值项在 c2/c3 内校正）：
 *   sum1=Σ_c γ[c]·Σ_hw x·dy、sum2=Σ_c γ[c]·Σ_hw dy（块原位乘 gamma 后跨 Cpg 归约）
 *   c2=(m·sum2−sum1)·r³·sInv、c3=−m·c2−r·sInv·sum2
 *   dx=r·γ·dy+c2·x+c3、dgamma=(ds−db·m)·r、dbeta=Σ_hw dy（raw db，无 rstd 因子）
 * 累加语义（精度硬要求）：一切归约走 Reduce<SUM>/LastReduceSum 跨 lane 二分树，禁用顺序长链累加。
 *
 * 布局契约（统一尾轴 cpgAlign；tiling 与 kernel 逐字对齐，行距对齐、逻辑长度保持真实值）：
 *   hw==1 && cpg==1 : tile 与 ds/db/gamma 块均为 [gFactor]（G 方向行 gFactorAlign）；
 *   hw==1 && cpg>1  : tile 与 ds/db/gamma 块均为 [gFactor, cpgFactorAlign]（尾轴对齐，无 HW 归约）；
 *   hw>1            : tile [gFactor*(cpg), hwFactorAlign] + ds/db/gamma 块 [gFactor, cpgFactorAlign]
 *                     （hwFactorAlign 恒 32B 整，故每个 g 的子块起点恒对齐）；
 *   归约收缩：HW>2VL 时先折到 [gFactor, cpg, foldPointAlign]，再 group 内 reduce 到 [gFactor, cpgFactorAlign]；
 *   mean/rstd/sum/c2/c3 行：gFactorAlign 对齐的单行。
 * 域判别（VF 内零运行时 if——VF 为直接硬件原语流，运行时分支严重增加开销）：
 *   行距恒 32B 对齐：hwFactorAlign = CeilAlign(HW, 32B/T)、cpgFactorAlign = CeilAlign(Cpg,16)，
 *   故所有布局的行首地址恒对齐，VF 侧只用对齐原语（无 UnAlign 装载/存储）。
 * requires 省流：db/ds（即 dy/x 搬入与 ds 计算）恒做；mean/rstd 仅 dgamma||dx；gamma/sum/c2/c3/dx 仅 dx。
 * 类型宽度策略：GM 寻址量与输入总 shape（N/C/G/HW）为 int64，分块/行距/循环界等热路径标量一律
 * uint32（tiling 派生标量 int64 化曾实测 ccec 热循环代码生成劣化）。
 */
#ifndef GROUP_NORM_GRAD_G_FULL_LOAD_PERF_H
#define GROUP_NORM_GRAD_G_FULL_LOAD_PERF_H

#pragma once

#include "kernel_operator.h"
#include "group_norm_grad_base.h"
#include "group_norm_grad_common.h"
#include "group_norm_grad_ra_reduce_common.h"

namespace GroupNormGrad {
using namespace AscendC;

template <typename T, typename U>
class GroupNormGradBatchGroupFullLoad : public GroupNormGradBase {
public:
    __aicore__ inline GroupNormGradBatchGroupFullLoad() : GroupNormGradBase(){};
    __aicore__ inline ~GroupNormGradBatchGroupFullLoad(){};

    __aicore__ inline void Init(GM_ADDR dy, GM_ADDR mean, GM_ADDR rstd, GM_ADDR x, GM_ADDR gamma, GM_ADDR dx,
                                GM_ADDR dgamma, GM_ADDR dbeta, GM_ADDR workspace, GM_ADDR tilingData, TPipe* pipeIn);
    __aicore__ inline void Process();

private:
    // 深度 2 双 buffer（tile 搬入搬出与批级小 DMA 共用）
    constexpr static uint32_t DOUBLE_BUFFER = 2;
    // tile buffer 末尾满寄存器读越界保护（LoadAlign/LoadUnAlign 末块按整寄存器读出，至多多读 VecLen_ 元素）
    constexpr static uint32_t GUARD_ELEMS = VecLen_;

    // ==================== 主流程 ====================
    // FuseStage 分核循环：本核 NGLoop 块 loop（块间无依赖），dy/x 深度 2 双 buffer 跨块预取
    __aicore__ inline void FuseStageProcess();
    // dy/x tile 搬入：按块首 GM 元素偏移与该块 g 数装入 dy/x（深度 2 队列；定位由调用方算好传入）
    __aicore__ inline void FuseStageLoadDyXTile(int64_t tileBase, uint32_t curG);

    // ==================== 搬入 ====================
    // mean/rstd 行：发起（Alloc+CopyIn+EnQue，供 stage1 计算期间重叠）与消费（DeQue+cast 到 fp32 行）
    __aicore__ inline void FuseStageIssueNgRowLoad(TQue<QuePosition::VECIN, DOUBLE_BUFFER>& inQueue,
                                                   const GlobalTensor<U>& srcGM, uint32_t count, LocalTensor<U>& rowU);
    __aicore__ inline void FuseStageLoadNgRow(TQue<QuePosition::VECIN, DOUBLE_BUFFER>& inQueue, uint32_t count,
                                              const LocalTensor<U>& rowU, const LocalTensor<float>& rowF32);
    // gamma 块：发起与消费（2D 按行搬入 [curG,Cpg]，U 逐行 cast 到 fp32 块，行距 cpgFactorAlign）
    __aicore__ inline void FuseStageIssueGammaLoad(int64_t cStart, uint32_t curG, LocalTensor<U>& gammaU);
    __aicore__ inline void FuseStageCastGammaToF32(uint32_t curG, const LocalTensor<U>& gammaU,
                                                   const LocalTensor<float>& gammaF32);

    // ==================== stage1：ds=x·dy 与 db=dy 的 HW 方向行和 ====================
    __aicore__ inline void Stage1Process(const LocalTensor<T>& dyTile, const LocalTensor<T>& xTile,
                                         const LocalTensor<float>& dsBlock, const LocalTensor<float>& dbBlock,
                                         uint32_t curG);
    // HW>1 的折叠档壳（内部无分支）：整块 FoldMain 落 [行, foldPointAlign]，再对折叠部分和做 tail reduce
    template <uint32_t SEG_CNT>
    __aicore__ inline void FuseStageReduceFoldBlocks(const LocalTensor<T>& dyTile, const LocalTensor<T>& xTile,
                                                     const LocalTensor<float>& dsBlock,
                                                     const LocalTensor<float>& dbBlock, uint32_t curG, uint32_t rSize,
                                                     uint32_t foldPoint, uint32_t rowsPerGroup,
                                                     uint32_t dstGroupStep);
    // tail reduce（rSize<=2*VL）：SEG_CNT=1（rSize<=VL）/2（VL<rSize<=2VL），
    // SRC=T 为 dy/x 双流（ds=x·dy）、SRC=float 为折叠部分和双流；两者共用同一实现
    template <typename SRC, uint32_t SEG_CNT, bool HAS_MUL>
    __aicore__ inline void FuseStageReduceTailVF(const LocalTensor<SRC>& srcA, const LocalTensor<SRC>& srcB,
                                                 const LocalTensor<float>& dsDst, const LocalTensor<float>& dbDst,
                                                 uint32_t rowCount, uint32_t rowStride, uint32_t rSize,
                                                 uint32_t rowsPerGroup, uint32_t dstGroupStep);
    __aicore__ inline void FuseStageReduceFoldMainVF(const LocalTensor<T>& dyTile, const LocalTensor<T>& xTile,
                                                     const LocalTensor<float>& foldDs, const LocalTensor<float>& foldDb,
                                                     uint32_t rowCount, uint32_t rowStride, uint32_t rSize);
    // HW==1 且 Cpg==1：tile/ds/db 均为 [gF] 扁平，按 VL 分段纯 elementwise
    __aicore__ inline void Stage1Hw1FlatDualVF(const LocalTensor<T>& dyTile, const LocalTensor<T>& xTile,
                                               const LocalTensor<float>& dsBlock, const LocalTensor<float>& dbBlock,
                                               uint32_t curG);
    // HW==1 且 Cpg>1：tile/ds/db 均为 [g, cpgAlign]，逐 g 行（Cpg 切 VL，行首恒对齐）
    __aicore__ inline void Stage1Hw1RowDualVF(const LocalTensor<T>& dyTile, const LocalTensor<T>& xTile,
                                              const LocalTensor<float>& dsBlock, const LocalTensor<float>& dbBlock,
                                              uint32_t curG);

    // ==================== stage2：dgamma 搬出 + 乘gamma求 sum1/sum2 + c2/c3 ====================
    __aicore__ inline void Stage2Process(const LocalTensor<float>& dsBlock, const LocalTensor<float>& dbBlock,
                                         const LocalTensor<float>& meanF32, const LocalTensor<float>& rstdF32,
                                         const LocalTensor<float>& gammaF32, int64_t cStart, int64_t ncStart,
                                         uint32_t curG);
    // dgamma 中间量搬出：OUT=float 落 workspace（stage4 输入）、OUT=U 为 N==1 直出输出
    template <typename OUT>
    __aicore__ inline void Stage2WriteDgammaBlock(const LocalTensor<float>& dsBlock, const LocalTensor<float>& dbBlock,
                                                  const LocalTensor<float>& meanF32, const LocalTensor<float>& rstdF32,
                                                  const GlobalTensor<OUT>& outGM, int64_t gmBase, uint32_t curG);
    // stage1 的 dbeta 搬出（raw db 即最终值，无 rstd 因子）：OUT=float 落 workspace、OUT=U 为 N==1 直出输出
    template <typename OUT>
    __aicore__ inline void Stage1WriteDbBlock(const LocalTensor<float>& dbBlock, const GlobalTensor<OUT>& outGM,
                                              int64_t gmBase, uint32_t curG);
    // 块原位乘 gamma（dgamma/dbeta 搬出之后执行，reduce 阶段纯求和）：block[g][:] *= gammaF32[g][:]
    __aicore__ inline void Stage2MulBlockByGamma(const LocalTensor<float>& block, const LocalTensor<float>& gammaF32,
                                                 uint32_t elems);
    // c2/c3 行计算（显式 Neg+MulAddDst 构成 FMA，括号与标量版逐序一致，不得改写结合方式）：
    //   c2 = (sum2*mean + (0 - sum1)) * rstd * rstd * rstd * sInv
    //   c3 = (0 - c2) * mean + (0 - sum2*rstd*sInv)
    __aicore__ inline void ComputeC2C3Rows(const LocalTensor<float>& sum1Res, const LocalTensor<float>& sum2Res,
                                           const LocalTensor<float>& meanF32, const LocalTensor<float>& rstdF32,
                                           const LocalTensor<float>& c2Res, const LocalTensor<float>& c3Res,
                                           uint32_t ngCount);

    // ==================== stage3：dx 计算与搬出（仅 dxIsRequire） ====================
    __aicore__ inline void Stage3Process(const LocalTensor<T>& dyTile, const LocalTensor<T>& xTile,
                                         const LocalTensor<float>& gammaF32, const LocalTensor<float>& rstdF32,
                                         uint32_t curG, uint32_t rows, int64_t ncStart);
    // HW==1 且 Cpg==1（cross）：整段 [gF] flat，rstd/c2/c3/gamma 均为扁平向量（整段批向量化）
    __aicore__ inline void Stage3Hw1FlatDxVF(const LocalTensor<T>& dyTile, const LocalTensor<T>& xTile,
                                             const LocalTensor<T>& dxTen, const LocalTensor<float>& gammaF32,
                                             const LocalTensor<float>& rstdF32, uint32_t curG);
    // HW==1 且 Cpg>1：逐 g 行（Cpg 切 VL），整块 g 循环收在 VF 内
    __aicore__ inline void Stage3Hw1RowDxVF(const LocalTensor<T>& dyTile, const LocalTensor<T>& xTile,
                                            const LocalTensor<T>& dxTen, const LocalTensor<float>& gammaF32,
                                            const LocalTensor<float>& rstdF32, uint32_t curG);
    // other（hw>1）：Cpg==1 逐行、Cpg>1 逐 g 逐 c，内部再按 flat 域分装载形态
    __aicore__ inline void Stage3DxHwMultiVF(const LocalTensor<T>& dyTile, const LocalTensor<T>& xTile,
                                             const LocalTensor<T>& dxTen, const LocalTensor<float>& gammaF32,
                                             const LocalTensor<float>& rstdF32, uint32_t curG, uint32_t rows);
    // HW>1 且 Cpg==1：逐 g 行（CPerG=1 即每 g 一个 gamma），rstd/c2/c3/gamma 单数 BRC 后 HW 方向向量化
    __aicore__ inline void Stage3DxRowsC1VF(const LocalTensor<T>& dyTile, const LocalTensor<T>& xTile,
                                            const LocalTensor<T>& dxTen, const LocalTensor<float>& gammaF32,
                                            const LocalTensor<float>& rstdF32, uint32_t curG);
    // HW>1 且 Cpg>1：rstd/c2/c3 按 g 单数 BRC，for cpg 逐 c（gamma 单数 BRC 乘出该 c 的 rstd*gamma），
    // for HW 单次一个 VL；整块 g 循环收在 VF 内
    __aicore__ inline void Stage3DxPerCVF(const LocalTensor<T>& dyTile, const LocalTensor<T>& xTile,
                                          const LocalTensor<T>& dxTen, const LocalTensor<float>& gammaF32,
                                          const LocalTensor<float>& rstdF32, uint32_t curG);

private:
    TPipe* pipe_ = nullptr;
    int64_t curBlockIdx = 0; // 本核 block 序号（参与核判定与本核块范围派生）
    GM_ADDR tilingDataAddr_ = nullptr;
    GM_ADDR workspaceAddr_ = nullptr;
    // tiling 一次性下发成员（Init 唯一一次绑定，Process 链路只做运算不再接触 tilingdata）
    int64_t N = 0;                 // 样本数 N
    int64_t C = 0;                 // 通道数 C
    int64_t G = 0;                 // 组数 G
    int64_t HxW = 0;               // H*W（组内空间维乘积）
    uint32_t ubSize = 0;           // 平台 UB 字节数（TBufPool 预算）
    bool dxIsRequire = true;       // 是否需要 dx
    bool dgammaIsRequire = true;   // 是否需要 dgamma
    bool dbetaIsRequire = true;    // 是否需要 dbeta
    uint32_t usedCoreNum = 0;      // FuseStage 参与核数
    uint32_t gFactor = 0;          // 每块 g 数（全载批容量与并行度共同约束）
    uint32_t gFactorAlign = 0;     // G 方向行 buffer 行距（mean/rstd/sum/c2/c3 单行块对齐）
    uint32_t gLoopCnt = 0;         // G 方向块数（块序号取余定位 g 块）
    uint32_t gTailBlockLen = 0;    // G 尾块 g 数（0=整除无尾块）
    uint32_t ngLoopFirstBlock = 0; // 本核 NGLoop 首块序号（Init 定档）
    uint32_t ngLoopCurCore = 0;    // 本核 NGLoop 块数（Init 按是否尾核定档）
    uint32_t hwFactor = 0;         // HW 逻辑长度（=HW，Init 由 HW 派生，不占 tilingdata）
    uint32_t hwFactorAlign = 0;    // tile 行 pitch（flat 域==HW）
    uint32_t cpgFactor = 0;        // Cpg 逻辑长度（=C/G，Init 派生，不占 tilingdata）
    uint32_t cpgFactorAlign = 0;   // ds/db/gamma 块行 pitch（Cpg==1 时取 1，即扁平 [gFactor]）
    uint32_t blockElems = 0;       // 单块 [gFactor,Cpg] 形 buffer 的元素容量（含块对齐余量）
    uint32_t hwFoldPointAlign = 0; // HW 折叠收尾行距（=CeilAlign(foldPoint,8)；不折叠时为 0）
    uint32_t hwFoldTmpElems = 0;   // HW 归约折叠临时元素数（含小尺寸占位）
    uint32_t cpgFoldTmpElems = 0;  // Cpg 归约折叠临时元素数（含小尺寸占位）
    float sInv = 0.0f;             // 1/(Cpg*HW)（c2/c3 系数）
    // 派生开关（Init 一次判定）
    bool n1Direct = false; // N==1：dgamma/dbeta 直出输出、stage4 整体跳过
    // stage4（NC reduce 成 C）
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
    // GM：共享 workspace（float 元素）：wsDb[NC] | wsDg[NC]（stage4 的 [N][C] 输入约定）
    GlobalTensor<float> dbWorkspaceGM;
    GlobalTensor<float> dgWorkspaceGM;
    // buffer pool：base 持有整个 UB 区域，FuseStage 与 stage4 共用（stage4 Init 内 reset 重新分配）
    NlaseReduceBufPool baseBufPool;
    NlaseReduceBufPool stageBufPool;
    // 块内 dy/x tile 搬入（深度 2 双 buffer：相邻块搬入与计算流动；depth 必须与 InitBuffer 的
    // buffer 数一致——TQue 内部 handle 数组按模板 depth 定长）
    TQue<QuePosition::VECIN, 2> inQueueDy;
    TQue<QuePosition::VECIN, 2> inQueueX;
    // 块内 dx tile 搬出（深度 2：CopyOut 与相邻块计算流动）
    TQue<QuePosition::VECOUT, 2> outQueueDx;
    // 批级搬入：mean/rstd 单行（U 行 + fp32 行）；gamma 块（curG*Cpg 元素）+ fp32 块。
    // 三者深度 2 双发：MTE2 非阻塞，双份 U buffer 即可挂起两笔搬运；f32 目标属计算流（cast 写出，
    // 不参与 MTE2），各一份
    TQue<QuePosition::VECIN, DOUBLE_BUFFER> inQueueMean;
    TQue<QuePosition::VECIN, DOUBLE_BUFFER> inQueueRstd;
    TQue<QuePosition::VECIN, DOUBLE_BUFFER> inQueueGamma;
    TBuf<TPosition::VECCALC> meanF32Buf;
    TBuf<TPosition::VECCALC> rstdF32Buf;
    TBuf<TPosition::VECCALC> gammaF32Buf;
    // 批级搬出：dgamma 中间量 / db 块（深度 2；ws 路径 fp32、N==1 直出路径同 buffer 半量富余用 U）
    TQue<QuePosition::VECOUT, 2> outQueueDgamma;
    TQue<QuePosition::VECOUT, 2> outQueueDb;
    // ds/db 块（[gFactor,Cpg] fp32，行距 cpgFactorAlign；UB 驻留，sum1/sum2 前置原位乘 gamma）
    TBuf<TPosition::VECCALC> dsBlockBuf;
    TBuf<TPosition::VECCALC> dbBlockBuf;
    // sum1/sum2 行 + c2/c3 行（[gFactorAlign] fp32，全程 UB 驻留不落 GM）
    TBuf<TPosition::VECCALC> sum1RowBuf;
    TBuf<TPosition::VECCALC> sum2RowBuf;
    TBuf<TPosition::VECCALC> c2RowBuf;
    TBuf<TPosition::VECCALC> c3RowBuf;
    // 归约折叠临时（LastReduceSum/LastReduceSumSmallR 的 partial 暂存，行距 Aligned(foldPoint,8)）
    TBuf<TPosition::VECCALC> hwReduceTmpBuf;
    TBuf<TPosition::VECCALC> cpgReduceTmpBuf;
};

// ============================ 总体 ============================
template <typename T, typename U>
__aicore__ inline void GroupNormGradBatchGroupFullLoad<T, U>::Init(GM_ADDR dy, GM_ADDR mean, GM_ADDR rstd, GM_ADDR x,
                                                                   GM_ADDR gamma, GM_ADDR dx, GM_ADDR dgamma,
                                                                   GM_ADDR dbeta, GM_ADDR workspace, GM_ADDR tilingData,
                                                                   TPipe* pipeIn)
{
    ASSERT(GetBlockNum() != 0 && "block dim can not be zero!");
    pipe_ = pipeIn;
    curBlockIdx = GetBlockIdx();
    tilingDataAddr_ = tilingData;
    workspaceAddr_ = workspace;

    // ===== tiling 标量下发（唯一一次绑定，后续链路只做运算） =====
    GET_TILING_DATA_MEMBER(GroupNormGradBatchGroupFullLoadTilingData, batchGroupFullLoadBase, baseTd, tilingDataAddr_);
    // ---- shape 与 require 开关 ----
    N = baseTd.N;
    C = baseTd.C;
    G = baseTd.G;
    HxW = baseTd.HW;
    ubSize = static_cast<uint32_t>(baseTd.ubSize);
    dxIsRequire = (baseTd.dxIsRequire != 0);
    dgammaIsRequire = (baseTd.dgammaIsRequire != 0);
    dbetaIsRequire = (baseTd.dbetaIsRequire != 0);

    // ---- 分核：本核 NGLoop 范围（末尾核取尾核块数，其余核取主核块数；主/尾块数直接从 tilingdata 读）----
    usedCoreNum = baseTd.usedCoreNum;
    const bool isTailCore = (curBlockIdx == static_cast<int64_t>(usedCoreNum) - 1);
    ngLoopCurCore = isTailCore ? baseTd.ngLoopTailCore : baseTd.ngLoopPerCore;
    ngLoopFirstBlock = static_cast<uint32_t>(curBlockIdx) * baseTd.ngLoopPerCore;

    // ---- G 方向块大小与各轴行距/容量 ----
    gFactor = baseTd.gFactor;
    gFactorAlign = baseTd.gFactorAlign;
    gLoopCnt = baseTd.gLoopCnt;
    gTailBlockLen = baseTd.gTailBlockLen;
    hwFactor = static_cast<uint32_t>(HxW); // HW 是同一量，tilingdata 不再重复下发
    hwFactorAlign = baseTd.hwFactorAlign;
    cpgFactor = static_cast<uint32_t>(C / G); // Cpg=C/G，tilingdata 不再重复下发
    cpgFactorAlign = baseTd.cpgFactorAlign;
    blockElems = baseTd.blockElems;

    // ---- 归约折叠临时与 c2/c3 系数 ----
    hwFoldPointAlign = baseTd.hwFoldPointAlign;
    hwFoldTmpElems = baseTd.hwFoldTmpElems;
    cpgFoldTmpElems = baseTd.cpgFoldTmpElems;
    sInv = baseTd.sInv;

    // ===== 派生开关 =====
    n1Direct = (N == 1);

    // ===== GM tensor 绑定 =====
    int64_t allEleNum = N * C * HxW; // dy/x/dx 总元素数
    int64_t ngCount = N * G;         // mean/rstd 总行数（[N*G] 一维）
    int64_t ncCount = N * C;         // workspace 单段行数（[NC]）
    __gm__ float* wsBase = (__gm__ float*)workspaceAddr_;

    dyInTensorGM.SetGlobalBuffer((__gm__ T*)dy, allEleNum);
    xInTensorGM.SetGlobalBuffer((__gm__ T*)x, allEleNum);
    dxOutTensorGM.SetGlobalBuffer((__gm__ T*)dx, allEleNum);
    meanInTensorGM.SetGlobalBuffer((__gm__ U*)mean, ngCount);
    rstdInTensorGM.SetGlobalBuffer((__gm__ U*)rstd, ngCount);
    gammaInTensorGM.SetGlobalBuffer((__gm__ U*)gamma, C);
    dgammaOutTensorGM.SetGlobalBuffer((__gm__ U*)dgamma, C);
    dbetaOutTensorGM.SetGlobalBuffer((__gm__ U*)dbeta, C);
    dbWorkspaceGM.SetGlobalBuffer(wsBase, ncCount);           // 共享 workspace：wsDb[NC]
    dgWorkspaceGM.SetGlobalBuffer(wsBase + ncCount, ncCount); // 共享 workspace：wsDg[NC]

    // ===== buffer 分配（base pool 持有整个 UB 区域，供 FuseStage 与 stage4 共享） =====
    pipe_->InitBufPool(baseBufPool, ubSize);
    if (curBlockIdx >= static_cast<int64_t>(usedCoreNum)) {
        return; // 非本轮参与核不分配（stage4 内部有同款守卫式样）
    }
    stageBufPool.Reset();
    pipe_->InitBufPool(stageBufPool, ubSize, baseBufPool);
    // ---- buffer 尺寸量：单块 tile（HW==1 为 flat [gFactor*Cpg]，HW>1 为 [gFactor*Cpg,hwFactorAlign]，
    // 末尾留 GUARD_ELEMS 吸收归约满寄存器读的越界读）----
    // HW==1：tile 为 [gF, cpgAlign]（尾轴对齐）；HW>1：[gF*Cpg, hwAlign]
    uint32_t tileElems = (HxW == 1) ? (gFactor * cpgFactorAlign) : (gFactor * cpgFactor * hwFactorAlign);
    uint32_t tileBytes = (tileElems + GUARD_ELEMS) * sizeof(T);
    uint32_t uBlockBytes = blockElems * sizeof(U);       // [gFactor,Cpg] 形 U 块
    uint32_t f32BlockBytes = blockElems * sizeof(float); // [gFactor,Cpg] 形 fp32 块
    uint32_t rowUBytes = gFactorAlign * sizeof(U);       // G 方向 U 行（mean/rstd）
    uint32_t rowF32Bytes = gFactorAlign * sizeof(float); // G 方向 fp32 行（mean/rstd/sum/c2/c3）

    stageBufPool.InitBuffer(inQueueDy, DOUBLE_BUFFER, tileBytes); // dy tile（深度2，块间搬入流动）
    stageBufPool.InitBuffer(inQueueX, DOUBLE_BUFFER, tileBytes);  // x tile（深度2）
    stageBufPool.InitBuffer(dsBlockBuf, f32BlockBytes);           // ds块（[gF,Cpg] fp32驻留）
    stageBufPool.InitBuffer(dbBlockBuf, f32BlockBytes);           // db块（[gF,Cpg] fp32驻留）

    if (dgammaIsRequire || dxIsRequire) {
        stageBufPool.InitBuffer(inQueueMean, DOUBLE_BUFFER, rowUBytes); // mean U行（双份双发）
        stageBufPool.InitBuffer(inQueueRstd, DOUBLE_BUFFER, rowUBytes); // rstd U行（双份双发）
        stageBufPool.InitBuffer(meanF32Buf, rowF32Bytes);               // mean fp32行（cast目标）
        stageBufPool.InitBuffer(rstdF32Buf, rowF32Bytes);               // rstd fp32行（cast目标）
    }
    if (dxIsRequire) {
        stageBufPool.InitBuffer(outQueueDx, DOUBLE_BUFFER, tileBytes);     // dx tile（深度2）
        stageBufPool.InitBuffer(inQueueGamma, DOUBLE_BUFFER, uBlockBytes); // gamma U块（双份双发）
        stageBufPool.InitBuffer(gammaF32Buf, f32BlockBytes);               // gamma fp32块（stage2/3共用）
        stageBufPool.InitBuffer(sum1RowBuf, rowF32Bytes);                  // sum1行
        stageBufPool.InitBuffer(sum2RowBuf, rowF32Bytes);                  // sum2行
        stageBufPool.InitBuffer(c2RowBuf, rowF32Bytes);                    // c2行
        stageBufPool.InitBuffer(c3RowBuf, rowF32Bytes);                    // c3行
    }
    if (dgammaIsRequire) {
        stageBufPool.InitBuffer(outQueueDgamma, DOUBLE_BUFFER, f32BlockBytes); // dgamma搬出（深度2）
    }
    if (dbetaIsRequire) {
        stageBufPool.InitBuffer(outQueueDb, DOUBLE_BUFFER, f32BlockBytes); // db搬出（深度2）
    }
    if (HxW > 1) {
        stageBufPool.InitBuffer(hwReduceTmpBuf, hwFoldTmpElems * sizeof(float)); // HW折叠临时
    }
    if (dxIsRequire && cpgFactor > 1) {
        stageBufPool.InitBuffer(cpgReduceTmpBuf, cpgFoldTmpElems * sizeof(float)); // Cpg折叠临时
    }
}

template <typename T, typename U>
__aicore__ inline void GroupNormGradBatchGroupFullLoad<T, U>::Process()
{
    if (!dxIsRequire && !dgammaIsRequire && !dbetaIsRequire) {
        return; // requires 全 false（各核一致分支，无同步问题）
    }
    // FuseStage：本核 NGLoop 块 loop（块内一遍完成，块间无跨核依赖无 SyncAll；非参与核跳过本段
    // 但不能 return——后续 SyncAll 需全核参与、stage4 仍可能在本核执行）
    if (curBlockIdx < static_cast<int64_t>(usedCoreNum)) {
        FuseStageProcess();
    }
    // stage4：NC reduce 成 C（dgamma/dbeta，复用 NlaseReduce 公共件）
    // requires 全 false（无中间量）或 N==1 直出（NC reduce 退化为恒等，dgamma/dbeta 已由 stage2 块内
    // 单核完整写入、无跨核依赖）时整体跳过——省 SyncAll 屏障与 ws 的 GM 写+读往返（均为全核一致量）
    if ((!dgammaIsRequire && !dbetaIsRequire) || n1Direct) {
        return;
    }
    // 前置屏障：FuseStage 写入的 wsDg/wsDb 需全核落地后才能被 stage4 的 MTE 搬入读取；SyncAll 需
    // 全核参与（含非 FuseStage 核），同时隔离 FuseStage 的 MTE 并发
    SyncAll();
    GET_TILING_DATA_MEMBER(GroupNormGradBatchGroupFullLoadTilingData, raReduceCommon, stage4Td, tilingDataAddr_);
    nlaseReduce_.Init(&stage4Td, pipe_, ubSize, baseBufPool, dgammaIsRequire, dbetaIsRequire);
    nlaseReduce_.Process(dgWorkspaceGM, dgammaOutTensorGM, dbWorkspaceGM, dbetaOutTensorGM);
}

// ============================ FuseStage（NGLoop 分核，深度 2 队列自然双 buffer） ============================
template <typename T, typename U>
__aicore__ inline void GroupNormGradBatchGroupFullLoad<T, U>::FuseStageProcess()
{
    if (ngLoopCurCore == 0) {
        return;
    }
    // 单块按 stage 展开：stage1 搬入dy/x→ds/db→db搬出；stage2 搬入+cast mean/rstd/gamma→dgamma搬出
    // →乘γ求sum1/sum2→c2/c3；stage3 算dx→搬出（各 stage 的搬入都紧跟其消费，U buffer 双份双发）
    for (uint32_t i = 0; i < ngLoopCurCore; i++) {
        // ---- 本块定位：块序号拆成 g 块/n 块下标；G 方向最后一个分块不足 gFactor 时按 gTailBlockLen 取实际 g 数 ----
        uint32_t blockIdx = ngLoopFirstBlock + i;
        uint32_t gIdx = blockIdx % gLoopCnt;
        uint32_t nIdx = blockIdx / gLoopCnt;
        uint32_t curG = (gIdx == gLoopCnt - 1 && gTailBlockLen != 0) ? gTailBlockLen : gFactor;

        // ==================== stage1：搬入 dy/x → 计算 ds/db → db 搬出 ====================
        // 本块首 (g,c) 行的 GM 偏移 = n 的 C 段起点 + G 块起点（组内 C 连续、组间也连续）
        uint32_t rows = curG * cpgFactor;
        int64_t tileBase = (static_cast<int64_t>(nIdx) * C + static_cast<int64_t>(gIdx) * gFactor * cpgFactor) * HxW;
        FuseStageLoadDyXTile(tileBase, curG);
        LocalTensor<T> dyTile = inQueueDy.DeQue<T>();
        LocalTensor<T> xTile = inQueueX.DeQue<T>();

        uint32_t gOffset = gIdx * gFactor;
        int64_t cStart = static_cast<int64_t>(gOffset) * cpgFactor;  // gamma/dgamma/dbeta 的 C 基址
        int64_t ncStart = static_cast<int64_t>(nIdx) * C + cStart;   // ws 的 [n][c] 行基址
        int64_t ngOffset = static_cast<int64_t>(nIdx) * G + gOffset; // mean/rstd 的 [n][g] 行基址
        LocalTensor<float> dsBlock = dsBlockBuf.Get<float>();
        LocalTensor<float> dbBlock = dbBlockBuf.Get<float>();
        Stage1Process(dyTile, xTile, dsBlock, dbBlock, curG); // ds=x·dy、db=dy 的 HW 行和（融合双流）
        // db(raw)=dbeta：N==1 直出 result，否则落 ws 供 stage4 NC reduce
        if (dbetaIsRequire) {
            if (n1Direct) {
                Stage1WriteDbBlock<U>(dbBlock, dbetaOutTensorGM, cStart, curG);
            } else {
                Stage1WriteDbBlock<float>(dbBlock, dbWorkspaceGM, ncStart, curG);
            }
        }

        // ==================== stage2：搬入+cast mean/rstd/gamma → dgamma搬出 → 乘γ求sum1/sum2 → c2/c3 ===========
        bool needMeanRstd = (dgammaIsRequire || dxIsRequire);
        LocalTensor<U> meanU;
        LocalTensor<U> rstdU;
        LocalTensor<U> gammaU;
        LocalTensor<float> meanF32;
        LocalTensor<float> rstdF32;
        LocalTensor<float> gammaF32;
        if (needMeanRstd) {
            meanF32 = meanF32Buf.Get<float>();
            rstdF32 = rstdF32Buf.Get<float>();
            FuseStageIssueNgRowLoad(inQueueMean, meanInTensorGM[ngOffset], curG, meanU);
            FuseStageIssueNgRowLoad(inQueueRstd, rstdInTensorGM[ngOffset], curG, rstdU);
            FuseStageLoadNgRow(inQueueMean, curG, meanU, meanF32);
            FuseStageLoadNgRow(inQueueRstd, curG, rstdU, rstdF32);
        }
        if (dxIsRequire) {
            gammaF32 = gammaF32Buf.Get<float>();
            FuseStageIssueGammaLoad(cStart, curG, gammaU);
            FuseStageCastGammaToF32(curG, gammaU, gammaF32);
        }
        Stage2Process(dsBlock, dbBlock, meanF32, rstdF32, gammaF32, cStart, ncStart, curG);

        // ==================== stage3：计算 dx 并搬出 result ====================
        if (dxIsRequire) {
            Stage3Process(dyTile, xTile, gammaF32, rstdF32, curG, rows, ncStart);
        }
        inQueueDy.FreeTensor(dyTile);
        inQueueX.FreeTensor(xTile);
    }
}

template <typename T, typename U>
__aicore__ inline void GroupNormGradBatchGroupFullLoad<T, U>::FuseStageLoadDyXTile(int64_t tileBase, uint32_t curG)
{
    LocalTensor<T> dyTile = inQueueDy.AllocTensor<T>();
    LocalTensor<T> xTile = inQueueX.AllocTensor<T>();
    uint32_t rows = curG * cpgFactor;
    if (HxW == 1 && cpgFactor == 1) {
        // hw==1 && cpg==1：[gF] 扁平无 pad，一维直搬
        CopyIn(dyTile, dyInTensorGM[tileBase], curG);
        CopyIn(xTile, xInTensorGM[tileBase], curG);
    } else if (HxW == 1) {
        // 仅 hw==1：GM [g,cpg] 连续段 → tile [g,cpgAlign]（尾轴对齐）
        CopyIn(dyTile, dyInTensorGM[tileBase], curG, cpgFactor, cpgFactorAlign, cpgFactor);
        CopyIn(xTile, xInTensorGM[tileBase], curG, cpgFactor, cpgFactorAlign, cpgFactor);
    } else {
        // other（hw>1）：2D 按行搬（列宽 HW、GM 行距 HW、UB 行距 hwFactorAlign=32B整）；行首恒对齐
        CopyIn(dyTile, dyInTensorGM[tileBase], rows, hwFactor, hwFactorAlign, hwFactor);
        CopyIn(xTile, xInTensorGM[tileBase], rows, hwFactor, hwFactorAlign, hwFactor);
    }
    inQueueDy.EnQue(dyTile);
    inQueueX.EnQue(xTile);
}

// ============================ 批级搬入 ============================
template <typename T, typename U>
__aicore__ inline void GroupNormGradBatchGroupFullLoad<T, U>::FuseStageIssueNgRowLoad(
    TQue<QuePosition::VECIN, DOUBLE_BUFFER>& inQueue, const GlobalTensor<U>& srcGM, uint32_t count,
    LocalTensor<U>& rowU)
{
    rowU = inQueue.AllocTensor<U>();
    CopyIn(rowU, srcGM, count);
    inQueue.EnQue(rowU);
}

template <typename T, typename U>
__aicore__ inline void GroupNormGradBatchGroupFullLoad<T, U>::FuseStageLoadNgRow(
    TQue<QuePosition::VECIN, DOUBLE_BUFFER>& inQueue, uint32_t count, const LocalTensor<U>& rowU,
    const LocalTensor<float>& rowF32)
{
    LocalTensor<U> row = inQueue.DeQue<U>();
    if constexpr (IsSameType<U, float>::value) {
        CopyUB2UB(rowF32, row, count);
    } else {
        CastToFp32From(rowF32, row, count);
    }
    inQueue.FreeTensor(row);
}

template <typename T, typename U>
__aicore__ inline void GroupNormGradBatchGroupFullLoad<T, U>::FuseStageIssueGammaLoad(int64_t cStart, uint32_t curG,
                                                                                      LocalTensor<U>& gammaU)
{
    gammaU = inQueueGamma.AllocTensor<U>();
    if (cpgFactor == 1) {
        CopyIn(gammaU, gammaInTensorGM[cStart], curG); // Cpg==1：gamma 与 g 1:1，一维直搬
    } else {
        CopyIn(gammaU, gammaInTensorGM[cStart], curG, cpgFactor, cpgFactorAlign, cpgFactor);
    }
    inQueueGamma.EnQue(gammaU);
}

template <typename T, typename U>
__aicore__ inline void GroupNormGradBatchGroupFullLoad<T, U>::FuseStageCastGammaToF32(
    uint32_t curG, const LocalTensor<U>& gammaU, const LocalTensor<float>& gammaF32)
{
    LocalTensor<U> gamma = inQueueGamma.DeQue<U>();
    if (cpgFactor == 1) {
        // Cpg==1：[gF] 连续向量，整段一次 cast
        if constexpr (IsSameType<U, float>::value) {
            CopyUB2UB(gammaF32, gamma, curG);
        } else {
            CastToFp32From(gammaF32, gamma, curG);
        }
        inQueueGamma.FreeTensor(gamma);
        return;
    }
    // 逐 g 行 cast（按行限定掩码与读取范围，行距 cpgFactorAlign 统一口径）
    for (uint32_t gi = 0; gi < curG; gi++) {
        uint32_t gRowOff = gi * cpgFactorAlign;
        if constexpr (IsSameType<U, float>::value) {
            CopyUB2UB(gammaF32[gRowOff], gamma[gRowOff], cpgFactor);
        } else {
            CastToFp32From(gammaF32[gRowOff], gamma[gRowOff], cpgFactor);
        }
    }
    inQueueGamma.FreeTensor(gamma);
}

// ============================ stage1：ds=x·dy、db=dy 的 HW 行和 ============================
template <typename T, typename U>
__aicore__ inline void GroupNormGradBatchGroupFullLoad<T, U>::Stage1Process(const LocalTensor<T>& dyTile,
                                                                            const LocalTensor<T>& xTile,
                                                                            const LocalTensor<float>& dsBlock,
                                                                            const LocalTensor<float>& dbBlock,
                                                                            uint32_t curG)
{
    if (HxW == 1 && cpgFactor == 1) {
        // hw==1 && cpg==1：[gF] 扁平，按 VL 整段 elementwise（行和=元素本身）
        Stage1Hw1FlatDualVF(dyTile, xTile, dsBlock, dbBlock, curG);
        return;
    }
    if (HxW == 1) {
        // 仅 hw==1：[g, cpgAlign] 逐 g 行，行首恒对齐
        Stage1Hw1RowDualVF(dyTile, xTile, dsBlock, dbBlock, curG);
        return;
    }
    // other（hw>1）：按归约宽度四档分派（分支只在块级出现一次，热循环内无分支）
    //   rSize<=VL            ：单段 tail；VL<rSize<=2VL：两段 tail
    //   rSize>2VL            ：先折叠，再按 foldPoint<=VL / >VL 选 tail 分段数
    // 行和落点：Cpg 已按块对齐时整块一条流（一次 Post），否则逐 g 换基址（每组一次 Post），
    // 两种都只在参数上体现，尾归约的循环始终在同一个 VF 内
    const uint32_t rSize = static_cast<uint32_t>(HxW);
    const uint32_t rows = curG * cpgFactor;
    const bool contig = (cpgFactorAlign == cpgFactor);
    const uint32_t rowsPerGroup = contig ? rows : cpgFactor;
    const uint32_t dstGroupStep = contig ? rows : cpgFactorAlign;
    const int64_t foldPoint = FindNearestPower2(CeilDiv(static_cast<int64_t>(rSize), static_cast<int64_t>(VecLen_)));
    if (rSize <= static_cast<uint32_t>(VecLen_)) {
        FuseStageReduceTailVF<T, 1, true>(dyTile, xTile, dsBlock, dbBlock, rows, hwFactorAlign, rSize, rowsPerGroup,
                                          dstGroupStep);
    } else if (rSize <= static_cast<uint32_t>(2 * VecLen_)) {
        FuseStageReduceTailVF<T, 2, true>(dyTile, xTile, dsBlock, dbBlock, rows, hwFactorAlign, rSize, rowsPerGroup,
                                          dstGroupStep);
    } else if (foldPoint <= static_cast<int64_t>(VecLen_)) {
        FuseStageReduceFoldBlocks<1>(dyTile, xTile, dsBlock, dbBlock, curG, rSize, static_cast<uint32_t>(foldPoint),
                                     rowsPerGroup, dstGroupStep);
    } else {
        FuseStageReduceFoldBlocks<2>(dyTile, xTile, dsBlock, dbBlock, curG, rSize, static_cast<uint32_t>(foldPoint),
                                     rowsPerGroup, dstGroupStep);
    }
}

// 折叠档壳：整块 FoldMain 落 [行, foldPointAlign]（折叠行距 32B 整、行间无洞，一次写完），
// 再对折叠部分和做 tail reduce（落点分组见 TailVF）
template <typename T, typename U>
template <uint32_t SEG_CNT>
__aicore__ inline void GroupNormGradBatchGroupFullLoad<T, U>::FuseStageReduceFoldBlocks(
    const LocalTensor<T>& dyTile, const LocalTensor<T>& xTile, const LocalTensor<float>& dsBlock,
    const LocalTensor<float>& dbBlock, uint32_t curG, uint32_t rSize, uint32_t foldPoint, uint32_t rowsPerGroup,
    uint32_t dstGroupStep)
{
    const uint32_t rows = curG * cpgFactor;
    LocalTensor<float> foldTmp = hwReduceTmpBuf.Get<float>();
    const uint32_t halfElems = hwFoldTmpElems / 2; // 前半 ds / 后半 db
    LocalTensor<float> foldDs = foldTmp;
    LocalTensor<float> foldDb = foldTmp[halfElems];
    FuseStageReduceFoldMainVF(dyTile, xTile, foldDs, foldDb, rows, hwFactorAlign, rSize);
    FuseStageReduceTailVF<float, SEG_CNT, false>(foldDs, foldDb, dsBlock, dbBlock, rows, hwFoldPointAlign, foldPoint,
                                                 rowsPerGroup, dstGroupStep);
}

// tail reduce（rSize<=2*VL，源/目的行首均 32B 对齐）：SEG_CNT=1 单段（装载+可选乘+Reduce<行掩码>）；
// SEG_CNT=2 两段（段0 整 VL、段1 尾段，Add+Move 折到同一行向量后一次 Reduce<SUM>(pFull)）。
// 行和按 1 元素步进 UnAlign 流式写出；落点整块分 groups 组（每组 rowsPerGroup 行，组间按 dstGroupStep
// 换基址）——组间是块对齐 padding 时每组的流写完各自 Post 一次，换基址不依赖 Post 的残留指针，
// 整个组循环都在同一个 VF 内（每组不再单独启动 VF）。连续布局时 dstGroupStep==rowsPerGroup。
//   HAS_MUL=true ：srcA=dy、srcB=x，ds+=x·dy、db+=dy（tile 源，与 SRC 的具体类型无关）
//   HAS_MUL=false：srcA=foldDs、srcB=foldDb，双流直接累加（折叠部分和，无需乘）
template <typename T, typename U>
template <typename SRC, uint32_t SEG_CNT, bool HAS_MUL>
__aicore__ inline void GroupNormGradBatchGroupFullLoad<T, U>::FuseStageReduceTailVF(
    const LocalTensor<SRC>& srcA, const LocalTensor<SRC>& srcB, const LocalTensor<float>& dsDst,
    const LocalTensor<float>& dbDst, uint32_t rowCount, uint32_t rowStride, uint32_t rSize, uint32_t rowsPerGroup,
    uint32_t dstGroupStep)
{
    __ubuf__ SRC* ubA = (__ubuf__ SRC*)srcA.GetPhyAddr();
    __ubuf__ SRC* ubB = (__ubuf__ SRC*)srcB.GetPhyAddr();
    __ubuf__ float* ubDs = (__ubuf__ float*)dsDst.GetPhyAddr();
    __ubuf__ float* ubDb = (__ubuf__ float*)dbDst.GetPhyAddr();
    uint16_t groups = static_cast<uint16_t>(rowCount / rowsPerGroup);
    uint16_t rows = static_cast<uint16_t>(rowsPerGroup);
    uint32_t groupSrcStep = rowsPerGroup * rowStride;
    uint32_t cnt0 = (rSize > static_cast<uint32_t>(VecLen_)) ? static_cast<uint32_t>(VecLen_) : rSize;
    uint32_t cnt1 = (rSize > static_cast<uint32_t>(VecLen_)) ? (rSize - static_cast<uint32_t>(VecLen_)) : 0u;
    __VEC_SCOPE__
    {
        RegTensor<float> vA0;
        RegTensor<float> vB0;
        RegTensor<float> vA1;
        RegTensor<float> vB1;
        RegTensor<float> mergeReg;
        RegTensor<float> sumReg;
        MaskReg pFull = CreateMask<float, MaskPattern::ALL>();
        uint32_t maskCnt0 = cnt0;
        MaskReg pMask0 = UpdateMask<float>(maskCnt0);
        uint32_t maskCnt1 = cnt1;
        MaskReg pMask1 = UpdateMask<float>(maskCnt1);
        UnalignRegForStore uDs;
        UnalignRegForStore uDb;
        for (uint16_t gi = 0; gi < groups; gi++) {
            // 本组基址：源按组行距、行和落点按 dstGroupStep（组间 padding 不写）
            uint32_t srcOff = static_cast<uint32_t>(gi) * groupSrcStep;
            uint32_t dstOff = static_cast<uint32_t>(gi) * dstGroupStep;
            __ubuf__ SRC* gA = ubA + srcOff;
            __ubuf__ SRC* gB = ubB + srcOff;
            __ubuf__ float* pDs = ubDs + dstOff;
            __ubuf__ float* pDb = ubDb + dstOff;
            if constexpr (SEG_CNT == 1) {
                // 单段（rSize<=VL）：装载 + （可选乘）+ Reduce<行掩码>，与逐元素行和同序
                for (uint16_t r = 0; r < rows; r++) {
                    uint32_t rowOff = static_cast<uint32_t>(r) * rowStride;
                    LoadOneTensorForDtypeT<SRC>(gA + rowOff, vA0, pMask0, 0);
                    LoadOneTensorForDtypeT<SRC>(gB + rowOff, vB0, pMask0, 0);
                    if constexpr (HAS_MUL) {
                        Mul(vB0, vB0, vA0, pMask0); // ds 段 = x*dy
                        Reduce<AscendC::Reg::ReduceType::SUM>(sumReg, vB0, pMask0);
                        StoreUnAlign((__ubuf__ float*&)pDs, sumReg, uDs, 1);
                        Reduce<AscendC::Reg::ReduceType::SUM>(sumReg, vA0, pMask0);
                        StoreUnAlign((__ubuf__ float*&)pDb, sumReg, uDb, 1);
                    } else {
                        Reduce<AscendC::Reg::ReduceType::SUM>(sumReg, vA0, pMask0);
                        StoreUnAlign((__ubuf__ float*&)pDs, sumReg, uDs, 1);
                        Reduce<AscendC::Reg::ReduceType::SUM>(sumReg, vB0, pMask0);
                        StoreUnAlign((__ubuf__ float*&)pDb, sumReg, uDb, 1);
                    }
                }
            } else {
                // 两段（VL<rSize<=2VL）：段0 整 VL，段1 尾段；Add+Move 把两段折到同一行向量后一次 Reduce
                for (uint16_t r = 0; r < rows; r++) {
                    uint32_t rowOff = static_cast<uint32_t>(r) * rowStride;
                    uint32_t rowOff1 = rowOff + static_cast<uint32_t>(VecLen_);
                    LoadOneTensorForDtypeT<SRC>(gA + rowOff, vA0, pFull, 0);
                    LoadOneTensorForDtypeT<SRC>(gB + rowOff, vB0, pFull, 0);
                    LoadOneTensorForDtypeT<SRC>(gA + rowOff1, vA1, pMask1, 0);
                    LoadOneTensorForDtypeT<SRC>(gB + rowOff1, vB1, pMask1, 0);
                    if constexpr (HAS_MUL) {
                        Mul(vB0, vB0, vA0, pFull); // 段0：ds
                        Mul(vB1, vB1, vA1, pMask1); // 段1：ds
                        Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(mergeReg, vB0, vB1, pMask1);
                        Move<float, AscendC::Reg::MaskMergeMode::MERGING>(vB0, mergeReg, pMask1);
                        Reduce<AscendC::Reg::ReduceType::SUM>(sumReg, vB0, pFull); // ds 行和
                        StoreUnAlign((__ubuf__ float*&)pDs, sumReg, uDs, 1);
                        Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(mergeReg, vA0, vA1, pMask1);
                        Move<float, AscendC::Reg::MaskMergeMode::MERGING>(vA0, mergeReg, pMask1);
                        Reduce<AscendC::Reg::ReduceType::SUM>(sumReg, vA0, pFull); // db 行和
                        StoreUnAlign((__ubuf__ float*&)pDb, sumReg, uDb, 1);
                    } else {
                        Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(mergeReg, vA0, vA1, pMask1);
                        Move<float, AscendC::Reg::MaskMergeMode::MERGING>(vA0, mergeReg, pMask1);
                        Reduce<AscendC::Reg::ReduceType::SUM>(sumReg, vA0, pFull); // ds 行和
                        StoreUnAlign((__ubuf__ float*&)pDs, sumReg, uDs, 1);
                        Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(mergeReg, vB0, vB1, pMask1);
                        Move<float, AscendC::Reg::MaskMergeMode::MERGING>(vB0, mergeReg, pMask1);
                        Reduce<AscendC::Reg::ReduceType::SUM>(sumReg, vB0, pFull); // db 行和
                        StoreUnAlign((__ubuf__ float*&)pDb, sumReg, uDb, 1);
                    }
                }
            }
            StoreUnAlignPost((__ubuf__ float*&)pDs, uDs, 0);
            StoreUnAlignPost((__ubuf__ float*&)pDb, uDb, 0);
        }
    }
}

// 融合双流折叠阶段（rSize>2*VL）：折叠结构与 LastReduceSum 逐序同构——mainFold 整段配对 /
// tailFold 整段+尾段 Move 合并 / unFold 直通段 → 双流部分和落 foldDs/foldDb
template <typename T, typename U>
__aicore__ inline void GroupNormGradBatchGroupFullLoad<T, U>::FuseStageReduceFoldMainVF(
    const LocalTensor<T>& dyTile, const LocalTensor<T>& xTile, const LocalTensor<float>& foldDs,
    const LocalTensor<float>& foldDb, uint32_t rowCount, uint32_t rowStride, uint32_t rSize)
{
    __ubuf__ T* ubDy = (__ubuf__ T*)dyTile.GetPhyAddr();
    __ubuf__ T* ubX = (__ubuf__ T*)xTile.GetPhyAddr();
    __ubuf__ float* ubFoldDs = (__ubuf__ float*)foldDs.GetPhyAddr();
    __ubuf__ float* ubFoldDb = (__ubuf__ float*)foldDb.GetPhyAddr();
    int64_t ceilVLCount = CeilDiv(static_cast<int64_t>(rSize), static_cast<int64_t>(VecLen_));
    int64_t floorVLCount = static_cast<int64_t>(rSize) / VecLen_;
    int64_t foldPoint = FindNearestPower2(ceilVLCount);
    uint16_t mainFoldLoopTimes = static_cast<uint16_t>(floorVLCount - foldPoint);
    uint16_t tailFoldLoopTimes = static_cast<uint16_t>(ceilVLCount - floorVLCount);
    uint32_t tailFoldElemCount = static_cast<uint32_t>(static_cast<int64_t>(rSize) - floorVLCount * VecLen_);
    uint16_t unFoldLoopTimes = static_cast<uint16_t>(foldPoint + foldPoint - ceilVLCount);
    uint32_t outerLoopStride = rowStride;
    uint32_t innerLoopStride = VecLen_;
    uint32_t dstStride = Aligned(foldPoint, static_cast<int64_t>(BLOCK_BYTES / sizeof(float)));
    int64_t foldSrcBOffset = foldPoint * VecLen_;
    int64_t tailSrcAOffset = static_cast<int64_t>(mainFoldLoopTimes) * VecLen_;
    int64_t tailSrcBOffset = floorVLCount * VecLen_;
    int64_t unFoldSrcOffset = (static_cast<int64_t>(mainFoldLoopTimes) + tailFoldLoopTimes) * VecLen_;
    uint16_t rows = static_cast<uint16_t>(rowCount);
    __VEC_SCOPE__
    {
        RegTensor<float> dyA;
        RegTensor<float> dyB;
        RegTensor<float> xA;
        RegTensor<float> xB;
        RegTensor<float> dsA;
        RegTensor<float> dsB;
        RegTensor<float> cReg;
        RegTensor<float> dReg;
        MaskReg pFull = CreateMask<float, MaskPattern::ALL>();
        UnalignRegForStore uDs;
        UnalignRegForStore uDb;
        for (uint16_t i = 0; i < rows; i++) {
            __ubuf__ T* rowDy = ubDy + static_cast<uint32_t>(i) * outerLoopStride;
            __ubuf__ T* rowX = ubX + static_cast<uint32_t>(i) * outerLoopStride;
            __ubuf__ float* dstDs = ubFoldDs + static_cast<int64_t>(i) * dstStride;
            __ubuf__ float* dstDb = ubFoldDb + static_cast<int64_t>(i) * dstStride;
            for (uint16_t j = 0; j < mainFoldLoopTimes; j++) {
                uint32_t jOff = static_cast<uint32_t>(j) * innerLoopStride;
                LoadOneTensorForDtypeT<T>(rowDy, dyA, pFull, jOff);
                LoadOneTensorForDtypeT<T>(rowX, xA, pFull, jOff);
                LoadOneTensorForDtypeT<T>(rowDy, dyB, pFull, static_cast<uint32_t>(foldSrcBOffset) + jOff);
                LoadOneTensorForDtypeT<T>(rowX, xB, pFull, static_cast<uint32_t>(foldSrcBOffset) + jOff);
                Mul(dsA, xA, dyA, pFull); // ds 流 A 段 = x·dy
                Mul(dsB, xB, dyB, pFull); // ds 流 B 段
                Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(cReg, dsA, dsB, pFull);
                Reduce<AscendC::Reg::ReduceType::SUM>(dReg, cReg, pFull); // ds 部分和
                StoreUnAlign((__ubuf__ float*&)dstDs, dReg, uDs, 1);
                Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(cReg, dyA, dyB, pFull); // db 流=原始 dy
                Reduce<AscendC::Reg::ReduceType::SUM>(dReg, cReg, pFull);
                StoreUnAlign((__ubuf__ float*&)dstDb, dReg, uDb, 1);
            }
            for (uint16_t j = 0; j < tailFoldLoopTimes; j++) {
                // UpdateMask 为 in/out 参：每步用一次性副本构造掩码
                uint32_t count = tailFoldElemCount;
                MaskReg pTail = UpdateMask<float>(count);
                uint32_t offA = static_cast<uint32_t>(tailSrcAOffset) + static_cast<uint32_t>(j) * innerLoopStride;
                uint32_t offB = static_cast<uint32_t>(tailSrcBOffset) + static_cast<uint32_t>(j) * innerLoopStride;
                LoadOneTensorForDtypeT<T>(rowDy, dyA, pFull, offA);
                LoadOneTensorForDtypeT<T>(rowX, xA, pFull, offA);
                LoadOneTensorForDtypeT<T>(rowDy, dyB, pFull, offB);
                LoadOneTensorForDtypeT<T>(rowX, xB, pFull, offB);
                Mul(dsA, xA, dyA, pFull);
                Mul(dsB, xB, dyB, pTail);
                Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(cReg, dsA, dsB, pTail);
                Move<float, AscendC::Reg::MaskMergeMode::MERGING>(dsA, cReg, pTail); // A 整段保留+头段合并
                Reduce<AscendC::Reg::ReduceType::SUM>(dReg, dsA, pFull);
                StoreUnAlign((__ubuf__ float*&)dstDs, dReg, uDs, 1);
                Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(cReg, dyA, dyB, pTail);
                Move<float, AscendC::Reg::MaskMergeMode::MERGING>(dyA, cReg, pTail);
                Reduce<AscendC::Reg::ReduceType::SUM>(dReg, dyA, pFull);
                StoreUnAlign((__ubuf__ float*&)dstDb, dReg, uDb, 1);
            }
            for (uint16_t j = 0; j < unFoldLoopTimes; j++) {
                uint32_t offA = static_cast<uint32_t>(unFoldSrcOffset) + static_cast<uint32_t>(j) * innerLoopStride;
                LoadOneTensorForDtypeT<T>(rowDy, dyA, pFull, offA);
                LoadOneTensorForDtypeT<T>(rowX, xA, pFull, offA);
                Mul(dsA, xA, dyA, pFull);
                Reduce<AscendC::Reg::ReduceType::SUM>(dReg, dsA, pFull);
                StoreUnAlign((__ubuf__ float*&)dstDs, dReg, uDs, 1);
                Reduce<AscendC::Reg::ReduceType::SUM>(dReg, dyA, pFull);
                StoreUnAlign((__ubuf__ float*&)dstDb, dReg, uDb, 1);
            }
            StoreUnAlignPost((__ubuf__ float*&)dstDs, uDs, 0);
            StoreUnAlignPost((__ubuf__ float*&)dstDb, uDb, 0);
        }
    }
}

// Cpg==1：tile 与 ds/db 块均为 [gF] 连续向量，按 VL 分段纯 elementwise
template <typename T, typename U>
__aicore__ inline void GroupNormGradBatchGroupFullLoad<T, U>::Stage1Hw1FlatDualVF(const LocalTensor<T>& dyTile,
                                                                                  const LocalTensor<T>& xTile,
                                                                                  const LocalTensor<float>& dsBlock,
                                                                                  const LocalTensor<float>& dbBlock,
                                                                                  uint32_t curG)
{
    __ubuf__ T* ubDy = (__ubuf__ T*)dyTile.GetPhyAddr();
    __ubuf__ T* ubX = (__ubuf__ T*)xTile.GetPhyAddr();
    __ubuf__ float* ubDs = (__ubuf__ float*)dsBlock.GetPhyAddr();
    __ubuf__ float* ubDb = (__ubuf__ float*)dbBlock.GetPhyAddr();
    uint16_t segCnt = static_cast<uint16_t>((curG + VecLen_ - 1) / VecLen_);
    __VEC_SCOPE__
    {
        RegTensor<float> vregDy;
        RegTensor<float> vregX;
        for (uint16_t i = 0; i < segCnt; i++) {
            uint32_t remain = curG - static_cast<uint32_t>(i) * static_cast<uint32_t>(VecLen_);
            uint32_t maskCnt = remain;
            MaskReg preg = UpdateMask<float>(maskCnt);
            uint32_t off = static_cast<uint32_t>(i) * static_cast<uint32_t>(VecLen_);
            LoadOneTensorForDtypeT<T>(ubDy, vregDy, preg, off);
            LoadOneTensorForDtypeT<T>(ubX, vregX, preg, off);
            Mul(vregX, vregX, vregDy, preg); // ds 段 = x*dy（行和=元素本身）
            StoreOneTensorForDtypeT<float>(ubDs, vregX, preg, off);
            StoreOneTensorForDtypeT<float>(ubDb, vregDy, preg, off);
        }
    }
}

// Cpg>1：tile/块尾轴均 cpgAlign（行首恒对齐），逐 g 行、Cpg 切 VL
template <typename T, typename U>
__aicore__ inline void GroupNormGradBatchGroupFullLoad<T, U>::Stage1Hw1RowDualVF(const LocalTensor<T>& dyTile,
                                                                                 const LocalTensor<T>& xTile,
                                                                                 const LocalTensor<float>& dsBlock,
                                                                                 const LocalTensor<float>& dbBlock,
                                                                                 uint32_t curG)
{
    __ubuf__ T* ubDy = (__ubuf__ T*)dyTile.GetPhyAddr();
    __ubuf__ T* ubX = (__ubuf__ T*)xTile.GetPhyAddr();
    __ubuf__ float* ubDs = (__ubuf__ float*)dsBlock.GetPhyAddr();
    __ubuf__ float* ubDb = (__ubuf__ float*)dbBlock.GetPhyAddr();
    uint16_t segCnt = static_cast<uint16_t>((cpgFactor + VecLen_ - 1) / VecLen_);
    __VEC_SCOPE__
    {
        RegTensor<float> vregDy;
        RegTensor<float> vregX;
        for (uint16_t g = 0; g < static_cast<uint16_t>(curG); g++) {
            uint32_t srcRow = static_cast<uint32_t>(g) * cpgFactorAlign; // tile 与块同布局（尾轴 cpgAlign）
            uint32_t dstRow = srcRow;                                    // ds/db 行基址与之相同
            for (uint16_t i = 0; i < segCnt; i++) {
                uint32_t remain = cpgFactor - static_cast<uint32_t>(i) * static_cast<uint32_t>(VecLen_);
                uint32_t maskCnt = remain;
                MaskReg preg = UpdateMask<float>(maskCnt);
                uint32_t off = static_cast<uint32_t>(i) * static_cast<uint32_t>(VecLen_);
                LoadOneTensorForDtypeT<T>(ubDy, vregDy, preg, srcRow + off);
                LoadOneTensorForDtypeT<T>(ubX, vregX, preg, srcRow + off);
                Mul(vregX, vregX, vregDy, preg);
                StoreOneTensorForDtypeT<float>(ubDs, vregX, preg, dstRow + off);
                StoreOneTensorForDtypeT<float>(ubDb, vregDy, preg, dstRow + off);
            }
        }
    }
}

// ============================ stage2：dgamma 搬出 + 乘gamma求 sum1/sum2 + c2/c3 ============================
template <typename T, typename U>
__aicore__ inline void GroupNormGradBatchGroupFullLoad<T, U>::Stage2Process(
    const LocalTensor<float>& dsBlock, const LocalTensor<float>& dbBlock, const LocalTensor<float>& meanF32,
    const LocalTensor<float>& rstdF32, const LocalTensor<float>& gammaF32, int64_t cStart, int64_t ncStart,
    uint32_t curG)
{
    // dgamma=(ds−db·mean)·rstd：必须用原始 ds/db（先于乘 gamma）；N==1 直出 result，否则落 ws 供 stage4
    if (dgammaIsRequire) {
        if (n1Direct) {
            Stage2WriteDgammaBlock<U>(dsBlock, dbBlock, meanF32, rstdF32, dgammaOutTensorGM, cStart, curG);
        } else {
            Stage2WriteDgammaBlock<float>(dsBlock, dbBlock, meanF32, rstdF32, dgWorkspaceGM, ncStart, curG);
        }
    }
    if (!dxIsRequire) {
        return;
    }
    // ===== dx 侧：块原位乘 gamma → 跨 Cpg 求 sum1/sum2 → c2/c3 =====
    LocalTensor<float> c2Row = c2RowBuf.Get<float>();
    LocalTensor<float> c3Row = c3RowBuf.Get<float>();
    Stage2MulBlockByGamma(dsBlock, gammaF32, curG * cpgFactorAlign);
    Stage2MulBlockByGamma(dbBlock, gammaF32, curG * cpgFactorAlign);
    if (cpgFactor == 1) {
        // Cpg==1：跨 C 归约退化为恒等（每 g 仅一个 c），sum 即块本身
        ComputeC2C3Rows(dsBlock, dbBlock, meanF32, rstdF32, c2Row, c3Row, curG);
        return;
    }
    LocalTensor<float> sum1Row = sum1RowBuf.Get<float>();
    LocalTensor<float> sum2Row = sum2RowBuf.Get<float>();
    LocalTensor<float> cpgTmp = cpgReduceTmpBuf.Get<float>();
    LastReduceSum(sum1Row, dsBlock, cpgTmp, curG, cpgFactor, cpgFactorAlign);
    LastReduceSum(sum2Row, dbBlock, cpgTmp, curG, cpgFactor, cpgFactorAlign);
    ComputeC2C3Rows(sum1Row, sum2Row, meanF32, rstdF32, c2Row, c3Row, curG);
}

template <typename T, typename U>
template <typename OUT>
__aicore__ inline void GroupNormGradBatchGroupFullLoad<T, U>::Stage2WriteDgammaBlock(
    const LocalTensor<float>& dsBlock, const LocalTensor<float>& dbBlock, const LocalTensor<float>& meanF32,
    const LocalTensor<float>& rstdF32, const GlobalTensor<OUT>& outGM, int64_t gmBase, uint32_t curG)
{
    LocalTensor<OUT> outBlock = outQueueDgamma.AllocTensor<OUT>();
    __ubuf__ float* ubDs = (__ubuf__ float*)dsBlock.GetPhyAddr();
    __ubuf__ float* ubDb = (__ubuf__ float*)dbBlock.GetPhyAddr();
    __ubuf__ float* ubMean = (__ubuf__ float*)meanF32.GetPhyAddr();
    __ubuf__ float* ubRstd = (__ubuf__ float*)rstdF32.GetPhyAddr();
    __ubuf__ OUT* ubOut = (__ubuf__ OUT*)outBlock.GetPhyAddr();
    if (cpgFactor == 1) {
        // Cpg==1：ds/db/mean/rstd/输出均为 [gF] 连续向量——沿 g 尺度向量化（无 BRC、无行 loop）
        uint16_t segCnt = static_cast<uint16_t>((curG + VecLen_ - 1) / VecLen_);
        __VEC_SCOPE__
        {
            RegTensor<float> dsReg;
            RegTensor<float> dbReg;
            RegTensor<float> meanReg;
            RegTensor<float> rstdReg;
            for (uint16_t i = 0; i < segCnt; i++) {
                uint32_t remain = curG - static_cast<uint32_t>(i) * static_cast<uint32_t>(VecLen_);
                uint32_t maskCnt = remain;
                MaskReg preg = UpdateMask<float>(maskCnt);
                uint32_t off = static_cast<uint32_t>(i) * static_cast<uint32_t>(VecLen_);
                LoadAlign(dsReg, ubDs + off);
                LoadAlign(dbReg, ubDb + off);
                LoadAlign(meanReg, ubMean + off);
                LoadAlign(rstdReg, ubRstd + off);
                // dgamma=(ds-db*mean)*rstd：Neg+MulAddDst 构成 FMA（括号次序与家族逐序一致）
                Neg(dbReg, dbReg, preg);
                MulAddDst(dsReg, dbReg, meanReg, preg);
                Mul(dsReg, dsReg, rstdReg, preg);
                if constexpr (IsSameType<OUT, float>::value) {
                    StoreAlign(ubOut + off, dsReg, preg);
                } else {
                    StoreOneTensorForDtypeT<OUT>(ubOut, dsReg, preg, off);
                }
            }
        }
        outQueueDgamma.EnQue(outBlock);
        outBlock = outQueueDgamma.DeQue<OUT>();
        CopyOut(outGM[gmBase], outBlock, curG);
        outQueueDgamma.FreeTensor(outBlock);
        return;
    }
    uint16_t loopCnt = static_cast<uint16_t>((cpgFactor + VecLen_ - 1) / VecLen_);
    __VEC_SCOPE__
    {
        RegTensor<float> dsReg;
        RegTensor<float> dbReg;
        RegTensor<float> meanReg;
        RegTensor<float> rstdReg;
        for (uint16_t g = 0; g < static_cast<uint16_t>(curG); g++) {
            uint32_t gRowOff = static_cast<uint32_t>(g) * cpgFactorAlign;
            // mean/rstd 按行取单元素 BRC 广播
            LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(meanReg, ubMean + g);
            LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(rstdReg, ubRstd + g);
            for (uint16_t i = 0; i < loopCnt; i++) {
                uint32_t remain = cpgFactor - static_cast<uint32_t>(i) * static_cast<uint32_t>(VecLen_);
                uint32_t maskCnt = remain;
                MaskReg preg = UpdateMask<float>(maskCnt);
                uint32_t off = gRowOff + static_cast<uint32_t>(i) * static_cast<uint32_t>(VecLen_);
                LoadAlign(dsReg, ubDs + off);
                LoadAlign(dbReg, ubDb + off);
                Neg(dbReg, dbReg, preg);
                MulAddDst(dsReg, dbReg, meanReg, preg);
                Mul(dsReg, dsReg, rstdReg, preg);
                if constexpr (IsSameType<OUT, float>::value) {
                    StoreAlign(ubOut + off, dsReg, preg);
                } else {
                    StoreOneTensorForDtypeT<OUT>(ubOut, dsReg, preg, off);
                }
            }
        }
    }
    outQueueDgamma.EnQue(outBlock);
    outBlock = outQueueDgamma.DeQue<OUT>();
    CopyOut(outGM[gmBase], outBlock, curG, cpgFactor, cpgFactor, cpgFactorAlign);
    outQueueDgamma.FreeTensor(outBlock);
}

template <typename T, typename U>
template <typename OUT>
__aicore__ inline void GroupNormGradBatchGroupFullLoad<T, U>::Stage1WriteDbBlock(const LocalTensor<float>& dbBlock,
                                                                                 const GlobalTensor<OUT>& outGM,
                                                                                 int64_t gmBase, uint32_t curG)
{
    LocalTensor<OUT> outBlock = outQueueDb.AllocTensor<OUT>();
    __ubuf__ float* ubDb = (__ubuf__ float*)dbBlock.GetPhyAddr();
    __ubuf__ OUT* ubOut = (__ubuf__ OUT*)outBlock.GetPhyAddr();
    if (cpgFactor == 1) {
        // Cpg==1：[gF] 连续向量，沿 g 尺度向量化（raw db 即最终 dbeta）
        uint16_t segCnt = static_cast<uint16_t>((curG + VecLen_ - 1) / VecLen_);
        __VEC_SCOPE__
        {
            RegTensor<float> dbReg;
            for (uint16_t i = 0; i < segCnt; i++) {
                uint32_t remain = curG - static_cast<uint32_t>(i) * static_cast<uint32_t>(VecLen_);
                uint32_t maskCnt = remain;
                MaskReg preg = UpdateMask<float>(maskCnt);
                uint32_t off = static_cast<uint32_t>(i) * static_cast<uint32_t>(VecLen_);
                LoadAlign(dbReg, ubDb + off);
                if constexpr (IsSameType<OUT, float>::value) {
                    StoreAlign(ubOut + off, dbReg, preg);
                } else {
                    StoreOneTensorForDtypeT<OUT>(ubOut, dbReg, preg, off);
                }
            }
        }
        outQueueDb.EnQue(outBlock);
        outBlock = outQueueDb.DeQue<OUT>();
        CopyOut(outGM[gmBase], outBlock, curG);
        outQueueDb.FreeTensor(outBlock);
        return;
    }
    // Cpg>1：块内 [curG,Cpg] 区域逐段搬（padding 不被读出）
    uint16_t loopCnt = static_cast<uint16_t>((cpgFactor + VecLen_ - 1) / VecLen_);
    __VEC_SCOPE__
    {
        RegTensor<float> dbReg;
        for (uint16_t g = 0; g < static_cast<uint16_t>(curG); g++) {
            uint32_t gRowOff = static_cast<uint32_t>(g) * cpgFactorAlign;
            for (uint16_t i = 0; i < loopCnt; i++) {
                uint32_t remain = cpgFactor - static_cast<uint32_t>(i) * static_cast<uint32_t>(VecLen_);
                uint32_t maskCnt = remain;
                MaskReg preg = UpdateMask<float>(maskCnt);
                uint32_t off = gRowOff + static_cast<uint32_t>(i) * static_cast<uint32_t>(VecLen_);
                LoadAlign(dbReg, ubDb + off);
                if constexpr (IsSameType<OUT, float>::value) {
                    StoreAlign(ubOut + off, dbReg, preg);
                } else {
                    StoreOneTensorForDtypeT<OUT>(ubOut, dbReg, preg, off);
                }
            }
        }
    }
    outQueueDb.EnQue(outBlock);
    outBlock = outQueueDb.DeQue<OUT>();
    CopyOut(outGM[gmBase], outBlock, curG, cpgFactor, cpgFactor, cpgFactorAlign);
    outQueueDb.FreeTensor(outBlock);
}

template <typename T, typename U>
__aicore__ inline void GroupNormGradBatchGroupFullLoad<T, U>::Stage2MulBlockByGamma(const LocalTensor<float>& block,
                                                                                    const LocalTensor<float>& gammaF32,
                                                                                    uint32_t elems)
{
    __ubuf__ float* ubBlock = (__ubuf__ float*)block.GetPhyAddr();
    __ubuf__ float* ubGamma = (__ubuf__ float*)gammaF32.GetPhyAddr();
    uint16_t segCnt = static_cast<uint16_t>((elems + VecLen_ - 1) / VecLen_);
    __VEC_SCOPE__
    {
        RegTensor<float> vregBlock;
        RegTensor<float> vregGamma;
        for (uint16_t i = 0; i < segCnt; i++) {
            uint32_t remain = elems - static_cast<uint32_t>(i) * static_cast<uint32_t>(VecLen_);
            uint32_t maskCnt = remain;
            MaskReg preg = UpdateMask<float>(maskCnt);
            uint32_t off = static_cast<uint32_t>(i) * static_cast<uint32_t>(VecLen_);
            LoadAlign(vregBlock, ubBlock + off);
            LoadAlign(vregGamma, ubGamma + off);
            Mul(vregBlock, vregBlock, vregGamma, preg);
            StoreAlign(ubBlock + off, vregBlock, preg);
        }
    }
}

template <typename T, typename U>
__aicore__ inline void GroupNormGradBatchGroupFullLoad<T, U>::ComputeC2C3Rows(
    const LocalTensor<float>& sum1Res, const LocalTensor<float>& sum2Res, const LocalTensor<float>& meanF32,
    const LocalTensor<float>& rstdF32, const LocalTensor<float>& c2Res, const LocalTensor<float>& c3Res,
    uint32_t ngCount)
{
    __ubuf__ float* ubSum1 = (__ubuf__ float*)sum1Res.GetPhyAddr();
    __ubuf__ float* ubSum2 = (__ubuf__ float*)sum2Res.GetPhyAddr();
    __ubuf__ float* ubMean = (__ubuf__ float*)meanF32.GetPhyAddr();
    __ubuf__ float* ubRstd = (__ubuf__ float*)rstdF32.GetPhyAddr();
    __ubuf__ float* ubC2 = (__ubuf__ float*)c2Res.GetPhyAddr();
    __ubuf__ float* ubC3 = (__ubuf__ float*)c3Res.GetPhyAddr();
    float s = sInv;
    uint16_t loopCnt = static_cast<uint16_t>((ngCount + VecLen_ - 1) / VecLen_);
    __VEC_SCOPE__
    {
        RegTensor<float> vSum1;
        RegTensor<float> vSum2;
        RegTensor<float> vMean;
        RegTensor<float> vRstd;
        RegTensor<float> vC2;
        RegTensor<float> vT;
        RegTensor<float> vU;
        for (uint16_t i = 0; i < loopCnt; i++) {
            uint32_t remain = ngCount - static_cast<uint32_t>(i) * static_cast<uint32_t>(VecLen_);
            uint32_t maskCnt = remain;
            MaskReg preg = UpdateMask<float>(maskCnt);
            uint32_t off = static_cast<uint32_t>(i) * static_cast<uint32_t>(VecLen_);
            LoadAlign(vSum1, ubSum1 + off);
            LoadAlign(vSum2, ubSum2 + off);
            LoadAlign(vMean, ubMean + off);
            LoadAlign(vRstd, ubRstd + off);
            // c2 = (sum2*mean + (0 - sum1)) * rstd * rstd * rstd * sInv
            Neg(vC2, vSum1, preg);              // vC2 = 0 - sum1
            MulAddDst(vC2, vSum2, vMean, preg); // vC2 = sum2*mean + vC2（FMA）
            Mul(vC2, vC2, vRstd, preg);
            Mul(vC2, vC2, vRstd, preg);
            Mul(vC2, vC2, vRstd, preg);
            Muls(vC2, vC2, s, preg);
            StoreAlign(ubC2 + off, vC2, preg);
            // c3 = (0 - c2)*mean + (0 - sum2*rstd*sInv)
            Neg(vT, vC2, preg);             // vT = 0 - c2
            Mul(vU, vSum2, vRstd, preg);    // vU = sum2*rstd
            Muls(vU, vU, s, preg);          // vU = sum2*rstd*sInv
            Neg(vU, vU, preg);              // vU = 0 - (sum2*rstd*sInv)
            MulAddDst(vU, vT, vMean, preg); // vU = vT*mean + vU（FMA）
            StoreAlign(ubC3 + off, vU, preg);
        }
    }
}

// other（hw>1）的 dx 计算分派：Cpg==1 逐行（行=g）向量化；Cpg>1 逐 g 逐 c（gamma 单数 BRC）；
// 两者的 g 循环都在各自 VF 内，本层只做分派
template <typename T, typename U>
__aicore__ inline void GroupNormGradBatchGroupFullLoad<T, U>::Stage3DxHwMultiVF(
    const LocalTensor<T>& dyTile, const LocalTensor<T>& xTile, const LocalTensor<T>& dxTen,
    const LocalTensor<float>& gammaF32, const LocalTensor<float>& rstdF32, uint32_t curG, uint32_t rows)
{
    if (cpgFactor == 1) {
        Stage3DxRowsC1VF(dyTile, xTile, dxTen, gammaF32, rstdF32, rows);
        return;
    }
    Stage3DxPerCVF(dyTile, xTile, dxTen, gammaF32, rstdF32, curG);
}

// ============================ stage3：dx 计算与搬出 ============================
template <typename T, typename U>
__aicore__ inline void GroupNormGradBatchGroupFullLoad<T, U>::Stage3Process(
    const LocalTensor<T>& dyTile, const LocalTensor<T>& xTile, const LocalTensor<float>& gammaF32,
    const LocalTensor<float>& rstdF32, uint32_t curG, uint32_t rows, int64_t ncStart)
{
    if (!dxIsRequire) {
        return;
    }
    LocalTensor<T> dxTen = outQueueDx.AllocTensor<T>();
    int64_t gmBase = ncStart * HxW; // 本块 dx 的 GM 元素基址
    if (HxW == 1 && cpgFactor == 1) {
        // hw==1 && cpg==1：[gF] 扁平无 pad、无 BRC → 一维直搬
        Stage3Hw1FlatDxVF(dyTile, xTile, dxTen, gammaF32, rstdF32, curG);
        outQueueDx.EnQue(dxTen);
        dxTen = outQueueDx.DeQue<T>();
        CopyOut(dxOutTensorGM[gmBase], dxTen, curG);
    } else if (HxW == 1) {
        // 仅 hw==1：[g,cpgAlign] 逐 g 行（rstd/c2/c3 按 g 单数 BRC）→ GM [g,cpg] 按行收回
        Stage3Hw1RowDxVF(dyTile, xTile, dxTen, gammaF32, rstdF32, curG);
        outQueueDx.EnQue(dxTen);
        dxTen = outQueueDx.DeQue<T>();
        CopyOut(dxOutTensorGM[gmBase], dxTen, curG, cpgFactor, cpgFactor, cpgFactorAlign);
    } else {
        // other（hw>1）：tile [g,cpg,hwAlign]，内部按 Cpg==1 / Cpg>1 再分 → 2D 按行搬出
        Stage3DxHwMultiVF(dyTile, xTile, dxTen, gammaF32, rstdF32, curG, rows);
        outQueueDx.EnQue(dxTen);
        dxTen = outQueueDx.DeQue<T>();
        CopyOut(dxOutTensorGM[gmBase], dxTen, rows, hwFactor, hwFactor, hwFactorAlign);
    }
    outQueueDx.FreeTensor(dxTen);
}

// HW==1 且 Cpg==1：整段 [gF] flat，rstd/c2/c3/gamma 均为扁平向量（向量装载替代逐 g BRC）
template <typename T, typename U>
__aicore__ inline void GroupNormGradBatchGroupFullLoad<T, U>::Stage3Hw1FlatDxVF(
    const LocalTensor<T>& dyTile, const LocalTensor<T>& xTile, const LocalTensor<T>& dxTen,
    const LocalTensor<float>& gammaF32, const LocalTensor<float>& rstdF32, uint32_t curG)
{
    __ubuf__ T* ubDy = (__ubuf__ T*)dyTile.GetPhyAddr();
    __ubuf__ T* ubX = (__ubuf__ T*)xTile.GetPhyAddr();
    __ubuf__ T* ubDx = (__ubuf__ T*)dxTen.GetPhyAddr();
    __ubuf__ float* ubGamma = (__ubuf__ float*)gammaF32.GetPhyAddr();
    __ubuf__ float* ubRstd = (__ubuf__ float*)rstdF32.GetPhyAddr();
    __ubuf__ float* ubC2 = (__ubuf__ float*)c2RowBuf.Get<float>().GetPhyAddr();
    __ubuf__ float* ubC3 = (__ubuf__ float*)c3RowBuf.Get<float>().GetPhyAddr();
    uint16_t segCnt = static_cast<uint16_t>((curG + VecLen_ - 1) / VecLen_);
    __VEC_SCOPE__
    {
        RegTensor<float> vregX;
        RegTensor<float> vregDy;
        RegTensor<float> rstdReg;
        RegTensor<float> c2Reg;
        RegTensor<float> c3Reg;
        RegTensor<float> gammaReg;
        RegTensor<float> rstdGammaReg;
        for (uint16_t i = 0; i < segCnt; i++) {
            uint32_t remain = curG - static_cast<uint32_t>(i) * static_cast<uint32_t>(VecLen_);
            uint32_t maskCnt = remain;
            MaskReg preg = UpdateMask<float>(maskCnt);
            uint32_t off = static_cast<uint32_t>(i) * static_cast<uint32_t>(VecLen_);
            LoadOneTensorForDtypeT<T>(ubDy, vregDy, preg, off);
            LoadOneTensorForDtypeT<T>(ubX, vregX, preg, off);
            LoadOneTensorForDtypeT<float>(ubRstd, rstdReg, preg, off);
            LoadOneTensorForDtypeT<float>(ubC2, c2Reg, preg, off);
            LoadOneTensorForDtypeT<float>(ubC3, c3Reg, preg, off);
            LoadOneTensorForDtypeT<float>(ubGamma, gammaReg, preg, off);
            // dx = x*c2 + dy*(rstd*gamma) + c3（Mul+MulAddDst+Add，与逐元素路径逐序一致）
            Mul(rstdGammaReg, gammaReg, rstdReg, preg);
            Mul(vregX, vregX, c2Reg, preg);
            MulAddDst(vregX, vregDy, rstdGammaReg, preg);
            Add(vregX, vregX, c3Reg, preg);
            StoreOneTensorForDtypeT<T>(ubDx, vregX, preg, off);
        }
    }
}

// HW==1 且 Cpg>1（行距 32B 整倍）：g 循环收在 VF 内，逐 g 行把 Cpg 切 VL，gamma 块行 pitch 对齐
template <typename T, typename U>
__aicore__ inline void GroupNormGradBatchGroupFullLoad<T, U>::Stage3Hw1RowDxVF(
    const LocalTensor<T>& dyTile, const LocalTensor<T>& xTile, const LocalTensor<T>& dxTen,
    const LocalTensor<float>& gammaF32, const LocalTensor<float>& rstdF32, uint32_t curG)
{
    __ubuf__ T* ubDy = (__ubuf__ T*)dyTile.GetPhyAddr();
    __ubuf__ T* ubX = (__ubuf__ T*)xTile.GetPhyAddr();
    __ubuf__ T* ubDx = (__ubuf__ T*)dxTen.GetPhyAddr();
    __ubuf__ float* ubGamma = (__ubuf__ float*)gammaF32.GetPhyAddr();
    __ubuf__ float* ubRstd = (__ubuf__ float*)rstdF32.GetPhyAddr();
    __ubuf__ float* ubC2 = (__ubuf__ float*)c2RowBuf.Get<float>().GetPhyAddr();
    __ubuf__ float* ubC3 = (__ubuf__ float*)c3RowBuf.Get<float>().GetPhyAddr();
    uint16_t segCnt = static_cast<uint16_t>((cpgFactor + VecLen_ - 1) / VecLen_);
    __VEC_SCOPE__
    {
        RegTensor<float> vregX;
        RegTensor<float> vregDy;
        RegTensor<float> rstdReg;
        RegTensor<float> c2Reg;
        RegTensor<float> c3Reg;
        RegTensor<float> gammaReg;
        RegTensor<float> rstdGammaReg;
        MaskReg pregAll = CreateMask<float, MaskPattern::ALL>();
        for (uint16_t g = 0; g < static_cast<uint16_t>(curG); g++) {
            uint32_t rowOff = static_cast<uint32_t>(g) * cpgFactorAlign;
            __ubuf__ T* rowDy = ubDy + rowOff;
            __ubuf__ T* rowX = ubX + rowOff;
            __ubuf__ T* rowDx = ubDx + rowOff;
            __ubuf__ float* rowGamma = ubGamma + rowOff; // gamma 块行 pitch 恒对齐
            // rstd/c2/c3 按 g 单数 BRC 到 VL（组内单元素广播，本行各 VL 共用）
            LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(rstdReg, ubRstd + g);
            LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(c2Reg, ubC2 + g);
            LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(c3Reg, ubC3 + g);
            for (uint16_t i = 0; i < segCnt; i++) {
                uint32_t remain = cpgFactor - static_cast<uint32_t>(i) * static_cast<uint32_t>(VecLen_);
                uint32_t maskCnt = remain;
                MaskReg preg = UpdateMask<float>(maskCnt);
                uint32_t off = static_cast<uint32_t>(i) * static_cast<uint32_t>(VecLen_);
                LoadOneTensorForDtypeT<T>(rowDy, vregDy, preg, off);
                LoadOneTensorForDtypeT<T>(rowX, vregX, preg, off);
                LoadAlign(gammaReg, rowGamma + off);
                Mul(rstdGammaReg, gammaReg, rstdReg, pregAll);
                Mul(vregX, vregX, c2Reg, preg);
                MulAddDst(vregX, vregDy, rstdGammaReg, preg);
                Add(vregX, vregX, c3Reg, preg);
                StoreOneTensorForDtypeT<T>(rowDx, vregX, preg, off);
            }
        }
    }
}

// HW>1 且 Cpg==1 行向量化：每行一个 g（行 r 对应 g 序号 r），rstd/c2/c3/gamma 单数 BRC 后 HW 向量化
template <typename T, typename U>
__aicore__ inline void GroupNormGradBatchGroupFullLoad<T, U>::Stage3DxRowsC1VF(
    const LocalTensor<T>& dyTile, const LocalTensor<T>& xTile, const LocalTensor<T>& dxTen,
    const LocalTensor<float>& gammaF32, const LocalTensor<float>& rstdF32, uint32_t curG)
{
    __ubuf__ T* ubDy = (__ubuf__ T*)dyTile.GetPhyAddr();
    __ubuf__ T* ubX = (__ubuf__ T*)xTile.GetPhyAddr();
    __ubuf__ T* ubDx = (__ubuf__ T*)dxTen.GetPhyAddr();
    __ubuf__ float* ubGamma = (__ubuf__ float*)gammaF32.GetPhyAddr();
    __ubuf__ float* ubRstd = (__ubuf__ float*)rstdF32.GetPhyAddr();
    __ubuf__ float* ubC2 = (__ubuf__ float*)c2RowBuf.Get<float>().GetPhyAddr();
    __ubuf__ float* ubC3 = (__ubuf__ float*)c3RowBuf.Get<float>().GetPhyAddr();
    uint32_t hw = static_cast<uint32_t>(HxW);
    uint32_t hwAlign = hwFactorAlign;
    uint16_t hwSegCnt = static_cast<uint16_t>((hw + VecLen_ - 1) / VecLen_);
    __VEC_SCOPE__
    {
        RegTensor<float> vregX;
        RegTensor<float> vregDy;
        RegTensor<float> rstdReg;
        RegTensor<float> c2Reg;
        RegTensor<float> c3Reg;
        RegTensor<float> gammaReg;
        RegTensor<float> rstdGammaReg;
        MaskReg pregAll = CreateMask<float, MaskPattern::ALL>();
        for (uint16_t r = 0; r < static_cast<uint16_t>(curG); r++) {
            uint32_t rowOff = static_cast<uint32_t>(r) * hwAlign;
            LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(rstdReg, ubRstd + r);
            LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(c2Reg, ubC2 + r);
            LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(c3Reg, ubC3 + r);
            LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(gammaReg, ubGamma + r);
            Mul(rstdGammaReg, gammaReg, rstdReg, pregAll);
            for (uint16_t i = 0; i < hwSegCnt; i++) {
                uint32_t remain = hw - static_cast<uint32_t>(i) * static_cast<uint32_t>(VecLen_);
                uint32_t maskCnt = remain;
                MaskReg preg = UpdateMask<float>(maskCnt);
                uint32_t off = static_cast<uint32_t>(i) * static_cast<uint32_t>(VecLen_);
                LoadOneTensorForDtypeT<T>(ubDy + rowOff, vregDy, preg, off);
                LoadOneTensorForDtypeT<T>(ubX + rowOff, vregX, preg, off);
                Mul(vregX, vregX, c2Reg, preg);
                MulAddDst(vregX, vregDy, rstdGammaReg, preg);
                Add(vregX, vregX, c3Reg, preg);
                StoreOneTensorForDtypeT<T>(ubDx + rowOff, vregX, preg, off);
            }
        }
    }
}

// HW>1 且 Cpg>1 通用 per-c：g 循环收在 VF 内；每 g 把 rstd/c2/c3 单数 BRC，for cpg 逐 c（gamma
// 单数 BRC 乘出该 c 的 rstd*gamma），for HW 单次一个 VL（对齐域原语）
template <typename T, typename U>
__aicore__ inline void GroupNormGradBatchGroupFullLoad<T, U>::Stage3DxPerCVF(
    const LocalTensor<T>& dyTile, const LocalTensor<T>& xTile, const LocalTensor<T>& dxTen,
    const LocalTensor<float>& gammaF32, const LocalTensor<float>& rstdF32, uint32_t curG)
{
    __ubuf__ T* ubDy = (__ubuf__ T*)dyTile.GetPhyAddr();
    __ubuf__ T* ubX = (__ubuf__ T*)xTile.GetPhyAddr();
    __ubuf__ T* ubDx = (__ubuf__ T*)dxTen.GetPhyAddr();
    __ubuf__ float* ubGamma = (__ubuf__ float*)gammaF32.GetPhyAddr();
    __ubuf__ float* ubRstd = (__ubuf__ float*)rstdF32.GetPhyAddr();
    __ubuf__ float* ubC2 = (__ubuf__ float*)c2RowBuf.Get<float>().GetPhyAddr();
    __ubuf__ float* ubC3 = (__ubuf__ float*)c3RowBuf.Get<float>().GetPhyAddr();
    uint32_t hw = static_cast<uint32_t>(HxW);
    uint32_t hwAlign = hwFactorAlign;
    uint16_t loopCnt = static_cast<uint16_t>((hw + VecLen_ - 1) / VecLen_);
    __VEC_SCOPE__
    {
        RegTensor<float> vregX;
        RegTensor<float> vregDy;
        RegTensor<float> rstdReg;
        RegTensor<float> c2Reg;
        RegTensor<float> c3Reg;
        RegTensor<float> gammaReg;
        RegTensor<float> rstdGammaReg;
        MaskReg pregAll = CreateMask<float, MaskPattern::ALL>();
        for (uint16_t g = 0; g < static_cast<uint16_t>(curG); g++) {
            uint32_t gSrcOff = static_cast<uint32_t>(g) * cpgFactor * hwAlign;
            uint32_t gRowOff = static_cast<uint32_t>(g) * cpgFactorAlign;
            __ubuf__ T* gDy = ubDy + gSrcOff;
            __ubuf__ T* gX = ubX + gSrcOff;
            __ubuf__ T* gDx = ubDx + gSrcOff;
            __ubuf__ float* gGamma = ubGamma + gRowOff;
            // rstd/c2/c3 搬入一个数 BRC 到 VL（组内单元素广播，本 g 的各 c 共用）
            LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(rstdReg, ubRstd + g);
            LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(c2Reg, ubC2 + g);
            LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(c3Reg, ubC3 + g);
            for (uint16_t c = 0; c < static_cast<uint16_t>(cpgFactor); c++) {
                // gamma 搬入一个数 BRC 到 VL；乘出该 c 的 rstd*gamma（行内各 VL 共用）
                LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(gammaReg, gGamma + c);
                Mul(rstdGammaReg, gammaReg, rstdReg, pregAll);
                uint32_t rowOff = static_cast<uint32_t>(c) * hwAlign;
                __ubuf__ T* rowDy = gDy + rowOff;
                __ubuf__ T* rowX = gX + rowOff;
                __ubuf__ T* rowDx = gDx + rowOff;
                for (uint16_t i = 0; i < loopCnt; i++) {
                    uint32_t remain = hw - static_cast<uint32_t>(i) * static_cast<uint32_t>(VecLen_);
                    uint32_t maskCnt = remain;
                    MaskReg preg = UpdateMask<float>(maskCnt);
                    uint32_t off = static_cast<uint32_t>(i) * static_cast<uint32_t>(VecLen_);
                    LoadOneTensorForDtypeT<T>(rowDy, vregDy, preg, off);
                    LoadOneTensorForDtypeT<T>(rowX, vregX, preg, off);
                    Mul(vregX, vregX, c2Reg, preg);
                    MulAddDst(vregX, vregDy, rstdGammaReg, preg); // vregX = vregDy*(rstd*gamma) + vregX
                    Add(vregX, vregX, c3Reg, preg);
                    StoreOneTensorForDtypeT<T>(rowDx, vregX, preg, off);
                }
            }
        }
    }
}

} // namespace GroupNormGrad
#endif // GROUP_NORM_GRAD_G_FULL_LOAD_PERF_H
