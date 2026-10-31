/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * the CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file group_norm_grad_g_full_load_perf.h
 * \brief gFullLoadPerf模板kernel（FuseStage123架构，tilingKey 641~645；g_full_load性能版：G方向批量整载——每块gFactor组的gamma/mean/rstd整批搬入，块内一遍融合完成全部计算）：整体样式对齐
 * bigNG（BigNGRecomputeCpergHW），将其stage1~stage3融合为单loop（FuseStage），stage4复用
 * group_norm_grad_ra_reduce_common公共件做NC reduce。
 * FuseStage（NGLoop分核：N×G/GFactor个[GFactor]组数据块均分各核，块序号取余/取商定位g/n，
 * 单块一遍完成全部计算，块间无跨核依赖，全程无SyncAll）：
 *   stage1部分：for gFactor单次取1个g——搬入(Cpg,HW)尺寸dy/x（组内连续tile，行pitch=
 *           HwAlign行首32B对齐，双buffer流水）→物化ds=x*dy、db=dy到fp32 tile →单个VF
 *           完成行AR reduce（LastReduceSum的Reduce<SUM>）得到Cpg大小 →写入ds/db块[gi]行
 *           （UB驻留不落GM）
 *   批级搬入：gamma[curG,Cpg]（GM行距CPerG、UB行距CpgAlignBlock）逐行cast到fp32块；
 *           mean/rstd整行搬入（ngOffset起curG个）落fp32行
 *   stage2部分：dgamma中间量=(ds−db*mean)*rstd与db块搬出到GM（wsDg/wsDb，供stage4；用原始
 *           ds/db计算，先于乘gamma）；之后ds/db块原位乘gamma，行AR reduce得sum1/sum2[curG]，
 *           结合mean/rstd行vector计算c2/c3[curG]（UB驻留不落GM）
 *   stage3部分：for gFactor单次取1个g——再搬入dy/x，rstd/c2/c3搬入一个数brc到VL，for cpg
 *           单次一个cpg（gamma搬入一个数brc到VL，乘出该c的rstd*gamma），for HW单次一个VL：
 *           dx=x*c2+dy*(rstd*gamma)+c3逐元素计算，dx tile搬出到GM
 * stage4：NC reduce成C（dgamma/dbeta，复用NlaseReduce公共件，mode1/mode2对主kernel不可见）。
 * 相比bigNG削减的循环层级与同步：无stage间SyncAll（仅FuseStage→stage4一道，全核参与）、
 * 无NC/Cpg/HW二分折叠树（门限内Cpg/HW<=8整块直取）、无wsDs与c2/c3的GM往返（ds/sum1/sum2/
 * c2/c3全程UB驻留）、gamma/mean/rstd仅读一遍（bigNG为stage2/stage3两遍）。dy/x读两遍
 * （stage1/stage3部分各一遍，与bigNG重计算样式一致）。
 * 数值公式与g_full_load/bigNG家族逐序对齐：
 *   sum1=Σ_c γ[c]·Σ_hw x·dy、sum2=Σ_c γ[c]·Σ_hw dy（raw x形式，均值项在c2/c3内校正）
 *   c2=(m·sum2−sum1)·r³·sInv、c3=−m·c2−r·sInv·sum2
 *   dx=r·γ·dy+c2·x+c3、dgamma=(ds−db·m)·r、db=Σ_hw dy
 * 累加语义（精度硬要求）：组内一切累加走LastReduceSum的Reduce<SUM>跨lane二分树（bigNG
 * stage1/stage2同款AR reduce，家族lngv3同构），禁用顺序长链累加。
 * 承接门限（2026-10-30晚扩域拍板：全sweep域测量）：CPerG<=128且HxW<=128（两轴各自判定）
 * 且NG<=2M且max(CPerG,HxW)<=2VL（LastReduceSum行AR reduce走SmallR路径），其余shape回落
 * bigNG(120)/mix(200)，不影响既有路由。per-g (Cpg,HW) tile按Cpg方向分块（fusedCpgChunk行/块，
 * tiling按UB预算下发），大shape下tile不超UB。requires开关全组合支持（dbeta-only跳过mean/rstd/
 * gamma与sum1/sum2/c2/c3/dx部分；全false整核空转）。
 * workspace布局（float元素）：wsDb[NC] | wsDg[NC]（stage4的[N][C]输入约定）。
 * 变量命名与循环结构设计（与tiling侧逐字对齐）：fusedGFactor/fusedNGLoopPerCore自tiling
 * 下发，fusedGLoopCnt/fusedGTailBlockLen/fusedNGLoopCurCore/gCurCoreFirstIdx等派生量全部在
 * Init内一次派生。
 * init为单函数设计（不参考bigNG的base+多stage拆分：FuseStage123已融合为单模块）：
 * gFullLoadPerfBase只读取一次，内部按功能分段隔开（基础量读取→FuseStage切分量与G方向派生→
 * 本核NGLoop块范围→GM tensor绑定→buffer分配），各派生行行尾注释说明用途。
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
class GroupNormGradGFullLoadPerf : public GroupNormGradBase {
public:
    __aicore__ inline GroupNormGradGFullLoadPerf() : GroupNormGradBase(){};
    __aicore__ inline ~GroupNormGradGFullLoadPerf() {};

    __aicore__ inline void Init(GM_ADDR dy, GM_ADDR mean, GM_ADDR rstd, GM_ADDR x, GM_ADDR gamma, GM_ADDR dx,
                                GM_ADDR dgamma, GM_ADDR dbeta, GM_ADDR workspace, GM_ADDR tilingData, TPipe* pipeIn);
    __aicore__ inline void Process();

private:
    // ==================== FuseStage：融合stage1~3（NGLoop分核） ====================
    __aicore__ inline void FuseStageProcess();
    // 单个NGLoop数据块处理：stage1部分（per-g ds/db）→批级搬入→stage2部分（dgamma/dbeta中间量
    // +sum1/sum2+c2/c3）→stage3部分（per-g dx），一遍完成
    __aicore__ inline void FuseStageComputeBlock(int64_t nIdx, int64_t gOffset, int64_t ngOffset, int64_t curG,
                                                 const LocalTensor<float>& meanF32, const LocalTensor<float>& rstdF32,
                                                 const LocalTensor<float>& sum1Row, const LocalTensor<float>& sum2Row,
                                                 const LocalTensor<float>& c2Row, const LocalTensor<float>& c3Row,
                                                 const LocalTensor<float>& reduceSumTmp);
    // per-g (Cpg,HW) dy/x tile分块搬入：组内连续tile按Cpg方向分块（cOff为组内Cpg行偏移，
    // curChunk为本块行数，块内GM行距HxW即无行间隙），行pitch=HwAlign行首32B对齐，双buffer
    // 使相邻块搬入与计算流动；stage1/stage3部分共用
    __aicore__ inline void FuseStageLoadDyXTile(int64_t nIdx, int64_t gIdx, int64_t cOff, int64_t curChunk,
                                               LocalTensor<T>& dyTile, LocalTensor<T>& xTile);
    // 主tile乘法物化：ds=x*dy、db=dy物化到fp32 tile（curChunk行；b16在寄存器内cast；不reduce，
    // reduce统一由LastReduceSum按行AR reduce完成，bigNG Stage1ComputeMainBlock样式）
    __aicore__ inline void FuseStageComputeMainTile(const LocalTensor<T>& dyTile, const LocalTensor<T>& xTile,
                                                   const LocalTensor<float>& dsTile,
                                                   const LocalTensor<float>& dbTile, int64_t curChunk);
    // mean/rstd整行搬入（ngOffset起curG个）并落到fp32行（U=fp32时CopyUB2UB过渡，U=b16时cast；
    // bigNG Stage2LoadNgRow样式）
    __aicore__ inline void FuseStageLoadNgRow(TQue<QuePosition::VECIN, 2>& inQueue, const GlobalTensor<U>& srcGM,
                                             int64_t curG, const LocalTensor<float>& f32Row);
    // gamma块[curG,Cpg]逐行cast到fp32块（U块行距CpgAlignBlock、fp32块行距CpgAlignVL；fp32时
    // CopyUB2UB过渡，b16时CastToFp32From，按行调用防越界；stage2乘gamma与stage3单数brc共用同一fp32块）
    __aicore__ inline void FuseStageCastGammaToF32(const LocalTensor<float>& gammaF32,
                                                   const LocalTensor<U>& gammaBlock, int64_t curG);
    // dgamma中间量：dgamma[g][c]=(ds[g][c]-db[g][c]*mean[g])*rstd[g]（mean/rstd按行取单元素
    // BRC广播；Neg+MulAddDst构成FMA结构，括号次序与bigNG家族逐序一致；先于乘gamma用原始
    // ds/db计算），计算写入outQue tensor后搬出GM（GM行距CPerG）
    __aicore__ inline void FuseStageComputeDgammaBlock(int64_t ncStart, const LocalTensor<float>& dsBlock,
                                                       const LocalTensor<float>& dbBlock,
                                                       const LocalTensor<float>& meanF32,
                                                       const LocalTensor<float>& rstdF32, int64_t curG);
    // db块经outQue搬出到GM（CopyUB2UB过渡到Que tensor，EnQue/DeQue管理V->MTE3同步；
    // bigNG BigNGStage1CopyOutResult样式）
    __aicore__ inline void FuseStageCopyOutDbBlock(int64_t ncStart, const LocalTensor<float>& dbBlock,
                                                   int64_t curG);
    // 数据块原位乘gamma（逐行物化乘积，reduce阶段纯求和）：block[g][:] *= gammaF32[g][:]
    // （dgamma/dbeta搬出之后执行，bigNG BigNGStage2MulBlockByGamma样式）
    __aicore__ inline void FuseStageMulBlockByGamma(const LocalTensor<float>& block,
                                                    const LocalTensor<float>& gammaF32, int64_t curG);
    // c2/c3行计算（与bigNG BigNGComputeC2C3Rows逐序一致，本模板独立持有；显式使用vector的
    // Neg+MulAddDst构成FMA结构，括号与标量版逐序一致，不得改写结合方式）：
    //   c2 = (sum2*mean + (0 - sum1)) * rstd * rstd * rstd * s
    //   c3 = (0 - c2) * mean + (0 - sum2*rstd*s)
    __aicore__ inline void FuseStageComputeC2C3Rows(const LocalTensor<float>& sum1Res,
                                                    const LocalTensor<float>& sum2Res,
                                                    const LocalTensor<float>& meanF32,
                                                    const LocalTensor<float>& rstdF32,
                                                    const LocalTensor<float>& c2Res,
                                                    const LocalTensor<float>& c3Res, const int64_t ngCount,
                                                    const float s);
    // per-g dx tile：rstd/c2/c3搬入一个数brc到VL（UB行内单元素BRC广播），for cpg分块内单次
    // 一个cpg（gamma搬入一个数brc到VL，乘出该c的rstd*gamma），for HW单次一个VL：
    //   dx = x*c2 + dy*(rstd*gamma) + c3（Mul+MulAddDst+Add，FMA结构与bigNG
    //   Stage3ComputeDxBlock/家族ComputeDxRows逐序一致）
    __aicore__ inline void FuseStageComputeDxTile(const LocalTensor<T>& dyTile, const LocalTensor<T>& xTile,
                                                  const LocalTensor<T>& dxTensor, const LocalTensor<float>& gammaF32,
                                                  const LocalTensor<float>& rstdF32, const LocalTensor<float>& c2Row,
                                                  const LocalTensor<float>& c3Row, int64_t gi, int64_t cOff,
                                                  int64_t curChunk);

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
    // FuseStage使用核数（Process派发守卫与Init内buffer分配守卫用，从base tilingdata解析）
    uint32_t fusedUsedCoreNum = 0;
    // FuseStage tiling（tiling下发）+派生
    uint32_t fusedGFactor = 0;        // G方向标准块长度（组数/块）
    uint32_t fusedNGLoopPerCore = 0;  // 主核NGLoop块数
    uint32_t fusedCpgChunk = 0;       // per-g tile的Cpg方向分块行数（tiling按UB预算下发）
    uint32_t fusedGFactorAlignBlock = 0; // G方向U行行距（mean/rstd DMA搬入行，CeilAlign(gF,16)块对齐）
    uint32_t fusedGFactorAlignVL = 0;    // G方向fp32矢量行行距（CeilAlign(gF,VecLen_)；矢量按VL跨步
                                         // 整寄存器访问不越buffer界）
    uint32_t fusedCpgAlignBlock = 0;  // Cpg方向U块行pitch（gamma DMA搬入块，CeilAlign(CPerG,16)块对齐）
    uint32_t fusedCpgAlignVL = 0;     // Cpg方向fp32块行pitch（CeilAlign(CPerG,VecLen_)；矢量按VL跨步
                                      // 整寄存器访问不越行界，VL×4B同时满足32B块对齐）
    uint32_t fusedHwAlign = 0;        // dy/x/dx tile行pitch（行首32B对齐，CeilAlign(HW,32B/T)）
    int64_t fusedGLoopCnt = 0;        // G可切分的块数量（定位G尾块）
    int64_t fusedGTailBlockLen = 0;   // G尾块大小
    int64_t fusedNGLoopCurCore = 0;   // 本核NGLoop块数
    int64_t gCurCoreFirstIdx = 0;     // 本核g方向起点块索引（=PerCore×blockIdx）
    float sInv = 1.0f;                // 1/(CPerG*HxW)（c2/c3系数）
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
    // GM：共享workspace（float元素）：wsDb[NC] | wsDg[NC]（stage4的[N][C]输入约定；
    // FuseStage块内单核完整写入，stage4读需全核落地）
    GlobalTensor<float> dbWorkspaceGM;
    GlobalTensor<float> dgWorkspaceGM;
    // buffer pool：base持有整个UB区域，FuseStage与stage4共用（stage4 Init内reset重新分配）
    NlaseReduceBufPool baseBufPool;
    NlaseReduceBufPool stageBufPool;
    // FuseStage buffer：per-g dy/x tile搬入（双buffer流水，stage1/stage3部分共用）
    TQue<QuePosition::VECIN, 2> inQueueDy;
    TQue<QuePosition::VECIN, 2> inQueueX;
    // per-g dx tile搬出（双buffer）
    TQue<QuePosition::VECOUT, 2> outQueueDx;
    // 批级搬入：mean/rstd整行（双buffer[U]）+ fp32行；gamma块（双buffer[curG,CpgAlignBlock][U]）
    TQue<QuePosition::VECIN, 2> inQueueMean;
    TQue<QuePosition::VECIN, 2> inQueueRstd;
    TQue<QuePosition::VECIN, 2> inQueueGamma;
    TBuf<TPosition::VECCALC> meanF32Buf;
    TBuf<TPosition::VECCALC> rstdF32Buf;
    TBuf<TPosition::VECCALC> gammaF32Buf;
    // 批级搬出：dgamma中间量/db块（双buffer[curG,CpgAlignVL]，fp32落wsDg/wsDb）
    TQue<QuePosition::VECOUT, 2> outQueueDgamma;
    TQue<QuePosition::VECOUT, 2> outQueueDb;
    // ds/db块（[gF,CpgAlignVL]fp32，行AR reduce结果驻留；sum1/sum2前置原位乘gamma）
    TBuf<TPosition::VECCALC> dsBlockBuf;
    TBuf<TPosition::VECCALC> dbBlockBuf;
    // per-g物化tile（[Cpg,HwAlign]fp32，stage1部分主tile物化，行AR reduce后失效）
    TBuf<TPosition::VECCALC> dsTileBuf;
    TBuf<TPosition::VECCALC> dbTileBuf;
    // sum1/sum2行 + c2/c3行（[gFAlignVL]fp32，全程UB驻留不落GM）
    TBuf<TPosition::VECCALC> sum1RowBuf;
    TBuf<TPosition::VECCALC> sum2RowBuf;
    TBuf<TPosition::VECCALC> c2RowBuf;
    TBuf<TPosition::VECCALC> c3RowBuf;
    // LastReduceSum折叠临时占位（行宽<=VL走SmallR路径不消费；置于分配末位兜底行满寄存器
    // 读的越界读取落入本scratch）
    TBuf<TPosition::VECCALC> reduceSumTmpBuf;

    constexpr static int64_t DOUBLE_BUFFER = 2;
    // G/Cpg方向blocksize对齐粒度（元素，与tiling侧FUSED_GF_ALIGN一致）：同时满足fp32(8)与
    // b16(16)的32B对齐
    constexpr static uint32_t GF_CPG_ALIGN_ELEMS = 16;
};

// ============================ 总体 ============================
// 单init设计（不参考bigNG的base+多stage拆分init）：gFullLoadPerfBase只读取一次，基础量/
// 切分派生/GM绑定/buffer分配按功能分段隔开；stage4的raReduceCommon仍由Process在SyncAll后
// 读取（公共件自管理init）
template <typename T, typename U>
__aicore__ inline void GroupNormGradGFullLoadPerf<T, U>::Init(GM_ADDR dy, GM_ADDR mean, GM_ADDR rstd, GM_ADDR x,
                                                              GM_ADDR gamma, GM_ADDR dx, GM_ADDR dgamma,
                                                              GM_ADDR dbeta, GM_ADDR workspace,
                                                              GM_ADDR tilingData, TPipe* pipeIn)
{
    ASSERT(GetBlockNum() != 0 && "block dim can not be zero!");
    pipe_ = pipeIn;
    curBlockIdx_ = GetBlockIdx();
    tilingDataAddr_ = tilingData;
    workspaceAddr_ = workspace;

    // ===== 基础量：tilingdata读取 + shape/requires派生 =====
    GET_TILING_DATA_MEMBER(GroupNormGradGFullLoadPerfTilingData, gFullLoadPerfBase, baseTd, tilingDataAddr_);
    N = baseTd.N;
    C = baseTd.C;
    G = baseTd.G;
    CPerG = C / G; // ParamsCheck保证C%G==0，不下发冗余量
    HxW = baseTd.HW;
    ubSize = static_cast<uint32_t>(baseTd.ubSize);
    dxIsRequire = (baseTd.dxIsRequire != 0);
    dgammaIsRequire = (baseTd.dgammaIsRequire != 0);
    dbetaIsRequire = (baseTd.dbetaIsRequire != 0);
    NG = N * G;              // mean/rstd的总行数（[N*G]一维）
    allEleNum = N * C * HxW; // dy/x/dx的总元素数

    // ===== FuseStage切分量下发 + G方向派生（Init内计算不下发） =====
    fusedUsedCoreNum = baseTd.fusedUsedCoreNum; // FuseStage参与核数（buffer分配与Process派发守卫）
    fusedGFactor = baseTd.fusedGFactor;         // G方向标准块长度（组数/块，tiling按UB预算下发）
    fusedNGLoopPerCore = baseTd.fusedNGLoopPerCore; // 主核NGLoop块数（尾核块数由此派生）
    fusedCpgChunk = baseTd.fusedCpgChunk;       // per-g tile的Cpg方向分块行数（tiling按UB预算下发）
    fusedGLoopCnt = CeilDiv(G, static_cast<int64_t>(fusedGFactor)); // G方向可切块数（块序号对它取余得gIdx）
    fusedGTailBlockLen = G % static_cast<int64_t>(fusedGFactor); // G尾块实际组数（0=整除无尾块）
    fusedGFactorAlignBlock = CeilAlign(fusedGFactor, GF_CPG_ALIGN_ELEMS); // U行行距：mean/rstd DMA行块对齐
    fusedGFactorAlignVL = CeilAlign(fusedGFactor, VecLen_); // fp32矢量行行距：C2C3Rows按VL跨步整寄存器读不越界
    fusedCpgAlignBlock = CeilAlign(static_cast<uint32_t>(CPerG), GF_CPG_ALIGN_ELEMS); // U块行距：gamma DMA块
    fusedCpgAlignVL = CeilAlign(static_cast<uint32_t>(CPerG), VecLen_); // fp32块行距：矢量VL跨步整寄存器读不越行界
    fusedHwAlign = CeilAlign(static_cast<uint32_t>(HxW),
                             static_cast<uint32_t>(BLOCK_BYTES / sizeof(T))); // HW方向行距：dy/x/dx tile的UB行pitch
    sInv = 1.0f / static_cast<float>(CPerG * HxW); // 1/(CPerG*HxW)：c2/c3公式的组内元素数倒数系数

    // ===== 本核NGLoop块范围（尾核承担均分余量） =====
    bool isTailCore = (curBlockIdx_ == static_cast<int32_t>(fusedUsedCoreNum - 1)); // 尾核标记
    int64_t ngLoopBlocks = N * fusedGLoopCnt; // NGLoop总块数（N*G方向的[gFactor]块数）
    fusedNGLoopCurCore = isTailCore ? ngLoopBlocks - static_cast<int64_t>(fusedNGLoopPerCore) *
                                                        (static_cast<int64_t>(fusedUsedCoreNum) - 1) :
                                     static_cast<int64_t>(fusedNGLoopPerCore); // 本核NGLoop块数
    gCurCoreFirstIdx = static_cast<int64_t>(curBlockIdx_) *
                       static_cast<int64_t>(fusedNGLoopPerCore); // 本核首个NGLoop块的全局块序号

    // ===== GM tensor绑定 =====
    dyInTensorGM.SetGlobalBuffer((__gm__ T*)dy, allEleNum);
    xInTensorGM.SetGlobalBuffer((__gm__ T*)x, allEleNum);
    dxOutTensorGM.SetGlobalBuffer((__gm__ T*)dx, allEleNum);
    meanInTensorGM.SetGlobalBuffer((__gm__ U*)mean, NG);
    rstdInTensorGM.SetGlobalBuffer((__gm__ U*)rstd, NG);
    gammaInTensorGM.SetGlobalBuffer((__gm__ U*)gamma, C);
    dgammaOutTensorGM.SetGlobalBuffer((__gm__ U*)dgamma, C);
    dbetaOutTensorGM.SetGlobalBuffer((__gm__ U*)dbeta, C);
    // workspace布局（float元素）：wsDb[NC] | wsDg[NC]
    __gm__ float* wsBase = (__gm__ float*)workspaceAddr_;
    int64_t nc = N * C;
    dbWorkspaceGM.SetGlobalBuffer(wsBase, nc);
    dgWorkspaceGM.SetGlobalBuffer(wsBase + nc, nc);

    // ===== buffer分配（base pool持有整个UB区域，供FuseStage与stage4的pool共享） =====
    pipe_->InitBufPool(baseBufPool, ubSize);
    if (curBlockIdx_ < static_cast<int32_t>(fusedUsedCoreNum)) {
        stageBufPool.Reset();
        pipe_->InitBufPool(stageBufPool, ubSize, baseBufPool);
        // per-g dy/x tile（[fusedCpgChunk,HwAlign]T，Cpg方向分块；双buffer流水；stage1/stage3
        // 部分共用同一队列）
        uint32_t tileBufSize = fusedCpgChunk * fusedHwAlign * sizeof(T);
        stageBufPool.InitBuffer(inQueueDy, DOUBLE_BUFFER, tileBufSize);
        stageBufPool.InitBuffer(inQueueX, DOUBLE_BUFFER, tileBufSize);
        if (dxIsRequire) {
            stageBufPool.InitBuffer(outQueueDx, DOUBLE_BUFFER, tileBufSize);
        }
        // mean/rstd整行（U行双buffer[gFAlignBlock]块对齐；fp32行[gFAlignVL]矢量行距；
        // dgamma或dx才消费，dbeta-only不分配）
        if (dgammaIsRequire || dxIsRequire) {
            stageBufPool.InitBuffer(inQueueMean, DOUBLE_BUFFER, fusedGFactorAlignBlock * sizeof(U));
            stageBufPool.InitBuffer(inQueueRstd, DOUBLE_BUFFER, fusedGFactorAlignBlock * sizeof(U));
            stageBufPool.InitBuffer(meanF32Buf, fusedGFactorAlignVL * sizeof(float));
            stageBufPool.InitBuffer(rstdF32Buf, fusedGFactorAlignVL * sizeof(float));
        }
        if (dxIsRequire) {
            // gamma块（U块双buffer[gF,CpgAlignBlock]）+ fp32块（[gF,CpgAlignVL]，stage2乘gamma与
            // stage3单数brc共用）
            stageBufPool.InitBuffer(inQueueGamma, DOUBLE_BUFFER,
                                    static_cast<uint32_t>(fusedGFactor) * fusedCpgAlignBlock * sizeof(U));
            stageBufPool.InitBuffer(gammaF32Buf,
                                    static_cast<uint32_t>(fusedGFactor) * fusedCpgAlignVL * sizeof(float));
            // sum1/sum2行 + c2/c3行（[gFAlignVL]fp32，全程UB驻留不落GM）
            stageBufPool.InitBuffer(sum1RowBuf, fusedGFactorAlignVL * sizeof(float));
            stageBufPool.InitBuffer(sum2RowBuf, fusedGFactorAlignVL * sizeof(float));
            stageBufPool.InitBuffer(c2RowBuf, fusedGFactorAlignVL * sizeof(float));
            stageBufPool.InitBuffer(c3RowBuf, fusedGFactorAlignVL * sizeof(float));
        }
        // dgamma中间量/db块搬出（双buffer[gF,CpgAlignVL]fp32，GM行距CPerG）
        if (dgammaIsRequire) {
            stageBufPool.InitBuffer(outQueueDgamma, DOUBLE_BUFFER,
                                    static_cast<uint32_t>(fusedGFactor) * fusedCpgAlignVL * sizeof(float));
        }
        if (dbetaIsRequire) {
            stageBufPool.InitBuffer(outQueueDb, DOUBLE_BUFFER,
                                    static_cast<uint32_t>(fusedGFactor) * fusedCpgAlignVL * sizeof(float));
        }
        // ds/db块（[gF,CpgAlignVL]fp32：行AR reduce结果驻留，sum1/sum2前原位乘gamma）
        stageBufPool.InitBuffer(dsBlockBuf,
                                static_cast<uint32_t>(fusedGFactor) * fusedCpgAlignVL * sizeof(float));
        stageBufPool.InitBuffer(dbBlockBuf,
                                static_cast<uint32_t>(fusedGFactor) * fusedCpgAlignVL * sizeof(float));
        // per-g物化tile（[fusedCpgChunk,HwAlign]fp32）
        stageBufPool.InitBuffer(dsTileBuf, fusedCpgChunk * fusedHwAlign * sizeof(float));
        stageBufPool.InitBuffer(dbTileBuf, fusedCpgChunk * fusedHwAlign * sizeof(float));
        // LastReduceSum折叠临时占位（置于分配末位，兜底tile尾行满寄存器读越界落入本scratch）
        stageBufPool.InitBuffer(reduceSumTmpBuf, static_cast<uint32_t>(VecLen_) * sizeof(float));
    }
}

template <typename T, typename U>
__aicore__ inline void GroupNormGradGFullLoadPerf<T, U>::Process()
{
    if (!dxIsRequire && !dgammaIsRequire && !dbetaIsRequire) {
        return; // requires全false（各核一致分支，无同步问题）
    }

    // FuseStage：融合stage1~3（本核NGLoop块loop；块内一遍完成，块间无跨核依赖无SyncAll；
    // blockDim按FuseStage与stage4最大核数下发，非参与核跳过）
    if (curBlockIdx_ < static_cast<int32_t>(fusedUsedCoreNum)) {
        FuseStageProcess();
    }

    // stage4：NC reduce成C（dgamma/dbeta，复用NlaseReduce公共件）
    if (!dgammaIsRequire && !dbetaIsRequire) {
        return;
    }
    // 前置屏障：FuseStage写入的wsDg/wsDb需全核落地后才能被stage4的MTE搬入读取；SyncAll需
    // 全核参与（含非FuseStage核），同时隔离FuseStage的MTE并发
    SyncAll();
    GET_TILING_DATA_MEMBER(GroupNormGradGFullLoadPerfTilingData, raReduceCommon, stage4Td, tilingDataAddr_);
    nlaseReduce_.Init(&stage4Td, pipe_, ubSize, baseBufPool);
    if (dgammaIsRequire) {
        nlaseReduce_.Process(dgWorkspaceGM, dgammaOutTensorGM);
    }
    if (dbetaIsRequire) {
        nlaseReduce_.Process(dbWorkspaceGM, dbetaOutTensorGM);
    }
}

// ============================ FuseStage：融合stage1~3（NGLoop分核） ============================
// UB切分层：本核NGLoop块loop（块序号取余/取商定位g/n），单块交给ComputeBlock一遍完成；块间串行
template <typename T, typename U>
__aicore__ inline void GroupNormGradGFullLoadPerf<T, U>::FuseStageProcess()
{
    LocalTensor<float> meanF32;
    LocalTensor<float> rstdF32;
    if (dgammaIsRequire || dxIsRequire) {
        meanF32 = meanF32Buf.Get<float>();
        rstdF32 = rstdF32Buf.Get<float>();
    }
    LocalTensor<float> sum1Row;
    LocalTensor<float> sum2Row;
    LocalTensor<float> c2Row;
    LocalTensor<float> c3Row;
    if (dxIsRequire) {
        sum1Row = sum1RowBuf.Get<float>();
        sum2Row = sum2RowBuf.Get<float>();
        c2Row = c2RowBuf.Get<float>();
        c3Row = c3RowBuf.Get<float>();
    }
    LocalTensor<float> reduceSumTmp = reduceSumTmpBuf.Get<float>();
    for (int64_t ngLoopIdx = 0; ngLoopIdx < fusedNGLoopCurCore; ngLoopIdx++) {
        int64_t ngBlockIdx = gCurCoreFirstIdx + ngLoopIdx;
        int64_t gIdx = ngBlockIdx % fusedGLoopCnt;
        int64_t nIdx = ngBlockIdx / fusedGLoopCnt;
        // G尾块：g方向最后一个分块不足GFactor时按GTailBlockLen计
        int64_t curG = (gIdx == fusedGLoopCnt - 1 && fusedGTailBlockLen != 0) ?
                           fusedGTailBlockLen :
                           static_cast<int64_t>(fusedGFactor);
        int64_t gOffset = gIdx * static_cast<int64_t>(fusedGFactor);
        int64_t ngOffset = nIdx * G + gOffset;
        FuseStageComputeBlock(nIdx, gOffset, ngOffset, curG, meanF32, rstdF32, sum1Row, sum2Row, c2Row, c3Row,
                              reduceSumTmp);
    }
}

// 单个NGLoop数据块处理：stage1部分（per-g搬入+物化+行AR reduce得ds/db块）→批级搬入（gamma/
// mean/rstd）→stage2部分（dgamma/dbeta中间量搬出GM，之后原位乘gamma行AR reduce得sum1/sum2，
// 结合mean/rstd算c2/c3）→stage3部分（per-g再搬入dy/x算dx搬出GM）
template <typename T, typename U>
__aicore__ inline void GroupNormGradGFullLoadPerf<T, U>::FuseStageComputeBlock(
    int64_t nIdx, int64_t gOffset, int64_t ngOffset, int64_t curG, const LocalTensor<float>& meanF32,
    const LocalTensor<float>& rstdF32, const LocalTensor<float>& sum1Row, const LocalTensor<float>& sum2Row,
    const LocalTensor<float>& c2Row, const LocalTensor<float>& c3Row, const LocalTensor<float>& reduceSumTmp)
{
    LocalTensor<float> dsBlock = dsBlockBuf.Get<float>();
    LocalTensor<float> dbBlock = dbBlockBuf.Get<float>();
    LocalTensor<float> dsTile = dsTileBuf.Get<float>();
    LocalTensor<float> dbTile = dbTileBuf.Get<float>();
    // ===== stage1部分：for gFactor单次取1个g——搬入(Cpg,HW)dy/x（Cpg方向分块）→物化→单个VF
    // 行AR reduce得Cpg大小 →写入ds/db块[gi]行（UB驻留） =====
    for (int64_t gi = 0; gi < curG; gi++) {
        for (int64_t cOff = 0; cOff < CPerG; cOff += fusedCpgChunk) {
            int64_t curChunk = (CPerG - cOff < static_cast<int64_t>(fusedCpgChunk)) ?
                                   CPerG - cOff :
                                   static_cast<int64_t>(fusedCpgChunk);
            LocalTensor<T> dyTile;
            LocalTensor<T> xTile;
            FuseStageLoadDyXTile(nIdx, gOffset + gi, cOff, curChunk, dyTile, xTile);
            FuseStageComputeMainTile(dyTile, xTile, dsTile, dbTile, curChunk);
            inQueueDy.FreeTensor(dyTile);
            inQueueX.FreeTensor(xTile);
            LastReduceSum(dsBlock[gi * fusedCpgAlignVL + cOff], dsTile, reduceSumTmp, curChunk, HxW, fusedHwAlign);
            LastReduceSum(dbBlock[gi * fusedCpgAlignVL + cOff], dbTile, reduceSumTmp, curChunk, HxW, fusedHwAlign);
        }
    }
    // ===== 批级搬入：gamma[curG,Cpg]（GM行距CPerG）cast到fp32块；mean/rstd整行（fp32行） =====
    int64_t cStart = gOffset * CPerG;  // gamma与wsDg/wsDb共同的组内C起点
    int64_t ncStart = nIdx * C + cStart;
    LocalTensor<float> gammaF32;
    if (dxIsRequire) {
        LocalTensor<U> gammaBlock = inQueueGamma.AllocTensor<U>();
        CopyIn(gammaBlock, gammaInTensorGM[cStart], curG, CPerG, fusedCpgAlignBlock, CPerG);
        inQueueGamma.EnQue(gammaBlock);
        gammaBlock = inQueueGamma.DeQue<U>();
        gammaF32 = gammaF32Buf.Get<float>();
        FuseStageCastGammaToF32(gammaF32, gammaBlock, curG);
        inQueueGamma.FreeTensor(gammaBlock);
    }
    if (dgammaIsRequire || dxIsRequire) {
        FuseStageLoadNgRow(inQueueMean, meanInTensorGM[ngOffset], curG, meanF32);
        FuseStageLoadNgRow(inQueueRstd, rstdInTensorGM[ngOffset], curG, rstdF32);
    }
    // ===== stage2部分：dgamma/dbeta中间量搬出GM（用原始ds/db，先于乘gamma；dbeta-only无
    // dgamma变换直接落db） =====
    if (dgammaIsRequire) {
        FuseStageComputeDgammaBlock(ncStart, dsBlock, dbBlock, meanF32, rstdF32, curG);
    }
    if (dbetaIsRequire) {
        FuseStageCopyOutDbBlock(ncStart, dbBlock, curG);
    }
    // ===== stage2~3部分：原位乘gamma →行AR reduce得sum1/sum2[curG] →c2/c3[curG]（UB驻留） =====
    if (dxIsRequire) {
        FuseStageMulBlockByGamma(dsBlock, gammaF32, curG);
        FuseStageMulBlockByGamma(dbBlock, gammaF32, curG);
        LastReduceSum(sum1Row, dsBlock, reduceSumTmp, curG, CPerG, fusedCpgAlignVL);
        LastReduceSum(sum2Row, dbBlock, reduceSumTmp, curG, CPerG, fusedCpgAlignVL);
        FuseStageComputeC2C3Rows(sum1Row, sum2Row, meanF32, rstdF32, c2Row, c3Row, curG, sInv);
        // ===== stage3部分：for gFactor单次取1个g——再搬入dy/x（Cpg方向分块），rstd/c2/c3/gamma
        // 单数brc，for HW单次一个VL逐元素算dx，dx tile分块搬出到GM =====
        for (int64_t gi = 0; gi < curG; gi++) {
            for (int64_t cOff = 0; cOff < CPerG; cOff += fusedCpgChunk) {
                int64_t curChunk = (CPerG - cOff < static_cast<int64_t>(fusedCpgChunk)) ?
                                       CPerG - cOff :
                                       static_cast<int64_t>(fusedCpgChunk);
                LocalTensor<T> dyTile;
                LocalTensor<T> xTile;
                FuseStageLoadDyXTile(nIdx, gOffset + gi, cOff, curChunk, dyTile, xTile);
                LocalTensor<T> dxTensor = outQueueDx.AllocTensor<T>();
                FuseStageComputeDxTile(dyTile, xTile, dxTensor, gammaF32, rstdF32, c2Row, c3Row, gi, cOff, curChunk);
                inQueueDy.FreeTensor(dyTile);
                inQueueX.FreeTensor(xTile);
                outQueueDx.EnQue(dxTensor);
                dxTensor = outQueueDx.DeQue<T>();
                int64_t tileBase = (nIdx * C + (gOffset + gi) * CPerG + cOff) * HxW;
                CopyOut(dxOutTensorGM[tileBase], dxTensor, curChunk, HxW, HxW, fusedHwAlign);
                outQueueDx.FreeTensor(dxTensor);
            }
        }
    }
}

// per-g (Cpg,HW) dy/x tile分块搬入：组内连续tile的[cOff,cOff+curChunk)行（GM行距HxW无行
// 间隙），行pitch=HwAlign行首32B对齐；双buffer使相邻块搬入与本块计算流动
template <typename T, typename U>
__aicore__ inline void GroupNormGradGFullLoadPerf<T, U>::FuseStageLoadDyXTile(int64_t nIdx, int64_t gIdx,
                                                                               int64_t cOff, int64_t curChunk,
                                                                               LocalTensor<T>& dyTile,
                                                                               LocalTensor<T>& xTile)
{
    int64_t tileBase = (nIdx * C + gIdx * CPerG + cOff) * HxW; // 组内Cpg×HW连续tile的块基址（T元素）
    dyTile = inQueueDy.AllocTensor<T>();
    CopyIn(dyTile, dyInTensorGM[tileBase], curChunk, HxW, fusedHwAlign, HxW);
    inQueueDy.EnQue(dyTile);
    xTile = inQueueX.AllocTensor<T>();
    CopyIn(xTile, xInTensorGM[tileBase], curChunk, HxW, fusedHwAlign, HxW);
    inQueueX.EnQue(xTile);
    dyTile = inQueueDy.DeQue<T>();
    xTile = inQueueX.DeQue<T>();
}

// 主tile乘法物化：ds=x*dy、db=dy物化到fp32 tile（b16在寄存器内cast；不reduce，reduce统一
// 由LastReduceSum按行AR reduce完成）
template <typename T, typename U>
__aicore__ inline void GroupNormGradGFullLoadPerf<T, U>::FuseStageComputeMainTile(
    const LocalTensor<T>& dyTile, const LocalTensor<T>& xTile, const LocalTensor<float>& dsTile,
    const LocalTensor<float>& dbTile, int64_t curChunk)
{
    __ubuf__ T* ubDy = (__ubuf__ T*)dyTile.GetPhyAddr();
    __ubuf__ T* ubX = (__ubuf__ T*)xTile.GetPhyAddr();
    __ubuf__ float* ubDs = (__ubuf__ float*)dsTile.GetPhyAddr();
    __ubuf__ float* ubDb = (__ubuf__ float*)dbTile.GetPhyAddr();
    uint16_t loopCnt = static_cast<uint16_t>((HxW + VecLen_ - 1) / VecLen_);
    __VEC_SCOPE__
    {
        RegTensor<float> vregX;
        RegTensor<float> vregDy;
        for (uint16_t r = 0; r < static_cast<uint16_t>(curChunk); r++) {
            __ubuf__ T* rowDy = ubDy + r * fusedHwAlign;
            __ubuf__ T* rowX = ubX + r * fusedHwAlign;
            __ubuf__ float* rowDs = ubDs + r * fusedHwAlign;
            __ubuf__ float* rowDb = ubDb + r * fusedHwAlign;
            uint32_t sreg = static_cast<uint32_t>(HxW);
            for (uint16_t i = 0; i < loopCnt; i++) {
                MaskReg preg = UpdateMask<float>(sreg);
                LoadOneTensorForDtypeT<T>(rowDy, vregDy, preg, i * VecLen_);
                LoadOneTensorForDtypeT<T>(rowX, vregX, preg, i * VecLen_);
                Mul(vregX, vregX, vregDy, preg);
                StoreAlign(rowDs + i * VecLen_, vregX, preg);
                StoreAlign(rowDb + i * VecLen_, vregDy, preg);
            }
        }
    }
}

// mean/rstd整行搬入并落到fp32行：U=fp32时CopyUB2UB过渡（CastToFp32From对fp32为空操作，直接
// 写入独立行前需经Que tensor过渡），U=b16时cast
template <typename T, typename U>
__aicore__ inline void GroupNormGradGFullLoadPerf<T, U>::FuseStageLoadNgRow(
    TQue<QuePosition::VECIN, 2>& inQueue, const GlobalTensor<U>& srcGM, int64_t curG,
    const LocalTensor<float>& f32Row)
{
    LocalTensor<U> ngRow = inQueue.AllocTensor<U>();
    CopyIn(ngRow, srcGM, curG);
    inQueue.EnQue(ngRow);
    ngRow = inQueue.DeQue<U>();
    if constexpr (IsSameType<U, float>::value) {
        CopyUB2UB(f32Row, ngRow, curG);
    } else {
        CastToFp32From(f32Row, ngRow, curG);
    }
    inQueue.FreeTensor(ngRow);
}

// gamma块[curG,Cpg]逐行cast到fp32块（fp32时CopyUB2UB过渡）；按行调用限定掩码与读取范围
template <typename T, typename U>
__aicore__ inline void GroupNormGradGFullLoadPerf<T, U>::FuseStageCastGammaToF32(
    const LocalTensor<float>& gammaF32, const LocalTensor<U>& gammaBlock, int64_t curG)
{
    for (int64_t gi = 0; gi < curG; gi++) {
        if constexpr (IsSameType<U, float>::value) {
            CopyUB2UB(gammaF32[gi * fusedCpgAlignVL], gammaBlock[gi * fusedCpgAlignBlock], CPerG);
        } else {
            CastToFp32From(gammaF32[gi * fusedCpgAlignVL], gammaBlock[gi * fusedCpgAlignBlock], CPerG);
        }
    }
}

// dgamma中间量：dgamma[g][c]=(ds[g][c]-db[g][c]*mean[g])*rstd[g]（mean/rstd按行取单元素
// BRC广播；Neg+MulAddDst构成FMA，括号次序与bigNG家族逐序一致），计算写入outQue tensor后
// 搬出GM（GM行距CPerG、UB行距CpgAlignVL）
template <typename T, typename U>
__aicore__ inline void GroupNormGradGFullLoadPerf<T, U>::FuseStageComputeDgammaBlock(
    int64_t ncStart, const LocalTensor<float>& dsBlock, const LocalTensor<float>& dbBlock,
    const LocalTensor<float>& meanF32, const LocalTensor<float>& rstdF32, int64_t curG)
{
    LocalTensor<float> dgammaBlock = outQueueDgamma.AllocTensor<float>();
    __ubuf__ float* ubDs = (__ubuf__ float*)dsBlock.GetPhyAddr();
    __ubuf__ float* ubDb = (__ubuf__ float*)dbBlock.GetPhyAddr();
    __ubuf__ float* ubMean = (__ubuf__ float*)meanF32.GetPhyAddr();
    __ubuf__ float* ubRstd = (__ubuf__ float*)rstdF32.GetPhyAddr();
    __ubuf__ float* ubDgamma = (__ubuf__ float*)dgammaBlock.GetPhyAddr();
    uint16_t loopCnt = static_cast<uint16_t>((CPerG + VecLen_ - 1) / VecLen_);
    __VEC_SCOPE__
    {
        RegTensor<float> dsReg;
        RegTensor<float> dbReg;
        RegTensor<float> meanReg;
        RegTensor<float> rstdReg;
        for (uint16_t g = 0; g < static_cast<uint16_t>(curG); g++) {
            // mean/rstd按行取单元素BRC广播（vector方式）
            LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(meanReg, ubMean + g);
            LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(rstdReg, ubRstd + g);
            uint32_t sreg = static_cast<uint32_t>(CPerG);
            for (uint16_t i = 0; i < loopCnt; i++) {
                MaskReg preg = UpdateMask<float>(sreg);
                LoadAlign(dsReg, ubDs + g * fusedCpgAlignVL + i * VecLen_);
                LoadAlign(dbReg, ubDb + g * fusedCpgAlignVL + i * VecLen_);
                // dgamma=(ds-db*mean)*rstd：Neg+MulAddDst构成FMA（括号次序与bigNG家族逐序一致）
                Neg(dbReg, dbReg, preg);                // dbReg = 0 - db
                MulAddDst(dsReg, dbReg, meanReg, preg); // dsReg = (-db)*mean + ds = ds - db*mean
                Mul(dsReg, dsReg, rstdReg, preg);       // dsReg = (ds - db*mean) * rstd
                StoreAlign(ubDgamma + g * fusedCpgAlignVL + i * VecLen_, dsReg, preg);
            }
        }
    }
    outQueueDgamma.EnQue(dgammaBlock);
    dgammaBlock = outQueueDgamma.DeQue<float>();
    CopyOut(dgWorkspaceGM[ncStart], dgammaBlock, curG, CPerG, CPerG, fusedCpgAlignVL);
    outQueueDgamma.FreeTensor(dgammaBlock);
}

// db块经outQue搬出到GM（CopyUB2UB过渡到Que tensor，EnQue/DeQue管理V->MTE3同步；块内
// [curG,CpgAlignVL]区域连续，行padding不被CopyOut读出）
template <typename T, typename U>
__aicore__ inline void GroupNormGradGFullLoadPerf<T, U>::FuseStageCopyOutDbBlock(int64_t ncStart,
                                                                                   const LocalTensor<float>& dbBlock,
                                                                                   int64_t curG)
{
    LocalTensor<float> dbOut = outQueueDb.AllocTensor<float>();
    CopyUB2UB(dbOut, dbBlock, curG * fusedCpgAlignVL);
    outQueueDb.EnQue(dbOut);
    dbOut = outQueueDb.DeQue<float>();
    CopyOut(dbWorkspaceGM[ncStart], dbOut, curG, CPerG, CPerG, fusedCpgAlignVL);
    outQueueDb.FreeTensor(dbOut);
}

// 数据块原位乘gamma（逐行物化乘积，reduce阶段纯求和）：block[g][:] *= gammaF32[g][:]
template <typename T, typename U>
__aicore__ inline void GroupNormGradGFullLoadPerf<T, U>::FuseStageMulBlockByGamma(const LocalTensor<float>& block,
                                                                                    const LocalTensor<float>& gammaF32,
                                                                                    int64_t curG)
{
    __ubuf__ float* ubBlock = (__ubuf__ float*)block.GetPhyAddr();
    __ubuf__ float* ubGamma = (__ubuf__ float*)gammaF32.GetPhyAddr();
    uint16_t loopCnt = static_cast<uint16_t>((CPerG + VecLen_ - 1) / VecLen_);
    __VEC_SCOPE__
    {
        RegTensor<float> vReg;
        RegTensor<float> gammaReg;
        for (uint16_t g = 0; g < static_cast<uint16_t>(curG); g++) {
            uint32_t sreg = static_cast<uint32_t>(CPerG);
            for (uint16_t i = 0; i < loopCnt; i++) {
                MaskReg preg = UpdateMask<float>(sreg);
                LoadAlign(vReg, ubBlock + g * fusedCpgAlignVL + i * VecLen_);
                LoadAlign(gammaReg, ubGamma + g * fusedCpgAlignVL + i * VecLen_);
                Mul(vReg, vReg, gammaReg, preg);
                StoreAlign(ubBlock + g * fusedCpgAlignVL + i * VecLen_, vReg, preg);
            }
        }
    }
}

// c2/c3行计算（与bigNG BigNGComputeC2C3Rows逐序一致，本模板独立持有；显式使用vector的
// Neg+MulAddDst构成FMA结构，括号与标量版逐序一致，不得改写结合方式）：
//   c2 = (sum2*mean + (0 - sum1)) * rstd * rstd * rstd * s
//   c3 = (0 - c2) * mean + (0 - sum2*rstd*s)
template <typename T, typename U>
__aicore__ inline void GroupNormGradGFullLoadPerf<T, U>::FuseStageComputeC2C3Rows(
    const LocalTensor<float>& sum1Res, const LocalTensor<float>& sum2Res, const LocalTensor<float>& meanF32,
    const LocalTensor<float>& rstdF32, const LocalTensor<float>& c2Res, const LocalTensor<float>& c3Res,
    const int64_t ngCount, const float s)
{
    __ubuf__ float* ubSum1 = (__ubuf__ float*)sum1Res.GetPhyAddr();
    __ubuf__ float* ubSum2 = (__ubuf__ float*)sum2Res.GetPhyAddr();
    __ubuf__ float* ubMean = (__ubuf__ float*)meanF32.GetPhyAddr();
    __ubuf__ float* ubRstd = (__ubuf__ float*)rstdF32.GetPhyAddr();
    __ubuf__ float* ubC2 = (__ubuf__ float*)c2Res.GetPhyAddr();
    __ubuf__ float* ubC3 = (__ubuf__ float*)c3Res.GetPhyAddr();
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
        uint32_t sreg = static_cast<uint32_t>(ngCount);
        for (uint16_t i = 0; i < loopCnt; i++) {
            MaskReg preg = UpdateMask<float>(sreg);
            LoadAlign(vSum1, ubSum1 + i * VecLen_);
            LoadAlign(vSum2, ubSum2 + i * VecLen_);
            LoadAlign(vMean, ubMean + i * VecLen_);
            LoadAlign(vRstd, ubRstd + i * VecLen_);
            // c2 = (sum2*mean + (0 - sum1)) * rstd * rstd * rstd * s
            Neg(vC2, vSum1, preg);              // vC2 = 0 - sum1（vector neg）
            MulAddDst(vC2, vSum2, vMean, preg); // vC2 = sum2*mean + vC2（FMA）
            Mul(vC2, vC2, vRstd, preg);
            Mul(vC2, vC2, vRstd, preg);
            Mul(vC2, vC2, vRstd, preg);
            Muls(vC2, vC2, s, preg);
            StoreAlign(ubC2 + i * VecLen_, vC2, preg);
            // c3 = (0 - c2)*mean + (0 - sum2*rstd*s)
            Neg(vT, vC2, preg);             // vT = 0 - c2
            Mul(vU, vSum2, vRstd, preg);    // vU = sum2*rstd
            Muls(vU, vU, s, preg);          // vU = sum2*rstd*s
            Neg(vU, vU, preg);              // vU = 0 - (sum2*rstd*s)
            MulAddDst(vU, vT, vMean, preg); // vU = vT*mean + vU（FMA）
            StoreAlign(ubC3 + i * VecLen_, vU, preg);
        }
    }
}

// per-g dx tile：rstd/c2/c3搬入一个数brc到VL（UB行内单元素BRC广播），for cpg单次一个cpg
// （gamma搬入一个数brc到VL，乘出该c的rstd*gamma），for HW单次一个VL：
//   dx = x*c2 + dy*(rstd*gamma) + c3（Mul+MulAddDst+Add，FMA结构与bigNG
//   Stage3ComputeDxBlock/家族ComputeDxRows逐序一致）
template <typename T, typename U>
__aicore__ inline void GroupNormGradGFullLoadPerf<T, U>::FuseStageComputeDxTile(
    const LocalTensor<T>& dyTile, const LocalTensor<T>& xTile, const LocalTensor<T>& dxTensor,
    const LocalTensor<float>& gammaF32, const LocalTensor<float>& rstdF32, const LocalTensor<float>& c2Row,
    const LocalTensor<float>& c3Row, int64_t gi, int64_t cOff, int64_t curChunk)
{
    __ubuf__ T* ubDy = (__ubuf__ T*)dyTile.GetPhyAddr();
    __ubuf__ T* ubX = (__ubuf__ T*)xTile.GetPhyAddr();
    __ubuf__ T* ubDx = (__ubuf__ T*)dxTensor.GetPhyAddr();
    __ubuf__ float* ubGamma = (__ubuf__ float*)gammaF32.GetPhyAddr();
    __ubuf__ float* ubRstd = (__ubuf__ float*)rstdF32.GetPhyAddr();
    __ubuf__ float* ubC2 = (__ubuf__ float*)c2Row.GetPhyAddr();
    __ubuf__ float* ubC3 = (__ubuf__ float*)c3Row.GetPhyAddr();
    uint16_t loopCnt = static_cast<uint16_t>((HxW + VecLen_ - 1) / VecLen_);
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
        // rstd/c2/c3搬入一个数，brc到VL（组内单元素BRC广播，全lane有效）
        LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(rstdReg, ubRstd + gi);
        LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(c2Reg, ubC2 + gi);
        LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(c3Reg, ubC3 + gi);
        for (uint16_t c = 0; c < static_cast<uint16_t>(curChunk); c++) {
            // gamma搬入一个数，brc到VL；乘出该c的rstd*gamma（行内各VL共用，全lane有效）
            LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(gammaReg, ubGamma + gi * fusedCpgAlignVL + cOff + c);
            Mul(rstdGammaReg, gammaReg, rstdReg, pregAll);
            __ubuf__ T* rowDy = ubDy + c * fusedHwAlign;
            __ubuf__ T* rowX = ubX + c * fusedHwAlign;
            __ubuf__ T* rowDx = ubDx + c * fusedHwAlign;
            uint32_t sreg = static_cast<uint32_t>(HxW);
            for (uint16_t i = 0; i < loopCnt; i++) {
                MaskReg preg = UpdateMask<float>(sreg);
                LoadOneTensorForDtypeT<T>(rowDy, vregDy, preg, i * VecLen_);
                LoadOneTensorForDtypeT<T>(rowX, vregX, preg, i * VecLen_);
                Mul(vregX, vregX, c2Reg, preg);
                MulAddDst(vregX, vregDy, rstdGammaReg, preg); // vregX = vregDy*(rstd*gamma) + vregX
                Add(vregX, vregX, c3Reg, preg);
                StoreOneTensorForDtypeT<T>(rowDx, vregX, preg, i * VecLen_);
            }
        }
    }
}
} // namespace GroupNormGrad
#endif // GROUP_NORM_GRAD_G_FULL_LOAD_PERF_H
