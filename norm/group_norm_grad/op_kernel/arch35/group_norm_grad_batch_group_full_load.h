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
 * \file group_norm_grad_batch_group_full_load.h
 * \brief BatchGroupFullLoad模板kernel（原gFullLoadPerf，2026-11-04按模板定位更名；FuseStage123架构，tilingKey 641~645；批全载：G方向批量整载——每块gFactor组的gamma/mean/rstd整批搬入，块内一遍融合完成全部计算）：整体样式对齐
 * batch_group_recompute（BatchGroupRecompute），将其stage1~stage3融合为单loop（FuseStage），stage4复用
 * group_norm_grad_ra_reduce_common公共件做NC reduce。
 * FuseStage（NGLoop分核：N×G/GFactor个[GFactor]组数据块均分各核，块序号取余/取商定位g/n，
 * 单块一遍完成全部计算，块间无跨核依赖，全程无SyncAll）：
 *   stage1部分：for gFactor单次取1个g——搬入(Cpg,HW)尺寸dy/x（组内连续tile，行pitch=
 *           HwAlign行首32B对齐，双buffer流水）→融合VF：装载dy/x即完成b16 cast、Mul得ds段
 *           （dy寄存器即db段）、跨lane Reduce<SUM>得行和直接写ds/db块[gi]行（UB驻留不落GM；
 *           原物化mul+db落tile+两归约读tile共4个VF融为1个，ds/db tile的UB往返整体消除）；
 *           HW=1特化（全域flat批）：[gF,Cpg]块跨g/c两轴整块连续，tile为整g行拼接的flat
 *           元素批（单层g批loop，1D直搬），VF逐g行elementwise直写块（行和=元素本身pass掉
 *           reduce；Cpg=1交叉域整段批向量化；未对齐行距走LoadUnAlign非对齐装载）
 *   批级搬入：gamma[curG,Cpg]（GM行距CPerG、UB行距CpgAlignBlock）逐行cast到fp32块；
 *           mean/rstd整行搬入（ngOffset起curG个）落fp32行
 *   stage2部分：dgamma中间量=(ds−db*mean)*rstd与db块搬出到GM（wsDg/wsDb，供stage4；用原始
 *           ds/db计算，先于乘gamma）；之后ds/db块原位乘gamma，行AR reduce得sum1/sum2[curG]，
 *           结合mean/rstd行vector计算c2/c3[curG]（UB驻留不落GM）
 *   stage3部分：for gFactor单次取1个g——再搬入dy/x，rstd/c2/c3搬入一个数brc到VL，for cpg
 *           单次一个cpg（gamma搬入一个数brc到VL，乘出该c的rstd*gamma），for HW单次一个VL：
 *           dx=x*c2+dy*(rstd*gamma)+c3逐元素计算，dx tile搬出到GM；HW=1特化分支：沿(g,c)
 *           尺度elementwise（c2/c3/rstd按g单数BRC摊整行、gamma向量装载、dy/x/dx连续段，
 *           无HW方向loop与逐元素BRC，dx按1D直搬GM；Cpg=1交叉域rstd/c2/c3/gamma为[gF]
 *           扁平向量整段批向量化）
 * stage4：NC reduce成C（dgamma/dbeta，复用NlaseReduce公共件，mode1/mode2对主kernel不可见）。
 * N=1高速分支（2026-11-04）：NC reduce在N=1退化为恒等——FuseStage的stage2部分直出：
 * dgamma中间量与db块（先于乘gamma的原始值即最终输出）直接StoreOneTensorForDtypeT落U经
 * 原outQue（fp32口径buffer半量富余）搬出dgammaOut/dbetaOut（cStart行基址、GM行距CPerG与
 * wsDg/wsDb逐字同构；cast与stage4的VFCastFloat2T同castTrait位级等价），wsDg/wsDb不再落GM、
 * stage4整体跳过（省FuseStage→stage4的SyncAll屏障与workspace的GM写+读往返；N为全核一致
 * 量，各核同分支无同步问题）。
 * 相比batch_group_recompute削减的循环层级与同步：无stage间SyncAll（仅FuseStage→stage4一道，全核参与）、
 * 无NC/Cpg/HW二分折叠树（门限内Cpg/HW<=128整块直取）、无wsDs与c2/c3的GM往返（ds/sum1/
 * sum2/c2/c3全程UB驻留）、无ds/db tile物化（装载即cast乘、寄存器直归约，batch_group_recompute/lngv3为物化
 * 到fp32 tile再读回归约）、gamma/mean/rstd仅读一遍（batch_group_recompute为stage2/stage3两遍）。dy/x读两遍
 * （stage1/stage3部分各一遍，与batch_group_recompute重计算样式一致）。
 * 数值公式与g_full_load/batch_group_recompute家族逐序对齐：
 *   sum1=Σ_c γ[c]·Σ_hw x·dy、sum2=Σ_c γ[c]·Σ_hw dy（raw x形式，均值项在c2/c3内校正）
 *   c2=(m·sum2−sum1)·r³·sInv、c3=−m·c2−r·sInv·sum2
 *   dx=r·γ·dy+c2·x+c3、dgamma=(ds−db·m)·r、db=Σ_hw dy
 * 累加语义（精度硬要求）：组内一切累加走Reduce<SUM>跨lane二分树（tile级行和在融合VF内
 * 对寄存器直接归约、sum行归约走LastReduceSum；两段式Add+Move+Reduce与SmallR逐序一致，
 * 家族lngv3同构），禁用顺序长链累加。
 * 承接门限（2026-11-03名义门限放开：准入完全由DoOpTiling能力校验决定）：HxW<=2*VL走单/两段
 * 行归约，HxW>2*VL走stage1折叠双流VF（魔改LastReduceSum双流：ds=x·dy与db=dy双流折叠，
 * foldPoint<=2*VL校验+折叠暂存按tiling下发）；HW=1时CPerG<=单tile flat元素容量（gPerTile>=1，
 * flat批不跨tile拆g）；gFactor UB精确校验（收缩到1仍放不下拒绝）与stage4 NCreduceTiling校验，
 * 不满足回落batch_group_recompute(120)/mix(200)。CPerG>2*VL时stage2走LastReduceSum折叠路径（折叠临时按tiling下发的
 * fusedReduceTmpElems分配，与记账同口径）。per-g (Cpg,HW) tile按Cpg方向分块（fusedCpgChunk行/块，
 * tiling按UB预算下发），大shape下tile不超UB；Cpg=1且HW>1与HW=1且Cpg>1且g行32B对齐两域的
 * fusedCpgChunk分别切G轴g批与(gF,Cpg)flat元素批（GM跨g/c整块连续，同预算同记账）。requires
 * 开关全组合支持
 * （dbeta-only跳过mean/rstd/gamma与sum1/sum2/c2/c3/dx部分；全false整核空转）。
 * workspace布局（float元素）：wsDb[NC] | wsDg[NC]（stage4的[N][C]输入约定）。
 * 变量命名与循环结构设计（与tiling侧逐字对齐）：tiling标量（shape、行距、系数sInv与块级
 * 切分量）由Init经GET_TILING_DATA_MEMBER唯一一次绑定并下发成员，Process链路只做运算不再
 * 接触tilingdata；FuseStageProcess入口自成员一次承接为局部量并按功能分组（G方向块切分/
 * shape/分块步进与行距系数/本核块范围，组间空行分隔），经参数下发ComputeBlock及其callee
 * 持续复用；行距统一Block对齐（矢量VL跨步尾段由mask正确处理）；本核NGLoop范围
 * （ngLoopCurCore/gCurCoreFirstIdx）就地派生；kernel侧零除法/取模/对齐派生计算。
 * tile批量化（2026-11-01）：GM的[gF,Cpg,HW]块跨g整块连续（行距HW无行间隙）——HW>1域tile
 * 一律为跨整g行拼接的批tile（Cpg>1为[gPerTile*Cpg,HwAlign]多g整批、Cpg=1为[g批,HwAlign]），
 * 一次CopyIn与一次队列开销抵gPerTile个g（逐g在tile切片上调融合VF/DxTile，切片行首恒32B
 * 对齐——HW>1按HwAlign行距、HW=1按flat无行距步进）；HW=1对齐域为flat元素批；HW=1未对齐
 * 域（Cpg*T非32B整倍）的切片装载/存储改走LoadUnAlign/StoreUnAlign非对齐原语（对齐域原路径
 * 零改动），同样整g批tile；仅Cpg=1且HW=1交叉域维持per-g tile。小shape起始耗时的主项是
 * 逐tile的队列/发射scalar密度，批tile使其倍减。
 * VF纯原语流（2026-11-03）：一切__VEC_SCOPE__内零运行时if（VF为直接硬件原语流，运行时分支
 * 严重增加开销）——融合VF族与dx VF族按域拆为单段/两段/cross/对齐逐g/未对齐逐g等纯原语流
 * 分支VF，域判别（HxW段数、CPerG、行距对齐性）集中在*Impl函数scalar层条件判断下发
 * （调用点单调用，调用侧零判别逻辑）。
 * 类型宽度策略：GM寻址量（tileBase/ncEleBase/ncStart/cStart/ngOffset/cpgEle/chunkEle）与
 * 输入总shape（N/C/G/HW）为int64，分块/行距/循环界等热路径标量（gFactor/gLoopCnt/cpgChunk/
 * cpgAlignBlock/hwAlign/CPerG/curG/gi/cOff/gRowOff等）一律uint32——tiling派生标量int64化会使
 * ccec热循环代码生成劣化（2026-10-31二分实锤：单提交int64化劣化4.5×，同改动uint32回退1.00×）。
 * init为单函数设计（不参考batch_group_recompute的base+多stage拆分：FuseStage123已融合为单模块）：
 * batchGroupFullLoadBase只在Init绑定一次、标量经成员下发，内部按功能分段隔开（tiling标量
 * 成员下发→GM tensor绑定→buffer分配），各行行尾注释说明用途。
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
    __aicore__ inline ~GroupNormGradBatchGroupFullLoad() {};

    __aicore__ inline void Init(GM_ADDR dy, GM_ADDR mean, GM_ADDR rstd, GM_ADDR x, GM_ADDR gamma, GM_ADDR dx,
                                GM_ADDR dgamma, GM_ADDR dbeta, GM_ADDR workspace, GM_ADDR tilingData, TPipe* pipeIn);
    __aicore__ inline void Process();

private:
    // ==================== FuseStage：融合stage1~3（NGLoop分核） ====================
    __aicore__ inline void FuseStageProcess();
    // 单个NGLoop数据块处理：stage1部分（per-g ds/db）→批级搬入→stage2部分（dgamma/dbeta中间量
    // +sum1/sum2+c2/c3）→stage3部分（per-g dx），一遍完成；cpgChunk/C/CPerG/HxW/cpgAlignBlock/
    // hwAlign/sInv为热路径标量（FuseStageProcess入口自成员承接后经参数下发持续复用）；n1Direct
    // 为N=1高速分支开关（FuseStageProcess入口一次承接自成员下发的寄存器量——分派上提避免
    // 每块重复读shapeN成员，N1直出函数noinline外置不内联污染热路径寄存器分配/指令布局）
    __aicore__ inline void FuseStageComputeBlock(uint32_t nIdx, uint32_t gOffset, int64_t ngOffset,
                                                 uint32_t curG, uint32_t cpgChunk, int64_t C, uint32_t CPerG,
                                                 int64_t HxW, uint32_t cpgAlignBlock, uint32_t hwAlign,
                                                 float sInv, bool n1Direct,
                                                 const LocalTensor<float>& meanF32,
                                                 const LocalTensor<float>& rstdF32,
                                                 const LocalTensor<float>& sum1Row, const LocalTensor<float>& sum2Row,
                                                 const LocalTensor<float>& c2Row, const LocalTensor<float>& c3Row,
                                                 const LocalTensor<float>& reduceSumTmp);
    // per-g (Cpg,HW) dy/x tile分块搬入：组内连续tile（GM行距HxW无行间隙），行pitch=HwAlign行首
    // 32B对齐，双buffer使相邻块搬入与计算流动；tileBase为本tile的GM元素基址（调用方按块/g
    // 提前算好下发，函数内零寻址运算）；stage1/stage3部分共用
    __aicore__ inline void FuseStageLoadDyXTile(int64_t tileBase, uint32_t curChunk, int64_t HxW,
                                                uint32_t hwAlign, LocalTensor<T>& dyTile,
                                                LocalTensor<T>& xTile);
    // 融合VF族impl（tile级ds/db行AR reduce，域判别调度层）：装载dy/x即完成b16 cast，Mul得ds段
    // （dy寄存器即db段），直接跨lane Reduce<SUM>得行和写dsDst/dbDst各curChunk个连续元素——原
    // "物化mul+db落tile+两次归约读tile"4个VF融为1个，ds/db tile的UB往返（每行段2存+2读）整体
    // 消除。分支VF为纯原语流（__VEC_SCOPE__内零运行时if——VF为直接硬件原语流，运行时分支严重
    // 增加开销），域判别集中本impl函数scalar层条件判断下发：行AR reduce（HW>1）按HxW分单段/
    // 两段（HxW<=2*VL门限保证，两段式Add+Move+Reduce与LastReduceSumSmallR逐序一致）；HW=1
    // flat批（tile为整g行拼接的连续元素，curChunk为flat元素数=整g数×Cpg，sum=元素本身pass掉
    // reduce直写ds/db块）按CPerG分cross（[gF]扁平分段elementwise）/对齐逐g/未对齐逐g
    // （LoadUnAlign装载）三个VF
    __aicore__ inline void FuseStageComputeMainTileReduceImpl(const LocalTensor<T>& dyTile,
                                                              const LocalTensor<T>& xTile,
                                                              const LocalTensor<float>& dsDst,
                                                              const LocalTensor<float>& dbDst,
                                                              uint32_t curChunk, int64_t HxW,
                                                              uint32_t hwAlign, uint32_t CPerG,
                                                              uint32_t cpgAlignBlock);
    __aicore__ inline void FuseStageReduceSeg1(const LocalTensor<T>& dyTile, const LocalTensor<T>& xTile,
                                               const LocalTensor<float>& dsDst,
                                               const LocalTensor<float>& dbDst, uint32_t curChunk,
                                               int64_t HxW, uint32_t hwAlign);
    __aicore__ inline void FuseStageReduceSeg2(const LocalTensor<T>& dyTile, const LocalTensor<T>& xTile,
                                               const LocalTensor<float>& dsDst,
                                               const LocalTensor<float>& dbDst, uint32_t curChunk,
                                               int64_t HxW, uint32_t hwAlign);
    // 折叠双流行AR reduce融合VF（HxW>2*VL）：魔改LastReduceSum双流——每个折叠步同时处理ds流
    // （装载dy/x后Mul得x·dy再折叠）与db流（原始dy折叠），两次Add/两次Reduce（一个VF两路输出，
    // 部分和落foldDs/foldDb双流暂存[curChunk,Aligned(foldPoint,8)]）；折叠结构与LastReduceSum
    // 逐序同构（mainFold整段配对/tailFold尾段Move合并技巧/unFold直通），收尾按SmallR口径
    // （foldPoint<=VL单段masked/foldPoint=2VL两段Add+Reduce）双流归约行和StoreUnAlign流式
    // 直写ds/db块（与Seg1/2同路）；累加语义满足跨lane二分树（精度硬要求）
    __aicore__ inline void FuseStageReduceFoldMain(const LocalTensor<T>& dyTile, const LocalTensor<T>& xTile,
                                                    const LocalTensor<float>& foldDs,
                                                    const LocalTensor<float>& foldDb, uint32_t curChunk,
                                                    int64_t HxW, uint32_t hwAlign);
    __aicore__ inline void FuseStageReduceFoldFinalSmall(const LocalTensor<float>& dsDst,
                                                         const LocalTensor<float>& dbDst,
                                                         const LocalTensor<float>& foldDs,
                                                         const LocalTensor<float>& foldDb, uint32_t curChunk,
                                                         int64_t HxW);
    __aicore__ inline void FuseStageReduceFoldFinalTwo(const LocalTensor<float>& dsDst,
                                                       const LocalTensor<float>& dbDst,
                                                       const LocalTensor<float>& foldDs,
                                                       const LocalTensor<float>& foldDb, uint32_t curChunk,
                                                       int64_t HxW);
    __aicore__ inline void FuseStageFlatCross(const LocalTensor<T>& dyTile, const LocalTensor<T>& xTile,
                                              const LocalTensor<float>& dsDst,
                                              const LocalTensor<float>& dbDst, uint32_t curFlat);
    __aicore__ inline void FuseStageFlatPerG(const LocalTensor<T>& dyTile, const LocalTensor<T>& xTile,
                                             const LocalTensor<float>& dsDst,
                                             const LocalTensor<float>& dbDst, uint32_t curFlat,
                                             uint32_t CPerG, uint32_t cpgAlignBlock);
    __aicore__ inline void FuseStageFlatPerGUnalign(const LocalTensor<T>& dyTile, const LocalTensor<T>& xTile,
                                                    const LocalTensor<float>& dsDst,
                                                    const LocalTensor<float>& dbDst, uint32_t curFlat,
                                                    uint32_t CPerG, uint32_t cpgAlignBlock);
    // mean/rstd整行搬入（ngOffset起curG个）并落到fp32行（U=fp32时CopyUB2UB过渡，U=b16时cast；
    // batch_group_recompute Stage2LoadNgRow样式）
    __aicore__ inline void FuseStageLoadNgRow(TQue<QuePosition::VECIN, 2>& inQueue, const GlobalTensor<U>& srcGM,
                                             uint32_t curG, const LocalTensor<float>& f32Row);
    // gamma块[curG,Cpg]逐行cast到fp32块（行距CpgAlignBlock统一口径；fp32时CopyUB2UB过渡，
    // b16时CastToFp32From，按行调用防越界；stage2乘gamma与stage3单数brc共用同一fp32块）
    __aicore__ inline void FuseStageCastGammaToF32(const LocalTensor<float>& gammaF32,
                                                   const LocalTensor<U>& gammaBlock, uint32_t curG,
                                                   uint32_t CPerG, uint32_t cpgAlignBlock);
    // dgamma中间量：dgamma[g][c]=(ds[g][c]-db[g][c]*mean[g])*rstd[g]（mean/rstd按行取单元素
    // BRC广播；Neg+MulAddDst构成FMA结构，括号次序与batch_group_recompute家族逐序一致；先于乘gamma用原始
    // ds/db计算），计算写入outQue tensor后搬出GM（GM行距CPerG）；N=1高速分支由调用点分派
    // FuseStageDgammaN1Direct直出（n1Direct寄存器参数）
    __aicore__ inline void FuseStageComputeDgammaBlock(int64_t ncStart, const LocalTensor<float>& dsBlock,
                                                       const LocalTensor<float>& dbBlock,
                                                       const LocalTensor<float>& meanF32,
                                                       const LocalTensor<float>& rstdF32, uint32_t curG,
                                                       uint32_t CPerG, uint32_t cpgAlignBlock);
    // db块经outQue搬出到GM（CopyUB2UB过渡到Que tensor，EnQue/DeQue管理V->MTE3同步；
    // batch_group_recompute BatchGroupRecomputeStage1CopyOutResult样式）；N=1高速分支由调用点分派FuseStageDbN1Direct直出
    __aicore__ inline void FuseStageCopyOutDbBlock(int64_t ncStart, const LocalTensor<float>& dbBlock,
                                                   uint32_t curG, uint32_t CPerG, uint32_t cpgAlignBlock);
    // N=1高速分支dgamma直出：dgamma中间量=(ds-db*mean)*rstd（计算与通用路径逐序一致）直接
    // StoreOneTensorForDtypeT落U经outQueueDgamma（fp32口径buffer，U半量富余）搬出dgammaOut
    // （cStart行基址、GM行距CPerG与wsDg逐字同构；cast与stage4的VFCastFloat2T同castTrait
    // 位级等价），wsDg不落GM（stage4整体跳过，省SyncAll与workspace往返）；noinline外置——
    // 避免内联进FuseStageComputeBlock热路径污染寄存器分配/指令布局（HW=1大N多块实测+23%）
    __aicore__ __attribute__((noinline)) void FuseStageDgammaN1Direct(int64_t cStart,
                                                                       const LocalTensor<float>& dsBlock,
                                                                       const LocalTensor<float>& dbBlock,
                                                                       const LocalTensor<float>& meanF32,
                                                                       const LocalTensor<float>& rstdF32,
                                                                       uint32_t curG, uint32_t CPerG,
                                                                       uint32_t cpgAlignBlock);
    // N=1高速分支dbeta直出：db块（先于乘gamma的原始值即最终输出）直接StoreOneTensorForDtypeT
    // 落U经outQueueDb搬出dbetaOut（cStart行基址、GM行距CPerG与wsDb逐字同构；原wsDb落GM+
    // stage4读回归约在N=1退化为恒等）；noinline外置（同上）
    __aicore__ __attribute__((noinline)) void FuseStageDbN1Direct(int64_t cStart,
                                                                   const LocalTensor<float>& dbBlock, uint32_t curG,
                                                                   uint32_t CPerG, uint32_t cpgAlignBlock);
    // 数据块原位乘gamma（逐行物化乘积，reduce阶段纯求和）：block[g][:] *= gammaF32[g][:]
    // （dgamma/dbeta搬出之后执行，batch_group_recompute BatchGroupRecomputeStage2MulBlockByGamma样式）
    __aicore__ inline void FuseStageMulBlockByGamma(const LocalTensor<float>& block,
                                                    const LocalTensor<float>& gammaF32, uint32_t curG,
                                                    uint32_t CPerG, uint32_t cpgAlignBlock);
    // c2/c3行计算（与batch_group_recompute BatchGroupRecomputeComputeC2C3Rows逐序一致，本模板独立持有；显式使用vector的
    // Neg+MulAddDst构成FMA结构，括号与标量版逐序一致，不得改写结合方式）：
    //   c2 = (sum2*mean + (0 - sum1)) * rstd * rstd * rstd * s
    //   c3 = (0 - c2) * mean + (0 - sum2*rstd*s)
    __aicore__ inline void FuseStageComputeC2C3Rows(const LocalTensor<float>& sum1Res,
                                                    const LocalTensor<float>& sum2Res,
                                                    const LocalTensor<float>& meanF32,
                                                    const LocalTensor<float>& rstdF32,
                                                    const LocalTensor<float>& c2Res,
                                                    const LocalTensor<float>& c3Res, const uint32_t ngCount,
                                                    const float s);
    // dx tile VF族impl（域判别调度层）：dx = x*c2 + dy*(rstd*gamma) + c3（Mul+MulAddDst+Add，
    //   FMA结构与batch_group_recompute Stage3ComputeDxBlock/家族ComputeDxRows逐序一致）。分支VF为纯原语流
    //   （__VEC_SCOPE__内零运行时if——VF为直接硬件原语流，运行时分支严重增加开销），域判别
    //   集中本impl函数scalar层条件判断下发：HW=1 flat批按CPerG分cross（CPerG=1，rstd/c2/c3/
    //   gamma均为[gF]扁平向量，向量装载替代逐g BRC，全段elementwise）/对齐逐g/未对齐逐g
    //   （LoadUnAlign装载，rstd/c2/c3按g单数BRC）三个VF；HW>1分CPerG=1行向量化（逐行单数
    //   BRC，HW方向向量化）与通用per-c（逐c单数BRC，for HW单次一个VL）两个VF
    __aicore__ inline void FuseStageComputeDxTileImpl(const LocalTensor<T>& dyTile, const LocalTensor<T>& xTile,
                                                      const LocalTensor<T>& dxTensor,
                                                      const LocalTensor<float>& gammaF32,
                                                      const LocalTensor<float>& rstdF32,
                                                      const LocalTensor<float>& c2Row, const LocalTensor<float>& c3Row,
                                                      uint32_t gi, uint32_t cOff, uint32_t curChunk, int64_t HxW,
                                                      uint32_t hwAlign, uint32_t gRowOff, uint32_t CPerG);
    __aicore__ inline void FuseStageDxFlatCross(const LocalTensor<T>& dyTile, const LocalTensor<T>& xTile,
                                                const LocalTensor<T>& dxTensor,
                                                const LocalTensor<float>& gammaF32,
                                                const LocalTensor<float>& rstdF32,
                                                const LocalTensor<float>& c2Row, const LocalTensor<float>& c3Row,
                                                uint32_t gi, uint32_t curChunk, uint32_t gRowOff);
    __aicore__ inline void FuseStageDxFlatPerG(const LocalTensor<T>& dyTile, const LocalTensor<T>& xTile,
                                               const LocalTensor<T>& dxTensor,
                                               const LocalTensor<float>& gammaF32,
                                               const LocalTensor<float>& rstdF32,
                                               const LocalTensor<float>& c2Row, const LocalTensor<float>& c3Row,
                                               uint32_t gi, uint32_t cOff, uint32_t curChunk,
                                               uint32_t gRowOff);
    __aicore__ inline void FuseStageDxFlatPerGUnalign(const LocalTensor<T>& dyTile, const LocalTensor<T>& xTile,
                                                      const LocalTensor<T>& dxTensor,
                                                      const LocalTensor<float>& gammaF32,
                                                      const LocalTensor<float>& rstdF32,
                                                      const LocalTensor<float>& c2Row,
                                                      const LocalTensor<float>& c3Row, uint32_t gi,
                                                      uint32_t cOff, uint32_t curChunk, uint32_t gRowOff);
    __aicore__ inline void FuseStageDxRowsC1(const LocalTensor<T>& dyTile, const LocalTensor<T>& xTile,
                                             const LocalTensor<T>& dxTensor,
                                             const LocalTensor<float>& gammaF32,
                                             const LocalTensor<float>& rstdF32,
                                             const LocalTensor<float>& c2Row, const LocalTensor<float>& c3Row,
                                             uint32_t gi, uint32_t curChunk, int64_t HxW, uint32_t hwAlign,
                                             uint32_t gRowOff);
    __aicore__ inline void FuseStageDxPerC(const LocalTensor<T>& dyTile, const LocalTensor<T>& xTile,
                                           const LocalTensor<T>& dxTensor,
                                           const LocalTensor<float>& gammaF32,
                                           const LocalTensor<float>& rstdF32,
                                           const LocalTensor<float>& c2Row, const LocalTensor<float>& c3Row,
                                           uint32_t gi, uint32_t cOff, uint32_t curChunk, int64_t HxW,
                                           uint32_t hwAlign, uint32_t gRowOff);
    // ===== 大行未对齐flat域（HW>1，2026-11-03 A5实测MTE 2D pad拷贝慢路径修复） =====
    // 行blockLen（HxW*sizeof(T)）未32B对齐且>256B时2D pad拷贝逐行半块触发MTE慢路径（fp32
    // h63/h64(<=256B)无惩罚、h65(260B)起+40us阶跃、h124(496B)1.8×；fp16 h129(258B)+1.25×）。
    // 行距约定方案（ccec对ComputeBlock热区新增代码敏感，2026-11-04三版二分实锤：热区谓词/参数
    // 线程化分别致精度炸与挂死，故本修复ComputeBlock零签名改动）：tiling对该域直接下发
    // fusedHwAlign=HxW（行距=实际数据行距，tile即flat布局），本kernel按 hwAlign==HxW 且行
    // blockLen未对齐 识别flat域（对齐形状hwAlign==HxW但块对齐→走原padded路径不变），
    // 装载/搬出改flat一维（整tile唯一尾部半块），VF行pitch=HxW走LoadUnAlign/StoreUnAlign
    // 非对齐原语（旧g_full_load单流惯用法）
    __aicore__ inline void FuseStageReduceSeg2Flat(const LocalTensor<T>& dyTile,
                                                   const LocalTensor<T>& xTile,
                                                   const LocalTensor<float>& dsDst,
                                                   const LocalTensor<float>& dbDst, uint32_t curChunk,
                                                   int64_t HxW);
    __aicore__ inline void FuseStageDxRowsC1Flat(const LocalTensor<T>& dyTile,
                                                 const LocalTensor<T>& xTile,
                                                 const LocalTensor<T>& dxTensor,
                                                 const LocalTensor<float>& gammaF32,
                                                 const LocalTensor<float>& rstdF32,
                                                 const LocalTensor<float>& c2Row,
                                                 const LocalTensor<float>& c3Row, uint32_t gi,
                                                 uint32_t curChunk, int64_t HxW, uint32_t gRowOff);
    __aicore__ inline void FuseStageDxPerCFlat(const LocalTensor<T>& dyTile,
                                               const LocalTensor<T>& xTile,
                                               const LocalTensor<T>& dxTensor,
                                               const LocalTensor<float>& gammaF32,
                                               const LocalTensor<float>& rstdF32,
                                               const LocalTensor<float>& c2Row,
                                               const LocalTensor<float>& c3Row, uint32_t gi,
                                               uint32_t cOff, uint32_t curChunk, int64_t HxW,
                                               uint32_t gRowOff);

private:
    TPipe* pipe_ = nullptr;
    int64_t curBlockIdx_ = 0; // 本核block序号（守卫比较/本核范围派生用）
    GM_ADDR tilingDataAddr_ = nullptr;
    GM_ADDR workspaceAddr_ = nullptr;
    // Init低频成员（每核读取次数有限）：UB预算与requires开关
    uint32_t ubSize = 0;
    bool dxIsRequire = true;
    bool dgammaIsRequire = true;
    bool dbetaIsRequire = true;
    // Init一次性下发的tiling标量成员（GET_TILING_DATA_MEMBER只在Init绑定一次，
    // Process/FuseStageProcess只做运算不再接触tilingdata；FuseStageProcess入口一次
    // 读出为局部量经参数下发ComputeBlock及其callee持续复用）。类型宽度策略：输入总shape
    // （N/C/G/HW）与GM寻址量为int64，分块/行距/循环界等热路径标量一律uint32（tiling派生
    // 标量int64化会造成ccec热循环代码生成劣化——2026-10-31二分实锤：单提交int64化劣化
    // 4.5×，同改动uint32回退后1.00×）
    int64_t shapeN = 0;              // 样本数
    int64_t shapeC = 0;              // 通道数
    int64_t shapeG = 0;              // 组数
    int64_t shapeHw = 0;             // H*W
    uint32_t fusedUsedCoreNum = 0;   // FuseStage参与核数（Process守卫与尾核判定）
    uint32_t fusedGFactor = 0;       // G方向标准块长度（组数/块）
    uint32_t fusedGLoopCnt = 0;      // G方向可切块数（块序号取余/取商定位gIdx/nIdx）
    uint32_t fusedGTailBlockLen = 0; // G尾块实际组数（0=整除无尾块）
    uint32_t fusedNGLoopPerCore = 0; // 主核NGLoop块数
    uint32_t fusedCpgChunk = 0;      // tile分块行数（Cpg>1为C轴chunk；Cpg=1且HW>1为G轴g批）
    uint32_t fusedCpgAlignBlock = 0; // Cpg方向块行pitch（Block对齐）
    uint32_t fusedHwAlign = 0;       // dy/x/dx tile行pitch（行首32B对齐）
    float sInv = 0.0f;               // 1/(CPerG*HxW)（c2/c3系数）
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
    // 批级搬出：dgamma中间量/db块（双buffer[curG,CpgAlignBlock]，fp32落wsDg/wsDb）
    TQue<QuePosition::VECOUT, 2> outQueueDgamma;
    TQue<QuePosition::VECOUT, 2> outQueueDb;
    // ds/db块（[gF,CpgAlignBlock]fp32，行AR reduce结果驻留；sum1/sum2前置原位乘gamma）
    TBuf<TPosition::VECCALC> dsBlockBuf;
    TBuf<TPosition::VECCALC> dbBlockBuf;
    // sum1/sum2行 + c2/c3行（[gFAlignBlock]fp32，全程UB驻留不落GM）
    TBuf<TPosition::VECCALC> sum1RowBuf;
    TBuf<TPosition::VECCALC> sum2RowBuf;
    TBuf<TPosition::VECCALC> c2RowBuf;
    TBuf<TPosition::VECCALC> c3RowBuf;
    // LastReduceSum折叠临时占位（行宽<=VL走SmallR路径不消费；置于分配末位兜底行满寄存器
    // 读的越界读取落入本scratch）
    TBuf<TPosition::VECCALC> reduceSumTmpBuf;
    // stage1折叠双流暂存（HxW>2*VL的行AR reduce部分和[curChunk,Aligned(foldPoint,8)]双流；
    // HxW<=2*VL不分配不消费）
    TBuf<TPosition::VECCALC> foldDsBuf;
    TBuf<TPosition::VECCALC> foldDbBuf;

    constexpr static int64_t DOUBLE_BUFFER = 2;
};

// ============================ 总体 ============================
// 单init设计（不参考batch_group_recompute的base+多stage拆分init）：batchGroupFullLoadBase只在Init绑定一次、
// 基础量成员下发/切分派生/GM绑定/buffer分配按功能分段隔开；stage4的raReduceCommon仍由
// Process在SyncAll后读取（公共件自管理init）
template <typename T, typename U>
__aicore__ inline void GroupNormGradBatchGroupFullLoad<T, U>::Init(GM_ADDR dy, GM_ADDR mean, GM_ADDR rstd, GM_ADDR x,
                                                              GM_ADDR gamma, GM_ADDR dx, GM_ADDR dgamma,
                                                              GM_ADDR dbeta, GM_ADDR workspace,
                                                              GM_ADDR tilingData, TPipe* pipeIn)
{
    ASSERT(GetBlockNum() != 0 && "block dim can not be zero!");
    pipe_ = pipeIn;
    curBlockIdx_ = GetBlockIdx();
    tilingDataAddr_ = tilingData;
    workspaceAddr_ = workspace;

    // ===== 基础量：tilingdata读取（唯一一次绑定；全部所需标量经成员一次性下发，
    // Process/FuseStageProcess只做运算不再接触tilingdata） =====
    GET_TILING_DATA_MEMBER(GroupNormGradBatchGroupFullLoadTilingData, batchGroupFullLoadBase, baseTd, tilingDataAddr_);

    // tiling标量下发成员（本处一次写入；FuseStageProcess入口一次读出为局部量经参数下发）
    shapeN = baseTd.N;
    shapeC = baseTd.C;
    shapeG = baseTd.G;
    shapeHw = baseTd.HW;
    fusedUsedCoreNum = baseTd.fusedUsedCoreNum;
    fusedGFactor = baseTd.fusedGFactor;
    fusedGLoopCnt = baseTd.fusedGLoopCnt;
    fusedGTailBlockLen = baseTd.fusedGTailBlockLen;
    fusedNGLoopPerCore = baseTd.fusedNGLoopPerCore;
    fusedCpgChunk = baseTd.fusedCpgChunk;
    fusedCpgAlignBlock = baseTd.fusedCpgAlignBlock;
    fusedHwAlign = baseTd.fusedHwAlign;
    sInv = baseTd.sInv;

    // 派生总量：GM tensor绑定用
    int64_t NG = shapeN * shapeG;                  // mean/rstd的总行数（[N*G]一维）
    int64_t allEleNum = shapeN * shapeC * shapeHw; // dy/x/dx的总元素数

    // 低频成员：UB预算与requires开关（Init分配与Process/ComputeBlock守卫用）
    ubSize = static_cast<uint32_t>(baseTd.ubSize);
    dxIsRequire = (baseTd.dxIsRequire != 0);
    dgammaIsRequire = (baseTd.dgammaIsRequire != 0);
    dbetaIsRequire = (baseTd.dbetaIsRequire != 0);

    // ===== GM tensor绑定 =====
    dyInTensorGM.SetGlobalBuffer((__gm__ T*)dy, allEleNum);
    xInTensorGM.SetGlobalBuffer((__gm__ T*)x, allEleNum);
    dxOutTensorGM.SetGlobalBuffer((__gm__ T*)dx, allEleNum);
    meanInTensorGM.SetGlobalBuffer((__gm__ U*)mean, NG);
    rstdInTensorGM.SetGlobalBuffer((__gm__ U*)rstd, NG);
    gammaInTensorGM.SetGlobalBuffer((__gm__ U*)gamma, shapeC);
    dgammaOutTensorGM.SetGlobalBuffer((__gm__ U*)dgamma, shapeC);
    dbetaOutTensorGM.SetGlobalBuffer((__gm__ U*)dbeta, shapeC);
    // workspace布局（float元素）：wsDb[NC] | wsDg[NC]
    __gm__ float* wsBase = (__gm__ float*)workspaceAddr_;
    int64_t nc = shapeN * shapeC;
    dbWorkspaceGM.SetGlobalBuffer(wsBase, nc);
    dgWorkspaceGM.SetGlobalBuffer(wsBase + nc, nc);

    // ===== buffer分配（base pool持有整个UB区域，供FuseStage与stage4的pool共享） =====
    pipe_->InitBufPool(baseBufPool, ubSize);
    // 非FuseStage参与核（>=用核数）直接return不分配——与ra_reduce公共件"非参与核不
    // 分配"同款守卫式样；base pool已在上方全核初始化，不受影响
    if (curBlockIdx_ >= fusedUsedCoreNum) {
        return;
    }
    stageBufPool.Reset();
    pipe_->InitBufPool(stageBufPool, ubSize, baseBufPool);
    // 单buffer字节数（相同尺寸只算一次，经变量传给InitBuffer）
    uint32_t tileBufSize = fusedCpgChunk * fusedHwAlign * sizeof(T); // per-g dy/x/dx tile（T）
    uint32_t gRowUBufSize = baseTd.fusedGFactorAlignBlock * sizeof(U);     // G方向U行（mean/rstd DMA行）
    uint32_t gRowF32BufSize = baseTd.fusedGFactorAlignBlock * sizeof(float); // G方向fp32行（mean/rstd/sum/c2/c3）
    uint32_t uBlockBufSize = fusedGFactor * fusedCpgAlignBlock * sizeof(U);    // [gF,Cpg]U块（gamma搬入）
    uint32_t f32BlockBufSize = fusedGFactor * fusedCpgAlignBlock * sizeof(float); // [gF,Cpg]fp32块
    // per-g dy/x tile（[fusedCpgChunk,HwAlign]T，Cpg方向分块；双buffer流水；stage1/stage3
    // 部分共用同一队列）
    stageBufPool.InitBuffer(inQueueDy, DOUBLE_BUFFER, tileBufSize);
    stageBufPool.InitBuffer(inQueueX, DOUBLE_BUFFER, tileBufSize);
    if (dxIsRequire) {
        stageBufPool.InitBuffer(outQueueDx, DOUBLE_BUFFER, tileBufSize);
    }
    // mean/rstd整行（[gFAlignBlock]统一块对齐行距；dgamma或dx才消费，dbeta-only不分配）
    if (dgammaIsRequire || dxIsRequire) {
        stageBufPool.InitBuffer(inQueueMean, DOUBLE_BUFFER, gRowUBufSize);
        stageBufPool.InitBuffer(inQueueRstd, DOUBLE_BUFFER, gRowUBufSize);
        stageBufPool.InitBuffer(meanF32Buf, gRowF32BufSize);
        stageBufPool.InitBuffer(rstdF32Buf, gRowF32BufSize);
    }
    if (dxIsRequire) {
        // gamma块（U块双buffer[gF,CpgAlignBlock]）+ fp32块（[gF,CpgAlignBlock]统一行距，
        // stage2乘gamma与stage3单数brc共用）
        stageBufPool.InitBuffer(inQueueGamma, DOUBLE_BUFFER, uBlockBufSize);
        stageBufPool.InitBuffer(gammaF32Buf, f32BlockBufSize);
        // sum1/sum2行 + c2/c3行（[gFAlignBlock]fp32，全程UB驻留不落GM）
        stageBufPool.InitBuffer(sum1RowBuf, gRowF32BufSize);
        stageBufPool.InitBuffer(sum2RowBuf, gRowF32BufSize);
        stageBufPool.InitBuffer(c2RowBuf, gRowF32BufSize);
        stageBufPool.InitBuffer(c3RowBuf, gRowF32BufSize);
    }
    // dgamma中间量/db块搬出（双buffer[gF,CpgAlignBlock]fp32，GM行距CPerG）
    if (dgammaIsRequire) {
        stageBufPool.InitBuffer(outQueueDgamma, DOUBLE_BUFFER, f32BlockBufSize);
    }
    if (dbetaIsRequire) {
        stageBufPool.InitBuffer(outQueueDb, DOUBLE_BUFFER, f32BlockBufSize);
    }
    // ds/db块（[gF,CpgAlignBlock]fp32：行AR reduce结果驻留，sum1/sum2前原位乘gamma）
    stageBufPool.InitBuffer(dsBlockBuf, f32BlockBufSize);
    stageBufPool.InitBuffer(dbBlockBuf, f32BlockBufSize);
    // LastReduceSum折叠临时占位（置于分配末位，兜底tile尾行满寄存器读越界落入本scratch）
    stageBufPool.InitBuffer(reduceSumTmpBuf, baseTd.fusedReduceTmpElems * sizeof(float));
    // stage1折叠双流暂存（HxW>2*VL时按tiling下发的[fusedCpgChunk,Aligned(foldPoint,8)]每流分配）
    if (baseTd.fusedFoldTmpElems > 0) {
        stageBufPool.InitBuffer(foldDsBuf, baseTd.fusedFoldTmpElems * sizeof(float));
        stageBufPool.InitBuffer(foldDbBuf, baseTd.fusedFoldTmpElems * sizeof(float));
    }
}

template <typename T, typename U>
__aicore__ inline void GroupNormGradBatchGroupFullLoad<T, U>::Process()
{
    if (!dxIsRequire && !dgammaIsRequire && !dbetaIsRequire) {
        return; // requires全false（各核一致分支，无同步问题）
    }

    // FuseStage：融合stage1~3（本核NGLoop块loop；块内一遍完成，块间无跨核依赖无SyncAll；
    // blockDim按FuseStage与stage4最大核数下发，非参与核跳过本段但不能return——
    // 后续SyncAll需全核参与、stage4仍可能在本核执行）；参与核数由Init下发成员
    if (curBlockIdx_ < fusedUsedCoreNum) {
        FuseStageProcess();
    }

    // stage4：NC reduce成C（dgamma/dbeta，复用NlaseReduce公共件）
    if (!dgammaIsRequire && !dbetaIsRequire) {
        return;
    }
    if (shapeN == 1) {
        // N=1高速分支：NC reduce退化为恒等——dgamma/dbeta已由FuseStage的stage2部分直接cast
        // 写出（FuseStageDgammaN1Direct/FuseStageDbN1Direct，块内单核完整写入无跨核依赖），
        // stage4整体跳过（省SyncAll屏障与wsDg/wsDb的GM往返；N为全核一致量，各核同分支
        // 无同步问题）
        return;
    }
    // 前置屏障：FuseStage写入的wsDg/wsDb需全核落地后才能被stage4的MTE搬入读取；SyncAll需
    // 全核参与（含非FuseStage核），同时隔离FuseStage的MTE并发
    SyncAll();
    GET_TILING_DATA_MEMBER(GroupNormGradBatchGroupFullLoadTilingData, raReduceCommon, stage4Td, tilingDataAddr_);
    // 双流三段式：dgamma/dbeta的搬运/计算/搬出段由公共件内各自判断require并交织推进（两流
    // 互为流水掩盖），kernel侧不再分输出两次串行调用
    nlaseReduce_.Init(&stage4Td, pipe_, ubSize, baseBufPool, dgammaIsRequire, dbetaIsRequire);
    nlaseReduce_.Process(dgWorkspaceGM, dgammaOutTensorGM, dbWorkspaceGM, dbetaOutTensorGM);
}

// ============================ FuseStage：融合stage1~3（NGLoop分核） ============================
// UB切分层：本核NGLoop块loop（块序号取余/取商定位g/n），单块交给ComputeBlock一遍完成；块间串行
template <typename T, typename U>
__aicore__ inline void GroupNormGradBatchGroupFullLoad<T, U>::FuseStageProcess()
{
    // 热路径标量承接（Init已下发成员，本处一次读出为局部量，经参数下发ComputeBlock及其
    // callee持续复用；不再接触tilingdata。类型宽度：GM寻址量与输入总shape为int64，
    // 分块/行距/循环界等热路径标量一律uint32）
    // G方向块切分：块loop定位与G尾块判定
    uint32_t gFactor = fusedGFactor;             // G方向标准块长度（组数/块）
    uint32_t gLoopCnt = fusedGLoopCnt;           // G方向可切块数（块序号取余/取商定位gIdx/nIdx）
    uint32_t gTailBlockLen = fusedGTailBlockLen; // G尾块实际组数（0=整除无尾块）

    // shape：块内寻址与循环界
    int64_t N = shapeN;    // 样本数（NGLoop总块数）
    int64_t C = shapeC;    // 通道数（tileBase/ncStart寻址）
    int64_t G = shapeG;    // 组数（ngOffset定位）
    uint32_t CPerG = static_cast<uint32_t>(C / G); // 每组通道数（ParamsCheck保证C%G==0；门限<=128）
    int64_t HxW = shapeHw; // H*W（tile列数与循环界）

    // 分块步进/行距与系数：tile切分、块行pitch与c2/c3公式（sInv经成员直接下发ComputeBlock）
    uint32_t cpgChunk = fusedCpgChunk; // tile分块行数（Cpg>1为C轴chunk；Cpg=1且HW>1为G轴g批）
    // Cpg方向块行pitch（Block对齐）；Cpg=1时[gF,Cpg]块退化为[gF]连续向量，kernel侧pitch覆写
    // 为1（tiling仍按16记账，保守分配不回退）
    uint32_t cpgAlignBlock = (CPerG == 1) ? 1u : fusedCpgAlignBlock;
    uint32_t hwAlign = fusedHwAlign; // dy/x/dx tile行pitch（行首32B对齐）

    // 本核NGLoop块范围：主核ngLoopPerCore块，尾核承担均分余量（仅本函数使用，就地派生不设成员）
    uint32_t usedCoreNum = fusedUsedCoreNum;     // FuseStage参与核数
    uint32_t ngLoopPerCore = fusedNGLoopPerCore; // 主核NGLoop块数
    bool isTailCore = (curBlockIdx_ == usedCoreNum - 1); // 尾核标记
    uint32_t ngLoopBlocks = static_cast<uint32_t>(N) * gLoopCnt; // NGLoop总块数（NG<=2M门限内uint32安全）
    uint32_t ngLoopCurCore = isTailCore ? ngLoopBlocks - ngLoopPerCore * (usedCoreNum - 1) :
                                          ngLoopPerCore; // 本核NGLoop块数（尾核=总块数-PerCore*(used-1)）
    uint32_t gCurCoreFirstIdx = static_cast<uint32_t>(curBlockIdx_) * ngLoopPerCore; // 本核首个NGLoop块序号

    // 行tensor：从buf各取一次，块loop全程复用（requires开关决定哪些有效）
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
    // N=1高速分支开关：入口一次承接为寄存器量经参数下发（避免每块重复读shapeN成员）
    bool n1Direct = (shapeN == 1);
    for (uint32_t ngLoopIdx = 0; ngLoopIdx < ngLoopCurCore; ngLoopIdx++) {
        uint32_t ngBlockIdx = gCurCoreFirstIdx + ngLoopIdx;
        uint32_t gIdx = ngBlockIdx % gLoopCnt;
        uint32_t nIdx = ngBlockIdx / gLoopCnt;
        // G尾块：g方向最后一个分块不足GFactor时按GTailBlockLen计
        uint32_t curG = (gIdx == gLoopCnt - 1 && gTailBlockLen != 0) ? gTailBlockLen : gFactor;
        uint32_t gOffset = gIdx * gFactor;
        int64_t ngOffset = nIdx * G + gOffset; // mean/rstd的GM行基址（GM寻址量int64）
        FuseStageComputeBlock(nIdx, gOffset, ngOffset, curG, cpgChunk, C, CPerG, HxW, cpgAlignBlock, hwAlign,
                              sInv, n1Direct, meanF32, rstdF32, sum1Row, sum2Row, c2Row, c3Row, reduceSumTmp);
    }
}

// 单个NGLoop数据块处理：stage1部分（per-g搬入+物化+行AR reduce得ds/db块）→批级搬入（gamma/
// mean/rstd）→stage2部分（dgamma/dbeta中间量搬出GM，之后原位乘gamma行AR reduce得sum1/sum2，
// 结合mean/rstd算c2/c3）→stage3部分（per-g再搬入dy/x算dx搬出GM）
template <typename T, typename U>
__aicore__ inline void GroupNormGradBatchGroupFullLoad<T, U>::FuseStageComputeBlock(
    uint32_t nIdx, uint32_t gOffset, int64_t ngOffset, uint32_t curG, uint32_t cpgChunk,
    int64_t C, uint32_t CPerG, int64_t HxW, uint32_t cpgAlignBlock, uint32_t hwAlign, float sInv, bool n1Direct,
    const LocalTensor<float>& meanF32, const LocalTensor<float>& rstdF32,
    const LocalTensor<float>& sum1Row, const LocalTensor<float>& sum2Row,
    const LocalTensor<float>& c2Row, const LocalTensor<float>& c3Row, const LocalTensor<float>& reduceSumTmp)
{
    LocalTensor<float> dsBlock = dsBlockBuf.Get<float>();
    LocalTensor<float> dbBlock = dbBlockBuf.Get<float>();
    // 寻址量提前算（块内常量，消除每tile的5次乘加与操作数重复加载）：cStart/ncStart为本块
    // 组内C起点与NC行基址（gamma搬入/dgamma/db落GM共用），ncEleBase为本块首tile的GM元素基址，
    // cpgEle为每g的元素跨距，chunkEle为Cpg分块每步的元素步进
    int64_t cStart = static_cast<int64_t>(gOffset) * CPerG; // GM寻址量int64（64位乘防越界）
    int64_t ncStart = nIdx * C + cStart;
    int64_t ncEleBase = ncStart * HxW;
    int64_t cpgEle = CPerG * HxW;
    int64_t chunkEle = cpgChunk * HxW;
    // ===== stage1部分：搬入dy/x→融合VF impl（装载即cast+Mul+行AR reduce）→ds/db块（UB驻留）。
    // 域判别（单段/两段、cross/对齐逐g/未对齐逐g）集中impl函数scalar层条件判断下发 =====
    if (CPerG == 1 && HxW > 1) {
        // CPerG=1特化（HW>1）：沿(gF,HW)尺度——tile为[g批,HwAlign]（GM跨g连续，cpgChunk此时
        // 为G轴批行数），单层g批loop，逐行（逐g）行AR reduce直写ds/db块（[gF]连续向量布局）
        int64_t tileBase = ncEleBase;
        for (uint32_t gOff = 0; gOff < curG; gOff += cpgChunk) {
            uint32_t curRows = (curG - gOff < cpgChunk) ? curG - gOff : cpgChunk;
            LocalTensor<T> dyTile;
            LocalTensor<T> xTile;
            FuseStageLoadDyXTile(tileBase, curRows, HxW, hwAlign, dyTile, xTile);
            FuseStageComputeMainTileReduceImpl(dyTile, xTile, dsBlock[gOff], dbBlock[gOff], curRows, HxW,
                                               hwAlign, CPerG, cpgAlignBlock);
            inQueueDy.FreeTensor(dyTile);
            inQueueX.FreeTensor(xTile);
            tileBase += chunkEle; // 下一g批基址（g批行数×HW）
        }
    } else if (HxW == 1) {
        // HW=1特化（全域：CPerG=1交叉域+对齐/未对齐CPerG>1）：GM的[gF,Cpg]块跨g/c两轴整块连续
        // （HW=1行距1=元素连续），tile为[gPerTile*Cpg]连续元素批（gPerTile个整g行拼接，复用tile
        // buffer全额容量），单层g批loop：1D直搬→融合VF impl（impl内按CPerG分流三VF：cross分段
        // elementwise/对齐逐g/未对齐LoadUnAlign逐g），ds/db块按g行pitch落位（cross为[gF]扁平块，
        // 分段直写）——MTE burst自CPerG元素提升到整tile，g寻址/队列开销摊薄到gPerTile个g
        uint32_t gPerTile = (cpgChunk * hwAlign) / CPerG; // 每tile整g数（tile容量内取整，门限保证>=1）
        int64_t tileBase = ncEleBase;
        for (uint32_t gOff = 0; gOff < curG; gOff += gPerTile) {
            uint32_t curGTile = (curG - gOff < gPerTile) ? curG - gOff : gPerTile;
            uint32_t curFlat = curGTile * CPerG; // 本tile flat元素数（整g行拼接）
            LocalTensor<T> dyTile;
            LocalTensor<T> xTile;
            FuseStageLoadDyXTile(tileBase, curFlat, HxW, hwAlign, dyTile, xTile); // HW=1→1D直搬
            FuseStageComputeMainTileReduceImpl(dyTile, xTile, dsBlock[gOff * cpgAlignBlock],
                                               dbBlock[gOff * cpgAlignBlock], curFlat, HxW, hwAlign, CPerG,
                                               cpgAlignBlock);
            inQueueDy.FreeTensor(dyTile);
            inQueueX.FreeTensor(xTile);
            tileBase += curFlat; // 下一tile基址（flat元素步进）
        }
    } else {
        // 通用路径（HW>1）：GM的[gF,Cpg,HW]块跨g整块连续（行距HW无行间隙），tile行容量
        // cpgChunk按整g取整——gPerTile>=1走多g整批tile，<1回落单g的Cpg方向分块
        uint32_t gPerTile = (cpgChunk * hwAlign) / (CPerG * hwAlign); // 每tile整g数（tile容量折整g）
        if (gPerTile >= 1) {
            // 多g整批tile：tile为[gPerTile*Cpg,HwAlign]（gPerTile个整g行拼接），单层g批loop
            // 一次CopyIn对抵gPerTile个g的搬入/队列开销（MTE burst自CPerG*HW提升到整tile，
            // 降低scalar发射密度——小shape起始耗时的主项）；逐g在tile切片上调融合VF impl
            // （切片行首恒HwAlign即32B对齐，行链/mask/逐序一致），ds/db块按g行pitch落位
            int64_t tileBase = ncEleBase;
            for (uint32_t gOff = 0; gOff < curG; gOff += gPerTile) {
                uint32_t curGTile = (curG - gOff < gPerTile) ? curG - gOff : gPerTile;
                uint32_t rows = curGTile * CPerG; // 本tile行数（整g行拼接）
                LocalTensor<T> dyTile;
                LocalTensor<T> xTile;
                FuseStageLoadDyXTile(tileBase, rows, HxW, hwAlign, dyTile, xTile);
                for (uint32_t l = 0; l < curGTile; l++) {
                    uint32_t sliceOff = l * CPerG * hwAlign; // 本g行片在tile内的元素偏移（行距HwAlign）
                    FuseStageComputeMainTileReduceImpl(dyTile[sliceOff], xTile[sliceOff],
                                                       dsBlock[(gOff + l) * cpgAlignBlock],
                                                       dbBlock[(gOff + l) * cpgAlignBlock], CPerG, HxW,
                                                       hwAlign, CPerG, cpgAlignBlock);
                }
                inQueueDy.FreeTensor(dyTile);
                inQueueX.FreeTensor(xTile);
                tileBase += static_cast<int64_t>(rows) * HxW; // 下一tile基址（整g行数×HW）
            }
        } else {
            // per-g回退：tile行容量不足整g（Cpg>chunkCap，如Cpg=128且HW=128），单g内Cpg方向分块，
            // 逐tile行AR reduce
            for (uint32_t gi = 0; gi < curG; gi++) {
                int64_t tileBase = ncEleBase + gi * cpgEle; // 本g首个tile的GM元素基址（每g一次乘加）
                uint32_t gRowOff = gi * cpgAlignBlock;       // 本g在ds/db/gammaF32块内的行偏移（每g一次乘）
                for (uint32_t cOff = 0; cOff < CPerG; cOff += cpgChunk) {
                    uint32_t curChunk = (CPerG - cOff < cpgChunk) ? CPerG - cOff : cpgChunk;
                    LocalTensor<T> dyTile;
                    LocalTensor<T> xTile;
                    FuseStageLoadDyXTile(tileBase, curChunk, HxW, hwAlign, dyTile, xTile);
                    // 融合VF impl：装载即cast+Mul+行AR reduce一个VF完成，ds/db行和直接落块（无tile物化往返）
                    FuseStageComputeMainTileReduceImpl(dyTile, xTile, dsBlock[gRowOff + cOff],
                                                        dbBlock[gRowOff + cOff], curChunk, HxW, hwAlign, CPerG,
                                                        cpgAlignBlock);
                    inQueueDy.FreeTensor(dyTile);
                    inQueueX.FreeTensor(xTile);
                    tileBase += chunkEle; // 下一tile基址（每tile一次加法）
                }
            }
        }
    }
    // ===== 批级搬入：gamma[curG,Cpg]（GM行距CPerG）cast到fp32块；mean/rstd整行（fp32行） =====
    LocalTensor<float> gammaF32;
    if (dxIsRequire) {
        LocalTensor<U> gammaBlock = inQueueGamma.AllocTensor<U>();
        if (CPerG == 1) {
            CopyIn(gammaBlock, gammaInTensorGM[cStart], curG); // CPerG=1：gamma与g 1:1，1D直搬
        } else {
            CopyIn(gammaBlock, gammaInTensorGM[cStart], curG, CPerG, cpgAlignBlock, CPerG);
        }
        inQueueGamma.EnQue(gammaBlock);
        gammaBlock = inQueueGamma.DeQue<U>();
        gammaF32 = gammaF32Buf.Get<float>();
        FuseStageCastGammaToF32(gammaF32, gammaBlock, curG, CPerG, cpgAlignBlock);
        inQueueGamma.FreeTensor(gammaBlock);
    }
    if (dgammaIsRequire || dxIsRequire) {
        FuseStageLoadNgRow(inQueueMean, meanInTensorGM[ngOffset], curG, meanF32);
        FuseStageLoadNgRow(inQueueRstd, rstdInTensorGM[ngOffset], curG, rstdF32);
    }
    // ===== stage2部分：dgamma/dbeta中间量搬出GM（用原始ds/db，先于乘gamma；dbeta-only无
    // dgamma变换直接落db）——N=1高速分支分派直出dgammaOut/dbetaOut（n1Direct寄存器参数，
    // 直出函数noinline外置；直出行基址cStart就地取本块常量） =====
    if (dgammaIsRequire) {
        if (n1Direct) {
            FuseStageDgammaN1Direct(cStart, dsBlock, dbBlock, meanF32, rstdF32, curG, CPerG, cpgAlignBlock);
        } else {
            FuseStageComputeDgammaBlock(ncStart, dsBlock, dbBlock, meanF32, rstdF32, curG, CPerG,
                                        cpgAlignBlock);
        }
    }
    if (dbetaIsRequire) {
        if (n1Direct) {
            FuseStageDbN1Direct(cStart, dbBlock, curG, CPerG, cpgAlignBlock);
        } else {
            FuseStageCopyOutDbBlock(ncStart, dbBlock, curG, CPerG, cpgAlignBlock);
        }
    }
    // ===== stage2~3部分：原位乘gamma →行AR reduce得sum1/sum2[curG] →c2/c3[curG]（UB驻留） =====
    if (dxIsRequire) {
        FuseStageMulBlockByGamma(dsBlock, gammaF32, curG, CPerG, cpgAlignBlock);
        FuseStageMulBlockByGamma(dbBlock, gammaF32, curG, CPerG, cpgAlignBlock);
        if (CPerG == 1) {
            // CPerG=1特化：sum行归约恒等（rSize=1），跳过LastReduceSum直接以ds/db块为sum行
            FuseStageComputeC2C3Rows(dsBlock, dbBlock, meanF32, rstdF32, c2Row, c3Row, curG, sInv);
        } else {
            LastReduceSum(sum1Row, dsBlock, reduceSumTmp, curG, CPerG, cpgAlignBlock);
            LastReduceSum(sum2Row, dbBlock, reduceSumTmp, curG, CPerG, cpgAlignBlock);
            FuseStageComputeC2C3Rows(sum1Row, sum2Row, meanF32, rstdF32, c2Row, c3Row, curG, sInv);
        }
        // ===== stage3部分：再搬入dy/x算dx搬出GM =====
        if (CPerG == 1) {
            // CPerG=1特化（含cross）：HW>1沿(gF,HW)尺度——g批tile，impl分流DxRowsC1按行（逐g）BRC
            // rstd/c2/c3/gamma后HW向量化，dx按2D搬出；HW=1（cross）——tile为flat连续[g批]，
            // impl分流DxFlatCross批向量化（rstd/c2/c3/gamma均为[gF]扁平向量，向量装载替代
            // 逐g BRC），dx按1D直搬
            int64_t tileBase = ncEleBase;
            for (uint32_t gOff = 0; gOff < curG; gOff += cpgChunk) {
                uint32_t curRows = (curG - gOff < cpgChunk) ? curG - gOff : cpgChunk;
                LocalTensor<T> dyTile;
                LocalTensor<T> xTile;
                FuseStageLoadDyXTile(tileBase, curRows, HxW, hwAlign, dyTile, xTile);
                LocalTensor<T> dxTensor = outQueueDx.AllocTensor<T>();
                FuseStageComputeDxTileImpl(dyTile, xTile, dxTensor, gammaF32, rstdF32, c2Row, c3Row, gOff, 0,
                                           curRows, HxW, hwAlign, gOff, CPerG);
                inQueueDy.FreeTensor(dyTile);
                inQueueX.FreeTensor(xTile);
                outQueueDx.EnQue(dxTensor);
                dxTensor = outQueueDx.DeQue<T>();
                if (HxW == 1) {
                    CopyOut(dxOutTensorGM[tileBase], dxTensor, curRows); // HW=1：1D连续直搬
                } else if (hwAlign == static_cast<uint32_t>(HxW)) {
                    CopyOut(dxOutTensorGM[tileBase], dxTensor, curRows * HxW); // flat布局：1D直搬
                } else {
                    CopyOut(dxOutTensorGM[tileBase], dxTensor, curRows, HxW, HxW, hwAlign);
                }
                outQueueDx.FreeTensor(dxTensor);
                tileBase += chunkEle; // 下一g批基址
            }
        } else {
            // 通用路径：GM的[gF,Cpg,HW]块跨g整块连续，tile行容量cpgChunk按整g取整——
            // gPerTile>=1走多g整批tile（一次搬入+逐g切片DxTile+整tile一次dx搬出），<1回落
            // 单g的Cpg方向分块（rstd/c2/c3/gamma单数brc，for HW单次一个VL逐元素算dx；HW=1时
            // 走DxTile的HW=1特化分支，dx按1D直搬）
            uint32_t tilePitch = (HxW == 1) ? 1u : hwAlign; // tile行距：HW=1为flat无行pitch
            // HW=1未对齐域的dx布局：flat切片基址不保证32B对齐（非对齐流式存储暂存机制与小行距
            // 交互有精度残留），dx tile改padded行距cpgAlignBlock——切片基址恒对齐走StoreOne原路，
            // 搬出改2D [g行,Cpg列]src行距cpgAlignBlock；gPerTile按padded容量折算（恒>=1，
            // cpgAlignBlock<=144<=tile元素容量）。dy/x仍flat（装载侧LoadUnAlign已实证）
            bool dxPadded = (HxW == 1) && (CPerG > 1) && ((CPerG * sizeof(T)) % BLOCK_BYTES != 0);
            uint32_t dxPitch = dxPadded ? cpgAlignBlock : CPerG * tilePitch; // dx切片行距
            uint32_t tileEle = cpgChunk * hwAlign; // tile buffer全额元素数
            // 每tile整g数（HW=1未对齐域按dx padded容量折整g；其余按tile容量折整g）
            uint32_t gPerTile = dxPadded ? tileEle / cpgAlignBlock : tileEle / (CPerG * tilePitch);
            if (gPerTile >= 1) {
                int64_t tileBase = ncEleBase;
                for (uint32_t gOff = 0; gOff < curG; gOff += gPerTile) {
                    uint32_t curGTile = (curG - gOff < gPerTile) ? curG - gOff : gPerTile;
                    uint32_t rows = curGTile * CPerG; // 本tile行数（整g行拼接）
                    LocalTensor<T> dyTile;
                    LocalTensor<T> xTile;
                    FuseStageLoadDyXTile(tileBase, rows, HxW, hwAlign, dyTile, xTile);
                    LocalTensor<T> dxTensor = outQueueDx.AllocTensor<T>();
                    for (uint32_t l = 0; l < curGTile; l++) {
                        uint32_t srcOff = l * CPerG * tilePitch; // dy/x切片偏移（flat/pitched）
                        uint32_t dxOff = l * dxPitch;              // dx切片偏移（未对齐域padded）
                        // impl内按HxW与行距对齐性分流（flat域对齐性即块内常量dxPadded）
                        FuseStageComputeDxTileImpl(dyTile[srcOff], xTile[srcOff], dxTensor[dxOff],
                                                   gammaF32, rstdF32, c2Row, c3Row, gOff + l, 0, CPerG, HxW,
                                                   hwAlign, (gOff + l) * cpgAlignBlock, CPerG);
                    }
                    inQueueDy.FreeTensor(dyTile);
                    inQueueX.FreeTensor(xTile);
                    outQueueDx.EnQue(dxTensor);
                    dxTensor = outQueueDx.DeQue<T>();
                    if (dxPadded) {
                        // dx padded布局：2D [g行,Cpg列]src行距cpgAlignBlock，GM行距CPerG连续
                        CopyOut(dxOutTensorGM[tileBase], dxTensor, curGTile, CPerG, CPerG, cpgAlignBlock);
                    } else if (HxW == 1) {
                        CopyOut(dxOutTensorGM[tileBase], dxTensor, rows); // HW=1：1D连续直搬
                    } else if (hwAlign == static_cast<uint32_t>(HxW)) {
                        CopyOut(dxOutTensorGM[tileBase], dxTensor, rows * HxW); // flat布局：1D直搬
                    } else {
                        CopyOut(dxOutTensorGM[tileBase], dxTensor, rows, HxW, HxW, hwAlign);
                    }
                    outQueueDx.FreeTensor(dxTensor);
                    tileBase += static_cast<int64_t>(rows) * HxW; // 下一tile基址（整g行数×HW）
                }
            } else {
                for (uint32_t gi = 0; gi < curG; gi++) {
                    int64_t tileBase = ncEleBase + gi * cpgEle; // 本g首个tile的GM元素基址（每g一次乘加）
                    uint32_t gRowOff = gi * cpgAlignBlock;       // 本g在gammaF32块内的行偏移（每g一次乘）
                    for (uint32_t cOff = 0; cOff < CPerG; cOff += cpgChunk) {
                        uint32_t curChunk = (CPerG - cOff < cpgChunk) ? CPerG - cOff : cpgChunk;
                        LocalTensor<T> dyTile;
                        LocalTensor<T> xTile;
                        FuseStageLoadDyXTile(tileBase, curChunk, HxW, hwAlign, dyTile, xTile);
                        LocalTensor<T> dxTensor = outQueueDx.AllocTensor<T>();
                        // impl内按HxW与行距对齐性分流（flat域对齐性即块内常量dxPadded）
                        FuseStageComputeDxTileImpl(dyTile, xTile, dxTensor, gammaF32, rstdF32, c2Row, c3Row, gi,
                                                   cOff, curChunk, HxW, hwAlign, gRowOff, CPerG);
                        inQueueDy.FreeTensor(dyTile);
                        inQueueX.FreeTensor(xTile);
                        outQueueDx.EnQue(dxTensor);
                        dxTensor = outQueueDx.DeQue<T>();
                        if (HxW == 1) {
                            CopyOut(dxOutTensorGM[tileBase], dxTensor, curChunk); // HW=1：1D连续直搬
                        } else if (hwAlign == static_cast<uint32_t>(HxW)) {
                            CopyOut(dxOutTensorGM[tileBase], dxTensor, curChunk * HxW); // flat布局：1D直搬
                        } else {
                            CopyOut(dxOutTensorGM[tileBase], dxTensor, curChunk, HxW, HxW, hwAlign);
                        }
                        outQueueDx.FreeTensor(dxTensor);
                        tileBase += chunkEle; // 下一tile基址（每tile一次加法）
                    }
                }
            }
        }
    }
}

// per-g (Cpg,HW) dy/x tile分块搬入：组内连续tile（GM行距HxW无行间隙），行pitch=HwAlign行首
// 32B对齐；双buffer使相邻块搬入与本块计算流动；tileBase为本tile的GM元素基址（调用方提前算好）
template <typename T, typename U>
__aicore__ inline void GroupNormGradBatchGroupFullLoad<T, U>::FuseStageLoadDyXTile(int64_t tileBase, uint32_t curChunk, int64_t HxW,
                                                                               uint32_t hwAlign,
                                                                               LocalTensor<T>& dyTile,
                                                                               LocalTensor<T>& xTile)
{
    dyTile = inQueueDy.AllocTensor<T>();
    xTile = inQueueX.AllocTensor<T>();
    if (HxW == 1) {
        // HW=1特化：GM整块连续（行距1=元素连续），1D直搬，tile为[curChunk]连续无行pitch
        CopyIn(dyTile, dyInTensorGM[tileBase], curChunk);
        CopyIn(xTile, xInTensorGM[tileBase], curChunk);
    } else if (hwAlign == static_cast<uint32_t>(HxW)) {
        // 行距==HxW（无行pad的flat布局：对齐形状天然flat+大行未对齐flat域tiling下发同值）：
        // GM整tile连续一维直搬（2D逐行拷未对齐行每行一个半块触发MTE慢路径）
        CopyIn(dyTile, dyInTensorGM[tileBase], curChunk * HxW);
        CopyIn(xTile, xInTensorGM[tileBase], curChunk * HxW);
    } else {
        CopyIn(dyTile, dyInTensorGM[tileBase], curChunk, HxW, hwAlign, HxW);
        CopyIn(xTile, xInTensorGM[tileBase], curChunk, HxW, hwAlign, HxW);
    }
    inQueueDy.EnQue(dyTile);
    inQueueX.EnQue(xTile);
    dyTile = inQueueDy.DeQue<T>();
    xTile = inQueueX.DeQue<T>();
}

// 融合VF族impl（tile级ds/db行AR reduce，域判别调度层）：装载即cast+Mul+跨lane归约一个VF完成，
// 无tile物化UB往返（原ComputeMainTile物化ds/db到fp32 tile、再由LastReduceSum读回归约）；数值
// 语义与原路径逐序一致——单段=Masked Reduce<SUM>，两段=Add<ZEROING>+Move<MERGING>+Reduce<SUM>
// （LastReduceSumSmallR同构，fp32 tile存读往返无损故结果位级等价）。域判别集中本impl函数
// scalar层条件判断，下发纯原语流分支VF（__VEC_SCOPE__内零运行时if——VF为直接硬件原语流，
// 运行时分支严重增加开销）：HW=1 flat批（curChunk为flat元素数=整g数×Cpg）按CPerG分cross
// （[gF]扁平分段elementwise）/对齐逐g/未对齐逐g（LoadUnAlign装载）；行AR reduce（HW>1）按HxW
// 分单段（HxW<=VL，mask截尾）/两段（VL<HxW<=2*VL门限保证，两段式与LastReduceSumSmallR逐序一致）
template <typename T, typename U>
__aicore__ inline void GroupNormGradBatchGroupFullLoad<T, U>::FuseStageComputeMainTileReduceImpl(
    const LocalTensor<T>& dyTile, const LocalTensor<T>& xTile, const LocalTensor<float>& dsDst,
    const LocalTensor<float>& dbDst, uint32_t curChunk, int64_t HxW, uint32_t hwAlign, uint32_t CPerG,
    uint32_t cpgAlignBlock)
{
    if (HxW == 1) {
        if (CPerG == 1) {
            FuseStageFlatCross(dyTile, xTile, dsDst, dbDst, curChunk); // cross：[gF]扁平分段elementwise
            return;
        }
        if ((CPerG * sizeof(T)) % BLOCK_BYTES == 0) {
            FuseStageFlatPerG(dyTile, xTile, dsDst, dbDst, curChunk, CPerG, cpgAlignBlock); // 对齐行距
            return;
        }
        FuseStageFlatPerGUnalign(dyTile, xTile, dsDst, dbDst, curChunk, CPerG, cpgAlignBlock); // 未对齐行距
        return;
    }
    if (HxW <= VecLen_) {
        FuseStageReduceSeg1(dyTile, xTile, dsDst, dbDst, curChunk, HxW, hwAlign); // 单段：一行一个VL
        return;
    }
    if (HxW <= 2 * VecLen_) {
        if (hwAlign == static_cast<uint32_t>(HxW) && (HxW * static_cast<int64_t>(sizeof(T))) % BLOCK_BYTES != 0) {
            FuseStageReduceSeg2Flat(dyTile, xTile, dsDst, dbDst, curChunk, HxW); // 大行未对齐flat域
            return;
        }
        FuseStageReduceSeg2(dyTile, xTile, dsDst, dbDst, curChunk, HxW, hwAlign); // 两段：VL<HxW<=2*VL
        return;
    }
    // 折叠双流（HxW>2*VL）：折叠阶段VF（部分和落temp）+ 收尾VF（foldPoint<=VL单段masked/
    // =2VL两段Add+Reduce，判别在Impl scalar层）——折叠暂存双流buffer按需取（Init按HxW>2*VL分配）
    LocalTensor<float> foldDs = foldDsBuf.Get<float>();
    LocalTensor<float> foldDb = foldDbBuf.Get<float>();
    FuseStageReduceFoldMain(dyTile, xTile, foldDs, foldDb, curChunk, HxW, hwAlign);
    int64_t foldPoint = FindNearestPower2(CeilDiv(HxW, static_cast<int64_t>(VecLen_)));
    if (foldPoint <= static_cast<int64_t>(VecLen_)) {
        FuseStageReduceFoldFinalSmall(dsDst, dbDst, foldDs, foldDb, curChunk, HxW);
    } else {
        FuseStageReduceFoldFinalTwo(dsDst, dbDst, foldDs, foldDb, curChunk, HxW);
    }
}

template <typename T, typename U>
__aicore__ inline void GroupNormGradBatchGroupFullLoad<T, U>::FuseStageReduceSeg1(
    const LocalTensor<T>& dyTile, const LocalTensor<T>& xTile, const LocalTensor<float>& dsDst,
    const LocalTensor<float>& dbDst, uint32_t curChunk, int64_t HxW, uint32_t hwAlign)
{
    __ubuf__ T* ubDy = (__ubuf__ T*)dyTile.GetPhyAddr();
    __ubuf__ T* ubX = (__ubuf__ T*)xTile.GetPhyAddr();
    __ubuf__ float* ubDs = (__ubuf__ float*)dsDst.GetPhyAddr();
    __ubuf__ float* ubDb = (__ubuf__ float*)dbDst.GetPhyAddr();
    uint16_t loopTimes = static_cast<uint16_t>(curChunk);
    __VEC_SCOPE__
    {
        RegTensor<float> vregDy; // dy段（装载即cast到fp32寄存器，即db段）
        RegTensor<float> vregX;  // x段
        RegTensor<float> sumReg; // 行和
        // 单段：一行一个VL（mask截尾），装载→乘→ds/db双Reduce→行和连续落块
        uint32_t sreg = static_cast<uint32_t>(HxW);
        MaskReg pMask = UpdateMask<float>(sreg);
        UnalignRegForStore URegDs;
        UnalignRegForStore URegDb;
        for (uint16_t r = 0; r < loopTimes; r++) {
            uint32_t rowOff = r * hwAlign; // 行偏移（同一乘法只算一次，dy/x两行共用）
            LoadOneTensorForDtypeT<T>(ubDy + rowOff, vregDy, pMask, 0);
            LoadOneTensorForDtypeT<T>(ubX + rowOff, vregX, pMask, 0);
            Mul(vregX, vregX, vregDy, pMask); // ds段 = x*dy
            Reduce<AscendC::Reg::ReduceType::SUM>(sumReg, vregX, pMask);  // ds行和
            StoreUnAlign((__ubuf__ float*&)ubDs, sumReg, URegDs, 1);
            Reduce<AscendC::Reg::ReduceType::SUM>(sumReg, vregDy, pMask); // db行和
            StoreUnAlign((__ubuf__ float*&)ubDb, sumReg, URegDb, 1);
        }
        StoreUnAlignPost((__ubuf__ float*&)ubDs, URegDs, 0);
        StoreUnAlignPost((__ubuf__ float*&)ubDb, URegDb, 0);
    }
}

template <typename T, typename U>
__aicore__ inline void GroupNormGradBatchGroupFullLoad<T, U>::FuseStageReduceSeg2(
    const LocalTensor<T>& dyTile, const LocalTensor<T>& xTile, const LocalTensor<float>& dsDst,
    const LocalTensor<float>& dbDst, uint32_t curChunk, int64_t HxW, uint32_t hwAlign)
{
    __ubuf__ T* ubDy = (__ubuf__ T*)dyTile.GetPhyAddr();
    __ubuf__ T* ubX = (__ubuf__ T*)xTile.GetPhyAddr();
    __ubuf__ float* ubDs = (__ubuf__ float*)dsDst.GetPhyAddr();
    __ubuf__ float* ubDb = (__ubuf__ float*)dbDst.GetPhyAddr();
    uint16_t loopTimes = static_cast<uint16_t>(curChunk);
    __VEC_SCOPE__
    {
        RegTensor<float> vregDy;  // dy段（装载即cast到fp32寄存器，即db段）
        RegTensor<float> vregDy2; // dy第二段
        RegTensor<float> vregX;   // x段
        RegTensor<float> vregX2;  // x第二段
        RegTensor<float> sumReg;  // 行和
        // 两段：VL < HxW <= 2*VL（门限保证），第二段mask截尾；两段合并Add+Move+Reduce
        // 与LastReduceSumSmallR两段式逐序一致
        uint32_t tailCnt = static_cast<uint32_t>(HxW - VecLen_);
        MaskReg pFull = CreateMask<float, MaskPattern::ALL>();
        // UpdateMask为in/out参（剩余计数原地自减VL），掩码计数用一次性副本，推进量tailCnt独立不被污染
        uint32_t tailMaskSrc = tailCnt;
        MaskReg pTail = UpdateMask<float>(tailMaskSrc);
        UnalignRegForStore URegDs;
        UnalignRegForStore URegDb;
        for (uint16_t r = 0; r < loopTimes; r++) {
            uint32_t rowOff = r * hwAlign; // 行偏移（同一乘法只算一次，dy/x两行共用）
            LoadOneTensorForDtypeT<T>(ubDy + rowOff, vregDy, pFull, 0);
            LoadOneTensorForDtypeT<T>(ubX + rowOff, vregX, pFull, 0);
            LoadOneTensorForDtypeT<T>(ubDy + rowOff, vregDy2, pTail, VecLen_);
            LoadOneTensorForDtypeT<T>(ubX + rowOff, vregX2, pTail, VecLen_);
            Mul(vregX, vregX, vregDy, pFull);    // ds段0 = x0*dy0
            Mul(vregX2, vregX2, vregDy2, pTail); // ds段1 = x1*dy1
            // ds行和：两段合并（SmallR两段式逐序）
            Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(sumReg, vregX, vregX2, pTail);
            Move<float, AscendC::Reg::MaskMergeMode::MERGING>(vregX, sumReg, pTail);
            Reduce<AscendC::Reg::ReduceType::SUM>(sumReg, vregX, pFull);
            StoreUnAlign((__ubuf__ float*&)ubDs, sumReg, URegDs, 1);
            // db行和：dy两段同构
            Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(sumReg, vregDy, vregDy2, pTail);
            Move<float, AscendC::Reg::MaskMergeMode::MERGING>(vregDy, sumReg, pTail);
            Reduce<AscendC::Reg::ReduceType::SUM>(sumReg, vregDy, pFull);
            StoreUnAlign((__ubuf__ float*&)ubDb, sumReg, URegDb, 1);
        }
        StoreUnAlignPost((__ubuf__ float*&)ubDs, URegDs, 0);
        StoreUnAlignPost((__ubuf__ float*&)ubDb, URegDb, 0);
    }
}

// 大行未对齐flat域两段式行AR reduce（VL<HxW<=2*VL门限保证）：行pitch=HxW（flat装载），
// 装载流每行重Pre（行首对齐状态逐行变化）+段1步长变化处重Pre+按有效计数推进（旧g_full_load
// 单流惯用法），计算与行和存储与Seg2逐序一致（两段合并Add+Move+Reduce）
template <typename T, typename U>
__aicore__ inline void GroupNormGradBatchGroupFullLoad<T, U>::FuseStageReduceSeg2Flat(
    const LocalTensor<T>& dyTile, const LocalTensor<T>& xTile, const LocalTensor<float>& dsDst,
    const LocalTensor<float>& dbDst, uint32_t curChunk, int64_t HxW)
{
    __ubuf__ T* ubDy = (__ubuf__ T*)dyTile.GetPhyAddr();
    __ubuf__ T* ubX = (__ubuf__ T*)xTile.GetPhyAddr();
    __ubuf__ float* ubDs = (__ubuf__ float*)dsDst.GetPhyAddr();
    __ubuf__ float* ubDb = (__ubuf__ float*)dbDst.GetPhyAddr();
    uint16_t loopTimes = static_cast<uint16_t>(curChunk);
    __VEC_SCOPE__
    {
        RegTensor<float> vregDy;  // dy段（装载即cast到fp32寄存器，即db段）
        RegTensor<float> vregDy2; // dy第二段
        RegTensor<float> vregX;   // x段
        RegTensor<float> vregX2;  // x第二段
        RegTensor<float> sumReg;  // 行和
        uint32_t tailCnt = static_cast<uint32_t>(HxW - VecLen_);
        MaskReg pFull = CreateMask<float, MaskPattern::ALL>();
        MaskReg pTail = UpdateMask<float>(tailCnt);
        UnalignRegForStore URegDs;
        UnalignRegForStore URegDb;
        for (uint16_t r = 0; r < loopTimes; r++) {
            uint32_t rowOff = r * static_cast<uint32_t>(HxW); // flat行偏移（dy/x两行共用）
            __ubuf__ T* rowDy = ubDy + rowOff;
            __ubuf__ T* rowX = ubX + rowOff;
            UnalignRegForLoad uSrcDy; // 每行重臂（行首对齐状态逐行变化）
            UnalignRegForLoad uSrcX;
            LoadUnAlignPre(uSrcDy, rowDy);
            LoadUnAlignPre(uSrcX, rowX);
            LoadUnAlignOneTensor<T>(rowDy, vregDy, uSrcDy, pFull, static_cast<uint32_t>(VecLen_));
            LoadUnAlignOneTensor<T>(rowX, vregX, uSrcX, pFull, static_cast<uint32_t>(VecLen_));
            LoadUnAlignPre(uSrcDy, rowDy); // 段1重Pre（步长变化处，旧g_full_load尾段惯用法）
            LoadUnAlignPre(uSrcX, rowX);
            LoadUnAlignOneTensor<T>(rowDy, vregDy2, uSrcDy, pTail, tailCnt);
            LoadUnAlignOneTensor<T>(rowX, vregX2, uSrcX, pTail, tailCnt);
            Mul(vregX, vregX, vregDy, pFull);    // ds段0 = x0*dy0
            Mul(vregX2, vregX2, vregDy2, pTail); // ds段1 = x1*dy1
            // ds行和：两段合并（SmallR两段式逐序）
            Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(sumReg, vregX, vregX2, pTail);
            Move<float, AscendC::Reg::MaskMergeMode::MERGING>(vregX, sumReg, pTail);
            Reduce<AscendC::Reg::ReduceType::SUM>(sumReg, vregX, pFull);
            StoreUnAlign((__ubuf__ float*&)ubDs, sumReg, URegDs, 1);
            // db行和：dy两段同构
            Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(sumReg, vregDy, vregDy2, pTail);
            Move<float, AscendC::Reg::MaskMergeMode::MERGING>(vregDy, sumReg, pTail);
            Reduce<AscendC::Reg::ReduceType::SUM>(sumReg, vregDy, pFull);
            StoreUnAlign((__ubuf__ float*&)ubDb, sumReg, URegDb, 1);
        }
        StoreUnAlignPost((__ubuf__ float*&)ubDs, URegDs, 0);
        StoreUnAlignPost((__ubuf__ float*&)ubDb, URegDb, 0);
    }
}

// 折叠双流行AR reduce融合VF（HxW>2*VL）：折叠结构与LastReduceSum逐序同构——
//   mainFold：整段配对 seg[j]+seg[foldPoint+j]（j<floorVL-foldPoint）→ 双流Add+Reduce落temp
//   tailFold：整段A+尾段B（count截尾）→ Add/Move合并技巧（A整段保留头段合并，Reduce覆盖全行，
//             与LastReduceSum/Seg2逐序一致）
//   unFold：  直通段 → Reduce落temp
//   收尾：    temp行[foldPoint]（<=2VL，tiling准入保证）→ SmallR口径双流归约 → 行和StoreUnAlign
//            流式直写ds/db块（与Seg1/2同路）
// 双流：ds流=装载dy/x后Mul得x·dy再折叠，db流=原始dy折叠——一个VF两路输出（两次Add两次Reduce）。
// 累加语义满足跨lane二分树（段内配对Add+段间SmallR树，精度硬要求）
template <typename T, typename U>
__aicore__ inline void GroupNormGradBatchGroupFullLoad<T, U>::FuseStageReduceFoldMain(
    const LocalTensor<T>& dyTile, const LocalTensor<T>& xTile, const LocalTensor<float>& foldDs,
    const LocalTensor<float>& foldDb, uint32_t curChunk, int64_t HxW, uint32_t hwAlign)
{
    __ubuf__ T* ubDy = (__ubuf__ T*)dyTile.GetPhyAddr();
    __ubuf__ T* ubX = (__ubuf__ T*)xTile.GetPhyAddr();
    __ubuf__ float* ubFoldDs = (__ubuf__ float*)foldDs.GetPhyAddr();
    __ubuf__ float* ubFoldDb = (__ubuf__ float*)foldDb.GetPhyAddr();
    // 折叠参数（与LastReduceSum逐序同构；foldPoint=严格小于ceil(HxW/VL)的最大2的幂，
    // tiling准入保证foldPoint<=2*VL使收尾SmallR口径成立）
    int64_t ceilVLCount = CeilDiv(HxW, static_cast<int64_t>(VecLen_));
    int64_t floorVLCount = HxW / VecLen_;
    int64_t foldPoint = FindNearestPower2(ceilVLCount);
    uint16_t mainFoldLoopTimes = static_cast<uint16_t>(floorVLCount - foldPoint);
    uint16_t tailFoldLoopTimes = static_cast<uint16_t>(ceilVLCount - floorVLCount);
    uint32_t tailFoldElemCount = static_cast<uint32_t>(HxW - floorVLCount * VecLen_);
    uint16_t unFoldLoopTimes = static_cast<uint16_t>(foldPoint + foldPoint - ceilVLCount);
    uint32_t outerLoopStride = hwAlign;
    uint32_t innerLoopStride = VecLen_;
    uint32_t outerLoopDstStride = Aligned(static_cast<int64_t>(foldPoint),
                                          static_cast<int64_t>(BLOCK_BYTES / sizeof(float)));
    int64_t foldSrcBOffset = foldPoint * VecLen_;
    int64_t tailSrcAOffset = mainFoldLoopTimes * VecLen_;
    int64_t tailSrcBOffset = floorVLCount * VecLen_;
    int64_t unFoldSrcOffset = (mainFoldLoopTimes + tailFoldLoopTimes) * VecLen_;
    uint16_t loopTimes = static_cast<uint16_t>(curChunk);
    __VEC_SCOPE__
    {
        RegTensor<float> dyA; // dy段A（装载即cast到fp32寄存器，即db流A段）
        RegTensor<float> dyB; // dy段B（即db流B段）
        RegTensor<float> xA;  // x段A
        RegTensor<float> xB;  // x段B
        RegTensor<float> dsA; // ds流A段 = x·dy
        RegTensor<float> dsB; // ds流B段 = x·dy
        RegTensor<float> cReg; // 段合并结果
        RegTensor<float> dReg; // 折叠部分和（标量）
        MaskReg pFull = CreateMask<float, MaskPattern::ALL>();
        // 折叠阶段：双流部分和流式落foldTemp（两流各自UReg流，每行Post收尾）
        UnalignRegForStore URegDs;
        UnalignRegForStore URegDb;
        for (uint16_t i = 0; i < loopTimes; i++) {
            __ubuf__ T* rowDy = ubDy + i * outerLoopStride; // 本行基址（同一乘法只算一次，dy/x共用）
            __ubuf__ T* rowX = ubX + i * outerLoopStride;
            __ubuf__ float* dstDs = ubFoldDs + i * outerLoopDstStride; // temp本行基址（双流共用乘法）
            __ubuf__ float* dstDb = ubFoldDb + i * outerLoopDstStride;
            for (uint16_t j = 0; j < mainFoldLoopTimes; j++) {
                LoadOneTensorForDtypeT<T>(rowDy + j * innerLoopStride, dyA, pFull, 0);
                LoadOneTensorForDtypeT<T>(rowX + j * innerLoopStride, xA, pFull, 0);
                LoadOneTensorForDtypeT<T>(rowDy + foldSrcBOffset + j * innerLoopStride, dyB, pFull, 0);
                LoadOneTensorForDtypeT<T>(rowX + foldSrcBOffset + j * innerLoopStride, xB, pFull, 0);
                Mul(dsA, xA, dyA, pFull); // ds流A段 = x·dy
                Mul(dsB, xB, dyB, pFull); // ds流B段
                Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(cReg, dsA, dsB, pFull);
                Reduce<AscendC::Reg::ReduceType::SUM>(dReg, cReg, pFull); // ds部分和
                StoreUnAlign((__ubuf__ float*&)dstDs, dReg, URegDs, 1);
                Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(cReg, dyA, dyB, pFull); // db流=原始dy
                Reduce<AscendC::Reg::ReduceType::SUM>(dReg, cReg, pFull); // db部分和
                StoreUnAlign((__ubuf__ float*&)dstDb, dReg, URegDb, 1);
            }
            for (uint16_t j = 0; j < tailFoldLoopTimes; j++) {
                // UpdateMask为输入/输出参（调用后scalarValue减去VL_T，见devkit MaskReg文档），
                // 须传一次性局部量防跨行写回污染（LastReduceSum同款防法：count局部拷贝）
                uint32_t tailCount = tailFoldElemCount;
                MaskReg pTail = UpdateMask<float>(tailCount);
                LoadOneTensorForDtypeT<T>(rowDy + tailSrcAOffset + j * innerLoopStride, dyA, pFull, 0);
                LoadOneTensorForDtypeT<T>(rowX + tailSrcAOffset + j * innerLoopStride, xA, pFull, 0);
                LoadOneTensorForDtypeT<T>(rowDy + tailSrcBOffset + j * innerLoopStride, dyB, pTail, 0);
                LoadOneTensorForDtypeT<T>(rowX + tailSrcBOffset + j * innerLoopStride, xB, pTail, 0);
                Mul(dsA, xA, dyA, pFull);   // A整段
                Mul(dsB, xB, dyB, pTail);   // B尾段（mask截尾）
                Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(cReg, dsA, dsB, pTail);
                Move<float, AscendC::Reg::MaskMergeMode::MERGING>(dsA, cReg, pTail); // A整段保留+头段合并
                Reduce<AscendC::Reg::ReduceType::SUM>(dReg, dsA, pFull);
                StoreUnAlign((__ubuf__ float*&)dstDs, dReg, URegDs, 1);
                Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(cReg, dyA, dyB, pTail);
                Move<float, AscendC::Reg::MaskMergeMode::MERGING>(dyA, cReg, pTail);
                Reduce<AscendC::Reg::ReduceType::SUM>(dReg, dyA, pFull);
                StoreUnAlign((__ubuf__ float*&)dstDb, dReg, URegDb, 1);
            }
            for (uint16_t j = 0; j < unFoldLoopTimes; j++) {
                int64_t off = unFoldSrcOffset + j * innerLoopStride;
                LoadOneTensorForDtypeT<T>(rowDy + off, dyA, pFull, 0);
                LoadOneTensorForDtypeT<T>(rowX + off, xA, pFull, 0);
                Mul(dsA, xA, dyA, pFull);
                Reduce<AscendC::Reg::ReduceType::SUM>(dReg, dsA, pFull); // ds直通段
                StoreUnAlign((__ubuf__ float*&)dstDs, dReg, URegDs, 1);
                Reduce<AscendC::Reg::ReduceType::SUM>(dReg, dyA, pFull); // db直通段
                StoreUnAlign((__ubuf__ float*&)dstDb, dReg, URegDb, 1);
            }
            StoreUnAlignPost((__ubuf__ float*&)dstDs, URegDs, 0);
            StoreUnAlignPost((__ubuf__ float*&)dstDb, URegDb, 0);
        }
    }
}

// 折叠收尾VF（foldPoint<=VL）：temp行[foldPoint]单段masked双流归约行和（SmallR口径），
// StoreUnAlign流式直写ds/db块（与Seg1/2同路）；满寄存器读越界落入temp padding无害
template <typename T, typename U>
__aicore__ inline void GroupNormGradBatchGroupFullLoad<T, U>::FuseStageReduceFoldFinalSmall(
    const LocalTensor<float>& dsDst, const LocalTensor<float>& dbDst, const LocalTensor<float>& foldDs,
    const LocalTensor<float>& foldDb, uint32_t curChunk, int64_t HxW)
{
    __ubuf__ float* ubDs = (__ubuf__ float*)dsDst.GetPhyAddr();
    __ubuf__ float* ubDb = (__ubuf__ float*)dbDst.GetPhyAddr();
    __ubuf__ float* ubFoldDs = (__ubuf__ float*)foldDs.GetPhyAddr();
    __ubuf__ float* ubFoldDb = (__ubuf__ float*)foldDb.GetPhyAddr();
    int64_t foldPoint = FindNearestPower2(CeilDiv(HxW, static_cast<int64_t>(VecLen_)));
    uint32_t outerLoopDstStride = Aligned(static_cast<int64_t>(foldPoint),
                                          static_cast<int64_t>(BLOCK_BYTES / sizeof(float)));
    uint16_t loopTimes = static_cast<uint16_t>(curChunk);
    __VEC_SCOPE__
    {
        RegTensor<float> cReg;
        RegTensor<float> dReg;
        uint32_t foldCnt = static_cast<uint32_t>(foldPoint); // UpdateMask收左值引用
        MaskReg pMask = UpdateMask<float>(foldCnt);
        UnalignRegForStore URegOutDs;
        UnalignRegForStore URegOutDb;
        for (uint16_t i = 0; i < loopTimes; i++) {
            LoadAlign(cReg, ubFoldDs + i * outerLoopDstStride);
            Reduce<AscendC::Reg::ReduceType::SUM>(dReg, cReg, pMask); // ds行和
            StoreUnAlign((__ubuf__ float*&)ubDs, dReg, URegOutDs, 1);
            LoadAlign(cReg, ubFoldDb + i * outerLoopDstStride);
            Reduce<AscendC::Reg::ReduceType::SUM>(dReg, cReg, pMask); // db行和
            StoreUnAlign((__ubuf__ float*&)ubDb, dReg, URegOutDb, 1);
        }
        StoreUnAlignPost((__ubuf__ float*&)ubDs, URegOutDs, 0);
        StoreUnAlignPost((__ubuf__ float*&)ubDb, URegOutDb, 0);
    }
}

// 折叠收尾VF（foldPoint==2*VL）：temp行两整段（各VL全满）Add+Reduce双流归约行和
// （与SmallR两段式逐序一致），StoreUnAlign流式直写ds/db块
template <typename T, typename U>
__aicore__ inline void GroupNormGradBatchGroupFullLoad<T, U>::FuseStageReduceFoldFinalTwo(
    const LocalTensor<float>& dsDst, const LocalTensor<float>& dbDst, const LocalTensor<float>& foldDs,
    const LocalTensor<float>& foldDb, uint32_t curChunk, int64_t HxW)
{
    __ubuf__ float* ubDs = (__ubuf__ float*)dsDst.GetPhyAddr();
    __ubuf__ float* ubDb = (__ubuf__ float*)dbDst.GetPhyAddr();
    __ubuf__ float* ubFoldDs = (__ubuf__ float*)foldDs.GetPhyAddr();
    __ubuf__ float* ubFoldDb = (__ubuf__ float*)foldDb.GetPhyAddr();
    int64_t foldPoint = FindNearestPower2(CeilDiv(HxW, static_cast<int64_t>(VecLen_)));
    uint32_t outerLoopDstStride = Aligned(static_cast<int64_t>(foldPoint),
                                          static_cast<int64_t>(BLOCK_BYTES / sizeof(float)));
    uint16_t loopTimes = static_cast<uint16_t>(curChunk);
    __VEC_SCOPE__
    {
        RegTensor<float> cReg;
        RegTensor<float> dReg;
        RegTensor<float> segReg;
        MaskReg pFull = CreateMask<float, MaskPattern::ALL>();
        UnalignRegForStore URegOutDs;
        UnalignRegForStore URegOutDb;
        for (uint16_t i = 0; i < loopTimes; i++) {
            LoadAlign(cReg, ubFoldDs + i * outerLoopDstStride);
            LoadAlign(segReg, ubFoldDs + i * outerLoopDstStride + VecLen_);
            Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(cReg, cReg, segReg, pFull);
            Reduce<AscendC::Reg::ReduceType::SUM>(dReg, cReg, pFull); // ds行和
            StoreUnAlign((__ubuf__ float*&)ubDs, dReg, URegOutDs, 1);
            LoadAlign(cReg, ubFoldDb + i * outerLoopDstStride);
            LoadAlign(segReg, ubFoldDb + i * outerLoopDstStride + VecLen_);
            Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(cReg, cReg, segReg, pFull);
            Reduce<AscendC::Reg::ReduceType::SUM>(dReg, cReg, pFull); // db行和
            StoreUnAlign((__ubuf__ float*&)ubDb, dReg, URegOutDb, 1);
        }
        StoreUnAlignPost((__ubuf__ float*&)ubDs, URegOutDs, 0);
        StoreUnAlignPost((__ubuf__ float*&)ubDb, URegOutDb, 0);
    }
}

// HW=1 flat批（cross，CPerG=1）：整tile为连续[gF]向量，sum=元素本身（无归约），ds/db为[gF]
// 扁平块，按VL分段纯elementwise（分段行首恒32B对齐，无逐g循环）
template <typename T, typename U>
__aicore__ inline void GroupNormGradBatchGroupFullLoad<T, U>::FuseStageFlatCross(
    const LocalTensor<T>& dyTile, const LocalTensor<T>& xTile, const LocalTensor<float>& dsDst,
    const LocalTensor<float>& dbDst, uint32_t curFlat)
{
    __ubuf__ T* ubDy = (__ubuf__ T*)dyTile.GetPhyAddr();
    __ubuf__ T* ubX = (__ubuf__ T*)xTile.GetPhyAddr();
    __ubuf__ float* ubDs = (__ubuf__ float*)dsDst.GetPhyAddr();
    __ubuf__ float* ubDb = (__ubuf__ float*)dbDst.GetPhyAddr();
    uint16_t segCnt = static_cast<uint16_t>((curFlat + VecLen_ - 1) / VecLen_);
    __VEC_SCOPE__
    {
        RegTensor<float> vregDy; // dy段（装载即cast到fp32寄存器，即db段）
        RegTensor<float> vregX;  // x段
        for (uint16_t i = 0; i < segCnt; i++) {
            uint32_t sreg = static_cast<uint32_t>(curFlat - i * VecLen_);
            MaskReg preg = UpdateMask<float>(sreg);
            int64_t off = i * VecLen_; // 段内元素偏移（分段行首恒32B对齐）
            LoadOneTensorForDtypeT<T>(ubDy, vregDy, preg, off);
            LoadOneTensorForDtypeT<T>(ubX, vregX, preg, off);
            Mul(vregX, vregX, vregDy, preg); // ds段 = x*dy（b16 cast在装载内）
            StoreAlign(ubDs + off, vregX, preg);
            StoreAlign(ubDb + off, vregDy, preg);
        }
    }
}

// HW=1 flat批（CPerG>1，g行距32B整倍数）：tile为整g行拼接的连续元素（curFlat为flat元素数），
// 逐g行elementwise直写ds/db块（行和=元素本身pass掉reduce），行距对齐走LoadOne
template <typename T, typename U>
__aicore__ inline void GroupNormGradBatchGroupFullLoad<T, U>::FuseStageFlatPerG(
    const LocalTensor<T>& dyTile, const LocalTensor<T>& xTile, const LocalTensor<float>& dsDst,
    const LocalTensor<float>& dbDst, uint32_t curFlat, uint32_t CPerG, uint32_t cpgAlignBlock)
{
    __ubuf__ T* ubDy = (__ubuf__ T*)dyTile.GetPhyAddr();
    __ubuf__ T* ubX = (__ubuf__ T*)xTile.GetPhyAddr();
    __ubuf__ float* ubDs = (__ubuf__ float*)dsDst.GetPhyAddr();
    __ubuf__ float* ubDb = (__ubuf__ float*)dbDst.GetPhyAddr();
    uint16_t gCnt = static_cast<uint16_t>(curFlat / CPerG); // 本tile整g数
    uint16_t segCnt = static_cast<uint16_t>((CPerG + VecLen_ - 1) / VecLen_); // 行内VL段数
    __VEC_SCOPE__
    {
        RegTensor<float> vregDy; // dy段（装载即cast到fp32寄存器，即db段）
        RegTensor<float> vregX;  // x段
        for (uint16_t g = 0; g < gCnt; g++) {
            uint32_t srcRow = g * CPerG;         // tile内本g行基址（同一乘法只算一次，dy/x共用）
            uint32_t dstRow = g * cpgAlignBlock; // 块内本g行基址（同一乘法只算一次，ds/db共用）
            for (uint16_t i = 0; i < segCnt; i++) {
                uint32_t sreg = static_cast<uint32_t>(CPerG - i * VecLen_);
                MaskReg preg = UpdateMask<float>(sreg);
                int64_t off = i * VecLen_; // 行内第i个VL的元素偏移
                LoadOneTensorForDtypeT<T>(ubDy, vregDy, preg, srcRow + off);
                LoadOneTensorForDtypeT<T>(ubX, vregX, preg, srcRow + off);
                Mul(vregX, vregX, vregDy, preg); // ds段 = x*dy（b16 cast在装载内）
                StoreAlign(ubDs + dstRow + off, vregX, preg);
                StoreAlign(ubDb + dstRow + off, vregDy, preg);
            }
        }
    }
}

// HW=1 flat批（CPerG>1，g行距非32B整倍数）：未对齐行距走LoadUnAlign非对齐安全装载
// （LoadUnAlignPre逐g行重臂+LoadUnAlignOneTensor分段推进，对齐路径零改动）
template <typename T, typename U>
__aicore__ inline void GroupNormGradBatchGroupFullLoad<T, U>::FuseStageFlatPerGUnalign(
    const LocalTensor<T>& dyTile, const LocalTensor<T>& xTile, const LocalTensor<float>& dsDst,
    const LocalTensor<float>& dbDst, uint32_t curFlat, uint32_t CPerG, uint32_t cpgAlignBlock)
{
    __ubuf__ T* ubDy = (__ubuf__ T*)dyTile.GetPhyAddr();
    __ubuf__ T* ubX = (__ubuf__ T*)xTile.GetPhyAddr();
    __ubuf__ float* ubDs = (__ubuf__ float*)dsDst.GetPhyAddr();
    __ubuf__ float* ubDb = (__ubuf__ float*)dbDst.GetPhyAddr();
    uint16_t gCnt = static_cast<uint16_t>(curFlat / CPerG); // 本tile整g数
    uint16_t segCnt = static_cast<uint16_t>((CPerG + VecLen_ - 1) / VecLen_); // 行内VL段数
    __VEC_SCOPE__
    {
        RegTensor<float> vregDy; // dy段（装载即cast到fp32寄存器，即db段）
        RegTensor<float> vregX;  // x段
        for (uint16_t g = 0; g < gCnt; g++) {
            uint32_t dstRow = g * cpgAlignBlock; // 块内本g行基址（同一乘法只算一次，ds/db共用）
            __ubuf__ T* rowDy = ubDy + g * CPerG; // tile内本g行基址（dy/x各自推进）
            __ubuf__ T* rowX = ubX + g * CPerG;
            UnalignRegForLoad uSrcDy;
            UnalignRegForLoad uSrcX;
            LoadUnAlignPre(uSrcDy, rowDy);
            LoadUnAlignPre(uSrcX, rowX);
            for (uint16_t i = 0; i < segCnt; i++) {
                uint32_t sreg = static_cast<uint32_t>(CPerG - i * VecLen_);
                MaskReg preg = UpdateMask<float>(sreg);
                int64_t off = i * VecLen_; // 行内第i个VL的元素偏移
                LoadUnAlignOneTensor<T>(rowDy, vregDy, uSrcDy, preg, static_cast<uint32_t>(VecLen_));
                LoadUnAlignOneTensor<T>(rowX, vregX, uSrcX, preg, static_cast<uint32_t>(VecLen_));
                Mul(vregX, vregX, vregDy, preg); // ds段 = x*dy（b16 cast+unpack在装载内）
                StoreAlign(ubDs + dstRow + off, vregX, preg);
                StoreAlign(ubDb + dstRow + off, vregDy, preg);
            }
        }
    }
}

// mean/rstd整行搬入并落到fp32行：U=fp32时CopyUB2UB过渡（CastToFp32From对fp32为空操作，直接
// 写入独立行前需经Que tensor过渡），U=b16时cast
template <typename T, typename U>
__aicore__ inline void GroupNormGradBatchGroupFullLoad<T, U>::FuseStageLoadNgRow(
    TQue<QuePosition::VECIN, 2>& inQueue, const GlobalTensor<U>& srcGM, uint32_t curG,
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
__aicore__ inline void GroupNormGradBatchGroupFullLoad<T, U>::FuseStageCastGammaToF32(
    const LocalTensor<float>& gammaF32, const LocalTensor<U>& gammaBlock, uint32_t curG, uint32_t CPerG,
                                                    uint32_t cpgAlignBlock)
{
    if (CPerG == 1) {
        // CPerG=1特化：[gF]连续向量（pitch=1），整段一次cast
        if constexpr (IsSameType<U, float>::value) {
            CopyUB2UB(gammaF32, gammaBlock, curG);
        } else {
            CastToFp32From(gammaF32, gammaBlock, curG);
        }
        return;
    }
    for (uint32_t gi = 0; gi < curG; gi++) {
        uint32_t gRowOff = gi * cpgAlignBlock; // 本g行偏移（每g一次乘，dst/src两块共用）
        if constexpr (IsSameType<U, float>::value) {
            CopyUB2UB(gammaF32[gRowOff], gammaBlock[gRowOff], CPerG);
        } else {
            CastToFp32From(gammaF32[gRowOff], gammaBlock[gRowOff], CPerG);
        }
    }
}

// dgamma中间量：dgamma[g][c]=(ds[g][c]-db[g][c]*mean[g])*rstd[g]（mean/rstd按行取单元素
// BRC广播；Neg+MulAddDst构成FMA，括号次序与batch_group_recompute家族逐序一致），计算写入outQue tensor后
// 搬出GM（GM行距CPerG、UB行距CpgAlignBlock）；N=1高速分支由调用点分派直出（原始体零改动）
template <typename T, typename U>
__aicore__ inline void GroupNormGradBatchGroupFullLoad<T, U>::FuseStageComputeDgammaBlock(
    int64_t ncStart, const LocalTensor<float>& dsBlock, const LocalTensor<float>& dbBlock,
    const LocalTensor<float>& meanF32, const LocalTensor<float>& rstdF32, uint32_t curG, uint32_t CPerG,
    uint32_t cpgAlignBlock)
{
    LocalTensor<float> dgammaBlock = outQueueDgamma.AllocTensor<float>();
    __ubuf__ float* ubDs = (__ubuf__ float*)dsBlock.GetPhyAddr();
    __ubuf__ float* ubDb = (__ubuf__ float*)dbBlock.GetPhyAddr();
    __ubuf__ float* ubMean = (__ubuf__ float*)meanF32.GetPhyAddr();
    __ubuf__ float* ubRstd = (__ubuf__ float*)rstdF32.GetPhyAddr();
    __ubuf__ float* ubDgamma = (__ubuf__ float*)dgammaBlock.GetPhyAddr();
    if (CPerG == 1) {
        // CPerG=1特化：ds/db/mean/rstd/dgamma均为[gF]连续向量——沿g尺度向量化（mean/rstd按段
        // 向量装载，无BRC），dgamma=(ds-db*mean)*rstd逐元素（Neg+MulAddDst+Mul与逐行路径
        // 逐序一致），1D搬出wsDg
        uint16_t segCnt = static_cast<uint16_t>((curG + VecLen_ - 1) / VecLen_);
        __VEC_SCOPE__
        {
            RegTensor<float> dsReg;
            RegTensor<float> dbReg;
            RegTensor<float> meanReg;
            RegTensor<float> rstdReg;
            for (uint16_t i = 0; i < segCnt; i++) {
                uint32_t sreg = static_cast<uint32_t>(curG - i * VecLen_);
                MaskReg preg = UpdateMask<float>(sreg);
                int64_t off = i * VecLen_; // 段内元素偏移
                LoadAlign(dsReg, ubDs + off);
                LoadAlign(dbReg, ubDb + off);
                LoadAlign(meanReg, ubMean + off);
                LoadAlign(rstdReg, ubRstd + off);
                // dgamma=(ds-db*mean)*rstd：Neg+MulAddDst构成FMA（括号次序与batch_group_recompute家族逐序一致）
                Neg(dbReg, dbReg, preg);
                MulAddDst(dsReg, dbReg, meanReg, preg);
                Mul(dsReg, dsReg, rstdReg, preg);
                StoreAlign(ubDgamma + off, dsReg, preg);
            }
        }
        outQueueDgamma.EnQue(dgammaBlock);
        dgammaBlock = outQueueDgamma.DeQue<float>();
        CopyOut(dgWorkspaceGM[ncStart], dgammaBlock, curG);
        outQueueDgamma.FreeTensor(dgammaBlock);
        return;
    }
    uint16_t loopCnt = static_cast<uint16_t>((CPerG + VecLen_ - 1) / VecLen_);
    __VEC_SCOPE__
    {
        RegTensor<float> dsReg;
        RegTensor<float> dbReg;
        RegTensor<float> meanReg;
        RegTensor<float> rstdReg;
        for (uint16_t g = 0; g < static_cast<uint16_t>(curG); g++) {
            uint32_t gRowOff = g * cpgAlignBlock; // 本g行偏移（每g一次乘，ds/db/dgamma三块共用）
            // mean/rstd按行取单元素BRC广播（vector方式）
            LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(meanReg, ubMean + g);
            LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(rstdReg, ubRstd + g);
            uint32_t sreg = static_cast<uint32_t>(CPerG);
            for (uint16_t i = 0; i < loopCnt; i++) {
                MaskReg preg = UpdateMask<float>(sreg);
                int64_t off = gRowOff + i * VecLen_; // 行内第i个VL的元素偏移（同一乘加只算一次）
                LoadAlign(dsReg, ubDs + off);
                LoadAlign(dbReg, ubDb + off);
                // dgamma=(ds-db*mean)*rstd：Neg+MulAddDst构成FMA（括号次序与batch_group_recompute家族逐序一致）
                Neg(dbReg, dbReg, preg);                // dbReg = 0 - db
                MulAddDst(dsReg, dbReg, meanReg, preg); // dsReg = (-db)*mean + ds = ds - db*mean
                Mul(dsReg, dsReg, rstdReg, preg);       // dsReg = (ds - db*mean) * rstd
                StoreAlign(ubDgamma + off, dsReg, preg);
            }
        }
    }
    outQueueDgamma.EnQue(dgammaBlock);
    dgammaBlock = outQueueDgamma.DeQue<float>();
    CopyOut(dgWorkspaceGM[ncStart], dgammaBlock, curG, CPerG, CPerG, cpgAlignBlock);
    outQueueDgamma.FreeTensor(dgammaBlock);
}

// db块经outQue搬出到GM（CopyUB2UB过渡到Que tensor，EnQue/DeQue管理V->MTE3同步；块内
// [curG,CpgAlignBlock]区域连续，行padding不被CopyOut读出）；N=1高速分支由调用点分派直出
// （原始体零改动）
template <typename T, typename U>
__aicore__ inline void GroupNormGradBatchGroupFullLoad<T, U>::FuseStageCopyOutDbBlock(int64_t ncStart,
                                                                                  const LocalTensor<float>& dbBlock,
                                                                                  uint32_t curG, uint32_t CPerG,
                                                                                  uint32_t cpgAlignBlock)
{
    LocalTensor<float> dbOut = outQueueDb.AllocTensor<float>();
    CopyUB2UB(dbOut, dbBlock, curG * cpgAlignBlock);
    outQueueDb.EnQue(dbOut);
    dbOut = outQueueDb.DeQue<float>();
    if (CPerG == 1) {
        CopyOut(dbWorkspaceGM[ncStart], dbOut, curG); // CPerG=1：[gF]连续，1D直搬wsDb
    } else {
        CopyOut(dbWorkspaceGM[ncStart], dbOut, curG, CPerG, CPerG, cpgAlignBlock);
    }
    outQueueDb.FreeTensor(dbOut);
}

// N=1高速分支dgamma直出：dgamma[g][c]=(ds[g][c]-db[g][c]*mean[g])*rstd[g]（计算括号次序与通用
// 路径逐序一致），计算结果直接StoreOneTensorForDtypeT落U经outQueueDgamma（fp32口径buffer，U半量
// 富余）搬出dgammaOut（cStart行基址、GM行距CPerG与wsDg逐字同构——N=1时NC偏移即C偏移）；cast与
// stage4的VFCastFloat2T同castTrait位级等价，wsDg不再落GM（stage4整体跳过）
template <typename T, typename U>
__aicore__ __attribute__((noinline)) void GroupNormGradBatchGroupFullLoad<T, U>::FuseStageDgammaN1Direct(
    int64_t cStart, const LocalTensor<float>& dsBlock, const LocalTensor<float>& dbBlock,
    const LocalTensor<float>& meanF32, const LocalTensor<float>& rstdF32, uint32_t curG, uint32_t CPerG,
    uint32_t cpgAlignBlock)
{
    LocalTensor<U> dgammaBlock = outQueueDgamma.AllocTensor<U>();
    __ubuf__ float* ubDs = (__ubuf__ float*)dsBlock.GetPhyAddr();
    __ubuf__ float* ubDb = (__ubuf__ float*)dbBlock.GetPhyAddr();
    __ubuf__ float* ubMean = (__ubuf__ float*)meanF32.GetPhyAddr();
    __ubuf__ float* ubRstd = (__ubuf__ float*)rstdF32.GetPhyAddr();
    __ubuf__ U* ubDgamma = (__ubuf__ U*)dgammaBlock.GetPhyAddr();
    if (CPerG == 1) {
        // CPerG=1特化：ds/db/mean/rstd/dgamma均为[gF]连续向量——沿g尺度向量化（mean/rstd向量
        // 装载，无BRC），dgamma直落U后1D直搬dgammaOut
        uint16_t segCnt = static_cast<uint16_t>((curG + VecLen_ - 1) / VecLen_);
        __VEC_SCOPE__
        {
            RegTensor<float> dsReg;
            RegTensor<float> dbReg;
            RegTensor<float> meanReg;
            RegTensor<float> rstdReg;
            for (uint16_t i = 0; i < segCnt; i++) {
                uint32_t sreg = static_cast<uint32_t>(curG - i * VecLen_);
                MaskReg preg = UpdateMask<float>(sreg);
                int64_t off = i * VecLen_; // 段内元素偏移
                LoadAlign(dsReg, ubDs + off);
                LoadAlign(dbReg, ubDb + off);
                LoadAlign(meanReg, ubMean + off);
                LoadAlign(rstdReg, ubRstd + off);
                // dgamma=(ds-db*mean)*rstd：Neg+MulAddDst构成FMA（括号次序与通用路径逐序一致）
                Neg(dbReg, dbReg, preg);
                MulAddDst(dsReg, dbReg, meanReg, preg);
                Mul(dsReg, dsReg, rstdReg, preg);
                StoreOneTensorForDtypeT<U>(ubDgamma, dsReg, preg, static_cast<uint32_t>(off));
            }
        }
        outQueueDgamma.EnQue(dgammaBlock);
        dgammaBlock = outQueueDgamma.DeQue<U>();
        CopyOut(dgammaOutTensorGM[cStart], dgammaBlock, curG);
        outQueueDgamma.FreeTensor(dgammaBlock);
        return;
    }
    uint16_t loopCnt = static_cast<uint16_t>((CPerG + VecLen_ - 1) / VecLen_);
    __VEC_SCOPE__
    {
        RegTensor<float> dsReg;
        RegTensor<float> dbReg;
        RegTensor<float> meanReg;
        RegTensor<float> rstdReg;
        for (uint16_t g = 0; g < static_cast<uint16_t>(curG); g++) {
            uint32_t gRowOff = g * cpgAlignBlock; // 本g行偏移（每g一次乘，ds/db/dgamma三块共用）
            // mean/rstd按行取单元素BRC广播（vector方式）
            LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(meanReg, ubMean + g);
            LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(rstdReg, ubRstd + g);
            uint32_t sreg = static_cast<uint32_t>(CPerG);
            for (uint16_t i = 0; i < loopCnt; i++) {
                MaskReg preg = UpdateMask<float>(sreg);
                int64_t off = gRowOff + i * VecLen_; // 行内第i个VL的元素偏移（同一乘加只算一次）
                LoadAlign(dsReg, ubDs + off);
                LoadAlign(dbReg, ubDb + off);
                // dgamma=(ds-db*mean)*rstd：Neg+MulAddDst构成FMA（括号次序与通用路径逐序一致）
                Neg(dbReg, dbReg, preg);
                MulAddDst(dsReg, dbReg, meanReg, preg);
                Mul(dsReg, dsReg, rstdReg, preg);
                StoreOneTensorForDtypeT<U>(ubDgamma, dsReg, preg, static_cast<uint32_t>(off));
            }
        }
    }
    outQueueDgamma.EnQue(dgammaBlock);
    dgammaBlock = outQueueDgamma.DeQue<U>();
    CopyOut(dgammaOutTensorGM[cStart], dgammaBlock, curG, CPerG, CPerG, cpgAlignBlock);
    outQueueDgamma.FreeTensor(dgammaBlock);
}

// N=1高速分支dbeta直出：db块（先于乘gamma的原始值即最终输出）直接StoreOneTensorForDtypeT落U经
// outQueueDb（fp32口径buffer，U半量富余）搬出dbetaOut（cStart行基址、GM行距CPerG与wsDb逐字同构
// ——N=1时NC偏移即C偏移）；原wsDb落GM+stage4读回归约在N=1退化为恒等
template <typename T, typename U>
__aicore__ __attribute__((noinline)) void GroupNormGradBatchGroupFullLoad<T, U>::FuseStageDbN1Direct(int64_t cStart,
                                                                               const LocalTensor<float>& dbBlock,
                                                                               uint32_t curG, uint32_t CPerG,
                                                                               uint32_t cpgAlignBlock)
{
    LocalTensor<U> dbOut = outQueueDb.AllocTensor<U>();
    __ubuf__ float* ubDb = (__ubuf__ float*)dbBlock.GetPhyAddr();
    __ubuf__ U* ubOut = (__ubuf__ U*)dbOut.GetPhyAddr();
    if (CPerG == 1) {
        // CPerG=1特化：[gF]连续向量沿g尺度向量化，1D直搬dbetaOut
        uint16_t segCnt = static_cast<uint16_t>((curG + VecLen_ - 1) / VecLen_);
        __VEC_SCOPE__
        {
            RegTensor<float> dbReg;
            for (uint16_t i = 0; i < segCnt; i++) {
                uint32_t sreg = static_cast<uint32_t>(curG - i * VecLen_);
                MaskReg preg = UpdateMask<float>(sreg);
                LoadAlign(dbReg, ubDb + i * VecLen_);
                StoreOneTensorForDtypeT<U>(ubOut, dbReg, preg, i * VecLen_);
            }
        }
        outQueueDb.EnQue(dbOut);
        dbOut = outQueueDb.DeQue<U>();
        CopyOut(dbetaOutTensorGM[cStart], dbOut, curG);
        outQueueDb.FreeTensor(dbOut);
        return;
    }
    uint16_t loopCnt = static_cast<uint16_t>((CPerG + VecLen_ - 1) / VecLen_);
    __VEC_SCOPE__
    {
        RegTensor<float> dbReg;
        for (uint16_t g = 0; g < static_cast<uint16_t>(curG); g++) {
            uint32_t sreg = static_cast<uint32_t>(CPerG);
            for (uint16_t i = 0; i < loopCnt; i++) {
                MaskReg preg = UpdateMask<float>(sreg);
                int64_t off = g * cpgAlignBlock + i * VecLen_; // 行内第i个VL的元素偏移
                LoadAlign(dbReg, ubDb + off);
                StoreOneTensorForDtypeT<U>(ubOut, dbReg, preg, static_cast<uint32_t>(off));
            }
        }
    }
    outQueueDb.EnQue(dbOut);
    dbOut = outQueueDb.DeQue<U>();
    CopyOut(dbetaOutTensorGM[cStart], dbOut, curG, CPerG, CPerG, cpgAlignBlock);
    outQueueDb.FreeTensor(dbOut);
}

// 数据块原位乘gamma（逐行物化乘积，reduce阶段纯求和）：block[g][:] *= gammaF32[g][:]
template <typename T, typename U>
__aicore__ inline void GroupNormGradBatchGroupFullLoad<T, U>::FuseStageMulBlockByGamma(const LocalTensor<float>& block,
                                                                                    const LocalTensor<float>& gammaF32,
                                                                                    uint32_t curG, uint32_t CPerG,
                                                                                    uint32_t cpgAlignBlock)
{
    __ubuf__ float* ubBlock = (__ubuf__ float*)block.GetPhyAddr();
    __ubuf__ float* ubGamma = (__ubuf__ float*)gammaF32.GetPhyAddr();
    if (CPerG == 1) {
        // CPerG=1特化：block/gamma均为[gF]连续向量，沿g尺度向量化乘（无BRC、无行loop）
        uint16_t segCnt = static_cast<uint16_t>((curG + VecLen_ - 1) / VecLen_);
        __VEC_SCOPE__
        {
            RegTensor<float> vReg;
            RegTensor<float> gammaReg;
            for (uint16_t i = 0; i < segCnt; i++) {
                uint32_t sreg = static_cast<uint32_t>(curG - i * VecLen_);
                MaskReg preg = UpdateMask<float>(sreg);
                int64_t off = i * VecLen_; // 段内元素偏移
                LoadAlign(vReg, ubBlock + off);
                LoadAlign(gammaReg, ubGamma + off);
                Mul(vReg, vReg, gammaReg, preg);
                StoreAlign(ubBlock + off, vReg, preg);
            }
        }
        return;
    }
    uint16_t loopCnt = static_cast<uint16_t>((CPerG + VecLen_ - 1) / VecLen_);
    __VEC_SCOPE__
    {
        RegTensor<float> vReg;
        RegTensor<float> gammaReg;
        for (uint16_t g = 0; g < static_cast<uint16_t>(curG); g++) {
            uint32_t gRowOff = g * cpgAlignBlock; // 本g行偏移（每g一次乘，block/gamma两块共用）
            uint32_t sreg = static_cast<uint32_t>(CPerG);
            for (uint16_t i = 0; i < loopCnt; i++) {
                MaskReg preg = UpdateMask<float>(sreg);
                int64_t off = gRowOff + i * VecLen_; // 行内第i个VL的元素偏移（同一乘加只算一次）
                LoadAlign(vReg, ubBlock + off);
                LoadAlign(gammaReg, ubGamma + off);
                Mul(vReg, vReg, gammaReg, preg);
                StoreAlign(ubBlock + off, vReg, preg);
            }
        }
    }
}

// c2/c3行计算（与batch_group_recompute BatchGroupRecomputeComputeC2C3Rows逐序一致，本模板独立持有；显式使用vector的
// Neg+MulAddDst构成FMA结构，括号与标量版逐序一致，不得改写结合方式）：
//   c2 = (sum2*mean + (0 - sum1)) * rstd * rstd * rstd * s
//   c3 = (0 - c2) * mean + (0 - sum2*rstd*s)
template <typename T, typename U>
__aicore__ inline void GroupNormGradBatchGroupFullLoad<T, U>::FuseStageComputeC2C3Rows(
    const LocalTensor<float>& sum1Res, const LocalTensor<float>& sum2Res, const LocalTensor<float>& meanF32,
    const LocalTensor<float>& rstdF32, const LocalTensor<float>& c2Res, const LocalTensor<float>& c3Res,
    const uint32_t ngCount, const float s)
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
            int64_t off = i * VecLen_; // 行内第i个VL的元素偏移（同一乘法只算一次，6处共用）
            LoadAlign(vSum1, ubSum1 + off);
            LoadAlign(vSum2, ubSum2 + off);
            LoadAlign(vMean, ubMean + off);
            LoadAlign(vRstd, ubRstd + off);
            // c2 = (sum2*mean + (0 - sum1)) * rstd * rstd * rstd * s
            Neg(vC2, vSum1, preg);              // vC2 = 0 - sum1（vector neg）
            MulAddDst(vC2, vSum2, vMean, preg); // vC2 = sum2*mean + vC2（FMA）
            Mul(vC2, vC2, vRstd, preg);
            Mul(vC2, vC2, vRstd, preg);
            Mul(vC2, vC2, vRstd, preg);
            Muls(vC2, vC2, s, preg);
            StoreAlign(ubC2 + off, vC2, preg);
            // c3 = (0 - c2)*mean + (0 - sum2*rstd*s)
            Neg(vT, vC2, preg);             // vT = 0 - c2
            Mul(vU, vSum2, vRstd, preg);    // vU = sum2*rstd
            Muls(vU, vU, s, preg);          // vU = sum2*rstd*s
            Neg(vU, vU, preg);              // vU = 0 - (sum2*rstd*s)
            MulAddDst(vU, vT, vMean, preg); // vU = vT*mean + vU（FMA）
            StoreAlign(ubC3 + off, vU, preg);
        }
    }
}

// dx tile VF族impl（域判别调度层）：dx = x*c2 + dy*(rstd*gamma) + c3（Mul+MulAddDst+Add，FMA
// 结构与batch_group_recompute Stage3ComputeDxBlock/家族ComputeDxRows逐序一致）。域判别集中本impl函数scalar层
// 条件判断，下发纯原语流分支VF（__VEC_SCOPE__内零运行时if——VF为直接硬件原语流，运行时分支
// 严重增加开销）：HW=1 flat批（dy/x/dx为[curChunk]连续段，无HW方向loop与逐元素BRC）按CPerG分
// cross（CPerG=1，rstd/c2/c3/gamma均为[gF]扁平向量，向量装载替代逐g BRC，全段elementwise）/
// 对齐逐g/未对齐逐g（LoadUnAlign装载，rstd/c2/c3按g单数BRC）；HW>1分CPerG=1行向量化（逐行
// 单数BRC，HW方向向量化）与通用per-c（逐c单数BRC，for HW单次一个VL）
template <typename T, typename U>
__aicore__ inline void GroupNormGradBatchGroupFullLoad<T, U>::FuseStageComputeDxTileImpl(
    const LocalTensor<T>& dyTile, const LocalTensor<T>& xTile, const LocalTensor<T>& dxTensor,
    const LocalTensor<float>& gammaF32, const LocalTensor<float>& rstdF32, const LocalTensor<float>& c2Row,
    const LocalTensor<float>& c3Row, uint32_t gi, uint32_t cOff, uint32_t curChunk, int64_t HxW,
    uint32_t hwAlign, uint32_t gRowOff, uint32_t CPerG)
{
    if (HxW == 1) {
        if (CPerG == 1) {
            FuseStageDxFlatCross(dyTile, xTile, dxTensor, gammaF32, rstdF32, c2Row, c3Row, gi, curChunk,
                                 gRowOff); // cross：[gF]扁平向量整段批向量化
            return;
        }
        if ((CPerG * sizeof(T)) % BLOCK_BYTES != 0) {
            FuseStageDxFlatPerGUnalign(dyTile, xTile, dxTensor, gammaF32, rstdF32, c2Row, c3Row, gi, cOff,
                                       curChunk, gRowOff); // 未对齐行距：LoadUnAlign装载
            return;
        }
        FuseStageDxFlatPerG(dyTile, xTile, dxTensor, gammaF32, rstdF32, c2Row, c3Row, gi, cOff, curChunk,
                            gRowOff); // 对齐行距：LoadOne/StoreOne原路
        return;
    }
    if (CPerG == 1) {
        if (hwAlign == static_cast<uint32_t>(HxW) && (HxW * static_cast<int64_t>(sizeof(T))) % BLOCK_BYTES != 0) {
            FuseStageDxRowsC1Flat(dyTile, xTile, dxTensor, gammaF32, rstdF32, c2Row, c3Row, gi, curChunk,
                                 HxW, gRowOff); // 大行未对齐flat域：行pitch=HxW非对齐原语
            return;
        }
        FuseStageDxRowsC1(dyTile, xTile, dxTensor, gammaF32, rstdF32, c2Row, c3Row, gi, curChunk, HxW,
                          hwAlign, gRowOff); // 行向量化：逐行单数BRC后HW方向向量化
        return;
    }
    if (hwAlign == static_cast<uint32_t>(HxW) && (HxW * static_cast<int64_t>(sizeof(T))) % BLOCK_BYTES != 0) {
        FuseStageDxPerCFlat(dyTile, xTile, dxTensor, gammaF32, rstdF32, c2Row, c3Row, gi, cOff, curChunk,
                           HxW, gRowOff); // 大行未对齐flat域：行pitch=HxW非对齐原语
        return;
    }
    FuseStageDxPerC(dyTile, xTile, dxTensor, gammaF32, rstdF32, c2Row, c3Row, gi, cOff, curChunk, HxW,
                    hwAlign, gRowOff); // 通用per-c：逐c单数BRC，for HW单次一个VL
}

// HW=1 flat批（cross，CPerG=1）：整tile为连续[gF]向量，sum=元素本身（无归约），ds/db为[gF]
// 扁平向量（本批起点gi起curChunk个），向量装载替代逐g BRC，全段elementwise，dx tile flat
// 分段直写（分段行首恒32B对齐）
template <typename T, typename U>
__aicore__ inline void GroupNormGradBatchGroupFullLoad<T, U>::FuseStageDxFlatCross(
    const LocalTensor<T>& dyTile, const LocalTensor<T>& xTile, const LocalTensor<T>& dxTensor,
    const LocalTensor<float>& gammaF32, const LocalTensor<float>& rstdF32, const LocalTensor<float>& c2Row,
    const LocalTensor<float>& c3Row, uint32_t gi, uint32_t curChunk, uint32_t gRowOff)
{
    __ubuf__ T* ubDy = (__ubuf__ T*)dyTile.GetPhyAddr();
    __ubuf__ T* ubX = (__ubuf__ T*)xTile.GetPhyAddr();
    __ubuf__ T* ubDx = (__ubuf__ T*)dxTensor.GetPhyAddr();
    __ubuf__ float* ubGamma = (__ubuf__ float*)gammaF32.GetPhyAddr();
    __ubuf__ float* ubRstd = (__ubuf__ float*)rstdF32.GetPhyAddr();
    __ubuf__ float* ubC2 = (__ubuf__ float*)c2Row.GetPhyAddr();
    __ubuf__ float* ubC3 = (__ubuf__ float*)c3Row.GetPhyAddr();
    uint16_t segCnt = static_cast<uint16_t>((curChunk + VecLen_ - 1) / VecLen_);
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
            uint32_t sreg = static_cast<uint32_t>(curChunk - i * VecLen_);
            MaskReg preg = UpdateMask<float>(sreg);
            int64_t off = i * VecLen_; // 段内元素偏移
            LoadOneTensorForDtypeT<T>(ubDy, vregDy, preg, off);   // dy/x tile flat对齐分段
            LoadOneTensorForDtypeT<T>(ubX, vregX, preg, off);
            LoadOneTensorForDtypeT<float>(ubRstd, rstdReg, preg, gi + off); // [gF]行flat对齐分段
            LoadOneTensorForDtypeT<float>(ubC2, c2Reg, preg, gi + off);
            LoadOneTensorForDtypeT<float>(ubC3, c3Reg, preg, gi + off);
            LoadOneTensorForDtypeT<float>(ubGamma, gammaReg, preg, gRowOff + off);
            // dx = x*c2 + dy*(rstd*gamma) + c3（Mul+MulAddDst+Add，与逐元素路径逐序一致）
            Mul(rstdGammaReg, gammaReg, rstdReg, preg);
            Mul(vregX, vregX, c2Reg, preg);
            MulAddDst(vregX, vregDy, rstdGammaReg, preg);
            Add(vregX, vregX, c3Reg, preg);
            StoreOneTensorForDtypeT<T>(ubDx, vregX, preg, off);
        }
    }
}

// HW=1 flat批对齐逐g（CPerG>1且g行距32B整倍数）：c2/c3/rstd按g单数BRC（每chunk一次，摊到
// curChunk个元素）、gamma按(g,c)向量装载（块行pitch恒对齐）、dy/x/dx走LoadOne/StoreOne原路径
template <typename T, typename U>
__aicore__ inline void GroupNormGradBatchGroupFullLoad<T, U>::FuseStageDxFlatPerG(
    const LocalTensor<T>& dyTile, const LocalTensor<T>& xTile, const LocalTensor<T>& dxTensor,
    const LocalTensor<float>& gammaF32, const LocalTensor<float>& rstdF32, const LocalTensor<float>& c2Row,
    const LocalTensor<float>& c3Row, uint32_t gi, uint32_t cOff, uint32_t curChunk, uint32_t gRowOff)
{
    __ubuf__ T* ubDy = (__ubuf__ T*)dyTile.GetPhyAddr();
    __ubuf__ T* ubX = (__ubuf__ T*)xTile.GetPhyAddr();
    __ubuf__ T* ubDx = (__ubuf__ T*)dxTensor.GetPhyAddr();
    __ubuf__ float* ubGamma = (__ubuf__ float*)gammaF32.GetPhyAddr();
    __ubuf__ float* ubRstd = (__ubuf__ float*)rstdF32.GetPhyAddr();
    __ubuf__ float* ubC2 = (__ubuf__ float*)c2Row.GetPhyAddr();
    __ubuf__ float* ubC3 = (__ubuf__ float*)c3Row.GetPhyAddr();
    uint16_t segCnt = static_cast<uint16_t>((curChunk + VecLen_ - 1) / VecLen_);
    __VEC_SCOPE__
    {
        RegTensor<float> vregX;
        RegTensor<float> vregDy;
        RegTensor<float> rstdReg;
        RegTensor<float> c2Reg;
        RegTensor<float> c3Reg;
        RegTensor<float> gammaReg;
        RegTensor<float> rstdGammaReg;
        // c2/c3/rstd按g单数BRC到VL（组内单元素广播，全chunk共用）
        LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(rstdReg, ubRstd + gi);
        LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(c2Reg, ubC2 + gi);
        LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(c3Reg, ubC3 + gi);
        for (uint16_t i = 0; i < segCnt; i++) {
            uint32_t sreg = static_cast<uint32_t>(curChunk - i * VecLen_);
            MaskReg preg = UpdateMask<float>(sreg);
            int64_t off = i * VecLen_; // 段内元素偏移
            LoadOneTensorForDtypeT<T>(ubDy, vregDy, preg, off);
            LoadOneTensorForDtypeT<T>(ubX, vregX, preg, off);
            LoadAlign(gammaReg, ubGamma + gRowOff + cOff + off); // gamma块行pitch恒对齐
            // dx = x*c2 + dy*(rstd*gamma) + c3（Mul+MulAddDst+Add，与逐元素路径逐序一致）
            Mul(rstdGammaReg, gammaReg, rstdReg, preg);
            Mul(vregX, vregX, c2Reg, preg);
            MulAddDst(vregX, vregDy, rstdGammaReg, preg);
            Add(vregX, vregX, c3Reg, preg);
            StoreOneTensorForDtypeT<T>(ubDx, vregX, preg, off);
        }
    }
}

// HW=1 flat批未对齐逐g（CPerG>1且g行距非32B整倍数）：dy/x走LoadUnAlign非对齐安全装载
// （LoadUnAlignPre重臂+LoadUnAlignOneTensor分段推进），dx切片由调用方padded布局
// （行距cpgAlignBlock恒对齐）走StoreOne原路
template <typename T, typename U>
__aicore__ inline void GroupNormGradBatchGroupFullLoad<T, U>::FuseStageDxFlatPerGUnalign(
    const LocalTensor<T>& dyTile, const LocalTensor<T>& xTile, const LocalTensor<T>& dxTensor,
    const LocalTensor<float>& gammaF32, const LocalTensor<float>& rstdF32, const LocalTensor<float>& c2Row,
    const LocalTensor<float>& c3Row, uint32_t gi, uint32_t cOff, uint32_t curChunk, uint32_t gRowOff)
{
    __ubuf__ T* ubDy = (__ubuf__ T*)dyTile.GetPhyAddr();
    __ubuf__ T* ubX = (__ubuf__ T*)xTile.GetPhyAddr();
    __ubuf__ T* ubDx = (__ubuf__ T*)dxTensor.GetPhyAddr();
    __ubuf__ float* ubGamma = (__ubuf__ float*)gammaF32.GetPhyAddr();
    __ubuf__ float* ubRstd = (__ubuf__ float*)rstdF32.GetPhyAddr();
    __ubuf__ float* ubC2 = (__ubuf__ float*)c2Row.GetPhyAddr();
    __ubuf__ float* ubC3 = (__ubuf__ float*)c3Row.GetPhyAddr();
    uint16_t segCnt = static_cast<uint16_t>((curChunk + VecLen_ - 1) / VecLen_);
    __VEC_SCOPE__
    {
        RegTensor<float> vregX;
        RegTensor<float> vregDy;
        RegTensor<float> rstdReg;
        RegTensor<float> c2Reg;
        RegTensor<float> c3Reg;
        RegTensor<float> gammaReg;
        RegTensor<float> rstdGammaReg;
        // c2/c3/rstd按g单数BRC到VL（组内单元素广播，全chunk共用）
        LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(rstdReg, ubRstd + gi);
        LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(c2Reg, ubC2 + gi);
        LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(c3Reg, ubC3 + gi);
        // dy/x非对齐装载（行指针各自推进）
        UnalignRegForLoad uSrcDy;
        UnalignRegForLoad uSrcX;
        LoadUnAlignPre(uSrcDy, ubDy);
        LoadUnAlignPre(uSrcX, ubX);
        for (uint16_t i = 0; i < segCnt; i++) {
            uint32_t sreg = static_cast<uint32_t>(curChunk - i * VecLen_);
            MaskReg preg = UpdateMask<float>(sreg);
            int64_t off = i * VecLen_; // 段内元素偏移
            LoadUnAlignOneTensor<T>(ubDy, vregDy, uSrcDy, preg, static_cast<uint32_t>(VecLen_));
            LoadUnAlignOneTensor<T>(ubX, vregX, uSrcX, preg, static_cast<uint32_t>(VecLen_));
            LoadAlign(gammaReg, ubGamma + gRowOff + cOff + off); // gamma块行pitch恒对齐
            // dx = x*c2 + dy*(rstd*gamma) + c3（Mul+MulAddDst+Add，与逐元素路径逐序一致）
            Mul(rstdGammaReg, gammaReg, rstdReg, preg);
            Mul(vregX, vregX, c2Reg, preg);
            MulAddDst(vregX, vregDy, rstdGammaReg, preg);
            Add(vregX, vregX, c3Reg, preg);
            StoreOneTensorForDtypeT<T>(ubDx, vregX, preg, off);
        }
    }
}
// CPerG=1行向量化（HW>1，仅g批路径可达）：沿(gF,HW)尺度——每行一个g（行r对应g=gi+r），
// rstd/c2/c3/gamma按行首单数BRC（每行4次摊到HxW个元素），HW方向向量化
template <typename T, typename U>
__aicore__ inline void GroupNormGradBatchGroupFullLoad<T, U>::FuseStageDxRowsC1(
    const LocalTensor<T>& dyTile, const LocalTensor<T>& xTile, const LocalTensor<T>& dxTensor,
    const LocalTensor<float>& gammaF32, const LocalTensor<float>& rstdF32, const LocalTensor<float>& c2Row,
    const LocalTensor<float>& c3Row, uint32_t gi, uint32_t curChunk, int64_t HxW, uint32_t hwAlign,
    uint32_t gRowOff)
{
    __ubuf__ T* ubDy = (__ubuf__ T*)dyTile.GetPhyAddr();
    __ubuf__ T* ubX = (__ubuf__ T*)xTile.GetPhyAddr();
    __ubuf__ T* ubDx = (__ubuf__ T*)dxTensor.GetPhyAddr();
    __ubuf__ float* ubGamma = (__ubuf__ float*)gammaF32.GetPhyAddr();
    __ubuf__ float* ubRstd = (__ubuf__ float*)rstdF32.GetPhyAddr();
    __ubuf__ float* ubC2 = (__ubuf__ float*)c2Row.GetPhyAddr();
    __ubuf__ float* ubC3 = (__ubuf__ float*)c3Row.GetPhyAddr();
    uint16_t hwSegCnt = static_cast<uint16_t>((HxW + VecLen_ - 1) / VecLen_);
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
        for (uint16_t r = 0; r < static_cast<uint16_t>(curChunk); r++) {
            uint32_t rowOff = r * hwAlign; // 行偏移（同一乘法只算一次）
            // 本g（g=gi+r）的rstd/c2/c3/gamma单数BRC（CPerG=1即每g一个gamma）
            LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(rstdReg, ubRstd + gi + r);
            LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(c2Reg, ubC2 + gi + r);
            LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(c3Reg, ubC3 + gi + r);
            LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(gammaReg, ubGamma + gRowOff + r);
            Mul(rstdGammaReg, gammaReg, rstdReg, pregAll);
            for (uint16_t i = 0; i < hwSegCnt; i++) {
                uint32_t sreg = static_cast<uint32_t>(HxW - i * VecLen_);
                MaskReg preg = UpdateMask<float>(sreg);
                int64_t off = i * VecLen_; // 行内第i个VL的元素偏移
                LoadOneTensorForDtypeT<T>(ubDy + rowOff, vregDy, preg, off);
                LoadOneTensorForDtypeT<T>(ubX + rowOff, vregX, preg, off);
                // dx = x*c2 + dy*(rstd*gamma) + c3（Mul+MulAddDst+Add，与逐元素路径逐序一致）
                Mul(vregX, vregX, c2Reg, preg);
                MulAddDst(vregX, vregDy, rstdGammaReg, preg);
                Add(vregX, vregX, c3Reg, preg);
                StoreOneTensorForDtypeT<T>(ubDx + rowOff, vregX, preg, off);
            }
        }
    }
}
// 通用per-c（HW>1且CPerG>1）：rstd/c2/c3搬入一个数brc到VL（UB行内单元素BRC广播），for cpg
// 单次一个cpg（gamma搬入一个数brc到VL，乘出该c的rstd*gamma），for HW单次一个VL
template <typename T, typename U>
__aicore__ inline void GroupNormGradBatchGroupFullLoad<T, U>::FuseStageDxPerC(
    const LocalTensor<T>& dyTile, const LocalTensor<T>& xTile, const LocalTensor<T>& dxTensor,
    const LocalTensor<float>& gammaF32, const LocalTensor<float>& rstdF32, const LocalTensor<float>& c2Row,
    const LocalTensor<float>& c3Row, uint32_t gi, uint32_t cOff, uint32_t curChunk, int64_t HxW,
    uint32_t hwAlign, uint32_t gRowOff)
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
            LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(gammaReg, ubGamma + gRowOff + cOff + c);
            Mul(rstdGammaReg, gammaReg, rstdReg, pregAll);
            uint32_t rowOff = c * hwAlign; // 行偏移（同一乘法只算一次，3行指针共用）
            __ubuf__ T* rowDy = ubDy + rowOff;
            __ubuf__ T* rowX = ubX + rowOff;
            __ubuf__ T* rowDx = ubDx + rowOff;
            uint32_t sreg = static_cast<uint32_t>(HxW);
            for (uint16_t i = 0; i < loopCnt; i++) {
                MaskReg preg = UpdateMask<float>(sreg);
                int64_t off = i * VecLen_; // 行内第i个VL的元素偏移（同一乘法只算一次，3处共用）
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

// 大行未对齐flat域CPerG=1行向量化（HW>1）：行pitch=HxW（flat装载），rstd/c2/c3/gamma逐行
// 单数BRC（与DxRowsC1逐序一致），装载流每行重Pre+每段步长变化处重Pre+按有效计数推进，
// dx单流StoreUnAlignOneTensor按有效计数推进（段间连续=行间连续），流末Post
template <typename T, typename U>
__aicore__ inline void GroupNormGradBatchGroupFullLoad<T, U>::FuseStageDxRowsC1Flat(
    const LocalTensor<T>& dyTile, const LocalTensor<T>& xTile, const LocalTensor<T>& dxTensor,
    const LocalTensor<float>& gammaF32, const LocalTensor<float>& rstdF32, const LocalTensor<float>& c2Row,
    const LocalTensor<float>& c3Row, uint32_t gi, uint32_t curChunk, int64_t HxW, uint32_t gRowOff)
{
    __ubuf__ T* ubDy = (__ubuf__ T*)dyTile.GetPhyAddr();
    __ubuf__ T* ubX = (__ubuf__ T*)xTile.GetPhyAddr();
    __ubuf__ T* ubDx = (__ubuf__ T*)dxTensor.GetPhyAddr();
    __ubuf__ float* ubGamma = (__ubuf__ float*)gammaF32.GetPhyAddr();
    __ubuf__ float* ubRstd = (__ubuf__ float*)rstdF32.GetPhyAddr();
    __ubuf__ float* ubC2 = (__ubuf__ float*)c2Row.GetPhyAddr();
    __ubuf__ float* ubC3 = (__ubuf__ float*)c3Row.GetPhyAddr();
    uint16_t hwSegCnt = static_cast<uint16_t>((HxW + VecLen_ - 1) / VecLen_);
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
        UnalignRegForStore uValDx;  // dx单流（段间连续=行间连续，流末Post）
        __ubuf__ T* dxStream = ubDx;
        for (uint16_t r = 0; r < static_cast<uint16_t>(curChunk); r++) {
            uint32_t rowOff = r * static_cast<uint32_t>(HxW); // flat行偏移
            // 本g（g=gi+r）的rstd/c2/c3/gamma单数BRC（CPerG=1即每g一个gamma）
            LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(rstdReg, ubRstd + gi + r);
            LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(c2Reg, ubC2 + gi + r);
            LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(c3Reg, ubC3 + gi + r);
            LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(gammaReg, ubGamma + gRowOff + r);
            Mul(rstdGammaReg, gammaReg, rstdReg, pregAll);
            __ubuf__ T* rowDy = ubDy + rowOff; // 每行重臂（行首对齐状态逐行变化）
            __ubuf__ T* rowX = ubX + rowOff;
            UnalignRegForLoad uSrcDy;
            UnalignRegForLoad uSrcX;
            for (uint16_t i = 0; i < hwSegCnt; i++) {
                // 掩码计数与推进量分离：UpdateMask为in/out参（剩余计数原地自减VL），
                // 掩码用一次性副本remain；推进量cnt=min(remain,VL)独立计算（dx单流段间
                // 连续=行间连续依赖cnt精确推进）
                uint32_t remain = static_cast<uint32_t>(HxW - static_cast<int64_t>(i) * VecLen_);
                uint32_t cnt = (remain > static_cast<uint32_t>(VecLen_)) ? static_cast<uint32_t>(VecLen_)
                                                                         : remain;
                uint32_t maskSrc = remain;
                MaskReg preg = UpdateMask<float>(maskSrc);
                LoadUnAlignPre(uSrcDy, rowDy); // 每段步长变化处重Pre（首段=行首锚定）
                LoadUnAlignPre(uSrcX, rowX);
                LoadUnAlignOneTensor<T>(rowDy, vregDy, uSrcDy, preg, cnt);
                LoadUnAlignOneTensor<T>(rowX, vregX, uSrcX, preg, cnt);
                // dx = x*c2 + dy*(rstd*gamma) + c3（Mul+MulAddDst+Add，与逐元素路径逐序一致）
                Mul(vregX, vregX, c2Reg, preg);
                MulAddDst(vregX, vregDy, rstdGammaReg, preg);
                Add(vregX, vregX, c3Reg, preg);
                StoreUnAlignOneTensor<T>(dxStream, vregX, uValDx, preg, cnt);
            }
        }
        StoreUnAlignPost(dxStream, uValDx, 0);
    }
}

// 大行未对齐flat域通用per-c（HW>1且CPerG>1）：rstd/c2/c3单数BRC（组内），for cpg逐c
// （gamma单数BRC，乘出该c的rstd*gamma），行pitch=HxW（flat装载），装载流每行重Pre+
// 每段步长变化处重Pre+按有效计数推进，dx单流StoreUnAlignOneTensor（c主序段间连续=行间
// 连续），流末Post
template <typename T, typename U>
__aicore__ inline void GroupNormGradBatchGroupFullLoad<T, U>::FuseStageDxPerCFlat(
    const LocalTensor<T>& dyTile, const LocalTensor<T>& xTile, const LocalTensor<T>& dxTensor,
    const LocalTensor<float>& gammaF32, const LocalTensor<float>& rstdF32, const LocalTensor<float>& c2Row,
    const LocalTensor<float>& c3Row, uint32_t gi, uint32_t cOff, uint32_t curChunk, int64_t HxW,
    uint32_t gRowOff)
{
    __ubuf__ T* ubDy = (__ubuf__ T*)dyTile.GetPhyAddr();
    __ubuf__ T* ubX = (__ubuf__ T*)xTile.GetPhyAddr();
    __ubuf__ T* ubDx = (__ubuf__ T*)dxTensor.GetPhyAddr();
    __ubuf__ float* ubGamma = (__ubuf__ float*)gammaF32.GetPhyAddr();
    __ubuf__ float* ubRstd = (__ubuf__ float*)rstdF32.GetPhyAddr();
    __ubuf__ float* ubC2 = (__ubuf__ float*)c2Row.GetPhyAddr();
    __ubuf__ float* ubC3 = (__ubuf__ float*)c3Row.GetPhyAddr();
    uint16_t hwSegCnt = static_cast<uint16_t>((HxW + VecLen_ - 1) / VecLen_);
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
        UnalignRegForStore uValDx;  // dx单流（c主序段间连续=行间连续，流末Post）
        __ubuf__ T* dxStream = ubDx;
        // rstd/c2/c3搬入一个数，brc到VL（组内单元素BRC广播，全lane有效）
        LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(rstdReg, ubRstd + gi);
        LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(c2Reg, ubC2 + gi);
        LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(c3Reg, ubC3 + gi);
        for (uint16_t c = 0; c < static_cast<uint16_t>(curChunk); c++) {
            // gamma搬入一个数，brc到VL；乘出该c的rstd*gamma（行内各VL共用，全lane有效）
            LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(gammaReg, ubGamma + gRowOff + cOff + c);
            Mul(rstdGammaReg, gammaReg, rstdReg, pregAll);
            uint32_t rowOff = c * static_cast<uint32_t>(HxW); // flat行偏移
            __ubuf__ T* rowDy = ubDy + rowOff; // 每行重臂（行首对齐状态逐行变化）
            __ubuf__ T* rowX = ubX + rowOff;
            UnalignRegForLoad uSrcDy;
            UnalignRegForLoad uSrcX;
            for (uint16_t i = 0; i < hwSegCnt; i++) {
                // 掩码计数与推进量分离：UpdateMask为in/out参（剩余计数原地自减VL），
                // 掩码用一次性副本remain；推进量cnt=min(remain,VL)独立计算（dx单流段间
                // 连续=行间连续依赖cnt精确推进）
                uint32_t remain = static_cast<uint32_t>(HxW - static_cast<int64_t>(i) * VecLen_);
                uint32_t cnt = (remain > static_cast<uint32_t>(VecLen_)) ? static_cast<uint32_t>(VecLen_)
                                                                         : remain;
                uint32_t maskSrc = remain;
                MaskReg preg = UpdateMask<float>(maskSrc);
                LoadUnAlignPre(uSrcDy, rowDy); // 每段步长变化处重Pre（首段=行首锚定）
                LoadUnAlignPre(uSrcX, rowX);
                LoadUnAlignOneTensor<T>(rowDy, vregDy, uSrcDy, preg, cnt);
                LoadUnAlignOneTensor<T>(rowX, vregX, uSrcX, preg, cnt);
                Mul(vregX, vregX, c2Reg, preg);
                MulAddDst(vregX, vregDy, rstdGammaReg, preg); // vregX = vregDy*(rstd*gamma) + vregX
                Add(vregX, vregX, c3Reg, preg);
                StoreUnAlignOneTensor<T>(dxStream, vregX, uValDx, preg, cnt);
            }
        }
        StoreUnAlignPost(dxStream, uValDx, 0);
    }
}
} // namespace GroupNormGrad
#endif // GROUP_NORM_GRAD_G_FULL_LOAD_PERF_H
