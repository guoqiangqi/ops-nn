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
 * \file group_norm_grad_cpg_hw_recompute.h
 * \brief CpgHwRecompute模板kernel（cpg×hw重计算版；2026-11-04按模板定位更名并重设路由：
 * 只承接大Cpg域Cpg>8000与小NG大Cpg分核域，其余回落mix）（tilingKey 701~705）：NGLoop/NGCpgLoop
 * 分核重计算CperG/HW（stage1~stage4四段计算），承接全部计算shape（含split_cperg设计所覆盖的
 * CperG/HW/NG全域）。独立模板实现（不与mix/full_load系列共用基类/tilingdata）；lngv3提取件
 * （LastReduceSum/UpdateCache/VectorAdd/FindNearestPower2）与搬运类函数均已上移master公共
 * group_norm_grad_common，stage4复用group_norm_grad_ra_reduce_common。
 * 变量命名与循环结构设计（与tiling侧逐字对齐）：
 *   stage1：NC分核（本核stage1NcCurCore行按stage1NcFactor切成stage1NcBasicBlockCnt主块+
 *           stage1NcTail尾块，单核处理其NC行的完整HW）；HW方向二分折叠（主块轮
 *           stage1BasicBlockLoopCnt+折叠块轮stage1MainFoldCnt+尾块stage1HwTail，lngv3
 *           transpose_gamma_beta Stage1样式：主块乘法物化到fp32数据块，折叠块计算结果
 *           直接加到主块数据块上，之后LastReduceSum按行AR reduce，再UpdataCache；“没有主块也
 *           至少处理1个尾块/首块尾块判定”以主块数量为据）；结果从cache层搬出GM
 *   stage2：NGLoop分核（N×G/GFactor个[GFactor,CpgFactor]数据块均分各核，非合轴；g方向起点
 *           gCurCoreFirstIdx=PerCore×blockIdx，gIdx取余/stage2GLoopCnt、nIdx取商定位）。
 *           G/Cpg均为尾轴：G尾块stage2GTailBlockLen按stage2GLoopCnt定位；Cpg方向二分折叠
 *           （主块stage2CpgBasicBlockLoopCnt+折叠块stage2CpgMainFoldCnt+尾块
 *           stage2CpgTailBlockLen）；mean/rstd整行搬入（vector方式），dgamma中间量用原始ds/db
 *           按行BRC计算，主块乘gamma后折叠块Add到主块，轮内AR reduce+UpdataCache；块末二分
 *           树结果行vector计算c2/c3落workspace
 *   stage3：NGCpgLoop分核（N×G×Cpg/CpgFactor个[CpgFactor,HW]数据块均分各核，非合轴；cpg起点
 *           ngcpgCurCoreFirstIdx=PerCore×blockIdx，cpgIdx取余/stage3CpgLoopCnt、ngIdx取商定位）。
 *           Cpg/HW均为尾轴无折叠（dx逐元素计算无跨块累计）。切UB策略为cpg切UB：gamma搬入后
 *           rstd广播乘出rstd*gamma行驻留UB，dy/x按[CpgFactor,HwFactor]分块搬入，VF内cpg轴
 *           步长1（rstd*gamma行元素BRC）、hw轴步长VL
 *   stage4：NC reduce成C（复用group_norm_grad_ra_reduce_common：tiling解析/init/buffer
 *           分配/执行核数包裹由其自管理，mode1/mode2与buffer细节对主kernel不可见）
 * N=1高速分支（2026-11-04）：NC reduce在N=1退化为恒等——dbeta由stage1的db行和直接cast写出
 * dbetaOut（StoreOneTensorForDtypeT落U经outQueueDb，fp32口径buffer半量富余；通用路径读二分树
 * 结果行、HW=1路径读flat db流，均与stage4的VFCastFloat2T同castTrait位级等价），dgamma中间量由
 * stage2直出dgammaOut（cStart行基址、GM行距CPerG与wsDgamma逐字同构——N=1时NC偏移即C偏移），
 * wsDgamma不再落GM、stage4整体跳过（省末尾SyncAll与workspace读回；N为全核一致量，各核同分支
 * 无同步问题）；wsDs/wsDb仍由stage1落GM（stage2的dgamma中间量/sum消费），N=1且dbeta-only时
 * 无消费者不再落。
 * HW=1高速分支（2026-11-04，stage1/stage3）：[NC,1]/[Cpg,1]块的行列为元素连续的flat向量——
 * stage1整个物化/LastReduceSum/UpdataCache/结果行CopyUB2UB过渡链路跳过（HW=1行和=元素本身），
 * dy/x按[curNC]1D直搬，ds=x*dy/db=dy双流elementwise VF直写outQue全VL向量化（替代通用路径
 * 逐行1/64掩码），1D搬出wsDs/wsDb；stage3的dy/x/dx改1D直搬，rstd*gamma行向量装载（替代
 * 逐行BRC），dx的FMA链（Mul+MulAddDst+Add）逐序不变，段masked全VL向量化。
 * workspace布局（float元素）：wsDs[NC] | wsDb[NC] | wsDgamma[NC] | c2[NG] | c3[NG]
 */
#ifndef GROUP_NORM_GRAD_CPG_HW_RECOMPUTE_H
#define GROUP_NORM_GRAD_CPG_HW_RECOMPUTE_H

#pragma once

#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"
#include "group_norm_grad_base.h"
#include "group_norm_grad_common.h"
#include "group_norm_grad_ra_reduce_common.h"

namespace GroupNormGrad {
using namespace AscendC;

template <typename T, typename U>
class GroupNormGradCpgHwRecompute : public GroupNormGradBase {
public:
    __aicore__ inline GroupNormGradCpgHwRecompute() : GroupNormGradBase(){};
    __aicore__ inline ~GroupNormGradCpgHwRecompute(){};

    __aicore__ inline void Init(GM_ADDR dy, GM_ADDR mean, GM_ADDR rstd, GM_ADDR x, GM_ADDR gamma, GM_ADDR dx,
                                GM_ADDR dgamma, GM_ADDR dbeta, GM_ADDR workspace, GM_ADDR tilingData, TPipe* pipeIn);
    __aicore__ inline void Process();

private:
    // 总体
    __aicore__ inline void CpgHwRecomputeBaseInit();
    // ==================== stage1：reduce HW得ds/db（NC分核、HW二分折叠分块） ====================
    __aicore__ inline void CpgHwRecomputeStage1Init();
    __aicore__ inline void CpgHwRecomputeStage1Process();
    // 单个HW分块搬入：dy/x [ncOff起curNC行]x[hwOff起curHw列]（按行pitch=HwAlign对齐搬入，
    // GM行距整行HxW），主块/折叠块共用
    __aicore__ inline void CpgHwRecomputeStage1LoadBlock(int64_t ncOff, int64_t hwOff, int64_t curNC, int64_t curHw,
                                                         LocalTensor<T>& dyBlock, LocalTensor<T>& xBlock);
    // 主块乘法物化：ds=x*dy、db=dy物化到fp32数据块（b16在寄存器内cast；不reduce，
    // reduce统一在折叠块加到主块之后进行）
    __aicore__ inline void Stage1ComputeMainBlock(const LocalTensor<T>& dyBlock, const LocalTensor<T>& xBlock,
                                                  const LocalTensor<float>& dsBlock, const LocalTensor<float>& dbBlock,
                                                  int64_t curNC, int64_t curHw);
    // 折叠块计算并加到主块数据块上：ds += x*dy、db += dy（lngv3 ComputeDyMulXNormFold样式；
    // 折叠值驻留主块前foldHw列，随主块一并reduce——加法可交换总和不变）
    __aicore__ inline void Stage1ComputeFoldAddBlock(const LocalTensor<T>& dyBlock, const LocalTensor<T>& xBlock,
                                                     const LocalTensor<float>& dsBlock,
                                                     const LocalTensor<float>& dbBlock, int64_t curNC, int64_t foldHw);
    // 二分树结果cache层经outQue搬出到GM（CopyUB2UB过渡到Que tensor，EnQue/DeQue管理V->MTE3同步）
    __aicore__ inline void CpgHwRecomputeStage1CopyOutResult(TQue<QuePosition::VECOUT, 1>& outQueue,
                                                             const GlobalTensor<float>& dstGM,
                                                             const LocalTensor<float>& cacheRow, int64_t curNC);
    // ==================== HW=1高速分支：stage1 flat直出（[NC,1]元素连续） ====================
    // stage1整体flat化：dy/x按[curNC]1D直搬→ds=x*dy/db=dy双流elementwise VF直写outQue→1D搬出
    // wsDs/wsDb；N=1时db流值即dbeta直接cast写出dbetaOut；dbeta-only（N=1且无stage2消费者）时
    // wsDs/wsDb不落GM、x不搬入（dy单流直落U）
    __aicore__ inline void CpgHwRecomputeStage1ProcessHw1();
    // N=1 dbeta直出（通用stage1路径共用）：db二分树结果行cast到U经outQueueDb（fp32口径buffer，
    // U半量富余）1D搬出dbetaOut（db行和即最终输出，NC reduce恒等；原wsDb落GM+stage4读回退化）
    __aicore__ inline void CpgHwRecomputeStage1CopyOutDbetaDirect(const LocalTensor<float>& dbCacheRow, int64_t ncOff,
                                                                  int64_t curNC);
    // HW=1 flat双流elementwise VF：ds=x*dy、db=dy（装载即cast，HW=1行和=元素本身）直写dsOut/dbOut
    // 两个fp32 outQue tensor（段masked全VL向量化）
    __aicore__ inline void Stage1Hw1FlatDualVF(const LocalTensor<T>& dyTile, const LocalTensor<T>& xTile,
                                               const LocalTensor<float>& dsOut, const LocalTensor<float>& dbOut,
                                               int64_t curNC);
    // fp32结果行cast到U的flat VF（N=1 dbeta直出共用：读fp32源行，StoreOneTensorForDtypeT落U；
    // 与stage4的VFCastFloat2T同castTrait位级等价）
    __aicore__ inline void Stage1CastRowToUVF(const LocalTensor<float>& srcRow, const LocalTensor<U>& dstU,
                                              int64_t curNC);
    // ==================== stage2：NC reduce成NG + dgamma中间量 + c2/c3（NGLoop分核） ====================
    __aicore__ inline void CpgHwRecomputeStage2Init();
    __aicore__ inline void CpgHwRecomputeStage2Process();
    // 单个NGLoop数据块处理：mean/rstd整行搬入 -> Cpg方向二分折叠分块=轮（dgamma分支+乘gamma+
    // 折叠Add+AR reduce+UpdataCache）-> 块末二分树结果行vector计算c2/c3搬出workspace
    __aicore__ inline void CpgHwRecomputeStage2ComputeBlock(
        int64_t nIdx, int64_t gOffset, int64_t ngOffset, int64_t curG, const LocalTensor<float>& meanF32,
        const LocalTensor<float>& rstdF32, const LocalTensor<float>& dsSumCache, const LocalTensor<float>& dbSumCache,
        const LocalTensor<float>& sumPart, const LocalTensor<float>& reduceSumTmp);
    // mean/rstd整行搬入（ngOffset，长度curG）并落到fp32行（块内dgamma/c2c3共用，vector方式）
    __aicore__ inline void CpgHwRecomputeStage2LoadNgRow(TQue<QuePosition::VECIN, 1>& inQueue,
                                                         const GlobalTensor<U>& srcGM, int64_t curG,
                                                         const LocalTensor<float>& f32Row);
    // [curG,curCpg]数据块搬入（GM行距CPerG、UB行距CpgFactorAlign），主块/折叠块共用
    template <typename V>
    __aicore__ inline LocalTensor<V> CpgHwRecomputeStage2LoadBlock(TQue<QuePosition::VECIN, 1>& inQueue,
                                                                   const GlobalTensor<V>& srcGM, int64_t curG,
                                                                   int64_t curCpg);
    // dgamma中间量：dgamma[g][c] = (ds[g][c] - db[g][c]*mean[g]) * rstd[g]（mean/rstd按行取单元素
    // BRC广播；Neg + MulAddDst构成FMA结构，括号次序与标量版逐序一致；先于乘gamma用原始
    // ds/db计算）并搬出GM
    __aicore__ inline void CpgHwRecomputeStage2ComputeDgammaBlock(const GlobalTensor<float>& dgammaGM, int64_t cStart,
                                                                  const LocalTensor<float>& dsBlock,
                                                                  const LocalTensor<float>& dbBlock,
                                                                  const LocalTensor<float>& meanF32,
                                                                  const LocalTensor<float>& rstdF32, int64_t curG,
                                                                  int64_t curCpg);
    // N=1高速分支dgamma直出：dgamma中间量=(ds-db*mean)*rstd（计算括号次序与通用路径逐序一致）
    // 直接StoreOneTensorForDtypeT落U经outQueueDgamma（fp32口径buffer，U半量富余）搬出dgammaOut
    // （cStart行基址、GM行距CPerG与wsDgamma逐字同构——N=1时NC偏移即C偏移）；cast与stage4的
    // VFCastFloat2T同castTrait位级等价，wsDgamma不再落GM
    __aicore__ inline void CpgHwRecomputeStage2DgammaN1Direct(int64_t cStart, const LocalTensor<float>& dsBlock,
                                                              const LocalTensor<float>& dbBlock,
                                                              const LocalTensor<float>& meanF32,
                                                              const LocalTensor<float>& rstdF32, int64_t curG,
                                                              int64_t curCpg);
    // 数据块乘gamma（逐行物化乘积，reduce阶段纯求和）：block[g][:] *= gammaBlock[g][:]
    __aicore__ inline void CpgHwRecomputeStage2MulBlockByGamma(const LocalTensor<float>& block,
                                                               const LocalTensor<U>& gammaBlock, int64_t curG,
                                                               int64_t curCpg);
    // c2/c3行计算（块末二分树结果行sum1/sum2 + mean/rstd行）：显式使用vector的Neg + MulAddDst
    // 构成FMA结构，括号与标量版逐序一致（用户已做诱导fma的括号，不得改写结合方式）：
    //   c2 = (sum2*mean + (0 - sum1)) * rstd * rstd * rstd * s
    //   c3 = (0 - c2) * mean + (0 - sum2*rstd*s)
    __aicore__ inline void CpgHwRecomputeComputeC2C3Rows(
        const LocalTensor<float>& sum1Res, const LocalTensor<float>& sum2Res, const LocalTensor<float>& meanF32,
        const LocalTensor<float>& rstdF32, const LocalTensor<float>& c2Res, const LocalTensor<float>& c3Res,
        const int64_t ngCount, const float s);
    // ==================== stage3：计算dx（NGCpgLoop分核、cpg切UB） ====================
    __aicore__ inline void CpgHwRecomputeStage3Init();
    // HW1为编译期分支：true走HW=1 flat直出块、false走通用按行计算块（块分解/取数口径共用）
    template <bool HW1>
    __aicore__ inline void CpgHwRecomputeStage3Process();
    // 单个NGCpg数据块处理：gamma搬入+rstd*gamma行驻留UB -> HW方向分块内循环（dy/x搬入+
    // VF计算dx+搬出）；c2/c3/rstd标量按ngIdx取一次（块内共享）
    __aicore__ inline void CpgHwRecomputeStage3ComputeBlock(int64_t nIdx, int64_t cpgOffset, int64_t curCpg,
                                                            float rstdScalar, float c2, float c3,
                                                            const LocalTensor<float>& rstdMulGamma);
    // ==================== HW=1高速分支：stage3 flat dx（[Cpg,1]元素连续） ====================
    // stage3单块整体flat化：gamma搬入+rstd*gamma行（与通用路径共用RstdMulGammaRow，已是cpg轴
    // 向量化）→dy/x按[curCpg]1D直搬→flat dx VF→dx按[curCpg]1D直搬（GM的[Cpg,HW=1]块即连续
    // [curCpg]元素；通用路径逐行BRC+逐行1/64掩码替代为全VL向量化）
    __aicore__ inline void CpgHwRecomputeStage3ComputeBlockHw1(int64_t nIdx, int64_t cpgOffset, int64_t curCpg,
                                                               float rstdScalar, float c2, float c3,
                                                               const LocalTensor<float>& rstdMulGamma);
    // HW=1 flat dx VF：dx = x*c2 + dy*(rstd*gamma) + c3（Mul+MulAddDst+Add，FMA结构与通用路径
    // Stage3ComputeDxBlock逐序一致）——rstd*gamma行改为向量装载（通用路径按行BRC广播），
    // c2/c3标量brc到vl（块内共用），段masked全VL向量化
    __aicore__ inline void Stage3Hw1FlatDxVF(const LocalTensor<T>& dxTensor, const LocalTensor<T>& dyTensor,
                                             const LocalTensor<T>& xTensor, const LocalTensor<float>& prodRow, float c2,
                                             float c3, int64_t curCpg);
    // rstd*gamma行：rstd标量brc到一个VL，乘gamma（b16在寄存器内cast）后将中间结果写到UB
    __aicore__ inline void Stage3ComputeRstdMulGammaRow(const LocalTensor<float>& prodRow,
                                                        const LocalTensor<U>& gammaRow, float rstdScalar,
                                                        int64_t curCpg);
    // 按行计算dx：c2/c3标量brc到vl（块内共用），每行取rstd*gamma行元素brc到vl，hw轴步长VL：
    //   dx = x*c2 + dy*(rstd*gamma) + c3（Mul + MulAddDst + Add，FMA结构与家族ComputeDxRows逐序一致）
    __aicore__ inline void Stage3ComputeDxBlock(const LocalTensor<T>& dxTensor, const LocalTensor<T>& dyTensor,
                                                const LocalTensor<T>& xTensor, const LocalTensor<float>& prodRow,
                                                float c2, float c3, int64_t rows, int64_t hw, int64_t pitch);
    // rstd标量读取（按GM标量读并cast到fp32；NG可超核数不做[NG]全载）
    __aicore__ inline float LoadRstdScalar(int64_t ngIdx);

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
    uint32_t ubSize = 0;
    bool dxIsRequire = true;
    bool dgammaIsRequire = true;
    bool dbetaIsRequire = true;
    // 各stage使用核数（Process派发守卫先于各stage Init执行，从base tilingdata解析）
    uint32_t stage1UsedCoreNum = 0;
    uint32_t stage2UsedCoreNum = 0;
    uint32_t stage3UsedCoreNum = 0;
    // stage1（NC分核 + HW二分折叠分块切分量；行pitch/二分树cache层数等派生量不下发tilingdata）
    uint32_t stage1NcFactor = 0; // NC方向标准块长度
    uint32_t stage1HwFactor = 0; // HW方向标准块长度（元素）
    uint32_t stage1HwFactorAlign = 0; // dy/x HW分块行pitch（派生：CeilAlign(HwFactor,32B/T)，单块<32B/T时仍需对齐）
    int64_t stage1NcCurCore = 0;         // 本核NC行数
    int64_t stage1NcBasicBlockCnt = 0;   // 本核NC主块数量
    int64_t stage1NcTailBlockLen = 0;    // 本核NC尾块大小
    int64_t stage1BasicBlockLoopCnt = 0; // HW方向主块数量（二分树）
    int64_t stage1MainFoldCnt = 0;       // HW方向折叠块数量
    int64_t stage1HwFullBlockCnt = 0;    // HW整块数量（hasFold末项判定用）
    int64_t stage1HwTail = 0;            // HW尾块大小
    uint32_t stage1ResultCacheId = 0;    // 二分树最终结果所在cache层（tiling下发）
    uint32_t stage1RowsAlign = 0;        // reduce结果/cache/搬出Que行距（factor按fp32块32B对齐）
    // stage2（NGLoop分核 + G/Cpg方向切分量）
    uint32_t stage2GFactor = 0;             // G方向标准块长度
    uint32_t stage2CpgFactor = 0;           // Cpg方向标准块长度（8VL/4VL/2VL/VL，钳制到CperG）
    uint32_t stage2CpgFactorAlign = 0;      // Cpg方向数据块行pitch（CeilAlign(CpgF,16)，factor
                                            // 特别小时按向上对齐后的尺寸分配，行首32B对齐）
    uint32_t stage2GFactorAlign = 0;        // G方向blocksize对齐粒度（buffer分配口径）
    uint32_t stage2CacheBufferCount = 0;    // UpdataCache二分树cache层数
    int64_t stage2CpgBasicBlockLoopCnt = 0; // Cpg方向主块数量（二分树）
    int64_t stage2ResultCacheId = 0;        // 二分树最终结果所在cache层
    int64_t stage2NGLoopCurCore = 0;        // 本核NGLoop块数
    int64_t gCurCoreFirstIdx = 0;           // 本核g方向起点块索引（=PerCore×blockIdx）
    int64_t stage2GLoopCnt = 0;             // G可切分的块数量（定位G尾块）
    int64_t stage2GTailBlockLen = 0;        // G尾块大小
    int64_t stage2CpgFullBlockCnt = 0;      // Cpg整块数量（hasFold末项判定用）
    int64_t stage2CpgMainFoldCnt = 0;       // Cpg方向折叠块数量
    int64_t stage2CpgTailBlockLen = 0;      // Cpg尾块大小
    // stage3（NGCpgLoop分核 + Cpg/HW方向切分量）
    uint32_t stage3CpgFactor = 0; // Cpg方向标准块长度
    uint32_t stage3HwAlign = 0;   // dy/x/dx HW分块行pitch（行首32B对齐）
    uint32_t stage3HwFactor = 0; // HW方向标准块长度（VL倍数，即行距——VL倍数天然行首32B对齐）
    uint32_t stage3CpgFactorAlign = 0;  // Cpg方向blocksize对齐粒度（buffer分配口径）
    int64_t stage3CpgLoopCnt = 0;       // Cpg可切分的块数量（定位Cpg尾块）
    int64_t stage3CpgTail = 0;          // Cpg尾块大小
    int64_t stage3HwBasicBlockCnt = 0;  // HW主块数量
    int64_t stage3HwTail = 0;           // HW尾块大小
    int64_t stage3NGCpgLoopCurCore = 0; // 本核NGCpg块数
    int64_t ngcpgCurCoreFirstIdx = 0;   // 本核cpg起点块索引（=PerCore×blockIdx）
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
    // GM：共享workspace（float元素）：wsDs[NC] | wsDb[NC] | wsDgamma[NC] | c2[NG] | c3[NG]
    // （数据块单核完整处理无跨核同步；c2/c3为[NG]两行，stage2块末
    // vector计算按本核块写入，stage3按ngIdx标量读回）
    GlobalTensor<float> dbWorkspaceGM;
    GlobalTensor<float> dsWorkspaceGM;
    GlobalTensor<float> dgammaWorkspaceGM;
    GlobalTensor<float> c2GM;
    GlobalTensor<float> c3GM;
    // GM：stage1本核视图（Init内按核起点offset，Compute不感知核号）
    GlobalTensor<T> dyInTensorGMStage1;
    GlobalTensor<T> xInTensorGMStage1;
    GlobalTensor<float> dsWorkspaceGMStage1;
    GlobalTensor<float> dbWorkspaceGMStage1;
    // dbeta输出stage1视图（N=1高速分支：dbeta由stage1直出，ncOff为核内视图偏移需核基址视图；
    // 仅stage1参与核Init内绑定，与非参与核不触达一致）
    GlobalTensor<U> dbetaOutTensorGMStage1;
    // buffer pool：base持有整个UB区域，各stage共用一个pool（各stage Init内reset后重新分配）
    NlaseReduceBufPool baseBufPool;
    NlaseReduceBufPool stageBufPool;
    // stage1 buffer
    TQue<QuePosition::VECIN, 1> inQueueDy;
    TQue<QuePosition::VECIN, 1> inQueueX;
    TQue<QuePosition::VECOUT, 1> outQueueDs;
    TQue<QuePosition::VECOUT, 1> outQueueDb;
    // stage1 专属buffer：ds/db乘法物化fp32数据块 + LastReduceSum折叠临时 +
    // ds/db二分树cache（轮内reduce结果行复用stage2的sumPartBuf——各stage Init独立reset
    // pool后按本stage口径重新分配，成员共用不冲突）
    TBuf<TPosition::VECCALC> dsBlockBuf;
    TBuf<TPosition::VECCALC> dbBlockBuf;
    TBuf<TPosition::VECCALC> reduceTmpBuf;
    TBuf<TPosition::VECCALC> dsCacheBuf;
    TBuf<TPosition::VECCALC> dbCacheBuf;
    // stage2 buffer：mean/rstd/ds/db/gamma搬入 + dgamma/c2/c3搬出 + 二分树cache + 轮内reduce行
    TQue<QuePosition::VECIN, 1> inQueueMean;
    TQue<QuePosition::VECIN, 1> inQueueRstd;
    TQue<QuePosition::VECIN, 1> inQueueDs;
    TQue<QuePosition::VECIN, 1> inQueueDb;
    TQue<QuePosition::VECIN, 1> inQueueGamma;
    TQue<QuePosition::VECOUT, 1> outQueueDgamma;
    TQue<QuePosition::VECOUT, 1> outQueueNgRow;
    TBuf<TPosition::VECCALC> meanF32Buf;
    TBuf<TPosition::VECCALC> rstdF32Buf;
    TBuf<TPosition::VECCALC> dsSumCacheBuf;
    TBuf<TPosition::VECCALC> dbSumCacheBuf;
    TBuf<TPosition::VECCALC> sumPartBuf;
    TBuf<TPosition::VECCALC> reduceSumTmpBuf;
    // stage3 buffer
    TQue<QuePosition::VECIN, 1> inQueueDy3;
    TQue<QuePosition::VECIN, 1> inQueueX3;
    TQue<QuePosition::VECOUT, 1> outQueueDx;
    // gamma搬入Que（双buffer）+ rstd*gamma行（块内一次计算块间复用；其计算与hw循环同在
    // VEC单元串行，双buffer无收益故单buffer）
    TQue<QuePosition::VECIN, 1> inQueueGamma3;
    TBuf<TPosition::VECCALC> rstdMulGammaBuf;

    constexpr static int64_t ONE_BUFFER = 1;
    constexpr static int64_t DOUBLE_BUFFER = 2;
    constexpr static int64_t CONST_ZERO = 0;
    constexpr static int64_t CONST_ONE = 1;
    constexpr static int64_t CONST_TWO = 2;
    constexpr static int64_t CONST_FOUR = 4;
    // G/Cpg方向blocksize对齐粒度（元素，与tiling侧同口径：blockSize按受支持最小dtype fp16折算，
    // A5为32/2=16）：受支持dtype中粒度最大，同时满足fp32(8)与b16(16)的32B对齐
    constexpr static uint32_t GF_CPG_ALIGN_ELEMS = static_cast<uint32_t>(BLOCK_BYTES / sizeof(half));
};

// ============================ 总体 ============================
template <typename T, typename U>
__aicore__ inline void GroupNormGradCpgHwRecompute<T, U>::CpgHwRecomputeBaseInit()
{
    GET_TILING_DATA_MEMBER(GroupNormGradCpgHwRecomputeTilingData, cPerGBase, baseTd, tilingDataAddr_);
    N = baseTd.N;
    C = baseTd.C;
    G = baseTd.G;
    CPerG = C / G; // ParamsCheck保证C%G==0，不下发冗余量
    HxW = baseTd.HW;
    ubSize = static_cast<uint32_t>(baseTd.ubSize);
    dxIsRequire = (baseTd.dxIsRequire != 0);
    dgammaIsRequire = (baseTd.dgammaIsRequire != 0);
    dbetaIsRequire = (baseTd.dbetaIsRequire != 0);
    stage1UsedCoreNum = baseTd.stage1UsedCoreNum;
    stage2UsedCoreNum = baseTd.stage2UsedCoreNum;
    stage3UsedCoreNum = baseTd.stage3UsedCoreNum;
    // base pool持有整个UB区域，供各stage pool共享
    pipe_->InitBufPool(baseBufPool, ubSize);
}

template <typename T, typename U>
__aicore__ inline void GroupNormGradCpgHwRecompute<T, U>::Init(GM_ADDR dy, GM_ADDR mean, GM_ADDR rstd, GM_ADDR x,
                                                               GM_ADDR gamma, GM_ADDR dx, GM_ADDR dgamma, GM_ADDR dbeta,
                                                               GM_ADDR workspace, GM_ADDR tilingData, TPipe* pipeIn)
{
    ASSERT(GetBlockNum() != 0 && "block dim can not be zero!");
    pipe_ = pipeIn;
    curBlockIdx_ = GetBlockIdx();
    tilingDataAddr_ = tilingData;
    workspaceAddr_ = workspace;
    CpgHwRecomputeBaseInit();

    // 仅Init使用，不做成员：dy/x/dx总元素数、NG行数（mean/rstd/c2/c3长度）
    int64_t allEleNum = N * C * HxW;
    int64_t NG = N * G;
    dyInTensorGM.SetGlobalBuffer((__gm__ T*)dy, allEleNum);
    xInTensorGM.SetGlobalBuffer((__gm__ T*)x, allEleNum);
    dxOutTensorGM.SetGlobalBuffer((__gm__ T*)dx, allEleNum);
    meanInTensorGM.SetGlobalBuffer((__gm__ U*)mean, NG);
    rstdInTensorGM.SetGlobalBuffer((__gm__ U*)rstd, NG);
    gammaInTensorGM.SetGlobalBuffer((__gm__ U*)gamma, C);
    dgammaOutTensorGM.SetGlobalBuffer((__gm__ U*)dgamma, C);
    dbetaOutTensorGM.SetGlobalBuffer((__gm__ U*)dbeta, C);
    // workspace布局（float元素）：wsDs[NC] | wsDb[NC] | wsDgamma[NC] | c2[NG] | c3[NG]
    // 各段按前一段尾址递推，不以“段序号×段长”作魔数偏移
    int64_t NC = N * C;
    __gm__ float* wsDs = (__gm__ float*)workspaceAddr_;
    __gm__ float* wsDb = wsDs + NC;
    __gm__ float* wsDgamma = wsDb + NC;
    __gm__ float* wsC2 = wsDgamma + NC;
    __gm__ float* wsC3 = wsC2 + NG;
    dsWorkspaceGM.SetGlobalBuffer(wsDs, NC);
    dbWorkspaceGM.SetGlobalBuffer(wsDb, NC);
    dgammaWorkspaceGM.SetGlobalBuffer(wsDgamma, NC);
    c2GM.SetGlobalBuffer(wsC2, NG);
    c3GM.SetGlobalBuffer(wsC3, NG);
}

template <typename T, typename U>
__aicore__ inline void GroupNormGradCpgHwRecompute<T, U>::Process()
{
    // stage1：reduce HW得ds/db（NC分核、HW二分折叠分块；单核处理完整HW，结果直接从cache层
    // 搬出GM）；stage1完成后SyncAll（stage2读wsDs/wsDb需全核可见）
    // HW=1高速分支：行和=元素本身，物化/折叠/缓存链路整体跳过，flat双流直出（Init仍需先行建视图）
    if (curBlockIdx_ < static_cast<int32_t>(stage1UsedCoreNum)) {
        CpgHwRecomputeStage1Init();
        if (HxW == 1) {
            CpgHwRecomputeStage1ProcessHw1();
        } else {
            CpgHwRecomputeStage1Process();
        }
    }
    SyncAll();

    // stage2：NC reduce成NG（sum1/sum2）+ dgamma中间量 + c2/c3（NGLoop分核：[GFactor,CpgFactor]
    // 数据块均分各核）；dx或dgamma计算才走stage2完整代码，否则跳过；stage2完成后SyncAll（置于
    // 条件外全核参与，stage3读c2/c3需全核可见）
    if (dxIsRequire || dgammaIsRequire) {
        if (curBlockIdx_ < static_cast<int32_t>(stage2UsedCoreNum)) {
            CpgHwRecomputeStage2Init();
            CpgHwRecomputeStage2Process();
        }
    }
    SyncAll();

    // stage3：计算dx（NGCpgLoop分核：[CpgFactor,HW]数据块均分各核，cpg切UB）
    if (dxIsRequire) {
        if (curBlockIdx_ < static_cast<int32_t>(stage3UsedCoreNum)) {
            CpgHwRecomputeStage3Init();
            // HW=1高速分支：[Cpg,1]块行列为元素连续flat向量，逐行BRC/1/64掩码替代为全VL向量化
            if (HxW == 1) {
                CpgHwRecomputeStage3Process<true>();
            } else {
                CpgHwRecomputeStage3Process<false>();
            }
        }
    }

    // stage4：NC reduce成C（dgamma/dbeta），复用NlaseReduce（tiling解析、buffer分配与执行
    // 核数包裹均由其Init/Process自管理，mode1/mode2对主kernel不可见）。两种情形整体跳过：
    //   (a) dgamma/dbeta都不需要：无stage4输出；
    //   (b) N=1：NC reduce退化为恒等——dbeta已由stage1直接cast写出dbetaOut（通用路径
    //       CpgHwRecomputeStage1CopyOutDbetaDirect / HW=1路径flat直出），dgamma已由stage2直出
    //       dgammaOut（CpgHwRecomputeStage2DgammaN1Direct），省末尾SyncAll与wsDgamma/wsDb读回
    // （N为全核一致量，各核同分支无同步问题）
    if ((!dgammaIsRequire && !dbetaIsRequire) || (N == 1)) {
        return;
    }
    // 前置屏障：stage2/stage3的buffer/queue未释放（free/reset收敛在stage4的Init），需等
    // 全部搬出落地后才能进入pool reset，同时隔离相邻stage的MTE并发；SyncAll需全核参与
    SyncAll();
    GET_TILING_DATA_MEMBER(GroupNormGradCpgHwRecomputeTilingData, raReduceCommon, stage4Td, tilingDataAddr_);
    // 双流三段式：dgamma/dbeta的搬运/计算/搬出段由公共件内各自判断require并交织推进（两流
    // 互为流水掩盖），kernel侧不再分输出两次串行调用
    nlaseReduce_.Init(&stage4Td, pipe_, ubSize, baseBufPool, dgammaIsRequire, dbetaIsRequire);
    nlaseReduce_.Process(dgammaWorkspaceGM, dgammaOutTensorGM, dbWorkspaceGM, dbetaOutTensorGM);
}

// ============================ stage1: reduce HW得ds/db（NC分核、HW二分折叠分块） ============================
template <typename T, typename U>
__aicore__ inline void GroupNormGradCpgHwRecompute<T, U>::CpgHwRecomputeStage1Init()
{
    GET_TILING_DATA_MEMBER(GroupNormGradCpgHwRecomputeTilingData, cPerGStage1, stage1Td, tilingDataAddr_);
    stage1NcFactor = stage1Td.stage1NcFactor;
    stage1HwFactor = stage1Td.stage1HwFactor;
    // HW分块行pitch派生（行首32B对齐；只有1块且块长<32B/T时行距同样要撑到32B，故不可省）
    stage1HwFactorAlign = CeilAlign(stage1HwFactor, static_cast<uint32_t>(BLOCK_BYTES / sizeof(T)));

    // 本核NC范围（主核PerCore行/尾核行数均由tiling下发；compute只感知主块/尾块；单核处理其
    // NC行的完整HW，HW不再跨核切分）
    uint32_t ncPerCore = stage1Td.stage1NcPerCore;
    stage1NcCurCore = (curBlockIdx_ == static_cast<int32_t>(stage1UsedCoreNum - 1)) ?
                          static_cast<int64_t>(stage1Td.stage1NcTailCore) :
                          static_cast<int64_t>(ncPerCore);
    stage1NcBasicBlockCnt = stage1NcCurCore / stage1NcFactor;
    stage1NcTailBlockLen = stage1NcCurCore % stage1NcFactor;
    // GM按本核NC起点offset，compute不感知核号
    int64_t ncOffset = static_cast<int64_t>(curBlockIdx_) * ncPerCore;
    dyInTensorGMStage1.SetGlobalBuffer(dyInTensorGM.GetPhyAddr(ncOffset * HxW), stage1NcCurCore * HxW);
    xInTensorGMStage1.SetGlobalBuffer(xInTensorGM.GetPhyAddr(ncOffset * HxW), stage1NcCurCore * HxW);
    dsWorkspaceGMStage1.SetGlobalBuffer(dsWorkspaceGM.GetPhyAddr(ncOffset), stage1NcCurCore);
    dbWorkspaceGMStage1.SetGlobalBuffer(dbWorkspaceGM.GetPhyAddr(ncOffset), stage1NcCurCore);
    dbetaOutTensorGMStage1.SetGlobalBuffer(dbetaOutTensorGM.GetPhyAddr(ncOffset), stage1NcCurCore);

    // HW方向派生（Init内计算不下发）：主块轮数自tiling来，折叠块轮数/尾块按下式派生；
    // HwFactor<=HW故主块轮数>=1恒成立；二分树结果层随tiling下发（层数=结果层+1仅分配用），
    // 折叠块与主块配对关系与stage2的Cpg方向一致
    stage1BasicBlockLoopCnt = stage1Td.stage1BasicBlockLoopCnt;
    stage1HwFullBlockCnt = HxW / stage1HwFactor;
    stage1HwTail = HxW % stage1HwFactor;
    stage1MainFoldCnt = stage1HwFullBlockCnt - stage1BasicBlockLoopCnt;
    stage1RowsAlign = CeilAlign(stage1NcFactor, static_cast<uint32_t>(BLOCK_BYTES / sizeof(float)));
    stage1ResultCacheId = stage1Td.stage1ResultCacheId;

    stageBufPool.Reset();
    pipe_->InitBufPool(stageBufPool, ubSize, baseBufPool);
    // dy/x按HW分块行pitch（行首32B对齐），双buffer使折叠块搬入与主块计算流动
    uint32_t blockBufSize = stage1NcFactor * stage1HwFactorAlign * sizeof(T);
    stageBufPool.InitBuffer(inQueueDy, DOUBLE_BUFFER, blockBufSize);
    stageBufPool.InitBuffer(inQueueX, DOUBLE_BUFFER, blockBufSize);
    // ds/db乘法物化fp32数据块 [NcFactor, HwAlign]（db=dy、ds=x*dy，主/折叠块共用）
    stageBufPool.InitBuffer(dsBlockBuf, stage1NcFactor * stage1HwFactorAlign * sizeof(float));
    stageBufPool.InitBuffer(dbBlockBuf, stage1NcFactor * stage1HwFactorAlign * sizeof(float));
    // 轮内reduce结果行（ds/db串行共用）+ LastReduceSum折叠临时 [NcFactor x reduceTmpSize]
    // （折叠临时行距=对齐后的foldPoint，tiling下发，kernel不再推导）
    stageBufPool.InitBuffer(sumPartBuf, stage1RowsAlign * sizeof(float));
    uint32_t reduceTmpSize = stage1Td.stage1ReduceTmpSize;
    stageBufPool.InitBuffer(reduceTmpBuf, stage1NcFactor * reduceTmpSize * sizeof(float));
    // ds/db结果搬出（二分树cache层->GM过渡，行宽按rowsAlign吸收块对齐拷贝）
    stageBufPool.InitBuffer(outQueueDs, DOUBLE_BUFFER, stage1RowsAlign * sizeof(float));
    stageBufPool.InitBuffer(outQueueDb, DOUBLE_BUFFER, stage1RowsAlign * sizeof(float));
    // ds/db二分树cache：[cacheBufferCount][rowsAlign]（结果层随tiling下发，层数=结果层+1）
    uint32_t cacheBufferCount = stage1ResultCacheId + 1; // 二分树cache层数（仅分配用，不跨函数）
    stageBufPool.InitBuffer(dsCacheBuf, cacheBufferCount * stage1RowsAlign * sizeof(float));
    stageBufPool.InitBuffer(dbCacheBuf, cacheBufferCount * stage1RowsAlign * sizeof(float));
}

// UB切分层：NC块外层loop + HW主块轮内层loop，单块物化到数据块后按lngv3顺序执行：
// 先把折叠块加到主块上，再LastReduceSum，再UpdataCache
template <typename T, typename U>
__aicore__ inline void GroupNormGradCpgHwRecompute<T, U>::CpgHwRecomputeStage1Process()
{
    LocalTensor<float> dsBlock = dsBlockBuf.Get<float>();
    LocalTensor<float> dbBlock = dbBlockBuf.Get<float>();
    LocalTensor<float> sumPart = sumPartBuf.Get<float>();
    LocalTensor<float> reduceTmp = reduceTmpBuf.Get<float>();
    LocalTensor<float> dsCache = dsCacheBuf.Get<float>();
    LocalTensor<float> dbCache = dbCacheBuf.Get<float>();
    int64_t ncLoopCnt = stage1NcBasicBlockCnt + ((stage1NcTailBlockLen != 0) ? 1 : 0);
    // 计算循环的数量：没有主块也至少处理1个尾块
    int64_t hwLoopCnt = (stage1BasicBlockLoopCnt != 0) ? stage1BasicBlockLoopCnt : 1;
    // N=1高速分支：dbeta=本stage的db行和（NC reduce恒等），结果行直接cast写出dbetaOut；
    // wsDs/wsDb仅stage2消费（dx/dgamma），N=1且无消费者时不落GM
    bool wsWriteNeeded = (N != 1) || (dxIsRequire || dgammaIsRequire);
    bool N1Direct = (N == 1) && dbetaIsRequire; // N=1且dbeta有输出：db行和即dbeta，结果行直出
    for (int64_t ncLoopIdx = 0; ncLoopIdx < ncLoopCnt; ncLoopIdx++) {
        int64_t curNC = (ncLoopIdx == stage1NcBasicBlockCnt && stage1NcTailBlockLen != 0) ? stage1NcTailBlockLen :
                                                                                            stage1NcFactor;
        int64_t ncOff = ncLoopIdx * stage1NcFactor; // 本核视图内NC行偏移
        for (int64_t hwLoopIdx = 0; hwLoopIdx < hwLoopCnt; hwLoopIdx++) {
            // 判断第一块是不是尾块（lngv3 transpose_gamma_beta Stage1样式）：没有主块时主块即尾块
            int64_t curHW = (stage1BasicBlockLoopCnt != 0) ? stage1HwFactor : stage1HwTail;
            // 1. 主块：搬入dy/x并物化ds=x*dy、db=dy到fp32数据块（不reduce）
            LocalTensor<T> dyMain;
            LocalTensor<T> xMain;
            CpgHwRecomputeStage1LoadBlock(ncOff, hwLoopIdx * stage1HwFactor, curNC, curHW, dyMain, xMain);
            Stage1ComputeMainBlock(dyMain, xMain, dsBlock, dbBlock, curNC, curHW);
            inQueueDy.FreeTensor(dyMain);
            inQueueX.FreeTensor(xMain);
            // 2. 折叠块：与主块配对（整长折叠块或HW尾块），计算结果直接加到主块数据块上
            bool hasFold = (stage1BasicBlockLoopCnt != 0) &&
                           ((hwLoopIdx < stage1MainFoldCnt) ||
                            (hwLoopIdx == stage1MainFoldCnt && stage1HwTail > 0 && stage1HwFullBlockCnt != 0));
            if (hasFold) {
                int64_t foldHw = (hwLoopIdx < stage1MainFoldCnt) ? stage1HwFactor : stage1HwTail;
                int64_t foldHwOff = (hwLoopIdx + stage1BasicBlockLoopCnt) * stage1HwFactor;
                LocalTensor<T> dyFold;
                LocalTensor<T> xFold;
                CpgHwRecomputeStage1LoadBlock(ncOff, foldHwOff, curNC, foldHw, dyFold, xFold);
                Stage1ComputeFoldAddBlock(dyFold, xFold, dsBlock, dbBlock, curNC, foldHw);
                inQueueDy.FreeTensor(dyFold);
                inQueueX.FreeTensor(xFold);
            }
            // 3. 求和环节（reduce位置在折叠块加到主块之后）：数据块按行AR reduce成[curNC]，
            //    再轮间UpdataCache二分树累加（cacheId一次计算，ds/db共用）
            int64_t cacheId = GetCacheId(hwLoopIdx);
            LastReduceSum(sumPart, dsBlock, reduceTmp, curNC, curHW, stage1HwFactorAlign);
            UpdateCache(dsCache, sumPart, cacheId, stage1RowsAlign, curNC);
            LastReduceSum(sumPart, dbBlock, reduceTmp, curNC, curHW, stage1HwFactorAlign);
            UpdateCache(dbCache, sumPart, cacheId, stage1RowsAlign, curNC);
        }
        // 单核持有完整HW，无需多核同步：直接取二分树结果cache层搬出到GM
        if (wsWriteNeeded) {
            CpgHwRecomputeStage1CopyOutResult(outQueueDs, dsWorkspaceGMStage1[ncOff],
                                              dsCache[stage1ResultCacheId * stage1RowsAlign], curNC);
            CpgHwRecomputeStage1CopyOutResult(outQueueDb, dbWorkspaceGMStage1[ncOff],
                                              dbCache[stage1ResultCacheId * stage1RowsAlign], curNC);
        }
        if (N1Direct) {
            // N=1高速分支：db结果行即dbeta（NC reduce恒等），直接cast写出dbetaOut
            CpgHwRecomputeStage1CopyOutDbetaDirect(dbCache[stage1ResultCacheId * stage1RowsAlign], ncOff, curNC);
        }
    }
}

// 单个HW分块搬入：dy/x [ncOff起curNC行]x[hwOff起curHw列]（按行pitch=HwAlign对齐搬入，GM行距
// 整行HxW），主块/折叠块共用
template <typename T, typename U>
__aicore__ inline void GroupNormGradCpgHwRecompute<T, U>::CpgHwRecomputeStage1LoadBlock(int64_t ncOff, int64_t hwOff,
                                                                                        int64_t curNC, int64_t curHw,
                                                                                        LocalTensor<T>& dyBlock,
                                                                                        LocalTensor<T>& xBlock)
{
    int64_t gmOffset = ncOff * HxW + hwOff;
    dyBlock = inQueueDy.AllocTensor<T>();
    CopyIn(dyBlock, dyInTensorGMStage1[gmOffset], curNC, curHw, stage1HwFactorAlign, HxW);
    inQueueDy.EnQue(dyBlock);
    xBlock = inQueueX.AllocTensor<T>();
    CopyIn(xBlock, xInTensorGMStage1[gmOffset], curNC, curHw, stage1HwFactorAlign, HxW);
    inQueueX.EnQue(xBlock);
    dyBlock = inQueueDy.DeQue<T>();
    xBlock = inQueueX.DeQue<T>();
}

// 主块乘法物化：ds=x*dy、db=dy物化到fp32数据块（b16在寄存器内cast到fp32；不reduce，
// reduce统一在折叠块加到主块之后进行）
template <typename T, typename U>
__aicore__ inline void GroupNormGradCpgHwRecompute<T, U>::Stage1ComputeMainBlock(const LocalTensor<T>& dyBlock,
                                                                                 const LocalTensor<T>& xBlock,
                                                                                 const LocalTensor<float>& dsBlock,
                                                                                 const LocalTensor<float>& dbBlock,
                                                                                 int64_t curNC, int64_t curHw)
{
    __ubuf__ T* ubDy = (__ubuf__ T*)dyBlock.GetPhyAddr();
    __ubuf__ T* ubX = (__ubuf__ T*)xBlock.GetPhyAddr();
    __ubuf__ float* ubDs = (__ubuf__ float*)dsBlock.GetPhyAddr();
    __ubuf__ float* ubDb = (__ubuf__ float*)dbBlock.GetPhyAddr();
    uint16_t loopCnt = static_cast<uint16_t>((curHw + VecLen_ - 1) / VecLen_);
    __VEC_SCOPE__
    {
        RegTensor<float> vregX;
        RegTensor<float> vregDy;
        MaskReg preg;
        Reg::AddrReg aT;   // dy/x 的 [r][i] 两层偏移（T 口径）
        Reg::AddrReg aF32; // ds/db 的 [r][i] 两层偏移（float 口径）
        uint32_t rowStride = static_cast<uint32_t>(stage1HwFactorAlign); // 循环内只读局部量
        uint32_t hwNum = static_cast<uint32_t>(curHw);
        for (uint16_t r = 0; r < static_cast<uint16_t>(curNC); r++) {
            uint32_t maskCnt = hwNum;
            for (uint16_t i = 0; i < loopCnt; i++) {
                preg = UpdateMask<float>(maskCnt);
                // 偏移 = r*rowStride + i*VecLen_：两层循环轴交给地址寄存器累加
                aT = Reg::CreateAddrReg<T>(r, rowStride, i, VecLen_);
                aF32 = Reg::CreateAddrReg<float>(r, rowStride, i, VecLen_);
                LoadOneTensorForDtypeT<T>(ubDy, vregDy, preg, aT);
                LoadOneTensorForDtypeT<T>(ubX, vregX, preg, aT);
                Mul(vregX, vregX, vregDy, preg);
                StoreAlign(ubDs, vregX, aF32, preg);
                StoreAlign(ubDb, vregDy, aF32, preg);
            }
        }
    }
}

// 折叠块计算并加到主块数据块上：ds += x*dy、db += dy（lngv3 ComputeDyMulXNormFold样式，
// b16在寄存器内cast；折叠值驻留主块前foldHw列，随主块一并reduce）
template <typename T, typename U>
__aicore__ inline void GroupNormGradCpgHwRecompute<T, U>::Stage1ComputeFoldAddBlock(const LocalTensor<T>& dyBlock,
                                                                                    const LocalTensor<T>& xBlock,
                                                                                    const LocalTensor<float>& dsBlock,
                                                                                    const LocalTensor<float>& dbBlock,
                                                                                    int64_t curNC, int64_t foldHw)
{
    __ubuf__ T* ubDy = (__ubuf__ T*)dyBlock.GetPhyAddr();
    __ubuf__ T* ubX = (__ubuf__ T*)xBlock.GetPhyAddr();
    __ubuf__ float* ubDs = (__ubuf__ float*)dsBlock.GetPhyAddr();
    __ubuf__ float* ubDb = (__ubuf__ float*)dbBlock.GetPhyAddr();
    uint16_t loopCnt = static_cast<uint16_t>((foldHw + VecLen_ - 1) / VecLen_);
    __VEC_SCOPE__
    {
        RegTensor<float> vregX;
        RegTensor<float> vregDy;
        RegTensor<float> dsReg;
        RegTensor<float> dbReg;
        MaskReg preg;
        Reg::AddrReg aT;   // dy/x 的 [r][i] 两层偏移（T 口径）
        Reg::AddrReg aF32; // ds/db 的 [r][i] 两层偏移（float 口径）
        uint32_t rowStride = static_cast<uint32_t>(stage1HwFactorAlign); // 循环内只读局部量
        uint32_t foldHwNum = static_cast<uint32_t>(foldHw);
        for (uint16_t r = 0; r < static_cast<uint16_t>(curNC); r++) {
            uint32_t maskCnt = foldHwNum;
            for (uint16_t i = 0; i < loopCnt; i++) {
                preg = UpdateMask<float>(maskCnt);
                // 偏移 = r*rowStride + i*VecLen_：两层循环轴交给地址寄存器累加
                aT = Reg::CreateAddrReg<T>(r, rowStride, i, VecLen_);
                aF32 = Reg::CreateAddrReg<float>(r, rowStride, i, VecLen_);
                LoadOneTensorForDtypeT<T>(ubDy, vregDy, preg, aT);
                LoadOneTensorForDtypeT<T>(ubX, vregX, preg, aT);
                Mul(vregX, vregX, vregDy, preg);
                LoadAlign(dsReg, ubDs, aF32);
                Add(dsReg, dsReg, vregX, preg);
                StoreAlign(ubDs, dsReg, aF32, preg);
                LoadAlign(dbReg, ubDb, aF32);
                Add(dbReg, dbReg, vregDy, preg);
                StoreAlign(ubDb, dbReg, aF32, preg);
            }
        }
    }
}

// 二分树结果cache层经outQue搬出到GM（CopyUB2UB过渡到Que tensor，EnQue/DeQue管理V->MTE3同步）
template <typename T, typename U>
__aicore__ inline void GroupNormGradCpgHwRecompute<T, U>::CpgHwRecomputeStage1CopyOutResult(
    TQue<QuePosition::VECOUT, 1>& outQueue, const GlobalTensor<float>& dstGM, const LocalTensor<float>& cacheRow,
    int64_t curNC)
{
    LocalTensor<float> outT = outQueue.AllocTensor<float>();
    CopyUB2UB(outT, cacheRow, curNC);
    outQueue.EnQue(outT);
    outT = outQueue.DeQue<float>();
    CopyOut(dstGM, outT, curNC);
    outQueue.FreeTensor(outT);
}

// ==================== HW=1高速分支：stage1 flat直出 ====================
// [NC,1]的行列为元素连续的flat向量（HW=1行和=元素本身）：物化ds/db块+LastReduceSum+UpdataCache+
// 结果行CopyUB2UB过渡链路整体跳过——dy/x按[curNC]1D直搬，ds=x*dy/db=dy双流elementwise VF直写
// outQue tensor（段masked全VL向量化，替代通用路径逐行1/64掩码）。
// 与非HW=1通路一致：块内先把ds/db算完，末尾才按输出需求决定搬运目标——wsWriteNeeded落wsDs/wsDb
// （stage2消费），N1Direct时db流值即dbeta（NC reduce恒等）cast落U直出dbetaOut
template <typename T, typename U>
__aicore__ inline void GroupNormGradCpgHwRecompute<T, U>::CpgHwRecomputeStage1ProcessHw1()
{
    bool wsWriteNeeded = (N != 1) || (dxIsRequire || dgammaIsRequire); // wsDs/wsDb仅stage2消费
    bool N1Direct = (N == 1) && dbetaIsRequire; // N=1且dbeta有输出：db流值即dbeta，同块内直出
    int64_t ncLoopCnt = stage1NcBasicBlockCnt + ((stage1NcTailBlockLen != 0) ? 1 : 0);
    for (int64_t ncLoopIdx = 0; ncLoopIdx < ncLoopCnt; ncLoopIdx++) {
        int64_t curNC = (ncLoopIdx == stage1NcBasicBlockCnt && stage1NcTailBlockLen != 0) ? stage1NcTailBlockLen :
                                                                                            stage1NcFactor;
        int64_t ncOff = ncLoopIdx * stage1NcFactor; // 本核视图内NC行偏移
        // 1. 计算：dy/x 1D直搬 → ds=x*dy、db=dy 双流VF直写outQue（与输出需求无关，先算完）
        LocalTensor<T> dyTile = inQueueDy.AllocTensor<T>();
        CopyIn(dyTile, dyInTensorGMStage1[ncOff], curNC);
        inQueueDy.EnQue(dyTile);
        LocalTensor<T> xTile = inQueueX.AllocTensor<T>();
        CopyIn(xTile, xInTensorGMStage1[ncOff], curNC);
        inQueueX.EnQue(xTile);
        dyTile = inQueueDy.DeQue<T>();
        xTile = inQueueX.DeQue<T>();
        LocalTensor<float> dsOut = outQueueDs.AllocTensor<float>();
        LocalTensor<float> dbOut = outQueueDb.AllocTensor<float>();
        LocalTensor<U> dbetaOut;
        Stage1Hw1FlatDualVF(dyTile, xTile, dsOut, dbOut, curNC);
        if (N1Direct) {
            // db流值即dbeta：dbOut未Free，U tensor落到outQueueDb第二段（fp32口径富余）；
            // cast与VF同在VEC段，读刚写好的dbOut安全
            dbetaOut = outQueueDb.AllocTensor<U>();
            Stage1CastRowToUVF(dbOut, dbetaOut, curNC);
        }
        inQueueDy.FreeTensor(dyTile);
        inQueueX.FreeTensor(xTile);
        // 2. 搬出：仅在此按输出需求决定搬到哪（wsDs/wsDb给stage2、dbetaOut给dbeta）
        if (wsWriteNeeded) {
            outQueueDs.EnQue(dsOut);
            outQueueDb.EnQue(dbOut);
            dsOut = outQueueDs.DeQue<float>();
            dbOut = outQueueDb.DeQue<float>();
            CopyOut(dsWorkspaceGMStage1[ncOff], dsOut, curNC);
            CopyOut(dbWorkspaceGMStage1[ncOff], dbOut, curNC);
        }
        outQueueDs.FreeTensor(dsOut);
        if (N1Direct) {
            outQueueDb.EnQue(dbetaOut);
            dbetaOut = outQueueDb.DeQue<U>();
            CopyOut(dbetaOutTensorGMStage1[ncOff], dbetaOut, curNC); // 核基址视图+核内偏移（N=1时NC偏移即C偏移）
            outQueueDb.FreeTensor(dbetaOut);
        }
        outQueueDb.FreeTensor(dbOut);
    }
}

// N=1 dbeta直出（通用stage1路径共用）：db二分树结果行cast到U经outQueueDb（fp32口径buffer，
// U半量富余）1D搬出dbetaOut（db行和即最终输出，NC reduce恒等；原wsDb落GM+stage4读回退化；
// cast与stage4的VFCastFloat2T同castTrait位级等价）
template <typename T, typename U>
__aicore__ inline void GroupNormGradCpgHwRecompute<T, U>::CpgHwRecomputeStage1CopyOutDbetaDirect(
    const LocalTensor<float>& dbCacheRow, int64_t ncOff, int64_t curNC)
{
    LocalTensor<U> dbetaOut = outQueueDb.AllocTensor<U>();
    Stage1CastRowToUVF(dbCacheRow, dbetaOut, curNC);
    outQueueDb.EnQue(dbetaOut);
    dbetaOut = outQueueDb.DeQue<U>();
    CopyOut(dbetaOutTensorGMStage1[ncOff], dbetaOut, curNC); // 核基址视图+核内偏移（N=1时NC偏移即C偏移）
    outQueueDb.FreeTensor(dbetaOut);
}

// HW=1 flat双流elementwise VF：ds=x*dy、db=dy（装载即cast，HW=1行和=元素本身）直写dsOut/dbOut
// 两个fp32 outQue tensor（段masked，全VL向量化）
template <typename T, typename U>
__aicore__ inline void GroupNormGradCpgHwRecompute<T, U>::Stage1Hw1FlatDualVF(const LocalTensor<T>& dyTile,
                                                                              const LocalTensor<T>& xTile,
                                                                              const LocalTensor<float>& dsOut,
                                                                              const LocalTensor<float>& dbOut,
                                                                              int64_t curNC)
{
    __ubuf__ T* ubDy = (__ubuf__ T*)dyTile.GetPhyAddr();
    __ubuf__ T* ubX = (__ubuf__ T*)xTile.GetPhyAddr();
    __ubuf__ float* ubDs = (__ubuf__ float*)dsOut.GetPhyAddr();
    __ubuf__ float* ubDb = (__ubuf__ float*)dbOut.GetPhyAddr();
    uint16_t loopCnt = static_cast<uint16_t>((curNC + VecLen_ - 1) / VecLen_);
    __VEC_SCOPE__
    {
        RegTensor<float> vregX;
        RegTensor<float> vregDy;
        MaskReg preg;
        Reg::AddrReg aT;   // dy/x 元素偏移（T 口径）
        Reg::AddrReg aF32; // ds/db 元素偏移（float 口径）
        uint32_t sreg = static_cast<uint32_t>(curNC);
        for (uint16_t i = 0; i < loopCnt; i++) {
            preg = UpdateMask<float>(sreg);
            aT = Reg::CreateAddrReg<T>(i, VecLen_);
            aF32 = Reg::CreateAddrReg<float>(i, VecLen_);
            LoadOneTensorForDtypeT<T>(ubDy, vregDy, preg, aT);
            LoadOneTensorForDtypeT<T>(ubX, vregX, preg, aT);
            Mul(vregX, vregX, vregDy, preg);
            StoreAlign(ubDs, vregX, aF32, preg);
            StoreAlign(ubDb, vregDy, aF32, preg);
        }
    }
}

// fp32结果行cast到U的flat VF（N=1 dbeta直出共用）：读fp32源行，StoreOneTensorForDtypeT落U
// （与stage4的VFCastFloat2T同castTrait位级等价）
template <typename T, typename U>
__aicore__ inline void GroupNormGradCpgHwRecompute<T, U>::Stage1CastRowToUVF(const LocalTensor<float>& srcRow,
                                                                             const LocalTensor<U>& dstU, int64_t curNC)
{
    __ubuf__ float* ubSrc = (__ubuf__ float*)srcRow.GetPhyAddr();
    __ubuf__ U* ubDst = (__ubuf__ U*)dstU.GetPhyAddr();
    uint16_t loopCnt = static_cast<uint16_t>((curNC + VecLen_ - 1) / VecLen_);
    __VEC_SCOPE__
    {
        RegTensor<float> srcReg;
        MaskReg preg;
        uint32_t sreg = static_cast<uint32_t>(curNC);
        Reg::AddrReg aSrc; // fp32 源行（float 口径）
        Reg::AddrReg aDst; // U 目标行（U 口径）
        for (uint16_t i = 0; i < loopCnt; i++) {
            preg = UpdateMask<float>(sreg);
            aSrc = Reg::CreateAddrReg<float>(i, VecLen_);
            aDst = Reg::CreateAddrReg<U>(i, VecLen_);
            LoadAlign(srcReg, ubSrc, aSrc);
            StoreOneTensorForDtypeT<U>(ubDst, srcReg, preg, aDst);
        }
    }
}

// ============================ stage2: NC reduce成NG + dgamma中间量 + c2/c3（NGLoop分核） ============================
template <typename T, typename U>
__aicore__ inline void GroupNormGradCpgHwRecompute<T, U>::CpgHwRecomputeStage2Init()
{
    GET_TILING_DATA_MEMBER(GroupNormGradCpgHwRecomputeTilingData, cPerGStage2, stage2Td, tilingDataAddr_);
    stage2GFactor = stage2Td.stage2GFactor;
    stage2CpgFactor = stage2Td.stage2CpgFactor;
    stage2CpgBasicBlockLoopCnt = stage2Td.stage2CpgBasicBlockLoopCnt;

    // G方向派生（Init内计算不下发）：GLoopCnt用于块序号取余定位G尾块
    stage2GLoopCnt = CeilDiv(G, static_cast<int64_t>(stage2GFactor));
    stage2GTailBlockLen = G % stage2GFactor;
    stage2GFactorAlign = CeilAlign(stage2GFactor, GF_CPG_ALIGN_ELEMS);
    stage2CpgFactorAlign = CeilAlign(stage2CpgFactor, GF_CPG_ALIGN_ELEMS);
    // 本核NGLoop块范围（尾核块数派生=N*GLoopCnt-PerCore*(used-1)；g方向起点=PerCore×blockIdx）
    uint32_t ngLoopPerCore = stage2Td.stage2NGLoopPerCore;
    bool isTailCore = (curBlockIdx_ == static_cast<int32_t>(stage2UsedCoreNum - 1));
    int64_t ngLoopBlocks = N * stage2GLoopCnt;
    stage2NGLoopCurCore = isTailCore ? ngLoopBlocks - static_cast<int64_t>(ngLoopPerCore) *
                                                          (static_cast<int64_t>(stage2UsedCoreNum) - 1) :
                                       static_cast<int64_t>(ngLoopPerCore);
    gCurCoreFirstIdx = static_cast<int64_t>(curBlockIdx_) * ngLoopPerCore;
    // Cpg方向派生：整块数/折叠块数/尾块（尾块必落折叠侧：主块数<整块数恒成立）；
    // CpgFactor<=CperG故轮数>=1恒成立，二分树cache层数/结果层直接派生（主块数为2的幂：
    // cache层数=GetCacheId(主块数-1)+1）
    stage2CpgFullBlockCnt = CPerG / stage2CpgFactor;
    stage2CpgMainFoldCnt = stage2CpgFullBlockCnt - stage2CpgBasicBlockLoopCnt;
    stage2CpgTailBlockLen = CPerG % stage2CpgFactor;
    stage2ResultCacheId = GetCacheId(stage2CpgBasicBlockLoopCnt - 1);
    stage2CacheBufferCount = stage2ResultCacheId + 1;

    stageBufPool.Reset();
    pipe_->InitBufPool(stageBufPool, ubSize, baseBufPool);
    // mean/rstd搬入Que（双buffer，U类型）+ cast到fp32行（块内dgamma/c2c3共用）
    stageBufPool.InitBuffer(inQueueMean, DOUBLE_BUFFER, stage2GFactorAlign * sizeof(U));
    stageBufPool.InitBuffer(inQueueRstd, DOUBLE_BUFFER, stage2GFactorAlign * sizeof(U));
    stageBufPool.InitBuffer(meanF32Buf, stage2GFactorAlign * sizeof(float));
    stageBufPool.InitBuffer(rstdF32Buf, stage2GFactorAlign * sizeof(float));
    // ds/db搬入Que（双buffer[GF,CpgAlign]，float：主块/折叠块即双buffer本体，GM行距CPerG、
    // UB行距CpgFactorAlign行首32B对齐——factor特别小时按向上对齐后的尺寸分配）
    uint32_t blockBufSize = stage2GFactor * stage2CpgFactorAlign * sizeof(float);
    stageBufPool.InitBuffer(inQueueDs, DOUBLE_BUFFER, blockBufSize);
    stageBufPool.InitBuffer(inQueueDb, DOUBLE_BUFFER, blockBufSize);
    if (dgammaIsRequire) {
        // dgamma中间量搬出Que（双buffer[GF,CpgF]，GM行距CPerG）
        stageBufPool.InitBuffer(outQueueDgamma, DOUBLE_BUFFER, blockBufSize);
    }
    if (dxIsRequire) {
        // gamma搬入Que（双buffer[GF,CpgF]，U类型，GM行距CPerG）
        stageBufPool.InitBuffer(inQueueGamma, DOUBLE_BUFFER, stage2GFactor * stage2CpgFactorAlign * sizeof(U));
        // ds/db二分树cache：[cacheBufferCount][GFAlign]两份（轮内数据块已按行reduce成[curG]行向量）
        stageBufPool.InitBuffer(dsSumCacheBuf, stage2CacheBufferCount * stage2GFactorAlign * sizeof(float));
        stageBufPool.InitBuffer(dbSumCacheBuf, stage2CacheBufferCount * stage2GFactorAlign * sizeof(float));
        // 轮内reduce结果行 + LastReduceSum折叠临时：CpgFactor>2VL走通用路径，每行ceil(CpgF/VL)段
        // 二分配对折叠为foldPoint个部分和落[GF x 对齐foldPoint]二维中间态（行距按blocksize/fp32对齐
        // 吸收StoreUnAlign块冲刷），再SmallR收尾；<=2VL走SmallR路径不消费，占位[VecLen]
        stageBufPool.InitBuffer(sumPartBuf, stage2GFactorAlign * sizeof(float));
        if (stage2CpgFactor > CONST_TWO * VecLen_) {
            int64_t foldPoint = FindNearestPower2(
                CeilDiv(static_cast<int64_t>(stage2CpgFactor), static_cast<int64_t>(VecLen_)));
            uint32_t reduceTmpStride = static_cast<uint32_t>(
                Aligned(foldPoint, static_cast<int64_t>(BLOCK_BYTES / sizeof(float))));
            stageBufPool.InitBuffer(reduceSumTmpBuf, stage2GFactor * reduceTmpStride * sizeof(float));
        } else {
            stageBufPool.InitBuffer(reduceSumTmpBuf, VecLen_ * sizeof(float));
        }
        // c2/c3搬出Que（双buffer[GFAlign]，ComputeC2C3直接写入Que tensor）
        stageBufPool.InitBuffer(outQueueNgRow, DOUBLE_BUFFER, stage2GFactorAlign * sizeof(float));
    }
}

// UB切分层：本核NGLoop块loop（块序号取余/取商定位g/n），单块交给ComputeBlock完整处理；块间串行
template <typename T, typename U>
__aicore__ inline void GroupNormGradCpgHwRecompute<T, U>::CpgHwRecomputeStage2Process()
{
    if (!dxIsRequire && !dgammaIsRequire) {
        return;
    }
    LocalTensor<float> meanF32 = meanF32Buf.Get<float>();
    LocalTensor<float> rstdF32 = rstdF32Buf.Get<float>();
    // dx路径专用（dgamma-only时不分配不消费，仅占位）
    LocalTensor<float> dsSumCache;
    LocalTensor<float> dbSumCache;
    LocalTensor<float> sumPart;
    LocalTensor<float> reduceSumTmp;
    if (dxIsRequire) {
        dsSumCache = dsSumCacheBuf.Get<float>();
        dbSumCache = dbSumCacheBuf.Get<float>();
        sumPart = sumPartBuf.Get<float>();
        reduceSumTmp = reduceSumTmpBuf.Get<float>();
    }
    for (int64_t ngLoopIdx = 0; ngLoopIdx < stage2NGLoopCurCore; ngLoopIdx++) {
        int64_t ngBlockIdx = gCurCoreFirstIdx + ngLoopIdx;
        int64_t gIdx = ngBlockIdx % stage2GLoopCnt;
        int64_t nIdx = ngBlockIdx / stage2GLoopCnt;
        // G尾块：g方向最后一个分块不足GFactor时按GTailBlockLen计
        int64_t curG = (gIdx == stage2GLoopCnt - 1 && stage2GTailBlockLen != 0) ? stage2GTailBlockLen : stage2GFactor;
        int64_t gOffset = gIdx * stage2GFactor;
        int64_t ngOffset = nIdx * G + gOffset;
        CpgHwRecomputeStage2ComputeBlock(nIdx, gOffset, ngOffset, curG, meanF32, rstdF32, dsSumCache, dbSumCache,
                                         sumPart, reduceSumTmp);
    }
}

// 单个NGLoop数据块处理：mean/rstd整行搬入 -> Cpg方向二分折叠分块=轮（dgamma分支+乘gamma+
// 折叠Add+AR reduce+UpdataCache，lngv3顺序：先把fold加到main上，再LastReduceSum，再UpdataCache）
// -> 块末二分树结果行vector计算c2/c3搬出workspace
template <typename T, typename U>
__aicore__ inline void GroupNormGradCpgHwRecompute<T, U>::CpgHwRecomputeStage2ComputeBlock(
    int64_t nIdx, int64_t gOffset, int64_t ngOffset, int64_t curG, const LocalTensor<float>& meanF32,
    const LocalTensor<float>& rstdF32, const LocalTensor<float>& dsSumCache, const LocalTensor<float>& dbSumCache,
    const LocalTensor<float>& sumPart, const LocalTensor<float>& reduceSumTmp)
{
    // 搬入mean rstd（ngOffset，长度curG，vector方式整行搬入并落fp32行）
    CpgHwRecomputeStage2LoadNgRow(inQueueMean, meanInTensorGM[ngOffset], curG, meanF32);
    CpgHwRecomputeStage2LoadNgRow(inQueueRstd, rstdInTensorGM[ngOffset], curG, rstdF32);
    // 计算循环的数量：没有主块也至少处理1个尾块
    int64_t cpgLoopCnt = (stage2CpgBasicBlockLoopCnt != 0) ? stage2CpgBasicBlockLoopCnt : 1;
    for (int64_t cpgLoopIdx = 0; cpgLoopIdx < cpgLoopCnt; cpgLoopIdx++) {
        // 判断第一块是不是尾块（lngv3样式）：没有主块（整块）时主块即尾块
        int64_t curCpg = (stage2CpgBasicBlockLoopCnt != 0) ? stage2CpgFactor : stage2CpgTailBlockLen;
        int64_t cpgOff = cpgLoopIdx * stage2CpgFactor;
        int64_t cStart = gOffset * CPerG + cpgOff; // gamma与wsDs/wsDb共同的组内C起点
        int64_t ncStart = nIdx * C + cStart;       // wsDs/wsDb/wsDgamma的NC偏移
        // 1. 主块：搬入ds/db/gamma [curG, curCpg]（GM行距CPerG）
        LocalTensor<float> dsMain = CpgHwRecomputeStage2LoadBlock(inQueueDs, dsWorkspaceGM[ncStart], curG, curCpg);
        LocalTensor<float> dbMain = CpgHwRecomputeStage2LoadBlock(inQueueDb, dbWorkspaceGM[ncStart], curG, curCpg);
        LocalTensor<U> gammaMain;
        if (dxIsRequire) {
            gammaMain = CpgHwRecomputeStage2LoadBlock(inQueueGamma, gammaInTensorGM[cStart], curG, curCpg);
        }
        // 2. dgamma中间量：用原始ds/db先行计算搬出（先于乘gamma，mean/rstd按行BRC广播）；
        // N=1时中间量即最终输出（NC reduce恒等），直出dgammaOut并跳过wsDgamma，N>1才落中间量
        if (dgammaIsRequire) {
            if (N == 1) {
                CpgHwRecomputeStage2DgammaN1Direct(cStart, dsMain, dbMain, meanF32, rstdF32, curG, curCpg);
            } else {
                CpgHwRecomputeStage2ComputeDgammaBlock(dgammaWorkspaceGM[ncStart], cStart, dsMain, dbMain, meanF32,
                                                       rstdF32, curG, curCpg);
            }
        }
        // 3. 主块乘gamma（物化乘积到数据块本体，reduce阶段纯求和）
        if (dxIsRequire) {
            CpgHwRecomputeStage2MulBlockByGamma(dsMain, gammaMain, curG, curCpg);
            CpgHwRecomputeStage2MulBlockByGamma(dbMain, gammaMain, curG, curCpg);
            inQueueGamma.FreeTensor(gammaMain);
        }
        // 4. 折叠块：与主块配对（整长折叠块或组内尾块），dgamma分支+乘gamma后Add到主块上
        bool hasFold = (stage2CpgBasicBlockLoopCnt != 0) && ((cpgLoopIdx < stage2CpgMainFoldCnt) ||
                                                             (cpgLoopIdx == stage2CpgMainFoldCnt &&
                                                              stage2CpgTailBlockLen > 0 && stage2CpgFullBlockCnt != 0));
        if (hasFold) {
            int64_t foldCpg = (cpgLoopIdx < stage2CpgMainFoldCnt) ? stage2CpgFactor : stage2CpgTailBlockLen;
            int64_t foldCOff = (cpgLoopIdx + stage2CpgBasicBlockLoopCnt) * stage2CpgFactor;
            int64_t foldCStart = gOffset * CPerG + foldCOff;
            int64_t foldNcStart = nIdx * C + foldCStart;
            LocalTensor<float> dsFold = CpgHwRecomputeStage2LoadBlock(inQueueDs, dsWorkspaceGM[foldNcStart], curG,
                                                                      foldCpg);
            LocalTensor<float> dbFold = CpgHwRecomputeStage2LoadBlock(inQueueDb, dbWorkspaceGM[foldNcStart], curG,
                                                                      foldCpg);
            LocalTensor<U> gammaFold;
            if (dxIsRequire) {
                gammaFold = CpgHwRecomputeStage2LoadBlock(inQueueGamma, gammaInTensorGM[foldCStart], curG, foldCpg);
            }
            if (dgammaIsRequire) {
                if (N == 1) {
                    CpgHwRecomputeStage2DgammaN1Direct(foldCStart, dsFold, dbFold, meanF32, rstdF32, curG, foldCpg);
                } else {
                    CpgHwRecomputeStage2ComputeDgammaBlock(dgammaWorkspaceGM[foldNcStart], foldCStart, dsFold, dbFold,
                                                           meanF32, rstdF32, curG, foldCpg);
                }
            }
            if (dxIsRequire) {
                CpgHwRecomputeStage2MulBlockByGamma(dsFold, gammaFold, curG, foldCpg);
                CpgHwRecomputeStage2MulBlockByGamma(dbFold, gammaFold, curG, foldCpg);
                inQueueGamma.FreeTensor(gammaFold);
                // 把折叠块加到主块上
                VectorAdd(dsMain, dsMain, dsFold, curG, foldCpg, stage2CpgFactorAlign);
                VectorAdd(dbMain, dbMain, dbFold, curG, foldCpg, stage2CpgFactorAlign);
            }
            inQueueDs.FreeTensor(dsFold);
            inQueueDb.FreeTensor(dbFold);
        }
        // 5. 求和环节：LastReduceSum + UpdataCache（轮内数据块按行AR reduce成[curG]，cache行累加；
        //    cacheId一次计算，ds/db共用）
        if (dxIsRequire) {
            int64_t cacheId = GetCacheId(cpgLoopIdx);
            LastReduceSum(sumPart, dsMain, reduceSumTmp, curG, curCpg, stage2CpgFactorAlign);
            UpdateCache(dsSumCache, sumPart, cacheId, stage2GFactorAlign, curG);
            LastReduceSum(sumPart, dbMain, reduceSumTmp, curG, curCpg, stage2CpgFactorAlign);
            UpdateCache(dbSumCache, sumPart, cacheId, stage2GFactorAlign, curG);
        }
        inQueueDs.FreeTensor(dsMain);
        inQueueDb.FreeTensor(dbMain);
    }
    // 块末：取出二分树结果行（sum1/sum2），利用mean和rstd的值计算c2/c3（vector方式）并搬入
    // workspace（stage3按ngIdx标量读回）
    if (dxIsRequire) {
        float d = static_cast<float>(CPerG * HxW);
        float s = 1.0f / d;
        LocalTensor<float> c2Row = outQueueNgRow.AllocTensor<float>();
        LocalTensor<float> c3Row = outQueueNgRow.AllocTensor<float>();
        CpgHwRecomputeComputeC2C3Rows(dsSumCache[stage2ResultCacheId * stage2GFactorAlign],
                                      dbSumCache[stage2ResultCacheId * stage2GFactorAlign], meanF32, rstdF32, c2Row,
                                      c3Row, curG, s);
        // 队列深度1：c2/c3行各自EnQue→DeQue→搬出→释放，不做连续入队
        outQueueNgRow.EnQue(c2Row);
        c2Row = outQueueNgRow.DeQue<float>();
        CopyOut(c2GM[ngOffset], c2Row, curG);
        outQueueNgRow.FreeTensor(c2Row);
        outQueueNgRow.EnQue(c3Row);
        c3Row = outQueueNgRow.DeQue<float>();
        CopyOut(c3GM[ngOffset], c3Row, curG);
        outQueueNgRow.FreeTensor(c3Row);
    }
}

// mean/rstd整行搬入并落到fp32行：U=fp32时CopyUB2UB过渡（CastToFp32From对fp32为空操作，
// 直接写入独立行前需经Que tensor过渡——家族ReinterpretCast范式的等价落地），U=b16时cast
template <typename T, typename U>
__aicore__ inline void GroupNormGradCpgHwRecompute<T, U>::CpgHwRecomputeStage2LoadNgRow(
    TQue<QuePosition::VECIN, 1>& inQueue, const GlobalTensor<U>& srcGM, int64_t curG, const LocalTensor<float>& f32Row)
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

// [curG,curCpg]数据块搬入（GM行距CPerG、UB行距CpgFactorAlign），主块/折叠块共用
template <typename T, typename U>
template <typename V>
__aicore__ inline LocalTensor<V> GroupNormGradCpgHwRecompute<T, U>::CpgHwRecomputeStage2LoadBlock(
    TQue<QuePosition::VECIN, 1>& inQueue, const GlobalTensor<V>& srcGM, int64_t curG, int64_t curCpg)
{
    LocalTensor<V> block = inQueue.AllocTensor<V>();
    CopyIn(block, srcGM, curG, curCpg, stage2CpgFactorAlign, CPerG);
    inQueue.EnQue(block);
    return inQueue.DeQue<V>();
}

// dgamma中间量：dgamma[g][c] = (ds[g][c] - db[g][c]*mean[g]) * rstd[g]（mean/rstd按行取单元素
// BRC广播；Neg + MulAddDst构成FMA结构，括号次序与标量版逐序一致），计算直接写入outQue
// tensor后搬出GM（GM行距CPerG）；N=1高速分支由调用点先行分派到
// CpgHwRecomputeStage2DgammaN1Direct（直出dgammaOut），本函数只处理N>1落中间量
template <typename T, typename U>
__aicore__ inline void GroupNormGradCpgHwRecompute<T, U>::CpgHwRecomputeStage2ComputeDgammaBlock(
    const GlobalTensor<float>& dgammaGM, int64_t cStart, const LocalTensor<float>& dsBlock,
    const LocalTensor<float>& dbBlock, const LocalTensor<float>& meanF32, const LocalTensor<float>& rstdF32,
    int64_t curG, int64_t curCpg)
{
    LocalTensor<float> dgammaBlock = outQueueDgamma.AllocTensor<float>();
    __ubuf__ float* ubDs = (__ubuf__ float*)dsBlock.GetPhyAddr();
    __ubuf__ float* ubDb = (__ubuf__ float*)dbBlock.GetPhyAddr();
    __ubuf__ float* ubMean = (__ubuf__ float*)meanF32.GetPhyAddr();
    __ubuf__ float* ubRstd = (__ubuf__ float*)rstdF32.GetPhyAddr();
    __ubuf__ float* ubDgamma = (__ubuf__ float*)dgammaBlock.GetPhyAddr();
    uint32_t cpgNum = static_cast<uint32_t>(curCpg); // 循环内只读局部量，避免在 VF 内访问成员
    uint32_t cpgAlign = static_cast<uint32_t>(stage2CpgFactorAlign);
    uint16_t loopCnt = static_cast<uint16_t>((cpgNum + VecLen_ - 1) / VecLen_);
    __VEC_SCOPE__
    {
        RegTensor<float> dsReg;
        RegTensor<float> dbReg;
        RegTensor<float> meanReg;
        RegTensor<float> rstdReg;
        Reg::AddrReg aRow;   // mean/rstd单元素BRC的逐g偏移（步长1）
        Reg::AddrReg aBlock; // ds/db/dgamma的[g][i]两层偏移，三流共用
        MaskReg preg;
        for (uint16_t g = 0; g < static_cast<uint16_t>(curG); g++) {
            // mean/rstd按行取单元素BRC广播（vector方式）
            aRow = Reg::CreateAddrReg<float>(g, 1);
            LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(meanReg, ubMean, aRow);
            LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(rstdReg, ubRstd, aRow);
            uint32_t sreg = cpgNum;
            for (uint16_t i = 0; i < loopCnt; i++) {
                preg = UpdateMask<float>(sreg);
                // 偏移 = g*cpgAlign + i*VecLen_：两层循环轴交给地址寄存器累加
                aBlock = Reg::CreateAddrReg<float>(g, cpgAlign, i, VecLen_);
                LoadAlign(dsReg, ubDs, aBlock);
                LoadAlign(dbReg, ubDb, aBlock);
                // dgamma = (ds - db*mean) * rstd：Neg + MulAddDst构成FMA（括号次序与标量版逐序一致）
                Neg(dbReg, dbReg, preg);                // dbReg = 0 - db
                MulAddDst(dsReg, dbReg, meanReg, preg); // dsReg = (-db)*mean + ds = ds - db*mean
                Mul(dsReg, dsReg, rstdReg, preg);       // dsReg = (ds - db*mean) * rstd
                StoreAlign(ubDgamma, dsReg, aBlock, preg);
            }
        }
    }
    outQueueDgamma.EnQue(dgammaBlock);
    dgammaBlock = outQueueDgamma.DeQue<float>();
    CopyOut(dgammaGM, dgammaBlock, curG, curCpg, CPerG, stage2CpgFactorAlign);
    outQueueDgamma.FreeTensor(dgammaBlock);
}

// N=1高速分支dgamma直出：dgamma[g][c]=(ds[g][c]-db[g][c]*mean[g])*rstd[g]（计算括号次序与通用
// 路径逐序一致），计算结果直接StoreOneTensorForDtypeT落U经outQueueDgamma（fp32口径buffer，U半量
// 富余）搬出dgammaOut（cStart行基址、GM行距CPerG与wsDgamma逐字同构——N=1时NC偏移即C偏移）；
// cast与stage4的VFCastFloat2T同castTrait位级等价，wsDgamma不再落GM
template <typename T, typename U>
__aicore__ inline void GroupNormGradCpgHwRecompute<T, U>::CpgHwRecomputeStage2DgammaN1Direct(
    int64_t cStart, const LocalTensor<float>& dsBlock, const LocalTensor<float>& dbBlock,
    const LocalTensor<float>& meanF32, const LocalTensor<float>& rstdF32, int64_t curG, int64_t curCpg)
{
    LocalTensor<U> dgammaBlock = outQueueDgamma.AllocTensor<U>();
    __ubuf__ float* ubDs = (__ubuf__ float*)dsBlock.GetPhyAddr();
    __ubuf__ float* ubDb = (__ubuf__ float*)dbBlock.GetPhyAddr();
    __ubuf__ float* ubMean = (__ubuf__ float*)meanF32.GetPhyAddr();
    __ubuf__ float* ubRstd = (__ubuf__ float*)rstdF32.GetPhyAddr();
    __ubuf__ U* ubDgamma = (__ubuf__ U*)dgammaBlock.GetPhyAddr();
    uint32_t cpgNum = static_cast<uint32_t>(curCpg); // 循环内只读局部量，避免在 VF 内访问成员
    uint32_t cpgAlign = static_cast<uint32_t>(stage2CpgFactorAlign);
    uint16_t loopCnt = static_cast<uint16_t>((cpgNum + VecLen_ - 1) / VecLen_);
    __VEC_SCOPE__
    {
        RegTensor<float> dsReg;
        RegTensor<float> dbReg;
        RegTensor<float> meanReg;
        RegTensor<float> rstdReg;
        Reg::AddrReg aRow;   // mean/rstd单元素BRC的逐g偏移（步长1）
        Reg::AddrReg aBlock; // ds/db的[g][i]两层偏移（float口径），两流共用
        Reg::AddrReg aOut;   // dgamma落U的[g][i]两层偏移（U口径）
        MaskReg preg;
        for (uint16_t g = 0; g < static_cast<uint16_t>(curG); g++) {
            // mean/rstd按行取单元素BRC广播（vector方式）
            aRow = Reg::CreateAddrReg<float>(g, 1);
            LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(meanReg, ubMean, aRow);
            LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(rstdReg, ubRstd, aRow);
            uint32_t sreg = cpgNum;
            for (uint16_t i = 0; i < loopCnt; i++) {
                preg = UpdateMask<float>(sreg);
                // 偏移 = g*cpgAlign + i*VecLen_：两层循环轴交给地址寄存器累加
                aBlock = Reg::CreateAddrReg<float>(g, cpgAlign, i, VecLen_);
                aOut = Reg::CreateAddrReg<U>(g, cpgAlign, i, VecLen_);
                LoadAlign(dsReg, ubDs, aBlock);
                LoadAlign(dbReg, ubDb, aBlock);
                // dgamma=(ds-db*mean)*rstd：Neg+MulAddDst构成FMA（括号次序与通用路径逐序一致）
                Neg(dbReg, dbReg, preg);                // dbReg = 0 - db
                MulAddDst(dsReg, dbReg, meanReg, preg); // dsReg = (-db)*mean + ds = ds - db*mean
                Mul(dsReg, dsReg, rstdReg, preg);       // dsReg = (ds - db*mean) * rstd
                StoreOneTensorForDtypeT<U>(ubDgamma, dsReg, preg, aOut);
            }
        }
    }
    outQueueDgamma.EnQue(dgammaBlock);
    dgammaBlock = outQueueDgamma.DeQue<U>();
    CopyOut(dgammaOutTensorGM[cStart], dgammaBlock, curG, curCpg, CPerG, stage2CpgFactorAlign);
    outQueueDgamma.FreeTensor(dgammaBlock);
}

// 数据块乘gamma（逐行物化乘积，reduce阶段纯求和）：block[g][:] *= gammaBlock[g][:]，
// b16 gamma在寄存器内cast（无需独立gammaF32 buffer，规避U=fp32空cast陷阱）
template <typename T, typename U>
__aicore__ inline void GroupNormGradCpgHwRecompute<T, U>::CpgHwRecomputeStage2MulBlockByGamma(
    const LocalTensor<float>& block, const LocalTensor<U>& gammaBlock, int64_t curG, int64_t curCpg)
{
    __ubuf__ float* ubBlock = (__ubuf__ float*)block.GetPhyAddr();
    __ubuf__ U* ubGamma = (__ubuf__ U*)gammaBlock.GetPhyAddr();
    uint32_t cpgNum = static_cast<uint32_t>(curCpg); // 循环内只读局部量，避免在 VF 内访问成员
    uint32_t cpgAlign = static_cast<uint32_t>(stage2CpgFactorAlign);
    uint16_t loopCnt = static_cast<uint16_t>((cpgNum + VecLen_ - 1) / VecLen_);
    __VEC_SCOPE__
    {
        RegTensor<float> vReg;
        RegTensor<float> gammaReg;
        Reg::AddrReg aBlock; // block的[g][i]两层偏移（float口径）
        Reg::AddrReg aGamma; // gamma的[g][i]两层偏移（U口径）
        MaskReg preg;
        for (uint16_t g = 0; g < static_cast<uint16_t>(curG); g++) {
            uint32_t sreg = cpgNum;
            for (uint16_t i = 0; i < loopCnt; i++) {
                preg = UpdateMask<float>(sreg);
                // 偏移 = g*cpgAlign + i*VecLen_：两层循环轴交给地址寄存器累加
                aBlock = Reg::CreateAddrReg<float>(g, cpgAlign, i, VecLen_);
                aGamma = Reg::CreateAddrReg<U>(g, cpgAlign, i, VecLen_);
                LoadAlign(vReg, ubBlock, aBlock);
                LoadOneTensorForDtypeT<U>(ubGamma, gammaReg, preg, aGamma);
                Mul(vReg, vReg, gammaReg, preg);
                StoreAlign(ubBlock, vReg, aBlock, preg);
            }
        }
    }
}

// c2/c3行计算（本模板独立持有；与small/big家族后续收敛的同名公共件逐序一致）：
// 显式使用vector的Neg + MulAddDst构成FMA结构，括号与标量版逐序一致（用户已做诱导fma的
// 括号，不得改写结合方式）：
//   c2 = (sum2*mean + (0 - sum1)) * rstd * rstd * rstd * s
//   c3 = (0 - c2) * mean + (0 - sum2*rstd*s)
template <typename T, typename U>
__aicore__ inline void GroupNormGradCpgHwRecompute<T, U>::CpgHwRecomputeComputeC2C3Rows(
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
        MaskReg preg;
        uint32_t sreg = static_cast<uint32_t>(ngCount);
        Reg::AddrReg aRow; // 六流元素偏移完全一致，共用一个地址寄存器
        for (uint16_t i = 0; i < loopCnt; i++) {
            preg = UpdateMask<float>(sreg);
            aRow = Reg::CreateAddrReg<float>(i, VecLen_);
            LoadAlign(vSum1, ubSum1, aRow);
            LoadAlign(vSum2, ubSum2, aRow);
            LoadAlign(vMean, ubMean, aRow);
            LoadAlign(vRstd, ubRstd, aRow);
            // c2 = (sum2*mean + (0 - sum1)) * rstd * rstd * rstd * s
            Neg(vC2, vSum1, preg);              // vC2 = 0 - sum1（vector neg）
            MulAddDst(vC2, vSum2, vMean, preg); // vC2 = sum2*mean + vC2（FMA）
            Mul(vC2, vC2, vRstd, preg);
            Mul(vC2, vC2, vRstd, preg);
            Mul(vC2, vC2, vRstd, preg);
            Muls(vC2, vC2, s, preg);
            StoreAlign(ubC2, vC2, aRow, preg);
            // c3 = (0 - c2)*mean + (0 - sum2*rstd*s)
            Neg(vT, vC2, preg);             // vT = 0 - c2
            Mul(vU, vSum2, vRstd, preg);    // vU = sum2*rstd
            Muls(vU, vU, s, preg);          // vU = sum2*rstd*s
            Neg(vU, vU, preg);              // vU = 0 - (sum2*rstd*s)
            MulAddDst(vU, vT, vMean, preg); // vU = vT*mean + vU（FMA）
            StoreAlign(ubC3, vU, aRow, preg);
        }
    }
}

// ============================ stage3: 计算dx（NGCpgLoop分核、cpg切UB） ============================
template <typename T, typename U>
__aicore__ inline void GroupNormGradCpgHwRecompute<T, U>::CpgHwRecomputeStage3Init()
{
    GET_TILING_DATA_MEMBER(GroupNormGradCpgHwRecomputeTilingData, cPerGStage3, stage3Td, tilingDataAddr_);
    stage3CpgFactor = stage3Td.stage3CpgFactor;
    stage3HwFactor = stage3Td.stage3HwFactor;
    // HW分块行pitch派生（行首32B对齐，冗余量不下发tilingdata）
    stage3HwAlign = CeilAlign(stage3HwFactor, static_cast<uint32_t>(BLOCK_BYTES / sizeof(T)));

    // Cpg/HW方向派生（尾轴：主块+尾块；dx为逐元素计算无跨块累计，故无折叠/UpdataCache）
    stage3CpgLoopCnt = CeilDiv(CPerG, static_cast<int64_t>(stage3CpgFactor));
    stage3CpgTail = CPerG % stage3CpgFactor;
    stage3CpgFactorAlign = CeilAlign(stage3CpgFactor, GF_CPG_ALIGN_ELEMS);
    stage3HwBasicBlockCnt = HxW / stage3HwFactor;
    stage3HwTail = HxW % stage3HwFactor;

    // 本核NGCpg块范围（尾核块数派生=NG*CpgLoopCnt-PerCore*(used-1)；cpg方向起点=
    // PerCore×blockIdx）
    uint32_t ngcpgPerCore = stage3Td.stage3NGCpgLoopPerCore;
    bool isTailCore = (curBlockIdx_ == static_cast<int32_t>(stage3UsedCoreNum - 1));
    int64_t ngcpgBlocks = N * G * stage3CpgLoopCnt; // NG×CpgLoopCnt
    stage3NGCpgLoopCurCore = isTailCore ? ngcpgBlocks - static_cast<int64_t>(ngcpgPerCore) *
                                                            (static_cast<int64_t>(stage3UsedCoreNum) - 1) :
                                          static_cast<int64_t>(ngcpgPerCore);
    ngcpgCurCoreFirstIdx = static_cast<int64_t>(curBlockIdx_) * ngcpgPerCore;

    stageBufPool.Reset();
    pipe_->InitBufPool(stageBufPool, ubSize, baseBufPool);
    // dy/x/dx按[CpgFactor, HwFactor]分块（行pitch=HwAlign行首32B对齐，GM行距整行HxW）
    uint32_t dxBufSize = stage3CpgFactor * stage3HwAlign * sizeof(T);
    stageBufPool.InitBuffer(inQueueDy3, DOUBLE_BUFFER, dxBufSize);
    stageBufPool.InitBuffer(inQueueX3, DOUBLE_BUFFER, dxBufSize);
    stageBufPool.InitBuffer(outQueueDx, DOUBLE_BUFFER, dxBufSize);
    // gamma搬入Que（双buffer）：GM源无对齐限制（movealign语义），UB目的按CpgFactorAlign
    // 32B对齐申请（不依赖TBufPool内部取整）
    stageBufPool.InitBuffer(inQueueGamma3, DOUBLE_BUFFER, stage3CpgFactorAlign * sizeof(U));
    // rstd*gamma行（单buffer：其计算与hw循环同在VEC单元串行，双buffer无收益）
    stageBufPool.InitBuffer(rstdMulGammaBuf, stage3CpgFactorAlign * sizeof(float));
}

// rstd标量读取（按GM标量读并cast到fp32；NG可超核数不做[NG]全载）
template <typename T, typename U>
__aicore__ inline float GroupNormGradCpgHwRecompute<T, U>::LoadRstdScalar(int64_t ngIdx)
{
    if constexpr (IsSameType<U, bfloat16_t>::value) {
        return ToFloat(rstdInTensorGM.GetValue(ngIdx));
    } else if constexpr (IsSameType<U, half>::value) {
        return static_cast<float>(rstdInTensorGM.GetValue(ngIdx));
    } else {
        return rstdInTensorGM.GetValue(ngIdx);
    }
}

// UB切分层：本核NGCpg块loop（块序号取余/取商定位cpg/ng），单块交给ComputeBlock完整处理；
// HW=1由编译期参数HW1决定单块走flat直出，块分解与c2/c3/rstd取数口径与通用路径完全共用
template <typename T, typename U>
template <bool HW1>
__aicore__ inline void GroupNormGradCpgHwRecompute<T, U>::CpgHwRecomputeStage3Process()
{
    LocalTensor<float> rstdMulGamma = rstdMulGammaBuf.Get<float>();
    for (int64_t ngcpgLoopIdx = 0; ngcpgLoopIdx < stage3NGCpgLoopCurCore; ngcpgLoopIdx++) {
        int64_t ngcpgBlockIdx = ngcpgCurCoreFirstIdx + ngcpgLoopIdx;
        int64_t ngIdx = ngcpgBlockIdx / stage3CpgLoopCnt;
        int64_t cpgIdx = ngcpgBlockIdx % stage3CpgLoopCnt;
        // Cpg尾块定位
        int64_t curCpg = (cpgIdx == stage3CpgLoopCnt - 1 && stage3CpgTail != 0) ? stage3CpgTail : stage3CpgFactor;
        // 搬入一个数的c2/c3/rstd（getvalue，索引ngIdx；c2/c3来自stage2写入的workspace）
        float c2 = c2GM.GetValue(ngIdx);
        float c3 = c3GM.GetValue(ngIdx);
        float rstdScalar = LoadRstdScalar(ngIdx);
        int64_t gIdx = ngIdx % G;
        int64_t nIdx = ngIdx / G;
        int64_t cpgOffset = gIdx * CPerG + cpgIdx * stage3CpgFactor;
        if constexpr (HW1) {
            CpgHwRecomputeStage3ComputeBlockHw1(nIdx, cpgOffset, curCpg, rstdScalar, c2, c3, rstdMulGamma);
        } else {
            CpgHwRecomputeStage3ComputeBlock(nIdx, cpgOffset, curCpg, rstdScalar, c2, c3, rstdMulGamma);
        }
    }
}

// 单个NGCpg数据块计算：gamma搬入cast -> rstd广播乘出rstd*gamma行驻留UB -> HW方向分块内循环
// （dy/x按[curCpg, curHw]搬入 + VF计算dx + 搬出）；HW=1不下发到本函数，由调用点
// （CpgHwRecomputeStage3Process<true>）直接分派到CpgHwRecomputeStage3ComputeBlockHw1
template <typename T, typename U>
__aicore__ inline void GroupNormGradCpgHwRecompute<T, U>::CpgHwRecomputeStage3ComputeBlock(
    int64_t nIdx, int64_t cpgOffset, int64_t curCpg, float rstdScalar, float c2, float c3,
    const LocalTensor<float>& rstdMulGamma)
{
    // 搬入stage3CpgFactor的gamma（GM源cpgOffset无对齐限制），rstd brc到一个VL乘出中间结果写UB
    LocalTensor<U> gammaU = inQueueGamma3.AllocTensor<U>();
    CopyIn(gammaU, gammaInTensorGM[cpgOffset], curCpg);
    inQueueGamma3.EnQue(gammaU);
    gammaU = inQueueGamma3.DeQue<U>();
    Stage3ComputeRstdMulGammaRow(rstdMulGamma, gammaU, rstdScalar, curCpg);
    inQueueGamma3.FreeTensor(gammaU);
    // HW方向分块内循环：同一数据块各HW分块共享rstd*gamma行与c2/c3标量
    int64_t hwLoopCnt = stage3HwBasicBlockCnt + ((stage3HwTail != 0) ? 1 : 0);
    int64_t gmRowBase = (nIdx * C + cpgOffset) * HxW;
    for (int64_t hwLoopIdx = 0; hwLoopIdx < hwLoopCnt; hwLoopIdx++) {
        int64_t curHw = (hwLoopIdx < stage3HwBasicBlockCnt) ? stage3HwFactor : stage3HwTail;
        int64_t blockOffset = gmRowBase + hwLoopIdx * stage3HwFactor;
        // 搬入[curCpg, curHw]的数据（dy和x，按行pitch=HwAlign对齐搬入，GM行距整行HxW）
        LocalTensor<T> dyTensor = inQueueDy3.AllocTensor<T>();
        CopyIn(dyTensor, dyInTensorGM[blockOffset], curCpg, curHw, stage3HwAlign, HxW);
        inQueueDy3.EnQue(dyTensor);
        LocalTensor<T> xTensor = inQueueX3.AllocTensor<T>();
        CopyIn(xTensor, xInTensorGM[blockOffset], curCpg, curHw, stage3HwAlign, HxW);
        inQueueX3.EnQue(xTensor);
        dyTensor = inQueueDy3.DeQue<T>();
        xTensor = inQueueX3.DeQue<T>();
        // 按element wise+broadcast计算出dx数据块（cpg轴步长1、hw轴步长VL）
        LocalTensor<T> dxTensor = outQueueDx.AllocTensor<T>();
        Stage3ComputeDxBlock(dxTensor, dyTensor, xTensor, rstdMulGamma, c2, c3, curCpg, curHw, stage3HwAlign);
        inQueueDy3.FreeTensor(dyTensor);
        inQueueX3.FreeTensor(xTensor);
        outQueueDx.EnQue(dxTensor);
        dxTensor = outQueueDx.DeQue<T>();
        // 搬出[curCpg, curHw]到gm（多行一次搬出：GM行距整行HxW，UB行距分块pitch）
        CopyOut(dxOutTensorGM[blockOffset], dxTensor, curCpg, curHw, HxW, stage3HwAlign);
        outQueueDx.FreeTensor(dxTensor);
    }
}

// ==================== HW=1高速分支：stage3 flat dx ====================
// stage3单块整体flat化：gamma搬入+rstd*gamma行（与通用路径共用Stage3ComputeRstdMulGammaRow，
// 已是cpg轴向量化）→dy/x按[curCpg]1D直搬→flat dx VF→dx按[curCpg]1D直搬（GM的[Cpg,HW=1]块即
// 连续[curCpg]元素；通用路径逐行BRC+逐行1/64掩码替代为全VL向量化）
template <typename T, typename U>
__aicore__ inline void GroupNormGradCpgHwRecompute<T, U>::CpgHwRecomputeStage3ComputeBlockHw1(
    int64_t nIdx, int64_t cpgOffset, int64_t curCpg, float rstdScalar, float c2, float c3,
    const LocalTensor<float>& rstdMulGamma)
{
    // 搬入gamma（GM源cpgOffset无对齐限制），rstd brc到一个VL乘出中间结果写UB
    LocalTensor<U> gammaU = inQueueGamma3.AllocTensor<U>();
    CopyIn(gammaU, gammaInTensorGM[cpgOffset], curCpg);
    inQueueGamma3.EnQue(gammaU);
    gammaU = inQueueGamma3.DeQue<U>();
    Stage3ComputeRstdMulGammaRow(rstdMulGamma, gammaU, rstdScalar, curCpg);
    inQueueGamma3.FreeTensor(gammaU);
    // HW=1：块元素基址即GM元素偏移（无HW跨距），dy/x/dx全1D直搬
    int64_t gmBase = nIdx * C + cpgOffset;
    LocalTensor<T> dyTensor = inQueueDy3.AllocTensor<T>();
    CopyIn(dyTensor, dyInTensorGM[gmBase], curCpg);
    inQueueDy3.EnQue(dyTensor);
    LocalTensor<T> xTensor = inQueueX3.AllocTensor<T>();
    CopyIn(xTensor, xInTensorGM[gmBase], curCpg);
    inQueueX3.EnQue(xTensor);
    dyTensor = inQueueDy3.DeQue<T>();
    xTensor = inQueueX3.DeQue<T>();
    // flat dx VF：rstd*gamma行向量装载（替代逐行BRC），FMA链逐序不变
    LocalTensor<T> dxTensor = outQueueDx.AllocTensor<T>();
    Stage3Hw1FlatDxVF(dxTensor, dyTensor, xTensor, rstdMulGamma, c2, c3, curCpg);
    inQueueDy3.FreeTensor(dyTensor);
    inQueueX3.FreeTensor(xTensor);
    outQueueDx.EnQue(dxTensor);
    dxTensor = outQueueDx.DeQue<T>();
    CopyOut(dxOutTensorGM[gmBase], dxTensor, curCpg); // 1D直搬
    outQueueDx.FreeTensor(dxTensor);
}

// HW=1 flat dx VF：dx = x*c2 + dy*(rstd*gamma) + c3（Mul+MulAddDst+Add，FMA结构与通用路径
// Stage3ComputeDxBlock逐序一致）——rstd*gamma行改为向量装载（通用路径按行BRC广播），
// c2/c3标量brc到vl（块内共用），段masked全VL向量化
template <typename T, typename U>
__aicore__ inline void GroupNormGradCpgHwRecompute<T, U>::Stage3Hw1FlatDxVF(const LocalTensor<T>& dxTensor,
                                                                            const LocalTensor<T>& dyTensor,
                                                                            const LocalTensor<T>& xTensor,
                                                                            const LocalTensor<float>& prodRow, float c2,
                                                                            float c3, int64_t curCpg)
{
    __ubuf__ T* ubDx = (__ubuf__ T*)dxTensor.GetPhyAddr();
    __ubuf__ T* ubDy = (__ubuf__ T*)dyTensor.GetPhyAddr();
    __ubuf__ T* ubX = (__ubuf__ T*)xTensor.GetPhyAddr();
    __ubuf__ float* ubProd = (__ubuf__ float*)prodRow.GetPhyAddr();
    uint16_t loopCnt = static_cast<uint16_t>((curCpg + VecLen_ - 1) / VecLen_);
    __VEC_SCOPE__
    {
        RegTensor<float> vregX;
        RegTensor<float> vregDy;
        RegTensor<float> prodReg;
        RegTensor<float> c2Reg;
        RegTensor<float> c3Reg;
        MaskReg pregAll = CreateMask<float, MaskPattern::ALL>();
        MaskReg preg;
        // 取c2和c3，brc到vl（标量Duplicate广播，块内共用）
        Duplicate(c2Reg, c2, pregAll);
        Duplicate(c3Reg, c3, pregAll);
        uint32_t sreg = static_cast<uint32_t>(curCpg);
        Reg::AddrReg aT;   // dy/x/dx 三流元素偏移一致（T 口径）
        Reg::AddrReg aF32; // prod 行（float 口径）
        for (uint16_t i = 0; i < loopCnt; i++) {
            preg = UpdateMask<float>(sreg);
            aT = Reg::CreateAddrReg<T>(i, VecLen_);
            aF32 = Reg::CreateAddrReg<float>(i, VecLen_);
            LoadOneTensorForDtypeT<T>(ubDy, vregDy, preg, aT);
            LoadOneTensorForDtypeT<T>(ubX, vregX, preg, aT);
            LoadAlign(prodReg, ubProd, aF32); // rstd*gamma行向量装载（通用路径为逐行BRC）
            Mul(vregX, vregX, c2Reg, preg);
            MulAddDst(vregX, vregDy, prodReg, preg); // vregX = vregDy*prodReg + vregX
            Add(vregX, vregX, c3Reg, preg);
            StoreOneTensorForDtypeT<T>(ubDx, vregX, preg, aT);
        }
    }
}

// rstd*gamma行：rstd标量brc到一个VL（Duplicate广播），乘gamma（b16在寄存器内cast到fp32），
// 中间结果按VL长度写回UB（[curCpg]行，块内各HW分块共享）
template <typename T, typename U>
__aicore__ inline void GroupNormGradCpgHwRecompute<T, U>::Stage3ComputeRstdMulGammaRow(
    const LocalTensor<float>& prodRow, const LocalTensor<U>& gammaRow, float rstdScalar, int64_t curCpg)
{
    __ubuf__ U* ubGamma = (__ubuf__ U*)gammaRow.GetPhyAddr();
    __ubuf__ float* ubProd = (__ubuf__ float*)prodRow.GetPhyAddr();
    uint16_t loopCnt = static_cast<uint16_t>((curCpg + VecLen_ - 1) / VecLen_);
    __VEC_SCOPE__
    {
        RegTensor<float> gammaReg;
        RegTensor<float> prodReg;
        RegTensor<float> rstdReg;
        MaskReg pregAll = CreateMask<float, MaskPattern::ALL>();
        MaskReg preg;
        Duplicate(rstdReg, rstdScalar, pregAll);
        uint32_t sreg = static_cast<uint32_t>(curCpg);
        Reg::AddrReg aGamma; // gamma 行（U 口径）
        Reg::AddrReg aProd;  // prod 行（float 口径）
        for (uint16_t i = 0; i < loopCnt; i++) {
            preg = UpdateMask<float>(sreg);
            aGamma = Reg::CreateAddrReg<U>(i, VecLen_);
            aProd = Reg::CreateAddrReg<float>(i, VecLen_);
            LoadOneTensorForDtypeT<U>(ubGamma, gammaReg, preg, aGamma);
            Mul(prodReg, gammaReg, rstdReg, preg);
            StoreAlign(ubProd, prodReg, aProd, preg);
        }
    }
}

// 按行计算dx：c2/c3标量brc到vl（Duplicate广播，块内所有行共用），每行取rstd*gamma行元素
// brc到vl（行元素BRC广播），hw轴步长VL：
//   dx = x*c2 + dy*(rstd*gamma) + c3（Mul + MulAddDst + Add，FMA结构与家族ComputeDxRows逐序一致）
template <typename T, typename U>
__aicore__ inline void GroupNormGradCpgHwRecompute<T, U>::Stage3ComputeDxBlock(
    const LocalTensor<T>& dxTensor, const LocalTensor<T>& dyTensor, const LocalTensor<T>& xTensor,
    const LocalTensor<float>& prodRow, float c2, float c3, int64_t rows, int64_t hw, int64_t pitch)
{
    __ubuf__ T* ubDx = (__ubuf__ T*)dxTensor.GetPhyAddr();
    __ubuf__ T* ubDy = (__ubuf__ T*)dyTensor.GetPhyAddr();
    __ubuf__ T* ubX = (__ubuf__ T*)xTensor.GetPhyAddr();
    __ubuf__ float* ubProd = (__ubuf__ float*)prodRow.GetPhyAddr();
    uint32_t hwNum = static_cast<uint32_t>(hw);       // 循环内只读局部量
    uint32_t pitchNum = static_cast<uint32_t>(pitch); // dy/x/dx 行 pitch
    uint16_t loopCnt = static_cast<uint16_t>((hwNum + VecLen_ - 1) / VecLen_);
    __VEC_SCOPE__
    {
        RegTensor<float> vregX;
        RegTensor<float> vregDy;
        RegTensor<float> prodReg;
        RegTensor<float> c2Reg;
        RegTensor<float> c3Reg;
        MaskReg pregAll = CreateMask<float, MaskPattern::ALL>();
        MaskReg preg;
        // 取c2和c3，brc到vl（标量Duplicate广播，块内所有行共用）
        Duplicate(c2Reg, c2, pregAll);
        Duplicate(c3Reg, c3, pregAll);
        Reg::AddrReg aRow; // prod 行元素BRC的逐行偏移（步长1）
        Reg::AddrReg aT;   // dy/x/dx 的 [r][i] 两层偏移（T 口径）
        for (uint16_t r = 0; r < static_cast<uint16_t>(rows); r++) {
            // 取rstd*gamma的结果，brc到vl（行元素BRC广播）
            aRow = Reg::CreateAddrReg<float>(r, 1);
            LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(prodReg, ubProd, aRow);
            uint32_t sreg = hwNum;
            for (uint16_t i = 0; i < loopCnt; i++) {
                preg = UpdateMask<float>(sreg);
                // 偏移 = r*pitch + i*VecLen_：两层循环轴交给地址寄存器累加
                aT = Reg::CreateAddrReg<T>(r, pitchNum, i, VecLen_);
                LoadOneTensorForDtypeT<T>(ubDy, vregDy, preg, aT);
                LoadOneTensorForDtypeT<T>(ubX, vregX, preg, aT);
                Mul(vregX, vregX, c2Reg, preg);
                MulAddDst(vregX, vregDy, prodReg, preg); // vregX = vregDy*prodReg + vregX
                Add(vregX, vregX, c3Reg, preg);
                StoreOneTensorForDtypeT<T>(ubDx, vregX, preg, aT);
            }
        }
    }
}

} // namespace GroupNormGrad
#endif // GROUP_NORM_GRAD_CPG_HW_RECOMPUTE_H
