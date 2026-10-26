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
 * \brief bigNG重计算模板（BigNGRecomputeCpergHW）kernel（tilingKey 621~625）：NGLoop/NGCpgLoop
 * 分核重计算CperG/HW（stage1~stage4四段计算），承接全部计算shape（含split_cperg设计所覆盖的
 * CperG/HW/NG全域）。独立模板实现（不与mix/full_load系列共用基类/tilingdata，私有持有全部
 * 私有静态公共件）；dtype级Load/Store等轻量助手复用master公共group_norm_grad_common，
 * stage4复用group_norm_grad_nlase_reduce_common。
 * 变量命名与循环结构设计（与tiling侧逐字对齐）：
 *   stage1：NC分核（本核stage1NcCurCore行按stage1NcFactor切成stage1NcBasicBlockCnt主块+
 *           stage1NcTail尾块，单核处理其NC行的完整HW）；HW方向二分折叠（主块轮
 *           stage1BasicBlockLoopCnt+折叠块轮stage1MainFoldCnt+尾块stage1HwTail，lngv3
 *           transpose_gamma_beta Stage1样式：先把fold加到main上，再AR reduce，再UpdataCache；
 *           “没有主块也至少处理1个尾块/首块尾块判定”以主块数量为据）；结果从cache层搬出GM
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
 *   stage4：NC reduce成C（复用group_norm_grad_nlase_reduce_common：tiling解析/init/buffer
 *           分配/执行核数包裹由其自管理，mode1/mode2与buffer细节对主kernel不可见）
 * workspace布局（float元素）：wsDs[NC] | wsDb[NC] | wsDgamma[NC] | c2[NG] | c3[NG]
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
    // ==================== stage1：reduce HW得ds/db（NC分核、HW二分折叠分块） ====================
    __aicore__ inline void BigNGStage1Init();
    __aicore__ inline void BigNGStage1Process();
    // 单个HW分块计算：搬入[ncOff起curNC行]x[hwOff起curHW列]（dy与x，按行pitch=HwAlign对齐
    // 搬入），分块内两个VF覆盖curHW<=VL与curHW>VL（整长分块与HW尾块各用其口径的折叠参数）
    __aicore__ inline void BigNGStage1ComputeChunk(int64_t ncOff, int64_t hwOff, int64_t curNC, int64_t curHW,
                                                   const LocalTensor<float>& binaryTmp, const LocalTensor<float>& dsOut,
                                                   const LocalTensor<float>& dbOut);
    // 二分树结果cache层经outQue搬出到GM（CopyUB2UB过渡到Que tensor，EnQue/DeQue管理V->MTE3同步）
    __aicore__ inline void BigNGStage1CopyOutResult(TQue<QuePosition::VECOUT, 2>& outQueue,
                                                    const GlobalTensor<float>& dstGM,
                                                    const LocalTensor<float>& cacheRow, int64_t curNC);
    // ==================== stage2：NC reduce成NG + dgamma中间量 + c2/c3（NGLoop分核） ====================
    __aicore__ inline void BigNGStage2Init();
    __aicore__ inline void BigNGStage2Process();
    // 单个NGLoop数据块处理：mean/rstd整行搬入 -> Cpg方向二分折叠分块=轮（dgamma分支+乘gamma+
    // 折叠Add+AR reduce+UpdataCache）-> 块末二分树结果行vector计算c2/c3搬出workspace
    __aicore__ inline void BigNGStage2ComputeBlock(int64_t nIdx, int64_t gOffset, int64_t ngOffset, int64_t curG,
                                                   const LocalTensor<float>& meanF32, const LocalTensor<float>& rstdF32,
                                                   const LocalTensor<float>& dsSumCache,
                                                   const LocalTensor<float>& dbSumCache,
                                                   const LocalTensor<float>& sumPart,
                                                   const LocalTensor<float>& reduceSumTmp);
    // mean/rstd整行搬入（ngOffset，长度curG）并落到fp32行（块内dgamma/c2c3共用，vector方式）
    __aicore__ inline void BigNGStage2LoadNgRow(TQue<QuePosition::VECIN, 2>& inQueue, const GlobalTensor<U>& srcGM,
                                                int64_t curG, const LocalTensor<float>& f32Row);
    // [curG,curCpg]数据块搬入（GM行距CPerG、UB行距CpgFactorAlign），主块/折叠块共用
    template <typename V>
    __aicore__ inline LocalTensor<V> BigNGStage2LoadTile(TQue<QuePosition::VECIN, 2>& inQueue,
                                                         const GlobalTensor<V>& srcGM, int64_t curG, int64_t curCpg);
    // dgamma中间量：dgamma[g][c] = (ds[g][c] - db[g][c]*mean[g]) * rstd[g]（mean/rstd按行取单元素
    // BRC广播，vector方式不走标量GM取数；先于乘gamma用原始ds/db计算）并搬出GM
    __aicore__ inline void BigNGStage2ComputeDgammaChunk(
        const GlobalTensor<float>& dgammaGM, const LocalTensor<float>& dsTile, const LocalTensor<float>& dbTile,
        const LocalTensor<float>& meanF32, const LocalTensor<float>& rstdF32, int64_t curG, int64_t curCpg);
    // 数据块乘gamma（逐行物化乘积，reduce阶段纯求和）：tile[g][:] *= gammaTile[g][:]
    __aicore__ inline void BigNGStage2MulTileByGamma(const LocalTensor<float>& tile, const LocalTensor<U>& gammaTile,
                                                     int64_t curG, int64_t curCpg);
    // c2/c3行计算（块末二分树结果行sum1/sum2 + mean/rstd行）：显式使用vector的Neg + MulAddDst
    // 构成FMA结构，括号与标量版逐序一致（用户已做诱导fma的括号，不得改写结合方式）：
    //   c2 = (sum2*mean + (0 - sum1)) * rstd * rstd * rstd * s
    //   c3 = (0 - c2) * mean + (0 - sum2*rstd*s)
    __aicore__ inline void BigNGComputeC2C3Rows(const LocalTensor<float>& sum1Res, const LocalTensor<float>& sum2Res,
                                                const LocalTensor<float>& meanF32, const LocalTensor<float>& rstdF32,
                                                const LocalTensor<float>& c2Res, const LocalTensor<float>& c3Res,
                                                const int64_t ngCount, const float s);
    // ==================== stage3：计算dx（NGCpgLoop分核、cpg切UB） ====================
    __aicore__ inline void BigNGStage3Init();
    __aicore__ inline void BigNGStage3Process();
    // 单个NGCpg数据块处理：gamma搬入+rstd*gamma行驻留UB -> HW方向分块内循环（dy/x搬入+
    // VF计算dx+搬出）；c2/c3/rstd标量按ngIdx取一次（块内共享）
    __aicore__ inline void BigNGStage3ComputeChunk(int64_t nIdx, int64_t cpgOffset, int64_t curCpg, float rstdScalar,
                                                   float c2, float c3, const LocalTensor<float>& rstdMulGamma);
    // rstd*gamma行：rstd标量brc到一个VL，乘gamma（b16在寄存器内cast）后将中间结果写到UB
    __aicore__ inline void Stage3ComputeRstdMulGammaRow(const LocalTensor<float>& prodRow,
                                                        const LocalTensor<U>& gammaRow, float rstdScalar,
                                                        int64_t curCpg);
    // 按行计算dx：c2/c3标量brc到vl（块内共用），每行取rstd*gamma行元素brc到vl，hw轴步长VL：
    //   dx = x*c2 + dy*(rstd*gamma) + c3（Mul + MulAddDst + Add，FMA结构与家族ComputeDxRows逐序一致）
    __aicore__ inline void Stage3ComputeDxRows(const LocalTensor<T>& dxTensor, const LocalTensor<T>& dyTensor,
                                               const LocalTensor<T>& xTensor, const LocalTensor<float>& prodRow,
                                               float c2, float c3, int64_t rows, int64_t hw, int64_t pitch);
    // rstd标量读取（按GM标量读并cast到fp32；NG可超核数不做[NG]全载）
    __aicore__ inline float LoadRstdScalar(int64_t ngIdx);
    // ==================== bigNG私有静态公共件 ====================
    // master公共group_norm_grad_common.h未包含的lngv3提取件（LastReduceSum/UpdateCache/
    // VectorAdd/CopyIn/CopyOut/CastToFp32From/二分折叠VF等），收编为本模板私有成员独立持有
    // （本PR不含split_cperg模板，bigNG独立覆盖其全部shape域，后续模板收敛时再上提公共件）

    // 不超过value的最近二次幂（0/1/2/4...；value<=1时为0）
    __aicore__ inline int64_t FindNearestPower2(const int64_t value)
    {
        constexpr int64_t CONST_ONE = 1;
        constexpr int64_t CONST_TWO = 2;
        constexpr int64_t CONST_FOUR = 4;
        constexpr int64_t CONST_SIXTY_THREE = 63;
        if (value <= CONST_ONE) {
            return 0;
        } else if (value <= CONST_TWO) {
            return CONST_ONE;
        } else if (value <= CONST_FOUR) {
            return CONST_TWO;
        } else {
            const int64_t num = value - CONST_ONE;
            const int64_t pow = CONST_SIXTY_THREE - ScalarCountLeadingZero(num);
            return (CONST_ONE << pow);
        }
    }

    // 每行rSize(<=2*VL)连续元素求和得dst[aSize]，行距stride（提取自LayerNormGradV3Base）
    __aicore__ inline void LastReduceSumSmallR(const LocalTensor<float>& dstTensor, const LocalTensor<float>& srcTensor,
                                               const int64_t aSize, const int64_t rSize, const int64_t stride)
    {
        constexpr int64_t CONST_TWO = 2;
        if (aSize <= 0 || rSize <= 0 || rSize > CONST_TWO * VecLen_) {
            return;
        }
        uint16_t loopTimes = static_cast<uint16_t>(aSize);
        if (rSize <= VecLen_) {
            __VEC_SCOPE__
            {
                __ubuf__ float* dst = (__ubuf__ float*)dstTensor.GetPhyAddr();
                __ubuf__ float* src = (__ubuf__ float*)srcTensor.GetPhyAddr();
                uint32_t count = static_cast<uint32_t>(rSize);
                RegTensor<float> aReg, bReg;
                MaskReg pMask = UpdateMask<float>(count);
                UnalignRegForStore UReg;
                for (uint16_t i = 0; i < loopTimes; ++i) {
                    LoadAlign(aReg, (__ubuf__ float*)src + i * stride);
                    Reduce<AscendC::Reg::ReduceType::SUM>(bReg, aReg, pMask);
                    StoreUnAlign((__ubuf__ float*&)dst, bReg, UReg, 1);
                }
                StoreUnAlignPost((__ubuf__ float*&)dst, UReg, 0);
            }
        } else {
            __VEC_SCOPE__
            {
                __ubuf__ float* dst = (__ubuf__ float*)dstTensor.GetPhyAddr();
                __ubuf__ float* src0 = (__ubuf__ float*)srcTensor.GetPhyAddr();
                __ubuf__ float* src1 = (__ubuf__ float*)srcTensor.GetPhyAddr() + VecLen_;
                uint32_t count = static_cast<uint32_t>(rSize - VecLen_);
                RegTensor<float> aReg, bReg, cReg;
                UnalignRegForStore UReg;
                MaskReg pMask = UpdateMask<float>(count);
                MaskReg pFull = CreateMask<float, MaskPattern::ALL>();
                for (uint16_t i = 0; i < loopTimes; ++i) {
                    LoadAlign(aReg, (__ubuf__ float*)src0 + i * stride);
                    LoadAlign(bReg, (__ubuf__ float*)src1 + i * stride);
                    Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(cReg, aReg, bReg, pMask);
                    Move<float, AscendC::Reg::MaskMergeMode::MERGING>(aReg, cReg, pMask);
                    Reduce<AscendC::Reg::ReduceType::SUM>(bReg, aReg, pFull);
                    StoreUnAlign((__ubuf__ float*&)dst, bReg, UReg, 1);
                }
                StoreUnAlignPost((__ubuf__ float*&)dst, UReg, 0);
            }
        }
    }
    // dst[aSize] = 每行rSize连续元素求和，行距stride（提取自LayerNormGradV3Base）
    __aicore__ inline void LastReduceSum(const LocalTensor<float>& dstTensor, const LocalTensor<float>& srcTensor,
                                         const LocalTensor<float>& reduceSumTempTensor, const int64_t aSize,
                                         const int64_t rSize, const int64_t stride)
    {
        constexpr int64_t CONST_TWO = 2;
        if (aSize <= 0 || rSize <= 0) {
            return;
        }
        if (rSize <= CONST_TWO * VecLen_) {
            LastReduceSumSmallR(dstTensor, srcTensor, aSize, rSize, stride);
            return;
        }
        int64_t ceilVLCount = CeilDiv(rSize, static_cast<int64_t>(VecLen_));
        int64_t floorVLCount = rSize / VecLen_;
        int64_t foldPoint = FindNearestPower2(ceilVLCount);

        uint16_t outerLoopTimes = static_cast<uint16_t>(aSize);
        uint16_t tailFoldLoopTimes = static_cast<uint16_t>(ceilVLCount - floorVLCount);
        uint32_t tailFoldElemCount = static_cast<uint32_t>(rSize - floorVLCount * VecLen_);
        uint16_t mainFoldLoopTimes = static_cast<uint16_t>(floorVLCount - foldPoint);
        uint16_t unFoldLoopTimes = static_cast<uint16_t>(foldPoint + foldPoint - ceilVLCount);
        uint32_t outerLoopStride = static_cast<uint32_t>(stride);
        uint32_t innerLoopStride = VecLen_;
        uint32_t outerLoopDstStride = Aligned(static_cast<int64_t>(foldPoint),
                                              static_cast<int64_t>(BLOCK_BYTES / sizeof(float)));

        int64_t foldSrcBOffset = foldPoint * VecLen_;
        int64_t tailSrcAOffset = mainFoldLoopTimes * VecLen_;
        int64_t tailSrcBOffset = floorVLCount * VecLen_;
        int64_t unFoldSrcOffset = (mainFoldLoopTimes + tailFoldLoopTimes) * VecLen_;

        __VEC_SCOPE__
        {
            __ubuf__ float* dst = (__ubuf__ float*)reduceSumTempTensor.GetPhyAddr();
            __ubuf__ float* foldSrcA = (__ubuf__ float*)srcTensor.GetPhyAddr();
            __ubuf__ float* foldSrcB = (__ubuf__ float*)srcTensor.GetPhyAddr() + foldSrcBOffset;
            __ubuf__ float* tailSrcA = (__ubuf__ float*)srcTensor.GetPhyAddr() + tailSrcAOffset;
            __ubuf__ float* tailSrcB = (__ubuf__ float*)srcTensor.GetPhyAddr() + tailSrcBOffset;
            __ubuf__ float* unFoldSrc = (__ubuf__ float*)srcTensor.GetPhyAddr() + unFoldSrcOffset;
            MaskReg pFull = CreateMask<float, MaskPattern::ALL>();
            UnalignRegForStore UReg;

            for (uint16_t i = 0; i < outerLoopTimes; ++i) {
                dst = (__ubuf__ float*)reduceSumTempTensor.GetPhyAddr() + i * outerLoopDstStride;
                for (uint16_t j = 0; j < mainFoldLoopTimes; ++j) {
                    RegTensor<float> aReg, bReg, cReg, dReg;
                    LoadAlign(aReg, (__ubuf__ float*)foldSrcA + i * outerLoopStride + j * innerLoopStride);
                    LoadAlign(bReg, (__ubuf__ float*)foldSrcB + i * outerLoopStride + j * innerLoopStride);
                    Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(cReg, aReg, bReg, pFull);
                    Reduce<AscendC::Reg::ReduceType::SUM>(dReg, cReg, pFull);
                    StoreUnAlign((__ubuf__ float*&)dst, dReg, UReg, 1);
                }
                for (uint16_t j = 0; j < tailFoldLoopTimes; ++j) {
                    uint32_t count = tailFoldElemCount;
                    RegTensor<float> aReg, bReg, cReg;
                    MaskReg pMask = UpdateMask<float>(count);
                    LoadAlign(aReg, (__ubuf__ float*)tailSrcA + i * outerLoopStride + j * innerLoopStride);
                    LoadAlign(bReg, (__ubuf__ float*)tailSrcB + i * outerLoopStride + j * innerLoopStride);
                    Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(cReg, aReg, bReg, pMask);
                    Move<float, AscendC::Reg::MaskMergeMode::MERGING>(aReg, cReg, pMask);
                    Reduce<AscendC::Reg::ReduceType::SUM>(bReg, aReg, pFull);
                    StoreUnAlign((__ubuf__ float*&)dst, bReg, UReg, 1);
                }
                for (uint16_t j = 0; j < unFoldLoopTimes; ++j) {
                    RegTensor<float> aReg, bReg;
                    LoadAlign(aReg, (__ubuf__ float*)unFoldSrc + i * outerLoopStride + j * innerLoopStride);
                    Reduce<AscendC::Reg::ReduceType::SUM>(bReg, aReg, pFull);
                    StoreUnAlign((__ubuf__ float*&)dst, bReg, UReg, 1);
                }
                StoreUnAlignPost((__ubuf__ float*&)dst, UReg, 0);
            }
        }
        LastReduceSumSmallR(dstTensor, reduceSumTempTensor, aSize, foldPoint, outerLoopDstStride);
    }
    // cache[cacheID] = src + sum_{j<cacheID} cache[j]（提取自LayerNormGradV3Base）
    __aicore__ inline void UpdateCache(const LocalTensor<float>& dstTensor, const LocalTensor<float>& srcTensor,
                                       const int64_t cacheID, const int64_t stride, const int64_t count)
    {
        uint16_t outerLoopTimes = CeilDiv(static_cast<int64_t>(count * sizeof(float)),
                                          static_cast<int64_t>(GetVRegSize()));
        uint16_t innerLoopTimes = static_cast<uint16_t>(cacheID);
        uint32_t outerLoopStride = VecLen_;
        uint32_t innerLoopStride = static_cast<uint32_t>(stride);
        if (innerLoopTimes == 1) {
            __VEC_SCOPE__
            {
                __ubuf__ float* dst = (__ubuf__ float*)dstTensor.GetPhyAddr();
                __ubuf__ float* cah = (__ubuf__ float*)dstTensor.GetPhyAddr() + cacheID * stride;
                __ubuf__ float* src = (__ubuf__ float*)srcTensor.GetPhyAddr();
                uint32_t sreg = static_cast<uint32_t>(count);
                RegTensor<float> aReg, bReg;
                MaskReg pMask;
                for (uint16_t i = 0; i < outerLoopTimes; ++i) {
                    pMask = UpdateMask<float>(sreg);
                    LoadAlign(aReg, (__ubuf__ float*)src + i * outerLoopStride);
                    LoadAlign(bReg, (__ubuf__ float*)dst + i * outerLoopStride + 0 * innerLoopStride);
                    Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(aReg, aReg, bReg, pMask);
                    StoreAlign((__ubuf__ float*)cah + i * outerLoopStride, aReg, pMask);
                }
            }
        } else if (innerLoopTimes == 2) {
            __VEC_SCOPE__
            {
                __ubuf__ float* dst = (__ubuf__ float*)dstTensor.GetPhyAddr();
                __ubuf__ float* cah = (__ubuf__ float*)dstTensor.GetPhyAddr() + cacheID * stride;
                __ubuf__ float* src = (__ubuf__ float*)srcTensor.GetPhyAddr();
                uint32_t sreg = static_cast<uint32_t>(count);
                RegTensor<float> aReg, bReg;
                MaskReg pMask;
                for (uint16_t i = 0; i < outerLoopTimes; ++i) {
                    pMask = UpdateMask<float>(sreg);
                    LoadAlign(aReg, (__ubuf__ float*)src + i * outerLoopStride);
                    LoadAlign(bReg, (__ubuf__ float*)dst + i * outerLoopStride + 0 * innerLoopStride);
                    Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(aReg, aReg, bReg, pMask);
                    LoadAlign(bReg, (__ubuf__ float*)dst + i * outerLoopStride + 1 * innerLoopStride);
                    Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(aReg, aReg, bReg, pMask);
                    StoreAlign((__ubuf__ float*)cah + i * outerLoopStride, aReg, pMask);
                }
            }
        } else {
            __VEC_SCOPE__
            {
                __ubuf__ float* dst = (__ubuf__ float*)dstTensor.GetPhyAddr();
                __ubuf__ float* cah = (__ubuf__ float*)dstTensor.GetPhyAddr() + cacheID * stride;
                __ubuf__ float* src = (__ubuf__ float*)srcTensor.GetPhyAddr();
                uint32_t sreg = static_cast<uint32_t>(count);
                RegTensor<float> aReg, bReg;
                MaskReg pMask;
                for (uint16_t i = 0; i < outerLoopTimes; ++i) {
                    pMask = UpdateMask<float>(sreg);
                    LoadAlign(aReg, (__ubuf__ float*)src + i * outerLoopStride);
                    for (uint16_t j = 0; j < innerLoopTimes; ++j) {
                        LoadAlign(bReg, (__ubuf__ float*)dst + i * outerLoopStride + j * innerLoopStride);
                        Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(aReg, aReg, bReg, pMask);
                    }
                    StoreAlign((__ubuf__ float*)cah + i * outerLoopStride, aReg, pMask);
                }
            }
        }
    }
    // dst[j][i] = src0[j][i] + src1[j][i]，j为mSize行，行距stride（提取自LayerNormGradV3Base）
    __aicore__ inline void VectorAdd(const LocalTensor<float>& dstTensor, const LocalTensor<float>& src0Tensor,
                                     const LocalTensor<float>& src1Tensor, const int64_t mSize, const int64_t nSize,
                                     const int64_t stride)
    {
        if (mSize <= 0 || nSize <= 0) {
            return;
        }
        uint16_t outerLoopTimes = CeilDiv(static_cast<int64_t>(nSize * sizeof(float)),
                                          static_cast<int64_t>(GetVRegSize()));
        uint16_t innerLoopTimes = static_cast<uint16_t>(mSize);
        uint32_t outerLoopStride = VecLen_;
        uint32_t innerLoopStride = static_cast<uint32_t>(stride);
        __VEC_SCOPE__
        {
            __ubuf__ float* dst = (__ubuf__ float*)dstTensor.GetPhyAddr();
            __ubuf__ float* src0 = (__ubuf__ float*)src0Tensor.GetPhyAddr();
            __ubuf__ float* src1 = (__ubuf__ float*)src1Tensor.GetPhyAddr();
            uint32_t count = static_cast<uint32_t>(nSize);
            RegTensor<float> aReg, bReg, cReg;
            MaskReg pMask;
            for (uint16_t i = 0; i < outerLoopTimes; ++i) {
                pMask = UpdateMask<float>(count);
                for (uint16_t j = 0; j < innerLoopTimes; ++j) {
                    LoadAlign(aReg, (__ubuf__ float*)src0 + i * outerLoopStride + j * innerLoopStride);
                    LoadAlign(bReg, (__ubuf__ float*)src1 + i * outerLoopStride + j * innerLoopStride);
                    Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(cReg, aReg, bReg, pMask);
                    Move<float, AscendC::Reg::MaskMergeMode::MERGING>(aReg, cReg, pMask);
                    StoreAlign((__ubuf__ float*)dst + i * outerLoopStride + j * innerLoopStride, aReg, pMask);
                }
            }
        }
    }
    // b16 unpack cast到fp32（提取自LayerNormGradV3Base单行版本；fp32时为空操作）
    __aicore__ inline void CastToFp32From(const LocalTensor<float>& dstTensor, const LocalTensor<U>& srcTensor,
                                          const int64_t count)
    {
        if constexpr (IsSameType<U, half>::value || IsSameType<U, bfloat16_t>::value) {
            __ubuf__ float* dst = (__ubuf__ float*)dstTensor.GetPhyAddr();
            __ubuf__ U* src = (__ubuf__ U*)srcTensor.GetPhyAddr();
            uint16_t innerLoopTimes = CeilDiv(static_cast<int64_t>(count * sizeof(float)),
                                              static_cast<int64_t>(GetVRegSize()));
            __VEC_SCOPE__
            {
                RegTensor<float> fp32Reg;
                RegTensor<U> b16Reg;
                MaskReg pMask;
                uint32_t sreg = static_cast<uint32_t>(count);
                for (uint16_t j = 0; j < innerLoopTimes; ++j) {
                    pMask = UpdateMask<float>(sreg);
                    LoadAlign<U, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(b16Reg, (__ubuf__ U*)src + j * VecLen_);
                    Cast<float, U, castTraitB162B32>(fp32Reg, b16Reg, pMask);
                    StoreAlign((__ubuf__ float*)dst + j * VecLen_, fp32Reg, pMask);
                }
            }
        }
    }
    // UB内过渡拷贝（提取自LayerNormGradV3Base）：sum partial经outQue搬出前的过渡
    __aicore__ inline void CopyUB2UB(const LocalTensor<float>& dstTensor, const LocalTensor<float>& srcTensor,
                                     const int64_t count)
    {
        DataCopy(dstTensor, srcTensor,
                 Aligned(static_cast<int64_t>(count), static_cast<int64_t>(BLOCK_BYTES / sizeof(float))));
    }
    // ============================ split_cperg 家族公共静态函数 ============================
    // （small_hw/big_hw两模板完全独立实现，仅相同静态函数在此公共件复用；先隔开重复实现，
    // 后续再考虑收敛优化）
    // Reg级全载：stage1单块/分块行内reduce（HW<=VL场景，VFComputeDbetaDs增加行pitch参数的
    // 变体，按“本次载入行”参数化：small_hw=整行HW，big_hw=HW分块）
    __aicore__ inline void VFComputeDbetaDsRegFullLoad(const LocalTensor<T>& x, const LocalTensor<T>& dy,
                                                       const LocalTensor<float>& dbeta,
                                                       const LocalTensor<float>& dgamma, uint32_t eleNumPerC,
                                                       uint32_t rowStride, uint32_t vecLen, uint16_t loopCount)
    {
        __ubuf__ T* ubX = (__ubuf__ T*)x.GetPhyAddr();
        __ubuf__ T* ubDy = (__ubuf__ T*)dy.GetPhyAddr();
        __ubuf__ float* ubDbeta = (__ubuf__ float*)dbeta.GetPhyAddr();
        __ubuf__ float* ubDgamma = (__ubuf__ float*)dgamma.GetPhyAddr();
        uint16_t repeatTimes = CeilDiv(eleNumPerC, vecLen);

        __VEC_SCOPE__
        {
            UnalignRegForLoad uSrcX;
            UnalignRegForLoad uSrcDy;
            RegTensor<float> vregDbeta;
            RegTensor<float> vregDgamma;
            RegTensor<float> tempDbeta;
            RegTensor<float> vregX;
            RegTensor<float> vregDy;
            for (uint16_t idx = 0; idx < loopCount; idx++) {
                MaskReg preg;
                uint32_t sreg = (uint32_t)eleNumPerC;
                uint32_t sregvl = (uint32_t)vecLen;
                uint32_t ubOffSet = idx * rowStride;
                MaskReg pregAll = CreateMask<float, MaskPattern::ALL>();
                __ubuf__ T* curUbX = ubX + ubOffSet;
                __ubuf__ T* curUbDy = ubDy + ubOffSet;
                Duplicate(vregDbeta, 0, pregAll);
                Duplicate(vregDgamma, 0, pregAll);
                LoadUnAlignPre(uSrcX, curUbX);
                LoadUnAlignPre(uSrcDy, curUbDy);
                for (uint16_t i = 0; i < (uint16_t)repeatTimes; ++i) {
                    preg = UpdateMask<float>(sreg);
                    LoadUnAlignOneTensor<T>(curUbX, vregX, uSrcX, preg, sregvl);
                    LoadUnAlignOneTensor<T>(curUbDy, vregDy, uSrcDy, preg, sregvl);
                    MulDstAdd(vregX, vregDy, vregDgamma, preg);
                    Add(tempDbeta, vregDbeta, vregDy, preg);
                    Move<float, AscendC::Reg::MaskMergeMode::MERGING>(vregDbeta, tempDbeta, preg);
                    Move<float, AscendC::Reg::MaskMergeMode::MERGING>(vregDgamma, vregX, preg);
                }
                MaskReg pregMerge = CreateMask<float, MaskPattern::VL1>();
                Reduce<AscendC::Reg::ReduceType::SUM>(vregDbeta, vregDbeta, pregAll);
                StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(ubDbeta + idx, vregDbeta, pregMerge);
                Reduce<AscendC::Reg::ReduceType::SUM>(vregDgamma, vregDgamma, pregAll);
                StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(ubDgamma + idx, vregDgamma,
                                                                                   pregMerge);
            }
        }
    }
    // UB级全载：stage1单块/分块行内乘x+二分折叠AR reduce一体（HW>VL场景，先乘法物化再折叠
    // reduce，与c_full_load一致；binaryQuotient/binaryK/binaryLastNum为“本次载入行”的折叠参数）
    __aicore__ inline void VFComputeDbetaDsUBFullLoad(const LocalTensor<T>& x, const LocalTensor<T>& dy,
                                                      const LocalTensor<float>& dbeta, const LocalTensor<float>& dgamma,
                                                      const LocalTensor<float>& binaryTmp, const uint32_t outputOffset,
                                                      const uint32_t curCNum, const uint32_t hw,
                                                      const uint32_t rowStride, const uint32_t binaryQuotient,
                                                      const uint32_t binaryK, const uint32_t binaryLastNum)
    {
        __ubuf__ T* ubX = (__ubuf__ T*)x.GetPhyAddr();
        __ubuf__ T* ubDy = (__ubuf__ T*)dy.GetPhyAddr();
        __ubuf__ float* ubDbeta = (__ubuf__ float*)dbeta.GetPhyAddr();
        __ubuf__ float* ubDgamma = (__ubuf__ float*)dgamma.GetPhyAddr();
        uint32_t binaryQuotientOffset = binaryQuotient;
        uint32_t binaryAddRemainder = hw - binaryQuotient;
        uint16_t remainderLoop = CeilDiv(binaryAddRemainder, VecLen_);
        uint16_t remainderGeneral = remainderLoop == 0 ? 0 : remainderLoop - 1;
        uint16_t quotientLoop = CeilDiv(binaryQuotient, VecLen_);
        uint16_t binaryAddKLoop = binaryK;
        uint16_t binaryAddLoop = ((binaryQuotient / VecLen_) / VecLen_);
        uint32_t binaryAddLastNumLocal = binaryLastNum;
        uint32_t HxWSpaceOffset = hw / 4;
        HxWSpaceOffset = CeilAlign(HxWSpaceOffset, static_cast<uint32_t>(BLOCK_BYTES / sizeof(float)));
        LocalTensor<float> binaryDbetaTensor = binaryTmp;
        LocalTensor<float> binaryDgammaTensor = binaryTmp[HxWSpaceOffset];
        __ubuf__ T* ubXR = (__ubuf__ T*)ubX + binaryQuotientOffset;
        __ubuf__ T* ubDyR = (__ubuf__ T*)ubDy + binaryQuotientOffset;
        __ubuf__ float* ubBinaryDbeta = (__ubuf__ float*)binaryDbetaTensor.GetPhyAddr();
        __ubuf__ float* ubBinaryDgamma = (__ubuf__ float*)binaryDgammaTensor.GetPhyAddr();
        uint32_t sregvl = VecLen_;
        __ubuf__ T* curUbX;
        __ubuf__ T* curUbXR;
        __ubuf__ T* curUbDy;
        __ubuf__ T* curUbDyR;

        __VEC_SCOPE__
        {
            UnalignRegForLoad uSrcX;
            UnalignRegForLoad uSrcXR;
            UnalignRegForLoad uSrcDy;
            UnalignRegForLoad uSrcDyR;
            RegTensor<float> vregDbeta;
            RegTensor<float> vregDgamma;
            RegTensor<float> vregX;
            RegTensor<float> vregXQ;
            RegTensor<float> vregXR;
            RegTensor<float> vregDy;
            RegTensor<float> vregDyQ;
            RegTensor<float> vregDyR;
            RegTensor<float> tempX;
            RegTensor<float> tempDy;
            for (uint16_t cgIdx = 0; cgIdx < static_cast<uint16_t>(curCNum); cgIdx++) {
                uint32_t sreg0 = binaryAddRemainder;
                uint32_t ubOffSet = cgIdx * rowStride;
                MaskReg pregMain = CreateMask<float, MaskPattern::ALL>();
                MaskReg pregMerge = CreateMask<float, MaskPattern::VL1>();
                curUbX = ubX + ubOffSet;
                curUbXR = ubXR + ubOffSet;
                curUbDy = ubDy + ubOffSet;
                curUbDyR = ubDyR + ubOffSet;
                Duplicate(vregDbeta, 0, pregMain);
                Duplicate(vregDgamma, 0, pregMain);
                LoadUnAlignPre(uSrcX, curUbX);
                LoadUnAlignPre(uSrcXR, curUbXR);
                LoadUnAlignPre(uSrcDy, curUbDy);
                LoadUnAlignPre(uSrcDyR, curUbDyR);
                for (uint16_t i = 0; i < remainderGeneral; i++) {
                    MaskReg pregLoop = UpdateMask<float>(sreg0);
                    LoadUnAlignOneTensor<T>(curUbX, vregXQ, uSrcX, pregMain, sregvl);
                    LoadUnAlignOneTensor<T>(curUbXR, vregXR, uSrcXR, pregLoop, sregvl);
                    LoadUnAlignOneTensor<T>(curUbDy, vregDyQ, uSrcDy, pregMain, sregvl);
                    LoadUnAlignOneTensor<T>(curUbDyR, vregDyR, uSrcDyR, pregLoop, sregvl);
                    Mul(vregXQ, vregXQ, vregDyQ, pregMain);
                    MulAddDst(vregXQ, vregXR, vregDyR, pregLoop);
                    Add(tempDy, vregDyQ, vregDyR, pregLoop);
                    Move<float, AscendC::Reg::MaskMergeMode::MERGING>(vregXQ, vregXQ, pregLoop);
                    Reduce<AscendC::Reg::ReduceType::SUM>(vregDgamma, vregXQ, pregLoop);
                    StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(ubBinaryDgamma + i, vregDgamma,
                                                                                       pregMerge);
                    Reduce<AscendC::Reg::ReduceType::SUM>(vregDbeta, tempDy, pregLoop);
                    StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(ubBinaryDbeta + i, vregDbeta,
                                                                                       pregMerge);
                }
                {
                    MaskReg pregLoop = UpdateMask<float>(sreg0);
                    LoadUnAlignPre(uSrcX, curUbX);
                    LoadUnAlignPre(uSrcXR, curUbXR);
                    LoadUnAlignPre(uSrcDy, curUbDy);
                    LoadUnAlignPre(uSrcDyR, curUbDyR);
                    LoadUnAlignOneTensor<T>(curUbX, vregXQ, uSrcX, pregMain, sregvl);
                    LoadUnAlignOneTensor<T>(curUbXR, vregXR, uSrcXR, pregLoop, sregvl);
                    LoadUnAlignOneTensor<T>(curUbDy, vregDyQ, uSrcDy, pregMain, sregvl);
                    LoadUnAlignOneTensor<T>(curUbDyR, vregDyR, uSrcDyR, pregLoop, sregvl);
                    Mul(vregXQ, vregXQ, vregDyQ, pregMain);
                    MulDstAdd(vregXR, vregDyR, vregXQ, pregLoop);
                    Add(tempDy, vregDyQ, vregDyR, pregLoop);
                    Move<float, AscendC::Reg::MaskMergeMode::MERGING>(vregXQ, vregXR, pregLoop);
                    Move<float, AscendC::Reg::MaskMergeMode::MERGING>(vregDyQ, tempDy, pregLoop);
                    Reduce<AscendC::Reg::ReduceType::SUM>(vregDgamma, vregXQ, pregMain);
                    StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(
                        ubBinaryDgamma + remainderGeneral, vregDgamma, pregMerge);
                    Reduce<AscendC::Reg::ReduceType::SUM>(vregDbeta, vregDyQ, pregMain);
                    StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(ubBinaryDbeta + remainderGeneral,
                                                                                       vregDbeta, pregMerge);
                }
                LoadUnAlignPre(uSrcX, curUbX);
                LoadUnAlignPre(uSrcDy, curUbDy);
                for (uint16_t i = 0; i < static_cast<uint16_t>(quotientLoop - remainderLoop); i++) {
                    LoadUnAlignOneTensor<T>(curUbX, vregX, uSrcX, pregMain, sregvl);
                    LoadUnAlignOneTensor<T>(curUbDy, vregDy, uSrcDy, pregMain, sregvl);
                    Mul(vregX, vregX, vregDy, pregMain);
                    Reduce<AscendC::Reg::ReduceType::SUM>(vregDgamma, vregX, pregMain);
                    StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(
                        ubBinaryDgamma + remainderLoop + i, vregDgamma, pregMerge);
                    Reduce<AscendC::Reg::ReduceType::SUM>(vregDbeta, vregDy, pregMain);
                    StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(
                        ubBinaryDbeta + remainderLoop + i, vregDbeta, pregMerge);
                }
                LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
                pregMain = CreateMask<float, MaskPattern::ALL>();
                uint16_t curBinaryAddLoop = binaryAddLoop;
                for (uint16_t i = 0; i < binaryAddKLoop; i++) {
                    curBinaryAddLoop = curBinaryAddLoop / 2;
                    for (uint16_t j = 0; j < curBinaryAddLoop; j++) {
                        LoadAlign(vregXQ, ((__ubuf__ float*)ubBinaryDgamma + j * sregvl));
                        LoadAlign(vregXR, ((__ubuf__ float*)ubBinaryDgamma + (j + curBinaryAddLoop) * sregvl));
                        Add(vregXQ, vregXQ, vregXR, pregMain);
                        StoreAlign(ubBinaryDgamma + j * sregvl, vregXQ, pregMain);
                        LoadAlign(vregDyQ, ((__ubuf__ float*)ubBinaryDbeta + j * sregvl));
                        LoadAlign(vregDyR, ((__ubuf__ float*)ubBinaryDbeta + (j + curBinaryAddLoop) * sregvl));
                        Add(vregDyQ, vregDyQ, vregDyR, pregMain);
                        StoreAlign(ubBinaryDbeta + j * sregvl, vregDyQ, pregMain);
                    }
                    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
                }
                {
                    uint32_t sreg2 = binaryAddLastNumLocal;
                    MaskReg pregLoop = UpdateMask<float>(sreg2);
                    LoadAlign(vregDgamma, ((__ubuf__ float*)ubBinaryDgamma));
                    Reduce<AscendC::Reg::ReduceType::SUM>(vregDgamma, vregDgamma, pregLoop);
                    StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(ubDgamma + outputOffset + cgIdx,
                                                                                       vregDgamma, pregMerge);
                    LoadAlign(vregDbeta, ((__ubuf__ float*)ubBinaryDbeta));
                    Reduce<AscendC::Reg::ReduceType::SUM>(vregDbeta, vregDbeta, pregLoop);
                    StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(ubDbeta + outputOffset + cgIdx,
                                                                                       vregDbeta, pregMerge);
                }
            }
        }
    }
    // 1D连续搬入：rowSize个元素
    template <typename V>
    __aicore__ inline void CopyIn(const LocalTensor<V>& dstTensor, const GlobalTensor<V>& srcTensor,
                                  const int64_t rowSize)
    {
        DataCopyExtParams params;
        params.blockCount = 1;
        params.blockLen = rowSize * sizeof(V);
        DataCopyPadExtParams<V> padParams;
        padParams.isPad = false;
        DataCopyPad(dstTensor, srcTensor, params, padParams);
    }
    // 2D按行搬入：rowSize行 x colSize列（GM行距srcStride、UB行距dstStride，单位元素）
    template <typename V>
    __aicore__ inline void CopyIn(const LocalTensor<V>& dstTensor, const GlobalTensor<V>& srcTensor,
                                  const int64_t rowSize, const int64_t colSize, const int64_t dstStride,
                                  const int64_t srcStride)
    {
        DataCopyExtParams params;
        params.blockCount = rowSize;
        params.blockLen = colSize * sizeof(V);
        params.srcStride = srcStride * sizeof(V) - params.blockLen;
        params.dstStride = (dstStride * sizeof(V) -
                            Aligned(static_cast<int64_t>(params.blockLen), static_cast<int64_t>(BLOCK_BYTES))) /
                           BLOCK_BYTES;
        DataCopyPadExtParams<V> padParams;
        padParams.isPad = false;
        DataCopyPad(dstTensor, srcTensor, params, padParams);
    }
    // 1D连续搬出：rowSize个元素
    template <typename V>
    __aicore__ inline void CopyOut(const GlobalTensor<V>& dstTensor, const LocalTensor<V>& srcTensor,
                                   const int64_t rowSize)
    {
        DataCopyExtParams params;
        params.blockCount = 1;
        params.blockLen = rowSize * sizeof(V);
        DataCopyPad(dstTensor, srcTensor, params);
    }
    // 2D按行搬出：rowSize行 x colSize列（GM行距dstStride、UB行距srcStride，单位元素）
    template <typename V>
    __aicore__ inline void CopyOut(const GlobalTensor<V>& dstTensor, const LocalTensor<V>& srcTensor,
                                   const int64_t rowSize, const int64_t colSize, const int64_t dstStride,
                                   const int64_t srcStride)
    {
        DataCopyExtParams params;
        params.blockCount = rowSize;
        params.blockLen = colSize * sizeof(V);
        params.dstStride = dstStride * sizeof(V) - params.blockLen;
        params.srcStride = (srcStride * sizeof(V) -
                            Aligned(static_cast<int64_t>(params.blockLen), static_cast<int64_t>(BLOCK_BYTES))) /
                           BLOCK_BYTES;
        DataCopyPad(dstTensor, srcTensor, params);
    }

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
    // stage1（NC分核 + HW二分折叠分块切分量，与big_hw一致；二分折叠参数为“本次载入行”的折叠参数）
    uint32_t stage1NcFactor = 0;           // NC方向标准块长度
    uint32_t stage1HwAlign = 0;            // dy/x HW分块行pitch（行首32B对齐）
    uint32_t stage1BinaryQuotient = 0;     // 整长分块二分折叠前半段长度（HW>VLen）
    uint32_t stage1BinaryK = 0;            // 整长分块二分折叠层数
    uint32_t stage1BinaryLastNum = 0;      // 整长分块二分折叠最终尾段长度
    uint32_t stage1HwFactor = 0;           // HW方向标准块长度（元素）
    uint32_t stage1BinaryTailQuotient = 0; // HW尾块二分折叠前半段长度
    uint32_t stage1BinaryTailK = 0;        // HW尾块二分折叠层数
    uint32_t stage1BinaryTailLastNum = 0;  // HW尾块二分折叠最终尾段长度
    int64_t stage1NcCurCore = 0;           // 本核NC行数
    int64_t stage1NcBasicBlockCnt = 0;     // 本核NC主块数量
    int64_t stage1NcTailBlockLen = 0;      // 本核NC尾块大小
    int64_t stage1BasicBlockLoopCnt = 0;   // HW方向主块数量（二分树）
    int64_t stage1MainFoldCnt = 0;         // HW方向折叠块数量
    int64_t stage1HwFullBlockCnt = 0;      // HW整块数量（hasFold末项判定用）
    int64_t stage1HwTail = 0;              // HW尾块大小
    int64_t stage1ResultCacheId = 0;       // 二分树最终结果所在cache层
    uint32_t stage1CacheBufferCount = 0;   // UpdataCache二分树cache层数
    uint32_t stage1RowsAlign = 0;          // partial/cache/outQue行pitch（factor按fp32块32B对齐）
    // stage2（NGLoop分核 + G/Cpg方向切分量）
    uint32_t stage2GFactor = 0;             // G方向标准块长度
    uint32_t stage2CpgFactor = 0;           // Cpg方向标准块长度（2VL或VL，钳制到CperG）
    uint32_t stage2CpgFactorAlign = 0;      // Cpg方向tile行pitch（CeilAlign(CpgF,16)，factor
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
    uint32_t stage3CpgFactor = 0;       // Cpg方向标准块长度
    uint32_t stage3HwAlign = 0;         // dy/x/dx HW分块行pitch（行首32B对齐）
    uint32_t stage3HwFactor = 0;        // HW方向标准块长度（2VL或VL）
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
    // （对比small/big无partial段：数据块单核完整处理无跨核同步；c2/c3为[NG]两行，stage2块末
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
    // stage2 buffer：mean/rstd/ds/db/gamma搬入 + dgamma/c2/c3搬出 + 二分树cache + 轮内reduce行
    TQue<QuePosition::VECIN, 2> inQueueMean;
    TQue<QuePosition::VECIN, 2> inQueueRstd;
    TQue<QuePosition::VECIN, 2> inQueueDs;
    TQue<QuePosition::VECIN, 2> inQueueDb;
    TQue<QuePosition::VECIN, 2> inQueueGamma;
    TQue<QuePosition::VECOUT, 2> outQueueDgamma;
    TQue<QuePosition::VECOUT, 2> outQueueNgRow;
    TBuf<TPosition::VECCALC> meanF32Buf;
    TBuf<TPosition::VECCALC> rstdF32Buf;
    TBuf<TPosition::VECCALC> dsSumCacheBuf;
    TBuf<TPosition::VECCALC> dbSumCacheBuf;
    TBuf<TPosition::VECCALC> sumPartBuf;
    TBuf<TPosition::VECCALC> reduceSumTmpBuf;
    // stage3 buffer
    TQue<QuePosition::VECIN, 2> inQueueDy3;
    TQue<QuePosition::VECIN, 2> inQueueX3;
    TQue<QuePosition::VECOUT, 2> outQueueDx;
    // gamma搬入Que（双buffer）+ rstd*gamma行（块内一次计算块间复用；其计算与hw循环同在
    // VEC单元串行，双buffer无收益故单buffer）
    TQue<QuePosition::VECIN, 2> inQueueGamma3;
    TBuf<TPosition::VECCALC> rstdMulGammaBuf;

    constexpr static int64_t ONE_BUFFER = 1;
    constexpr static int64_t DOUBLE_BUFFER = 2;
    constexpr static int64_t CONST_ZERO = 0;
    constexpr static int64_t CONST_ONE = 1;
    constexpr static int64_t CONST_TWO = 2;
    constexpr static int64_t CONST_FOUR = 4;
    // G/Cpg方向blocksize对齐粒度（元素，与tiling侧STAGE2_GF_ALIGN/STAGE3_CPG_ALIGN一致）：
    // 同时满足fp32(8)与b16(16)的32B对齐
    constexpr static uint32_t GF_CPG_ALIGN_ELEMS = 16;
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
    // workspace布局（float元素）：wsDs[NC] | wsDb[NC] | wsDgamma[NC] | c2[NG] | c3[NG]
    // （无partial段；c2/c3两行全核可见：stage2按本核块写入，stage3按ngIdx标量读回）
    __gm__ float* wsBase = (__gm__ float*)workspaceAddr_;
    int64_t nc = N * C;
    dsWorkspaceGM.SetGlobalBuffer(wsBase, nc);
    dbWorkspaceGM.SetGlobalBuffer(wsBase + nc, nc);
    dgammaWorkspaceGM.SetGlobalBuffer(wsBase + 2 * nc, nc);
    c2GM.SetGlobalBuffer(wsBase + 3 * nc, NG);
    c3GM.SetGlobalBuffer(wsBase + 3 * nc + NG, NG);
}

template <typename T, typename U>
__aicore__ inline void GroupNormGradBigNGRecomputeCpergHw<T, U>::Process()
{
    // stage1：reduce HW得ds/db（NC分核、HW二分折叠分块；单核处理完整HW，结果直接从cache层
    // 搬出GM）；stage1完成后SyncAll（stage2读wsDs/wsDb需全核可见）
    if (curBlockIdx_ < static_cast<int32_t>(stage1UsedCoreNum)) {
        BigNGStage1Init();
        BigNGStage1Process();
    }
    SyncAll();

    // stage2：NC reduce成NG（sum1/sum2）+ dgamma中间量 + c2/c3（NGLoop分核：[GFactor,CpgFactor]
    // 数据块均分各核）；dx或dgamma计算才走stage2完整代码，否则跳过；SyncAll需全核参与，故置于
    // 核数判断之外（require开关为全核一致条件）；stage2完成后SyncAll（stage3读c2/c3需全核可见）
    if (dxIsRequire || dgammaIsRequire) {
        if (curBlockIdx_ < static_cast<int32_t>(stage2UsedCoreNum)) {
            BigNGStage2Init();
            BigNGStage2Process();
        }
        SyncAll();
    }

    // stage3：计算dx（NGCpgLoop分核：[CpgFactor,HW]数据块均分各核，cpg切UB）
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

// ============================ stage1: reduce HW得ds/db（NC分核、HW二分折叠分块） ============================
template <typename T, typename U>
__aicore__ inline void GroupNormGradBigNGRecomputeCpergHw<T, U>::BigNGStage1Init()
{
    GET_TILING_DATA_MEMBER(GroupNormGradBigNGRecomputeCpergHwTilingData, cPerGStage1, stage1Td, tilingDataAddr_);
    stage1NcFactor = stage1Td.stage1NcFactor;
    stage1HwAlign = stage1Td.stage1HwAlign;
    stage1BinaryQuotient = stage1Td.stage1BinaryQuotient;
    stage1BinaryK = stage1Td.stage1BinaryK;
    stage1BinaryLastNum = stage1Td.stage1BinaryLastNum;
    stage1HwFactor = stage1Td.stage1HwFactor;
    stage1BinaryTailQuotient = stage1Td.stage1BinaryTailQuotient;
    stage1BinaryTailK = stage1Td.stage1BinaryTailK;
    stage1BinaryTailLastNum = stage1Td.stage1BinaryTailLastNum;

    // 本核NC范围（NcPerCore/NcTailCore仅此处使用，compute只感知主块/尾块；单核处理其NC行的
    // 完整HW，HW不再跨核切分）
    uint32_t ncPerCore = stage1Td.stage1NcPerCore;
    uint32_t ncTailCore = stage1Td.stage1NcTailCore;
    bool isTailCore = (curBlockIdx_ == static_cast<int32_t>(stage1UsedCoreNum - 1));
    stage1NcCurCore = isTailCore ? static_cast<int64_t>(ncTailCore) : static_cast<int64_t>(ncPerCore);
    stage1NcBasicBlockCnt = stage1NcCurCore / stage1NcFactor;
    stage1NcTailBlockLen = stage1NcCurCore % stage1NcFactor;
    // GM按本核NC起点offset，compute不感知核号
    int64_t ncOffset = static_cast<int64_t>(curBlockIdx_) * ncPerCore;
    dyInTensorGMStage1.SetGlobalBuffer(dyInTensorGM.GetPhyAddr(ncOffset * HxW), stage1NcCurCore * HxW);
    xInTensorGMStage1.SetGlobalBuffer(xInTensorGM.GetPhyAddr(ncOffset * HxW), stage1NcCurCore * HxW);
    dsWorkspaceGMStage1.SetGlobalBuffer(dsWorkspaceGM.GetPhyAddr(ncOffset), stage1NcCurCore);
    dbWorkspaceGMStage1.SetGlobalBuffer(dbWorkspaceGM.GetPhyAddr(ncOffset), stage1NcCurCore);

    // HW方向派生（Init内计算不下发）：主块轮数自tiling来，折叠块轮数/尾块按下式派生，
    // 折叠块与主块配对关系与stage2的Cpg方向一致
    stage1BasicBlockLoopCnt = stage1Td.stage1BasicBlockLoopCnt;
    stage1ResultCacheId = stage1Td.stage1ResultCacheId;
    stage1CacheBufferCount = stage1Td.stage1CacheBufferCount;
    stage1HwFullBlockCnt = HxW / stage1HwFactor;
    stage1HwTail = HxW % stage1HwFactor;
    stage1MainFoldCnt = stage1HwFullBlockCnt - stage1BasicBlockLoopCnt;
    stage1RowsAlign = CeilAlign(stage1NcFactor, static_cast<uint32_t>(BLOCK_BYTES / sizeof(float)));

    stageBufPool.Reset();
    pipe_->InitBufPool(stageBufPool, ubSize, baseBufPool);
    // dy/x按HW分块行pitch（行首32B对齐），双buffer使折叠块搬入与主块计算流动
    uint32_t chunkBufSize = stage1NcFactor * stage1HwAlign * sizeof(T);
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

// UB切分层：NC块外层loop + HW主块轮内层loop（折叠块配对累加+二分树），单块交给ComputeChunk完整处理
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
    int64_t ncLoopCnt = stage1NcBasicBlockCnt + ((stage1NcTailBlockLen != 0) ? 1 : 0);
    // 计算循环的数量：没有主块也至少处理1个尾块
    int64_t hwLoopCnt = (stage1BasicBlockLoopCnt != 0) ? stage1BasicBlockLoopCnt : 1;
    for (int64_t ncLoopIdx = 0; ncLoopIdx < ncLoopCnt; ncLoopIdx++) {
        int64_t curNC = (ncLoopIdx == stage1NcBasicBlockCnt && stage1NcTailBlockLen != 0) ? stage1NcTailBlockLen :
                                                                                            stage1NcFactor;
        int64_t ncOff = ncLoopIdx * stage1NcFactor; // 本核视图内NC行偏移
        for (int64_t hwLoopIdx = 0; hwLoopIdx < hwLoopCnt; hwLoopIdx++) {
            // 判断第一块是不是尾块（lngv3 transpose_gamma_beta Stage1样式）：没有主块时主块即尾块
            int64_t curHW = (stage1BasicBlockLoopCnt != 0) ? stage1HwFactor : stage1HwTail;
            // 主块：第hwLoopIdx个HW分块
            BigNGStage1ComputeChunk(ncOff, hwLoopIdx * stage1HwFactor, curNC, curHW, binaryTmp, dsMain, dbMain);
            // 折叠块：与主块配对（整长折叠块或HW尾块），partial加到主块partial上
            bool hasFold = (stage1BasicBlockLoopCnt != 0) &&
                           ((hwLoopIdx < stage1MainFoldCnt) ||
                            (hwLoopIdx == stage1MainFoldCnt && stage1HwTail > 0 && stage1HwFullBlockCnt != 0));
            if (hasFold) {
                int64_t foldHw = (hwLoopIdx < stage1MainFoldCnt) ? stage1HwFactor : stage1HwTail;
                int64_t foldHwOff = (hwLoopIdx + stage1BasicBlockLoopCnt) * stage1HwFactor;
                BigNGStage1ComputeChunk(ncOff, foldHwOff, curNC, foldHw, binaryTmp, dsFold, dbFold);
                VectorAdd(dsMain, dsMain, dsFold, 1, curNC, curNC);
                VectorAdd(dbMain, dbMain, dbFold, 1, curNC, curNC);
            }
            // 轮间UpdataCache二分树累加（cacheId一次计算，ds/db共用）
            int64_t cacheId = GetCacheId(hwLoopIdx);
            UpdateCache(dsCache, dsMain, cacheId, stage1RowsAlign, curNC);
            UpdateCache(dbCache, dbMain, cacheId, stage1RowsAlign, curNC);
        }
        // 单核持有完整HW，无需多核同步：直接取二分树结果cache层搬出到GM
        BigNGStage1CopyOutResult(outQueueDs, dsWorkspaceGMStage1[ncOff], dsCache[stage1ResultCacheId * stage1RowsAlign],
                                 curNC);
        BigNGStage1CopyOutResult(outQueueDb, dbWorkspaceGMStage1[ncOff], dbCache[stage1ResultCacheId * stage1RowsAlign],
                                 curNC);
    }
}

// 单个HW分块计算：搬入[ncOff起curNC行]x[hwOff起curHW列]，两个VF得到每行的ds/db partial
template <typename T, typename U>
__aicore__ inline void GroupNormGradBigNGRecomputeCpergHw<T, U>::BigNGStage1ComputeChunk(
    int64_t ncOff, int64_t hwOff, int64_t curNC, int64_t curHW, const LocalTensor<float>& binaryTmp,
    const LocalTensor<float>& dsOut, const LocalTensor<float>& dbOut)
{
    int64_t gmOffset = ncOff * HxW + hwOff;
    LocalTensor<T> dyTensor = inQueueDy.AllocTensor<T>();
    CopyIn(dyTensor, dyInTensorGMStage1[gmOffset], curNC, curHW, stage1HwAlign, HxW);
    inQueueDy.EnQue(dyTensor);
    LocalTensor<T> xTensor = inQueueX.AllocTensor<T>();
    CopyIn(xTensor, xInTensorGMStage1[gmOffset], curNC, curHW, stage1HwAlign, HxW);
    inQueueX.EnQue(xTensor);
    dyTensor = inQueueDy.DeQue<T>();
    xTensor = inQueueX.DeQue<T>();
    // 分块内两个VF覆盖全部分块长度场景（b16搬入reg时cast到fp32）；整长分块与HW尾块
    // 各用其口径的二分折叠参数（尾块!=HwFactor时必为尾块口径）
    if (curHW <= VecLen_) {
        VFComputeDbetaDsRegFullLoad(xTensor, dyTensor, dbOut, dsOut, static_cast<uint32_t>(curHW), stage1HwAlign,
                                    VecLen_, static_cast<uint16_t>(curNC));
    } else {
        bool isFullChunk = (curHW == stage1HwFactor);
        uint32_t binaryQuotient = isFullChunk ? stage1BinaryQuotient : stage1BinaryTailQuotient;
        uint32_t binaryK = isFullChunk ? stage1BinaryK : stage1BinaryTailK;
        uint32_t binaryLastNum = isFullChunk ? stage1BinaryLastNum : stage1BinaryTailLastNum;
        VFComputeDbetaDsUBFullLoad(xTensor, dyTensor, dbOut, dsOut, binaryTmp, 0, static_cast<uint32_t>(curNC),
                                   static_cast<uint32_t>(curHW), stage1HwAlign, binaryQuotient, binaryK, binaryLastNum);
    }
    inQueueDy.FreeTensor(dyTensor);
    inQueueX.FreeTensor(xTensor);
}

// 二分树结果cache层经outQue搬出到GM（CopyUB2UB过渡到Que tensor，EnQue/DeQue管理V->MTE3同步）
template <typename T, typename U>
__aicore__ inline void GroupNormGradBigNGRecomputeCpergHw<T, U>::BigNGStage1CopyOutResult(
    TQue<QuePosition::VECOUT, 2>& outQueue, const GlobalTensor<float>& dstGM, const LocalTensor<float>& cacheRow,
    int64_t curNC)
{
    LocalTensor<float> outT = outQueue.AllocTensor<float>();
    CopyUB2UB(outT, cacheRow, curNC);
    outQueue.EnQue(outT);
    outT = outQueue.DeQue<float>();
    CopyOut(dstGM, outT, curNC);
    outQueue.FreeTensor(outT);
}

// ============================ stage2: NC reduce成NG + dgamma中间量 + c2/c3（NGLoop分核） ============================
template <typename T, typename U>
__aicore__ inline void GroupNormGradBigNGRecomputeCpergHw<T, U>::BigNGStage2Init()
{
    GET_TILING_DATA_MEMBER(GroupNormGradBigNGRecomputeCpergHwTilingData, cPerGStage2, stage2Td, tilingDataAddr_);
    stage2GFactor = stage2Td.stage2GFactor;
    stage2CpgFactor = stage2Td.stage2CpgFactor;
    stage2CpgBasicBlockLoopCnt = stage2Td.stage2CpgBasicBlockLoopCnt;
    stage2CacheBufferCount = stage2Td.stage2CacheBufferCount;
    stage2ResultCacheId = stage2Td.stage2ResultCacheId;

    // 本核NGLoop块范围（NGLoopPerCore/NGLoopTailCore仅此处使用；g方向起点=PerCore×blockIdx，
    // 尾核起点=主核数×PerCore与之自然重合）
    uint32_t ngLoopPerCore = stage2Td.stage2NGLoopPerCore;
    uint32_t ngLoopTailCore = stage2Td.stage2NGLoopTailCore;
    bool isTailCore = (curBlockIdx_ == static_cast<int32_t>(stage2UsedCoreNum - 1));
    stage2NGLoopCurCore = isTailCore ? static_cast<int64_t>(ngLoopTailCore) : static_cast<int64_t>(ngLoopPerCore);
    gCurCoreFirstIdx = static_cast<int64_t>(curBlockIdx_) * ngLoopPerCore;

    // G方向派生（Init内计算不下发）：GLoopCnt用于块序号取余定位G尾块
    stage2GLoopCnt = CeilDiv(G, static_cast<int64_t>(stage2GFactor));
    stage2GTailBlockLen = G % stage2GFactor;
    stage2GFactorAlign = CeilAlign(stage2GFactor, GF_CPG_ALIGN_ELEMS);
    stage2CpgFactorAlign = CeilAlign(stage2CpgFactor, GF_CPG_ALIGN_ELEMS);
    // Cpg方向派生：整块数/折叠块数/尾块（尾块必落折叠侧：主块数<整块数恒成立）
    stage2CpgFullBlockCnt = CPerG / stage2CpgFactor;
    stage2CpgMainFoldCnt = stage2CpgFullBlockCnt - stage2CpgBasicBlockLoopCnt;
    stage2CpgTailBlockLen = CPerG % stage2CpgFactor;

    stageBufPool.Reset();
    pipe_->InitBufPool(stageBufPool, ubSize, baseBufPool);
    // mean/rstd搬入Que（双buffer，U类型）+ cast到fp32行（块内dgamma/c2c3共用）
    stageBufPool.InitBuffer(inQueueMean, DOUBLE_BUFFER, stage2GFactorAlign * sizeof(U));
    stageBufPool.InitBuffer(inQueueRstd, DOUBLE_BUFFER, stage2GFactorAlign * sizeof(U));
    stageBufPool.InitBuffer(meanF32Buf, stage2GFactorAlign * sizeof(float));
    stageBufPool.InitBuffer(rstdF32Buf, stage2GFactorAlign * sizeof(float));
    // ds/db搬入Que（双buffer[GF,CpgAlign]，float：主块/折叠块即双buffer本体，GM行距CPerG、
    // UB行距CpgFactorAlign行首32B对齐——factor特别小时按向上对齐后的尺寸分配）
    uint32_t tileBufSize = stage2GFactor * stage2CpgFactorAlign * sizeof(float);
    stageBufPool.InitBuffer(inQueueDs, DOUBLE_BUFFER, tileBufSize);
    stageBufPool.InitBuffer(inQueueDb, DOUBLE_BUFFER, tileBufSize);
    if (dgammaIsRequire) {
        // dgamma中间量搬出Que（双buffer[GF,CpgF]，GM行距CPerG）
        stageBufPool.InitBuffer(outQueueDgamma, DOUBLE_BUFFER, tileBufSize);
    }
    if (dxIsRequire) {
        // gamma搬入Que（双buffer[GF,CpgF]，U类型，GM行距CPerG）
        stageBufPool.InitBuffer(inQueueGamma, DOUBLE_BUFFER, stage2GFactor * stage2CpgFactorAlign * sizeof(U));
        // ds/db二分树cache：[cacheBufferCount][GFAlign]两份（轮内tile已按行reduce成[curG]行向量）
        stageBufPool.InitBuffer(dsSumCacheBuf, stage2CacheBufferCount * stage2GFactorAlign * sizeof(float));
        stageBufPool.InitBuffer(dbSumCacheBuf, stage2CacheBufferCount * stage2GFactorAlign * sizeof(float));
        // 轮内reduce结果行 + LastReduceSum折叠临时占位（CpgFactor<=2VL走SmallR路径不消费）
        stageBufPool.InitBuffer(sumPartBuf, stage2GFactorAlign * sizeof(float));
        stageBufPool.InitBuffer(reduceSumTmpBuf, VecLen_ * sizeof(float));
        // c2/c3搬出Que（双buffer[GFAlign]，ComputeC2C3直接写入Que tensor）
        stageBufPool.InitBuffer(outQueueNgRow, DOUBLE_BUFFER, stage2GFactorAlign * sizeof(float));
    }
}

// UB切分层：本核NGLoop块loop（块序号取余/取商定位g/n），单块交给ComputeBlock完整处理；块间串行
template <typename T, typename U>
__aicore__ inline void GroupNormGradBigNGRecomputeCpergHw<T, U>::BigNGStage2Process()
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
        BigNGStage2ComputeBlock(nIdx, gOffset, ngOffset, curG, meanF32, rstdF32, dsSumCache, dbSumCache, sumPart,
                                reduceSumTmp);
    }
}

// 单个NGLoop数据块处理：mean/rstd整行搬入 -> Cpg方向二分折叠分块=轮（dgamma分支+乘gamma+
// 折叠Add+AR reduce+UpdataCache，lngv3顺序：先把fold加到main上，再LastReduceSum，再UpdataCache）
// -> 块末二分树结果行vector计算c2/c3搬出workspace
template <typename T, typename U>
__aicore__ inline void GroupNormGradBigNGRecomputeCpergHw<T, U>::BigNGStage2ComputeBlock(
    int64_t nIdx, int64_t gOffset, int64_t ngOffset, int64_t curG, const LocalTensor<float>& meanF32,
    const LocalTensor<float>& rstdF32, const LocalTensor<float>& dsSumCache, const LocalTensor<float>& dbSumCache,
    const LocalTensor<float>& sumPart, const LocalTensor<float>& reduceSumTmp)
{
    // 搬入mean rstd（ngOffset，长度curG，vector方式整行搬入并落fp32行）
    BigNGStage2LoadNgRow(inQueueMean, meanInTensorGM[ngOffset], curG, meanF32);
    BigNGStage2LoadNgRow(inQueueRstd, rstdInTensorGM[ngOffset], curG, rstdF32);
    // 计算循环的数量：没有主块也至少处理1个尾块
    int64_t cpgLoopCnt = (stage2CpgBasicBlockLoopCnt != 0) ? stage2CpgBasicBlockLoopCnt : 1;
    for (int64_t cpgLoopIdx = 0; cpgLoopIdx < cpgLoopCnt; cpgLoopIdx++) {
        // 判断第一块是不是尾块（lngv3样式）：没有主块（整块）时主块即尾块
        int64_t curCpg = (stage2CpgBasicBlockLoopCnt != 0) ? stage2CpgFactor : stage2CpgTailBlockLen;
        int64_t cpgOff = cpgLoopIdx * stage2CpgFactor;
        int64_t cStart = gOffset * CPerG + cpgOff; // gamma与wsDs/wsDb共同的组内C起点
        int64_t ncStart = nIdx * C + cStart;       // wsDs/wsDb/wsDgamma的NC偏移
        // 1. 主块：搬入ds/db/gamma [curG, curCpg]（GM行距CPerG）
        LocalTensor<float> dsMain = BigNGStage2LoadTile(inQueueDs, dsWorkspaceGM[ncStart], curG, curCpg);
        LocalTensor<float> dbMain = BigNGStage2LoadTile(inQueueDb, dbWorkspaceGM[ncStart], curG, curCpg);
        LocalTensor<U> gammaMain;
        if (dxIsRequire) {
            gammaMain = BigNGStage2LoadTile(inQueueGamma, gammaInTensorGM[cStart], curG, curCpg);
        }
        // 2. dgamma中间量：用原始ds/db先行计算搬出（先于乘gamma，mean/rstd按行BRC广播）
        if (dgammaIsRequire) {
            BigNGStage2ComputeDgammaChunk(dgammaWorkspaceGM[ncStart], dsMain, dbMain, meanF32, rstdF32, curG, curCpg);
        }
        // 3. 主块乘gamma（物化乘积到tile本体，reduce阶段纯求和）
        if (dxIsRequire) {
            BigNGStage2MulTileByGamma(dsMain, gammaMain, curG, curCpg);
            BigNGStage2MulTileByGamma(dbMain, gammaMain, curG, curCpg);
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
            LocalTensor<float> dsFold = BigNGStage2LoadTile(inQueueDs, dsWorkspaceGM[foldNcStart], curG, foldCpg);
            LocalTensor<float> dbFold = BigNGStage2LoadTile(inQueueDb, dbWorkspaceGM[foldNcStart], curG, foldCpg);
            LocalTensor<U> gammaFold;
            if (dxIsRequire) {
                gammaFold = BigNGStage2LoadTile(inQueueGamma, gammaInTensorGM[foldCStart], curG, foldCpg);
            }
            if (dgammaIsRequire) {
                BigNGStage2ComputeDgammaChunk(dgammaWorkspaceGM[foldNcStart], dsFold, dbFold, meanF32, rstdF32, curG,
                                              foldCpg);
            }
            if (dxIsRequire) {
                BigNGStage2MulTileByGamma(dsFold, gammaFold, curG, foldCpg);
                BigNGStage2MulTileByGamma(dbFold, gammaFold, curG, foldCpg);
                inQueueGamma.FreeTensor(gammaFold);
                // 把折叠块加到主块上
                VectorAdd(dsMain, dsMain, dsFold, curG, foldCpg, stage2CpgFactorAlign);
                VectorAdd(dbMain, dbMain, dbFold, curG, foldCpg, stage2CpgFactorAlign);
            }
            inQueueDs.FreeTensor(dsFold);
            inQueueDb.FreeTensor(dbFold);
        }
        // 5. 求和环节：LastReduceSum + UpdataCache（轮内tile按行AR reduce成[curG]，cache行累加；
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
        BigNGComputeC2C3Rows(dsSumCache[stage2ResultCacheId * stage2GFactorAlign],
                             dbSumCache[stage2ResultCacheId * stage2GFactorAlign], meanF32, rstdF32, c2Row, c3Row, curG,
                             s);
        outQueueNgRow.EnQue(c2Row);
        outQueueNgRow.EnQue(c3Row);
        c2Row = outQueueNgRow.DeQue<float>();
        c3Row = outQueueNgRow.DeQue<float>();
        CopyOut(c2GM[ngOffset], c2Row, curG);
        CopyOut(c3GM[ngOffset], c3Row, curG);
        outQueueNgRow.FreeTensor(c2Row);
        outQueueNgRow.FreeTensor(c3Row);
    }
}

// mean/rstd整行搬入并落到fp32行：U=fp32时CopyUB2UB过渡（CastToFp32From对fp32为空操作，
// 直接写入独立行前需经Que tensor过渡——家族ReinterpretCast范式的等价落地），U=b16时cast
template <typename T, typename U>
__aicore__ inline void GroupNormGradBigNGRecomputeCpergHw<T, U>::BigNGStage2LoadNgRow(
    TQue<QuePosition::VECIN, 2>& inQueue, const GlobalTensor<U>& srcGM, int64_t curG, const LocalTensor<float>& f32Row)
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
__aicore__ inline LocalTensor<V> GroupNormGradBigNGRecomputeCpergHw<T, U>::BigNGStage2LoadTile(
    TQue<QuePosition::VECIN, 2>& inQueue, const GlobalTensor<V>& srcGM, int64_t curG, int64_t curCpg)
{
    LocalTensor<V> tile = inQueue.AllocTensor<V>();
    CopyIn(tile, srcGM, curG, curCpg, stage2CpgFactorAlign, CPerG);
    inQueue.EnQue(tile);
    return inQueue.DeQue<V>();
}

// dgamma中间量：dgamma[g][c] = (ds[g][c] - db[g][c]*mean[g]) * rstd[g]（mean/rstd按行取单元素
// BRC广播；运算次序与家族scalar版逐序一致），计算直接写入outQue tensor后搬出GM（GM行距CPerG）
template <typename T, typename U>
__aicore__ inline void GroupNormGradBigNGRecomputeCpergHw<T, U>::BigNGStage2ComputeDgammaChunk(
    const GlobalTensor<float>& dgammaGM, const LocalTensor<float>& dsTile, const LocalTensor<float>& dbTile,
    const LocalTensor<float>& meanF32, const LocalTensor<float>& rstdF32, int64_t curG, int64_t curCpg)
{
    LocalTensor<float> dgammaTile = outQueueDgamma.AllocTensor<float>();
    __ubuf__ float* ubDs = (__ubuf__ float*)dsTile.GetPhyAddr();
    __ubuf__ float* ubDb = (__ubuf__ float*)dbTile.GetPhyAddr();
    __ubuf__ float* ubMean = (__ubuf__ float*)meanF32.GetPhyAddr();
    __ubuf__ float* ubRstd = (__ubuf__ float*)rstdF32.GetPhyAddr();
    __ubuf__ float* ubDgamma = (__ubuf__ float*)dgammaTile.GetPhyAddr();
    uint16_t chunkCnt = static_cast<uint16_t>((curCpg + VecLen_ - 1) / VecLen_);
    __VEC_SCOPE__
    {
        RegTensor<float> dsReg;
        RegTensor<float> dbReg;
        RegTensor<float> tReg;
        RegTensor<float> meanReg;
        RegTensor<float> rstdReg;
        for (uint16_t g = 0; g < static_cast<uint16_t>(curG); g++) {
            // mean/rstd按行取单元素BRC广播（vector方式）
            LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(meanReg, ubMean + g);
            LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(rstdReg, ubRstd + g);
            uint32_t sreg = static_cast<uint32_t>(curCpg);
            for (uint16_t i = 0; i < chunkCnt; i++) {
                MaskReg preg = UpdateMask<float>(sreg);
                LoadAlign(dsReg, ubDs + g * stage2CpgFactorAlign + i * VecLen_);
                LoadAlign(dbReg, ubDb + g * stage2CpgFactorAlign + i * VecLen_);
                Mul(dbReg, dbReg, meanReg, preg);
                Sub(tReg, dsReg, dbReg, preg);
                Mul(tReg, tReg, rstdReg, preg);
                StoreAlign(ubDgamma + g * stage2CpgFactorAlign + i * VecLen_, tReg, preg);
            }
        }
    }
    outQueueDgamma.EnQue(dgammaTile);
    dgammaTile = outQueueDgamma.DeQue<float>();
    CopyOut(dgammaGM, dgammaTile, curG, curCpg, CPerG, stage2CpgFactorAlign);
    outQueueDgamma.FreeTensor(dgammaTile);
}

// 数据块乘gamma（逐行物化乘积，reduce阶段纯求和）：tile[g][:] *= gammaTile[g][:]，
// b16 gamma在寄存器内cast（无需独立gammaF32 buffer，规避U=fp32空cast陷阱）
template <typename T, typename U>
__aicore__ inline void GroupNormGradBigNGRecomputeCpergHw<T, U>::BigNGStage2MulTileByGamma(
    const LocalTensor<float>& tile, const LocalTensor<U>& gammaTile, int64_t curG, int64_t curCpg)
{
    __ubuf__ float* ubTile = (__ubuf__ float*)tile.GetPhyAddr();
    __ubuf__ U* ubGamma = (__ubuf__ U*)gammaTile.GetPhyAddr();
    uint16_t chunkCnt = static_cast<uint16_t>((curCpg + VecLen_ - 1) / VecLen_);
    __VEC_SCOPE__
    {
        RegTensor<float> vReg;
        RegTensor<float> gammaReg;
        for (uint16_t g = 0; g < static_cast<uint16_t>(curG); g++) {
            uint32_t sreg = static_cast<uint32_t>(curCpg);
            for (uint16_t i = 0; i < chunkCnt; i++) {
                MaskReg preg = UpdateMask<float>(sreg);
                LoadAlign(vReg, ubTile + g * stage2CpgFactorAlign + i * VecLen_);
                LoadOneTensorForDtypeT<U>(ubGamma + g * stage2CpgFactorAlign, gammaReg, preg, i * VecLen_);
                Mul(vReg, vReg, gammaReg, preg);
                StoreAlign(ubTile + g * stage2CpgFactorAlign + i * VecLen_, vReg, preg);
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
__aicore__ inline void GroupNormGradBigNGRecomputeCpergHw<T, U>::BigNGComputeC2C3Rows(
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
    uint16_t chunkCnt = static_cast<uint16_t>((ngCount + VecLen_ - 1) / VecLen_);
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
        for (uint16_t i = 0; i < chunkCnt; i++) {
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

// ============================ stage3: 计算dx（NGCpgLoop分核、cpg切UB） ============================
template <typename T, typename U>
__aicore__ inline void GroupNormGradBigNGRecomputeCpergHw<T, U>::BigNGStage3Init()
{
    GET_TILING_DATA_MEMBER(GroupNormGradBigNGRecomputeCpergHwTilingData, cPerGStage3, stage3Td, tilingDataAddr_);
    stage3CpgFactor = stage3Td.stage3CpgFactor;
    stage3HwAlign = stage3Td.stage3HwAlign;
    stage3HwFactor = stage3Td.stage3HwFactor;

    // Cpg/HW方向派生（尾轴：主块+尾块；dx为逐元素计算无跨块累计，故无折叠/UpdataCache）
    stage3CpgLoopCnt = CeilDiv(CPerG, static_cast<int64_t>(stage3CpgFactor));
    stage3CpgTail = CPerG % stage3CpgFactor;
    stage3CpgFactorAlign = CeilAlign(stage3CpgFactor, GF_CPG_ALIGN_ELEMS);
    stage3HwBasicBlockCnt = HxW / stage3HwFactor;
    stage3HwTail = HxW % stage3HwFactor;

    // 本核NGCpg块范围（NGCpgLoopPerCore/NGCpgLoopTailCore仅此处使用；cpg方向起点=
    // PerCore×blockIdx，尾核起点=主核数×PerCore与之自然重合）
    uint32_t ngcpgPerCore = stage3Td.stage3NGCpgLoopPerCore;
    uint32_t ngcpgTailCore = stage3Td.stage3NGCpgLoopTailCore;
    bool isTailCore = (curBlockIdx_ == static_cast<int32_t>(stage3UsedCoreNum - 1));
    stage3NGCpgLoopCurCore = isTailCore ? static_cast<int64_t>(ngcpgTailCore) : static_cast<int64_t>(ngcpgPerCore);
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
__aicore__ inline float GroupNormGradBigNGRecomputeCpergHw<T, U>::LoadRstdScalar(int64_t ngIdx)
{
    if constexpr (IsSameType<U, bfloat16_t>::value) {
        return ToFloat(rstdInTensorGM.GetValue(ngIdx));
    } else if constexpr (IsSameType<U, half>::value) {
        return static_cast<float>(rstdInTensorGM.GetValue(ngIdx));
    } else {
        return rstdInTensorGM.GetValue(ngIdx);
    }
}

// UB切分层：本核NGCpg块loop（块序号取余/取商定位cpg/ng），单块交给ComputeChunk完整处理
template <typename T, typename U>
__aicore__ inline void GroupNormGradBigNGRecomputeCpergHw<T, U>::BigNGStage3Process()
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
        BigNGStage3ComputeChunk(nIdx, cpgOffset, curCpg, rstdScalar, c2, c3, rstdMulGamma);
    }
}

// 单个NGCpg数据块计算：gamma搬入cast -> rstd广播乘出rstd*gamma行驻留UB -> HW方向分块内循环
// （dy/x按[curCpg, curHw]搬入 + VF计算dx + 搬出）
template <typename T, typename U>
__aicore__ inline void GroupNormGradBigNGRecomputeCpergHw<T, U>::BigNGStage3ComputeChunk(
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
        int64_t chunkOffset = gmRowBase + hwLoopIdx * stage3HwFactor;
        // 搬入[curCpg, curHw]的数据（dy和x，按行pitch=HwAlign对齐搬入，GM行距整行HxW）
        LocalTensor<T> dyTensor = inQueueDy3.AllocTensor<T>();
        CopyIn(dyTensor, dyInTensorGM[chunkOffset], curCpg, curHw, stage3HwAlign, HxW);
        inQueueDy3.EnQue(dyTensor);
        LocalTensor<T> xTensor = inQueueX3.AllocTensor<T>();
        CopyIn(xTensor, xInTensorGM[chunkOffset], curCpg, curHw, stage3HwAlign, HxW);
        inQueueX3.EnQue(xTensor);
        dyTensor = inQueueDy3.DeQue<T>();
        xTensor = inQueueX3.DeQue<T>();
        // 按element wise+broadcast计算出dx（cpg轴步长1、hw轴步长VL）
        LocalTensor<T> dxTensor = outQueueDx.AllocTensor<T>();
        Stage3ComputeDxRows(dxTensor, dyTensor, xTensor, rstdMulGamma, c2, c3, curCpg, curHw, stage3HwAlign);
        inQueueDy3.FreeTensor(dyTensor);
        inQueueX3.FreeTensor(xTensor);
        outQueueDx.EnQue(dxTensor);
        dxTensor = outQueueDx.DeQue<T>();
        // 搬出[curCpg, curHw]到gm（多行一次搬出：GM行距整行HxW，UB行距分块pitch）
        CopyOut(dxOutTensorGM[chunkOffset], dxTensor, curCpg, curHw, HxW, stage3HwAlign);
        outQueueDx.FreeTensor(dxTensor);
    }
}

// rstd*gamma行：rstd标量brc到一个VL（Duplicate广播），乘gamma（b16在寄存器内cast到fp32），
// 中间结果按VL长度写回UB（[curCpg]行，块内各HW分块共享）
template <typename T, typename U>
__aicore__ inline void GroupNormGradBigNGRecomputeCpergHw<T, U>::Stage3ComputeRstdMulGammaRow(
    const LocalTensor<float>& prodRow, const LocalTensor<U>& gammaRow, float rstdScalar, int64_t curCpg)
{
    __ubuf__ U* ubGamma = (__ubuf__ U*)gammaRow.GetPhyAddr();
    __ubuf__ float* ubProd = (__ubuf__ float*)prodRow.GetPhyAddr();
    uint16_t chunkCnt = static_cast<uint16_t>((curCpg + VecLen_ - 1) / VecLen_);
    __VEC_SCOPE__
    {
        RegTensor<float> gammaReg;
        RegTensor<float> prodReg;
        RegTensor<float> rstdReg;
        MaskReg pregAll = CreateMask<float, MaskPattern::ALL>();
        Duplicate(rstdReg, rstdScalar, pregAll);
        uint32_t sreg = static_cast<uint32_t>(curCpg);
        for (uint16_t i = 0; i < chunkCnt; i++) {
            MaskReg preg = UpdateMask<float>(sreg);
            LoadOneTensorForDtypeT<U>(ubGamma, gammaReg, preg, i * VecLen_);
            Mul(prodReg, gammaReg, rstdReg, preg);
            StoreAlign(ubProd + i * VecLen_, prodReg, preg);
        }
    }
}

// 按行计算dx：c2/c3标量brc到vl（Duplicate广播，块内所有行共用），每行取rstd*gamma行元素
// brc到vl（行元素BRC广播），hw轴步长VL：
//   dx = x*c2 + dy*(rstd*gamma) + c3（Mul + MulAddDst + Add，FMA结构与家族ComputeDxRows逐序一致）
template <typename T, typename U>
__aicore__ inline void GroupNormGradBigNGRecomputeCpergHw<T, U>::Stage3ComputeDxRows(
    const LocalTensor<T>& dxTensor, const LocalTensor<T>& dyTensor, const LocalTensor<T>& xTensor,
    const LocalTensor<float>& prodRow, float c2, float c3, int64_t rows, int64_t hw, int64_t pitch)
{
    __ubuf__ T* ubDx = (__ubuf__ T*)dxTensor.GetPhyAddr();
    __ubuf__ T* ubDy = (__ubuf__ T*)dyTensor.GetPhyAddr();
    __ubuf__ T* ubX = (__ubuf__ T*)xTensor.GetPhyAddr();
    __ubuf__ float* ubProd = (__ubuf__ float*)prodRow.GetPhyAddr();
    uint16_t chunkCnt = static_cast<uint16_t>((hw + VecLen_ - 1) / VecLen_);
    __VEC_SCOPE__
    {
        RegTensor<float> vregX;
        RegTensor<float> vregDy;
        RegTensor<float> prodReg;
        RegTensor<float> c2Reg;
        RegTensor<float> c3Reg;
        MaskReg pregAll = CreateMask<float, MaskPattern::ALL>();
        // 取c2和c3，brc到vl（标量Duplicate广播，块内所有行共用）
        Duplicate(c2Reg, c2, pregAll);
        Duplicate(c3Reg, c3, pregAll);
        for (uint16_t r = 0; r < static_cast<uint16_t>(rows); r++) {
            __ubuf__ T* rowDy = ubDy + r * pitch;
            __ubuf__ T* rowX = ubX + r * pitch;
            __ubuf__ T* rowDx = ubDx + r * pitch;
            // 取rstd*gamma的结果，brc到vl（行元素BRC广播）
            LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(prodReg, ubProd + r);
            uint32_t sreg = static_cast<uint32_t>(hw);
            for (uint16_t i = 0; i < chunkCnt; i++) {
                MaskReg preg = UpdateMask<float>(sreg);
                LoadOneTensorForDtypeT<T>(rowDy, vregDy, preg, i * VecLen_);
                LoadOneTensorForDtypeT<T>(rowX, vregX, preg, i * VecLen_);
                Mul(vregX, vregX, c2Reg, preg);
                MulAddDst(vregX, vregDy, prodReg, preg); // vregX = vregDy*prodReg + vregX
                Add(vregX, vregX, c3Reg, preg);
                StoreOneTensorForDtypeT<T>(rowDx, vregX, preg, i * VecLen_);
            }
        }
    }
}

} // namespace GroupNormGrad
#endif // GROUP_NORM_GRAD_BIG_NG_RECOMPUTE_CPERG_HW_H
