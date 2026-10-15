/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT OF MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file group_norm_grad_c_per_g.h
 * \brief c_per_g 模板 kernel：NG全载、CperG分核（stage1~stage4四段计算）
 * stage1: reduce HW 得 ds/db（NC分核、HW全载）
 * stage2: NC reduce 成 NG（sum1/sum2）+ dgamma中间量（NG全载、CperG分核、主块折叠+UpdataCache）
 * stage3: 计算 dx（CperG切分数据块，ng变化时重载标量并计算C2/C3）
 * stage4: NC reduce 成 C（复用 group_norm_grad_ar_reduce_common）
 */
#ifndef GROUP_NORM_GRAD_C_PER_G_H
#define GROUP_NORM_GRAD_C_PER_G_H

#pragma once

#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"
#include "group_norm_grad_base.h"
#include "group_norm_grad_common.h"
#include "group_norm_grad_ar_reduce_common.h"

namespace GroupNormGrad {
using namespace AscendC;

template <typename T, typename U>
class GroupNormGradCPerG : public GroupNormGradBase {
public:
    __aicore__ inline GroupNormGradCPerG() : GroupNormGradBase(){};
    __aicore__ inline ~GroupNormGradCPerG(){};
    __aicore__ inline void Init(GM_ADDR dy, GM_ADDR mean, GM_ADDR rstd, GM_ADDR x, GM_ADDR gamma, GM_ADDR dx,
                                GM_ADDR dgamma, GM_ADDR dbeta, GM_ADDR workspace,
                                const GroupNormGradCPerGTilingData* __restrict tilingData, TPipe* pipeIn);
    __aicore__ inline void Process();

private:
    __aicore__ inline void ParseTilingData(const GroupNormGradCPerGTilingData* tilingData);
    // stage1
    __aicore__ inline void Stage1Process();
    __aicore__ inline void InitStage1Buffer();
    __aicore__ inline void ComputeDsumDb(const LocalTensor<T>& dyTensor, const LocalTensor<T>& xTensor,
                                         const LocalTensor<float>& dsTensor, const LocalTensor<float>& dbTensor,
                                         uint32_t rows, uint32_t hw, uint32_t pitch);
    // stage2
    __aicore__ inline void Stage2Process();
    __aicore__ inline void InitStage2Buffer();
    __aicore__ inline void Stage2Phase1();
    __aicore__ inline void Stage2Phase2();
    __aicore__ inline void InitPhase2Buffer();
    __aicore__ inline void ProcessStage2Block(int64_t cOff, uint32_t curC, LocalTensor<float>& dsBlk,
                                              LocalTensor<float>& dbBlk);
    __aicore__ inline void CopyInBlockF32(const LocalTensor<float>& dst, const GlobalTensor<float>& gm, int64_t cOff,
                                          uint32_t curC, int64_t rowPitchGm);
    __aicore__ inline void CopyInBlockU(const LocalTensor<U>& dst, const GlobalTensor<U>& gm, int64_t cOff,
                                        uint32_t curC, int64_t rowPitchGm);
    __aicore__ inline void ComputeDgammaPartial(const LocalTensor<float>& dsBlk, const LocalTensor<float>& dbBlk,
                                                const LocalTensor<float>& outBlk, uint32_t rows, uint32_t cols,
                                                uint32_t rowPitch);
    __aicore__ inline void CopyOutDgammaPartial(const LocalTensor<float>& outBlk, int64_t cOff, uint32_t curC,
                                                uint32_t rowPitch);
    __aicore__ inline void MulRowsByGamma(const LocalTensor<float>& block, const LocalTensor<U>& gammaBlk,
                                          uint32_t cols, uint32_t rowPitch);
    __aicore__ inline void AddRows(const LocalTensor<float>& mainBlk, const LocalTensor<float>& foldBlk,
                                   uint32_t rows, uint32_t cols, uint32_t rowPitch);
    __aicore__ inline void ReduceRowsFirst(const LocalTensor<float>& dst, const LocalTensor<float>& src,
                                           uint32_t rows, uint32_t count, uint32_t rowPitch);
    __aicore__ inline void UpdateCacheV(const LocalTensor<float>& cache, const LocalTensor<float>& src,
                                        int64_t cacheId, int64_t stride, int64_t count);
    __aicore__ inline void LoadMeanRstdCast();
    __aicore__ inline void ZeroBuffer(const LocalTensor<float>& buf, uint32_t count);
    __aicore__ inline void Phase2ReduceOne(const GlobalTensor<float>& srcGm, const GlobalTensor<float>& dstGm);
    // stage3
    __aicore__ inline void Stage3Process();
    __aicore__ inline void InitStage3Buffer();
    __aicore__ inline void LoadNgScalars(int64_t ng, float& meanOut, float& rstdOut, float& c2Out, float& c3Out);
    __aicore__ inline void ProcessStage3Tile(int64_t ng, int64_t blkIdx, int64_t curC, float rstdScalar, float c2,
                                             float c3);
    __aicore__ inline void ComputeDxRows(const LocalTensor<T>& dxTensor, const LocalTensor<T>& dyTensor,
                                         const LocalTensor<T>& xTensor, const LocalTensor<float>& gammaF32,
                                         uint32_t rows, uint32_t hw, uint32_t pitch, float rstdScalar, float c2,
                                         float c3);
    // stage4
    __aicore__ inline void Stage4Process();
    // 搬运/事件工具
    __aicore__ inline void CopyInRowsT(const LocalTensor<T>& dst, const GlobalTensor<T>& src, uint32_t rows,
                                       uint32_t cols, uint32_t dstPitch);
    __aicore__ inline void WaitMte2ToV();
    __aicore__ inline void WaitVToMte3();

private:
    TPipe* pipe = nullptr;
    int32_t curBlockIdx_ = 0;
    const GroupNormGradCPerGTilingData* __restrict td_ = nullptr;
    // shape
    int64_t N_ = 0;
    int64_t C_ = 0;
    int64_t G_ = 0;
    int64_t CPerG_ = 0;
    int64_t HW_ = 1;
    int64_t NG_ = 0;
    int64_t NC_ = 0;
    int64_t allEleNum_ = 0;
    bool dxIsRequire_ = true;
    bool dgammaIsRequire_ = true;
    bool dbetaIsRequire_ = true;
    // stage1
    uint32_t stage1UsedCoreNum_ = 0;
    uint32_t stage1PerCore_ = 0;
    uint32_t stage1TailCore_ = 0;
    uint32_t stage1Factor_ = 0;
    uint32_t stage1HwAlign_ = 0;
    // stage2
    uint32_t stage2UsedCoreNum_ = 0;
    uint32_t stage2PerCore_ = 0;
    uint32_t stage2TailCore_ = 0;
    uint32_t stage2Factor_ = 0;
    uint32_t stage2NGAlign_ = 0;
    uint32_t stage2CacheBufferCount_ = 0;
    uint32_t stage2MainBasicBlock_ = 0;
    uint32_t stage2TailBasicBlock_ = 0;
    uint32_t stage2MainResultCacheId_ = 0;
    uint32_t stage2TailResultCacheId_ = 0;
    uint32_t stage2RowPitch_ = 0; // [NG][factor]块行pitch（元素，16对齐）
    // stage3
    uint32_t stage3UsedCoreNum_ = 0;
    uint32_t stage3PerCore_ = 0;
    uint32_t stage3TailCore_ = 0;
    uint32_t stage3Factor_ = 0;
    uint32_t stage3HwAlign_ = 0;
    // stage4
    GroupNormGradArReduceCommon<U> arReduce_;
    // GM
    GlobalTensor<T> dyGm_;
    GlobalTensor<T> xGm_;
    GlobalTensor<T> dxGm_;
    GlobalTensor<U> meanGm_;
    GlobalTensor<U> rstdGm_;
    GlobalTensor<U> gammaGm_;
    GlobalTensor<U> dgammaGm_;
    GlobalTensor<U> dbetaGm_;
    GlobalTensor<float> wsDsGm_;
    GlobalTensor<float> wsDbGm_;
    GlobalTensor<float> wsDgammaGm_;
    GlobalTensor<float> wsSum1PartialGm_;
    GlobalTensor<float> wsSum2PartialGm_;
    GlobalTensor<float> wsSum1Gm_;
    GlobalTensor<float> wsSum2Gm_;
    // stage1 buffer
    TQue<QuePosition::VECIN, 2> inQueDy1_;
    TQue<QuePosition::VECIN, 2> inQueX1_;
    TQue<QuePosition::VECOUT, 2> outQueDs_;
    TQue<QuePosition::VECOUT, 2> outQueDb_;
    // stage2 buffer
    TQue<QuePosition::VECIN, 3> inQueDs_;
    TQue<QuePosition::VECIN, 3> inQueDb_;
    TQue<QuePosition::VECIN, 1> inQueGamma_;
    TQue<QuePosition::VECOUT, 2> outQueDgamma_;
    TBuf<TPosition::VECCALC> meanBuf_;
    TBuf<TPosition::VECCALC> rstdBuf_;
    TBuf<TPosition::VECCALC> meanUBuf_;
    TBuf<TPosition::VECCALC> rstdUBuf_;
    TBuf<TPosition::VECCALC> cache1Buf_;
    TBuf<TPosition::VECCALC> cache2Buf_;
    TBuf<TPosition::VECCALC> sum1RoundBuf_;
    TBuf<TPosition::VECCALC> sum2RoundBuf_;
    // stage2 phase2 buffer
    TQue<QuePosition::VECIN, 1> inQueP2_;
    TBuf<TPosition::VECCALC> p2DstBuf_;
    TBuf<TPosition::VECCALC> p2TmpBuf_;
    // stage3 buffer
    TQue<QuePosition::VECIN, 2> inQueDy3_;
    TQue<QuePosition::VECIN, 2> inQueX3_;
    TQue<QuePosition::VECOUT, 2> outQueDx_;
    TQue<QuePosition::VECIN, 1> inQueGamma3_;
    TBuf<TPosition::VECCALC> gammaF32Buf_;

    static constexpr uint32_t ROW_PITCH_ALIGN = 16; // stage2行pitch对齐粒度（元素）
};

template <typename T, typename U>
__aicore__ inline void GroupNormGradCPerG<T, U>::WaitMte2ToV()
{
    TEventID eventIDMTE2ToV = GetTPipePtr()->FetchEventID(HardEvent::MTE2_V);
    SetFlag<HardEvent::MTE2_V>(eventIDMTE2ToV);
    WaitFlag<HardEvent::MTE2_V>(eventIDMTE2ToV);
}

template <typename T, typename U>
__aicore__ inline void GroupNormGradCPerG<T, U>::WaitVToMte3()
{
    TEventID eventIDVToMTE3 = GetTPipePtr()->FetchEventID(HardEvent::V_MTE3);
    SetFlag<HardEvent::V_MTE3>(eventIDVToMTE3);
    WaitFlag<HardEvent::V_MTE3>(eventIDVToMTE3);
}

// 行式搬入：GM连续rows行（每行cols个T）到UB，目标行pitch为dstPitch（元素）
template <typename T, typename U>
__aicore__ inline void GroupNormGradCPerG<T, U>::CopyInRowsT(const LocalTensor<T>& dst, const GlobalTensor<T>& src,
                                                             uint32_t rows, uint32_t cols, uint32_t dstPitch)
{
    DataCopyExtParams params;
    params.blockCount = rows;
    params.blockLen = cols * sizeof(T);
    params.srcStride = 0; // GM源行连续
    uint32_t blockLenAlign = (params.blockLen + BLOCK_BYTES - 1) / BLOCK_BYTES * BLOCK_BYTES;
    params.dstStride = (dstPitch * sizeof(T) - blockLenAlign) / BLOCK_BYTES;
    DataCopyPadExtParams<T> padParams;
    padParams.isPad = false;
    DataCopyPad(dst, src, params, padParams);
}

template <typename T, typename U>
__aicore__ inline void GroupNormGradCPerG<T, U>::ParseTilingData(const GroupNormGradCPerGTilingData* tilingData)
{
    N_ = tilingData->cPerGCommon.N;
    C_ = tilingData->cPerGCommon.C;
    G_ = tilingData->cPerGCommon.G;
    CPerG_ = tilingData->cPerGCommon.C_per_g;
    HW_ = tilingData->cPerGCommon.HW;
    dxIsRequire_ = (tilingData->cPerGCommon.dx_is_require != 0);
    dgammaIsRequire_ = (tilingData->cPerGCommon.dgamma_is_require != 0);
    dbetaIsRequire_ = (tilingData->cPerGCommon.dbeta_is_require != 0);
    NG_ = N_ * G_;
    NC_ = N_ * C_;
    allEleNum_ = NC_ * HW_;

    stage1UsedCoreNum_ = tilingData->cPerGStage1.stage1_used_core_num;
    stage1PerCore_ = tilingData->cPerGStage1.stage1_per_core;
    stage1TailCore_ = tilingData->cPerGStage1.stage1_tail_core;
    stage1Factor_ = tilingData->cPerGStage1.stage1_factor;
    stage1HwAlign_ = tilingData->cPerGStage1.stage1_HW_align;

    stage2UsedCoreNum_ = tilingData->cPerGStage2.stage2_used_core_num;
    stage2PerCore_ = tilingData->cPerGStage2.stage2_per_core;
    stage2TailCore_ = tilingData->cPerGStage2.stage2_tail_core;
    stage2Factor_ = tilingData->cPerGStage2.stage2_factor;
    stage2NGAlign_ = tilingData->cPerGStage2.stage2_NG_align;
    stage2CacheBufferCount_ = tilingData->cPerGStage2.stage2_cache_buffer_count;
    stage2MainBasicBlock_ = tilingData->cPerGStage2.stage2_main_core_basic_block;
    stage2TailBasicBlock_ = tilingData->cPerGStage2.stage2_tail_core_basic_block;
    stage2MainResultCacheId_ = tilingData->cPerGStage2.stage2_main_result_cacheid;
    stage2TailResultCacheId_ = tilingData->cPerGStage2.stage2_tail_result_cacheid;
    stage2RowPitch_ = (stage2Factor_ + ROW_PITCH_ALIGN - 1) / ROW_PITCH_ALIGN * ROW_PITCH_ALIGN;

    stage3UsedCoreNum_ = tilingData->cPerGStage3.stage3_used_core_num;
    stage3PerCore_ = tilingData->cPerGStage3.stage3_per_core;
    stage3TailCore_ = tilingData->cPerGStage3.stage3_tail_core;
    stage3Factor_ = tilingData->cPerGStage3.stage3_factor;
    stage3HwAlign_ = tilingData->cPerGStage3.stage3_HW_align;
}

template <typename T, typename U>
__aicore__ inline void GroupNormGradCPerG<T, U>::Init(GM_ADDR dy, GM_ADDR mean, GM_ADDR rstd, GM_ADDR x,
                                                      GM_ADDR gamma, GM_ADDR dx, GM_ADDR dgamma, GM_ADDR dbeta,
                                                      GM_ADDR workspace,
                                                      const GroupNormGradCPerGTilingData* __restrict tilingData,
                                                      TPipe* pipeIn)
{
    ASSERT(GetBlockNum() != 0 && "block dim can not be zero!");
    pipe = pipeIn;
    curBlockIdx_ = GetBlockIdx();
    td_ = tilingData;
    ParseTilingData(tilingData);

    dyGm_.SetGlobalBuffer((__gm__ T*)dy, allEleNum_);
    xGm_.SetGlobalBuffer((__gm__ T*)x, allEleNum_);
    dxGm_.SetGlobalBuffer((__gm__ T*)dx, allEleNum_);
    meanGm_.SetGlobalBuffer((__gm__ U*)mean, NG_);
    rstdGm_.SetGlobalBuffer((__gm__ U*)rstd, NG_);
    gammaGm_.SetGlobalBuffer((__gm__ U*)gamma, C_);
    dgammaGm_.SetGlobalBuffer((__gm__ U*)dgamma, C_);
    dbetaGm_.SetGlobalBuffer((__gm__ U*)dbeta, C_);
    // workspace布局（float元素）：
    // wsDs[NC] | wsDb[NC] | wsDgamma[NC] | sum1Partial[used2*NGAlign] | sum2Partial[used2*NGAlign]
    // | sum1[NGAlign] | sum2[NGAlign]
    __gm__ float* wsBase = (__gm__ float*)workspace;
    int64_t nc = NC_;
    int64_t used2Ng = static_cast<int64_t>(stage2UsedCoreNum_) * stage2NGAlign_;
    wsDsGm_.SetGlobalBuffer(wsBase, nc);
    wsDbGm_.SetGlobalBuffer(wsBase + nc, nc);
    wsDgammaGm_.SetGlobalBuffer(wsBase + 2 * nc, nc);
    wsSum1PartialGm_.SetGlobalBuffer(wsBase + 3 * nc, used2Ng);
    wsSum2PartialGm_.SetGlobalBuffer(wsBase + 3 * nc + used2Ng, used2Ng);
    wsSum1Gm_.SetGlobalBuffer(wsBase + 3 * nc + 2 * used2Ng, stage2NGAlign_);
    wsSum2Gm_.SetGlobalBuffer(wsBase + 3 * nc + 2 * used2Ng + stage2NGAlign_, stage2NGAlign_);
}

template <typename T, typename U>
__aicore__ inline void GroupNormGradCPerG<T, U>::Process()
{
    Stage1Process();
    Stage2Process();
    Stage3Process();
    Stage4Process();
}

// ============================ stage1: reduce HW 得 ds/db ============================
template <typename T, typename U>
__aicore__ inline void GroupNormGradCPerG<T, U>::InitStage1Buffer()
{
    uint32_t rowBytes = stage1HwAlign_ * sizeof(T);
    pipe->InitBuffer(inQueDy1_, DOUBLE_BUFFER, stage1Factor_ * rowBytes);
    pipe->InitBuffer(inQueX1_, DOUBLE_BUFFER, stage1Factor_ * rowBytes);
    pipe->InitBuffer(outQueDs_, DOUBLE_BUFFER, stage1Factor_ * sizeof(float));
    pipe->InitBuffer(outQueDb_, DOUBLE_BUFFER, stage1Factor_ * sizeof(float));
}

// 每行reduce：ds[r] = sum(dy*x), db[r] = sum(dy)（b16搬入reg时cast到fp32再计算）
template <typename T, typename U>
__aicore__ inline void GroupNormGradCPerG<T, U>::ComputeDsumDb(const LocalTensor<T>& dyTensor,
                                                               const LocalTensor<T>& xTensor,
                                                               const LocalTensor<float>& dsTensor,
                                                               const LocalTensor<float>& dbTensor, uint32_t rows,
                                                               uint32_t hw, uint32_t pitch)
{
    __ubuf__ T* ubDy = (__ubuf__ T*)dyTensor.GetPhyAddr();
    __ubuf__ T* ubX = (__ubuf__ T*)xTensor.GetPhyAddr();
    __ubuf__ float* ubDs = (__ubuf__ float*)dsTensor.GetPhyAddr();
    __ubuf__ float* ubDb = (__ubuf__ float*)dbTensor.GetPhyAddr();
    uint16_t chunkCnt = static_cast<uint16_t>((hw + VecLen_ - 1) / VecLen_);

    __VEC_SCOPE__
    {
        RegTensor<float> vregX;
        RegTensor<float> vregDy;
        RegTensor<float> vregDs;
        RegTensor<float> vregDb;
        RegTensor<float> tempReg;
        MaskReg pregAll = CreateMask<float, MaskPattern::ALL>();
        MaskReg pregMerge = CreateMask<float, MaskPattern::VL1>();
        for (uint16_t r = 0; r < static_cast<uint16_t>(rows); r++) {
            __ubuf__ T* rowDy = ubDy + r * pitch;
            __ubuf__ T* rowX = ubX + r * pitch;
            uint32_t sreg = hw;
            Duplicate(vregDs, 0, pregAll);
            Duplicate(vregDb, 0, pregAll);
            for (uint16_t i = 0; i < chunkCnt; i++) {
                MaskReg preg = UpdateMask<float>(sreg); // sreg随UpdateMask自动递减
                LoadOneTensorForDtypeT<T>(rowDy, vregDy, preg, i * VecLen_);
                LoadOneTensorForDtypeT<T>(rowX, vregX, preg, i * VecLen_);
                MulDstAdd(vregX, vregDy, vregDs, preg); // vregX = vregX*vregDy + vregDs
                Move<float, AscendC::Reg::MaskMergeMode::MERGING>(vregDs, vregX, preg);
                Add(tempReg, vregDb, vregDy, preg);
                Move<float, AscendC::Reg::MaskMergeMode::MERGING>(vregDb, tempReg, preg);
            }
            Reduce<AscendC::Reg::ReduceType::SUM>(vregDs, vregDs, pregAll);
            StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(ubDs + r, vregDs, pregMerge);
            Reduce<AscendC::Reg::ReduceType::SUM>(vregDb, vregDb, pregAll);
            StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(ubDb + r, vregDb, pregMerge);
        }
    }
}

template <typename T, typename U>
__aicore__ inline void GroupNormGradCPerG<T, U>::Stage1Process()
{
    if (curBlockIdx_ < static_cast<int32_t>(stage1UsedCoreNum_)) {
        InitStage1Buffer();
        // 先判断自己是不是尾核
        bool isTailCore = (curBlockIdx_ == static_cast<int32_t>(stage1UsedCoreNum_ - 1));
        uint32_t rows = isTailCore ? stage1TailCore_ : stage1PerCore_;
        int64_t start = static_cast<int64_t>(curBlockIdx_) * stage1PerCore_;
        uint32_t iterCnt = (rows + stage1Factor_ - 1) / stage1Factor_;
        for (uint32_t it = 0; it < iterCnt; it++) {
            uint32_t curRows = stage1Factor_;
            if (rows - it * stage1Factor_ < stage1Factor_) {
                curRows = rows - it * stage1Factor_;
            }
            int64_t gmOffset = (start + static_cast<int64_t>(it) * stage1Factor_) * HW_;
            LocalTensor<T> dyTensor = inQueDy1_.AllocTensor<T>();
            CopyInRowsT(dyTensor, dyGm_[gmOffset], curRows, static_cast<uint32_t>(HW_), stage1HwAlign_);
            inQueDy1_.EnQue(dyTensor);
            LocalTensor<T> xTensor = inQueX1_.AllocTensor<T>();
            CopyInRowsT(xTensor, xGm_[gmOffset], curRows, static_cast<uint32_t>(HW_), stage1HwAlign_);
            inQueX1_.EnQue(xTensor);
            dyTensor = inQueDy1_.DeQue<T>();
            xTensor = inQueX1_.DeQue<T>();

            LocalTensor<float> dsTensor = outQueDs_.AllocTensor<float>();
            LocalTensor<float> dbTensor = outQueDb_.AllocTensor<float>();
            ComputeDsumDb(dyTensor, xTensor, dsTensor, dbTensor, curRows, static_cast<uint32_t>(HW_),
                          stage1HwAlign_);
            inQueDy1_.FreeTensor(dyTensor);
            inQueX1_.FreeTensor(xTensor);
            outQueDs_.EnQue(dsTensor);
            outQueDb_.EnQue(dbTensor);
            dsTensor = outQueDs_.DeQue<float>();
            dbTensor = outQueDb_.DeQue<float>();
            int64_t outOffset = start + static_cast<int64_t>(it) * stage1Factor_;
            DataCopyExtParams copyParams{1, static_cast<uint32_t>(curRows * sizeof(float)), 0, 0, 0};
            DataCopyPad(wsDsGm_[outOffset], dsTensor, copyParams);
            DataCopyPad(wsDbGm_[outOffset], dbTensor, copyParams);
            outQueDs_.FreeTensor(dsTensor);
            outQueDb_.FreeTensor(dbTensor);
        }
    }
    SyncAll();
}

// ============================ stage2: NC reduce成NG + dgamma中间量 ============================
template <typename T, typename U>
__aicore__ inline void GroupNormGradCPerG<T, U>::InitStage2Buffer()
{
    uint32_t blkBytes = static_cast<uint32_t>(NG_) * stage2RowPitch_ * sizeof(float);
    pipe->InitBuffer(inQueDs_, TRIPLE_BUFFER, blkBytes);
    pipe->InitBuffer(inQueDb_, TRIPLE_BUFFER, blkBytes);
    pipe->InitBuffer(inQueGamma_, 1, static_cast<uint32_t>(G_) * stage2RowPitch_ * sizeof(U));
    if (dgammaIsRequire_) {
        pipe->InitBuffer(outQueDgamma_, DOUBLE_BUFFER, blkBytes);
    }
    pipe->InitBuffer(meanBuf_, stage2NGAlign_ * sizeof(float));
    pipe->InitBuffer(rstdBuf_, stage2NGAlign_ * sizeof(float));
    if constexpr (!IsSameType<U, float>::value) {
        pipe->InitBuffer(meanUBuf_, static_cast<uint32_t>(NG_) * sizeof(U));
        pipe->InitBuffer(rstdUBuf_, static_cast<uint32_t>(NG_) * sizeof(U));
    }
    if (dxIsRequire_) {
        pipe->InitBuffer(cache1Buf_, stage2CacheBufferCount_ * stage2NGAlign_ * sizeof(float));
        pipe->InitBuffer(cache2Buf_, stage2CacheBufferCount_ * stage2NGAlign_ * sizeof(float));
        pipe->InitBuffer(sum1RoundBuf_, stage2NGAlign_ * sizeof(float));
        pipe->InitBuffer(sum2RoundBuf_, stage2NGAlign_ * sizeof(float));
    }
}

template <typename T, typename U>
__aicore__ inline void GroupNormGradCPerG<T, U>::LoadMeanRstdCast()
{
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(NG_ * sizeof(U)), 0, 0, 0};
    DataCopyPadExtParams<U> padParams;
    padParams.isPad = false;
    if constexpr (IsSameType<U, float>::value) {
        LocalTensor<float> meanF32 = meanBuf_.Get<float>();
        LocalTensor<float> rstdF32 = rstdBuf_.Get<float>();
        DataCopyPad(meanF32, meanGm_, copyParams, padParams);
        DataCopyPad(rstdF32, rstdGm_, copyParams, padParams);
        WaitMte2ToV();
    } else {
        // b16先搬入中间量位置再cast写到buffer内
        LocalTensor<U> meanU = meanUBuf_.Get<U>();
        LocalTensor<U> rstdU = rstdUBuf_.Get<U>();
        DataCopyPad(meanU, meanGm_, copyParams, padParams);
        DataCopyPad(rstdU, rstdGm_, copyParams, padParams);
        WaitMte2ToV();
        LocalTensor<float> meanF32 = meanBuf_.Get<float>();
        LocalTensor<float> rstdF32 = rstdBuf_.Get<float>();
        VFCastT2Float<U>((__ubuf__ float*)meanF32.GetPhyAddr(), (__ubuf__ U*)meanU.GetPhyAddr(),
                         static_cast<uint32_t>(NG_), VecLen_);
        VFCastT2Float<U>((__ubuf__ float*)rstdF32.GetPhyAddr(), (__ubuf__ U*)rstdU.GetPhyAddr(),
                         static_cast<uint32_t>(NG_), VecLen_);
    }
}

template <typename T, typename U>
__aicore__ inline void GroupNormGradCPerG<T, U>::ZeroBuffer(const LocalTensor<float>& buf, uint32_t count)
{
    __ubuf__ float* ptr = (__ubuf__ float*)buf.GetPhyAddr();
    uint16_t chunkCnt = static_cast<uint16_t>((count + VecLen_ - 1) / VecLen_);
    __VEC_SCOPE__
    {
        RegTensor<float> zeroReg;
        MaskReg pregAll = CreateMask<float, MaskPattern::ALL>();
        Duplicate(zeroReg, 0, pregAll);
        uint32_t sreg = count;
        for (uint16_t i = 0; i < chunkCnt; i++) {
            MaskReg preg = UpdateMask<float>(sreg);
            StoreAlign(ptr + i * VecLen_, zeroReg, preg);
        }
    }
}

// [NG][curC]块搬入（GM行pitch为rowPitchGm，UB行pitch为stage2RowPitch_）
template <typename T, typename U>
__aicore__ inline void GroupNormGradCPerG<T, U>::CopyInBlockF32(const LocalTensor<float>& dst,
                                                                const GlobalTensor<float>& gm, int64_t cOff,
                                                                uint32_t curC, int64_t rowPitchGm)
{
    DataCopyExtParams params;
    params.blockCount = static_cast<uint32_t>(NG_);
    params.blockLen = curC * sizeof(float);
    params.srcStride = static_cast<uint32_t>((rowPitchGm - curC) * sizeof(float));
    uint32_t blockLenAlign = (params.blockLen + BLOCK_BYTES - 1) / BLOCK_BYTES * BLOCK_BYTES;
    params.dstStride = (stage2RowPitch_ * sizeof(float) - blockLenAlign) / BLOCK_BYTES;
    DataCopyPadExtParams<float> padParams;
    padParams.isPad = false;
    DataCopyPad(dst, gm[cOff], params, padParams);
}

// [G][curC]gamma块搬入（GM行pitch为rowPitchGm，UB行pitch为stage2RowPitch_）
template <typename T, typename U>
__aicore__ inline void GroupNormGradCPerG<T, U>::CopyInBlockU(const LocalTensor<U>& dst, const GlobalTensor<U>& gm,
                                                              int64_t cOff, uint32_t curC, int64_t rowPitchGm)
{
    DataCopyExtParams params;
    params.blockCount = static_cast<uint32_t>(G_);
    params.blockLen = curC * sizeof(U);
    params.srcStride = static_cast<uint32_t>((rowPitchGm - curC) * sizeof(U));
    uint32_t blockLenAlign = (params.blockLen + BLOCK_BYTES - 1) / BLOCK_BYTES * BLOCK_BYTES;
    params.dstStride = (stage2RowPitch_ * sizeof(U) - blockLenAlign) / BLOCK_BYTES;
    DataCopyPadExtParams<U> padParams;
    padParams.isPad = false;
    DataCopyPad(dst, gm[cOff], params, padParams);
}

// dgamma中间量：out[r][c] = (ds[r][c] - db[r][c]*mean[r]) * rstd[r]
// mean/rstd按行BRC广播加载，全程向量指令（AIV loop内不允许标量UB读取）
template <typename T, typename U>
__aicore__ inline void GroupNormGradCPerG<T, U>::ComputeDgammaPartial(const LocalTensor<float>& dsBlk,
                                                                      const LocalTensor<float>& dbBlk,
                                                                      const LocalTensor<float>& outBlk, uint32_t rows,
                                                                      uint32_t cols, uint32_t rowPitch)
{
    __ubuf__ float* ubDs = (__ubuf__ float*)dsBlk.GetPhyAddr();
    __ubuf__ float* ubDb = (__ubuf__ float*)dbBlk.GetPhyAddr();
    __ubuf__ float* ubOut = (__ubuf__ float*)outBlk.GetPhyAddr();
    __ubuf__ float* ubMean = (__ubuf__ float*)meanBuf_.Get<float>().GetPhyAddr();
    __ubuf__ float* ubRstd = (__ubuf__ float*)rstdBuf_.Get<float>().GetPhyAddr();
    uint16_t chunkCnt = static_cast<uint16_t>((cols + VecLen_ - 1) / VecLen_);
    __VEC_SCOPE__
    {
        RegTensor<float> vregDs;
        RegTensor<float> vregDb;
        RegTensor<float> vregT;
        RegTensor<float> meanReg;
        RegTensor<float> rstdReg;
        for (uint16_t r = 0; r < static_cast<uint16_t>(rows); r++) {
            __ubuf__ float* rowDs = ubDs + r * rowPitch;
            __ubuf__ float* rowDb = ubDb + r * rowPitch;
            __ubuf__ float* rowOut = ubOut + r * rowPitch;
            LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(meanReg, ubMean + r);
            LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(rstdReg, ubRstd + r);
            uint32_t sreg = cols;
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

// dgamma中间量按行搬出到GM（GM行pitch为CperG）
template <typename T, typename U>
__aicore__ inline void GroupNormGradCPerG<T, U>::CopyOutDgammaPartial(const LocalTensor<float>& outBlk, int64_t cOff,
                                                                      uint32_t curC, uint32_t rowPitch)
{
    for (int64_t r = 0; r < NG_; r++) {
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(curC * sizeof(float)),
                                     static_cast<uint32_t>((rowPitch - curC) * sizeof(float)), 0, 0};
        DataCopyPad(wsDgammaGm_[r * CPerG_ + cOff], outBlk[r * rowPitch], copyParams);
    }
}

// 块逐行乘gamma（原地）：block[r][c] *= gamma[(r%G)][c]
// 行r=(n,g)，用(n,g)双层循环避免AIV loop内的取模指令
template <typename T, typename U>
__aicore__ inline void GroupNormGradCPerG<T, U>::MulRowsByGamma(const LocalTensor<float>& block,
                                                                const LocalTensor<U>& gammaBlk, uint32_t cols,
                                                                uint32_t rowPitch)
{
    __ubuf__ float* ubBlk = (__ubuf__ float*)block.GetPhyAddr();
    __ubuf__ U* ubGamma = (__ubuf__ U*)gammaBlk.GetPhyAddr();
    uint16_t chunkCnt = static_cast<uint16_t>((cols + VecLen_ - 1) / VecLen_);
    __VEC_SCOPE__
    {
        RegTensor<float> vreg;
        RegTensor<float> gammaReg;
        for (uint16_t g = 0; g < static_cast<uint16_t>(G_); g++) {
            __ubuf__ U* rowGamma = ubGamma + g * rowPitch;
            for (uint16_t n = 0; n < static_cast<uint16_t>(N_); n++) {
                uint32_t r = static_cast<uint32_t>(n) * static_cast<uint32_t>(G_) + g;
                __ubuf__ float* rowBlk = ubBlk + r * rowPitch;
                uint32_t sreg = cols;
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

// 折叠块逐元素加到主块（局部列对齐）：main[r][c] += fold[r][c], c < cols
template <typename T, typename U>
__aicore__ inline void GroupNormGradCPerG<T, U>::AddRows(const LocalTensor<float>& mainBlk,
                                                         const LocalTensor<float>& foldBlk, uint32_t rows,
                                                         uint32_t cols, uint32_t rowPitch)
{
    __ubuf__ float* ubMain = (__ubuf__ float*)mainBlk.GetPhyAddr();
    __ubuf__ float* ubFold = (__ubuf__ float*)foldBlk.GetPhyAddr();
    uint16_t chunkCnt = static_cast<uint16_t>((cols + VecLen_ - 1) / VecLen_);
    __VEC_SCOPE__
    {
        RegTensor<float> vregMain;
        RegTensor<float> vregFold;
        for (uint16_t r = 0; r < static_cast<uint16_t>(rows); r++) {
            __ubuf__ float* rowMain = ubMain + r * rowPitch;
            __ubuf__ float* rowFold = ubFold + r * rowPitch;
            uint32_t sreg = cols;
            for (uint16_t i = 0; i < chunkCnt; i++) {
                MaskReg preg = UpdateMask<float>(sreg);
                LoadAlign(vregMain, rowMain + i * VecLen_);
                LoadAlign(vregFold, rowFold + i * VecLen_);
                Add(vregMain, vregMain, vregFold, preg);
                StoreAlign(rowMain + i * VecLen_, vregMain, preg);
            }
        }
    }
}

// 行内reduce：dst[r] = sum(src[r*rowPitch .. +count))
template <typename T, typename U>
__aicore__ inline void GroupNormGradCPerG<T, U>::ReduceRowsFirst(const LocalTensor<float>& dst,
                                                                 const LocalTensor<float>& src, uint32_t rows,
                                                                 uint32_t count, uint32_t rowPitch)
{
    __ubuf__ float* ubSrc = (__ubuf__ float*)src.GetPhyAddr();
    __ubuf__ float* ubDst = (__ubuf__ float*)dst.GetPhyAddr();
    uint16_t chunkCnt = static_cast<uint16_t>((count + VecLen_ - 1) / VecLen_);
    __VEC_SCOPE__
    {
        RegTensor<float> accReg;
        RegTensor<float> vReg;
        RegTensor<float> tmpReg;
        MaskReg pregAll = CreateMask<float, MaskPattern::ALL>();
        MaskReg pregMerge = CreateMask<float, MaskPattern::VL1>();
        for (uint16_t r = 0; r < static_cast<uint16_t>(rows); r++) {
            __ubuf__ float* rowSrc = ubSrc + r * rowPitch;
            uint32_t sreg = count;
            Duplicate(accReg, 0, pregAll);
            for (uint16_t i = 0; i < chunkCnt; i++) {
                MaskReg preg = UpdateMask<float>(sreg);
                LoadAlign(vReg, rowSrc + i * VecLen_);
                Add(tmpReg, accReg, vReg, preg);
                Move<float, AscendC::Reg::MaskMergeMode::MERGING>(accReg, tmpReg, preg);
            }
            Reduce<AscendC::Reg::ReduceType::SUM>(accReg, accReg, pregAll);
            StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(ubDst + r, accReg, pregMerge);
        }
    }
}

// UpdataCache：cache[cacheId] = src + sum_{j<cacheId} cache[j]（提取自LayerNormGradV3Base）
template <typename T, typename U>
__aicore__ inline void GroupNormGradCPerG<T, U>::UpdateCacheV(const LocalTensor<float>& cache,
                                                              const LocalTensor<float>& src, int64_t cacheId,
                                                              int64_t stride, int64_t count)
{
    __ubuf__ float* dst = (__ubuf__ float*)cache.GetPhyAddr();
    __ubuf__ float* cah = dst + cacheId * stride;
    __ubuf__ float* srcAddr = (__ubuf__ float*)src.GetPhyAddr();
    uint16_t outerLoopTimes = static_cast<uint16_t>((count * sizeof(float) + GetVRegSize() - 1) / GetVRegSize());
    __VEC_SCOPE__
    {
        RegTensor<float> aReg;
        RegTensor<float> bReg;
        for (uint16_t i = 0; i < outerLoopTimes; i++) {
            uint32_t sreg = static_cast<uint32_t>(count - static_cast<int64_t>(i) * VecLen_);
            MaskReg preg = UpdateMask<float>(sreg);
            LoadAlign(aReg, srcAddr + i * VecLen_);
            for (uint16_t j = 0; j < static_cast<uint16_t>(cacheId); j++) {
                LoadAlign(bReg, dst + i * VecLen_ + j * stride);
                Add(aReg, aReg, bReg, preg);
            }
            StoreAlign(cah + i * VecLen_, aReg, preg);
        }
    }
}

// 处理stage2一个数据块（主块或折叠块）：搬入ds/db/gamma，算dgamma中间量并搬出，dx需要时原地乘gamma
template <typename T, typename U>
__aicore__ inline void GroupNormGradCPerG<T, U>::ProcessStage2Block(int64_t cOff, uint32_t curC,
                                                                    LocalTensor<float>& dsBlk,
                                                                    LocalTensor<float>& dbBlk)
{
    dsBlk = inQueDs_.AllocTensor<float>();
    CopyInBlockF32(dsBlk, wsDsGm_, cOff, curC, CPerG_);
    inQueDs_.EnQue(dsBlk);
    dbBlk = inQueDb_.AllocTensor<float>();
    CopyInBlockF32(dbBlk, wsDbGm_, cOff, curC, CPerG_);
    inQueDb_.EnQue(dbBlk);
    LocalTensor<U> gammaBlk = inQueGamma_.AllocTensor<U>();
    CopyInBlockU(gammaBlk, gammaGm_, cOff, curC, CPerG_);
    inQueGamma_.EnQue(gammaBlk);

    dsBlk = inQueDs_.DeQue<float>();
    dbBlk = inQueDb_.DeQue<float>();
    gammaBlk = inQueGamma_.DeQue<U>();
    if (dgammaIsRequire_) {
        // 计算 (ds - db*mean)*rstd，计算完后直接搬出GM
        LocalTensor<float> dgammaOut = outQueDgamma_.AllocTensor<float>();
        ComputeDgammaPartial(dsBlk, dbBlk, dgammaOut, static_cast<uint32_t>(NG_), curC, stage2RowPitch_);
        outQueDgamma_.EnQue(dgammaOut);
        dgammaOut = outQueDgamma_.DeQue<float>();
        CopyOutDgammaPartial(dgammaOut, cOff, curC, stage2RowPitch_);
        outQueDgamma_.FreeTensor(dgammaOut);
    }
    if (dxIsRequire_) {
        // 计算 (ds x gamma) 和 (db x gamma)（原地）
        MulRowsByGamma(dsBlk, gammaBlk, curC, stage2RowPitch_);
        MulRowsByGamma(dbBlk, gammaBlk, curC, stage2RowPitch_);
    }
    inQueGamma_.FreeTensor(gammaBlk);
}

template <typename T, typename U>
__aicore__ inline void GroupNormGradCPerG<T, U>::Stage2Phase1()
{
    // 先判断自己是不是尾核，然后计算相关变量
    bool isTailCore = (curBlockIdx_ == static_cast<int32_t>(stage2UsedCoreNum_ - 1));
    int64_t oneCoreC = isTailCore ? static_cast<int64_t>(stage2TailCore_) : static_cast<int64_t>(stage2PerCore_);
    int64_t coreBaseC = static_cast<int64_t>(curBlockIdx_) * stage2PerCore_;
    int64_t currentLoop = oneCoreC / stage2Factor_;
    int64_t currentTail = oneCoreC % stage2Factor_;
    int64_t basicBlock = isTailCore ? static_cast<int64_t>(stage2TailBasicBlock_) :
                                      static_cast<int64_t>(stage2MainBasicBlock_);
    int64_t resultCacheId = isTailCore ? static_cast<int64_t>(stage2TailResultCacheId_) :
                                         static_cast<int64_t>(stage2MainResultCacheId_);
    int64_t mainFoldCount = currentLoop - basicBlock;
    int64_t roundCnt = (basicBlock != 0) ? basicBlock : 1;

    // 直接完整搬入mean rstd（NG大小，b16先入临时量再cast）
    LoadMeanRstdCast();
    LocalTensor<float> sum1Round;
    LocalTensor<float> sum2Round;
    LocalTensor<float> cache1;
    LocalTensor<float> cache2;
    if (dxIsRequire_) {
        sum1Round = sum1RoundBuf_.Get<float>();
        sum2Round = sum2RoundBuf_.Get<float>();
        cache1 = cache1Buf_.Get<float>();
        cache2 = cache2Buf_.Get<float>();
        // 清零每轮reduce结果（含NG对齐pad，保证跨核RA reduce正确）
        ZeroBuffer(sum1Round, stage2NGAlign_);
        ZeroBuffer(sum2Round, stage2NGAlign_);
    }

    for (int64_t i = 0; i < roundCnt; i++) {
        int64_t curC = (currentLoop != 0) ? stage2Factor_ : currentTail;
        LocalTensor<float> dsMain;
        LocalTensor<float> dbMain;
        ProcessStage2Block(coreBaseC + i * stage2Factor_, static_cast<uint32_t>(curC), dsMain, dbMain);
        // 折叠块相同方案计算，并逐元素加到主块上
        bool hasFold = (basicBlock != 0) && ((i < mainFoldCount) ||
                        (i == mainFoldCount && currentTail > 0 && currentLoop != 0));
        if (hasFold) {
            int64_t foldC = (i < mainFoldCount) ? stage2Factor_ : currentTail;
            LocalTensor<float> dsFold;
            LocalTensor<float> dbFold;
            ProcessStage2Block(coreBaseC + (i + basicBlock) * stage2Factor_, static_cast<uint32_t>(foldC), dsFold,
                               dbFold);
            if (dxIsRequire_) {
                AddRows(dsMain, dsFold, static_cast<uint32_t>(NG_), static_cast<uint32_t>(foldC), stage2RowPitch_);
                AddRows(dbMain, dbFold, static_cast<uint32_t>(NG_), static_cast<uint32_t>(foldC), stage2RowPitch_);
            }
            inQueDs_.FreeTensor(dsFold);
            inQueDb_.FreeTensor(dbFold);
        }
        if (dxIsRequire_) {
            // AR reduce NG x curC 得NG
            ReduceRowsFirst(sum1Round, dsMain, static_cast<uint32_t>(NG_), static_cast<uint32_t>(curC),
                            stage2RowPitch_);
            ReduceRowsFirst(sum2Round, dbMain, static_cast<uint32_t>(NG_), static_cast<uint32_t>(curC),
                            stage2RowPitch_);
            // UpdataCache更新最新累加值
            UpdateCacheV(cache1, sum1Round, GetCacheId(i), stage2NGAlign_, stage2NGAlign_);
            UpdateCacheV(cache2, sum2Round, GetCacheId(i), stage2NGAlign_, stage2NGAlign_);
        }
        inQueDs_.FreeTensor(dsMain);
        inQueDb_.FreeTensor(dbMain);
    }
    if (dxIsRequire_) {
        // 搬出UpdataCache更新最新累加值到GM上
        WaitVToMte3();
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(stage2NGAlign_ * sizeof(float)), 0, 0, 0};
        DataCopyPad(wsSum1PartialGm_[static_cast<int64_t>(curBlockIdx_) * stage2NGAlign_],
                    cache1[resultCacheId * stage2NGAlign_], copyParams);
        DataCopyPad(wsSum2PartialGm_[static_cast<int64_t>(curBlockIdx_) * stage2NGAlign_],
                    cache2[resultCacheId * stage2NGAlign_], copyParams);
    }
}

// 第二阶段：core0从GM搬入[used2][NGAlign]做多核RA reduce得NG
template <typename T, typename U>
__aicore__ inline void GroupNormGradCPerG<T, U>::InitPhase2Buffer()
{
    uint32_t totalBytes = stage2UsedCoreNum_ * stage2NGAlign_ * sizeof(float);
    pipe->InitBuffer(inQueP2_, 1, totalBytes);
    pipe->InitBuffer(p2DstBuf_, stage2NGAlign_ * sizeof(float));
    pipe->InitBuffer(p2TmpBuf_, totalBytes);
}

template <typename T, typename U>
__aicore__ inline void GroupNormGradCPerG<T, U>::Phase2ReduceOne(const GlobalTensor<float>& srcGm,
                                                                 const GlobalTensor<float>& dstGm)
{
    LocalTensor<float> inT = inQueP2_.AllocTensor<float>();
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(stage2UsedCoreNum_ * stage2NGAlign_ * sizeof(float)), 0, 0, 0};
    DataCopyPadExtParams<float> padParams;
    padParams.isPad = false;
    DataCopyPad(inT, srcGm, copyParams, padParams);
    inQueP2_.EnQue(inT);
    inT = inQueP2_.DeQue<float>();
    LocalTensor<float> dstT = p2DstBuf_.Get<float>();
    LocalTensor<uint8_t> tmpT = p2TmpBuf_.Get<uint8_t>();
    uint32_t srcShape[2] = {stage2UsedCoreNum_, stage2NGAlign_};
    AscendC::ReduceSum<float, AscendC::Pattern::Reduce::RA, false>(
        dstT, inT, tmpT, srcShape, false);
    inQueP2_.FreeTensor(inT);
    WaitVToMte3();
    DataCopyExtParams outParams{1, static_cast<uint32_t>(stage2NGAlign_ * sizeof(float)), 0, 0, 0};
    DataCopyPad(dstGm, dstT, outParams);
}

template <typename T, typename U>
__aicore__ inline void GroupNormGradCPerG<T, U>::Stage2Phase2()
{
    InitPhase2Buffer();
    Phase2ReduceOne(wsSum1PartialGm_, wsSum1Gm_);
    Phase2ReduceOne(wsSum2PartialGm_, wsSum2Gm_);
}

template <typename T, typename U>
__aicore__ inline void GroupNormGradCPerG<T, U>::Stage2Process()
{
    // 注：要写分支——dx或dgamma计算才走stage2完整代码，否则跳过
    if (dxIsRequire_ || dgammaIsRequire_) {
        if (curBlockIdx_ < static_cast<int32_t>(stage2UsedCoreNum_)) {
            pipe->Reset();
            InitStage2Buffer();
            Stage2Phase1();
        }
    }
    SyncAll();
    if (dxIsRequire_) {
        if (curBlockIdx_ == 0) {
            pipe->Reset();
            Stage2Phase2();
        }
    }
    SyncAll();
}

// ============================ stage3: 计算dx ============================
template <typename T, typename U>
__aicore__ inline void GroupNormGradCPerG<T, U>::InitStage3Buffer()
{
    uint32_t rowBytes = stage3HwAlign_ * sizeof(T);
    pipe->InitBuffer(inQueDy3_, DOUBLE_BUFFER, stage3Factor_ * rowBytes);
    pipe->InitBuffer(inQueX3_, DOUBLE_BUFFER, stage3Factor_ * rowBytes);
    pipe->InitBuffer(outQueDx_, DOUBLE_BUFFER, stage3Factor_ * rowBytes);
    pipe->InitBuffer(inQueGamma3_, 1, stage3Factor_ * sizeof(U));
    if constexpr (!IsSameType<U, float>::value) {
        pipe->InitBuffer(gammaF32Buf_, stage3Factor_ * sizeof(float));
    }
}

template <typename T, typename U>
__aicore__ inline void GroupNormGradCPerG<T, U>::LoadNgScalars(int64_t ng, float& meanOut, float& rstdOut,
                                                               float& c2Out, float& c3Out)
{
    float meanV;
    float rstdV;
    if constexpr (IsSameType<U, bfloat16_t>::value) {
        meanV = ToFloat(meanGm_.GetValue(ng));
        rstdV = ToFloat(rstdGm_.GetValue(ng));
    } else if constexpr (IsSameType<U, half>::value) {
        meanV = static_cast<float>(meanGm_.GetValue(ng));
        rstdV = static_cast<float>(rstdGm_.GetValue(ng));
    } else {
        meanV = meanGm_.GetValue(ng);
        rstdV = rstdGm_.GetValue(ng);
    }
    float sum1 = wsSum1Gm_.GetValue(ng);
    float sum2 = wsSum2Gm_.GetValue(ng);
    // 参考补括号和0的方案，控制FMA
    float d = static_cast<float>(CPerG_ * HW_);
    float s = 1.0f / d;
    float c2 = (sum2 * meanV + (0.0f - sum1)) * rstdV * rstdV * rstdV * s;
    float c3 = (0.0f - c2) * meanV + (0.0f - sum2 * rstdV * s);
    meanOut = meanV;
    rstdOut = rstdV;
    c2Out = c2;
    c3Out = c3;
}

// dx[r][hw] = dy[r][hw]*gamma[r]*rstd + C2*x[r][hw] + C3（每行一个通道）
template <typename T, typename U>
__aicore__ inline void GroupNormGradCPerG<T, U>::ComputeDxRows(const LocalTensor<T>& dxTensor,
                                                               const LocalTensor<T>& dyTensor,
                                                               const LocalTensor<T>& xTensor,
                                                               const LocalTensor<float>& gammaF32, uint32_t rows,
                                                               uint32_t hw, uint32_t pitch, float rstdScalar,
                                                               float c2, float c3)
{
    __ubuf__ T* ubDx = (__ubuf__ T*)dxTensor.GetPhyAddr();
    __ubuf__ T* ubDy = (__ubuf__ T*)dyTensor.GetPhyAddr();
    __ubuf__ T* ubX = (__ubuf__ T*)xTensor.GetPhyAddr();
    __ubuf__ float* ubGamma = (__ubuf__ float*)gammaF32.GetPhyAddr();
    uint16_t chunkCnt = static_cast<uint16_t>((hw + VecLen_ - 1) / VecLen_);
    __VEC_SCOPE__
    {
        RegTensor<float> vregX;
        RegTensor<float> vregDy;
        RegTensor<float> gammaReg;
        MaskReg pregAll = CreateMask<float, MaskPattern::ALL>();
        for (uint16_t r = 0; r < static_cast<uint16_t>(rows); r++) {
            __ubuf__ T* rowDy = ubDy + r * pitch;
            __ubuf__ T* rowX = ubX + r * pitch;
            __ubuf__ T* rowDx = ubDx + r * pitch;
            LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(gammaReg, ubGamma + r);
            Muls(gammaReg, gammaReg, rstdScalar, pregAll);
            uint32_t sreg = hw;
            for (uint16_t i = 0; i < chunkCnt; i++) {
                MaskReg preg = UpdateMask<float>(sreg);
                LoadOneTensorForDtypeT<T>(rowDy, vregDy, preg, i * VecLen_);
                LoadOneTensorForDtypeT<T>(rowX, vregX, preg, i * VecLen_);
                Muls(vregX, vregX, c2, preg);
                MulAddDst(vregX, vregDy, gammaReg, preg); // vregX = vregDy*gammaReg + vregX
                Adds(vregX, vregX, c3, preg);
                StoreOneTensorForDtypeT<T>(rowDx, vregX, preg, i * VecLen_);
            }
        }
    }
}

template <typename T, typename U>
__aicore__ inline void GroupNormGradCPerG<T, U>::ProcessStage3Tile(int64_t ng, int64_t blkIdx, int64_t curC,
                                                                   float rstdScalar, float c2, float c3)
{
    int64_t n = ng / G_;
    int64_t g = ng % G_;
    int64_t c0 = g * CPerG_ + blkIdx * stage3Factor_;
    int64_t gmBase = (n * C_ + c0) * HW_;
    // 搬入gamma切片并cast到fp32
    LocalTensor<U> gammaU = inQueGamma3_.AllocTensor<U>();
    DataCopyExtParams gammaParams{1, static_cast<uint32_t>(curC * sizeof(U)), 0, 0, 0};
    DataCopyPadExtParams<U> gammaPadParams;
    gammaPadParams.isPad = false;
    DataCopyPad(gammaU, gammaGm_[c0], gammaParams, gammaPadParams);
    inQueGamma3_.EnQue(gammaU);
    gammaU = inQueGamma3_.DeQue<U>();
    LocalTensor<float> gammaF32;
    if constexpr (IsSameType<U, float>::value) {
        gammaF32 = gammaU;
    } else {
        gammaF32 = gammaF32Buf_.Get<float>();
        VFCastT2Float<U>((__ubuf__ float*)gammaF32.GetPhyAddr(), (__ubuf__ U*)gammaU.GetPhyAddr(),
                         static_cast<uint32_t>(curC), VecLen_);
    }
    // 搬入 stage3_factor x HW 的数据(dy和x)
    LocalTensor<T> dyTensor = inQueDy3_.AllocTensor<T>();
    CopyInRowsT(dyTensor, dyGm_[gmBase], static_cast<uint32_t>(curC), static_cast<uint32_t>(HW_), stage3HwAlign_);
    inQueDy3_.EnQue(dyTensor);
    LocalTensor<T> xTensor = inQueX3_.AllocTensor<T>();
    CopyInRowsT(xTensor, xGm_[gmBase], static_cast<uint32_t>(curC), static_cast<uint32_t>(HW_), stage3HwAlign_);
    inQueX3_.EnQue(xTensor);
    dyTensor = inQueDy3_.DeQue<T>();
    xTensor = inQueX3_.DeQue<T>();
    // 按element wise+broadcast计算出dx
    LocalTensor<T> dxTensor = outQueDx_.AllocTensor<T>();
    ComputeDxRows(dxTensor, dyTensor, xTensor, gammaF32, static_cast<uint32_t>(curC), static_cast<uint32_t>(HW_),
                  stage3HwAlign_, rstdScalar, c2, c3);
    inQueDy3_.FreeTensor(dyTensor);
    inQueX3_.FreeTensor(xTensor);
    outQueDx_.EnQue(dxTensor);
    dxTensor = outQueDx_.DeQue<T>();
    // 按行搬出 stage3_factor x HW 到gm
    for (int64_t r = 0; r < curC; r++) {
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(HW_ * sizeof(T)),
                                     static_cast<uint32_t>((stage3HwAlign_ - HW_) * sizeof(T)), 0, 0};
        DataCopyPad(dxGm_[gmBase + r * HW_], dxTensor[r * stage3HwAlign_], copyParams);
    }
    outQueDx_.FreeTensor(dxTensor);
    inQueGamma3_.FreeTensor(gammaU);
}

template <typename T, typename U>
__aicore__ inline void GroupNormGradCPerG<T, U>::Stage3Process()
{
    if (!dxIsRequire_) {
        return;
    }
    if (curBlockIdx_ >= static_cast<int32_t>(stage3UsedCoreNum_)) {
        return;
    }
    pipe->Reset();
    InitStage3Buffer();
    // 先判断自己是不是尾核
    bool isTailCore = (curBlockIdx_ == static_cast<int32_t>(stage3UsedCoreNum_ - 1));
    uint32_t tiles = isTailCore ? stage3TailCore_ : stage3PerCore_;
    int64_t startTile = static_cast<int64_t>(curBlockIdx_) * stage3PerCore_;
    int64_t blocksPerG = (CPerG_ + stage3Factor_ - 1) / stage3Factor_;
    int64_t lastNg = -1;
    float meanScalar = 0.0f;
    float rstdScalar = 0.0f;
    float c2 = 0.0f;
    float c3 = 0.0f;
    for (int64_t t = 0; t < static_cast<int64_t>(tiles); t++) {
        int64_t tile = startTile + t;
        int64_t ng = tile / blocksPerG;
        int64_t blkIdx = tile % blocksPerG;
        int64_t curC = stage3Factor_;
        if (CPerG_ - blkIdx * stage3Factor_ < stage3Factor_) {
            curC = CPerG_ - blkIdx * stage3Factor_;
        }
        // 基于index计算是否G变化，有变化才重新搬运标量并重新计算C2 C3
        if (ng != lastNg) {
            LoadNgScalars(ng, meanScalar, rstdScalar, c2, c3);
            lastNg = ng;
        }
        ProcessStage3Tile(ng, blkIdx, curC, rstdScalar, c2, c3);
    }
}

// ============================ stage4: NC reduce成C（dgamma/dbeta） ============================
template <typename T, typename U>
__aicore__ inline void GroupNormGradCPerG<T, U>::Stage4Process()
{
    if (!dgammaIsRequire_ && !dbetaIsRequire_) {
        return;
    }
    pipe->Reset();
    arReduce_.Init(pipe, &(td_->arReduceCommon), C_);
    if (dgammaIsRequire_) {
        arReduce_.Process(wsDgammaGm_, dgammaGm_);
    }
    if (dbetaIsRequire_) {
        arReduce_.Process(wsDbGm_, dbetaGm_);
    }
}
} // namespace GroupNormGrad
#endif // GROUP_NORM_GRAD_C_PER_G_H
