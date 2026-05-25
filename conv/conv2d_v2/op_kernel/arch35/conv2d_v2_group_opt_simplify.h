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
 * \file conv2d_v2_group_opt_simplify.h
 * \brief
 */

#ifndef CONV2D_V2_GROUP_OPT_SIMPLIFY_H
#define CONV2D_V2_GROUP_OPT_SIMPLIFY_H

#include "kernel_operator.h"

using namespace AscendC;

constexpr uint32_t GN0 = 16;
constexpr uint32_t GM0 = 16;
constexpr uint32_t GK0_FP16 = 16;
constexpr uint32_t BLOCK_BYTES = 32;
constexpr uint8_t G_CV_ENHANCE_MODE = 4;
constexpr uint8_t G_CV_SYNC_ID_MTE3_MTE1 = 0;
constexpr uint8_t G_CV_SYNC_ID_MTE1_MTE3 = 1;
constexpr uint8_t G_NDDMA_LOOP0_INDEX = 0;
constexpr uint8_t G_NDDMA_LOOP1_INDEX = 1;
constexpr uint8_t G_NDDMA_LOOP2_INDEX = 2;
constexpr uint8_t G_NDDMA_DIMS = 3;
constexpr uint16_t G_REG_SIZE = 256;
constexpr uint16_t G_CO0_LOOP_TIMES = 2;

constexpr uint8_t G_MSTEP_OFFSET = 16;
constexpr uint8_t G_POSM_OFFSET = 48;
constexpr uint8_t G_POSK_OFFSET = 32;
constexpr uint8_t G_STRIDEH_OFFSET = 6;
constexpr uint8_t G_KERNELW_OFFSET = 12;
constexpr uint8_t G_KERNELH_OFFSET = 20;
constexpr uint8_t G_KERNELW_HIGHEST_BIT_OFFSET = 36;
constexpr uint8_t G_KERNELH_HIGHEST_BIT_OFFSET = 37;
constexpr uint8_t G_DILATIONW_OFFSET = 28;
constexpr uint8_t G_DILATIONH_OFFSET = 36;
constexpr uint8_t G_CIN_OFFSET = 48;
constexpr uint64_t G_MASK_16 = 0xffff;
constexpr uint64_t G_MASK_8 = 0xff;
constexpr uint64_t G_MASK_6 = 0x3f;
constexpr uint64_t G_NINTH_BIT_MASK = 0x100;

__aicore__ inline uint32_t GCeilDiv(uint32_t a, uint32_t b) { return (a + b - 1) / b; }
__aicore__ inline uint32_t GAlignUp(uint32_t a, uint32_t b) { return GCeilDiv(a, b) * b; }

// Default CONV_CFG for standalone direct-invoke builds (OPT_GROUP + M_MODE)
struct DefaultConvCfg {
    static constexpr int8_t groupType   = 3;   // OPT_GROUP_CONV
    static constexpr int8_t outputOrder = 1;   // M_MODE
    static constexpr int8_t fmapTiling  = 0;   // FULLLOAD_AL1
    static constexpr int8_t weightTiling = 0;  // FULLLOAD_BL1
    static constexpr int8_t l1PingPong  = 3;   // ALL_OPEN
    static constexpr int8_t l0PingPong  = 3;   // ALL_OPEN
    static constexpr int8_t iterOrder   = 0;
    static constexpr int8_t enableSmallChannel = 0;
    static constexpr int8_t weightUbTrans = 0;
    static constexpr int8_t fmapCopyMode = 0;
    static constexpr int8_t innerBatch   = 0;
    static constexpr int8_t disContinuous = 0;
};

template <class CONV_CFG = DefaultConvCfg>
class Conv2dGroupKernel {
    static constexpr uint32_t K0_VAL = GK0_FP16;

public:
    __aicore__ inline Conv2dGroupKernel() : tiling_(nullptr) {}
    __aicore__ inline ~Conv2dGroupKernel() {}
    // Init with global kTiling (direct-invoke mode)
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR filter, GM_ADDR bias, GM_ADDR y);
    // Init with runtime tiling pointer (ops-nn integration)
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR filter, GM_ADDR bias, GM_ADDR y,
                                const Conv2DTilingData* tiling);
    __aicore__ inline const Conv2DTilingData& Tiling() const { return *tiling_; }
    __aicore__ inline void Process();

private:
    __aicore__ inline void SetupGroup(uint32_t g);
    __aicore__ inline void SetIndex();
    __aicore__ inline void TransNCHW2NZ();
    __aicore__ inline void LoadAL1(uint16_t l1BufId, uint32_t mGlobal, uint32_t curMAL1);
    __aicore__ inline void ComputeL0(LocalTensor<half>& al1, LocalTensor<half>& bl1,
                                      uint32_t mGlobal, uint32_t curMAL1,
                                      uint32_t nIter, uint32_t curN, uint32_t kTotal);
    __aicore__ inline void DoLoadAL0(LocalTensor<half>& al1, LocalTensor<half>& al0,
                                      uint32_t posM, uint32_t kOff,
                                      uint32_t mVal, uint32_t mAlign, uint32_t curK);
    __aicore__ inline void DoLoadBL0(LocalTensor<half>& bl0, LocalTensor<half>& bl1,
                                      uint32_t nOff, uint32_t kOff,
                                      uint32_t curN, uint32_t curK);
    __aicore__ inline void DoMmad(LocalTensor<float>& cl0, LocalTensor<half>& al0, LocalTensor<half>& bl0,
                                   uint32_t curM, uint32_t curN, uint32_t curK, bool isFirst, bool useBias);
    __aicore__ inline void DoCopyOut(LocalTensor<float>& cl0, uint32_t mGlobal, uint32_t nStart,
                                      uint32_t curM, uint32_t curN, uint32_t mAligned);

    const Conv2DTilingData* tiling_;  // points to &kTiling (default) or runtime ptr
    bool coreActive_ = false;
    bool isVec0_ = false;
    uint32_t batchIdx_, groupIdx_, mIdxStart_, actualM_, enlargeActual_;
    uint32_t cinAligned_, orgWin_, orgWo_;
    uint64_t fmBatchStride_, outBatchStride_, fmGroupOff_, filterGroupOff_, outGroupOff_, biasGroupOff_;
    uint32_t hiLoadStart_, curHiLoadL1_, padTopL1_, padBottomL1_;
    uint32_t nzBufElems_, kTotal_, kUbSize_;
    uint32_t groupOptIter_;      // current groupOpt iteration index
    uint32_t vecId_;             // 0 for vec0, 1 for vec1 (even for AIC)
    uint16_t l0cPP = 0;

    uint32_t al1HalfSize_;
    uint32_t bl1BaseBytes_;
    uint32_t bl1HalfBytes_;

    uint32_t ubNdOffBytes_;
    uint32_t ubNzOffBytes_;
    uint32_t ubIndexOffBytes_;

    uint32_t biasL1OffBytes_;
    bool enableBias_;

    uint64_t load3dXt_;
    uint64_t load3dXmTmp_;

    GlobalTensor<half> fmapGm_;
    GlobalTensor<half> filterGm_;
    GlobalTensor<half> biasGm_;
    GlobalTensor<half> outputGm_;

    GM_ADDR rawX_;
    GM_ADDR rawFilter_;
    GM_ADDR rawBias_;
    GM_ADDR rawY_;
};

template <class CONV_CFG>
__aicore__ inline void Conv2dGroupKernel<CONV_CFG>::Init(GM_ADDR x, GM_ADDR filter, GM_ADDR bias, GM_ADDR y,
                                               const Conv2DTilingData* tiling)
{
    tiling_ = tiling;
    Init(x, filter, bias, y);
}

template <class CONV_CFG>
__aicore__ inline void Conv2dGroupKernel<CONV_CFG>::Init(GM_ADDR x, GM_ADDR filter, GM_ADDR bias, GM_ADDR y)
{
    const auto& ri = Tiling().convRunInfo;
    const auto& at = Tiling().convApiTiling;
    uint32_t blockIdx;
    if ASCEND_IS_AIV {
        int64_t taskRation = GetTaskRation();
        int64_t rawIdx = GetBlockIdx();
        blockIdx = static_cast<uint32_t>(rawIdx / taskRation);
        isVec0_ = (rawIdx % taskRation == 0);
        vecId_ = static_cast<uint32_t>(rawIdx % taskRation);
    } else {
        blockIdx = GetBlockIdx();
        vecId_ = 0;
    }
    if (blockIdx >= (ri.batchDim * ri.groupDim * ri.nDim * ri.hoDim * ri.woDim)) { coreActive_ = false; return; }

    uint32_t groupTimesHo = ri.groupDim * ri.hoDim;
    batchIdx_ = blockIdx / groupTimesHo;
    uint32_t rem = blockIdx % groupTimesHo;
    uint32_t groupBlockIdx = rem / ri.hoDim;
    groupIdx_ = groupBlockIdx * at.singleCoreGroupOpt;
    uint32_t mDimIdx = rem % ri.hoDim;

    if (batchIdx_ >= ri.batchDim || groupIdx_ >= ri.groupOpt) { coreActive_ = false; return; }

    uint32_t totalM = static_cast<uint32_t>(ri.hout * ri.wout);
    uint32_t maxMPerCore = GAlignUp(GCeilDiv(totalM, ri.hoDim), GM0);
    mIdxStart_ = mDimIdx * maxMPerCore;
    if (mIdxStart_ >= totalM) { coreActive_ = false; return; }
    actualM_ = maxMPerCore;
    if (mIdxStart_ + actualM_ > totalM) actualM_ = totalM - mIdxStart_;

    coreActive_ = true;
    cinAligned_ = GAlignUp(ri.cinOpt, K0_VAL);
    orgWin_ = static_cast<uint32_t>(ri.win);
    orgWo_ = static_cast<uint32_t>(ri.wout);
    rawX_ = x; rawFilter_ = filter; rawBias_ = bias; rawY_ = y;
    groupOptIter_ = 0;

    uint64_t hwIn = static_cast<uint64_t>(ri.hin) * ri.win;
    uint64_t hwOut = static_cast<uint64_t>(ri.hout) * ri.wout;
    fmBatchStride_ = ri.cin * hwIn;
    outBatchStride_ = ri.cout * hwOut;

    uint32_t khkw = ri.kh * ri.kw;
    kUbSize_ = cinAligned_ * khkw;
    kTotal_ = kUbSize_;
    uint32_t K1 = GCeilDiv(kTotal_, K0_VAL);
    uint32_t N1 = GCeilDiv(ri.coutOpt, GN0);
    nzBufElems_ = K1 * N1 * GN0 * K0_VAL;

    // L1 buffers: both AIC and AIV allocate in same order/size for address agreement
    uint32_t hiAL1 = at.aL1SpaceSize / (orgWin_ * cinAligned_ * sizeof(half));
    if (hiAL1 == 0) hiAL1 = 1;
    uint32_t al1Size = hiAL1 * orgWin_ * cinAligned_;
    al1HalfSize_ = al1Size;
    if constexpr (CONV_CFG::l1PingPong == 1 || CONV_CFG::l1PingPong == 3) {
        bl1BaseBytes_ = 2 * al1Size * sizeof(half);
    } else {
        bl1BaseBytes_ = al1Size * sizeof(half);
    }
    bl1HalfBytes_ = nzBufElems_ * sizeof(half);

    // L0 buffers: AIC only — no queue, manual sync
    if ASCEND_IS_AIC {
    }

    // Bias buffer in L1 (placed after BL1 ping-pong area, A1 position)
    // if constexpr (CONV_CFG::l1PingPong == 1 || CONV_CFG::l1PingPong == 3) {
    //     afterBl1 += bl1HalfBytes_;
    // }
    uint32_t afterBl1 = bl1BaseBytes_ + 2 * bl1HalfBytes_;
    biasL1OffBytes_ = GAlignUp(afterBl1, 32);
    enableBias_ = (ri.hasBias != 0);

    // UB buffers: AIV only (vector resources for weight conversion)
    if ASCEND_IS_AIV {
        ubNdOffBytes_ = 0;
        ubNzOffBytes_ = nzBufElems_ * sizeof(half);
        ubIndexOffBytes_ = ubNzOffBytes_ + nzBufElems_ * sizeof(half);
    }
}

template <class CONV_CFG>
__aicore__ inline void Conv2dGroupKernel<CONV_CFG>::SetupGroup(uint32_t g)
{
    const auto& ri = Tiling().convRunInfo;
    const auto& at = Tiling().convApiTiling;
    uint32_t enlargeTail = ri.groups % ri.enlarge;
    enlargeActual_ = (g == ri.groupOpt - 1 && enlargeTail != 0) ? enlargeTail : ri.enlarge;

    uint64_t hwIn = static_cast<uint64_t>(ri.hin) * ri.win;
    uint64_t hwOut = static_cast<uint64_t>(ri.hout) * ri.wout;
    uint32_t khkw = ri.kh * ri.kw;

    fmGroupOff_ = static_cast<uint64_t>(g) * ri.cinOpt * hwIn;
    filterGroupOff_ = static_cast<uint64_t>(g) * ri.enlarge * (ri.cout / ri.groups) * (ri.cin / ri.groups) * khkw;
    outGroupOff_ = static_cast<uint64_t>(g) * ri.coutOpt * hwOut;
    biasGroupOff_ = static_cast<uint64_t>(g) * ri.coutOpt;

    uint32_t compactChunkSize = enlargeActual_ * (ri.cout / ri.groups) * (ri.cin / ri.groups) * khkw;
    filterGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(rawFilter_) + filterGroupOff_, compactChunkSize);
    biasGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(rawBias_) + biasGroupOff_, ri.coutOpt);
}

template <class CONV_CFG>
__aicore__ inline void Conv2dGroupKernel<CONV_CFG>::Process()
{
    const auto& ri = Tiling().convRunInfo;
    const auto& at = Tiling().convApiTiling;
    if (!coreActive_) return;

    uint32_t singleGroupOpt = at.singleCoreGroupOpt;

    if ASCEND_IS_AIV {
        // uint8_t syncBase = vecId_ * 16;
        uint8_t syncBase = 0;
        uint8_t syncMte3Mte1 = syncBase + 0;
        uint8_t syncMte1Mte3 = syncBase + 1;

        for (uint32_t g = 0; g < singleGroupOpt; g++) {
            if (vecId_ != (g % 2)) continue;

            uint32_t curGroup = groupIdx_ + g;
            if (curGroup >= ri.groupOpt) break;
            SetupGroup(curGroup);

            LocalTensor<half> bl1(TPosition::B1, bl1BaseBytes_ + vecId_ * bl1HalfBytes_, nzBufElems_);

            LocalTensor<half> ubNd(TPosition::VECIN, ubNdOffBytes_, nzBufElems_);
            LocalTensor<half> ubNz(TPosition::VECIN, ubNzOffBytes_, nzBufElems_);
            uint32_t khkw = ri.kh * ri.kw;

            Duplicate<half>(ubNd, static_cast<half>(0), nzBufElems_);

            SetFlag<HardEvent::V_MTE2>(static_cast<event_t>(0));
            WaitFlag<HardEvent::V_MTE2>(static_cast<event_t>(0));

            uint64_t srcKSize = (ri.cin / ri.groups) * khkw;
            MultiCopyParams<half, G_NDDMA_DIMS> copyParams;
            copyParams.loopInfo.loopSize[G_NDDMA_LOOP0_INDEX] = static_cast<uint32_t>(srcKSize);
            copyParams.loopInfo.loopSrcStride[G_NDDMA_LOOP0_INDEX] = 1;
            copyParams.loopInfo.loopDstStride[G_NDDMA_LOOP0_INDEX] = 1;
            copyParams.loopInfo.loopSize[G_NDDMA_LOOP1_INDEX] = (ri.cout / ri.groups);
            copyParams.loopInfo.loopSrcStride[G_NDDMA_LOOP1_INDEX] = srcKSize;
            copyParams.loopInfo.loopDstStride[G_NDDMA_LOOP1_INDEX] = kUbSize_;
            copyParams.loopInfo.loopSize[G_NDDMA_LOOP2_INDEX] = enlargeActual_;
            copyParams.loopInfo.loopSrcStride[G_NDDMA_LOOP2_INDEX] = (ri.cout / ri.groups) * srcKSize;
            copyParams.loopInfo.loopDstStride[G_NDDMA_LOOP2_INDEX] = (ri.cout / ri.groups) * kUbSize_ + static_cast<uint32_t>(srcKSize);
            DataCopy<half, G_NDDMA_DIMS, kDefaultMultiCopyConfig>(ubNd, filterGm_[0], copyParams);

            SetFlag<HardEvent::MTE2_V>(static_cast<event_t>(0));
            WaitFlag<HardEvent::MTE2_V>(static_cast<event_t>(0));

            SetFlag<HardEvent::MTE3_V>(static_cast<event_t>(0));
            WaitFlag<HardEvent::MTE3_V>(static_cast<event_t>(0));

            Duplicate<half>(ubNz, static_cast<half>(0), nzBufElems_);
            SetIndex();
            TransNCHW2NZ();

            SetFlag<HardEvent::V_MTE3>(static_cast<event_t>(0));
            WaitFlag<HardEvent::V_MTE3>(static_cast<event_t>(0));

            bool isFirstForThisVec = (g == vecId_);
            if (!isFirstForThisVec) {
                CrossCoreWaitFlag<G_CV_ENHANCE_MODE, PIPE_MTE3>(syncMte1Mte3);
            }

            uint32_t co1Opt = GCeilDiv(ri.coutOpt, GN0);
            DataCopyParams nzCp;
            nzCp.blockCount = static_cast<uint16_t>(kTotal_ / K0_VAL);
            nzCp.blockLen = static_cast<uint16_t>(co1Opt * GN0 * K0_VAL * sizeof(half) / BLOCK_BYTES);
            nzCp.srcStride = 0;
            nzCp.dstStride = 0;
            DataCopy(bl1, ubNz, nzCp);
            CrossCoreSetFlag<G_CV_ENHANCE_MODE, PIPE_MTE3>(syncMte3Mte1);
        }
    }

    if ASCEND_IS_AIC {
        const uint64_t hwIn  = static_cast<uint64_t>(ri.hin) * ri.win;
        const uint64_t hwOut = static_cast<uint64_t>(ri.hout) * ri.wout;
        const uint32_t batchCount = static_cast<uint32_t>(GCeilDiv(ri.batch, ri.batchDim));
        const uint32_t mAL1   = at.hoL1;
        const uint32_t coutOpt = ri.coutOpt;
        const uint32_t cinOpt  = ri.cinOpt;
        const uint32_t nL0    = at.nL0;
        const uint32_t groupOpt = ri.groupOpt;

        SetFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(0));
        SetFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(1));
        SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(6));
        SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(7));
        SetFlag<HardEvent::FIX_M>(static_cast<event_t>(0));
        SetFlag<HardEvent::FIX_M>(static_cast<event_t>(1));
        // SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(2));
        if (enableBias_) {
            SetFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(2));
            SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(3));
        }

        uint16_t al1PP = 0;
        for (uint32_t g = 0; g < singleGroupOpt; g++) {
            uint32_t curGroup = groupIdx_ + g;
            if (curGroup >= groupOpt) break;
            SetupGroup(curGroup);

            // // Load bias from GM (FP16) to L1 once per group
            // if (enableBias_) {
            //     LocalTensor<half> biasL1(TPosition::A1, biasL1OffBytes_, ri.coutOpt);
            //     DataCopy(biasL1, biasGm_[0], ri.coutOpt);
            // }


            uint8_t aicSyncBase = (g % 2) * 16;

            LocalTensor<half> bl1(TPosition::B1, bl1BaseBytes_ + (g % 2) * bl1HalfBytes_, nzBufElems_);

            CrossCoreWaitFlag<G_CV_ENHANCE_MODE, PIPE_MTE1>(aicSyncBase);

            for (uint32_t bIter = 0; bIter < batchCount; bIter++) {
                uint32_t realBatch = batchIdx_ * batchCount + bIter;
                if (realBatch >= ri.batch) break;
                uint64_t fmBase = static_cast<uint64_t>(realBatch) * fmBatchStride_ + fmGroupOff_;
                uint64_t outBase = static_cast<uint64_t>(realBatch) * outBatchStride_ + outGroupOff_;
                fmapGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(rawX_) + fmBase, cinOpt * hwIn);
                outputGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(rawY_) + outBase, coutOpt * hwOut);

                for (uint32_t mAL1Iter = 0; mAL1Iter < actualM_; mAL1Iter += mAL1) {
                    uint32_t curMAL1 = mAL1;
                    if (mAL1Iter + curMAL1 > actualM_) curMAL1 = actualM_ - mAL1Iter;
                    uint32_t mGlobal = mIdxStart_ + mAL1Iter;
                    uint16_t l1BufId = al1PP & 1;

                    WaitFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(l1BufId));
                    LoadAL1(l1BufId, mGlobal, curMAL1);
                    WaitFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(l1BufId));

                    LocalTensor<half> al1(TPosition::A1, l1BufId * al1HalfSize_ * sizeof(half), al1HalfSize_);
                    ComputeL0(al1, bl1, mGlobal, curMAL1, 0, coutOpt, kTotal_);
                    SetFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(l1BufId));
                    if constexpr (CONV_CFG::l1PingPong == 1 || CONV_CFG::l1PingPong == 3) {
                        al1PP++;
                    }
                }
            }

            bool isLastGroup = (g >= singleGroupOpt - 2) || (groupIdx_ + g + 1 >= groupOpt);
            if (!isLastGroup) {
                CrossCoreSetFlag<G_CV_ENHANCE_MODE, PIPE_MTE1>(aicSyncBase + 1);
            }
        }

        WaitFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(0));
        WaitFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(1));
        WaitFlag<HardEvent::M_MTE1>(static_cast<event_t>(6));
        WaitFlag<HardEvent::M_MTE1>(static_cast<event_t>(7));
        WaitFlag<HardEvent::FIX_M>(static_cast<event_t>(0));
        WaitFlag<HardEvent::FIX_M>(static_cast<event_t>(1));
        // WaitFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(2));
        // WaitFlag<HardEvent::MTE1_M>(static_cast<event_t>(3));
        if (enableBias_) {
            WaitFlag<HardEvent::M_MTE1>(static_cast<event_t>(3));// bias
        }
    }
}

template <class CONV_CFG>
__aicore__ inline void Conv2dGroupKernel<CONV_CFG>::SetIndex()
{
    const auto& ri = Tiling().convRunInfo;
    const auto& at = Tiling().convApiTiling;
    LocalTensor<uint16_t> indexTensor(TPosition::VECIN, ubIndexOffBytes_, G_REG_SIZE / sizeof(uint16_t));
    uint32_t khkw = ri.kh * ri.kw;
    uint16_t curValue = 0;
    for (uint8_t idx = 0; idx < K0_VAL; ++idx) {
        indexTensor.SetValue(idx, curValue);
        curValue += static_cast<uint16_t>(khkw);
    }

    SetFlag<HardEvent::S_V>(static_cast<event_t>(0));
    WaitFlag<HardEvent::S_V>(static_cast<event_t>(0));

    __local_mem__ uint16_t *indexAddr = (__local_mem__ uint16_t *)indexTensor.GetPhyAddr();
    uint16_t repeatTimes = static_cast<uint16_t>(G_REG_SIZE / sizeof(uint16_t) / K0_VAL - 1);
    uint8_t dstOffset = K0_VAL;
    uint8_t elesPerRepeat = K0_VAL;
    uint32_t maskL = K0_VAL;
    uint16_t nStride = static_cast<uint16_t>(kUbSize_);

    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<uint16_t> indexReg;
        MicroAPI::MaskReg maskReg = MicroAPI::UpdateMask<uint16_t>(maskL);
        MicroAPI::DataCopy<uint16_t>(indexReg, indexAddr);

        for (uint16_t repeat = 0; repeat < repeatTimes; ++repeat) {
            MicroAPI::Adds<uint16_t, uint16_t>(indexReg, indexReg, nStride, maskReg);
            MicroAPI::DataCopy<uint16_t>(indexAddr + dstOffset, indexReg, maskReg);
            dstOffset += elesPerRepeat;
        }
    }
}

template <class CONV_CFG>
__aicore__ inline void Conv2dGroupKernel<CONV_CFG>::TransNCHW2NZ()
{
    const auto& ri = Tiling().convRunInfo;
    const auto& at = Tiling().convApiTiling;
    LocalTensor<half> ndTensor(TPosition::VECIN, ubNdOffBytes_, nzBufElems_);
    LocalTensor<uint16_t> indexTensor(TPosition::VECIN, ubIndexOffBytes_, G_REG_SIZE / sizeof(uint16_t));

    uint32_t khkw = ri.kh * ri.kw;
    uint32_t co1Opt = GCeilDiv(ri.coutOpt, GN0);
    uint32_t coOptAlign = co1Opt * GN0;
    uint16_t coPerReg = GN0 / G_CO0_LOOP_TIMES;
    uint16_t ciLoopTimes = GCeilDiv(cinAligned_, K0_VAL);
    uint16_t coLoopTimes = co1Opt * G_CO0_LOOP_TIMES;
    uint16_t khkwLoopTimes = khkw;
    uint32_t srcCiStride = khkw * K0_VAL;
    uint32_t srcCoStride = coPerReg * kUbSize_;
    uint32_t dstCiStride = khkw * K0_VAL * coOptAlign;
    uint32_t dstKhKwStride = K0_VAL * coOptAlign;
    uint32_t dstCoStride = coPerReg * K0_VAL;

    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<half> gatherReg;
        MicroAPI::RegTensor<uint16_t> indexReg;
        MicroAPI::MaskReg gatherMaskReg = MicroAPI::CreateMask<half, MicroAPI::MaskPattern::ALL>();
        MicroAPI::MaskReg vstsMaskReg = MicroAPI::CreateMask<half, MicroAPI::MaskPattern::ALL>();

        __local_mem__ half *srcAddr = (__local_mem__ half *)ndTensor.GetPhyAddr();
        LocalTensor<half> nzTmp(TPosition::VECIN, ubNzOffBytes_, nzBufElems_);
        __local_mem__ half *dstAddr = (__local_mem__ half *)nzTmp.GetPhyAddr();
        __local_mem__ uint16_t *indexAddr = (__local_mem__ uint16_t *)indexTensor.GetPhyAddr();

        MicroAPI::DataCopy<uint16_t>(indexReg, indexAddr);

        for (uint16_t ci1OptIndex = 0; ci1OptIndex < ciLoopTimes; ++ci1OptIndex) {
            for (uint16_t khkwIndex = 0; khkwIndex < khkwLoopTimes; ++khkwIndex) {
                for (uint16_t coOptIndex = 0; coOptIndex < coLoopTimes; ++coOptIndex) {
                    uint32_t srcOffset = ci1OptIndex * srcCiStride + khkwIndex + coOptIndex * srcCoStride;
                    uint32_t dstOffset = ci1OptIndex * dstCiStride + khkwIndex * dstKhKwStride +
                                         coOptIndex * dstCoStride;

                    MicroAPI::DataCopyGather<half, half, uint16_t>(
                        gatherReg, srcAddr + srcOffset, indexReg, gatherMaskReg);

                    MicroAPI::DataCopy<half>(
                        dstAddr + dstOffset, (MicroAPI::RegTensor<half> &)gatherReg, vstsMaskReg);
                }
            }
        }
    }
}

template <class CONV_CFG>
__aicore__ inline void Conv2dGroupKernel<CONV_CFG>::LoadAL1(uint16_t l1BufId, uint32_t mGlobal, uint32_t curMAL1)
{
    const auto& ri = Tiling().convRunInfo;
    const auto& at = Tiling().convApiTiling;
    uint32_t hoStart = mGlobal / orgWo_;
    uint32_t hoEnd = (mGlobal + curMAL1 - 1) / orgWo_;
    uint32_t hiStart = hoStart * ri.strideH;
    uint32_t hiEnd = hoEnd * ri.strideH + ri.dilationH * (ri.kh - 1);
    uint32_t hiTotal = hiEnd - hiStart + 1;
    padTopL1_ = 0; padBottomL1_ = 0; curHiLoadL1_ = hiTotal;
    if (hiStart < at.padTop) { padTopL1_ = at.padTop - hiStart; curHiLoadL1_ -= padTopL1_; hiLoadStart_ = 0; }
    else { hiLoadStart_ = hiStart - at.padTop; }
    uint32_t hinVal = static_cast<uint32_t>(ri.hin);
    if (hiEnd >= hinVal + at.padTop) { padBottomL1_ = hiEnd - (hinVal + at.padTop) + 1; curHiLoadL1_ -= padBottomL1_; }

    LocalTensor<half> al1Dst(TPosition::A1, l1BufId * al1HalfSize_ * sizeof(half), al1HalfSize_);
    Dn2NzParams p;
    p.dnNum = 1;
    p.nValue = curHiLoadL1_ * orgWin_;
    p.dValue = ri.cinOpt;
    p.srcDnMatrixStride = 0;
    p.srcDValue = static_cast<uint32_t>(ri.hin * ri.win);
    p.dstNzC0Stride = curHiLoadL1_ * orgWin_;
    p.dstNzNStride = 1;
    p.dstNzMatrixStride = 0;
    uint64_t gmOff = static_cast<uint64_t>(hiLoadStart_) * ri.win;
    DataCopy(al1Dst, fmapGm_[gmOff], p);
    SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(l1BufId));

    // Set FMatrix and Padding for Load3D (once per AL1 load)
    uint8_t padList[4] = {(uint8_t)at.padLeft, (uint8_t)at.padRight, (uint8_t)padTopL1_, 255};
    Load3DSetFMatrixCal(curHiLoadL1_, orgWin_, padList);
    Load3DSetPaddingCal(0);

    // Cache xt_ (constant part of Load3D config1)
    load3dXt_ = ((static_cast<uint64_t>(ri.strideW) & G_MASK_6) << 0) |
                ((static_cast<uint64_t>(ri.kw) & G_MASK_8) << G_KERNELW_OFFSET) |
                ((static_cast<uint64_t>(ri.kh) & G_MASK_8) << G_KERNELH_OFFSET) |
                ((static_cast<uint64_t>(ri.strideH) & G_MASK_6) << G_STRIDEH_OFFSET) |
                ((static_cast<uint64_t>(ri.kw) & G_NINTH_BIT_MASK) << G_KERNELW_HIGHEST_BIT_OFFSET) |
                ((static_cast<uint64_t>(ri.kh) & G_NINTH_BIT_MASK) << G_KERNELH_HIGHEST_BIT_OFFSET) |
                ((static_cast<uint64_t>(ri.dilationW) & G_MASK_8) << G_DILATIONW_OFFSET) |
                ((static_cast<uint64_t>(ri.dilationH) & G_MASK_8) << G_DILATIONH_OFFSET) |
                ((static_cast<uint64_t>(cinAligned_) & G_MASK_16) << G_CIN_OFFSET);
}

template <class CONV_CFG>
__aicore__ inline void Conv2dGroupKernel<CONV_CFG>::ComputeL0(
    LocalTensor<half>& al1, LocalTensor<half>& bl1, uint32_t mGlobal, uint32_t curMAL1,
    uint32_t nIter, uint32_t curN, uint32_t kTotal)
{
    const auto& ri = Tiling().convRunInfo;
    const auto& at = Tiling().convApiTiling;
    const uint32_t mL0   = at.hoL0;
    const uint32_t kL0   = at.kL0;
    const uint32_t nL0   = at.nL0;
    const uint32_t dilH  = ri.dilationH;
    const uint32_t dilW  = ri.dilationW;
    const uint32_t strH  = ri.strideH;
    const uint32_t strW  = ri.strideW;

    const uint32_t dilatedKH = (ri.kh - 1) * dilH + 1;
    const uint32_t dilatedKW = (ri.kw - 1) * dilW + 1;
    const uint32_t virtualH = padTopL1_ + curHiLoadL1_ + padBottomL1_;
    const uint32_t virtualW = at.padLeft + orgWin_ + at.padRight;
    const uint32_t hoLocal = (virtualH >= dilatedKH) ? (virtualH - dilatedKH) / strH + 1 : 0;
    const uint32_t woLocal = (virtualW >= dilatedKW) ? (virtualW - dilatedKW) / strW + 1 : 0;
    const uint32_t maxLocalM = hoLocal * woLocal;

    uint16_t pingPongFlag = 0;
    constexpr uint32_t L0C_HALF = 131072;

    // Load bias: GM→L1 (MTE2) + L1→C2 (MTE1), with sync
    if (enableBias_) {
        constexpr uint32_t BT_SIZE = 64;
        uint32_t btElemNum = GAlignUp(curN * sizeof(float), BT_SIZE) / sizeof(float);

        // GM→L1: MTE2 writes bias to L1
        LocalTensor<half> biasL1(TPosition::A1, biasL1OffBytes_, ri.coutOpt);
        WaitFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(2));
        DataCopy(biasL1, biasGm_[0], ri.coutOpt);
        SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(2));
        WaitFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(2));

        // L1→C2: MTE1 reads L1, writes biasTable
        WaitFlag<HardEvent::M_MTE1>(static_cast<event_t>(3));
        LocalTensor<float> biasBT(TPosition::C2, 0, btElemNum);
        uint32_t blkCnt = (curN * sizeof(half) + 31) / 32;
        DataCopyParams cp(1, blkCnt, 0, 0);
        DataCopy(biasBT, biasL1[nIter], cp);
        SetFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(2));
        SetFlag<HardEvent::MTE1_M>(static_cast<event_t>(3));
        WaitFlag<HardEvent::MTE1_M>(static_cast<event_t>(3));
    }

    for (uint32_t mL0It = 0; mL0It < curMAL1; mL0It += mL0) {
        uint32_t curML0 = mL0;
        if (mL0It + curML0 > curMAL1) curML0 = curMAL1 - mL0It;
        uint32_t curML0Align = GAlignUp(curML0, GM0);
        uint32_t mL0Pos = mL0It + (mGlobal % orgWo_);
        uint32_t safeMAlign = curML0Align;
        if (mL0Pos + safeMAlign > maxLocalM && maxLocalM > mL0Pos) {
            safeMAlign = GAlignUp(maxLocalM - mL0Pos, GM0);
            if (safeMAlign < GM0) safeMAlign = GM0;
        }
        uint32_t loadMValue = safeMAlign;
        if (mL0Pos + safeMAlign > maxLocalM && maxLocalM > mL0Pos) {
            loadMValue = maxLocalM - mL0Pos;
        }

        // Set Load3D repeat register (once per mL0 block)
        LoadDataRepeatParamWithStride repeatParams = {0, 1, 0, static_cast<uint16_t>(safeMAlign / GM0)};
        SetLoadDataRepeatWithStride(repeatParams);
        // Cache xmTmp (mStep + posM)
        load3dXmTmp_ = ((static_cast<uint64_t>(loadMValue) & G_MASK_16) << G_MSTEP_OFFSET) |
                        ((static_cast<uint64_t>(mL0Pos) & G_MASK_16) << G_POSM_OFFSET);

        for (uint32_t nL0It = 0; nL0It < curN; nL0It += nL0) {
            uint32_t curNL0 = nL0;
            if (nL0It + curNL0 > curN) curNL0 = curN - nL0It;

            uint16_t cl0BufId = l0cPP & 1;
            WaitFlag<HardEvent::FIX_M>(static_cast<event_t>(cl0BufId));
            LocalTensor<float> cl0(TPosition::CO1, cl0BufId * L0C_HALF, L0C_HALF / sizeof(float));

            for (uint32_t kIt = 0; kIt < kTotal; kIt += kL0) {
                uint32_t curK = kL0;
                if (kIt + curK > kTotal) curK = kTotal - kIt;

                constexpr uint32_t L0A_HALF = 32768;
                constexpr uint32_t L0B_HALF = 32768;
                LocalTensor<half> al0(TPosition::A2, pingPongFlag * L0A_HALF, L0A_HALF / sizeof(half));
                LocalTensor<half> bl0(TPosition::B2, pingPongFlag * L0B_HALF, L0B_HALF / sizeof(half));

                uint16_t mte1Flag = pingPongFlag + 6;
                WaitFlag<HardEvent::M_MTE1>(static_cast<event_t>(mte1Flag));

                DoLoadAL0(al1, al0, mL0Pos, kIt, loadMValue, safeMAlign, curK);
                DoLoadBL0(bl0, bl1, nL0It, kIt, curNL0, curK);

                SetFlag<HardEvent::MTE1_M>(static_cast<event_t>(mte1Flag));
                WaitFlag<HardEvent::MTE1_M>(static_cast<event_t>(mte1Flag));

                bool isFirstK = (kIt == 0);
                bool useBias = isFirstK && enableBias_;
                DoMmad(cl0, al0, bl0, safeMAlign, curNL0, curK, isFirstK, useBias);

                SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(mte1Flag));
                pingPongFlag ^= 1;
            }

            SetFlag<HardEvent::M_FIX>(static_cast<event_t>(cl0BufId));
            WaitFlag<HardEvent::M_FIX>(static_cast<event_t>(cl0BufId));
            DoCopyOut(cl0, mGlobal + mL0It, nIter + nL0It, curML0, curNL0, safeMAlign);
            SetFlag<HardEvent::FIX_M>(static_cast<event_t>(cl0BufId));
            l0cPP++;
        }
    }
    if (enableBias_) {
        SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(3));// bias
    }
}

template <class CONV_CFG>
__aicore__ inline void Conv2dGroupKernel<CONV_CFG>::DoLoadAL0(
    LocalTensor<half>& al1, LocalTensor<half>& al0, uint32_t posM, uint32_t kOff,
    uint32_t mVal, uint32_t mAlign, uint32_t curK)
{
    const auto& ri = Tiling().convRunInfo;
    const auto& at = Tiling().convApiTiling;
    uint64_t posK = kOff;
    uint64_t xm = static_cast<uint64_t>(curK) | (posK << G_POSK_OFFSET) | load3dXmTmp_;
    Load3DBitModeParam param;
    param.SetConfig0(xm);
    param.SetConfig1(load3dXt_);
    LoadData<TPosition::A2, TPosition::A1, half>(al0, al1, param);
}

template <class CONV_CFG>
__aicore__ inline void Conv2dGroupKernel<CONV_CFG>::DoLoadBL0(
    LocalTensor<half>& bl0, LocalTensor<half>& bl1,
    uint32_t nOff, uint32_t kOff, uint32_t curN, uint32_t curK)
{
    const auto& ri = Tiling().convRunInfo;
    const auto& at = Tiling().convApiTiling;
    uint32_t kStep = GCeilDiv(curK, K0_VAL);
    uint32_t mStep = GCeilDiv(curN, GN0);
    Load2DBitModeParam param;
    param.SetMStartPosition(nOff / GN0);
    param.SetKStartPosition(kOff / K0_VAL);
    param.SetMStep(static_cast<uint16_t>(mStep));
    param.SetKStep(static_cast<uint16_t>(kStep));
    param.SetSrcStride(static_cast<int32_t>(GCeilDiv(ri.coutOpt, GN0)));
    param.SetDstStride(static_cast<uint16_t>(mStep));
    param.SetIfTranspose(false);
    LoadData<TPosition::B2, TPosition::B1, half>(bl0, bl1, param);
}

template <class CONV_CFG>
__aicore__ inline void Conv2dGroupKernel<CONV_CFG>::DoMmad(
    LocalTensor<float>& cl0, LocalTensor<half>& al0, LocalTensor<half>& bl0,
    uint32_t curM, uint32_t curN, uint32_t curK, bool isFirst, bool useBias)
{
    const auto& ri = Tiling().convRunInfo;
    const auto& at = Tiling().convApiTiling;
    MmadParams mp; mp.m = curM; mp.n = curN; mp.k = curK;
    mp.cmatrixInitVal = isFirst && !useBias;
    mp.cmatrixSource  = isFirst && useBias;
    mp.unitFlag = false;
    Mmad(cl0, al0, bl0, mp);
}

template <class CONV_CFG>
__aicore__ inline void Conv2dGroupKernel<CONV_CFG>::DoCopyOut(
    LocalTensor<float>& cl0, uint32_t mGlobal, uint32_t nStart,
    uint32_t curM, uint32_t curN, uint32_t mAligned)
{
    const auto& ri = Tiling().convRunInfo;
    const auto& at = Tiling().convApiTiling;
    uint64_t hwOut = static_cast<uint64_t>(ri.hout) * ri.wout;
    uint64_t outOff = static_cast<uint64_t>(nStart) * hwOut + mGlobal;
    FixpipeParamsC310<CO2Layout::COLUMN_MAJOR> fp;
    fp.nSize = curN; fp.mSize = curM; fp.srcStride = mAligned;
    fp.dstStride = static_cast<uint32_t>(hwOut);
    fp.quantPre = QuantMode_t::F322F16; fp.deqScalar = 1065353216UL; fp.reluEn = false;
    fp.params.dnNum = 1; fp.params.srcNzMatrixStride = curN * curM / GN0; fp.params.dstDnMatrixStride = hwOut; fp.params.srcNzC0Stride = 1;
    Fixpipe<half, float, CFG_COLUMN_MAJOR>(outputGm_[outOff], cl0, fp);
}

#endif