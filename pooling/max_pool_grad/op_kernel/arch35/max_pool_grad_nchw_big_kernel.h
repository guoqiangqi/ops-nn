/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MAX_POOL_GRAD_BIG_KERNEL_H_
#define MAX_POOL_GRAD_BIG_KERNEL_H_

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "max_pool_grad_struct.h"
#include "../inc/platform.h"
#include "max_pool_grad_nchw_backward_base.h"
#include "../pool_3d_common/arch35/pool_big_kernel_utils.h"
#include "../../max_pool_with_argmax_v3/arch35/max_pool_with_argmax_v3_base.h"

namespace MaxPoolGradNCHWBigKernelNameSpace {
using namespace AscendC;
using MaxPoolGradNCHWTilingCommonData =
    MaxPoolGradWithArgmaxNHWCNameSpace::MaxPoolGradWithArgmaxNCHWTilingCommonData;
using PoolBigKernelUtils::CalcRealIndex;
using PoolBigKernelUtils::DuplicateNegInf;
using PoolBigKernelUtils::LoadOneElement;
using PoolBigKernelUtils::LoadOneTensor;
using PoolBigKernelUtils::ReduceMaxWithIndex;
using PoolBigKernelUtils::StoreOneElement;

constexpr uint32_t FLOAT32_NEG_INF = 0xFF800000;
constexpr int32_t BK_BUFFER_NUM = 2;
constexpr int32_t MAX_KERNEL_COUNT = 512;
constexpr int32_t MERGE_BUF_ALIGN = 32;
constexpr int32_t DBG_MAX_TIE_POS = 16;

template <typename T1, typename T2, typename T3, const uint32_t IS_CHECK_RANGE>
class MaxPoolGradNCHWBigKernel
    : public MaxPoolGradNCHWBackwardBaseNameSpace::MaxPoolGradNCHWBackwardBase<T1, T2, T3, IS_CHECK_RANGE> {
    using Base = MaxPoolGradNCHWBackwardBaseNameSpace::MaxPoolGradNCHWBackwardBase<T1, T2, T3, IS_CHECK_RANGE>;

public:
    __aicore__ inline MaxPoolGradNCHWBigKernel()
    {}

    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR origY, GM_ADDR grad, GM_ADDR y, TPipe& pipeIn,
        const MaxPoolGradNCHWTilingCommonData& tilingData)
    {
        Base::ParseTilingData(tilingData);
        Base::blockIdx_ = GetBlockIdx();
        if (Base::blockIdx_ >= Base::usedCoreNum_) {
            return;
        }
        Base::curCoreProcessNum_ =
            (Base::blockIdx_ + 1 == Base::usedCoreNum_) ? Base::tailCoreProcessNum_ : Base::normalCoreProcessNum_;

        xGm_.SetGlobalBuffer((__gm__ T1*)x);
        origYGm_.SetGlobalBuffer((__gm__ T1*)origY); // 当前仅保留接口，不参与 argmax 编码
        Base::gradGm_.SetGlobalBuffer((__gm__ T1*)grad);
        Base::yGm_.SetGlobalBuffer((__gm__ T1*)y);

        inHW_ = Base::hOutput_ * Base::wOutput_;
        int64_t fullKernelCount = Base::kernelH_ * Base::kernelW_;
        maxCount_ = fullKernelCount > MAX_KERNEL_COUNT ? MAX_KERNEL_COUNT : fullKernelCount;

        pipeIn.InitBuffer(inputQue_, BK_BUFFER_NUM, maxCount_ * sizeof(T1));
        pipeIn.InitBuffer(maxValBuf_, MERGE_BUF_ALIGN);
        pipeIn.InitBuffer(outputCalcBuf_, Base::outputBufferSize_);
        pipeIn.InitBuffer(Base::argmaxBuf_, Base::argmaxBufferSize_);
        pipeIn.InitBuffer(Base::outputQue_, BK_BUFFER_NUM, Base::outputBufferSize_);
        pipeIn.InitBuffer(Base::gradQue_, BK_BUFFER_NUM, Base::gradBufferSize_);
        pipeIn.InitBuffer(Base::helpBuf_, HELP_BUFFER);

        if (Base::blockIdx_ == 0) {
            AscendC::printf(
                "[DBG][Init] blockIdx=%ld usedCoreNum=%ld curCoreProcessNum=%ld "
                "hOutput=%ld wOutput=%ld kernelH=%ld kernelW=%ld strideH=%ld strideW=%ld "
                "padH=%ld padW=%ld highAxisInner=%ld hOutputInner=%ld wOutputInner=%ld "
                "argmaxBufferSize=%ld gradBufferSize=%ld outputBufferSize=%ld maxCount=%ld "
                "sizeof(T1)=%ld sizeof(T2)=%ld sizeof(T3)=%ld\n",
                (long)Base::blockIdx_,
                (long)Base::usedCoreNum_,
                (long)Base::curCoreProcessNum_,
                (long)Base::hOutput_,
                (long)Base::wOutput_,
                (long)Base::kernelH_,
                (long)Base::kernelW_,
                (long)Base::strideH_,
                (long)Base::strideW_,
                (long)Base::padH_,
                (long)Base::padW_,
                (long)Base::highAxisInner_,
                (long)Base::hOutputInner_,
                (long)Base::wOutputInner_,
                (long)Base::argmaxBufferSize_,
                (long)Base::gradBufferSize_,
                (long)Base::outputBufferSize_,
                (long)maxCount_,
                (long)sizeof(T1),
                (long)sizeof(T2),
                (long)sizeof(T3));
            AscendC::printf(
                "[DBG][InitInputAddr] x=%p origY=%p grad=%p y=%p\n",
                (__gm__ T1*)x,
                (__gm__ T1*)origY,
                (__gm__ T1*)grad,
                (__gm__ T1*)y);

            LocalTensor<T1> dbgGradLocal = Base::helpBuf_.template Get<T1>();
            DataCopyPadExtParams<T1> dbgPadExtParams = {false, 0, 0, 0};
            DataCopyExtParams dbgExtParams = {1, static_cast<uint32_t>(16 * sizeof(T1)), 0, 0, 0};
            DataCopyPad(dbgGradLocal, Base::gradGm_[0], dbgExtParams, dbgPadExtParams);
            SyncAll();

            __local_mem__ T1* dbgGradAddr = (__local_mem__ T1*)dbgGradLocal.GetPhyAddr();
            for (int64_t i = 0; i < 16; i++) {
                if constexpr (sizeof(T1) == 2) {
                    uint16_t raw = ((__local_mem__ uint16_t*)dbgGradAddr)[i];
                    AscendC::printf(
                        "[DBG][InitGradGmToUb] i=%ld raw=0x%x val=%f\n",
                        (long)i,
                        (unsigned int)raw,
                        (float)dbgGradAddr[i]);
                } else {
                    uint32_t raw = ((__local_mem__ uint32_t*)dbgGradAddr)[i];
                    AscendC::printf(
                        "[DBG][InitGradGmToUb] i=%ld raw=0x%x val=%f\n",
                        (long)i,
                        (unsigned int)raw,
                        (float)dbgGradAddr[i]);
                }
            }
        }
    }

    __aicore__ inline void Process()
    {
        if (Base::blockIdx_ >= Base::usedCoreNum_) {
            return;
        }

        for (int64_t loopNum = 0; loopNum < Base::curCoreProcessNum_; loopNum++) {
            dbgLoopNum_ = loopNum;
            Base::ScalarCompute(loopNum);

            if (NeedDebugBase()) {
                AscendC::printf(
                    "[DBG][ScalarCompute] blockIdx=%ld loop=%ld "
                    "highAxisIndex=%ld highAxisActual=%ld "
                    "hArgmaxActualStart=%ld wArgmaxActualStart=%ld "
                    "hArgmaxActual=%ld wArgmaxActual=%ld wArgmaxAligned=%ld "
                    "hOutputActual=%ld wOutputActual=%ld wOutputAligned=%ld\n",
                    (long)Base::blockIdx_,
                    (long)dbgLoopNum_,
                    (long)Base::highAxisIndex_,
                    (long)Base::highAxisActual_,
                    (long)Base::hArgmaxActualStart_,
                    (long)Base::wArgmaxActualStart_,
                    (long)Base::hArgmaxActual_,
                    (long)Base::wArgmaxActual_,
                    (long)Base::wArgmaxAligned_,
                    (long)Base::hOutputActual_,
                    (long)Base::wOutputActual_,
                    (long)Base::wOutputAligned_);
            }

            if (Base::hArgmaxActual_ <= 0 || Base::wArgmaxActual_ <= 0) {
                if (NeedDebugBase()) {
                    AscendC::printf(
                        "[DBG][ProcessNoArgmaxBlock] blockIdx=%ld loop=%ld hArgmaxActual=%ld wArgmaxActual=%ld\n",
                        (long)Base::blockIdx_,
                        (long)dbgLoopNum_,
                        (long)Base::hArgmaxActual_,
                        (long)Base::wArgmaxActual_);
                }
                Base::ProcessNoArgmaxBlock();
                continue;
            }

            ForwardComputeTile();
            Base::CopyInGrad();
            BackwardScatter();
            Base::CopyOut();
        }
    }

private:
    TQue<QuePosition::VECIN, BK_BUFFER_NUM> inputQue_;
    TBuf<TPosition::VECCALC> maxValBuf_;
    TBuf<QuePosition::VECCALC> outputCalcBuf_;
    GlobalTensor<T1> xGm_;
    GlobalTensor<T1> origYGm_;
    int64_t inHW_ = 1;
    int64_t maxCount_ = 1;
    int64_t dbgLoopNum_ = -1;

    __aicore__ inline bool NeedDebugBase() const
    {
        return false;
    }

    __aicore__ inline bool NeedDebugSummaryWindow(int64_t highIdx, int64_t hIdx, int64_t wIdx) const
    {
        return NeedDebugBase() && highIdx == 0 && hIdx < 2 && wIdx < 4;
    }

    __aicore__ inline bool NeedDebugFullMatrixWindow(int64_t highIdx, int64_t hIdx, int64_t wIdx) const
    {
        return NeedDebugBase() && highIdx == 0 && hIdx == 0 && wIdx == 0;
    }

    __aicore__ inline int64_t MinI64(int64_t a, int64_t b) const
    {
        return (a < b) ? a : b;
    }

    template <bool SPLITKW>
    __aicore__ inline int64_t CalcDebugAbsIndex(int64_t localIdx, int64_t curKw, int64_t curOriginIndex) const
    {
        if (localIdx < 0) {
            return -1;
        }
        if constexpr (SPLITKW) {
            return curOriginIndex + localIdx;
        } else {
            return curOriginIndex + (localIdx / curKw) * Base::wOutput_ + (localIdx % curKw);
        }
    }

    __aicore__ inline void DecodeStoredAbsIndex(
        int64_t storedAbsIdx, int64_t curOriginIndex, int64_t curKw,
        int64_t& absH, int64_t& absW,
        int64_t& relHFromAbs, int64_t& relWFromAbs,
        int64_t& localIdxFromAbs) const
    {
        if (storedAbsIdx < 0) {
            absH = -1;
            absW = -1;
            relHFromAbs = -1;
            relWFromAbs = -1;
            localIdxFromAbs = -1;
            return;
        }

        absH = storedAbsIdx / Base::wOutput_;
        absW = storedAbsIdx % Base::wOutput_;

        int64_t delta = storedAbsIdx - curOriginIndex;
        relHFromAbs = delta / Base::wOutput_;
        relWFromAbs = delta % Base::wOutput_;

        if (relHFromAbs < 0 || relWFromAbs < 0 || relWFromAbs >= curKw) {
            localIdxFromAbs = -1;
            return;
        }
        localIdxFromAbs = relHFromAbs * curKw + relWFromAbs;
    }

    __aicore__ inline void DumpArgmaxTileSummary(int64_t highIdx)
    {
        if (!NeedDebugBase() || highIdx != 0) {
            return;
        }

        LocalTensor<T2> argmaxLocal = Base::argmaxBuf_.template Get<T2>();
        __local_mem__ T2* argmaxAddr = (__local_mem__ T2*)argmaxLocal.GetPhyAddr();

        int64_t dumpH = MinI64(Base::hArgmaxActual_, 2);
        int64_t dumpW = Base::wArgmaxActual_;
        for (int64_t h = 0; h < dumpH; h++) {
            for (int64_t w = 0; w < dumpW; w++) {
                int64_t off = h * Base::wArgmaxAligned_ + w;
                int64_t storedAbsIdx = (int64_t)argmaxAddr[off];

                int64_t curOriginH = (Base::hArgmaxActualStart_ + h) * Base::strideH_ - Base::padH_;
                int64_t curOriginW = (Base::wArgmaxActualStart_ + w) * Base::strideW_ - Base::padW_;
                if (curOriginH < 0) {
                    curOriginH = 0;
                }
                if (curOriginW < 0) {
                    curOriginW = 0;
                }

                int64_t absH, absW, relHFromAbs, relWFromAbs, localIdxFromAbs;
                DecodeStoredAbsIndex(
                    storedAbsIdx, curOriginH * Base::wOutput_ + curOriginW, Base::kernelW_,
                    absH, absW, relHFromAbs, relWFromAbs, localIdxFromAbs);

                AscendC::printf(
                    "[DBG][ArgmaxTileSummary] h=%ld w=%ld off=%ld storedAbsIdx=%lld "
                    "absH=%ld absW=%ld relH=%ld relW=%ld localIdx=%ld\n",
                    (long)h,
                    (long)w,
                    (long)off,
                    (long long)storedAbsIdx,
                    (long)absH,
                    (long)absW,
                    (long)relHFromAbs,
                    (long)relWFromAbs,
                    (long)localIdxFromAbs);
            }
        }
    }

    __aicore__ inline void DumpBackwardInSummary(__local_mem__ T1* gradAddr, __local_mem__ T2* argmaxAddr)
    {
        if (!NeedDebugBase()) {
            return;
        }

        int64_t dumpH = MinI64(Base::hArgmaxActual_, 2);
        int64_t dumpW = MinI64(Base::wArgmaxActual_, 4);
        for (int64_t h = 0; h < dumpH; h++) {
            for (int64_t w = 0; w < dumpW; w++) {
                int64_t off = h * Base::wArgmaxAligned_ + w;
                float gradVal = (float)gradAddr[off];
                int64_t storedAbsIdx = (int64_t)argmaxAddr[off];

                int64_t curOriginH = (Base::hArgmaxActualStart_ + h) * Base::strideH_ - Base::padH_;
                int64_t curOriginW = (Base::wArgmaxActualStart_ + w) * Base::strideW_ - Base::padW_;
                if (curOriginH < 0) {
                    curOriginH = 0;
                }
                if (curOriginW < 0) {
                    curOriginW = 0;
                }

                int64_t absH, absW, relHFromAbs, relWFromAbs, localIdxFromAbs;
                DecodeStoredAbsIndex(
                    storedAbsIdx, curOriginH * Base::wOutput_ + curOriginW, Base::kernelW_,
                    absH, absW, relHFromAbs, relWFromAbs, localIdxFromAbs);

                AscendC::printf(
                    "[DBG][BackwardIn] h=%ld w=%ld off=%ld grad=%f storedAbsIdx=%lld "
                    "absH=%ld absW=%ld relH=%ld relW=%ld localIdx=%ld\n",
                    (long)h,
                    (long)w,
                    (long)off,
                    gradVal,
                    (long long)storedAbsIdx,
                    (long)absH,
                    (long)absW,
                    (long)relHFromAbs,
                    (long)relWFromAbs,
                    (long)localIdxFromAbs);
            }
        }
    }

    __aicore__ inline void DumpBackwardOutSummary(__local_mem__ computeType* yAddr)
    {
        if (!NeedDebugBase()) {
            return;
        }

        int64_t maxPrint = 64;
        int64_t totalCount = Base::highAxisActual_ * Base::hOutputActual_ * Base::wOutputAligned_;
        int64_t printed = 0;
        for (int64_t off = 0; off < totalCount && printed < maxPrint; off++) {
            float val = (float)yAddr[off];
            if (val != 0.0f) {
                int64_t perNc = Base::hOutputActual_ * Base::wOutputAligned_;
                int64_t nc = off / perNc;
                int64_t rem = off % perNc;
                int64_t outH = rem / Base::wOutputAligned_;
                int64_t outW = rem % Base::wOutputAligned_;
                AscendC::printf(
                    "[DBG][BackwardOutNZ] off=%ld nc=%ld outH=%ld outW=%ld val=%f\n",
                    (long)off,
                    (long)nc,
                    (long)outH,
                    (long)outW,
                    val);
                printed++;
            }
        }
        AscendC::printf(
            "[DBG][BackwardOutNZCount] printed=%ld totalCount=%ld\n",
            (long)printed,
            (long)totalCount);
    }

    __aicore__ inline void ForwardComputeTile()
    {
        LocalTensor<T2> argmaxLocal = Base::argmaxBuf_.template Get<T2>();
        Duplicate(argmaxLocal, T2(0), Base::argmaxBufferSize_ / sizeof(T2));

        // backward contract:
        // 1) slot layout: [highIdx][hIdx][wIdx_aligned]
        // 2) stored value: absolute linear index on full H*W plane
        int64_t tileHW = Base::hArgmaxActual_ * Base::wArgmaxAligned_;

        if (NeedDebugBase()) {
            AscendC::printf(
                "[DBG][ForwardComputeTile] blockIdx=%ld loop=%ld tileHW=%ld argmaxElemsByT2=%ld\n",
                (long)Base::blockIdx_,
                (long)dbgLoopNum_,
                (long)tileHW,
                (long)(Base::argmaxBufferSize_ / (int64_t)sizeof(T2)));
        }

        for (int64_t highIdx = 0; highIdx < Base::highAxisActual_; highIdx++) {
            for (int64_t hIdx = 0; hIdx < Base::hArgmaxActual_; hIdx++) {
                for (int64_t wIdx = 0; wIdx < Base::wArgmaxActual_; wIdx++) {
                    int64_t curkH, curkW, curInOffset, curOriginIndex, curOriginH, curOriginW;
                    CalcKernelSize(
                        highIdx, hIdx, wIdx, curkH, curkW, curInOffset, curOriginIndex, curOriginH, curOriginW);

                    int64_t bufferOffset = highIdx * tileHW + hIdx * Base::wArgmaxAligned_ + wIdx;

                    if (NeedDebugSummaryWindow(highIdx, hIdx, wIdx)) {
                        int64_t ho = Base::hArgmaxActualStart_ + hIdx;
                        int64_t wo = Base::wArgmaxActualStart_ + wIdx;
                        int64_t ncOffset = Base::highAxisIndex_ * Base::highAxisInner_ + highIdx;
                        AscendC::printf(
                            "[DBG][WindowMap] blockIdx=%ld loop=%ld highIdx=%ld hIdx=%ld wIdx=%ld "
                            "ho=%ld wo=%ld ncOffset=%ld "
                            "curOriginH=%ld curOriginW=%ld curkH=%ld curkW=%ld "
                            "curOriginIndex=%ld curInOffset=%ld bufferOffset=%ld\n",
                            (long)Base::blockIdx_,
                            (long)dbgLoopNum_,
                            (long)highIdx,
                            (long)hIdx,
                            (long)wIdx,
                            (long)ho,
                            (long)wo,
                            (long)ncOffset,
                            (long)curOriginH,
                            (long)curOriginW,
                            (long)curkH,
                            (long)curkW,
                            (long)curOriginIndex,
                            (long)curInOffset,
                            (long)bufferOffset);
                    }

                    if (curkH * curkW <= maxCount_) {
                        NoSplitKernelProcess(curkH, curkW, curInOffset, curOriginIndex, bufferOffset, highIdx, hIdx, wIdx);
                    } else {
                        SplitKernelProcess(curkH, curkW, curInOffset, curOriginIndex, bufferOffset, highIdx, hIdx, wIdx);
                    }
                }
            }
        }

        DumpArgmaxTileSummary(0);
    }

   __aicore__ inline void BackwardScatter()
{
    uint32_t calcCount = Base::outputBufferSize_ / sizeof(computeType);
    LocalTensor<T1> gradLocal = Base::gradQue_.template DeQue<T1>();

    // 关键验证点：如果 CopyInGrad 之后 EnQue/DeQue 这条链有可见性问题，这里 SyncAll 后应该能改善
    SyncAll();

    LocalTensor<T2> argmaxLocal = Base::argmaxBuf_.template Get<T2>();
    __local_mem__ T1* gradAddr = (__local_mem__ T1*)gradLocal.GetPhyAddr();
    __local_mem__ T2* argmaxAddr = (__local_mem__ T2*)argmaxLocal.GetPhyAddr();

    if (NeedDebugBase()) {
        int64_t dumpCount = Base::highAxisActual_ * Base::hArgmaxActual_ * Base::wArgmaxAligned_;
        dumpCount = dumpCount > 8 ? 8 : dumpCount;
        for (int64_t i = 0; i < dumpCount; i++) {
            AscendC::printf(
                "[DBG][BackwardScatter-GradDeque] i=%ld grad=%f argmax=%lld\n",
                (long)i,
                (float)gradAddr[i],
                (long long)argmaxAddr[i]);
        }
    }

    DumpBackwardInSummary(gradAddr, argmaxAddr);

    if constexpr (std::is_same<T1, float>::value) {
        LocalTensor<T1> yLocal = Base::outputQue_.template AllocTensor<T1>();
        uint32_t outCount = Base::outputBufferSize_ / sizeof(T1);
        Duplicate(yLocal, T1(0), outCount);

        __local_mem__ computeType* yAddr = (__local_mem__ computeType*)yLocal.GetPhyAddr();
        Base::BackwardCompute(yAddr, gradAddr, argmaxAddr);

        SyncAll();
        DumpBackwardOutSummary(yAddr);

        Base::outputQue_.EnQue(yLocal);
    } else {
        LocalTensor<computeType> yCalcLocal = outputCalcBuf_.template Get<computeType>();
        Duplicate(yCalcLocal, computeType(0), calcCount);

        __local_mem__ computeType* yCalcAddr = (__local_mem__ computeType*)yCalcLocal.GetPhyAddr();
        Base::BackwardCompute(yCalcAddr, gradAddr, argmaxAddr);

        SyncAll();
        DumpBackwardOutSummary(yCalcAddr);

        LocalTensor<T1> yLocal = Base::outputQue_.template AllocTensor<T1>();
        uint32_t outCount = Base::outputBufferSize_ / sizeof(T1);
        Duplicate(yLocal, T1(0), outCount);
        Cast(yLocal, yCalcLocal, RoundMode::CAST_RINT, calcCount);
        Base::outputQue_.EnQue(yLocal);
    }

    Base::gradQue_.FreeTensor(gradLocal);
}

    __aicore__ inline void CalcKernelSize(
        int64_t highIdx, int64_t hIdx, int64_t wIdx,
        int64_t& curkH, int64_t& curkW,
        int64_t& curInOffset, int64_t& curOriginIndex,
        int64_t& curOriginHOut, int64_t& curOriginWOut)
    {
        int64_t ncOffset = Base::highAxisIndex_ * Base::highAxisInner_ + highIdx;
        int64_t ho = Base::hArgmaxActualStart_ + hIdx;
        int64_t wo = Base::wArgmaxActualStart_ + wIdx;
        int64_t curOriginH = ho * Base::strideH_ - Base::padH_;
        int64_t curOriginW = wo * Base::strideW_ - Base::padW_;
        curkH = Base::kernelH_;
        curkW = Base::kernelW_;

        if (curOriginH < 0) {
            curkH = curkH + curOriginH;
            curOriginH = 0;
        }
        curkH = (curOriginH + curkH > Base::hOutput_) ? (Base::hOutput_ - curOriginH) : curkH;

        if (curOriginW < 0) {
            curkW = curkW + curOriginW;
            curOriginW = 0;
        }
        curkW = (curOriginW + curkW > Base::wOutput_) ? (Base::wOutput_ - curOriginW) : curkW;

        curOriginHOut = curOriginH;
        curOriginWOut = curOriginW;
        curOriginIndex = curOriginH * Base::wOutput_ + curOriginW;
        curInOffset = ncOffset * inHW_ + curOriginIndex;
    }

    __aicore__ inline void CopyInMultiRows(int64_t offset, int64_t blockLen, int64_t blockCount)
    {
        LocalTensor<T1> xLocal = inputQue_.AllocTensor<T1>();
        DataCopyPadExtParams<T1> padExtParams = {false, 0, 0, 0};
        DataCopyExtParams extParams;
        extParams.blockCount = blockCount;
        extParams.blockLen = blockLen * sizeof(T1);
        extParams.srcStride = (Base::wOutput_ - blockLen) * sizeof(T1);
        extParams.dstStride = 0;
        DataCopyPad<T1, PaddingMode::Compact>(xLocal, xGm_[offset], extParams, padExtParams);
        inputQue_.EnQue(xLocal);
    }

    __aicore__ inline void CopyInSingleRow(int64_t offset, int64_t blockLen)
    {
        LocalTensor<T1> xLocal = inputQue_.AllocTensor<T1>();
        DataCopyPadExtParams<T1> padExtParams = {false, 0, 0, 0};
        DataCopyExtParams extParams;
        extParams.blockCount = 1;
        extParams.blockLen = blockLen * sizeof(T1);
        extParams.srcStride = 0;
        extParams.dstStride = 0;
        DataCopyPad(xLocal, xGm_[offset], extParams, padExtParams);
        inputQue_.EnQue(xLocal);
    }

    __aicore__ inline void NoSplitKernelProcess(
        int64_t curkH, int64_t curkW, int64_t curInOffset, int64_t curOriginIndex, int64_t bufferOffset,
        int64_t highIdx, int64_t hIdx, int64_t wIdx)
    {
        CopyInMultiRows(curInOffset, curkW, curkH);
        ComputeSingleArgmax<false, false>(
            curkW * curkH, curkW, curOriginIndex, bufferOffset, highIdx, hIdx, wIdx, 0);
    }

    __aicore__ inline void SplitKernelProcess(
        int64_t curkH, int64_t curkW, int64_t curInOffset, int64_t curOriginIndex, int64_t bufferOffset,
        int64_t highIdx, int64_t hIdx, int64_t wIdx)
    {
        InitMergeBuffer(bufferOffset);

        if (NeedDebugSummaryWindow(highIdx, hIdx, wIdx)) {
            AscendC::printf(
                "[DBG][SplitKernelProcess] blockIdx=%ld loop=%ld highIdx=%ld hIdx=%ld wIdx=%ld "
                "curkH=%ld curkW=%ld curOriginIndex=%ld bufferOffset=%ld\n",
                (long)Base::blockIdx_,
                (long)dbgLoopNum_,
                (long)highIdx,
                (long)hIdx,
                (long)wIdx,
                (long)curkH,
                (long)curkW,
                (long)curOriginIndex,
                (long)bufferOffset);
        }

        if (curkW <= maxCount_) {
            int64_t hFactor = maxCount_ / curkW;
            int64_t hLoops = (curkH + hFactor - 1) / hFactor;
            int64_t hTail = curkH - (hLoops - 1) * hFactor;
            int64_t inputOffset = curInOffset;
            int64_t kernelOffset = curOriginIndex;

            for (int64_t hLoop = 0; hLoop < hLoops; hLoop++) {
                int64_t curhFactor = (hLoop == hLoops - 1) ? hTail : hFactor;
                CopyInMultiRows(inputOffset, curkW, curhFactor);
                ComputeSingleArgmax<true, false>(
                    curkW * curhFactor, curkW, kernelOffset, bufferOffset, highIdx, hIdx, wIdx, hLoop);
                inputOffset += curhFactor * Base::wOutput_;
                kernelOffset += curhFactor * Base::wOutput_;
            }
        } else {
            int64_t hLoops = curkH;
            int64_t wFactor = maxCount_;
            int64_t wLoops = (curkW + wFactor - 1) / wFactor;
            int64_t wTail = curkW - (wLoops - 1) * wFactor;

            for (int64_t hLoop = 0; hLoop < hLoops; hLoop++) {
                int64_t inputOffset = curInOffset + hLoop * Base::wOutput_;
                int64_t kernelOffset = curOriginIndex + hLoop * Base::wOutput_;
                for (int64_t wLoop = 0; wLoop < wLoops; wLoop++) {
                    int64_t curFactor = (wLoop == wLoops - 1) ? wTail : wFactor;
                    CopyInSingleRow(inputOffset, curFactor);
                    ComputeSingleArgmax<true, true>(
                        curFactor, curkW, kernelOffset, bufferOffset, highIdx, hIdx, wIdx, hLoop * 1000 + wLoop);
                    inputOffset += curFactor;
                    kernelOffset += curFactor;
                }
            }
        }
    }

    __aicore__ inline void InitMergeBuffer(int64_t bufferOffset)
    {
        LocalTensor<T2> argmaxLocal = Base::argmaxBuf_.template Get<T2>();
        __local_mem__ T2* argmaxAddr = (__local_mem__ T2*)argmaxLocal.GetPhyAddr();
        LocalTensor<float> maxValLocal = maxValBuf_.template Get<float>();
        __local_mem__ float* maxValAddr = (__local_mem__ float*)maxValLocal.GetPhyAddr();

        __VEC_SCOPE__
        {
            MicroAPI::RegTensor<float> negInfVal;
            DuplicateNegInfReg<float>(negInfVal);
            MicroAPI::MaskReg pregOne = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::VL1>();
            StoreOneElement<float, float>(maxValAddr, negInfVal, pregOne, 0);

            MicroAPI::RegTensor<T2> negOneIndex;
            MicroAPI::Duplicate(negOneIndex, T2(-1));
            StoreOneElement<T2, T2>(argmaxAddr, negOneIndex, pregOne, bufferOffset);
            MicroAPI::LocalMemBar<MicroAPI::MemType::VEC_STORE, MicroAPI::MemType::VEC_LOAD>();
        }
    }

    template <bool MERGE, bool SPLITKW>
    __aicore__ inline void ComputeSingleArgmax(
        int64_t dataCount, int64_t curKw, int64_t curOriginIndex, int64_t bufferOffset,
        int64_t highIdx, int64_t hIdx, int64_t wIdx, int64_t chunkId)
    {
        LocalTensor<T1> xLocal = inputQue_.DeQue<T1>();
        __local_mem__ T1* xLocalAddr = (__local_mem__ T1*)xLocal.GetPhyAddr();
        LocalTensor<T2> argmaxLocal = Base::argmaxBuf_.template Get<T2>();
        __local_mem__ T2* argmaxAddr = (__local_mem__ T2*)argmaxLocal.GetPhyAddr();
        LocalTensor<float> maxValLocal = maxValBuf_.template Get<float>();
        __local_mem__ float* maxValAddr = (__local_mem__ float*)maxValLocal.GetPhyAddr();

        union {
            float f;
            unsigned int i;
        } minValue;
        minValue.i = FLOAT32_NEG_INF;

        bool needSummary = NeedDebugSummaryWindow(highIdx, hIdx, wIdx);
        bool needFullMatrix = NeedDebugFullMatrixWindow(highIdx, hIdx, wIdx);

        int64_t dbgBestLocalIdx = -1;
        float dbgBestVal = minValue.f;
        int64_t dbgTieCount = 0;
        int64_t dbgTieLocalIdx[DBG_MAX_TIE_POS];
        int64_t dbgTieLocalH[DBG_MAX_TIE_POS];
        int64_t dbgTieLocalW[DBG_MAX_TIE_POS];
        for (int32_t i = 0; i < DBG_MAX_TIE_POS; i++) {
            dbgTieLocalIdx[i] = -1;
            dbgTieLocalH[i] = -1;
            dbgTieLocalW[i] = -1;
        }

        if (needSummary) {
            AscendC::printf(
                "[DBG][ComputeSingleArgmax-Before] blockIdx=%ld loop=%ld highIdx=%ld hIdx=%ld wIdx=%ld chunkId=%ld "
                "dataCount=%ld curKw=%ld curOriginIndex=%ld bufferOffset=%ld merge=%d splitKw=%d\n",
                (long)Base::blockIdx_,
                (long)dbgLoopNum_,
                (long)highIdx,
                (long)hIdx,
                (long)wIdx,
                (long)chunkId,
                (long)dataCount,
                (long)curKw,
                (long)curOriginIndex,
                (long)bufferOffset,
                (int)MERGE,
                (int)SPLITKW);
        }

        // 设计要求：同一窗口多个最大值时，固定取按扫描顺序第一次遇到的最大值。
        // 这里直接用标量扫描得到 first-max，再写回给 backward 使用，避免向量归约路径的 tie-break 不一致。
        for (int64_t i = 0; i < dataCount; i++) {
            float v = (float)xLocalAddr[i];

            if (!(v != v)) {
                if (dbgBestLocalIdx < 0 || v > dbgBestVal) {
                    dbgBestVal = v;
                    dbgBestLocalIdx = i;
                    dbgTieCount = 1;
                    dbgTieLocalIdx[0] = i;
                    dbgTieLocalH[0] = i / curKw;
                    dbgTieLocalW[0] = i % curKw;
                    for (int32_t j = 1; j < DBG_MAX_TIE_POS; j++) {
                        dbgTieLocalIdx[j] = -1;
                        dbgTieLocalH[j] = -1;
                        dbgTieLocalW[j] = -1;
                    }
                } else if (v == dbgBestVal) {
                    if (dbgTieCount < DBG_MAX_TIE_POS) {
                        dbgTieLocalIdx[dbgTieCount] = i;
                        dbgTieLocalH[dbgTieCount] = i / curKw;
                        dbgTieLocalW[dbgTieCount] = i % curKw;
                    }
                    dbgTieCount++;
                }
            }

            if (needFullMatrix) {
                AscendC::printf(
                    "[DBG][WindowMatrix] highIdx=%ld hIdx=%ld wIdx=%ld row=%ld col=%ld i=%ld v=%f\n",
                    (long)highIdx,
                    (long)hIdx,
                    (long)wIdx,
                    (long)(i / curKw),
                    (long)(i % curKw),
                    (long)i,
                    v);
            }
        }

        if (needSummary) {
            int64_t dbgAbsIdx = CalcDebugAbsIndex<SPLITKW>(dbgBestLocalIdx, curKw, curOriginIndex);
            int64_t dbgAbsH = (dbgAbsIdx >= 0) ? (dbgAbsIdx / Base::wOutput_) : -1;
            int64_t dbgAbsW = (dbgAbsIdx >= 0) ? (dbgAbsIdx % Base::wOutput_) : -1;

            AscendC::printf(
                "[DBG][ScalarWindowSummary] highIdx=%ld hIdx=%ld wIdx=%ld chunkId=%ld "
                "dbgBestLocalIdx=%ld dbgBestLocalH=%ld dbgBestLocalW=%ld "
                "dbgAbsIdx=%ld dbgAbsH=%ld dbgAbsW=%ld dbgBestVal=%f dbgTieCount=%ld\n",
                (long)highIdx,
                (long)hIdx,
                (long)wIdx,
                (long)chunkId,
                (long)dbgBestLocalIdx,
                (long)(dbgBestLocalIdx >= 0 ? (dbgBestLocalIdx / curKw) : -1),
                (long)(dbgBestLocalIdx >= 0 ? (dbgBestLocalIdx % curKw) : -1),
                (long)dbgAbsIdx,
                (long)dbgAbsH,
                (long)dbgAbsW,
                dbgBestVal,
                (long)dbgTieCount);

            int64_t dumpTie = MinI64(dbgTieCount, DBG_MAX_TIE_POS);
            for (int64_t t = 0; t < dumpTie; t++) {
                int64_t tieAbsIdx = CalcDebugAbsIndex<SPLITKW>(dbgTieLocalIdx[t], curKw, curOriginIndex);
                int64_t tieAbsH = (tieAbsIdx >= 0) ? (tieAbsIdx / Base::wOutput_) : -1;
                int64_t tieAbsW = (tieAbsIdx >= 0) ? (tieAbsIdx % Base::wOutput_) : -1;
                AscendC::printf(
                    "[DBG][ScalarTiePos] highIdx=%ld hIdx=%ld wIdx=%ld chunkId=%ld tieNo=%ld "
                    "localIdx=%ld localH=%ld localW=%ld absIdx=%ld absH=%ld absW=%ld\n",
                    (long)highIdx,
                    (long)hIdx,
                    (long)wIdx,
                    (long)chunkId,
                    (long)t,
                    (long)dbgTieLocalIdx[t],
                    (long)dbgTieLocalH[t],
                    (long)dbgTieLocalW[t],
                    (long)tieAbsIdx,
                    (long)tieAbsH,
                    (long)tieAbsW);
            }
        }

        float curBestVal = dbgBestVal;
        int64_t curBestAbsIdx = CalcDebugAbsIndex<SPLITKW>(dbgBestLocalIdx, curKw, curOriginIndex);

        if constexpr (MERGE) {
            float lastBestVal = maxValAddr[0];
            if (dbgBestLocalIdx >= 0 && (lastBestVal != lastBestVal || curBestVal > lastBestVal)) {
                maxValAddr[0] = curBestVal;
                argmaxAddr[bufferOffset] = (T2)curBestAbsIdx;
            }
        } else {
            if (dbgBestLocalIdx >= 0) {
                argmaxAddr[bufferOffset] = (T2)curBestAbsIdx;
            } else {
                argmaxAddr[bufferOffset] = (T2)(-1);
            }
        }

        inputQue_.FreeTensor(xLocal);
    }
};

} // namespace MaxPoolGradNCHWBigKernelNameSpace
#endif // MAX_POOL_GRAD_BIG_KERNEL_H_