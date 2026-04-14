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
using PoolBigKernelUtils::DuplicateNegInfReg;
using PoolBigKernelUtils::LoadOneElement;
using PoolBigKernelUtils::LoadOneTensor;
using PoolBigKernelUtils::ReduceMaxWithIndex;
using PoolBigKernelUtils::StoreOneElement;

constexpr uint32_t FLOAT32_NEG_INF = 0xFF800000;
constexpr int32_t BK_BUFFER_NUM = 2;
constexpr int32_t MAX_KERNEL_COUNT = 512;
constexpr int32_t MERGE_BUF_ALIGN = 32;

template <typename T1, typename T2, typename T3, const uint32_t IS_CHECK_RANGE>
class MaxPoolGradNCHWBigKernel
    : public MaxPoolGradNCHWBackwardBaseNameSpace::MaxPoolGradNCHWBackwardBase<T1, T2, T3, IS_CHECK_RANGE> {
    using Base = MaxPoolGradNCHWBackwardBaseNameSpace::MaxPoolGradNCHWBackwardBase<T1, T2, T3, IS_CHECK_RANGE>;
    using computeType = float;

public:
    __aicore__ inline MaxPoolGradNCHWBigKernel() {}

    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR grad, GM_ADDR y, TPipe& pipeIn, const MaxPoolGradNCHWTilingCommonData& tilingData)
    {
        Base::ParseTilingData(tilingData);
        Base::blockIdx_ = GetBlockIdx();
        if (Base::blockIdx_ >= Base::usedCoreNum_) {
            return;
        }
        Base::curCoreProcessNum_ =
            (Base::blockIdx_ + 1 == Base::usedCoreNum_) ? Base::tailCoreProcessNum_ : Base::normalCoreProcessNum_;

        xGm_.SetGlobalBuffer((__gm__ T1*)x);
        Base::gradGm_.SetGlobalBuffer((__gm__ T1*)grad);
        Base::yGm_.SetGlobalBuffer((__gm__ T1*)y);

        inHW_ = Base::hOutput_ * Base::wOutput_;
        const int64_t fullKernelCount = Base::kernelH_ * Base::kernelW_;
        maxCount_ = fullKernelCount > MAX_KERNEL_COUNT ? MAX_KERNEL_COUNT : fullKernelCount;

        isOverlap_ = (tilingData.hProBatchSize > 1 || tilingData.wProBatchSize > 1);

        pipeIn.InitBuffer(inputQue_, BK_BUFFER_NUM, tilingData.inputBufferSize);
        pipeIn.InitBuffer(maxValBuf_, MERGE_BUF_ALIGN);
        pipeIn.InitBuffer(Base::argmaxBuf_, Base::argmaxBufferSize_);
        pipeIn.InitBuffer(Base::outputQue_, BK_BUFFER_NUM, Base::outputBufferSize_);
        pipeIn.InitBuffer(Base::gradQue_, BK_BUFFER_NUM, Base::gradBufferSize_);
        pipeIn.InitBuffer(Base::helpBuf_, HELP_BUFFER);

        if (Base::blockIdx_ < 2) {
            AscendC::printf(
                "[BK_INIT] block=%u curCoreProcessNum=%lld usedCoreNum=%lld inHW=%lld "
                "fullKernelCount=%lld maxCount=%lld isOverlap=%d\n",
                Base::blockIdx_,
                (long long)Base::curCoreProcessNum_, (long long)Base::usedCoreNum_,
                (long long)inHW_, (long long)fullKernelCount, (long long)maxCount_,
                (int)isOverlap_);

            AscendC::printf(
                "[BK_INIT] block=%u inputBufferSize=%lld gradBufferSize=%lld argmaxBufferSize=%lld "
                "outputBufferSize=%lld\n",
                Base::blockIdx_,
                (long long)tilingData.inputBufferSize,
                (long long)Base::gradBufferSize_,
                (long long)Base::argmaxBufferSize_,
                (long long)Base::outputBufferSize_);
        }
    }

    __aicore__ inline void Process()
    {
        if (Base::blockIdx_ >= Base::usedCoreNum_) {
            return;
        }

        if (Base::blockIdx_ < 2) {
            AscendC::printf(
                "[BK_PROCESS] block=%u curCoreProcessNum=%lld\n",
                Base::blockIdx_, (long long)Base::curCoreProcessNum_);
        }

        for (int64_t loopNum = 0; loopNum < Base::curCoreProcessNum_; loopNum++) {
            Base::ScalarCompute(loopNum);
            if (Base::blockIdx_ < 2 && loopNum < 4) {
                AscendC::printf(
                    "[BK_PROCESS] block=%u loop=%lld hArgmaxActual=%lld wArgmaxActual=%lld\n",
                    Base::blockIdx_, (long long)loopNum,
                    (long long)Base::hArgmaxActual_, (long long)Base::wArgmaxActual_);
            }

            if (Base::hArgmaxActual_ <= 0 || Base::wArgmaxActual_ <= 0) {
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
    GlobalTensor<T1> xGm_;

    int64_t inHW_ = 1;
    int64_t maxCount_ = 1;
    bool isOverlap_ = false;

    __aicore__ inline void ForwardComputeTile()
    {
        LocalTensor<T2> argmaxLocal = Base::argmaxBuf_.template Get<T2>();
        Duplicate(argmaxLocal, T2(0), Base::argmaxBufferSize_ / sizeof(T2));

        const int64_t tileHW = Base::hArgmaxActual_ * Base::wArgmaxAligned_;
        if (Base::blockIdx_ < 2) {
            AscendC::printf(
                "[BK_FWD] block=%u tileHW=%lld highAxisActual=%lld hArgmaxActual=%lld "
                "wArgmaxActual=%lld wArgmaxAligned=%lld argmaxBufferSize=%lld\n",
                Base::blockIdx_,
                (long long)tileHW,
                (long long)Base::highAxisActual_,
                (long long)Base::hArgmaxActual_,
                (long long)Base::wArgmaxActual_,
                (long long)Base::wArgmaxAligned_,
                (long long)Base::argmaxBufferSize_);
        }

        for (int64_t highIdx = 0; highIdx < Base::highAxisActual_; highIdx++) {
            for (int64_t hIdx = 0; hIdx < Base::hArgmaxActual_; hIdx++) {
                for (int64_t wIdx = 0; wIdx < Base::wArgmaxActual_; wIdx++) {
                    int64_t curkH = 0;
                    int64_t curkW = 0;
                    int64_t curInOffset = 0;
                    int64_t curOriginIndex = 0;
                    CalcKernelSize(highIdx, hIdx, wIdx, curkH, curkW, curInOffset, curOriginIndex);

                    const int64_t bufferOffset = highIdx * tileHW + hIdx * Base::wArgmaxAligned_ + wIdx;
                    if (Base::blockIdx_ < 2 && highIdx < 1 && hIdx < 2 && wIdx < 4) {
                        AscendC::printf(
                            "[BK_FWD_CELL] block=%u highIdx=%lld hIdx=%lld wIdx=%lld curkH=%lld curkW=%lld "
                            "curInOffset=%lld curOriginIndex=%lld bufferOffset=%lld\n",
                            Base::blockIdx_,
                            (long long)highIdx, (long long)hIdx, (long long)wIdx,
                            (long long)curkH, (long long)curkW,
                            (long long)curInOffset, (long long)curOriginIndex,
                            (long long)bufferOffset);
                    }

                    if (curkH * curkW <= maxCount_) {
                        NoSplitKernelProcess(curkH, curkW, curInOffset, curOriginIndex, bufferOffset);
                    } else {
                        SplitKernelProcess(curkH, curkW, curInOffset, curOriginIndex, bufferOffset);
                    }
                }
            }
        }
    }

    __aicore__ inline void BackwardScatter()
    {
        const uint32_t calCount = Base::outputBufferSize_ / sizeof(computeType);
        if (Base::blockIdx_ < 2) {
            AscendC::printf(
                "[BK_BWD] block=%u calCount=%u outputBufferSize=%lld\n",
                Base::blockIdx_, calCount, (long long)Base::outputBufferSize_);
        }

        LocalTensor<computeType> yLocal = Base::outputQue_.template AllocTensor<computeType>();
        Duplicate(yLocal, computeType(0), calCount);

        LocalTensor<T1> gradLocal = Base::gradQue_.template DeQue<T1>();
        LocalTensor<T2> argmaxLocal = Base::argmaxBuf_.template Get<T2>();

        __local_mem__ computeType* yAddr = (__local_mem__ computeType*)yLocal.GetPhyAddr();
        __local_mem__ T1* gradAddr = (__local_mem__ T1*)gradLocal.GetPhyAddr();
        __local_mem__ T2* argmaxAddr = (__local_mem__ T2*)argmaxLocal.GetPhyAddr();

        Base::BackwardCompute(yAddr, gradAddr, argmaxAddr);

        if constexpr (std::negation<std::is_same<T1, float>>::value) {
            Cast(yLocal.template ReinterpretCast<T1>(), yLocal, RoundMode::CAST_RINT, calCount);
        }
        Base::outputQue_.EnQue(yLocal);
        Base::gradQue_.FreeTensor(gradLocal);
    }

    __aicore__ inline void CalcKernelSize(
        int64_t highIdx, int64_t hIdx, int64_t wIdx, int64_t& curkH, int64_t& curkW, int64_t& curInOffset,
        int64_t& curOriginIndex)
    {
        const int64_t ncOffset = Base::highAxisIndex_ * Base::highAxisInner_ + highIdx;
        const int64_t ho = Base::hArgmaxActualStart_ + hIdx;
        const int64_t wo = Base::wArgmaxActualStart_ + wIdx;

        int64_t curOriginH = ho * Base::strideH_ - Base::padH_;
        int64_t curOriginW = wo * Base::strideW_ - Base::padW_;

        curkH = Base::kernelH_;
        curkW = Base::kernelW_;

        if (curOriginH < 0) {
            curkH += curOriginH;
            curOriginH = 0;
        }
        curkH = (curOriginH + curkH > Base::hOutput_) ? (Base::hOutput_ - curOriginH) : curkH;

        if (curOriginW < 0) {
            curkW += curOriginW;
            curOriginW = 0;
        }
        curkW = (curOriginW + curkW > Base::wOutput_) ? (Base::wOutput_ - curOriginW) : curkW;

        curOriginIndex = curOriginH * Base::wOutput_ + curOriginW;
        curInOffset = ncOffset * inHW_ + curOriginIndex;

        if (Base::blockIdx_ < 2 && highIdx < 1 && hIdx < 2 && wIdx < 4) {
            AscendC::printf(
                "[BK_KERNEL] block=%u highIdx=%lld hIdx=%lld wIdx=%lld ncOffset=%lld ho=%lld wo=%lld "
                "curOriginH=%lld curOriginW=%lld curkH=%lld curkW=%lld curOriginIndex=%lld curInOffset=%lld\n",
                Base::blockIdx_,
                (long long)highIdx, (long long)hIdx, (long long)wIdx,
                (long long)ncOffset, (long long)ho, (long long)wo,
                (long long)curOriginH, (long long)curOriginW,
                (long long)curkH, (long long)curkW,
                (long long)curOriginIndex, (long long)curInOffset);
        }
    }

    __aicore__ inline void CopyInMultiRows(int64_t offset, int64_t blockLen, int64_t blockCount)
    {
        LocalTensor<T1> xLocal = inputQue_.AllocTensor<T1>();

        DataCopyPadExtParams<T1> padExtParams = {false, 0, 0, 0};
        DataCopyExtParams extParams;
        extParams.blockCount = static_cast<uint16_t>(blockCount);
        extParams.blockLen = static_cast<uint32_t>(blockLen * sizeof(T1));
        extParams.srcStride = static_cast<uint32_t>((Base::wOutput_ - blockLen) * sizeof(T1));
        extParams.dstStride = 0;

        if (Base::blockIdx_ < 2) {
            AscendC::printf(
                "[BK_COPYIN_X_MULTI] block=%u offset=%lld blockLen=%lld blockCount=%lld srcStride=%u\n",
                Base::blockIdx_,
                (long long)offset, (long long)blockLen, (long long)blockCount, extParams.srcStride);
        }

        DataCopyPad<T1, PaddingMode::Compact>(xLocal, xGm_[offset], extParams, padExtParams);
        inputQue_.EnQue(xLocal);
    }

    __aicore__ inline void CopyInSingleRow(int64_t offset, int64_t blockLen)
    {
        LocalTensor<T1> xLocal = inputQue_.AllocTensor<T1>();

        DataCopyPadExtParams<T1> padExtParams = {false, 0, 0, 0};
        DataCopyExtParams extParams;
        extParams.blockCount = 1;
        extParams.blockLen = static_cast<uint32_t>(blockLen * sizeof(T1));
        extParams.srcStride = 0;
        extParams.dstStride = 0;

        if (Base::blockIdx_ < 2) {
            AscendC::printf(
                "[BK_COPYIN_X_SINGLE] block=%u offset=%lld blockLen=%lld\n",
                Base::blockIdx_, (long long)offset, (long long)blockLen);
        }

        DataCopyPad(xLocal, xGm_[offset], extParams, padExtParams);
        inputQue_.EnQue(xLocal);
    }

    __aicore__ inline void NoSplitKernelProcess(
        int64_t curkH, int64_t curkW, int64_t curInOffset, int64_t curOriginIndex, int64_t bufferOffset)
    {
        CopyInMultiRows(curInOffset, curkW, curkH);
        ComputeSingleArgmax<false, false>(curkW * curkH, curkW, curOriginIndex, bufferOffset);
    }

    __aicore__ inline void SplitKernelProcess(
        int64_t curkH, int64_t curkW, int64_t curInOffset, int64_t curOriginIndex, int64_t bufferOffset)
    {
        InitMergeBuffer(bufferOffset);

        if (curkW <= maxCount_) {
            const int64_t hFactor = maxCount_ / curkW;
            const int64_t hLoops = (curkH + hFactor - 1) / hFactor;
            const int64_t hTail = curkH - (hLoops - 1) * hFactor;

            int64_t inputOffset = curInOffset;
            int64_t kernelOffset = curOriginIndex;
            for (int64_t hLoop = 0; hLoop < hLoops; hLoop++) {
                const int64_t curhFactor = (hLoop == hLoops - 1) ? hTail : hFactor;
                CopyInMultiRows(inputOffset, curkW, curhFactor);
                ComputeSingleArgmax<true, false>(curkW * curhFactor, curkW, kernelOffset, bufferOffset);
                inputOffset += curhFactor * Base::wOutput_;
                kernelOffset += curhFactor * Base::wOutput_;
            }
        } else {
            const int64_t wFactor = maxCount_;
            const int64_t wLoops = (curkW + wFactor - 1) / wFactor;
            const int64_t wTail = curkW - (wLoops - 1) * wFactor;

            for (int64_t hLoop = 0; hLoop < curkH; hLoop++) {
                int64_t inputOffset = curInOffset + hLoop * Base::wOutput_;
                int64_t kernelOffset = curOriginIndex + hLoop * Base::wOutput_;
                for (int64_t wLoop = 0; wLoop < wLoops; wLoop++) {
                    const int64_t curFactor = (wLoop == wLoops - 1) ? wTail : wFactor;
                    CopyInSingleRow(inputOffset, curFactor);
                    ComputeSingleArgmax<true, true>(curFactor, curkW, kernelOffset, bufferOffset);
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

        __VEC_SCOPE__ {
            MicroAPI::RegTensor<float> negInfVal;
            DuplicateNegInfReg<float>(negInfVal);
            MicroAPI::MaskReg pregOne = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::VL1>();
            StoreOneElement<float, float>(maxValAddr, negInfVal, pregOne, 0);

            MicroAPI::RegTensor<T2> negOneIndex;
            MicroAPI::Duplicate(negOneIndex, T2(-1));
            StoreOneElement<T2, T2>(argmaxAddr, negOneIndex, pregOne, bufferOffset);
        }
    }

    template <bool MERGE, bool SPLITKW>
    __aicore__ inline void ComputeSingleArgmax(
        int64_t dataCount, int64_t curKw, int64_t curOriginIndex, int64_t bufferOffset)
    {
        LocalTensor<T1> xLocal = inputQue_.DeQue<T1>();
        __local_mem__ T1* xLocalAddr = (__local_mem__ T1*)xLocal.GetPhyAddr();

        LocalTensor<T2> argmaxLocal = Base::argmaxBuf_.template Get<T2>();
        __local_mem__ T2* argmaxAddr = (__local_mem__ T2*)argmaxLocal.GetPhyAddr();

        LocalTensor<float> maxValLocal = maxValBuf_.template Get<float>();
        __local_mem__ float* maxValAddr = (__local_mem__ float*)maxValLocal.GetPhyAddr();

        int64_t adjustedCount = dataCount;
        union {
            float f;
            unsigned int i;
        } minValue;
        minValue.i = FLOAT32_NEG_INF;

        constexpr uint32_t repeatElm = platform::GetVRegSize() / sizeof(float);
        const uint16_t repeatTimes = CeilDivision(adjustedCount, static_cast<int64_t>(repeatElm));
        const uint32_t num = repeatTimes * repeatElm;
        const uint32_t padNum = num - static_cast<uint32_t>(adjustedCount);
        constexpr int32_t padIndex = -1;

        __VEC_SCOPE__ {
            DuplicateNegInf<T1>(xLocalAddr, padNum, adjustedCount);

            MicroAPI::RegTensor<float> res;
            MicroAPI::RegTensor<int32_t> resIndex;
            MicroAPI::RegTensor<int32_t> index;
            MicroAPI::RegTensor<float> vd0;
            MicroAPI::MaskReg cmpMaskNanReg;
            MicroAPI::MaskReg cmpMaskReg;
            MicroAPI::MaskReg maskAll = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();

            MicroAPI::Duplicate(resIndex, padIndex);
            MicroAPI::Duplicate(res, minValue.f);
            MicroAPI::Arange(index, 0);

            for (uint16_t i = 0; i < repeatTimes; i++) {
                uint32_t maskCount = repeatElm;
                if ((i + 1 == repeatTimes) && (padNum > 0)) {
                    maskCount = repeatElm - padNum;
                }
                MicroAPI::MaskReg p0 = MicroAPI::UpdateMask<uint32_t>(maskCount);
                MicroAPI::AddrReg offset = MicroAPI::CreateAddrReg<T1>(i, repeatElm);
                LoadOneTensor<T1>(xLocalAddr, vd0, p0, offset);
                MicroAPI::Compare<float, CMPMODE::NE>(cmpMaskNanReg, vd0, vd0, maskAll);
                MicroAPI::Compare<float, CMPMODE::GT>(cmpMaskReg, vd0, res, maskAll);
                MicroAPI::MaskXor(cmpMaskReg, cmpMaskReg, cmpMaskNanReg, maskAll);
                MicroAPI::Select(res, vd0, res, cmpMaskReg);
                MicroAPI::Select(resIndex, index, resIndex, cmpMaskReg);
                MicroAPI::Adds(index, index, repeatElm, maskAll);
            }

            ReduceMaxWithIndex<float>(res, index, res, resIndex, padIndex);

            MicroAPI::MaskReg pregOne = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::VL1>();
            MicroAPI::RegTensor<T2> realResIndex;
            CalcRealIndex<T2, SPLITKW>(realResIndex, index, curKw, Base::wOutput_, curOriginIndex);

            if constexpr (MERGE) {
                MicroAPI::RegTensor<T2> lastResIndex;
                LoadOneElement<T2, T2>(argmaxAddr, lastResIndex, pregOne, bufferOffset);

                MicroAPI::RegTensor<float> lastRes;
                LoadOneElement<float, float>(maxValAddr, lastRes, pregOne, 0);

                MicroAPI::MaskReg nanMaskReg;
                MicroAPI::MaskReg notNanMaskReg;
                MicroAPI::Compare<float, CMPMODE::NE>(nanMaskReg, res, res, maskAll);
                MicroAPI::Compare<float, CMPMODE::GT>(notNanMaskReg, res, lastRes, maskAll);
                MicroAPI::MaskXor(notNanMaskReg, notNanMaskReg, nanMaskReg, maskAll);
                MicroAPI::Select(res, res, lastRes, notNanMaskReg);
                MicroAPI::Select(realResIndex, realResIndex, lastResIndex, notNanMaskReg);
                MicroAPI::LocalMemBar<MicroAPI::MemType::VEC_LOAD, MicroAPI::MemType::VEC_STORE>();
            }

            StoreOneElement<T2, T2>(argmaxAddr, realResIndex, pregOne, bufferOffset);
            if constexpr (MERGE) {
                StoreOneElement<float, float>(maxValAddr, res, pregOne, 0);
            }
        }

        inputQue_.FreeTensor(xLocal);
    }
};

} // namespace MaxPoolGradNCHWBigKernelNameSpace
#endif // MAX_POOL_GRAD_BIG_KERNEL_H_