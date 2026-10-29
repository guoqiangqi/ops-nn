/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file max_pool_v3_grad_nchw_big_kernel.h
 * \brief MaxPoolV3Grad NCHW big-kernel template, 与小核模板(max_pool_v3_grad_nchw_small_kernel.h)对称。
 *        float类dtype完全复用MaxPoolGrad的float大核实现(继承MaxPoolGradNCHWBigKernel);
 *        整型dtype无法复用float的NaN比较/float累加语义, 在本文件按整型语义重写:
 *        1. 前向argmax重算: 整型严格大于比较(first-wins)+尾块掩码; 64位dtype的b64向量
 *           load/reduce无既有用例, 回退标量扫描。
 *        2. 后向梯度累加: 按原dtype位宽回绕累加, 等价于先int64累加再截断回写(与小核一致);
 *           b8经b16 lane相加后按低字节散射(模256回绕), b64以RegTraitNumTwo双寄存器承载。
 */

#ifndef MAX_POOL_V3_GRAD_NCHW_BIG_KERNEL_H_
#define MAX_POOL_V3_GRAD_NCHW_BIG_KERNEL_H_

#include <cstdint>
#include <type_traits>

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "max_pool_grad_struct.h"
#include "max_pool_grad_nchw_big_kernel.h"

namespace MaxPoolV3GradNCHWBigKernelNameSpace {
using namespace AscendC;
using MaxPoolGradWithArgmaxNHWCNameSpace::MaxPoolGradWithArgmaxNCHWTilingCommonData;
using MaxPoolGradNCHWBigKernelNameSpace::MaxPoolGradNCHWBigKernel;
using PoolBigKernelUtils::CalcRealIndex;
using PoolBigKernelUtils::LoadOneElement;
using PoolBigKernelUtils::ReduceMaxWithIndex;
using PoolBigKernelUtils::StoreOneElement;
using PoolGradCommon::GenInitial1DIndices;
using PoolUtils::Compute::FilterMask;
using PoolUtils::Index::IndexConvNchw;

constexpr int32_t INT_REPEAT_ELEMS = 64; // lane按32bit槽解包, 单次vector恒处理64个元素
constexpr uint16_t UINT8_HIGH_MASK = 0x00FF;

constexpr AscendC::Reg::CastTrait castTraitIntWiden = {
    AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::UNKNOWN, AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::UNKNOWN,
};

/*
 * 功能：整型大核前向的gather目标/比较类型与初始最小值映射(与小核NchwIntVecTraits对称)。
 * 说明：b8的gather只支持落入b16目标，因此8位数据统一提升到16位比较；
 *       primary模板仅为满足CCE对if constexpr丢弃分支的声明级实例化(非整型dtype不会调用成员)。
 */
template <typename T>
struct NchwIntBigVecTraits {
    using ComputeT = T;
    static constexpr T MinVal()
    {
        return T(0);
    }
};

template <>
struct NchwIntBigVecTraits<int8_t> {
    using ComputeT = int16_t;
    static constexpr int8_t MinVal()
    {
        return INT8_MIN;
    }
};

template <>
struct NchwIntBigVecTraits<uint8_t> {
    using ComputeT = uint16_t;
    static constexpr uint8_t MinVal()
    {
        return 0;
    }
};

template <>
struct NchwIntBigVecTraits<int16_t> {
    using ComputeT = int16_t;
    static constexpr int16_t MinVal()
    {
        return INT16_MIN;
    }
};

template <>
struct NchwIntBigVecTraits<uint16_t> {
    using ComputeT = uint16_t;
    static constexpr uint16_t MinVal()
    {
        return 0;
    }
};

template <>
struct NchwIntBigVecTraits<int32_t> {
    using ComputeT = int32_t;
    static constexpr int32_t MinVal()
    {
        return INT32_MIN;
    }
};

template <>
struct NchwIntBigVecTraits<uint32_t> {
    using ComputeT = uint32_t;
    static constexpr uint32_t MinVal()
    {
        return 0;
    }
};

template <>
struct NchwIntBigVecTraits<int64_t> {
    using ComputeT = int64_t; // 64位dtype前向走标量路径, ComputeT仅用于标量比较
    static constexpr int64_t MinVal()
    {
        return INT64_MIN;
    }
};

template <>
struct NchwIntBigVecTraits<uint64_t> {
    using ComputeT = uint64_t;
    static constexpr uint64_t MinVal()
    {
        return 0;
    }
};

/*
 * 功能：将T1窗口数据按64 lane解包加载并拓宽为ComputeT比较lane(<=32bit dtype)。
 */
template <typename T1, typename CMP_T>
__aicore__ inline void LoadOneIntTensor(const __ubuf__ void* input, AscendC::Reg::RegTensor<CMP_T>& dst,
                                        AscendC::Reg::MaskReg& preg, AscendC::Reg::AddrReg& offset)
{
    if constexpr (sizeof(T1) == 1) {
        AscendC::Reg::RegTensor<T1> xT1;
        AscendC::Reg::LoadAlign<T1, AscendC::Reg::LoadDist::DIST_UNPACK_B8>(xT1, (__ubuf__ T1*)input, offset);
        AscendC::Reg::Cast<CMP_T, T1, castTraitIntWiden>(dst, xT1, preg);
    } else if constexpr (sizeof(T1) == 2) {
        AscendC::Reg::RegTensor<T1> xT1;
        AscendC::Reg::LoadAlign<T1, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(xT1, (__ubuf__ T1*)input, offset);
        if constexpr (!std::is_same_v<T1, CMP_T>) {
            AscendC::Reg::Cast<CMP_T, T1, castTraitIntWiden>(dst, xT1, preg);
        } else {
            dst = (AscendC::Reg::RegTensor<CMP_T>&)xT1;
        }
    } else {
        AscendC::Reg::LoadAlign<T1>(dst, (__ubuf__ T1*)input, offset);
    }
}

template <typename TYPE_ORIG_X, const uint32_t IS_CHECK_RANGE>
class PoolGradNCHWBigKernelV3 : public MaxPoolGradNCHWBigKernel<TYPE_ORIG_X, IS_CHECK_RANGE> {
    using Base = MaxPoolGradNCHWBigKernel<TYPE_ORIG_X, IS_CHECK_RANGE>;
    using Traits = NchwIntBigVecTraits<TYPE_ORIG_X>;
    using ComputeT = typename Traits::ComputeT;
    static constexpr bool IS_B64_DTYPE = sizeof(TYPE_ORIG_X) == 8;

public:
    __aicore__ inline PoolGradNCHWBigKernelV3(TPipe& pipeIn, const MaxPoolGradWithArgmaxNCHWTilingCommonData& tilingData)
        : pipe_(pipeIn), tilingData_(tilingData)
    {}

    __aicore__ inline void Init(GM_ADDR orig_x, GM_ADDR orig_y, GM_ADDR grads, GM_ADDR y)
    {
        if constexpr (std::is_integral<TYPE_ORIG_X>::value) {
            Base::ParseTilingData(tilingData_);
            Base::blockIdx_ = GetBlockIdx();
            if (Base::blockIdx_ >= Base::usedCoreNum_) {
                return;
            }

            Base::curCoreProcessNum_ = (Base::blockIdx_ + 1 == Base::usedCoreNum_) ? Base::tailCoreProcessNum_ :
                                                                                     Base::normalCoreProcessNum_;

            Base::xGm_.SetGlobalBuffer((__gm__ TYPE_ORIG_X*)orig_x);
            Base::gradGm_.SetGlobalBuffer((__gm__ TYPE_ORIG_X*)grads);
            Base::yGm_.SetGlobalBuffer((__gm__ TYPE_ORIG_X*)y);

            Base::inHW_ = Base::hOutput_ * Base::wOutput_;
            int64_t maxCountBySize = Base::inputBufferSize_ / static_cast<int64_t>(sizeof(TYPE_ORIG_X));
            Base::maxCount_ = (maxCountBySize < 1) ? 1 : maxCountBySize;

            const int64_t forwardStageBufferSize =
                Base::inputBufferSize_ * MaxPoolGradNCHWBigKernelNameSpace::BK_BUFFER_NUM +
                MaxPoolGradNCHWBigKernelNameSpace::MERGE_BUF_ALIGN;
            const int64_t backwardStageBufferSize = Base::gradBufferSize_ *
                                                        MaxPoolGradNCHWBigKernelNameSpace::BK_BUFFER_NUM +
                                                    Base::outputBufferSize_ *
                                                        MaxPoolGradNCHWBigKernelNameSpace::BK_BUFFER_NUM;
            Base::totalStageBufferSize_ = (forwardStageBufferSize > backwardStageBufferSize) ?
                                              forwardStageBufferSize :
                                              backwardStageBufferSize;

            pipe_.InitBuffer(Base::argmaxBuf_, Base::argmaxBufferSize_);
            pipe_.InitBuffer(Base::helpBuf_, MaxPoolGradNCHWBackwardBaseNameSpace::HELP_BUFFER);
            pipe_.InitBufPool(Base::forwardBufPool_, static_cast<uint32_t>(Base::totalStageBufferSize_));
            pipe_.InitBufPool(Base::backwardBufPool_, static_cast<uint32_t>(Base::totalStageBufferSize_),
                              Base::forwardBufPool_);
        } else {
            Base::Init(orig_x, orig_y, grads, y, pipe_, tilingData_);
        }
    }

    __aicore__ inline void Process()
    {
        if constexpr (std::is_integral<TYPE_ORIG_X>::value) {
            ProcessInt();
        } else {
            Base::Process();
        }
    }

private:
    TPipe& pipe_;
    const MaxPoolGradWithArgmaxNCHWTilingCommonData& tilingData_;

private:
    __aicore__ inline void ProcessInt()
    {
        if (Base::blockIdx_ >= Base::usedCoreNum_) {
            return;
        }

        for (int64_t loopNum = 0; loopNum < Base::curCoreProcessNum_; ++loopNum) {
            Base::ScalarCompute(loopNum);

            if (Base::hArgmaxActual_ <= 0 || Base::wArgmaxActual_ <= 0) {
                Base::InitBackwardStageBuffers();
                Base::ProcessNoArgmaxBlock();
                Base::backwardBufPool_.Reset();
                continue;
            }

            Base::InitForwardStageBuffers();
            ForwardComputeTileInt();
            Base::forwardBufPool_.Reset();

            Base::InitBackwardStageBuffers();
            Base::CopyInGrad();
            BackwardScatterInt();
            Base::CopyOut();
            Base::backwardBufPool_.Reset();
        }
    }

    __aicore__ inline void ForwardComputeTileInt()
    {
        LocalTensor<int32_t> argmaxLocal = Base::argmaxBuf_.template Get<int32_t>();
        if constexpr (IS_B64_DTYPE) {
            // 64位dtype前向为标量写, argmax初始化同样走标量, 避免向量写与标量写的乱序
            for (int64_t i = 0; i < Base::argmaxBufferSize_ / static_cast<int64_t>(sizeof(int32_t)); ++i) {
                argmaxLocal.SetValue(i, -1);
            }
        } else {
            Duplicate(argmaxLocal, int32_t(-1), Base::argmaxBufferSize_ / sizeof(int32_t));
            PipeBarrier<PIPE_ALL>();
        }

        const int64_t tileHW = Base::hArgmaxActual_ * Base::wArgmaxActual_;
        for (int64_t highIdx = 0; highIdx < Base::highAxisActual_; ++highIdx) {
            for (int64_t hIdx = 0; hIdx < Base::hArgmaxActual_; ++hIdx) {
                for (int64_t wIdx = 0; wIdx < Base::wArgmaxActual_; ++wIdx) {
                    int64_t curkH = 0;
                    int64_t curkW = 0;
                    int64_t curInOffset = 0;
                    int64_t curOriginIndex = 0;
                    Base::CalcKernelSize(highIdx, hIdx, wIdx, curkH, curkW, curInOffset, curOriginIndex);

                    if (curkH <= 0 || curkW <= 0) {
                        continue;
                    }

                    const int64_t bufferOffset = highIdx * tileHW + hIdx * Base::wArgmaxActual_ + wIdx;
                    if (curkH * curkW <= Base::maxCount_) {
                        NoSplitKernelProcessInt(curkH, curkW, curInOffset, curOriginIndex, bufferOffset);
                    } else {
                        SplitKernelProcessInt(curkH, curkW, curInOffset, curOriginIndex, bufferOffset);
                    }
                    PipeBarrier<PIPE_ALL>();
                }
            }
        }
    }

    __aicore__ inline void NoSplitKernelProcessInt(int64_t curkH, int64_t curkW, int64_t curInOffset,
                                                   int64_t curOriginIndex, int64_t bufferOffset)
    {
        Base::CopyInMultiRows(curInOffset, curkW, curkH);
        ComputeArgmax<false, false>(curkW * curkH, curkW, curOriginIndex, bufferOffset);
    }

    __aicore__ inline void SplitKernelProcessInt(int64_t curkH, int64_t curkW, int64_t curInOffset,
                                                 int64_t curOriginIndex, int64_t bufferOffset)
    {
        InitMergeBufferInt(bufferOffset, curOriginIndex);

        if (curkW <= 0 || curkH <= 0 || Base::maxCount_ <= 0) {
            return;
        }

        if (curkW <= Base::maxCount_) {
            const int64_t hFactor = Base::maxCount_ / ((curkW > 0) ? curkW : 1);
            const int64_t hLoops = (curkH + hFactor - 1) / hFactor;
            const int64_t hTail = curkH - (hLoops - 1) * hFactor;

            int64_t inputOffset = curInOffset;
            int64_t kernelOffset = curOriginIndex;
            for (int64_t hLoop = 0; hLoop < hLoops; ++hLoop) {
                const int64_t curhFactor = (hLoop == hLoops - 1) ? hTail : hFactor;
                Base::CopyInMultiRows(inputOffset, curkW, curhFactor);
                ComputeArgmax<true, false>(curkW * curhFactor, ((curkW > 0) ? curkW : 1), kernelOffset, bufferOffset);
                PipeBarrier<PIPE_ALL>();
                inputOffset += curhFactor * Base::wOutput_;
                kernelOffset += curhFactor * Base::wOutput_;
            }
        } else {
            const int64_t hLoops = curkH;
            const int64_t wFactor = Base::maxCount_;
            const int64_t wLoops = (curkW + wFactor - 1) / wFactor;
            const int64_t wTail = curkW - (wLoops - 1) * wFactor;

            for (int64_t hLoop = 0; hLoop < hLoops; ++hLoop) {
                int64_t inputOffset = curInOffset + hLoop * Base::wOutput_;
                int64_t kernelOffset = curOriginIndex + hLoop * Base::wOutput_;
                for (int64_t wLoop = 0; wLoop < wLoops; ++wLoop) {
                    const int64_t curFactor = (wLoop == wLoops - 1) ? wTail : wFactor;
                    Base::CopyInSingleRow(inputOffset, curFactor);
                    ComputeArgmax<true, true>(curFactor, ((curkW > 0) ? curkW : 1), kernelOffset, bufferOffset);
                    PipeBarrier<PIPE_ALL>();
                    inputOffset += curFactor;
                    kernelOffset += curFactor;
                }
            }
        }
    }

    __aicore__ inline void InitMergeBufferInt(int64_t bufferOffset, int64_t initIndex)
    {
        LocalTensor<int32_t> argmaxLocal = Base::argmaxBuf_.template Get<int32_t>();
        if constexpr (IS_B64_DTYPE) {
            // 64位dtype: 标量维护跨chunk的运行最大值
            LocalTensor<TYPE_ORIG_X> maxValLocal = Base::maxValBuf_.template Get<TYPE_ORIG_X>();
            maxValLocal.SetValue(0, Traits::MinVal());
            argmaxLocal.SetValue(bufferOffset, static_cast<int32_t>(initIndex));
            return;
        }

        __local_mem__ int32_t* argmaxAddr = (__local_mem__ int32_t*)argmaxLocal.GetPhyAddr();
        __local_mem__ ComputeT* maxValAddr = (__local_mem__ ComputeT*)Base::maxValBuf_.template Get<ComputeT>().GetPhyAddr();

        __VEC_SCOPE__
        {
            AscendC::Reg::RegTensor<ComputeT> minValReg;
            AscendC::Reg::Duplicate(minValReg, static_cast<ComputeT>(Traits::MinVal()));
            AscendC::Reg::MaskReg pregOne = AscendC::Reg::CreateMask<ComputeT, AscendC::Reg::MaskPattern::VL1>();

            AscendC::Reg::RegTensor<int32_t> initResIndex;
            AscendC::Reg::Duplicate(initResIndex, static_cast<int32_t>(initIndex));
            StoreOneElement<int32_t, int32_t>(argmaxAddr, initResIndex, pregOne, static_cast<uint32_t>(bufferOffset));
            StoreOneElement<ComputeT, ComputeT>(maxValAddr, minValReg, pregOne, 0);
        }
        PipeBarrier<PIPE_ALL>();
    }

    /*
     * 功能：单个chunk的argmax重算分发。<=32bit dtype走向量路径, 64bit dtype走标量路径。
     */
    template <bool MERGE, bool SPLITKW>
    __aicore__ inline void ComputeArgmax(int64_t dataCount, int64_t curKw, int64_t curOriginIndex,
                                         int64_t bufferOffset)
    {
        if constexpr (IS_B64_DTYPE) {
            ComputeArgmaxScalar<MERGE, SPLITKW>(dataCount, curKw, curOriginIndex, bufferOffset);
        } else {
            ComputeArgmaxVec<MERGE, SPLITKW>(dataCount, curKw, curOriginIndex, bufferOffset);
        }
    }

    /*
     * 功能：<=32bit dtype的向量argmax重算。整型严格大于比较(first-wins), 尾块以掩码屏蔽
     *       (无效lane保持初始最小值, 不参与归约, 与float版padding语义等价);
     *       复用的ReduceMaxWithIndex中NaN路径对整型天然惰性; 跨chunk合并在严格大于时替换。
     */
    template <bool MERGE, bool SPLITKW>
    __aicore__ inline void ComputeArgmaxVec(int64_t dataCount, int64_t curKw, int64_t curOriginIndex,
                                            int64_t bufferOffset)
    {
        LocalTensor<TYPE_ORIG_X> xLocal = Base::inputQue_.template DeQue<TYPE_ORIG_X>();
        __local_mem__ TYPE_ORIG_X* xLocalAddr = (__local_mem__ TYPE_ORIG_X*)xLocal.GetPhyAddr();

        LocalTensor<int32_t> argmaxLocal = Base::argmaxBuf_.template Get<int32_t>();
        __local_mem__ int32_t* argmaxAddr = (__local_mem__ int32_t*)argmaxLocal.GetPhyAddr();

        __local_mem__ ComputeT* maxValAddr = (__local_mem__ ComputeT*)Base::maxValBuf_.template Get<ComputeT>().GetPhyAddr();

        const uint16_t repeatTimes = static_cast<uint16_t>((dataCount + INT_REPEAT_ELEMS - 1) / INT_REPEAT_ELEMS);

        __VEC_SCOPE__
        {
            AscendC::Reg::RegTensor<ComputeT> res;
            AscendC::Reg::RegTensor<int32_t> resIndex;
            AscendC::Reg::RegTensor<int32_t> index;
            AscendC::Reg::RegTensor<ComputeT> vd0;

            AscendC::Reg::MaskReg cmpMaskReg;
            AscendC::Reg::MaskReg maskAll = AscendC::Reg::CreateMask<ComputeT, AscendC::Reg::MaskPattern::ALL>();

            const ComputeT initMin = static_cast<ComputeT>(Traits::MinVal());
            AscendC::Reg::Duplicate(resIndex, int32_t(-1));
            AscendC::Reg::Duplicate(res, initMin);
            AscendC::Reg::Arange(index, 0);

            for (uint16_t i = 0; i < repeatTimes; ++i) {
                // 尾块掩码: 仅比较有效lane, 无效lane保持初始最小值
                const uint32_t validCount = static_cast<uint32_t>(
                    dataCount - static_cast<int64_t>(i) * INT_REPEAT_ELEMS > INT_REPEAT_ELEMS ?
                        INT_REPEAT_ELEMS :
                        dataCount - static_cast<int64_t>(i) * INT_REPEAT_ELEMS);
                uint32_t maskNum = validCount;
                AscendC::Reg::MaskReg p0 = AscendC::Reg::UpdateMask<ComputeT>(maskNum);
                AscendC::Reg::AddrReg offset = AscendC::Reg::CreateAddrReg<TYPE_ORIG_X>(i, INT_REPEAT_ELEMS);
                LoadOneIntTensor<TYPE_ORIG_X, ComputeT>(xLocalAddr, vd0, p0, offset);

                // 整型无NaN: 仅严格大于比较, 平局保留先扫描到的位置(first-wins)
                AscendC::Reg::Compare<ComputeT, CMPMODE::GT>(cmpMaskReg, vd0, res, p0);
                AscendC::Reg::Select(res, vd0, res, cmpMaskReg);
                AscendC::Reg::Select(resIndex, index, resIndex, cmpMaskReg);
                AscendC::Reg::Adds(index, index, INT_REPEAT_ELEMS, maskAll);
            }

            ReduceMaxWithIndex<ComputeT>(res, index, res, resIndex, int32_t(-1));

            AscendC::Reg::MaskReg pregOne = AscendC::Reg::CreateMask<ComputeT, AscendC::Reg::MaskPattern::VL1>();
            AscendC::Reg::RegTensor<int32_t> realResIndex;

            CalcRealIndex<int32_t, SPLITKW>(realResIndex, index, curKw, Base::wOutput_, curOriginIndex);

            if constexpr (MERGE) {
                AscendC::Reg::RegTensor<int32_t> lastResIndex;
                LoadOneElement<int32_t, int32_t>(argmaxAddr, lastResIndex, pregOne,
                                                 static_cast<uint32_t>(bufferOffset));

                AscendC::Reg::RegTensor<ComputeT> lastRes;
                LoadOneElement<ComputeT, ComputeT>(maxValAddr, lastRes, pregOne, 0);

                AscendC::Reg::MaskReg selReg;
                AscendC::Reg::Compare<ComputeT, CMPMODE::GT>(selReg, res, lastRes, maskAll);

                AscendC::Reg::Select(res, res, lastRes, selReg);
                AscendC::Reg::Select(realResIndex, realResIndex, lastResIndex, selReg);

                AscendC::Reg::LocalMemBar<AscendC::Reg::MemType::VEC_LOAD, AscendC::Reg::MemType::VEC_STORE>();
            }

            StoreOneElement<int32_t, int32_t>(argmaxAddr, realResIndex, pregOne,
                                              static_cast<uint32_t>(bufferOffset));
            if constexpr (MERGE) {
                StoreOneElement<ComputeT, ComputeT>(maxValAddr, res, pregOne, 0);
            }
        }

        PipeBarrier<PIPE_ALL>();
        Base::inputQue_.FreeTensor(xLocal);
    }

    /*
     * 功能：64bit dtype的标量argmax重算, 规避b64向量load/reduce语义不确定性。
     */
    template <bool MERGE, bool SPLITKW>
    __aicore__ inline void ComputeArgmaxScalar(int64_t dataCount, int64_t curKw, int64_t curOriginIndex,
                                               int64_t bufferOffset)
    {
        LocalTensor<TYPE_ORIG_X> xLocal = Base::inputQue_.template DeQue<TYPE_ORIG_X>();
        // MTE2搬运完成后标量才可读
        event_t eventMTE2ToS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_S));
        SetFlag<HardEvent::MTE2_S>(eventMTE2ToS);
        WaitFlag<HardEvent::MTE2_S>(eventMTE2ToS);

        __local_mem__ TYPE_ORIG_X* xLocalAddr = (__local_mem__ TYPE_ORIG_X*)xLocal.GetPhyAddr();

        LocalTensor<int32_t> argmaxLocal = Base::argmaxBuf_.template Get<int32_t>();
        LocalTensor<TYPE_ORIG_X> maxValLocal = Base::maxValBuf_.template Get<TYPE_ORIG_X>();

        TYPE_ORIG_X best = Traits::MinVal();
        int64_t bestOffset = 0;
        for (int64_t i = 0; i < dataCount; ++i) {
            TYPE_ORIG_X val = xLocalAddr[i];
            if (val > best) {
                best = val;
                bestOffset = i;
            }
        }

        int64_t flatIdx = curOriginIndex;
        if constexpr (SPLITKW) {
            flatIdx += bestOffset;
        } else {
            flatIdx += (bestOffset / curKw) * Base::wOutput_ + bestOffset % curKw;
        }

        if constexpr (MERGE) {
            if (best > maxValLocal.GetValue(0)) {
                maxValLocal.SetValue(0, best);
                argmaxLocal.SetValue(bufferOffset, static_cast<int32_t>(flatIdx));
            }
        } else {
            argmaxLocal.SetValue(bufferOffset, static_cast<int32_t>(flatIdx));
        }

        Base::inputQue_.FreeTensor(xLocal);
    }

    /*
     * 功能：后向梯度回散。y按原dtype位宽回绕累加, 等价于先int64累加再截断回写(与小核一致),
     *       无需窄化回写; b8经b16 lane相加后按低字节散射, b64以RegTraitNumTwo双寄存器承载。
     */
    __aicore__ inline void BackwardScatterInt()
    {
        const uint32_t calcCount = static_cast<uint32_t>(Base::outputBufferSize_) / sizeof(TYPE_ORIG_X);

        LocalTensor<TYPE_ORIG_X> yLocal = Base::outputQue_.template AllocTensor<TYPE_ORIG_X>();
        Duplicate(yLocal, TYPE_ORIG_X(0), calcCount);
        PipeBarrier<PIPE_ALL>();

        if constexpr (IS_B64_DTYPE) {
            // 前向标量写argmax对vector可见后才能gather
            event_t eventSVToV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_V));
            SetFlag<HardEvent::S_V>(eventSVToV);
            WaitFlag<HardEvent::S_V>(eventSVToV);
        }

        LocalTensor<TYPE_ORIG_X> gradLocal = Base::gradQue_.template DeQue<TYPE_ORIG_X>();
        LocalTensor<int32_t> argmaxLocal = Base::argmaxBuf_.template Get<int32_t>();
        __local_mem__ TYPE_ORIG_X* yAddr = (__local_mem__ TYPE_ORIG_X*)yLocal.GetPhyAddr();
        __local_mem__ TYPE_ORIG_X* gradAddr = (__local_mem__ TYPE_ORIG_X*)gradLocal.GetPhyAddr();
        __local_mem__ int32_t* argmaxAddr = (__local_mem__ int32_t*)argmaxLocal.GetPhyAddr();

        BackwardComputeInt(yAddr, gradAddr, argmaxAddr);
        PipeBarrier<PIPE_ALL>();

        Base::outputQue_.EnQue(yLocal);
        Base::gradQue_.FreeTensor(gradLocal);
    }

    /*
     * 功能：沿用float版singleLine的wProBatchSize跨步lane结构:
     *       相邻lane窗口间隔>=kernel宽, 保证单次vector内y目标地址互不相交,
     *       避免gather-add-scatter的丢失更新; 跨调用可见性由overlap时的LocalMemBar保证。
     */
    __aicore__ inline void BackwardComputeInt(__local_mem__ TYPE_ORIG_X* yAddr, __local_mem__ TYPE_ORIG_X* gradAddr,
                                               __local_mem__ int32_t* argmaxAddr)
    {
        const int64_t wOutput = Base::wOutput_;
        const int64_t hOutputActual = Base::hOutputActual_;
        const int64_t wOutputActual = Base::wOutputActual_;
        const int64_t wOutputAligned = Base::wOutputAligned_;
        const uint16_t highAxisActual = static_cast<uint16_t>(Base::highAxisActual_);
        const int64_t curHIndex = Base::hAxisIndex_ * Base::hOutputInner_;
        const int64_t curWIndex = Base::wAxisIndex_ * Base::wOutputInner_;
        const int64_t wArgmaxActual = Base::wArgmaxActual_;
        const int64_t wArgmaxAligned = Base::wArgmaxAligned_;
        const uint16_t hArgmaxActual = static_cast<uint16_t>(Base::hArgmaxActual_);
        const uint16_t wProBatchSize = static_cast<uint16_t>(Base::curWProBatchSize_);

        const uint32_t wFullBatchCount = static_cast<uint32_t>(wArgmaxActual / wProBatchSize);
        const uint16_t computeSize = INT_REPEAT_ELEMS;
        const uint16_t repeatTimes = static_cast<uint16_t>(wFullBatchCount / computeSize);
        const int64_t wRemain = wArgmaxActual - repeatTimes * wProBatchSize * computeSize;
        const uint32_t wRemainBatchCount = static_cast<uint32_t>(wRemain / wProBatchSize);
        const uint16_t wRemainTail = static_cast<uint16_t>(wRemain % wProBatchSize);

        const uint32_t one = 1;
        const uint32_t all = computeSize;

        __VEC_SCOPE__
        {
            AscendC::Reg::RegTensor<int32_t> zeroConstReg;
            AscendC::Reg::RegTensor<int32_t> wMaxReg;
            AscendC::Reg::RegTensor<int32_t> hMaxReg;
            if constexpr (IS_CHECK_RANGE == 1) {
                AscendC::Reg::Duplicate(zeroConstReg, int32_t(0));
                AscendC::Reg::Duplicate(wMaxReg, int32_t(wOutputActual));
                AscendC::Reg::Duplicate(hMaxReg, int32_t(hOutputActual));
            }

            AscendC::Reg::RegTensor<int32_t> wOutputConstReg;
            AscendC::Reg::Duplicate(wOutputConstReg, int32_t(wOutput));

            AscendC::Reg::RegTensor<uint32_t> initialRegIndex;
            AscendC::Reg::RegTensor<uint32_t> parallelRegIndex;

            AscendC::Reg::MaskReg allMaskU32 = AscendC::Reg::CreateMask<uint32_t, AscendC::Reg::MaskPattern::ALL>();

            GenInitial1DIndices((AscendC::Reg::RegTensor<int32_t>&)initialRegIndex, wProBatchSize);

            for (uint16_t highIdx = 0; highIdx < highAxisActual; ++highIdx) {
                const uint32_t highArgmaxOffset = highIdx * hArgmaxActual * wArgmaxAligned;
                const uint32_t highOutputOffset = highIdx * hOutputActual * wOutputAligned;
                for (uint16_t hIdx = 0; hIdx < hArgmaxActual; hIdx++) {
                    for (uint16_t wRepeatIdx = 0; wRepeatIdx < repeatTimes; wRepeatIdx++) {
                        for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                            const uint32_t offset = wBatchIdx + wRepeatIdx * computeSize * wProBatchSize +
                                                    hIdx * wArgmaxAligned + highArgmaxOffset;
                            AscendC::Reg::Adds(parallelRegIndex, initialRegIndex, offset, allMaskU32);
                            DoScatterSingle(all, yAddr, gradAddr, argmaxAddr, parallelRegIndex, wOutputConstReg,
                                            curHIndex, curWIndex, wOutputAligned, highOutputOffset, zeroConstReg,
                                            wMaxReg, hMaxReg);
                        }
                    }
                    // 尾段整batch, 用不满mask
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                        const uint32_t offset = wBatchIdx + repeatTimes * computeSize * wProBatchSize +
                                                hIdx * wArgmaxAligned + highArgmaxOffset;
                        AscendC::Reg::Adds(parallelRegIndex, initialRegIndex, offset, allMaskU32);
                        DoScatterSingle(wRemainBatchCount, yAddr, gradAddr, argmaxAddr, parallelRegIndex,
                                        wOutputConstReg, curHIndex, curWIndex, wOutputAligned, highOutputOffset,
                                        zeroConstReg, wMaxReg, hMaxReg);
                    }

                    // 尾段零散点
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; wBatchIdx++) {
                        const uint32_t offset = wBatchIdx + wRemainBatchCount * wProBatchSize +
                                                repeatTimes * computeSize * wProBatchSize + hIdx * wArgmaxAligned +
                                                highArgmaxOffset;
                        AscendC::Reg::Adds(parallelRegIndex, initialRegIndex, offset, allMaskU32);
                        DoScatterSingle(one, yAddr, gradAddr, argmaxAddr, parallelRegIndex, wOutputConstReg,
                                        curHIndex, curWIndex, wOutputAligned, highOutputOffset, zeroConstReg,
                                        wMaxReg, hMaxReg);
                    }
                }
            }
        }
    }

    /*
     * 功能：单次跨步lane的梯度回散(argmax换算与范围过滤复用公共原语)。
     *       8位: b16 lane gather相加后按低字节散射(模256回绕, 与小核一致);
     *       16位: u16索引gather; 32位: u32索引; 64位: RegTraitNumTwo双寄存器+NumTwo掩码。
     */
    __aicore__ inline void DoScatterSingle(uint32_t argmaxMaskCount, __local_mem__ TYPE_ORIG_X* yAddr,
                                           __local_mem__ TYPE_ORIG_X* gradAddr, __local_mem__ int32_t* argmaxAddr,
                                           AscendC::Reg::RegTensor<uint32_t>& parallelRegIndex,
                                           AscendC::Reg::RegTensor<int32_t>& wOutputConstReg, int64_t curHIndex,
                                           int64_t curWIndex, int32_t wOutputAligned, int32_t highOutputOffset,
                                           AscendC::Reg::RegTensor<int32_t>& zeroConstReg,
                                           AscendC::Reg::RegTensor<int32_t>& wMaxReg,
                                           AscendC::Reg::RegTensor<int32_t>& hMaxReg)
    {
        AscendC::Reg::RegTensor<int32_t> argmaxReg;
        AscendC::Reg::RegTensor<int32_t> hIndexReg;
        AscendC::Reg::RegTensor<int32_t> wIndexReg;

        uint32_t argmaxMask = argmaxMaskCount;
        AscendC::Reg::MaskReg pregArgmax = AscendC::Reg::UpdateMask<int32_t>(argmaxMask);

        AscendC::Reg::DataCopyGather(argmaxReg, argmaxAddr, parallelRegIndex, pregArgmax);

        IndexConvNchw<int32_t>(argmaxReg, hIndexReg, wIndexReg, wOutputConstReg, curHIndex, curWIndex, wOutputAligned,
                               highOutputOffset, 0, 0);

        if constexpr (sizeof(TYPE_ORIG_X) == 1) {
            // 8位: b16掩码过滤 + b16 lane相加 + 低字节散射
            AscendC::Reg::RegTensor<uint16_t> yOffU16;
            AscendC::Reg::RegTensor<uint16_t> gradOffU16;
            AscendC::Reg::Pack(yOffU16, (AscendC::Reg::RegTensor<int32_t>&)argmaxReg);
            AscendC::Reg::Pack(gradOffU16, parallelRegIndex);
            uint32_t count16 = argmaxMaskCount;
            AscendC::Reg::MaskReg mask16 = AscendC::Reg::UpdateMask<int16_t>(count16);
            if constexpr (IS_CHECK_RANGE == 1) {
                AscendC::Reg::RegTensor<uint16_t> hLocU16;
                AscendC::Reg::RegTensor<uint16_t> wLocU16;
                AscendC::Reg::Pack(hLocU16, hIndexReg);
                AscendC::Reg::Pack(wLocU16, wIndexReg);
                FilterIntMask16(mask16, (AscendC::Reg::RegTensor<int16_t>&)hLocU16,
                                (AscendC::Reg::RegTensor<int16_t>&)wLocU16, static_cast<int32_t>(Base::hOutputActual_),
                                static_cast<int32_t>(Base::wOutputActual_));
            }
            if (Base::isOverlap_) {
                AscendC::Reg::LocalMemBar<AscendC::Reg::MemType::VEC_STORE, AscendC::Reg::MemType::VEC_LOAD>();
            }

            AscendC::Reg::RegTensor<int16_t> yReg;
            AscendC::Reg::RegTensor<int16_t> gradReg;
            AscendC::Reg::DataCopyGather(yReg, yAddr, yOffU16, mask16);
            AscendC::Reg::DataCopyGather(gradReg, gradAddr, gradOffU16, mask16);
            // b8 的 scatter 按 b16 掩码取每个 lane 的低字节写回，等价于模 256 回绕，
            // 无需 Cast/Pack 改变 lane 映射(与小核一致)。
            AscendC::Reg::Add(yReg, yReg, gradReg, mask16);
            AscendC::Reg::DataCopyScatter((__local_mem__ int8_t*)yAddr, (AscendC::Reg::RegTensor<int8_t>&)yReg, yOffU16,
                                          mask16);
        } else if constexpr (sizeof(TYPE_ORIG_X) == 2) {
            // 16位: u16索引gather + 原位宽回绕累加
            AscendC::Reg::RegTensor<uint16_t> yOffU16;
            AscendC::Reg::RegTensor<uint16_t> gradOffU16;
            AscendC::Reg::Pack(yOffU16, (AscendC::Reg::RegTensor<int32_t>&)argmaxReg);
            AscendC::Reg::Pack(gradOffU16, parallelRegIndex);
            uint32_t count16 = argmaxMaskCount;
            AscendC::Reg::MaskReg mask16 = AscendC::Reg::UpdateMask<TYPE_ORIG_X>(count16);
            if constexpr (IS_CHECK_RANGE == 1) {
                AscendC::Reg::RegTensor<uint16_t> hLocU16;
                AscendC::Reg::RegTensor<uint16_t> wLocU16;
                AscendC::Reg::Pack(hLocU16, hIndexReg);
                AscendC::Reg::Pack(wLocU16, wIndexReg);
                FilterIntMask16(mask16, (AscendC::Reg::RegTensor<int16_t>&)hLocU16,
                                (AscendC::Reg::RegTensor<int16_t>&)wLocU16, static_cast<int32_t>(Base::hOutputActual_),
                                static_cast<int32_t>(Base::wOutputActual_));
            }
            if (Base::isOverlap_) {
                AscendC::Reg::LocalMemBar<AscendC::Reg::MemType::VEC_STORE, AscendC::Reg::MemType::VEC_LOAD>();
            }

            AscendC::Reg::RegTensor<TYPE_ORIG_X> yReg;
            AscendC::Reg::RegTensor<TYPE_ORIG_X> gradReg;
            AscendC::Reg::DataCopyGather(yReg, yAddr, yOffU16, mask16);
            AscendC::Reg::DataCopyGather(gradReg, gradAddr, gradOffU16, mask16);
            AscendC::Reg::Add(yReg, yReg, gradReg, mask16);
            AscendC::Reg::DataCopyScatter(yAddr, yReg, yOffU16, mask16);
        } else if constexpr (sizeof(TYPE_ORIG_X) == 4) {
            if constexpr (IS_CHECK_RANGE == 1) {
                FilterMask(pregArgmax, hIndexReg, wIndexReg, zeroConstReg, wMaxReg, hMaxReg);
            }
            if (Base::isOverlap_) {
                AscendC::Reg::LocalMemBar<AscendC::Reg::MemType::VEC_STORE, AscendC::Reg::MemType::VEC_LOAD>();
            }

            AscendC::Reg::RegTensor<TYPE_ORIG_X> yReg;
            AscendC::Reg::RegTensor<TYPE_ORIG_X> gradReg;
            AscendC::Reg::DataCopyGather(yReg, yAddr, (AscendC::Reg::RegTensor<uint32_t>&)argmaxReg, pregArgmax);
            AscendC::Reg::DataCopyGather(gradReg, gradAddr, parallelRegIndex, pregArgmax);
            AscendC::Reg::Add(yReg, yReg, gradReg, pregArgmax);
            AscendC::Reg::DataCopyScatter(yAddr, yReg, (AscendC::Reg::RegTensor<uint32_t>&)argmaxReg, pregArgmax);
        } else {
            // 64位: RegTraitNumTwo双寄存器 + NumTwo掩码(与小核一致)
            uint32_t count64 = argmaxMaskCount;
            AscendC::Reg::MaskReg mask64 = AscendC::Reg::UpdateMask<TYPE_ORIG_X, AscendC::Reg::RegTraitNumTwo>(count64);
            if constexpr (IS_CHECK_RANGE == 1) {
                FilterMask(mask64, hIndexReg, wIndexReg, zeroConstReg, wMaxReg, hMaxReg);
            }
            if (Base::isOverlap_) {
                AscendC::Reg::LocalMemBar<AscendC::Reg::MemType::VEC_STORE, AscendC::Reg::MemType::VEC_LOAD>();
            }

            AscendC::Reg::RegTensor<TYPE_ORIG_X, AscendC::Reg::RegTraitNumTwo> yReg;
            AscendC::Reg::RegTensor<TYPE_ORIG_X, AscendC::Reg::RegTraitNumTwo> gradReg;
            AscendC::Reg::DataCopyGather(yReg, yAddr, (AscendC::Reg::RegTensor<uint32_t>&)argmaxReg, mask64);
            AscendC::Reg::DataCopyGather(gradReg, gradAddr, parallelRegIndex, mask64);
            AscendC::Reg::Add(yReg, yReg, gradReg, mask64);
            AscendC::Reg::DataCopyScatter(yAddr, yReg, (AscendC::Reg::RegTensor<uint32_t>&)argmaxReg, mask64);
        }
    }

    /*
     * 功能：b16掩码的范围过滤(与小核FilterIntMask16一致), 供8/16位散射路径使用。
     */
    __aicore__ inline void FilterIntMask16(AscendC::Reg::MaskReg& preg, AscendC::Reg::RegTensor<int16_t>& hLoc,
                                           AscendC::Reg::RegTensor<int16_t>& wLoc, int32_t hMax, int32_t wMax)
    {
        AscendC::Reg::RegTensor<int16_t> zeroReg;
        AscendC::Reg::RegTensor<int16_t> hMaxReg;
        AscendC::Reg::RegTensor<int16_t> wMaxReg;
        AscendC::Reg::MaskReg gtMask = AscendC::Reg::CreateMask<int16_t, AscendC::Reg::MaskPattern::ALL>();
        AscendC::Reg::MaskReg allMask = AscendC::Reg::CreateMask<int16_t, AscendC::Reg::MaskPattern::ALL>();
        AscendC::Reg::Duplicate(zeroReg, int16_t(0));
        AscendC::Reg::Duplicate(hMaxReg, static_cast<int16_t>(hMax));
        AscendC::Reg::Duplicate(wMaxReg, static_cast<int16_t>(wMax));
        AscendC::Reg::Compare<int16_t, CMPMODE::GE>(gtMask, hLoc, zeroReg, preg);
        AscendC::Reg::Compare<int16_t, CMPMODE::GT>(gtMask, hMaxReg, hLoc, gtMask);
        AscendC::Reg::Compare<int16_t, CMPMODE::GE>(gtMask, wLoc, zeroReg, gtMask);
        AscendC::Reg::Compare<int16_t, CMPMODE::GT>(gtMask, wMaxReg, wLoc, gtMask);
        AscendC::Reg::MaskAnd(preg, preg, gtMask, allMask);
    }
};

} // namespace MaxPoolV3GradNCHWBigKernelNameSpace

#endif // MAX_POOL_V3_GRAD_NCHW_BIG_KERNEL_H_
