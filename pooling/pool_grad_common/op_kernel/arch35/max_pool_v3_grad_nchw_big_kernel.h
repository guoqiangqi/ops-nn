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
 *        1. 前向argmax重算: 加载后统一拓宽到b32比较域(与float的half->float路径同构, 掩码粒度一致);
 *           b8加载扩展方向未在接口层约定, 先截位到0..255再做数值映射(与小核一致);
 *           64位dtype的b64向量load/reduce无既有用例, 回退标量扫描;
 *           b8向量加载在chunk扫描布局下语义不确定, 同样回退标量。
 *        2. 后向梯度累加: 按原dtype位宽回绕累加, 等价于先int64累加再截断回写(与小核一致);
 *           后向与合并初始化以simd-vf规范实现(__simd_vf__/__simd_callee__显式传参, 类内声明类外定义);
 *           前向argmax重算保留__VEC_SCOPE__(其VF化实测踩中工具链限制, 见ComputeArgmaxVec注释);
 *           argmax tile按wArgmaxActual行距、grad tile按wArgmaxAligned行距分别取数(与float双索引一致);
 *           b8经b16 lane相加后按低字节散射(模256回绕), b64走标量逐窗口回散(向量化NumTwo与
 *           手工u32半字两种实现实测落点不可靠), b64的y/grad tile行距按输入dtype 32B块对齐修正
 *           (基类max()公式按index dtype粒度, 仅64bit dtype下与DataCopyPad实际行距不一致)。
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
using PoolBigKernelUtils::CalcRealIndexVF;
using PoolBigKernelUtils::LoadOneElement;
using PoolBigKernelUtils::LoadOneElementVF;
using PoolBigKernelUtils::ReduceMaxWithIndex;
using PoolBigKernelUtils::ReduceMaxWithIndexVF;
using PoolBigKernelUtils::StoreOneElement;
using PoolBigKernelUtils::StoreOneElementVF;
using PoolUtils::Compute::FilterMaskVF;
using PoolUtils::Index::GenInitial1DIndicesVF;

// 大小核分发阈值(ksize元素数), 与op_host侧KSIZE_THRESHOLD保持一致:
// 统一tiling模板按此值分流缓冲公式, kernel入口按tiling数据中的ksize运行时分发实现
constexpr int64_t V3_GRAD_KSIZE_THRESHOLD = 128;

constexpr int32_t INT_REPEAT_ELEMS = 64; // lane按32bit槽解包, 单次vector恒处理64个元素
constexpr uint16_t UINT8_HIGH_MASK = 0x00FF;
constexpr uint16_t UINT8_SIGN_BIT = 0x0080;

constexpr AscendC::Reg::CastTrait castTraitIntWiden = {
    AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::UNKNOWN, AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::UNKNOWN,
};

/*
 * 功能：整型大核前向的b32比较域类型与初始最小值映射(与小核NchwIntVecTraits对称)。
 * 说明：比较/归约统一在b32域进行, 掩码粒度与float路径完全一致;
 *       primary模板仅为满足CCE对if constexpr丢弃分支的声明级实例化(非整型dtype不会调用成员)。
 */
template <typename T>
struct NchwIntBigVecTraits {
    using WideT = T;
    static constexpr bool MASK_8BIT = false;
    static constexpr bool SIGN_8BIT = false;
    static constexpr T WideMin()
    {
        return T(0);
    }
    static constexpr T MinVal()
    {
        return T(0);
    }
};

template <>
struct NchwIntBigVecTraits<int8_t> {
    using WideT = int32_t;
    static constexpr bool MASK_8BIT = true;
    static constexpr bool SIGN_8BIT = true;
    static constexpr int32_t WideMin()
    {
        return INT32_MIN;
    }
    static constexpr int8_t MinVal()
    {
        return INT8_MIN;
    }
};

template <>
struct NchwIntBigVecTraits<uint8_t> {
    using WideT = uint32_t;
    static constexpr bool MASK_8BIT = true;
    static constexpr bool SIGN_8BIT = false;
    static constexpr uint32_t WideMin()
    {
        return 0;
    }
    static constexpr uint8_t MinVal()
    {
        return 0;
    }
};

template <>
struct NchwIntBigVecTraits<int16_t> {
    using WideT = int32_t;
    static constexpr bool MASK_8BIT = false;
    static constexpr bool SIGN_8BIT = false;
    static constexpr int32_t WideMin()
    {
        return INT32_MIN;
    }
    static constexpr int16_t MinVal()
    {
        return INT16_MIN;
    }
};

template <>
struct NchwIntBigVecTraits<uint16_t> {
    using WideT = uint32_t;
    static constexpr bool MASK_8BIT = false;
    static constexpr bool SIGN_8BIT = false;
    static constexpr uint32_t WideMin()
    {
        return 0;
    }
    static constexpr uint16_t MinVal()
    {
        return 0;
    }
};

template <>
struct NchwIntBigVecTraits<int32_t> {
    using WideT = int32_t;
    static constexpr bool MASK_8BIT = false;
    static constexpr bool SIGN_8BIT = false;
    static constexpr int32_t WideMin()
    {
        return INT32_MIN;
    }
    static constexpr int32_t MinVal()
    {
        return INT32_MIN;
    }
};

template <>
struct NchwIntBigVecTraits<uint32_t> {
    using WideT = uint32_t;
    static constexpr bool MASK_8BIT = false;
    static constexpr bool SIGN_8BIT = false;
    static constexpr uint32_t WideMin()
    {
        return 0;
    }
    static constexpr uint32_t MinVal()
    {
        return 0;
    }
};

template <>
struct NchwIntBigVecTraits<int64_t> {
    using WideT = int64_t; // 64位dtype前向走标量路径, WideT仅用于标量比较
    static constexpr bool MASK_8BIT = false;
    static constexpr bool SIGN_8BIT = false;
    static constexpr int64_t WideMin()
    {
        return INT64_MIN;
    }
    static constexpr int64_t MinVal()
    {
        return INT64_MIN;
    }
};

template <>
struct NchwIntBigVecTraits<uint64_t> {
    using WideT = uint64_t;
    static constexpr bool MASK_8BIT = false;
    static constexpr bool SIGN_8BIT = false;
    static constexpr uint64_t WideMin()
    {
        return 0;
    }
    static constexpr uint64_t MinVal()
    {
        return 0;
    }
};

template <typename TYPE_ORIG_X, const uint32_t IS_CHECK_RANGE>
class PoolGradNCHWBigKernelV3 : public MaxPoolGradNCHWBigKernel<TYPE_ORIG_X, IS_CHECK_RANGE> {
    using Base = MaxPoolGradNCHWBigKernel<TYPE_ORIG_X, IS_CHECK_RANGE>;
    using Traits = NchwIntBigVecTraits<TYPE_ORIG_X>;
    using WideT = typename Traits::WideT;
    // b8归一化的中间b16域
    using MidT = std::conditional_t<std::is_same_v<WideT, uint32_t>, uint16_t, int16_t>;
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
    /*
     * 功能: 大核整型死tile输出(全零)落盘。
     * 说明: 不复用基类ProcessNoArgmaxBlock, 差异有二——
     *   1) MTE3_S事件排空: 前一tile的y拷出(MTE3,异步)未读完后, 本tile清零不得抢入
     *      同一双缓冲槽(基类free-event经S侧SetFlag立即置位, 不保证MTE3排空);
     *   2) GM落点从Init期稳定成员+loopNum本地重算: hAxisIndex_/wAxisIndex_等每tile
     *      重算成员存在store->load延迟可见性, 前tile为FULL时本tile读到前tile值,
     *      零填拷贝落错区域会抹掉前tile输出(基类CopyOut直读成员受此影响)。
     */
    __aicore__ inline void ProcessNoArgmaxBlockInt(int64_t loopNum)
    {
        const uint32_t calcCount = static_cast<uint32_t>(Base::outputBufferSize_) / sizeof(TYPE_ORIG_X);
        const int64_t baseBlockIdx = Base::blockIdx_ * Base::normalCoreProcessNum_ + loopNum;
        const int64_t highIdx = baseBlockIdx / (Base::hOutputOuter_ * Base::wOutputOuter_);
        const int64_t tempTail = baseBlockIdx % (Base::hOutputOuter_ * Base::wOutputOuter_);
        const int64_t hIdx = tempTail / Base::wOutputOuter_;
        const int64_t wIdx = tempTail % Base::wOutputOuter_;
        const int64_t hOutAct = (hIdx == Base::hOutputOuter_ - 1) ? Base::hOutputTail_ : Base::hOutputInner_;
        const int64_t wOutAct = (wIdx == Base::wOutputOuter_ - 1) ? Base::wOutputTail_ : Base::wOutputInner_;
        const int64_t highAct = (highIdx == Base::highAxisOuter_ - 1) ? Base::highAxisTail_ : Base::highAxisInner_;
        const int64_t wAligned = (wOutAct + Base::MAX_DATA_NUM_IN_ONE_BLOCK - 1) /
                                 Base::MAX_DATA_NUM_IN_ONE_BLOCK * Base::MAX_DATA_NUM_IN_ONE_BLOCK;

        {
            event_t eventMte3Drain = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_S));
            SetFlag<HardEvent::MTE3_S>(eventMte3Drain);
            WaitFlag<HardEvent::MTE3_S>(eventMte3Drain);
        }
        LocalTensor<TYPE_ORIG_X> yLocal = Base::outputQue_.template AllocTensor<TYPE_ORIG_X>();
        Duplicate(yLocal, TYPE_ORIG_X(0), calcCount);
        Base::outputQue_.EnQue(yLocal);
        LocalTensor<TYPE_ORIG_X> yOut = Base::outputQue_.template DeQue<TYPE_ORIG_X>();
        const int64_t outPlane = Base::hOutput_ * Base::wOutput_;
        const int64_t gmOff = highIdx * Base::highAxisInner_ * outPlane +
                              hIdx * Base::hOutputInner_ * Base::wOutput_ + wIdx * Base::wOutputInner_;
        LoopModeParams lp;
        lp.loop1Size = highAct;
        lp.loop1SrcStride = hOutAct * wAligned * sizeof(TYPE_ORIG_X);
        lp.loop1DstStride = outPlane * sizeof(TYPE_ORIG_X);
        lp.loop2Size = 1;
        lp.loop2SrcStride = 0;
        lp.loop2DstStride = 0;
        SetLoopModePara(lp, DataCopyMVType::UB_TO_OUT);
        DataCopyExtParams cp = {static_cast<uint16_t>(hOutAct),
                                static_cast<uint32_t>(wOutAct * sizeof(TYPE_ORIG_X)), 0,
                                static_cast<uint32_t>((Base::wOutput_ - wOutAct) * sizeof(TYPE_ORIG_X)), 0};
        DataCopyPad(Base::yGm_[gmOff], yOut, cp);
        ResetLoopModePara(DataCopyMVType::UB_TO_OUT);
        Base::outputQue_.FreeTensor(yOut);
    }

    __aicore__ inline void ProcessInt()
    {
        if (Base::blockIdx_ >= Base::usedCoreNum_) {
            return;
        }

        for (int64_t loopNum = 0; loopNum < Base::curCoreProcessNum_; ++loopNum) {
            Base::ScalarCompute(loopNum);

            if constexpr (sizeof(TYPE_ORIG_X) == 8) {
                // b64: y/grad tile行距须与DataCopyPad按32B块对齐的实际行距一致,
                // 即按输入dtype粒度(BLOCK_SIZE/sizeof)对齐; 基类max()公式按index dtype粒度
                // (8元素)得到136/16, 实测CopyOut/CopyInGrad行距132/12, 差值即W方向整体偏移
                // 与grad槽位错配。<=32bit dtype下两公式恒等, 本修正仅影响64bit dtype。
                const int64_t inputBlk = Base::BLOCK_SIZE / static_cast<int64_t>(sizeof(TYPE_ORIG_X));
                Base::wOutputAligned_ = (Base::wOutputActual_ + inputBlk - 1) / inputBlk * inputBlk;
                Base::wArgmaxAligned_ = (Base::wArgmaxActual_ + inputBlk - 1) / inputBlk * inputBlk;
            }

            if (Base::hArgmaxActual_ <= 0 || Base::wArgmaxActual_ <= 0) {
                Base::InitBackwardStageBuffers();
                ProcessNoArgmaxBlockInt(loopNum);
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
        // argmax初始化与所有写入统一走V pipe(标量前向经StoreArgmaxSimdVf单元素VF存储),
        // V->V同pipe按序, 后向gather(V)无需跨pipe同步; b64标量后向读经V_S事件
        LocalTensor<int32_t> argmaxLocal = Base::argmaxBuf_.template Get<int32_t>();
        Duplicate(argmaxLocal, int32_t(-1), Base::argmaxBufferSize_ / sizeof(int32_t));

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
            // 64位dtype: maxVal与argmax槽均由标量前向merge读写(S->S), 保持SetValue
            LocalTensor<TYPE_ORIG_X> maxValLocal = Base::maxValBuf_.template Get<TYPE_ORIG_X>();
            maxValLocal.SetValue(0, Traits::MinVal());
            argmaxLocal.SetValue(bufferOffset, static_cast<int32_t>(initIndex));
            return;
        }

        __local_mem__ int32_t* argmaxAddr = (__local_mem__ int32_t*)argmaxLocal.GetPhyAddr();
        __local_mem__ WideT* maxValAddr = (__local_mem__ WideT*)Base::maxValBuf_.template Get<WideT>().GetPhyAddr();

        // 与其后的MERGE读同为V pipe, 按序执行无需barrier
        InitMergeBufferSimdVf((__ubuf__ int32_t*)argmaxAddr, (__ubuf__ WideT*)maxValAddr,
                              static_cast<uint32_t>(bufferOffset), static_cast<int32_t>(initIndex),
                              static_cast<WideT>(Traits::WideMin()));
    }

    /*
     * 功能：单个chunk的argmax重算分发。<=32bit dtype走向量路径, 64bit dtype走标量路径。
     */
    template <bool MERGE, bool SPLITKW>
    __aicore__ inline void ComputeArgmax(int64_t dataCount, int64_t curKw, int64_t curOriginIndex,
                                         int64_t bufferOffset)
    {
        // b8向量加载在chunk扫描布局下语义不确定(gather与LoadAlign均实测异常), 走标量
        if constexpr (IS_B64_DTYPE || sizeof(TYPE_ORIG_X) == 1) {
            ComputeArgmaxScalar<MERGE, SPLITKW>(dataCount, curKw, curOriginIndex, bufferOffset);
        } else {
            ComputeArgmaxVec<MERGE, SPLITKW>(dataCount, curKw, curOriginIndex, bufferOffset);
        }
    }

    /*
     * 功能：<=32bit dtype的向量argmax重算。加载后统一拓宽到b32比较域(与float的half->float路径同构),
     *       整型严格大于比较(first-wins), 尾块以掩码屏蔽(无效lane保持初始最小值, 不参与归约);
     *       复用的ReduceMaxWithIndex中NaN路径对整型天然惰性; 跨chunk合并在严格大于时替换。
     * 说明：b8加载扩展方向未在接口层约定, 先截位到0..255再做数值映射(与小核一致);
     *       掩码全部使用b32粒度, 与float路径一致, 避免b16掩码作用于int32索引操作。
     */
    template <bool MERGE, bool SPLITKW>
    __aicore__ inline void ComputeArgmaxVec(int64_t dataCount, int64_t curKw, int64_t curOriginIndex,
                                            int64_t bufferOffset)
    {
        LocalTensor<TYPE_ORIG_X> xLocal = Base::inputQue_.template DeQue<TYPE_ORIG_X>();
        __local_mem__ TYPE_ORIG_X* xLocalAddr = (__local_mem__ TYPE_ORIG_X*)xLocal.GetPhyAddr();

        LocalTensor<int32_t> argmaxLocal = Base::argmaxBuf_.template Get<int32_t>();
        __local_mem__ int32_t* argmaxAddr = (__local_mem__ int32_t*)argmaxLocal.GetPhyAddr();

        __local_mem__ WideT* maxValAddr = (__local_mem__ WideT*)Base::maxValBuf_.template Get<WideT>().GetPhyAddr();

        const uint16_t repeatTimes = static_cast<uint16_t>((dataCount + INT_REPEAT_ELEMS - 1) / INT_REPEAT_ELEMS);

        ComputeArgmaxVecSimdVf<MERGE, SPLITKW>(
            (__ubuf__ TYPE_ORIG_X*)xLocalAddr, (__ubuf__ int32_t*)argmaxAddr, (__ubuf__ WideT*)maxValAddr, dataCount,
            curKw, curOriginIndex, static_cast<uint32_t>(bufferOffset), repeatTimes, Base::wOutput_,
            static_cast<WideT>(Traits::WideMin()));

        // VF读input须排空后才能FreeTensor供下下个窗口MTE2复写(V->S同步:
        // S侧等待V队列越过标记, clipped_swiglu同款事件模式; 此前PipeBarrier的位置)
        event_t eventVToS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
        SetFlag<HardEvent::V_S>(eventVToS);
        WaitFlag<HardEvent::V_S>(eventVToS);
        Base::inputQue_.FreeTensor(xLocal);
    }

    /*
     * 功能：整型argmax重算的VF主体(b8/b32走b32比较域, b16走原dtype域)。
     *       b16: 与小核ProcessWInt同构 —— b16域gather+比较, 掩码MaskUnPack到b32粒度更新索引,
     *       水平归约以b16域Reduce[MAX]+等值掩码+Reduce[MIN]手动构造(首达max的lane, first-wins);
     *       b8/b32: 顺序u16/u32索引gather(b8经UnPack+u32域归一化), b32域运行最大值,
     *       归约复用ReduceMaxWithIndexVF。
     * 说明：AddrReg/LoadAlign属scalar侧指令, VF内语义未定义, 加载统一改为gather;
     *       b16的gather+UnPack+Cast组合实测取到全0, 故b16整体保持在原dtype域。
     */
    template <bool MERGE, bool SPLITKW>
    __simd_vf__ inline void ComputeArgmaxVecSimdVf(__ubuf__ TYPE_ORIG_X* xLocalAddr, __ubuf__ int32_t* argmaxAddr,
                                                   __ubuf__ WideT* maxValAddr, int64_t dataCount, int64_t curKw,
                                                   int64_t curOriginIndex, uint32_t bufferOffset,
                                                   uint16_t repeatTimes, int64_t wOutput, WideT wideMin)
    {
        AscendC::Reg::RegTensor<int32_t> resIndex;
        AscendC::Reg::RegTensor<int32_t> index;
        AscendC::Reg::RegTensor<int32_t> realResIndex;
        AscendC::Reg::MaskReg maskAll32 = AscendC::Reg::CreateMask<int32_t, AscendC::Reg::MaskPattern::ALL>();
        AscendC::Reg::MaskReg pregOne = AscendC::Reg::CreateMask<WideT, AscendC::Reg::MaskPattern::VL1>();

        AscendC::Reg::Duplicate(resIndex, int32_t(-1));
        AscendC::Reg::Arange(index, 0);

        if constexpr (sizeof(TYPE_ORIG_X) == 2) {
            AscendC::Reg::RegTensor<TYPE_ORIG_X> resVal;
            AscendC::Reg::MaskReg maskAll16 = AscendC::Reg::CreateMask<TYPE_ORIG_X, AscendC::Reg::MaskPattern::ALL>();
            AscendC::Reg::Duplicate(resVal, Traits::MinVal());

            for (uint16_t i = 0; i < repeatTimes; ++i) {
                const uint32_t validCount = static_cast<uint32_t>(
                    dataCount - static_cast<int64_t>(i) * INT_REPEAT_ELEMS > INT_REPEAT_ELEMS ?
                        INT_REPEAT_ELEMS :
                        dataCount - static_cast<int64_t>(i) * INT_REPEAT_ELEMS);
                uint32_t maskNum = validCount;
                AscendC::Reg::MaskReg p16 = AscendC::Reg::UpdateMask<TYPE_ORIG_X>(maskNum);

                AscendC::Reg::RegTensor<int32_t> seqIdx;
                AscendC::Reg::Arange(seqIdx, 0);
                AscendC::Reg::Adds(seqIdx, seqIdx, static_cast<int32_t>(i) * INT_REPEAT_ELEMS, maskAll32);
                AscendC::Reg::RegTensor<uint16_t> seqU16;
                AscendC::Reg::Pack(seqU16, seqIdx);

                AscendC::Reg::RegTensor<TYPE_ORIG_X> x16;
                AscendC::Reg::DataCopyGather(x16, xLocalAddr, seqU16, p16);

                // b16域严格大于比较, 掩码经MaskUnPack到b32粒度更新索引(小核同构)
                AscendC::Reg::MaskReg gtMask16;
                AscendC::Reg::Compare<TYPE_ORIG_X, CMPMODE::GT>(gtMask16, x16, resVal, p16);
                AscendC::Reg::MaskReg gtMask32;
                AscendC::Reg::MaskUnPack(gtMask32, gtMask16);
                AscendC::Reg::Select(resIndex, index, resIndex, gtMask32);
                // 同上: Select回写, 避免Max对尾块掩码外lane的ZEROING清零
                AscendC::Reg::Select(resVal, x16, resVal, gtMask16);
                AscendC::Reg::Adds(index, index, INT_REPEAT_ELEMS, maskAll32);
            }

            // 水平argmax: b16域取max, 等值lane经MaskUnPack后对索引Reduce[MIN](first-wins)
            AscendC::Reg::RegTensor<TYPE_ORIG_X> maxScalar;
            AscendC::Reg::Reduce<AscendC::Reg::ReduceType::MAX>(maxScalar, resVal, maskAll16);
            AscendC::Reg::RegTensor<TYPE_ORIG_X> maxBcast;
            AscendC::Reg::Duplicate(maxBcast, maxScalar, maskAll16);
            AscendC::Reg::MaskReg eqMask16;
            AscendC::Reg::Compare<TYPE_ORIG_X, CMPMODE::EQ>(eqMask16, resVal, maxBcast, maskAll16);
            AscendC::Reg::MaskReg eqMask32;
            AscendC::Reg::MaskUnPack(eqMask32, eqMask16);
            AscendC::Reg::Reduce<AscendC::Reg::ReduceType::MIN>(index, resIndex, eqMask32);

            CalcRealIndexVF<int32_t, SPLITKW>(realResIndex, index, curKw, wOutput, curOriginIndex);

            if constexpr (MERGE) {
                AscendC::Reg::RegTensor<int32_t> lastResIndex;
                LoadOneElementVF<int32_t, int32_t>(argmaxAddr, lastResIndex, pregOne, bufferOffset);

                AscendC::Reg::RegTensor<TYPE_ORIG_X> lastVal;
                AscendC::Reg::MaskReg pregOne16 = AscendC::Reg::CreateMask<TYPE_ORIG_X, AscendC::Reg::MaskPattern::VL1>();
                LoadOneElementVF<TYPE_ORIG_X, TYPE_ORIG_X>(maxValAddr, lastVal, pregOne16, 0);

                AscendC::Reg::MaskReg selMask16;
                AscendC::Reg::Compare<TYPE_ORIG_X, CMPMODE::GT>(selMask16, maxBcast, lastVal, maskAll16);
                AscendC::Reg::MaskReg selMask32;
                AscendC::Reg::MaskUnPack(selMask32, selMask16);
                AscendC::Reg::Select(maxBcast, maxBcast, lastVal, selMask16);
                AscendC::Reg::Select(realResIndex, realResIndex, lastResIndex, selMask32);

                AscendC::Reg::LocalMemBar<AscendC::Reg::MemType::VEC_LOAD, AscendC::Reg::MemType::VEC_STORE>();
            }

            StoreOneElementVF<int32_t, int32_t>(argmaxAddr, realResIndex, pregOne, bufferOffset);
            if constexpr (MERGE) {
                AscendC::Reg::MaskReg pregOne16 = AscendC::Reg::CreateMask<TYPE_ORIG_X, AscendC::Reg::MaskPattern::VL1>();
                StoreOneElementVF<TYPE_ORIG_X, TYPE_ORIG_X>(maxValAddr, maxBcast, pregOne16, 0);
            }
        } else {
        // ===== b8/b32: b32比较域(已验证的gather管线) =====
        AscendC::Reg::RegTensor<WideT> res;
        AscendC::Reg::RegTensor<WideT> vd0;
        AscendC::Reg::MaskReg cmpMaskReg;
        AscendC::Reg::MaskReg maskAll = AscendC::Reg::CreateMask<WideT, AscendC::Reg::MaskPattern::ALL>();

        AscendC::Reg::Duplicate(res, wideMin);

        // b8归一化常量(循环外预置, u32域)
        AscendC::Reg::RegTensor<uint32_t> highMaskReg;
        AscendC::Reg::RegTensor<uint32_t> signXorReg;
        if constexpr (Traits::MASK_8BIT) {
            AscendC::Reg::Duplicate(highMaskReg, uint32_t(UINT8_HIGH_MASK));
        }
        if constexpr (Traits::SIGN_8BIT) {
            AscendC::Reg::Duplicate(signXorReg, uint32_t(UINT8_SIGN_BIT));
        }

        for (uint16_t i = 0; i < repeatTimes; ++i) {
            const uint32_t validCount = static_cast<uint32_t>(
                dataCount - static_cast<int64_t>(i) * INT_REPEAT_ELEMS > INT_REPEAT_ELEMS ?
                    INT_REPEAT_ELEMS :
                    dataCount - static_cast<int64_t>(i) * INT_REPEAT_ELEMS);
            uint32_t maskNum = validCount;
            AscendC::Reg::MaskReg p0 = AscendC::Reg::UpdateMask<WideT>(maskNum);

            // 顺序索引gather加载: AddrReg/LoadAlign属scalar侧指令, VF内语义未定义
            AscendC::Reg::RegTensor<int32_t> seqIdx;
            AscendC::Reg::Arange(seqIdx, 0);
            AscendC::Reg::Adds(seqIdx, seqIdx, static_cast<int32_t>(i) * INT_REPEAT_ELEMS, maskAll);
            if constexpr (sizeof(TYPE_ORIG_X) == 1) {
                // b8: u16索引gather, 归一化后拓宽b32
                AscendC::Reg::RegTensor<uint16_t> seqU16;
                AscendC::Reg::Pack(seqU16, seqIdx);
                AscendC::Reg::RegTensor<MidT> x16;
                AscendC::Reg::MaskReg p16 = AscendC::Reg::UpdateMask<MidT>(maskNum);
                AscendC::Reg::DataCopyGather(x16, xLocalAddr, seqU16, p16);
                AscendC::Reg::UnPack((AscendC::Reg::RegTensor<uint32_t>&)x16,
                                      (AscendC::Reg::RegTensor<uint16_t>&)x16);
                AscendC::Reg::RegTensor<uint32_t>& xu = (AscendC::Reg::RegTensor<uint32_t>&)x16;
                if constexpr (Traits::MASK_8BIT) {
                    // UnPack后b16值在u32槽低半字, 截到0..255
                    AscendC::Reg::And(xu, xu, highMaskReg, p0);
                }
                if constexpr (Traits::SIGN_8BIT) {
                    // 0..255先异或符号位再减128
                    AscendC::Reg::Xor(xu, xu, signXorReg, p0);
                    AscendC::Reg::Adds(xu, xu, uint32_t(0xFFFFFF80), p0);
                }
                vd0 = (AscendC::Reg::RegTensor<WideT>&)xu;
            } else {
                // b32: u32索引gather
                AscendC::Reg::DataCopyGather(vd0, xLocalAddr, (AscendC::Reg::RegTensor<uint32_t>&)seqIdx, p0);
            }

            // 整型无NaN: 仅严格大于比较, 平局保留先扫描到的位置(first-wins)。
            // 运行最大值必须用Select回写: Max对掩码外lane按ZEROING清零,
            // 尾块(p0<64)会把未掩码lane的running max清零导致max丢失
            // (小核Max安全是因为其掩码恒为全量)。
            AscendC::Reg::Compare<WideT, CMPMODE::GT>(cmpMaskReg, vd0, res, p0);
            AscendC::Reg::Select(res, vd0, res, cmpMaskReg);
            AscendC::Reg::Select(resIndex, index, resIndex, cmpMaskReg);
            AscendC::Reg::Adds(index, index, INT_REPEAT_ELEMS, maskAll);
        }

        ReduceMaxWithIndexVF<WideT>(res, index, res, resIndex, int32_t(-1));

        CalcRealIndexVF<int32_t, SPLITKW>(realResIndex, index, curKw, wOutput, curOriginIndex);

        if constexpr (MERGE) {
            AscendC::Reg::RegTensor<int32_t> lastResIndex;
            LoadOneElementVF<int32_t, int32_t>(argmaxAddr, lastResIndex, pregOne, bufferOffset);

            AscendC::Reg::RegTensor<WideT> lastRes;
            LoadOneElementVF<WideT, WideT>(maxValAddr, lastRes, pregOne, 0);

            AscendC::Reg::MaskReg selReg;
            AscendC::Reg::Compare<WideT, CMPMODE::GT>(selReg, res, lastRes, maskAll);

            AscendC::Reg::Select(res, res, lastRes, selReg);
            AscendC::Reg::Select(realResIndex, realResIndex, lastResIndex, selReg);

            AscendC::Reg::LocalMemBar<AscendC::Reg::MemType::VEC_LOAD, AscendC::Reg::MemType::VEC_STORE>();
        }

        StoreOneElementVF<int32_t, int32_t>(argmaxAddr, realResIndex, pregOne, bufferOffset);
        if constexpr (MERGE) {
            StoreOneElementVF<WideT, WideT>(maxValAddr, res, pregOne, 0);
        }
        }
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

        // argmax写: b64后向为标量读(S->S同pipe), 走SetValue;
        // b8后向为向量gather, 走V pipe(单元素VF存储)与gather同为V免跨pipe同步;
        // maxVal仅在标量前向内读写(S->S), 保持SetValue
        if constexpr (MERGE) {
            if (best > maxValLocal.GetValue(0)) {
                maxValLocal.SetValue(0, best);
                if constexpr (IS_B64_DTYPE) {
                    argmaxLocal.SetValue(bufferOffset, static_cast<int32_t>(flatIdx));
                } else {
                    StoreArgmaxSimdVf((__ubuf__ int32_t*)argmaxLocal.GetPhyAddr(),
                                      static_cast<uint32_t>(bufferOffset), static_cast<int32_t>(flatIdx));
                }
            }
        } else {
            if constexpr (IS_B64_DTYPE) {
                argmaxLocal.SetValue(bufferOffset, static_cast<int32_t>(flatIdx));
            } else {
                StoreArgmaxSimdVf((__ubuf__ int32_t*)argmaxLocal.GetPhyAddr(),
                                  static_cast<uint32_t>(bufferOffset), static_cast<int32_t>(flatIdx));
            }
        }

        Base::inputQue_.FreeTensor(xLocal);
    }

    /*
     * 功能：argmax槽的单元素VF存储。标量前向计算flat后经此写入,
     *       使argmax全链路(Duplicate init/本写入/后向gather)统一在V pipe。
     */
    __simd_vf__ inline void StoreArgmaxSimdVf(__ubuf__ int32_t* argmaxAddr, uint32_t bufferOffset, int32_t flatIdx)
    {
        AscendC::Reg::RegTensor<int32_t> flatReg;
        AscendC::Reg::Duplicate(flatReg, flatIdx);
        AscendC::Reg::MaskReg pregOne = AscendC::Reg::CreateMask<int32_t, AscendC::Reg::MaskPattern::VL1>();
        StoreOneElementVF<int32_t, int32_t>(argmaxAddr, flatReg, pregOne, bufferOffset);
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

        if constexpr (IS_B64_DTYPE) {
            // b64: y Duplicate(V pipe)清零须先于标量回散写入完成(V->S同步,
            // clipped_swiglu同款事件模式); argmax为S写(S->S同pipe无需同步)
            event_t eventVToS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
            SetFlag<HardEvent::V_S>(eventVToS);
            WaitFlag<HardEvent::V_S>(eventVToS);
        }
        // 其余dtype: argmax/y的Duplicate/前向VF写/后向VF gather全在V pipe按序执行(与小核一致)

        LocalTensor<TYPE_ORIG_X> gradLocal = Base::gradQue_.template DeQue<TYPE_ORIG_X>();
        LocalTensor<int32_t> argmaxLocal = Base::argmaxBuf_.template Get<int32_t>();
        __local_mem__ TYPE_ORIG_X* yAddr = (__local_mem__ TYPE_ORIG_X*)yLocal.GetPhyAddr();
        __local_mem__ TYPE_ORIG_X* gradAddr = (__local_mem__ TYPE_ORIG_X*)gradLocal.GetPhyAddr();
        __local_mem__ int32_t* argmaxAddr = (__local_mem__ int32_t*)argmaxLocal.GetPhyAddr();

        if constexpr (IS_B64_DTYPE) {
            BackwardComputeInt64Scalar(yLocal, gradLocal, argmaxLocal);
            // b64标量写y后须S->MTE3同步: VECOUT队列EnQue按V->MTE3置事件,
            // 不覆盖标量写入, CopyOut(MTE3)可能读到清零后的y(与adaptive_max_pool3d
            // NaNIndicesCopy同款S_MTE3事件模式)
            event_t eventSToMTE3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_MTE3));
            SetFlag<HardEvent::S_MTE3>(eventSToMTE3);
            WaitFlag<HardEvent::S_MTE3>(eventSToMTE3);
        } else {
            // 向量回散: EnQue自带V->MTE3事件保证store对CopyOut可见(与小核一致)
            BackwardComputeInt(yAddr, gradAddr, argmaxAddr);
        }

        Base::outputQue_.EnQue(yLocal);
        Base::gradQue_.FreeTensor(gradLocal);
    }

    /*
     * 功能：64bit dtype后向的标量回散(正确性优先的回退路径)。
     * 说明：本文件向量化b64回散(NumTwo寄存器与手工u32半字分解两种实现)在CHECK_RANGE
     *       场景实测W方向+4列错位, 探针证实argmax槽位与换算索引均正确、落点整体偏移,
     *       疑似该分支向量化生成代码缺陷; 故b64走标量逐窗口回散, 越界目标直接跳过
     *       (等价CHECK_RANGE过滤), y按模2^64回绕累加(与小核语义一致)。
     */
    template <typename T1, typename T2>
    __aicore__ inline void BackwardComputeInt64Scalar(LocalTensor<T1>& yLocal, LocalTensor<T2>& gradLocal,
                                                      LocalTensor<int32_t>& argmaxLocal)
    {
        // MTE2搬运grad完成后标量才可读
        event_t eventMTE2ToS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_S));
        SetFlag<HardEvent::MTE2_S>(eventMTE2ToS);
        WaitFlag<HardEvent::MTE2_S>(eventMTE2ToS);

        const int64_t wOutput = Base::wOutput_;
        const int64_t hOutputActual = Base::hOutputActual_;
        const int64_t wOutputActual = Base::wOutputActual_;
        const int64_t wOutputAligned = Base::wOutputAligned_;
        const int64_t curHIndex = Base::hAxisIndex_ * Base::hOutputInner_;
        const int64_t curWIndex = Base::wAxisIndex_ * Base::wOutputInner_;
        const int64_t wArgmaxActual = Base::wArgmaxActual_;
        const int64_t wArgmaxAligned = Base::wArgmaxAligned_;
        const uint16_t hArgmaxActual = static_cast<uint16_t>(Base::hArgmaxActual_);
        const uint16_t highAxisActual = static_cast<uint16_t>(Base::highAxisActual_);

        for (uint16_t highIdx = 0; highIdx < highAxisActual; ++highIdx) {
            const int64_t highArgmaxOffset = highIdx * hArgmaxActual * wArgmaxActual;
            const int64_t highGradOffset = highIdx * hArgmaxActual * wArgmaxAligned;
            const int64_t highOutputOffset = highIdx * hOutputActual * wOutputAligned;
            for (uint16_t hIdx = 0; hIdx < hArgmaxActual; ++hIdx) {
                for (int64_t wIdx = 0; wIdx < wArgmaxActual; ++wIdx) {
                    const int32_t flat = argmaxLocal.GetValue(highArgmaxOffset + hIdx * wArgmaxActual + wIdx);
                    if (flat < 0) {
                        continue;
                    }
                    const int64_t hIdxG = flat / wOutput;
                    const int64_t wIdxG = flat - hIdxG * wOutput;
                    const int64_t hLocal = hIdxG - curHIndex;
                    const int64_t wLocal = wIdxG - curWIndex;
                    if (hLocal < 0 || hLocal >= hOutputActual || wLocal < 0 || wLocal >= wOutputActual) {
                        continue;
                    }
                    const int64_t yOff = highOutputOffset + hLocal * wOutputAligned + wLocal;
                    const int64_t gradOff = highGradOffset + hIdx * wArgmaxAligned + wIdx;
                    const uint64_t acc = static_cast<uint64_t>(yLocal.GetValue(yOff)) +
                                        static_cast<uint64_t>(gradLocal.GetValue(gradOff));
                    yLocal.SetValue(yOff, static_cast<T1>(acc));
                }
            }
        }
    }

    /*
     * 功能：沿用float版singleLine的wProBatchSize跨步lane结构:
     *       相邻lane窗口间隔>=kernel宽, 保证单次vector内y目标地址互不相交,
     *       避免gather-add-scatter的丢失更新; 跨调用可见性由overlap时的LocalMemBar保证。
     * 说明：argmax tile按wArgmaxActual行距、grad tile按wArgmaxAligned行距分别取数,
     *       与float版parallelRegIndex/parallelRegGrad双索引一致。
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

        BackwardComputeIntSimdVf((__ubuf__ TYPE_ORIG_X*)yAddr, (__ubuf__ TYPE_ORIG_X*)gradAddr,
                                 (__ubuf__ int32_t*)argmaxAddr, highAxisActual, hArgmaxActual,
                                 static_cast<int32_t>(wArgmaxActual), static_cast<int32_t>(wArgmaxAligned),
                                 wProBatchSize, repeatTimes, wRemainBatchCount, wRemainTail,
                                 static_cast<int32_t>(wOutput), static_cast<int32_t>(wOutputAligned),
                                 static_cast<int32_t>(hOutputActual), static_cast<int32_t>(wOutputActual),
                                 static_cast<int32_t>(curHIndex), static_cast<int32_t>(curWIndex), Base::isOverlap_);
    }

    /*
     * 功能：以下为simd-vf规范的VF函数(__simd_vf__)与VF可调用函数(__simd_callee__),
     *       类内声明、类外定义(与小核模板一致); 数据一律经__ubuf__指针/标量显式传参,
     *       不访问类成员, 由[aicore]宿主函数提取局部值后调用。
     */
    __simd_vf__ inline void InitMergeBufferSimdVf(__ubuf__ int32_t* argmaxAddr, __ubuf__ WideT* maxValAddr,
                                                  uint32_t bufferOffset, int32_t initIndex, WideT wideMin);


    __simd_vf__ inline void BackwardComputeIntSimdVf(__ubuf__ TYPE_ORIG_X* yAddr, __ubuf__ TYPE_ORIG_X* gradAddr,
                                                     __ubuf__ int32_t* argmaxAddr, uint16_t highAxisActual,
                                                     uint16_t hArgmaxActual, int32_t wArgmaxActual,
                                                     int32_t wArgmaxAligned, uint16_t wProBatchSize,
                                                     uint16_t repeatTimes, uint32_t wRemainBatchCount,
                                                     uint16_t wRemainTail, int32_t wOutput, int32_t wOutputAligned,
                                                     int32_t hOutputActual, int32_t wOutputActual, int32_t curHIndex,
                                                     int32_t curWIndex, bool isOverlap);

    /*
     * 功能：单次跨步lane的梯度回散(argmax换算与范围过滤复用公共VF原语)。
     *       argmax按wArgmaxActual行距索引取数, grad按wArgmaxAligned行距索引取数;
     *       8位: b16 lane gather相加后按低字节散射(模256回绕, 与小核一致);
     *       16位: u16索引gather; 32位: u32索引。
     * 说明：IndexConvNchw的int32/非MUL_NC路径内联实现(该公共头未提供VF变体)。
     */
    __simd_callee__ inline void DoScatterSingle(uint32_t argmaxMaskCount, __ubuf__ TYPE_ORIG_X* yAddr,
                                                __ubuf__ TYPE_ORIG_X* gradAddr, __ubuf__ int32_t* argmaxAddr,
                                                AscendC::Reg::RegTensor<uint32_t>& parallelRegIndex,
                                                AscendC::Reg::RegTensor<uint32_t>& parallelRegGrad,
                                                AscendC::Reg::RegTensor<int32_t>& wOutputConstReg, int32_t curHIndex,
                                                int32_t curWIndex, int32_t wOutputAligned, int32_t highOutputOffset,
                                                int32_t hOutputActual, int32_t wOutputActual, bool isOverlap);
};

template <typename TYPE_ORIG_X, const uint32_t IS_CHECK_RANGE>
__simd_vf__ inline void
PoolGradNCHWBigKernelV3<TYPE_ORIG_X, IS_CHECK_RANGE>::InitMergeBufferSimdVf(__ubuf__ int32_t* argmaxAddr,
                                                                            __ubuf__ WideT* maxValAddr,
                                                                            uint32_t bufferOffset, int32_t initIndex,
                                                                            WideT wideMin)
{
    AscendC::Reg::MaskReg pregOne = AscendC::Reg::CreateMask<WideT, AscendC::Reg::MaskPattern::VL1>();

    AscendC::Reg::RegTensor<int32_t> initResIndex;
    AscendC::Reg::Duplicate(initResIndex, initIndex);
    StoreOneElementVF<int32_t, int32_t>(argmaxAddr, initResIndex, pregOne, bufferOffset);
    // maxVal按原dtype存储: b16前向在原dtype域做merge比较, b8标量merge按TYPE_ORIG_X读取,
    // 此前按WideT存导致b8读到的低字节非最小值(b16的int32低位也非b16最小值)
    if constexpr (sizeof(TYPE_ORIG_X) < 4) {
        AscendC::Reg::RegTensor<TYPE_ORIG_X> minValReg;
        AscendC::Reg::Duplicate(minValReg, Traits::MinVal());
        AscendC::Reg::MaskReg pregOneT = AscendC::Reg::CreateMask<TYPE_ORIG_X, AscendC::Reg::MaskPattern::VL1>();
        StoreOneElementVF<TYPE_ORIG_X, TYPE_ORIG_X>(maxValAddr, minValReg, pregOneT, 0);
    } else {
        AscendC::Reg::RegTensor<WideT> minValReg;
        AscendC::Reg::Duplicate(minValReg, wideMin);
        StoreOneElementVF<WideT, WideT>(maxValAddr, minValReg, pregOne, 0);
    }
}


template <typename TYPE_ORIG_X, const uint32_t IS_CHECK_RANGE>
__simd_vf__ inline void PoolGradNCHWBigKernelV3<TYPE_ORIG_X, IS_CHECK_RANGE>::BackwardComputeIntSimdVf(
    __ubuf__ TYPE_ORIG_X* yAddr, __ubuf__ TYPE_ORIG_X* gradAddr, __ubuf__ int32_t* argmaxAddr,
    uint16_t highAxisActual, uint16_t hArgmaxActual, int32_t wArgmaxActual, int32_t wArgmaxAligned,
    uint16_t wProBatchSize, uint16_t repeatTimes, uint32_t wRemainBatchCount, uint16_t wRemainTail, int32_t wOutput,
    int32_t wOutputAligned, int32_t hOutputActual, int32_t wOutputActual, int32_t curHIndex, int32_t curWIndex,
    bool isOverlap)
{
    const uint16_t computeSize = INT_REPEAT_ELEMS;
    const uint32_t one = 1;
    const uint32_t all = computeSize;

    AscendC::Reg::RegTensor<int32_t> wOutputConstReg;
    AscendC::Reg::Duplicate(wOutputConstReg, wOutput);

    AscendC::Reg::RegTensor<uint32_t> initialRegIndex;
    AscendC::Reg::RegTensor<uint32_t> parallelRegIndex;
    AscendC::Reg::RegTensor<uint32_t> parallelRegGrad;

    AscendC::Reg::MaskReg allMaskU32 = AscendC::Reg::CreateMask<uint32_t, AscendC::Reg::MaskPattern::ALL>();

    GenInitial1DIndicesVF((AscendC::Reg::RegTensor<int32_t>&)initialRegIndex, wProBatchSize);

    for (uint16_t highIdx = 0; highIdx < highAxisActual; ++highIdx) {
        const uint32_t highArgmaxOffset = highIdx * hArgmaxActual * wArgmaxAligned;
        const uint32_t highIndexOffset = highIdx * hArgmaxActual * wArgmaxActual;
        const uint32_t highOutputOffset = highIdx * hOutputActual * wOutputAligned;
        for (uint16_t hIdx = 0; hIdx < hArgmaxActual; hIdx++) {
            for (uint16_t wRepeatIdx = 0; wRepeatIdx < repeatTimes; wRepeatIdx++) {
                for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                    const uint32_t gradBase = wBatchIdx + wRepeatIdx * computeSize * wProBatchSize +
                                              hIdx * wArgmaxAligned + highArgmaxOffset;
                    const uint32_t argBase = wBatchIdx + wRepeatIdx * computeSize * wProBatchSize +
                                             hIdx * wArgmaxActual + highIndexOffset;
                    AscendC::Reg::Adds(parallelRegGrad, initialRegIndex, gradBase, allMaskU32);
                    AscendC::Reg::Adds(parallelRegIndex, initialRegIndex, argBase, allMaskU32);
                    DoScatterSingle(all, yAddr, gradAddr, argmaxAddr, parallelRegIndex, parallelRegGrad,
                                    wOutputConstReg, curHIndex, curWIndex, wOutputAligned, highOutputOffset,
                                    hOutputActual, wOutputActual, isOverlap);
                }
            }
            // 尾段整batch, 用不满mask
            for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                const uint32_t gradBase = wBatchIdx + repeatTimes * computeSize * wProBatchSize +
                                          hIdx * wArgmaxAligned + highArgmaxOffset;
                const uint32_t argBase = wBatchIdx + repeatTimes * computeSize * wProBatchSize +
                                         hIdx * wArgmaxActual + highIndexOffset;
                AscendC::Reg::Adds(parallelRegGrad, initialRegIndex, gradBase, allMaskU32);
                AscendC::Reg::Adds(parallelRegIndex, initialRegIndex, argBase, allMaskU32);
                DoScatterSingle(wRemainBatchCount, yAddr, gradAddr, argmaxAddr, parallelRegIndex, parallelRegGrad,
                                wOutputConstReg, curHIndex, curWIndex, wOutputAligned, highOutputOffset,
                                hOutputActual, wOutputActual, isOverlap);
            }

            // 尾段零散点
            for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; wBatchIdx++) {
                const uint32_t gradBase = wBatchIdx + wRemainBatchCount * wProBatchSize +
                                          repeatTimes * computeSize * wProBatchSize + hIdx * wArgmaxAligned +
                                          highArgmaxOffset;
                const uint32_t argBase = wBatchIdx + wRemainBatchCount * wProBatchSize +
                                         repeatTimes * computeSize * wProBatchSize + hIdx * wArgmaxActual +
                                         highIndexOffset;
                AscendC::Reg::Adds(parallelRegGrad, initialRegIndex, gradBase, allMaskU32);
                AscendC::Reg::Adds(parallelRegIndex, initialRegIndex, argBase, allMaskU32);
                DoScatterSingle(one, yAddr, gradAddr, argmaxAddr, parallelRegIndex, parallelRegGrad, wOutputConstReg,
                                curHIndex, curWIndex, wOutputAligned, highOutputOffset, hOutputActual, wOutputActual,
                                isOverlap);
            }
        }
    }
}

template <typename TYPE_ORIG_X, const uint32_t IS_CHECK_RANGE>
__simd_callee__ inline void PoolGradNCHWBigKernelV3<TYPE_ORIG_X, IS_CHECK_RANGE>::DoScatterSingle(
    uint32_t argmaxMaskCount, __ubuf__ TYPE_ORIG_X* yAddr, __ubuf__ TYPE_ORIG_X* gradAddr,
    __ubuf__ int32_t* argmaxAddr, AscendC::Reg::RegTensor<uint32_t>& parallelRegIndex,
    AscendC::Reg::RegTensor<uint32_t>& parallelRegGrad, AscendC::Reg::RegTensor<int32_t>& wOutputConstReg,
    int32_t curHIndex, int32_t curWIndex, int32_t wOutputAligned, int32_t highOutputOffset, int32_t hOutputActual,
    int32_t wOutputActual, bool isOverlap)
{
    AscendC::Reg::RegTensor<int32_t> argmaxReg;
    AscendC::Reg::RegTensor<int32_t> hIndexReg;
    AscendC::Reg::RegTensor<int32_t> wIndexReg;

    uint32_t argmaxMask = argmaxMaskCount;
    AscendC::Reg::MaskReg pregArgmax = AscendC::Reg::UpdateMask<int32_t>(argmaxMask);

    AscendC::Reg::DataCopyGather(argmaxReg, argmaxAddr, parallelRegIndex, pregArgmax);

    // argmax全局h/w扁平偏移换算到当前tile的y缓冲布局(IndexConvNchw的int32/非MUL_NC路径,
    // 该公共头暂无VF变体, 按位逐行内联)
    AscendC::Reg::RegTensor<int32_t> hTmpIndexReg;
    AscendC::Reg::RegTensor<int32_t> wTmpIndexReg;
    AscendC::Reg::MaskReg allMaskI32 = AscendC::Reg::CreateMask<int32_t, AscendC::Reg::MaskPattern::ALL>();
    AscendC::Reg::Div(hTmpIndexReg, argmaxReg, wOutputConstReg, allMaskI32);
    AscendC::Reg::Adds(hIndexReg, hTmpIndexReg, -curHIndex, allMaskI32);
    AscendC::Reg::Mul(wTmpIndexReg, hTmpIndexReg, wOutputConstReg, allMaskI32);
    AscendC::Reg::Sub(wTmpIndexReg, argmaxReg, wTmpIndexReg, allMaskI32);
    AscendC::Reg::Adds(wIndexReg, wTmpIndexReg, -curWIndex, allMaskI32);
    AscendC::Reg::Muls((AscendC::Reg::RegTensor<int32_t>&)argmaxReg, hIndexReg, wOutputAligned, allMaskI32);
    AscendC::Reg::Add((AscendC::Reg::RegTensor<int32_t>&)argmaxReg, (AscendC::Reg::RegTensor<int32_t>&)argmaxReg,
                      wIndexReg, allMaskI32);
    AscendC::Reg::Adds((AscendC::Reg::RegTensor<int32_t>&)argmaxReg, (AscendC::Reg::RegTensor<int32_t>&)argmaxReg,
                       highOutputOffset, allMaskI32);

    if constexpr (sizeof(TYPE_ORIG_X) == 1) {
        // 8位: b16掩码过滤 + b16 lane相加 + 低字节散射
        AscendC::Reg::RegTensor<uint16_t> yOffU16;
        AscendC::Reg::RegTensor<uint16_t> gradOffU16;
        AscendC::Reg::Pack(yOffU16, (AscendC::Reg::RegTensor<int32_t>&)argmaxReg);
        AscendC::Reg::Pack(gradOffU16, (AscendC::Reg::RegTensor<int32_t>&)parallelRegGrad);
        uint32_t count16 = argmaxMaskCount;
        AscendC::Reg::MaskReg mask16 = AscendC::Reg::UpdateMask<int16_t>(count16);
        if constexpr (IS_CHECK_RANGE == 1) {
            AscendC::Reg::RegTensor<uint16_t> hLocU16;
            AscendC::Reg::RegTensor<uint16_t> wLocU16;
            AscendC::Reg::Pack(hLocU16, hIndexReg);
            AscendC::Reg::Pack(wLocU16, wIndexReg);
            FilterMaskVF<int16_t>(mask16, (AscendC::Reg::RegTensor<int16_t>&)hLocU16,
                                  (AscendC::Reg::RegTensor<int16_t>&)wLocU16, static_cast<int16_t>(hOutputActual),
                                  static_cast<int16_t>(wOutputActual));
        }
        if (isOverlap) {
            AscendC::Reg::LocalMemBar<AscendC::Reg::MemType::VEC_STORE, AscendC::Reg::MemType::VEC_LOAD>();
        }

        AscendC::Reg::RegTensor<int16_t> yReg;
        AscendC::Reg::RegTensor<int16_t> gradReg;
        AscendC::Reg::DataCopyGather(yReg, yAddr, yOffU16, mask16);
        AscendC::Reg::DataCopyGather(gradReg, gradAddr, gradOffU16, mask16);
        // b8 的 scatter 按 b16 掩码取每个 lane 的低字节写回，等价于模 256 回绕，
        // 无需 Cast/Pack 改变 lane 映射(与小核一致)。
        AscendC::Reg::Add(yReg, yReg, gradReg, mask16);
        AscendC::Reg::DataCopyScatter((__ubuf__ int8_t*)yAddr, (AscendC::Reg::RegTensor<int8_t>&)yReg, yOffU16, mask16);
    } else if constexpr (sizeof(TYPE_ORIG_X) == 2) {
        // 16位: u16索引gather + 原位宽回绕累加
        AscendC::Reg::RegTensor<uint16_t> yOffU16;
        AscendC::Reg::RegTensor<uint16_t> gradOffU16;
        AscendC::Reg::Pack(yOffU16, (AscendC::Reg::RegTensor<int32_t>&)argmaxReg);
        AscendC::Reg::Pack(gradOffU16, (AscendC::Reg::RegTensor<int32_t>&)parallelRegGrad);
        uint32_t count16 = argmaxMaskCount;
        AscendC::Reg::MaskReg mask16 = AscendC::Reg::UpdateMask<TYPE_ORIG_X>(count16);
        if constexpr (IS_CHECK_RANGE == 1) {
            AscendC::Reg::RegTensor<uint16_t> hLocU16;
            AscendC::Reg::RegTensor<uint16_t> wLocU16;
            AscendC::Reg::Pack(hLocU16, hIndexReg);
            AscendC::Reg::Pack(wLocU16, wIndexReg);
            FilterMaskVF<int16_t>(mask16, (AscendC::Reg::RegTensor<int16_t>&)hLocU16,
                                  (AscendC::Reg::RegTensor<int16_t>&)wLocU16, static_cast<int16_t>(hOutputActual),
                                  static_cast<int16_t>(wOutputActual));
        }
        if (isOverlap) {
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
            FilterMaskVF<int32_t>(pregArgmax, hIndexReg, wIndexReg, hOutputActual, wOutputActual);
        }
        if (isOverlap) {
            AscendC::Reg::LocalMemBar<AscendC::Reg::MemType::VEC_STORE, AscendC::Reg::MemType::VEC_LOAD>();
        }

        AscendC::Reg::RegTensor<TYPE_ORIG_X> yReg;
        AscendC::Reg::RegTensor<TYPE_ORIG_X> gradReg;
        AscendC::Reg::DataCopyGather(yReg, yAddr, (AscendC::Reg::RegTensor<uint32_t>&)argmaxReg, pregArgmax);
        AscendC::Reg::DataCopyGather(gradReg, gradAddr, parallelRegGrad, pregArgmax);
        AscendC::Reg::Add(yReg, yReg, gradReg, pregArgmax);
        AscendC::Reg::DataCopyScatter(yAddr, yReg, (AscendC::Reg::RegTensor<uint32_t>&)argmaxReg, pregArgmax);
    }
    // 64位dtype的后向走BackwardComputeInt64Scalar标量回散, 不进入本向量化分支
}

} // namespace MaxPoolV3GradNCHWBigKernelNameSpace

#endif // MAX_POOL_V3_GRAD_NCHW_BIG_KERNEL_H_
