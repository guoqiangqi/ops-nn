/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, EITHER EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE. See
 * LICENSE in the root of the software repository for the full text of the License.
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
#include <type_traits>

namespace MaxPoolGradNCHWBigKernelNameSpace {
using namespace AscendC;
using MaxPoolGradNCHWTilingCommonData = MaxPoolGradWithArgmaxNHWCNameSpace::MaxPoolGradWithArgmaxNCHWTilingCommonData;
using PoolBigKernelUtils::CalcRealIndex;   // 把“局部窗口内索引”转成“反向 scatter 真正要用的绝对索引”
using PoolBigKernelUtils::DuplicateNegInf; // 把尾部无效元素补成 -inf
using PoolBigKernelUtils::LoadOneElement;  // 读单个标量值或索引值
using PoolBigKernelUtils::LoadOneTensor;
using PoolBigKernelUtils::ReduceMaxWithIndex; // 做 max+index 归约
using PoolBigKernelUtils::StoreOneElement;    ////写单个标量值或索引值

constexpr uint32_t FLOAT32_NEG_INF = 0xFF800000;
constexpr int32_t BK_BUFFER_NUM = 2;
// 根据分的UB大小动态阈值
constexpr int32_t MAX_KERNEL_COUNT = 512;
constexpr int32_t MERGE_BUF_ALIGN = 32;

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
        origYGm_.SetGlobalBuffer((__gm__ T1*)origY);
        Base::gradGm_.SetGlobalBuffer((__gm__ T1*)grad);
        Base::yGm_.SetGlobalBuffer((__gm__ T1*)y);

        inHW_ = Base::hOutput_ * Base::wOutput_;
        int64_t fullKernelCount = Base::kernelH_ * Base::kernelW_;
        int64_t maxCountByUb = tilingData.inputBufferSize / sizeof(T1);
        maxCountByUb = (maxCountByUb < 1) ? 1 : maxCountByUb;
        maxCount_ = (fullKernelCount > maxCountByUb) ? maxCountByUb : fullKernelCount;
        // 正向求 argmax 时，从 GM 读进来的窗口数据先放这里 （最多maxCount_个元素）
        pipeIn.InitBuffer(inputQue_, BK_BUFFER_NUM, maxCount_ * sizeof(T1));
        // 当一个窗口被拆成多块时，用它存“当前已经合并出的最大值”
        pipeIn.InitBuffer(
            maxValBuf_, MERGE_BUF_ALIGN); // 数据类型非float，反向 scatter 先算到 float 的中间 buffer 里，再转成目标类型
        if constexpr (!std::is_same<T1, float>::value) {
            pipeIn.InitBuffer(outputCalcBuf_, Base::outputBufferSize_);
        }
        // 正向计算出来的argmax --按照反向期待的布局写到这里
        pipeIn.InitBuffer(Base::argmaxBuf_, Base::argmaxBufferSize_);
        // Scatter后的grad 由copyout写回GM
        pipeIn.InitBuffer(Base::outputQue_, BK_BUFFER_NUM, Base::outputBufferSize_);
        // 反向需要搬运grad进UB
        pipeIn.InitBuffer(Base::gradQue_, BK_BUFFER_NUM, Base::gradBufferSize_);
        pipeIn.InitBuffer(Base::helpBuf_, MaxPoolGradNCHWBackwardBaseNameSpace::HELP_BUFFER);
    }

    __aicore__ inline void Process()
    {
        // 先搬运反向的grad的数据进UB
        if (Base::blockIdx_ >= Base::usedCoreNum_) {
            return;
        }

        for (int64_t loopNum = 0; loopNum < Base::curCoreProcessNum_; ++loopNum) {
            Base::ScalarCompute(loopNum);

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
    TBuf<TPosition::VECCALC> dbgBuf_;
    TBuf<QuePosition::VECCALC> outputCalcBuf_;
    GlobalTensor<T1> xGm_;
    GlobalTensor<T1> origYGm_;
    int64_t inHW_ = 1;
    int64_t maxCount_ = 1;

private:
    // float转T1
    __aicore__ inline T1 ConvertFloatToDst(float value) const
    {
        if constexpr (std::is_same<T1, float>::value) {
            return value;
        } else if constexpr (std::is_same<T1, bfloat16_t>::value) {
            return ToBfloat16(value);
        } else {
            return static_cast<T1>(value);
        }
    }
    // 逐元素类型转换
    __aicore__ inline void ConvertOutputFromFloat(
        LocalTensor<T1>& dstLocal, LocalTensor<computeType>& srcLocal, uint32_t count)
    {
        __local_mem__ T1* dstAddr = (__local_mem__ T1*)dstLocal.GetPhyAddr();
        __local_mem__ computeType* srcAddr = (__local_mem__ computeType*)srcLocal.GetPhyAddr();
        for (uint32_t i = 0; i < count; ++i) {
            dstAddr[i] = ConvertFloatToDst((float)srcAddr[i]);
        }
    }

    __aicore__ inline void ForwardComputeTile()
    {
        LocalTensor<T2> argmaxLocal = Base::argmaxBuf_.template Get<T2>();
        Duplicate(argmaxLocal, T2(-1), Base::argmaxBufferSize_ / sizeof(T2));

        const int64_t tileHW = Base::hArgmaxActual_ * Base::wArgmaxActual_;
        // 遍历当前每个tile的pool-output的输出点  目的是为了这个位置算出一个argmax
        for (int64_t highIdx = 0; highIdx < Base::highAxisActual_; ++highIdx) {
            for (int64_t hIdx = 0; hIdx < Base::hArgmaxActual_; ++hIdx) {
                for (int64_t wIdx = 0; wIdx < Base::wArgmaxActual_; ++wIdx) {
                    int64_t curkH = 0;
                    int64_t curkW = 0;
                    int64_t curInOffset = 0;
                    int64_t curOriginIndex = 0;
                    CalcKernelSize(highIdx, hIdx, wIdx, curkH, curkW, curInOffset, curOriginIndex);

                    if (curkH <= 0 || curkW <= 0) {
                        continue;
                    }

                    const int64_t bufferOffset = highIdx * tileHW + hIdx * Base::wArgmaxActual_ + wIdx;
                    if (curkH * curkW <= maxCount_) {
                        NoSplitKernelProcess(curkH, curkW, curInOffset, curOriginIndex, bufferOffset);
                    } else {
                        SplitKernelProcess(curkH, curkW, curInOffset, curOriginIndex, bufferOffset);
                    }
                    PipeBarrier<PIPE_V>();
                }
            }
        }
    }

    __aicore__ inline void BackwardScatter()
    {
        const uint32_t calcCount = Base::outputBufferSize_ / sizeof(computeType);

        LocalTensor<T1> gradLocal = Base::gradQue_.template DeQue<T1>();

        LocalTensor<T2> argmaxLocal = Base::argmaxBuf_.template Get<T2>();
        __local_mem__ T1* gradAddr = (__local_mem__ T1*)gradLocal.GetPhyAddr();
        __local_mem__ T2* argmaxAddr = (__local_mem__ T2*)argmaxLocal.GetPhyAddr();

        if constexpr (std::is_same<T1, float>::value) {
            LocalTensor<T1> yLocal = Base::outputQue_.template AllocTensor<T1>();
            const uint32_t outCount = Base::outputBufferSize_ / sizeof(T1);
            Duplicate(yLocal, T1(0), outCount);

            __local_mem__ computeType* yAddr = (__local_mem__ computeType*)yLocal.GetPhyAddr();
            Base::BackwardCompute(yAddr, gradAddr, argmaxAddr);

            Base::outputQue_.EnQue(yLocal);
        } else {
            // 一步Cast替换内存分配 --使用Queue替换这部分内存
            LocalTensor<computeType> yCalcLocal = outputCalcBuf_.template Get<computeType>();
            Duplicate(yCalcLocal, computeType(0), calcCount);

            __local_mem__ computeType* yCalcAddr = (__local_mem__ computeType*)yCalcLocal.GetPhyAddr();
            Base::BackwardCompute(yCalcAddr, gradAddr, argmaxAddr);

            LocalTensor<T1> yLocal = Base::outputQue_.template AllocTensor<T1>();
            const uint32_t outCount = Base::outputBufferSize_ / sizeof(T1);
            Duplicate(yLocal, T1(0), outCount);
            int32_t eventIDVToS = static_cast<int32_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
            SetFlag<HardEvent::V_S>(eventIDVToS);
            WaitFlag<HardEvent::V_S>(eventIDVToS);

            ConvertOutputFromFloat(yLocal, yCalcLocal, calcCount);

            Base::outputQue_.EnQue(yLocal);
        }

        Base::gradQue_.FreeTensor(gradLocal);
    }
    // 算出当前kernel的左上角
    __aicore__ inline void CalcKernelSize(
        int64_t highIdx, int64_t hIdx, int64_t wIdx, int64_t& curkH, int64_t& curkW, int64_t& curInOffset,
        int64_t& curOriginIndex)
    {
        const int64_t ncOffset = Base::highAxisIndex_ * Base::highAxisInner_ + highIdx;
        const int64_t ho = Base::hArgmaxActualStart_ + hIdx;
        const int64_t wo = Base::wArgmaxActualStart_ + wIdx;
        // 根据output反推输入的左上角
        int64_t curOriginH = ho * Base::strideH_ - Base::padH_;
        int64_t curOriginW = wo * Base::strideW_ - Base::padW_;
        curkH = Base::kernelH_;
        curkW = Base::kernelW_;

        if (curOriginH < 0) {
            curkH += curOriginH;
            curOriginH = 0;
        }
        if (curOriginH + curkH > Base::hOutput_) {
            curkH = Base::hOutput_ - curOriginH;
        }

        if (curOriginW < 0) {
            curkW += curOriginW;
            curOriginW = 0;
        }
        if (curOriginW + curkW > Base::wOutput_) {
            curkW = Base::wOutput_ - curOriginW;
        }

        curOriginIndex = curOriginH * Base::wOutput_ + curOriginW; // 平面内的索引
        curInOffset = ncOffset * inHW_ + curOriginIndex;           // 获取绝对索引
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
        // 和正向保持一致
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
        int64_t curkH, int64_t curkW, int64_t curInOffset, int64_t curOriginIndex, int64_t bufferOffset)
    {
        CopyInMultiRows(curInOffset, curkW, curkH);
        ComputeSingleArgmax<false, false>(curkW * curkH, curkW, curOriginIndex, bufferOffset);
    }

    __aicore__ inline void SplitKernelProcess(
        int64_t curkH, int64_t curkW, int64_t curInOffset, int64_t curOriginIndex, int64_t bufferOffset)
    {
        // lastRes=-inf index=-1
        InitMergeBuffer(bufferOffset);

        if (curkW <= maxCount_) {
            // 按H多行搬运
            const int64_t hFactor = maxCount_ / curkW;              // 一次搬多少H
            const int64_t hLoops = (curkH + hFactor - 1) / hFactor; // 分成多少个H搬运
            const int64_t hTail = curkH - (hLoops - 1) * hFactor;   // 尾巴搬运的数据

            int64_t inputOffset = curInOffset;     // 从GM搬运的起始索引
            int64_t kernelOffset = curOriginIndex; // 索引映射坐标
            for (int64_t hLoop = 0; hLoop < hLoops; ++hLoop) {
                const int64_t curhFactor = (hLoop == hLoops - 1) ? hTail : hFactor;
                CopyInMultiRows(inputOffset, curkW, curhFactor);
                ComputeSingleArgmax<true, false>(curkW * curhFactor, curkW, kernelOffset, bufferOffset);
                inputOffset += curhFactor * Base::wOutput_;
                kernelOffset += curhFactor * Base::wOutput_;
            }
        } else {
            const int64_t hLoops = curkH;
            const int64_t wFactor = maxCount_;
            const int64_t wLoops = (curkW + wFactor - 1) / wFactor;
            const int64_t wTail = curkW - (wLoops - 1) * wFactor;

            for (int64_t hLoop = 0; hLoop < hLoops; ++hLoop) {
                int64_t inputOffset = curInOffset + hLoop * Base::wOutput_;
                int64_t kernelOffset = curOriginIndex + hLoop * Base::wOutput_;
                for (int64_t wLoop = 0; wLoop < wLoops; ++wLoop) {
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

        __VEC_SCOPE__
        {
            union {
                float f;
                unsigned int i;
            } minValue;
            minValue.i = FLOAT32_NEG_INF;

            MicroAPI::RegTensor<float> negInfVal;
            MicroAPI::Duplicate(negInfVal, minValue.f);
            MicroAPI::MaskReg pregOne = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::VL1>();
            StoreOneElement<float, float>(maxValAddr, negInfVal, pregOne, 0);

            MicroAPI::RegTensor<T2> negOneIndex;
            MicroAPI::Duplicate(negOneIndex, T2(-1));
            StoreOneElement<T2, T2>(argmaxAddr, negOneIndex, pregOne, bufferOffset);
        }
    }
    // MERGE:是否整窗  SPLITKW：是二位块还是一维
    template <bool MERGE, bool SPLITKW>
    __aicore__ inline void ComputeSingleArgmax(
        int64_t dataCount, int64_t curKw, int64_t curOriginIndex, int64_t bufferOffset)
    {
        // input搬运进UB的数据
        LocalTensor<T1> xLocal = inputQue_.DeQue<T1>();

        __local_mem__ T1* xLocalAddr = (__local_mem__ T1*)xLocal.GetPhyAddr();
        // 最终scatter的索引缓冲
        LocalTensor<T2> argmaxLocal = Base::argmaxBuf_.template Get<T2>();
        __local_mem__ T2* argmaxAddr = (__local_mem__ T2*)argmaxLocal.GetPhyAddr();
        // 窗口内的最大值
        LocalTensor<float> maxValLocal = maxValBuf_.template Get<float>();
        __local_mem__ float* maxValAddr = (__local_mem__ float*)maxValLocal.GetPhyAddr();
        // 这部分删掉
        union {
            float f;
            unsigned int i;
        } minValue;
        minValue.i = FLOAT32_NEG_INF;

        constexpr uint32_t repeatElm = platform::GetVRegSize() / sizeof(float); // 寄存器一次能处理的元素数量
        const uint16_t repeatTimes =
            static_cast<uint16_t>((dataCount + repeatElm - 1) / repeatElm); // 当前dataCount个元素需要循环多少次
        uint32_t num = repeatTimes * repeatElm;                             // 补齐后的总宽度
        const uint32_t padNum = num - dataCount;                            // 无效元素数量
        constexpr int32_t padIndex = -1;
        constexpr int32_t initIndex = 0;

        __VEC_SCOPE__
        {
            DuplicateNegInf<T1>(xLocalAddr, padNum, dataCount); // 把后面pad的元素全部置为-inf --不会抢走最大值

            MicroAPI::RegTensor<float> res;        // 最大值寄存器
            MicroAPI::RegTensor<int32_t> resIndex; // 最大值局部索引寄存器
            MicroAPI::RegTensor<int32_t> index;
            MicroAPI::RegTensor<float> vd0;
            MicroAPI::MaskReg notVd0NanReg; // vd0 不是 NaN (CMPMODE::EQ self 得到)
            MicroAPI::MaskReg cmpMaskReg;   // 最终选择 mask
            MicroAPI::MaskReg maskAll = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();

            MicroAPI::Duplicate(resIndex, initIndex);
            // 改成现在有的代码
            MicroAPI::Duplicate(res, minValue.f);
            MicroAPI::Arange(index, 0);

            for (uint16_t i = 0; i < repeatTimes; ++i) {
                uint32_t maskNum = num;
                MicroAPI::MaskReg p0 = MicroAPI::UpdateMask<float>(maskNum);
                MicroAPI::AddrReg offset = MicroAPI::CreateAddrReg<T1>(i, repeatElm);
                LoadOneTensor<T1>(xLocalAddr, vd0, p0, offset); // 把xLocal第i批的repeatElm个元素搬到vd0里面

                // 忽略 NaN: 用 EQ self 判非 NaN (IEEE: NaN == NaN = false); 严格 GT => 相等时保留 res
                MicroAPI::Compare<float, CMPMODE::EQ>(notVd0NanReg, vd0, vd0, maskAll); // vd0 == vd0 (not NaN)
                MicroAPI::Compare<float, CMPMODE::GT>(
                    cmpMaskReg, vd0, res, maskAll); // vd0 > res (strict) //逐lane比较 得出最大值的mask
                MicroAPI::MaskAnd(cmpMaskReg, cmpMaskReg, notVd0NanReg, maskAll); // 晒出去NAN值

                MicroAPI::Select(res, vd0, res, cmpMaskReg);             // 拿出最大值
                MicroAPI::Select(resIndex, index, resIndex, cmpMaskReg); // 更新出最大值索引
                MicroAPI::Adds(index, index, repeatElm, maskAll);        // 准备下一轮的索引
            }

            ReduceMaxWithIndex<float>(res, index, res, resIndex, padIndex);

            MicroAPI::MaskReg pregOne = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::VL1>();
            MicroAPI::RegTensor<T2> realResIndex;
            // 写回Scatter需要的绝对索引
            CalcRealIndex<T2, SPLITKW>(realResIndex, index, curKw, Base::wOutput_, curOriginIndex);

            if constexpr (MERGE) {
                MicroAPI::RegTensor<T2> lastResIndex; // 读历史最大值索引
                LoadOneElement<T2, T2>(argmaxAddr, lastResIndex, pregOne, bufferOffset);

                MicroAPI::RegTensor<float> lastRes; // 读历史最大值
                LoadOneElement<float, float>(maxValAddr, lastRes, pregOne, 0);

                // MERGE 语义: res/lastRes 均非 NaN (per-lane 已过滤). 严格 GT 比较, 相等时保留 lastRes (first-wins).
                MicroAPI::MaskReg selReg;
                MicroAPI::Compare<float, CMPMODE::GT>(selReg, res, lastRes, maskAll);
                // 更新最大值和索引
                MicroAPI::Select(res, res, lastRes, selReg);
                MicroAPI::Select(realResIndex, realResIndex, lastResIndex, selReg);
                // 本地buffer读历史最大值和索引，然后计算当前值和历史值的最大值，和后面的写隔开
                MicroAPI::LocalMemBar<MicroAPI::MemType::VEC_LOAD, MicroAPI::MemType::VEC_STORE>();
            }

            StoreOneElement<T2, T2>(argmaxAddr, realResIndex, pregOne, bufferOffset);
            if constexpr (MERGE) {
                StoreOneElement<float, float>(maxValAddr, res, pregOne, 0);
            }
        }
        // 950无PIPE-v
        PipeBarrier<PIPE_V>();
        inputQue_.FreeTensor(xLocal);
    }
};

} // namespace MaxPoolGradNCHWBigKernelNameSpace
#endif // MAX_POOL_GRAD_BIG_KERNEL_H_