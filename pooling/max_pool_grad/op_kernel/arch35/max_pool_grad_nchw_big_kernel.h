// /**
//  * Copyright (c) 2026 Huawei Technologies Co., Ltd.
//  * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
//  * CANN Open Software License Agreement Version 2.0 (the "License").
//  * Please refer to the License for details. You may not use this file except in compliance with the License.
//  * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
//  * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
//  * See LICENSE in the root of the software repository for the full text of the License.
//  */

// #ifndef MAX_POOL_GRAD_BIG_KERNEL_H_
// #define MAX_POOL_GRAD_BIG_KERNEL_H_

// #include "kernel_operator.h"
// #include "kernel_tiling/kernel_tiling.h"
// #include "max_pool_grad_struct.h"
// #include "../inc/platform.h"
// #include "max_pool_grad_backward_base.h"
// #include "../../../max_pool_with_argmax_v3/op_kernel/arch35/max_pool_with_argmax_v3_big_kernel.h"

// namespace MaxPoolGradNCHWBigKernelNameSpace {
// using namespace AscendC;
// using MaxPoolGradNCHWTilingCommonData = MaxPoolGradWithArgmaxNHWCNameSpace::MaxPoolGradWithArgmaxNCHWTilingCommonData;
// using MaxPoolWithArgmaxV3BigKernel::CalcRealIndex;
// using MaxPoolWithArgmaxV3BigKernel::DuplicateNegInf;
// using MaxPoolWithArgmaxV3BigKernel::LoadOneElement;
// using MaxPoolWithArgmaxV3BigKernel::LoadOneTensor;
// using MaxPoolWithArgmaxV3BigKernel::ReduceMaxWithIndex;
// using MaxPoolWithArgmaxV3BigKernel::StoreOneElement;

// constexpr uint32_t FLOAT32_NEG_INF = 0xFF800000;
// constexpr int32_t BK_BUFFER_NUM = 2;
// constexpr int32_t MAX_KERNEL_COUNT = 512;
// constexpr int32_t MERGE_BUF_ALIGN = 32;

// template <typename T1, typename T2, typename T3>
// class MaxPoolGradNCHWBigKernel
//     : public MaxPoolGradNCHWBackwardBaseNameSpace::MaxPoolGradNCHWBackwardBase<T1, T2, T3, 0> {
//     using Base = MaxPoolGradNCHWBackwardBaseNameSpace::MaxPoolGradNCHWBackwardBase<T1, T2, T3, 0>;

// public:
//     __aicore__ inline MaxPoolGradNCHWBigKernel()
//     {}

//     __aicore__ inline void Init(
//         GM_ADDR x, GM_ADDR grad, GM_ADDR y, TPipe& pipeIn, const MaxPoolGradNCHWBigKernelTilingData& tilingData)
//     {
//         // 解析UB级变量（公共部分）
//         Base::ParseTilingData(tilingData.common);

//         // 解析核级变量（BigKernel专用）
//         ncPerCore_ = tilingData.ncPerCore;
//         ncPerUb_ = tilingData.ncPerUb;
//         ncOuter_ = tilingData.ncOuter;

//         Base::blockIdx_ = GetBlockIdx();
//         if (Base::blockIdx_ >= Base::usedCoreNum_) {
//             return;
//         }

//         // 计算beginIdx和endIdx（类似maxpoolwithargmaxv3）
//         if (Base::blockIdx_ < Base::tailCoreProcessNum_) {
//             beginIdx_ = Base::blockIdx_ * (Base::normalCoreProcessNum_ + 1);
//             endIdx_ = beginIdx_ + Base::normalCoreProcessNum_ + 1;
//         } else {
//             beginIdx_ = Base::blockIdx_ * Base::normalCoreProcessNum_ + Base::tailCoreProcessNum_;
//             endIdx_ = beginIdx_ + Base::normalCoreProcessNum_;
//         }

//         Base::curCoreProcessNum_ = endIdx_ - beginIdx_;

//         xGm_.SetGlobalBuffer((__gm__ T1*)x);
//         Base::gradGm_.SetGlobalBuffer((__gm__ T1*)grad);
//         Base::yGm_.SetGlobalBuffer((__gm__ T1*)y);

//         inHW_ = Base::hOutput_ * Base::wOutput_;
//         int64_t fullKernelCount = Base::kernelH_ * Base::kernelW_;
//         maxCount_ = fullKernelCount > MAX_KERNEL_COUNT ? MAX_KERNEL_COUNT : fullKernelCount;
//         pipeIn.InitBuffer(inputQue_, BK_BUFFER_NUM, maxCount_ * sizeof(T1));
//         pipeIn.InitBuffer(maxValBuf_, MERGE_BUF_ALIGN);
//         pipeIn.InitBuffer(Base::argmaxBuf_, Base::argmaxBufferSize_);
//         pipeIn.InitBuffer(curArgmaxBuf_, Base::argmaxBufferSize_);
//         pipeIn.InitBuffer(Base::outputQue_, BK_BUFFER_NUM, Base::outputBufferSize_);
//         pipeIn.InitBuffer(Base::gradQue_, BK_BUFFER_NUM, Base::gradBufferSize_);
//         pipeIn.InitBuffer(Base::helpBuf_, HELP_BUFFER);
//     }

//     __aicore__ inline void Process()
//     {
//         if (Base::blockIdx_ >= Base::usedCoreNum_) {
//             return;
//         }

//         // 阶段1：正向计算所有argmax
//         ForwardCompute();

//         // 阶段2：反向计算所有梯度
//         for (int64_t loopNum = 0; loopNum < Base::curCoreProcessNum_; loopNum++) {
//             Base::ScalarCompute(loopNum);
//             if (Base::hArgmaxActual_ <= 0 || Base::wArgmaxActual_ <= 0) {
//                 Base::ProcessNoArgmaxBlock();
//                 continue;
//             }
//             CopyArgmax();
//             Base::CopyInGrad();
//             BackwardScatter();
//             Base::CopyOut();
//         }
//     }

// private:
//     TQue<QuePosition::VECIN, BK_BUFFER_NUM> inputQue_;
//     TBuf<TPosition::VECCALC> maxValBuf_;
//     TBuf<TPosition::VECCALC> curArgmaxBuf_; // 当前迭代的argmax
//     GlobalTensor<T1> xGm_;
//     int64_t inHW_ = 1;
//     int64_t maxCount_ = 1;
//     int64_t beginIdx_ = 0;
//     int64_t endIdx_ = 0;

//     // 核级变量
//     int64_t ncPerCore_ = 0; // 每个核处理的nc总数
//     int64_t ncPerUb_ = 0;   // 每次搬入UB的nc数
//     int64_t ncOuter_ = 0;   // nc分几次搬入

//     __aicore__ inline void CopyArgmax()
//     {
//         LocalTensor<T2> srcArgmax = Base::argmaxBuf_.Get<T2>();
//         LocalTensor<T2> dstArgmax = curArgmaxBuf_.Get<T2>();

//         __local_mem__ T2* srcAddr = (__local_mem__ T2*)srcArgmax.GetPhyAddr();
//         __local_mem__ T2* dstAddr = (__local_mem__ T2*)dstArgmax.GetPhyAddr();

//         // 源起始偏移（从全量argmax buffer中定位）
//         int64_t srcBaseOffset =
//             Base::highAxisIndex_ * Base::highAxisInner_ * Base::hArgmaxActual_ * Base::wArgmaxAligned_;

//         int64_t dstOffset = 0;

//         // 按nc面和h行拷贝，实现离散到连续的搬运
//         for (int64_t ncIdx = 0; ncIdx < Base::highAxisActual_; ncIdx++) {
//             for (int64_t hIdx = 0; hIdx < Base::hArgmaxActual_; hIdx++) {
//                 // 计算源地址（非连续）
//                 int64_t srcRowOffset =
//                     srcBaseOffset + ncIdx * Base::hArgmax_ * Base::wArgmax_ + hIdx * Base::wArgmax_;

//                 // 向量化拷贝一行
//                 MicroAPI::DataCopy(dstAddr + dstOffset, srcAddr + srcRowOffset, Base::wArgmaxActual_);

//                 dstOffset += Base::wArgmaxAligned_;
//             }
//         }
//     }

//     __aicore__ inline void ForwardCompute()
//     {
//         LocalTensor<T2> argmaxLocal = Base::argmaxBuf_.Get<T2>();
//         __local_mem__ T2* argmaxAddr = (__local_mem__ T2*)argmaxLocal.GetPhyAddr();

//         int64_t outHW = Base::hArgmax_ * Base::wArgmax_;
//         int64_t totalElements = Base::curCoreProcessNum_ * outHW;

//         // 清空argmax buffer
//         Duplicate(argmaxLocal, T2(0), totalElements);

//         for (int64_t i = 0; i < totalElements; i++) {
//             // 从一维索引计算多维索引
//             int64_t ncIdx = i / outHW;
//             int64_t rem = i % outHW;
//             int64_t hIdx = rem / Base::wArgmax_;
//             int64_t wIdx = rem % Base::wArgmax_;

//             // 计算当前元素的kernel参数
//             int64_t curkH, curkW, curInOffset, curOriginIndex;
//             CalcKernelSizeFromIndex(ncIdx, hIdx, wIdx, curkH, curkW, curInOffset, curOriginIndex);

//             // buffer偏移
//             int64_t bufferOffset = i;

//             if (curkH * curkW <= maxCount_) {
//                 NoSplitKernelProcess(curkH, curkW, curInOffset, curOriginIndex, bufferOffset);
//             } else {
//                 SplitKernelProcess(curkH, curkW, curInOffset, curOriginIndex, bufferOffset);
//             }
//         }
//     }

//     __aicore__ inline void BackwardScatter()
//     {
//         uint32_t calCount = Base::outputBufferSize_ / sizeof(computeType);
//         LocalTensor<computeType> yLocal = Base::outputQue_.AllocTensor<computeType>();
//         Duplicate(yLocal, computeType(0), calCount);
//         LocalTensor<T1> gradLocal = Base::gradQue_.DeQue<T1>();
//         LocalTensor<T2> argmaxLocal = curArgmaxBuf_.Get<T2>();
//         __local_mem__ computeType* yAddr = (__local_mem__ computeType*)yLocal.GetPhyAddr();
//         __local_mem__ T1* gradAddr = (__local_mem__ T1*)gradLocal.GetPhyAddr();
//         __local_mem__ T2* argmaxAddr = (__local_mem__ T2*)argmaxLocal.GetPhyAddr();

//         Base::BackwardCompute(yAddr, gradAddr, argmaxAddr);

//         if constexpr (std::negation<std::is_same<T1, float>>::value) {
//             Cast(yLocal.ReinterpretCast<T1>(), yLocal, RoundMode::CAST_RINT, calCount);
//         }
//         Base::outputQue_.EnQue(yLocal);
//         Base::gradQue_.FreeTensor(gradLocal);
//     }

//     __aicore__ inline void CalcKernelSizeFromIndex(
//         int64_t ncIdx, int64_t hIdx, int64_t wIdx, int64_t& curkH, int64_t& curkW, int64_t& curInOffset,
//         int64_t& curOriginIndex)
//     {
//         // ncIdx是相对于当前核的偏移，需要加上核的起始位置
//         int64_t globalNcIdx = beginIdx_ + ncIdx;
//         int64_t ho = hIdx;
//         int64_t wo = wIdx;

//         int64_t curOriginH = ho * Base::strideH_ - Base::padH_;
//         int64_t curOriginW = wo * Base::strideW_ - Base::padW_;
//         curkH = Base::kernelH_;
//         curkW = Base::kernelW_;

//         if (curOriginH < 0) {
//             curkH = curkH + curOriginH;
//             curOriginH = 0;
//         }
//         curkH = (curOriginH + curkH > Base::hOutput_) ? (Base::hOutput_ - curOriginH) : curkH;

//         if (curOriginW < 0) {
//             curkW = curkW + curOriginW;
//             curOriginW = 0;
//         }
//         curkW = (curOriginW + curkW > Base::wOutput_) ? (Base::wOutput_ - curOriginW) : curkW;

//         curOriginIndex = curOriginH * Base::wOutput_ + curOriginW;
//         curInOffset = globalNcIdx * inHW_ + curOriginIndex;
//     }

//     __aicore__ inline void CalcKernelSize(
//         int64_t highIdx, int64_t hIdx, int64_t wIdx, int64_t& curkH, int64_t& curkW, int64_t& curInOffset,
//         int64_t& curOriginIndex)
//     {
//         int64_t ncOffset = Base::highAxisIndex_ * Base::highAxisInner_ + highIdx;
//         int64_t ho = Base::hArgmaxActualStart_ + hIdx;
//         int64_t wo = Base::wArgmaxActualStart_ + wIdx;
//         int64_t curOriginH = ho * Base::strideH_ - Base::padH_;
//         int64_t curOriginW = wo * Base::strideW_ - Base::padW_;
//         curkH = Base::kernelH_;
//         curkW = Base::kernelW_;

//         if (curOriginH < 0) {
//             curkH = curkH + curOriginH;
//             curOriginH = 0;
//         }
//         curkH = (curOriginH + curkH > Base::hOutput_) ? (Base::hOutput_ - curOriginH) : curkH;

//         if (curOriginW < 0) {
//             curkW = curkW + curOriginW;
//             curOriginW = 0;
//         }
//         curkW = (curOriginW + curkW > Base::wOutput_) ? (Base::wOutput_ - curOriginW) : curkW;

//         curOriginIndex = curOriginH * Base::wOutput_ + curOriginW;
//         curInOffset = ncOffset * inHW_ + curOriginIndex;
//     }

//     __aicore__ inline void CopyInMultiRows(int64_t offset, int64_t blockLen, int64_t blockCount)
//     {
//         LocalTensor<T1> xLocal = inputQue_.AllocTensor<T1>();
//         DataCopyPadExtParams<T1> padExtParams = {false, 0, 0, 0};
//         DataCopyExtParams extParams;
//         extParams.blockCount = blockCount;
//         extParams.blockLen = blockLen * sizeof(T1);
//         extParams.srcStride = (Base::wOutput_ - blockLen) * sizeof(T1);
//         extParams.dstStride = 0;
//         DataCopyPad<T1, PaddingMode::Compact>(xLocal, xGm_[offset], extParams, padExtParams);
//         inputQue_.EnQue(xLocal);
//     }

//     __aicore__ inline void CopyInSingleRow(int64_t offset, int64_t blockLen)
//     {
//         LocalTensor<T1> xLocal = inputQue_.AllocTensor<T1>();
//         DataCopyPadExtParams<T1> padExtParams = {false, 0, 0, 0};
//         DataCopyExtParams extParams;
//         extParams.blockCount = 1;
//         extParams.blockLen = blockLen * sizeof(T1);
//         extParams.srcStride = 0;
//         extParams.dstStride = 0;
//         DataCopyPad(xLocal, xGm_[offset], extParams, padExtParams);
//         inputQue_.EnQue(xLocal);
//     }

//     __aicore__ inline void NoSplitKernelProcess(
//         int64_t curkH, int64_t curkW, int64_t curInOffset, int64_t curOriginIndex, int64_t bufferOffset)
//     {
//         CopyInMultiRows(curInOffset, curkW, curkH);
//         ComputeSingleArgmax<false, false>(curkW * curkH, curkW, curOriginIndex, bufferOffset);
//     }

//     __aicore__ inline void SplitKernelProcess(
//         int64_t curkH, int64_t curkW, int64_t curInOffset, int64_t curOriginIndex, int64_t bufferOffset)
//     {
//         InitMergeBuffer(bufferOffset);

//         if (curkW <= maxCount_) {
//             int64_t hFactor = maxCount_ / curkW;
//             int64_t hLoops = (curkH + hFactor - 1) / hFactor;
//             int64_t hTail = curkH - (hLoops - 1) * hFactor;
//             int64_t inputOffset = curInOffset;
//             int64_t kernelOffset = curOriginIndex;

//             for (int64_t hLoop = 0; hLoop < hLoops; hLoop++) {
//                 int64_t curhFactor = (hLoop == hLoops - 1) ? hTail : hFactor;
//                 CopyInMultiRows(inputOffset, curkW, curhFactor);
//                 ComputeSingleArgmax<true, false>(curkW * curhFactor, curkW, kernelOffset, bufferOffset);
//                 inputOffset += curhFactor * Base::wOutput_;
//                 kernelOffset += curhFactor * Base::wOutput_;
//             }
//         } else {
//             int64_t hLoops = curkH;
//             int64_t wFactor = maxCount_;
//             int64_t wLoops = (curkW + wFactor - 1) / wFactor;
//             int64_t wTail = curkW - (wLoops - 1) * wFactor;

//             for (int64_t hLoop = 0; hLoop < hLoops; hLoop++) {
//                 int64_t inputOffset = curInOffset + hLoop * Base::wOutput_;
//                 int64_t kernelOffset = curOriginIndex + hLoop * Base::wOutput_;
//                 for (int64_t wLoop = 0; wLoop < wLoops; wLoop++) {
//                     int64_t curFactor = (wLoop == wLoops - 1) ? wTail : wFactor;
//                     CopyInSingleRow(inputOffset, curFactor);
//                     ComputeSingleArgmax<true, true>(curFactor, curkW, kernelOffset, bufferOffset);
//                     inputOffset += curFactor;
//                     kernelOffset += curFactor;
//                 }
//             }
//         }
//     }

//     __aicore__ inline void InitMergeBuffer(int64_t bufferOffset)
//     {
//         LocalTensor<T2> argmaxLocal = Base::argmaxBuf_.Get<T2>();
//         __local_mem__ T2* argmaxAddr = (__local_mem__ T2*)argmaxLocal.GetPhyAddr();
//         LocalTensor<float> maxValLocal = maxValBuf_.Get<float>();
//         __local_mem__ float* maxValAddr = (__local_mem__ float*)maxValLocal.GetPhyAddr();

//         __VEC_SCOPE__
//         {
//             MicroAPI::RegTensor<float> negInfVal;
//             DuplicateNegInfReg<float>(negInfVal);
//             MicroAPI::MaskReg pregOne = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::VL1>();
//             StoreOneElement<float, float>(maxValAddr, negInfVal, pregOne, 0);

//             MicroAPI::RegTensor<T2> negOneIndex;
//             MicroAPI::Duplicate(negOneIndex, T2(-1));
//             StoreOneElement<T2, T2>(argmaxAddr, negOneIndex, pregOne, bufferOffset);
//         }
//     }

//     template <bool MERGE, bool SPLITKW>
//     __aicore__ inline void ComputeSingleArgmax(
//         int64_t dataCount, int64_t curKw, int64_t curOriginIndex, int64_t bufferOffset)
//     {
//         LocalTensor<T1> xLocal = inputQue_.DeQue<T1>();
//         __local_mem__ T1* xLocalAddr = (__local_mem__ T1*)xLocal.GetPhyAddr();
//         LocalTensor<T2> argmaxLocal = Base::argmaxBuf_.Get<T2>();
//         __local_mem__ T2* argmaxAddr = (__local_mem__ T2*)argmaxLocal.GetPhyAddr();
//         LocalTensor<float> maxValLocal = maxValBuf_.Get<float>();
//         __local_mem__ float* maxValAddr = (__local_mem__ float*)maxValLocal.GetPhyAddr();

//         int64_t adjustedCount = dataCount;
//         union {
//             float f;
//             unsigned int i;
//         } minValue;
//         minValue.i = FLOAT32_NEG_INF;

//         constexpr uint32_t repeatElm = platform::GetVRegSize() / sizeof(float);
//         uint16_t repeatTimes = CeilDivision(adjustedCount, repeatElm);
//         uint32_t num = repeatTimes * repeatElm;
//         uint32_t padNum = num - adjustedCount;

//         constexpr int32_t padIndex = -1;

//         __VEC_SCOPE__
//         {
//             DuplicateNegInf<T1>(xLocalAddr, padNum, adjustedCount);
//             MicroAPI::RegTensor<float> res;
//             MicroAPI::RegTensor<int32_t> resIndex;
//             MicroAPI::RegTensor<int32_t> index;
//             MicroAPI::RegTensor<float> vd0;
//             MicroAPI::MaskReg cmpMaskNanReg;
//             MicroAPI::MaskReg cmpMaskReg;
//             MicroAPI::MaskReg maskAll = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();

//             MicroAPI::Duplicate(resIndex, padIndex);
//             MicroAPI::Duplicate(res, minValue.f);
//             MicroAPI::Arange(index, 0);
//             for (uint16_t i = 0; i < repeatTimes; i++) {
//                 MicroAPI::MaskReg p0 = MicroAPI::UpdateMask<float>(num);
//                 MicroAPI::AddrReg offset = MicroAPI::CreateAddrReg<T1>(i, repeatElm);
//                 LoadOneTensor<T1>(xLocalAddr, vd0, p0, offset);
//                 MicroAPI::Compare<float, CMPMODE::NE>(cmpMaskNanReg, vd0, vd0, maskAll);
//                 MicroAPI::Compare<float, CMPMODE::GT>(cmpMaskReg, vd0, res, maskAll);
//                 MicroAPI::MaskXor(cmpMaskReg, cmpMaskReg, cmpMaskNanReg, maskAll);
//                 MicroAPI::Select(res, vd0, res, cmpMaskReg);
//                 MicroAPI::Select(resIndex, index, resIndex, cmpMaskReg);
//                 MicroAPI::Adds(index, index, repeatElm, maskAll);
//             }
//             ReduceMaxWithIndex<float>(res, index, res, resIndex, padIndex);
//             MicroAPI::MaskReg pregOne = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::VL1>();
//             MicroAPI::RegTensor<T2> realResIndex;
//             CalcRealIndex<T2, SPLITKW>(realResIndex, index, curKw, Base::wOutput_, curOriginIndex);

//             if constexpr (MERGE) {
//                 MicroAPI::RegTensor<T2> lastResIndex;
//                 LoadOneElement<T2, T2>(argmaxAddr, lastResIndex, pregOne, bufferOffset);
//                 MicroAPI::RegTensor<float> lastRes;
//                 LoadOneElement<float, float>(maxValAddr, lastRes, pregOne, 0);
//                 MicroAPI::MaskReg nanMaskReg;
//                 MicroAPI::MaskReg notNanMaskReg;
//                 MicroAPI::Compare<float, CMPMODE::NE>(nanMaskReg, res, res, maskAll);
//                 MicroAPI::Compare<float, CMPMODE::GT>(notNanMaskReg, res, lastRes, maskAll);
//                 MicroAPI::MaskXor(notNanMaskReg, notNanMaskReg, nanMaskReg, maskAll);
//                 MicroAPI::Select(res, res, lastRes, notNanMaskReg);
//                 MicroAPI::Select(realResIndex, realResIndex, lastResIndex, notNanMaskReg);
//                 MicroAPI::LocalMemBar<MicroAPI::MemType::VEC_LOAD, MicroAPI::MemType::VEC_STORE>();
//             }
//             StoreOneElement<T2, T2>(argmaxAddr, realResIndex, pregOne, bufferOffset);
//             if constexpr (MERGE) {
//                 StoreOneElement<float, float>(maxValAddr, res, pregOne, 0);
//             }
//         }
//         inputQue_.FreeTensor(xLocal);
//     }

// } // namespace MaxPoolGradNCHWBigKernelNameSpace
// #endif // MAX_POOL_GRAD_BIG_KERNEL_H_
