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
 * \file max_pool_v3_grad_nchw_small_kernel.h
 * \brief MaxPoolV3Grad NCHW small-kernel template without the PIPE_ALL barrier.
 */

#ifndef MAX_POOL_V3_GRAD_NCHW_SMALL_KERNEL_H
#define MAX_POOL_V3_GRAD_NCHW_SMALL_KERNEL_H

#include <limits>
#include <type_traits>

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "../inc/platform.h"
#include "max_pool_grad_struct.h"
#include "max_pool_grad_nchw_backward_base.h"
#include "pool_utils/arch35/compute/max_pool_negative_value.h"
#include "pool_utils/arch35/index/max_pool_with_argmax_index.h"
#include "pool_utils/arch35/data_move/pool_calc_buffer_data_move.h"
#include "../pool_3d_common/arch35/pool_big_kernel_utils.h"
#include "../pool_3d_common/arch35/pool_3d_common.h"
#include "simt_api/asc_simt.h"

namespace MaxPoolV3GradNCHWSmallKernelNameSpace {
using namespace AscendC;
using MaxPoolGradNCHWNameSpace::ConvertIndexInt32FastDiv;
using MaxPoolGradNCHWNameSpace::ConvertIndexInt32FastDivVF;
using MaxPoolGradNCHWNameSpace::ConvertIndexNcInt32FastDivVF;
using MaxPoolGradWithArgmaxNHWCNameSpace::MaxPoolGradWithArgmaxNCHWTilingCommonData;

constexpr uint32_t BUFFER_NUM = 2;
constexpr int64_t RATIO = 2;
constexpr uint32_t INT_INDEX_LANES = 64;
constexpr uint16_t UINT8_HIGH_MASK = 0x00FF;
constexpr uint16_t UINT8_SIGN_BIT = 0x0080;

/*
 * 功能：整数 SIMD 前向计算中 gather 目标类型与比较类型的映射。
 * 说明：b8 的 gather 只支持落入 b16 目标，因此 8 位数据统一提升到 16 位比较；
 *       64 位类型需要使用双寄存器 RegTraitNumTwo。
 */
template <typename T>
struct NchwIntVecTraits {
    using ComputeT = T;
    static constexpr bool MASK_8BIT = false;
    static constexpr bool SIGN_8BIT = false;
};

template <>
struct NchwIntVecTraits<int8_t> {
    using ComputeT = int16_t;
    static constexpr bool MASK_8BIT = true;
    static constexpr bool SIGN_8BIT = true;
};

template <>
struct NchwIntVecTraits<uint8_t> {
    using ComputeT = uint16_t;
    static constexpr bool MASK_8BIT = true;
    static constexpr bool SIGN_8BIT = false;
};

template <typename TYPE_ORIG_X, const uint32_t IS_CHECK_RANGE>
class PoolGradNCHWSmallKernelV3
    : public MaxPoolGradNCHWBackwardBaseNameSpace::MaxPoolGradNCHWBackwardBase<TYPE_ORIG_X, IS_CHECK_RANGE> {
    using Base = MaxPoolGradNCHWBackwardBaseNameSpace::MaxPoolGradNCHWBackwardBase<TYPE_ORIG_X, IS_CHECK_RANGE>;

public:
    __aicore__ inline PoolGradNCHWSmallKernelV3(TPipe& pipeIn,
                                                const MaxPoolGradWithArgmaxNCHWTilingCommonData& tilingData)
        : pipe_(pipeIn), tilingData_(tilingData)
    {}

    __aicore__ inline void Init(GM_ADDR orig_x, GM_ADDR orig_y, GM_ADDR grads, GM_ADDR y);
    __aicore__ inline void Process();
    __aicore__ inline void ForwardScalarCompute();
    __aicore__ inline void ConvertIndexWithoutPadAlignInt32(Reg::RegTensor<int32_t>& srcReg, uint32_t wStrideOffset,
                                                            int32_t left, int32_t wInput, int32_t hIndexBase,
                                                            Reg::RegTensor<int32_t>& dstReg, int32_t ncInputOffset,
                                                            uint32_t magic, uint32_t shift);
    __simd_callee__ inline void ConvertIndexWithoutPadAlignInt32VF(Reg::RegTensor<int32_t>& srcReg,
                                                                   uint32_t wStrideOffset, int32_t left, int32_t wInput,
                                                                   int32_t hIndexBase, Reg::RegTensor<int32_t>& dstReg,
                                                                   int32_t ncInputOffset, uint32_t magic,
                                                                   uint32_t shift);
    __simd_callee__ inline void ConvertIndexWithoutPadAlignNcInt32(
        Reg::RegTensor<int32_t>& srcReg, uint32_t wStrideOffset, int32_t left, int32_t wInput, int32_t hIndexBase,
        Reg::RegTensor<int32_t>& dstReg, int32_t ncInputOffset, int32_t ncOutputCount, int32_t inputNcSize,
        uint32_t magicNc, uint32_t shiftNc, uint32_t magicWStride, uint32_t shiftWStride);

    __simd_callee__ inline void ProcessW(__local_mem__ TYPE_ORIG_X* computeAddr, int32_t hOffset,
                                         uint16_t wStrideOffset, Reg::RegTensor<int32_t>& indexReg, uint16_t hKernel,
                                         uint16_t wKernel, uint16_t repeatElem, Reg::RegTensor<int32_t>& maxIndexReg,
                                         uint32_t hDilation, uint32_t wDilation);
    __simd_callee__ inline void ProcessWFloat(__local_mem__ TYPE_ORIG_X* computeAddr, int32_t hOffset,
                                              uint16_t wStrideOffset, Reg::RegTensor<int32_t>& indexReg,
                                              uint16_t hKernel, uint16_t wKernel, uint16_t repeatElem,
                                              Reg::RegTensor<int32_t>& maxIndexReg, uint32_t hDilation,
                                              uint32_t wDilation);
    __simd_callee__ inline void ProcessWInt(__local_mem__ TYPE_ORIG_X* computeAddr, int32_t hOffset,
                                            uint16_t wStrideOffset, Reg::RegTensor<int32_t>& indexReg, uint16_t hKernel,
                                            uint16_t wKernel, uint16_t repeatElem, Reg::RegTensor<int32_t>& maxIndexReg,
                                            uint32_t hDilation, uint32_t wDilation);

    __simd_vf__ inline void BackwardIntComputeSimdVf(__ubuf__ TYPE_ORIG_X* yAddr, __ubuf__ TYPE_ORIG_X* gradAddr,
                                                     __ubuf__ int32_t* argmaxAddr, uint16_t hArgmax, uint16_t wArgmax,
                                                     int32_t wArgmaxAligned, uint16_t highAxis, uint16_t wPro,
                                                     bool isOverlap, int32_t wFull, int32_t wOutAligned,
                                                     int32_t wOutActual, int32_t hOutActual, int32_t curH, int32_t curW,
                                                     int32_t ncStride);
    __simd_vf__ inline void SingleRowGatherSimdVf(__ubuf__ TYPE_ORIG_X* computeAddr, __ubuf__ int32_t* argmaxAddr,
                                                  uint16_t loopW, uint16_t repeatsElem, uint16_t tailRepeatsElem,
                                                  uint16_t hKernel, uint16_t wKernel, uint32_t wStride,
                                                  uint32_t highAxisActual, uint32_t hOutputActual,
                                                  uint32_t wOutputActual, uint32_t hInputActualPad,
                                                  uint32_t wInputActualAlignedPad, uint32_t hDilation,
                                                  uint32_t wDilation, int32_t left, int32_t hIndexBase, int32_t wInput,
                                                  uint32_t magic, uint32_t shift, uint32_t strideH);
    __simd_vf__ inline void MultiRowGatherSimdVf(__ubuf__ TYPE_ORIG_X* computeAddr, __ubuf__ int32_t* argmaxAddr,
                                                 uint32_t wOutputActual, uint16_t hKernel, uint16_t wKernel,
                                                 uint32_t wStride, uint32_t rate2D, uint16_t hBatchCount,
                                                 uint16_t hLoopTimes, uint16_t repeatsElem, uint16_t tailRepeatsElem,
                                                 uint32_t highAxisActual, uint32_t hInputActualPad,
                                                 uint32_t wInputActualAlignedPad, uint32_t hDilation,
                                                 uint32_t wDilation, int32_t left, int32_t hIndexBase, int32_t wInput,
                                                 uint32_t magic, uint32_t shift);
    __simd_vf__ inline void DupAndCopyToCalcBufferSimdVf(__ubuf__ TYPE_ORIG_X* dstAddr, __ubuf__ TYPE_ORIG_X* srcAddr,
                                                         uint16_t highAxis, uint16_t hRows, uint16_t hPad,
                                                         uint16_t wPad, uint16_t loopCols, uint16_t tailCols,
                                                         uint32_t repeatElm, uint32_t srcBatchStride,
                                                         uint32_t srcRowStride, uint32_t dstBatchStride,
                                                         uint32_t dstRowStride, uint32_t wInputPadActualAlign,
                                                         uint16_t downOffset);
    __simd_callee__ inline void FilterIntMask32(Reg::MaskReg& preg, Reg::RegTensor<int32_t>& hLoc,
                                                Reg::RegTensor<int32_t>& wLoc, int32_t hMax, int32_t wMax);
    __simd_vf__ inline void ProcessSingleNcBatch(__ubuf__ TYPE_ORIG_X* computeAddr, __ubuf__ int32_t* argmaxAddr,
                                                 uint32_t ncInputOffset, int32_t hOffset, uint16_t repeatsElem,
                                                 uint16_t hKernel, uint16_t wKernel, uint16_t wInputActualAlignedPad,
                                                 int32_t rate3D, int32_t num2D, int32_t rate2D, int32_t wOutputActual,
                                                 int32_t wStride, int32_t left, int32_t wInput, int32_t hIndexBase,
                                                 int32_t ncOutputCount, int32_t inputNcSize, uint32_t hDilation,
                                                 uint32_t wDilation, uint32_t magicNc, uint32_t shiftNc,
                                                 uint32_t magicWStride, uint32_t shiftWStride);

    __aicore__ inline void MultiRowGather(__local_mem__ TYPE_ORIG_X* computeAddr, __local_mem__ int32_t* argmaxAddr);
    __aicore__ inline void SingleRowGather(__local_mem__ TYPE_ORIG_X* computeAddr, __local_mem__ int32_t* argmaxAddr);
    __aicore__ inline void MultiNcGather(__local_mem__ TYPE_ORIG_X* computeAddr, __local_mem__ int32_t* argmaxAddr);
    __aicore__ inline void DupAndCopyToCalcBuffer(__local_mem__ TYPE_ORIG_X* dstAddr,
                                                  __local_mem__ TYPE_ORIG_X* srcAddr);
    __aicore__ inline void ForwardCopyIn();
    __aicore__ inline void Forward();
    __aicore__ inline void Backward();
    __aicore__ inline void BackwardInt();
    __aicore__ inline void BackwardIntCompute(__local_mem__ TYPE_ORIG_X* yAddr, __local_mem__ TYPE_ORIG_X* gradAddr,
                                              __local_mem__ int32_t* argmaxAddr);
    __simd_callee__ inline void FilterIntMask16(Reg::MaskReg& preg, Reg::RegTensor<int16_t>& hLoc,
                                                Reg::RegTensor<int16_t>& wLoc, int32_t hMax, int32_t wMax);
    __aicore__ inline void IdentityCopyGradToOutput();

    TPipe& pipe_;
    const MaxPoolGradWithArgmaxNCHWTilingCommonData& tilingData_;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQue_;
    TBuf<TPosition::VECCALC> inputCalcBuff_;
    TBuf<TPosition::VECCALC> argmaxBuff_;

    GlobalTensor<TYPE_ORIG_X> xGm_;

    int64_t hInputActualPad_ = 0;
    int64_t wInputActualPad_ = 0;
    int64_t wInputActualAlignedPad_ = 0;
    int64_t leftOffsetToInputLeft_ = 0;
    int64_t rightOffsetToInputRight_ = 0;
    int64_t topOffsetToInputTop_ = 0;
    int64_t downOffsetToInputDown_ = 0;
    int64_t highInputOffset_ = 0;
    int64_t forwardhInputOffset_ = 0;
    int64_t forwardwInputOffset_ = 0;
    int64_t hInputActualNoPad_ = 0;
    int64_t wInputActualNoPad_ = 0;
    int64_t forwardHighAxisIndex_ = 0;
    int64_t forwardhighAxisActual_ = 0;
    int64_t forwardHAxisIndex_ = 0;
    int64_t hOutputReal_ = 0;
    int64_t wOutputReal_ = 0;
    bool isPad_ = false;

    constexpr static int32_t BLOCK_SIZE = platform::GetUbBlockSize();
    constexpr static int32_t V_REG_SIZE = platform::GetVRegSize();
    constexpr static uint16_t vlT1_ = platform::GetVRegSize() / sizeof(TYPE_ORIG_X);
};

template <typename TYPE_ORIG_X, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void PoolGradNCHWSmallKernelV3<TYPE_ORIG_X, IS_CHECK_RANGE>::Init(GM_ADDR orig_x, GM_ADDR orig_y,
                                                                                    GM_ADDR grads, GM_ADDR y)
{
    Base::ParseTilingData(tilingData_);
    Base::blockIdx_ = GetBlockIdx();
    if (Base::blockIdx_ >= Base::usedCoreNum_) {
        return;
    }
    Base::curCoreProcessNum_ = (Base::blockIdx_ + 1 == Base::usedCoreNum_) ? Base::tailCoreProcessNum_ :
                                                                             Base::normalCoreProcessNum_;
    xGm_.SetGlobalBuffer((__gm__ TYPE_ORIG_X*)orig_x);
    Base::gradGm_.SetGlobalBuffer((__gm__ TYPE_ORIG_X*)grads);
    Base::yGm_.SetGlobalBuffer((__gm__ TYPE_ORIG_X*)y);

    isPad_ = tilingData_.isPad != 0;

    pipe_.InitBuffer(inputQue_, BUFFER_NUM, tilingData_.inputBufferSize);
    if (isPad_) {
        pipe_.InitBuffer(inputCalcBuff_, tilingData_.inputBufferSize);
    }

    pipe_.InitBuffer(argmaxBuff_, Base::argmaxBufferSize_);
    pipe_.InitBuffer(Base::outputQue_, BUFFER_NUM, Base::outputBufferSize_);
    pipe_.InitBuffer(Base::gradQue_, BUFFER_NUM, Base::gradBufferSize_);
    pipe_.InitBuffer(Base::helpBuf_, HELP_BUFFER);
}

template <typename TYPE_ORIG_X, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void PoolGradNCHWSmallKernelV3<TYPE_ORIG_X, IS_CHECK_RANGE>::Forward()
{
    LocalTensor<TYPE_ORIG_X> inputLocal = inputQue_.template DeQue<TYPE_ORIG_X>();
    __local_mem__ TYPE_ORIG_X* inputQueAddr = (__local_mem__ TYPE_ORIG_X*)inputLocal.GetPhyAddr();
    __local_mem__ TYPE_ORIG_X* computeAddr = inputQueAddr;
    if (isPad_) {
        LocalTensor<TYPE_ORIG_X> caclBuffLocal = inputCalcBuff_.template Get<TYPE_ORIG_X>();
        __local_mem__ TYPE_ORIG_X* inputBuffAddr = (__local_mem__ TYPE_ORIG_X*)caclBuffLocal.GetPhyAddr();
        if constexpr (std::is_integral<TYPE_ORIG_X>::value) {
            constexpr TYPE_ORIG_X padValue = std::is_signed<TYPE_ORIG_X>::value ?
                                                 std::numeric_limits<TYPE_ORIG_X>::lowest() :
                                                 static_cast<TYPE_ORIG_X>(0);
            int32_t padCount = static_cast<int32_t>(Base::highAxisActual_ * hInputActualPad_ * wInputActualAlignedPad_);
            Duplicate(caclBuffLocal, padValue, padCount);
        }
        DupAndCopyToCalcBuffer(inputBuffAddr, inputQueAddr);
        computeAddr = inputBuffAddr;
    }
    LocalTensor<int32_t> argmaxLocal = argmaxBuff_.template Get<int32_t>();
    __local_mem__ int32_t* argmaxAddr = (__local_mem__ int32_t*)argmaxLocal.GetPhyAddr();

    if (Base::wArgmaxActual_ * RATIO > Base::vlArgmax_) {
        SingleRowGather(computeAddr, argmaxAddr);
    } else if (Base::hArgmaxActual_ * Base::wArgmaxActual_ * RATIO > Base::vlArgmax_) {
        MultiRowGather(computeAddr, argmaxAddr);
    } else {
        MultiNcGather(computeAddr, argmaxAddr);
    }

    inputQue_.FreeTensor(inputLocal);
}

template <typename TYPE_ORIG_X, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void PoolGradNCHWSmallKernelV3<TYPE_ORIG_X, IS_CHECK_RANGE>::Backward()
{
    if constexpr (std::is_integral<TYPE_ORIG_X>::value) {
        BackwardInt();
    } else {
        uint32_t calCount = Base::outputBufferSize_ / sizeof(computeType);
        LocalTensor<computeType> yLocal = Base::outputQue_.template AllocTensor<computeType>();
        Duplicate(yLocal, computeType(0), calCount);
        LocalTensor<TYPE_ORIG_X> gradLocal = Base::gradQue_.template DeQue<TYPE_ORIG_X>();
        LocalTensor<int32_t> argmaxLocal = argmaxBuff_.template Get<int32_t>();
        __local_mem__ computeType* yAddr = (__local_mem__ computeType*)yLocal.GetPhyAddr();
        __local_mem__ TYPE_ORIG_X* gradAddr = (__local_mem__ TYPE_ORIG_X*)gradLocal.GetPhyAddr();
        __local_mem__ int32_t* argmaxAddr = (__local_mem__ int32_t*)argmaxLocal.GetPhyAddr();

        Base::BackwardCompute(yAddr, gradAddr, argmaxAddr);

        if constexpr (std::negation<std::is_same<TYPE_ORIG_X, float>>::value) {
            Cast(yLocal.ReinterpretCast<TYPE_ORIG_X>(), yLocal, RoundMode::CAST_RINT, calCount);
        }
        Base::outputQue_.EnQue(yLocal);
        Base::gradQue_.FreeTensor(gradLocal);
    }
}

template <typename TYPE_ORIG_X, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void PoolGradNCHWSmallKernelV3<TYPE_ORIG_X, IS_CHECK_RANGE>::BackwardInt()
{
    uint32_t calCount = static_cast<uint32_t>(Base::outputBufferSize_ / sizeof(TYPE_ORIG_X));
    LocalTensor<TYPE_ORIG_X> yLocal = Base::outputQue_.template AllocTensor<TYPE_ORIG_X>();
    Duplicate(yLocal, TYPE_ORIG_X(0), calCount);
    LocalTensor<TYPE_ORIG_X> gradLocal = Base::gradQue_.template DeQue<TYPE_ORIG_X>();
    LocalTensor<int32_t> argmaxLocal = argmaxBuff_.template Get<int32_t>();
    __local_mem__ TYPE_ORIG_X* yAddr = (__local_mem__ TYPE_ORIG_X*)yLocal.GetPhyAddr();
    __local_mem__ TYPE_ORIG_X* gradAddr = (__local_mem__ TYPE_ORIG_X*)gradLocal.GetPhyAddr();
    __local_mem__ int32_t* argmaxAddr = (__local_mem__ int32_t*)argmaxLocal.GetPhyAddr();

    BackwardIntCompute(yAddr, gradAddr, argmaxAddr);

    Base::outputQue_.EnQue(yLocal);
    Base::gradQue_.FreeTensor(gradLocal);
}

template <typename TYPE_ORIG_X, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void PoolGradNCHWSmallKernelV3<TYPE_ORIG_X, IS_CHECK_RANGE>::BackwardIntCompute(
    __local_mem__ TYPE_ORIG_X* yAddr, __local_mem__ TYPE_ORIG_X* gradAddr, __local_mem__ int32_t* argmaxAddr)
{
    // 整数累加按原 dtype 位宽回绕，等价于先 int64 累加再截断到原 dtype。
    const uint16_t hArgmax = static_cast<uint16_t>(Base::hArgmaxActual_);
    const uint16_t wArgmax = static_cast<uint16_t>(Base::wArgmaxActual_);
    const int64_t wArgmaxAligned = Base::wArgmaxAligned_;
    const uint16_t highAxis = static_cast<uint16_t>(Base::highAxisActual_);
    const uint16_t wPro = static_cast<uint16_t>(Base::curWProBatchSize_ > 0 ? Base::curWProBatchSize_ : 1);
    const bool isOverlap = Base::isOverlap_;
    const int32_t wFull = static_cast<int32_t>(Base::wOutput_);
    const int32_t wOutAligned = static_cast<int32_t>(Base::wOutputAligned_);
    const int32_t wOutActual = static_cast<int32_t>(Base::wOutputActual_);
    const int32_t hOutActual = static_cast<int32_t>(Base::hOutputActual_);
    const int32_t curH = static_cast<int32_t>(Base::hAxisIndex_ * Base::hOutputInner_);
    const int32_t curW = static_cast<int32_t>(Base::wAxisIndex_ * Base::wOutputInner_);
    const int32_t ncStride = hOutActual * wOutAligned;

    BackwardIntComputeSimdVf(yAddr, gradAddr, argmaxAddr, hArgmax, wArgmax, wArgmaxAligned, highAxis, wPro, isOverlap,
                             wFull, wOutAligned, wOutActual, hOutActual, curH, curW, ncStride);
}

template <typename TYPE_ORIG_X, const uint32_t IS_CHECK_RANGE>
__simd_vf__ inline void PoolGradNCHWSmallKernelV3<TYPE_ORIG_X, IS_CHECK_RANGE>::BackwardIntComputeSimdVf(
    __ubuf__ TYPE_ORIG_X* yAddr, __ubuf__ TYPE_ORIG_X* gradAddr, __ubuf__ int32_t* argmaxAddr, uint16_t hArgmax,
    uint16_t wArgmax, int32_t wArgmaxAligned, uint16_t highAxis, uint16_t wPro, bool isOverlap, int32_t wFull,
    int32_t wOutAligned, int32_t wOutActual, int32_t hOutActual, int32_t curH, int32_t curW, int32_t ncStride)
{
    Reg::RegTensor<int32_t> laneIdx;
    Reg::RegTensor<int32_t> wLocal;
    Reg::RegTensor<int32_t> argOff;
    Reg::RegTensor<int32_t> gradOff;
    Reg::RegTensor<int32_t> targetIdx;
    Reg::RegTensor<int32_t> hIdx;
    Reg::RegTensor<int32_t> wIdx;
    Reg::RegTensor<int32_t> hLocal;
    Reg::RegTensor<int32_t> wLocalIn;
    Reg::RegTensor<int32_t> yOff;
    Reg::RegTensor<int32_t> wFullReg;
    Reg::MaskReg allMask = Reg::CreateMask<int32_t, Reg::MaskPattern::ALL>();
    Reg::Duplicate(wFullReg, wFull);

    for (uint16_t nc = 0; nc < highAxis; nc++) {
        const int64_t argBase = static_cast<int64_t>(nc) * hArgmax * wArgmax;
        const int64_t gradBase = static_cast<int64_t>(nc) * hArgmax * wArgmaxAligned;
        for (uint16_t h = 0; h < hArgmax; h++) {
            const int64_t argRowBase = argBase + static_cast<int64_t>(h) * wArgmax;
            const int64_t gradRowBase = gradBase + static_cast<int64_t>(h) * wArgmaxAligned;
            const uint16_t rowResidues = wPro < wArgmax ? wPro : wArgmax;
            for (uint16_t r = 0; r < rowResidues; r++) {
                const uint16_t cols = static_cast<uint16_t>((wArgmax - r + wPro - 1) / wPro);
                const uint16_t chunks = static_cast<uint16_t>((cols + INT_INDEX_LANES - 1) / INT_INDEX_LANES);
                for (uint16_t chunk = 0; chunk < chunks; chunk++) {
                    const uint16_t c0 = static_cast<uint16_t>(chunk * INT_INDEX_LANES);
                    uint32_t count = static_cast<uint32_t>((cols - c0) < INT_INDEX_LANES ? (cols - c0) :
                                                                                           INT_INDEX_LANES);
                    Reg::Arange(laneIdx, static_cast<int32_t>(0));
                    Reg::Adds(laneIdx, laneIdx, static_cast<int32_t>(c0), allMask);
                    Reg::Muls(wLocal, laneIdx, static_cast<int32_t>(wPro), allMask);
                    Reg::Adds(wLocal, wLocal, static_cast<int32_t>(r), allMask);
                    Reg::Adds(argOff, wLocal, static_cast<int32_t>(argRowBase), allMask);
                    Reg::Adds(gradOff, wLocal, static_cast<int32_t>(gradRowBase), allMask);

                    uint32_t count32 = count;
                    Reg::MaskReg mask32 = Reg::UpdateMask<int32_t>(count32);
                    Reg::DataCopyGather(targetIdx, argmaxAddr, (Reg::RegTensor<uint32_t>&)argOff, mask32);

                    // argmax 中是全局 h/w 扁平偏移，需要换算到当前 block 的 y 缓冲布局。
                    Reg::Div(hIdx, targetIdx, wFullReg, mask32);
                    Reg::Muls(wIdx, hIdx, wFull, mask32);
                    Reg::Sub(wIdx, targetIdx, wIdx, mask32);
                    Reg::Adds(hLocal, hIdx, -curH, mask32);
                    Reg::Adds(wLocalIn, wIdx, -curW, mask32);
                    Reg::Muls(yOff, hLocal, wOutAligned, mask32);
                    Reg::Add(yOff, yOff, wLocalIn, mask32);
                    Reg::Adds(yOff, yOff, static_cast<int32_t>(nc) * ncStride, mask32);

                    if (isOverlap) {
                        Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
                    }

                    if constexpr (sizeof(TYPE_ORIG_X) == 1) {
                        Reg::RegTensor<uint16_t> yOffU16;
                        Reg::RegTensor<uint16_t> gradOffU16;
                        Reg::Pack(yOffU16, yOff);
                        Reg::Pack(gradOffU16, gradOff);
                        uint32_t count16 = count;
                        Reg::MaskReg mask16 = Reg::UpdateMask<int16_t>(count16);
                        if constexpr (IS_CHECK_RANGE == 1) {
                            Reg::RegTensor<uint16_t> hLocU16;
                            Reg::RegTensor<uint16_t> wLocU16;
                            Reg::Pack(hLocU16, hLocal);
                            Reg::Pack(wLocU16, wLocalIn);
                            FilterIntMask16(mask16, (Reg::RegTensor<int16_t>&)hLocU16,
                                            (Reg::RegTensor<int16_t>&)wLocU16, hOutActual, wOutActual);
                        }
                        Reg::RegTensor<int16_t> yReg;
                        Reg::RegTensor<int16_t> gradReg;
                        Reg::DataCopyGather(yReg, yAddr, yOffU16, mask16);
                        Reg::DataCopyGather(gradReg, gradAddr, gradOffU16, mask16);
                        // b8 的 scatter 按 b16 掩码取每个 lane 的低字节写回，等价于模 256 回绕，
                        // 无需 Cast/Pack 改变 lane 映射。
                        Reg::Add(yReg, yReg, gradReg, mask16);
                        Reg::DataCopyScatter((__local_mem__ int8_t*)yAddr, (Reg::RegTensor<int8_t>&)yReg, yOffU16,
                                             mask16);
                    } else if constexpr (sizeof(TYPE_ORIG_X) == 2) {
                        Reg::RegTensor<uint16_t> yOffU16;
                        Reg::RegTensor<uint16_t> gradOffU16;
                        Reg::Pack(yOffU16, yOff);
                        Reg::Pack(gradOffU16, gradOff);
                        uint32_t count16 = count;
                        Reg::MaskReg mask16 = Reg::UpdateMask<TYPE_ORIG_X>(count16);
                        if constexpr (IS_CHECK_RANGE == 1) {
                            Reg::RegTensor<uint16_t> hLocU16;
                            Reg::RegTensor<uint16_t> wLocU16;
                            Reg::Pack(hLocU16, hLocal);
                            Reg::Pack(wLocU16, wLocalIn);
                            FilterIntMask16(mask16, (Reg::RegTensor<int16_t>&)hLocU16,
                                            (Reg::RegTensor<int16_t>&)wLocU16, hOutActual, wOutActual);
                        }
                        Reg::RegTensor<TYPE_ORIG_X> yReg;
                        Reg::RegTensor<TYPE_ORIG_X> gradReg;
                        Reg::DataCopyGather(yReg, yAddr, yOffU16, mask16);
                        Reg::DataCopyGather(gradReg, gradAddr, gradOffU16, mask16);
                        Reg::Add(yReg, yReg, gradReg, mask16);
                        Reg::DataCopyScatter(yAddr, yReg, yOffU16, mask16);
                    } else if constexpr (sizeof(TYPE_ORIG_X) == 4) {
                        if constexpr (IS_CHECK_RANGE == 1) {
                            FilterIntMask32(mask32, hLocal, wLocalIn, hOutActual, wOutActual);
                        }
                        Reg::RegTensor<TYPE_ORIG_X> yReg;
                        Reg::RegTensor<TYPE_ORIG_X> gradReg;
                        Reg::DataCopyGather(yReg, yAddr, (Reg::RegTensor<uint32_t>&)yOff, mask32);
                        Reg::DataCopyGather(gradReg, gradAddr, (Reg::RegTensor<uint32_t>&)gradOff, mask32);
                        Reg::Add(yReg, yReg, gradReg, mask32);
                        Reg::DataCopyScatter(yAddr, yReg, (Reg::RegTensor<uint32_t>&)yOff, mask32);
                    } else {
                        uint32_t count64 = count;
                        Reg::MaskReg mask64 = Reg::UpdateMask<TYPE_ORIG_X, Reg::RegTraitNumTwo>(count64);
                        if constexpr (IS_CHECK_RANGE == 1) {
                            FilterIntMask32(mask64, hLocal, wLocalIn, hOutActual, wOutActual);
                        }
                        Reg::RegTensor<TYPE_ORIG_X, Reg::RegTraitNumTwo> yReg;
                        Reg::RegTensor<TYPE_ORIG_X, Reg::RegTraitNumTwo> gradReg;
                        Reg::DataCopyGather(yReg, yAddr, (Reg::RegTensor<uint32_t>&)yOff, mask64);
                        Reg::DataCopyGather(gradReg, gradAddr, (Reg::RegTensor<uint32_t>&)gradOff, mask64);
                        Reg::Add(yReg, yReg, gradReg, mask64);
                        Reg::DataCopyScatter(yAddr, yReg, (Reg::RegTensor<uint32_t>&)yOff, mask64);
                    }
                }
            }
        }
    }
}

template <typename TYPE_ORIG_X, const uint32_t IS_CHECK_RANGE>
__simd_callee__ inline void PoolGradNCHWSmallKernelV3<TYPE_ORIG_X, IS_CHECK_RANGE>::FilterIntMask16(
    Reg::MaskReg& preg, Reg::RegTensor<int16_t>& hLoc, Reg::RegTensor<int16_t>& wLoc, int32_t hMax, int32_t wMax)
{
    Reg::RegTensor<int16_t> zeroReg;
    Reg::RegTensor<int16_t> hMaxReg;
    Reg::RegTensor<int16_t> wMaxReg;
    Reg::MaskReg gtMask = Reg::CreateMask<int16_t, Reg::MaskPattern::ALL>();
    Reg::MaskReg allMask = Reg::CreateMask<int16_t, Reg::MaskPattern::ALL>();
    Reg::Duplicate(zeroReg, int16_t(0));
    Reg::Duplicate(hMaxReg, static_cast<int16_t>(hMax));
    Reg::Duplicate(wMaxReg, static_cast<int16_t>(wMax));
    Reg::Compare<int16_t, CMPMODE::GE>(gtMask, hLoc, zeroReg, preg);
    Reg::Compare<int16_t, CMPMODE::GT>(gtMask, hMaxReg, hLoc, gtMask);
    Reg::Compare<int16_t, CMPMODE::GE>(gtMask, wLoc, zeroReg, gtMask);
    Reg::Compare<int16_t, CMPMODE::GT>(gtMask, wMaxReg, wLoc, gtMask);
    Reg::MaskAnd(preg, preg, gtMask, allMask);
}

template <typename TYPE_ORIG_X, const uint32_t IS_CHECK_RANGE>
__simd_callee__ inline void PoolGradNCHWSmallKernelV3<TYPE_ORIG_X, IS_CHECK_RANGE>::FilterIntMask32(
    Reg::MaskReg& preg, Reg::RegTensor<int32_t>& hLoc, Reg::RegTensor<int32_t>& wLoc, int32_t hMax, int32_t wMax)
{
    Reg::RegTensor<int32_t> zeroReg;
    Reg::RegTensor<int32_t> hMaxReg;
    Reg::RegTensor<int32_t> wMaxReg;
    Reg::MaskReg gtMask = Reg::CreateMask<int32_t, Reg::MaskPattern::ALL>();
    Reg::MaskReg allMask = Reg::CreateMask<int32_t, Reg::MaskPattern::ALL>();
    Reg::Duplicate(zeroReg, int32_t(0));
    Reg::Duplicate(hMaxReg, hMax);
    Reg::Duplicate(wMaxReg, wMax);
    Reg::Compare<int32_t, CMPMODE::GE>(gtMask, hLoc, zeroReg, preg);
    Reg::Compare<int32_t, CMPMODE::GT>(gtMask, hMaxReg, hLoc, gtMask);
    Reg::Compare<int32_t, CMPMODE::GE>(gtMask, wLoc, zeroReg, gtMask);
    Reg::Compare<int32_t, CMPMODE::GT>(gtMask, wMaxReg, wLoc, gtMask);
    Reg::MaskAnd(preg, preg, gtMask, allMask);
}

template <typename TYPE_ORIG_X, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void PoolGradNCHWSmallKernelV3<TYPE_ORIG_X, IS_CHECK_RANGE>::ForwardScalarCompute()
{
    forwardHighAxisIndex_ = Base::highAxisIndex_;
    forwardhighAxisActual_ = Base::highAxisActual_;

    forwardHAxisIndex_ = Base::hAxisIndex_;
    hOutputReal_ = Base::hArgmaxActual_;

    wOutputReal_ = Base::wArgmaxActual_;

    hInputActualPad_ = (hOutputReal_ - 1) * tilingData_.hStride + (tilingData_.hKernel - 1) * tilingData_.dilationH + 1;
    wInputActualPad_ = (wOutputReal_ - 1) * tilingData_.wStride + (tilingData_.wKernel - 1) * tilingData_.dilationW + 1;

    wInputActualAlignedPad_ = CeilDivision(wInputActualPad_, BLOCK_SIZE / sizeof(TYPE_ORIG_X)) *
                              (BLOCK_SIZE / sizeof(TYPE_ORIG_X));
    int64_t inputPlaneSize = tilingData_.hOutput * tilingData_.wOutput;
    highInputOffset_ = Base::highAxisIndex_ * tilingData_.highAxisInner * inputPlaneSize;
    forwardhInputOffset_ = Base::hArgmaxActualStart_ * tilingData_.hStride * tilingData_.wOutput;
    forwardwInputOffset_ = Base::wArgmaxActualStart_ * tilingData_.wStride;

    if (isPad_) {
        int64_t tRelBoundDistance = Base::hArgmaxActualStart_ * tilingData_.hStride - tilingData_.padH;
        int64_t bRelBoundDistance = Base::hArgmaxActualStart_ * tilingData_.hStride +
                                    (hOutputReal_ - 1) * tilingData_.hStride + tilingData_.hKernel -
                                    tilingData_.hOutput - tilingData_.padH;
        int64_t lRelBoundDistance = Base::wArgmaxActualStart_ * tilingData_.wStride - tilingData_.padW;
        int64_t rRelBoundDistance = Base::wArgmaxActualStart_ * tilingData_.wStride +
                                    (wOutputReal_ - 1) * tilingData_.wStride + tilingData_.wKernel -
                                    tilingData_.wOutput - tilingData_.padW;
        leftOffsetToInputLeft_ = lRelBoundDistance >= 0 ? 0 : -lRelBoundDistance;
        rightOffsetToInputRight_ = rRelBoundDistance >= 0 ? rRelBoundDistance : 0;
        topOffsetToInputTop_ = tRelBoundDistance >= 0 ? 0 : -tRelBoundDistance;
        downOffsetToInputDown_ = bRelBoundDistance >= 0 ? bRelBoundDistance : 0;
        hInputActualNoPad_ = hInputActualPad_ - topOffsetToInputTop_ - downOffsetToInputDown_;
        wInputActualNoPad_ = wInputActualPad_ - leftOffsetToInputLeft_ - rightOffsetToInputRight_;
        forwardhInputOffset_ = topOffsetToInputTop_ == 0 ?
                                   forwardhInputOffset_ - tilingData_.padH * tilingData_.wOutput :
                                   0;
        forwardwInputOffset_ = leftOffsetToInputLeft_ == 0 ? forwardwInputOffset_ - tilingData_.padW : 0;
    }
}

template <typename TYPE_ORIG_X, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void PoolGradNCHWSmallKernelV3<TYPE_ORIG_X, IS_CHECK_RANGE>::ForwardCopyIn()
{
    LocalTensor<TYPE_ORIG_X> xLocal = inputQue_.template AllocTensor<TYPE_ORIG_X>();
    int64_t xGmOffset = highInputOffset_ + forwardhInputOffset_ + forwardwInputOffset_;

    LoopModeParams loopModeParams;
    if (isPad_) {
        int64_t wInputActualAlignedNoPad = CeilDivision(wInputActualNoPad_, BLOCK_SIZE / sizeof(TYPE_ORIG_X)) *
                                           (BLOCK_SIZE / sizeof(TYPE_ORIG_X));
        loopModeParams.loop1Size = Base::highAxisActual_;
        loopModeParams.loop1SrcStride = Base::hOutput_ * Base::wOutput_ * sizeof(TYPE_ORIG_X);
        loopModeParams.loop1DstStride = hInputActualNoPad_ * wInputActualAlignedNoPad * sizeof(TYPE_ORIG_X);
        loopModeParams.loop2Size = 1;
        loopModeParams.loop2SrcStride = 0;
        loopModeParams.loop2DstStride = 0;
    } else {
        loopModeParams.loop1Size = Base::highAxisActual_;
        loopModeParams.loop1SrcStride = Base::hOutput_ * Base::wOutput_ * sizeof(TYPE_ORIG_X);
        loopModeParams.loop1DstStride = hInputActualPad_ * wInputActualAlignedPad_ * sizeof(TYPE_ORIG_X);
        loopModeParams.loop2Size = 1;
        loopModeParams.loop2SrcStride = 0;
        loopModeParams.loop2DstStride = 0;
    }
    SetLoopModePara(loopModeParams, DataCopyMVType::OUT_TO_UB);
    DataCopyPadExtParams<TYPE_ORIG_X> padParams = {false, 0, 0, 0};
    DataCopyExtParams copyParams;
    if (isPad_) {
        copyParams.blockCount = static_cast<uint16_t>(hInputActualNoPad_);
        copyParams.blockLen = static_cast<uint32_t>(wInputActualNoPad_ * sizeof(TYPE_ORIG_X));
        copyParams.srcStride = static_cast<uint32_t>((Base::wOutput_ - wInputActualNoPad_) * sizeof(TYPE_ORIG_X));
        copyParams.dstStride = 0;
        copyParams.rsv = 0;
    } else {
        copyParams.blockCount = static_cast<uint16_t>(hInputActualPad_);
        copyParams.blockLen = static_cast<uint32_t>(wInputActualPad_ * sizeof(TYPE_ORIG_X));
        copyParams.srcStride = static_cast<uint32_t>((Base::wOutput_ - wInputActualPad_) * sizeof(TYPE_ORIG_X));
        copyParams.dstStride = 0;
        copyParams.rsv = 0;
    }
    DataCopyPad(xLocal, xGm_[xGmOffset], copyParams, padParams);
    ResetLoopModePara(DataCopyMVType::OUT_TO_UB);
    inputQue_.EnQue(xLocal);
}

template <typename TYPE_ORIG_X, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void PoolGradNCHWSmallKernelV3<TYPE_ORIG_X, IS_CHECK_RANGE>::Process()
{
    if (Base::blockIdx_ >= Base::usedCoreNum_) {
        return;
    }

    bool isIdentity = (tilingData_.hKernel == 1 && tilingData_.wKernel == 1 && tilingData_.hStride == 1 &&
                       tilingData_.wStride == 1);

    for (int64_t loopNum = 0; loopNum < Base::curCoreProcessNum_; loopNum++) {
        Base::ScalarCompute(loopNum);
        // DataCopyPad 的目的行按 32B 对齐；64-bit 数据下该对齐为 4 个元素，
        // 不能沿用 base 中与 int32 对齐取 max 得到的 8。
        constexpr int64_t rowAlignElem = BLOCK_SIZE / sizeof(TYPE_ORIG_X);
        Base::wArgmaxAligned_ = CeilDivision(Base::wArgmaxActual_, rowAlignElem) * rowAlignElem;
        Base::wOutputAligned_ = CeilDivision(Base::wOutputActual_, rowAlignElem) * rowAlignElem;
        if (Base::hArgmaxActual_ <= 0 || Base::wArgmaxActual_ <= 0) {
            Base::ProcessNoArgmaxBlock();
            continue;
        }
        if (isIdentity) {
            Base::CopyInGrad();
            IdentityCopyGradToOutput();
            Base::CopyOut();
        } else {
            ForwardScalarCompute();
            ForwardCopyIn();
            Forward();
            Base::CopyInGrad();
            Backward();
            Base::CopyOut();
        }
    }
}

template <typename TYPE_ORIG_X, const uint32_t IS_CHECK_RANGE>
__simd_callee__ inline void PoolGradNCHWSmallKernelV3<TYPE_ORIG_X, IS_CHECK_RANGE>::ConvertIndexWithoutPadAlignInt32VF(
    Reg::RegTensor<int32_t>& srcReg, uint32_t wStrideOffset, int32_t left, int32_t wInput, int32_t hIndexBase,
    Reg::RegTensor<int32_t>& dstReg, int32_t ncInputOffset, uint32_t magic, uint32_t shift)
{
    if (isPad_) {
        ConvertIndexInt32FastDivVF<1>(srcReg, wStrideOffset, left, wInput, hIndexBase, dstReg, ncInputOffset, magic,
                                      shift);
    } else {
        ConvertIndexInt32FastDivVF<0>(srcReg, wStrideOffset, left, wInput, hIndexBase, dstReg, ncInputOffset, magic,
                                      shift);
    }
}

template <typename TYPE_ORIG_X, const uint32_t IS_CHECK_RANGE>
__simd_callee__ inline void PoolGradNCHWSmallKernelV3<TYPE_ORIG_X, IS_CHECK_RANGE>::ProcessW(
    __local_mem__ TYPE_ORIG_X* computeAddr, int32_t hOffset, uint16_t wStrideOffset, Reg::RegTensor<int32_t>& indexReg,
    uint16_t hKernel, uint16_t wKernel, uint16_t repeatElem, Reg::RegTensor<int32_t>& maxIndexReg, uint32_t hDilation,
    uint32_t wDilation)
{
    if constexpr (std::is_integral<TYPE_ORIG_X>::value) {
        ProcessWInt(computeAddr, hOffset, wStrideOffset, indexReg, hKernel, wKernel, repeatElem, maxIndexReg, hDilation,
                    wDilation);
    } else {
        ProcessWFloat(computeAddr, hOffset, wStrideOffset, indexReg, hKernel, wKernel, repeatElem, maxIndexReg,
                      hDilation, wDilation);
    }
}

template <typename TYPE_ORIG_X, const uint32_t IS_CHECK_RANGE>
__simd_callee__ inline void PoolGradNCHWSmallKernelV3<TYPE_ORIG_X, IS_CHECK_RANGE>::ProcessWFloat(
    __local_mem__ TYPE_ORIG_X* computeAddr, int32_t hOffset, uint16_t wStrideOffset, Reg::RegTensor<int32_t>& indexReg,
    uint16_t hKernel, uint16_t wKernel, uint16_t repeatElem, Reg::RegTensor<int32_t>& maxIndexReg, uint32_t hDilation,
    uint32_t wDilation)
{
    Reg::RegTensor<int32_t> indexWithOffset;
    Reg::RegTensor<TYPE_ORIG_X> calcReg;
    Reg::RegTensor<int32_t> calcMaxIndexReg;
    Reg::RegTensor<uint16_t> indexConvert;
    uint32_t maskCount = repeatElem;
    Reg::MaskReg allMaskU32 = Reg::CreateMask<int32_t, Reg::MaskPattern::ALL>();
    Reg::MaskReg gatherMask = Reg::UpdateMask<TYPE_ORIG_X>(maskCount);
    Reg::RegTensor<TYPE_ORIG_X> maxReg;
    Reg::MaskReg neMask;
    Reg::MaskReg gtMask;
    Reg::MaskReg tmpMask;
    Reg::UnalignReg u0;
    PoolUtils::Compute::DuplicateNegInfRegVF<TYPE_ORIG_X>(maxReg);

    Reg::Adds(maxIndexReg, indexReg, hOffset, allMaskU32);
    for (int32_t hIndex = 0; hIndex < hKernel; hIndex++) {
        for (int32_t wIndex = 0; wIndex < wKernel; wIndex++) {
            int32_t relIndex = hIndex * wStrideOffset * hDilation + wIndex * wDilation;
            int32_t offset = static_cast<int32_t>(hOffset + relIndex);
            Reg::Adds(indexWithOffset, indexReg, offset, allMaskU32);
            if constexpr (std::is_same<TYPE_ORIG_X, float>::value) {
                Reg::DataCopyGather(calcReg, computeAddr, (Reg::RegTensor<uint32_t>&)indexWithOffset, gatherMask);
            } else {
                Reg::Pack(indexConvert, indexWithOffset);
                Reg::DataCopyGather(calcReg, computeAddr, indexConvert, gatherMask);
            }

            Reg::Compare<TYPE_ORIG_X, CMPMODE::GT>(gtMask, calcReg, maxReg, gatherMask);
            Reg::Compare<TYPE_ORIG_X, CMPMODE::NE>(neMask, calcReg, calcReg, gatherMask);
            Reg::MaskOr(gtMask, gtMask, neMask, gatherMask);

            if constexpr (sizeof(int32_t) / sizeof(TYPE_ORIG_X) == 1) {
                Reg::Select(maxIndexReg, indexWithOffset, maxIndexReg, gtMask);
            } else {
                Reg::MaskUnPack(tmpMask, gtMask);
                Reg::Select(maxIndexReg, indexWithOffset, maxIndexReg, tmpMask);
            }
            Reg::Max(maxReg, maxReg, calcReg, gatherMask);
        }
    }
}

template <typename TYPE_ORIG_X, const uint32_t IS_CHECK_RANGE>
__simd_callee__ inline void PoolGradNCHWSmallKernelV3<TYPE_ORIG_X, IS_CHECK_RANGE>::ProcessWInt(
    __local_mem__ TYPE_ORIG_X* computeAddr, int32_t hOffset, uint16_t wStrideOffset, Reg::RegTensor<int32_t>& indexReg,
    uint16_t hKernel, uint16_t wKernel, uint16_t repeatElem, Reg::RegTensor<int32_t>& maxIndexReg, uint32_t hDilation,
    uint32_t wDilation)
{
    static_assert(std::is_integral<TYPE_ORIG_X>::value, "ProcessWInt only supports integral dtypes");
    using Traits = NchwIntVecTraits<TYPE_ORIG_X>;
    using ComputeT = typename Traits::ComputeT;
    constexpr bool IS_B64 = sizeof(TYPE_ORIG_X) == sizeof(int64_t);
    using CalcReg = std::conditional_t<IS_B64, Reg::RegTensor<ComputeT, Reg::RegTraitNumTwo>, Reg::RegTensor<ComputeT>>;

    Reg::RegTensor<int32_t> indexWithOffset;
    Reg::RegTensor<uint16_t> indexConvert;
    Reg::RegTensor<uint16_t> highMaskReg;
    Reg::RegTensor<uint16_t> signXorReg;
    CalcReg calcReg;
    CalcReg maxReg;
    uint32_t maskCount = repeatElem;
    Reg::MaskReg allMaskU32 = Reg::CreateMask<int32_t, Reg::MaskPattern::ALL>();
    Reg::MaskReg gatherMask;
    if constexpr (IS_B64) {
        gatherMask = Reg::UpdateMask<ComputeT, Reg::RegTraitNumTwo>(maskCount);
    } else {
        gatherMask = Reg::UpdateMask<ComputeT>(maskCount);
    }
    Reg::MaskReg gtMask;
    Reg::MaskReg selMask;

    Reg::Duplicate(maxReg, ComputeT(0));
    if constexpr (Traits::MASK_8BIT) {
        Reg::Duplicate(highMaskReg, UINT8_HIGH_MASK);
    }
    if constexpr (Traits::SIGN_8BIT) {
        Reg::Duplicate(signXorReg, UINT8_SIGN_BIT);
    }

    Reg::Adds(maxIndexReg, indexReg, hOffset, allMaskU32);
    for (uint16_t hIndex = 0; hIndex < hKernel; hIndex++) {
        for (uint16_t wIndex = 0; wIndex < wKernel; wIndex++) {
            int32_t relIndex = static_cast<int32_t>(hIndex) * wStrideOffset * hDilation +
                               static_cast<int32_t>(wIndex) * wDilation;
            int32_t offset = static_cast<int32_t>(hOffset + relIndex);
            Reg::Adds(indexWithOffset, indexReg, offset, allMaskU32);

            if constexpr (sizeof(TYPE_ORIG_X) == 1) {
                Reg::Pack(indexConvert, indexWithOffset);
                Reg::DataCopyGather(calcReg, computeAddr, indexConvert, gatherMask);
                if constexpr (Traits::MASK_8BIT) {
                    // gather 的 b8->b16 扩展方向未在接口层约定，统一截到 0..255 后再做数值映射。
                    Reg::And(calcReg, calcReg, (Reg::RegTensor<ComputeT>&)highMaskReg, gatherMask);
                }
                if constexpr (Traits::SIGN_8BIT) {
                    // 0..255 先异或符号位再减 128，等价于按 int8 解释并符号扩展。
                    Reg::Xor(calcReg, calcReg, (Reg::RegTensor<ComputeT>&)signXorReg, gatherMask);
                    Reg::Adds(calcReg, calcReg, ComputeT(-128), gatherMask);
                }
            } else if constexpr (sizeof(TYPE_ORIG_X) == 2) {
                Reg::Pack(indexConvert, indexWithOffset);
                Reg::DataCopyGather(calcReg, computeAddr, indexConvert, gatherMask);
            } else {
                Reg::DataCopyGather(calcReg, computeAddr, (Reg::RegTensor<uint32_t>&)indexWithOffset, gatherMask);
            }

            Reg::Compare<ComputeT, CMPMODE::GT>(gtMask, calcReg, maxReg, gatherMask);
            if (hIndex == 0 && wIndex == 0) {
                // 整数没有可用的“负无穷”，用窗口首元素初始化最大值并强制选中它。
                Reg::MaskOr(gtMask, gtMask, gatherMask, gatherMask);
                Reg::Select(maxReg, calcReg, maxReg, gatherMask);
            }

            if constexpr (IS_B64) {
                Reg::Select(maxIndexReg, indexWithOffset, maxIndexReg, gtMask);
            } else if constexpr (sizeof(TYPE_ORIG_X) <= 2) {
                Reg::MaskUnPack(selMask, gtMask);
                Reg::Select(maxIndexReg, indexWithOffset, maxIndexReg, selMask);
            } else {
                Reg::Select(maxIndexReg, indexWithOffset, maxIndexReg, gtMask);
            }
            Reg::Max(maxReg, maxReg, calcReg, gatherMask);
        }
    }
}

template <typename TYPE_ORIG_X, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void PoolGradNCHWSmallKernelV3<TYPE_ORIG_X, IS_CHECK_RANGE>::ConvertIndexWithoutPadAlignInt32(
    Reg::RegTensor<int32_t>& srcReg, uint32_t wStrideOffset, int32_t left, int32_t wInput, int32_t hIndexBase,
    Reg::RegTensor<int32_t>& dstReg, int32_t ncInputOffset, uint32_t magic, uint32_t shift)
{
    if (isPad_) {
        ConvertIndexInt32FastDiv<1>(srcReg, wStrideOffset, left, wInput, hIndexBase, dstReg, ncInputOffset, magic,
                                    shift);
    } else {
        ConvertIndexInt32FastDiv<0>(srcReg, wStrideOffset, left, wInput, hIndexBase, dstReg, ncInputOffset, magic,
                                    shift);
    }
}

template <typename TYPE_ORIG_X, const uint32_t IS_CHECK_RANGE>
__simd_callee__ inline void PoolGradNCHWSmallKernelV3<TYPE_ORIG_X, IS_CHECK_RANGE>::ConvertIndexWithoutPadAlignNcInt32(
    Reg::RegTensor<int32_t>& srcReg, uint32_t wStrideOffset, int32_t left, int32_t wInput, int32_t hIndexBase,
    Reg::RegTensor<int32_t>& dstReg, int32_t ncInputOffset, int32_t ncOutputCount, int32_t inputNcSize,
    uint32_t magicNc, uint32_t shiftNc, uint32_t magicWStride, uint32_t shiftWStride)
{
    if (isPad_) {
        ConvertIndexNcInt32FastDivVF<1>(srcReg, wStrideOffset, left, wInput, hIndexBase, dstReg, ncInputOffset,
                                        ncOutputCount, inputNcSize, magicNc, shiftNc, magicWStride, shiftWStride);
    } else {
        ConvertIndexNcInt32FastDivVF<0>(srcReg, wStrideOffset, left, wInput, hIndexBase, dstReg, ncInputOffset,
                                        ncOutputCount, inputNcSize, magicNc, shiftNc, magicWStride, shiftWStride);
    }
}

template <typename TYPE_ORIG_X, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void PoolGradNCHWSmallKernelV3<TYPE_ORIG_X, IS_CHECK_RANGE>::SingleRowGather(
    __local_mem__ TYPE_ORIG_X* computeAddr, __local_mem__ int32_t* argmaxAddr)
{
    uint16_t loopW = static_cast<uint16_t>(Base::wArgmaxActual_) / Base::vlArgmax_;
    uint16_t repeatsElem = Base::vlArgmax_;
    uint16_t tailRepeatsElem = static_cast<uint16_t>(Base::wArgmaxActual_) - loopW * Base::vlArgmax_;
    if (tailRepeatsElem == 0) {
        loopW = loopW - 1;
        tailRepeatsElem = repeatsElem;
    }
    uint16_t hKernel = Base::kernelH_;
    uint16_t wKernel = Base::kernelW_;
    uint32_t wStride = Base::strideW_;
    uint32_t highAxisActual = static_cast<uint32_t>(forwardhighAxisActual_);
    uint32_t hOutputActual = static_cast<uint32_t>(Base::hArgmaxActual_);
    uint32_t wOutputActual = static_cast<uint32_t>(Base::wArgmaxActual_);
    uint32_t hInputActualPad = static_cast<uint32_t>(hInputActualPad_);
    uint32_t wInputActualAlignedPad = static_cast<uint32_t>(wInputActualAlignedPad_);
    uint32_t hDilation = Base::dilationH_;
    uint32_t wDilation = Base::dilationW_;
    int32_t left = static_cast<int32_t>(Base::wArgmaxActualStart_ * wStride - Base::padW_);
    int32_t hIndexBase = static_cast<int32_t>(Base::hArgmaxActualStart_ * Base::strideH_ - Base::padH_);
    int32_t wInput = static_cast<int32_t>(Base::wOutput_);

    uint32_t magic = 0;
    uint32_t shift = 0;
    GetUintDivMagicAndShift<uint32_t>(magic, shift, wInputActualAlignedPad);

    SingleRowGatherSimdVf(computeAddr, argmaxAddr, loopW, repeatsElem, tailRepeatsElem, hKernel, wKernel, wStride,
                          highAxisActual, hOutputActual, wOutputActual, hInputActualPad, wInputActualAlignedPad,
                          hDilation, wDilation, left, hIndexBase, wInput, magic, shift, Base::strideH_);
    return;
}

template <typename TYPE_ORIG_X, const uint32_t IS_CHECK_RANGE>
__simd_vf__ inline void PoolGradNCHWSmallKernelV3<TYPE_ORIG_X, IS_CHECK_RANGE>::SingleRowGatherSimdVf(
    __ubuf__ TYPE_ORIG_X* computeAddr, __ubuf__ int32_t* argmaxAddr, uint16_t loopW, uint16_t repeatsElem,
    uint16_t tailRepeatsElem, uint16_t hKernel, uint16_t wKernel, uint32_t wStride, uint32_t highAxisActual,
    uint32_t hOutputActual, uint32_t wOutputActual, uint32_t hInputActualPad, uint32_t wInputActualAlignedPad,
    uint32_t hDilation, uint32_t wDilation, int32_t left, int32_t hIndexBase, int32_t wInput, uint32_t magic,
    uint32_t shift, uint32_t strideH)
{
    Reg::RegTensor<int32_t> indexRegInit;
    Reg::MaskReg allMaskI32 = AscendC::Reg::CreateMask<int32_t, AscendC::Reg::MaskPattern::ALL>();
    PoolUtils::Index::GenInitial1DIndicesVF<int32_t>(indexRegInit, static_cast<int64_t>(wStride));

    for (uint16_t nc = 0; nc < static_cast<uint16_t>(highAxisActual); nc++) {
        for (uint16_t hLoop = 0; hLoop < static_cast<uint16_t>(hOutputActual); hLoop++) {
            Reg::RegTensor<int32_t> indexReg;
            Reg::RegTensor<int32_t> maxIndexReg;
            Reg::RegTensor<int32_t> maxIndexConvertReg;
            Reg::UnalignReg u1;
            Reg::Copy(indexReg, indexRegInit, allMaskI32);
            int32_t ncInputOffset = nc * hInputActualPad * wInputActualAlignedPad;
            int32_t ncOutOffset = nc * hOutputActual * wOutputActual;
            int32_t vfMaxAddrOffset = ncOutOffset + hLoop * wOutputActual;
            __local_mem__ int32_t* argmaxAddrLocal = argmaxAddr + vfMaxAddrOffset;
            for (uint16_t wLoop = 0; wLoop < loopW; wLoop++) {
                int32_t wOffset = ncInputOffset + hLoop * wInputActualAlignedPad * strideH +
                                  wLoop * repeatsElem * wStride;
                ProcessW(computeAddr, wOffset, static_cast<uint16_t>(wInputActualAlignedPad), indexReg, hKernel,
                         wKernel, repeatsElem, maxIndexReg, hDilation, wDilation);
                ConvertIndexWithoutPadAlignInt32VF(maxIndexReg, static_cast<uint32_t>(wInputActualAlignedPad), left,
                                                   wInput, hIndexBase, maxIndexConvertReg, ncInputOffset, magic, shift);
                Reg::DataCopyUnAlign(argmaxAddrLocal, maxIndexConvertReg, u1, repeatsElem);
                Reg::DataCopyUnAlignPost(argmaxAddrLocal, u1, 0);
            }
            int32_t wOffsetTail = ncInputOffset + hLoop * wInputActualAlignedPad * strideH +
                                  loopW * repeatsElem * wStride;
            ProcessW(computeAddr, wOffsetTail, static_cast<uint16_t>(wInputActualAlignedPad), indexReg, hKernel,
                     wKernel, tailRepeatsElem, maxIndexReg, hDilation, wDilation);
            ConvertIndexWithoutPadAlignInt32VF(maxIndexReg, static_cast<uint32_t>(wInputActualAlignedPad), left, wInput,
                                               hIndexBase, maxIndexConvertReg, ncInputOffset, magic, shift);
            Reg::DataCopyUnAlign(argmaxAddrLocal, maxIndexConvertReg, u1, tailRepeatsElem);
            Reg::DataCopyUnAlignPost(argmaxAddrLocal, u1, 0);
        }
    }
}

template <typename TYPE_ORIG_X, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void PoolGradNCHWSmallKernelV3<TYPE_ORIG_X, IS_CHECK_RANGE>::MultiRowGather(
    __local_mem__ TYPE_ORIG_X* computeAddr, __local_mem__ int32_t* argmaxAddr)
{
    uint32_t wOutputActual = static_cast<uint32_t>(Base::wArgmaxActual_);
    uint16_t hKernel = Base::kernelH_;
    uint16_t wKernel = Base::kernelW_;
    uint32_t wStride = Base::strideW_;
    uint32_t rate2D = wInputActualAlignedPad_ * Base::strideH_;
    uint16_t hBatchCount = Base::vlArgmax_ / wOutputActual;
    uint16_t hLoopTimes = static_cast<uint16_t>(Base::hArgmaxActual_) / hBatchCount;
    uint16_t hTail = static_cast<uint16_t>(Base::hArgmaxActual_) - hLoopTimes * hBatchCount;
    if (hTail == 0) {
        hLoopTimes = hLoopTimes - 1;
        hTail = hBatchCount;
    }
    uint16_t repeatsElem = hBatchCount * wOutputActual;
    uint16_t tailRepeatsElem = hTail * wOutputActual;
    uint32_t highAxisActual = static_cast<uint32_t>(Base::highAxisActual_);
    uint32_t hInputActualPad = static_cast<uint32_t>(hInputActualPad_);
    uint32_t wInputActualAlignedPad = static_cast<uint32_t>(wInputActualAlignedPad_);
    uint32_t hOutputActual = static_cast<uint32_t>(Base::hArgmaxActual_);
    uint32_t hDilation = Base::dilationH_;
    uint32_t wDilation = Base::dilationW_;
    int32_t left = static_cast<int32_t>(Base::wArgmaxActualStart_ * wStride - Base::padW_);
    int32_t hIndexBase = static_cast<int32_t>(Base::hArgmaxActualStart_ * Base::strideH_ - Base::padH_);
    int32_t wInput = static_cast<int32_t>(Base::wOutput_);

    uint32_t magic = 0;
    uint32_t shift = 0;
    GetUintDivMagicAndShift<uint32_t>(magic, shift, wInputActualAlignedPad);

    MultiRowGatherSimdVf(computeAddr, argmaxAddr, wOutputActual, hKernel, wKernel, wStride, rate2D, hBatchCount,
                         hLoopTimes, repeatsElem, tailRepeatsElem, highAxisActual, hInputActualPad,
                         wInputActualAlignedPad, hDilation, wDilation, left, hIndexBase, wInput, magic, shift);
    return;
}

template <typename TYPE_ORIG_X, const uint32_t IS_CHECK_RANGE>
__simd_vf__ inline void PoolGradNCHWSmallKernelV3<TYPE_ORIG_X, IS_CHECK_RANGE>::MultiRowGatherSimdVf(
    __ubuf__ TYPE_ORIG_X* computeAddr, __ubuf__ int32_t* argmaxAddr, uint32_t wOutputActual, uint16_t hKernel,
    uint16_t wKernel, uint32_t wStride, uint32_t rate2D, uint16_t hBatchCount, uint16_t hLoopTimes,
    uint16_t repeatsElem, uint16_t tailRepeatsElem, uint32_t highAxisActual, uint32_t hInputActualPad,
    uint32_t wInputActualAlignedPad, uint32_t hDilation, uint32_t wDilation, int32_t left, int32_t hIndexBase,
    int32_t wInput, uint32_t magic, uint32_t shift)
{
    Reg::RegTensor<int32_t> indexReg;
    Reg::RegTensor<int32_t> maxIndexReg;
    Reg::RegTensor<int32_t> maxIndexConvertReg;
    Reg::UnalignReg u1;
    __local_mem__ int32_t* argmaxAddrLocal = argmaxAddr;
    PoolUtils::Index::GenGatterIndex2DVF<int32_t>(indexReg, static_cast<int32_t>(rate2D),
                                                  static_cast<int32_t>(wOutputActual), static_cast<int32_t>(wStride));
    for (uint16_t nc = 0; nc < static_cast<uint16_t>(highAxisActual); nc++) {
        int32_t ncInputOffset = nc * hInputActualPad * wInputActualAlignedPad;
        for (uint16_t hLoop = 0; hLoop < hLoopTimes; hLoop++) {
            int32_t wOffset = ncInputOffset + hLoop * hBatchCount * rate2D;
            ProcessW(computeAddr, wOffset, static_cast<uint16_t>(wInputActualAlignedPad), indexReg, hKernel, wKernel,
                     repeatsElem, maxIndexReg, hDilation, wDilation);
            ConvertIndexWithoutPadAlignInt32VF(maxIndexReg, static_cast<uint32_t>(wInputActualAlignedPad), left, wInput,
                                               hIndexBase, maxIndexConvertReg, ncInputOffset, magic, shift);
            Reg::DataCopyUnAlign(argmaxAddrLocal, maxIndexConvertReg, u1, repeatsElem);
            Reg::DataCopyUnAlignPost(argmaxAddrLocal, u1, 0);
        }
        int32_t wOffsetTail = ncInputOffset + hLoopTimes * hBatchCount * rate2D;
        ProcessW(computeAddr, wOffsetTail, static_cast<uint16_t>(wInputActualAlignedPad), indexReg, hKernel, wKernel,
                 tailRepeatsElem, maxIndexReg, hDilation, wDilation);
        ConvertIndexWithoutPadAlignInt32VF(maxIndexReg, static_cast<uint32_t>(wInputActualAlignedPad), left, wInput,
                                           hIndexBase, maxIndexConvertReg, ncInputOffset, magic, shift);
        Reg::DataCopyUnAlign(argmaxAddrLocal, maxIndexConvertReg, u1, tailRepeatsElem);
        Reg::DataCopyUnAlignPost(argmaxAddrLocal, u1, 0);
    }
}

template <typename TYPE_ORIG_X, const uint32_t IS_CHECK_RANGE>
__simd_vf__ inline void PoolGradNCHWSmallKernelV3<TYPE_ORIG_X, IS_CHECK_RANGE>::ProcessSingleNcBatch(
    __ubuf__ TYPE_ORIG_X* computeAddr, __ubuf__ int32_t* argmaxAddr, uint32_t ncInputOffset, int32_t hOffset,
    uint16_t repeatsElem, uint16_t hKernel, uint16_t wKernel, uint16_t wInputActualAlignedPad, int32_t rate3D,
    int32_t num2D, int32_t rate2D, int32_t wOutputActual, int32_t wStride, int32_t left, int32_t wInput,
    int32_t hIndexBase, int32_t ncOutputCount, int32_t inputNcSize, uint32_t hDilation, uint32_t wDilation,
    uint32_t magicNc, uint32_t shiftNc, uint32_t magicWStride, uint32_t shiftWStride)
{
    Reg::RegTensor<int32_t> indexReg;
    Reg::RegTensor<int32_t> maxIndexReg;
    Reg::RegTensor<int32_t> maxIndexConvertReg;
    Reg::UnalignReg u1;

    PoolUtils::Index::GenGatterIndex3DVF<int32_t>(indexReg, rate3D, num2D, rate2D, wOutputActual, wStride);

    ProcessW((__local_mem__ TYPE_ORIG_X*)computeAddr, hOffset, wInputActualAlignedPad, indexReg, hKernel, wKernel,
             repeatsElem, maxIndexReg, hDilation, wDilation);

    ConvertIndexWithoutPadAlignNcInt32(maxIndexReg, static_cast<uint32_t>(wInputActualAlignedPad), left, wInput,
                                       hIndexBase, maxIndexConvertReg, static_cast<int32_t>(ncInputOffset),
                                       ncOutputCount, inputNcSize, magicNc, shiftNc, magicWStride, shiftWStride);

    Reg::DataCopyUnAlign(argmaxAddr, maxIndexConvertReg, u1, repeatsElem);
    Reg::DataCopyUnAlignPost(argmaxAddr, u1, 0);
}

template <typename TYPE_ORIG_X, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void PoolGradNCHWSmallKernelV3<TYPE_ORIG_X, IS_CHECK_RANGE>::MultiNcGather(
    __local_mem__ TYPE_ORIG_X* computeAddr, __local_mem__ int32_t* argmaxAddr)
{
    uint16_t wKernel = Base::kernelW_;
    uint16_t hKernel = Base::kernelH_;
    uint32_t wStride = Base::strideW_;
    uint16_t rate3D = hInputActualPad_ * wInputActualAlignedPad_;
    uint16_t num2D = static_cast<uint16_t>(Base::hArgmaxActual_ * Base::wArgmaxActual_);
    uint16_t rate2D = Base::strideH_ * wInputActualAlignedPad_;
    uint16_t wOutputActual = static_cast<uint16_t>(Base::wArgmaxActual_);
    uint16_t eachBatchCount = static_cast<uint16_t>(Base::hArgmaxActual_ * Base::wArgmaxActual_);
    uint16_t ncBatchCount = Base::vlArgmax_ / eachBatchCount;
    uint16_t ncLoopTimes = static_cast<uint16_t>(forwardhighAxisActual_) / ncBatchCount;
    uint16_t ncTail = static_cast<uint16_t>(forwardhighAxisActual_) - ncLoopTimes * ncBatchCount;
    if (ncTail == 0) {
        ncLoopTimes = ncLoopTimes - 1;
        ncTail = ncBatchCount;
    }
    uint16_t repeatsElem = ncBatchCount * eachBatchCount;
    uint16_t tailRepeatsElem = ncTail * eachBatchCount;
    uint32_t hInputActualPad = static_cast<uint32_t>(hInputActualPad_);
    uint32_t wInputActualAlignedPad = static_cast<uint32_t>(wInputActualAlignedPad_);
    uint32_t hOutputActual = static_cast<uint32_t>(Base::hArgmaxActual_);
    uint32_t hDilation = Base::dilationH_;
    uint32_t wDilation = Base::dilationW_;
    int32_t left = static_cast<int32_t>(Base::wArgmaxActualStart_ * wStride - Base::padW_);
    int32_t hIndexBase = static_cast<int32_t>(Base::hArgmaxActualStart_ * Base::strideH_ - Base::padH_);
    int32_t wInput = static_cast<int32_t>(Base::wOutput_);
    int32_t inputNcSize = static_cast<int32_t>(rate3D);

    uint32_t magicWStride = 0;
    uint32_t shiftWStride = 0;
    uint32_t magicNc = 0;
    uint32_t shiftNc = 0;
    GetUintDivMagicAndShift<uint32_t>(magicWStride, shiftWStride, wInputActualAlignedPad);
    GetUintDivMagicAndShift<uint32_t>(magicNc, shiftNc, static_cast<uint32_t>(num2D));

    for (uint16_t nc = 0; nc < ncLoopTimes; nc++) {
        uint32_t ncInputOffset = nc * ncBatchCount * hInputActualPad * wInputActualAlignedPad;
        int32_t hOffset = static_cast<int32_t>(nc) * ncBatchCount * rate3D;

        ProcessSingleNcBatch((__ubuf__ TYPE_ORIG_X*)computeAddr, (__ubuf__ int32_t*)(argmaxAddr + nc * repeatsElem),
                             ncInputOffset, hOffset, repeatsElem, hKernel, wKernel,
                             static_cast<uint16_t>(wInputActualAlignedPad), static_cast<int32_t>(rate3D),
                             static_cast<int32_t>(num2D), static_cast<int32_t>(rate2D),
                             static_cast<int32_t>(wOutputActual), static_cast<int32_t>(wStride), left, wInput,
                             hIndexBase, static_cast<int32_t>(num2D), inputNcSize, hDilation, wDilation, magicNc,
                             shiftNc, magicWStride, shiftWStride);
    }

    uint32_t ncInputOffsetTail = ncLoopTimes * ncBatchCount * hInputActualPad * wInputActualAlignedPad;
    int32_t hOffset = static_cast<int32_t>(ncLoopTimes) * ncBatchCount * rate3D;

    ProcessSingleNcBatch(
        (__ubuf__ TYPE_ORIG_X*)computeAddr, (__ubuf__ int32_t*)(argmaxAddr + ncLoopTimes * repeatsElem),
        ncInputOffsetTail, hOffset, tailRepeatsElem, hKernel, wKernel, static_cast<uint16_t>(wInputActualAlignedPad),
        static_cast<int32_t>(rate3D), static_cast<int32_t>(num2D), static_cast<int32_t>(rate2D),
        static_cast<int32_t>(wOutputActual), static_cast<int32_t>(wStride), left, wInput, hIndexBase,
        static_cast<int32_t>(num2D), inputNcSize, hDilation, wDilation, magicNc, shiftNc, magicWStride, shiftWStride);
    return;
}

template <typename TYPE_ORIG_X, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void PoolGradNCHWSmallKernelV3<TYPE_ORIG_X, IS_CHECK_RANGE>::DupAndCopyToCalcBuffer(
    __local_mem__ TYPE_ORIG_X* dstAddr, __local_mem__ TYPE_ORIG_X* srcAddr)
{
    constexpr uint32_t rowAlignElem = BLOCK_SIZE / sizeof(TYPE_ORIG_X);
    uint32_t wInputPadActualAlign = CeilDivision(wInputActualPad_, rowAlignElem) * rowAlignElem;
    uint16_t hPad = topOffsetToInputTop_;
    uint16_t wPad = leftOffsetToInputLeft_;
    uint16_t hRows = hInputActualNoPad_;
    uint16_t wCols = wInputActualNoPad_;
    uint16_t highAxis = Base::highAxisActual_;
    uint32_t srcBatchStride = hInputActualNoPad_ * CeilDivision(wInputActualNoPad_, rowAlignElem) * rowAlignElem;
    uint32_t dstBatchStride = (hRows + hPad + downOffsetToInputDown_) * wInputPadActualAlign;
    uint32_t srcRowStride = CeilDivision(wInputActualNoPad_, rowAlignElem) * rowAlignElem;
    uint32_t dstRowStride = wInputPadActualAlign;
    uint32_t repeatElm = rowAlignElem;
    uint16_t loopCols = wCols / repeatElm;
    uint16_t tailCols = wCols % repeatElm;
    DupAndCopyToCalcBufferSimdVf(dstAddr, srcAddr, highAxis, hRows, hPad, wPad, loopCols, tailCols, repeatElm,
                                 srcBatchStride, srcRowStride, dstBatchStride, dstRowStride, wInputPadActualAlign,
                                 downOffsetToInputDown_);
};

template <typename TYPE_ORIG_X, const uint32_t IS_CHECK_RANGE>
__simd_vf__ inline void PoolGradNCHWSmallKernelV3<TYPE_ORIG_X, IS_CHECK_RANGE>::DupAndCopyToCalcBufferSimdVf(
    __ubuf__ TYPE_ORIG_X* dstAddr, __ubuf__ TYPE_ORIG_X* srcAddr, uint16_t highAxis, uint16_t hRows, uint16_t hPad,
    uint16_t wPad, uint16_t loopCols, uint16_t tailCols, uint32_t repeatElm, uint32_t srcBatchStride,
    uint32_t srcRowStride, uint32_t dstBatchStride, uint32_t dstRowStride, uint32_t wInputPadActualAlign,
    uint16_t downOffset)
{
    Reg::RegTensor<TYPE_ORIG_X> v0;
    if constexpr (std::negation<std::is_integral<TYPE_ORIG_X>>::value) {
        // 整数 pad 继续走 Forward 里的高层 Duplicate，避免 16-bit Reg 填充的布局差异。
        PoolUtils::Compute::DuplicateNegInfRegVF<TYPE_ORIG_X>(v0);
        Reg::MaskReg preg = Reg::CreateMask<TYPE_ORIG_X, Reg::MaskPattern::ALL>();
        uint32_t padTotal = static_cast<uint32_t>(highAxis) * (hRows + hPad + downOffset) * wInputPadActualAlign;
        uint16_t padFull = static_cast<uint16_t>(padTotal / repeatElm);
        uint16_t padTail = static_cast<uint16_t>(padTotal % repeatElm);
        __ubuf__ TYPE_ORIG_X* padAddr = dstAddr;
        for (uint16_t i = 0; i < padFull; i++) {
            Reg::StoreAlign<TYPE_ORIG_X, Reg::PostLiteral::POST_MODE_UPDATE>(padAddr, v0, repeatElm, preg);
        }
        if (padTail != 0) {
            uint32_t padTailCount = padTail;
            preg = Reg::UpdateMask<TYPE_ORIG_X>(padTailCount);
            Reg::StoreAlign<TYPE_ORIG_X, Reg::PostLiteral::POST_MODE_UPDATE>(padAddr, v0, repeatElm, preg);
        }
    }
    Reg::UnalignRegForStore u0;
    for (uint16_t i = 0; i < highAxis; i++) {
        for (uint16_t j = 0; j < hRows; j++) {
            __ubuf__ TYPE_ORIG_X* curSrcAddr = srcAddr + i * srcBatchStride + j * srcRowStride;
            __ubuf__ TYPE_ORIG_X* curDstAddr = dstAddr + i * dstBatchStride + (j + hPad) * dstRowStride + wPad;
            for (uint16_t k = 0; k < loopCols; k++) {
                Reg::LoadAlign<TYPE_ORIG_X, Reg::PostLiteral::POST_MODE_UPDATE>(v0, curSrcAddr, repeatElm);
                Reg::StoreUnAlign(curDstAddr, v0, u0, repeatElm);
            }
            Reg::LoadAlign<TYPE_ORIG_X, Reg::PostLiteral::POST_MODE_UPDATE>(v0, curSrcAddr, repeatElm);
            Reg::StoreUnAlign(curDstAddr, v0, u0, tailCols);
            Reg::StoreUnAlignPost(curDstAddr, u0, 0);
        }
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

template <typename TYPE_ORIG_X, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void PoolGradNCHWSmallKernelV3<TYPE_ORIG_X, IS_CHECK_RANGE>::IdentityCopyGradToOutput()
{
    LocalTensor<TYPE_ORIG_X> gradLocal = Base::gradQue_.template DeQue<TYPE_ORIG_X>();
    LocalTensor<TYPE_ORIG_X> yLocal = Base::outputQue_.template AllocTensor<TYPE_ORIG_X>();
    uint32_t calCount = static_cast<uint32_t>(Base::outputBufferSize_ / sizeof(TYPE_ORIG_X));

    DataCopy(yLocal, gradLocal, calCount);

    Base::outputQue_.EnQue(yLocal);
    Base::gradQue_.FreeTensor(gradLocal);
}

} // namespace MaxPoolV3GradNCHWSmallKernelNameSpace
#endif // MAX_POOL_V3_GRAD_NCHW_SMALL_KERNEL_H
