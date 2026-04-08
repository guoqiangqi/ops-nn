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
 * \file max_pool3d_grad_nhwc_kernel_base.h
 * \brief
 */

#ifndef MAX_POOL3D_GRAD_NDHWC_KERNEL_BASE_H_
#define MAX_POOL3D_GRAD_NDHWC_KERNEL_BASE_H_

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "../inc/platform.h"

namespace MaxPool3DGradNDHWCKernelNameSpace
{
using namespace AscendC;

constexpr MicroAPI::CastTrait castTraitU32U16 = {
    MicroAPI::RegLayout::ZERO,
    MicroAPI::SatMode::NO_SAT,
    MicroAPI::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT,
};

template <typename T1, typename T2, const uint32_t IS_PAD>
__aicore__ inline void MaxPoolWithArgMaxGatherImpl(
    __local_mem__ T1* xAddr, __local_mem__ T1* maxValueAddr, __local_mem__ T2* argmaxAddr, uint16_t kH, uint16_t kW,
    uint32_t rowStrideInUb, uint16_t alignedC, int32_t gatterIndexOffset, MicroAPI::RegTensor<uint32_t>& gatterStartIdx,
    int32_t count, MicroAPI::RegTensor<T2>& argmaxHStart, MicroAPI::RegTensor<T2>& argmaxWStart, T2 argmaxHOffset,
    T2 argmaxWOffset, MicroAPI::RegTensor<uint32_t>& scatterStartIdx, int32_t scatterOffset, int32_t padH,
    int32_t padW, int32_t wInput)
{
    MicroAPI::RegTensor<T1> vd0;
    MicroAPI::RegTensor<T1> vd1;
    MicroAPI::RegTensor<uint32_t> gatterIndexReg;
    MicroAPI::RegTensor<uint32_t> scatterIndexReg;
    MicroAPI::RegTensor<uint16_t> gatterIdxU16Reg;
    MicroAPI::RegTensor<uint16_t> scatterIdxU16Reg;

    MicroAPI::RegTensor<T2> argmaxUpdateHVreg;
    MicroAPI::RegTensor<T2> argmaxUpdateWVreg;
    MicroAPI::RegTensor<T2> argmaxHRes;
    MicroAPI::RegTensor<T2> argmaxWRes;
    MicroAPI::RegTensor<T2> neg1Res;

    MicroAPI::MaskReg gtMask;
    MicroAPI::MaskReg gtMaskT2;
    MicroAPI::MaskReg gtMaskT4;

    DuplicateLowestReg<T1>(vd0);
    MicroAPI::Duplicate(neg1Res, (T2)(-1));

    uint32_t numU32 = count;
    uint32_t numU16 = count;
    uint32_t numT1 = count;
    uint32_t numT2 = count;

    MicroAPI::MaskReg computeT1 = MicroAPI::UpdateMask<T1>(numT1);
    MicroAPI::MaskReg computeT2 = MicroAPI::UpdateMask<T2>(numT2);
    MicroAPI::MaskReg computeU32 = MicroAPI::UpdateMask<uint32_t>(numU32);
    MicroAPI::MaskReg computeU16 = MicroAPI::UpdateMask<uint16_t>(numU16);
    MicroAPI::MaskReg maskAllU32 = MicroAPI::CreateMask<uint32_t, MicroAPI::MaskPattern::ALL>();
    MicroAPI::MaskReg maskAllT2 = MicroAPI::CreateMask<T2, MicroAPI::MaskPattern::ALL>();
    MicroAPI::MaskReg flagMask = MicroAPI::CreateMask<T2, MicroAPI::MaskPattern::ALLF>();  // 标志是否更新过最大值

    MicroAPI::Adds(argmaxHRes, argmaxHStart, argmaxHOffset, computeT2);
    MicroAPI::Adds(argmaxWRes, argmaxWStart, argmaxWOffset, computeT2);

    for (uint16_t hIdx = 0; hIdx < kH; hIdx++) {
        int32_t hKernelOffset = hIdx * rowStrideInUb;
        T2 argmaxHKernelOffset = hIdx + argmaxHOffset;

        for (uint16_t wIdx = 0; wIdx < kW; wIdx++) {
            int32_t wKernelOffset = wIdx * alignedC;
            T2 argmaxWKernelOffset = wIdx + argmaxWOffset;

            int32_t gatterIndexOffsetTotal = gatterIndexOffset + hKernelOffset + wKernelOffset;
            MicroAPI::Adds(gatterIndexReg, gatterStartIdx, gatterIndexOffsetTotal, computeU32);

            if constexpr (std::is_same<T1, float>::value) {
                MicroAPI::DataCopyGather(vd1, xAddr, gatterIndexReg, computeT1);
            } else {
                MicroAPI::Cast<uint16_t, uint32_t, castTraitU32U16>(gatterIdxU16Reg, gatterIndexReg, computeU32);
                MicroAPI::Pack(gatterIdxU16Reg, (MicroAPI::RegTensor<uint32_t>&)gatterIdxU16Reg);
                MicroAPI::DataCopyGather(vd1, xAddr, gatterIdxU16Reg, computeT1);
            }

            MicroAPI::Compare<T1, CMPMODE::GT>(gtMask, vd1, vd0, computeT1);

            MicroAPI::Adds(argmaxUpdateHVreg, argmaxHStart, argmaxHKernelOffset, computeT2);
            MicroAPI::Adds(argmaxUpdateWVreg, argmaxWStart, argmaxWKernelOffset, computeT2);
            if constexpr (sizeof(T2) / sizeof(T1) == 1) {
                MicroAPI::Select(argmaxHRes, argmaxUpdateHVreg, argmaxHRes, gtMask);
                MicroAPI::Select(argmaxWRes, argmaxUpdateWVreg, argmaxWRes, gtMask);
                MicroAPI::MaskOr(flagMask, flagMask, gtMask, computeT2);
            } else if constexpr (sizeof(T2) / sizeof(T1) == DOUBLE) {
                MicroAPI::MaskUnPack(gtMaskT2, gtMask);
                MicroAPI::Select(argmaxHRes, argmaxUpdateHVreg, argmaxHRes, gtMaskT2);
                MicroAPI::Select(argmaxWRes, argmaxUpdateWVreg, argmaxWRes, gtMaskT2);
                MicroAPI::MaskOr(flagMask, flagMask, gtMaskT2, computeT2);
            } else {
                MicroAPI::MaskUnPack(gtMaskT2, gtMask);
                MicroAPI::MaskUnPack(gtMaskT4, gtMaskT2);
                MicroAPI::Select(argmaxHRes, argmaxUpdateHVreg, argmaxHRes, gtMaskT4);
                MicroAPI::Select(argmaxWRes, argmaxUpdateWVreg, argmaxWRes, gtMaskT4);
                MicroAPI::MaskOr(flagMask, flagMask, gtMaskT4, computeT2);
            }
            MicroAPI::Select(vd0, vd1, vd0, gtMask);
        }
    }

    if constexpr (IS_PAD == 1) {
        // 修正argmax
        MicroAPI::Adds(argmaxHRes, argmaxHRes, -padH, computeT2);
        MicroAPI::Adds(argmaxWRes, argmaxWRes, -padW, computeT2);

        MicroAPI::MaskReg hMask;
        MicroAPI::MaskReg wMask;
        MicroAPI::RegTensor<T2> argmaxZero;
        MicroAPI::Duplicate(argmaxZero, 0);

        MicroAPI::Compare<T2, CMPMODE::GE>(hMask, argmaxHRes, argmaxZero, computeT2);
        MicroAPI::Select(argmaxHRes, argmaxHRes, argmaxZero, hMask);
        MicroAPI::Compare<T2, CMPMODE::GE>(wMask, argmaxWRes, argmaxZero, computeT2);
        MicroAPI::Select(argmaxWRes, argmaxWRes, argmaxZero, wMask);
    }

    MicroAPI::RegTensor<T2> argmaxRes;
    MicroAPI::Muls(argmaxRes, argmaxHRes, wInput, computeT2);
    MicroAPI::Add(argmaxRes, argmaxRes, argmaxWRes, computeT2);

    // 最大值从未更新过对应索引修正为-1
    MicroAPI::Select(argmaxRes, argmaxRes, neg1Res, flagMask);

    MicroAPI::Adds(scatterIndexReg, scatterStartIdx, scatterOffset, computeU32);

    MicroAPI::DataCopyScatter(argmaxAddr, argmaxRes, scatterIndexReg, computeT2);
    if constexpr (std::is_same<T1, float>::value) {
        MicroAPI::DataCopyScatter(maxValueAddr, vd0, scatterIndexReg, computeT1);
    } else {
        MicroAPI::Cast<uint16_t, uint32_t, castTraitU32U16>(scatterIdxU16Reg, scatterIndexReg, computeU32);
        MicroAPI::Pack(scatterIdxU16Reg, (MicroAPI::RegTensor<uint32_t>&)scatterIdxU16Reg);
        MicroAPI::DataCopyScatter(maxValueAddr, vd0, scatterIdxU16Reg, computeT1);
    }
}
}
#endif  // MAX_POOL3D_GRAD_NDHWC_KERNEL_BASE_H_