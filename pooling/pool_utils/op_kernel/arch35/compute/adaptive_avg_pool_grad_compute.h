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
 * \file adaptive_avg_pool_grad_compute.h
 * \brief AdaptiveAvgPool2DGrad/AdaptiveAvgPool3DGrad big kernel 共用的梯度寄存器累加接口。
 */

#ifndef POOL_UTILS_ARCH35_COMPUTE_ADAPTIVE_AVG_POOL_GRAD_COMPUTE_H_
#define POOL_UTILS_ARCH35_COMPUTE_ADAPTIVE_AVG_POOL_GRAD_COMPUTE_H_

#include <cstdint>

#include "kernel_operator.h"

namespace PoolUtils {
namespace Compute {

/*
 * 功能：把当前输入点的梯度标量累加到已 gather 到寄存器的输出梯度上。
 */
template <typename COMPUTE_TYPE>
__aicore__ inline void DoGradRegAdds(AscendC::Reg::RegTensor<COMPUTE_TYPE>& gradOutputUbValue,
                                     COMPUTE_TYPE& gradInputValue, __ubuf__ COMPUTE_TYPE* yAddr, uint32_t& maskCount)
{
    uint32_t maskCountTemp = maskCount;
    AscendC::Reg::MaskReg pregU32 = AscendC::Reg::UpdateMask<uint32_t>(maskCountTemp);
    AscendC::Reg::Adds(gradOutputUbValue, gradOutputUbValue, COMPUTE_TYPE(gradInputValue), pregU32);
}

constexpr AscendC::Reg::CastTrait castTraitI32TF32 = {
    AscendC::Reg::RegLayout::UNKNOWN,
    AscendC::Reg::SatMode::UNKNOWN,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT,
};

constexpr AscendC::Reg::CastTrait castTraitI64TF32 = {
    AscendC::Reg::RegLayout::ZERO,
    AscendC::Reg::SatMode::UNKNOWN,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT,
};

/*
 * 功能：自适应池化输入/输出轴的起始与结束索引换算。
 */
template <typename T>
__aicore__ inline T GetStartFromOutputInputSize(T idx, T sizeA, T sizeB)
{
    return (idx * sizeA) / sizeB;
}

template <typename T>
__aicore__ inline T GetEndFromOutputInputSize(T idx, T sizeA, T sizeB)
{
    return ((idx + 1) * sizeA + sizeB - 1) / sizeB;
}

/*
 * 功能：按单个轴计算自适应池化反向的窗口起止索引并累乘窗口大小，写回 UB。
 */
template <typename INDEX>
__aicore__ inline void CalAndCopyGradInputStAndEdSingle(
    AscendC::Reg::RegTensor<INDEX>& gradKernelRegConstBig, AscendC::Reg::RegTensor<INDEX>& gradKernelRegConstSmall,
    AscendC::Reg::RegTensor<INDEX>& gradKernelKernelStIdx, AscendC::Reg::RegTensor<INDEX>& gradKernelKernelEdIdx,
    AscendC::Reg::RegTensor<INDEX>& gradInputIdxValue, AscendC::Reg::RegTensor<INDEX>& gradKernelKernelMulTemp,
    AscendC::Reg::RegTensor<INDEX>& gradKernelSize, __ubuf__ INDEX* gmStAddr, __ubuf__ INDEX* gmEdAddr, INDEX idxOutput,
    INDEX idxGradInput, INDEX idxAxisIndex, INDEX idxInner, INDEX idxOutputActual, AscendC::Reg::MaskReg& allMaskIndex)
{
    AscendC::Reg::Duplicate(gradKernelRegConstBig, idxOutput);
    AscendC::Reg::Duplicate(gradKernelRegConstSmall, idxGradInput);

    AscendC::Reg::Mul(gradKernelKernelStIdx, gradInputIdxValue, gradKernelRegConstBig, allMaskIndex);
    AscendC::Reg::Div(gradKernelKernelStIdx, gradKernelKernelStIdx, gradKernelRegConstSmall, allMaskIndex);
    AscendC::Reg::Adds(gradKernelKernelEdIdx, gradInputIdxValue, INDEX(1), allMaskIndex);
    AscendC::Reg::Mul(gradKernelKernelEdIdx, gradKernelKernelEdIdx, gradKernelRegConstBig, allMaskIndex);
    AscendC::Reg::Add(gradKernelKernelEdIdx, gradKernelKernelEdIdx, gradKernelRegConstSmall, allMaskIndex);
    AscendC::Reg::Adds(gradKernelKernelEdIdx, gradKernelKernelEdIdx, INDEX(-1), allMaskIndex);
    AscendC::Reg::Div(gradKernelKernelEdIdx, gradKernelKernelEdIdx, gradKernelRegConstSmall, allMaskIndex);

    AscendC::Reg::Sub(gradKernelKernelMulTemp, gradKernelKernelEdIdx, gradKernelKernelStIdx, allMaskIndex);
    AscendC::Reg::Mul(gradKernelSize, gradKernelSize, gradKernelKernelMulTemp, allMaskIndex);

    AscendC::Reg::Maxs(gradKernelKernelStIdx, gradKernelKernelStIdx, idxAxisIndex * idxInner, allMaskIndex);
    AscendC::Reg::Adds(gradKernelKernelStIdx, gradKernelKernelStIdx, -idxAxisIndex * idxInner, allMaskIndex);
    AscendC::Reg::Mins(gradKernelKernelEdIdx, gradKernelKernelEdIdx, idxAxisIndex * idxInner + idxOutputActual,
                       allMaskIndex);
    AscendC::Reg::Adds(gradKernelKernelEdIdx, gradKernelKernelEdIdx, -idxAxisIndex * idxInner, allMaskIndex);
    AscendC::Reg::StoreAlign(gmStAddr, gradKernelKernelStIdx, allMaskIndex);
    AscendC::Reg::StoreAlign(gmEdAddr, gradKernelKernelEdIdx, allMaskIndex);
}

/*
 * 功能：生成 HW 平面内输出元素的一维展开索引（按 kernelW 折行，支持多行合并场景）。
 */
template <typename INDEX>
__aicore__ inline void ComputeGradIndexHW(AscendC::Reg::RegTensor<INDEX>& gradOutputUBIdx, INDEX gradKernelW,
                                          INDEX gradStHIdxOffset, INDEX gradStWIdx, INDEX highHOffset,
                                          INDEX wOutputAligned, AscendC::Reg::MaskReg& pregU32MaskAll)
{
    AscendC::Reg::Arange(gradOutputUBIdx, INDEX(0));

    AscendC::Reg::RegTensor<INDEX> regConst;
    AscendC::Reg::Duplicate(regConst, INDEX(gradKernelW));
    AscendC::Reg::RegTensor<INDEX> gradOutputUBDivKW;

    AscendC::Reg::Div(gradOutputUBDivKW, gradOutputUBIdx, regConst, pregU32MaskAll);
    AscendC::Reg::RegTensor<INDEX> gradOutputUBCellAlignKW;
    AscendC::Reg::Mul(gradOutputUBCellAlignKW, gradOutputUBDivKW, regConst, pregU32MaskAll);
    AscendC::Reg::RegTensor<INDEX> gradOutputUBLineInKW;
    AscendC::Reg::Sub(gradOutputUBLineInKW, gradOutputUBIdx, gradOutputUBCellAlignKW, pregU32MaskAll);

    AscendC::Reg::Duplicate(regConst, INDEX(gradStHIdxOffset));
    AscendC::Reg::Add(gradOutputUBDivKW, gradOutputUBDivKW, regConst, pregU32MaskAll);
    AscendC::Reg::Duplicate(regConst, INDEX(wOutputAligned));
    AscendC::Reg::Mul(gradOutputUBDivKW, gradOutputUBDivKW, regConst, pregU32MaskAll);

    AscendC::Reg::Add(gradOutputUBLineInKW, gradOutputUBLineInKW, gradOutputUBDivKW, pregU32MaskAll);
    AscendC::Reg::Duplicate(regConst, INDEX(gradStWIdx));
    AscendC::Reg::Add(gradOutputUBIdx, gradOutputUBLineInKW, regConst, pregU32MaskAll);
    AscendC::Reg::Duplicate(regConst, INDEX(highHOffset));
    AscendC::Reg::Add(gradOutputUBIdx, gradOutputUBIdx, regConst, pregU32MaskAll);
}

} // namespace Compute
} // namespace PoolUtils

#endif // POOL_UTILS_ARCH35_COMPUTE_ADAPTIVE_AVG_POOL_GRAD_COMPUTE_H_
