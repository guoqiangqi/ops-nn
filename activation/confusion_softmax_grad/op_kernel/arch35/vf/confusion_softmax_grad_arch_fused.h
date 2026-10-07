/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef CONFUSION_SOFTMAX_GRAD_ARCH_FUSED_H_
#define CONFUSION_SOFTMAX_GRAD_ARCH_FUSED_H_

#include "kernel_operator.h"

namespace ConfusionSoftmaxGrad {

// Ascend960/950 架构融合指令辅助（__simd_callee__，VF 体内调用）
// #if 分支内容与 master 侧 __VEC_SCOPE__ 块逐字一致；950 路径语义零变化

// dst = src0 + src1（尾掩码场景 960 用 Add<MERGING> 直写，950 用 ZEROING+Move 两步）
__simd_callee__ inline void AddMergeReg(AscendC::Reg::RegTensor<float> dst, AscendC::Reg::RegTensor<float> src0,
                                        AscendC::Reg::RegTensor<float> src1, AscendC::Reg::MaskReg preg)
{
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
    AscendC::Reg::Add<float, AscendC::Reg::MaskMergeMode::MERGING>(dst, src0, src1, preg);
#else
    AscendC::Reg::RegTensor<float> tmpReg;
    AscendC::Reg::Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(tmpReg, src0, src1, preg);
    AscendC::Reg::Move<float, AscendC::Reg::MaskMergeMode::MERGING>(dst, tmpReg, preg);
#endif
}

// dst = dst - a * b（960 用 FusedMulSubDst 单指令；950 用 Neg(a)+MulAddDst，a 取负与 master 一致）
__simd_callee__ inline void FusedMulSubDstReg(AscendC::Reg::RegTensor<float> dst, AscendC::Reg::RegTensor<float> a,
                                              AscendC::Reg::RegTensor<float> b, AscendC::Reg::MaskReg preg)
{
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
    AscendC::Reg::FusedMulSubDst(dst, a, b, preg);
#else
    AscendC::Reg::Neg(a, a, preg);
    AscendC::Reg::MulAddDst(dst, a, b, preg);
#endif
}

} // namespace ConfusionSoftmaxGrad
#endif // CONFUSION_SOFTMAX_GRAD_ARCH_FUSED_H_
