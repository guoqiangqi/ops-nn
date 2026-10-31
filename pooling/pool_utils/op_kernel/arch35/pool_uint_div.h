/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You should not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef POOL_UTILS_ARCH35_POOL_UINT_DIV_H
#define POOL_UTILS_ARCH35_POOL_UINT_DIV_H

#include "kernel_operator.h"

namespace PoolUtils {
// dav-516r2 (Ascend5162A)：Reg::Div 对 uint/int32 存在静默错误（结果错、编译不报错，
// concat_d/max_pool_v3 真机均因错误索引越界），移位法整数除法替换：
// 预计算倒数 + Muls 近似商 + ShiftRights 修正 + 回乘校验。
// 约束：divisor < 2^SHIFT_VALUE（SHIFT=12 覆盖 <4096，黄区验证口径）
constexpr uint16_t POOL_SHIFT_VALUE = 12;

template <typename U>
__aicore__ inline void UintDivs(AscendC::Reg::RegTensor<U>& dstReg, AscendC::Reg::RegTensor<U>& srcReg, U scalarValue,
                                AscendC::Reg::MaskReg& mask)
{
    constexpr int16_t shift = POOL_SHIFT_VALUE;
    const uint32_t reciprocal = (1ULL << shift) / static_cast<uint32_t>(scalarValue);
    AscendC::Reg::RegTensor<U> shiftQuot;
    AscendC::Reg::RegTensor<U> vd1;
    AscendC::Reg::RegTensor<U> vdt;
    AscendC::Reg::RegTensor<U> vdn;
    AscendC::Reg::RegTensor<U> vDiff;
    AscendC::Reg::MaskReg vdMask;
    AscendC::Reg::Muls(shiftQuot, srcReg, reciprocal, mask);
    AscendC::Reg::ShiftRights(vd1, shiftQuot, shift, mask);
    AscendC::Reg::Muls(vdt, vd1, scalarValue, mask);
    AscendC::Reg::Adds(vdn, vdt, scalarValue, mask);
    AscendC::Reg::Compare<U, AscendC::CMPMODE::LE>(vdMask, vdn, srcReg, mask);
    AscendC::Reg::Duplicate(vDiff, static_cast<U>(1), vdMask);
    AscendC::Reg::Add(dstReg, vd1, vDiff, mask);
}
} // namespace PoolUtils
#endif // POOL_UTILS_ARCH35_POOL_UINT_DIV_H
