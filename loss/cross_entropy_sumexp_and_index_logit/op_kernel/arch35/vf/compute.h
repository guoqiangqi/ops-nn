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
 * \file compute.h
 * \brief A5 (ascend950) Vector Functions (__simd_vf__)
 */
#ifndef CROSS_ENTROPY_SUMEXP_AND_INDEX_LOGIT_ARCH35_VF_COMPUTE_H_
#define CROSS_ENTROPY_SUMEXP_AND_INDEX_LOGIT_ARCH35_VF_COMPUTE_H_

#include "kernel_operator.h"
#include "../cross_entropy_sumexp_and_index_logit_common.h"

namespace CrossEntropySumexpAndIndexLogit {
using namespace AscendC;

// ===== VF1：mask/offset 计算（独立 VF，循环次数与 VF3 不等价，不融合）=====
// 0/1 常量由 VF 内 Duplicate 广播成 RegTensor（不占 UB，无需 zeroBuf/oneBuf）；
// LoadAlign 无 mask 按 256B 读 target（越界读相邻 UB 被 mask 掉，无害）；
// 比较极性取"在范围内"（t>=start && t<end，闭开区间 [vocabStart, vocabEnd)）：两条件非互斥，
// 用 MaskReg 版 And 求交集得 maskInRange；offset/mask 各一次 Select 即可
// （Select 语义：mask 位为 1 取 src0，为 0 取 src1，故交换 src0/src1 等价于 mask 取反，无需 Not）。
template <typename T>
__simd_vf__ inline void MaskOffsetVF(__ubuf__ int32_t* targetAddr, __ubuf__ int32_t* offsetAddr,
    __ubuf__ int32_t* maskAddr, int64_t vocabStart, int64_t vocabEnd, uint32_t curN, uint16_t repeatTimes)
{
    AscendC::MicroAPI::RegTensor<int32_t> tgtReg;
    AscendC::MicroAPI::RegTensor<int32_t> offReg;
    AscendC::MicroAPI::RegTensor<int32_t> mskReg;
    AscendC::MicroAPI::RegTensor<int32_t> zeroReg;
    AscendC::MicroAPI::RegTensor<int32_t> oneReg;
    AscendC::MicroAPI::MaskReg mask;
    AscendC::MicroAPI::MaskReg maskGeStart;
    AscendC::MicroAPI::MaskReg maskLtEnd;
    AscendC::MicroAPI::MaskReg maskInRange;

    AscendC::MicroAPI::Duplicate(zeroReg, static_cast<int32_t>(0));
    AscendC::MicroAPI::Duplicate(oneReg, static_cast<int32_t>(1));

    for (uint16_t i = 0; i < repeatTimes; ++i) {
        mask = AscendC::MicroAPI::UpdateMask<int32_t>(curN);
        AscendC::MicroAPI::LoadAlign(tgtReg, targetAddr + i * (REPEAT_SIZE / sizeof(int32_t)));
        // t >= vocabStart（闭端）
        AscendC::MicroAPI::Compares<int32_t, CMPMODE::GE>(maskGeStart, tgtReg,
            static_cast<int32_t>(vocabStart), mask);
        // t < vocabEnd（开端）
        AscendC::MicroAPI::Compares<int32_t, CMPMODE::LT>(maskLtEnd, tgtReg,
            static_cast<int32_t>(vocabEnd), mask);
        // maskInRange = (t>=start) && (t<end)，等价于 !(t<start || t>=end)
        AscendC::MicroAPI::And(maskInRange, maskGeStart, maskLtEnd, mask);
        AscendC::MicroAPI::Adds(offReg, tgtReg, -static_cast<int32_t>(vocabStart), mask);
        // offset = inRange ? t - start : 0
        AscendC::MicroAPI::Select(offReg, offReg, zeroReg, maskInRange);
        // mask_int = inRange ? 0 : 1（越界为 1，与 target_mask 语义一致）
        AscendC::MicroAPI::Select(mskReg, zeroReg, oneReg, maskInRange);
        AscendC::MicroAPI::StoreAlign(offsetAddr + i * (REPEAT_SIZE / sizeof(int32_t)), offReg, mask);
        AscendC::MicroAPI::StoreAlign(maskAddr + i * (REPEAT_SIZE / sizeof(int32_t)), mskReg, mask);
    }
}

// ===== VF3：exp 计算（Hardware Loop），逐行调用（curN 恒传 1）=====
// BF16 输入先 Cast→FP32（4 模板参带 CastTrait），FP32 直通（Adds 直接以 inReg 为 src）；
// LoadAlign 无 mask 按 256B 读（越界读相邻 UB 被 mask 掉，无害），StoreAlign 带 mask 只写 curV 个元素。
template <typename T>
__simd_vf__ inline void ExpSumTileVF(__ubuf__ T* inAddr, __ubuf__ float* expOutAddr, float gmaxScalar,
    uint32_t curN, uint32_t curV, uint16_t repeatTimes)
{
    AscendC::MicroAPI::RegTensor<T> inReg;
    AscendC::MicroAPI::RegTensor<float> calcReg;
    AscendC::MicroAPI::MaskReg mask;

    for (uint16_t i = 0; i < repeatTimes; ++i) {
        mask = AscendC::MicroAPI::UpdateMask<float>(curV);
        AscendC::MicroAPI::LoadAlign(inReg, inAddr + i * (REPEAT_SIZE / sizeof(T)));
        if constexpr (std::is_same<T, float>::value) {
            AscendC::MicroAPI::Adds(calcReg, inReg, -gmaxScalar, mask);
        } else {
            AscendC::MicroAPI::Cast<float, T, castTraitBf16ToFp32>(calcReg, inReg, mask);
            AscendC::MicroAPI::Adds(calcReg, calcReg, -gmaxScalar, mask);
        }
        AscendC::MicroAPI::Exp(calcReg, calcReg, mask);
        AscendC::MicroAPI::StoreAlign(expOutAddr + i * (REPEAT_SIZE / sizeof(float)), calcReg, mask);
    }
}

}  // namespace CrossEntropySumexpAndIndexLogit

#endif  // CROSS_ENTROPY_SUMEXP_AND_INDEX_LOGIT_ARCH35_VF_COMPUTE_H_
