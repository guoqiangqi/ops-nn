/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file bitwise_or_check_310.h
 * \brief
 */

#ifndef IMPL_API_CHECK_KERNEL_CHECK_MATH_BITWISE_OR_CHECK_C310_H
#define IMPL_API_CHECK_KERNEL_CHECK_MATH_BITWISE_OR_CHECK_C310_H
namespace AscendC {
namespace HighLevelApiCheck {
template <typename T, bool isReuseSource = false>
class CheckFuncClassBitwiseOr {
public:
    __aicore__ inline CheckFuncClassBitwiseOr(){};
    __aicore__ inline CheckFuncClassBitwiseOr(__gm__ const char* apiName){};
    __aicore__ inline void VerifyingParameters(const LocalTensor<T>& dst, const LocalTensor<T>& src0,
                                               const LocalTensor<T>& src1, const uint32_t count)
    {
        ASCENDC_ASSERT((src0.GetSize() == src1.GetSize()),
                       { KERNEL_LOG(KERNEL_ERROR, "Input params.GetSize must be equal with each other!"); });
    };
};
} // namespace HighLevelApiCheck
} // namespace AscendC

#endif // IMPL_API_CHECK_KERNEL_CHECK_MATH_BITWISE_OR_CHECK_C310_H