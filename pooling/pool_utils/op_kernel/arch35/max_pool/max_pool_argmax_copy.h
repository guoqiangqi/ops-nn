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
 * \file max_pool_argmax_copy.h
 * \brief Argmax result copy helper for max pool with argmax operators
 */
#ifndef MAX_POOL_ARGMAX_COPY_H_
#define MAX_POOL_ARGMAX_COPY_H_

#include "kernel_operator.h"

namespace PoolCommon {

using namespace AscendC;

/*!
 * \brief Copy aligned argmax value and index from help buffers to output buffers
 * \tparam T1 Value type
 * \tparam T2 Index type
 * \param maxValueLocal Destination value address
 * \param argmaxLocal Destination index address
 * \param maxValueHelp Source value address
 * \param argmaxHelp Source index address
 */
template <typename T1, typename T2>
__aicore__ inline void CopyResultToUbArgmaxCommon(__ubuf__ T1* maxValueLocal, __ubuf__ T2* argmaxLocal,
                                                  __ubuf__ T1* maxValueHelp, __ubuf__ T2* argmaxHelp)
{
    __VEC_SCOPE__
    {
        AscendC::MicroAPI::RegTensor<T1> vreg0;
        AscendC::MicroAPI::RegTensor<T2> argmaxUpdateVreg;
        AscendC::MicroAPI::MaskReg pregAllT1 = AscendC::MicroAPI::CreateMask<T1, AscendC::MicroAPI::MaskPattern::ALL>();
        AscendC::MicroAPI::MaskReg pregAllT2 = AscendC::MicroAPI::CreateMask<T2, AscendC::MicroAPI::MaskPattern::ALL>();
        AscendC::MicroAPI::LoadAlign(vreg0, maxValueHelp);
        AscendC::MicroAPI::LoadAlign(argmaxUpdateVreg, argmaxHelp);
        AscendC::MicroAPI::StoreAlign(maxValueLocal, vreg0, pregAllT1);
        AscendC::MicroAPI::StoreAlign(argmaxLocal, argmaxUpdateVreg, pregAllT2);
    }
}

} // namespace PoolCommon

#endif // MAX_POOL_ARGMAX_COPY_H_
