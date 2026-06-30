/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef _RENORM_MAXNORM_ZERO_H_
#define _RENORM_MAXNORM_ZERO_H_

#include "kernel_operator.h"
#include "common/renorm_common.h"

namespace NsRenorm {

using namespace AscendC;

// maxNorm = 0 场景：直接输出全零
// 不需要计算范数，所有缩放因子为 0
template <typename D_T_X>
__aicore__ inline void FillScalesZero(
    LocalTensor<float>& scaleBuf,
    int64_t startSlice,
    int64_t slicesThisCore)
{
    // 将 scaleBuf 中 [0, slicesThisCore) 范围置零
    Duplicate(scaleBuf, 0.0f, static_cast<int32_t>(AlignUpFp32(slicesThisCore)));
}

} // namespace NsRenorm

#endif // _RENORM_MAXNORM_ZERO_H_
