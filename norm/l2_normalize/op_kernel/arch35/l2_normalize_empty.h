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
 * \file l2_normalize_empty.h
 * \brief L2Normalize empty-tensor kernel.
 *
 * When x.numel() == 0 the output y is also empty; there is nothing to compute or write. This is a
 * no-op kernel so the empty case never falls through the reduction tiling.
 */
#ifndef L2_NORMALIZE_EMPTY_H
#define L2_NORMALIZE_EMPTY_H

#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"
#include "l2_normalize_tiling_data.h"

namespace L2Normalize {
using namespace AscendC;

class L2NormalizeEmpty {
public:
    __aicore__ inline L2NormalizeEmpty(TPipe* pipe, const L2NormalizeTilingData* tilingData) {}
    __aicore__ inline void Init(__gm__ uint8_t* y) {}
    __aicore__ inline void Process() {}
};
} // namespace L2Normalize
#endif // L2_NORMALIZE_EMPTY_H
