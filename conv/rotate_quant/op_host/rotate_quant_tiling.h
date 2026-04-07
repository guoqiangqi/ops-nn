/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef __OP_HOST_ROTATE_QUANT_TILING_H
#define __OP_HOST_ROTATE_QUANT_TILING_H

#include "register/tilingdata_base.h"
#include "tiling/tiling_api.h"
#include "../op_kernel/rotate_quant_tiling_data.h"

namespace optiling {

constexpr int64_t STEP_LOOP = 16;

struct RotateQuantCompileInfo {
    uint64_t aicNum{0UL};
    uint64_t aivNum{0UL};
    uint64_t ubSize{0UL};
    uint64_t l1Size{0UL};
    uint64_t l2Size{0UL};
    uint64_t l0CSize{0UL};
    uint64_t l0ASize{0UL};
    uint64_t l0BSize{0UL};
};

template <typename T>
auto CeilDiv(T a, T b) -> T
{
    return T(b == 0 ? a : (a + b - 1) / b);
};

} // namespace optiling

#endif // __OP_HOST_ROTATE_QUANT_TILING_H__