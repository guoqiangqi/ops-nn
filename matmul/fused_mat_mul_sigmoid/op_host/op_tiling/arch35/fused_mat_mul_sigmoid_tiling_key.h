/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

#include "../../../op_kernel/arch35/fused_mat_mul_sigmoid_tiling_key.h"

namespace optiling {
class FusedMatMulSigmoidTilingKey {
public:
    FusedMatMulSigmoidTilingKey& SetTrans(bool transA, bool transB)
    {
        transA_ = transA;
        transB_ = transB;
        return *this;
    }

    uint64_t GetTilingKey() const;

private:
    bool transA_ = false;
    bool transB_ = false;
};
} // namespace optiling
