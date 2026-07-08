/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

#include "op_host/tiling_key.h"
#include "../../op_kernel/arch35/dual_matmul_add_tiling_key.h"

namespace optiling {
namespace dual_matmul_add {

class DualMatmulAddTilingKey : public Ops::NN::Optiling::TilingKeyClass {
public:
    DualMatmulAddTilingKey& SetTrans(bool aTrans, bool bTrans)
    {
        if (aTrans) {
            aTrans_ = DUAL_MATMUL_ADD_TRANS;
        }
        if (bTrans) {
            bTrans_ = DUAL_MATMUL_ADD_TRANS;
        }
        return *this;
    }

    uint64_t GetTilingKey() const override;

private:
    uint64_t aTrans_{DUAL_MATMUL_ADD_NO_TRANS};
    uint64_t bTrans_{DUAL_MATMUL_ADD_NO_TRANS};
};

} // namespace dual_matmul_add
} // namespace optiling
