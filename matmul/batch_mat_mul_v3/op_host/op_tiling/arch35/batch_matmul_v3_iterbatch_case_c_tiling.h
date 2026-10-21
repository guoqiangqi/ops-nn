/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once
#include "matmul/mat_mul_v3/op_host/op_tiling/arch35/matmul_v3_base_tiling_advanced.h"
#include "batch_matmul_v3_iterbatch_case_c_plan.h"

namespace optiling {
namespace batch_matmul_v3_advanced {
class BatchMatMulV3IterBatchCaseCTiling : public matmul_v3_advanced::MatMulV3BaseTiling {
public:
    BatchMatMulV3IterBatchCaseCTiling(gert::TilingContext* context, MatMulTilingCfg& cfg)
        : MatMulV3BaseTiling(context, cfg)
    {}

protected:
    bool IsCapable() override;
    ge::graphStatus DoOpTiling() override;
    uint64_t GetTilingKey() const override;
    uint64_t GetNumBlocks() const override { return plan_.blocks; }
    ge::graphStatus GetTilingData(TilingResult& tiling) const override;

private:
    IterBatchCaseCPlan plan_;
};
} // namespace batch_matmul_v3_advanced
} // namespace optiling
