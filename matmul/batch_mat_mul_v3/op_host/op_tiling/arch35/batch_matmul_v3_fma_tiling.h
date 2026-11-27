/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file batch_matmul_v3_fma_tiling.h
 * \brief batch vector FMA直接乘tiling模板(int32): tile空间按batchNum展开(batch-major),
 *        每批内分块/波次与2D FMA一致, 核占用按batchNum放大
 */

#pragma once

#include "../../../../mat_mul_v3/op_host/op_tiling/arch35/matmul_v3_fma_tiling.h"
#include "batch_matmul_v3_tiling_key.h"

namespace optiling {
namespace batch_matmul_v3_advanced {
using namespace matmul_v3_advanced;

class BatchMatMulV3FmaTiling : public MatMulV3FmaTiling {
public:
    BatchMatMulV3FmaTiling(gert::TilingContext* context, MatMulTilingCfg& cfg) : MatMulV3FmaTiling(context, cfg) {};

    ~BatchMatMulV3FmaTiling() override = default;

protected:
    bool IsCapable() override;

    ge::graphStatus DoOpTiling() override;

    uint64_t GetTilingKey() const override;

    ge::graphStatus GetTilingDataProcess(MatMulFmaTilingData& tilingData) const override;

private:
    // 等batch前导维乘积(IsCapable校验非broadcast后填充)
    uint64_t batchNum_{1};
};
} // namespace batch_matmul_v3_advanced
} // namespace optiling
