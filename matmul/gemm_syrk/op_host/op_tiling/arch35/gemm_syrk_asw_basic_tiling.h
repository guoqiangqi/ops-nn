/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software: you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file gemm_syrk_asw_basic_tiling.h
 * \brief GemmSyrk ASW basic tiling template, inherits BatchMatMulV3AswBasicTiling.
 */
#pragma once

#include "matmul/batch_mat_mul_v3/op_host/op_tiling/arch35/batch_matmul_v3_asw_basic_tiling.h"
#include "matmul/gemm_syrk/op_kernel/arch35/gemm_syrk_tiling_data.h"

namespace optiling {
namespace gemm_syrk {
using batch_matmul_v3_advanced::BatchMatMulV3AswBasicTiling;

class GemmSyrkAswBasicTiling : public BatchMatMulV3AswBasicTiling {
public:
    GemmSyrkAswBasicTiling(gert::TilingContext* context, MatMulTilingCfg& cfg)
        : BatchMatMulV3AswBasicTiling(context, cfg) {};

    ~GemmSyrkAswBasicTiling() override = default;

protected:
    bool IsCapable() override;

    uint64_t GetTilingKey() const override;

    ge::graphStatus GetTilingData(TilingResult& tiling) const override;

private:
    ge::graphStatus GetTilingDataProcess(GemmSyrkTilingData& tilingData) const;
};
} // namespace gemm_syrk
} // namespace optiling
