/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file fused_matmul_muon_batch_asw_basic_tiling.h
 * \brief Dedicated BMM basic tiling for FusedMatMul Muon scale-add.
 */

#pragma once

#include "fused_matmul_batch_asw_basic_tiling.h"

namespace optiling {
namespace fused_matmul {

class FusedMatMulMuonBatchAswBasicTiling : public FusedMatMulBatchAswBasicApiTiling {
public:
    FusedMatMulMuonBatchAswBasicTiling(gert::TilingContext* context, MatMulTilingCfg& cfg)
        : FusedMatMulBatchAswBasicApiTiling(context, cfg)
    {}

    ~FusedMatMulMuonBatchAswBasicTiling() override = default;

protected:
    bool IsCapable() override;
    ge::graphStatus DoOpTiling() override;
    ge::graphStatus AdjustOpTiling() override;
    uint64_t GetTilingKey() const override;

private:
    bool CheckTensorContract() const;
    bool CheckRequiredScale(size_t index) const;
};

ge::graphStatus FusedMatMulMuonTilingFunc(gert::TilingContext* context);

} // namespace fused_matmul
} // namespace optiling
