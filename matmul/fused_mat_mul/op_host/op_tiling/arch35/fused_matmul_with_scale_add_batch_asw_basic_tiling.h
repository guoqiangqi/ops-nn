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
 * \file fused_matmul_with_scale_add_batch_asw_basic_tiling.h
 * \brief FusedMatMul with scale/add adaptation of the
 * fused BMM ASW basic tiling.
 */

#pragma once

#include "fused_matmul_batch_asw_basic_tiling.h"

namespace optiling {
namespace fused_matmul {

class FusedMatMulWithScaleAddBatchAswBasicTiling : public FusedMatMulBatchAswBasicApiTiling {
public:
    FusedMatMulWithScaleAddBatchAswBasicTiling(gert::TilingContext* context, MatMulTilingCfg& cfg)
        : FusedMatMulBatchAswBasicApiTiling(context, cfg)
    {}

    ~FusedMatMulWithScaleAddBatchAswBasicTiling() override = default;

protected:
    bool IsCapable() override;
    uint64_t GetTilingKey() const override;

private:
    bool CheckTensorContract() const;
    bool CheckOptionalScalar(size_t index, ge::DataType dataType) const;
};

// Entry used by the regular FusedMatMul tiling dispatcher when the scale/add marker is present.
ge::graphStatus FusedMatMulWithScaleAddTilingFunc(gert::TilingContext* context);

} // namespace fused_matmul
} // namespace optiling
