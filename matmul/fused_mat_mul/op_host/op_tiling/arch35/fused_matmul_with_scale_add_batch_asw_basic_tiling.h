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

#include <memory>
#include <new>

#include "fused_matmul_batch_asw_basic_tiling.h"
#include "matmul/fused_mat_mul/op_kernel/arch35/fused_mat_mul_tiling_data.h"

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
    ge::graphStatus GetTilingData(TilingResult& tiling) const override;

private:
    // The common helper only handles the standard BatchMatMulV3 tiling-data types. This
    // wrapper is needed because scale-add carries the additional alpha/beta fields.
    template <typename TilingDataType>
    ge::graphStatus GetScaleAddTilingDataImpl(TilingResult& tiling) const
    {
        std::shared_ptr<TilingDataType> tilingDataPtr;
        try {
            tilingDataPtr = std::make_shared<TilingDataType>();
        } catch (const std::bad_alloc&) {
            OP_LOGE(context_->GetNodeName(), "Failed to allocate memory for tilingData ");
            return ge::GRAPH_FAILED;
        }
        const ge::graphStatus getTilingRet = GetTilingDataProcess(*tilingDataPtr);
        tiling.tilingData = tilingDataPtr;
        tiling.tilingDataSize = sizeof(TilingDataType);
        return getTilingRet;
    }

    bool CheckTensorContract() const;
    ge::graphStatus GetTilingDataProcess(FusedMatMulWithScaleAddTilingData& tilingData) const;
};

} // namespace fused_matmul
} // namespace optiling
