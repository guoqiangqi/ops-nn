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
 * \file batch_matmul_v3_asw_bl1_full_load_basic_tiling.h
 * \brief
 */

#pragma once

#include "matmul/mat_mul_v3/op_host/op_tiling/arch35/matmul_v3_base_tiling_advanced.h"
#include "matmul/mat_mul_v3/op_host/op_tiling/arch35/matmul_v3_basic_aswt_tiling.h"

namespace optiling {
namespace batch_matmul_v3_advanced {
using namespace matmul_v3_advanced;
class BatchMatMulV3AswBL1FullLoadBasicTiling : public MatMulV3BasicAswtTiling {
public:
    BatchMatMulV3AswBL1FullLoadBasicTiling(gert::TilingContext* context, MatMulTilingCfg& cfg)
        : MatMulV3BasicAswtTiling(context, cfg) {};

    ~BatchMatMulV3AswBL1FullLoadBasicTiling() override {};
    void CheckTensorApiSupport();

protected:
    struct BL1BatchPlan {
        // 流式侧 A 沿 M 轴的普通块宽度。
        uint32_t panelM = 0;
        // 单次 MMAD 的 K 长度。
        uint32_t baseK = 0;
        // 流式侧单次 GM 到 L1 搬入的 K 长度。
        uint32_t kL1 = 0;
    };
    double StreamImportCost(uint64_t panelM, uint64_t kL1) const;
    BL1BatchPlan SearchModelPlan() const;
    bool SelectBL1BatchPlan(BL1BatchPlan& result) const;
    bool HasAswOperandReload() const;
    bool TryBatchedResident();
    BL1BatchPlan batchPlan_{};
    // 当前 tiling 是否启用独立 batch 驻留。
    bool batchedResident_ = false;
    bool IsCapable() override;

    ge::graphStatus DoOpTiling() override;

    uint64_t GetTilingKey() const override;

    ge::graphStatus GetTilingData(TilingResult& tiling) const override;
    MatMulV3ApiLevel apiLevel_{MatMulV3ApiLevel::BASIC_LEVEL};
};
} // namespace batch_matmul_v3_advanced
} // namespace optiling
