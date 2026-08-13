/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file weight_quant_batch_matmul_v2_asw_single_batch_tiling.h
 * \brief
 */

#pragma once

#include "weight_quant_batch_matmul_v2_adaptive_sliding_window_tiling.h"
#include "matmul/weight_quant_batch_matmul_v2/op_kernel/arch35/weight_quant_batch_matmul_v2_arch35_tiling_data.h"

namespace optiling {
namespace weight_quant_batch_matmul_v2 {

// ASW 单 batch（batch == 1 / 无 batch）专用 tiling 模板：
// 切分逻辑完全复用 ASW 基类，但产出独立的 WeightQuantBatchMatmulV2AswCmctTilingData，
// 与 cmct 单 batch kernel（WeightQuantBmmV2AswCmctKernel）参数布局一致，kernel 侧指针直传、零换算；
// 多 batch 场景由 ASW 模板（旧手写 kernel）兜底，iterbatch 可接的多 batch 仍走 iterbatch。
class WeightQuantBatchMatmulV2TilingAswSingleBatch : public WeightQuantBatchMatmulV2TilingASW {
public:
    explicit WeightQuantBatchMatmulV2TilingAswSingleBatch(gert::TilingContext* context)
        : WeightQuantBatchMatmulV2TilingASW(context)
    {}
    ~WeightQuantBatchMatmulV2TilingAswSingleBatch() override = default;

protected:
    bool IsCapable() override;
    ge::graphStatus DoOpTiling() override;
    ge::graphStatus DoLibApiTiling() override; // 新结构体无 TCubeTiling，空实现
    uint64_t GetTilingKey() const override;
    ge::graphStatus PostTiling() override;

private:
    ge::graphStatus InstantiateTilingData();
    void SetTilingData();

    std::unique_ptr<wqbmmv2_tiling::WeightQuantBatchMatmulV2AswCmctTilingData> tilingData_;
    size_t tilingDataSize_ = sizeof(wqbmmv2_tiling::WeightQuantBatchMatmulV2AswCmctTilingData);
};
} // namespace weight_quant_batch_matmul_v2
} // namespace optiling
