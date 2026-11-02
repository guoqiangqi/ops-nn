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
 * \file weight_quant_batch_matmul_v2_asw_vc_tiling.h
 * \brief ASW-VC（adaptive sliding window - vector cube）模板 tiling。
 *        场景：A16W4 pergroup（x fp16 ND，weight int4 FRACTAL_NZ，antiquant_scale fp16），
 *        vector 核先做 pergroup 反量化写入 L1(TSCM)，cube 核再做 F16×F16 matmul。
 *        tiling 主体复用 ASW（继承 WeightQuantBatchMatmulV2TilingASW），输出平铺的
 *        WeightQuantBatchMatmulV2ASWVCTilingDataParams（供 ASW-VC kernel 使用）。
 */

#pragma once

#include "weight_quant_batch_matmul_v2_adaptive_sliding_window_tiling.h"
#include "matmul/weight_quant_batch_matmul_v2/op_kernel/arch35/weight_quant_batch_matmul_v2_arch35_tiling_data.h"

namespace optiling {
namespace weight_quant_batch_matmul_v2 {

class WeightQuantBatchMatmulV2TilingASWVC : public WeightQuantBatchMatmulV2TilingASW {
public:
    explicit WeightQuantBatchMatmulV2TilingASWVC(gert::TilingContext* context)
        : WeightQuantBatchMatmulV2TilingASW(context)
    {
    }
    ~WeightQuantBatchMatmulV2TilingASWVC() override = default;

protected:
    bool IsCapable() override;
    ge::graphStatus DoOpTiling() override;
    ge::graphStatus DoLibApiTiling() override;
    uint64_t GetTilingKey() const override;
    ge::graphStatus PostTiling() override;

private:
    ge::graphStatus InstantiateTilingData();
    // 基类 tilingData_（ASWCustom）计算完成后，平铺映射到 ASW-VC 结构并写入 pergroup 参数
    void MapToVcTilingData();

    std::unique_ptr<wqbmmv2_tiling::WeightQuantBatchMatmulV2ASWVCTilingDataParams> vcTilingData_;
    size_t vcTilingDataSize_ = sizeof(wqbmmv2_tiling::WeightQuantBatchMatmulV2ASWVCTilingDataParams);
};
} // namespace weight_quant_batch_matmul_v2
} // namespace optiling
