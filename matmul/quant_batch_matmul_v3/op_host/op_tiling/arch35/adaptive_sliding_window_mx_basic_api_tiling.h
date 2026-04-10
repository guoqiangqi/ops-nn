/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file adaptive_sliding_window_mx_basic_api_tiling.h
 * \brief
 */
#ifndef ADAPTIVE_SLIDING_WINDOW_MX_BASIC_API_TILING_H
#define ADAPTIVE_SLIDING_WINDOW_MX_BASIC_API_TILING_H
#include "util/math_util.h"
#include "../quant_batch_matmul_v3_tiling_base.h"
#include "adaptive_sliding_window_tiling.h"
#include "../../../op_kernel/arch35/quant_batch_matmul_v3_apt_tiling_key.h"
#include "../../../op_kernel/arch35/quant_batch_matmul_v3_tiling_data.h"

namespace optiling {

class AdaptiveSlidingWindowMXBasicAPITiling : public AdaptiveSlidingWindowTiling {
public:
    explicit AdaptiveSlidingWindowMXBasicAPITiling(gert::TilingContext *context);
    AdaptiveSlidingWindowMXBasicAPITiling(gert::TilingContext *context,
                                          DequantBmm::QuantBatchMatmulV3BasicAPITilingData *out);
    ~AdaptiveSlidingWindowMXBasicAPITiling() override = default;

    ge::graphStatus GetShapeAttrsInfo() override;
    ge::graphStatus DoOpTiling() override;
    ge::graphStatus DoLibApiTiling() override;
    uint64_t GetTilingKey() const override;
    ge::graphStatus PostTiling() override;

private:
    void Reset();

protected:
    bool IsCapable() override;
    uint64_t GetBatchCoreCnt() const override;
    bool CheckDtype() const override;
    bool CheckShape(const std::vector<gert::Shape *>& mandtoryShape, const gert::StorageShape* biasShape,
                    const gert::StorageShape* pertokenShape,
                    const std::vector<int64_t> &dimValueOfMKN) const override;
    bool AnalyseSlidingWinInfo() override;
    bool CalcBasicBlock() override;
    void IsAFullLoad() override;
    void CalL1Tiling() override;
    void SetTilingData() override;
    void CalL1TilingDepthAfullload(uint64_t leftL1Size);
    void CalL1TilingDepthNotfullload(uint64_t leftL1Size);
    void CalStepKs();
    uint64_t GetDepthB1AfullLoad(uint64_t leftSize);
    uint64_t GetScaleFactorBAfullLoad(uint64_t leftSize);
    void CalculateNBufferNum4MX();

    DequantBmm::QuantBatchMatmulV3BasicAPITilingData tilingDataSelf_;
    DequantBmm::QuantBatchMatmulV3BasicAPITilingData &tilingData_;
};
}
#endif  // ADAPTIVE_SLIDING_WINDOW_MX_BASIC_API_TILING_H
