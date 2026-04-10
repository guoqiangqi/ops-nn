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
 * \file adaptive_sliding_window_cube_tiling.h
 * \brief
 */
#ifndef ADAPTIVE_SLIDING_WINDOW_CUBE_TILING_H
#define ADAPTIVE_SLIDING_WINDOW_CUBE_TILING_H

#include "adaptive_sliding_window_tiling.h"

namespace optiling {

class AdaptiveSlidingWindowCubeTiling : public AdaptiveSlidingWindowTiling {
public:
    explicit AdaptiveSlidingWindowCubeTiling(gert::TilingContext *context);
    AdaptiveSlidingWindowCubeTiling(gert::TilingContext *context,
                                    DequantBmm::QuantBatchMatmulV3TilingDataParams *out);
    ~AdaptiveSlidingWindowCubeTiling() override = default;
    ge::graphStatus DoOpTiling() override;

protected:
    bool CheckDtype() const override;
    bool CheckShape(const std::vector<gert::Shape *>& mandtoryShape, const gert::StorageShape* biasShape,
                    const gert::StorageShape* pertokenShape,
                    const std::vector<int64_t> &dimValueOfMKN) const override;
    bool AnalyseSlidingWinInfo() override;
    bool CalcBasicBlock() override;
    void CalL1Tiling() override;
    void CalL1TilingDepthAfullload(uint64_t leftL1Size);
    void CalL1TilingDepthNotfullload(uint64_t leftL1Size);
    void IsAFullLoad() override;
    void IsBFullLoad() override;
    void IsABFullLoad() override;
    bool IsCalL1TilingDepth4MmadS8S4() const override;
    void CalL1TilingDepth4MmadS8S4(uint64_t leftL1Size) override;
};

} // namespace optiling
#endif // ADAPTIVE_SLIDING_WINDOW_CUBE_TILING_H
