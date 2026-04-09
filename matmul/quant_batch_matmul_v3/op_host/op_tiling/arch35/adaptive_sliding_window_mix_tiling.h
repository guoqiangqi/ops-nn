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
 * \file adaptive_sliding_window_mix_tiling.h
 * \brief
 */
#ifndef ADAPTIVE_SLIDING_WINDOW_MIX_TILING_H
#define ADAPTIVE_SLIDING_WINDOW_MIX_TILING_H

#include "adaptive_sliding_window_tiling.h"

namespace optiling {

class AdaptiveSlidingWindowMixTiling : public AdaptiveSlidingWindowTiling {
public:
    explicit AdaptiveSlidingWindowMixTiling(gert::TilingContext *context);
    AdaptiveSlidingWindowMixTiling(gert::TilingContext *context,
                                   DequantBmm::QuantBatchMatmulV3TilingDataParams *out);
    ~AdaptiveSlidingWindowMixTiling() override = default;
    ge::graphStatus DoOpTiling() override;

protected:
    bool IsCapable() override;
    bool CheckDtype() const override;
    bool CheckShape(const std::vector<gert::Shape *>& mandtoryShape, const gert::StorageShape* biasShape,
                    const gert::StorageShape* pertokenShape,
                    const std::vector<int64_t> &dimValueOfMKN) const override;
    bool AnalyseSlidingWinInfo() override;
    bool CalcBasicBlock() override;
    void CalL1Tiling() override;
    void CalL1TilingDepthAfullload(uint64_t leftL1Size);
    void CalL1TilingDepthNotfullload(uint64_t leftL1Size);
};

} // namespace optiling
#endif // ADAPTIVE_SLIDING_WINDOW_MIX_TILING_H
