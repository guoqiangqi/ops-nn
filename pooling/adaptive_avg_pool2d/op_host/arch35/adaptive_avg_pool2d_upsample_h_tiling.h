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
 * \file adaptive_avg_pool2d_upsample_h_tiling.h
 * \brief
 */

#ifndef ADAPTIVE_AVG_POOL2D_UPSAMPLE_H_TILING_H
#define ADAPTIVE_AVG_POOL2D_UPSAMPLE_H_TILING_H

#include <functional>
#include "adaptive_avg_pool2d_base_tiling.h"
#include "../../op_kernel/arch35/adaptive_avg_pool2d_struct.h"

namespace optiling {

class AdaptiveAvgPool2dUpsampleHTiling : public AdaptivePool2dBaseTiling {
public:
    explicit AdaptiveAvgPool2dUpsampleHTiling(gert::TilingContext* context) : AdaptivePool2dBaseTiling(context) {}
    ~AdaptiveAvgPool2dUpsampleHTiling() override {}
    bool IsCapable() override;
    ge::graphStatus DoOpTiling() override;
    uint64_t GetTilingKey() const override;
    ge::graphStatus PostTiling() override;

private:
    bool IsMeetUbSize();
    void CalUbSplitSize();
    ge::graphStatus SetTilingData();
    void PrintTilingData() const;
    uint64_t EstimateDmaBatches(uint64_t hoFactor, uint64_t hiFactor, bool canReuse) const;
    void TryInputReuse(CommonComputeInfo& ci, std::function<bool()> meetUb);
    CommonComputeInfo computeInfo_;
};

} // namespace optiling
#endif // ADAPTIVE_AVG_POOL2D_UPSAMPLE_H_TILING_H
