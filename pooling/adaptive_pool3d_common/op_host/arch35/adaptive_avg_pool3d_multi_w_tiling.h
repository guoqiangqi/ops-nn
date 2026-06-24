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
 * \file adaptive_avg_pool3d_multi_w_tiling.h
 * \brief Tiling for adaptive_avg_pool3d multi_w regbase kernel (MULTI_MODE_1).
 */

#ifndef ADAPTIVE_AVG_POOL3D_MULTI_W_TILING_H
#define ADAPTIVE_AVG_POOL3D_MULTI_W_TILING_H

#include "adaptive_avg_pool3d_para_tiling.h"

namespace optiling {

class AdaptiveAvgPool3dMultiWTiling : public AdaptivePool3dBaseTiling
{
public:
    explicit AdaptiveAvgPool3dMultiWTiling(gert::TilingContext* context) : AdaptivePool3dBaseTiling(context)
    {}
    ~AdaptiveAvgPool3dMultiWTiling() override
    {}
    bool IsCapable() override;
    ge::graphStatus DoOpTiling() override;
    uint64_t GetTilingKey() const override;
    ge::graphStatus PostTiling() override;

private:
    uint64_t CalOccupySize();
    void CalMaxUbSplitSize();
    void CalUbBlockFactor();
    void BinarySearch(uint64_t& initFactor);
    void SearchOuterSingle(uint64_t& initFactor);
    ge::graphStatus InitUbFactor();
    ge::graphStatus SearchUbFactor();
    ge::graphStatus SearchOuter();
    ge::graphStatus DoTilingForUbFactor();
    void SetTilingData();
    void PrintTilingData() const;
    ComputeInfo avgComptuteInfo_;
};

} // namespace optiling
#endif // ADAPTIVE_AVG_POOL3D_MULTI_W_TILING_H