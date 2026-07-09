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

#include "register/op_def_registry.h"
#include "tiling/tiling_api.h"
#include "op_host/tiling_base.h"
#include "util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "adaptive_avg_pool2d_base_tiling.h"
#include "../../op_kernel/arch35/adaptive_avg_pool2d_struct.h"

namespace optiling {
using Ops::NN::Optiling::TilingBaseClass;
using namespace std;
using namespace AdaptiveAvgPool2dOp;

class AdaptiveAvgPool2dUpsampleHTiling : public AdaptivePool2dBaseTiling
{
public:
    explicit AdaptiveAvgPool2dUpsampleHTiling(gert::TilingContext* context) : AdaptivePool2dBaseTiling(context)
    {}
    ~AdaptiveAvgPool2dUpsampleHTiling() override
    {}
    bool IsCapable() override;
    ge::graphStatus DoOpTiling() override;
    uint64_t GetTilingKey() const override;
    ge::graphStatus PostTiling() override;

private:
    bool IsMeetUbSize();
    void CalUbSplitSize();
    ge::graphStatus SetTilingData();
    void PrintTilingData() const;
    CommonComputeInfo computeInfo_;
};

} // namespace optiling
#endif // ADAPTIVE_AVG_POOL2D_UPSAMPLE_H_TILING_H