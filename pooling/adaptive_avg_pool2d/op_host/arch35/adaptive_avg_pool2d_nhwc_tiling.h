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
 * \file adaptive_avg_pool2d_nhwc_tiling.h
 * \brief
 */

#ifndef AIR_CXX_RUNTIME_V2_OP_IMPL_ADAPTIVE_AVG_POOL2D_NHWC_TILING_H_
#define AIR_CXX_RUNTIME_V2_OP_IMPL_ADAPTIVE_AVG_POOL2D_NHWC_TILING_H_

#include "register/op_def_registry.h"
#include "tiling/tiling_api.h"
#include "op_host/tiling_base.h"
#include "util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "adaptive_avg_pool2d_base_tiling.h"
#include "../../op_kernel/arch35/adaptive_avg_pool2d_struct.h"

using namespace std;
using namespace AdaptiveAvgPool2dOp;

namespace optiling {

struct AdaptiveAvgPool2dNhwcInfo {
    uint64_t dimC{0};
    uint64_t dimN{0};
    uint64_t cTileLength{0};
    uint64_t inH{0};
    uint64_t inW{0};
    uint64_t outH{0};
    uint64_t outW{0};
    uint64_t formerLength{0};
    uint64_t formerNum{0};
    uint64_t tailLength{0};
    uint64_t tailNum{0};
    uint64_t indexBufLen{0};
    uint64_t windowWNum{0};
    uint64_t maxWindowWLength{0};
    uint64_t inputTileNum{0};
    uint64_t atomicAddNum{0};
    uint64_t coreNums{0};
    int32_t modeKey{0};
};

class AdaptiveAvgPool2dNhwcTiling : public AdaptivePool2dBaseTiling {
public:
    explicit AdaptiveAvgPool2dNhwcTiling(gert::TilingContext* context) : AdaptivePool2dBaseTiling(context) {}

private:
    bool IsCapable() override;
    ge::graphStatus DoOpTiling() override;
    ge::graphStatus PostTiling() override;
    uint64_t GetTilingKey() const override;

    void ComputeCoreTilingStrategy();
    void ComputeUBTilingStrategy();
    void SetTilingData();
    void PrintTilingData() const;

    AdaptiveAvgPool2dNhwcInfo nhwcInfo_;
};

} // namespace optiling
#endif // AIR_CXX_RUNTIME_V2_OP_IMPL_ADAPTIVE_AVG_POOL2D_NHWC_TILING_H_