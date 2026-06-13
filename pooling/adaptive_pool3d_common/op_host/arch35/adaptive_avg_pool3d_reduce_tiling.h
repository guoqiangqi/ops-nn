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
 * \file adaptive_avg_pool3d_reduce_tiling.h
 * \brief Tiling class for the adaptive_avg_pool3d reduce template.
 *        Applicable when output W dimension is 1 (NCDHW format only).
 *        Handles three sub-cases: REDUCE_W (wOut==1), REDUCE_HW (hOut==wOut==1),
 *        and REDUCE_DHW (dOut==hOut==wOut==1).
 */

#ifndef ADAPTIVE_AVG_POOL3D_REDUCE_TILING_H
#define ADAPTIVE_AVG_POOL3D_REDUCE_TILING_H

#include "register/op_def_registry.h"
#include "tiling/tiling_api.h"
#include "op_host/tiling_base.h"
#include "util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "adaptive_pool3d_tiling.h"
#include "../op_kernel/arch35/adaptive_pool3d_tiling_struct.h"

using namespace std;
using namespace AdaptivePool3DTiling;

namespace optiling {

struct ReduceTilingInfo {
    int64_t totalTask{0};    // total output elements
    int64_t reduceLen{0};    // contiguous elements to reduce per task
    int64_t blockFactor{0};  // tasks per main core
    int64_t blockTail{0};    // number of cores with blockFactor+1 tasks
    int64_t useCoreNum{0};   // actual cores used
    int64_t maxCount{0};     // max T-type elements loadable in UB at once
    int64_t dOut{0};         // effective output D (dIn or 1)
    int64_t hOut{0};         // effective output H (hIn or 1)
};

class AdaptiveAvgPool3dReduceTiling : public AdaptivePool3dBaseTiling {
public:
    explicit AdaptiveAvgPool3dReduceTiling(gert::TilingContext* context) : AdaptivePool3dBaseTiling(context) {}
    ~AdaptiveAvgPool3dReduceTiling() override {}

    bool IsCapable() override;
    ge::graphStatus DoOpTiling() override;
    ge::graphStatus PostTiling() override;
    uint64_t GetTilingKey() const override;

private:
    void CalBlockTiling();
    void SetTilingData();
    void PrintTilingData() const;

    ReduceTilingInfo reduceInfo_;
};

} // namespace optiling
#endif // ADAPTIVE_AVG_POOL3D_REDUCE_TILING_H