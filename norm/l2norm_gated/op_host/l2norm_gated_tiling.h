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
 * \file l2norm_gated_tiling.h
 * \brief Tiling class declaration for l2norm_gated.
 */
#ifndef __OP_HOST_L2NORM_GATED_TILING_H__
#define __OP_HOST_L2NORM_GATED_TILING_H__

#include <tiling/tiling_api.h>
#include "register/tilingdata_base.h"
#include "op_host/tiling_base.h"
#include "error_util.h"
#include "../op_kernel/l2norm_gated_tiling_data.h"

namespace optiling {

struct L2normGatedCompileInfo {
    uint64_t aivNum{0UL};
    uint64_t ubSize{0UL};
};

struct L2normGatedInfo {
    int64_t usedCoreNum = 0;
    const char *opName = "L2normGated";
};

class L2normGatedTiling : public Ops::NN::Optiling::TilingBaseClass {
public:
    explicit L2normGatedTiling(gert::TilingContext *context)
        : Ops::NN::Optiling::TilingBaseClass(context)
    {
        InitCompileInfo();
    }
    ~L2normGatedTiling() override = default;

protected:
    bool IsCapable() override { return true; }
    ge::graphStatus GetPlatformInfo() override;
    ge::graphStatus GetShapeAttrsInfo() override;
    ge::graphStatus DoOpTiling() override;
    ge::graphStatus DoLibApiTiling() override { return ge::GRAPH_SUCCESS; }
    // Inline: runtime library (libcust_opmaster_rt2.0.so) does not link tiling.cpp
    // when BUILD_OPEN_PROJECT=ON, so GetTilingKey must be inline in the header.
    uint64_t GetTilingKey() const override
    {
        constexpr uint64_t TILING_KEY_DEFAULT = 0;
        constexpr uint64_t TILING_KEY_SMALL_M = 1;
        // Branch A specialized config: pre-gate + RMS + hasZ + no-bias
        bool branchACompatible = (tilingData_.normBeforeGate == 0) &&
                                 (tilingData_.isRmsNorm != 0) &&
                                 (tilingData_.hasZ != 0) &&
                                 (tilingData_.hasBias == 0);
        if (branchACompatible && tilingData_.M <= 4096) {
            return TILING_KEY_SMALL_M;
        }
        return TILING_KEY_DEFAULT;
    }
    ge::graphStatus GetWorkspaceSize() override;
    ge::graphStatus PostTiling() override;

protected:
    void InitCompileInfo();
    ge::graphStatus CheckContext();
    ge::graphStatus AnalyzeShapesAndAttrs();

    L2normGatedCompileInfo compileInfo_;
    L2normGated::L2normGatedTilingData tilingData_;
    L2normGatedInfo inputParams_;
    int64_t workspaceSize_ = 0;
};

}  // namespace optiling
#endif  // __OP_HOST_L2NORM_GATED_TILING_H__
