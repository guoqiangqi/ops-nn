/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file clamped_swiglu_grad_tiling.h
 * \brief ClampedSwigluGrad tiling header for Ascend950 (DAV_3510) architecture
 *
 * Uses IMPL_OP_OPTILING + TilingParse<CompileInfo> + ASCENDC_TPL_SEL_PARAM pattern,
 * following the maxpoolgrad tiling registration model.
 */
#ifndef OPS_BUILD_IN_OP_TILING_RUNTIME_CLAMPED_SWIGLU_GRAD_ARCH35_OPTILING
#define OPS_BUILD_IN_OP_TILING_RUNTIME_CLAMPED_SWIGLU_GRAD_ARCH35_OPTILING

#include "register/op_impl_registry.h"
#include "register/tilingdata_base.h"
#include "tiling/platform/platform_ascendc.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../../op_kernel/clamped_swiglu_grad_tiling_key.h"

using ClampedSwigluGradOps::ClampedSwigluGradTilingData;
using ClampedSwigluGradOps::TPL_REGBASE_KERNEL;
using ClampedSwigluGradOps::TPL_SIMT_KERNEL;

namespace optiling {

struct ClampedSwigluGradCompileInfo {
    uint64_t coreNum = 0;
    uint64_t ubSize = 0;
};

using Ops::Base::CeilDiv;
using Ops::Base::FloorAlign;
using Ops::Base::FloorDiv;

class ClampedSwigluGradArch35Tiling {
public:
    explicit ClampedSwigluGradArch35Tiling(gert::TilingContext* context) : tilingContext(context) {};
    ge::graphStatus RunTiling();

protected:
    ge::graphStatus GetPlatformInfo();
    ge::graphStatus CalcDtype();
    ge::graphStatus CheckShape();
    ge::graphStatus ParseOptionalInputs();
    ge::graphStatus ParseAttrs();
    ge::graphStatus CalcTilingStrategy();
    ge::graphStatus SetTilingData() const;

private:
    gert::TilingContext* tilingContext;
    ClampedSwigluGradTilingData* tiling = nullptr;
    ge::DataType gradOutputDtype = ge::DT_UNDEFINED;
    int64_t totalRows_ = 1; // T
    int64_t dim2H_ = 1;     // 2H
    int64_t H_ = 1;         // H
    int64_t isWeight_ = 0;
    int64_t isYOrigin_ = 0;
    int64_t isGroupIndex_ = 0;
    int64_t hasClamp_ = 0;
    float clampLimit_ = 0.0f;
    uint64_t dtypeKey_ = 0;
    int64_t coreNumAll_ = 0;
    uint64_t ubSize_ = 0;
    int64_t groupIndexG_ = 0;
    uint64_t schMode_ = TPL_REGBASE_KERNEL;
};

} // namespace optiling
#endif // OPS_BUILD_IN_OP_TILING_RUNTIME_CLAMPED_SWIGLU_GRAD_ARCH35_OPTILING