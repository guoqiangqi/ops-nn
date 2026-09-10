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
 * \file cla_gate_backward_tiling_arch35.h
 * \brief Host-side tiling declarations for ClaGateBackward (arch35 / Ascend950)
 */

#ifndef CLA_GATE_BACKWARD_TILING_ARCH35_H
#define CLA_GATE_BACKWARD_TILING_ARCH35_H

#include <cstdint>
#include <vector>
#include <string>
#include <set>
#include "register/op_def_registry.h"
#include "tiling/tiling_api.h"
#include "util/math_util.h"
#include "op_host/tiling_base.h"
#include "op_host/tiling_util.h"
#include "register/op_impl_registry.h"
#include "op_host/tiling_templates_registry.h"
#include "../../op_kernel/arch35/cla_gate_backward_tiling_data.h"

namespace optiling {

struct ClaGateBackwardCompileInfo {
    int64_t coreNum = 0;
    int64_t ubSize = 0;
};

// 兼容历史 UT 命名。
using ClaGateBackwardCompileInfoArch35 = ClaGateBackwardCompileInfo;

struct ClaGateBackwardTilingParam {
    int64_t totalCoreNum{0};
    int64_t usedCoreNum{0};
    int64_t ubSize{0};
    int64_t headNum{0};
    int64_t headDim{0};
    int64_t totalHeads{0};
    int64_t baseCoreHeads{0};
    int64_t extraCoreCount{0};
    int64_t tile{0};
    int64_t batch{0};
    int64_t copyRatio{0};
    int64_t reduceTmpSize{0};
    int64_t workspaceSize{0};
    int64_t dtypeSize{2};
};

ge::graphStatus TilingForClaGateBackward(gert::TilingContext* context);
ge::graphStatus TilingPrepareForClaGateBackward(gert::TilingParseContext* context);

} // namespace optiling

#endif // CLA_GATE_BACKWARD_TILING_ARCH35_H
