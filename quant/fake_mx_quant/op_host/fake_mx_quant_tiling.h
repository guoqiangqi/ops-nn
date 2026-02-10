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
 * \file fake_mx_quant_tiling.h
 * \brief
 */

#ifndef AIR_CXX_RUNTIME_V2_OP_IMPL_FAKE_MX_QUANT_H
#define AIR_CXX_RUNTIME_V2_OP_IMPL_FAKE_MX_QUANT_H

#include "op_host/tiling_base.h"
#include "../op_kernel/arch35/fake_mx_quant_tilingdata.h"
#include "op_host/tiling_util.h"
#include "register/op_impl_registry.h"
#include "op_host/tiling_templates_registry.h"

using namespace Ops::NN::Optiling;

namespace optiling {
struct FakeMxQuantCompileInfo {
    int64_t coreNum = 0;
    int64_t ubSize = 0;
};

struct FakeMxQuantTilingParam {
    int64_t tilingKey = 0;
    int64_t ubSize = 0;
    int64_t vfLen = 0;
    int64_t roundMode = 0;
    int64_t quantDataType = 0;
    int64_t scaleAlg = 0;
    float dstTypeMax = 0.0;
    float invDstTypeMax = 0.0;
    int64_t blockSize = 0;
    int64_t totalCoreNum = 0;
    int64_t usedCoreNum = 0;
    int64_t colTileNum = 0;
    int64_t rowTileNum = 0;
    int64_t rowNum = 1;
    int64_t colNum = 1;
    int64_t colNormalBlockNum = 0;
    int64_t colTailLen = 0;
    int64_t rowNormalBlockNum = 0;
    int64_t rowTailLen = 0;
    int64_t maxUbBlockNum = 0;
    int64_t workspaceSize = 0;
    int64_t rowBlockLoopNum = 0;
    int64_t colBlockLoopNum = 0;
};

enum class RoundModeList
{
    MODE_ROUND = 0,
    MODE_FLOOR = 1,
    MODE_CEIL = 2,
    MODE_TRUNC = 3,
    MODE_RINT = 4,
    MODE_HYBRID = 5,
    MODE_UNDEFINED = -1,
};
} // namespace optiling
#endif // AIR_CXX_RUNTIME_V2_OP_IMPL_FAKE_MX_QUANT_H