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
 * \file in_training_update_v2_tiling.h
 * \brief INTrainingUpdateV2 Host Tiling 公共声明。
 *        TilingFunc 采用直接注册（celu / bn3_d 模式）；本文件仅承载常量、CompileInfo
 *        与内部纯算法结构，契约校验/合轴/路由/切分实现见 in_training_update_v2_tiling.cpp。
 */

#ifndef IN_TRAINING_UPDATE_V2_TILING_H
#define IN_TRAINING_UPDATE_V2_TILING_H

#include <cstdint>
#include "graph/types.h"
#include "graph/utils/type_utils.h"
#include "register/op_def_registry.h"
#include "register/tilingdata_base.h"
#include "log/log.h"
#include "register/op_impl_registry.h"
#include "util/math_util.h"
#include "tiling/platform/platform_ascendc.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/arch35/in_training_update_v2_tiling_data.h"
#include "../op_kernel/arch35/in_training_update_v2_tiling_key.h"

namespace optiling {

// 输入/输出声明序索引（与 canndev REG_OP 一致）
constexpr uint32_t ITUV2_IDX_X = 0;
constexpr uint32_t ITUV2_IDX_SUM = 1;
constexpr uint32_t ITUV2_IDX_SQUARE_SUM = 2;
constexpr uint32_t ITUV2_IDX_GAMMA = 3;
constexpr uint32_t ITUV2_IDX_BETA = 4;
constexpr uint32_t ITUV2_IDX_MEAN = 5;
constexpr uint32_t ITUV2_IDX_VARIANCE = 6;
constexpr uint32_t ITUV2_IDX_Y = 0;
constexpr uint32_t ITUV2_IDX_BATCH_MEAN = 1;
constexpr uint32_t ITUV2_IDX_BATCH_VARIANCE = 2;

// 输入位编码说明：activeInputMask / scalarFlag / axisFlags 的位 i 直接以 1U << i 表达
// （见 tiling.cpp 与 kernel 侧使用点），不再单列常量。

// UB 预算常量（DC-18）：总 253952B，固定 reserve 4096B，workspace 0
constexpr uint64_t ITUV2_UB_RESERVE_BYTES = 4096;
constexpr uint64_t ITUV2_WORKSPACE_BYTES = 0;
// 已验证平台基线（DC-08，注释性记录）：GetVRegSize=256 / GetSectorCacheLineSize=128 /
// GetNddmaDcacheSize=8192（ascend950 实测）；推导逻辑直接使用运行时查询值，不与该基线强绑定。

struct INTrainingUpdateV2CompileInfo {
    uint64_t coreNum; // 可用 AIV 核数
    uint64_t ubSize;  // UB 容量（bytes）
};

// 合轴/路由中间结果（Host 内部，随后写入 TilingData）
struct Ituv2MergedInfo {
    uint32_t shapeLen = 0; // 合轴后有效轴数
    uint64_t outputDims[5] = {1, 1, 1, 1, 1};
    uint64_t outputStrides[5] = {0, 0, 0, 0, 0};
    uint64_t inputDims[7][5] = {{0}};
    uint64_t inputStrides[7][5] = {{0}}; // 广播轴源 stride=0
    uint32_t axisFlags[5] = {0};         // 左补维后逐轴 flag（合轴前，trace 用）
};

// UB 切分中间结果
struct Ituv2Split {
    uint64_t ubSplitAxis = 0;
    uint64_t curProduct = 1;
    uint64_t ubFormer = 0;
    uint64_t ubOuter = 0;
    uint64_t ubTail = 0;
    uint64_t fusedProduct = 0; // y 任务展平任务数（OneDim 为 ubOuter）
};

} // namespace optiling
#endif // IN_TRAINING_UPDATE_V2_TILING_H
