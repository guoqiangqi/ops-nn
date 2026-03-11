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
 * \file swiglu_mx_quant_tiling_arch35.h
 * \brief Tiling data structure and parameters for SwiGLU + MX quantization
 */

#ifndef QUANT_SWIGLU_MX_QUANT_TILING_ARCH35_H
#define QUANT_SWIGLU_MX_QUANT_TILING_ARCH35_H

#include <cstdint>
#include <vector>
#include <string>
#include <set>
#include "register/op_def_registry.h"
#include "register/tilingdata_base.h"
#include "op_host/tiling_base.h"
#include "tiling/tiling_api.h"
#include "util/math_util.h"
#include "../../op_kernel/arch35/swiglu_mx_quant_tiling_data.h"

namespace optiling {

// ==================== CompileInfo（编译时存储芯片信息）====================
struct SwigluMxQuantCompileInfo {
    int64_t totalCoreNum{0};    // 总核数
    int64_t ubSize{0};          // UB 大小
};

// ==================== 输入信息 ====================
struct SwigluMxQuantInputInfo {
    ge::DataType xDtype{ge::DT_UNDEFINED};
    int64_t inputDimX{0};
    int64_t inputDimY{0};
    int64_t outputDimX{0};
    int64_t groupIndexType{0};  // 0=不存在, 1=int32, 2=int64
    int64_t groupIndexNum{0};   // group_index 的第0维 shape，不存在时为 0
};

// ==================== 输出信息 ====================
struct SwigluMxQuantOutputInfo {
    ge::DataType yDtype{ge::DT_UNDEFINED};
    ge::DataType mxscaleDtype{ge::DT_UNDEFINED};
};

// ==================== 属性参数 ====================
struct SwigluMxQuantAttrParam {
    int64_t activateDim{-1};
    bool activateLeft{false};
    int64_t swigluMode{0};
    float clampLimit{7.0f};
    float gluAlpha{1.702f};
    float gluBias{1.0f};
    int64_t axis{-1};
    int64_t dstType{40};
    int64_t roundMode{4};       // MODE_RINT
    int64_t blockSize{32};
    int64_t scaleAlg{0};
    float maxDtypeValue{0.0f};
    int64_t groupMode{0};
    int64_t groupIndexType{0};  // 0=不存在, 1=int32, 2=int64
};

// ==================== Tiling 计算结果 ====================
struct SwigluMxQuantTilingResult {
    int64_t basicX{256};
    int64_t basicY{1};
    int64_t maxBasicNumUbDimX{0};
    int64_t maxBasicNumUbDimY{0};
    int64_t ubLoopPerRow{0};
    int64_t ubTailPerRow{0};
    int64_t isFullLoad{0};
    int64_t usedCoreNum{0};
    // Inter-core split
    int64_t frontCoreNum{0};
    int64_t frontCoreBasicNumDimY{0};
    int64_t frontCoreLoopTimes{0};
    int64_t frontCoreLastLoopBasicNum{0};
    int64_t tailCoreBasicNumDimY{0};
    int64_t tailCoreLoopTimes{0};
    int64_t tailCoreLastLoopBasicNum{0};
};

// ==================== Round Mode 枚举 ====================
enum class RoundModeList {
    MODE_RINT = 1,
    MODE_FLOOR = 2,
    MODE_CEIL = 3,
    MODE_ROUND = 4,
    MODE_TRUNC = 5,
    MODE_ODD = 6,
    MODE_HYPER = 7,
    MODE_UNDEFINED = -1,
};

// ==================== 模块函数声明 ====================

// Phase 1: 输入校验
static ge::graphStatus ValidateInput(
    const gert::TilingContext* context,
    SwigluMxQuantInputInfo& inputInfo);

// Phase 2: 属性解析
static ge::graphStatus ParseAttrs(
    const gert::TilingContext* context,
    SwigluMxQuantAttrParam& attrParam);

// Phase 3: 输出校验
static ge::graphStatus ValidateOutput(
    const gert::TilingContext* context,
    SwigluMxQuantOutputInfo& outputInfo);

// Phase 4: Tiling 计算
static ge::graphStatus CalculateTiling(
    const SwigluMxQuantCompileInfo& compileInfo,
    const SwigluMxQuantInputInfo& inputInfo,
    SwigluMxQuantTilingResult& result);

// Phase 5: 结果设置
static int64_t CalculateTilingKey(const SwigluMxQuantAttrParam& attrParam);

static void FillTilingData(
    const SwigluMxQuantAttrParam& attrParam,
    const SwigluMxQuantInputInfo& inputInfo,
    const SwigluMxQuantTilingResult& result,
    SwigluMxQuantTilingData& tilingData);

static void PrintTilingData(
    const gert::TilingContext* context,
    const SwigluMxQuantTilingData& tilingData);

// 辅助函数
static RoundModeList GetRoundModeEnum(const std::string& roundMode);

// ==================== 主函数声明 ====================
ge::graphStatus Tiling4SwigluMxQuant(gert::TilingContext* context);
ge::graphStatus TilingPrepare4SwigluMxQuant(gert::TilingParseContext* context);

} // namespace optiling
#endif // QUANT_SWIGLU_MX_QUANT_TILING_ARCH35_H