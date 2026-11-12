/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file fused_mat_mul_common.h
 * \brief
 */
#pragma once
#include <algorithm>
#include <climits>
#include <cstdint>
#include <map>
#include <set>
#include "error_util.h"
#include "exe_graph/runtime/tiling_context.h"
#include "matmul/fused_mat_mul/op_kernel/arch35/fused_mat_mul_tilingkey.h"

namespace optiling {

constexpr size_t INPUT_X1_IDX = 0UL;
constexpr size_t INPUT_X2_IDX = 1UL;
constexpr size_t INPUT_BIAS_IDX = 2UL;
constexpr size_t INPUT_X3_IDX = 3UL;

constexpr size_t ATTR_TRANS_X1_IDX = 0UL;
constexpr size_t ATTR_TRANS_X2_IDX = 1UL;
constexpr size_t ATTR_ENABLE_HF32_IDX = 2UL;
constexpr size_t ATTR_OP_TYPE_IDX = 3UL;
constexpr size_t ATTR_INNER_PRECISE_IDX = 4UL;
constexpr size_t ATTR_ALPHA_IDX = 5UL;
constexpr size_t ATTR_BETA_IDX = 6UL;

constexpr size_t TRANS_MODE_BIT_WIDTH = 4UL;
constexpr size_t FUSED_MATMUL_MATMUL_DIM_NUM = 2UL;
constexpr size_t FUSED_MATMUL_BATCH_MATMUL_DIM_NUM = 3UL;
constexpr int64_t INNER_PRECISE_HIGH_PRECISION = 0L;
constexpr int64_t INNER_PRECISE_HIGH_PERFORMANCE = 1L;

// alpha/beta 默认值，来源为算子属性默认值（fused_mat_mul_def.cpp 中 Attr("alpha"/"beta").Float(1.0f)）。
// tiling 侧统一引用，避免属性默认值调整后判定与日志静默失配。
constexpr float DEFAULT_ALPHA = 1.0F;
constexpr float DEFAULT_BETA = 1.0F;

enum class FusedMatmulTrans : std::uint8_t {
    NO_TRANS = F_NO_TRANS,
    A_TRANS = F_A_TRANS,
    B_TRANS = F_B_TRANS,
    AB_TRANS = F_AB_TRANS
};

enum class FusedOpType : std::uint8_t {
    NONE = F_OPTYPE_NONE,
    ADD = F_OPTYPE_ADD,
    MUL = F_OPTYPE_MUL,
    GELU_ERF = F_OPTYPE_GELU_ERF,
    GELU_TANH = F_OPTYPE_GELU_TANH,
    RELU = F_OPTYPE_RELU,
    CAST32 = F_OPTYPE_16CAST32,
    QUANT = F_OPTYPE_QUANT,
    RELU_QUANT = F_OPTYPE_RELU_QUANT,
    SCALE_ADD = F_OPTYPE_SCALE_ADD,
    SIGMOID = F_OPTYPE_SIGMOID,
};

enum class FusedInnerPrecise : std::uint8_t {
    HIGH_PRECISION = F_INNER_PRECISE_HIGH_PRECISION,
    HIGH_PERFORMANCE = F_INNER_PRECISE_HIGH_PERFORMANCE,
};

const std::map<std::string, FusedOpType> FUSED_OP_TYPE_MAP = {{"", FusedOpType::NONE},
                                                              {"add", FusedOpType::ADD},
                                                              {"mul", FusedOpType::MUL},
                                                              {"gelu_erf", FusedOpType::GELU_ERF},
                                                              {"gelu_tanh", FusedOpType::GELU_TANH},
                                                              {"relu", FusedOpType::RELU},
                                                              {"16cast32", FusedOpType::CAST32},
                                                              {"quant", FusedOpType::QUANT},
                                                              {"relu_quant", FusedOpType::RELU_QUANT},
                                                              {"scale_add", FusedOpType::SCALE_ADD},
                                                              {"sigmoid", FusedOpType::SIGMOID}};

const std::set<std::string> FusedOpTypeSupportStreamK = {"relu", "16cast32", "add", "mul", "gelu_erf", "gelu_tanh"};

inline bool IsQuantOpType(const std::string& opType) { return opType == "quant" || opType == "relu_quant"; }

inline bool IsAddMulOpType(const std::string& opType) { return opType == "add" || opType == "mul"; }

inline bool IsGeluOpType(const std::string& opType) { return opType == "gelu_erf" || opType == "gelu_tanh"; }

// Bound the existing basic tile for one AIV: an FP32 accumulator and two FP32 scratch rows.
// The same conservative budget covers GELU, sigmoid and scale_add staging.
template <typename CompileInfo, typename Args, typename RunInfo>
inline bool Fit920xFusionTile(const CompileInfo& info, const Args& args, RunInfo& run, uint64_t batch)
{
    constexpr uint64_t align = 16UL;
    constexpr uint64_t maxBase = 128UL;
    run.baseM = std::min(run.baseM, maxBase);
    run.baseN = std::min(run.baseN, maxBase);
    run.stepM = 1;
    run.stepN = 1;
    auto fits = [&]() {
        const uint64_t accBytes = run.baseM * run.baseN * sizeof(float);
        return accBytes + 2UL * run.baseN * sizeof(float) <= info.ubSize && accBytes <= info.l0CSize;
    };
    while (!fits()) {
        if (run.baseM >= run.baseN && run.baseM > align) {
            run.baseM = std::max(align, (run.baseM / 2 / align) * align);
        } else if (run.baseN > align) {
            run.baseN = std::max(align, (run.baseN / 2 / align) * align);
        } else if (run.baseM > align) {
            run.baseM = std::max(align, (run.baseM / 2 / align) * align);
        } else {
            return false;
        }
    }
    const uint64_t mTiles = (args.mValue + run.baseM - 1) / run.baseM;
    const uint64_t nTiles = (args.nValue + run.baseN - 1) / run.baseN;
    run.usedCoreNum = std::min(info.aicNum, batch * mTiles * nTiles);
    run.singleCoreM = run.baseM;
    run.singleCoreN = run.baseN;
    run.mBaseTailSplitCnt = 1;
    run.nBaseTailSplitCnt = 1;
    run.tailInfo.mCnt = 1;
    run.tailInfo.nCnt = 1;
    run.tailInfo.mTailMain = 0;
    run.tailInfo.nTailMain = 0;
    run.dbL0C = run.baseM * run.baseN * sizeof(float) * 2UL <= info.l0CSize ? 2UL : 1UL;
    run.mixInfo.ubDB = 1;
    return run.usedCoreNum != 0;
}

inline bool IsBatchBroadcast(const gert::Shape& aShape, const gert::Shape& bShape)
{
    const size_t aDimNum = aShape.GetDimNum();
    const size_t bDimNum = bShape.GetDimNum();
    if (aDimNum != bDimNum) {
        return true;
    }
    for (size_t i = 0; i + 2UL < aDimNum; ++i) {
        if (aShape.GetDim(i) != bShape.GetDim(i)) {
            return true;
        }
    }
    return false;
}

// When x2 has no effective batch, all x1 batch axes can be merged into M.
inline bool CanReluMergeBatchAndMAxis(const gert::TilingContext* context)
{
    const auto* attrs = context->GetAttrs();
    if (attrs == nullptr || attrs->GetAttrPointer<char>(ATTR_OP_TYPE_IDX) == nullptr ||
        std::string(attrs->GetAttrPointer<char>(ATTR_OP_TYPE_IDX)) != "relu" ||
        attrs->GetAttrPointer<bool>(ATTR_TRANS_X1_IDX) == nullptr || *attrs->GetAttrPointer<bool>(ATTR_TRANS_X1_IDX)) {
        return false;
    }
    const auto& a = context->GetInputShape(INPUT_X1_IDX)->GetOriginShape();
    const auto& b = context->GetInputShape(INPUT_X2_IDX)->GetOriginShape();
    const size_t aDimNum = a.GetDimNum();
    const size_t bDimNum = b.GetDimNum();
    if (aDimNum <= FUSED_MATMUL_MATMUL_DIM_NUM || bDimNum < FUSED_MATMUL_MATMUL_DIM_NUM) {
        return false;
    }
    for (size_t i = 0; i + FUSED_MATMUL_MATMUL_DIM_NUM < bDimNum; ++i) {
        if (b.GetDim(i) != 1) {
            return false;
        }
    }

    const int64_t m = a.GetDim(aDimNum - FUSED_MATMUL_MATMUL_DIM_NUM);
    if (m <= 0) {
        return false;
    }
    uint64_t mergedM = static_cast<uint64_t>(m);
    const uint64_t maxMergedM = static_cast<uint64_t>(INT32_MAX);
    for (size_t i = 0; i + FUSED_MATMUL_MATMUL_DIM_NUM < aDimNum; ++i) {
        const int64_t batchDim = a.GetDim(i);
        if (batchDim <= 0 || static_cast<uint64_t>(batchDim) > maxMergedM / mergedM) {
            return false;
        }
        mergedM *= static_cast<uint64_t>(batchDim);
    }
    return true;
}

inline bool IsFusedMatMulBmmShape(const gert::TilingContext* context)
{
    if (context == nullptr || context->GetInputShape(INPUT_X1_IDX) == nullptr ||
        context->GetInputShape(INPUT_X2_IDX) == nullptr || context->GetOutputShape(0) == nullptr) {
        return false;
    }
    return context->GetInputShape(INPUT_X1_IDX)->GetOriginShape().GetDimNum() > FUSED_MATMUL_MATMUL_DIM_NUM ||
           context->GetInputShape(INPUT_X2_IDX)->GetOriginShape().GetDimNum() > FUSED_MATMUL_MATMUL_DIM_NUM ||
           context->GetOutputShape(0)->GetOriginShape().GetDimNum() > FUSED_MATMUL_MATMUL_DIM_NUM;
}

} // namespace optiling
