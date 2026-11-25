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
 * \file aclnn_dynamic_gru_v2_hidden_v2.cpp
 * \brief aclnn implementation of DynamicGRUV2HiddenV2.
 */

#include "aclnn_dynamic_gru_v2_hidden_v2.h"
#include "dynamic_gru_v2_hidden_v2.h"

#include <cstring>

#include "aclnn_kernels/common/op_error_check.h"
#include "aclnn_kernels/contiguous.h"
#include "opdev/common_types.h"
#include "opdev/data_type_utils.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/platform.h"

using namespace op;

namespace {
constexpr int64_t GATE_NUM = 3;
constexpr int64_t XW_DIMS = 3;
constexpr int64_t W_DIMS = 2;
constexpr int64_t OUT_DIMS = 3;
const std::initializer_list<DataType> OUTPUT_DTYPES = {DataType::DT_FLOAT, DataType::DT_FLOAT16};
const std::initializer_list<DataType> SEQ_DTYPES = {DataType::DT_INT32, DataType::DT_FLOAT16};

static bool CheckDType(const aclTensor* xw, const aclTensor* wh, const aclTensor* bias, const aclTensor* seq,
                       const aclTensor* initH, const aclTensor* y, const aclTensor* oh, const aclTensor* upd,
                       const aclTensor* rst, const aclTensor* nw, const aclTensor* hn)
{
    OP_CHECK_DTYPE_NOT_MATCH(xw, DataType::DT_FLOAT, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(wh, OUTPUT_DTYPES, return false);
    auto computeType = wh->GetDataType();
    OP_CHECK_DTYPE_NOT_MATCH(y, computeType, return false);
    OP_CHECK_DTYPE_NOT_MATCH(oh, computeType, return false);
    OP_CHECK_DTYPE_NOT_MATCH(upd, computeType, return false);
    OP_CHECK_DTYPE_NOT_MATCH(rst, computeType, return false);
    OP_CHECK_DTYPE_NOT_MATCH(nw, computeType, return false);
    OP_CHECK_DTYPE_NOT_MATCH(hn, computeType, return false);
    if (bias != nullptr) {
        OP_CHECK_DTYPE_NOT_MATCH(bias, computeType, return false);
    }
    if (initH != nullptr) {
        OP_CHECK_DTYPE_NOT_MATCH(initH, computeType, return false);
    }
    if (seq != nullptr) {
        // seq_length 的 dtype 与计算 dtype 相互独立；op def 已声明 4 种组合：
        // FLOAT32/FLOAT16 计算 × INT32 长度表/FLOAT16 逐元素掩码。
        OP_CHECK_DTYPE_NOT_SUPPORT(seq, SEQ_DTYPES, return false);
    }
    return true;
}

static bool CheckShape(const aclTensor* xw, const aclTensor* wh, const aclTensor* bias, const aclTensor* initH,
                       const aclTensor* y, const aclTensor* oh, const aclTensor* upd, const aclTensor* rst,
                       const aclTensor* nw, const aclTensor* hn)
{
    OP_CHECK_WRONG_DIMENSION(xw, XW_DIMS, return false);
    OP_CHECK_WRONG_DIMENSION(wh, W_DIMS, return false);
    auto xwShape = xw->GetViewShape();
    int64_t t = xwShape.GetDim(0);
    int64_t b = xwShape.GetDim(1);
    int64_t h3 = xwShape.GetDim(2);
    if (h3 % GATE_NUM != 0) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "x_weight_input last dim %ld must be 3*H.", h3);
        return false;
    }
    int64_t h = h3 / GATE_NUM;
    op::Shape expW = {h, h3};
    OP_CHECK_SHAPE_NOT_EQUAL_WITH_EXPECTED_SIZE(wh, expW, return false);
    op::Shape expOut = {t, b, h};
    OP_CHECK_SHAPE_NOT_EQUAL_WITH_EXPECTED_SIZE(y, expOut, return false);
    OP_CHECK_SHAPE_NOT_EQUAL_WITH_EXPECTED_SIZE(oh, expOut, return false);
    OP_CHECK_SHAPE_NOT_EQUAL_WITH_EXPECTED_SIZE(upd, expOut, return false);
    OP_CHECK_SHAPE_NOT_EQUAL_WITH_EXPECTED_SIZE(rst, expOut, return false);
    OP_CHECK_SHAPE_NOT_EQUAL_WITH_EXPECTED_SIZE(nw, expOut, return false);
    OP_CHECK_SHAPE_NOT_EQUAL_WITH_EXPECTED_SIZE(hn, expOut, return false);
    if (bias != nullptr) {
        op::Shape expBias = {h3};
        OP_CHECK_SHAPE_NOT_EQUAL_WITH_EXPECTED_SIZE(bias, expBias, return false);
    }
    if (initH != nullptr) {
        auto initShape = initH->GetViewShape();
        int64_t dimNum = static_cast<int64_t>(initShape.GetDimNum());
        if (dimNum == 3) {
            op::Shape expInit = {1, b, h};
            OP_CHECK_SHAPE_NOT_EQUAL_WITH_EXPECTED_SIZE(initH, expInit, return false);
        } else if (dimNum == 2) {
            op::Shape expInit = {b, h};
            OP_CHECK_SHAPE_NOT_EQUAL_WITH_EXPECTED_SIZE(initH, expInit, return false);
        } else {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "init_h must be 3D [1,B,H] or 2D [B,H].");
            return false;
        }
    }
    return true;
}

static bool CheckAttrs(const char* direction, int64_t cellDepth, double keepProb, double cellClip, int64_t numProj,
                       bool timeMajor, const char* activation, const char* gateOrder, bool resetAfter)
{
    if (std::strcmp(direction, "UNIDIRECTIONAL") != 0 && std::strcmp(direction, "REDIRECTIONAL") != 0) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                "direction=%s unsupported; only UNIDIRECTIONAL/REDIRECTIONAL are supported, BIDIRECTIONAL must be "
                "split into two invocations.",
                direction);
        return false;
    }
    if (cellDepth != 1) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "cell_depth must be 1, got %ld.", cellDepth);
        return false;
    }
    if (keepProb != 1.0) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "keep_prob must be 1.0.");
        return false;
    }
    if (cellClip != -1.0) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "cell_clip must be -1.0.");
        return false;
    }
    if (numProj != 0) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "num_proj must be 0.");
        return false;
    }
    if (!timeMajor) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "time_major must be true.");
        return false;
    }
    if (std::strcmp(activation, "tanh") != 0) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "activation only supports tanh.");
        return false;
    }
    if (std::strcmp(gateOrder, "zrh") != 0 && std::strcmp(gateOrder, "rzh") != 0) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "gate_order only supports zrh/rzh.");
        return false;
    }
    if (!resetAfter) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "reset_after must be true.");
        return false;
    }
    return true;
}

static bool CheckPlatform()
{
    auto soc = GetCurrentPlatformInfo().GetSocVersion();
    if (soc != SocVersion::ASCEND910B && soc != SocVersion::ASCEND910_93) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                "DynamicGRUV2HiddenV2 AscendC implementation only supports Ascend910B/Ascend910_93.");
        return false;
    }
    return true;
}
} // namespace

#ifdef __cplusplus
extern "C" {
#endif

aclnnStatus aclnnDynamicGRUV2HiddenV2GetWorkspaceSize(
    const aclTensor* xWeightInput, const aclTensor* weightHidden, const aclTensor* biasHiddenOptional,
    const aclTensor* seqLengthOptional, const aclTensor* initHOptional, const char* direction, int64_t cellDepth,
    double keepProb, double cellClip, int64_t numProj, bool timeMajor, const char* activation, const char* gateOrder,
    bool resetAfter, bool isTraining, aclTensor* yOut, aclTensor* outputHOut, aclTensor* updateOut, aclTensor* resetOut,
    aclTensor* newOut, aclTensor* hiddenNewOut, uint64_t* workspaceSize, aclOpExecutor** executor)
{
    OP_CHECK_COMM_INPUT(workspaceSize, executor);
    L2_DFX_PHASE_1(aclnnDynamicGRUV2HiddenV2,
                   DFX_IN(xWeightInput, weightHidden, biasHiddenOptional, seqLengthOptional, initHOptional, direction,
                          cellDepth, keepProb, cellClip, numProj, timeMajor, activation, gateOrder, resetAfter,
                          isTraining),
                   DFX_OUT(yOut, outputHOut, updateOut, resetOut, newOut, hiddenNewOut));

    auto uniqueExecutor = CREATE_EXECUTOR();
    OP_CHECK_NULL(yOut, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(outputHOut, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(updateOut, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(resetOut, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(newOut, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(hiddenNewOut, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(xWeightInput, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(weightHidden, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(direction, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(activation, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(gateOrder, return ACLNN_ERR_PARAM_NULLPTR);

    CHECK_RET(CheckPlatform(), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckAttrs(direction, cellDepth, keepProb, cellClip, numProj, timeMajor, activation, gateOrder,
                         resetAfter),
              ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckDType(xWeightInput, weightHidden, biasHiddenOptional, seqLengthOptional, initHOptional, yOut,
                         outputHOut, updateOut, resetOut, newOut, hiddenNewOut),
              ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckShape(xWeightInput, weightHidden, biasHiddenOptional, initHOptional, yOut, outputHOut, updateOut,
                         resetOut, newOut, hiddenNewOut),
              ACLNN_ERR_PARAM_INVALID);

    auto xw = l0op::Contiguous(xWeightInput, uniqueExecutor.get());
    OP_CHECK_NULL(xw, return ACLNN_ERR_INNER_NULLPTR);
    auto wh = l0op::Contiguous(weightHidden, uniqueExecutor.get());
    OP_CHECK_NULL(wh, return ACLNN_ERR_INNER_NULLPTR);
    const aclTensor* bias = nullptr;
    if (biasHiddenOptional != nullptr) {
        bias = l0op::Contiguous(biasHiddenOptional, uniqueExecutor.get());
        OP_CHECK_NULL(bias, return ACLNN_ERR_INNER_NULLPTR);
    }
    const aclTensor* seq = nullptr;
    if (seqLengthOptional != nullptr) {
        seq = l0op::Contiguous(seqLengthOptional, uniqueExecutor.get());
        OP_CHECK_NULL(seq, return ACLNN_ERR_INNER_NULLPTR);
    }
    const aclTensor* initH = nullptr;
    if (initHOptional != nullptr) {
        initH = l0op::Contiguous(initHOptional, uniqueExecutor.get());
        OP_CHECK_NULL(initH, return ACLNN_ERR_INNER_NULLPTR);
    }

    auto outs = l0op::DynamicGruV2HiddenV2(xw, wh, bias, seq, initH, direction, cellDepth, keepProb, cellClip, numProj,
                                         timeMajor, activation, gateOrder, resetAfter, isTraining, yOut, outputHOut,
                                         updateOut, resetOut, newOut, hiddenNewOut, uniqueExecutor.get());
    OP_CHECK(std::get<0>(outs) != nullptr,
             OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_INNER_NULLPTR,
                                    "l0op::DynamicGruV2HiddenV2 failed; propagate the lower-layer first error."),
             return ACLNN_ERR_INNER_NULLPTR);

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnDynamicGRUV2HiddenV2(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                    aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnDynamicGRUV2HiddenV2);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
