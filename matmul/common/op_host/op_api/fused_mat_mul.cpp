/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "fused_mat_mul.h"
#include "cube_util.h"

#include <string_view>

#include "opdev/make_op_executor.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "aclnn_kernels/common/op_error_check.h"

using namespace op;

namespace l0op {

OP_TYPE_REGISTER(FusedMatMul);
OP_TYPE_REGISTER(FusedBatchMatMul);

static const char* GetFusedMatMulProfilingName(const char* fusedOpType)
{
    struct ProfilingName {
        std::string_view opType;
        const char* name;
    };
    static constexpr ProfilingName profilingNames[] = {
        {"relu", "FusedMatMulCommon_relu"},
        {"add", "FusedMatMulCommon_add"},
        {"mul", "FusedMatMulCommon_mul"},
        {"16cast32", "FusedMatMulCommon_16cast32"},
        {"scale_add", "FusedMatMulWithScaleAddCommon"},
        {"sigmoid", "FusedMatMulCommon_sigmoid"},
        {"gelu_erf", "FusedMatMulCommon_gelu_erf"},
        {"gelu_tanh", "FusedMatMulCommon_gelu_tanh"},
    };
    if (fusedOpType != nullptr) {
        const std::string_view opType(fusedOpType);
        for (const auto& entry : profilingNames) {
            if (opType == entry.opType) {
                return entry.name;
            }
        }
    }
    return nullptr;
}

static const aclTensor* FusedMatMulCommon(const aclTensor* x1, const aclTensor* x2, const aclTensor* bias,
                                          const aclTensor* x3, op::DataType outputDtype, bool transposeX1,
                                          bool transposeX2, bool enableHf32, const char* fusedOpType,
                                          int64_t innerPrecise, float alpha, float beta, bool batched,
                                          aclOpExecutor* executor)
{
    L0_DFX(FusedMatMulCommon, x1, x2, bias, x3, transposeX1, transposeX2, enableHf32, fusedOpType, innerPrecise);
    if (const char* profilingName = GetFusedMatMulProfilingName(fusedOpType); profilingName != nullptr) {
        InitL0Context(profilingName, executor);
    }
    auto mm_out = executor->AllocTensor(outputDtype, Format::FORMAT_ND, Format::FORMAT_ND);
    OP_CHECK_NULL(mm_out, return nullptr);
    const auto inputs = OP_INPUT(x1, x2, bias, x3);
    const auto output = OP_OUTPUT(mm_out);
    const auto attrs = OP_ATTR(transposeX1, transposeX2, enableHf32, fusedOpType, innerPrecise, alpha, beta);
    const bool useBatchOp = batched && Ops::NN::IsNpuArch3510Series();
    auto ret = useBatchOp ? INFER_SHAPE(FusedBatchMatMul, inputs, output, attrs) :
                            INFER_SHAPE(FusedMatMul, inputs, output, attrs);
    if (ret != ACLNN_SUCCESS) {
        OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_INNER_INFERSHAPE_ERROR, "InferShape failed.");
        return nullptr;
    }
    uint32_t execMode = enableHf32 ? static_cast<uint32_t>(OpExecMode::OP_EXEC_MODE_HF32) : 0U;
    ret = useBatchOp ? ADD_TO_LAUNCHER_LIST_AICORE(FusedBatchMatMul, inputs, output, attrs, OP_MODE(execMode)) :
                       ADD_TO_LAUNCHER_LIST_AICORE(FusedMatMul, inputs, output, attrs, OP_MODE(execMode));
    OP_CHECK_ADD_TO_LAUNCHER_LIST_AICORE(ret != ACLNN_SUCCESS, return nullptr, "Add to launcher list aicore failed.");
    return mm_out;
}

const aclTensor* FusedMatMulNd(const aclTensor* x1, const aclTensor* x2, const aclTensor* bias, const aclTensor* x3,
                               bool transposeX1, bool transposeX2, bool enableHf32, const char* fusedOpType,
                               int64_t innerPrecise, aclOpExecutor* executor)
{
    L0_DFX(FusedMatMulNd);
    constexpr size_t matrixRank = 2;
    const bool batched = x1->GetViewShape().GetDimNum() > matrixRank || x2->GetViewShape().GetDimNum() > matrixRank;
    return FusedMatMulCommon(x1, x2, bias, x3, x1->GetDataType(), transposeX1, transposeX2, enableHf32, fusedOpType,
                             innerPrecise, 1.0F, 1.0F, batched, executor);
};

const aclTensor* FusedMatMul16Cast32(const aclTensor* x1, const aclTensor* x2, const aclTensor* bias,
                                     const aclTensor* x3, bool transposeX1, bool transposeX2, bool enableHf32,
                                     const char* fusedOpType, int64_t innerPrecise, aclOpExecutor* executor)
{
    L0_DFX(FusedMatMul16Cast32);
    // output dtype FP32
    return FusedMatMulCommon(x1, x2, bias, x3, DataType::DT_FLOAT, transposeX1, transposeX2, enableHf32, fusedOpType,
                             innerPrecise, 1.0F, 1.0F, false, executor);
};

const aclTensor* FusedMatMulWithScaleAddNd(const aclTensor* x1, const aclTensor* x2, const aclTensor* bias,
                                           const aclTensor* x3, float alpha, float beta, bool transposeX1,
                                           bool transposeX2, bool enableHf32, int64_t innerPrecise,
                                           aclOpExecutor* executor)
{
    L0_DFX(FusedMatMulWithScaleAddNd, x1, x2, bias, x3, alpha, beta, transposeX1, transposeX2, enableHf32,
           innerPrecise);
    return FusedMatMulCommon(x1, x2, bias, x3, x1->GetDataType(), transposeX1, transposeX2, enableHf32, "scale_add",
                             innerPrecise, alpha, beta, true, executor);
};
} // namespace l0op
