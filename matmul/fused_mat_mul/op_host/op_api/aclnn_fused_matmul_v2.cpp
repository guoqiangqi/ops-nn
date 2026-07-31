/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 */

#include "aclnn_fused_matmul_v2.h"

#include <cstring>

#include "aclnn_kernels/contiguous.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "matmul/common/op_host/op_api/cube_util.h"
#include "matmul/common/op_host/op_api/fusedmatmul.h"
#include "opdev/data_type_utils.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_log.h"

using namespace op;
using namespace Ops::NN;

#ifdef __cplusplus
extern "C" {
#endif

namespace {
constexpr size_t BMM_RANK = 3;
constexpr char FUSED_MATMUL_V2_OP_TYPE[] = "fused_matmul_v2";

bool CheckOptionalScalar(const aclScalar* scalar, const char* name)
{
    if (scalar != nullptr && !CanCast(scalar->GetDataType(), DataType::DT_FLOAT)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "%s must be convertible to float32.", name);
        return false;
    }
    return true;
}

bool CheckTensorContract(const aclTensor* x1, const aclTensor* x2, const aclTensor* x3, const aclTensor* y)
{
    OP_CHECK_NULL(x1, return false);
    OP_CHECK_NULL(x2, return false);
    OP_CHECK_NULL(x3, return false);
    OP_CHECK_NULL(y, return false);

    const std::initializer_list<DataType> supportedTypes = {DataType::DT_BF16};
    OP_CHECK_DTYPE_NOT_SUPPORT(x1, supportedTypes, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(x2, supportedTypes, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(x3, supportedTypes, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(y, supportedTypes, return false);
    if (x1->GetStorageFormat() != Format::FORMAT_ND || x2->GetStorageFormat() != Format::FORMAT_ND ||
        x3->GetStorageFormat() != Format::FORMAT_ND || y->GetStorageFormat() != Format::FORMAT_ND) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "aclnnFusedMatmulV2 only supports ND tensors.");
        return false;
    }

    const Shape& x1Shape = x1->GetViewShape();
    const Shape& x2Shape = x2->GetViewShape();
    const Shape& x3Shape = x3->GetViewShape();
    const Shape& yShape = y->GetViewShape();
    if (x1Shape.GetDimNum() != BMM_RANK || x2Shape.GetDimNum() != BMM_RANK ||
        x3Shape.GetDimNum() != BMM_RANK || yShape.GetDimNum() != BMM_RANK) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "x1, x2, x3 and y must be rank 3.");
        return false;
    }
    if (x1Shape[0] != x2Shape[0] || x1Shape[2] != x2Shape[1] || x3Shape[0] != x1Shape[0] ||
        x3Shape[1] != x1Shape[1] || x3Shape[2] != x2Shape[2] || yShape[0] != x1Shape[0] ||
        yShape[1] != x1Shape[1] || yShape[2] != x2Shape[2]) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                "expected x1[B,M,K] @ x2[B,K,N] with x3 and y shaped [B,M,N].");
        return false;
    }
    return true;
}

bool CheckControlParams(const aclTensor* bias, const char* fusedOpType, int8_t cubeMathType, DataType inputType)
{
    if (bias != nullptr) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "bias must be null for aclnnFusedMatmulV2.");
        return false;
    }
    if (fusedOpType == nullptr || std::strcmp(fusedOpType, FUSED_MATMUL_V2_OP_TYPE) != 0) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "fusedOpType must be fused_matmul_v2 for aclnnFusedMatmulV2.");
        return false;
    }
    return CheckCubeMathTypeForMm(inputType, cubeMathType);
}

const aclTensor* ConvertScalarOrDefault(const aclScalar* scalar, aclOpExecutor* executor)
{
    const aclScalar* scalarOrDefault = scalar;
    if (scalarOrDefault == nullptr) {
        scalarOrDefault = executor->AllocScalar(1.0F);
    }
    return scalarOrDefault == nullptr ? nullptr : executor->ConvertToTensor(scalarOrDefault, DataType::DT_FLOAT);
}
} // namespace

aclnnStatus aclnnFusedMatmulV2GetWorkspaceSize(
    const aclTensor* x1, const aclTensor* x2, const aclTensor* bias, const aclTensor* x3,
    const aclScalar* alphaOptional, const aclScalar* betaOptional, const char* fusedOpType, int8_t cubeMathType,
    const aclTensor* y, uint64_t* workspaceSize, aclOpExecutor** executor)
{
    L2_DFX_PHASE_1(aclnnFusedMatmulV2,
                   DFX_IN(x1, x2, bias, x3, alphaOptional, betaOptional, fusedOpType, cubeMathType), DFX_OUT(y));
    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);
    OP_CHECK_COMM_INPUT(workspaceSize, executor);
    CHECK_RET(CheckTensorContract(x1, x2, x3, y), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckControlParams(bias, fusedOpType, cubeMathType, x1->GetDataType()), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckOptionalScalar(alphaOptional, "alphaOptional"), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckOptionalScalar(betaOptional, "betaOptional"), ACLNN_ERR_PARAM_INVALID);

    const aclTensor* alphaTensor = ConvertScalarOrDefault(alphaOptional, uniqueExecutor.get());
    CHECK_RET(alphaTensor != nullptr, ACLNN_ERR_INNER_NULLPTR);
    const aclTensor* betaTensor = ConvertScalarOrDefault(betaOptional, uniqueExecutor.get());
    CHECK_RET(betaTensor != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // The custom kernel consumes contiguous row-major GM tensors. Keep view
    // handling in the ACLNN graph, where it can be represented explicitly.
    const aclTensor* contiguousX1 = l0op::Contiguous(x1, uniqueExecutor.get());
    CHECK_RET(contiguousX1 != nullptr, ACLNN_ERR_INNER_NULLPTR);
    const aclTensor* contiguousX2 = l0op::Contiguous(x2, uniqueExecutor.get());
    CHECK_RET(contiguousX2 != nullptr, ACLNN_ERR_INNER_NULLPTR);
    const aclTensor* contiguousX3 = l0op::Contiguous(x3, uniqueExecutor.get());
    CHECK_RET(contiguousX3 != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto* kernelOutput = uniqueExecutor->AllocTensor(y->GetViewShape(), y->GetDataType(), Format::FORMAT_ND);
    CHECK_RET(kernelOutput != nullptr, ACLNN_ERR_INNER_NULLPTR);
    const aclTensor* result = l0op::FusedMatMulV2(
        contiguousX1, contiguousX2, bias, contiguousX3, alphaTensor, betaTensor, fusedOpType, kernelOutput,
        uniqueExecutor.get());
    CHECK_RET(result != nullptr, ACLNN_ERR_INNER_NULLPTR);
    CHECK_RET(l0op::ViewCopy(result, y, uniqueExecutor.get()) != nullptr, ACLNN_ERR_INNER_NULLPTR);
    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnFusedMatmulV2(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnFusedMatmulV2);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
