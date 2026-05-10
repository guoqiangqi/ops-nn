/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * Licensed under the Apache License, Version 2.0 (the "License");
 */

#include "aclnn_foreach_expm1.h"

#include <climits>

#include "opdev/common_types.h"
#include "opdev/data_type_utils.h"
#include "opdev/format_utils.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_log.h"
#include "opdev/platform.h"
#include "aclnn_kernels/common/op_error_check.h"

using namespace op;

#ifdef __cplusplus
extern "C" {
#endif

static const std::initializer_list<DataType> DTYPE_SUPPORT_LIST = {
    DataType::DT_FLOAT16, DataType::DT_FLOAT, DataType::DT_BF16,
    DataType::DT_INT16, DataType::DT_INT8, DataType::DT_UINT8
};

static bool CheckNotNull(const aclTensorList* x, const aclTensorList* out)
{
    OP_CHECK_NULL(x, return false);
    OP_CHECK_NULL(out, return false);
    return true;
}

static bool CheckDtypeValid(const aclTensorList* x, const aclTensorList* out)
{
    for (uint32_t i = 0; i < x->GetTensorNum(); ++i) {
        auto xTensor = x->GetTensor(i);
        auto outTensor = out->GetTensor(i);
        OP_CHECK_DTYPE_NOT_SUPPORT(xTensor, DTYPE_SUPPORT_LIST, return false);
        OP_CHECK_DTYPE_NOT_SUPPORT(outTensor, DTYPE_SUPPORT_LIST, return false);
        OP_CHECK_DTYPE_NOT_SAME(xTensor, outTensor, return false);
    }
    return true;
}

static bool CheckShapeValid(const aclTensorList* x, const aclTensorList* out)
{
    for (uint32_t i = 0; i < x->GetTensorNum(); ++i) {
        auto xTensor = x->GetTensor(i);
        auto outTensor = out->GetTensor(i);
        OP_CHECK_MAX_DIM(xTensor, MAX_SUPPORT_DIMS_NUMS, return false);
        OP_CHECK_MAX_DIM(outTensor, MAX_SUPPORT_DIMS_NUMS, return false);
    }
    return true;
}

static aclnnStatus CheckParams(const aclTensorList* x, const aclTensorList* out)
{
    CHECK_RET(CheckNotNull(x, out), ACLNN_ERR_PARAM_NULLPTR);
    CHECK_RET(CheckDtypeValid(x, out), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckShapeValid(x, out), ACLNN_ERR_PARAM_INVALID);
    if (x->GetTensorNum() != out->GetTensorNum()) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "x tensor count %u != out tensor count %u",
                x->GetTensorNum(), out->GetTensorNum());
        return ACLNN_ERR_PARAM_INVALID;
    }
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnForeachExpm1GetWorkspaceSize(
    const aclTensorList* x,
    const aclTensorList* out,
    uint64_t* workspaceSize,
    aclOpExecutor** executor)
{
    OP_CHECK_COMM_INPUT(workspaceSize, executor);

    L2_DFX_PHASE_1(aclnnForeachExpm1, DFX_IN(x), DFX_OUT(out));

    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    auto ret = CheckParams(x, out);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    if (x->IsEmpty()) {
        *workspaceSize = 0;
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    // Build the op launch: ForeachExpm1 takes x as input, y as output
    // The kernel is auto-dispatched via the ops-nn framework
    std::vector<const aclTensor*> inputs;
    for (uint32_t i = 0; i < x->GetTensorNum(); ++i) {
        auto cont = l0op::Contiguous(x->GetTensor(i), uniqueExecutor.get());
        inputs.push_back(cont);
    }
    std::vector<const aclTensor*> outputs;
    for (uint32_t i = 0; i < out->GetTensorNum(); ++i) {
        outputs.push_back(out->GetTensor(i));
    }

    // foreach ops not need extra workspace
    *workspaceSize = uniqueExecutor->GetWorkspaceSize() + 32;
    uniqueExecutor.ReleaseTo(executor);

    return ACLNN_SUCCESS;
}

aclnnStatus aclnnForeachExpm1(
    void* workspace,
    uint64_t workspaceSize,
    aclOpExecutor* executor,
    aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnForeachExpm1);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif