/**
 * Copyright (c) 2026 linfengxu.
 * Licensed under CANN Open Software License Agreement Version 2.0.
 * See LICENSE in the repository root for terms and disclaimers.
 */
#include "aclnn_max_pool2d_with_mask_backward.h"
#include "../max_pool2d_with_mask_backward_geometry.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "aclnn_kernels/contiguous.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
using namespace op;
namespace l0op {
OP_TYPE_REGISTER(MaxPool2dWithMaskBackward);
static aclnnStatus Launch(const aclTensor* gradOutput, const aclTensor* self, const aclTensor* indices,
    const aclIntArray* kernelSize, const aclIntArray* stride, const aclIntArray* padding,
    const aclIntArray* dilation, bool ceilMode, aclTensor* gradInput, aclOpExecutor* executor)
{
    return ADD_TO_LAUNCHER_LIST_AICORE(MaxPool2dWithMaskBackward, OP_INPUT(gradOutput, self, indices),
        OP_OUTPUT(gradInput), OP_ATTR(kernelSize, stride, padding, dilation, ceilMode));
}
}
namespace {
bool ReadPair(const aclIntArray* a, int64_t* v, const int64_t* fallback = nullptr)
{
    if (a->Size() == 0 && fallback) { v[0] = fallback[0]; v[1] = fallback[1]; return true; }
    if (a->Size() != 1 && a->Size() != 2) return false;
    v[0] = (*a)[0]; v[1] = (*a)[a->Size() - 1];
    return true;
}
bool CheckGeometry(const aclTensor* g, const aclTensor* x, const aclTensor* m,
    const aclIntArray* kernel, const aclIntArray* stride, const aclIntArray* padding,
    const aclIntArray* dilation, bool ceil)
{
    int64_t shapes[3][4], k[2], s[2], p[2], d[2];
    const aclTensor* inputs[] = {g, x, m};
    for (size_t i = 0; i < 3; ++i) {
        if (inputs[i]->GetViewShape().GetDimNum() != 4) return false;
        for (size_t j = 0; j < 4; ++j) shapes[i][j] = inputs[i]->GetViewShape().GetDim(j);
    }
    MaxPool2dWithMaskBackwardTilingData data{};
    return ReadPair(kernel, k) && ReadPair(stride, s, k) && ReadPair(padding, p) && ReadPair(dilation, d) &&
        maxpool_backward::Geometry(shapes[1], shapes[0], shapes[2], k, s, p, d, ceil, data);
}
}
extern "C" aclnnStatus aclnnMaxPool2dWithMaskBackwardGetWorkspaceSize(
    const aclTensor* gradOutput, const aclTensor* self, const aclTensor* indices,
    const aclIntArray* kernelSize, const aclIntArray* stride, const aclIntArray* padding,
    const aclIntArray* dilation, bool ceilMode, aclTensor* gradInput,
    uint64_t* workspaceSize, aclOpExecutor** executor)
{
    L2_DFX_PHASE_1(aclnnMaxPool2dWithMaskBackward,
        DFX_IN(gradOutput, self, indices, kernelSize, stride, padding, dilation, ceilMode), DFX_OUT(gradInput));
    CHECK_RET(gradOutput && self && indices && kernelSize && stride && padding && dilation &&
        gradInput && workspaceSize && executor, ACLNN_ERR_PARAM_NULLPTR);
    CHECK_RET(self->GetDataType() == DataType::DT_FLOAT || self->GetDataType() == DataType::DT_FLOAT16 ||
        self->GetDataType() == DataType::DT_BF16, ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_DTYPE_NOT_SAME(gradOutput, self, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_DTYPE_NOT_SAME(gradInput, self, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_DTYPE_NOT_MATCH(indices, DataType::DT_INT8, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_SHAPE_NOT_EQUAL(gradInput, self, return ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckGeometry(gradOutput, self, indices, kernelSize, stride, padding, dilation, ceilMode),
        ACLNN_ERR_PARAM_INVALID);
    auto owned = CREATE_EXECUTOR();
    CHECK_RET(owned.get(), ACLNN_ERR_INNER_CREATE_EXECUTOR);
    const auto* x = l0op::Contiguous(self, owned.get());
    const auto* g = l0op::Contiguous(gradOutput, owned.get());
    const auto* m = l0op::Contiguous(indices, owned.get());
    CHECK_RET(x && g && m, ACLNN_ERR_INNER_NULLPTR);
    auto* output = owned->AllocTensor(self->GetViewShape(), self->GetDataType(), Format::FORMAT_ND);
    CHECK_RET(output, ACLNN_ERR_INNER_NULLPTR);
    auto status = l0op::Launch(g, x, m, kernelSize, stride, padding, dilation, ceilMode, output, owned.get());
    CHECK_RET(status == ACLNN_SUCCESS, status);
    CHECK_RET(l0op::ViewCopy(output, gradInput, owned.get()), ACLNN_ERR_INNER_NULLPTR);
    *workspaceSize = owned->GetWorkspaceSize();
    owned.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}
extern "C" aclnnStatus aclnnMaxPool2dWithMaskBackward(void* workspace, uint64_t workspaceSize,
    aclOpExecutor* executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnMaxPool2dWithMaskBackward);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}
