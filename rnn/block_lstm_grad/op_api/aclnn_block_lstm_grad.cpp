/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file without in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aclnn_block_lstm_grad.h"
#include "block_lstm_grad.h"
#include "aclnn_kernels/contiguous.h"
#include "aclnn/aclnn_base.h"
#include "opdev/common_types.h"
#include "opdev/data_type_utils.h"
#include "opdev/shape_utils.h"
#include "opdev/format_utils.h"
#include "opdev/op_dfx.h"
#include "opdev/op_log.h"
#include "opdev/op_executor.h"
#include "opdev/tensor_view_utils.h"
#include "opdev/platform.h"
#include "opdev/make_op_executor.h"
#include "aclnn_kernels/common/op_error_check.h"
using namespace op;

#ifdef __cplusplus
extern "C" {
#endif

namespace {

struct GradParams {
    const aclIntArray* seqLenMax;
    const aclTensor* x;
    const aclTensor* csPrev;
    const aclTensor* hPrev;
    const aclTensor* w;
    const aclTensor* wci;
    const aclTensor* wcf;
    const aclTensor* wco;
    const aclTensor* b;
    const aclTensor* i;
    const aclTensor* cs;
    const aclTensor* f;
    const aclTensor* o;
    const aclTensor* ci;
    const aclTensor* co;
    const aclTensor* h;
    const aclTensor* csGrad;
    const aclTensor* hGrad;
    bool usePeephole;
    const char* gateOrder;
    aclTensor* xGradOut;
    aclTensor* csPrevGradOut;
    aclTensor* hPrevGradOut;
    aclTensor* wGradOut;
    aclTensor* wciGradOut;
    aclTensor* wcfGradOut;
    aclTensor* wcoGradOut;
    aclTensor* bGradOut;
} gradParams;

struct AclnnInfo {
    int64_t T;
    int64_t B;
    int64_t I;
    int64_t H;
    ge::DataType dtype;
    aclOpExecutor* executor;
} aclnnInfo;

struct BaseOpOutputs {
    aclTensor* xGrad;
    aclTensor* csPrevGrad;
    aclTensor* hPrevGrad;
    aclTensor* wGrad;
    aclTensor* wciGrad;
    aclTensor* wcfGrad;
    aclTensor* wcoGrad;
    aclTensor* bGrad;
} gradBaseOuts;

const std::initializer_list<op::DataType> DTYPE_SUPPORT_LIST = {op::DataType::DT_FLOAT};
const int64_t INDEX_2 = 2;
const int64_t INDEX_3 = 3;
const int64_t GATES = 4;

} // namespace

static aclnnStatus CheckParamsNullptr()
{
    OP_CHECK_NULL(gradParams.seqLenMax, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(gradParams.x, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(gradParams.csPrev, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(gradParams.hPrev, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(gradParams.w, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(gradParams.wci, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(gradParams.wcf, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(gradParams.wco, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(gradParams.b, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(gradParams.i, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(gradParams.cs, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(gradParams.f, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(gradParams.o, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(gradParams.ci, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(gradParams.co, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(gradParams.h, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(gradParams.csGrad, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(gradParams.hGrad, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(gradParams.xGradOut, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(gradParams.csPrevGradOut, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(gradParams.hPrevGradOut, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(gradParams.wGradOut, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(gradParams.wciGradOut, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(gradParams.wcfGradOut, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(gradParams.wcoGradOut, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(gradParams.bGradOut, return ACLNN_ERR_PARAM_NULLPTR);
    return ACLNN_SUCCESS;
}

static aclnnStatus CheckDims()
{
    OP_CHECK_WRONG_DIMENSION(gradParams.x, INDEX_3, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_WRONG_DIMENSION(gradParams.csPrev, INDEX_2, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_WRONG_DIMENSION(gradParams.hPrev, INDEX_2, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_WRONG_DIMENSION(gradParams.w, INDEX_2, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_WRONG_DIMENSION(gradParams.wci, 1, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_WRONG_DIMENSION(gradParams.wcf, 1, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_WRONG_DIMENSION(gradParams.wco, 1, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_WRONG_DIMENSION(gradParams.b, 1, return ACLNN_ERR_PARAM_INVALID);
    const aclTensor* fwd[7] = {gradParams.i, gradParams.cs, gradParams.f, gradParams.o,
                                gradParams.ci, gradParams.co, gradParams.h};
    for (int64_t k = 0; k < 7; ++k) {
        OP_CHECK_WRONG_DIMENSION(fwd[k], INDEX_3, return ACLNN_ERR_PARAM_INVALID);
    }
    OP_CHECK_WRONG_DIMENSION(gradParams.csGrad, INDEX_3, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_WRONG_DIMENSION(gradParams.hGrad, INDEX_3, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_WRONG_DIMENSION(gradParams.xGradOut, INDEX_3, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_WRONG_DIMENSION(gradParams.csPrevGradOut, INDEX_2, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_WRONG_DIMENSION(gradParams.hPrevGradOut, INDEX_2, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_WRONG_DIMENSION(gradParams.wGradOut, INDEX_2, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_WRONG_DIMENSION(gradParams.wciGradOut, 1, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_WRONG_DIMENSION(gradParams.wcfGradOut, 1, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_WRONG_DIMENSION(gradParams.wcoGradOut, 1, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_WRONG_DIMENSION(gradParams.bGradOut, 1, return ACLNN_ERR_PARAM_INVALID);
    return ACLNN_SUCCESS;
}

static aclnnStatus CheckShapes()
{
    auto xShape = gradParams.x->GetViewShape();
    aclnnInfo.T = xShape.GetDim(0);
    aclnnInfo.B = xShape.GetDim(1);
    aclnnInfo.I = xShape.GetDim(2);
    aclnnInfo.H = gradParams.csPrev->GetViewShape().GetDim(1);

    op::Shape csShape = {aclnnInfo.B, aclnnInfo.H};
    op::Shape wShape = {aclnnInfo.I + aclnnInfo.H, GATES * aclnnInfo.H};
    op::Shape peepholeShape = {aclnnInfo.H};
    op::Shape bShape = {GATES * aclnnInfo.H};
    op::Shape fwdShape = {aclnnInfo.T, aclnnInfo.B, aclnnInfo.H};
    op::Shape xGradShape = {aclnnInfo.T, aclnnInfo.B, aclnnInfo.I};

    OP_CHECK_SHAPE_NOT_EQUAL_WITH_EXPECTED_SIZE(gradParams.csPrev, csShape, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_SHAPE_NOT_EQUAL_WITH_EXPECTED_SIZE(gradParams.hPrev, csShape, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_SHAPE_NOT_EQUAL_WITH_EXPECTED_SIZE(gradParams.w, wShape, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_SHAPE_NOT_EQUAL_WITH_EXPECTED_SIZE(gradParams.wci, peepholeShape, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_SHAPE_NOT_EQUAL_WITH_EXPECTED_SIZE(gradParams.wcf, peepholeShape, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_SHAPE_NOT_EQUAL_WITH_EXPECTED_SIZE(gradParams.wco, peepholeShape, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_SHAPE_NOT_EQUAL_WITH_EXPECTED_SIZE(gradParams.b, bShape, return ACLNN_ERR_PARAM_INVALID);
    const aclTensor* fwd[7] = {gradParams.i, gradParams.cs, gradParams.f, gradParams.o,
                                gradParams.ci, gradParams.co, gradParams.h};
    for (int64_t k = 0; k < 7; ++k) {
        OP_CHECK_SHAPE_NOT_EQUAL_WITH_EXPECTED_SIZE(fwd[k], fwdShape, return ACLNN_ERR_PARAM_INVALID);
    }
    OP_CHECK_SHAPE_NOT_EQUAL_WITH_EXPECTED_SIZE(gradParams.csGrad, fwdShape, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_SHAPE_NOT_EQUAL_WITH_EXPECTED_SIZE(gradParams.hGrad, fwdShape, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_SHAPE_NOT_EQUAL_WITH_EXPECTED_SIZE(gradParams.xGradOut, xGradShape, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_SHAPE_NOT_EQUAL_WITH_EXPECTED_SIZE(gradParams.csPrevGradOut, csShape, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_SHAPE_NOT_EQUAL_WITH_EXPECTED_SIZE(gradParams.hPrevGradOut, csShape, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_SHAPE_NOT_EQUAL_WITH_EXPECTED_SIZE(gradParams.wGradOut, wShape, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_SHAPE_NOT_EQUAL_WITH_EXPECTED_SIZE(gradParams.wciGradOut, peepholeShape, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_SHAPE_NOT_EQUAL_WITH_EXPECTED_SIZE(gradParams.wcfGradOut, peepholeShape, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_SHAPE_NOT_EQUAL_WITH_EXPECTED_SIZE(gradParams.wcoGradOut, peepholeShape, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_SHAPE_NOT_EQUAL_WITH_EXPECTED_SIZE(gradParams.bGradOut, bShape, return ACLNN_ERR_PARAM_INVALID);
    return ACLNN_SUCCESS;
}

static aclnnStatus CheckDtypes()
{
    OP_CHECK_DTYPE_NOT_SUPPORT(gradParams.x, DTYPE_SUPPORT_LIST, return ACLNN_ERR_PARAM_INVALID);
    aclnnInfo.dtype = gradParams.x->GetDataType();
    const aclTensor* allTensors[] = {gradParams.csPrev, gradParams.hPrev, gradParams.w, gradParams.wci,
        gradParams.wcf, gradParams.wco, gradParams.b, gradParams.i, gradParams.cs, gradParams.f,
        gradParams.o, gradParams.ci, gradParams.co, gradParams.h, gradParams.csGrad, gradParams.hGrad,
        gradParams.xGradOut, gradParams.csPrevGradOut, gradParams.hPrevGradOut, gradParams.wGradOut,
        gradParams.wciGradOut, gradParams.wcfGradOut, gradParams.wcoGradOut, gradParams.bGradOut};
    for (auto t : allTensors) {
        OP_CHECK_DTYPE_NOT_MATCH(t, aclnnInfo.dtype, return ACLNN_ERR_PARAM_INVALID);
    }
    return ACLNN_SUCCESS;
}

static aclnnStatus CheckParamsValid()
{
    aclnnStatus ret = CheckParamsNullptr();
    OP_CHECK(ret == ACLNN_SUCCESS, OP_LOGE(ret, "CheckParamsNullptr failed."), return ret);

    if (gradParams.x->IsEmpty()) {
        return ACLNN_SUCCESS;
    }

    ret = CheckDims();
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    ret = CheckShapes();
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    ret = CheckDtypes();
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    return ACLNN_SUCCESS;
}

static void MakeParamsContig()
{
    gradParams.x = l0op::Contiguous(gradParams.x, aclnnInfo.executor);
    gradParams.csPrev = l0op::Contiguous(gradParams.csPrev, aclnnInfo.executor);
    gradParams.hPrev = l0op::Contiguous(gradParams.hPrev, aclnnInfo.executor);
    gradParams.w = l0op::Contiguous(gradParams.w, aclnnInfo.executor);
    gradParams.wci = l0op::Contiguous(gradParams.wci, aclnnInfo.executor);
    gradParams.wcf = l0op::Contiguous(gradParams.wcf, aclnnInfo.executor);
    gradParams.wco = l0op::Contiguous(gradParams.wco, aclnnInfo.executor);
    gradParams.b = l0op::Contiguous(gradParams.b, aclnnInfo.executor);
    gradParams.i = l0op::Contiguous(gradParams.i, aclnnInfo.executor);
    gradParams.cs = l0op::Contiguous(gradParams.cs, aclnnInfo.executor);
    gradParams.f = l0op::Contiguous(gradParams.f, aclnnInfo.executor);
    gradParams.o = l0op::Contiguous(gradParams.o, aclnnInfo.executor);
    gradParams.ci = l0op::Contiguous(gradParams.ci, aclnnInfo.executor);
    gradParams.co = l0op::Contiguous(gradParams.co, aclnnInfo.executor);
    gradParams.h = l0op::Contiguous(gradParams.h, aclnnInfo.executor);
    gradParams.csGrad = l0op::Contiguous(gradParams.csGrad, aclnnInfo.executor);
    gradParams.hGrad = l0op::Contiguous(gradParams.hGrad, aclnnInfo.executor);
}

static aclnnStatus RunBaseOp()
{
    op::Shape csShape = {aclnnInfo.B, aclnnInfo.H};
    op::Shape wShape = {aclnnInfo.I + aclnnInfo.H, GATES * aclnnInfo.H};
    op::Shape peepholeShape = {aclnnInfo.H};
    op::Shape bShape = {GATES * aclnnInfo.H};
    op::Shape xGradShape = {aclnnInfo.T, aclnnInfo.B, aclnnInfo.I};

    gradBaseOuts.xGrad = aclnnInfo.executor->AllocTensor(xGradShape, aclnnInfo.dtype, op::Format::FORMAT_ND);
    gradBaseOuts.csPrevGrad = aclnnInfo.executor->AllocTensor(csShape, aclnnInfo.dtype, op::Format::FORMAT_ND);
    gradBaseOuts.hPrevGrad = aclnnInfo.executor->AllocTensor(csShape, aclnnInfo.dtype, op::Format::FORMAT_ND);
    gradBaseOuts.wGrad = aclnnInfo.executor->AllocTensor(wShape, aclnnInfo.dtype, op::Format::FORMAT_ND);
    gradBaseOuts.wciGrad = aclnnInfo.executor->AllocTensor(peepholeShape, aclnnInfo.dtype, op::Format::FORMAT_ND);
    gradBaseOuts.wcfGrad = aclnnInfo.executor->AllocTensor(peepholeShape, aclnnInfo.dtype, op::Format::FORMAT_ND);
    gradBaseOuts.wcoGrad = aclnnInfo.executor->AllocTensor(peepholeShape, aclnnInfo.dtype, op::Format::FORMAT_ND);
    gradBaseOuts.bGrad = aclnnInfo.executor->AllocTensor(bShape, aclnnInfo.dtype, op::Format::FORMAT_ND);

    auto ret = l0op::BlockLstmGrad(
        gradParams.seqLenMax, gradParams.x, gradParams.csPrev, gradParams.hPrev, gradParams.w,
        gradParams.wci, gradParams.wcf, gradParams.wco, gradParams.b, gradParams.i, gradParams.cs,
        gradParams.f, gradParams.o, gradParams.ci, gradParams.co, gradParams.h, gradParams.csGrad,
        gradParams.hGrad, gradParams.usePeephole, gradParams.gateOrder, gradBaseOuts.xGrad, gradBaseOuts.csPrevGrad,
        gradBaseOuts.hPrevGrad, gradBaseOuts.wGrad, gradBaseOuts.wciGrad, gradBaseOuts.wcfGrad, gradBaseOuts.wcoGrad, gradBaseOuts.bGrad,
        aclnnInfo.executor);
    OP_CHECK(ret == ACLNN_SUCCESS, OP_LOGE(ret, "Run l0op::BlockLstmGrad failed."), return ret);
    return ACLNN_SUCCESS;
}

static aclnnStatus ViewCopyResults()
{
    const aclTensor* res = nullptr;
    res = l0op::ViewCopy(gradBaseOuts.xGrad, gradParams.xGradOut, aclnnInfo.executor);
    CHECK_RET(res != nullptr, ACLNN_ERR_INNER_NULLPTR);
    res = l0op::ViewCopy(gradBaseOuts.csPrevGrad, gradParams.csPrevGradOut, aclnnInfo.executor);
    CHECK_RET(res != nullptr, ACLNN_ERR_INNER_NULLPTR);
    res = l0op::ViewCopy(gradBaseOuts.hPrevGrad, gradParams.hPrevGradOut, aclnnInfo.executor);
    CHECK_RET(res != nullptr, ACLNN_ERR_INNER_NULLPTR);
    res = l0op::ViewCopy(gradBaseOuts.wGrad, gradParams.wGradOut, aclnnInfo.executor);
    CHECK_RET(res != nullptr, ACLNN_ERR_INNER_NULLPTR);
    res = l0op::ViewCopy(gradBaseOuts.wciGrad, gradParams.wciGradOut, aclnnInfo.executor);
    CHECK_RET(res != nullptr, ACLNN_ERR_INNER_NULLPTR);
    res = l0op::ViewCopy(gradBaseOuts.wcfGrad, gradParams.wcfGradOut, aclnnInfo.executor);
    CHECK_RET(res != nullptr, ACLNN_ERR_INNER_NULLPTR);
    res = l0op::ViewCopy(gradBaseOuts.wcoGrad, gradParams.wcoGradOut, aclnnInfo.executor);
    CHECK_RET(res != nullptr, ACLNN_ERR_INNER_NULLPTR);
    res = l0op::ViewCopy(gradBaseOuts.bGrad, gradParams.bGradOut, aclnnInfo.executor);
    CHECK_RET(res != nullptr, ACLNN_ERR_INNER_NULLPTR);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnBlockLstmGradGetWorkspaceSize(
    const aclIntArray *seqLenMax, const aclTensor *x, const aclTensor *csPrev, const aclTensor *hPrev,
    const aclTensor *w, const aclTensor *wci, const aclTensor *wcf, const aclTensor *wco, const aclTensor *b,
    const aclTensor *i, const aclTensor *cs, const aclTensor *f, const aclTensor *o, const aclTensor *ci,
    const aclTensor *co, const aclTensor *h, const aclTensor *csGrad, const aclTensor *hGrad,
    bool usePeephole, char *gateOrderOptional,
    aclTensor *xGradOut, aclTensor *csPrevGradOut, aclTensor *hPrevGradOut,
    aclTensor *wGradOut, aclTensor *wciGradOut, aclTensor *wcfGradOut,
    aclTensor *wcoGradOut, aclTensor *bGradOut,
    uint64_t *workspaceSize, aclOpExecutor **executor)
{
    L2_DFX_PHASE_1(aclnnBlockLstmGrad,
                   DFX_IN(seqLenMax, x, csPrev, hPrev, w, wci, wcf, wco, b, i, cs, f, o, ci, co, h, csGrad, hGrad,
                          usePeephole, gateOrderOptional),
                   DFX_OUT(xGradOut, csPrevGradOut, hPrevGradOut, wGradOut, wciGradOut, wcfGradOut, wcoGradOut,
                           bGradOut));

    gradParams = GradParams{seqLenMax, x, csPrev, hPrev, w, wci, wcf, wco, b, i, cs, f, o, ci, co, h, csGrad,
                              hGrad, usePeephole,
                              gateOrderOptional ? gateOrderOptional : "ifco",
                              xGradOut, csPrevGradOut, hPrevGradOut, wGradOut, wciGradOut, wcfGradOut,
                              wcoGradOut, bGradOut};

    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);
    aclnnInfo.executor = uniqueExecutor.get();

    aclnnStatus ret = CheckParamsValid();
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    if (gradParams.x->IsEmpty()) {
        *workspaceSize = 0;
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    MakeParamsContig();

    ret = RunBaseOp();
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    ret = ViewCopyResults();
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnBlockLstmGrad(void *workspace, uint64_t workspaceSize, aclOpExecutor *executor,
                               aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnBlockLstmGrad);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
