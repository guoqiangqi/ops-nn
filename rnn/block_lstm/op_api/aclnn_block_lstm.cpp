/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aclnn_block_lstm.h"
#include "block_lstm.h"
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

static struct AclnnParams {
    const aclIntArray* seqLenMax;
    const aclTensor* x;
    const aclTensor* csPrev;
    const aclTensor* hPrev;
    const aclTensor* w;
    const aclTensor* wci;
    const aclTensor* wcf;
    const aclTensor* wco;
    const aclTensor* b;
    double forgetBias;
    double cellClip;
    bool usePeephole;
    const char* gateOrder;
    aclTensor* iOut;
    aclTensor* csOut;
    aclTensor* fOut;
    aclTensor* oOut;
    aclTensor* ciOut;
    aclTensor* coOut;
    aclTensor* hOut;
} aclnnParams;

static struct AclnnInfo {
    int64_t T;
    int64_t B;
    int64_t I;
    int64_t H;
    ge::DataType dtype;
    aclOpExecutor* executor;
} info;

static struct BaseOpOutputs {
    aclTensor* i;
    aclTensor* cs;
    aclTensor* f;
    aclTensor* o;
    aclTensor* ci;
    aclTensor* co;
    aclTensor* h;
} baseOuts;

const std::initializer_list<op::DataType> DTYPE_SUPPORT_LIST = {op::DataType::DT_FLOAT};
const int64_t INDEX_2 = 2;
const int64_t INDEX_3 = 3;
const int64_t GATES = 4;

} // namespace

static aclnnStatus CheckParamsNullptr()
{
    OP_CHECK_NULL(aclnnParams.seqLenMax, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(aclnnParams.x, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(aclnnParams.csPrev, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(aclnnParams.hPrev, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(aclnnParams.w, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(aclnnParams.wci, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(aclnnParams.wcf, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(aclnnParams.wco, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(aclnnParams.b, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(aclnnParams.iOut, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(aclnnParams.csOut, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(aclnnParams.fOut, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(aclnnParams.oOut, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(aclnnParams.ciOut, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(aclnnParams.coOut, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(aclnnParams.hOut, return ACLNN_ERR_PARAM_NULLPTR);
    return ACLNN_SUCCESS;
}

static aclnnStatus CheckDims()
{
    OP_CHECK_WRONG_DIMENSION(aclnnParams.x, INDEX_3, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_WRONG_DIMENSION(aclnnParams.csPrev, INDEX_2, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_WRONG_DIMENSION(aclnnParams.hPrev, INDEX_2, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_WRONG_DIMENSION(aclnnParams.w, INDEX_2, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_WRONG_DIMENSION(aclnnParams.wci, 1, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_WRONG_DIMENSION(aclnnParams.wcf, 1, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_WRONG_DIMENSION(aclnnParams.wco, 1, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_WRONG_DIMENSION(aclnnParams.b, 1, return ACLNN_ERR_PARAM_INVALID);
    for (int64_t k = 0; k < 7; ++k) {
        auto* out = k == 0 ? aclnnParams.iOut : k == 1 ? aclnnParams.csOut : k == 2 ? aclnnParams.fOut :
                     k == 3 ? aclnnParams.oOut : k == 4 ? aclnnParams.ciOut : k == 5 ? aclnnParams.coOut :
                                                          aclnnParams.hOut;
        OP_CHECK_WRONG_DIMENSION(out, INDEX_3, return ACLNN_ERR_PARAM_INVALID);
    }
    return ACLNN_SUCCESS;
}

static aclnnStatus CheckShapes()
{
    auto xShape = aclnnParams.x->GetViewShape();
    info.T = xShape.GetDim(0);
    info.B = xShape.GetDim(1);
    info.I = xShape.GetDim(2);
    info.H = aclnnParams.csPrev->GetViewShape().GetDim(1);

    op::Shape csShape = {info.B, info.H};
    op::Shape wShape = {info.I + info.H, GATES * info.H};
    op::Shape peepholeShape = {info.H};
    op::Shape bShape = {GATES * info.H};
    op::Shape outShape = {info.T, info.B, info.H};

    OP_CHECK_SHAPE_NOT_EQUAL_WITH_EXPECTED_SIZE(aclnnParams.csPrev, csShape, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_SHAPE_NOT_EQUAL_WITH_EXPECTED_SIZE(aclnnParams.hPrev, csShape, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_SHAPE_NOT_EQUAL_WITH_EXPECTED_SIZE(aclnnParams.w, wShape, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_SHAPE_NOT_EQUAL_WITH_EXPECTED_SIZE(aclnnParams.wci, peepholeShape, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_SHAPE_NOT_EQUAL_WITH_EXPECTED_SIZE(aclnnParams.wcf, peepholeShape, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_SHAPE_NOT_EQUAL_WITH_EXPECTED_SIZE(aclnnParams.wco, peepholeShape, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_SHAPE_NOT_EQUAL_WITH_EXPECTED_SIZE(aclnnParams.b, bShape, return ACLNN_ERR_PARAM_INVALID);
    for (int64_t k = 0; k < 7; ++k) {
        auto* out = k == 0 ? aclnnParams.iOut : k == 1 ? aclnnParams.csOut : k == 2 ? aclnnParams.fOut :
                     k == 3 ? aclnnParams.oOut : k == 4 ? aclnnParams.ciOut : k == 5 ? aclnnParams.coOut :
                                                          aclnnParams.hOut;
        OP_CHECK_SHAPE_NOT_EQUAL_WITH_EXPECTED_SIZE(out, outShape, return ACLNN_ERR_PARAM_INVALID);
    }
    return ACLNN_SUCCESS;
}

static aclnnStatus CheckDtypes()
{
    OP_CHECK_DTYPE_NOT_SUPPORT(aclnnParams.x, DTYPE_SUPPORT_LIST, return ACLNN_ERR_PARAM_INVALID);
    info.dtype = aclnnParams.x->GetDataType();
    OP_CHECK_DTYPE_NOT_MATCH(aclnnParams.csPrev, info.dtype, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_DTYPE_NOT_MATCH(aclnnParams.hPrev, info.dtype, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_DTYPE_NOT_MATCH(aclnnParams.w, info.dtype, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_DTYPE_NOT_MATCH(aclnnParams.wci, info.dtype, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_DTYPE_NOT_MATCH(aclnnParams.wcf, info.dtype, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_DTYPE_NOT_MATCH(aclnnParams.wco, info.dtype, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_DTYPE_NOT_MATCH(aclnnParams.b, info.dtype, return ACLNN_ERR_PARAM_INVALID);
    for (int64_t k = 0; k < 7; ++k) {
        auto* out = k == 0 ? aclnnParams.iOut : k == 1 ? aclnnParams.csOut : k == 2 ? aclnnParams.fOut :
                     k == 3 ? aclnnParams.oOut : k == 4 ? aclnnParams.ciOut : k == 5 ? aclnnParams.coOut :
                                                          aclnnParams.hOut;
        OP_CHECK_DTYPE_NOT_MATCH(out, info.dtype, return ACLNN_ERR_PARAM_INVALID);
    }
    return ACLNN_SUCCESS;
}

static aclnnStatus CheckParamsValid()
{
    aclnnStatus ret = CheckParamsNullptr();
    OP_CHECK(ret == ACLNN_SUCCESS, OP_LOGE(ret, "CheckParamsNullptr failed."), return ret);

    if (aclnnParams.x->IsEmpty()) {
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
    aclnnParams.x = l0op::Contiguous(aclnnParams.x, info.executor);
    aclnnParams.csPrev = l0op::Contiguous(aclnnParams.csPrev, info.executor);
    aclnnParams.hPrev = l0op::Contiguous(aclnnParams.hPrev, info.executor);
    aclnnParams.w = l0op::Contiguous(aclnnParams.w, info.executor);
    aclnnParams.wci = l0op::Contiguous(aclnnParams.wci, info.executor);
    aclnnParams.wcf = l0op::Contiguous(aclnnParams.wcf, info.executor);
    aclnnParams.wco = l0op::Contiguous(aclnnParams.wco, info.executor);
    aclnnParams.b = l0op::Contiguous(aclnnParams.b, info.executor);
}

static aclnnStatus RunBaseOp()
{
    op::Shape outShape = {info.T, info.B, info.H};
    baseOuts.i = info.executor->AllocTensor(outShape, info.dtype, op::Format::FORMAT_ND);
    baseOuts.cs = info.executor->AllocTensor(outShape, info.dtype, op::Format::FORMAT_ND);
    baseOuts.f = info.executor->AllocTensor(outShape, info.dtype, op::Format::FORMAT_ND);
    baseOuts.o = info.executor->AllocTensor(outShape, info.dtype, op::Format::FORMAT_ND);
    baseOuts.ci = info.executor->AllocTensor(outShape, info.dtype, op::Format::FORMAT_ND);
    baseOuts.co = info.executor->AllocTensor(outShape, info.dtype, op::Format::FORMAT_ND);
    baseOuts.h = info.executor->AllocTensor(outShape, info.dtype, op::Format::FORMAT_ND);

    auto ret = l0op::BlockLstm(aclnnParams.seqLenMax, aclnnParams.x, aclnnParams.csPrev, aclnnParams.hPrev,
                               aclnnParams.w, aclnnParams.wci, aclnnParams.wcf, aclnnParams.wco, aclnnParams.b,
                               aclnnParams.forgetBias, aclnnParams.cellClip, aclnnParams.usePeephole,
                               aclnnParams.gateOrder, baseOuts.i, baseOuts.cs, baseOuts.f, baseOuts.o, baseOuts.ci,
                               baseOuts.co, baseOuts.h, info.executor);
    OP_CHECK(ret == ACLNN_SUCCESS, OP_LOGE(ret, "Run l0op::BlockLstm failed."), return ret);
    return ACLNN_SUCCESS;
}

static aclnnStatus ViewCopyResults()
{
    const aclTensor* res = nullptr;
    res = l0op::ViewCopy(baseOuts.i, aclnnParams.iOut, info.executor);
    CHECK_RET(res != nullptr, ACLNN_ERR_INNER_NULLPTR);
    res = l0op::ViewCopy(baseOuts.cs, aclnnParams.csOut, info.executor);
    CHECK_RET(res != nullptr, ACLNN_ERR_INNER_NULLPTR);
    res = l0op::ViewCopy(baseOuts.f, aclnnParams.fOut, info.executor);
    CHECK_RET(res != nullptr, ACLNN_ERR_INNER_NULLPTR);
    res = l0op::ViewCopy(baseOuts.o, aclnnParams.oOut, info.executor);
    CHECK_RET(res != nullptr, ACLNN_ERR_INNER_NULLPTR);
    res = l0op::ViewCopy(baseOuts.ci, aclnnParams.ciOut, info.executor);
    CHECK_RET(res != nullptr, ACLNN_ERR_INNER_NULLPTR);
    res = l0op::ViewCopy(baseOuts.co, aclnnParams.coOut, info.executor);
    CHECK_RET(res != nullptr, ACLNN_ERR_INNER_NULLPTR);
    res = l0op::ViewCopy(baseOuts.h, aclnnParams.hOut, info.executor);
    CHECK_RET(res != nullptr, ACLNN_ERR_INNER_NULLPTR);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnBlockLstmGetWorkspaceSize(
    const aclIntArray *seqLenMax, const aclTensor *x, const aclTensor *csPrev, const aclTensor *hPrev,
    const aclTensor *w, const aclTensor *wci, const aclTensor *wcf, const aclTensor *wco, const aclTensor *b,
    double forgetBias, double cellClip, bool usePeephole, char *gateOrderOptional,
    aclTensor *iOut, aclTensor *csOut, aclTensor *fOut, aclTensor *oOut,
    aclTensor *ciOut, aclTensor *coOut, aclTensor *hOut,
    uint64_t *workspaceSize, aclOpExecutor **executor)
{
    L2_DFX_PHASE_1(aclnnBlockLstm,
                   DFX_IN(seqLenMax, x, csPrev, hPrev, w, wci, wcf, wco, b, forgetBias, cellClip, usePeephole,
                          gateOrderOptional),
                   DFX_OUT(iOut, csOut, fOut, oOut, ciOut, coOut, hOut));

    aclnnParams = AclnnParams{seqLenMax,   x,         csPrev,    hPrev,     w,          wci,
                              wcf,         wco,       b,         forgetBias, cellClip,  usePeephole,
                              gateOrderOptional ? gateOrderOptional : "ifco",
                              iOut,        csOut,     fOut,      oOut,      ciOut,      coOut,     hOut};

    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);
    info.executor = uniqueExecutor.get();

    aclnnStatus ret = CheckParamsValid();
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    if (aclnnParams.x->IsEmpty()) {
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

aclnnStatus aclnnBlockLstm(void *workspace, uint64_t workspaceSize, aclOpExecutor *executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnBlockLstm);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
