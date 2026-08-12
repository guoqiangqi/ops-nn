/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "aclnn/aclnn_base.h"
#include "op_api/op_api_def.h"

#include "opdev/common_types.h"
#include "opdev/data_type_utils.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/format_utils.h"
#include "opdev/tensor_view_utils.h"
#include "opdev/op_dfx.h"
#include "opdev/shape_utils.h"
#include "opdev/platform.h"

#include "aclnn_kernels/common/op_error_check.h"
#include "aclnn_kernels/cast.h"
#include "aclnn_kernels/contiguous.h"
#include "aclnn_kernels/reshape.h"
#include "op_api/aclnn_util.h"

#include "inplace_add_layer_norm.h"
#include "aclnn_inplace_add_layer_norm.h"

using namespace op;
#ifdef __cplusplus
extern "C" {
#endif

namespace InplaceAddLayerNormACLNN {
constexpr int IDX_0 = 0;
constexpr int IDX_1 = 1;
constexpr int IDX_2 = 2;
constexpr int IDX_3 = 3;
const size_t MIN_SUPPORT_DIMS_NUMS = 1;

struct InplaceAddLayerNormInputTensor {
    const aclTensor* x1;
    const aclTensor* x2;
    const aclTensor* gamma;
    const aclTensor* beta;
    const aclTensor* biasOptional;
};

struct InplaceAddLayerNormOutputTensor {
    aclTensor* yOut; // 原地写回 x1
    aclTensor* meanOut;
    aclTensor* rstdOut;
    aclTensor* xOut; // 原地写回 x2
};

static const std::initializer_list<op::DataType> NORMAL_DTYPE_SUPPORT_LIST = {
    op::DataType::DT_FLOAT, op::DataType::DT_FLOAT16, op::DataType::DT_BF16};

static const std::initializer_list<op::DataType> ASCEND310P_DTYPE_SUPPORT_LIST = {op::DataType::DT_FLOAT,
                                                                                  op::DataType::DT_FLOAT16};

static bool IsSocVersion310P() { return op::GetCurrentPlatformInfo().GetSocVersion() == op::SocVersion::ASCEND310P; }

static bool CheckNotNull(InplaceAddLayerNormInputTensor& in, InplaceAddLayerNormOutputTensor& out)
{
    OP_CHECK_NULL(in.x1, return false);
    OP_CHECK_NULL(in.x2, return false);
    OP_CHECK_NULL(in.gamma, return false);
    OP_CHECK_NULL(in.beta, return false);
    OP_CHECK_NULL(out.yOut, return false);
    OP_CHECK_NULL(out.meanOut, return false);
    OP_CHECK_NULL(out.rstdOut, return false);
    OP_CHECK_NULL(out.xOut, return false);
    return true;
}

static bool CheckDtypeValid(InplaceAddLayerNormInputTensor& in, InplaceAddLayerNormOutputTensor& out)
{
    std::initializer_list<op::DataType> DTYPE_SUPPORT_LIST = NORMAL_DTYPE_SUPPORT_LIST;
    if (IsSocVersion310P()) {
        DTYPE_SUPPORT_LIST = ASCEND310P_DTYPE_SUPPORT_LIST;
    }

    OP_CHECK_DTYPE_NOT_SUPPORT(in.x1, DTYPE_SUPPORT_LIST, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(in.x2, DTYPE_SUPPORT_LIST, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(in.gamma, DTYPE_SUPPORT_LIST, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(in.beta, DTYPE_SUPPORT_LIST, return false);

    // x1/x2/gamma/beta 数据类型需一致；bias(若有)同理
    OP_CHECK_DTYPE_NOT_SAME(in.x1, in.x2, return false);
    OP_CHECK_DTYPE_NOT_SAME(in.x1, in.gamma, return false);
    OP_CHECK_DTYPE_NOT_SAME(in.x1, in.beta, return false);
    if (in.biasOptional != nullptr) {
        OP_CHECK_DTYPE_NOT_SUPPORT(in.biasOptional, DTYPE_SUPPORT_LIST, return false);
        OP_CHECK_DTYPE_NOT_SAME(in.x1, in.biasOptional, return false);
    }

    // 原位输出 y(=x1)、x(=x2) 与 x1 一致；mean/rstd 恒 FLOAT
    OP_CHECK_DTYPE_NOT_SAME(out.yOut, in.x1, return false);
    OP_CHECK_DTYPE_NOT_SAME(out.xOut, in.x1, return false);
    OP_CHECK_DTYPE_NOT_MATCH(out.meanOut, op::DataType::DT_FLOAT, return false);
    OP_CHECK_DTYPE_NOT_MATCH(out.rstdOut, op::DataType::DT_FLOAT, return false);
    return true;
}

static bool CheckShapeDim(InplaceAddLayerNormInputTensor& in, InplaceAddLayerNormOutputTensor& out)
{
    OP_CHECK_MAX_DIM(in.x1, MAX_SUPPORT_DIMS_NUMS, return false);
    OP_CHECK_MAX_DIM(in.x2, MAX_SUPPORT_DIMS_NUMS, return false);
    OP_CHECK_MAX_DIM(in.gamma, MAX_SUPPORT_DIMS_NUMS, return false);
    OP_CHECK_MAX_DIM(in.beta, MAX_SUPPORT_DIMS_NUMS, return false);

    OP_CHECK_MIN_DIM(in.x1, MIN_SUPPORT_DIMS_NUMS, return false);
    OP_CHECK_MIN_DIM(in.gamma, MIN_SUPPORT_DIMS_NUMS, return false);

    // x1 与 x2 shape 一致；gamma 与 beta shape 一致
    OP_CHECK_SHAPE_NOT_EQUAL(in.x1, in.x2, return false);
    OP_CHECK_SHAPE_NOT_EQUAL(in.gamma, in.beta, return false);

    // 原位输出 y(=x1)、x(=x2) 的 shape 与 x1 一致
    OP_CHECK_SHAPE_NOT_EQUAL(in.x1, out.yOut, return false);
    OP_CHECK_SHAPE_NOT_EQUAL(in.x1, out.xOut, return false);
    return true;
}

static aclnnStatus CheckParams(InplaceAddLayerNormInputTensor& in, InplaceAddLayerNormOutputTensor& out)
{
    // 1. 检查必选输入/输出是否为空指针
    CHECK_RET(CheckNotNull(in, out), ACLNN_ERR_PARAM_NULLPTR);
    // 2. 检查输入/输出的数据类型是否合法
    CHECK_RET(CheckDtypeValid(in, out), ACLNN_ERR_PARAM_INVALID);
    // 3. 检查输入/输出的shape大小
    CHECK_RET(CheckShapeDim(in, out), ACLNN_ERR_PARAM_INVALID);
    return ACLNN_SUCCESS;
}

static aclnnStatus ComputeInplaceAddLayerNorm(InplaceAddLayerNormInputTensor& in, InplaceAddLayerNormOutputTensor& out,
                                              double& epsilon, bool& additionalOutput, aclOpExecutor* executor)
{
    auto outs = l0op::InplaceAddLayerNorm(in.x1, in.x2, in.gamma, in.beta, in.biasOptional, epsilon, additionalOutput,
                                          executor);
    auto yComputeOut = std::get<IDX_0>(outs);
    auto meanComputeOut = std::get<IDX_1>(outs);
    auto rstdComputeOut = std::get<IDX_2>(outs);
    auto xComputeOut = std::get<IDX_3>(outs);
    CHECK_RET(yComputeOut != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // 归一化结果原地写回 x1(out.yOut)
    auto viewCopyY = l0op::ViewCopy(yComputeOut, out.yOut, executor);
    CHECK_RET(viewCopyY != nullptr, ACLNN_ERR_INNER_NULLPTR);
    // mean/rstd 写回各自输出
    auto viewCopyMean = l0op::ViewCopy(meanComputeOut, out.meanOut, executor);
    CHECK_RET(viewCopyMean != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto viewCopyRstd = l0op::ViewCopy(rstdComputeOut, out.rstdOut, executor);
    CHECK_RET(viewCopyRstd != nullptr, ACLNN_ERR_INNER_NULLPTR);
    // 加法结果原地写回 x2(out.xOut)
    auto viewCopyX = l0op::ViewCopy(xComputeOut, out.xOut, executor);
    CHECK_RET(viewCopyX != nullptr, ACLNN_ERR_INNER_NULLPTR);
    return ACLNN_SUCCESS;
}
} // namespace InplaceAddLayerNormACLNN

aclnnStatus aclnnInplaceAddLayerNormGetWorkspaceSize(aclTensor* x1Ref, aclTensor* x2Ref, const aclTensor* gamma,
                                                     const aclTensor* beta, const aclTensor* biasOptional,
                                                     double epsilon, bool additionalOutput, aclTensor* meanOut,
                                                     aclTensor* rstdOut, uint64_t* workspaceSize,
                                                     aclOpExecutor** executor)
{
    OP_LOGD("Enter aclnnInplaceAddLayerNormGetWorkspaceSize.");
    L2_DFX_PHASE_1(aclnnInplaceAddLayerNorm, DFX_IN(x1Ref, x2Ref, gamma, beta, biasOptional, epsilon, additionalOutput),
                   DFX_OUT(x1Ref, meanOut, rstdOut, x2Ref));

    // 创建OpExecutor
    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    // 参数检查(x1Ref/x2Ref 既是输入也是原位输出 y/x)
    InplaceAddLayerNormACLNN::InplaceAddLayerNormInputTensor inputTensorOri = {x1Ref, x2Ref, gamma, beta, biasOptional};
    InplaceAddLayerNormACLNN::InplaceAddLayerNormOutputTensor outputTensor = {x1Ref, meanOut, rstdOut, x2Ref};

    auto ret = InplaceAddLayerNormACLNN::CheckParams(inputTensorOri, outputTensor);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    // 空tensor处理：empty 仅 regbase(arch35, Ascend950)的 kernel 支持，写法参考 add_layer_norm_quant。
    //  - 非 regbase(Atlas 推理 310P 等)：任何空张量都不下发 kernel，直接短路返回，避免落到无 empty 处理的
    //    kernel 而异常。
    //  - regbase：mean/rstd 也为空(外轴为空，无需计算)时短路返回；mean/rstd 非空(reduce 轴为空)时落入
    //    正常流程，交由 kernel 处理 empty 并填 mean/rstd。
    bool hasEmptyTensor = x1Ref->IsEmpty() || gamma->IsEmpty();
    bool isRegbase = Ops::NN::AclnnUtil::IsRegbase();
    if ((hasEmptyTensor && !isRegbase) || (meanOut->IsEmpty() && isRegbase)) {
        OP_LOGW("Got empty tensor in aclnnInplaceAddLayerNorm!");
        *workspaceSize = 0;
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    // 固定写法，将输入转换成连续的tensor，可选输入bias不做判空校验
    auto x1Cont = l0op::Contiguous(x1Ref, uniqueExecutor.get());
    auto x2Cont = l0op::Contiguous(x2Ref, uniqueExecutor.get());
    auto gammaCont = l0op::Contiguous(gamma, uniqueExecutor.get());
    auto betaCont = l0op::Contiguous(beta, uniqueExecutor.get());
    CHECK_RET(x1Cont != nullptr, ACLNN_ERR_INNER_NULLPTR);
    CHECK_RET(x2Cont != nullptr, ACLNN_ERR_INNER_NULLPTR);
    CHECK_RET(gammaCont != nullptr, ACLNN_ERR_INNER_NULLPTR);
    CHECK_RET(betaCont != nullptr, ACLNN_ERR_INNER_NULLPTR);
    const aclTensor* biasCont = biasOptional;
    if (biasOptional != nullptr) {
        biasCont = l0op::Contiguous(biasOptional, uniqueExecutor.get());
        CHECK_RET(biasCont != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }

    InplaceAddLayerNormACLNN::InplaceAddLayerNormInputTensor inputTensor = {x1Cont, x2Cont, gammaCont, betaCont,
                                                                            biasCont};

    ret = InplaceAddLayerNormACLNN::ComputeInplaceAddLayerNorm(inputTensor, outputTensor, epsilon, additionalOutput,
                                                               uniqueExecutor.get());
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    // 获取计算过程中需要使用的workspace大小
    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    OP_LOGD("Finish aclnnInplaceAddLayerNormGetWorkspaceSize.");
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnInplaceAddLayerNorm(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                     aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnInplaceAddLayerNorm);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
