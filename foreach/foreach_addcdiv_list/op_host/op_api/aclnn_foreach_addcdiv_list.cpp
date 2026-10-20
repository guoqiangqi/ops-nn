/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aclnn_foreach_addcdiv_list.h"
#include "foreach_addcdiv_list.h"
#include "../../foreach_utils/op_host/foreach_contiguous_helper.h"
#include "aclnn_kernels/contiguous.h"
#include "op_api/op_api_def_nn.h"
#include "opdev/op_dfx.h"
#include "opdev/make_op_executor.h"
#include "op_api/aclnn_util.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/platform.h"
#include "opdev/tensor_view_utils.h"
#include "../../foreach_utils/op_host/foreach_null_check_helper.h"

using namespace op;

#ifdef __cplusplus
extern "C" {
#endif

static constexpr uint64_t MAX_TENSOR_COUNT = 256;

static const std::initializer_list<DataType> TENSOR_DTYPE_SUPPORT_LIST = {DataType::DT_FLOAT, DataType::DT_FLOAT16,
                                                                          DataType::DT_BF16};

// kirin 平台不支持 BFLOAT16，与 op_host def 中 kirin config 的 dtype 列表保持一致
static const std::initializer_list<DataType> KIRIN_TENSOR_DTYPE_SUPPORT_LIST = {DataType::DT_FLOAT,
                                                                                DataType::DT_FLOAT16};

static const std::initializer_list<DataType> EMPTY_LIST = {};

static const std::initializer_list<DataType>& GetDtypeSupportList()
{
    auto socVersion = GetCurrentPlatformInfo().GetSocVersion();
    switch (socVersion) {
        case SocVersion::ASCEND910B:
        case SocVersion::ASCEND910_93:
        case SocVersion::ASCEND950:
            return TENSOR_DTYPE_SUPPORT_LIST;
        case SocVersion::KIRINX90:
        case SocVersion::KIRIN9030:
            return KIRIN_TENSOR_DTYPE_SUPPORT_LIST;
        default:
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "ForeachAddcdivList is not supported on the current platform.");
            return EMPTY_LIST;
    }
}

static inline aclnnStatus CheckFormat(const aclTensorList* x1, const aclTensorList* x2, const aclTensorList* x3,
                                      const aclTensorList* out)
{
    for (uint64_t i = 0; i < x1->Size(); i++) {
        if (IsPrivateFormat((*out)[i]->GetStorageFormat()) || IsPrivateFormat((*x1)[i]->GetStorageFormat()) ||
            IsPrivateFormat((*x2)[i]->GetStorageFormat()) || IsPrivateFormat((*x3)[i]->GetStorageFormat())) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Format only support ND, NCHW, NHWC, HWCN, NDHWC, NCDHW.");
            return ACLNN_ERR_PARAM_INVALID;
        }
    }
    return ACLNN_SUCCESS;
}

static inline aclnnStatus CheckDtypeValid(const aclTensorList* x1, const aclTensorList* x2, const aclTensorList* x3,
                                          const aclTensor* scalars, const aclTensorList* out)
{
    const auto& dtypeSupportList = GetDtypeSupportList();
    if (dtypeSupportList.size() == 0) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "support for %s is not implemented",
                op::ToString(GetCurrentPlatformInfo().GetSocVersion()).GetString());
        return ACLNN_ERR_PARAM_INVALID;
    }

    auto selfDtype = (*x1)[0]->GetDataType();
    OP_CHECK_DTYPE_NOT_SUPPORT((*x1)[0], dtypeSupportList, return ACLNN_ERR_PARAM_INVALID);
    // scalars 的数据类型与 x1 一致（kernel 中 ScalarT 与 T 相同）
    OP_CHECK_DTYPE_NOT_MATCH(scalars, selfDtype, return ACLNN_ERR_PARAM_INVALID);

    for (uint64_t i = 0; i < x1->Size(); i++) {
        OP_CHECK_DTYPE_NOT_MATCH((*x1)[i], selfDtype, return ACLNN_ERR_PARAM_INVALID);
        OP_CHECK_DTYPE_NOT_MATCH((*x2)[i], selfDtype, return ACLNN_ERR_PARAM_INVALID);
        OP_CHECK_DTYPE_NOT_MATCH((*x3)[i], selfDtype, return ACLNN_ERR_PARAM_INVALID);
        OP_CHECK_DTYPE_NOT_MATCH((*out)[i], selfDtype, return ACLNN_ERR_PARAM_INVALID);
    }
    return ACLNN_SUCCESS;
}

static inline aclnnStatus CheckShape(const aclTensorList* x1, const aclTensorList* x2, const aclTensorList* x3,
                                     const aclTensor* scalars, const aclTensorList* out)
{
    // scalars 的元素个数与 x1 中 Tensor 的个数相等，且维度不超过 8 维
    OP_CHECK_MAX_DIM(scalars, MAX_SUPPORT_DIMS_NUMS, return ACLNN_ERR_INNER_TILING_ERROR);
    if (static_cast<uint64_t>(scalars->GetViewShape().GetShapeSize()) != x1->Size()) {
        OP_LOGE(ACLNN_ERR_INNER_TILING_ERROR, "The element count of scalars must be equal to the size of x1.");
        return ACLNN_ERR_INNER_TILING_ERROR;
    }

    for (uint64_t i = 0; i < x1->Size(); i++) {
        OP_CHECK_MAX_DIM((*x1)[i], MAX_SUPPORT_DIMS_NUMS, return ACLNN_ERR_INNER_TILING_ERROR);
        OP_CHECK_MAX_DIM((*x2)[i], MAX_SUPPORT_DIMS_NUMS, return ACLNN_ERR_INNER_TILING_ERROR);
        OP_CHECK_MAX_DIM((*x3)[i], MAX_SUPPORT_DIMS_NUMS, return ACLNN_ERR_INNER_TILING_ERROR);
        OP_CHECK_MAX_DIM((*out)[i], MAX_SUPPORT_DIMS_NUMS, return ACLNN_ERR_INNER_TILING_ERROR);
    }

    // x1、x2、x3、out 对应位置的 Tensor shape 必须一致
    for (uint64_t i = 0; i < x1->Size(); i++) {
        OP_CHECK_SHAPE_NOT_EQUAL((*x1)[i], (*x2)[i], return ACLNN_ERR_INNER_TILING_ERROR);
        OP_CHECK_SHAPE_NOT_EQUAL((*x1)[i], (*x3)[i], return ACLNN_ERR_INNER_TILING_ERROR);
        OP_CHECK_SHAPE_NOT_EQUAL((*x1)[i], (*out)[i], return ACLNN_ERR_INNER_TILING_ERROR);
    }
    return ACLNN_SUCCESS;
}

static inline aclnnStatus CheckParams(const aclTensorList* x1, const aclTensorList* x2, const aclTensorList* x3,
                                      const aclTensor* scalars, const aclTensorList* out)
{
    // 1. 检查参数是否为空指针
    OP_CHECK_NULL(x1, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(x2, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(x3, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(scalars, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(out, return ACLNN_ERR_PARAM_NULLPTR);

    // 2. 张量列表 x1、x2、x3、out 包含的 Tensor 个数必须相等
    if (x1->Size() != x2->Size() || x1->Size() != x3->Size() || x1->Size() != out->Size()) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Tensor lists must have the same number of tensors.");
        return ACLNN_ERR_PARAM_INVALID;
    }

    // Check every entry in tensor lists is not null, to avoid null pointer
    // dereference in CheckDtypeValid/CheckShape/CheckFormat.
    CHECK_RET(CheckTensorListNotNull(x1, "x1"), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckTensorListNotNull(x2, "x2"), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckTensorListNotNull(x3, "x3"), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckTensorListNotNull(out, "out"), ACLNN_ERR_PARAM_INVALID);

    // 3. 单个 Tensor 列表中 Tensor 的数量不超过 256 个
    if (x1->Size() > MAX_TENSOR_COUNT) {
        OP_LOGE(ACLNN_ERR_INNER_TILING_ERROR, "The tensor list must contain at most 256 tensors.");
        return ACLNN_ERR_INNER_TILING_ERROR;
    }

    // 空 TensorList 无需后续校验
    if (x1->Size() == 0) {
        return ACLNN_SUCCESS;
    }

    // 4. 检查输入的数据类型是否在API支持的数据类型范围之内
    auto ret = CheckDtypeValid(x1, x2, x3, scalars, out);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);
    // 5. 检查shape是否满足约束
    ret = CheckShape(x1, x2, x3, scalars, out);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);
    // 6. 检查Format是否满足约束
    ret = CheckFormat(x1, x2, x3, out);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);
    return ACLNN_SUCCESS;
}

static aclnnStatus ExecForeachAddcdivListGetWorkspaceSize(const aclTensorList* x1, const aclTensorList* x2,
                                                          const aclTensorList* x3, const aclTensor* scalars,
                                                          const aclTensorList* out, uint64_t* workspaceSize,
                                                          aclOpExecutor** executor)
{
    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    auto ret = CheckParams(x1, x2, x3, scalars, out);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    if (x1->Size() == 0 || x2->Size() == 0 || x3->Size() == 0) {
        *workspaceSize = 0;
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    // 输入如果非连续，需要转连续（空tensor直接用，保持索引一致）
    auto contiguousTensorsX1 = ForeachMakeContiguousTensorList(x1, uniqueExecutor.get());
    CHECK_RET(contiguousTensorsX1 != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto contiguousTensorsX2 = ForeachMakeContiguousTensorList(x2, uniqueExecutor.get());
    CHECK_RET(contiguousTensorsX2 != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto contiguousTensorsX3 = ForeachMakeContiguousTensorList(x3, uniqueExecutor.get());
    CHECK_RET(contiguousTensorsX3 != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // 输出如果非连续，需要转连续作为kernel输出buffer；连续/空则直接使用
    auto contiguousOut = ForeachMakeContiguousTensorList(out, uniqueExecutor.get());
    CHECK_RET(contiguousOut != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // 调用l0算子ForeachAddcdivList进行计算，输出到连续buffer（scalars为aclTensor*直接透传）
    auto result = l0op::ForeachAddcdivList(contiguousTensorsX1, contiguousTensorsX2, contiguousTensorsX3, scalars,
                                           contiguousOut, uniqueExecutor.get());
    CHECK_RET(result != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // 将连续计算结果拷贝到输出out上，out可能是非连续的tensor（空/连续跳过）
    CHECK_RET(ForeachViewCopyToOutputTensorList(contiguousOut, out, uniqueExecutor.get()), ACLNN_ERR_INNER_NULLPTR);

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnForeachAddcdivListGetWorkspaceSize(const aclTensorList* x1, const aclTensorList* x2,
                                                    const aclTensorList* x3, const aclTensor* scalars,
                                                    aclTensorList* out, uint64_t* workspaceSize,
                                                    aclOpExecutor** executor)
{
    L2_DFX_PHASE_1(aclnnForeachAddcdivList, DFX_IN(x1, x2, x3, scalars), DFX_OUT(out));
    return ExecForeachAddcdivListGetWorkspaceSize(x1, x2, x3, scalars, out, workspaceSize, executor);
}

aclnnStatus aclnnForeachAddcdivList(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                    const aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnForeachAddcdivList);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
