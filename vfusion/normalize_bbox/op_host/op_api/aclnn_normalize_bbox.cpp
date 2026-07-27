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
 * \file aclnn_normalize_bbox.cpp
 * \brief ACLNN L2 API implementation for NormalizeBBox.
 *
 * Phase 1 (GetWorkspaceSize): CREATE_EXECUTOR -> CheckParams -> empty fast-path
 *   -> Contiguous(boxes/shapeHw) -> l0op::NormalizeBBox -> ViewCopy(y) -> GetWorkspaceSize.
 * Phase 2 (aclnnNormalizeBBox): CommonOpExecutorRun.
 */

#include "aclnn_normalize_bbox.h"
#include "normalize_bbox.h"
#include "aclnn_kernels/contiguous.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/op_log.h"
#include "log/log.h"
#include "opdev/op_dfx.h"
#include "opdev/common_types.h"
#include "opdev/data_type_utils.h"
#include "opdev/format_utils.h"
#include "opdev/shape_utils.h"
#include "opdev/tensor_view_utils.h"
#include "opdev/make_op_executor.h"

using namespace op;

#ifdef __cplusplus
extern "C" {
#endif

static constexpr size_t BOXES_RANK_MIN = 2; // dim0=batch, coord=4; 中间维可空(num=1)
static constexpr size_t BOXES_RANK_MAX = 8; // ND 上限
static constexpr size_t SHAPE_HW_RANK = 2;
static constexpr int64_t SHAPE_HW_DIM1 = 3; // shape_hw[1] fixed 3 ([0]=h,[1]=w used, [2] reserved)
static constexpr int64_t COORD_NUM = 4;     // 4 coords [y_min,x_min,y_max,x_max]
static constexpr size_t BATCH_DIM = 0;
static constexpr size_t COORD_DIM_REVERSED = 1; // reversedBox=true: boxes[1]==4 (normal: last dim)

// boxes/y supported dtypes (spec: fp16, fp32, bf16). shape_hw fixed int32.
static const std::initializer_list<op::DataType> BOXES_DTYPE_SUPPORT_LIST = {
    op::DataType::DT_FLOAT, op::DataType::DT_FLOAT16, op::DataType::DT_BF16};

static bool CheckNotNull(const aclTensor* boxes, const aclTensor* shapeHw, const aclTensor* y)
{
    OP_CHECK_NULL(boxes, return false);
    OP_CHECK_NULL(shapeHw, return false);
    OP_CHECK_NULL(y, return false);
    return true;
}

static bool CheckDtypeValid(const aclTensor* boxes, const aclTensor* shapeHw, const aclTensor* y)
{
    OP_CHECK(
        CheckType(boxes->GetDataType(), BOXES_DTYPE_SUPPORT_LIST),
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
            "aclnnNormalizeBBox", "boxes", op::ToString(boxes->GetDataType()).GetString(), "FLOAT, FLOAT16, BFLOAT16"),
        return false);
    OP_CHECK(shapeHw->GetDataType() == op::DataType::DT_INT32,
             OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON("aclnnNormalizeBBox", "shapeHw",
                                                   op::ToString(shapeHw->GetDataType()).GetString(), "INT32"),
             return false);
    OP_CHECK(
        y->GetDataType() == boxes->GetDataType(),
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON("aclnnNormalizeBBox", "y", op::ToString(y->GetDataType()).GetString(),
                                              op::ToString(boxes->GetDataType()).GetString()),
        return false);
    return true;
}

static bool CheckShape(const aclTensor* boxes, const aclTensor* shapeHw, bool reversedBox, const aclTensor* y)
{
    const op::Shape& boxesShape = boxes->GetViewShape();
    const op::Shape& shapeHwShape = shapeHw->GetViewShape();
    const op::Shape& yShape = y->GetViewShape();

    // boxes rank in [2, 8]: dim0=batch, coord=4 at last dim (normal) / dim1 (reversed), middle dims = num
    size_t boxesRank = boxesShape.GetDimNum();
    OP_CHECK(boxesRank >= BOXES_RANK_MIN && boxesRank <= BOXES_RANK_MAX,
             OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON("aclnnNormalizeBBox", "boxes", std::to_string(boxesRank) + "D",
                                                      "rank must be in [2, 8]"),
             return false);
    // shape_hw rank == 2
    OP_CHECK(shapeHwShape.GetDimNum() == SHAPE_HW_RANK,
             OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON("aclnnNormalizeBBox", "shapeHw",
                                                      std::to_string(shapeHwShape.GetDimNum()) + "D", "must be 2-D"),
             return false);
    // shape_hw[1] == 3
    OP_CHECK(shapeHwShape.GetDim(1) == SHAPE_HW_DIM1,
             OP_LOGE_FOR_INVALID_VALUE_WITH_REASON("aclnnNormalizeBBox", "shapeHw",
                                                   "dim1=" + std::to_string(shapeHwShape.GetDim(1)), "dim1 must be 3"),
             return false);
    // batch consistency: boxes[0] == shape_hw[0]
    OP_CHECK(
        boxesShape.GetDim(BATCH_DIM) == shapeHwShape.GetDim(BATCH_DIM),
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON("aclnnNormalizeBBox", "boxes, shapeHw",
                                               "boxes.batch=" + std::to_string(boxesShape.GetDim(BATCH_DIM)) +
                                                   ", shapeHw.batch=" + std::to_string(shapeHwShape.GetDim(BATCH_DIM)),
                                               "boxes batch must equal shapeHw batch"),
        return false);
    // coordinate dim == 4: reversedBox -> dim1, normal -> last dim (rank-1)
    size_t coordDim = reversedBox ? COORD_DIM_REVERSED : (boxesRank - 1);
    OP_CHECK(boxesShape.GetDim(coordDim) == COORD_NUM,
             OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                 "aclnnNormalizeBBox", "boxes",
                 "dim[" + std::to_string(coordDim) + "]=" + std::to_string(boxesShape.GetDim(coordDim)),
                 "boxes coord dim must be 4"),
             return false);
    // y shape must equal boxes shape
    OP_CHECK(yShape == boxesShape,
             OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON("aclnnNormalizeBBox", "y, boxes",
                                                    std::string("y=") + op::ToString(yShape).GetString() +
                                                        ", boxes=" + op::ToString(boxesShape).GetString(),
                                                    "y shape must equal boxes shape"),
             return false);
    return true;
}

static aclnnStatus CheckParams(const aclTensor* boxes, const aclTensor* shapeHw, bool reversedBox, const aclTensor* y)
{
    CHECK_RET(CheckNotNull(boxes, shapeHw, y), ACLNN_ERR_PARAM_NULLPTR);
    CHECK_RET(CheckDtypeValid(boxes, shapeHw, y), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckShape(boxes, shapeHw, reversedBox, y), ACLNN_ERR_PARAM_INVALID);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnNormalizeBBoxGetWorkspaceSize(const aclTensor* boxes, const aclTensor* shapeHw, bool reversedBox,
                                               aclTensor* y, uint64_t* workspaceSize, aclOpExecutor** executor)
{
    OP_CHECK_COMM_INPUT(workspaceSize, executor);

    L2_DFX_PHASE_1(aclnnNormalizeBBox, DFX_IN(boxes, shapeHw, reversedBox), DFX_OUT(y));

    // fixed: create executor
    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    // fixed: param check
    auto ret = CheckParams(boxes, shapeHw, reversedBox, y);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    // empty tensor fast-path: boxes empty (num==0) => y empty, nothing to compute.
    if (boxes->IsEmpty()) {
        *workspaceSize = uniqueExecutor->GetWorkspaceSize();
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    // fixed: make inputs contiguous
    auto boxesContiguous = l0op::Contiguous(boxes, uniqueExecutor.get());
    CHECK_RET(boxesContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto shapeHwContiguous = l0op::Contiguous(shapeHw, uniqueExecutor.get());
    CHECK_RET(shapeHwContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // L0 compute: y = boxes / [h,w,h,w] per batch
    auto opResult = l0op::NormalizeBBox(boxesContiguous, shapeHwContiguous, reversedBox, uniqueExecutor.get());
    CHECK_RET(opResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // fixed: copy result to (possibly non-contiguous) user output y
    auto viewCopyResult = l0op::ViewCopy(opResult, y, uniqueExecutor.get());
    CHECK_RET(viewCopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // fixed: fetch workspace size and transfer executor ownership
    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnNormalizeBBox(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnNormalizeBBox);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
