/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <algorithm>
#include <vector>

#include "aclnn_transpose_batch_mat_mul.h"

#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/common_types.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/platform.h"
#include "log/log.h"
#include "matmul/common/op_host/log_format_util.h"

#include "aclnn_kernels/cast.h"
#include "aclnn_kernels/contiguous.h"
#include "level0/dot.h"
#include "level0/fill.h"
#include "matmul/common/op_host/op_api/matmul.h"
#include "matmul/common/op_host/math_util_nn.h"
#include "aclnn_kernels/reshape.h"
#include "aclnn_kernels/transdata.h"
#include "level0/unsqueeze.h"
#include "transpose_batch_mat_mul.h"

#include "matmul/common/op_host/op_api/cube_util.h"
#include "matmul/common/op_host/op_api/matmul_util.h"
#include "op_api/op_api_def_nn.h"

using namespace std;
using namespace op;
using namespace Ops::NN;
// Supported dtype combinations: {x1, x2, scale, out}.
// scale is optional; DT_UNDEFINED is used as a placeholder when it is omitted.
static const std::vector<std::vector<op::DataType>> DTYPE_SUPPORT_LIST_ND = {
    // x1,         x2,         scale,         out
    {DataType::DT_FLOAT16, DataType::DT_FLOAT16, DataType::DT_UNDEFINED, DataType::DT_FLOAT},
    {DataType::DT_FLOAT16, DataType::DT_FLOAT16, DataType::DT_UNDEFINED, DataType::DT_FLOAT16},
    {DataType::DT_FLOAT16, DataType::DT_FLOAT16, DataType::DT_UNDEFINED, DataType::DT_BF16},
    {DataType::DT_FLOAT16, DataType::DT_FLOAT16, DataType::DT_UNDEFINED, DataType::DT_INT8},
    {DataType::DT_FLOAT16, DataType::DT_FLOAT16, DataType::DT_INT64, DataType::DT_FLOAT},
    {DataType::DT_FLOAT16, DataType::DT_FLOAT16, DataType::DT_INT64, DataType::DT_FLOAT16},
    {DataType::DT_FLOAT16, DataType::DT_FLOAT16, DataType::DT_INT64, DataType::DT_BF16},
    {DataType::DT_FLOAT16, DataType::DT_FLOAT16, DataType::DT_INT64, DataType::DT_INT8},
    {DataType::DT_FLOAT16, DataType::DT_FLOAT16, DataType::DT_UINT64, DataType::DT_FLOAT},
    {DataType::DT_FLOAT16, DataType::DT_FLOAT16, DataType::DT_UINT64, DataType::DT_FLOAT16},
    {DataType::DT_FLOAT16, DataType::DT_FLOAT16, DataType::DT_UINT64, DataType::DT_BF16},
    {DataType::DT_FLOAT16, DataType::DT_FLOAT16, DataType::DT_UINT64, DataType::DT_INT8},
    {DataType::DT_BF16, DataType::DT_BF16, DataType::DT_UNDEFINED, DataType::DT_FLOAT},
    {DataType::DT_BF16, DataType::DT_BF16, DataType::DT_UNDEFINED, DataType::DT_FLOAT16},
    {DataType::DT_BF16, DataType::DT_BF16, DataType::DT_UNDEFINED, DataType::DT_BF16},
    {DataType::DT_BF16, DataType::DT_BF16, DataType::DT_UNDEFINED, DataType::DT_INT8},
    {DataType::DT_FLOAT, DataType::DT_FLOAT, DataType::DT_UNDEFINED, DataType::DT_FLOAT},
    {DataType::DT_FLOAT, DataType::DT_FLOAT, DataType::DT_UNDEFINED, DataType::DT_FLOAT16},
    {DataType::DT_FLOAT, DataType::DT_FLOAT, DataType::DT_UNDEFINED, DataType::DT_BF16},
    {DataType::DT_FLOAT, DataType::DT_FLOAT, DataType::DT_UNDEFINED, DataType::DT_INT8},
};
static const std::vector<std::vector<op::DataType>> DTYPE_SUPPORT_LIST_WEIGHTNZ = {
    // x1,         x2,         scale,         out
    {DataType::DT_FLOAT16, DataType::DT_FLOAT16, DataType::DT_UNDEFINED, DataType::DT_FLOAT16},
    {DataType::DT_FLOAT16, DataType::DT_FLOAT16, DataType::DT_UNDEFINED, DataType::DT_BF16},
    {DataType::DT_FLOAT16, DataType::DT_FLOAT16, DataType::DT_UNDEFINED, DataType::DT_INT8},
    {DataType::DT_FLOAT16, DataType::DT_FLOAT16, DataType::DT_INT64, DataType::DT_FLOAT16},
    {DataType::DT_FLOAT16, DataType::DT_FLOAT16, DataType::DT_INT64, DataType::DT_BF16},
    {DataType::DT_FLOAT16, DataType::DT_FLOAT16, DataType::DT_INT64, DataType::DT_INT8},
    {DataType::DT_FLOAT16, DataType::DT_FLOAT16, DataType::DT_UINT64, DataType::DT_FLOAT16},
    {DataType::DT_FLOAT16, DataType::DT_FLOAT16, DataType::DT_UINT64, DataType::DT_BF16},
    {DataType::DT_FLOAT16, DataType::DT_FLOAT16, DataType::DT_UINT64, DataType::DT_INT8},
    {DataType::DT_BF16, DataType::DT_BF16, DataType::DT_UNDEFINED, DataType::DT_FLOAT16},
    {DataType::DT_BF16, DataType::DT_BF16, DataType::DT_UNDEFINED, DataType::DT_BF16},
    {DataType::DT_BF16, DataType::DT_BF16, DataType::DT_UNDEFINED, DataType::DT_INT8},
};
static constexpr size_t EXPECTED_DIM = 3;
static constexpr int EXPECTED_NZ_DIM = 5;

static constexpr int SUPPORTED_INNER_AXIS = 65536;

inline static bool CheckNotNull(const aclTensor* x1, const aclTensor* x2, const aclTensor* out,
                                const aclIntArray* permX1, const aclIntArray* permX2, const aclIntArray* permY)
{
    OP_CHECK_NULL(x1, return false);
    OP_CHECK_NULL(x2, return false);
    OP_CHECK_NULL(out, return false);
    OP_CHECK_NULL(permX1, return false);
    OP_CHECK_NULL(permX2, return false);
    OP_CHECK_NULL(permY, return false);
    return true;
}

inline static bool CheckDtypeValid(const aclTensor* x1, const aclTensor* x2, const aclTensor* scale,
                                   const aclTensor* out)
{
    if (x1->GetDataType() != x2->GetDataType()) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "x1's dtype [%s] and x2's dtype [%s] are not equal.",
                op::ToString(x1->GetDataType()).GetString(), op::ToString(x2->GetDataType()).GetString());
        return false;
    }
    bool isWeightNz = (ge::GetPrimaryFormat(x2->GetStorageFormat()) == Format::FORMAT_FRACTAL_NZ);
    auto npuArch = GetCurrentPlatformInfo().GetCurNpuArch();
    // Handle weight NZ format specific checks
    if (isWeightNz && (npuArch != NpuArch::DAV_2201) && !IsNpuArch3510Series()) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "TransposeBatchMatMulWeightNz is unsupported by the current SOC version [%s].",
                op::ToString(GetCurrentPlatformInfo().GetSocVersion()).GetString());
        return false;
    }
    // x1/x2/scale/out must match a supported combination; DT_UNDEFINED is used when scale is absent.
    std::vector<op::DataType> dtypeComb = {x1->GetDataType(), x2->GetDataType(),
                                           scale == nullptr ? DataType::DT_UNDEFINED : scale->GetDataType(),
                                           out->GetDataType()};
    const auto& dtypeSupportList = isWeightNz ? DTYPE_SUPPORT_LIST_WEIGHTNZ : DTYPE_SUPPORT_LIST_ND;
    bool isDtypeCombSupported = false;
    for (const auto& supportedComb : dtypeSupportList) {
        if (std::equal(dtypeComb.begin(), dtypeComb.end(), supportedComb.begin())) {
            isDtypeCombSupported = true;
            break;
        }
    }
    if (!isDtypeCombSupported) {
        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
            "aclnnTransposeBatchMatMulGetWorkspaceSize", "x1, x2, scale, out",
            Ops::NN::FormatString("x1[%s], x2[%s], scale[%s], out[%s]", op::ToString(x1->GetDataType()).GetString(),
                                  op::ToString(x2->GetDataType()).GetString(),
                                  scale == nullptr ? "null" : op::ToString(scale->GetDataType()).GetString(),
                                  op::ToString(out->GetDataType()).GetString())
                .c_str(),
            Ops::NN::FormatString("The dtype combination of %s must be in the supported combination list",
                                  "x1, x2, scale, out")
                .c_str());
        return false;
    }
    // DTYPE_SUPPORT_LIST_WEIGHTNZ already covers combinations such as {fp16, bf16/int8 out}, and the tail of the
    // graph casts to out dtype via l0op::Cast. The previous hard x1==out check on DAV_2201 contradicted the
    // combination whitelist and blocked the documented bf16/int8 output path, so that redundant check is removed.
    return true;
}

inline static bool CheckScaleValid(const aclTensor* scale, int64_t batch, int64_t n)
{
    if (scale != nullptr) {
        OP_LOGD("scale %s", op::ToString(scale->GetViewShape()).GetString());
        auto dimTensorScale = scale->GetViewShape().GetDimNum();
        int64_t scaleDim = scale->GetViewShape().GetDim(0);
        if (ops::FloorDiv(INT64_MAX, batch) < n) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "batch * N > INT64_MAX");
            return false;
        }
        if ((dimTensorScale != 1) || (scaleDim != batch * n)) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                    "dimTensorScale[%zu] != 1 or the length of the first dim of scale != batch * N", dimTensorScale);
            return false;
        }
        if (!IsNpuArch3510Series() && scaleDim >= SUPPORTED_INNER_AXIS) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "batch * N should be less than 65536.");
            return false;
        }
    }
    return true;
}

namespace {
static bool CheckPermLimit(const aclIntArray* permX1, const aclIntArray* permX2, const aclIntArray* permY)
{
    auto x1SupportTranspose = ((*permX1)[0] == 1 && (*permX1)[1] == 0 && (*permX1)[2] == 2) ||
                              ((*permX1)[0] == 0 && (*permX1)[1] == 1 && (*permX1)[2] == 2);
    auto x2SupportTranspose = ((*permX2)[0] == 0 && (*permX2)[1] == 1 && (*permX2)[2] == 2) ||
                              ((*permX2)[0] == 0 && (*permX2)[1] == 2 && (*permX2)[2] == 1);
    auto ySupportTranspose = ((*permY)[0] == 1 && (*permY)[1] == 0 && (*permY)[2] == 2);
    if (!x1SupportTranspose) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "the perm of x1 should be [0, 1, 2] or [1, 0, 2].");
        return false;
    }
    if (!x2SupportTranspose) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "the perm of x2 should be [0, 1, 2] or [0, 2, 1].");
        return false;
    }
    if (!ySupportTranspose) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "the perm of y should be [1, 0, 2].");
        return false;
    }
    return true;
}
} // namespace

static bool CheckShapeValid(const aclTensor* x1, const aclTensor* x2, const aclTensor* scale, const aclIntArray* permX1,
                            const aclIntArray* permX2, const aclIntArray* permY, int32_t batchSplitFactor)
{
    if (!CheckPermLimit(permX1, permX2, permY)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "the perm is invalid.");
        return false;
    }
    op::Shape x1Shape = x1->GetViewShape();
    op::Shape x2Shape = x2->GetViewShape();
    int64_t x1KDim = x1->GetViewShape().GetDim((*permX1)[2]);
    int64_t x2KDim = x2->GetViewShape().GetDim((*permX2)[1]);
    int64_t batchNum = x2->GetViewShape().GetDim((*permX2)[0]);
    int64_t N = x2->GetViewShape().GetDim((*permX2)[2]);

    if (x1KDim != x2KDim) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "The k-axis of the two inputs are different %s, %s",
                op::ToString(x1Shape).GetString(), op::ToString(x2Shape).GetString());
        return false;
    }

    if (!IsNpuArch3510Series()) {
        auto x1NeedTranspose = ((*permX1)[0] == 1 && (*permX1)[1] == 0 && (*permX1)[2] == 2);
        auto x2NeedTranspose = ((*permX2)[0] == 0 && (*permX2)[1] == 2 && (*permX2)[2] == 1);
        auto isWeightNz = (ge::GetPrimaryFormat(x2->GetStorageFormat()) == Format::FORMAT_FRACTAL_NZ);
        if (N >= SUPPORTED_INNER_AXIS || batchNum >= SUPPORTED_INNER_AXIS) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Batch and N should be less than 65536.");
            return false;
        }
        // In the weightNZ case permX1=[0,1,2] used to be rejected only by tiling; reject it early as invalid params.
        if (isWeightNz && !x1NeedTranspose) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "When x2 is FRACTAL_NZ, permX1 only supports [1, 0, 2].");
            return false;
        }
        // With weightNZ, permX2=[0,2,1] returns success but leaves out entirely unwritten; reject it as invalid params.
        if (isWeightNz && x2NeedTranspose) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "When x2 is FRACTAL_NZ, permX2 only supports [0, 1, 2].");
            return false;
        }
        if (!x1NeedTranspose && x1KDim >= SUPPORTED_INNER_AXIS) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "When x1 is not transposed([B,M,K]), K should be less than 65536.");
            return false;
        }
        if (x1NeedTranspose) {
            // Guard against int64 overflow: batchNum is already below 65536, so only a too-large K needs handling.
            bool batchMulKOverflow = x1KDim > 0 && batchNum > INT64_MAX / x1KDim;
            int64_t batchMulK = batchMulKOverflow ? INT64_MAX : batchNum * x1KDim;
            if (x1KDim >= SUPPORTED_INNER_AXIS || batchMulK >= SUPPORTED_INNER_AXIS) {
                if (scale != nullptr || batchSplitFactor != 1) {
                    OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                            "When x1 is transposed([M,B,K]) and Batch * K > 65535, input scale or "
                            "batchSplitFactor != 1 are not supported.");
                    return false;
                }
                // WeightNz returns success but leaves out entirely unwritten in this case; the ND path stays allowed.
                if (isWeightNz) {
                    OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                            "When x1 is transposed([M,B,K]) and x2 is FRACTAL_NZ, Batch * K should be less than "
                            "65536, now is [%ld].",
                            batchMulK);
                    return false;
                }
            }
        }
        if (x2NeedTranspose && (scale != nullptr || batchSplitFactor != 1 || !x1NeedTranspose)) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "When x2 is transposed, input scale or batchSplitFactor != 1 are not "
                                             "supported, permX1 must be [1,0,2].");
            return false;
        }
    }

    return CheckScaleValid(scale, batchNum, N);
}

static inline bool CheckMathType(const aclTensor* x1, const aclTensor* x2, int8_t cubeMathType)
{
    bool x1Float = x1->GetDataType() == DataType::DT_FLOAT;
    bool x2Float = x2->GetDataType() == DataType::DT_FLOAT;
    auto promoteType = x1Float || x2Float ? DataType::DT_FLOAT : x1->GetDataType();
    return CheckCubeMathTypeForMm(promoteType, cubeMathType);
}

static inline bool CheckNzStorageShape(const aclTensor* x2)
{
    op::Shape x2Shape = x2->GetViewShape();
    auto storageShape = x2->GetStorageShape();
    auto storageShapeDim = storageShape.GetDimNum();
    if (x2Shape[1] == 1 || x2Shape[2] == 1) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "The k-axis or n-axis cannot be 1 when the format is nz.");
        return false;
    }
    OP_CHECK(
        storageShapeDim == EXPECTED_NZ_DIM,
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Only supports x2 storageShapeDim is 5, which is [%zu].", storageShapeDim),
        return false);
    return true;
}

inline static aclnnStatus CheckParams(const aclTensor* x1, const aclTensor* x2, const aclTensor* scale, aclTensor* out,
                                      const aclIntArray* permX1, const aclIntArray* permX2, const aclIntArray* permY,
                                      int8_t cubeMathType, int32_t batchSplitFactor)
{
    CHECK_RET(CheckNotNull(x1, x2, out, permX1, permX2, permY), ACLNN_ERR_PARAM_NULLPTR);
    // x1 and x2 must be 3-D.
    if ((x1->GetViewShape().GetDimNum() != EXPECTED_DIM) || (x2->GetViewShape().GetDimNum() != EXPECTED_DIM)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "The dims of the two inputs should be 3, now they are %s and %s",
                op::ToString(x1->GetViewShape()).GetString(), op::ToString(x2->GetViewShape()).GetString());
        return ACLNN_ERR_PARAM_INVALID;
    }
    // perm must contain 3 elements.
    if (permX1->Size() != EXPECTED_DIM || permX2->Size() != EXPECTED_DIM || permY->Size() != EXPECTED_DIM) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "The perm parameter must be three-dimensional.");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (IsNpuArch3510Series() && cubeMathType == -1) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            "aclnnTransposeBatchMatMulGetWorkspaceSize", "cubeMathType",
            Ops::NN::FormatString("%d", cubeMathType).c_str(),
            Ops::NN::FormatString("In %s case, the value of %s cannot be %s",
                                  "DAV_3510 or DAV_9201 or DAV_9202 architecture", "cubeMathType", "-1")
                .c_str());
        return ACLNN_ERR_PARAM_INVALID;
    }
    CHECK_RET(CheckMathType(x1, x2, cubeMathType), ACLNN_ERR_PARAM_INVALID);
    if (scale != nullptr && batchSplitFactor != 1) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "batchSplitFactor should be 1 when the scale is not null.");
        return ACLNN_ERR_PARAM_INVALID;
    }
    // x1 and out must not be in FRACTAL_NZ format.
    if (ge::GetPrimaryFormat(x1->GetStorageFormat()) == Format::FORMAT_FRACTAL_NZ ||
        ge::GetPrimaryFormat(out->GetStorageFormat()) == Format::FORMAT_FRACTAL_NZ) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Format of x1 or out cannot be FORMAT_FRACTAL_NZ.");
        return ACLNN_ERR_PARAM_INVALID;
    }
    CHECK_RET(CheckDtypeValid(x1, x2, scale, out), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckShapeValid(x1, x2, scale, permX1, permX2, permY, batchSplitFactor), ACLNN_ERR_PARAM_INVALID);

    if (batchSplitFactor <= 0) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "batchSplitFactor[%d] should be greater than 0.", batchSplitFactor);
        return ACLNN_ERR_PARAM_INVALID;
    }

    if (batchSplitFactor > 1 && x1->GetViewShape().GetDim((*permX1)[0]) % batchSplitFactor != 0) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "batchSplitFactor[%d] should be factor of batch[%ld]", batchSplitFactor,
                x1->GetViewShape().GetDim((*permX1)[0]));
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (x2->GetStorageFormat() == Format::FORMAT_FRACTAL_NZ) {
        CHECK_RET(CheckNzStorageShape(x2), ACLNN_ERR_PARAM_INVALID);
    }
    return ACLNN_SUCCESS;
}

static const aclTensor* BuildTransposeBatchMatMulGraph(const aclTensor* x1, const aclTensor* x2, const aclTensor* scale,
                                                       const aclIntArray* permX1, const aclIntArray* permX2,
                                                       const aclIntArray* permY, int8_t cubeMathType,
                                                       int32_t batchSplitFactor, aclOpExecutor* executor)
{
    // Make the tensors contiguous.
    auto contiguousX1 = l0op::Contiguous(x1, executor);
    OP_CHECK(contiguousX1 != nullptr,
             OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "The input x1 preprocess failed, contiguous return nullptr."),
             return nullptr);
    auto reformX1 = l0op::ReFormat(contiguousX1, op::Format::FORMAT_ND);
    OP_CHECK(reformX1 != nullptr,
             OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "The input x1 preprocess failed, reformat return nullptr."),
             return nullptr);

    auto contiguousX2 = l0op::Contiguous(x2, executor);
    OP_CHECK(contiguousX2 != nullptr,
             OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "The input x2 preprocess failed, contiguous return nullptr."),
             return nullptr);
    auto reformX2 = l0op::ReFormat(contiguousX2, op::Format::FORMAT_ND);
    OP_CHECK(reformX2 != nullptr,
             OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "The input x2 preprocess failed, reformat return nullptr."),
             return nullptr);

    // Make scale contiguous and convert its dtype.
    auto contiguousScale = scale;
    if (contiguousScale != nullptr) {
        contiguousScale = l0op::Contiguous(scale, executor);
        OP_CHECK(contiguousScale != nullptr,
                 OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "The input scale preprocess failed, contiguous return nullptr."),
                 return nullptr);
    }

    // Build the matmul graph.
    return l0op::TransposeBatchMatMul(reformX1, reformX2, nullptr, contiguousScale, permX1, permX2, permY,
                                      cubeMathType == USE_HF32, batchSplitFactor, executor);
}

static const aclTensor* BuildTransposeBatchMatMulWeightNzGraph(const aclTensor* x1, const aclTensor* x2,
                                                               const aclTensor* scale, const aclIntArray* permX1,
                                                               const aclIntArray* permX2, const aclIntArray* permY,
                                                               int8_t cubeMathType, int32_t batchSplitFactor,
                                                               aclOpExecutor* executor)
{
    // Make the tensors contiguous.
    auto contiguousX1 = l0op::Contiguous(x1, executor);
    OP_CHECK(contiguousX1 != nullptr,
             OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "The input x1 preprocess failed, contiguous return nullptr."),
             return nullptr);
    auto reformX1 = l0op::ReFormat(contiguousX1, op::Format::FORMAT_ND);
    OP_CHECK(reformX1 != nullptr,
             OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "The input x1 preprocess failed, reformat return nullptr."),
             return nullptr);

    // Pass through the original tensor.
    auto contiguousX2 = l0op::Contiguous(x2, executor);
    OP_CHECK(contiguousX2 != nullptr,
             OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "The input x2 preprocess failed, contiguous return nullptr."),
             return nullptr);

    // Refresh the storage shape for weight NZ.
    if (x2->GetStorageFormat() == op::Format::FORMAT_FRACTAL_NZ) {
        contiguousX2->SetStorageShape(x2->GetStorageShape());
    }

    // Make scale contiguous and convert its dtype.
    auto contiguousScale = scale;
    if (contiguousScale != nullptr) {
        contiguousScale = l0op::Contiguous(scale, executor);
        OP_CHECK(contiguousScale != nullptr,
                 OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "The input scale preprocess failed, contiguous return nullptr."),
                 return nullptr);
    }

    // Build the matmul graph.
    return l0op::TransposeBatchMatMul(reformX1, contiguousX2, nullptr, contiguousScale, permX1, permX2, permY,
                                      cubeMathType == USE_HF32, batchSplitFactor, executor);
}

aclnnStatus aclnnTransposeBatchMatMulGetWorkspaceSize(const aclTensor* x1, const aclTensor* x2, const aclTensor* bias,
                                                      const aclTensor* scale, const aclIntArray* permX1,
                                                      const aclIntArray* permX2, const aclIntArray* permY,
                                                      int8_t cubeMathType, const int32_t batchSplitFactor,
                                                      aclTensor* out, uint64_t* workspaceSize, aclOpExecutor** executor)
{
    L2_DFX_PHASE_1(aclnnTransposeBatchMatMul,
                   DFX_IN(x1, x2, bias, scale, permX1, permX2, permY, cubeMathType, batchSplitFactor), DFX_OUT(out));

    // Create the op executor.
    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    // Route cubeMathType 4 to 0 because this API does not support cubeMathType=4.
    cubeMathType = routeCubeMathType4ToCubeMathType0DAV_2201(cubeMathType);

    // Check input parameters.
    auto ret = CheckParams(x1, x2, scale, out, permX1, permX2, permY, cubeMathType, batchSplitFactor);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    // Handle empty tensors.
    if (x1->IsEmpty() || x2->IsEmpty()) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "empty tensor is not supported.");
        return ACLNN_ERR_PARAM_INVALID;
    }

    if (bias != nullptr) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "The bias is not supported in TBMM.");
        return ACLNN_ERR_PARAM_INVALID;
    }

    // Build the matmul graph.
    const aclTensor* tbmmOut = nullptr;
    tbmmOut = BuildTransposeBatchMatMulGraph(x1, x2, scale, permX1, permX2, permY, cubeMathType, batchSplitFactor,
                                             uniqueExecutor.get());
    CHECK_RET(tbmmOut != nullptr, ACLNN_ERR_PARAM_INVALID);

    if (tbmmOut->IsEmpty()) {
        *workspaceSize = 0;
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    tbmmOut = l0op::Cast(tbmmOut, out->GetDataType(), uniqueExecutor.get());
    CHECK_RET(tbmmOut != nullptr, ACLNN_ERR_PARAM_INVALID);
    auto viewCopyResult = l0op::ViewCopy(tbmmOut, out, uniqueExecutor.get());
    CHECK_RET(viewCopyResult != nullptr, ACLNN_ERR_PARAM_INVALID);

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnTransposeBatchMatMul(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                      const aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnTransposeBatchMatMul);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

aclnnStatus aclnnTransposeBatchMatMulWeightNzGetWorkspaceSize(const aclTensor* x1, const aclTensor* x2,
                                                              const aclTensor* bias, const aclTensor* scale,
                                                              const aclIntArray* permX1, const aclIntArray* permX2,
                                                              const aclIntArray* permY, int8_t cubeMathType,
                                                              const int32_t batchSplitFactor, aclTensor* out,
                                                              uint64_t* workspaceSize, aclOpExecutor** executor)
{
    L2_DFX_PHASE_1(aclnnTransposeBatchMatMulWeightNz,
                   DFX_IN(x1, x2, bias, scale, permX1, permX2, permY, cubeMathType, batchSplitFactor), DFX_OUT(out));

    // Create the op executor.
    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    // Route cubeMathType 4 to 0 because this API does not support cubeMathType=4.
    cubeMathType = routeCubeMathType4ToCubeMathType0DAV_2201(cubeMathType);

    // Check input parameters.
    auto ret = CheckParams(x1, x2, scale, out, permX1, permX2, permY, cubeMathType, batchSplitFactor);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    // x2 format must be NZ
    if (ge::GetPrimaryFormat(x2->GetStorageFormat()) != Format::FORMAT_FRACTAL_NZ) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Format of x2 must be FRACTAL_NZ, actual is %s.",
                op::ToString(x2->GetStorageFormat()).GetString());
        return ACLNN_ERR_PARAM_INVALID;
    }

    // Handle empty tensors.
    if (x1->IsEmpty() || x2->IsEmpty()) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "empty tensor is not supported by the WeightNz interface.");
        return ACLNN_ERR_PARAM_INVALID;
    }

    if (bias != nullptr) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "The bias is not supported in TBMM.");
        return ACLNN_ERR_PARAM_INVALID;
    }

    // Build the matmul graph.
    const aclTensor* tbmmOut = nullptr;
    tbmmOut = BuildTransposeBatchMatMulWeightNzGraph(x1, x2, scale, permX1, permX2, permY, cubeMathType,
                                                     batchSplitFactor, uniqueExecutor.get());
    CHECK_RET(tbmmOut != nullptr, ACLNN_ERR_PARAM_INVALID);

    if (tbmmOut->IsEmpty()) {
        *workspaceSize = 0;
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    tbmmOut = l0op::Cast(tbmmOut, out->GetDataType(), uniqueExecutor.get());
    CHECK_RET(tbmmOut != nullptr, ACLNN_ERR_PARAM_INVALID);
    auto viewCopyResult = l0op::ViewCopy(tbmmOut, out, uniqueExecutor.get());
    CHECK_RET(viewCopyResult != nullptr, ACLNN_ERR_PARAM_INVALID);

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnTransposeBatchMatMulWeightNz(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                              const aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnTransposeBatchMatMulWeightNz);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}
