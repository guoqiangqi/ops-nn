/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file fused_mat_mul_infershape.cpp
 * \brief
 */
#include "error_util.h"
#include "log/log.h"
#include "common/op_host/matmul_common_infershape.h"
#include "runtime/infer_shape_context.h"
#include "register/op_impl_registry.h"
#include <algorithm>
using namespace gert;
namespace {
const int kMatMulX1Idx = 0;
const int kMatMulX2Idx = 1;
const int kMatMulX3Idx = 2;
const int kMatmulV2BiasShapeSize = 1;
const int kMatmulV2MinShapeSize = 2;
const int kMatmulV2MaxShapeSize = 3;
const int kMatmulV2ReluMaxShapeSize = 6;
const int kFusedMatMulX3Idx = 3;
const int kFusedMatMulAlphaIdx = 4;
const int kFusedMatMulBetaIdx = 5;
const int kInnerPreciseIdx = 4;
const int kOutputIdx = 0;
const int DIM_SIZE_TWO = 2;
const int64_t INNER_PRECISE_HIGH_PRECISION = 0;
const int64_t INNER_PRECISE_HIGH_PERFORMANCE = 1;
constexpr const char* FMM_WITH_SCALE_ADD_OP_TYPE = "fmm_with_scale_add";

const std::vector<const char*> kAllSupportedOpTypes = {
    "", "16cast32", "add", "mul", "gelu_erf", "gelu_tanh", "relu", "quant", "relu_quant", FMM_WITH_SCALE_ADD_OP_TYPE};
const std::vector<const char*> kSupportedBiasOpTypes = {"", "16cast32", "relu", "add", "mul", "quant", "relu_quant"};
const std::vector<const char*> kSupportedX3OpTypes = {"add", "mul", "quant", "relu_quant", FMM_WITH_SCALE_ADD_OP_TYPE};
const std::vector<const char*> kQuantOpTypes = {"quant", "relu_quant"};
const std::vector<const char*> kBroadcastBatchOpTypes = {"relu", "quant", "relu_quant"};

bool IsInSupportedOpTypes(const char* fusedOpType, const std::vector<const char*>& types)
{
    for (const auto& type : types) {
        if (type && fusedOpType && strcmp(fusedOpType, type) == 0) {
            return true;
        }
    }
    return false;
}

bool IsAbsentShape(const Shape* shape)
{
    return shape == nullptr || shape->GetDimNum() == 0;
}

bool IsScalarShape(const Shape* shape)
{
    return IsAbsentShape(shape) || shape->GetShapeSize() == 1;
}

ge::graphStatus InferShapeForFmmWithScaleAdd(InferShapeContext* context)
{
    OP_CHECK_IF(context == nullptr, CUBE_INNER_ERR_REPORT("FusedMatMul", "context is null"),
                return ge::GRAPH_FAILED);

    const Shape* x1Shape = context->GetInputShape(kMatMulX1Idx);
    const Shape* x2Shape = context->GetInputShape(kMatMulX2Idx);
    const Shape* biasShape = context->GetOptionalInputShape(kMatMulX3Idx);
    const Shape* x3Shape = context->GetOptionalInputShape(kFusedMatMulX3Idx);
    const Shape* alphaShape = context->GetOptionalInputShape(kFusedMatMulAlphaIdx);
    const Shape* betaShape = context->GetOptionalInputShape(kFusedMatMulBetaIdx);
    Shape* yShape = context->GetOutputShape(kOutputIdx);
    if (x1Shape == nullptr || x2Shape == nullptr || x3Shape == nullptr || yShape == nullptr) {
        CUBE_INNER_ERR_REPORT(context->GetNodeName(), "v2 required input or output shape is null");
        return ge::GRAPH_FAILED;
    }
    if (x1Shape->GetDimNum() != 3 || x2Shape->GetDimNum() != 3 || x3Shape->GetDimNum() != 3 ||
        !IsAbsentShape(biasShape) || !IsScalarShape(alphaShape) || !IsScalarShape(betaShape)) {
        CUBE_INNER_ERR_REPORT(context->GetNodeName(),
                              "v2 expects rank-3 x1/x2/x3, an absent bias, and scalar alpha/beta");
        return ge::GRAPH_FAILED;
    }

    const int64_t batch = x1Shape->GetDim(0);
    const int64_t m = x1Shape->GetDim(1);
    const int64_t k = x1Shape->GetDim(2);
    const int64_t n = x2Shape->GetDim(2);
    if (x2Shape->GetDim(0) != batch || x2Shape->GetDim(1) != k || x3Shape->GetDim(0) != batch ||
        x3Shape->GetDim(1) != m || x3Shape->GetDim(2) != n) {
        CUBE_INNER_ERR_REPORT(context->GetNodeName(),
                              "v2 input shapes do not satisfy [B,M,K]@[B,K,N] plus [B,M,N] x3");
        return ge::GRAPH_FAILED;
    }

    yShape->SetDimNum(3);
    yShape->SetDim(0, batch);
    yShape->SetDim(1, m);
    yShape->SetDim(2, n);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus CheckOptionalScaleTensor(InferShapeContext* context, int inputIdx, const char* inputName)
{
    auto tensor = context->GetOptionalInputDesc(inputIdx);
    if (tensor == nullptr) {
        return ge::GRAPH_SUCCESS;
    }

    auto shape = context->GetOptionalInputShape(inputIdx);
    OP_CHECK_IF(shape == nullptr, CUBE_INNER_ERR_REPORT(context->GetNodeName(), "shape of %s is null", inputName),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(shape->GetShapeSize() != 1,
                CUBE_INNER_ERR_REPORT(context->GetNodeName(), "%s must be a scalar or one-element tensor", inputName),
                return ge::GRAPH_FAILED);

    const ge::DataType dtype = tensor->GetDataType();
    OP_CHECK_IF(
        dtype != ge::DT_FLOAT && dtype != ge::DT_FLOAT16 && dtype != ge::DT_BF16,
        CUBE_INNER_ERR_REPORT(context->GetNodeName(), "%s dtype only supports float32/float16/bfloat16", inputName),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferShapeForFusedMatMul(InferShapeContext* context)
{
    OP_CHECK_IF(context == nullptr, CUBE_INNER_ERR_REPORT("FusedMatmul", "context is null"), return ge::GRAPH_FAILED);
    auto op_name = context->GetNodeName();
    auto shape_a = context->GetInputShape(kMatMulX1Idx);
    auto tensor_a = context->GetInputDesc(kMatMulX1Idx);
    auto shape_b = context->GetInputShape(kMatMulX2Idx);
    auto shape_bias = context->GetOptionalInputShape(kMatMulX3Idx);
    auto shape_c = context->GetOptionalInputShape(kFusedMatMulX3Idx);
    auto shape_out = context->GetOutputShape(kOutputIdx);
    auto attrs = context->GetAttrs();

    OP_CHECK_IF(
        shape_a == nullptr || shape_b == nullptr || shape_out == nullptr || attrs == nullptr || tensor_a == nullptr,
        CUBE_INNER_ERR_REPORT(op_name, "shape or attrs is null"), return ge::GRAPH_FAILED);
    const bool* trans_a = attrs->GetAttrPointer<bool>(kMatMulX1Idx);
    const bool* trans_b = attrs->GetAttrPointer<bool>(kMatMulX2Idx);
    const bool* enable_hf32 = attrs->GetAttrPointer<bool>(kMatMulX3Idx);
    const char* fused_op_type = attrs->GetAttrPointer<char>(kFusedMatMulX3Idx);
    const int64_t* inner_precise = attrs->GetAttrPointer<int64_t>(kInnerPreciseIdx);

    OP_CHECK_IF(trans_a == nullptr || trans_b == nullptr || enable_hf32 == nullptr || fused_op_type == nullptr ||
                    inner_precise == nullptr,
                CUBE_INNER_ERR_REPORT(op_name, "attribute is null"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(*inner_precise != INNER_PRECISE_HIGH_PRECISION && *inner_precise != INNER_PRECISE_HIGH_PERFORMANCE,
                CUBE_INNER_ERR_REPORT(op_name, "inner_precise only supports 0 or 1"), return ge::GRAPH_FAILED);

    ge::DataType dtype = tensor_a->GetDataType();
    OP_CHECK_IF(dtype == ge::DT_FLOAT && !(*enable_hf32),
                CUBE_INNER_ERR_REPORT(op_name, "fusedmatmul is only supported bf16/fp16/hf32, do not support fp32."),
                return ge::GRAPH_FAILED);
    if (strcmp(fused_op_type, FMM_WITH_SCALE_ADD_OP_TYPE) == 0) {
        return InferShapeForFmmWithScaleAdd(context);
    }
    // OpType合法性校验
    OP_CHECK_IF(
        !IsInSupportedOpTypes(fused_op_type, kAllSupportedOpTypes),
        CUBE_INNER_ERR_REPORT(
            op_name, "fusedOpType must be in the type of ''/16cast32/add/mul/gelu_erf/gelu_tanh/relu/quant/relu_quant"),
        return ge::GRAPH_FAILED);
    // 不支持bias的OpType拦截bias
    if (!IsInSupportedOpTypes(fused_op_type, kSupportedBiasOpTypes)) {
        OP_CHECK_IF(shape_bias != nullptr && shape_bias->GetDimNum() != 0,
                    CUBE_INNER_ERR_REPORT(op_name, "not support bias in fused_op_type gelu_erf/gelu_tanh"),
                    return ge::GRAPH_FAILED);
    }
    const bool is_quant_op = IsInSupportedOpTypes(fused_op_type, kQuantOpTypes);
    // 支持x3输入的OpType拦截x3为空
    if (IsInSupportedOpTypes(fused_op_type, kSupportedX3OpTypes)) {
        OP_CHECK_IF(
            shape_c == nullptr || shape_c->GetDimNum() == 0,
            CUBE_INNER_ERR_REPORT(op_name, "shape c must be valid when fused_op_type is add/mul/quant/relu_quant"),
            return ge::GRAPH_FAILED);
    } else {
        // 不支持x3输入的OpType拦截x3为非空
        OP_CHECK_IF(shape_c != nullptr && shape_c->GetDimNum() != 0,
                    CUBE_INNER_ERR_REPORT(
                        op_name, "shape c must have no data when fused_op_type is ''/16cast32/gelu_tanh/gelu_erf/relu"),
                    return ge::GRAPH_FAILED);
    }
    if (CheckOptionalScaleTensor(context, kFusedMatMulAlphaIdx, "alpha") != ge::GRAPH_SUCCESS ||
        CheckOptionalScaleTensor(context, kFusedMatMulBetaIdx, "beta") != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    OP_LOGD(context->GetNodeName(), "a_shape: %s, b_shape: %s, transpose_a: %d, transpose_b: %d",
            Shape2String(*shape_a).c_str(), Shape2String(*shape_b).c_str(), *trans_a, *trans_b);

    OP_LOGD(op_name, "check the input shape length.");
    int dim_a = shape_a->GetDimNum();
    int dim_b = shape_b->GetDimNum();
    const bool is_empty = strcmp(fused_op_type, "") == 0;
    const bool support_broadcast_batch = IsInSupportedOpTypes(fused_op_type, kBroadcastBatchOpTypes);
    const int max_dim = (is_empty || support_broadcast_batch) ? kMatmulV2ReluMaxShapeSize : kMatmulV2MaxShapeSize;
    const int dim_out = support_broadcast_batch ? std::max(dim_a, dim_b) : dim_a;
    OP_CHECK_IF(dim_a < kMatmulV2MinShapeSize || dim_b < kMatmulV2MinShapeSize || dim_a > max_dim || dim_b > max_dim ||
                    (!support_broadcast_batch && dim_a != dim_b),
                CUBE_INNER_ERR_REPORT(op_name, "input dim num[%d] [%d] is illegal!", dim_a, dim_b),
                return ge::GRAPH_FAILED);
    if (!support_broadcast_batch && is_empty) {
        for (int i = 0; i < dim_a - kMatmulV2MinShapeSize; ++i) {
            OP_CHECK_IF(shape_a->GetDim(i) != shape_b->GetDim(i),
                        CUBE_INNER_ERR_REPORT(
                            op_name,
                            "current fused op type only supports no-broadcast batch shape, but a batch dim[%d] "
                            "is %ld, b batch dim[%d] is %ld",
                            i, shape_a->GetDim(i), i, shape_b->GetDim(i)),
                        return ge::GRAPH_FAILED);
        }
    }

    int idx_m = *trans_a ? 0 : 1;
    int idx_k_a = *trans_a ? 1 : 0;
    int idx_k_b = *trans_b ? 0 : 1;
    int idx_n = *trans_b ? 1 : 0;

    int64_t a_m = shape_a->GetDim(dim_a - idx_m - 1);
    int64_t b_n = shape_b->GetDim(dim_b - idx_n - 1);
    int64_t a_k = shape_a->GetDim(dim_a - idx_k_a - 1);
    int64_t b_k = shape_b->GetDim(dim_b - idx_k_b - 1);

    OP_CHECK_IF(a_k != b_k,
                CUBE_INNER_ERR_REPORT(op_name, "The k-axis of a(%d) and b(%d) tensors must be the same", a_k, b_k),
                return ge::GRAPH_FAILED);

    if (shape_bias != nullptr && shape_bias->GetDimNum() != 0) {
        const size_t bias_dim = shape_bias->GetDimNum();
        if (bias_dim == 1) {
            OP_CHECK_IF(b_n != shape_bias->GetDim(0),
                        CUBE_INNER_ERR_REPORT(op_name, "The n(%d) tensors must be the same bias(%ld,)", b_n,
                                              shape_bias->GetDim(0)),
                        return ge::GRAPH_FAILED);
        } else if (bias_dim == DIM_SIZE_TWO) {
            OP_CHECK_IF(is_quant_op, CUBE_INNER_ERR_REPORT(op_name, "Only 1D bias is supported for quant/relu_quant"),
                        return ge::GRAPH_FAILED);
            OP_CHECK_IF(shape_bias->GetDim(0) != 1,
                        CUBE_INNER_ERR_REPORT(op_name, "The m(%ld) of bias must be 1", shape_bias->GetDim(0)),
                        return ge::GRAPH_FAILED);
            OP_CHECK_IF(shape_bias->GetDim(1) != b_n,
                        CUBE_INNER_ERR_REPORT(op_name, "The n(%d) tensors must be the same bias(%ld,)", b_n,
                                              shape_bias->GetDim(1)),
                        return ge::GRAPH_FAILED);
        } else {
            OP_LOGD(op_name, "input dim num[%zu] of bias is illegal", bias_dim);
            return ge::GRAPH_FAILED;
        }
    }

    if (shape_c != nullptr && shape_c->GetDimNum() != 0) {
        if (is_quant_op) {
            OP_CHECK_IF(shape_c->GetDimNum() != 1 || shape_c->GetShapeSize() != 1,
                        CUBE_INNER_ERR_REPORT(op_name, "shape c must be [1] when fused_op_type is quant/relu_quant"),
                        return ge::GRAPH_FAILED);
        } else {
            int dim_c = shape_c->GetDimNum();
            OP_LOGD(context->GetNodeName(), "c_shape: %s", Shape2String(*shape_c).c_str());
            OP_CHECK_IF(dim_c < kMatmulV2MinShapeSize || dim_c > kMatmulV2MaxShapeSize,
                        CUBE_INNER_ERR_REPORT(op_name, "input dim num[%d] is illegal!", dim_c),
                        return ge::GRAPH_FAILED);
            OP_CHECK_IF(dim_c == kMatmulV2MinShapeSize && (a_m != shape_c->GetDim(0) || b_n != shape_c->GetDim(1)),
                        CUBE_INNER_ERR_REPORT(op_name, "The m(%d), n(%d) tensors must be the same c(%ld, %ld)", a_m,
                                              b_n, shape_c->GetDim(0), shape_c->GetDim(1)),
                        return ge::GRAPH_FAILED);
            OP_CHECK_IF(dim_c == kMatmulV2MaxShapeSize &&
                            (dim_a != kMatmulV2MaxShapeSize ||
                             (shape_c->GetDim(0) != 1 && shape_c->GetDim(0) != shape_a->GetDim(0)) ||
                             a_m != shape_c->GetDim(1) || b_n != shape_c->GetDim(kMatMulX3Idx)),
                        CUBE_INNER_ERR_REPORT(op_name, "The shape c(%ld, %ld, %ld) is illgeal!", shape_c->GetDim(0),
                                              shape_c->GetDim(1), shape_c->GetDim(kMatMulX3Idx)),
                        return ge::GRAPH_FAILED);
        }
    }
    shape_out->SetDimNum(dim_out);
    if (support_broadcast_batch) {
        const int valid_offset = dim_out - std::min(dim_a, dim_b);
        const Shape& shape_long = dim_a < dim_b ? *shape_b : *shape_a;
        const Shape& shape_short = dim_a < dim_b ? *shape_a : *shape_b;
        for (int i = 0; i < valid_offset; ++i) {
            shape_out->SetDim(i, shape_long.GetDim(i));
        }
        for (int i = valid_offset; i < dim_out - kMatmulV2MinShapeSize; ++i) {
            int64_t batch_dim_out = 1;
            OP_CHECK_IF(!Ops::NN::BroadcastBatchDim(op_name, shape_short.GetDim(i - valid_offset), shape_long.GetDim(i),
                                                    batch_dim_out),
                        CUBE_INNER_ERR_REPORT(op_name, "failed to infer broadcast batch shape"),
                        return ge::GRAPH_FAILED);
            shape_out->SetDim(i, batch_dim_out);
        }
    } else {
        for (int i = 0; i < dim_out - kMatmulV2MinShapeSize; ++i) {
            shape_out->SetDim(i, shape_a->GetDim(i));
        }
    }
    shape_out->SetDim(dim_out - DIM_SIZE_TWO, a_m);
    shape_out->SetDim(dim_out - 1, b_n);

    OP_LOGI(op_name, "end infershape.");
    return ge::GRAPH_SUCCESS;
}

} // namespace

namespace Ops::NN::MatMul {
IMPL_OP_INFERSHAPE(FusedMatMul)
    .InferShape(InferShapeForFusedMatMul)
    .PrivateAttr("enable_uncache", (int64_t)0L)
    .PrivateAttr("fixed_shift_value", (int64_t)0L);
}
