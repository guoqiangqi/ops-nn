/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*!
 * \file matmul_common_infershape.cpp
 * \brief
 */
#include "matmul_common_infershape.h"

using namespace gert;
namespace {
#define CHECK(cond, log_func, return_expr) \
    do {                                   \
        if (cond) {                        \
            log_func;                      \
            return_expr;                   \
        }                                  \
    } while (0)

constexpr size_t BATCH_MATMUL_MIN_SHAPE_SIZE = 2;
constexpr size_t BATCH_MATMUL_MAX_SHAPE_SIZE = 8;
constexpr size_t BATCH_MATMUL_BIAS_IDX = 2; // input_bias index is different with op_type
constexpr size_t BATCH_MATMUL_FIXPIPE_BIAS_IDX = 3;
constexpr int64_t UNKONW_DIM = -1;
constexpr int64_t UNKONW_DIM_NUM = -2;

bool CheckIsUnkownDimNum(const gert::Shape& shape)
{
    return shape.GetDimNum() == 1 && shape.GetDim(0) == UNKONW_DIM_NUM;
}

class InferShapeBatchMatMul
{
public:
    InferShapeBatchMatMul(
        gert::InferShapeContext* context, const Shape& input_shape_a, const Shape& input_shape_b, bool input_trans_a,
        bool input_trans_b, size_t batch_matmul_bias_index = BATCH_MATMUL_BIAS_IDX)
        : op_name(context->GetNodeName()),
          shape_a(input_shape_a),
          shape_b(input_shape_b),
          trans_a(input_trans_a),
          trans_b(input_trans_b),
          shape_out(*(context->GetOutputShape(0))),
          shape_bias(context->GetOptionalInputShape(batch_matmul_bias_index))
    {
        num_dima = shape_a.GetDimNum();
        num_dimb = shape_b.GetDimNum();
        num_dim = std::max(num_dima, num_dimb);
        num_dim_bias = 0;
        if (shape_bias != nullptr) {
            num_dim_bias = shape_bias->GetDimNum();
            num_dim = std::max(num_dim, num_dim_bias);
        }
        shape_out.SetDimNum(num_dim);
    };

    InferShapeBatchMatMul(gert::InferShapeContext* context, const Shape& input_shape_a, const Shape& input_shape_b)
        : op_name(context->GetNodeName()),
          shape_a(input_shape_a),
          shape_b(input_shape_b),
          shape_out(*(context->GetOutputShape(0)))
    {
        shape_bias = context->GetOptionalInputShape(BATCH_MATMUL_FIXPIPE_BIAS_IDX);
        num_dima = shape_a.GetDimNum();
        num_dimb = shape_b.GetDimNum();
        num_dim = std::max(num_dima, num_dimb);
        auto attrs = context->GetAttrs();
        trans_a = *(attrs->GetAttrPointer<bool>(0));
        trans_b = *(attrs->GetAttrPointer<bool>(1));
        num_dim_bias = 0;
        if (shape_bias != nullptr) {
            num_dim_bias = shape_bias->GetDimNum();
            num_dim = std::max(num_dim, num_dim_bias);
        }
        shape_out.SetDimNum(num_dim);
    };

    ~InferShapeBatchMatMul(){};
    bool InferShape();

protected:
    bool InferBatch() const;
    bool InferBias();

    size_t num_dim;
    size_t num_dima;
    size_t num_dimb;
    size_t num_dim_bias;

    const char* op_name;
    const Shape& shape_a;
    const Shape& shape_b;
    bool trans_a;
    bool trans_b;
    Shape& shape_out;
    const Shape* shape_bias;
};

static void CopyOutShapeFromInputShape(const Shape& shape_in, Shape& shape_out, int64_t valid_offset)
{
    for (auto i = 0; i < valid_offset; ++i) {
        shape_out.SetDim(i, shape_in.GetDim(i));
    }
}

bool InferShapeBatchMatMul::InferBatch() const
{
    auto valid_offset = num_dim - std::min(num_dima, num_dimb);
    const Shape& shape_long = num_dima < num_dimb ? shape_b : shape_a;
    const Shape& shape_short = num_dima < num_dimb ? shape_a : shape_b;
    int64_t shape_value_long;
    int64_t shape_value_short;

    CopyOutShapeFromInputShape(shape_long, shape_out, valid_offset);
    // use index - 2 to get index of m
    for (auto i = valid_offset; i < num_dim - 2; ++i) {
        shape_value_short = shape_short.GetDim(i - valid_offset);
        shape_value_long = shape_long.GetDim(i);
        if (shape_value_short > 1 && shape_value_long > 1 && shape_value_short != shape_value_long) {
            return false;
        }
        shape_out.SetDim(i, std::max(shape_value_short, shape_value_long));
    }
    return true;
}

static bool BroadcastBatchDim(const char* op_name, const int64_t dim_a, const int64_t dim_b, int64_t& dim)
{
    if (dim_a > 1 && dim_b > 1) {
        CHECK(
            dim_a != dim_b,
            CUBE_INNER_ERR_REPORT(op_name, "[InferShape] dimensions a(%ld) and b(%ld) must be equal", dim_a, dim_b),
            return false);

        dim = dim_a;
        return true;
    }

    dim = std::max(dim_a, dim_b);
    return true;
}

static bool InferNWithBias(const char* op_name, const int64_t bias_n, const int64_t out_n, int64_t& n)
{
    if (bias_n > 0 && out_n > 0) {
        CHECK(
            bias_n != out_n,
            CUBE_INNER_ERR_REPORT(
                op_name, "[InferShape] dimensions bias_n(%ld) and out_n(%ld) must be equal", bias_n, out_n),
            return false);
        n = bias_n;
        return true;
    }
    if (out_n == UNKONW_DIM && bias_n > 0) {
        n = bias_n;
        return true;
    }
    if (out_n == UNKONW_DIM && bias_n == UNKONW_DIM) {
        n = UNKONW_DIM;
        return true;
    }

    return false;
}

bool InferShapeBatchMatMul::InferBias()
{
    int64_t shape_value_out = shape_out.GetDim(num_dim - 1);
    // 1) shape_bias = {}
    CHECK(num_dim_bias == 0, CUBE_INNER_ERR_REPORT(op_name, "[InferShape] bias dims number is zero"), return true);
    CHECK(shape_bias->GetShapeSize() == 0, OP_LOGI(op_name, "[InferShape] bias shape size is zero"), return true);

    // 2) infer n with bias
    CHECK(
        !InferNWithBias(
            op_name, shape_bias->GetDim(num_dim_bias - 1), shape_out.GetDim(num_dim - 1), shape_value_out),
        CUBE_INNER_ERR_REPORT(op_name, "[InferShape] failed to infer N dim with bias"), return false);

    shape_out.SetDim(num_dim - 1, shape_value_out);

    // 3) infer batch with bias
    auto valid_offset = num_dim - std::min(num_dim_bias, std::max(num_dima, num_dimb));
    if (num_dim_bias < num_dim) {
        // stop before num_dim - 2 so as to avoid traversing axis m, n
        for (auto i = valid_offset; i < num_dim - 2; ++i) {
            CHECK(
                !BroadcastBatchDim(op_name, shape_bias->GetDim(i - valid_offset), shape_out.GetDim(i), shape_value_out),
                CUBE_INNER_ERR_REPORT(op_name, "[InferShape] failed to broadcast batch dim"), return false);

            shape_out.SetDim(i, shape_value_out);
        }
        return true;
    }
    CopyOutShapeFromInputShape(*shape_bias, shape_out, valid_offset);
    // stop before num_dim - 2 so as to avoid traversing axis m, n
    for (auto i = valid_offset; i < num_dim - 2; ++i) {
        CHECK(
            !BroadcastBatchDim(op_name, shape_bias->GetDim(i), shape_out.GetDim(i - valid_offset), shape_value_out),
            CUBE_INNER_ERR_REPORT(op_name, "[InferShape] failed to broadcast batch dim"), return false);

        shape_out.SetDim(i, shape_value_out);
    }
    return true;
}

bool InferShapeBatchMatMul::InferShape()
{
    if (shape_a.GetDimNum() < BATCH_MATMUL_MIN_SHAPE_SIZE || shape_b.GetDimNum() < BATCH_MATMUL_MIN_SHAPE_SIZE) {
        CHECK(
            !InferBatch(), CUBE_INNER_ERR_REPORT(op_name, "[InferShape] Failed to x1/x2 dim num less than 2."),
            return false);
        return false;
    }
    if (shape_a.GetDim(0) < UNKONW_DIM_NUM || shape_b.GetDim(0) < UNKONW_DIM_NUM) {
        CUBE_INNER_ERR_REPORT(op_name, "[InferShape] Failed to x1/x2 first dim less than -2.");
        return false;
    }
    // using index - 2 to get m_dim
    size_t idx_m = num_dima - 2;
    size_t idx_k_a = num_dima - 1;
    // using index - 2 to get k_dim
    size_t idx_k_b = num_dimb - 2;
    size_t idx_n = num_dimb - 1;
    if (trans_a) {
        idx_m = num_dima - 1;
        // using index - 2 to get k_dim
        idx_k_a = num_dima - 2;
    }
    if (trans_b) {
        idx_k_b = num_dimb - 1;
        // using index - 2 to get n_dim
        idx_n = num_dimb - 2;
    }

    if ((shape_a.GetDim(idx_k_a) != UNKONW_DIM && shape_b.GetDim(idx_k_b) != UNKONW_DIM) &&
        (shape_a.GetDim(idx_k_a) != shape_b.GetDim(idx_k_b))) {
        CUBE_INNER_ERR_REPORT(
            op_name, "[InferShape] The k-axis of a(%ld) and b(%ld) tensors must be the same", shape_a.GetDim(idx_k_a),
            shape_b.GetDim(idx_k_b));
        return false;
    }
    CHECK(!InferBatch(), CUBE_INNER_ERR_REPORT(op_name, "[InferShape] Failed to infer Batch."), return false);

    // using index - 2 to get m_dim in shape_out
    shape_out.SetDim((num_dim - 2), shape_a.GetDim(idx_m));
    shape_out.SetDim((num_dim - 1), shape_b.GetDim(idx_n));
    if (shape_bias != nullptr) {
        OP_LOGD(op_name, "bias_shape: %s", Ops::Base::ToString(*shape_bias).c_str());
        CHECK(!InferBias(), CUBE_INNER_ERR_REPORT(op_name, "[InferShape] Infer bias failed."), return false);
    }
    return true;
}

static void InferComplementedOutput(bool shape_x1_reshape_flag, bool shape_x2_reshape_flag, Shape& shape_out)
{
    size_t dim_num = shape_out.GetDimNum();
    if (dim_num >= BATCH_MATMUL_MIN_SHAPE_SIZE) {
        if (shape_x1_reshape_flag && !shape_x2_reshape_flag) {
            shape_out.SetDim(dim_num - BATCH_MATMUL_MIN_SHAPE_SIZE, shape_out.GetDim(dim_num - 1));
            shape_out.SetDimNum(dim_num - 1);
        }

        if (!shape_x1_reshape_flag && shape_x2_reshape_flag) {
            shape_out.SetDimNum(dim_num - 1);
        }
    }
}
} // namespace

namespace Ops {
namespace NN {
ge::graphStatus UpdateX2NewShape(
    const gert::InferShapeContext* context, Shape& new_shape, bool& reshape_flag, const bool is_packed)
{
    auto op_name = context->GetNodeName();
    if (new_shape.GetDimNum() == 1 && new_shape.GetDim(0) > 0) {
        reshape_flag = true;
        int64_t ori_dim = new_shape.GetDim(0);
        new_shape.SetDimNum(BATCH_MATMUL_MIN_SHAPE_SIZE);
        new_shape.SetDim(0, ori_dim);
        new_shape.SetDim(1, 1);
    }

    if (is_packed) {
        auto* desc = context->GetInputDesc(1);
        CHECK(desc == nullptr, CUBE_INNER_ERR_REPORT(op_name, "[Infershape] x2 is null"),
            return ge::GRAPH_FAILED);
        if (desc->GetDataType() == ge::DT_FLOAT) {
            size_t dim_num = new_shape.GetDimNum();
            CHECK(
                dim_num < 1UL, CUBE_INNER_ERR_REPORT(op_name, "[Infershape] The shape of x2 should not smaller than 1"),
                return ge::GRAPH_FAILED);
            if (new_shape.GetDim(dim_num - 1) > 0) {
                int64_t new_last_dim_value = new_shape.GetDim(dim_num - 1) * 8; // 8意味着B32里有8个B4
                new_shape.SetDim(dim_num - 1, new_last_dim_value);
            }
        }
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferShapeForBatchMatMul(gert::InferShapeContext* context, int32_t attr_adj_idx,
                                         size_t input_bias_index, bool is_x2_packed)
{
    auto shape_x1 = context->GetInputShape(0);
    auto shape_x2 = context->GetInputShape(1);
    auto shape_out = context->GetOutputShape(0);
    auto attrs = context->GetAttrs();
    auto op_name = context->GetNodeName();
    if (CheckIsUnkownDimNum(*shape_x1) || CheckIsUnkownDimNum(*shape_x2)) {
        shape_out->SetDimNum(1);
        shape_out->SetDim(0, UNKONW_DIM_NUM);
        return ge::GRAPH_SUCCESS;
    }
    CHECK(
        shape_x1 == nullptr || shape_x2 == nullptr || shape_out == nullptr || attrs == nullptr,
        CUBE_INNER_ERR_REPORT(op_name, "[Infershape]shape is null"), return ge::GRAPH_FAILED);

    const bool* adj_x1 = attrs->GetAttrPointer<bool>(attr_adj_idx);
    const bool* adj_x2 = attrs->GetAttrPointer<bool>(++attr_adj_idx);

    CHECK(
        adj_x1 == nullptr || adj_x2 == nullptr, CUBE_INNER_ERR_REPORT(op_name, "[Infershape]attribute is null"),
        return ge::GRAPH_FAILED);

    OP_LOGD(
        context->GetNodeName(), "x1_shape: %s, x2_shape: %s, adj_x1: %d, adj_x2: %d",
        Ops::Base::ToString(*shape_x1).c_str(), Ops::Base::ToString(*shape_x2).c_str(), *adj_x1, *adj_x2);

    auto dim_num = std::max(shape_x1->GetDimNum(), shape_x2->GetDimNum());
    if (dim_num < 1 || dim_num > BATCH_MATMUL_MAX_SHAPE_SIZE) {
        CUBE_INNER_ERR_REPORT(op_name, "[Infershape]The shape can only be in the range of 1 to 8.");
    }

    Shape shape_x2_new(*shape_x2);
    bool shape_x2_reshape_flag = false;
    if (UpdateX2NewShape(context, shape_x2_new, shape_x2_reshape_flag, is_x2_packed) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    Shape shape_x1_new(*shape_x1);
    bool shape_x1_reshape_flag = false;
    if (shape_x1_new.GetDimNum() == 1 && shape_x1_new.GetDim(0) > 0) {
        shape_x1_reshape_flag = true;
        int64_t ori_dim = shape_x1_new.GetDim(0);
        shape_x1_new.SetDimNum(BATCH_MATMUL_MIN_SHAPE_SIZE);
        shape_x1_new.SetDim(0, 1);
        shape_x1_new.SetDim(1, ori_dim);
    }

    InferShapeBatchMatMul batchMatMulInfer(context, shape_x1_new, shape_x2_new, *adj_x1, *adj_x2, input_bias_index);
    CHECK(
        !batchMatMulInfer.InferShape(), CUBE_INNER_ERR_REPORT(op_name, "[InferShape] Failed to infer output shape"),
        return ge::GRAPH_FAILED);

    InferComplementedOutput(shape_x1_reshape_flag, shape_x2_reshape_flag, *shape_out);
    OP_LOGD(context->GetNodeName(), "output shape: %s", Ops::Base::ToString(*(context->GetOutputShape(0))).c_str());
    // no need to SetDataType in runtime
    return ge::GRAPH_SUCCESS;
}
} // namespace NN
} // namespace Ops
