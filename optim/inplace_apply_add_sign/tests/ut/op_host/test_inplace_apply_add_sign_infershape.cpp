/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_inplace_apply_add_sign_infershape.cpp
 * \brief InplaceApplyAddSign InferShape / InferDataType unit tests
 *
 * 覆盖域: op_host/inplace_apply_add_sign_infershape.cpp 早门校验+传播、
 * op_graph/inplace_apply_add_sign_graph_infer.cpp dtype 推导、
 * op_host/inplace_apply_add_sign_host_guard.h IO 守卫。
 */

#include <gtest/gtest.h>
#include "base/context_builder/op_infer_datatype_context_builder.h"
#include "experiment/metadef/common/util/error_manager/error_manager.h"
#include <iostream>
#include "infershape_test_util.h"
#include "ut_op_common.h"
#include "../../../op_graph/inplace_apply_add_sign_proto.h"

namespace {
constexpr size_t kInputCount = 7U;
constexpr size_t kOutputCount = 2U;

std::vector<int64_t> ShapeToVec(const gert::Shape& shape)
{
    std::vector<int64_t> vec(shape.GetDimNum());
    for (size_t i = 0; i < shape.GetDimNum(); i++) {
        vec[i] = shape.GetDim(i);
    }
    return vec;
}

gert::StorageShape MakeStorageShape(const std::vector<int64_t>& dims)
{
    gert::StorageShape storage;
    storage.MutableShape().SetDimNum(dims.size());
    storage.MutableStorageShape().SetDimNum(dims.size());
    for (size_t i = 0; i < dims.size(); ++i) {
        storage.MutableShape().SetDim(i, dims[i]);
        storage.MutableStorageShape().SetDim(i, dims[i]);
    }
    return storage;
}

struct InferShapeResult {
    ge::graphStatus status;
    std::vector<int64_t> varOut;
    std::vector<int64_t> mOut;
};

// inputs: 7 个输入的 shape(var/m/lr/alpha/sign_decay/beta/grad); outputs: 2 个输出初始 shape
InferShapeResult RunInferShape(const std::vector<std::vector<int64_t>>& inputs,
                               const std::vector<std::vector<int64_t>>& outputs)
{
    InferShapeResult result{};
    const auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl("InplaceApplyAddSign");
    assert(impl != nullptr && impl->infer_shape != nullptr);
    std::array<gert::StorageShape, kInputCount> in{};
    std::array<gert::StorageShape, kOutputCount> out{};
    for (size_t i = 0; i < kInputCount; ++i) {
        in[i] = MakeStorageShape(inputs[i]);
    }
    for (size_t i = 0; i < kOutputCount; ++i) {
        out[i] = MakeStorageShape(outputs[i]);
    }
    auto holder = gert::InferShapeContextFaker()
                      .SetOpType("InplaceApplyAddSign")
                      .NodeIoNum(kInputCount, kOutputCount)
                      .IrInstanceNum(std::vector<uint32_t>(kInputCount, 1U))
                      .InputShapes({&in[0], &in[1], &in[2], &in[3], &in[4], &in[5], &in[6]})
                      .OutputShapes({&out[0], &out[1]})
                      .Build();
    auto* context = holder.GetContext<gert::InferShapeContext>();
    result.status = impl->infer_shape(context);
    if (result.status == ge::GRAPH_SUCCESS) {
        result.varOut = ShapeToVec(*context->GetOutputShape(0));
        result.mOut = ShapeToVec(*context->GetOutputShape(1));
    }
    return result;
}

struct InferDtypeResult {
    ge::graphStatus status;
    ge::DataType varOut;
    ge::DataType mOut;
};

InferDtypeResult RunInferDataType(const std::vector<ge::DataType>& dtypes)
{
    InferDtypeResult result{};
    const auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl("InplaceApplyAddSign");
    assert(impl != nullptr && impl->infer_datatype != nullptr);
    gert::OpInferDataTypeContextBuilder builder;
    builder.OpName("InplaceApplyAddSign")
        .OpType("InplaceApplyAddSign")
        .IOInstanceNum(std::vector<uint32_t>(kInputCount, 1U), std::vector<uint32_t>(kOutputCount, 1U));
    for (size_t i = 0; i < kInputCount; ++i) {
        builder.InputTensorDesc(static_cast<int>(i), dtypes[i], ge::FORMAT_ND, ge::FORMAT_ND);
    }
    for (size_t i = 0; i < kOutputCount; ++i) {
        builder.OutputTensorDesc(static_cast<int>(i), ge::FORMAT_ND, ge::FORMAT_ND);
    }
    auto holder = builder.Build();
    auto* context = holder.GetContext();
    result.status = impl->infer_datatype(context);
    if (result.status == ge::GRAPH_SUCCESS) {
        result.varOut = context->GetOutputDataType(0);
        result.mOut = context->GetOutputDataType(1);
    }
    return result;
}
} // namespace

class InplaceApplyAddSignInferShape : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "InplaceApplyAddSignInferShape SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "InplaceApplyAddSignInferShape TearDown" << std::endl; }
};

// ======================== InferShape 正向传播 ========================

TEST_F(InplaceApplyAddSignInferShape, infershape_2d_propagation)
{
    auto result = RunInferShape({{96, 256}, {96, 256}, {1}, {1}, {1}, {1}, {96, 256}}, {{96, 256}, {96, 256}});
    EXPECT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(result.varOut, std::vector<int64_t>({96, 256}));
    EXPECT_EQ(result.mOut, std::vector<int64_t>({96, 256}));
}

TEST_F(InplaceApplyAddSignInferShape, infershape_4d_propagation)
{
    auto result = RunInferShape({{2, 4, 8, 16}, {2, 4, 8, 16}, {1}, {1}, {1}, {1}, {2, 4, 8, 16}},
                                {{2, 4, 8, 16}, {2, 4, 8, 16}});
    EXPECT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(result.varOut, std::vector<int64_t>({2, 4, 8, 16}));
    EXPECT_EQ(result.mOut, std::vector<int64_t>({2, 4, 8, 16}));
}

TEST_F(InplaceApplyAddSignInferShape, infershape_1d_propagation)
{
    auto result = RunInferShape({{16}, {16}, {1}, {1}, {1}, {1}, {16}}, {{16}, {16}});
    EXPECT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(result.varOut, std::vector<int64_t>({16}));
    EXPECT_EQ(result.mOut, std::vector<int64_t>({16}));
}

TEST_F(InplaceApplyAddSignInferShape, infershape_rank0_tensor_propagation)
{
    // rank-0 张量: var/m/grad 均为标量形态, 输出继承 rank-0
    auto result = RunInferShape({{}, {}, {1}, {1}, {1}, {1}, {}}, {{}, {}});
    EXPECT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_TRUE(result.varOut.empty());
    EXPECT_TRUE(result.mOut.empty());
}

TEST_F(InplaceApplyAddSignInferShape, infershape_scalar_inputs_rank0_domain)
{
    // 标量输入 rank-0 () 属公开契约域 {[], (1,)}, 须放行
    auto result = RunInferShape({{2, 3}, {2, 3}, {}, {}, {}, {}, {2, 3}}, {{2, 3}, {2, 3}});
    EXPECT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(result.varOut, std::vector<int64_t>({2, 3}));
}

TEST_F(InplaceApplyAddSignInferShape, infershape_unknown_rank_var_inherits)
{
    // var 未知秩(-2): 两输出继承未知秩(var.shape == m.shape 合并约束)
    auto result = RunInferShape({{-2}, {2, 3}, {1}, {1}, {1}, {1}, {2, 3}}, {{1}, {1}});
    EXPECT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(result.varOut, std::vector<int64_t>({-2}));
    EXPECT_EQ(result.mOut, std::vector<int64_t>({-2}));
}

TEST_F(InplaceApplyAddSignInferShape, infershape_unknown_rank_m_inherits)
{
    auto result = RunInferShape({{2, 3}, {-2}, {1}, {1}, {1}, {1}, {2, 3}}, {{1}, {1}});
    EXPECT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(result.varOut, std::vector<int64_t>({-2}));
    EXPECT_EQ(result.mOut, std::vector<int64_t>({-2}));
}

TEST_F(InplaceApplyAddSignInferShape, infershape_dynamic_dim_tolerated)
{
    // 未知维(-1)形态留 tiling 绑定后 shape 把关, InferShape 放行
    auto result = RunInferShape({{-1, 4}, {-1, 4}, {1}, {1}, {1}, {1}, {-1, 4}}, {{-1, 4}, {-1, 4}});
    EXPECT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(result.varOut, std::vector<int64_t>({-1, 4}));
}

TEST_F(InplaceApplyAddSignInferShape, infershape_dynamic_dim_mixed_with_known)
{
    // 已知维与未知维混合: 未知维侧不参与比较(宽容), 已知维一致即放行
    auto result = RunInferShape({{2, 4}, {-1, 4}, {1}, {1}, {1}, {1}, {2, 4}}, {{2, 4}, {2, 4}});
    EXPECT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(result.varOut, std::vector<int64_t>({2, 4}));
}

TEST_F(InplaceApplyAddSignInferShape, infershape_scalar_unknown_rank_skipped)
{
    // 标量输入未知秩: 标量域校验跳过(留 tiling 把关), 传播正常
    auto result = RunInferShape({{2, 3}, {2, 3}, {-2}, {1}, {1}, {1}, {2, 3}}, {{2, 3}, {2, 3}});
    EXPECT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(result.varOut, std::vector<int64_t>({2, 3}));
}

TEST_F(InplaceApplyAddSignInferShape, infershape_grad_unknown_rank_tolerated)
{
    // grad 未知秩(-2)不触发 var/m 未知秩继承早退, 走 ShapesCompatible 未知秩宽容分支
    auto result = RunInferShape({{2, 3}, {2, 3}, {1}, {1}, {1}, {1}, {-2}}, {{2, 3}, {2, 3}});
    EXPECT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(result.varOut, std::vector<int64_t>({2, 3}));
    EXPECT_EQ(result.mOut, std::vector<int64_t>({2, 3}));
}

// ======================== InferShape 负向校验 ========================

TEST_F(InplaceApplyAddSignInferShape, infershape_var_m_known_dim_mismatch)
{
    auto result = RunInferShape({{2, 3}, {3, 4}, {1}, {1}, {1}, {1}, {2, 3}}, {{2, 3}, {2, 3}});
    EXPECT_EQ(result.status, ge::GRAPH_FAILED);
}

TEST_F(InplaceApplyAddSignInferShape, infershape_var_grad_mismatch)
{
    auto result = RunInferShape({{2, 3}, {2, 3}, {1}, {1}, {1}, {1}, {2, 4}}, {{2, 3}, {2, 3}});
    EXPECT_EQ(result.status, ge::GRAPH_FAILED);
}

TEST_F(InplaceApplyAddSignInferShape, infershape_rank_exceeded_var)
{
    const std::vector<int64_t> nineD(9, 1);
    auto result = RunInferShape({nineD, {2, 3}, {1}, {1}, {1}, {1}, {2, 3}}, {{2, 3}, {2, 3}});
    EXPECT_EQ(result.status, ge::GRAPH_FAILED);
}

TEST_F(InplaceApplyAddSignInferShape, infershape_rank_exceeded_m)
{
    const std::vector<int64_t> nineD(9, 1);
    auto result = RunInferShape({{2, 3}, nineD, {1}, {1}, {1}, {1}, {2, 3}}, {{2, 3}, {2, 3}});
    EXPECT_EQ(result.status, ge::GRAPH_FAILED);
}

TEST_F(InplaceApplyAddSignInferShape, infershape_rank_exceeded_grad)
{
    const std::vector<int64_t> nineD(9, 1);
    auto result = RunInferShape({{2, 3}, {2, 3}, {1}, {1}, {1}, {1}, nineD}, {{2, 3}, {2, 3}});
    EXPECT_EQ(result.status, ge::GRAPH_FAILED);
}

TEST_F(InplaceApplyAddSignInferShape, infershape_scalar_shape_1x1_rejected)
{
    // lr shape=(1,1): rank-2 单元素形态不在标量契约域 {[], (1,)} 内, 须拒绝
    auto result = RunInferShape({{2, 3}, {2, 3}, {1, 1}, {1}, {1}, {1}, {2, 3}}, {{2, 3}, {2, 3}});
    EXPECT_EQ(result.status, ge::GRAPH_FAILED);
}

TEST_F(InplaceApplyAddSignInferShape, infershape_scalar_zero_elem_rejected)
{
    // beta shape=(0,): rank-1 零元素形态不在标量契约域内, 须拒绝
    auto result = RunInferShape({{2, 3}, {2, 3}, {1}, {1}, {1}, {0}, {2, 3}}, {{2, 3}, {2, 3}});
    EXPECT_EQ(result.status, ge::GRAPH_FAILED);
}

TEST_F(InplaceApplyAddSignInferShape, infershape_missing_input_slot)
{
    // 必选输入槽位缺失: GetInputShape(0) 为空指针, 须拒绝
    const auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl("InplaceApplyAddSign");
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->infer_shape, nullptr);
    gert::StorageShape tensor = MakeStorageShape({16});
    gert::StorageShape scalar = MakeStorageShape({1});
    gert::StorageShape output = MakeStorageShape({16});
    gert::StorageShape outputM = MakeStorageShape({16});
    auto holder = gert::InferShapeContextFaker()
                      .SetOpType("InplaceApplyAddSign")
                      .NodeIoNum(kInputCount, kOutputCount)
                      .IrInstanceNum(std::vector<uint32_t>(kInputCount, 1U))
                      .InputShapes({&tensor, &tensor, &scalar, &scalar, &scalar, &scalar, &tensor})
                      .OutputShapes({&output, &outputM})
                      .Build();
    auto* context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_NE(context, nullptr);
    auto* kernelContext = holder.GetContext<gert::KernelContext>();
    kernelContext->MutableInput(0)->Set(nullptr, nullptr);
    ASSERT_EQ(context->GetInputShape(0), nullptr);
    EXPECT_EQ(impl->infer_shape(context), ge::GRAPH_FAILED);
}

TEST_F(InplaceApplyAddSignInferShape, infershape_null_output_shape)
{
    // 输出 shape 指针为空, 须拒绝
    const auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl("InplaceApplyAddSign");
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->infer_shape, nullptr);
    gert::StorageShape tensor = MakeStorageShape({16});
    gert::StorageShape scalar = MakeStorageShape({1});
    gert::StorageShape output = MakeStorageShape({16});
    gert::StorageShape outputM = MakeStorageShape({16});
    auto holder = gert::InferShapeContextFaker()
                      .SetOpType("InplaceApplyAddSign")
                      .NodeIoNum(kInputCount, kOutputCount)
                      .IrInstanceNum(std::vector<uint32_t>(kInputCount, 1U))
                      .InputShapes({&tensor, &tensor, &scalar, &scalar, &scalar, &scalar, &tensor})
                      .OutputShapes({&output, &outputM})
                      .Build();
    auto* context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_NE(context, nullptr);
    auto* kernelContext = holder.GetContext<gert::KernelContext>();
    kernelContext->GetOutput(0)->Set(nullptr, nullptr);
    ASSERT_EQ(context->GetOutputShape(0), nullptr);
    EXPECT_EQ(impl->infer_shape(context), ge::GRAPH_FAILED);
}

// ======================== InferDataType ========================

TEST_F(InplaceApplyAddSignInferShape, inferdtype_fp32_propagation)
{
    auto result = RunInferDataType(
        {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT});
    EXPECT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(result.varOut, ge::DT_FLOAT);
    EXPECT_EQ(result.mOut, ge::DT_FLOAT);
}

TEST_F(InplaceApplyAddSignInferShape, inferdtype_fp16_propagation)
{
    auto result = RunInferDataType({ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16,
                                    ge::DT_FLOAT16, ge::DT_FLOAT16});
    EXPECT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(result.varOut, ge::DT_FLOAT16);
    EXPECT_EQ(result.mOut, ge::DT_FLOAT16);
}

TEST_F(InplaceApplyAddSignInferShape, inferdtype_bf16_propagation)
{
    auto result = RunInferDataType(
        {ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16});
    EXPECT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(result.varOut, ge::DT_BF16);
    EXPECT_EQ(result.mOut, ge::DT_BF16);
}

TEST_F(InplaceApplyAddSignInferShape, inferdtype_var_dtype_unsupported_int32)
{
    auto result = RunInferDataType(
        {ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32});
    EXPECT_EQ(result.status, ge::GRAPH_FAILED);
}

TEST_F(InplaceApplyAddSignInferShape, inferdtype_var_dtype_unsupported_double)
{
    auto result = RunInferDataType(
        {ge::DT_DOUBLE, ge::DT_DOUBLE, ge::DT_DOUBLE, ge::DT_DOUBLE, ge::DT_DOUBLE, ge::DT_DOUBLE, ge::DT_DOUBLE});
    EXPECT_EQ(result.status, ge::GRAPH_FAILED);
}

TEST_F(InplaceApplyAddSignInferShape, inferdtype_input_dtype_mismatch)
{
    // m 与 var dtype 不一致, 须拒绝(逐输入等值校验)
    auto result = RunInferDataType(
        {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT});
    EXPECT_EQ(result.status, ge::GRAPH_FAILED);
}

// ======================== 守卫(host_guard.h)经错误管理器核验 ========================

TEST(InplaceApplyAddSignErrorCodes, InferShapeNullptrContextReportsEz1014)
{
    const auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl("InplaceApplyAddSign");
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->infer_shape, nullptr);
    auto& manager = ErrorManager::GetInstance();
    ASSERT_EQ(manager.Init(), 0);
    manager.GetRawErrorMessages();
    EXPECT_EQ(impl->infer_shape(nullptr), ge::GRAPH_FAILED);
    const auto errors = manager.GetRawErrorMessages();
    ASSERT_EQ(errors.size(), 1U);
    EXPECT_EQ(errors[0].error_id, "EZ1014");
}

TEST(InplaceApplyAddSignErrorCodes, InferDtypeNullptrContextReportsEz1014)
{
    const auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl("InplaceApplyAddSign");
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->infer_datatype, nullptr);
    auto& manager = ErrorManager::GetInstance();
    ASSERT_EQ(manager.Init(), 0);
    manager.GetRawErrorMessages();
    EXPECT_EQ(impl->infer_datatype(nullptr), ge::GRAPH_FAILED);
    const auto errors = manager.GetRawErrorMessages();
    ASSERT_EQ(errors.size(), 1U);
    EXPECT_EQ(errors[0].error_id, "EZ1014");
}

TEST(InplaceApplyAddSignErrorCodes, InvalidIoCountsReportContextErrorOnce)
{
    const auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl("InplaceApplyAddSign");
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->infer_datatype, nullptr);
    auto& manager = ErrorManager::GetInstance();
    ASSERT_EQ(manager.Init(), 0);
    // 场景: 0=6输入(槽计数缺失) 1=1输出 2=输入0实例数2 3=输入0实例数0 4=IR输入元数据8项
    const std::vector<std::vector<uint32_t>> instances = {{1, 1, 1, 1, 1, 1},
                                                          {1, 1, 1, 1, 1, 1, 1},
                                                          {2, 0, 1, 1, 1, 1, 1},
                                                          {0, 2, 1, 1, 1, 1, 1},
                                                          {1, 1, 1, 1, 1, 1, 1, 1}};
    for (size_t scenario = 0; scenario < instances.size(); ++scenario) {
        SCOPED_TRACE(scenario);
        const size_t inputs = scenario == 0 ? 6 : 7;
        const size_t outputs = scenario == 1 ? 1 : 2;
        gert::OpInferDataTypeContextBuilder builder;
        builder.OpName("InplaceApplyAddSign")
            .OpType("InplaceApplyAddSign")
            .IOInstanceNum(instances[scenario], std::vector<uint32_t>(outputs, 1U));
        for (size_t i = 0; i < inputs; ++i) {
            builder.InputTensorDesc(static_cast<int>(i), ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND);
        }
        for (size_t i = 0; i < outputs; ++i) {
            builder.OutputTensorDesc(static_cast<int>(i), ge::FORMAT_ND, ge::FORMAT_ND);
        }
        auto holder = builder.Build();
        ASSERT_NE(holder.GetContext(), nullptr);
        manager.GetRawErrorMessages();
        EXPECT_EQ(impl->infer_datatype(holder.GetContext()), ge::GRAPH_FAILED);
        const auto errors = manager.GetRawErrorMessages();
        ASSERT_EQ(errors.size(), 1U);
        // 实例数为 0 走 OP_LOGE_WITH_INVALID_INPUT; 其余守卫分支走显式 EZ1014 上报
        EXPECT_EQ(errors[0].error_id, scenario == 3 ? "EZ0004" : "EZ1014");
    }
}
