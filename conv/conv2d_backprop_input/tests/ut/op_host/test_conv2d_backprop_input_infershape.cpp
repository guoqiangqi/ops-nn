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
 * \file test_conv2d_backprop_input_infershape.cpp
 * \brief 覆盖迁移自1.0(nn_calculation_ops.cc Conv2DBackpropInputInfer)的显式校验：
 *        input_size为const且out_backprop为静态shape时，input_size推导的dx经attr正推需与out_backprop的H/W一致
 */

#include "base/err_mgr.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "gtest/gtest.h"
#include "kernel_run_context_facker.h"
#include "register/op_impl_registry.h"
#include "log/log.h"

#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace {
constexpr size_t kInputSizeEleNum = 4;
} // namespace

class Conv2DBackpropInputRuntimeInferShape : public testing::Test {};

// 组装Conv2DBackpropInput的def序attrs(strides/pads/dilations/groups/data_format/padding/_op_impl_mode_enum)
static std::vector<std::pair<std::string, Ops::NN::AnyValue>> MakeConv2DBpInputAttrs(
    const std::vector<int64_t>& strides, const std::vector<int64_t>& pads, const std::vector<int64_t>& dilations,
    const std::string& dataFormat, const std::string& padding = "")
{
    return {{"strides", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(strides)},
            {"pads", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(pads)},
            {"dilations", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(dilations)},
            {"groups", Ops::NN::AnyValue::CreateFrom<int64_t>(1)},
            {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>(dataFormat)},
            {"padding", Ops::NN::AnyValue::CreateFrom<std::string>(padding)},
            {"_op_impl_mode_enum", Ops::NN::AnyValue::CreateFrom<int64_t>(0)}};
}

static gert::KernelRunContextHolder BuildConv2DBackpropInputContext(
    std::unique_ptr<uint8_t[]>& tensor_holder, bool with_const_input_size, const std::vector<int64_t>& input_size,
    gert::StorageShape& filter_shape, ge::Format filter_format, gert::StorageShape& dedy_shape,
    ge::Format y_format = ge::FORMAT_NCHW, ge::Format dedy_format = ge::FORMAT_NCHW,
    const std::vector<std::pair<std::string, Ops::NN::AnyValue>>& node_attrs = {},
    ge::DataType input_size_type = ge::DT_INT64, ge::DataType tensor_type = ge::DT_FLOAT16)
{
    gert::StorageShape output_shape = {{}, {}};
    gert::InferShapeContextFaker faker;
    faker.NodeIoNum(3, 1)
        .SetOpType("Conv2DBackpropInput")
        .IrInstanceNum({1, 1, 1})
        .NodeInputTd(0, input_size_type, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(1, tensor_type, filter_format, filter_format)
        .NodeInputTd(2, tensor_type, dedy_format, dedy_format)
        .NodeOutputTd(0, tensor_type, y_format, y_format);
    if (!node_attrs.empty()) {
        faker.NodeAttrs(node_attrs);
    }
    if (with_const_input_size) {
        size_t total_size = 0;
        tensor_holder = gert::Tensor::CreateFollowing(kInputSizeEleNum, input_size_type, total_size);
        auto tensor = reinterpret_cast<gert::Tensor*>(tensor_holder.get());
        tensor->MutableStorageShape().AppendDim(kInputSizeEleNum);
        tensor->MutableOriginShape().AppendDim(kInputSizeEleNum);
        tensor->SetOriginFormat(ge::FORMAT_ND);
        tensor->SetStorageFormat(ge::FORMAT_ND);
        if (input_size_type == ge::DT_INT32) {
            std::vector<int32_t> inputSizeValues(input_size.begin(), input_size.end());
            (void)memcpy_s(tensor->GetData<uint8_t>(), total_size - sizeof(gert::Tensor), inputSizeValues.data(),
                           inputSizeValues.size() * sizeof(int32_t));
        } else {
            (void)memcpy_s(tensor->GetData<uint8_t>(), total_size - sizeof(gert::Tensor), input_size.data(),
                           input_size.size() * sizeof(int64_t));
        }
        return faker.InputShapes({tensor, &filter_shape, &dedy_shape}).OutputShapes({&output_shape}).Build();
    }
    gert::StorageShape input_size_shape = {{kInputSizeEleNum}, {kInputSizeEleNum}};
    return faker.InputShapes({&input_size_shape, &filter_shape, &dedy_shape}).OutputShapes({&output_shape}).Build();
}

static ge::graphStatus RunConv2DBackpropInputInferShape(std::unique_ptr<uint8_t[]>& tensor_holder,
                                                        bool with_const_input_size,
                                                        const std::vector<int64_t>& input_size,
                                                        gert::StorageShape& filter_shape, ge::Format filter_format,
                                                        gert::StorageShape& dedy_shape)
{
    auto holder = BuildConv2DBackpropInputContext(tensor_holder, with_const_input_size, input_size, filter_shape,
                                                  filter_format, dedy_shape);
    auto infer_shape_func = gert::OpImplRegistry::GetInstance().GetOpImpl("Conv2DBackpropInput")->infer_shape;
    return infer_shape_func(holder.GetContext<gert::InferShapeContext>());
}

static ge::graphStatus RunConv2DBackpropInputWithAttrs(
    const std::vector<int64_t>& input_size, gert::StorageShape& filter_shape, ge::Format filter_format,
    gert::StorageShape& dedy_shape, ge::Format data_format,
    const std::vector<std::pair<std::string, Ops::NN::AnyValue>>& attrs, ge::DataType input_size_type = ge::DT_INT64)
{
    std::unique_ptr<uint8_t[]> tensor_holder;
    auto holder = BuildConv2DBackpropInputContext(tensor_holder, true, input_size, filter_shape, filter_format,
                                                  dedy_shape, data_format, data_format, attrs, input_size_type);
    auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl("Conv2DBackpropInput");
    if (impl == nullptr || impl->infer_shape == nullptr) {
        ADD_FAILURE() << "Conv2DBackpropInput infer_shape is not registered";
        return ge::GRAPH_FAILED;
    }
    return impl->infer_shape(holder.GetContext<gert::InferShapeContext>());
}

TEST_F(Conv2DBackpropInputRuntimeInferShape, sameNhwcInt32ZeroPadsSuccess)
{
    std::unique_ptr<uint8_t[]> tensor_holder;
    gert::StorageShape filter = {{5, 5, 512, 1024}, {5, 5, 512, 1024}};
    gert::StorageShape dedy = {{128, 4, 4, 1024}, {128, 4, 4, 1024}};
    auto attrs = MakeConv2DBpInputAttrs({1, 2, 2, 1}, {0, 0, 0, 0}, {1, 1, 1, 1}, "NHWC", "SAME");
    auto holder = BuildConv2DBackpropInputContext(tensor_holder, true, {128, 8, 8, 512}, filter, ge::FORMAT_HWCN, dedy,
                                                  ge::FORMAT_NHWC, ge::FORMAT_NHWC, attrs, ge::DT_INT32, ge::DT_FLOAT);
    auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl("Conv2DBackpropInput");
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->infer_shape, nullptr);
    auto* ctx = holder.GetContext<gert::InferShapeContext>();
    EXPECT_EQ(impl->infer_shape(ctx), ge::GRAPH_SUCCESS);
    EXPECT_EQ(Ops::Base::ToString(*ctx->GetOutputShape(0)), "[128, 8, 8, 512]");
}

TEST_F(Conv2DBackpropInputRuntimeInferShape, sameNhwcInconsistentDedyFails)
{
    gert::StorageShape filter = {{5, 5, 512, 1024}, {5, 5, 512, 1024}};
    gert::StorageShape dedy = {{128, 3, 4, 1024}, {128, 3, 4, 1024}};
    auto attrs = MakeConv2DBpInputAttrs({1, 2, 2, 1}, {0, 0, 0, 0}, {1, 1, 1, 1}, "NHWC", "SAME");
    EXPECT_EQ(RunConv2DBackpropInputWithAttrs({128, 8, 8, 512}, filter, ge::FORMAT_HWCN, dedy, ge::FORMAT_NHWC, attrs,
                                              ge::DT_INT32),
              ge::GRAPH_FAILED);
}

TEST_F(Conv2DBackpropInputRuntimeInferShape, sameNhwcOddAsymmetricStrideSuccess)
{
    gert::StorageShape filter = {{3, 3, 32, 64}, {3, 3, 32, 64}};
    gert::StorageShape dedy = {{2, 5, 4, 64}, {2, 5, 4, 64}};
    auto attrs = MakeConv2DBpInputAttrs({1, 2, 3, 1}, {0, 0, 0, 0}, {1, 2, 1, 1}, "NHWC", "SAME");
    EXPECT_EQ(RunConv2DBackpropInputWithAttrs({2, 9, 10, 32}, filter, ge::FORMAT_HWCN, dedy, ge::FORMAT_NHWC, attrs),
              ge::GRAPH_SUCCESS);
}

TEST_F(Conv2DBackpropInputRuntimeInferShape, sameNchwOddAsymmetricStrideSuccess)
{
    gert::StorageShape filter = {{64, 32, 3, 3}, {64, 32, 3, 3}};
    gert::StorageShape dedy = {{2, 64, 5, 4}, {2, 64, 5, 4}};
    auto attrs = MakeConv2DBpInputAttrs({1, 1, 2, 3}, {0, 0, 0, 0}, {1, 1, 1, 1}, "NCHW", "SAME");
    EXPECT_EQ(RunConv2DBackpropInputWithAttrs({2, 32, 9, 10}, filter, ge::FORMAT_NCHW, dedy, ge::FORMAT_NCHW, attrs),
              ge::GRAPH_SUCCESS);
}

TEST_F(Conv2DBackpropInputRuntimeInferShape, sameZeroSpatialSizeSuccess)
{
    gert::StorageShape filter = {{3, 3, 32, 64}, {3, 3, 32, 64}};
    gert::StorageShape dedy = {{2, 0, 3, 64}, {2, 0, 3, 64}};
    auto attrs = MakeConv2DBpInputAttrs({1, 2, 2, 1}, {0, 0, 0, 0}, {1, 1, 1, 1}, "NHWC", "SAME");
    EXPECT_EQ(RunConv2DBackpropInputWithAttrs({2, 0, 5, 32}, filter, ge::FORMAT_HWCN, dedy, ge::FORMAT_NHWC, attrs),
              ge::GRAPH_SUCCESS);
}

TEST_F(Conv2DBackpropInputRuntimeInferShape, sameUnknownFilterUsesExistingCheck)
{
    gert::StorageShape filter = {{-1, -1, -1, -1}, {-1, -1, -1, -1}};
    gert::StorageShape dedy = {{2, 14, 8, 12}, {2, 14, 8, 12}};
    auto attrs = MakeConv2DBpInputAttrs({1, 4, 7, 1}, {0, 0, 0, 0}, {1, 1, 3, 1}, "NHWC", "SAME");
    // This is the same deliberately consistent unknown-filter case covered for the existing pads branch.
    EXPECT_EQ(RunConv2DBackpropInputWithAttrs({2, 53, 50, 8}, filter, ge::FORMAT_NHWC, dedy, ge::FORMAT_NHWC, attrs),
              ge::GRAPH_SUCCESS);
}

TEST_F(Conv2DBackpropInputRuntimeInferShape, sameUnknownInputDimUsesExistingCheck)
{
    gert::StorageShape filter = {{3, 3, 32, 64}, {3, 3, 32, 64}};
    gert::StorageShape dedy = {{2, 0, 4, 64}, {2, 0, 4, 64}};
    auto attrs = MakeConv2DBpInputAttrs({1, 2, 2, 1}, {1, 1, 1, 1}, {1, 1, 1, 1}, "NHWC", "SAME");
    EXPECT_EQ(RunConv2DBackpropInputWithAttrs({2, -1, 8, 32}, filter, ge::FORMAT_HWCN, dedy, ge::FORMAT_NHWC, attrs),
              ge::GRAPH_SUCCESS);
}

TEST_F(Conv2DBackpropInputRuntimeInferShape, sameInt64MaxDimensionDoesNotOverflow)
{
    constexpr int64_t maxDim = std::numeric_limits<int64_t>::max();
    gert::StorageShape filter = {{3, 3, 32, 64}, {3, 3, 32, 64}};
    gert::StorageShape dedy = {{2, maxDim / 2 + 1, 4, 64}, {2, maxDim / 2 + 1, 4, 64}};
    auto attrs = MakeConv2DBpInputAttrs({1, 2, 2, 1}, {0, 0, 0, 0}, {1, 1, 1, 1}, "NHWC", "SAME");
    EXPECT_EQ(
        RunConv2DBackpropInputWithAttrs({2, maxDim, 8, 32}, filter, ge::FORMAT_HWCN, dedy, ge::FORMAT_NHWC, attrs),
        ge::GRAPH_SUCCESS);
}

TEST_F(Conv2DBackpropInputRuntimeInferShape, sameZeroStrideFails)
{
    gert::StorageShape filter = {{5, 5, 512, 1024}, {5, 5, 512, 1024}};
    gert::StorageShape dedy = {{128, 4, 4, 1024}, {128, 4, 4, 1024}};
    auto attrs = MakeConv2DBpInputAttrs({1, 0, 2, 1}, {0, 0, 0, 0}, {1, 1, 1, 1}, "NHWC", "SAME");
    EXPECT_EQ(RunConv2DBackpropInputWithAttrs({128, 8, 8, 512}, filter, ge::FORMAT_HWCN, dedy, ge::FORMAT_NHWC, attrs),
              ge::GRAPH_FAILED);
}

TEST_F(Conv2DBackpropInputRuntimeInferShape, validPaddingKeepsExplicitPadsCheck)
{
    gert::StorageShape filter = {{5, 5, 512, 1024}, {5, 5, 512, 1024}};
    gert::StorageShape validDedy = {{128, 2, 2, 1024}, {128, 2, 2, 1024}};
    gert::StorageShape invalidDedy = {{128, 4, 4, 1024}, {128, 4, 4, 1024}};
    auto attrs = MakeConv2DBpInputAttrs({1, 2, 2, 1}, {0, 0, 0, 0}, {1, 1, 1, 1}, "NHWC", "VALID");
    EXPECT_EQ(
        RunConv2DBackpropInputWithAttrs({128, 8, 8, 512}, filter, ge::FORMAT_HWCN, validDedy, ge::FORMAT_NHWC, attrs),
        ge::GRAPH_SUCCESS);
    EXPECT_EQ(
        RunConv2DBackpropInputWithAttrs({128, 8, 8, 512}, filter, ge::FORMAT_HWCN, invalidDedy, ge::FORMAT_NHWC, attrs),
        ge::GRAPH_FAILED);
}

TEST_F(Conv2DBackpropInputRuntimeInferShape, paddingNameMustExactlyMatchSame)
{
    gert::StorageShape filter = {{5, 5, 512, 1024}, {5, 5, 512, 1024}};
    gert::StorageShape dedy = {{128, 4, 4, 1024}, {128, 4, 4, 1024}};
    auto attrs = MakeConv2DBpInputAttrs({1, 2, 2, 1}, {0, 0, 0, 0}, {1, 1, 1, 1}, "NHWC", "SAME_EXTRA");
    EXPECT_EQ(RunConv2DBackpropInputWithAttrs({128, 8, 8, 512}, filter, ge::FORMAT_HWCN, dedy, ge::FORMAT_NHWC, attrs),
              ge::GRAPH_FAILED);
}

TEST_F(Conv2DBackpropInputRuntimeInferShape, constInputSizeStaticDedyFilterNegativeHFail)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("Conv2DBackpropInput"), nullptr);
    (void)error_message::ErrMgrInit(error_message::ErrorMessageMode::INTERNAL_MODE);
    (void)error_message::GetErrMgrRawErrorMessages();
    std::unique_ptr<uint8_t[]> tensor_holder;
    gert::StorageShape filter_shape = {{32, 64, -1, 3}, {32, 64, -1, 3}};
    gert::StorageShape dedy_shape = {{2, 64, 16, 16}, {2, 64, 16, 16}};
    auto attrs = MakeConv2DBpInputAttrs({1, 1, 1, 1}, {0, 0, 0, 0}, {1, 1, 1, 1}, "NCHW");
    auto holder = BuildConv2DBackpropInputContext(tensor_holder, true, {2, 32, 32, 32}, filter_shape, ge::FORMAT_NCHW,
                                                  dedy_shape, ge::FORMAT_NCHW, ge::FORMAT_NCHW, attrs);
    auto infer_shape_func = gert::OpImplRegistry::GetInstance().GetOpImpl("Conv2DBackpropInput")->infer_shape;
    EXPECT_EQ(infer_shape_func(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}

TEST_F(Conv2DBackpropInputRuntimeInferShape, constInputSizeStaticDedyFilterNegativeWFhwcnFail)
{
    std::unique_ptr<uint8_t[]> tensor_holder;
    gert::StorageShape filter_shape = {{-2, 3, 64, 32}, {-2, 3, 64, 32}};
    gert::StorageShape dedy_shape = {{2, 64, 16, 16}, {2, 64, 16, 16}};
    auto attrs = MakeConv2DBpInputAttrs({1, 1, 1, 1}, {0, 0, 0, 0}, {1, 1, 1, 1}, "NCHW");
    auto holder = BuildConv2DBackpropInputContext(tensor_holder, true, {2, 32, 32, 32}, filter_shape, ge::FORMAT_HWCN,
                                                  dedy_shape, ge::FORMAT_NCHW, ge::FORMAT_NCHW, attrs);
    auto infer_shape_func = gert::OpImplRegistry::GetInstance().GetOpImpl("Conv2DBackpropInput")->infer_shape;
    EXPECT_EQ(infer_shape_func(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}

TEST_F(Conv2DBackpropInputRuntimeInferShape, constInputSizeStaticDedyFilterUnknownRankFail)
{
    (void)error_message::ErrMgrInit(error_message::ErrorMessageMode::INTERNAL_MODE);
    (void)error_message::GetErrMgrRawErrorMessages();
    std::unique_ptr<uint8_t[]> tensor_holder;
    gert::StorageShape filter_shape = {{-2}, {-2}};
    gert::StorageShape dedy_shape = {{2, 64, 16, 16}, {2, 64, 16, 16}};
    EXPECT_EQ(RunConv2DBackpropInputInferShape(tensor_holder, true, {2, 32, 32, 32}, filter_shape, ge::FORMAT_NCHW,
                                               dedy_shape),
              ge::GRAPH_FAILED);
    auto errMsg = error_message::GetErrMgrErrorMessage();
    ASSERT_NE(errMsg, nullptr);
    const std::string message = errMsg.get();
    EXPECT_NE(message.find("EZ0015"), std::string::npos) << message;
    EXPECT_NE(message.find("Parameter filter of Conv2DBackpropInput"), std::string::npos) << message;
}

TEST_F(Conv2DBackpropInputRuntimeInferShape, constInputSizeStaticDedyFilterPositiveSuccess)
{
    std::unique_ptr<uint8_t[]> tensor_holder;
    gert::StorageShape filter_shape = {{32, 64, 3, 3}, {32, 64, 3, 3}};
    gert::StorageShape dedy_shape = {{2, 64, 16, 16}, {2, 64, 16, 16}};
    // 正推一致：Hout' = (32 + 1 + 1 - 3) / 2 + 1 = 16，与dedy一致
    auto attrs = MakeConv2DBpInputAttrs({1, 1, 2, 2}, {1, 1, 1, 1}, {1, 1, 1, 1}, "NCHW");
    auto holder = BuildConv2DBackpropInputContext(tensor_holder, true, {2, 32, 32, 32}, filter_shape, ge::FORMAT_NCHW,
                                                  dedy_shape, ge::FORMAT_NCHW, ge::FORMAT_NCHW, attrs);
    auto infer_shape_func = gert::OpImplRegistry::GetInstance().GetOpImpl("Conv2DBackpropInput")->infer_shape;
    EXPECT_EQ(infer_shape_func(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
    EXPECT_EQ(Ops::Base::ToString(*holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0)), "[2, 32, 32, 32]");
}

// input_size推导的dx与out_backprop经attr正推不一致时报错(对齐1.0 Hout != Hout'校验)：
// dx=32、filter=3、stride=1、padSum=0时Hout'=(32-3)/1+1=30，与dedy的16不一致
TEST_F(Conv2DBackpropInputRuntimeInferShape, constInputSizeStaticDedyInconsistentHwFail)
{
    std::unique_ptr<uint8_t[]> tensor_holder;
    gert::StorageShape filter_shape = {{32, 64, 3, 3}, {32, 64, 3, 3}};
    gert::StorageShape dedy_shape = {{2, 64, 16, 16}, {2, 64, 16, 16}};
    auto attrs = MakeConv2DBpInputAttrs({1, 1, 1, 1}, {0, 0, 0, 0}, {1, 1, 1, 1}, "NCHW");
    auto holder = BuildConv2DBackpropInputContext(tensor_holder, true, {2, 32, 32, 32}, filter_shape, ge::FORMAT_NCHW,
                                                  dedy_shape, ge::FORMAT_NCHW, ge::FORMAT_NCHW, attrs);
    auto infer_shape_func = gert::OpImplRegistry::GetInstance().GetOpImpl("Conv2DBackpropInput")->infer_shape;
    EXPECT_EQ(infer_shape_func(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}

// NHWC布局：y/dedy按各自format取H/W维，strides/dilations按y格式H/W下标(1,2)索引
TEST_F(Conv2DBackpropInputRuntimeInferShape, constInputSizeStaticDedyNhwcConsistentHwSuccess)
{
    std::unique_ptr<uint8_t[]> tensor_holder;
    gert::StorageShape filter_shape = {{3, 3, 64, 32}, {3, 3, 64, 32}};
    gert::StorageShape dedy_shape = {{2, 16, 16, 64}, {2, 16, 16, 64}};
    auto attrs = MakeConv2DBpInputAttrs({1, 2, 2, 1}, {1, 1, 1, 1}, {1, 1, 1, 1}, "NHWC");
    auto holder = BuildConv2DBackpropInputContext(tensor_holder, true, {2, 32, 32, 32}, filter_shape, ge::FORMAT_HWCN,
                                                  dedy_shape, ge::FORMAT_NHWC, ge::FORMAT_NHWC, attrs);
    auto infer_shape_func = gert::OpImplRegistry::GetInstance().GetOpImpl("Conv2DBackpropInput")->infer_shape;
    EXPECT_EQ(infer_shape_func(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
    EXPECT_EQ(Ops::Base::ToString(*holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0)), "[2, 32, 32, 32]");
}

TEST_F(Conv2DBackpropInputRuntimeInferShape, constInputSizeStaticDedyFilterUnknownHwNhwcConsistentSuccess)
{
    std::unique_ptr<uint8_t[]> tensor_holder;
    gert::StorageShape filter_shape = {{-1, -1, -1, -1}, {-1, -1, -1, -1}};
    gert::StorageShape dedy_shape = {{2, 14, 8, 12}, {2, 14, 8, 12}};
    auto attrs = MakeConv2DBpInputAttrs({1, 4, 7, 1}, {0, 0, 0, 0}, {1, 1, 3, 1}, "NHWC");
    auto holder = BuildConv2DBackpropInputContext(tensor_holder, true, {2, 53, 50, 8}, filter_shape, ge::FORMAT_NHWC,
                                                  dedy_shape, ge::FORMAT_NHWC, ge::FORMAT_NHWC, attrs);
    auto infer_shape_func = gert::OpImplRegistry::GetInstance().GetOpImpl("Conv2DBackpropInput")->infer_shape;
    EXPECT_EQ(infer_shape_func(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
}

TEST_F(Conv2DBackpropInputRuntimeInferShape, constInputSizeDynamicDedyFilterNegativeSuccess)
{
    std::unique_ptr<uint8_t[]> tensor_holder;
    gert::StorageShape filter_shape = {{32, 64, -1, 3}, {32, 64, -1, 3}};
    gert::StorageShape dedy_shape = {{-1, 64, 16, 16}, {-1, 64, 16, 16}};
    EXPECT_EQ(RunConv2DBackpropInputInferShape(tensor_holder, true, {2, 32, 32, 32}, filter_shape, ge::FORMAT_NCHW,
                                               dedy_shape),
              ge::GRAPH_SUCCESS);
}

TEST_F(Conv2DBackpropInputRuntimeInferShape, constInputSizeUnknownRankDedyFilterNegativeSuccess)
{
    std::unique_ptr<uint8_t[]> tensor_holder;
    gert::StorageShape filter_shape = {{32, 64, -1, 3}, {32, 64, -1, 3}};
    gert::StorageShape dedy_shape = {{-2}, {-2}};
    EXPECT_EQ(RunConv2DBackpropInputInferShape(tensor_holder, true, {2, 32, 32, 32}, filter_shape, ge::FORMAT_NCHW,
                                               dedy_shape),
              ge::GRAPH_SUCCESS);
}

TEST_F(Conv2DBackpropInputRuntimeInferShape, dynamicInputSizeStaticDedyFilterNegativeSuccess)
{
    std::unique_ptr<uint8_t[]> tensor_holder;
    gert::StorageShape filter_shape = {{32, 64, -1, 3}, {32, 64, -1, 3}};
    gert::StorageShape dedy_shape = {{2, 64, 16, 16}, {2, 64, 16, 16}};
    EXPECT_EQ(RunConv2DBackpropInputInferShape(tensor_holder, false, {2, 32, 32, 32}, filter_shape, ge::FORMAT_NCHW,
                                               dedy_shape),
              ge::GRAPH_SUCCESS);
}

// input_size const不可见(动态图)时，y的C维=filter的C维，其余维度保持-1交运行时推导
// 现场用例形态：filter=HWCN[3,3,128,256]静态、dedy动态、y=NHWC → 期望y=[-1,-1,-1,128]
TEST_F(Conv2DBackpropInputRuntimeInferShape, dynamicInputSizePartialInferHwcnNhwcSuccess)
{
    std::unique_ptr<uint8_t[]> tensor_holder;
    gert::StorageShape filter_shape = {{3, 3, 128, 256}, {3, 3, 128, 256}};
    gert::StorageShape dedy_shape = {{-1, -1, -1, 256}, {-1, -1, -1, 256}};
    auto holder = BuildConv2DBackpropInputContext(tensor_holder, false, {}, filter_shape, ge::FORMAT_HWCN, dedy_shape,
                                                  ge::FORMAT_NHWC);
    auto infer_shape_func = gert::OpImplRegistry::GetInstance().GetOpImpl("Conv2DBackpropInput")->infer_shape;
    EXPECT_EQ(infer_shape_func(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
    EXPECT_EQ(Ops::Base::ToString(*holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0)),
              "[-1, -1, -1, 128]");
}

// NCHW布局同样补推：filter=HWCN语义NCHW[32,64,3,3]、y=NCHW → 期望y=[-1,64,-1,-1]
TEST_F(Conv2DBackpropInputRuntimeInferShape, dynamicInputSizePartialInferNchwSuccess)
{
    std::unique_ptr<uint8_t[]> tensor_holder;
    gert::StorageShape filter_shape = {{32, 64, 3, 3}, {32, 64, 3, 3}};
    gert::StorageShape dedy_shape = {{-1, 64, -1, -1}, {-1, 64, -1, -1}};
    auto holder = BuildConv2DBackpropInputContext(tensor_holder, false, {}, filter_shape, ge::FORMAT_NCHW, dedy_shape,
                                                  ge::FORMAT_NCHW);
    auto infer_shape_func = gert::OpImplRegistry::GetInstance().GetOpImpl("Conv2DBackpropInput")->infer_shape;
    EXPECT_EQ(infer_shape_func(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
    EXPECT_EQ(Ops::Base::ToString(*holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0)),
              "[-1, 64, -1, -1]");
}

// filter的C维未知时不补推，y保持全-1
TEST_F(Conv2DBackpropInputRuntimeInferShape, dynamicInputSizeFilterCUnknownKeepAllUnknown)
{
    std::unique_ptr<uint8_t[]> tensor_holder;
    gert::StorageShape filter_shape = {{32, -1, 3, 3}, {32, -1, 3, 3}};
    gert::StorageShape dedy_shape = {{-1, -1, -1, -1}, {-1, -1, -1, -1}};
    auto holder = BuildConv2DBackpropInputContext(tensor_holder, false, {}, filter_shape, ge::FORMAT_NCHW, dedy_shape,
                                                  ge::FORMAT_NCHW);
    auto infer_shape_func = gert::OpImplRegistry::GetInstance().GetOpImpl("Conv2DBackpropInput")->infer_shape;
    EXPECT_EQ(infer_shape_func(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
    EXPECT_EQ(Ops::Base::ToString(*holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0)),
              "[-1, -1, -1, -1]");
}

// filter为unknown rank([-2])时不补推，y保持全-1
TEST_F(Conv2DBackpropInputRuntimeInferShape, dynamicInputSizeFilterUnknownRankKeepAllUnknown)
{
    std::unique_ptr<uint8_t[]> tensor_holder;
    gert::StorageShape filter_shape = {{-2}, {-2}};
    gert::StorageShape dedy_shape = {{-1, -1, -1, -1}, {-1, -1, -1, -1}};
    auto holder = BuildConv2DBackpropInputContext(tensor_holder, false, {}, filter_shape, ge::FORMAT_NCHW, dedy_shape,
                                                  ge::FORMAT_NCHW);
    auto infer_shape_func = gert::OpImplRegistry::GetInstance().GetOpImpl("Conv2DBackpropInput")->infer_shape;
    EXPECT_EQ(infer_shape_func(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
    EXPECT_EQ(Ops::Base::ToString(*holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0)),
              "[-1, -1, -1, -1]");
}

// InferShapeRange对齐1.0语义：N[0,-1]、H/W[1,-1]、C=filter的C维收敛、shape静态维保持[v,v]
TEST_F(Conv2DBackpropInputRuntimeInferShape, inferShapeRangeDynamicYSuccess)
{
    auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl("Conv2DBackpropInput");
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->infer_shape_range, nullptr);

    gert::Shape filterMin({3, 3, 128, 256});
    gert::Shape filterMax({3, 3, 128, 256});
    gert::Range<gert::Shape> filterRange(&filterMin, &filterMax);
    gert::Shape inputSizeMin({4});
    gert::Shape inputSizeMax({4});
    gert::Range<gert::Shape> inputSizeRange(&inputSizeMin, &inputSizeMax);
    gert::Shape dedyMin({-1, -1, -1, 256});
    gert::Shape dedyMax({-1, -1, -1, 256});
    gert::Range<gert::Shape> dedyRange(&dedyMin, &dedyMax);
    gert::Shape yMin({-1, -1, -1, -1});
    gert::Shape yMax({-1, -1, -1, -1});
    gert::Range<gert::Shape> yRange(&yMin, &yMax);
    auto holder = gert::InferShapeRangeContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .NodeInputTd(0, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_HWCN, ge::FORMAT_HWCN)
                      .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_NHWC, ge::FORMAT_NHWC)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_NHWC, ge::FORMAT_NHWC)
                      .InputShapeRanges({&inputSizeRange, &filterRange, &dedyRange})
                      .OutputShapeRanges({&yRange})
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_NHWC, ge::FORMAT_NHWC)
                      .Build();
    auto* context = holder.GetContext<gert::InferShapeRangeContext>();
    EXPECT_EQ(impl->infer_shape_range(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(*context->GetOutputShapeRange(0)->GetMin(), gert::Shape({0, 1, 1, 128}));
    EXPECT_EQ(*context->GetOutputShapeRange(0)->GetMax(), gert::Shape({-1, -1, -1, 128}));
}

// filter的C维未知时C维range保持-1，其余维仍按语义给下界
TEST_F(Conv2DBackpropInputRuntimeInferShape, inferShapeRangeFilterCUnknownKeepSuccess)
{
    auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl("Conv2DBackpropInput");
    ASSERT_NE(impl->infer_shape_range, nullptr);

    gert::Shape filterMin({3, 3, -1, 256});
    gert::Shape filterMax({3, 3, -1, 256});
    gert::Range<gert::Shape> filterRange(&filterMin, &filterMax);
    gert::Shape inputSizeMin({4});
    gert::Shape inputSizeMax({4});
    gert::Range<gert::Shape> inputSizeRange(&inputSizeMin, &inputSizeMax);
    gert::Shape dedyMin({-1, -1, -1, 256});
    gert::Shape dedyMax({-1, -1, -1, 256});
    gert::Range<gert::Shape> dedyRange(&dedyMin, &dedyMax);
    gert::Shape yMin;
    gert::Shape yMax;
    gert::Range<gert::Shape> yRange(&yMin, &yMax);
    auto holder = gert::InferShapeRangeContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .NodeInputTd(0, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_HWCN, ge::FORMAT_HWCN)
                      .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_NHWC, ge::FORMAT_NHWC)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_NHWC, ge::FORMAT_NHWC)
                      .InputShapeRanges({&inputSizeRange, &filterRange, &dedyRange})
                      .OutputShapeRanges({&yRange})
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_NHWC, ge::FORMAT_NHWC)
                      .Build();
    auto* context = holder.GetContext<gert::InferShapeRangeContext>();
    EXPECT_EQ(impl->infer_shape_range(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(*context->GetOutputShapeRange(0)->GetMin(), gert::Shape({0, 1, 1, -1}));
    EXPECT_EQ(*context->GetOutputShapeRange(0)->GetMax(), gert::Shape({-1, -1, -1, -1}));
}
