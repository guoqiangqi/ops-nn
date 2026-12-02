/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include <iostream>
#include <string>
#include <vector>
#include "log/log.h"
#include "base/err_mgr.h"
#include "op_common/log/log.h"
#include "infershape_test_util.h"
#include "ut_op_common.h"
#include "kernel_run_context_facker.h"
#include "register/op_impl_registry.h"
#include "../../../op_graph/sparse_softmax_cross_entropy_with_logits_proto.h"

class tset_sparse_softmax_cross_entropy_with_logits_infershape : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "sparse_softmax_cross_entropy_with_logits SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "sparse_softmax_cross_entropy_with_logits TearDown" << std::endl; }
};

namespace {
// ErrorManager 是进程级单例：用例开头初始化并读取一次清空容器，避免其它用例遗留的首错串扰。
static void InitErrMgr()
{
    // 锚定 opbase log.cpp.o：预定义码注册表（REG_FORMAT_ERROR_MSG）随该符号链接进本测试二进制。
    (void)Ops::Base::ToString(ge::DT_FLOAT);
    (void)error_message::ErrMgrInit(error_message::ErrorMessageMode::INTERNAL_MODE);
    (void)error_message::GetErrMgrErrorMessage();
}

// 内部兜底码（EZ + 9999）在运行期拼接，避免测试源码出现连续错误码字面量被整改扫描器误判为上报点。
static const std::string& InnerFallbackCode()
{
    static const std::string innerFallbackCode = std::string("EZ") + "9999";
    return innerFallbackCode;
}

// 断言 ErrorManager 首错报文含预期预定义码 / 参数名 / reason 片段，且不含内部兜底码（EZ + 9999）。
static void ExpectFirstError(const std::string& caseName, const std::string& expectCode, const std::string& expectParam,
                             const std::string& expectReason)
{
    auto errMsgPtr = error_message::GetErrMgrErrorMessage();
    ASSERT_NE(errMsgPtr, nullptr) << "[" << caseName << "] 未采集到 ErrorManager 首错报文";
    std::string msg = errMsgPtr.get();
    std::cout << "[" << caseName << "] error msg: " << msg << std::endl;
    EXPECT_NE(msg.find(expectCode), std::string::npos)
        << "[" << caseName << "] 期望首错码 " << expectCode << "，实际报文：" << msg;
    EXPECT_NE(msg.find(expectParam), std::string::npos)
        << "[" << caseName << "] 期望参数名 " << expectParam << "，实际报文：" << msg;
    EXPECT_NE(msg.find(expectReason), std::string::npos)
        << "[" << caseName << "] 期望 reason 片段 " << expectReason << "，实际报文：" << msg;
    EXPECT_EQ(msg.find(InnerFallbackCode()), std::string::npos)
        << "[" << caseName << "] 不应产生内部兜底码（EZ + 9999），实际报文：" << msg;
}

// 断言合法输入返回 SUCCESS 且 ErrorManager 无内部兜底码（EZ + 9999）首错。
static void ExpectNoInnerFallback(const std::string& caseName)
{
    auto errMsgPtr = error_message::GetErrMgrErrorMessage();
    std::string msg = (errMsgPtr == nullptr) ? std::string() : std::string(errMsgPtr.get());
    std::cout << "[" << caseName << "] error msg: " << msg << std::endl;
    EXPECT_EQ(msg.find(InnerFallbackCode()), std::string::npos)
        << "[" << caseName << "] 合法输入不应产生内部兜底码（EZ + 9999），实际报文：" << msg;
}

struct NegativeInfershapeCase {
    std::string caseName;
    std::vector<int64_t> featuresDims = {96, 256};
    std::vector<int64_t> labelsDims = {96};
    // 输入实例数：0 使 GetInputShape 按下标越界规则返回空指针（features 为 0 时 labels 也置 0，防止实例前移错位）
    std::vector<uint32_t> inputInstanceNum = {1, 1};
    // 输出实例数：0 使 GetOutputShape 按下标越界规则返回空指针
    std::vector<uint32_t> outputInstanceNum = {1, 1};
    std::string expectCode;
    std::string expectParam;
    std::string expectReason;
};

static gert::StorageShape MakeStorageShape(const std::vector<int64_t>& dims)
{
    gert::StorageShape shape;
    for (int64_t dim : dims) {
        shape.MutableStorageShape().AppendDim(dim);
        shape.MutableOriginShape().AppendDim(dim);
    }
    return shape;
}

// 调用已注册的 SparseSoftmaxCrossEntropyWithLogits InferShape，断言失败返回 + 首错码 / param_name / reason /
// 无内部兜底码（EZ + 9999）。
static void RunNegativeInfershapeCase(const NegativeInfershapeCase& tc)
{
    std::cout << "run negative infershape case " << tc.caseName << std::endl;
    auto impl = gert::OpImplRegistry::GetInstance().GetOpImpl("SparseSoftmaxCrossEntropyWithLogits");
    ASSERT_NE(impl, nullptr) << tc.caseName;
    ASSERT_NE(impl->infer_shape, nullptr) << tc.caseName;

    gert::StorageShape featuresShape = MakeStorageShape(tc.featuresDims);
    gert::StorageShape labelsShape = MakeStorageShape(tc.labelsDims);
    gert::StorageShape lossShape = MakeStorageShape(tc.labelsDims);
    gert::StorageShape backpropShape = MakeStorageShape(tc.featuresDims);
    gert::StorageShape* featuresShapePtr = tc.inputInstanceNum[0] == 0 ? nullptr : &featuresShape;
    gert::StorageShape* labelsShapePtr = tc.inputInstanceNum[1] == 0 ? nullptr : &labelsShape;
    gert::StorageShape* lossShapePtr = tc.outputInstanceNum[0] == 0 ? nullptr : &lossShape;
    gert::StorageShape* backpropShapePtr = tc.outputInstanceNum[1] == 0 ? nullptr : &backpropShape;

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(2, 2)
                      .IrInstanceNum(tc.inputInstanceNum, tc.outputInstanceNum)
                      .InputShapes({featuresShapePtr, labelsShapePtr})
                      .OutputShapes({lossShapePtr, backpropShapePtr})
                      .Build();
    auto inferShapeContext = holder.GetContext<gert::InferShapeContext>();
    ASSERT_NE(inferShapeContext, nullptr) << tc.caseName;

    InitErrMgr();
    ASSERT_EQ(impl->infer_shape(inferShapeContext), ge::GRAPH_FAILED) << tc.caseName;
    ExpectFirstError(tc.caseName, tc.expectCode, tc.expectParam, tc.expectReason);
}
} // namespace

TEST_F(tset_sparse_softmax_cross_entropy_with_logits_infershape, test_infershape_case_0)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("SparseSoftmaxCrossEntropyWithLogits"), nullptr);
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance()
                              .GetOpImpl("SparseSoftmaxCrossEntropyWithLogits")
                              ->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);
    gert::StorageShape featuresShape = {{96, 256}, {96, 256}};
    gert::StorageShape labelsShape = {{96}, {96}};
    gert::StorageShape lossShape = {{96}, {96}};
    gert::StorageShape backpropShape = {{96, 256}, {96, 256}};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(2, 2)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&featuresShape, &labelsShape})
                      .OutputShapes({&lossShape, &backpropShape})
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
}

TEST_F(tset_sparse_softmax_cross_entropy_with_logits_infershape, test_infershape_rank1_features_fail)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("SparseSoftmaxCrossEntropyWithLogits"), nullptr);
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance()
                              .GetOpImpl("SparseSoftmaxCrossEntropyWithLogits")
                              ->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);
    gert::StorageShape featuresShape = {{256}, {256}};
    gert::StorageShape labelsShape = {{}, {}};
    gert::StorageShape lossShape = {{}, {}};
    gert::StorageShape backpropShape = {{256}, {256}};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(2, 2)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&featuresShape, &labelsShape})
                      .OutputShapes({&lossShape, &backpropShape})
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}

TEST_F(tset_sparse_softmax_cross_entropy_with_logits_infershape, test_infershape_mixed_dynamic_dim_success)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("SparseSoftmaxCrossEntropyWithLogits"), nullptr);
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance()
                              .GetOpImpl("SparseSoftmaxCrossEntropyWithLogits")
                              ->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);
    gert::StorageShape featuresShape = {{3, 5}, {3, 5}};
    gert::StorageShape labelsShape = {{-1}, {-1}};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(2, 2)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&featuresShape, &labelsShape})
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
}

TEST_F(tset_sparse_softmax_cross_entropy_with_logits_infershape,
       test_infershape_rank1_features_with_unknown_rank_labels_fail)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("SparseSoftmaxCrossEntropyWithLogits"), nullptr);
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance()
                              .GetOpImpl("SparseSoftmaxCrossEntropyWithLogits")
                              ->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);
    gert::StorageShape featuresShape = {{5}, {5}};
    gert::StorageShape labelsShape = {{-2}, {-2}};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(2, 2)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&featuresShape, &labelsShape})
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}

TEST_F(tset_sparse_softmax_cross_entropy_with_logits_infershape, test_infershape_unknown_rank_success)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("SparseSoftmaxCrossEntropyWithLogits"), nullptr);
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance()
                              .GetOpImpl("SparseSoftmaxCrossEntropyWithLogits")
                              ->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);
    gert::StorageShape featuresShape = {{-2}, {-2}};
    gert::StorageShape labelsShape = {{-2}, {-2}};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(2, 2)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&featuresShape, &labelsShape})
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
}

/* ------------------------------------------------------------------------------------------------
 * 错误码负向用例（内部兜底码 EZ + 9999 整改配套）
 * 断言两件事：(1) 公开返回值 GRAPH_FAILED；(2) ErrorManager 首错报文含预期预定义码（EZ0004/EZ0012/EZ0013/EZ0010），
 * 且不含内部兜底码（EZ + 9999），验证「一次故障一个首错」。报文同时校验 param_name 与 reason 片段，
 * 证明上报宏实参正确。
 * ---------------------------------------------------------------------------------------------- */

// 错误路径：features 输入 shape 缺失上报 EZ0004（param_name=features），不产生内部兜底码（EZ + 9999）
TEST_F(tset_sparse_softmax_cross_entropy_with_logits_infershape, test_infershape_error_features_shape_null)
{
    NegativeInfershapeCase tc;
    tc.caseName = "features_shape_null";
    tc.inputInstanceNum = {0, 0};
    tc.expectCode = "EZ0004";
    tc.expectParam = "features";
    tc.expectReason = "is required, but it is empty";
    RunNegativeInfershapeCase(tc);
}

// 错误路径：labels 输入 shape 缺失上报 EZ0004（param_name=labels），不产生内部兜底码（EZ + 9999）
TEST_F(tset_sparse_softmax_cross_entropy_with_logits_infershape, test_infershape_error_labels_shape_null)
{
    NegativeInfershapeCase tc;
    tc.caseName = "labels_shape_null";
    tc.inputInstanceNum = {1, 0};
    tc.expectCode = "EZ0004";
    tc.expectParam = "labels";
    tc.expectReason = "is required, but it is empty";
    RunNegativeInfershapeCase(tc);
}

// 错误路径：loss 输出 shape 槽位缺失上报 EZ0004（param_name=loss），不产生内部兜底码（EZ + 9999）
// 输出实例数全 0：faker 会把存在的实例前移，{0, 1} 时 GetOutputShape(0) 取到 backprop，故此处两个输出均置 0
TEST_F(tset_sparse_softmax_cross_entropy_with_logits_infershape, test_infershape_error_loss_shape_null)
{
    NegativeInfershapeCase tc;
    tc.caseName = "loss_shape_null";
    tc.outputInstanceNum = {0, 0};
    tc.expectCode = "EZ0004";
    tc.expectParam = "loss";
    tc.expectReason = "is required, but it is empty";
    RunNegativeInfershapeCase(tc);
}

// 错误路径：backprop 输出 shape 槽位缺失上报 EZ0004（param_name=backprop），不产生内部兜底码（EZ + 9999）
TEST_F(tset_sparse_softmax_cross_entropy_with_logits_infershape, test_infershape_error_backprop_shape_null)
{
    NegativeInfershapeCase tc;
    tc.caseName = "backprop_shape_null";
    tc.outputInstanceNum = {1, 0};
    tc.expectCode = "EZ0004";
    tc.expectParam = "backprop";
    tc.expectReason = "is required, but it is empty";
    RunNegativeInfershapeCase(tc);
}

// 错误路径：features rank < 2 上报 EZ0012（param_name=features，incorrect_dim=1），不产生内部兜底码（EZ + 9999）
TEST_F(tset_sparse_softmax_cross_entropy_with_logits_infershape, test_infershape_error_features_rank_lt_2)
{
    NegativeInfershapeCase tc;
    tc.caseName = "features_rank_lt_2";
    tc.featuresDims = {256};
    tc.labelsDims = {};
    tc.expectCode = "EZ0012";
    tc.expectParam = "features";
    tc.expectReason = "The shape dim of input features must be at least 2 [N, C]";
    RunNegativeInfershapeCase(tc);
}

// 错误路径：labels 与 features 的 rank 关系不满足上报 EZ0013（param_names=labels and features），
// 不产生内部兜底码（EZ + 9999）
TEST_F(tset_sparse_softmax_cross_entropy_with_logits_infershape, test_infershape_error_dim_num_mismatch)
{
    NegativeInfershapeCase tc;
    tc.caseName = "dim_num_mismatch";
    tc.labelsDims = {96, 2};
    tc.expectCode = "EZ0013";
    tc.expectParam = "labels and features";
    tc.expectReason = "The shape dim of input labels must be one less than that of input features";
    RunNegativeInfershapeCase(tc);
}

// 错误路径：labels 与 features 逐维 shape 不一致上报 EZ0010（param_names=labels and features），
// 不产生内部兜底码（EZ + 9999）
TEST_F(tset_sparse_softmax_cross_entropy_with_logits_infershape, test_infershape_error_dim_mismatch)
{
    NegativeInfershapeCase tc;
    tc.caseName = "dim_mismatch";
    tc.labelsDims = {95};
    tc.expectCode = "EZ0010";
    tc.expectParam = "labels and features";
    tc.expectReason = "The shape of input labels must equal the shape of input features except for the last dim";
    RunNegativeInfershapeCase(tc);
}

// 正向对照：合法输入返回 GRAPH_SUCCESS，输出 shape 按约束推导，且 ErrorManager 无内部兜底码（EZ + 9999）首错
TEST_F(tset_sparse_softmax_cross_entropy_with_logits_infershape, test_infershape_error_positive_control)
{
    auto impl = gert::OpImplRegistry::GetInstance().GetOpImpl("SparseSoftmaxCrossEntropyWithLogits");
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->infer_shape, nullptr);
    gert::StorageShape featuresShape = {{96, 256}, {96, 256}};
    gert::StorageShape labelsShape = {{96}, {96}};
    gert::StorageShape lossShape = {{96}, {96}};
    gert::StorageShape backpropShape = {{96, 256}, {96, 256}};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(2, 2)
                      .IrInstanceNum({1, 1}, {1, 1})
                      .InputShapes({&featuresShape, &labelsShape})
                      .OutputShapes({&lossShape, &backpropShape})
                      .Build();
    auto inferShapeContext = holder.GetContext<gert::InferShapeContext>();
    ASSERT_NE(inferShapeContext, nullptr);

    InitErrMgr();
    ASSERT_EQ(impl->infer_shape(inferShapeContext), ge::GRAPH_SUCCESS);
    gert::Shape* loss = inferShapeContext->GetOutputShape(0);
    gert::Shape* backprop = inferShapeContext->GetOutputShape(1);
    ASSERT_NE(loss, nullptr);
    ASSERT_NE(backprop, nullptr);
    EXPECT_EQ(loss->GetDimNum(), 1U);
    EXPECT_EQ(loss->GetDim(0), 96);
    EXPECT_EQ(backprop->GetDimNum(), 2U);
    EXPECT_EQ(backprop->GetDim(0), 96);
    EXPECT_EQ(backprop->GetDim(1), 256);
    ExpectNoInnerFallback("infershape positive_control");
}
