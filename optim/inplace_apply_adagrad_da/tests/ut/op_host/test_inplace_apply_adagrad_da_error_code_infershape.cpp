/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*
 * InplaceApplyAdagradDA InferShape 错误码负向用例:
 * 通过真实注册回调触发参数错误, 断言 ErrorManager 唯一首错、精确正式码与字段。
 * 整改对应: op_host/inplace_apply_adagrad_da_infershape.cpp 泛化 OP_LOGE ->
 * EZ0004/EZ0011/EZ0010/EZ0009 正式语义宏。
 * infer_shape 回调由 UT 目标链接的 infershape 模块注册提供(与
 * test_inplace_apply_adagrad_da_infershape.cpp 相同的注册获取方式)。
 */
#include <gtest/gtest.h>

#include "base/err_mgr.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "log/log.h"
#include "platform/platform_info.h"
#include "register/op_impl_registry.h"
#include "ut_op_common.h"
#include "ut_op_util.h"

using namespace ge;

class InplaceApplyAdagradDAErrorCodeInferShapeTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "InplaceApplyAdagradDA ErrorCode InferShape SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "InplaceApplyAdagradDA ErrorCode InferShape TearDown" << std::endl; }

    static void InitPlatform()
    {
        fe::PlatformInfo platformInfo;
        fe::OptionalInfo optiCompilationInfo;
        platformInfo.soc_info.ai_core_cnt = 64;
        platformInfo.str_info.short_soc_version = "Ascend950";
        optiCompilationInfo.soc_version = "Ascend950";
        fe::PlatformInfoManager::Instance().platform_info_map_["Ascend950"] = platformInfo;
        fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);
    }

    static gert::KernelRunContextHolder MakeHolder(const std::vector<gert::Shape*>& inputs,
                                                   const std::vector<gert::Shape*>& outputs)
    {
        gert::InferShapeContextFaker faker;
        faker.NodeIoNum(inputs.size(), outputs.size()).InputShapes(inputs).OutputShapes(outputs);
        for (size_t i = 0; i < inputs.size(); ++i) {
            faker.NodeInputTd(i, (i == 7) ? ge::DT_INT32 : ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND);
        }
        for (size_t i = 0; i < outputs.size(); ++i) {
            faker.NodeOutputTd(i, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND);
        }
        return faker.Build();
    }

    static std::vector<gert::Shape*> StandardInputs(gert::Shape* varShape, gert::Shape* scalarShape,
                                                    gert::Shape* overrideShape = nullptr, size_t overrideIndex = 0)
    {
        std::vector<gert::Shape*> inputs;
        for (size_t i = 0; i < 8; ++i) {
            if (overrideIndex == i && overrideShape != nullptr) {
                inputs.push_back(overrideShape);
            } else if (i >= 4) {
                inputs.push_back(scalarShape);
            } else {
                inputs.push_back(varShape);
            }
        }
        return inputs;
    }
};

// 断言唯一首错 + 精确码 + 关键字段, 并验证消费后无残留(一次故障一个首错)。
static void AssertSingleFormalError(const std::string& expectedCode,
                                    const std::map<std::string, std::string>& expectedArgs)
{
    const auto messages = error_message::GetErrMgrRawErrorMessages();
    ASSERT_EQ(messages.size(), 1U);
    const auto& message = messages.front();
    ASSERT_NE(message.error_id, nullptr);
    EXPECT_EQ(std::string(message.error_id.get()), expectedCode);
    // 宏会自动携带 op_name 等字段, 因此按字段子集匹配而非全量相等。
    std::map<std::string, std::string> arguments;
    for (size_t i = 0; i < message.args_key.size(); ++i) {
        ASSERT_NE(message.args_key[i], nullptr);
        ASSERT_NE(message.args_value[i], nullptr);
        arguments.emplace(message.args_key[i].get(), message.args_value[i].get());
    }
    for (const auto& kv : expectedArgs) {
        ASSERT_EQ(arguments.count(kv.first), 1U) << "missing field " << kv.first;
        if (arguments.count(kv.first) == 1U) {
            EXPECT_EQ(arguments[kv.first], kv.second) << "field " << kv.first;
        }
    }
    EXPECT_TRUE(error_message::GetErrMgrRawErrorMessages().empty());
}

// 负向 1: var rank 超过 8 -> EZ0011, incorrect_dim=9D, correct_dim=at most 8D。
TEST_F(InplaceApplyAdagradDAErrorCodeInferShapeTest, infershape_var_rank_exceeds_max_single_formal_error)
{
    InitPlatform();
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("InplaceApplyAdagradDA")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    gert::Shape var_shape = {2, 2, 2, 2, 2, 2, 2, 2, 2}; // 9D, 超过 MAX_TENSOR_RANK=8
    gert::Shape scalar_shape = {1};
    gert::Shape out_shape_0 = {};
    gert::Shape out_shape_1 = {};
    gert::Shape out_shape_2 = {};

    auto holder = MakeHolder(StandardInputs(&var_shape, &scalar_shape), {&out_shape_0, &out_shape_1, &out_shape_2});
    auto* context = holder.GetContext<gert::InferShapeContext>();

    ASSERT_EQ(error_message::ErrMgrInit(error_message::ErrorMessageMode::INTERNAL_MODE), 0);
    (void)error_message::GetErrMgrRawErrorMessages();
    ASSERT_TRUE(error_message::GetErrMgrRawErrorMessages().empty());
    EXPECT_EQ(inferShapeFunc(context), ge::GRAPH_FAILED);
    AssertSingleFormalError("EZ0011", {{"param_name", "var"}, {"incorrect_dim", "9D"}, {"correct_dim", "at most 8D"}});
}

// 负向 2: tensor 输入 shape 与 var 不一致 -> EZ0010 多 shape 首错。
TEST_F(InplaceApplyAdagradDAErrorCodeInferShapeTest, infershape_tensor_shape_mismatch_single_formal_error)
{
    InitPlatform();
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("InplaceApplyAdagradDA")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    gert::Shape var_shape = {8, 16};
    gert::Shape mismatch_shape = {8, 32}; // grad(3) 与 var 不一致
    gert::Shape scalar_shape = {1};
    gert::Shape out_shape_0 = {};
    gert::Shape out_shape_1 = {};
    gert::Shape out_shape_2 = {};

    auto holder = MakeHolder(StandardInputs(&var_shape, &scalar_shape, &mismatch_shape, 3),
                             {&out_shape_0, &out_shape_1, &out_shape_2});
    auto* context = holder.GetContext<gert::InferShapeContext>();

    ASSERT_EQ(error_message::ErrMgrInit(error_message::ErrorMessageMode::INTERNAL_MODE), 0);
    (void)error_message::GetErrMgrRawErrorMessages();
    ASSERT_TRUE(error_message::GetErrMgrRawErrorMessages().empty());
    EXPECT_EQ(inferShapeFunc(context), ge::GRAPH_FAILED);
    AssertSingleFormalError("EZ0010", {{"param_names", "grad, var"}, {"incorrect_shapes", "[8, 32], [8, 16]"}});
}
