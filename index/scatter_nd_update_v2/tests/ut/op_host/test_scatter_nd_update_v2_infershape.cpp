/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <gtest/gtest.h>
#include "infershape_test_util.h"
#include "ut_op_common.h"
#include "platform/platform_infos_def.h"
#include "platform/platform_info.h"
#include "register/op_impl_registry.h"

using namespace ge;

class ScatterNdUpdateV2InferShapeTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "ScatterNdUpdateV2InferShapeTest SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "ScatterNdUpdateV2InferShapeTest TearDown" << std::endl;
    }
};

/**
 * @brief Dtype推导测试 - float16
 */
TEST_F(ScatterNdUpdateV2InferShapeTest, infer_dtype_float16)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 48;
    platformInfo.str_info.short_soc_version = "Ascend910B";
    optiCompilationInfo.soc_version = "Ascend910B1";
    fe::PlatformInfoManager::Instance().platform_info_map_["Ascend910B1"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);

    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("ScatterNdUpdateV2"), nullptr);
    auto dataTypeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("ScatterNdUpdateV2")->infer_datatype;

    if (dataTypeFunc != nullptr) {
        ge::DataType inputRef0 = ge::DT_FLOAT16;
        ge::DataType inputRef1 = ge::DT_INT32;
        ge::DataType inputRef2 = ge::DT_FLOAT16;
        ge::DataType outputRef0 = ge::DT_FLOAT16;

        auto contextHolder = gert::InferDataTypeContextFaker()
                                 .NodeIoNum(3, 1)
                                 .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                                 .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                                 .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                                 .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                                 .InputDataTypes({&inputRef0, &inputRef1, &inputRef2})
                                 .OutputDataTypes({&outputRef0})
                                 .Build();
        auto context = contextHolder.GetContext<gert::InferDataTypeContext>();
        EXPECT_EQ(dataTypeFunc(context), ge::GRAPH_SUCCESS);
        ASSERT_NE(context, nullptr);

        EXPECT_EQ(context->GetOutputDataType(0), outputRef0);
    }
}

/**
 * @brief Dtype推导测试 - float32
 */
TEST_F(ScatterNdUpdateV2InferShapeTest, infer_dtype_float32)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 48;
    platformInfo.str_info.short_soc_version = "Ascend910B";
    optiCompilationInfo.soc_version = "Ascend910B1";
    fe::PlatformInfoManager::Instance().platform_info_map_["Ascend910B1"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);

    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("ScatterNdUpdateV2"), nullptr);
    auto dataTypeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("ScatterNdUpdateV2")->infer_datatype;

    if (dataTypeFunc != nullptr) {
        ge::DataType inputRef0 = ge::DT_FLOAT;
        ge::DataType inputRef1 = ge::DT_INT32;
        ge::DataType inputRef2 = ge::DT_FLOAT;
        ge::DataType outputRef0 = ge::DT_FLOAT;

        auto contextHolder = gert::InferDataTypeContextFaker()
                                 .NodeIoNum(3, 1)
                                 .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                                 .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                                 .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                                 .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                                 .InputDataTypes({&inputRef0, &inputRef1, &inputRef2})
                                 .OutputDataTypes({&outputRef0})
                                 .Build();
        auto context = contextHolder.GetContext<gert::InferDataTypeContext>();
        EXPECT_EQ(dataTypeFunc(context), ge::GRAPH_SUCCESS);
        ASSERT_NE(context, nullptr);

        EXPECT_EQ(context->GetOutputDataType(0), outputRef0);
    }
}

/**
 * @brief Dtype推导测试 - int64 indices
 */
TEST_F(ScatterNdUpdateV2InferShapeTest, infer_dtype_int64_indices)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 48;
    platformInfo.str_info.short_soc_version = "Ascend910B";
    optiCompilationInfo.soc_version = "Ascend910B1";
    fe::PlatformInfoManager::Instance().platform_info_map_["Ascend910B1"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);

    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("ScatterNdUpdateV2"), nullptr);
    auto dataTypeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("ScatterNdUpdateV2")->infer_datatype;

    if (dataTypeFunc != nullptr) {
        ge::DataType inputRef0 = ge::DT_FLOAT;
        ge::DataType inputRef1 = ge::DT_INT64;
        ge::DataType inputRef2 = ge::DT_FLOAT;
        ge::DataType outputRef0 = ge::DT_FLOAT;

        auto contextHolder = gert::InferDataTypeContextFaker()
                                 .NodeIoNum(3, 1)
                                 .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                                 .NodeInputTd(1, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                                 .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                                 .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                                 .InputDataTypes({&inputRef0, &inputRef1, &inputRef2})
                                 .OutputDataTypes({&outputRef0})
                                 .Build();
        auto context = contextHolder.GetContext<gert::InferDataTypeContext>();
        EXPECT_EQ(dataTypeFunc(context), ge::GRAPH_SUCCESS);
        ASSERT_NE(context, nullptr);

        EXPECT_EQ(context->GetOutputDataType(0), outputRef0);
    }
}

/**
 * @brief Dtype推导测试 - int32 var
 */
TEST_F(ScatterNdUpdateV2InferShapeTest, infer_dtype_int32_var)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 48;
    platformInfo.str_info.short_soc_version = "Ascend910B";
    optiCompilationInfo.soc_version = "Ascend910B1";
    fe::PlatformInfoManager::Instance().platform_info_map_["Ascend910B1"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);

    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("ScatterNdUpdateV2"), nullptr);
    auto dataTypeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("ScatterNdUpdateV2")->infer_datatype;

    if (dataTypeFunc != nullptr) {
        ge::DataType inputRef0 = ge::DT_INT32;
        ge::DataType inputRef1 = ge::DT_INT32;
        ge::DataType inputRef2 = ge::DT_INT32;
        ge::DataType outputRef0 = ge::DT_INT32;

        auto contextHolder = gert::InferDataTypeContextFaker()
                                 .NodeIoNum(3, 1)
                                 .NodeInputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                                 .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                                 .NodeInputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                                 .NodeOutputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                                 .InputDataTypes({&inputRef0, &inputRef1, &inputRef2})
                                 .OutputDataTypes({&outputRef0})
                                 .Build();
        auto context = contextHolder.GetContext<gert::InferDataTypeContext>();
        EXPECT_EQ(dataTypeFunc(context), ge::GRAPH_SUCCESS);
        ASSERT_NE(context, nullptr);

        EXPECT_EQ(context->GetOutputDataType(0), outputRef0);
    }
}
