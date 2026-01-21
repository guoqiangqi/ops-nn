/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
 * BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE. See LICENSE in the root of
 * the software repository for the full text of the License.
 */

/*!
 * \file test_init_embedding_hash_table_infershape.cpp
 * \brief
 */

#include <iostream>
#include <gtest/gtest.h>
#include "register/op_impl_registry.h"
#include "kernel_run_context_facker.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "log/log.h"
#include "platform/platform_info.h"
#include "../../../../../tests/ut/common/any_value.h"

namespace {
// ----------------InitEmbeddingHashTable-------------------
class InitEmbeddingHashTableProtoTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "InitEmbeddingHashTable Proto Test SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "InitEmbeddingHashTable Proto Test TearDown" << std::endl;
    }
};

//   pass cases
TEST_F(InitEmbeddingHashTableProtoTest, init_embedding_hash_table_infer_shape_test1)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 64;
    platformInfo.str_info.short_soc_version = "Ascend910_95";
    optiCompilationInfo.soc_version = "Ascend910_95";
    fe::PlatformInfoManager::Instance().platform_info_map_["Ascend910_95"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);

    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("InitEmbeddingHashTable")->infer_shape;

    gert::StorageShape table_handle = {{5}, {5}};
    gert::StorageShape sampled_values = {{16}, {16}};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&table_handle, &sampled_values})
                      .OutputShapes({&table_handle})
                      .NodeInputTd(0, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"bucket_size", Ops::NN::AnyValue::CreateFrom<int64_t>(4)},
                                  {"embedding_dim", Ops::NN::AnyValue::CreateFrom<int64_t>(4)},
                                  {"initializer_mode", Ops::NN::AnyValue::CreateFrom<string>("random")},
                                  {"constant_value", Ops::NN::AnyValue::CreateFrom<float>(0.0)}})
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
}

TEST_F(InitEmbeddingHashTableProtoTest, init_embedding_hash_table_infer_dtype_test1)
{
    // Define constants
    int table_size = 5;
    int sampled_values_size = 16;
    int bucket_size = 4;
    int embedding_dim = 4;
    std::string initializer_mode = "random";
    float constant_value = 0.0;

    // Get the datatype function from the op registry
    auto data_type_func =
        gert::OpImplRegistry::GetInstance().GetOpImpl("InitEmbeddingHashTable")->infer_datatype;

    // Input and output data types
    ge::DataType input_0 = ge::DT_INT64;
    ge::DataType input_1 = ge::DT_FLOAT;
    ge::DataType output_0 = ge::DT_INT64;

    // Create the context holder with attributes and data types
    auto context_holder = gert::InferDataTypeContextFaker()
                              .IrInputNum(2)
                              .NodeIoNum(2, 1)
                              .NodeInputTd(0, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeOutputTd(0, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                              .InputDataTypes({&input_0, &input_1})
                              .OutputDataTypes({&output_0})
                              .NodeAttrs({
                                  {"bucket_size", Ops::NN::AnyValue::CreateFrom<int64_t>(bucket_size)},
                                  {"embedding_dim", Ops::NN::AnyValue::CreateFrom<int64_t>(embedding_dim)},
                                  {"initializer_mode", Ops::NN::AnyValue::CreateFrom<std::string>(initializer_mode)},
                                  {"constant_value", Ops::NN::AnyValue::CreateFrom<float>(constant_value)},
                              })
                              .Build();

    auto context = context_holder.GetContext<gert::InferDataTypeContext>();

    // Add assertions to validate the results
    EXPECT_EQ(data_type_func(context), ge::GRAPH_SUCCESS);
    ASSERT_NE(context, nullptr);
}

} // namespace