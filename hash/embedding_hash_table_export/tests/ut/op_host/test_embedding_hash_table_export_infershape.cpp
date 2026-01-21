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
 * \file test_embedding_hash_table_export_infershape.cpp
 * \brief
 */

#include <iostream>
#include <gtest/gtest.h>
#include "register/op_impl_registry.h"
#include "kernel_run_context_facker.h"
#include "../../../op_graph/embedding_hash_table_export_proto.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "log/log.h"
#include "platform/platform_info.h"
#include "../../../../../tests/ut/common/any_value.h"

namespace {
// ----------------EmbeddingHashTableExport-------------------
class EmbeddingHashTableExportProtoTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "EmbeddingHashTableExport Proto Test SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "EmbeddingHashTableExport Proto Test TearDown" << std::endl;
    }
};

//   pass cases
TEST_F(EmbeddingHashTableExportProtoTest, embedding_hash_table_export_infer_shape_test1)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 64;
    platformInfo.str_info.short_soc_version = "Ascend910_95";
    optiCompilationInfo.soc_version = "Ascend910_95";
    fe::PlatformInfoManager::Instance().platform_info_map_["Ascend910_95"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);

    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("EmbeddingHashTableExport")->infer_shape;

    // inputs
    gert::StorageShape in_shape{{1}, {1}};

    // outputs
    gert::StorageShape out_shape{{20}, {20}};

    auto holder =
        gert::InferShapeContextFaker()
            .NodeIoNum(4, 4)
            .IrInstanceNum({1, 1, 1, 1})
            .InputShapes({&in_shape, &in_shape, &in_shape, &in_shape})
            .OutputShapes({&out_shape, &out_shape, &out_shape, &out_shape})
            .NodeInputTd(0, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
            .NodeInputTd(1, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
            .NodeInputTd(2, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
            .NodeInputTd(3, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
            .NodeOutputTd(0, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
            .NodeOutputTd(1, ge::DT_UINT64, ge::FORMAT_ND, ge::FORMAT_ND)
            .NodeOutputTd(2, ge::DT_UINT8, ge::FORMAT_ND, ge::FORMAT_ND)
            .NodeOutputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
            .NodeAttrs(
                {{"export_mode", Ops::NN::AnyValue::CreateFrom<string>("all")},
                 {"filtered_export_flag", Ops::NN::AnyValue::CreateFrom<bool>(true)}})
            .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
}

TEST_F(EmbeddingHashTableExportProtoTest, embedding_hash_table_export_infer_dtype_test1)
{
    // Define constants
    int batch_size = 1;
    int dim = 20;
    std::string export_mode = "all";
    bool filtered_export_flag = true;

    // Get the datatype function from the op registry
    auto data_type_func = gert::OpImplRegistry::GetInstance().GetOpImpl("EmbeddingHashTableExport")->infer_datatype;

    // Input and output data types
    ge::DataType input_0 = ge::DT_INT64;
    ge::DataType input_1 = ge::DT_INT64;
    ge::DataType input_2 = ge::DT_INT64;
    ge::DataType input_3 = ge::DT_INT64;
    ge::DataType output_0 = ge::DT_INT64;
    ge::DataType output_1 = ge::DT_UINT64;
    ge::DataType output_2 = ge::DT_UINT8;
    ge::DataType output_3 = ge::DT_FLOAT;

    // Define vector for embeddings
    std::vector<int64_t> input_shape = {batch_size, dim};
    std::vector<int64_t> output_shape = {dim, dim};

    // Create the context holder with attributes and data types
    auto context_holder = gert::InferDataTypeContextFaker()
                              .IrInputNum(4)
                              .NodeIoNum(4, 4)
                              .NodeInputTd(0, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeInputTd(1, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeInputTd(2, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeInputTd(3, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeOutputTd(0, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeOutputTd(1, ge::DT_UINT64, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeOutputTd(2, ge::DT_UINT8, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeOutputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeAttrs({{"export_mode", Ops::NN::AnyValue::CreateFrom<std::string>(export_mode)},
                                          {"filtered_export_flag", Ops::NN::AnyValue::CreateFrom<bool>(filtered_export_flag)}})
                              .InputDataTypes({&input_0, &input_1, &input_2, &input_3})
                              .OutputDataTypes({&output_0, &output_1, &output_2, &output_3})
                              .Build();

    auto context = context_holder.GetContext<gert::InferDataTypeContext>();

    // Add assertions to validate the results
    EXPECT_EQ(data_type_func(context), ge::GRAPH_SUCCESS);
    ASSERT_NE(context, nullptr);

    // Check the output data types
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_INT64);
    EXPECT_EQ(context->GetOutputDataType(1), ge::DT_UINT64);
    EXPECT_EQ(context->GetOutputDataType(2), ge::DT_UINT8);
    EXPECT_EQ(context->GetOutputDataType(3), ge::DT_FLOAT);
}

TEST_F(EmbeddingHashTableExportProtoTest, embedding_hash_table_export_infershape_test2)
{
    gert::StorageShape table_handles_shape = {{2}, {2}};
    gert::StorageShape bucket_sizes_shape = {{2}, {2}};

    // Create output shapes for 2 tables * 4 outputs each = 8 outputs
    gert::Shape keys_shape_0 = {{100}};
    gert::Shape counters_shape_0 = {{100}};
    gert::Shape filter_flags_shape_0 = {{100}};
    gert::Shape values_shape_0 = {{100, 64}};
    gert::Shape keys_shape_1 = {{200}};
    gert::Shape counters_shape_1 = {{200}};
    gert::Shape filter_flags_shape_1 = {{200}};
    gert::Shape values_shape_1 = {{200, 128}};

    gert::Shape expected_keys_shape_0 = {100};
    gert::Shape expected_values_shape_0 = {100, 64};

    // Create table_sizes tensor with data
    vector<int64_t> table_sizes_data{100, 200};
    size_t table_sizes_total_size = 0;
    auto table_sizes_tensor_holder =
        gert::Tensor::CreateFollowing(2, ge::DT_INT64, table_sizes_total_size);
    auto table_sizes_tensor = reinterpret_cast<gert::Tensor*>(table_sizes_tensor_holder.get());
    table_sizes_tensor->MutableStorageShape().AppendDim(2);
    table_sizes_tensor->MutableOriginShape().AppendDim(2);
    table_sizes_tensor->SetOriginFormat(ge::FORMAT_ND);
    table_sizes_tensor->SetStorageFormat(ge::FORMAT_ND);
    (void)memcpy_s(
        table_sizes_tensor->GetData<uint8_t>(), table_sizes_total_size - sizeof(gert::Tensor),
        table_sizes_data.data(), table_sizes_data.size() * sizeof(int64_t));

    // Create embedding_dims tensor with data
    vector<int64_t> embedding_dims_data{64, 128};
    size_t embedding_dims_total_size = 0;
    auto embedding_dims_tensor_holder =
        gert::Tensor::CreateFollowing(2, ge::DT_INT64, embedding_dims_total_size);
    auto embedding_dims_tensor = reinterpret_cast<gert::Tensor*>(embedding_dims_tensor_holder.get());
    embedding_dims_tensor->MutableStorageShape().AppendDim(2);
    embedding_dims_tensor->MutableOriginShape().AppendDim(2);
    embedding_dims_tensor->SetOriginFormat(ge::FORMAT_ND);
    embedding_dims_tensor->SetStorageFormat(ge::FORMAT_ND);
    (void)memcpy_s(
        embedding_dims_tensor->GetData<uint8_t>(), embedding_dims_total_size - sizeof(gert::Tensor),
        embedding_dims_data.data(), embedding_dims_data.size() * sizeof(int64_t));

    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("EmbeddingHashTableExport")->infer_shape;
    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(4, 8)  // 4 inputs, 8 outputs (2 tables * 4 outputs each)
                      .IrInstanceNum({1, 1, 1, 1, 1, 1, 1, 1})
                      .InputShapes({&table_handles_shape, table_sizes_tensor, embedding_dims_tensor, &bucket_sizes_shape})
                      .OutputShapes({&keys_shape_0, &counters_shape_0, &filter_flags_shape_0, &values_shape_0,
                                     &keys_shape_1, &counters_shape_1, &filter_flags_shape_1, &values_shape_1})
                      .NodeInputTd(0, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_UINT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, ge::DT_UINT8, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(4, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(5, ge::DT_UINT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(6, ge::DT_UINT8, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(7, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs(
                          {{"export_mode", Ops::NN::AnyValue::CreateFrom<string>("all")},
                           {"filtered_export_flag", Ops::NN::AnyValue::CreateFrom<bool>(true)}})
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);

    auto output_keys_0 = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    ASSERT_EQ(Ops::Base::ToString(*output_keys_0), Ops::Base::ToString(expected_keys_shape_0));
    auto output_values_0 = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(6);
    ASSERT_EQ(Ops::Base::ToString(*output_values_0), Ops::Base::ToString(expected_values_shape_0));
}

} // namespace