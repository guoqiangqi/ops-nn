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
 * \file test_embedding_hash_table_lookup_or_insert_infershape.cpp
 * \brief
 */

#include <iostream>
#include <vector>
#include <gtest/gtest.h>
#include "register/op_impl_registry.h"
#include "kernel_run_context_facker.h"
#include "../../../op_graph/embedding_hash_table_lookup_or_insert_proto.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "log/log.h"
#include "platform/platform_info.h"
#include "../../../../../tests/ut/common/any_value.h"

namespace {
// ----------------EmbeddingHashTableLookupOrInsert-------------------
class EmbeddingHashTableLookupOrInsertProtoTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "EmbeddingHashTableLookupOrInsert Proto Test SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "EmbeddingHashTableLookupOrInsert Proto Test TearDown" << std::endl; }
};

//   pass cases
TEST_F(EmbeddingHashTableLookupOrInsertProtoTest, embedding_hash_table_lookup_or_insert_infer_shape_test1)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 64;
    platformInfo.str_info.short_soc_version = "Ascend950";
    optiCompilationInfo.soc_version = "Ascend950";
    fe::PlatformInfoManager::Instance().platform_info_map_["Ascend950"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);

    auto
        inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("EmbeddingHashTableLookupOrInsert")->infer_shape;

    gert::StorageShape hash_shape = {{
                                         5,
                                     },
                                     {
                                         5,
                                     }};
    gert::StorageShape keys_shape = {{
                                         1,
                                     },
                                     {
                                         1,
                                     }};
    gert::StorageShape values_shape = {{1, 2}, {1, 2}};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&hash_shape, &keys_shape})
                      .OutputShapes({&values_shape})
                      .NodeInputTd(0, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({
                          {"bucket_size", Ops::NN::AnyValue::CreateFrom<int64_t>(6)},
                          {"embedding_dim", Ops::NN::AnyValue::CreateFrom<int64_t>(2)},
                          {"filter_mode", Ops::NN::AnyValue::CreateFrom<std::string>("no_filter")},
                          {"filter_freq", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                          {"default_key_or_value", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                          {"default_key", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                          {"default_value", Ops::NN::AnyValue::CreateFrom<float>(0.0)},
                          {"filter_key_flag", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                          {"filter_key", Ops::NN::AnyValue::CreateFrom<int64_t>(-1)},
                      })
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
}

//   输出首维推导：未知秩/未知维按约定透传，非法负维度与溢出拒绝
static void InferShapeWithKeys(const std::vector<int64_t>& keysDims, ge::graphStatus& result,
                               std::vector<int64_t>& outDims)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 64;
    platformInfo.str_info.short_soc_version = "Ascend950";
    optiCompilationInfo.soc_version = "Ascend950";
    fe::PlatformInfoManager::Instance().platform_info_map_["Ascend950"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);

    auto
        inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("EmbeddingHashTableLookupOrInsert")->infer_shape;

    gert::StorageShape hash_shape = {{5}, {5}};
    gert::StorageShape keys_shape;
    for (auto d : keysDims) {
        keys_shape.MutableOriginShape().AppendDim(d);
        keys_shape.MutableStorageShape().AppendDim(d);
    }
    gert::StorageShape values_shape = {{1, 2}, {1, 2}};
    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&hash_shape, &keys_shape})
                      .OutputShapes({&values_shape})
                      .NodeInputTd(0, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({
                          {"bucket_size", Ops::NN::AnyValue::CreateFrom<int64_t>(6)},
                          {"embedding_dim", Ops::NN::AnyValue::CreateFrom<int64_t>(2)},
                          {"filter_mode", Ops::NN::AnyValue::CreateFrom<std::string>("no_filter")},
                          {"filter_freq", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                          {"default_key_or_value", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                          {"default_key", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                          {"default_value", Ops::NN::AnyValue::CreateFrom<float>(0.0)},
                          {"filter_key_flag", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                          {"filter_key", Ops::NN::AnyValue::CreateFrom<int64_t>(-1)},
                      })
                      .Build();
    result = inferShapeFunc(holder.GetContext<gert::InferShapeContext>());
    auto* outShape = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    outDims.clear();
    if (outShape != nullptr) {
        for (size_t i = 0; i < outShape->GetDimNum(); ++i) {
            outDims.push_back(outShape->GetDim(i));
        }
    }
}

TEST_F(EmbeddingHashTableLookupOrInsertProtoTest, infer_shape_static_keys_dims_multiplied)
{
    ge::graphStatus result;
    std::vector<int64_t> outDims;
    InferShapeWithKeys({2, 3}, result, outDims);
    ASSERT_EQ(result, ge::GRAPH_SUCCESS);
    ASSERT_EQ(outDims, std::vector<int64_t>({6, 2}));
}

TEST_F(EmbeddingHashTableLookupOrInsertProtoTest, infer_shape_unknown_dim_propagates_minus_one)
{
    ge::graphStatus result;
    std::vector<int64_t> outDims;
    InferShapeWithKeys({-1, 3}, result, outDims);
    ASSERT_EQ(result, ge::GRAPH_SUCCESS);
    ASSERT_EQ(outDims, std::vector<int64_t>({-1, 2}));

    InferShapeWithKeys({-1, -1}, result, outDims);
    ASSERT_EQ(result, ge::GRAPH_SUCCESS);
    ASSERT_EQ(outDims, std::vector<int64_t>({-1, 2}));
}

TEST_F(EmbeddingHashTableLookupOrInsertProtoTest, infer_shape_unknown_rank_propagates_minus_two)
{
    ge::graphStatus result;
    std::vector<int64_t> outDims;
    InferShapeWithKeys({-2}, result, outDims);
    ASSERT_EQ(result, ge::GRAPH_SUCCESS);
    ASSERT_EQ(outDims, std::vector<int64_t>({-2}));
}

TEST_F(EmbeddingHashTableLookupOrInsertProtoTest, infer_shape_illegal_negative_dim_rejected)
{
    ge::graphStatus result;
    std::vector<int64_t> outDims;
    InferShapeWithKeys({-3, 3}, result, outDims);
    ASSERT_NE(result, ge::GRAPH_SUCCESS);
}

TEST_F(EmbeddingHashTableLookupOrInsertProtoTest, infer_shape_dim_product_overflow_rejected)
{
    ge::graphStatus result;
    std::vector<int64_t> outDims;
    InferShapeWithKeys({static_cast<int64_t>(4611686018427387904LL), 4}, result, outDims);
    ASSERT_NE(result, ge::GRAPH_SUCCESS);
}

// 1277/1287/1289：输出 dtype 未定义时推导为 float；table_handle 至少 1 个元素；embedding_dim 值域
static void RunLookupInferShapeCase(gert::StorageShape handleShape, int64_t embeddingDim, ge::graphStatus expected)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 64;
    platformInfo.str_info.short_soc_version = "Ascend950";
    optiCompilationInfo.soc_version = "Ascend950";
    fe::PlatformInfoManager::Instance().platform_info_map_["Ascend950"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("EmbeddingHashTableLookupOrInsert")->infer_shape;
    gert::StorageShape keys_shape = {{2}, {2}};
    gert::StorageShape values_shape = {{2, 4}, {2, 4}};
    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&handleShape, &keys_shape})
                      .OutputShapes({&values_shape})
                      .NodeInputTd(0, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"bucket_size", Ops::NN::AnyValue::CreateFrom<int64_t>(6)},
                                  {"embedding_dim", Ops::NN::AnyValue::CreateFrom<int64_t>(embeddingDim)},
                                  {"filter_mode", Ops::NN::AnyValue::CreateFrom<std::string>("no_filter")},
                                  {"filter_freq", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                                  {"default_key_or_value", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"default_key", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                                  {"default_value", Ops::NN::AnyValue::CreateFrom<float>(0.0)},
                                  {"filter_key_flag", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"filter_key", Ops::NN::AnyValue::CreateFrom<int64_t>(-1)}})
                      .Build();
    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), expected);
}

TEST_F(EmbeddingHashTableLookupOrInsertProtoTest, infer_shape_empty_table_handle_rejected)
{
    RunLookupInferShapeCase({{0}, {0}}, 4, ge::GRAPH_FAILED);
}

TEST_F(EmbeddingHashTableLookupOrInsertProtoTest, infer_shape_negative_embedding_dim_rejected)
{
    RunLookupInferShapeCase({{1}, {1}}, -1, ge::GRAPH_FAILED);
}

TEST_F(EmbeddingHashTableLookupOrInsertProtoTest, infer_shape_single_element_handle_accepted)
{
    RunLookupInferShapeCase({{1}, {1}}, 4, ge::GRAPH_SUCCESS);
}

} // namespace
