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
 * \file test_embedding_hash_table_export_infershape.cpp
 * \brief
 */

#include <iostream>
#include <memory>
#include <vector>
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
    static void SetUpTestCase() { std::cout << "EmbeddingHashTableExport Proto Test SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "EmbeddingHashTableExport Proto Test TearDown" << std::endl; }
};

//   pass cases
TEST_F(EmbeddingHashTableExportProtoTest, embedding_hash_table_export_infer_shape_test1)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 64;
    platformInfo.str_info.short_soc_version = "Ascend950";
    optiCompilationInfo.soc_version = "Ascend950";
    fe::PlatformInfoManager::Instance().platform_info_map_["Ascend950"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);

    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("EmbeddingHashTableExport")->infer_shape;

    // inputs
    gert::StorageShape in_shape{{1}, {1}};

    // outputs
    gert::StorageShape key_shape, counter_shape, filter_shape, value_shape;

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(4, 4)
                      .IrInstanceNum({1, 1, 1, 1})
                      .InputShapes({&in_shape, &in_shape, &in_shape, &in_shape})
                      .OutputShapes({&key_shape, &counter_shape, &filter_shape, &value_shape})
                      .NodeInputTd(0, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_UINT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, ge::DT_UINT8, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"export_mode", Ops::NN::AnyValue::CreateFrom<string>("all")},
                                  {"filtered_export_flag", Ops::NN::AnyValue::CreateFrom<bool>(true)}})
                      .Build();

    auto context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_EQ(inferShapeFunc(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputShape(0)->GetDimNum(), 1U);
    EXPECT_EQ(context->GetOutputShape(0)->GetDim(0), -1);
    EXPECT_EQ(context->GetOutputShape(1)->GetDim(0), -1);
    EXPECT_EQ(context->GetOutputShape(2)->GetDim(0), -1);
    EXPECT_EQ(context->GetOutputShape(3)->GetDimNum(), 2U);
    EXPECT_EQ(context->GetOutputShape(3)->GetDim(0), -1);
    EXPECT_EQ(context->GetOutputShape(3)->GetDim(1), -1);
}

TEST_F(EmbeddingHashTableExportProtoTest, rejects_negative_table_size)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("EmbeddingHashTableExport")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    auto createTensor = [](const std::vector<int64_t>& values, std::unique_ptr<uint8_t[]>& tensorHolder) {
        size_t totalSize = 0;
        tensorHolder = gert::Tensor::CreateFollowing(static_cast<int64_t>(values.size()), ge::DT_INT64, totalSize);
        auto tensor = reinterpret_cast<gert::Tensor*>(tensorHolder.get());
        tensor->MutableStorageShape().AppendDim(static_cast<int64_t>(values.size()));
        tensor->MutableOriginShape().AppendDim(static_cast<int64_t>(values.size()));
        tensor->SetOriginFormat(ge::FORMAT_ND);
        tensor->SetStorageFormat(ge::FORMAT_ND);
        (void)memcpy_s(tensor->GetData<uint8_t>(), totalSize - sizeof(gert::Tensor), values.data(),
                       values.size() * sizeof(int64_t));
        return tensor;
    };

    std::unique_ptr<uint8_t[]> handlesHolder;
    std::unique_ptr<uint8_t[]> sizesHolder;
    std::unique_ptr<uint8_t[]> dimsHolder;
    std::unique_ptr<uint8_t[]> bucketsHolder;
    auto handles = createTensor({1}, handlesHolder);
    auto sizes = createTensor({-1}, sizesHolder);
    auto dims = createTensor({2}, dimsHolder);
    auto buckets = createTensor({4}, bucketsHolder);
    gert::Shape keyShape, counterShape, filterShape, valueShape;
    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(4, 4)
                      .IrInstanceNum({1, 1, 1, 1})
                      .InputShapes({handles, sizes, dims, buckets})
                      .OutputShapes({&keyShape, &counterShape, &filterShape, &valueShape})
                      .NodeInputTd(0, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_UINT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, ge::DT_UINT8, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    EXPECT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}

} // namespace
