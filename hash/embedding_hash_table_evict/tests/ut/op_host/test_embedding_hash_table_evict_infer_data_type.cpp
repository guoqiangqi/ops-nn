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
 * \file test_embedding_hash_table_evict_infer_data_type.cpp
 * \brief
 */

#include <iostream>
#include <gtest/gtest.h>
#include "register/op_impl_registry.h"
#include "kernel_run_context_facker.h"
#include "../../../op_graph/embedding_hash_table_evict_proto.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "log/log.h"
#include "platform/platform_info.h"
#include "../../../../../tests/ut/common/any_value.h"

namespace {
class EmbeddingHashTableEvictProtoTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "EmbeddingHashTableEvict Proto Test SetUp" << std::endl; }
    static void TearDownTestCase() { std::cout << "EmbeddingHashTableEvict Proto Test TearDown" << std::endl; }
};

TEST_F(EmbeddingHashTableEvictProtoTest, embedding_hash_table_evict_infer_datatype_test1)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 64;
    platformInfo.str_info.short_soc_version = "Ascend910_95";
    optiCompilationInfo.soc_version = "Ascend910_95";
    fe::PlatformInfoManager::Instance().platform_info_map_["Ascend910_95"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);

    auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl("EmbeddingHashTableEvict");
    if (opImpl == nullptr) {
        std::cout << "EmbeddingHashTableEvict opImpl is null; check libophost_nn_ut.so registration." << std::endl;
    }
    ASSERT_NE(opImpl, nullptr);
    auto inferDataTypeFunc = opImpl->infer_datatype;
    if (inferDataTypeFunc == nullptr) {
        std::cout << "EmbeddingHashTableEvict infer_datatype is null." << std::endl;
    }
    ASSERT_NE(inferDataTypeFunc, nullptr);

    auto table_handle_dtype = ge::DT_INT64;
    auto keys_dtype = ge::DT_INT64;
    auto sampled_values_dtype = ge::DT_FLOAT;

    auto holder = gert::InferDataTypeContextFaker()
                      .NodeIoNum(3, 0)
                      .IrInputNum(3)
                      .NodeInputTd(0, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .InputDataTypes({&table_handle_dtype, &keys_dtype, &sampled_values_dtype})
                      .Build();

    ASSERT_EQ(inferDataTypeFunc(holder.GetContext<gert::InferDataTypeContext>()), ge::GRAPH_SUCCESS);
}
} // namespace
