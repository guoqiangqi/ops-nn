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
 * \file test_embedding_dense_grad_v2_indices_cast_tiling.cpp
 * \brief
 */
#include <gtest/gtest.h>
#include <cstring>
#include <algorithm>
#include "ut_op_common.h"
#include "kernel_run_context_facker.h"
#include "infershape_test_util.h"
#include "platform/platform_infos_def.h"
#include "../../../op_host/embedding_dense_grad_v2_indices_cast_tiling.h"
#include "../../../op_graph/embedding_dense_grad_v2_indices_cast_proto.h"

TEST(EmbeddingDenseGradV2IndicesCast, infer_shape_keeps_indices_dimensions)
{
    ge::op::EmbeddingDenseGradV2IndicesCast op;
    op.UpdateInputDesc("indices", create_desc({2, 33}, ge::DT_INT64));
    Runtime2TestParam param{{}};
    ASSERT_EQ(InferShapeTest(op, param), ge::GRAPH_SUCCESS);
    EXPECT_EQ(op.GetOutputDescByName("y").GetShape().GetDims(), (std::vector<int64_t>{2, 33}));
}

TEST(EmbeddingDenseGradV2IndicesCast, tile_boundaries_and_invalid_context)
{
    auto impl = gert::OpImplRegistry::GetInstance().GetOpImpl("EmbeddingDenseGradV2IndicesCast");
    ASSERT_NE(impl, nullptr);
    fe::PlatFormInfos platform;
    platform.Init();
    for (uint64_t cores : {uint64_t{0}, uint64_t{40}}) {
        optiling::EmbeddingDenseGradV2IndicesCastCompileInfo info{cores};
        for (int64_t count : {0, 1, 5, 31, 32, 33, 63, 64, 65, 1024, 1025, 40961}) {
            auto data = gert::TilingData::CreateCap(128);
            auto workspace = gert::ContinuousVector::Create<size_t>(1);
            auto ws = reinterpret_cast<gert::ContinuousVector*>(workspace.get());
            gert::StorageShape shape = {{count}, {count}};
            auto holder = gert::TilingContextFaker()
                              .NodeIoNum(1, 1)
                              .IrInstanceNum({1})
                              .InputShapes({&shape})
                              .OutputShapes({&shape})
                              .CompileInfo(&info)
                              .PlatformInfo(reinterpret_cast<char*>(&platform))
                              .NodeInputTd(0, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeOutputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                              .TilingData(data.get())
                              .Workspace(ws)
                              .Build();
            auto context = holder.GetContext<gert::TilingContext>();
            ASSERT_NE(context, nullptr);
            if (count == 0 || cores == 0) {
                EXPECT_EQ(impl->tiling(context), ge::GRAPH_FAILED);
                continue;
            }
            ASSERT_EQ(impl->tiling(context), ge::GRAPH_SUCCESS);
            EXPECT_EQ(context->GetTilingKey(), 0);
            EXPECT_EQ(context->GetBlockDim(), std::min<uint64_t>((count + 1023) / 1024, cores));
            EXPECT_EQ(context->GetWorkspaceSizes(1)[0], 0);
            uint64_t raw[2] = {};
            std::memcpy(raw, context->GetRawTilingData()->GetData(), sizeof(raw));
            EXPECT_EQ(raw[0], count);
            EXPECT_EQ(raw[1], context->GetBlockDim());
        }
    }
}

TEST(EmbeddingDenseGradV2IndicesCast, infer_dtype_is_int32)
{
    auto impl = gert::OpImplRegistry::GetInstance().GetOpImpl("EmbeddingDenseGradV2IndicesCast");
    ASSERT_NE(impl, nullptr);
    ge::DataType input = ge::DT_INT64;
    ge::DataType output = ge::DT_UNDEFINED;
    auto holder = gert::InferDataTypeContextFaker()
                      .NodeIoNum(1, 1)
                      .NodeInputTd(0, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .InputDataTypes({&input})
                      .OutputDataTypes({&output})
                      .Build();
    auto context = holder.GetContext<gert::InferDataTypeContext>();
    ASSERT_NE(context, nullptr);
    ASSERT_EQ(impl->infer_datatype(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_INT32);
}
