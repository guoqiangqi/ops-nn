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
 * \file test_index_put_tiling.cpp
 * \brief IndexPut tiling UT: 覆盖核切分(frontCore/tailCore 边界)、sliceSize、accumulate 开关、
 *        indexSize=0 空索引、inputShape 传递等 tiling 关键分支。
 */
#include <iostream>
#include <map>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "kernel_run_context_facker.h"
#include "platform/platform_infos_def.h"
#include "register/op_impl_registry.h"
#include "test_cube_util.h"
#include "ut_op_common.h"
#include "ut_op_util.h"
#include "../../../op_kernel/index_put_tiling_data.h"

namespace optiling {

// compile info: coreNum = 40 (910B AIV)
struct IndexPutCompileInfoUt {
    int64_t coreNum = 40;
    int64_t ubSize = 196608;
    size_t workspaceSize = 0;
};

ge::graphStatus RunIndexPutTiling(gert::StorageShape& xShape, gert::StorageShape& valueShape,
                                  gert::StorageShape& indexedSizesShape, gert::StorageShape& indexedStridesShape,
                                  const std::vector<gert::StorageShape>& idxShapes, bool accumulate,
                                  IndexPutTilingData* outTilingData, size_t* outWorkspaceSize = nullptr)
{
    std::string opType("IndexPut");
    auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str());
    if (opImpl == nullptr || opImpl->tiling == nullptr) {
        return ge::GRAPH_FAILED;
    }

    auto compileInfo = IndexPutCompileInfoUt();
    auto tilingData = gert::TilingData::CreateCap(4096);
    auto workspaceSizeHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto workspaceSize = reinterpret_cast<gert::ContinuousVector*>(workspaceSizeHolder.get());
    if (tilingData == nullptr || workspaceSize == nullptr) {
        return ge::GRAPH_FAILED;
    }

    // 输入: 0 self / 1 value / 2 indexed_sizes / 3 indexed_strides / 4+ indices(dynamic tensor list)
    // dynamic 输入个数 = idxShapes.size(), 通过 IrInstanceNum 的第 4 个分量表达
    std::vector<uint32_t> instanceNum(5, 1);
    instanceNum[4] = static_cast<uint32_t>(idxShapes.size());
    std::vector<gert::StorageShape*> shapes{&xShape, &valueShape, &indexedSizesShape, &indexedStridesShape};
    for (const auto& s : idxShapes) {
        shapes.push_back(const_cast<gert::StorageShape*>(&s));
    }

    auto holder = gert::TilingContextFaker()
                      .SetOpType("IndexPut")
                      .NodeIoNum(5, 1)
                      .IrInstanceNum(instanceNum)
                      .InputShapes(shapes)
                      .OutputShapes({&xShape})
                      .CompileInfo(&compileInfo)
                      .NodeAttrs({{"accumulate", Ops::NN::AnyValue::CreateFrom<bool>(accumulate)}})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(tilingData.get())
                      .Workspace(workspaceSize)
                      .Build();
    auto tilingContext = holder.GetContext<gert::TilingContext>();
    if (tilingContext == nullptr) {
        return ge::GRAPH_FAILED;
    }

    auto ret = opImpl->tiling(tilingContext);
    if (ret == ge::GRAPH_SUCCESS) {
        auto td = tilingContext->GetTilingData<IndexPutTilingData>();
        *outTilingData = *td;
        if (outWorkspaceSize != nullptr) {
            *outWorkspaceSize = tilingContext->GetWorkspaceSizes(1)[0];
        }
    }
    return ret;
}

TEST(IndexPutTiling, SingleIdx_1D_SmallK) {
    // self [4096], value [64], K=64 < coreNum*32 -> 1 核
    gert::StorageShape xShape = {{4096}, {4096}};
    gert::StorageShape valueShape = {{64}, {64}};
    gert::StorageShape sizesShape = {{1}, {1}};
    gert::StorageShape stridesShape = {{1}, {1}};
    gert::StorageShape idxShape = {{64}, {64}};
    std::vector<gert::StorageShape> idxShapes{idxShape};
    IndexPutTilingData td;
    size_t ws = 0;
    auto ret = RunIndexPutTiling(xShape, valueShape, sizesShape, stridesShape, idxShapes, false, &td, &ws);
    ASSERT_EQ(ret, ge::GRAPH_SUCCESS);
    EXPECT_EQ(td.indexSize, 64);
    EXPECT_EQ(td.indexedDimNum, 1);
    EXPECT_EQ(td.indexedSizesNum, 1);
    EXPECT_EQ(td.accumulateMode, 0);
    EXPECT_EQ(td.sliceSize, 1);
    EXPECT_EQ(td.coreNums, 1);
    EXPECT_EQ(td.frontCoreNums, 0);
    EXPECT_EQ(td.frontCoreIndicesNums, 64);
    EXPECT_EQ(td.tailCoreIndicesNums, 64);
    EXPECT_EQ(td.inputShape[0], 4096);
    EXPECT_EQ(td.inputDimNum, 1);
}

TEST(IndexPutTiling, SingleIdx_1D_LargeK_MultiCore) {
    // self [131072], value [131072], K=131072 -> 多核切分 frontCore/tailCore
    gert::StorageShape xShape = {{131072}, {131072}};
    gert::StorageShape valueShape = {{131072}, {131072}};
    gert::StorageShape sizesShape = {{1}, {1}};
    gert::StorageShape stridesShape = {{1}, {1}};
    gert::StorageShape idxShape = {{131072}, {131072}};
    std::vector<gert::StorageShape> idxShapes{idxShape};
    IndexPutTilingData td;
    auto ret = RunIndexPutTiling(xShape, valueShape, sizesShape, stridesShape, idxShapes, true, &td);
    ASSERT_EQ(ret, ge::GRAPH_SUCCESS);
    EXPECT_EQ(td.indexSize, 131072);
    EXPECT_EQ(td.accumulateMode, 1);
    EXPECT_GT(td.coreNums, 1);
    EXPECT_EQ(td.frontCoreNums, td.coreNums - 1);
    // frontCoreIndicesNums = ceil(K/coreNums), tailCore 收尾
    uint64_t perCore = (131072 + td.coreNums - 1) / td.coreNums;
    EXPECT_EQ(td.frontCoreIndicesNums, perCore);
    EXPECT_EQ(td.tailCoreIndicesNums, 131072 - (td.coreNums - 1) * perCore);
    EXPECT_EQ(td.frontCoreIndicesNums * (td.coreNums - 1) + td.tailCoreIndicesNums, 131072);
}

TEST(IndexPutTiling, RowIdx_2D_SliceSize) {
    // self [64, 768], value [64, 768] (行索引整行), sliceSize=768
    gert::StorageShape xShape = {{64, 768}, {64, 768}};
    gert::StorageShape valueShape = {{64, 768}, {64, 768}};
    gert::StorageShape sizesShape = {{1}, {1}};
    gert::StorageShape stridesShape = {{1}, {1}};
    gert::StorageShape idxShape = {{64}, {64}};
    std::vector<gert::StorageShape> idxShapes{idxShape};
    IndexPutTilingData td;
    auto ret = RunIndexPutTiling(xShape, valueShape, sizesShape, stridesShape, idxShapes, false, &td);
    ASSERT_EQ(ret, ge::GRAPH_SUCCESS);
    EXPECT_EQ(td.indexSize, 64);
    EXPECT_EQ(td.sliceSize, 768);
    EXPECT_EQ(td.sliceSizeAligned, 768);
    EXPECT_EQ(td.inputDimNum, 2);
    EXPECT_EQ(td.inputShape[0], 64);
    EXPECT_EQ(td.inputShape[1], 768);
}

TEST(IndexPutTiling, MultiIdx_2D) {
    // self [128, 256], 两个索引张量 K=128 (multi 索引), sliceSize=256
    gert::StorageShape xShape = {{128, 256}, {128, 256}};
    gert::StorageShape valueShape = {{128, 256}, {128, 256}};
    gert::StorageShape sizesShape = {{2}, {2}};
    gert::StorageShape stridesShape = {{2}, {2}};
    gert::StorageShape idxShape0 = {{128}, {128}};
    gert::StorageShape idxShape1 = {{128}, {128}};
    std::vector<gert::StorageShape> idxShapes{idxShape0, idxShape1};
    IndexPutTilingData td;
    auto ret = RunIndexPutTiling(xShape, valueShape, sizesShape, stridesShape, idxShapes, true, &td);
    ASSERT_EQ(ret, ge::GRAPH_SUCCESS);
    EXPECT_EQ(td.indexedDimNum, 2);
    EXPECT_EQ(td.indexedSizesNum, 2);
    EXPECT_EQ(td.sliceSize, 256);
    EXPECT_EQ(td.accumulateMode, 1);
}

TEST(IndexPutTiling, EmptyIndex) {
    // K=0 空索引: 1 核, 无索引分配
    gert::StorageShape xShape = {{4096}, {4096}};
    gert::StorageShape valueShape = {{0}, {0}};
    gert::StorageShape sizesShape = {{1}, {1}};
    gert::StorageShape stridesShape = {{1}, {1}};
    gert::StorageShape idxShape = {{0}, {0}};
    std::vector<gert::StorageShape> idxShapes{idxShape};
    IndexPutTilingData td;
    auto ret = RunIndexPutTiling(xShape, valueShape, sizesShape, stridesShape, idxShapes, false, &td);
    ASSERT_EQ(ret, ge::GRAPH_SUCCESS);
    EXPECT_EQ(td.indexSize, 0);
    EXPECT_EQ(td.coreNums, 1);
    EXPECT_EQ(td.frontCoreIndicesNums, 0);
    EXPECT_EQ(td.tailCoreIndicesNums, 0);
    EXPECT_EQ(td.sliceSize, 1);
}

} // namespace optiling
