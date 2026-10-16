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
 * \file test_index_put_with_sort_v2.cpp
 * \brief
 */

#include <algorithm>
#include <iostream>
#include <fstream>
#include <vector>
#include <gtest/gtest.h>

#include "log/log.h"
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "platform/platform_infos_def.h"
#include "ut_op_util.h"
#include "../../../../op_host/arch35/index_put_with_sort_v2_tiling_arch35.h"

using namespace ut_util;
using namespace std;
using namespace ge;

static string TilingData2Str(const gert::TilingData* tiling_data)
{
    auto data = tiling_data->GetData();
    string result;
    for (size_t i = 0; i < tiling_data->GetDataSize(); i += sizeof(int32_t)) {
        result += std::to_string((reinterpret_cast<const int32_t*>(tiling_data->GetData())[i / sizeof(int32_t)]));
        result += " ";
    }
    return result;
}

class IndexPutWithSortV2ImportTiling : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "IndexPutWithSortV2ImportTiling SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "IndexPutWithSortV2ImportTiling TearDown" << std::endl; }
};

template <typename T>
void SetConstInput(size_t const_index, ge::DataType dtype, T* const_data, int64_t data_size,
                   std::vector<std::pair<size_t, std::unique_ptr<uint8_t[]>>>& const_tensors)
{
    std::unique_ptr<uint8_t[]> input_tensor_holder = std::unique_ptr<uint8_t[]>(
        new uint8_t[sizeof(gert::Tensor) + sizeof(T) * data_size]);
    auto input_tensor = reinterpret_cast<gert::Tensor*>(input_tensor_holder.get());
    gert::Tensor tensor({{data_size}, {data_size}},         // shape
                        {ge::FORMAT_ND, ge::FORMAT_ND, {}}, // format
                        gert::kFollowing,                   // placement
                        dtype,                              // dtype
                        nullptr);
    std::memcpy(input_tensor, &tensor, sizeof(gert::Tensor));
    auto tensor_data = reinterpret_cast<T*>(input_tensor + 1);
    for (int64_t i = 0; i < data_size; i++) {
        tensor_data[i] = const_data[i];
    }
    input_tensor->SetData(gert::TensorData{tensor_data});
    auto pair = std::make_pair(const_index, std::move(input_tensor_holder));
    const_tensors.push_back(std::move(pair));
}
struct IndexPutWithSortV2CompileInfo {};

TEST_F(IndexPutWithSortV2ImportTiling, index_put_with_sort_v2_tiling_001)
{
    // dlog_setlevel(0, 0, 0);
    gert::StorageShape input_shape = {{32904, 2048}, {32904, 2048}};
    gert::StorageShape input1_shape = {{3965}, {3965}};
    gert::StorageShape input2_shape = {{3965}, {3965}};
    gert::StorageShape input3_shape = {{3965, 2048}, {3965, 2048}};
    gert::StorageShape out_shape = {{32904, 2048}, {32904, 2048}};

    string compile_info_string = R"({
      "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                        "Intrinsic_fix_pipe_l0c2out": false,
                        "Intrinsic_data_move_l12ub": true,
                        "Intrinsic_data_move_l0c2ub": true,
                        "Intrinsic_data_move_out2l1_nd2nz": false,
                        "UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                        "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                        "CORE_NUM": 64}
                        })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    // platform info
    fe::PlatFormInfos platform_info;
    platform_info.Init();

    // compile info
    IndexPutWithSortV2CompileInfo compile_info;

    std::string op_type("IndexPutWithSortV2");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    // tilingParseFunc simulate
    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(4, 1)
                             .Inputs({const_cast<char*>(compile_info_string.c_str()),
                                      reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();

    ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                            intrinsics);

    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    // tilingFunc simulate
    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(param, nullptr);
    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(4, 1)
                      .IrInstanceNum({1, 1, 1, 1})
                      .InputShapes({&input_shape, &input1_shape, &input2_shape, &input3_shape})
                      .OutputShapes({&out_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeAttrs({{"indexed_size", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 0})},
                                  {"indexed_size", Ops::NN::AnyValue::CreateFrom<std::string>("True")}})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    // workspaces nullptr return failed
    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    // todo check tiling result
    // dlog_setlevel((0, 3, 0));
}

// Exercise the production helpers without a platform-dependent tiling context.
class IndexPutWithSortV2LayoutProbe : public optiling::IndexPutWithSortV2Tiling {
public:
    IndexPutWithSortV2LayoutProbe() : IndexPutWithSortV2Tiling(nullptr) {}
    using IndexPutWithSortV2Tiling::IsIndexedContinuous;

    void Prepare(const std::vector<int64_t>& shape, const std::vector<int64_t>& mask, int64_t count)
    {
        selfDimNum_ = shape.size();
        indexedDimSize_ = count;
        nonIndexedDimNum_ = 0;
        nonIndexedDimSize_ = 1;
        for (size_t i = 0; i < shape.size(); ++i) {
            selfDims_[i] = shape[i];
            indexedSizes_[i] = mask[i];
            if (mask[i] == 0) {
                nonIdxedDims_[nonIndexedDimNum_++] = shape[i];
                nonIndexedDimSize_ *= shape[i];
            }
        }
        isContinuous_ = IsIndexedContinuous(mask.data(), mask.size());
        int64_t selfStride[optiling::MAX_DIM_NUM] = {};
        int64_t valueStride[optiling::MAX_DIM_NUM] = {};
        CalcSelfAndValueStride(selfStride, valueStride);
        CalcNonIndexedStride(selfStride, valueStride);
    }

    int64_t IndexedValueStride() const { return idxedValueStride_; }
    std::vector<int64_t> NonIndexedValueStrides() const
    {
        return {nonIdxedValueStride_, nonIdxedValueStride_ + nonIndexedDimNum_};
    }
    std::vector<int64_t> NonIndexedSelfStrides() const
    {
        return {nonIdxedSelfStride_, nonIdxedSelfStride_ + nonIndexedDimNum_};
    }
};

TEST_F(IndexPutWithSortV2ImportTiling, indexed_continuity_all_nonempty_masks)
{
    IndexPutWithSortV2LayoutProbe probe;
    for (size_t rank = 1; rank <= optiling::MAX_DIM_NUM; ++rank) {
        for (uint32_t bits = 1; bits < (1U << rank); ++bits) {
            std::vector<int64_t> mask(rank, 0);
            size_t first = rank;
            size_t last = 0;
            size_t count = 0;
            for (size_t i = 0; i < rank; ++i) {
                if ((bits & (1U << i)) != 0) {
                    mask[i] = 1;
                    first = std::min(first, i);
                    last = i;
                    ++count;
                }
            }
            EXPECT_EQ(probe.IsIndexedContinuous(mask.data(), rank), last - first + 1 == count)
                << "rank=" << rank << ", bits=" << bits;
        }
    }
}

TEST_F(IndexPutWithSortV2ImportTiling, noncontiguous_indices_move_values_index_axis_to_front)
{
    IndexPutWithSortV2LayoutProbe probe;
    probe.Prepare({2, 3, 4, 5}, {0, 1, 0, 1}, 3);
    // values is [N, 2, 4], not [2, N, 4].
    EXPECT_EQ(probe.IndexedValueStride(), 8);
    EXPECT_EQ(probe.NonIndexedValueStrides(), (std::vector<int64_t>{4, 1}));
    EXPECT_EQ(probe.NonIndexedSelfStrides(), (std::vector<int64_t>{60, 5}));
}

TEST_F(IndexPutWithSortV2ImportTiling, contiguous_indices_preserve_leading_nonindexed_axes)
{
    IndexPutWithSortV2LayoutProbe middle;
    middle.Prepare({2, 4, 128}, {0, 1, 0}, 3);
    EXPECT_EQ(middle.IndexedValueStride(), 128);
    EXPECT_EQ(middle.NonIndexedValueStrides(), (std::vector<int64_t>{384, 1}));
    EXPECT_EQ(middle.NonIndexedSelfStrides(), (std::vector<int64_t>{512, 1}));

    IndexPutWithSortV2LayoutProbe tail;
    tail.Prepare({3, 4, 5}, {0, 1, 1}, 4);
    EXPECT_EQ(tail.IndexedValueStride(), 1);
    EXPECT_EQ(tail.NonIndexedValueStrides(), (std::vector<int64_t>{4}));
    EXPECT_EQ(tail.NonIndexedSelfStrides(), (std::vector<int64_t>{20}));
}
