/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "../arch35_92/index_put_v2_tiling_test_helper.h"

TEST_F(IndexPutV2Tiling, SimdAccumulateUsesRowTilingAndFullColumnUbTile)
{
    auto result = RunSimdTiling({2048, 128}, {1024, 128}, {1, 0}, 1024, ge::DT_FLOAT16, true);

    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    ASSERT_TRUE(result.hasTilingData);
    EXPECT_EQ(result.tilingKey, SIMD_ACCUMULATE_TILING_KEY);
    EXPECT_EQ(result.workspaceSize, EXPECTED_WORKSPACE_SIZE);
    EXPECT_EQ(result.blockDim, result.tilingData.coreNum);
    EXPECT_EQ(result.tilingData.inputLength, 2048 * 128);
    EXPECT_EQ(result.tilingData.valueLength, 1024 * 128);
    EXPECT_EQ(result.tilingData.indexedLength, 1024);
    EXPECT_EQ(result.tilingData.nonIndexedLength, 128);
    EXPECT_EQ(result.tilingData.indexedDimNum, 1);
    EXPECT_EQ(result.tilingData.nonIndexedDimNum, 1);
    EXPECT_EQ(result.tilingData.accumulateMode, 1);
    EXPECT_EQ(result.tilingData.blockNumInCol, 1);
    EXPECT_EQ(result.tilingData.colsFactor, result.tilingData.normalCoreColsNum);
    EXPECT_EQ(result.tilingData.inputShapes[0], 2048);
    EXPECT_EQ(result.tilingData.inputShapes[1], 128);
    EXPECT_EQ(result.tilingData.indexedStrides[0], 128);
    EXPECT_EQ(result.tilingData.indexedStrides[1], 1);
}

TEST_F(IndexPutV2Tiling, SimdNonAccumulateSplitsLargeColumnInUb)
{
    auto result = RunSimdTiling({1, 1000000}, {1, 1000000}, {1, 0}, 1, ge::DT_INT64, false);

    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    ASSERT_TRUE(result.hasTilingData);
    EXPECT_EQ(result.tilingKey, SIMD_TILING_KEY);
    EXPECT_EQ(result.blockDim, result.tilingData.coreNum);
    EXPECT_EQ(result.tilingData.accumulateMode, 0);
    EXPECT_EQ(result.tilingData.blockNumInRow, 1);
    EXPECT_GT(result.tilingData.blockNumInCol, 1);
    EXPECT_EQ(result.tilingData.rowsFactor, 1);
    EXPECT_GT(result.tilingData.normalCoreColsNum, result.tilingData.colsFactor);
    EXPECT_GT(result.tilingData.colsFactor, 0);
}

TEST_F(IndexPutV2Tiling, SimdSupportsMultipleTrailingNonIndexedDimensions)
{
    auto result = RunSimdTiling({16, 32, 32}, {8, 32, 32}, {1, 0, 0}, 8, ge::DT_FLOAT, false);

    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    ASSERT_TRUE(result.hasTilingData);
    EXPECT_EQ(result.tilingKey, SIMD_TILING_KEY);
    EXPECT_EQ(result.tilingData.indexedSizesNum, 3);
    EXPECT_EQ(result.tilingData.indexedDimNum, 1);
    EXPECT_EQ(result.tilingData.nonIndexedDimNum, 2);
    EXPECT_EQ(result.tilingData.nonIndexedLength, 32 * 32);
    EXPECT_EQ(result.tilingData.indexedStrides[0], 32 * 32);
    EXPECT_EQ(result.tilingData.indexedStrides[1], 32);
    EXPECT_EQ(result.tilingData.indexedStrides[2], 1);
}

TEST_F(IndexPutV2Tiling, SimdRejectsNonContinuousIndexedSizePatterns)
{
    auto nonOneBeforeZero = RunSimdTiling({8, 128}, {4, 128}, {2, 0}, 4, ge::DT_FLOAT16, false);
    auto oneAfterZero = RunSimdTiling({8, 128, 2}, {4, 128, 2}, {1, 0, 1}, 4, ge::DT_FLOAT16, false);

    EXPECT_EQ(nonOneBeforeZero.status, ge::GRAPH_PARAM_INVALID);
    EXPECT_EQ(oneAfterZero.status, ge::GRAPH_PARAM_INVALID);
}

TEST_F(IndexPutV2Tiling, SimdRejectsSmallNonIndexedRegion)
{
    auto allDimensionsIndexed = RunSimdTiling({8, 32}, {4}, {1, 1}, 4, ge::DT_FLOAT, false);
    auto lessThan256Bytes = RunSimdTiling({8, 32}, {4, 32}, {1, 0}, 4, ge::DT_FLOAT, false);

    EXPECT_EQ(allDimensionsIndexed.status, ge::GRAPH_PARAM_INVALID);
    EXPECT_EQ(lessThan256Bytes.status, ge::GRAPH_PARAM_INVALID);
}

TEST_F(IndexPutV2Tiling, SimdChecksDtypeForAccumulateMode)
{
    auto unsupportedAtomicAdd = RunSimdTiling({8, 32}, {4, 32}, {1, 0}, 4, ge::DT_INT64, true);
    auto unsupportedValueType = RunSimdTiling({8, 32}, {4, 32}, {1, 0}, 4, ge::DT_DOUBLE, false);

    EXPECT_EQ(unsupportedAtomicAdd.status, ge::GRAPH_PARAM_INVALID);
    EXPECT_EQ(unsupportedValueType.status, ge::GRAPH_PARAM_INVALID);
}

TEST_F(IndexPutV2Tiling, SimdFailsWhenTilingBufferIsMissing)
{
    auto result = RunSimdTiling({8, 128}, {4, 128}, {1, 0}, 4, ge::DT_FLOAT16, false, false);
    EXPECT_EQ(result.status, ge::GRAPH_FAILED);
}

TEST_F(IndexPutV2Tiling, RegisteredTilingRejectsMissingCompileInfo)
{
    auto result = RunSimdTiling({8, 128}, {4, 128}, {1, 0}, 4, ge::DT_FLOAT16, false, true, true, false);
    EXPECT_EQ(result.status, ge::GRAPH_FAILED);
}

TEST_F(IndexPutV2Tiling, TilingParsePopulatesCompileInfo)
{
    optiling::IndexCompileInfo compileInfo{};
    auto status = RunTilingParse(MakeCompileInfoString(DEFAULT_CORE_NUM, DEFAULT_UB_SIZE), &compileInfo);

    ASSERT_EQ(status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(compileInfo.core_num, DEFAULT_CORE_NUM);
    EXPECT_EQ(compileInfo.ubSize, DEFAULT_UB_SIZE);
}

TEST_F(IndexPutV2Tiling, TilingParseRejectsInvalidPlatformResources)
{
    optiling::IndexCompileInfo zeroCoreCompileInfo{};
    optiling::IndexCompileInfo zeroUbCompileInfo{};

    EXPECT_EQ(RunTilingParse(MakeCompileInfoString(0, DEFAULT_UB_SIZE), &zeroCoreCompileInfo), ge::GRAPH_FAILED);
    EXPECT_EQ(RunTilingParse(MakeCompileInfoString(DEFAULT_CORE_NUM, 0), &zeroUbCompileInfo), ge::GRAPH_FAILED);
}

TEST_F(IndexPutV2Tiling, TilingParseRejectsMissingCompileInfo)
{
    EXPECT_EQ(RunTilingParse(MakeCompileInfoString(DEFAULT_CORE_NUM, DEFAULT_UB_SIZE), nullptr), ge::GRAPH_FAILED);
}

TEST_F(IndexPutV2Tiling, IndexPutV2_AC_tiling_fp16_continue_0)
{
    string compile_info_string = R"({
                                            "hardware_info": {
                                                "BT_SIZE": 0,
                                                "load3d_constraints": "1",
                                                "Intrinsic_fix_pipe_l0c2out": false,
                                                "Intrinsic_data_move_l12ub": true,
                                                "Intrinsic_data_move_l0c2ub": true,
                                                "Intrinsic_data_move_out2l1_nd2nz": false,
                                                "UB_SIZE": 196608,
                                                "L2_SIZE": 33554432,
                                                "L1_SIZE": 524288,
                                                "L0A_SIZE": 65536,
                                                "L0B_SIZE": 65536,
                                                "L0C_SIZE": 131072,
                                                "CORE_NUM": 64
                                            }
                                        })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    // platform info
    fe::PlatFormInfos platform_info;
    platform_info.Init();
    // compile info
    optiling::IndexCompileInfo compile_info;

    std::string op_type("IndexPutV2");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;

    // tilingFunc simulate
    auto param = gert::TilingData::CreateCap(4096);
    ASSERT_NE(param, nullptr);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    gert::StorageShape x = {{4096, 6400}, {4096, 6400}};
    gert::StorageShape value = {{4096}, {4096}};
    gert::StorageShape indexedSizes = {{2}, {2}};
    gert::StorageShape indexedStrides = {{1}, {1}};
    gert::StorageShape indices = {{4096}, {4096}};
    gert::StorageShape y = {{4096}, {4096}};
    std::map<std::string, std::string> soc_version_infos = {{"Short_SoC_version", "Ascend950"}};

    int64_t mask[2] = {1, 1};
    std::vector<std::pair<size_t, std::unique_ptr<uint8_t[]>>> const_tensors;
    SetConstInput(2, DT_INT64, mask, 2, const_tensors);
    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(5, 1)
                      .IrInstanceNum({1, 1, 1, 1, 1})
                      .InputShapes({&x, &value, &indexedSizes, &indexedStrides, &indices})
                      .OutputShapes({&y})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"accumulate", Ops::NN::AnyValue::CreateFrom<bool>(true)}})
                      .ConstInput(const_tensors)
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("version", soc_version_infos);

    // workspaces nullptr return failed
    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    // todo check tiling result
    auto tiling_key = tiling_context->GetTilingKey();
    ASSERT_EQ(tiling_key, 524290);
    auto tiling_data_result = TilingData2Str(tiling_context->GetRawTilingData());
    std::string expect_tiling = "26214400 0 4096 0 4096 0 2 1 2 1 4096 0 6400 0 0 0 0 0 0 0 0 0 0 0 0 0 ";
    ASSERT_EQ(expect_tiling, tiling_data_result);
}
