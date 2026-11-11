/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <vector>
#include <cstring>
#include "atvoss/broadcast/broadcast_tiling.h"
#include "optim/lamb_next_right/op_kernel/arch35/lamb_next_right_dag.h"
#include <gtest/gtest.h>
#include "log/log.h"
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "platform/platform_infos_def.h"
#include "ut_op_util.h"
#include "optim/lamb_next_right/op_host/arch35/lamb_next_right_tiling_arch35.h"

using namespace ut_util;
using namespace std;
using namespace ge;

class LambNextRightTilingTest : public testing::Test {
protected:
    static void SetUpTestCase() {}
    static void TearDownTestCase() {}
};

namespace {
class LambNextRightShapeValidator : public optiling::LambNextRightTiling {
public:
    using optiling::LambNextRightTiling::DoOpTiling;
    using optiling::LambNextRightTiling::GetShapeAttrsInfo;
    using optiling::LambNextRightTiling::GetTilingKey;
    using optiling::LambNextRightTiling::LambNextRightTiling;
};

// Invoke the parameter validation stage directly, before public broadcast tiling
// or its empty-output shortcut can reject or accept the supplied shapes.
ge::graphStatus ValidateLambNextRightShapes(const std::vector<gert::Shape>& inputShapes,
                                            const std::vector<gert::Shape>& outputShapes, bool runEmptyTiling = false,
                                            ge::DataType dtype = ge::DT_FLOAT, size_t capacity = 4096)
{
    std::vector<gert::StorageShape> inputs;
    std::vector<gert::StorageShape> outputs;
    inputs.reserve(inputShapes.size());
    outputs.reserve(outputShapes.size());
    for (const auto& shape : inputShapes) {
        inputs.emplace_back();
        inputs.back().MutableOriginShape() = shape;
        inputs.back().MutableStorageShape() = shape;
    }
    for (const auto& shape : outputShapes) {
        outputs.emplace_back();
        outputs.back().MutableOriginShape() = shape;
        outputs.back().MutableStorageShape() = shape;
    }
    std::vector<gert::StorageShape*> inputPointers;
    std::vector<gert::StorageShape*> outputPointers;
    for (auto& shape : inputs) {
        inputPointers.push_back(&shape);
    }
    for (auto& shape : outputs) {
        outputPointers.push_back(&shape);
    }
    auto tilingData = gert::TilingData::CreateCap(capacity);
    auto* rawTiling = reinterpret_cast<gert::TilingData*>(tilingData.get());
    std::memset(rawTiling->GetData(), 0x5a, capacity);
    auto workspace = gert::ContinuousVector::Create<size_t>(16);
    optiling::LambNextRightCompileInfo compileInfo;
    fe::PlatFormInfos platformInfo;
    platformInfo.Init();
    auto holder = gert::TilingContextFaker()
                      .SetOpType("LambNextRight")
                      .NodeIoNum(6, 2)
                      .IrInstanceNum({1, 1, 1, 1, 1, 1})
                      .InputShapes(inputPointers)
                      .OutputShapes(outputPointers)
                      .NodeInputTd(0, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(5, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(&platformInfo)
                      .TilingData(tilingData.get())
                      .Workspace(reinterpret_cast<gert::ContinuousVector*>(workspace.get()))
                      .Build();
    auto* context = holder.GetContext<gert::TilingContext>();
    EXPECT_NE(context, nullptr);
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    LambNextRightShapeValidator validator(context);
    auto status = validator.GetShapeAttrsInfo();
    if (status != ge::GRAPH_SUCCESS || !runEmptyTiling) {
        return status;
    }
    status = validator.DoOpTiling();
    if (status == ge::GRAPH_SUCCESS) {
        EXPECT_EQ(context->GetBlockDim(), 1);
        EXPECT_EQ(validator.GetTilingKey(), GET_TPL_TILING_KEY(1));
        EXPECT_EQ(context->GetWorkspaceSizes(1)[0], 0);
        // Both dtypes have six broadcast inputs and the same tiling layout.
        using OpDag = LambNextRightOp::LambNextRightCompute<float, float>::OpDag;
        using Data = Ops::Base::BroadcastBaseTilingData<OpDag>;
        EXPECT_EQ(rawTiling->GetDataSize(), sizeof(Data));
        const auto* data = static_cast<const Data*>(rawTiling->GetData());
        EXPECT_EQ(data->elemNum, 0);
        EXPECT_EQ(data->blockFormer, 0);
        EXPECT_EQ(data->blockTail, 0);
        EXPECT_EQ(data->blockNum, 1);
        // A large caller-owned capacity must not be cleared or serialized in full.
        const auto* bytes = static_cast<const unsigned char*>(rawTiling->GetData());
        for (size_t i = sizeof(Data); i < capacity; ++i) {
            EXPECT_EQ(bytes[i], 0x5a);
        }
    }
    return status;
}
} // namespace

TEST_F(LambNextRightTilingTest, shape_validation_rejects_output0_rank_mismatch)
{
    EXPECT_EQ(
        ValidateLambNextRightShapes({{53, 62, 48, 51}, {1, 1, 51}, {}, {}, {}, {}}, {{999, 999}, {53, 62, 48, 51}}),
        ge::GRAPH_FAILED);
}

TEST_F(LambNextRightTilingTest, shape_validation_rejects_output1_mismatch)
{
    EXPECT_EQ(ValidateLambNextRightShapes({{5, 6, 64, 74}, {74}, {}, {}, {}, {}}, {{5, 6, 64, 74}, {999, 999}}),
              ge::GRAPH_FAILED);
}

TEST_F(LambNextRightTilingTest, shape_validation_rejects_same_rank_wrong_dimensions)
{
    EXPECT_EQ(ValidateLambNextRightShapes({{2, 3}, {3}, {1}, {1}, {1}, {1}}, {{3, 2}, {2, 3}}), ge::GRAPH_FAILED);
}

TEST_F(LambNextRightTilingTest, shape_validation_rejects_incompatible_inputs)
{
    EXPECT_EQ(ValidateLambNextRightShapes({{2, 3}, {3}, {1}, {4}, {1}, {1}}, {{2, 3}, {2, 3}}), ge::GRAPH_FAILED);
}

TEST_F(LambNextRightTilingTest, shape_validation_rejects_output_enlarging_broadcast)
{
    EXPECT_EQ(ValidateLambNextRightShapes({{1}, {1}, {1}, {1}, {1}, {1}}, {{2, 3}, {2, 3}}), ge::GRAPH_FAILED);
}

TEST_F(LambNextRightTilingTest, shape_validation_accepts_inputs_with_different_ranks)
{
    EXPECT_EQ(ValidateLambNextRightShapes({{2, 1, 3}, {3}, {}, {4, 1}, {1}, {1}}, {{2, 4, 3}, {2, 4, 3}}),
              ge::GRAPH_SUCCESS);
}

TEST_F(LambNextRightTilingTest, shape_validation_accepts_scalar_normalization)
{
    EXPECT_EQ(ValidateLambNextRightShapes({{}, {}, {}, {}, {}, {}}, {{1}, {1}}), ge::GRAPH_SUCCESS);
}

TEST_F(LambNextRightTilingTest, shape_validation_rejects_scalar_outputs)
{
    for (const auto& outputs : std::vector<std::vector<gert::Shape>>{{{}, {}}, {{1}, {}}, {{}, {1}}}) {
        EXPECT_EQ(ValidateLambNextRightShapes({{}, {}, {}, {}, {}, {}}, outputs), ge::GRAPH_FAILED);
    }
}

TEST_F(LambNextRightTilingTest, empty_tiling_uses_bounded_data_for_both_dtypes)
{
    for (auto dtype : {ge::DT_FLOAT16, ge::DT_FLOAT}) {
        for (size_t capacity : {size_t(4096), size_t(2 * 1024 * 1024)}) {
            EXPECT_EQ(ValidateLambNextRightShapes({{0}, {5, 3, 3, 0}, {}, {}, {}, {}}, {{5, 3, 3, 0}, {5, 3, 3, 0}},
                                                  true, dtype, capacity),
                      ge::GRAPH_SUCCESS);
        }
    }
}

TEST_F(LambNextRightTilingTest, empty_tiling_accepts_zero_in_each_input)
{
    for (auto dtype : {ge::DT_FLOAT16, ge::DT_FLOAT}) {
        for (size_t input = 0; input < 6; ++input) {
            std::vector<gert::Shape> shapes(6, gert::Shape{1});
            shapes[input] = gert::Shape{2, 0, 3};
            EXPECT_EQ(ValidateLambNextRightShapes(shapes, {{2, 0, 3}, {2, 0, 3}}, true, dtype), ge::GRAPH_SUCCESS);
        }
    }
}

TEST_F(LambNextRightTilingTest, empty_tiling_rejects_insufficient_capacity)
{
    EXPECT_EQ(ValidateLambNextRightShapes({{0}, {1}, {}, {}, {}, {}}, {{0}, {0}}, true, ge::DT_FLOAT, 1),
              ge::GRAPH_FAILED);
}

TEST_F(LambNextRightTilingTest, empty_tiling_rejects_unsupported_dtype)
{
    EXPECT_EQ(ValidateLambNextRightShapes({{0}, {1}, {}, {}, {}, {}}, {{0}, {0}}, true, ge::DT_INT32),
              ge::GRAPH_FAILED);
}

TEST_F(LambNextRightTilingTest, shape_validation_rejects_incompatible_empty_inputs)
{
    EXPECT_EQ(ValidateLambNextRightShapes({{0}, {2}, {}, {}, {}, {}}, {{0}, {0}}), ge::GRAPH_FAILED);
}

TEST_F(LambNextRightTilingTest, shape_validation_accepts_empty_tensor_broadcast)
{
    EXPECT_EQ(ValidateLambNextRightShapes({{2, 0, 3}, {1, 0, 1}, {}, {}, {}, {}}, {{2, 0, 3}, {2, 0, 3}}),
              ge::GRAPH_SUCCESS);
}

TEST_F(LambNextRightTilingTest, shape_validation_rejects_invalid_empty_output)
{
    EXPECT_EQ(ValidateLambNextRightShapes({{2, 3}, {3}, {1}, {1}, {1}, {1}}, {{0, 3}, {0, 3}}), ge::GRAPH_FAILED);
}

TEST_F(LambNextRightTilingTest, lamb_next_right_tiling_test_fp32)
{
    gert::StorageShape in0_shape = {{16, 8, 375}, {16, 8, 375}};
    gert::StorageShape in1_shape = {{16, 8, 375}, {16, 8, 375}};
    gert::StorageShape in2_shape = {{1}, {1}};
    gert::StorageShape in3_shape = {{1}, {1}};
    gert::StorageShape in4_shape = {{1}, {1}};
    gert::StorageShape in5_shape = {{1}, {1}};
    gert::StorageShape out0_shape = {{16, 8, 375}, {16, 8, 375}};
    gert::StorageShape out1_shape = {{16, 8, 375}, {16, 8, 375}};
    string compile_info_string =
        R"({"hardware_info": {"UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072, "CORE_NUM": 64, "socVersion": "Ascend950"}})";
    map<string, string> soc_infos, aicore_spec, intrinsics, soc_version;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics, soc_version);
    fe::PlatFormInfos platform_info;
    platform_info.Init();
    optiling::LambNextRightCompileInfo compile_info;
    string op_type("LambNextRight");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;
    string parse_str = R"({})";
    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(parse_str.c_str()), reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();
    ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", soc_version);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                            intrinsics);
    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);
    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(param, nullptr);
    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(6, 2)
                      .IrInstanceNum({1, 1, 1, 1, 1, 1})
                      .InputShapes({&in0_shape, &in1_shape, &in2_shape, &in3_shape, &in4_shape, &in5_shape})
                      .OutputShapes({&out0_shape, &out1_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(5, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();
    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    tiling_context->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    tiling_context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
}
TEST_F(LambNextRightTilingTest, lamb_next_right_tiling_test_fp16)
{
    gert::StorageShape in0_shape = {{16, 8, 375}, {16, 8, 375}};
    gert::StorageShape in1_shape = {{16, 8, 375}, {16, 8, 375}};
    gert::StorageShape in2_shape = {{1}, {1}};
    gert::StorageShape in3_shape = {{1}, {1}};
    gert::StorageShape in4_shape = {{1}, {1}};
    gert::StorageShape in5_shape = {{1}, {1}};
    gert::StorageShape out0_shape = {{16, 8, 375}, {16, 8, 375}};
    gert::StorageShape out1_shape = {{16, 8, 375}, {16, 8, 375}};
    string compile_info_string =
        R"({"hardware_info": {"UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072, "CORE_NUM": 64, "socVersion": "Ascend950"}})";
    map<string, string> soc_infos, aicore_spec, intrinsics, soc_version;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics, soc_version);
    fe::PlatFormInfos platform_info;
    platform_info.Init();
    optiling::LambNextRightCompileInfo compile_info;
    string op_type("LambNextRight");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;
    string parse_str = R"({})";
    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(parse_str.c_str()), reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();
    ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", soc_version);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                            intrinsics);
    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);
    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(param, nullptr);
    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(6, 2)
                      .IrInstanceNum({1, 1, 1, 1, 1, 1})
                      .InputShapes({&in0_shape, &in1_shape, &in2_shape, &in3_shape, &in4_shape, &in5_shape})
                      .OutputShapes({&out0_shape, &out1_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(5, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();
    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    tiling_context->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    tiling_context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
}
TEST_F(LambNextRightTilingTest, lamb_next_right_tiling_test_dtype_mismatch)
{
    gert::StorageShape in0_shape = {{16, 8, 375}, {16, 8, 375}};
    gert::StorageShape in1_shape = {{16, 8, 375}, {16, 8, 375}};
    gert::StorageShape in2_shape = {{1}, {1}};
    gert::StorageShape in3_shape = {{1}, {1}};
    gert::StorageShape in4_shape = {{1}, {1}};
    gert::StorageShape in5_shape = {{1}, {1}};
    gert::StorageShape out0_shape = {{16, 8, 375}, {16, 8, 375}};
    gert::StorageShape out1_shape = {{16, 8, 375}, {16, 8, 375}};
    string compile_info_string =
        R"({"hardware_info": {"UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072, "CORE_NUM": 64, "socVersion": "Ascend950"}})";
    map<string, string> soc_infos, aicore_spec, intrinsics, soc_version;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics, soc_version);
    fe::PlatFormInfos platform_info;
    platform_info.Init();
    optiling::LambNextRightCompileInfo compile_info;
    string op_type("LambNextRight");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;
    string parse_str = R"({})";
    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(parse_str.c_str()), reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();
    ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", soc_version);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                            intrinsics);
    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);
    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(param, nullptr);
    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(6, 2)
                      .IrInstanceNum({1, 1, 1, 1, 1, 1})
                      .InputShapes({&in0_shape, &in1_shape, &in2_shape, &in3_shape, &in4_shape, &in5_shape})
                      .OutputShapes({&out0_shape, &out1_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(5, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();
    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    tiling_context->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    tiling_context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_FAILED);
}
TEST_F(LambNextRightTilingTest, lamb_next_right_tiling_test_invalid_dtype)
{
    gert::StorageShape in0_shape = {{16, 8, 375}, {16, 8, 375}};
    gert::StorageShape in1_shape = {{16, 8, 375}, {16, 8, 375}};
    gert::StorageShape in2_shape = {{1}, {1}};
    gert::StorageShape in3_shape = {{1}, {1}};
    gert::StorageShape in4_shape = {{1}, {1}};
    gert::StorageShape in5_shape = {{1}, {1}};
    gert::StorageShape out0_shape = {{16, 8, 375}, {16, 8, 375}};
    gert::StorageShape out1_shape = {{16, 8, 375}, {16, 8, 375}};
    string compile_info_string =
        R"({"hardware_info": {"UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072, "CORE_NUM": 64, "socVersion": "Ascend950"}})";
    map<string, string> soc_infos, aicore_spec, intrinsics, soc_version;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics, soc_version);
    fe::PlatFormInfos platform_info;
    platform_info.Init();
    optiling::LambNextRightCompileInfo compile_info;
    string op_type("LambNextRight");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;
    string parse_str = R"({})";
    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(parse_str.c_str()), reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();
    ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", soc_version);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                            intrinsics);
    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);
    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(param, nullptr);
    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(6, 2)
                      .IrInstanceNum({1, 1, 1, 1, 1, 1})
                      .InputShapes({&in0_shape, &in1_shape, &in2_shape, &in3_shape, &in4_shape, &in5_shape})
                      .OutputShapes({&out0_shape, &out1_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(5, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();
    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    tiling_context->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    tiling_context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_FAILED);
}
