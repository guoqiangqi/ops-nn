/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include <cstring>
#include <array>
#include "kernel_run_context_facker.h"
#include "platform/platform_infos_def.h"
#include "op_host/tiling_templates_registry.h"
#include "matmul/weight_quant_batch_matmul_v2/op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_adaptive_split_tiling.h"
#include "matmul/weight_quant_batch_matmul_v2/op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_checker_for_920r1.h"
#include "../../../op_kernel/arch35/weight_quant_batch_matmul_v2_arch35_tiling_data.h"

namespace {
enum class BlazeB8Status { NOT_CANDIDATE, INVALID, VALID };

struct CheckerTensor {
    bool present = false;
    ge::DataType dtype = ge::DT_UNDEFINED;
    ge::Format format = ge::FORMAT_ND;
    std::vector<int64_t> shape;
};

struct BlazeB8Contract {
    bool transA = false;
    bool transB = false;
    int64_t groupSize = 0;
    int64_t innerPrecise = 0;
    CheckerTensor x, weight, scale, offset, quantScale, quantOffset, bias, y;
};

gert::StorageShape MakeStorageShape(const CheckerTensor& tensor)
{
    gert::StorageShape shape;
    for (const auto dim : tensor.shape) {
        shape.MutableStorageShape().AppendDim(dim);
    }
    shape.MutableOriginShape() = shape.GetStorageShape();
    return shape;
}

BlazeB8Status CheckBlazeB8(const BlazeB8Contract& testCase)
{
    const std::array<const CheckerTensor*, 7> tensors = {&testCase.x,      &testCase.weight,     &testCase.scale,
                                                         &testCase.offset, &testCase.quantScale, &testCase.quantOffset,
                                                         &testCase.bias};
    std::array<gert::StorageShape, tensors.size()> shapes;
    std::vector<gert::StorageShape*> inputs;
    std::vector<const CheckerTensor*> inputDescriptors;
    std::vector<uint32_t> irInstanceNum;
    for (size_t i = 0; i < tensors.size(); ++i) {
        const auto& tensor = *tensors[i];
        irInstanceNum.push_back(tensor.present);
        if (!tensor.present) {
            continue;
        }
        shapes[i] = MakeStorageShape(tensor);
        if (i == 1 && testCase.transB && tensor.shape.size() == 2 && tensor.format == ge::FORMAT_ND) {
            const gert::Shape transposedShape = {tensor.shape[1], tensor.shape[0]};
            shapes[i].MutableOriginShape() = transposedShape;
            shapes[i].MutableStorageShape() = transposedShape;
        }
        inputs.push_back(&shapes[i]);
        inputDescriptors.push_back(&tensor);
    }
    auto output = MakeStorageShape(testCase.y);
    auto tilingData = gert::TilingData::CreateCap(4096);
    auto workspace = gert::ContinuousVector::Create<size_t>(1);
    optiling::WeightQuantBatchMatmulV2CompileInfo compileInfo{};
    fe::PlatFormInfos platform;
    platform.Init();
    gert::TilingContextFaker faker;
    faker.NodeIoNum(inputs.size(), 1);
    for (size_t i = 0; i < inputDescriptors.size(); ++i) {
        const auto& tensor = *inputDescriptors[i];
        faker.NodeInputTd(i, tensor.dtype, tensor.format, tensor.format);
    }
    auto holder = faker.IrInstanceNum(irInstanceNum)
                      .InputShapes(inputs)
                      .OutputShapes({&output})
                      .NodeOutputTd(0, testCase.y.dtype, testCase.y.format, testCase.y.format)
                      .NodeAttrs({{"transpose_x", Ops::NN::AnyValue::CreateFrom<bool>(testCase.transA)},
                                  {"transpose_weight", Ops::NN::AnyValue::CreateFrom<bool>(testCase.transB)},
                                  {"antiquant_group_size", Ops::NN::AnyValue::CreateFrom<int64_t>(testCase.groupSize)},
                                  {"dtype", Ops::NN::AnyValue::CreateFrom<int64_t>(-1)},
                                  {"inner_precise", Ops::NN::AnyValue::CreateFrom<int64_t>(testCase.innerPrecise)}})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platform))
                      .Workspace(reinterpret_cast<gert::ContinuousVector*>(workspace.get()))
                      .TilingData(tilingData.get())
                      .SetOpType("WeightQuantBatchMatmulV2")
                      .Build();
    auto* context = holder.GetContext<gert::TilingContext>();
    if (context == nullptr) {
        ADD_FAILURE() << "Failed to construct tiling context";
        return BlazeB8Status::INVALID;
    }
    using Checker = optiling::WeightQuantBatchMatmulV2CheckerFor920R1;
    using AdaptiveSplit = optiling::weight_quant_batch_matmul_v2::WeightQuantBatchMatmulV2TilingAS;
    if (!AdaptiveSplit::Is920xA16W8Candidate(context)) {
        return BlazeB8Status::NOT_CANDIDATE;
    }
    return Checker(context).Check() == ge::GRAPH_SUCCESS ? BlazeB8Status::VALID : BlazeB8Status::INVALID;
}

BlazeB8Contract ValidContract()
{
    BlazeB8Contract c;
    c.x = {true, ge::DT_FLOAT16, ge::FORMAT_ND, {17, 97}};
    c.weight = {true, ge::DT_INT8, ge::FORMAT_ND, {97, 65}};
    c.scale = {true, ge::DT_FLOAT16, ge::FORMAT_ND, {65}};
    c.y = {true, ge::DT_FLOAT16, ge::FORMAT_ND, {17, 65}};
    return c;
}

TEST(WeightQuantBatchMatmulV2Dav9201Blaze, All56LegalCombinations)
{
    unsigned count = 0;
    for (auto x : {ge::DT_FLOAT16, ge::DT_BF16}) {
        for (auto w : {ge::DT_INT8, ge::DT_FLOAT8_E4M3FN, ge::DT_HIFLOAT8}) {
            for (bool transB : {false, true}) {
                for (bool scalar : {false, true}) {
                    for (bool offset : {false, true}) {
                        for (auto bias : {ge::DT_UNDEFINED, x, ge::DT_FLOAT}) {
                            if (w != ge::DT_INT8 && (scalar || offset || bias == ge::DT_FLOAT)) {
                                continue;
                            }
                            if (bias == ge::DT_FLOAT && x != ge::DT_BF16) {
                                continue;
                            }
                            auto c = ValidContract();
                            c.x.dtype = c.y.dtype = c.scale.dtype = x;
                            c.weight.dtype = w;
                            c.transB = transB;
                            if (scalar) {
                                c.scale.shape = {1};
                            }
                            if (offset) {
                                c.offset = c.scale;
                            }
                            if (bias != ge::DT_UNDEFINED) {
                                c.bias = {true, bias, ge::FORMAT_ND, {65}};
                            }
                            EXPECT_EQ(CheckBlazeB8(c), BlazeB8Status::VALID) << count;
                            ++count;
                        }
                    }
                }
            }
        }
    }
    EXPECT_EQ(count, 56U);
}

TEST(WeightQuantBatchMatmulV2Dav9201Blaze, LegacyFamiliesStayOutsideNewContract)
{
    const auto valid = ValidContract();
    for (auto dtype : {ge::DT_UINT64, ge::DT_INT64, ge::DT_FLOAT8_E8M0}) {
        auto c = valid;
        c.scale.dtype = dtype;
        EXPECT_EQ(CheckBlazeB8(c), BlazeB8Status::NOT_CANDIDATE);
    }
    auto check = [](const BlazeB8Contract& c) { EXPECT_EQ(CheckBlazeB8(c), BlazeB8Status::NOT_CANDIDATE); };
    auto c = valid;
    for (auto dtype : {ge::DT_INT8, ge::DT_FLOAT8_E4M3FN, ge::DT_HIFLOAT8}) {
        c.weight.dtype = dtype;
        c.groupSize = 64;
        check(c);
    }
    c = valid;
    c.weight.format = ge::FORMAT_FRACTAL_NZ;
    check(c);
    c = valid;
    c.weight.dtype = ge::DT_INT4;
    check(c);
    c = valid;
    c.y.shape[0] = 0;
    check(c);
}

TEST(WeightQuantBatchMatmulV2Dav9201Blaze, InvalidTargetAndN1F8)
{
    auto c = ValidContract();
    c.scale.dtype = ge::DT_FLOAT;
    EXPECT_EQ(CheckBlazeB8(c), BlazeB8Status::NOT_CANDIDATE);
    c = ValidContract();
    ++c.x.shape[1];
    EXPECT_EQ(CheckBlazeB8(c), BlazeB8Status::INVALID);
    c = ValidContract();
    c.x.shape[0] = 0;
    EXPECT_EQ(CheckBlazeB8(c), BlazeB8Status::INVALID);
    c = ValidContract();
    c.x.shape = {2, 17, 97};
    EXPECT_EQ(CheckBlazeB8(c), BlazeB8Status::INVALID);
    for (auto w : {ge::DT_FLOAT8_E4M3FN, ge::DT_HIFLOAT8}) {
        c = ValidContract();
        c.weight.dtype = w;
        c.scale.shape = {1};
        EXPECT_EQ(CheckBlazeB8(c), BlazeB8Status::INVALID);
        c.scale.shape = {65};
        c.offset = c.scale;
        EXPECT_EQ(CheckBlazeB8(c), BlazeB8Status::INVALID);
        c.offset.shape = {0};
        EXPECT_EQ(CheckBlazeB8(c), BlazeB8Status::INVALID);
        c.offset = {};
        c.x.dtype = c.y.dtype = c.scale.dtype = ge::DT_BF16;
        c.bias = {true, ge::DT_FLOAT, ge::FORMAT_ND, {65}};
        EXPECT_EQ(CheckBlazeB8(c), BlazeB8Status::INVALID);
        c.bias = {};
        c.weight.shape[1] = c.y.shape[1] = 1;
        c.scale.shape = {1};
        EXPECT_EQ(CheckBlazeB8(c), BlazeB8Status::VALID);
    }
}

TEST(WeightQuantBatchMatmulV2Dav9201Blaze, PhysicalLayoutAndOptionalInputsMatchDav3510)
{
    auto c = ValidContract();
    c.transB = true;
    c.scale.shape = {65, 1};
    c.offset = c.scale;
    c.bias = {true, ge::DT_FLOAT16, ge::FORMAT_ND, {0}};
    EXPECT_EQ(CheckBlazeB8(c), BlazeB8Status::VALID);
    c.offset.shape = {65};
    EXPECT_EQ(CheckBlazeB8(c), BlazeB8Status::INVALID);

    c.scale.shape = c.offset.shape = {1, 65};
    EXPECT_EQ(CheckBlazeB8(c), BlazeB8Status::INVALID);
    c.transB = false;
    EXPECT_EQ(CheckBlazeB8(c), BlazeB8Status::VALID);

    c.innerPrecise = 1;
    EXPECT_EQ(CheckBlazeB8(c), BlazeB8Status::VALID);
    c.innerPrecise = 2;
    EXPECT_EQ(CheckBlazeB8(c), BlazeB8Status::INVALID);
    c.innerPrecise = 0;

    c.transA = true;
    EXPECT_EQ(CheckBlazeB8(c), BlazeB8Status::INVALID);
    c.transA = false;
    c.quantScale = c.scale;
    EXPECT_EQ(CheckBlazeB8(c), BlazeB8Status::INVALID);
    c.quantScale = {};
    c.quantOffset = c.scale;
    EXPECT_EQ(CheckBlazeB8(c), BlazeB8Status::INVALID);
}

struct RouteResult {
    ge::graphStatus status;
    uint64_t key;
    uint32_t blockDim;
    std::vector<uint8_t> data;
};

RouteResult RunRoute(int arch, bool supportS8S4, bool compileInfoPresent = true,
                     ge::DataType scaleType = ge::DT_FLOAT16, bool directAsw = false, uint32_t aivNum = 64,
                     ge::DataType wType = ge::DT_INT8, bool transB = false, bool tensorScale = false,
                     int64_t logicalN = 65, bool platformPresent = true, uint64_t ubSize = 248 * 1024,
                     bool hasOffset = false, ge::DataType biasType = ge::DT_UNDEFINED, int64_t logicalM = 17,
                     int64_t logicalK = 97, int64_t groupSize = 0)
{
    const bool packedScale = scaleType == ge::DT_UINT64;
    const int64_t k = packedScale ? 96 : logicalK;
    const int64_t n = packedScale ? 64 : logicalN;
    const int64_t scaleSize = tensorScale ? 1 : n;
    const ge::DataType xType = scaleType == ge::DT_BF16 ? ge::DT_BF16 : ge::DT_FLOAT16;
    gert::StorageShape x({logicalM, k}, {logicalM, k});
    gert::StorageShape w = transB ? gert::StorageShape({n, k}, {n, k}) : gert::StorageShape({k, n}, {k, n});
    gert::StorageShape scale({scaleSize}, {scaleSize}), y({logicalM, n}, {logicalM, n});
    if (groupSize > 0) {
        const int64_t groups = (k + groupSize - 1) / groupSize;
        scale = gert::StorageShape({groups, n}, {groups, n});
    }
    gert::StorageShape bias({n}, {n});
    const bool hasBias = biasType != ge::DT_UNDEFINED;
    std::vector<gert::StorageShape*> inputs = {&x, &w, &scale};
    if (hasOffset) {
        inputs.push_back(&scale);
    }
    if (hasBias) {
        inputs.push_back(&bias);
    }
    fe::PlatFormInfos platform;
    platform.Init();
    std::map<std::string, std::string> version = {{"Short_SoC_version", "Ascend950"},
                                                  {"NpuArch", std::to_string(arch)}};
    platform.SetPlatformRes("version", version);
    std::map<std::string, std::string> SoCInfo = {{"ai_core_cnt", "32"},
                                                  {"cube_core_cnt", "32"},
                                                  {"vector_core_cnt", std::to_string(aivNum)},
                                                  {"core_type_list", "CubeCore,VectorCore"}};
    platform.SetPlatformRes("SoCInfo", SoCInfo);
    std::map<std::string, std::string> AICoreSpec = {
        {"ub_size", "253952"},   {"l1_size", "524288"},   {"l0_a_size", "65536"}, {"l0_b_size", "65536"},
        {"l0_c_size", "262144"}, {"l2_size", "33554432"}, {"cube_freq", "1800"}};
    platform.SetPlatformRes("AICoreSpec", AICoreSpec);
    std::map<std::string, std::string> AICoreintrinsicDtypeMap = {{"Intrinsic_mmad", supportS8S4 ? "s8s4" : ""}};
    platform.SetPlatformRes("AICoreintrinsicDtypeMap", AICoreintrinsicDtypeMap);
    optiling::WeightQuantBatchMatmulV2CompileInfo compileInfo{};
    compileInfo.aicNum = 32;
    compileInfo.aivNum = aivNum;
    compileInfo.ubSize = ubSize;
    compileInfo.npuArch = arch;
    compileInfo.l1Size = 512 * 1024;
    compileInfo.l0aSize = compileInfo.l0bSize = 64 * 1024;
    compileInfo.l0cSize = 256 * 1024;
    compileInfo.l2Size = 32 * 1024 * 1024;
    compileInfo.socVersion = platform_ascendc::SocVersion::ASCEND950;
    compileInfo.supportMmadS8S4 = supportS8S4;
    auto tilingData = gert::TilingData::CreateCap(4096);
    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(1);
    gert::TilingContextFaker faker;
    faker.NodeIoNum(inputs.size(), 1)
        .IrInstanceNum({1, 1, 1, static_cast<uint32_t>(hasOffset), 0, 0, static_cast<uint32_t>(hasBias)})
        .InputShapes(inputs)
        .OutputShapes({&y})
        .CompileInfo(&compileInfo)
        .PlatformInfo(reinterpret_cast<char*>(&platform))
        .NodeInputTd(0, xType, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(1, packedScale ? ge::DT_FLOAT8_E4M3FN : wType, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(2, scaleType, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(0, xType, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeAttrs({{"transpose_x", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                    {"transpose_weight", Ops::NN::AnyValue::CreateFrom<bool>(transB)},
                    {"antiquant_group_size", Ops::NN::AnyValue::CreateFrom<int64_t>(groupSize)}})
        .TilingData(tilingData.get())
        .Workspace(reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get()))
        .SetOpType("WeightQuantBatchMatmulV2");
    if (hasOffset) {
        faker.NodeInputTd(3, scaleType, ge::FORMAT_ND, ge::FORMAT_ND);
    }
    if (hasBias) {
        faker.NodeInputTd(hasOffset ? 4 : 3, biasType, ge::FORMAT_ND, ge::FORMAT_ND);
    }
    auto holder = faker.Build();
    auto context = holder.GetContext<gert::TilingContext>();
    if (context == nullptr) {
        ADD_FAILURE() << "Failed to construct tiling context";
        return {ge::GRAPH_FAILED, 0, 0, {}};
    }
    if (!compileInfoPresent) {
        // The context builder requires a non-null compile-info input; clear its slot afterwards.
        auto nodeInfo = context->GetComputeNodeInfo();
        auto chain = const_cast<gert::Chain*>(context->GetInput(nodeInfo->GetInputsNum() + nodeInfo->GetOutputsNum()));
        chain->Set(nullptr, nullptr);
    }
    if (!platformPresent) {
        auto nodeInfo = context->GetComputeNodeInfo();
        auto chain = const_cast<gert::Chain*>(
            context->GetInput(nodeInfo->GetInputsNum() + nodeInfo->GetOutputsNum() + 1));
        chain->Set(nullptr, nullptr);
    }
    auto impl = gert::OpImplRegistry::GetInstance().GetOpImpl("WeightQuantBatchMatmulV2");
    EXPECT_NE(impl, nullptr);
    const auto status = directAsw ? Ops::NN::Optiling::TilingRegistry::GetInstance().DoTilingImpl(context, {12, 13}) :
                                    impl->tiling(context);
    auto data = static_cast<const uint8_t*>(context->GetRawTilingData()->GetData());
    return {status, context->GetTilingKey(), context->GetBlockDim(),
            std::vector<uint8_t>(data, data + context->GetRawTilingData()->GetDataSize())};
}

TEST(WeightQuantBatchMatmulV2Dav9201Blaze, RealEntrySelectsArchitectureRegardlessOfS8S4)
{
    const auto a5 = RunRoute(3510, false);
    ASSERT_EQ(a5.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(a5.key & 0xF, 2U);
    for (bool support : {false, true}) {
        const auto result = RunRoute(9201, support);
        ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
        EXPECT_EQ(result.key & 0xF, 6U);
        EXPECT_EQ((result.key >> 16) & 0xF, 5U);
        wqbmmv2_tiling::WeightQuantBatchMatmulV2ASTilingDataParams data{};
        ASSERT_EQ(result.data.size(), sizeof(data));
        std::memcpy(&data, result.data.data(), sizeof(data));
        EXPECT_EQ(data.matmulTiling.baseK, 64U);
        EXPECT_EQ(data.matmulTiling.stepKb, 4U);
    }
}

TEST(WeightQuantBatchMatmulV2Dav9201Blaze, RealEntrySelectsBlazeForB8Modes)
{
    for (auto type : {ge::DT_FLOAT16, ge::DT_BF16}) {
        for (auto weight : {ge::DT_INT8, ge::DT_FLOAT8_E4M3FN, ge::DT_HIFLOAT8}) {
            for (bool transB : {false, true}) {
                for (bool tensorScale : {false, true}) {
                    // F8 scalar scale is channel quantization only when N=1.
                    const int64_t n = weight != ge::DT_INT8 && tensorScale ? 1 : 65;
                    const auto a6 = RunRoute(9201, true, false, type, false, 64, weight, transB, tensorScale, n);
                    ASSERT_EQ(a6.status, ge::GRAPH_SUCCESS);
                    EXPECT_EQ(a6.key & 0xF, 6U);
                    EXPECT_EQ((a6.key >> 12) & 0xF, 3U);
                    EXPECT_EQ((a6.key >> 16) & 0xF, transB ? 4U : 5U);
                    EXPECT_EQ((a6.key >> 24) & 0xF, weight == ge::DT_INT8 && tensorScale ? 1U : 2U);
                }
            }
        }
    }
}

TEST(WeightQuantBatchMatmulV2Dav9201Blaze, RealEntryAll56OffsetBiasCombinations)
{
    unsigned count = 0;
    for (auto x : {ge::DT_FLOAT16, ge::DT_BF16}) {
        for (auto w : {ge::DT_INT8, ge::DT_FLOAT8_E4M3FN, ge::DT_HIFLOAT8}) {
            for (bool transB : {false, true}) {
                for (bool scalar : {false, true}) {
                    for (bool offset : {false, true}) {
                        for (auto bias : {ge::DT_UNDEFINED, x, ge::DT_FLOAT}) {
                            if (w != ge::DT_INT8 && (scalar || offset || bias == ge::DT_FLOAT)) {
                                continue;
                            }
                            if (bias == ge::DT_FLOAT && x != ge::DT_BF16) {
                                continue;
                            }
                            SCOPED_TRACE(count);
                            const auto dav3510 = RunRoute(3510, false, true, x, false, 64, w, transB, scalar, 65, true,
                                                          248 * 1024, offset, bias);
                            ASSERT_EQ(dav3510.status, ge::GRAPH_SUCCESS);
                            const auto dt = RunRoute(9201, true, true, x, false, 64, w, transB, scalar, 65, true,
                                                     248 * 1024, offset, bias);
                            ASSERT_EQ(dt.status, ge::GRAPH_SUCCESS);
                            const auto pr = RunRoute(9202, true, true, x, false, 64, w, transB, scalar, 65, true,
                                                     248 * 1024, offset, bias);
                            ASSERT_EQ(pr.status, ge::GRAPH_SUCCESS);
                            EXPECT_EQ(pr.key, dt.key);
                            EXPECT_EQ(pr.blockDim, dt.blockDim);
                            EXPECT_EQ(pr.data, dt.data);
                            EXPECT_EQ(dt.key & 0xF, 6U);
                            EXPECT_EQ((dt.key >> 12) & 0xF, 3U);
                            EXPECT_EQ((dt.key >> 16) & 0xF, transB ? 4U : 5U);
                            EXPECT_EQ((dt.key >> 28) & 0xF, 0U);
                            EXPECT_EQ((dt.key >> 32) & 1, static_cast<uint64_t>(offset));
                            EXPECT_EQ((dt.key >> 33) & 1, 0U); // Bias presence lives in AS data, not this bit.
                            EXPECT_EQ((dt.key >> 34) & 1, static_cast<uint64_t>(bias == ge::DT_FLOAT));
                            wqbmmv2_tiling::WeightQuantBatchMatmulV2ASTilingDataParams data;
                            ASSERT_EQ(dt.data.size(), sizeof(data));
                            std::memcpy(&data, dt.data.data(), sizeof(data));
                            EXPECT_EQ(data.hasBias, static_cast<uint32_t>(bias != ge::DT_UNDEFINED));
                            if (!transB) {
                                EXPECT_EQ(data.matmulTiling.baseK, 64U);
                                EXPECT_EQ(data.matmulTiling.stepKb, 4U);
                                EXPECT_EQ(data.matmulTiling.depthB1, 8U);
                            }
                            ++count;
                        }
                    }
                }
            }
        }
    }
    EXPECT_EQ(count, 56U);
}

TEST(WeightQuantBatchMatmulV2Dav9201Blaze, TileBoundariesAndLargeDimensions)
{
    // Exercise AS tail resplitting and the 3510 B8 ND range beyond 65535.
    const std::vector<std::array<int64_t, 3>> shapes = {
        {1, 1, 1},      {239, 8191, 255}, {240, 8192, 256},  {241, 8193, 257},  {255, 65, 511},
        {256, 65, 512}, {257, 65, 513},   {17, 16385, 1023}, {17, 16385, 1024}, {17, 16385, 1025},
        {17, 65, 2047}, {17, 65, 2048},   {17, 65, 2049},    {17, 65536, 97},   {17, 65, 65536}};
    for (const auto& shape : shapes) {
        for (bool transB : {false, true}) {
            for (bool bias : {false, true}) {
                SCOPED_TRACE(::testing::Message()
                             << shape[0] << "," << shape[1] << "," << shape[2] << " TB=" << transB << " bias=" << bias);
                const auto result = RunRoute(9201, true, true, ge::DT_BF16, false, 64, ge::DT_INT8, transB, false,
                                             shape[1], true, 248 * 1024, true, bias ? ge::DT_FLOAT : ge::DT_UNDEFINED,
                                             shape[0], shape[2]);
                ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
                EXPECT_EQ(result.key & 0xF, 6U);
                EXPECT_GT(result.blockDim, 0U);
                EXPECT_LE(result.blockDim, 32U);
            }
        }
    }
}

TEST(WeightQuantBatchMatmulV2Dav9201Blaze, NtBasicTilingFitsMte2InputBuffers)
{
    struct ShapeCase {
        int64_t m;
        int64_t n;
        int64_t k;
        bool scalar;
    };
    const ShapeCase cases[] = {
        {17, 4096, 1025, false}, {17, 64, 1025, false},  {1024, 64, 2049, false},
        {17, 8193, 1024, false}, {17, 4096, 1025, true},
    };
    constexpr uint64_t pitch = 512;
    constexpr uint64_t buffers = 2;
    for (const auto& c : cases) {
        SCOPED_TRACE(::testing::Message() << c.m << ',' << c.k << ',' << c.n << " PT=" << c.scalar);
        for (int32_t arch : {9201, 9202}) {
            SCOPED_TRACE(arch);
            const auto result = RunRoute(arch, true, true, ge::DT_FLOAT16, false, 32, ge::DT_INT8, true, c.scalar, c.n,
                                         true, 376 * 1024, false, ge::DT_UNDEFINED, c.m, c.k);
            ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
            EXPECT_EQ(result.key, c.scalar ? 25440262U : 42217478U);
            wqbmmv2_tiling::WeightQuantBatchMatmulV2ASTilingDataParams data{};
            ASSERT_EQ(result.data.size(), sizeof(data));
            std::memcpy(&data, result.data.data(), sizeof(data));
            EXPECT_EQ(data.matmulTiling.baseK, 64U);
            EXPECT_EQ(data.matmulTiling.stepKb, 4U);
            EXPECT_EQ(data.matmulTiling.depthB1, 8U);
            EXPECT_EQ(data.aPreloadSize, 0U);
            EXPECT_EQ(data.weightL2Cacheable, 1U);
            const uint64_t maxN = std::max(
                {data.mainBlockL1Size, data.firstTailBlockL1Size, data.secondTailBlockL1Size});
            const uint64_t kb = static_cast<uint64_t>(data.matmulTiling.baseK) * data.matmulTiling.stepKb;
            ASSERT_GT(kb, 0U);
            EXPECT_LE(maxN, 128U);
            EXPECT_LE(maxN, static_cast<uint64_t>(data.matmulTiling.baseN));
            EXPECT_LE(maxN * pitch, 174U * 1024U / buffers);
            EXPECT_EQ(pitch % kb, 0U);
            EXPECT_EQ(data.mainBlockL1Size * data.mainBlockCount +
                          data.firstTailBlockL1Size * data.firstTailBlockCount +
                          data.secondTailBlockL1Size * data.secondTailBlockCount,
                      static_cast<uint64_t>(c.n));
        }
    }
}

TEST(WeightQuantBatchMatmulV2Dav9201Blaze, CompileInfoOnlyAndInvalidResource)
{
    for (int32_t arch : {9201, 9202}) {
        SCOPED_TRACE(arch);
        EXPECT_NE(RunRoute(arch, true, false, ge::DT_FLOAT16, false, 64, ge::DT_INT8, false, false, 65, false).status,
                  ge::GRAPH_SUCCESS);
        const auto result = RunRoute(arch, true, true, ge::DT_FLOAT16, false, 64, ge::DT_INT8, false, false, 65, false);
        ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
        EXPECT_EQ(result.key & 0xF, 6U);
        EXPECT_NE(RunRoute(arch, true, true, ge::DT_FLOAT).status, ge::GRAPH_SUCCESS);
        EXPECT_NE(RunRoute(arch, true, true, ge::DT_FLOAT16, false, 0).status, ge::GRAPH_SUCCESS);
    }
}

TEST(WeightQuantBatchMatmulV2Dav9201Blaze, NtHif8UsesBasicCubeSplitAndSelector)
{
    for (int32_t arch : {9201, 9202}) {
        SCOPED_TRACE(arch);
        const auto result = RunRoute(arch, true, true, ge::DT_FLOAT16, false, 32, ge::DT_HIFLOAT8, true, false, 64,
                                     true, 376 * 1024, false, ge::DT_FLOAT16, 18, 160);
        ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
        EXPECT_EQ(result.key, 42217478U); // DAV_9201/9202 NT per-channel, basic, 512/2.
        EXPECT_EQ(result.blockDim, 1U);
        wqbmmv2_tiling::WeightQuantBatchMatmulV2ASTilingDataParams data{};
        ASSERT_EQ(result.data.size(), sizeof(data));
        std::memcpy(&data, result.data.data(), sizeof(data));
        EXPECT_EQ(data.cubeNumBlocksM, 1U);
        EXPECT_EQ(data.cubeNumBlocksN, 1U);
        EXPECT_EQ(data.matmulTiling.baseN, 64U);
        EXPECT_EQ(data.matmulTiling.baseK, 64U);
        EXPECT_LE(data.matmulTiling.stepKa, data.matmulTiling.stepKb); // Blaze streams A in this case.
        EXPECT_EQ(data.matmulTiling.depthB1, 2U * data.matmulTiling.stepKb);
        EXPECT_EQ(data.mainBlockL1Size, 0U);
        EXPECT_EQ(data.mainBlockCount, 0U);
        EXPECT_EQ(data.firstTailBlockL1Size, 64U);
        EXPECT_EQ(data.firstTailBlockCount, 1U);
        EXPECT_EQ(data.secondTailBlockL1Size, 0U);
        EXPECT_EQ(data.secondTailBlockCount, 0U);
        EXPECT_EQ(data.aPreloadSize, 0U);
    }
}

TEST(WeightQuantBatchMatmulV2Dav9201Blaze, PackedScaleKeepsAsw)
{
    const auto result = RunRoute(9201, true, true, ge::DT_UINT64);
    const auto asw = RunRoute(9201, true, true, ge::DT_UINT64, true);
    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    ASSERT_EQ(asw.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(result.key, asw.key);
    EXPECT_EQ(result.data, asw.data);
    EXPECT_EQ(result.blockDim, asw.blockDim);
    EXPECT_EQ((result.key >> 12) & 0xF, 4U);

    const auto pr = RunRoute(9202, true, true, ge::DT_UINT64);
    ASSERT_EQ(pr.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(pr.key, result.key);
    EXPECT_EQ(pr.data, result.data);
    EXPECT_EQ(pr.blockDim, result.blockDim);
}

TEST(WeightQuantBatchMatmulV2Dav9201Blaze, Int8NnPerGroupKeepsAswGeneral)
{
    for (int32_t arch : {9201, 9202}) {
        SCOPED_TRACE(arch);
        const auto result = RunRoute(arch, true, true, ge::DT_FLOAT16, false, 32, ge::DT_INT8, false, false, 256, true,
                                     376 * 1024, false, ge::DT_UNDEFINED, 64, 128, 64);
        const auto asw = RunRoute(arch, true, true, ge::DT_FLOAT16, true, 32, ge::DT_INT8, false, false, 256, true,
                                  376 * 1024, false, ge::DT_UNDEFINED, 64, 128, 64);
        ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
        ASSERT_EQ(asw.status, ge::GRAPH_SUCCESS);
        EXPECT_EQ(result.key, asw.key);
        EXPECT_EQ(result.data, asw.data);
        EXPECT_EQ(result.blockDim, asw.blockDim);
        EXPECT_EQ((result.key >> 12) & 0xF, 4U); // ASW.
    }
}

TEST(WeightQuantBatchMatmulV2Dav9201Blaze, RealEntryRejectsFloat8ScalarScaleWithMultipleChannels)
{
    for (int32_t arch : {9201, 9202}) {
        SCOPED_TRACE(arch);
        for (auto weightType : {ge::DT_FLOAT8_E4M3FN, ge::DT_HIFLOAT8}) {
            SCOPED_TRACE(weightType);
            const auto result = RunRoute(arch, true, true, ge::DT_FLOAT16, false, 32, weightType, false, true);
            EXPECT_EQ(result.status, ge::GRAPH_FAILED);
        }
    }
}

TEST(WeightQuantBatchMatmulV2Dav9201Blaze, Float8NtPerGroupKeepsAsw)
{
    for (int32_t arch : {9201, 9202}) {
        for (auto weightType : {ge::DT_HIFLOAT8, ge::DT_FLOAT8_E4M3FN}) {
            SCOPED_TRACE(arch);
            SCOPED_TRACE(weightType);
            const auto result = RunRoute(arch, true, true, ge::DT_FLOAT16, false, 32, weightType, true, false, 256,
                                         true, 376 * 1024, false, ge::DT_UNDEFINED, 64, 256, 64);
            const auto asw = RunRoute(arch, true, true, ge::DT_FLOAT16, true, 32, weightType, true, false, 256, true,
                                      376 * 1024, false, ge::DT_UNDEFINED, 64, 256, 64);
            ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
            ASSERT_EQ(asw.status, ge::GRAPH_SUCCESS);
            EXPECT_EQ(result.key, asw.key);
            EXPECT_EQ(result.data, asw.data);
            EXPECT_EQ(result.blockDim, asw.blockDim);
        }
    }
}
} // namespace
