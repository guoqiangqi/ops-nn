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
 * \file test_conv3d_transpose_v2_tiling_arch35.cpp
 * \brief
 */
#include <fstream>
#include <iostream>
#include <cstring>
#include <vector>
#include <thread>
#include <nlohmann/json.hpp>
#include <gtest/gtest.h>
#include "graph/graph.h"
#define private public
#define protected public
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "platform/platform_infos_def.h"
#include "register/op_impl_registry.h"
#include "op_host/tiling_templates_registry.h"
#include "kernel_run_context_facker.h"
#include "../../../../../common/op_host/op_tiling/conv_platform_util.h"
#include "conv/conv3d_transpose_v2/op_host/op_tiling/arch35/conv3d_transpose_v2_base_tiling_arch35.h"
#include "conv/conv3d_backprop_input_v2/op_host/op_tiling/conv3d_backprop_input_v2_tiling_data_arch35.h"
#include "conv/conv3d_backprop_input_v2/op_kernel/arch35/conv3d_backprop_input_v2/conv3d_dx_inner_product_w_tile_contract.h"
#include "test_cube_util.h"

#define SUCCESS 0

using namespace std;
using namespace ge;

namespace {
extern std::string GetTestSuiteName();
extern std::string GetTestCaseName();

struct Conv3DTransposeV2TilingTestParam {
    string case_name;
    string soc_version;
    string short_soc_version;
    string input_size_dtype;

    std::initializer_list<int64_t> input_size;
    std::initializer_list<int64_t> x_ori_shape;
    std::initializer_list<int64_t> x_shape;
    std::initializer_list<int64_t> filter_ori_shape;
    std::initializer_list<int64_t> filter_shape;
    std::initializer_list<int64_t> y_ori_shape;
    std::initializer_list<int64_t> y_shape;

    ge::Format input_size_format;
    ge::Format x_ori_format;
    ge::Format x_format;
    ge::Format filter_ori_format;
    ge::Format filter_format;
    ge::Format y_ori_format;
    ge::Format y_format;

    std::vector<int64_t> strides;
    std::vector<int64_t> pads;
    std::vector<int64_t> dilations;
    int64_t groups;
    std::string data_format;
    std::vector<int64_t> output_padding;
    int64_t offset;
    std::string padding;

    bool parse_result;
    bool tiling_result;

    // output
    uint32_t block_dim;
    uint64_t tiling_key;
    std::string tiling_data;
    std::string tiling_data_in_repo;
};

const string COMPILE_INFO_STR_950 = R"({
        "hardware_info": {"BT_SIZE": 4096, "load3d_constraints": "0",
                          "Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": true,
                          "intrinsic_fix_pipe_l0c2out_f322bf16": true,
                          "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": true,
                          "Intrinsic_fix_pipe_pre_conv_cast": true,
                          "Intrinsic_data_move_l12bt": true,
                          "UB_SIZE": 245760, "L2_SIZE": 134217728, "L1_SIZE": 524288,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 262144, "CORE_NUM": 32,
                          "VECTOR_REG_WIDTH": 256,
                          "cube_core_cnt": 32, "vector_core_cnt": 64, "core_type_list": "CubeCore,VectorCore"}
                          })";

const string COMPILE_INFO_STR_910B = R"({
        "hardware_info": {"BT_SIZE": 1024, "load3d_constraints": "0",
                          "Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": true,
                          "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                          "UB_SIZE": 196352, "L2_SIZE": 33554432, "L1_SIZE": 524032,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072, "CORE_NUM": 24,
                          "cube_core_cnt": 24, "vector_core_cnt": 48, "core_type_list": "CubeCore,VectorCore"}
                          })";

class Conv3DTransposeV2TilingRunTime3 : public testing::TestWithParam<Conv3DTransposeV2TilingTestParam> {
protected:
    static void SetUpTestCase() { std::cout << "Conv3DTransposeV2TilingRunTime3 SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "Conv3DTransposeV2TilingRunTime3 TearDown" << std::endl; }
};

static string TilingData2Str(const gert::TilingData* tiling_data)
{
    auto data = tiling_data->GetData();
    string result;

    // 6个u32类型的值: batchDim, groupDim, mDim, kDim, nDim, dDim
    uint32_t startField = 0;
    uint32_t endField = 6 * sizeof(uint32_t);
    for (size_t i = startField; i < endField; i += sizeof(uint32_t)) {
        result += std::to_string((reinterpret_cast<const uint32_t*>(tiling_data->GetData())[i / sizeof(uint32_t)]));
        result += " ";
    }

    // 1个u64类型的值: coreNum
    startField = endField;
    endField += 1 * sizeof(uint64_t);
    for (size_t i = startField; i < endField; i += sizeof(uint64_t)) {
        result += std::to_string((reinterpret_cast<const uint64_t*>(tiling_data->GetData())[i / sizeof(uint64_t)]));
        result += " ";
    }

    // 16个u8类型的值
    startField = endField;
    endField += 16 * sizeof(uint8_t);
    for (size_t i = startField; i < endField; i += sizeof(uint8_t)) {
        result += std::to_string((reinterpret_cast<const uint8_t*>(tiling_data->GetData())[i / sizeof(uint8_t)]));
        result += " ";
    }

    // 29个u32类型的值
    startField = endField;
    endField += 29 * sizeof(uint32_t);
    for (size_t i = startField; i < endField; i += sizeof(uint32_t)) {
        result += std::to_string((reinterpret_cast<const uint32_t*>(tiling_data->GetData())[i / sizeof(uint32_t)]));
        result += " ";
    }

    // 5个int32类型的值
    startField = endField;
    endField += 5 * sizeof(int32_t);
    for (size_t i = startField; i < endField; i += sizeof(int32_t)) {
        result += std::to_string((reinterpret_cast<const int32_t*>(tiling_data->GetData())[i / sizeof(int32_t)]));
        result += " ";
    }

    // 13个u32类型的值(后面有4字节地址对齐不需要打印)
    startField = endField;
    endField += 13 * sizeof(uint32_t);
    for (size_t i = startField; i < endField; i += sizeof(uint32_t)) {
        result += std::to_string((reinterpret_cast<const uint32_t*>(tiling_data->GetData())[i / sizeof(uint32_t)]));
        result += " ";
    }
    endField += 1 * sizeof(uint32_t);

    // 6个u64类型的值
    startField = endField;
    endField += 6 * sizeof(uint64_t);
    for (size_t i = startField; i < endField; i += sizeof(uint64_t)) {
        result += std::to_string((reinterpret_cast<const uint64_t*>(tiling_data->GetData())[i / sizeof(uint64_t)]));
        result += " ";
    }

    // 2个bool类型的值
    startField = endField;
    endField += 2 * sizeof(uint8_t);
    for (size_t i = startField; i < endField; i += sizeof(uint8_t)) {
        result += std::to_string(
            static_cast<int>((reinterpret_cast<const uint8_t*>(tiling_data->GetData())[i / sizeof(uint8_t)])));
        result += " ";
    }

    // 1个int8类型的值(后面有1字节地址对齐)
    startField = endField;
    endField += 1 * sizeof(int8_t);
    for (size_t i = startField; i < endField; i += sizeof(int8_t)) {
        result += std::to_string((reinterpret_cast<const int8_t*>(tiling_data->GetData())[i / sizeof(int8_t)]));
        result += " ";
    }
    endField += 1 * sizeof(uint8_t);

    // 6个u32类型的值: kSCoutFullLoad, kSUseWorkSpace, khDilation, kwDilation, hoExpand, woExpand
    startField = endField;
    endField += 6 * sizeof(uint32_t);
    for (size_t i = startField; i < endField; i += sizeof(uint32_t)) {
        result += std::to_string((reinterpret_cast<const uint32_t*>(tiling_data->GetData())[i / sizeof(uint32_t)]));
        result += " ";
    }
    endField += 1 * sizeof(uint32_t);

    // 2个u64类型的值: dkHkWk, hkWk
    startField = endField;
    endField += 2 * sizeof(uint64_t);
    for (size_t i = startField; i < endField; i += sizeof(uint64_t)) {
        result += std::to_string((reinterpret_cast<const uint64_t*>(tiling_data->GetData())[i / sizeof(uint64_t)]));
        result += " ";
    }

    // 1个u8类型的值: fixedShiftVal
    startField = endField;
    endField += 1 * sizeof(uint8_t);
    for (size_t i = startField; i < endField; i += sizeof(uint8_t)) {
        result += std::to_string((reinterpret_cast<const uint8_t*>(tiling_data->GetData())[i / sizeof(uint8_t)]));
        result += " ";
    }

    return result;
}

static void TestOneParamCase(const Conv3DTransposeV2TilingTestParam& param)
{
    std::cout << "run case " << param.case_name << std::endl;

    gert::StorageShape input_size_shape = {param.input_size, param.input_size};
    gert::StorageShape x_shape = {param.x_ori_shape, param.x_shape};
    gert::StorageShape filter_shape = {param.filter_ori_shape, param.filter_shape};
    std::vector<gert::StorageShape> output_shapes(1, {param.y_ori_shape, param.y_shape});
    std::vector<void*> output_shapes_ref(1);

    for (size_t i = 0; i < output_shapes.size(); ++i) {
        output_shapes_ref[i] = &output_shapes[i];
    }

    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    string compileInfoPtr = COMPILE_INFO_STR_910B;

    if (param.soc_version.compare("3510") == 0) {
        compileInfoPtr = COMPILE_INFO_STR_950;
    }
    GetPlatFormInfos(compileInfoPtr.c_str(), soc_infos, aicore_spec, intrinsics);
    aicore_spec["cube_freq"] = "1800";

    fe::PlatFormInfos platform_info;
    platform_info.Init();
    Ops::NN::Conv::Conv3DBackpropV2CompileInfo compile_info;
    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs(
                                 {const_cast<char*>(compileInfoPtr.c_str()), reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();

    map<string, string> soc_version_infos = {{"SoC_version", param.soc_version},
                                             {"Short_SoC_version", param.soc_version},
                                             {"NpuArch", param.short_soc_version}};

    std::string op_type("Conv3DTransposeV2");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;
    ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                            intrinsics);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version",
                                                                                            soc_version_infos);
    if (param.parse_result) {
        ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::TilingParseContext>()), ge::GRAPH_SUCCESS);
    } else {
        ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::TilingParseContext>()), ge::GRAPH_FAILED);
        return;
    }
    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto workspace = reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get());

    size_t total_size = 0;
    std::vector<int64_t> input_size(param.input_size);
    auto tensor_holder = gert::Tensor::CreateFollowing(input_size.size(), ge::DT_INT64, total_size);
    auto tensor = reinterpret_cast<gert::Tensor*>(tensor_holder.get());
    tensor->MutableStorageShape().AppendDim(input_size_shape.MutableStorageShape().GetDimNum());
    tensor->MutableOriginShape().AppendDim(input_size_shape.MutableOriginShape().GetDimNum());
    tensor->SetOriginFormat(param.input_size_format);
    tensor->SetStorageFormat(param.input_size_format);

    (void)memcpy_s(tensor->GetData<uint8_t>(), total_size - sizeof(gert::Tensor), input_size.data(),
                   input_size.size() * sizeof(int64_t));

    auto tiling_data = gert::TilingData::CreateCap(2048);
    ge::DataType input_size_dtype_val = ge::DT_INT64;
    if (param.input_size_dtype == "int32") {
        input_size_dtype_val = ge::DT_INT32;
    } else if (param.input_size_dtype == "float16") {
        input_size_dtype_val = ge::DT_FLOAT16;
    }
    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({tensor, &x_shape, &filter_shape})
                      .OutputShapes(output_shapes_ref)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeAttrs({{"strides", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(param.strides)},
                                  {"pads", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(param.pads)},
                                  {"dilations", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(param.dilations)},
                                  {"groups", Ops::NN::AnyValue::CreateFrom<int64_t>(param.groups)},
                                  {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>(param.data_format)},
                                  {"output_padding",
                                   Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(param.output_padding)},
                                  {"enable_hf32", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"offset", Ops::NN::AnyValue::CreateFrom<int64_t>(param.offset)},
                                  {"padding", Ops::NN::AnyValue::CreateFrom<std::string>(param.padding)}})
                      .NodeInputTd(0, input_size_dtype_val, param.input_size_format, param.input_size_format)
                      .NodeInputTd(1, ge::DT_BF16, param.x_ori_format, param.x_format)
                      .NodeInputTd(2, ge::DT_BF16, param.filter_ori_format, param.filter_format)
                      .NodeOutputTd(0, ge::DT_BF16, param.y_ori_format, param.y_format)
                      .CompileInfo(&compile_info)
                      .Workspace(workspace)
                      .TilingData(tiling_data.get())
                      .Build();

    auto tiling_context = holder.GetContext<gert::TilingContext>();

    if (param.tiling_result) {
        ASSERT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    } else {
        ASSERT_EQ(tiling_func(tiling_context), ge::GRAPH_FAILED);
        return;
    }
    auto tiling_key = tiling_context->GetOutputPointer<uint64_t>(0);
    auto block_dim = tiling_context->GetOutputPointer<uint32_t>(1);
    auto tiling_data_result = TilingData2Str(tiling_context->GetRawTilingData());
    std::cout << "transpose>>>>>>>>>>>>>>>>>>" << tiling_data_result << std::endl;
    ASSERT_EQ(*tiling_key, param.tiling_key);
    ASSERT_EQ(*block_dim, param.block_dim);
    ASSERT_EQ(tiling_data_result, param.tiling_data);
}

struct EmbeddedHostTilingOracle {
    const char* caseName;
    std::vector<int64_t> inputSize;
    std::vector<int64_t> xShape;
    std::vector<int64_t> filterShape;
    std::vector<int64_t> biasShape;
    std::vector<int64_t> yShape;
    int64_t groups;
    int64_t strideW;
    int32_t priority;
    uint64_t key;
    size_t workspaceBytes;
    uint32_t blockDim;
    uint64_t logicalWorkItems;
    uint32_t baseM;
    uint32_t baseK;
    uint32_t baseN;
    uint64_t singleCoreM;
    uint64_t canonicalBlobHash;
    uint8_t branch;
    uint8_t postBias;
    uint8_t residencyMode;
    uint8_t layoutVersion;
};

struct EmbeddedHostTilingConfig {
    ge::DataType ioDtype = ge::DT_BF16;
    ge::Format xOriginFormat = ge::FORMAT_NCDHW;
    ge::Format filterOriginFormat = ge::FORMAT_NCDHW;
    ge::Format yOriginFormat = ge::FORMAT_NCDHW;
    ge::Format xStorageFormat = ge::FORMAT_NCDHW;
    ge::Format filterStorageFormat = ge::FORMAT_NCDHW;
    ge::Format yStorageFormat = ge::FORMAT_NCDHW;
    std::vector<int64_t> xOriginShape;
    std::vector<int64_t> filterOriginShape;
    std::vector<int64_t> yOriginShape;
    bool clearBt = false;
    bool routeOnly = false;
    bool contractOnly = false;
    uint64_t l1Bytes = 0U;
};

using NativeTilingLayout = optiling::Conv3DBackpropInputArch35TilingData;

static NativeTilingLayout& GetNativeTilingLayout()
{
    static NativeTilingLayout layout;
    return layout;
}

template <typename T>
static T ReadNativeTilingField(const gert::TilingData* tilingData, size_t offset)
{
    T value{};
    std::memcpy(&value, static_cast<const uint8_t*>(tilingData->GetData()) + offset, sizeof(T));
    return value;
}

// 仅归一化序列化 ABI 的自然对齐空洞，避免填充值干扰完整 blob 对比。
static bool IsNativeAbiPadding(size_t index)
{
    const auto& layout = GetNativeTilingLayout();
    const size_t batchPadBegin = layout.singleIterateDk_offset_ + sizeof(uint32_t);
    const size_t batchPadEnd = layout.singleCoreBatch_offset_;
    const size_t scalarPadBegin = layout.offsetX_offset_ + sizeof(int8_t);
    const size_t scalarPadEnd = layout.kSCoutFullLoad_offset_;
    const size_t dilationPadBegin = layout.woExpand_offset_ + sizeof(uint32_t);
    const size_t dilationPadEnd = layout.dkHkWk_offset_;
    return (index >= batchPadBegin && index < batchPadEnd) ||
           (index >= scalarPadBegin && index < scalarPadEnd) ||
           (index >= dilationPadBegin && index < dilationPadEnd);
}

static uint64_t CanonicalNativeBlobHash(const gert::TilingData* tilingData)
{
    constexpr uint64_t kOffsetBasis = 1469598103934665603ULL;
    constexpr uint64_t kPrime = 1099511628211ULL;
    uint64_t hash = kOffsetBasis;
    const auto* bytes = static_cast<const uint8_t*>(tilingData->GetData());
    for (size_t i = 0U; i < tilingData->GetDataSize(); ++i) {
        hash ^= IsNativeAbiPadding(i) ? 0U : bytes[i];
        hash *= kPrime;
    }
    return hash;
}

static gert::StorageShape MakeStorageShape(const std::vector<int64_t>& dims)
{
    gert::StorageShape shape;
    for (const auto dim : dims) {
        shape.MutableOriginShape().AppendDim(dim);
        shape.MutableStorageShape().AppendDim(dim);
    }
    return shape;
}

static gert::StorageShape MakeStorageShape(const std::vector<int64_t>& originDims,
                                           const std::vector<int64_t>& storageDims)
{
    gert::StorageShape shape;
    for (const auto dim : originDims) {
        shape.MutableOriginShape().AppendDim(dim);
    }
    for (const auto dim : storageDims) {
        shape.MutableStorageShape().AppendDim(dim);
    }
    return shape;
}

static void TestEmbeddedHostTiling(const EmbeddedHostTilingOracle& oracle,
                                   const EmbeddedHostTilingConfig& config = {})
{
    SCOPED_TRACE(oracle.caseName);
    gert::StorageShape inputSizeShape = MakeStorageShape(oracle.inputSize);
    gert::StorageShape xShape = MakeStorageShape(
        config.xOriginShape.empty() ? oracle.xShape : config.xOriginShape, oracle.xShape);
    gert::StorageShape filterShape = MakeStorageShape(
        config.filterOriginShape.empty() ? oracle.filterShape : config.filterOriginShape,
        oracle.filterShape);
    gert::StorageShape biasShape = MakeStorageShape(oracle.biasShape);
    gert::StorageShape yShape = MakeStorageShape(
        config.yOriginShape.empty() ? oracle.yShape : config.yOriginShape, oracle.yShape);
    std::vector<void*> outputShapes = {&yShape};

    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    GetPlatFormInfos(COMPILE_INFO_STR_950.c_str(), socInfos, aicoreSpec, intrinsics);
    aicoreSpec["cube_freq"] = "1800";
    const auto mockPlatform = nlohmann::json::parse(COMPILE_INFO_STR_950);
    aicoreSpec["vector_reg_width"] = std::to_string(
        mockPlatform["hardware_info"]["VECTOR_REG_WIDTH"].get<uint32_t>());

    fe::PlatFormInfos platformInfo;
    platformInfo.Init();
    Ops::NN::Conv::Conv3DBackpropV2CompileInfo compileInfo;
    auto parseHolder = gert::KernelRunContextFaker()
                           .KernelIONum(2, 1)
                           .Inputs({const_cast<char*>(COMPILE_INFO_STR_950.c_str()),
                                    reinterpret_cast<void*>(&platformInfo)})
                           .Outputs({&compileInfo})
                           .Build();
    std::string opType("Conv3DTransposeV2");
    auto* opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str());
    ASSERT_NE(opImpl, nullptr);
    ASSERT_NE(opImpl->tiling_parse, nullptr);
    ASSERT_NE(opImpl->tiling, nullptr);
    auto* parseContext = parseHolder.GetContext<gert::TilingParseContext>();
    ASSERT_TRUE(parseContext->GetPlatformInfo()->Init());
    parseContext->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    parseContext->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    parseContext->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    parseContext->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    map<string, string> versionInfos = {
        {"SoC_version", "Ascend950"}, {"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};
    parseContext->GetPlatformInfo()->SetPlatformRes("version", versionInfos);
    ASSERT_EQ(opImpl->tiling_parse(parseContext), ge::GRAPH_SUCCESS);
    if (config.clearBt) {
        compileInfo.bt_size = 0U;
    }
    if (config.l1Bytes != 0U) {
        compileInfo.l1_size = config.l1Bytes;
    }

    size_t totalSize = 0U;
    auto inputSizeHolder = gert::Tensor::CreateFollowing(oracle.inputSize.size(), ge::DT_INT64, totalSize);
    auto* inputSizeTensor = reinterpret_cast<gert::Tensor*>(inputSizeHolder.get());
    inputSizeTensor->MutableStorageShape().AppendDim(inputSizeShape.MutableStorageShape().GetDimNum());
    inputSizeTensor->MutableOriginShape().AppendDim(inputSizeShape.MutableOriginShape().GetDimNum());
    inputSizeTensor->SetOriginFormat(ge::FORMAT_ND);
    inputSizeTensor->SetStorageFormat(ge::FORMAT_ND);
    ASSERT_EQ(memcpy_s(inputSizeTensor->GetData<uint8_t>(), totalSize - sizeof(gert::Tensor),
                       oracle.inputSize.data(), oracle.inputSize.size() * sizeof(int64_t)), EOK);

    std::vector<void*> inputShapes = {inputSizeTensor, &xShape, &filterShape};
    if (!oracle.biasShape.empty()) {
        inputShapes.push_back(&biasShape);
    }
    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(8U);
    auto* workspace = reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get());
    auto tilingDataHolder = gert::TilingData::CreateCap(2048U);

    gert::TilingContextFaker faker;
    faker.SetOpType(opType)
        .NodeIoNum(inputShapes.size(), 1U)
        .IrInstanceNum(oracle.biasShape.empty() ? std::vector<uint32_t>{1U, 1U, 1U}
                                                : std::vector<uint32_t>{1U, 1U, 1U, 1U})
        .InputShapes(inputShapes)
        .OutputShapes(outputShapes)
        .PlatformInfo(reinterpret_cast<void*>(&platformInfo))
        .NodeAttrs({{"strides", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(
                                    {1, 1, 1, 1, oracle.strideW})},
                    {"pads", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({0, 0, 0, 0, 0, 0})},
                    {"dilations", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1, 1, 1, 1})},
                    {"groups", Ops::NN::AnyValue::CreateFrom<int64_t>(oracle.groups)},
                    {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>("NCDHW")},
                    {"output_padding", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({0, 0, 0, 0, 0})},
                    {"enable_hf32", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                    {"offset", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                    {"padding", Ops::NN::AnyValue::CreateFrom<std::string>("")}})
        .NodeInputTd(0, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(1, config.ioDtype, config.xOriginFormat, config.xStorageFormat)
        .NodeInputTd(2, config.ioDtype, config.filterOriginFormat, config.filterStorageFormat)
        .NodeOutputTd(0, config.ioDtype, config.yOriginFormat, config.yStorageFormat)
        .CompileInfo(&compileInfo)
        .Workspace(workspace)
        .TilingData(tilingDataHolder.get());
    if (!oracle.biasShape.empty()) {
        faker.NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND);
    }
    auto contextHolder = faker.Build();
    auto* tilingContext = contextHolder.GetContext<gert::TilingContext>();
    int32_t selectedPriority = 0;
    const auto& templates = Ops::NN::Optiling::TilingRegistry::GetInstance().GetTilingTemplates(opType);
    for (const auto& entry : templates) {
        auto tilingTemplate = entry.second(tilingContext);
        ASSERT_NE(tilingTemplate, nullptr);
        const ge::graphStatus status = tilingTemplate->DoTiling();
        if (status == ge::GRAPH_PARAM_INVALID) {
            continue;
        }
        ASSERT_EQ(status, ge::GRAPH_SUCCESS);
        selectedPriority = entry.first;
        break;
    }
    ASSERT_NE(selectedPriority, 0);
    EXPECT_EQ(selectedPriority, oracle.priority);

    const auto* key = tilingContext->GetOutputPointer<uint64_t>(0);
    const auto* blockDim = tilingContext->GetOutputPointer<uint32_t>(1);
    ASSERT_NE(key, nullptr);
    ASSERT_NE(blockDim, nullptr);
    EXPECT_EQ(*key, oracle.key);
    if (config.routeOnly) {
        return;
    }
    if (config.contractOnly) {
        EXPECT_GT(*blockDim, 0U);
    } else {
        EXPECT_EQ(*blockDim, oracle.blockDim);
    }
    ASSERT_EQ(workspace->GetSize(), 1U);
    EXPECT_EQ(static_cast<const size_t*>(workspace->GetData())[0], oracle.workspaceBytes);

    const auto* raw = tilingContext->GetRawTilingData();
    const auto& layout = GetNativeTilingLayout();
    ASSERT_EQ(raw->GetDataSize(), layout.GetDataSize());
    const auto coreNum = ReadNativeTilingField<uint64_t>(raw, layout.coreNum_offset_);
    const uint64_t logicalWorkItems =
        static_cast<uint64_t>(ReadNativeTilingField<uint32_t>(raw, layout.batchDim_offset_)) *
        ReadNativeTilingField<uint32_t>(raw, layout.groupDim_offset_) *
        ReadNativeTilingField<uint32_t>(raw, layout.mDim_offset_) *
        ReadNativeTilingField<uint32_t>(raw, layout.kDim_offset_) *
        ReadNativeTilingField<uint32_t>(raw, layout.nDim_offset_) *
        ReadNativeTilingField<uint32_t>(raw, layout.dDim_offset_);
    if (config.contractOnly) {
        EXPECT_EQ(coreNum, *blockDim);
        EXPECT_GT(logicalWorkItems, 0U);
        EXPECT_EQ(ReadNativeTilingField<uint32_t>(raw, layout.batch_offset_), oracle.inputSize[0]);
        EXPECT_EQ(ReadNativeTilingField<uint32_t>(raw, layout.strideW_offset_), oracle.strideW);
        EXPECT_GT(ReadNativeTilingField<uint32_t>(raw, layout.baseM_offset_), 0U);
        EXPECT_GT(ReadNativeTilingField<uint32_t>(raw, layout.baseK_offset_), 0U);
        EXPECT_EQ(ReadNativeTilingField<uint32_t>(raw, layout.baseN_offset_),
                  Conv3DPolyphaseContract::kBaseN);
    } else {
        EXPECT_EQ(coreNum, oracle.blockDim);
        EXPECT_EQ(ReadNativeTilingField<uint32_t>(raw, layout.baseM_offset_), oracle.baseM);
        EXPECT_EQ(ReadNativeTilingField<uint32_t>(raw, layout.baseK_offset_), oracle.baseK);
        EXPECT_EQ(ReadNativeTilingField<uint32_t>(raw, layout.baseN_offset_), oracle.baseN);
        EXPECT_EQ(ReadNativeTilingField<uint64_t>(raw, layout.singleCoreM_offset_), oracle.singleCoreM);
        EXPECT_EQ(logicalWorkItems, oracle.logicalWorkItems);
    }
    const auto* reserved = static_cast<const uint8_t*>(raw->GetData()) + layout.reserved_offset_;
    ASSERT_NE(reserved, nullptr);
    const bool isPolyphase = oracle.key == 184549380ULL;
    EXPECT_EQ(reserved[0], isPolyphase ? 2U : 0U);
    EXPECT_EQ(reserved[1], oracle.branch);
    EXPECT_EQ(reserved[2], isPolyphase ? 2U : 0U);
    EXPECT_EQ(reserved[3], oracle.postBias);
    EXPECT_EQ(reserved[Conv3DPolyphaseContract::kReservedLayoutVersionIndex], oracle.layoutVersion);
    if (oracle.residencyMode != 0U) {
        EXPECT_EQ(ReadNativeTilingField<uint8_t>(raw, layout.enableFullLoad_offset_), oracle.residencyMode);
    }
    if (!config.contractOnly) {
        EXPECT_EQ(CanonicalNativeBlobHash(raw), oracle.canonicalBlobHash);
    }
}

static void SetOneDimShape(Ops::NN::Conv::OneDimShapeSnapshot& shape,
                           std::initializer_list<int64_t> dims)
{
    shape.rank = static_cast<uint32_t>(dims.size());
    size_t index = 0U;
    for (const int64_t dim : dims) {
        shape.dims[index++] = dim;
    }
}

static Ops::NN::Conv::OneDimNormalizedInput MakeLegacyOneDimInput()
{
    Ops::NN::Conv::OneDimNormalizedInput input{};
    input.opType = optiling::OpTypeV2::kConv3DTransposeV2;
    auto& run = input.runInfo;
    run.batch_n = 1;
    run.groups = 2;
    run.real_g = 2;
    run.enlarge = 1;
    run.dedx_cin = 32;
    run.dedx_cin_g = 16;
    run.dedy_cout = 32;
    run.dedy_cout_g = 16;
    run.dedx_d = 1;
    run.dedx_h = 1;
    run.dedx_w = 34010;
    run.dedy_d = 1;
    run.dedy_h = 1;
    run.dedy_w = 17000;
    run.kernel_d = 1;
    run.kernel_h = 1;
    run.kernel_w = 12;
    run.stride_d = 1;
    run.stride_h = 1;
    run.stride_w = 2;
    run.dilation_d = 1;
    run.dilation_h = 1;
    run.dilation_w = 1;
    input.xDtype = ge::DT_BF16;
    input.filterDtype = ge::DT_BF16;
    input.yDtype = ge::DT_BF16;
    input.xStorageFormat = ge::FORMAT_NCDHW;
    input.filterStorageFormat = ge::FORMAT_NCDHW;
    input.yStorageFormat = ge::FORMAT_NCDHW;
    input.xOriginFormat = ge::FORMAT_NCDHW;
    input.filterOriginFormat = ge::FORMAT_NCDHW;
    input.yOriginFormat = ge::FORMAT_NCDHW;
    input.blockElements = 16U;
    input.l0AElementBytes = 2U;
    input.l0BElementBytes = 2U;
    input.groupMode = Ops::NN::Conv::TILING_GROUP_MODE_ORIGIN;
    SetOneDimShape(input.xStorageShape, {1, 32, 1, 1, 17000});
    SetOneDimShape(input.filterStorageShape, {32, 16, 1, 1, 12});
    SetOneDimShape(input.yStorageShape, {1, 32, 1, 1, 34010});
    input.xOriginShape = input.xStorageShape;
    input.filterOriginShape = input.filterStorageShape;
    input.yOriginShape = input.yStorageShape;
    return input;
}

static Ops::NN::Conv::OneDimNormalizedInput MakeDenseOneDimInput()
{
    auto input = MakeLegacyOneDimInput();
    auto& run = input.runInfo;
    run.groups = 1;
    run.real_g = 1;
    run.dedx_cin = 32;
    run.dedx_cin_g = 32;
    run.dedy_cout = 64;
    run.dedy_cout_g = 64;
    run.dedx_w = 102;
    run.dedy_w = 100;
    run.kernel_w = 3;
    run.stride_w = 1;
    input.hasBias = true;
    input.biasDtype = ge::DT_FLOAT;
    input.biasElements = 32U;
    SetOneDimShape(input.xStorageShape, {1, 64, 1, 1, 100});
    SetOneDimShape(input.filterStorageShape, {64, 32, 1, 1, 3});
    SetOneDimShape(input.yStorageShape, {1, 32, 1, 1, 102});
    input.xOriginShape = input.xStorageShape;
    input.filterOriginShape = input.filterStorageShape;
    input.yOriginShape = input.yStorageShape;
    return input;
}

static Ops::NN::Conv::OneDimPlatformSnapshot MakeOneDimPlatform()
{
    Ops::NN::Conv::OneDimPlatformSnapshot platform{};
    platform.npuArch = NpuArch::DAV_3510;
    platform.compileAicNum = 28U;
    platform.aicNum = 28U;
    platform.aivNum = 56U;
    platform.l1Bytes = 524288U;
    platform.l0ABytes = 65536U;
    platform.l0BBytes = 65536U;
    platform.l0CBytes = 262144U;
    platform.ubBytes = 245760U;
    platform.btBytes = 4096U;
    platform.dataBlockBytes = 32U;
    platform.vectorRegBytes = 256U;
    platform.workspaceBytes = 16777216U;
    return platform;
}

static void ExpectOneDimDeferMatchesBuilder(const char* name,
                                             const Ops::NN::Conv::OneDimNormalizedInput& input,
                                             const Ops::NN::Conv::OneDimPlatformSnapshot& platform,
                                             bool expected)
{
    SCOPED_TRACE(name);
    Ops::NN::Conv::InnerProductOneDimPlan plan{};
    const bool built = Ops::NN::Conv::TryBuildOneDimPlan(input, platform, plan);
    EXPECT_EQ(Ops::NN::Conv::ShouldDeferToOneDimWTile(input, platform), built);
    EXPECT_EQ(built, expected);
}

static Ops::NN::Conv::PolyphaseNormalizedInput MakePolyphaseInput(bool dense, int64_t batch)
{
    Ops::NN::Conv::PolyphaseNormalizedInput input{};
    auto& run = input.runInfo;
    run.batch_n = batch;
    run.dedx_d = 1;
    run.dedx_h = 1;
    run.dedy_d = 1;
    run.dedy_h = 1;
    run.kernel_d = 1;
    run.kernel_h = 1;
    run.stride_d = 1;
    run.stride_h = 1;
    run.dilation_d = 1;
    run.dilation_h = 1;
    run.dilation_w = 1;
    if (dense) {
        run.groups = 1;
        run.dedy_cout = 384;
        run.dedx_cin = 192;
        run.dedy_w = 2280;
        run.dedx_w = 6843;
        run.kernel_w = 6;
        run.stride_w = 3;
        input.hasBias = true;
    } else {
        run.groups = 768;
        run.dedy_cout = 768;
        run.dedx_cin = 768;
        run.dedy_w = 310;
        run.dedx_w = 630;
        run.kernel_w = 12;
        run.stride_w = 2;
    }
    return input;
}

static Ops::NN::Conv::PolyphasePlatformSnapshot MakePolyphasePlatform(uint32_t aicNum)
{
    Ops::NN::Conv::PolyphasePlatformSnapshot platform{};
    platform.npuArch = NpuArch::DAV_3510;
    platform.compileAicNum = aicNum;
    platform.aicNum = aicNum;
    platform.aivNum = aicNum * Conv3DPolyphaseContract::kAivPerAic;
    platform.l1Bytes = 524288U;
    platform.l0ABytes = 65536U;
    platform.l0BBytes = 65536U;
    platform.l0CBytes = 262144U;
    platform.ubBytes = 245760U;
    platform.dataBlockBytes = 32U;
    platform.vectorRegBytes = 256U;
    platform.workspaceBytes = 16777216U;
    return platform;
}

static EmbeddedHostTilingOracle MakeDepthwisePolyphaseOracle(int64_t batch, int64_t strideW, bool hasBias)
{
    constexpr int64_t kChannels = 32;
    constexpr int64_t kInputWidth = 64;
    constexpr int64_t kPhaseKernel = 2;
    const int64_t kernelWidth = kPhaseKernel * strideW;
    const int64_t outputWidth = (kInputWidth + kPhaseKernel - 1) * strideW;
    EmbeddedHostTilingOracle oracle{};
    oracle.caseName = hasBias ? "p9_depthwise_bias_fallback" : "p9_depthwise_no_bias_matrix";
    oracle.inputSize = {batch, kChannels, 1, 1, outputWidth};
    oracle.xShape = {batch, kChannels, 1, 1, kInputWidth};
    oracle.filterShape = {kChannels, 1, 1, 1, kernelWidth};
    oracle.biasShape = hasBias ? std::vector<int64_t>{kChannels} : std::vector<int64_t>{};
    oracle.yShape = oracle.inputSize;
    oracle.groups = kChannels;
    oracle.strideW = strideW;
    oracle.priority = hasBias ? 99 : 94;
    oracle.key = hasBias ? 16842754ULL : 184549380ULL;
    oracle.workspaceBytes = 16777216U;
    oracle.branch = Conv3DPolyphaseContract::kBranchS2Preserve;
    oracle.layoutVersion = Conv3DPolyphaseContract::kNoBiasLayoutVersion;
    return oracle;
}

TEST_F(Conv3DTransposeV2TilingRunTime3, production_priority_and_owner_registration)
{
    const auto& templates = Ops::NN::Optiling::TilingRegistry::GetInstance().GetTilingTemplates(
        "Conv3DTransposeV2");
    ASSERT_EQ(templates.count(94), 1U);
    ASSERT_EQ(templates.count(96), 1U);
    ASSERT_EQ(templates.count(97), 1U);
    ASSERT_EQ(templates.count(98), 1U);
    ASSERT_EQ(templates.count(99), 1U);
    ASSERT_EQ(templates.count(100), 1U);
    ASSERT_EQ(templates.count(101), 1U);
    ASSERT_EQ(templates.count(102), 1U);
    EXPECT_EQ(templates.at(94),
              &Ops::NN::Optiling::TILING_CLASS<Ops::NN::Conv::Conv3DTransposeV2PolyphaseTiling>);
    EXPECT_EQ(templates.at(96),
              &Ops::NN::Optiling::TILING_CLASS<Ops::NN::Conv::Conv3DTransposeV2SmallKernelTiling>);
    EXPECT_EQ(templates.at(97),
              &Ops::NN::Optiling::TILING_CLASS<Ops::NN::Conv::Conv3DTransposeV2KernelSplitFullLoadTiling>);
    EXPECT_EQ(templates.at(98),
              &Ops::NN::Optiling::TILING_CLASS<Ops::NN::Conv::Conv3DTransposeV2KernelSplitTiling>);
    EXPECT_EQ(templates.at(99),
              &Ops::NN::Optiling::TILING_CLASS<Ops::NN::Conv::Conv3DTransposeV2SmallShapeTiling>);
    EXPECT_EQ(templates.at(100),
              &Ops::NN::Optiling::TILING_CLASS<Ops::NN::Conv::Conv3DTransposeV2FullLoadTiling>);
    EXPECT_EQ(templates.at(101),
              &Ops::NN::Optiling::TILING_CLASS<Ops::NN::Conv::Conv3DTransposeV2InnerProductTiling>);
    EXPECT_EQ(templates.at(102),
              &Ops::NN::Optiling::TILING_CLASS<Ops::NN::Conv::Conv3DTransposeV2TilingArch35>);
}

TEST_F(Conv3DTransposeV2TilingRunTime3, production_embedded_host_routes_match_frozen_oracle)
{
    const EmbeddedHostTilingOracle cases[] = {
        {"p9_dense_bias_direct_nz", {1, 192, 1, 1, 19683}, {1, 384, 1, 1, 6560},
        {384, 192, 1, 1, 6}, {192}, {1, 192, 1, 1, 19683}, 1, 3, 94,
         184549380ULL, 16777216U, 0U, 0U, 0U, 0U, 0U, 0U, 0U,
         Conv3DPolyphaseContract::kBranchDenseNzIngress, Conv3DPolyphaseContract::kPostBias,
         Conv3DPolyphaseContract::kAllPhaseB1,
         Conv3DPolyphaseContract::kBankLocalEpilogueLayoutVersion},
        {"p15_case2_depthwise_no_bias", {1, 768, 1, 1, 630}, {1, 768, 1, 1, 310},
         {768, 1, 1, 1, 12}, {}, {1, 768, 1, 1, 630}, 768, 2, 94,
         184549380ULL, 16777216U, 32U, 48U, 160U, 96U, 16U, 320U,
         0xef901a7bcb9cf07fULL, 1U, 0U},
        {"one_dim_group_no_bias", {1, 32, 1, 1, 34010}, {1, 32, 1, 1, 17000},
        {32, 16, 1, 1, 12}, {}, {1, 32, 1, 1, 34010}, 2, 2, 101,
         184549378ULL, 16777216U, 32U, 1U, 160U, 192U, 16U, 2240U,
         0x8c2caaf1ecbc0015ULL, 0U, 0U},
    };
    EmbeddedHostTilingConfig denseContract;
    denseContract.contractOnly = true;
    TestEmbeddedHostTiling(cases[0], denseContract);
    TestEmbeddedHostTiling(cases[1]);
    TestEmbeddedHostTiling(cases[2]);
}

TEST_F(Conv3DTransposeV2TilingRunTime3, production_polyphase_no_bias_matrix_and_bias_only_fallback)
{
    EmbeddedHostTilingConfig serializedContract;
    serializedContract.contractOnly = true;
    for (int64_t stride = 2; stride <= 5; ++stride) {
        SCOPED_TRACE("stride=" + std::to_string(stride));
        auto oracle = MakeDepthwisePolyphaseOracle(1, stride, false);
        oracle.residencyMode = Conv3DPolyphaseContract::kAllPhaseB1;
        TestEmbeddedHostTiling(oracle, serializedContract);
    }
    for (int64_t batch = 1; batch <= 4; ++batch) {
        SCOPED_TRACE("batch=" + std::to_string(batch));
        auto oracle = MakeDepthwisePolyphaseOracle(batch, 2, false);
        oracle.residencyMode = Conv3DPolyphaseContract::kAllPhaseB1;
        TestEmbeddedHostTiling(oracle, serializedContract);
    }

    auto biasOnly = MakeDepthwisePolyphaseOracle(1, 2, true);
    EmbeddedHostTilingConfig fallback;
    fallback.routeOnly = true;
    TestEmbeddedHostTiling(biasOnly, fallback);

    auto onePhase = MakeDepthwisePolyphaseOracle(1, 2, false);
    onePhase.residencyMode = Conv3DPolyphaseContract::kOnePhaseB1;
    EmbeddedHostTilingConfig constrainedL1 = serializedContract;
    constrainedL1.l1Bytes = 2592U;
    TestEmbeddedHostTiling(onePhase, constrainedL1);
}

TEST_F(Conv3DTransposeV2TilingRunTime3, production_one_dim_negative_routes_have_stable_owner)
{
    const EmbeddedHostTilingOracle dense = {
        "one_dim_fp16_bias", {1, 32, 1, 1, 102}, {1, 64, 1, 1, 100},
        {64, 32, 1, 1, 3}, {32}, {1, 32, 1, 1, 102}, 1, 1, 99, 16777217ULL,
        0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U};
    EmbeddedHostTilingConfig fp16Bias;
    fp16Bias.ioDtype = ge::DT_FLOAT16;
    fp16Bias.routeOnly = true;
    TestEmbeddedHostTiling(dense, fp16Bias);

    const EmbeddedHostTilingOracle wrongFormat = {
        "one_dim_wrong_storage_format", {1, 32, 1, 1, 34010}, {1, 1, 1, 17000, 32},
        {32, 1, 1, 12, 16}, {}, {1, 1, 1, 34010, 32}, 2, 2, 101, 117440514ULL,
        0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U};
    EmbeddedHostTilingConfig ndhwcGroup;
    ndhwcGroup.xStorageFormat = ge::FORMAT_NDHWC;
    ndhwcGroup.filterStorageFormat = ge::FORMAT_NDHWC;
    ndhwcGroup.yStorageFormat = ge::FORMAT_NDHWC;
    ndhwcGroup.xOriginShape = {1, 32, 1, 1, 17000};
    ndhwcGroup.filterOriginShape = {32, 16, 1, 1, 12};
    ndhwcGroup.yOriginShape = {1, 32, 1, 1, 34010};
    ndhwcGroup.routeOnly = true;
    TestEmbeddedHostTiling(wrongFormat, ndhwcGroup);

    auto missingBt = dense;
    missingBt.caseName = "one_dim_missing_bt";
    EmbeddedHostTilingConfig noBt;
    noBt.clearBt = true;
    noBt.routeOnly = true;
    TestEmbeddedHostTiling(missingBt, noBt);
}

TEST_F(Conv3DTransposeV2TilingRunTime3, polyphase_contract_mutations_fail_closed)
{
    uint64_t workspaceBytes = 17U;
    EXPECT_TRUE(Ops::NN::Conv::TryNormalizeSystemWorkspaceBytes(0U, workspaceBytes));
    EXPECT_EQ(workspaceBytes, 0U);
    EXPECT_TRUE(Ops::NN::Conv::TryNormalizeSystemWorkspaceBytes(4096U, workspaceBytes));
    EXPECT_EQ(workspaceBytes, 4096U);
    workspaceBytes = 23U;
    EXPECT_FALSE(Ops::NN::Conv::TryNormalizeSystemWorkspaceBytes(
        std::numeric_limits<uint32_t>::max(), workspaceBytes));
    EXPECT_EQ(workspaceBytes, 23U);
    uint64_t totalWorkspaceBytes = 0U;
    EXPECT_TRUE(ge::AddOverflow(std::numeric_limits<uint64_t>::max(), 1U, totalWorkspaceBytes));

    uint64_t value = 0U;
    EXPECT_TRUE(Conv3DDxSafeMath::TryAddU64(3U, 4U, value));
    EXPECT_EQ(value, 7U);
    EXPECT_TRUE(Conv3DDxSafeMath::TryAddU64(0U, Conv3DDxSafeMath::kUint64Max, value));
    EXPECT_EQ(value, Conv3DDxSafeMath::kUint64Max);
    EXPECT_FALSE(Conv3DDxSafeMath::TryAddU64(Conv3DDxSafeMath::kUint64Max, 1U, value));
    EXPECT_FALSE(Conv3DDxSafeMath::TrySubU64(0U, 1U, value));
    EXPECT_TRUE(Conv3DDxSafeMath::TryMulU64(0U, Conv3DDxSafeMath::kUint64Max, value));
    EXPECT_EQ(value, 0U);
    constexpr uint64_t kUint32Max = (static_cast<uint64_t>(1U) << 32U) - 1U;
    EXPECT_TRUE(Conv3DDxSafeMath::TryMulU64(kUint32Max, kUint32Max, value));
    EXPECT_EQ(value, kUint32Max * kUint32Max);
    EXPECT_FALSE(Conv3DDxSafeMath::TryMulU64(Conv3DDxSafeMath::kUint64Max, 2U, value));
    EXPECT_TRUE(Conv3DDxSafeMath::TryCeilAlignU64(0U, 16U, value));
    EXPECT_EQ(value, 0U);
    EXPECT_TRUE(Conv3DDxSafeMath::TryCeilAlignU64(Conv3DDxSafeMath::kUint64Max, 1U, value));
    EXPECT_EQ(value, Conv3DDxSafeMath::kUint64Max);
    EXPECT_FALSE(Conv3DDxSafeMath::TryCeilAlignU64(Conv3DDxSafeMath::kUint64Max, 2U, value));
    EXPECT_FALSE(Conv3DDxSafeMath::TryCeilAlignU64(16U, 0U, value));
    EXPECT_TRUE(Conv3DPolyphaseContract::IsSupportedBranch(
        Conv3DPolyphaseContract::kBranchS2Preserve));
    EXPECT_FALSE(Conv3DPolyphaseContract::IsSupportedBranch(
        Conv3DPolyphaseContract::kBranchGroupRetile));
    EXPECT_FALSE(Conv3DPolyphaseContract::IsSupportedBranch(
        Conv3DPolyphaseContract::kBranchDenseNzReuse));
    EXPECT_TRUE(Conv3DPolyphaseContract::IsSupportedBranch(
        Conv3DPolyphaseContract::kBranchDenseNzIngress));
    EXPECT_TRUE(Conv3DPolyphaseContract::IsNoBiasLaunch(
        true, Conv3DPolyphaseContract::kAbiVersion,
        Conv3DPolyphaseContract::kBranchS2Preserve, 0U, 0U));
    EXPECT_FALSE(Conv3DPolyphaseContract::IsNoBiasLaunch(
        false, Conv3DPolyphaseContract::kAbiVersion,
        Conv3DPolyphaseContract::kBranchS2Preserve, 0U, 0U));
    EXPECT_FALSE(Conv3DPolyphaseContract::IsNoBiasLaunch(
        true, Conv3DPolyphaseContract::kAbiVersion,
        Conv3DPolyphaseContract::kBranchGroupRetile, 0U, 0U));
    EXPECT_FALSE(Conv3DPolyphaseContract::IsNoBiasLaunch(
        true, Conv3DPolyphaseContract::kAbiVersion,
        Conv3DPolyphaseContract::kBranchDenseNzReuse, 0U, 0U));
    EXPECT_FALSE(Conv3DPolyphaseContract::IsNoBiasLaunch(
        true, Conv3DPolyphaseContract::kAbiVersion,
        Conv3DPolyphaseContract::kBranchDenseNzIngress, 0U, 0U));
    EXPECT_FALSE(Conv3DPolyphaseContract::IsNoBiasLaunch(
        true, Conv3DPolyphaseContract::kAbiVersion,
        Conv3DPolyphaseContract::kBranchS2Preserve, Conv3DPolyphaseContract::kPostBias, 0U));
    EXPECT_FALSE(Conv3DPolyphaseContract::IsNoBiasLaunch(
        true, Conv3DPolyphaseContract::kAbiVersion,
        Conv3DPolyphaseContract::kBranchS2Preserve, 0U, 1U));
    EXPECT_TRUE(Conv3DPolyphaseContract::IsSupportedLaunch(
        false, Conv3DPolyphaseContract::kAbiVersion,
        Conv3DPolyphaseContract::kBranchDenseNzIngress, Conv3DPolyphaseContract::kPostBias,
        1U, Conv3DPolyphaseContract::kBankLocalEpilogueLayoutVersion));
    EXPECT_FALSE(Conv3DPolyphaseContract::IsSupportedLaunch(
        false, Conv3DPolyphaseContract::kAbiVersion,
        Conv3DPolyphaseContract::kBranchDenseNzIngress, Conv3DPolyphaseContract::kPostBias,
        1U, Conv3DPolyphaseContract::kNoBiasLayoutVersion));
    Conv3DPolyphaseContract::PolyphaseCapacitySnapshot capacity{
        524288U, 65536U, 65536U, 262144U, 245760U, 32U, 256U};
    Conv3DPolyphaseContract::PolyphaseLayoutInput layoutInput{
        Conv3DPolyphaseContract::kBranchDenseNzIngress, 3U, 2U, 384U,
        16U, 32U, 16U, Conv3DPolyphaseContract::kAllPhaseB1};
    Conv3DPolyphaseContract::PolyphaseMemoryLayout memoryLayout;
    EXPECT_TRUE(Conv3DPolyphaseContract::TryDeriveMemoryLayout(
        layoutInput, capacity, memoryLayout));
    layoutInput.baseK = 16U;
    EXPECT_FALSE(Conv3DPolyphaseContract::TryDeriveMemoryLayout(
        layoutInput, capacity, memoryLayout));
    EXPECT_FALSE(Conv3DPolyphaseContract::TryGetWorkItems(
        Conv3DPolyphaseContract::kUint64Max, 2U, 2U, value));
    EXPECT_FALSE(Conv3DPolyphaseContract::TryKSegmentTail(64U, 32U, 0U, value));
    EXPECT_FALSE(Conv3DPolyphaseContract::TryKSegmentTail(64U, 32U, 3U, value));
    EXPECT_FALSE(Conv3DPolyphaseContract::TryGatherIndex(
        Conv3DPolyphaseContract::kUint64Max, 2U, 1U, value));

    Conv3DPolyphaseContract::WorkCoord coord;
    EXPECT_FALSE(Conv3DPolyphaseContract::TryDecodeWork(0U, 1U, 0U, 1U, coord));
    EXPECT_FALSE(Conv3DPolyphaseContract::TryDecodeWork(6U, 1U, 2U, 3U, coord));
    EXPECT_TRUE(Conv3DPolyphaseContract::TryDecodeWork(5U, 1U, 2U, 3U, coord));
    EXPECT_EQ(coord.batch, 0U);
    EXPECT_EQ(coord.n, 1U);
    EXPECT_EQ(coord.m, 2U);
    EXPECT_FALSE(Conv3DPolyphaseContract::TryGetRounds(6U, 0U, 0U, value));
    EXPECT_FALSE(Conv3DPolyphaseContract::TryGetRounds(6U, 7U, 0U, value));
    EXPECT_FALSE(Conv3DPolyphaseContract::TryGetRounds(6U, 2U, 2U, value));

    constexpr uint64_t kInt32Max = (static_cast<uint64_t>(1U) << 31U) - 1U;
    int64_t windowStart = 0;
    int64_t windowEnd = 0;
    EXPECT_TRUE(Conv3DPolyphaseContract::TrySignedWindow(
        kInt32Max - 1U, 0U, 1U, windowStart, windowEnd));
    EXPECT_EQ(windowStart, static_cast<int64_t>(kInt32Max - 1U));
    EXPECT_EQ(windowEnd, static_cast<int64_t>(kInt32Max - 1U));
    EXPECT_TRUE(Conv3DPolyphaseContract::TrySignedWindow(
        kInt32Max, 0U, 1U, windowStart, windowEnd));
    EXPECT_EQ(windowStart, static_cast<int64_t>(kInt32Max));
    EXPECT_TRUE(Conv3DPolyphaseContract::TrySignedWindow(
        kInt32Max + 1U, 2U, 65535U, windowStart, windowEnd));
    EXPECT_EQ(windowStart, static_cast<int64_t>(kInt32Max - 1U));
    EXPECT_EQ(windowEnd, static_cast<int64_t>(kInt32Max + 65533U));
    EXPECT_FALSE(Conv3DPolyphaseContract::TrySignedWindow(
        Conv3DPolyphaseContract::kInt64Max, 0U, 2U, windowStart, windowEnd));

    Conv3DPolyphaseContract::PolyphaseGmAccessProof gmAccess;
    ASSERT_TRUE(Conv3DPolyphaseContract::TryProvePolyphaseGmAccess(
        2U, 3U, 4U, 1U, 5U, 9U, 4U, 2U, 2U, 2U, gmAccess));
    EXPECT_EQ(gmAccess.x.batchStrideElements, 15U);
    EXPECT_EQ(gmAccess.x.elementCount, 30U);
    EXPECT_EQ(gmAccess.x.maxElementOffset, 29U);
    EXPECT_EQ(gmAccess.x.lastByteOffset, 59U);
    EXPECT_EQ(gmAccess.filter.maxElementOffset, 47U);
    EXPECT_EQ(gmAccess.y.maxElementOffset, 71U);
    ASSERT_TRUE(Conv3DPolyphaseContract::TryNcdhwElementRange(
        1U, 2U, 3U, 1U, 2U, 2U, 3U, 5U, gmAccess.x.batchStrideElements,
        gmAccess.x.elementCount, value));
    EXPECT_EQ(value, 28U);
    EXPECT_FALSE(Conv3DPolyphaseContract::TryNcdhwElementRange(
        1U, 2U, 3U, 1U, 3U, 2U, 3U, 5U, gmAccess.x.batchStrideElements,
        gmAccess.x.elementCount, value));

    // Device ValidateContract 首先调用同一证明，交叉溢出必须在同步前拒绝。
    EXPECT_FALSE(Conv3DPolyphaseContract::TryProvePolyphaseGmAccess(
        Conv3DPolyphaseContract::kUint32Max, 16U, 16U, 1U, 2147483646U,
        4294967294U, 4U, 2U, 2U, 2U, gmAccess));
    EXPECT_FALSE(Conv3DPolyphaseContract::TryProvePolyphaseGmAccess(
        Conv3DPolyphaseContract::kUint32Max, 1U, 16U, 1U, 1U,
        Conv3DPolyphaseContract::kUint32Max - 1U, 4U, 2U, 2U, 2U,
        gmAccess));
    EXPECT_FALSE(Conv3DPolyphaseContract::TryProvePolyphaseGmAccess(
        Conv3DPolyphaseContract::kUint32Max, 16U, 1U, 1U,
        Conv3DPolyphaseContract::kUint32Max - 1U, 1U, 4U, 2U, 2U, 2U,
        gmAccess));
    ASSERT_TRUE(Conv3DPolyphaseContract::TryProvePolyphaseGmAccess(
        1U, 384U, 192U, 1U, 2280U, 6843U, 6U, 2U, 2U, 2U, true, 4U,
        gmAccess));
    EXPECT_EQ(gmAccess.bias.elementCount, 192U);
    EXPECT_EQ(gmAccess.bias.lastByteOffset, 767U);
    Conv3DPolyphaseContract::TensorAccessProof tensorAccess;
    EXPECT_TRUE(Conv3DPolyphaseContract::TryProveNcdhwTensorAccess(
        Conv3DPolyphaseContract::kUint32Max, 1U, Conv3DPolyphaseContract::kUint32Max,
        1U, tensorAccess));
    EXPECT_FALSE(Conv3DPolyphaseContract::TryProveNcdhwTensorAccess(
        Conv3DPolyphaseContract::kUint32Max, 1U, Conv3DPolyphaseContract::kUint32Max,
        2U, tensorAccess));
}

TEST_F(Conv3DTransposeV2TilingRunTime3, one_dim_pure_builder_is_byte_deterministic)
{
    const auto input = MakeLegacyOneDimInput();
    const auto platform = MakeOneDimPlatform();

    Ops::NN::Conv::InnerProductOneDimPlan first{};
    Ops::NN::Conv::InnerProductOneDimPlan second{};
    ASSERT_TRUE(Ops::NN::Conv::TryBuildOneDimPlan(input, platform, first));
    ASSERT_TRUE(Ops::NN::Conv::TryBuildOneDimPlan(input, platform, second));
    EXPECT_EQ(std::memcmp(&first, &second, sizeof(first)), 0);
}

TEST_F(Conv3DTransposeV2TilingRunTime3, one_dim_rowc_selector_and_local_window_are_exact)
{
    using namespace Conv3DInnerProductWTileContract;
    EXPECT_TRUE(IsOneDimSelectorTuple(kOneDimLoadB2, kOneDimKernelSplit, kOneDimGroupMode,
                                      kOneDimIsBasic, kOneDimLoadB1));
    EXPECT_EQ(NormalizeRowCLoadB1(kOneDimLoadB2, kOneDimKernelSplit, kOneDimGroupMode,
                                  kOneDimIsBasic, kOneDimLoadB1),
              kOneDimRowCLoadB1);
    EXPECT_EQ(NormalizeRowCLoadB1(kOneDimLoadB2, kOneDimKernelSplit, kOneDimGroupMode,
                                  kOneDimIsBasic, kOneDimRowCLoadB1),
              kOneDimRowCLoadB1);
    EXPECT_EQ(NormalizeRowCLoadB1(kOneDimLoadB2, kOneDimKernelSplit, 1U,
                                  kOneDimIsBasic, kOneDimLoadB1),
              kOneDimLoadB1);

    OneDimRowCA1Window window;
    ASSERT_TRUE(DeriveOneDimRowCA1Window(0U, 4U, 5U, 2U, 2, 9U, 3U, window));
    EXPECT_EQ(window.planeStart, -2);
    EXPECT_EQ(window.localWidth, 6U);
    EXPECT_EQ(window.sourceStart, 0U);
    EXPECT_EQ(window.sourceCount, 2U);
    EXPECT_EQ(window.destinationStart, 2U);

    ASSERT_TRUE(DeriveOneDimRowCA1Window(4U, 4U, 5U, 2U, 2, 9U, 3U, window));
    EXPECT_EQ(window.planeStart, 2);
    EXPECT_EQ(window.sourceStart, 1U);
    EXPECT_EQ(window.sourceCount, 3U);
    EXPECT_EQ(window.destinationStart, 0U);

    ASSERT_TRUE(DeriveOneDimRowCA1Window(8U, 4U, 5U, 2U, 2, 9U, 3U, window));
    EXPECT_EQ(window.planeStart, 6);
    EXPECT_EQ(window.sourceStart, 3U);
    EXPECT_EQ(window.sourceCount, 2U);
    EXPECT_EQ(window.destinationStart, 0U);
}

TEST_F(Conv3DTransposeV2TilingRunTime3, one_dim_rowc_local_window_fits_when_full_row_exceeds_l1)
{
    using namespace Conv3DInnerProductWTileContract;
    const auto input = MakeLegacyOneDimInput();
    const auto platform = MakeOneDimPlatform();
    Ops::NN::Conv::InnerProductOneDimPlan plan;
    ASSERT_TRUE(Ops::NN::Conv::TryBuildOneDimPlan(input, platform, plan));

    OneDimRowCResourceFields fields;
    fields.singleCoreM = plan.singleCoreM;
    fields.singleCoreCin = plan.baseN;
    fields.baseM = plan.baseM;
    fields.baseN = plan.baseN;
    fields.baseK = plan.baseK;
    fields.effectiveKernelWidth = static_cast<uint64_t>(input.runInfo.kernel_w);
    ASSERT_TRUE(Conv3DDxSafeMath::TryCeilAlignU64(
        static_cast<uint64_t>(input.runInfo.dedy_cout_g), static_cast<uint64_t>(input.blockElements),
        fields.a1Channels));
    fields.aElementBytes = input.l0AElementBytes;
    fields.bElementBytes = input.l0BElementBytes;
    fields.biasElementBytes = 4U;
    fields.l0cElementBytes = 4U;
    fields.al1Pbuffer = plan.a1Pbuffer;
    fields.bl1Pbuffer = 1U;
    fields.cl0Pbuffer = 1U;

    OneDimRowCResourceUsage localUsage;
    ASSERT_TRUE(DeriveOneDimRowCResourceUsage(fields, localUsage));
    EXPECT_EQ(localUsage.localA1Width,
              plan.singleCoreM + static_cast<uint64_t>(input.runInfo.kernel_w) - 1U);
    EXPECT_LT(localUsage.localA1Width,
              static_cast<uint64_t>(input.runInfo.dedx_w) + input.runInfo.kernel_w - 1U);
    EXPECT_LE(localUsage.l1Bytes, platform.l1Bytes);

    ASSERT_TRUE(Conv3DDxSafeMath::TryCeilAlignU64(
        static_cast<uint64_t>(input.runInfo.dedx_w), kCubeBlock, fields.singleCoreM));
    OneDimRowCResourceUsage fullRowUsage;
    ASSERT_TRUE(DeriveOneDimRowCResourceUsage(fields, fullRowUsage));
    EXPECT_GT(fullRowUsage.l1Bytes, platform.l1Bytes);
}

TEST_F(Conv3DTransposeV2TilingRunTime3, one_dim_defer_matches_canonical_builder_matrix)
{
    const auto legacy = MakeLegacyOneDimInput();
    const auto dense = MakeDenseOneDimInput();
    const auto platform = MakeOneDimPlatform();
    ExpectOneDimDeferMatchesBuilder("legacy", legacy, platform, true);
    ExpectOneDimDeferMatchesBuilder("dense", dense, platform, true);

    auto inputMutation = dense;
    inputMutation.xDtype = ge::DT_FLOAT16;
    inputMutation.filterDtype = ge::DT_FLOAT16;
    inputMutation.yDtype = ge::DT_FLOAT16;
    ExpectOneDimDeferMatchesBuilder("fp16_bias", inputMutation, platform, false);

    inputMutation = dense;
    inputMutation.biasDtype = ge::DT_BF16;
    ExpectOneDimDeferMatchesBuilder("bias_dtype", inputMutation, platform, false);

    inputMutation = legacy;
    inputMutation.xOriginFormat = ge::FORMAT_NDHWC;
    ExpectOneDimDeferMatchesBuilder("origin_format", inputMutation, platform, false);

    inputMutation = legacy;
    ++inputMutation.xStorageShape.dims[4];
    ExpectOneDimDeferMatchesBuilder("storage_shape", inputMutation, platform, false);

    inputMutation = legacy;
    inputMutation.runInfo.real_g = 1;
    ExpectOneDimDeferMatchesBuilder("group", inputMutation, platform, false);

    auto platformMutation = platform;
    platformMutation.npuArch = NpuArch::DAV_2201;
    ExpectOneDimDeferMatchesBuilder("arch", legacy, platformMutation, false);

    platformMutation = platform;
    platformMutation.aicNum = platform.compileAicNum - 1U;
    ExpectOneDimDeferMatchesBuilder("aic", legacy, platformMutation, false);

    platformMutation = platform;
    platformMutation.l1Bytes = 0U;
    ExpectOneDimDeferMatchesBuilder("l1", legacy, platformMutation, false);

    platformMutation = platform;
    platformMutation.ubBytes = 0U;
    platformMutation.btBytes = 0U;
    platformMutation.vectorRegBytes = 0U;
    platformMutation.workspaceBytes = 0U;
    ExpectOneDimDeferMatchesBuilder("legacy_unused_resources", legacy, platformMutation, true);

    platformMutation = platform;
    platformMutation.btBytes = 0U;
    ExpectOneDimDeferMatchesBuilder("dense_bt", dense, platformMutation, false);

    platformMutation = platform;
    platformMutation.ubBytes = 0U;
    platformMutation.vectorRegBytes = 0U;
    platformMutation.workspaceBytes = 0U;
    ExpectOneDimDeferMatchesBuilder("dense_unused_resources", dense, platformMutation, true);
}

TEST_F(Conv3DTransposeV2TilingRunTime3, polyphase_monotonic_bound_matches_exhaustive_solver)
{
    struct Case {
        bool dense;
        int64_t batch;
        uint32_t aicNum;
        bool expected;
    };
    const Case cases[] = {
        {true, 1, 32U, true}, {true, 2, 24U, true},
        {false, 1, 24U, true}, {false, 2, 32U, true},
    };
    for (const auto& testCase : cases) {
        SCOPED_TRACE(testCase.dense ? "dense" : "depthwise");
        const auto input = MakePolyphaseInput(testCase.dense, testCase.batch);
        const auto platform = MakePolyphasePlatform(testCase.aicNum);
        Ops::NN::Conv::PolyphasePlan bounded{};
        Ops::NN::Conv::PolyphasePlan exhaustive{};
        Ops::NN::Conv::PolyphaseSearchStats boundedStats{};
        Ops::NN::Conv::PolyphaseSearchStats exhaustiveStats{};
        const bool boundedBuilt = Ops::NN::Conv::TryBuildPolyphasePlan(
            input, platform, bounded, &boundedStats);
        const bool exhaustiveBuilt = Ops::NN::Conv::TryBuildPolyphasePlanExhaustive(
            input, platform, exhaustive, &exhaustiveStats);
        EXPECT_EQ(boundedBuilt, testCase.expected);
        EXPECT_EQ(exhaustiveBuilt, testCase.expected);
        EXPECT_EQ(std::memcmp(&bounded, &exhaustive, sizeof(bounded)), 0);
        if (!testCase.expected) {
            continue;
        }
        EXPECT_LE(boundedStats.monotonicProbes, boundedStats.monotonicProbeLimit);
        EXPECT_LE(boundedStats.linearCandidates, boundedStats.linearCandidateLimit);
        EXPECT_LE(boundedStats.linearCandidates, exhaustiveStats.linearCandidates);
        EXPECT_GT(boundedStats.residencyCandidates[0], 0U);
        if (testCase.dense) {
            EXPECT_EQ(boundedStats.residencyCandidates[1], 0U);
        } else {
            EXPECT_GT(boundedStats.residencyCandidates[1], 0U);
        }
        EXPECT_LE(bounded.coreNum, testCase.aicNum);
    }
}

TEST_F(Conv3DTransposeV2TilingRunTime3, polyphase_extreme_j_has_deterministic_search_bound)
{
    auto input = MakePolyphaseInput(false, 1);
    input.runInfo.groups = 16;
    input.runInfo.dedy_cout = 16;
    input.runInfo.dedx_cin = 16;
    input.runInfo.dedy_w = std::numeric_limits<int32_t>::max() - 1;
    input.runInfo.kernel_w = 4;
    input.runInfo.stride_w = 2;
    auto platform = MakePolyphasePlatform(32U);
    platform.l1Bytes = static_cast<uint64_t>(1U) << 40U;
    platform.ubBytes = static_cast<uint64_t>(1U) << 40U;
    platform.l0ABytes = 1U << 20U;
    platform.l0BBytes = 1U << 20U;
    platform.l0CBytes = 1U << 20U;

    Ops::NN::Conv::PolyphasePlan plan{};
    Ops::NN::Conv::PolyphasePlan repeatedPlan{};
    Ops::NN::Conv::PolyphaseSearchStats stats{};
    Ops::NN::Conv::PolyphaseSearchStats repeatedStats{};
    const bool built = Ops::NN::Conv::TryBuildPolyphasePlan(input, platform, plan, &stats);
    const bool repeatedBuilt = Ops::NN::Conv::TryBuildPolyphasePlan(
        input, platform, repeatedPlan, &repeatedStats);
    EXPECT_EQ(built, repeatedBuilt);
    EXPECT_EQ(std::memcmp(&plan, &repeatedPlan, sizeof(plan)), 0);
    EXPECT_EQ(std::memcmp(&stats, &repeatedStats, sizeof(stats)), 0);
    EXPECT_GT(stats.candidateGroups, 0U);
    EXPECT_GT(stats.monotonicProbes, 0U);
    EXPECT_LE(stats.monotonicProbes, stats.monotonicProbeLimit);
    EXPECT_LE(stats.linearCandidates, stats.linearCandidateLimit);
    EXPECT_LE(stats.linearCandidateLimit,
              stats.candidateGroups * Conv3DPolyphaseContract::kMaxStripeCandidates);
    EXPECT_GT(stats.residencyCandidates[0], 0U);
    EXPECT_GT(stats.residencyCandidates[1], 0U);
}

Conv3DTransposeV2TilingTestParam cases_params_950_case[] = {
    {"conv3d_transpose_1",
     "3510",
     "3510",
     "int64",
     {1, 2, 1, 4, 4},
     {1, 2, 1, 4, 4},
     {1, 2, 1, 4, 4},
     {2, 2, 5, 2, 2},
     {2, 2, 5, 2, 2},
     {1, 2, 5, 5, 5},
     {1, 2, 5, 5, 5},
     ge::FORMAT_ND,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     {1, 1, 1, 1, 1},
     {0, 0, 0, 0, 0, 0},
     {1, 1, 1, 1, 1},
     1,
     "NCDHW",
     {0, 0, 0, 0, 0},
     0,
     "VALID",
     true,
     true,
     5,
     50331648,
     "1 1 1 1 1 1 5 2 2 2 2 2 1 16 4 4 1 0 0 1 0 0 0 1 2 2 2 2 1 1 1 1 1 4 4 5 5 5 5 2 2 1 1 1 1 1 0 0 0 0 0 0 4 1 1 1 "
     "1 1 1 1 1 2 16 1 32 16 16 1 1 5 1 30 0 0 0 0 0 0 0 0 0 2 2 4 4 20 4 0 "},
    {"conv3d_transpose_2_group",
     "Ascend910_95",
     "3510",
     "int64",
     {1, 16, 1, 4, 4},
     {1, 16, 1, 4, 4},
     {1, 16, 1, 4, 4},
     {16, 1, 5, 2, 2},
     {16, 1, 5, 2, 2},
     {1, 16, 5, 5, 5},
     {1, 16, 5, 5, 5},
     ge::FORMAT_ND,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     {1, 1, 1, 1, 1},
     {0, 0, 0, 0, 0, 0},
     {1, 1, 1, 1, 1},
     16,
     "NCDHW",
     {0, 0, 0, 0, 0},
     0,
     "VALID",
     true,
     true,
     5,
     16842754,
     "1 1 1 1 1 1 5 2 2 2 2 2 1 16 4 4 16 0 0 1 0 0 0 1 16 16 16 16 1 1 1 1 1 4 4 5 5 5 5 2 2 1 16 1 1 1 0 0 0 0 0 0 4 "
     "1 1 1 1 1 1 1 1 16 16 1 32 64 16 1 1 5 1 30 0 0 0 0 0 0 0 0 0 2 2 4 4 20 4 0 "},
    {"conv3d_transpose_3_general_group",
     "Ascend910_95",
     "3510",
     "int64",
     {1, 64, 1, 4, 4},
     {1, 64, 1, 4, 4},
     {1, 64, 1, 4, 4},
     {64, 4, 5, 2, 2},
     {64, 4, 5, 2, 2},
     {1, 64, 5, 5, 5},
     {1, 64, 5, 5, 5},
     ge::FORMAT_ND,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     {1, 1, 1, 1, 1},
     {0, 0, 0, 0, 0, 0},
     {1, 1, 1, 1, 1},
     16,
     "NCDHW",
     {0, 0, 0, 0, 0},
     0,
     "VALID",
     true,
     true,
     20,
     16842754,
     "1 1 1 1 1 1 20 2 2 2 2 2 1 16 4 4 4 0 0 1 0 0 0 1 64 64 16 16 4 4 1 1 1 4 4 5 5 5 5 2 2 4 16 1 1 1 0 0 0 0 0 0 4 "
     "1 1 1 1 1 1 1 1 16 16 1 32 64 16 1 1 5 1 30 0 0 0 0 0 0 0 0 0 2 2 4 4 20 4 0 "},
    {"conv3d_transpose_4_general_group1_ncdhw_dhwcn",
     "3510",
     "3510",
     "int64",
     {1, 2, 1, 4, 4},
     {1, 2, 1, 4, 4},
     {1, 2, 1, 4, 4},
     {5, 2, 2, 2, 2},
     {5, 2, 2, 2, 2},
     {1, 2, 5, 5, 5},
     {1, 2, 5, 5, 5},
     ge::FORMAT_ND,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_DHWCN,
     ge::FORMAT_DHWCN,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     {1, 1, 1, 1, 1},
     {0, 0, 0, 0, 0, 0},
     {1, 1, 1, 1, 1},
     1,
     "NCDHW",
     {0, 0, 0, 0, 0},
     0,
     "VALID",
     true,
     true,
     5,
     16777218,
     "1 1 1 1 1 1 5 2 2 2 2 2 1 16 4 4 1 0 0 1 0 0 0 1 2 2 2 2 1 1 1 1 1 4 4 5 5 5 5 2 2 1 1 1 1 1 0 0 0 0 0 0 4 1 1 1 "
     "1 1 1 1 1 2 16 1 32 64 16 1 1 5 1 30 0 0 0 0 0 0 0 0 0 2 2 4 4 20 4 0 "},
    {"conv3d_transpose_5_general_group1_ndhwc_dhwcn",
     "3510",
     "3510",
     "int64",
     {1, 1, 4, 4, 2},
     {1, 1, 4, 4, 2},
     {1, 1, 4, 4, 2},
     {5, 2, 2, 2, 2},
     {5, 2, 2, 2, 2},
     {1, 5, 5, 5, 2},
     {1, 5, 5, 5, 2},
     ge::FORMAT_ND,
     ge::FORMAT_NDHWC,
     ge::FORMAT_NDHWC,
     ge::FORMAT_DHWCN,
     ge::FORMAT_DHWCN,
     ge::FORMAT_NDHWC,
     ge::FORMAT_NDHWC,
     {1, 1, 1, 1, 1},
     {0, 0, 0, 0, 0, 0},
     {1, 1, 1, 1, 1},
     1,
     "NCDHW",
     {0, 0, 0, 0, 0},
     0,
     "VALID",
     true,
     true,
     5,
     16777218,
     "1 1 1 1 1 1 5 2 2 2 2 2 1 16 4 4 1 0 0 1 0 0 0 1 2 2 2 2 1 1 1 1 1 4 4 5 5 5 5 2 2 1 1 1 1 1 0 0 0 0 0 0 4 1 1 1 "
     "1 1 1 1 1 2 16 1 32 64 16 1 1 5 1 30 0 0 0 0 0 0 0 0 0 2 2 4 4 20 4 0 "},
    {"conv3d_transpose_split_k_case1",
     "3510",
     "3510",
     "int64",
     {153, 553, 1, 6, 6},
     {153, 553, 1, 6, 6},
     {153, 553, 1, 6, 6},
     {553, 721, 1, 9, 8},
     {553, 721, 1, 9, 8},
     {153, 721, 1, 14, 13},
     {153, 721, 1, 14, 13},
     ge::FORMAT_ND,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     {1, 1, 1, 1, 1},
     {0, 0, 0, 0, 0, 0},
     {1, 1, 1, 1, 1},
     1,
     "NCDHW",
     {0, 0, 0, 0, 0},
     0,
     "",
     true,
     true,
     32,
     16777217,
     "1 1 1 1 1 1 32 2 2 1 2 2 1 16 4 4 1 0 0 1 0 0 0 153 721 553 721 553 35 46 35 46 1 6 6 1 14 13 1 9 8 1 1 1 1 1 0 "
     "0 0 0 0 0 0 8 8 7 7 1 1 1 1 553 112 1 128 96 112 12 12 1 1 128 0 448 105 32256 1 1 0 0 0 9 8 6 6 72 72 0 "},
    {"conv3d_transpose_split_k_case2",
     "3510",
     "3510",
     "int64",
     {1, 120, 1, 5, 123},
     {1, 120, 1, 5, 123},
     {1, 120, 1, 5, 123},
     {120, 35, 1, 99, 98},
     {120, 35, 1, 99, 98},
     {1, 35, 1, 71, 1837},
     {1, 35, 1, 71, 1837},
     ge::FORMAT_ND,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     {1, 1, 1, 15, 15},
     {0, 0, 93, 93, 94, 94},
     {1, 1, 1, 2, 2},
     1,
     "NCDHW",
     {0, 0, 0, 0, 0},
     0,
     "",
     true,
     true,
     32,
     83886081,
     "1 1 1 1 1 1 32 2 2 1 2 2 1 16 4 4 1 0 1 1 0 0 0 1 35 120 35 120 8 3 8 3 1 5 123 1 71 1837 1 99 98 1 1 1 15 15 0 "
     "0 93 93 94 94 0 103 103 100 100 1 2 2 1 120 32 1 1024 16 32 98 98 1 1 1837 0 80 40 7840 1 1 0 0 0 197 195 61 "
     "1831 9702 9702 0 "},
    {"conv3d_transpose_input_size_dtype_unsupported_float16",
     "3510",
     "3510",
     "float16",
     {1, 2, 1, 4, 4},
     {1, 2, 1, 4, 4},
     {1, 2, 1, 4, 4},
     {2, 2, 5, 2, 2},
     {2, 2, 5, 2, 2},
     {1, 2, 5, 5, 5},
     {1, 2, 5, 5, 5},
     ge::FORMAT_ND,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     {1, 1, 1, 1, 1},
     {0, 0, 0, 0, 0, 0},
     {1, 1, 1, 1, 1},
     1,
     "NCDHW",
     {0, 0, 0, 0, 0},
     0,
     "VALID",
     true,
     false,
     5,
     0,
     ""},
    {"conv3d_transpose_output_padding_n_invalid",
     "3510",
     "3510",
     "int64",
     {1, 2, 5, 5, 5},
     {1, 2, 5, 5, 5},
     {1, 2, 5, 5, 5},
     {2, 2, 5, 2, 2},
     {2, 2, 5, 2, 2},
     {1, 2, 9, 9, 9},
     {1, 2, 9, 9, 9},
     ge::FORMAT_ND,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     {1, 1, 2, 2, 2},
     {0, 0, 0, 0, 0, 0},
     {1, 1, 1, 1, 1},
     1,
     "NCDHW",
     {1, 0, 0, 0, 0},
     0,
     "VALID",
     true,
     false,
     5,
     0,
     ""},
    {"conv3d_transpose_output_padding_size_invalid",
     "3510",
     "3510",
     "int64",
     {1, 2, 5, 5, 5},
     {1, 2, 5, 5, 5},
     {1, 2, 5, 5, 5},
     {2, 2, 5, 2, 2},
     {2, 2, 5, 2, 2},
     {1, 2, 9, 9, 9},
     {1, 2, 9, 9, 9},
     ge::FORMAT_ND,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     {1, 1, 2, 2, 2},
     {0, 0, 0, 0, 0, 0},
     {1, 1, 1, 1, 1},
     1,
     "NCDHW",
     {0, 0, 0, 0},
     0,
     "VALID",
     true,
     false,
     5,
     0,
     ""},
};

static void TestMultiThread(const Conv3DTransposeV2TilingTestParam* params, size_t testcase_num, size_t thread_num)
{
    if (thread_num == 0) {
        return;
    }
    std::map<std::string, std::vector<size_t>> config_groups;
    for (size_t i = 0; i < testcase_num; ++i) {
        config_groups[params[i].soc_version + "|" + params[i].short_soc_version].push_back(i);
    }

    for (const auto& kv : config_groups) {
        const auto& indices = kv.second;
        std::vector<std::thread> threads;
        threads.reserve(thread_num);
        for (size_t t = 0; t < thread_num; ++t) {
            threads.emplace_back([&indices, params, t, thread_num]() {
                for (size_t i = t; i < indices.size(); i += thread_num) {
                    TestOneParamCase(params[indices[i]]);
                }
            });
        }
        for (auto& thread : threads) {
            thread.join();
        }
    }
}

TEST_F(Conv3DTransposeV2TilingRunTime3, general_cases_params_multi_thread)
{
    TestMultiThread(cases_params_950_case, sizeof(cases_params_950_case) / sizeof(Conv3DTransposeV2TilingTestParam), 3);
}

TEST_P(Conv3DTransposeV2TilingRunTime3, general_cases) { TestOneParamCase(GetParam()); }

INSTANTIATE_TEST_CASE_P(Conv3DTranpose950_case, Conv3DTransposeV2TilingRunTime3,
                        testing::ValuesIn(cases_params_950_case));

} // namespace
