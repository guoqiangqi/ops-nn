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
#include <limits>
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
#include "kernel_run_context_facker.h"
#include "../../../../../common/op_host/op_tiling/conv_platform_util.h"
#include "conv/conv3d_backprop_input_v2/op_host/op_tiling/arch35/conv3d_backprop_input_v2_small_kernel_tiling.h"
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

// Round-1 contract tests for the FP16-only class-split2/key5 path.  Keep these independent of the
// large golden-string table below: the contract under test is the published key, bit2, and workspace,
// while all rejected candidates must still complete tiling through a legal key4/general template.
struct Cls2HostContractTestParam {
    std::string caseName;
    std::vector<int64_t> xShape = {1, 128, 1, 72, 160};
    std::vector<int64_t> filterShape = {128, 1, 2, 2, 2};
    std::vector<int64_t> yShape = {1, 2, 1, 144, 320};
    ge::DataType xDtype = ge::DT_FLOAT16;
    ge::DataType filterDtype = ge::DT_FLOAT16;
    ge::DataType yDtype = ge::DT_FLOAT16;
    ge::DataType biasDtype = ge::DT_FLOAT;
    ge::Format xFormat = ge::FORMAT_NCDHW;
    ge::Format filterFormat = ge::FORMAT_NDHWC;
    ge::Format yFormat = ge::FORMAT_NCDHW;
    std::vector<int64_t> strides = {1, 1, 1, 2, 2};
    std::vector<int64_t> pads = {0, 0, 0, 0, 0, 0};
    std::vector<int64_t> dilations = {1, 1, 1, 1, 1};
    std::vector<int64_t> outputPadding = {0, 0, 0, 0, 0};
    int64_t groups = 1;
    bool enableHf32 = false;
    bool withBias = false;
    bool expectKey5 = true;
    bool expectKey4DbResident = false;
    bool expectSmallKernelExit = false;
    bool expectLargerTileCapacityReject = false;
    bool expectGroupNormalSmallKernel = false;
    bool expectCls2FullN = false;
    bool expectCls2TaskSlack = false;
    ge::graphStatus expectedTilingStatus = ge::GRAPH_SUCCESS;
    size_t expectedWorkspace = 0;
};

static gert::StorageShape MakeStorageShape(const std::vector<int64_t>& dims)
{
    gert::StorageShape shape;
    for (const auto dim : dims) {
        shape.MutableOriginShape().AppendDim(dim);
        shape.MutableStorageShape().AppendDim(dim);
    }
    return shape;
}

template <typename T>
static T ReadTilingField(const uint8_t* serialized, size_t offset)
{
    return *reinterpret_cast<const T*>(serialized + offset);
}

static uint64_t CalcPreferredL1BytesForTest(const Cls2HostContractTestParam& param, const uint8_t* serialized,
                                            const optiling::Conv3DBackpropInputArch35TilingData& layout,
                                            uint64_t singleCoreM)
{
    const uint64_t c0 = ReadTilingField<uint8_t>(serialized, layout.c0_offset_);
    const uint64_t cin = ReadTilingField<uint32_t>(serialized, layout.cin_offset_);
    const uint64_t cout = ReadTilingField<uint32_t>(serialized, layout.cout_offset_);
    const uint64_t singleCoreCin = ReadTilingField<uint32_t>(serialized, layout.singleCoreCin_offset_);
    const uint64_t hk = ReadTilingField<uint32_t>(serialized, layout.hk_offset_);
    const uint64_t wk = ReadTilingField<uint32_t>(serialized, layout.wk_offset_);
    const uint64_t wi = ReadTilingField<uint32_t>(serialized, layout.wi_offset_);
    const uint64_t ho = ReadTilingField<uint32_t>(serialized, layout.ho_offset_);
    const uint64_t wo = ReadTilingField<uint32_t>(serialized, layout.wo_offset_);
    const uint64_t strideH = ReadTilingField<uint32_t>(serialized, layout.strideH_offset_);
    const uint64_t strideW = ReadTilingField<uint32_t>(serialized, layout.strideW_offset_);
    const uint64_t dilationH = ReadTilingField<uint32_t>(serialized, layout.dilationH_offset_);
    const uint64_t coutAlign = (cout + c0 - 1) / c0 * c0;
    const uint64_t nCnt = (cin + singleCoreCin - 1) / singleCoreCin;
    const uint64_t hoExpand = (ho - 1) * strideH + 1;
    const uint64_t woExpand = (wo - 1) * strideW + 1;
    const uint64_t localHo = std::min((singleCoreM + wi - 1) / wi + (hk - 1) * dilationH, hoExpand);
    const uint64_t a1Bytes = localHo * woExpand * coutAlign * ge::GetSizeByDataType(param.xDtype);
    const uint64_t b1Bytes = hk * wk * coutAlign * singleCoreCin * nCnt * ge::GetSizeByDataType(param.filterDtype);
    const uint64_t biasBytes = param.withBias ?
                                   (singleCoreCin * ge::GetSizeByDataType(param.biasDtype) + 63) / 64 * 64 :
                                   0;
    return 2 * a1Bytes + b1Bytes + biasBytes;
}

static void CheckCls2HostContractCase(const Cls2HostContractTestParam& param)
{
    SCOPED_TRACE(param.caseName);
    gert::StorageShape inputSizeShape = MakeStorageShape(param.yShape);
    gert::StorageShape xShape = MakeStorageShape(param.xShape);
    gert::StorageShape filterShape = MakeStorageShape(param.filterShape);
    gert::StorageShape biasShape = {{param.yShape[1]}, {param.yShape[1]}};
    gert::StorageShape yShape = MakeStorageShape(param.yShape);

    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    GetPlatFormInfos(COMPILE_INFO_STR_950.c_str(), socInfos, aicoreSpec, intrinsics);
    aicoreSpec["cube_freq"] = "1800";

    fe::PlatFormInfos platformInfo;
    platformInfo.Init();
    Ops::NN::Conv::Conv3DBackpropV2CompileInfo compileInfo;
    auto parseHolder = gert::KernelRunContextFaker()
                           .KernelIONum(2, 1)
                           .Inputs({const_cast<char*>(COMPILE_INFO_STR_950.c_str()),
                                    reinterpret_cast<void*>(&platformInfo)})
                           .Outputs({&compileInfo})
                           .Build();
    map<string, string> versionInfos = {{"SoC_version", "3510"}, {"Short_SoC_version", "3510"}, {"NpuArch", "3510"}};
    const auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl("Conv3DTransposeV2");
    ASSERT_NE(opImpl, nullptr);
    ASSERT_TRUE(parseHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    parseHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    parseHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    parseHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    parseHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                          intrinsics);
    parseHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", versionInfos);
    ASSERT_EQ(opImpl->tiling_parse(parseHolder.GetContext<gert::TilingParseContext>()), ge::GRAPH_SUCCESS);

    size_t inputSizeBytes = 0;
    auto inputSizeHolder = gert::Tensor::CreateFollowing(param.yShape.size(), ge::DT_INT64, inputSizeBytes);
    auto inputSize = reinterpret_cast<gert::Tensor*>(inputSizeHolder.get());
    inputSize->MutableStorageShape().AppendDim(inputSizeShape.MutableStorageShape().GetDimNum());
    inputSize->MutableOriginShape().AppendDim(inputSizeShape.MutableOriginShape().GetDimNum());
    inputSize->SetOriginFormat(ge::FORMAT_ND);
    inputSize->SetStorageFormat(ge::FORMAT_ND);
    ASSERT_EQ(memcpy_s(inputSize->GetData<uint8_t>(), inputSizeBytes - sizeof(gert::Tensor), param.yShape.data(),
                       param.yShape.size() * sizeof(int64_t)),
              EOK);

    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(16);
    auto workspace = reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get());
    auto tilingData = gert::TilingData::CreateCap(2048);
    std::vector<void*> inputShapes = {inputSize, &xShape, &filterShape, param.withBias ? &biasShape : nullptr};
    gert::TilingContextFaker faker;
    faker.SetOpType("Conv3DTransposeV2")
        .NodeIoNum(4, 1)
        .IrInstanceNum({1, 1, 1, 1})
        .InputShapes(inputShapes)
        .OutputShapes({&yShape})
        .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
        .NodeAttrs({{"strides", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(param.strides)},
                    {"pads", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(param.pads)},
                    {"dilations", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(param.dilations)},
                    {"groups", Ops::NN::AnyValue::CreateFrom<int64_t>(param.groups)},
                    {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>("NCDHW")},
                    {"output_padding", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(param.outputPadding)},
                    {"offset_x", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                    {"enable_hf32", Ops::NN::AnyValue::CreateFrom<bool>(param.enableHf32)}})
        .NodeInputTd(0, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(1, param.xDtype, param.xFormat, param.xFormat)
        .NodeInputTd(2, param.filterDtype, param.filterFormat, param.filterFormat)
        .NodeInputTd(3, param.biasDtype, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(0, param.yDtype, param.yFormat, param.yFormat)
        .CompileInfo(&compileInfo)
        .Workspace(workspace)
        .TilingData(tilingData.get());
    auto holder = faker.Build();
    auto context = holder.GetContext<gert::TilingContext>();
    ASSERT_EQ(opImpl->tiling(context), param.expectedTilingStatus);
    if (param.expectedTilingStatus != ge::GRAPH_SUCCESS) {
        return;
    }

    constexpr uint64_t smallKernelKey = 150994946ULL;
    constexpr uint64_t cls2Key = 184549378ULL;
    constexpr uint64_t platformL1Bytes = 512UL * 1024UL;
    const auto key = context->GetOutputPointer<uint64_t>(0);
    const auto blockDim = context->GetOutputPointer<uint32_t>(1);
    ASSERT_NE(key, nullptr);
    ASSERT_NE(blockDim, nullptr);
    optiling::Conv3DBackpropInputArch35TilingData serializedLayout;
    const auto serialized = static_cast<const uint8_t*>(context->GetRawTilingData()->GetData());
    ASSERT_LT(serializedLayout.smallKernelFlags_offset_, serializedLayout.GetDataSize());
    const bool bit2 = (serialized[serializedLayout.smallKernelFlags_offset_] & 0x4U) != 0U;
    EXPECT_EQ(*key == cls2Key, param.expectKey5);
    EXPECT_EQ(bit2, param.expectKey5);
    if (param.expectSmallKernelExit) {
        EXPECT_NE(*key, smallKernelKey);
        EXPECT_NE(*key, cls2Key);
    }
    if (param.expectKey5 || param.expectKey4DbResident) {
        EXPECT_EQ(*blockDim, 8U);
        EXPECT_EQ(*reinterpret_cast<const uint64_t*>(serialized + serializedLayout.coreNum_offset_), 8U);
    }
    if (param.expectCls2FullN || param.expectCls2TaskSlack) {
        ASSERT_TRUE(param.expectKey5);
        const uint64_t cin = ReadTilingField<uint32_t>(serialized, serializedLayout.cin_offset_);
        const uint64_t singleCoreCin = ReadTilingField<uint32_t>(serialized, serializedLayout.singleCoreCin_offset_);
        if (param.expectCls2FullN) {
            EXPECT_GE(singleCoreCin, cin);
        }
        if (param.expectCls2TaskSlack) {
            const uint64_t singleCoreM = ReadTilingField<uint64_t>(serialized, serializedLayout.singleCoreM_offset_);
            ASSERT_NE(singleCoreM, 0U);
            ASSERT_NE(singleCoreCin, 0U);
            const uint64_t spatial = static_cast<uint64_t>(param.xShape[3]) * param.xShape[4];
            const uint64_t taskCount = static_cast<uint64_t>(param.xShape[0]) *
                                       ((spatial + singleCoreM - 1) / singleCoreM) *
                                       ((cin + singleCoreCin - 1) / singleCoreCin);
            EXPECT_GT(taskCount, ReadTilingField<uint64_t>(serialized, serializedLayout.coreNum_offset_));
        }
    }
    if (param.expectKey4DbResident) {
        EXPECT_EQ(*key, smallKernelKey);
        EXPECT_EQ(serialized[serializedLayout.al0Pbuffer_offset_], 2U);
        EXPECT_EQ(serialized[serializedLayout.bl0Pbuffer_offset_], 2U);
        EXPECT_EQ(serialized[serializedLayout.al1Pbuffer_offset_], 2U);
        const uint64_t cin = ReadTilingField<uint32_t>(serialized, serializedLayout.cin_offset_);
        const uint64_t singleCoreCin = ReadTilingField<uint32_t>(serialized, serializedLayout.singleCoreCin_offset_);
        const uint8_t expectedFlags = cin > singleCoreCin ? 0x2U : 0U;
        EXPECT_EQ(serialized[serializedLayout.smallKernelFlags_offset_] & 0x7U, expectedFlags);
        const uint64_t singleCoreM = ReadTilingField<uint64_t>(serialized, serializedLayout.singleCoreM_offset_);
        EXPECT_LE(CalcPreferredL1BytesForTest(param, serialized, serializedLayout, singleCoreM), platformL1Bytes);
        if (param.expectLargerTileCapacityReject) {
            const uint64_t baseM = ReadTilingField<uint32_t>(serialized, serializedLayout.baseM_offset_);
            const uint64_t hw = static_cast<uint64_t>(
                                    ReadTilingField<uint32_t>(serialized, serializedLayout.hi_offset_)) *
                                ReadTilingField<uint32_t>(serialized, serializedLayout.wi_offset_);
            uint64_t largerM = singleCoreM + baseM;
            while (largerM <= hw &&
                   CalcPreferredL1BytesForTest(param, serialized, serializedLayout, largerM) <= platformL1Bytes) {
                largerM += baseM;
            }
            ASSERT_LE(largerM, hw);
            EXPECT_GT(CalcPreferredL1BytesForTest(param, serialized, serializedLayout, largerM), platformL1Bytes);
        }
    }
    if (param.expectGroupNormalSmallKernel) {
        EXPECT_EQ(serialized[serializedLayout.al0Pbuffer_offset_], 1U);
        EXPECT_EQ(serialized[serializedLayout.bl0Pbuffer_offset_], 1U);
        EXPECT_EQ(serialized[serializedLayout.cl0Pbuffer_offset_], 1U);
        EXPECT_EQ(serialized[serializedLayout.al1Pbuffer_offset_], 2U);
        EXPECT_EQ(serialized[serializedLayout.bl1Pbuffer_offset_], 1U);
        EXPECT_EQ(serialized[serializedLayout.smallKernelFlags_offset_] & 0x7U, 0U);
    }
    if (param.expectedWorkspace != 0) {
        EXPECT_EQ(context->GetWorkspaceSizes(1)[0], param.expectedWorkspace);
    }
}

TEST_F(Conv3DTransposeV2TilingRunTime3, cls2_fp16_key_bias_and_workspace_contract)
{
    Cls2HostContractTestParam noBias;
    noBias.caseName = "case75_fp16_no_bias";
    noBias.expectCls2FullN = true;
    // 16 MiB base + align32((128 guard + 4*1*ceil16(2)*72*160) * sizeof(fp16)).
    noBias.expectedWorkspace = 18252032;
    CheckCls2HostContractCase(noBias);

    auto fp32Bias = noBias;
    fp32Bias.caseName = "case75_fp32_bias";
    fp32Bias.withBias = true;
    CheckCls2HostContractCase(fp32Bias);
}

TEST_F(Conv3DTransposeV2TilingRunTime3, small_kernel_key4_non_group_keeps_db_and_b1_resident)
{
    Cls2HostContractTestParam key4Db;
    key4Db.caseName = "key4_non_group_db_b1_resident";
    key4Db.xShape = {1, 128, 1, 16, 16};
    key4Db.filterShape = {128, 1, 2, 2, 256};
    key4Db.yShape = {1, 256, 1, 32, 32};
    key4Db.enableHf32 = true;
    key4Db.expectKey5 = false;
    key4Db.expectKey4DbResident = true;
    CheckCls2HostContractCase(key4Db);
}

TEST_F(Conv3DTransposeV2TilingRunTime3, small_kernel_key4_selects_a_capacity_legal_smaller_tile)
{
    Cls2HostContractTestParam smallerTile;
    smallerTile.caseName = "preferred_buffers_require_smaller_tile";
    smallerTile.xShape = {1, 256, 1, 16, 16};
    smallerTile.filterShape = {256, 1, 2, 2, 192};
    smallerTile.yShape = {1, 192, 1, 32, 32};
    smallerTile.enableHf32 = true;
    smallerTile.expectKey5 = false;
    smallerTile.expectKey4DbResident = true;
    smallerTile.expectLargerTileCapacityReject = true;
    CheckCls2HostContractCase(smallerTile);
}

TEST_F(Conv3DTransposeV2TilingRunTime3, small_kernel_exits_when_preferred_b1_cannot_fit)
{
    Cls2HostContractTestParam noPreferredCandidate;
    noPreferredCandidate.caseName = "preferred_b1_exceeds_platform_l1";
    noPreferredCandidate.xShape = {12, 512, 1, 4, 8};
    noPreferredCandidate.filterShape = {512, 1, 4, 4, 64};
    noPreferredCandidate.yShape = {12, 64, 1, 16, 32};
    noPreferredCandidate.strides = {1, 1, 1, 4, 4};
    noPreferredCandidate.enableHf32 = true;
    noPreferredCandidate.expectKey5 = false;
    noPreferredCandidate.expectSmallKernelExit = true;
    CheckCls2HostContractCase(noPreferredCandidate);
}

TEST_F(Conv3DTransposeV2TilingRunTime3, cls2_cost_fallback_preserves_key4_preferred_buffers)
{
    Cls2HostContractTestParam key4Preferred;
    key4Preferred.caseName = "cls2_workspace_transfer_not_preferred";
    key4Preferred.xShape = {1, 128, 1, 40, 32};
    key4Preferred.filterShape = {128, 1, 2, 2, 128};
    key4Preferred.yShape = {1, 128, 1, 80, 64};
    key4Preferred.expectKey5 = false;
    key4Preferred.expectKey4DbResident = true;
    CheckCls2HostContractCase(key4Preferred);
}

TEST_F(Conv3DTransposeV2TilingRunTime3, cls2_n_split_without_task_slack_exits_to_general)
{
    Cls2HostContractTestParam noTaskSlack;
    noTaskSlack.caseName = "n_split_without_task_slack";
    noTaskSlack.xShape = {1, 128, 1, 30, 48};
    noTaskSlack.filterShape = {128, 1, 2, 2, 128};
    noTaskSlack.yShape = {1, 128, 1, 60, 96};
    noTaskSlack.expectKey5 = false;
    noTaskSlack.expectSmallKernelExit = true;
    CheckCls2HostContractCase(noTaskSlack);
}

TEST_F(Conv3DTransposeV2TilingRunTime3, cls2_full_n_with_task_slack_remains_key5)
{
    Cls2HostContractTestParam taskSlack;
    taskSlack.caseName = "full_n_with_task_slack";
    taskSlack.xShape = {12, 256, 1, 8, 16};
    taskSlack.filterShape = {256, 1, 2, 2, 64};
    taskSlack.yShape = {12, 64, 1, 16, 32};
    taskSlack.expectCls2FullN = true;
    taskSlack.expectCls2TaskSlack = true;
    CheckCls2HostContractCase(taskSlack);
}

TEST_F(Conv3DTransposeV2TilingRunTime3, cls2_dtype_and_bias_gate_fallback)
{
    Cls2HostContractTestParam bf16;
    bf16.caseName = "bf16";
    bf16.xDtype = ge::DT_BF16;
    bf16.filterDtype = ge::DT_BF16;
    bf16.yDtype = ge::DT_BF16;
    bf16.expectKey5 = false;
    CheckCls2HostContractCase(bf16);

    auto fp32 = bf16;
    fp32.caseName = "fp32";
    fp32.xDtype = ge::DT_FLOAT;
    fp32.filterDtype = ge::DT_FLOAT;
    fp32.yDtype = ge::DT_FLOAT;
    CheckCls2HostContractCase(fp32);

    Cls2HostContractTestParam fp16Bias;
    fp16Bias.caseName = "fp16_bias";
    fp16Bias.withBias = true;
    fp16Bias.biasDtype = ge::DT_FLOAT16;
    fp16Bias.expectKey5 = false;
    fp16Bias.expectedTilingStatus = ge::GRAPH_FAILED;
    CheckCls2HostContractCase(fp16Bias);
}

TEST_F(Conv3DTransposeV2TilingRunTime3, cls2_geometry_format_and_attr_gate_fallback)
{
    std::vector<Cls2HostContractTestParam> cases;
    Cls2HostContractTestParam nonAlignedW;
    nonAlignedW.caseName = "wo_not_16_aligned";
    nonAlignedW.xShape = {1, 128, 1, 72, 159};
    nonAlignedW.yShape = {1, 2, 1, 144, 318};
    cases.push_back(nonAlignedW);

    Cls2HostContractTestParam padded;
    padded.caseName = "pad_left";
    padded.pads = {0, 0, 0, 0, 1, 0};
    padded.yShape = {1, 2, 1, 144, 319};
    cases.push_back(padded);

    Cls2HostContractTestParam stride;
    stride.caseName = "stride_h";
    stride.strides = {1, 1, 1, 1, 2};
    stride.yShape = {1, 2, 1, 73, 320};
    cases.push_back(stride);

    Cls2HostContractTestParam kernel;
    kernel.caseName = "kernel_h";
    kernel.filterShape = {128, 1, 3, 2, 2};
    kernel.yShape = {1, 2, 1, 145, 320};
    cases.push_back(kernel);

    Cls2HostContractTestParam dilation;
    dilation.caseName = "dilation_h";
    dilation.dilations = {1, 1, 1, 2, 1};
    dilation.yShape = {1, 2, 1, 145, 320};
    cases.push_back(dilation);

    Cls2HostContractTestParam group;
    group.caseName = "group";
    group.xShape = {1, 64, 1, 32, 60};
    group.filterShape = {64, 1, 2, 2, 32};
    group.yShape = {1, 128, 1, 64, 120};
    group.groups = 4;
    group.expectGroupNormalSmallKernel = true;
    cases.push_back(group);

    Cls2HostContractTestParam filterFormat;
    filterFormat.caseName = "filter_format_ncdhw";
    filterFormat.filterFormat = ge::FORMAT_NCDHW;
    filterFormat.filterShape = {128, 2, 1, 2, 2};
    cases.push_back(filterFormat);

    Cls2HostContractTestParam depth;
    depth.caseName = "depth_not_one";
    depth.xShape = {1, 128, 2, 72, 160};
    depth.yShape = {1, 2, 2, 144, 320};
    cases.push_back(depth);

    Cls2HostContractTestParam outputPadding;
    outputPadding.caseName = "output_padding_w";
    outputPadding.outputPadding = {0, 0, 0, 0, 1};
    outputPadding.yShape = {1, 2, 1, 144, 321};
    cases.push_back(outputPadding);

    Cls2HostContractTestParam hf32;
    hf32.caseName = "hf32";
    hf32.enableHf32 = true;
    cases.push_back(hf32);

    for (auto& item : cases) {
        item.expectKey5 = false;
        CheckCls2HostContractCase(item);
    }
}

TEST_F(Conv3DTransposeV2TilingRunTime3, cls2_api_boundary_and_checked_workspace_contract)
{
    uint32_t slotElems = 0;
    uint32_t slotBytes = 0;
    // case82's baseM=256/baseN=64 is the exact 256-KiB four-slot limit.
    EXPECT_TRUE(
        Ops::NN::Conv::Conv3DDXV2SmallKernelTiling::CalcCls2L0cSlotLayout(256, 64, 256 * 1024, slotElems, slotBytes));
    EXPECT_EQ(slotElems, 16384U);
    EXPECT_EQ(slotBytes, 65536U);
    // One more element and the first next 16-aligned N candidate must both be rejected.
    EXPECT_FALSE(
        Ops::NN::Conv::Conv3DDXV2SmallKernelTiling::CalcCls2L0cSlotLayout(1, 16385, 256 * 1024, slotElems, slotBytes));
    EXPECT_EQ(slotElems, 0U);
    EXPECT_EQ(slotBytes, 0U);
    EXPECT_FALSE(
        Ops::NN::Conv::Conv3DDXV2SmallKernelTiling::CalcCls2L0cSlotLayout(256, 80, 256 * 1024, slotElems, slotBytes));
    EXPECT_FALSE(Ops::NN::Conv::Conv3DDXV2SmallKernelTiling::CalcCls2L0cSlotLayout(
        std::numeric_limits<uint64_t>::max(), 2, 256 * 1024, slotElems, slotBytes));

    Cls2HostContractTestParam wo1024;
    wo1024.caseName = "wo_1024_dn2nz_boundary";
    wo1024.xShape = {1, 16, 1, 1, 1024};
    wo1024.filterShape = {16, 1, 2, 2, 16};
    wo1024.yShape = {1, 16, 1, 2, 2048};
    // Although Wo*C0 is exactly the cls2 DN2NZ limit, the common small-kernel pre-pack contract is
    // stricter here (strideH*woExpand*C0); rejection must preserve a complete non-key5 fallback.
    wo1024.expectKey5 = false;
    CheckCls2HostContractCase(wo1024);

    auto wo1040 = wo1024;
    wo1040.caseName = "wo_1040_dn2nz_overflow";
    wo1040.xShape[4] = 1040;
    wo1040.yShape[4] = 2080;
    wo1040.expectKey5 = false;
    wo1040.expectedWorkspace = 0;
    CheckCls2HostContractCase(wo1040);

    auto wo2048 = wo1040;
    wo2048.caseName = "wo_2048_dn2nz_overflow";
    wo2048.xShape[4] = 2048;
    wo2048.yShape[4] = 4096;
    CheckCls2HostContractCase(wo2048);

    // Exercise the checked multiply/add path directly with values that cannot be represented by
    // either uint64_t or the workspace ABI; the pure helper does not require a fabricated Host context.
    size_t workspaceBytes = 0;
    EXPECT_FALSE(Ops::NN::Conv::Conv3DDXV2SmallKernelTiling::CalcCls2WorkspaceBytesForShape(
        std::numeric_limits<uint64_t>::max(), std::numeric_limits<uint64_t>::max(),
        std::numeric_limits<uint64_t>::max(), std::numeric_limits<uint64_t>::max(), 16, sizeof(uint16_t),
        workspaceBytes));
    EXPECT_EQ(workspaceBytes, 0);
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
