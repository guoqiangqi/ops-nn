/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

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
#include "../../../../op_host/arch35/swish_grad_tiling_arch35.h"
#include "error_code_capture.h"

using namespace ut_util;
using namespace std;
using namespace ge;

template <typename T>
void SetConstInput(size_t const_index, ge::DataType dtype, T* const_data, int64_t data_size,
                   std::vector<std::pair<size_t, std::unique_ptr<uint8_t[]>>>& const_tensors)
{
    std::unique_ptr<uint8_t[]> input_tensor_holder = std::make_unique<uint8_t[]>(sizeof(gert::Tensor) +
                                                                                 sizeof(T) * data_size);
    auto input_tensor = reinterpret_cast<gert::Tensor*>(input_tensor_holder.get());
    gert::Tensor tensor({{data_size}, {data_size}},         // shape
                        {ge::FORMAT_ND, ge::FORMAT_ND, {}}, // format
                        gert::kFollowing,                   // placement
                        dtype,                              // dtype
                        nullptr);
    memcpy_s(input_tensor, sizeof(gert::Tensor), &tensor, sizeof(gert::Tensor));
    auto tensor_data = reinterpret_cast<T*>(input_tensor + 1);
    for (int64_t i = 0; i < data_size; i++) {
        tensor_data[i] = const_data[i];
    }
    input_tensor->SetData(gert::TensorData{tensor_data});
    auto pair = std::make_pair(const_index, std::move(input_tensor_holder));
    const_tensors.push_back(std::move(pair));
}

class SwishGradTiling : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "SwishGradTiling SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "SwishGradTiling TearDown" << std::endl; }
};

static string TilingData2Str(const gert::TilingData* tiling_data)
{
    auto data = tiling_data->GetData();
    string result;
    for (size_t i = 0; i < tiling_data->GetDataSize(); i += sizeof(int64_t)) {
        result += std::to_string((reinterpret_cast<const int64_t*>(tiling_data->GetData())[i / sizeof(int64_t)]));
        result += " ";
    }

    return result;
}

struct SwishGradTilingCase {
    std::vector<gert::StorageShape> inputShapes;
    gert::StorageShape outputShape;
    std::vector<ge::DataType> inputDtypes;
    ge::DataType outputDtype = ge::DT_FLOAT16;
};

static ge::graphStatus RunSwishGradTiling(const SwishGradTilingCase& testCase)
{
    std::map<std::string, std::string> soc_version_infos = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};
    string compile_info_string = R"({
                                    "hardware_info": {
                                        "BT_SIZE": 0,
                                        "load3d_constraints": "1",
                                        "Intrinsic_fix_pipe_l0c2out": false,
                                        "Intrinsic_data_move_l12ub": true,
                                        "Intrinsic_data_move_l0c2ub": true,
                                        "Intrinsic_data_move_out2l1_nd2nz": false,
                                        "UB_SIZE": 245760,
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

    fe::PlatFormInfos platform_info;
    platform_info.Init();

    struct ElewiseCompileInfo {
    } compile_info;

    std::string op_type("SwishGrad");
    auto op_impl = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str());
    EXPECT_NE(op_impl, nullptr);
    if (op_impl == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto tiling_func = op_impl->tiling;
    auto tiling_parse_func = op_impl->tiling_parse;

    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(4, 2)
                             .Inputs({const_cast<char*>(compile_info_string.c_str()),
                                      reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();
    EXPECT_NE(kernel_holder.GetContext<gert::TilingParseContext>(), nullptr);
    if (kernel_holder.GetContext<gert::TilingParseContext>() == nullptr) {
        return ge::GRAPH_FAILED;
    }
    EXPECT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                            intrinsics);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version",
                                                                                            soc_version_infos);
    EXPECT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    std::vector<gert::StorageShape> inputShapes = testCase.inputShapes;
    std::vector<gert::StorageShape*> inputShapePtrs;
    for (auto& shape : inputShapes) {
        inputShapePtrs.push_back(&shape);
    }
    gert::StorageShape outputShape = testCase.outputShape;

    auto param = gert::TilingData::CreateCap(4096);
    EXPECT_NE(param, nullptr);
    if (param == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto workspace_size_holder = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holder.get());

    gert::TilingContextFaker faker;
    faker.SetOpType(op_type)
        .NodeIoNum(3, 1)
        .IrInstanceNum({1, 1, 1})
        .InputShapes(inputShapePtrs)
        .OutputShapes({&outputShape})
        .CompileInfo(&compile_info)
        .PlatformInfo(reinterpret_cast<char*>(&platform_info));
    for (size_t i = 0; i < testCase.inputDtypes.size(); i++) {
        faker.NodeInputTd(static_cast<int32_t>(i), testCase.inputDtypes[i], ge::FORMAT_ND, ge::FORMAT_ND);
    }
    faker.NodeOutputTd(0, testCase.outputDtype, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeAttrs({{"scale", Ops::NN::AnyValue::CreateFrom<float>(1.0)}})
        .TilingData(param.get())
        .Workspace(ws_size);
    auto holder = faker.Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    EXPECT_NE(tiling_context, nullptr);
    if (tiling_context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    tiling_context->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    tiling_context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    tiling_context->GetPlatformInfo()->SetPlatformRes("version", soc_version_infos);

    error_message::ResetCapture();
    return tiling_func(tiling_context);
}

TEST_F(SwishGradTiling, test0_swish_grad_tiling)
{
    std::map<std::string, std::string> soc_version_infos = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};
    string compile_info_string = R"({
                                    "hardware_info": {
                                        "BT_SIZE": 0,
                                        "load3d_constraints": "1",
                                        "Intrinsic_fix_pipe_l0c2out": false,
                                        "Intrinsic_data_move_l12ub": true,
                                        "Intrinsic_data_move_l0c2ub": true,
                                        "Intrinsic_data_move_out2l1_nd2nz": false,
                                        "UB_SIZE": 245760,
                                        "L2_SIZE": 33554432,
                                        "L1_SIZE": 524288,
                                        "L0A_SIZE": 65536,
                                        "L0B_SIZE": 65536,
                                        "L0C_SIZE": 131072,
                                        "CORE_NUM": 64
                                    }
                                })";
    // 获取平台信息
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    // 初始化平台信息
    fe::PlatFormInfos platform_info;
    platform_info.Init();

    // 定义编译信息结构体
    struct ElewiseCompileInfo {
    } compile_info;

    // 获取操作符实现
    std::string op_type("SwishGrad");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    // 模拟 tilingParseFunc
    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(4, 2)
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
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version",
                                                                                            soc_version_infos);
    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    std::cout << "test>> kernel_holder.GetContext" << std::endl;

    // 定义操作符和输入性状
    gert::StorageShape gradShape = {{2, 9}, {2, 9}};
    gert::StorageShape xShape = {{2, 9}, {2, 9}};
    gert::StorageShape yShape = {{2, 9}, {2, 9}};
    gert::StorageShape gradXShape = {{}, {}};

    // 模拟 tilingFunc
    auto param = gert::TilingData::CreateCap(4096);
    ASSERT_NE(param, nullptr);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(param, nullptr);

    auto holder = gert::TilingContextFaker()
                      .SetOpType("SwishGrad")
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&gradShape, &xShape, &yShape})
                      .OutputShapes({&gradXShape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"scale", Ops::NN::AnyValue::CreateFrom<float>(1.0)}})
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();

    std::cout << "test>> holder.GetContext" << std::endl;

    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("version", soc_version_infos);

    error_message::ResetCapture();
    EXPECT_EQ(tiling_func(tiling_context), 4294967295);
    EXPECT_TRUE(error_message::HasCode("EZ0010"));
    EXPECT_FALSE(error_message::HasCode(error_message::InternalErrorCode()));
}

TEST_F(SwishGradTiling, test1_swish_grad_tiling_unsupported_dtype)
{
    SwishGradTilingCase testCase;
    testCase.inputShapes = {gert::StorageShape{{2, 9}, {2, 9}}, gert::StorageShape{{2, 9}, {2, 9}},
                            gert::StorageShape{{2, 9}, {2, 9}}};
    testCase.outputShape = gert::StorageShape{{2, 9}, {2, 9}};
    testCase.inputDtypes = {ge::DT_DOUBLE, ge::DT_DOUBLE, ge::DT_DOUBLE};
    testCase.outputDtype = ge::DT_DOUBLE;

    auto status = RunSwishGradTiling(testCase);
    EXPECT_EQ(status, ge::GRAPH_FAILED);
    EXPECT_TRUE(error_message::HasCode("EZ0020"));
    EXPECT_FALSE(error_message::HasCode(error_message::InternalErrorCode()));

    auto detail = error_message::GetDetailForCode("EZ0020");
    EXPECT_NE(detail.find("param_name=grad"), std::string::npos);
    EXPECT_NE(detail.find("incorrect_dtype=DT_DOUBLE"), std::string::npos);
    EXPECT_NE(detail.find("DT_FLOAT16"), std::string::npos);
}

TEST_F(SwishGradTiling, test2_swish_grad_tiling_input_dtype_mismatch)
{
    SwishGradTilingCase testCase;
    testCase.inputShapes = {gert::StorageShape{{2, 9}, {2, 9}}, gert::StorageShape{{2, 9}, {2, 9}},
                            gert::StorageShape{{2, 9}, {2, 9}}};
    testCase.outputShape = gert::StorageShape{{2, 9}, {2, 9}};
    testCase.inputDtypes = {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_FLOAT};
    testCase.outputDtype = ge::DT_FLOAT;

    auto status = RunSwishGradTiling(testCase);
    EXPECT_EQ(status, ge::GRAPH_FAILED);
    EXPECT_TRUE(error_message::HasCode("EZ0021"));
    EXPECT_FALSE(error_message::HasCode(error_message::InternalErrorCode()));

    auto detail = error_message::GetDetailForCode("EZ0021");
    EXPECT_NE(detail.find("param_names=x, grad"), std::string::npos);
    EXPECT_NE(detail.find("incorrect_dtypes=DT_FLOAT, DT_FLOAT16"), std::string::npos);
    EXPECT_NE(detail.find("The dtypes of x and grad must be the same"), std::string::npos);
}

TEST_F(SwishGradTiling, test3_swish_grad_tiling_output_dtype_mismatch)
{
    SwishGradTilingCase testCase;
    testCase.inputShapes = {gert::StorageShape{{2, 9}, {2, 9}}, gert::StorageShape{{2, 9}, {2, 9}},
                            gert::StorageShape{{2, 9}, {2, 9}}};
    testCase.outputShape = gert::StorageShape{{2, 9}, {2, 9}};
    testCase.inputDtypes = {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT};
    testCase.outputDtype = ge::DT_FLOAT16;

    auto status = RunSwishGradTiling(testCase);
    EXPECT_EQ(status, ge::GRAPH_FAILED);
    EXPECT_TRUE(error_message::HasCode("EZ0021"));
    EXPECT_FALSE(error_message::HasCode(error_message::InternalErrorCode()));

    auto detail = error_message::GetDetailForCode("EZ0021");
    EXPECT_NE(detail.find("param_names=grad_x, grad"), std::string::npos);
    EXPECT_NE(detail.find("The dtypes of grad_x and grad must be the same"), std::string::npos);
}

TEST_F(SwishGradTiling, test4_swish_grad_tiling_shape_mismatch)
{
    SwishGradTilingCase testCase;
    testCase.inputShapes = {gert::StorageShape{{2, 9}, {2, 9}}, gert::StorageShape{{2, 9}, {2, 9}},
                            gert::StorageShape{{2, 9}, {2, 9}}};
    testCase.outputShape = gert::StorageShape{{3, 9}, {3, 9}};
    testCase.inputDtypes = {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16};
    testCase.outputDtype = ge::DT_FLOAT16;

    auto status = RunSwishGradTiling(testCase);
    EXPECT_EQ(status, ge::GRAPH_FAILED);
    EXPECT_TRUE(error_message::HasCode("EZ0010"));
    EXPECT_FALSE(error_message::HasCode(error_message::InternalErrorCode()));

    auto detail = error_message::GetDetailForCode("EZ0010");
    EXPECT_NE(detail.find("param_names=grad, grad_x"), std::string::npos);
    EXPECT_NE(detail.find("The shapes of grad and grad_x must be the same"), std::string::npos);
}

TEST_F(SwishGradTiling, test5_swish_grad_tiling_success)
{
    SwishGradTilingCase testCase;
    testCase.inputShapes = {gert::StorageShape{{2, 9}, {2, 9}}, gert::StorageShape{{2, 9}, {2, 9}},
                            gert::StorageShape{{2, 9}, {2, 9}}};
    testCase.outputShape = gert::StorageShape{{2, 9}, {2, 9}};
    testCase.inputDtypes = {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16};
    testCase.outputDtype = ge::DT_FLOAT16;

    auto status = RunSwishGradTiling(testCase);
    EXPECT_EQ(status, ge::GRAPH_SUCCESS);
    EXPECT_FALSE(error_message::HasCode("EZ0010"));
    EXPECT_FALSE(error_message::HasCode("EZ0020"));
    EXPECT_FALSE(error_message::HasCode("EZ0021"));
    EXPECT_FALSE(error_message::HasCode(error_message::InternalErrorCode()));
}
