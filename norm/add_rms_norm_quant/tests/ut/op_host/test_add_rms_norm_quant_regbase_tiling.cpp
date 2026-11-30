/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <map>
#include <string>
#include <utility>
#include <vector>
#include <gtest/gtest.h>
#include "experiment/metadef/common/util/error_manager/error_manager.h"
#include "platform/platform_infos_def.h"
#include "kernel_run_context_facker.h"
#include "ut_op_util.h"
#include "test_cube_util.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "tiling/platform/platform_ascendc.h"

using namespace ut_util;
using namespace std;
using namespace ge;

namespace {
struct AddRmsNormQuantCompileInfo {
    platform_ascendc::SocVersion curSocVersion = platform_ascendc::SocVersion::ASCEND910B;
    uint64_t totalCoreNum = 0;
    uint64_t maxUbSize = 0;
};

struct RegbaseTilingCase {
    std::string opType = "AddRmsNormQuant";
    bool hasScales2 = false;
    bool outputRes = false;
    bool hasResOutTensor = false;
    bool hasDstType = true;
    int64_t dstType = 2;
    ge::DataType xOutDtype = ge::DT_FLOAT16;
    ge::DataType yDtype = ge::DT_INT8;
    gert::StorageShape y2Shape = {{1}, {1}};
    gert::StorageShape resOutShape = {{2, 1, 256}, {2, 1, 256}};
};

struct RegbaseTilingResult {
    ge::graphStatus status = ge::GRAPH_FAILED;
    std::vector<ErrorManager::ErrorItem> reportedErrors;
};

RegbaseTilingResult RunRegbaseTiling(const RegbaseTilingCase& tilingCase)
{
    RegbaseTilingResult result;
    gert::StorageShape xShape = {{2, 1, 256}, {2, 1, 256}};
    gert::StorageShape wShape = {{256}, {256}};
    gert::StorageShape y1Shape = {{2, 1, 256}, {2, 1, 256}};
    gert::StorageShape xOutShape = xShape;
    gert::StorageShape y2Shape = tilingCase.y2Shape;
    gert::StorageShape resOutShape = tilingCase.resOutShape;

    string compile_info_string = R"({
     "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                       "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true, "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1nz": false,
                       "UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                       "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                       "CORE_NUM": 64}
                       })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    fe::PlatFormInfos platform_info;
    platform_info.Init();
    AddRmsNormQuantCompileInfo compile_info;
    std::map<std::string, std::string> soc_version_infos = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};
    map<string, string> npuarchs = {{"NpuArch", "3510"}};

    EXPECT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(tilingCase.opType.c_str()), nullptr);
    if (gert::OpImplRegistry::GetInstance().GetOpImpl(tilingCase.opType.c_str()) == nullptr) {
        return result;
    }
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(tilingCase.opType.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(tilingCase.opType.c_str())->tiling_parse;

    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(compile_info_string.c_str()),
                                      reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();
    EXPECT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                            intrinsics);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version",
                                                                                            soc_version_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", npuarchs);
    EXPECT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    EXPECT_NE(param, nullptr);
    std::vector<gert::StorageShape*> inputShapes = {
        &xShape, &xShape, &wShape, &wShape, tilingCase.hasScales2 ? &wShape : nullptr, &wShape, nullptr, nullptr};
    std::vector<gert::StorageShape*> outputShapes = {&y1Shape, &y2Shape, &xOutShape};
    if (tilingCase.hasResOutTensor) {
        outputShapes.push_back(&resOutShape);
    }
    std::vector<std::pair<std::string, Ops::NN::AnyValue>> attrs = {
        {"axis", Ops::NN::AnyValue::CreateFrom<int64_t>(-1)},
        {"epsilon", Ops::NN::AnyValue::CreateFrom<float>(0.01)},
        {"div_mode", Ops::NN::AnyValue::CreateFrom<bool>(true)}};
    if (tilingCase.hasDstType) {
        attrs.emplace_back("dst_type", Ops::NN::AnyValue::CreateFrom<int64_t>(tilingCase.dstType));
    }
    if (tilingCase.outputRes) {
        attrs.emplace_back("output_res", Ops::NN::AnyValue::CreateFrom<bool>(true));
    }
    gert::TilingContextFaker tilingContextFaker;
    tilingContextFaker.SetOpType(tilingCase.opType)
        .NodeIoNum(8, outputShapes.size())
        .IrInstanceNum({1, 1, 1, 1, 1, 1, 1, 1})
        .InputShapes(inputShapes)
        .OutputShapes(outputShapes)
        .CompileInfo(&compile_info)
        .PlatformInfo(reinterpret_cast<char*>(&platform_info))
        .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(4, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(5, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(6, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(7, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(0, tilingCase.yDtype, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(1, tilingCase.yDtype, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(2, tilingCase.xOutDtype, ge::FORMAT_ND, ge::FORMAT_ND);
    if (tilingCase.hasResOutTensor) {
        tilingContextFaker.NodeOutputTd(3, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND);
    }
    auto holder = tilingContextFaker.NodeAttrs(attrs).TilingData(param.get()).Workspace(ws_size).Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    EXPECT_NE(tiling_context->GetPlatformInfo(), nullptr);
    tiling_context->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    tiling_context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    tiling_context->GetPlatformInfo()->SetPlatformRes("version", npuarchs);
    auto& errorManager = ErrorManager::GetInstance();
    errorManager.Init();
    errorManager.GetRawErrorMessages();
    result.status = tiling_func(tiling_context);
    result.reportedErrors = errorManager.GetRawErrorMessages();
    return result;
}

void ExpectRejected(const RegbaseTilingCase& tilingCase)
{
    RegbaseTilingResult result = RunRegbaseTiling(tilingCase);
    EXPECT_EQ(result.status, ge::GRAPH_FAILED);
}

void ExpectRejectedWithError(const RegbaseTilingCase& tilingCase, const std::string& errorId,
                             const std::string& paramKey, const std::string& paramName)
{
    RegbaseTilingResult result = RunRegbaseTiling(tilingCase);
    EXPECT_EQ(result.status, ge::GRAPH_FAILED);
    ASSERT_FALSE(result.reportedErrors.empty());
    EXPECT_EQ(result.reportedErrors.front().error_id, errorId);
    EXPECT_EQ(result.reportedErrors.front().args_map.at(paramKey), paramName);
}

void ExpectAccepted(const RegbaseTilingCase& tilingCase)
{
    RegbaseTilingResult result = RunRegbaseTiling(tilingCase);
    EXPECT_EQ(result.status, ge::GRAPH_SUCCESS);
}
} // namespace

TEST(AddRmsNormQuantRegbaseTilingCheck, consistent_params_pass)
{
    RegbaseTilingCase tilingCase;
    ExpectAccepted(tilingCase);
}

TEST(AddRmsNormQuantRegbaseTilingCheck, x_out_dtype_out_of_domain_rejected)
{
    RegbaseTilingCase tilingCase;
    tilingCase.xOutDtype = ge::DT_INT8;
    ExpectRejectedWithError(tilingCase, "EZ0020", "param_name", "x");
}

TEST(AddRmsNormQuantRegbaseTilingCheck, x_out_dtype_mismatch_x1_rejected)
{
    RegbaseTilingCase tilingCase;
    tilingCase.xOutDtype = ge::DT_FLOAT;
    ExpectRejectedWithError(tilingCase, "EZ0021", "param_names", "x1 and x");
}
TEST(AddRmsNormQuantRegbaseTilingCheck, y2_placeholder_shape_without_second_path_pass)
{
    RegbaseTilingCase tilingCase;
    tilingCase.y2Shape = {{1}, {1}};
    ExpectAccepted(tilingCase);
}

TEST(AddRmsNormQuantRegbaseTilingCheck, y2_same_shape_as_x1_without_second_path_pass)
{
    RegbaseTilingCase tilingCase;
    tilingCase.y2Shape = {{2, 1, 256}, {2, 1, 256}};
    ExpectAccepted(tilingCase);
}

TEST(AddRmsNormQuantRegbaseTilingCheck, y2_other_shape_without_second_path_rejected)
{
    RegbaseTilingCase tilingCase;
    tilingCase.y2Shape = {{2}, {2}};
    ExpectRejectedWithError(tilingCase, "EZ0010", "param_names", "y2");
}

TEST(AddRmsNormQuantRegbaseTilingCheck, y2_other_shape_with_second_path_rejected)
{
    RegbaseTilingCase tilingCase;
    tilingCase.hasScales2 = true;
    tilingCase.y2Shape = {{1}, {1}};
    ExpectRejectedWithError(tilingCase, "EZ0013", "param_names", "x1, y2");
}
TEST(AddRmsNormQuantRegbaseTilingCheck, res_out_shape_mismatch_x1_rejected)
{
    RegbaseTilingCase tilingCase;
    tilingCase.opType = "AddRmsNormQuantV2";
    tilingCase.outputRes = true;
    tilingCase.hasResOutTensor = true;
    tilingCase.resOutShape = {{1}, {1}};
    ExpectRejectedWithError(tilingCase, "EZ0013", "param_names", "x1, resOut");
}

TEST(AddRmsNormQuantRegbaseTilingCheck, res_out_shape_same_as_x1_pass)
{
    RegbaseTilingCase tilingCase;
    tilingCase.opType = "AddRmsNormQuantV2";
    tilingCase.outputRes = true;
    tilingCase.hasResOutTensor = true;
    tilingCase.resOutShape = {{2, 1, 256}, {2, 1, 256}};
    ExpectAccepted(tilingCase);
}

TEST(AddRmsNormQuantRegbaseTilingCheck, res_out_missing_with_output_res_rejected)
{
    RegbaseTilingCase tilingCase;
    tilingCase.opType = "AddRmsNormQuantV2";
    tilingCase.outputRes = true;
    tilingCase.hasResOutTensor = false;
    ExpectRejected(tilingCase);
}

TEST(AddRmsNormQuantRegbaseTilingCheck, res_out_shape_not_checked_without_output_res)
{
    RegbaseTilingCase tilingCase;
    tilingCase.opType = "AddRmsNormQuantV2";
    tilingCase.outputRes = false;
    tilingCase.hasResOutTensor = true;
    tilingCase.resOutShape = {{1}, {1}};
    ExpectAccepted(tilingCase);
}

TEST(AddRmsNormQuantRegbaseTilingCheck, dst_type_out_of_range_rejected)
{
    RegbaseTilingCase tilingCase;
    tilingCase.dstType = 99;
    ExpectRejectedWithError(tilingCase, "EZ0026", "param_name", "dst_type");
}

TEST(AddRmsNormQuantRegbaseTilingCheck, dst_type_mismatch_y1_rejected)
{
    RegbaseTilingCase tilingCase;
    tilingCase.dstType = 2;
    tilingCase.yDtype = ge::DT_HIFLOAT8;
    ExpectRejectedWithError(tilingCase, "EZ0026", "param_name", "dst_type");
}

TEST(AddRmsNormQuantRegbaseTilingCheck, dst_type_match_y1_pass)
{
    RegbaseTilingCase tilingCase;
    tilingCase.dstType = 34;
    tilingCase.yDtype = ge::DT_HIFLOAT8;
    ExpectAccepted(tilingCase);
}

TEST(AddRmsNormQuantRegbaseTilingCheck, dst_type_absent_pass)
{
    RegbaseTilingCase tilingCase;
    tilingCase.hasDstType = false;
    ExpectAccepted(tilingCase);
}
