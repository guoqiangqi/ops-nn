/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*
 * Role: Host UT for InplaceApplyAdaMax TilingFunc input validation (T17 看护, Issue #6816).
 * Coverage:
 *   - legal fp32: identical var/m/v/grad shapes + 5 scalar [1] inputs -> GRAPH_SUCCESS
 *   - var dtype INT32 (unsupported) -> GRAPH_FAILED (formal dtype-error code site,
 *     migrated from the deprecated input-dtype macro, Issue #6816)
 *   - cross-input dtype mismatch (m fp16 among fp32) -> GRAPH_FAILED (same site)
 *   - scalar input shape (2,) -> GRAPH_FAILED (EZ0010, I-004 regression pin)
 *   - m shape mismatch vs var -> GRAPH_FAILED (EZ0010)
 * Null-path note: GetTilingData null is not constructible through TilingContextFaker
 * (tiling buffer is always allocated by .TilingData()); the OP_CHECK_NULL_WITH_CONTEXT
 * branch is defensive-only (framework contract).
 */

#include <gtest/gtest.h>
#include <iostream>
#include <map>
#include <string>
#include <vector>
#include "log/log.h"
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"
#include "exe_graph/runtime/tiling_context.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "platform/platform_infos_def.h"
#include "ut_op_util.h"

using namespace ut_util;
using namespace std;
using namespace ge;

class InplaceApplyAdaMaxTilingTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "InplaceApplyAdaMaxTilingTest SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "InplaceApplyAdaMaxTilingTest TearDown" << std::endl; }
};

static ge::graphStatus RunTilingFunc(const std::vector<gert::StorageShape>& inputShapes,
                                     const std::vector<ge::DataType>& inputDtypes)
{
    string compile_info_string = R"({
      "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                        "Intrinsic_fix_pipe_l0c2out": false,
                        "Intrinsic_data_move_l12ub": true,
                        "Intrinsic_data_move_l0c2ub": true,
                        "Intrinsic_data_move_out2l1_nd2nz": false,
                        "UB_SIZE": 253952, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                        "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                        "CORE_NUM": 64, "vector_core_cnt": 64, "socVersion": "Ascend950"}})";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    map<string, string> soc_version;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics, soc_version);

    fe::PlatFormInfos platform_info;
    platform_info.Init();

    string op_type("InplaceApplyAdaMax");
    EXPECT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    EXPECT_NE(tiling_func, nullptr);

    auto param = gert::TilingData::CreateCap(8192);
    auto workspace_size_holder = gert::ContinuousVector::Create<size_t>(8192);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holder.get());
    EXPECT_NE(param, nullptr);

    // InplaceApplyAdaMaxCompileInfo is an empty struct; a zero buffer stands in
    // for the compile-info slot required by the context slot layout.
    uint8_t compileInfoBuf[16] = {0};

    std::vector<gert::StorageShape*> shapePtrs;
    for (const auto& s : inputShapes) {
        shapePtrs.push_back(const_cast<gert::StorageShape*>(&s));
    }
    gert::StorageShape output0_shape = {{4, 2}, {4, 2}};
    gert::StorageShape output1_shape = {{4, 2}, {4, 2}};
    gert::StorageShape output2_shape = {{4, 2}, {4, 2}};

    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(9, 3)
                      .IrInstanceNum({1, 1, 1, 1, 1, 1, 1, 1, 1})
                      .InputShapes(shapePtrs)
                      .OutputShapes({&output0_shape, &output1_shape, &output2_shape})
                      .CompileInfo(compileInfoBuf)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, inputDtypes[0], ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, inputDtypes[1], ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, inputDtypes[2], ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, inputDtypes[3], ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, inputDtypes[4], ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(5, inputDtypes[5], ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(6, inputDtypes[6], ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(7, inputDtypes[7], ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(8, inputDtypes[8], ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, inputDtypes[0], ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, inputDtypes[0], ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, inputDtypes[0], ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();
    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    EXPECT_NE(tiling_context->GetPlatformInfo(), nullptr);
    // The context-returned PlatFormInfos is a distinct object whose impl may be
    // uninitialized; Init() here is required or SetPlatformRes silently no-ops.
    EXPECT_TRUE(tiling_context->GetPlatformInfo()->Init());
    tiling_context->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    return tiling_func(tiling_context);
}

static std::vector<gert::StorageShape> MakeShapes(const gert::Shape& varShape)
{
    // input order: var(0), m(1), v(2), beta1_power(3), lr(4), beta1(5), beta2(6), epsilon(7), grad(8)
    std::vector<gert::StorageShape> shapes;
    gert::StorageShape varS;
    varS.MutableOriginShape() = varShape;
    varS.MutableStorageShape() = varShape;
    shapes.push_back(varS);       // var
    shapes.push_back(varS);       // m
    shapes.push_back(varS);       // v
    for (int i = 0; i < 5; ++i) { // beta1_power / lr / beta1 / beta2 / epsilon: scalar [1]
        gert::Shape scalar = {1};
        gert::StorageShape s;
        s.MutableOriginShape() = scalar;
        s.MutableStorageShape() = scalar;
        shapes.push_back(s);
    }
    shapes.push_back(varS); // grad
    return shapes;
}

static std::vector<ge::DataType> MakeDtypes(ge::DataType dtype)
{
    return {dtype, dtype, dtype, dtype, dtype, dtype, dtype, dtype, dtype};
}

TEST_F(InplaceApplyAdaMaxTilingTest, tiling_fp32_legal)
{
    gert::Shape varShape = {4, 2, 1024, 2};
    EXPECT_EQ(RunTilingFunc(MakeShapes(varShape), MakeDtypes(ge::DT_FLOAT)), ge::GRAPH_SUCCESS);
}

TEST_F(InplaceApplyAdaMaxTilingTest, tiling_fp16_legal)
{
    gert::Shape varShape = {8, 16};
    EXPECT_EQ(RunTilingFunc(MakeShapes(varShape), MakeDtypes(ge::DT_FLOAT16)), ge::GRAPH_SUCCESS);
}

TEST_F(InplaceApplyAdaMaxTilingTest, tiling_var_dtype_int32_rejected)
{
    gert::Shape varShape = {4, 2, 1024, 2};
    auto dtypes = MakeDtypes(ge::DT_FLOAT);
    dtypes[0] = ge::DT_INT32; // var unsupported dtype
    EXPECT_EQ(RunTilingFunc(MakeShapes(varShape), dtypes), ge::GRAPH_FAILED);
}

TEST_F(InplaceApplyAdaMaxTilingTest, tiling_m_dtype_mismatch_rejected)
{
    gert::Shape varShape = {4, 2, 1024, 2};
    auto dtypes = MakeDtypes(ge::DT_FLOAT);
    dtypes[1] = ge::DT_FLOAT16; // m inconsistent with var
    EXPECT_EQ(RunTilingFunc(MakeShapes(varShape), dtypes), ge::GRAPH_FAILED);
}

TEST_F(InplaceApplyAdaMaxTilingTest, tiling_scalar_shape_two_rejected)
{
    gert::Shape varShape = {4, 2, 1024, 2};
    auto shapes = MakeShapes(varShape);
    gert::Shape notScalar = {2}; // beta1_power shape (2,), I-004 regression pin
    shapes[3].MutableOriginShape() = notScalar;
    shapes[3].MutableStorageShape() = notScalar;
    EXPECT_EQ(RunTilingFunc(shapes, MakeDtypes(ge::DT_FLOAT)), ge::GRAPH_FAILED);
}

TEST_F(InplaceApplyAdaMaxTilingTest, tiling_m_shape_mismatch_rejected)
{
    gert::Shape varShape = {4, 2, 1024, 2};
    auto shapes = MakeShapes(varShape);
    gert::Shape other = {4, 2, 1024, 3}; // m dim mismatch vs var
    shapes[1].MutableOriginShape() = other;
    shapes[1].MutableStorageShape() = other;
    EXPECT_EQ(RunTilingFunc(shapes, MakeDtypes(ge::DT_FLOAT)), ge::GRAPH_FAILED);
}
