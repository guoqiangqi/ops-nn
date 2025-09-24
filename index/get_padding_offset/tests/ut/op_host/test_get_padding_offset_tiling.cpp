/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_get_padding_offset_tiling.cpp
 * \brief
 */

#include <gtest/gtest.h>
#include <iostream>
#include <vector>
#include "log/log.h"
#include "kernel_run_context_facker.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "test_cube_util.h"
#include "register/op_impl_registry.h"
#include "ut_op_util.h"
#include "ut_op_common.h"
#include "platform/platform_infos_def.h"

class GetPaddingOffsetTiling : public testing::Test
{
protected:
    static void SetUpTestCase()
    {
        std::cout << "GetPaddingOffsetTiling SetUp" << std::endl;
    }
    static void TearDownTestCase()
    {
        std::cout << "GetPaddingOffsetTiling TearDown" << std::endl;
    }
};

struct Tiling4GetPaddingOffsetCompileInfo {
    uint32_t coreNum;
    uint64_t ubSize;
    uint32_t sysWorkspaceSize;
};

template <typename T>
void TilingTest(
    std::string opName, std::initializer_list<int64_t>& inputIdsShape,
    std::initializer_list<int64_t>& cumOffsetsNowShape, std::initializer_list<int64_t>& tokenNumShape,
    std::initializer_list<int64_t>& seqLenShape, std::initializer_list<int64_t>& xRemovePaddingShape,
    std::initializer_list<int64_t>& cumOffsetsOutShape, std::initializer_list<int64_t>& paddingOffsetShape,
    const int32_t inputNum, const int32_t outputNum, ge::Format format, const ge::graphStatus status)
{
    std::string op_type(opName);
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;
    string compile_info_string = R"({
                                    "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                                    "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true, 
                                    "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                                    "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                                    "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                                    "CORE_NUM": 48}
                                    })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);
    // platform info
    fe::PlatFormInfos platform_info;
    platform_info.Init();
    // compile info
    Tiling4GetPaddingOffsetCompileInfo compile_info;
    // tilingParseFunc simulate
    auto kernel_holder =
        gert::KernelRunContextFaker()
            .KernelIONum(2, 1)
            .Inputs({const_cast<char*>(compile_info_string.c_str()), reinterpret_cast<void*>(&platform_info)})
            .Outputs({&compile_info})
            .Build();

    ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes(
        "AICoreintrinsicDtypeMap", intrinsics);
    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);
    // tilingFunc simulate
    auto param = gert::TilingData::CreateCap(4096);
    ASSERT_NE(param, nullptr);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    gert::StorageShape input_ids = {inputIdsShape, inputIdsShape};
    gert::StorageShape cum_offsets_now = {cumOffsetsNowShape, cumOffsetsNowShape};
    gert::StorageShape token_num = {tokenNumShape, tokenNumShape};
    gert::StorageShape seq_len = {seqLenShape, seqLenShape};
    gert::StorageShape x_remove_padding = {xRemovePaddingShape, xRemovePaddingShape};
    gert::StorageShape cum_offsets_out = {cumOffsetsOutShape, cumOffsetsOutShape};
    gert::StorageShape padding_offset = {paddingOffsetShape, paddingOffsetShape};
    std::vector<uint32_t> irInstanceNum(inputNum, 1);

    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(inputNum, outputNum)
                      .IrInstanceNum(irInstanceNum)
                      .InputShapes({&input_ids, &cum_offsets_now, &token_num, &seq_len})
                      .OutputShapes({&x_remove_padding, &cum_offsets_out, &padding_offset})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_INT64, format, format)
                      .NodeInputTd(1, ge::DT_INT32, format, format)
                      .NodeInputTd(2, ge::DT_INT64, format, format)
                      .NodeInputTd(3, ge::DT_INT32, format, format)
                      .NodeOutputTd(0, ge::DT_INT64, format, format)
                      .NodeOutputTd(1, ge::DT_INT32, format, format)
                      .NodeOutputTd(2, ge::DT_INT32, format, format)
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
    EXPECT_EQ(tiling_func(tiling_context), status);
}

TEST_F(GetPaddingOffsetTiling, GetPaddingOffsetTiling_test_case0)
{
    std::initializer_list<int64_t> inputIdsShape = {3, 512};
    std::initializer_list<int64_t> cumOffsetsNowShape = {3, 1};
    std::initializer_list<int64_t> tokenNumShape = {1, 1};
    std::initializer_list<int64_t> seqLenShape = {3, 1};
    std::initializer_list<int64_t> xRemovePaddingShape = {1, 3 * 512};
    std::initializer_list<int64_t> cumOffsetsOutShape = {3, 1};
    std::initializer_list<int64_t> paddingOffsetShape = {1, 3 * 512};
    const ge::graphStatus status = ge::GRAPH_SUCCESS;
    TilingTest<int64_t>(
        "GetPaddingOffset", inputIdsShape, cumOffsetsNowShape, tokenNumShape, seqLenShape, xRemovePaddingShape,
        cumOffsetsOutShape, paddingOffsetShape, 4, 3, ge::FORMAT_ND, status);
}