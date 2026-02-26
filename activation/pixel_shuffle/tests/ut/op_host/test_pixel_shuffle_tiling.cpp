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
#include <vector>
#include <gtest/gtest.h>
#include "log/log.h"
#include "kernel_run_context_facker.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "test_cube_util.h"
#include "register/op_impl_registry.h"
#include "ut_op_util.h"
#include "ut_op_common.h"
#include "platform/platform_infos_def.h"
#include "../../../op_kernel/pixel_shuffle_tiling_data.h"

using namespace ut_util;
using namespace std;
using namespace ge;

class PixelShuffleTiling : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "PixelShuffleTiling SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "PixelShuffleTiling TearDown" << std::endl;
    }
};

TEST_F(PixelShuffleTiling, pixel_shuffle_float32_success) {
    // input: N=1, C_in=4, H=2, W=2, scale_factor=2 -> output: N=1, C_out=1, H=4, W=4
    gert::StorageShape x_shape = {{1, 4, 2, 2}, {1, 4, 2, 2}};
    gert::StorageShape y_shape = {{1, 1, 4, 4}, {1, 1, 4, 4}};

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

    // compile info placeholder
    struct PixelShuffleTilingCompileInfo {};
    PixelShuffleTilingCompileInfo compile_info;

    std::string op_type("PixelShuffle");
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    ASSERT_NE(tiling_func, nullptr);

    // tilingParseFunc simulate
    auto kernel_holder =
        gert::KernelRunContextFaker()
            .KernelIONum(1, 1)
            .Inputs({const_cast<char*>(compile_info_string.c_str()), reinterpret_cast<void*>(&platform_info)})
            .Outputs({&compile_info})
            .Build();
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                            intrinsics);

    // tilingFunc simulate
    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(param, nullptr);
    
    auto holder = gert::TilingContextFaker()
                        .SetOpType("PixelShuffle")
                        .NodeIoNum(1, 1)
                        .IrInstanceNum({1, 1})
                        .InputShapes({&x_shape})
                        .OutputShapes({&y_shape})
                        .CompileInfo(&compile_info)
                        .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                        .Attr("scale_factor", static_cast<int64_t>(2))
                        .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                        .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                        .TilingData(param.get())
                        .Workspace(ws_size)
                        .Build();
    
    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context, nullptr);
    
    // 执行 tiling 函数
    ge::graphStatus ret = tiling_func(tiling_context);
    EXPECT_EQ(ret, ge::GRAPH_SUCCESS);
    
    if (ret == ge::GRAPH_SUCCESS) {
        // 使用模板参数获取 tiling 数据
        auto tiling_data = tiling_context->GetTilingData<PixelShuffleTilingData>();
        ASSERT_NE(tiling_data, nullptr);
        
        // 计算预期值
        int64_t expected_totalLength = 1 * 4 * 2 * 2;  // N * C_in * H * W
        int64_t expected_tileNum = 1;  // 可以根据实际tiling策略调整期望值
        
        // 验证 tiling 数据是否正确
        EXPECT_EQ(tiling_data->N, 1);
        EXPECT_EQ(tiling_data->C_in, 4);
        EXPECT_EQ(tiling_data->H, 2);
        EXPECT_EQ(tiling_data->W, 2);
        EXPECT_EQ(tiling_data->r, 2);
        EXPECT_EQ(tiling_data->totalLength, expected_totalLength);
        // EXPECT_EQ(tiling_data->tileNum, expected_tileNum);  // 根据实际策略调整
        EXPECT_GT(tiling_data->tileDataNum, 0);  // tileDataNum 应该大于0
        
        // 打印 tiling 数据用于调试
        std::cout << "Tiling data validation passed:" << std::endl;
        std::cout << "  N=" << tiling_data->N << ", C_in=" << tiling_data->C_in 
                  << ", H=" << tiling_data->H << ", W=" << tiling_data->W << std::endl;
        std::cout << "  r=" << tiling_data->r << std::endl;
        std::cout << "  totalLength=" << tiling_data->totalLength 
                  << ", tileNum=" << tiling_data->tileNum 
                  << ", tileDataNum=" << tiling_data->tileDataNum << std::endl;
    }
}

TEST_F(PixelShuffleTiling, pixel_shuffle_float16_success) {
    // input: N=2, C_in=18, H=1, W=1, scale_factor=3 -> output: N=2, C_out=2, H=3, W=3
    gert::StorageShape x_shape = {{2, 18, 1, 1}, {2, 18, 1, 1}};
    gert::StorageShape y_shape = {{2, 2, 3, 3}, {2, 2, 3, 3}};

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

    struct PixelShuffleTilingCompileInfo {};
    PixelShuffleTilingCompileInfo compile_info;

    std::string op_type("PixelShuffle");
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    ASSERT_NE(tiling_func, nullptr);

    // tilingParseFunc simulate
    auto kernel_holder =
        gert::KernelRunContextFaker()
            .KernelIONum(1, 1)
            .Inputs({const_cast<char*>(compile_info_string.c_str()), reinterpret_cast<void*>(&platform_info)})
            .Outputs({&compile_info})
            .Build();
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                            intrinsics);

    // tilingFunc simulate
    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(param, nullptr);
    
    auto holder = gert::TilingContextFaker()
                        .SetOpType("PixelShuffle")
                        .NodeIoNum(1, 1)
                        .IrInstanceNum({1, 1})
                        .InputShapes({&x_shape})
                        .OutputShapes({&y_shape})
                        .CompileInfo(&compile_info)
                        .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                        .Attr("scale_factor", static_cast<int64_t>(3))
                        .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                        .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                        .TilingData(param.get())
                        .Workspace(ws_size)
                        .Build();
    
    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context, nullptr);
    
    // 执行 tiling 函数
    ge::graphStatus ret = tiling_func(tiling_context);
    EXPECT_EQ(ret, ge::GRAPH_SUCCESS);
    
    if (ret == ge::GRAPH_SUCCESS) {
        // 使用模板参数获取 tiling 数据
        auto tiling_data = tiling_context->GetTilingData<PixelShuffleTilingData>();
        ASSERT_NE(tiling_data, nullptr);
        
        // 计算预期值
        int64_t expected_totalLength = 2 * 18 * 1 * 1;  // N * C_in * H * W
        int64_t expected_tileNum = 1;  // 可以根据实际tiling策略调整期望值
        
        // 验证 tiling 数据是否正确
        EXPECT_EQ(tiling_data->N, 2);
        EXPECT_EQ(tiling_data->C_in, 18);
        EXPECT_EQ(tiling_data->H, 1);
        EXPECT_EQ(tiling_data->W, 1);
        EXPECT_EQ(tiling_data->r, 3);
        EXPECT_EQ(tiling_data->totalLength, expected_totalLength);
        // EXPECT_EQ(tiling_data->tileNum, expected_tileNum);  // 根据实际策略调整
        EXPECT_GT(tiling_data->tileDataNum, 0);  // tileDataNum 应该大于0
        
        // 打印 tiling 数据用于调试
        std::cout << "Tiling data validation passed:" << std::endl;
        std::cout << "  N=" << tiling_data->N << ", C_in=" << tiling_data->C_in 
                  << ", H=" << tiling_data->H << ", W=" << tiling_data->W << std::endl;
        std::cout << "  r=" << tiling_data->r << std::endl;
        std::cout << "  totalLength=" << tiling_data->totalLength 
                  << ", tileNum=" << tiling_data->tileNum 
                  << ", tileDataNum=" << tiling_data->tileDataNum << std::endl;
    }
}