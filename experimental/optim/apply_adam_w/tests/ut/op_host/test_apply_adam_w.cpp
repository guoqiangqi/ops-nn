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
 
 using namespace ut_util;
 using namespace std;
 using namespace ge;
 
 class ApplyAdamWTilingTest : public testing::Test {
 protected:
     static void SetUpTestCase()
     {
         std::cout << "ApplyAdamWTilingTest SetUp" << std::endl;
     }
 
     static void TearDownTestCase()
     {
         std::cout << "ApplyAdamWTilingTest TearDown" << std::endl;
     }
 };
 
 static void RunTilingTest(ge::DataType dtype)
 {
     // input shapes: var, m, v, grad, max_grad_norm are broadcast tensors; beta/lr/epsilon are scalar
     gert::StorageShape var_shape = {{1, 2, 8, 16}, {1, 2, 8, 16}};
     gert::StorageShape scalar_shape = {{1}, {1}};
     
     // output shapes: var_out, m_out, v_out
     gert::StorageShape output_shape = {{1, 2, 8, 16}, {1, 2, 8, 16}};
 
     string compile_info_string = R"({
              "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                                "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true, "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                                "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                                "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                                "CORE_NUM": 48}
                              })";
     map<string, string> soc_infos;
     map<string, string> aicore_spec;
     map<string, string> intrinsics;
     GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);
 
     fe::PlatFormInfos platform_info;
     platform_info.Init();
 
     struct ApplyAdamWCompileInfo {};
     ApplyAdamWCompileInfo compile_info;
 
     std::string op_type("ApplyAdamW");
     auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
 
     // tilingParseFunc simulate
     auto kernel_holder =
         gert::KernelRunContextFaker()
             .KernelIONum(2, 1)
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
                       .SetOpType("ApplyAdamW")
                       .NodeIoNum(12, 3) // 12个输入，3个输出
                       .IrInstanceNum({1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1})
                       .InputShapes({&var_shape, &var_shape, &var_shape,
                                     &scalar_shape, &scalar_shape, &scalar_shape,
                                     &scalar_shape, &scalar_shape, &scalar_shape,
                                     &scalar_shape, &var_shape, &var_shape})
                       .OutputShapes({&output_shape, &output_shape, &output_shape})
                       .CompileInfo(&compile_info)
                       .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                       .NodeInputTd(0, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                       .NodeInputTd(1, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                       .NodeInputTd(2, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                       .NodeInputTd(3, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                       .NodeInputTd(4, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                       .NodeInputTd(5, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                       .NodeInputTd(6, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                       .NodeInputTd(7, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                       .NodeInputTd(8, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                       .NodeInputTd(9, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                       .NodeInputTd(10, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                       .NodeInputTd(11, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                       .NodeOutputTd(0, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                       .NodeOutputTd(1, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                       .NodeOutputTd(2, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                       .TilingData(param.get())
                       .Workspace(ws_size)
                       .Build();
     gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
     ASSERT_NE(tiling_context, nullptr);
     EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
 }
 
 TEST_F(ApplyAdamWTilingTest, apply_adam_w_float32_success) {
     RunTilingTest(ge::DT_FLOAT);
 }
 
 TEST_F(ApplyAdamWTilingTest, apply_adam_w_float16_success) {
     RunTilingTest(ge::DT_FLOAT16);
 }
 
 TEST_F(ApplyAdamWTilingTest, apply_adam_w_bf16_success) {
     RunTilingTest(ge::DT_BF16);
 }