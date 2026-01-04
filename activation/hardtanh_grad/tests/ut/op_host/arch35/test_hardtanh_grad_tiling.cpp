// /**
//  * Copyright (c) 2025 Huawei Technologies Co., Ltd.
//  * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
//  * CANN Open Software License Agreement Version 2.0 (the "License").
//  * Please refer to the License for details. You may not use this file except in compliance with the License.
//  * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
//  * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
//  * See LICENSE in the root of the software repository for the full text of the License.
//  */

// #include <iostream>
// #include <vector>
// #include <gtest/gtest.h>
// #include "log/log.h"
// #include "kernel_run_context_facker.h"
// #include "array_ops.h"
// #include "ut_op_util.h"
// #include "../../../../op_host/arch35/hardtanh_grad_tiling_arch35.h"
// #include "exe_graph/runtime/storage_format.h"
// #include "exe_graph/runtime/storage_shape.h"
// #include "test_cube_util.h"
// #include "atvoss/elewise/elewise_tiling.h"

// using namespace ut_util;
// using namespace std;
// using namespace ge;

// class HardtanhGradTiling : public testing::Test {
//  protected:
//   static void SetUpTestCase() {
//     std::cout << "HardtanhGradTiling SetUp" << std::endl;
//   }

//   static void TearDownTestCase() {
//     std::cout << "HardtanhGradTiling TearDown" << std::endl;
//   }
// };

// static string TilingData2Str(const gert::TilingData *tiling_data) {
//   auto data = tiling_data->GetData();
//   string result;
//   for (size_t i = 0; i < tiling_data->GetDataSize(); i += sizeof(int64_t)) {
//     result += std::to_string((reinterpret_cast<const int64_t *>(tiling_data->GetData())[i / sizeof(int64_t)]));
//     result += " ";
//   }

//   return result;
// }

// // TEST_F(HardtanhGradTiling, test_tiling_fp16_001) {
// //     std::string op_type("HardtanhGrad");
// //     ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
// //     auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;

// //     // tilingFunc simulate
// //     auto param = gert::TilingData::CreateCap(4096);
// //     ASSERT_NE(param, nullptr);
// //     auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
// //     auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
// //     gert::StorageShape Shape = {{1, 64, 2, 64}, {1, 64, 2, 64}};
// //     Ops::Base::ElewiseCompileInfo compile_info;
// //     compile_info.coreNum = 64;
// //     compile_info.ubSize = 262144;

// //     auto holder = gert::TilingContextFaker()
// //                       .NodeIoNum(2, 1)
// //                       .IrInstanceNum({1, 1})
// //                       .InputShapes({&Shape, &Shape})
// //                       .OutputShapes({&Shape})
// //                       .CompileInfo(&compile_info)
// //                       .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
// //                       .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
// //                       .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
// //                       .NodeAttrs({{"min_val", Ops::NN::AnyValue::CreateFrom<float>(-2.0)}})
// //                       .NodeAttrs({{"max_val", Ops::NN::AnyValue::CreateFrom<float>(1.0)}})
// //                       .TilingData(param.get())
// //                       .Workspace(ws_size)
// //                       .Build();
// //     gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
// //     // ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);

// //     // workspaces nullptr return failed
// //     EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
// //     // todo check tiling result
// //     auto tiling_key = tiling_context->GetTilingKey();
// //     std::cout << tiling_key << std::endl;
// //     // ASSERT_EQ(tiling_key, 101); // 依靠模板tilingekey
// //     auto tiling_data_result = TilingData2Str(tiling_context->GetRawTilingData());
// //     ASSERT_EQ(tiling_data_result, "1 8192 4096 2 6400 1 1 4096 4096 6400 1065353216 ");
// // }

// // TEST_F(HardtanhGradTiling, test_tiling_bf16_002) {
// //     std::string op_type("HardtanhGrad");
// //     ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
// //     auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;

// //     // tilingFunc simulate
// //     auto param = gert::TilingData::CreateCap(4096);
// //     ASSERT_NE(param, nullptr);
// //     auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
// //     auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
// //     gert::StorageShape Shape = {{1, 64, 2, 64}, {1, 64, 2, 64}}; 
// //     Ops::Base::ElewiseCompileInfo compile_info;
// //     compile_info.coreNum = 64;
// //     compile_info.ubSize = 262144;

// //     auto holder = gert::TilingContextFaker()
// //                       .NodeIoNum(2, 1)
// //                       .IrInstanceNum({1, 1})
// //                       .InputShapes({&Shape, &Shape})
// //                       .OutputShapes({&Shape})
// //                       .CompileInfo(&compile_info)
// //                       .NodeInputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
// //                       .NodeInputTd(1, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
// //                       .NodeOutputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
// //                       .NodeAttrs({{"min_val", Ops::NN::AnyValue::CreateFrom<float>(-1.0)}})
// //                       .NodeAttrs({{"max_val", Ops::NN::AnyValue::CreateFrom<float>(2.0)}})
// //                       .TilingData(param.get())
// //                       .Workspace(ws_size)
// //                       .Build();
// //     gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
// //     // ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);

// //     // workspaces nullptr return failed
// //     EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
// //     // todo check tiling result
// //     // auto tiling_key = tiling_context->GetTilingKey();
// //     // ASSERT_EQ(tiling_key, 102);
// //     auto tiling_data_result = TilingData2Str(tiling_context->GetRawTilingData());
// //     ASSERT_EQ(tiling_data_result, "1 8192 4096 2 6400 1 1 4096 4096 6400 1073741824 ");
// // }

// // TEST_F(HardtanhGradTiling, test_tiling_fp32_003) {
// //     std::string op_type("HardtanhGrad");
// //     ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
// //     auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;

// //     // tilingFunc simulate
// //     auto param = gert::TilingData::CreateCap(4096);
// //     ASSERT_NE(param, nullptr);
// //     auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
// //     auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
// //     gert::StorageShape Shape = {{1, 64, 2, 64}, {1, 64, 2, 64}};
// //     Ops::Base::ElewiseCompileInfo compile_info;
// //     compile_info.coreNum = 64;
// //     compile_info.ubSize = 262144;

// //     auto holder = gert::TilingContextFaker()
// //                       .NodeIoNum(2, 1)
// //                       .IrInstanceNum({1, 1})
// //                       .InputShapes({&Shape, &Shape})
// //                       .OutputShapes({&Shape})
// //                       .CompileInfo(&compile_info)
// //                       .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
// //                       .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
// //                       .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
// //                       .NodeAttrs({{"min_val", Ops::NN::AnyValue::CreateFrom<float>(-2.0)}})
// //                       .NodeAttrs({{"max_val", Ops::NN::AnyValue::CreateFrom<float>(2.0)}})
// //                       .TilingData(param.get())
// //                       .Workspace(ws_size)
// //                       .Build();
// //     gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
// //     // ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);

// //     // workspaces nullptr return failed
// //     EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
// //     // todo check tiling result
// //     // auto tiling_key = tiling_context->GetTilingKey();
// //     // ASSERT_EQ(tiling_key, 103);
// //     auto tiling_data_result = TilingData2Str(tiling_context->GetRawTilingData());
// //     ASSERT_EQ(tiling_data_result, "1 8192 4096 2 7168 1 1 4096 4096 7168 1073741824 ");
// // }

// TEST_F(HardtanhGradTiling, test_tiling_failed_dtype_input_diff_004) {
//     std::string op_type("HardtanhGrad");
//     ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
//     auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;

//     // tilingFunc simulate
//     auto param = gert::TilingData::CreateCap(4096);
//     ASSERT_NE(param, nullptr);
//     auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
//     auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
//     gert::StorageShape Shape = {{1, 64, 2, 64}, {1, 64, 2, 64}};
//     Ops::Base::ElewiseCompileInfo compile_info;
//     compile_info.coreNum = 64;
//     compile_info.ubSize = 262144;

//     auto holder = gert::TilingContextFaker()
//                       .NodeIoNum(2, 1)
//                       .IrInstanceNum({1, 1})
//                       .InputShapes({&Shape, &Shape})
//                       .OutputShapes({&Shape})
//                       .CompileInfo(&compile_info)
//                       .NodeInputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
//                       .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
//                       .NodeOutputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
//                       .NodeAttrs({{"min_val", Ops::NN::AnyValue::CreateFrom<float>(-200.0)}})
//                       .NodeAttrs({{"max_val", Ops::NN::AnyValue::CreateFrom<float>(200.0)}})
//                       .TilingData(param.get())
//                       .Workspace(ws_size)
//                       .Build();
//     gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();

//     // workspaces nullptr return failed
//     EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_FAILED);
// }

// TEST_F(HardtanhGradTiling, test_tiling_failed_dtype_input_output_diff_005) {
//     std::string op_type("HardtanhGrad");
//     ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
//     auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;

//     // tilingFunc simulate
//     auto param = gert::TilingData::CreateCap(4096);
//     ASSERT_NE(param, nullptr);
//     auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
//     auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
//     gert::StorageShape Shape = {{1, 64, 2, 64}, {1, 64, 2, 64}};
//     Ops::Base::ElewiseCompileInfo compile_info;
//     compile_info.coreNum = 64;
//     compile_info.ubSize = 262144;

//     auto holder = gert::TilingContextFaker()
//                       .NodeIoNum(2, 1)
//                       .IrInstanceNum({1, 1})
//                       .InputShapes({&Shape, &Shape})
//                       .OutputShapes({&Shape})
//                       .CompileInfo(&compile_info)
//                       .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
//                       .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
//                       .NodeOutputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
//                       .NodeAttrs({{"min_val", Ops::NN::AnyValue::CreateFrom<float>(-5.0)}})
//                       .NodeAttrs({{"max_val", Ops::NN::AnyValue::CreateFrom<float>(5.0)}})
//                       .TilingData(param.get())
//                       .Workspace(ws_size)
//                       .Build();
//     gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();

//     // workspaces nullptr return failed
//     EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_FAILED);
// }

// TEST_F(HardtanhGradTiling, test_tiling_failed_shape_input_diff_006) {
//     std::string op_type("HardtanhGrad");
//     ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
//     auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;

//     // tilingFunc simulate
//     auto param = gert::TilingData::CreateCap(4096);
//     ASSERT_NE(param, nullptr);
//     auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
//     auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
//     gert::StorageShape Shape = {{1, 64, 2, 64}, {1, 64, 2, 64}};
//     gert::StorageShape Shape2 = {{1, 64, 2, 32}, {1, 64, 2, 32}};
//     Ops::Base::ElewiseCompileInfo compile_info;
//     compile_info.coreNum = 64;
//     compile_info.ubSize = 262144;

//     auto holder = gert::TilingContextFaker()
//                       .NodeIoNum(2, 1)
//                       .IrInstanceNum({1, 1})
//                       .InputShapes({&Shape, &Shape2})
//                       .OutputShapes({&Shape})
//                       .CompileInfo(&compile_info)
//                       .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
//                       .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
//                       .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
//                       .TilingData(param.get())
//                       .Workspace(ws_size)
//                       .Build();
//     gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();

//     // workspaces nullptr return failed
//     EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_FAILED);
// }

// TEST_F(HardtanhGradTiling, test_tiling_failed_shape_input_output_diff_007) {
//     std::string op_type("HardtanhGrad");
//     ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
//     auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;

//     // tilingFunc simulate
//     auto param = gert::TilingData::CreateCap(4096);
//     ASSERT_NE(param, nullptr);
//     auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
//     auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
//     gert::StorageShape Shape = {{1, 64, 2, 64}, {1, 64, 2, 64}};
//     gert::StorageShape Shape2 = {{1, 64, 2, 32}, {1, 64, 2, 32}};
//     Ops::Base::ElewiseCompileInfo compile_info;
//     compile_info.coreNum = 64;
//     compile_info.ubSize = 262144;

//     auto holder = gert::TilingContextFaker()
//                       .NodeIoNum(2, 1)
//                       .IrInstanceNum({1, 1})
//                       .InputShapes({&Shape, &Shape})
//                       .OutputShapes({&Shape2})
//                       .CompileInfo(&compile_info)
//                       .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
//                       .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
//                       .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
//                       .TilingData(param.get())
//                       .Workspace(ws_size)
//                       .Build();
//     gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();

//     // workspaces nullptr return failed
//     EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_FAILED);
// }

// TEST_F(HardtanhGradTiling, test_tiling_failed_empty_tensor_008) {
//     std::string op_type("HardtanhGrad");
//     ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
//     auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;

//     // tilingFunc simulate
//     auto param = gert::TilingData::CreateCap(4096);
//     ASSERT_NE(param, nullptr);
//     auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
//     auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
//     gert::StorageShape Shape = {{1, 0, 2, 64}, {1, 0, 2, 64}};
//     Ops::Base::ElewiseCompileInfo compile_info;
//     compile_info.coreNum = 64;
//     compile_info.ubSize = 262144;

//     auto holder = gert::TilingContextFaker()
//                       .NodeIoNum(2, 1)
//                       .IrInstanceNum({1, 1})
//                       .InputShapes({&Shape, &Shape})
//                       .OutputShapes({&Shape})
//                       .CompileInfo(&compile_info)
//                       .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
//                       .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
//                       .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
//                       .TilingData(param.get())
//                       .Workspace(ws_size)
//                       .Build();
//     gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();

//     // workspaces nullptr return failed
//     EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_FAILED);
// }

// TEST_F(HardtanhGradTiling, test_tiling_failed_unsupport_input_009) {
//     std::string op_type("HardtanhGrad");
//     ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
//     auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;

//     // tilingFunc simulate
//     auto param = gert::TilingData::CreateCap(4096);
//     ASSERT_NE(param, nullptr);
//     auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
//     auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
//     gert::StorageShape Shape = {{1, 0, 2, 64}, {1, 0, 2, 64}};
//     Ops::Base::ElewiseCompileInfo compile_info;
//     compile_info.coreNum = 64;
//     compile_info.ubSize = 262144;

//     auto holder = gert::TilingContextFaker()
//                       .NodeIoNum(2, 1)
//                       .IrInstanceNum({1, 1})
//                       .InputShapes({&Shape, &Shape})
//                       .OutputShapes({&Shape})
//                       .CompileInfo(&compile_info)
//                       .NodeInputTd(0, ge::DT_DOUBLE, ge::FORMAT_ND, ge::FORMAT_ND)
//                       .NodeInputTd(1, ge::DT_DOUBLE, ge::FORMAT_ND, ge::FORMAT_ND)
//                       .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
//                       .TilingData(param.get())
//                       .Workspace(ws_size)
//                       .Build();
//     gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();

//     // workspaces nullptr return failed
//     EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_FAILED);
// }

// TEST_F(HardtanhGradTiling, test_tiling_failed_unsupport_output_010) {
//     std::string op_type("HardtanhGrad");
//     ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
//     auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;

//     // tilingFunc simulate
//     auto param = gert::TilingData::CreateCap(4096);
//     ASSERT_NE(param, nullptr);
//     auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
//     auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
//     gert::StorageShape Shape = {{1, 0, 2, 64}, {1, 0, 2, 64}};
//     Ops::Base::ElewiseCompileInfo compile_info;
//     compile_info.coreNum = 64;
//     compile_info.ubSize = 262144;

//     auto holder = gert::TilingContextFaker()
//                       .NodeIoNum(2, 1)
//                       .IrInstanceNum({1, 1})
//                       .InputShapes({&Shape, &Shape})
//                       .OutputShapes({&Shape})
//                       .CompileInfo(&compile_info)
//                       .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
//                       .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
//                       .NodeOutputTd(0, ge::DT_DOUBLE, ge::FORMAT_ND, ge::FORMAT_ND)
//                       .TilingData(param.get())
//                       .Workspace(ws_size)
//                       .Build();
//     gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();

//     // workspaces nullptr return failed
//     EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_FAILED);
// }