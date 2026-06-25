/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <gtest/gtest.h>
#include "register/op_impl_registry.h"
#include "kernel_run_context_facker.h"
#include "../../../op_graph/apply_adagrad_dad_proto.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "log/log.h"
#include "platform/platform_info.h"
#include "platform/platform_infos_def.h"

class ApplyAdagradDADTilingTest : public testing::Test {
 protected:
  static void SetUpTestCase() {
    std::cout << "ApplyAdagradDAD Tiling SetUp" << std::endl;
  }

  static void TearDownTestCase() {
    std::cout << "ApplyAdagradDAD Tiling TearDown" << std::endl;
  }

  static void InitPlatform(fe::PlatFormInfos &platformInfo) {
    platformInfo.Init();
    std::map<std::string, std::string> socInfos = {{"ai_core_cnt", "64"}, {"ub_size", "245760"}};
    platformInfo.SetPlatformRes("SoCInfo", socInfos);
    std::map<std::string, std::string> aicoreSpec = {{"ub_size", "245760"}};
    platformInfo.SetPlatformRes("AICoreSpec", aicoreSpec);
    platformInfo.SetCoreNumByCoreType("AICore");
  }
};

static void DoTilingTest(ge::DataType varDtype, ge::DataType gsDtype,
                         const gert::Shape &varShape, bool useLocking) {
  fe::PlatFormInfos platformInfo;
  ApplyAdagradDADTilingTest::InitPlatform(platformInfo);

  auto tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("ApplyAdagradDAD")->tiling;
  ASSERT_NE(tilingFunc, nullptr);

  auto param = gert::TilingData::CreateCap(8192);
  ASSERT_NE(param, nullptr);
  auto workspaceSizeHolder = gert::ContinuousVector::Create<size_t>(32);
  auto wsSize = reinterpret_cast<gert::ContinuousVector *>(workspaceSizeHolder.get());

  gert::Shape scalarShape = {1};

  auto holder = gert::TilingContextFaker()
                    .NodeIoNum(8, 3)
                    .IrInstanceNum({1, 1, 1, 1, 1, 1, 1, 1})
                    .InputShapes({&varShape, &varShape, &varShape, &varShape,
                                  &scalarShape, &scalarShape, &scalarShape, &scalarShape})
                    .OutputShapes({&varShape, &varShape, &varShape})
                    .PlatformInfo(reinterpret_cast<char *>(&platformInfo))
                    .NodeInputTd(0, varDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeInputTd(1, varDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeInputTd(2, varDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeInputTd(3, varDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeInputTd(4, varDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeInputTd(5, varDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeInputTd(6, varDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeInputTd(7, gsDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeOutputTd(0, varDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeOutputTd(1, varDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeOutputTd(2, varDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeAttrs({{"use_locking", ge::AnyValue::CreateFrom<bool>(useLocking)}})
                    .TilingData(param.get())
                    .Workspace(wsSize)
                    .Build();

  gert::TilingContext *tilingContext = holder.GetContext<gert::TilingContext>();
  ASSERT_NE(tilingContext->GetPlatformInfo(), nullptr);
  EXPECT_EQ(tilingFunc(tilingContext), ge::GRAPH_SUCCESS);
}

TEST_F(ApplyAdagradDADTilingTest, tiling_fp32_int32_1d_test) {
  gert::Shape varShape = {{1024}, {1024}};
  DoTilingTest(ge::DT_FLOAT, ge::DT_INT32, varShape, false);
}

TEST_F(ApplyAdagradDADTilingTest, tiling_fp16_int64_2d_test) {
  gert::Shape varShape = {{8, 128}, {8, 128}};
  DoTilingTest(ge::DT_FLOAT16, ge::DT_INT64, varShape, false);
}

TEST_F(ApplyAdagradDADTilingTest, tiling_bf16_int64_3d_test) {
  gert::Shape varShape = {{4, 3, 4}, {4, 3, 4}};
  DoTilingTest(ge::DT_BF16, ge::DT_INT64, varShape, false);
}

TEST_F(ApplyAdagradDADTilingTest, tiling_fp32_use_locking_test) {
  gert::Shape varShape = {{256}, {256}};
  DoTilingTest(ge::DT_FLOAT, ge::DT_INT32, varShape, true);
}

TEST_F(ApplyAdagradDADTilingTest, tiling_empty_tensor_test) {
  gert::Shape varShape = {{0}, {0}};
  DoTilingTest(ge::DT_FLOAT, ge::DT_INT32, varShape, false);
}
