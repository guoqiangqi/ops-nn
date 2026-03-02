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
 * \file sync_bn_training_update_tiling.cpp
 * \brief
 */

#include <gtest/gtest.h>
#include <iostream>
#include <fstream>
#include <vector>
#include <cstdio>
#include <string>
#include "log/log.h"
#include "log/log.h"
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "platform/platform_infos_def.h"
#include "ut_op_util.h"

using namespace ut_util;
using namespace std;
using namespace ge;

class SyncBNTrainingUpdateTiling : public testing::Test {
 protected:
  static void SetUpTestCase() {
    std::cout << "SyncBNTrainingUpdateTiling SetUp" << std::endl;
  }

  static void TearDownTestCase() {
    std::cout << "SyncBNTrainingUpdateTiling TearDown" << std::endl;
  }
};

static string TilingData2Str(const gert::TilingData *tiling_data) {
  auto data = tiling_data->GetData();
  string result;
  for (size_t i = 0; i < tiling_data->GetDataSize(); i += sizeof(int64_t)) {
    result += std::to_string((reinterpret_cast<const int64_t *>(tiling_data->GetData())[i / sizeof(int64_t)]));
    result += " ";
  }

  return result;
}

TEST_F(SyncBNTrainingUpdateTiling, SyncBNTrainingUpdaeTiling_001) {
    std::string op_type("SyncBNTrainingUpdate");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;

    // tilingFunc simulate
    auto param = gert::TilingData::CreateCap(4096);
    ASSERT_NE(param, nullptr);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    gert::StorageShape Shape = {{1000}, {1000}};;    
    optiling::ElewiseCompileInfo compile_info;
    compile_info.isAscendC = true;
    compile_info.coreNum = 64;
    compile_info.ubSize = 262144;

    auto holder = gert::TilingContextFaker()
                      .SetOpType("SyncBNTrainingUpdate")
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&Shape, &Shape})
                      .OutputShapes({&Shape})
                      .CompileInfo(&compile_info)
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"momentum", ge::AnyValue::CreateFrom<float>(0.1)}})
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();
    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    // ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);

    // workspaces nullptr return failed
    // EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    tiling_func(tiling_context);
    // todo check tiling result
    auto tiling_key = tiling_context->GetTilingKey();
    std::cout << tiling_key << std::endl;
    ASSERT_EQ(tiling_key, 0);
    auto tiling_data_result = TilingData2Str(tiling_context->GetRawTilingData());
     ASSERT_EQ(tiling_data_result, "1000 31061203484673 1024 1 1 1 1024 1000 7232 1 1036831949 ");
}