/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under
 * the terms and conditions of CANN Open Software License Agreement Version 2.0
 * (the "License"). Please refer to the License for details. You may not use
 * this file except in compliance with the License. THIS SOFTWARE IS PROVIDED ON
 * AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS
 * FOR A PARTICULAR PURPOSE. See LICENSE in the root of the software repository
 * for the full text of the License.
 */

#include <gtest/gtest.h>

#include "tiling_case_executor.h"
#include <iostream>

using namespace std;
using namespace ge;

class MulExampleTiling : public testing::Test {
protected:
  static void SetUpTestCase() {
    std::cout << "MulExampleTiling SetUp" << std::endl;
  }

  static void TearDownTestCase() {
    std::cout << "MulExampleTiling TearDown" << std::endl;
  }
};

// float32 场景：TilingKey=0
TEST_F(MulExampleTiling, mul_example_0) {
  struct MulExampleCompileInfo {
  } compileInfo;
  gert::TilingContextPara tilingContextPara(
      "MulExample",
      {
          {{{32, 4, 4, 4}, {32, 4, 4, 4}},
           ge::DT_FLOAT,
           ge::FORMAT_ND}, // input tensor1
          {{{32, 4, 4, 4}, {32, 4, 4, 4}},
           ge::DT_FLOAT,
           ge::FORMAT_ND}, // input tensor2
      },
      {
          {{{32, 4, 4, 4}, {32, 4, 4, 4}},
           ge::DT_FLOAT,
           ge::FORMAT_ND}, // output tensor
      },
      {
          /* attrs */
      },
      &compileInfo,
      64,     // 核数
      262144, // ubsize（实际可用比该值少 256 字节）
      4096);  // tiling data 最大长度
  uint64_t expectTilingKey = 0;
  string expectTilingData = "2048 32 10912 ";
  std::vector<size_t> expectWorkspaces = {0};
  ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey,
                  expectTilingData, expectWorkspaces);
}

// int32 场景：TilingKey=3（ge::DT_INT32 的原始 enum 值）
TEST_F(MulExampleTiling, mul_example_1) {
  struct MulExampleCompileInfo {
  } compileInfo;
  gert::TilingContextPara tilingContextPara(
      "MulExample",
      {
          {{{32, 4, 4, 4}, {32, 4, 4, 4}},
           ge::DT_INT32,
           ge::FORMAT_ND}, // input tensor1
          {{{32, 4, 4, 4}, {32, 4, 4, 4}},
           ge::DT_INT32,
           ge::FORMAT_ND}, // input tensor2
      },
      {
          {{{32, 4, 4, 4}, {32, 4, 4, 4}},
           ge::DT_INT32,
           ge::FORMAT_ND}, // output tensor
      },
      {
          /* attrs */
      },
      &compileInfo,
      64,     // 核数
      262144, // ubsize（实际可用比该值少 256 字节）
      4096);  // tiling data 最大长度
  uint64_t expectTilingKey = 3;
  string expectTilingData = "2048 32 10912 ";
  std::vector<size_t> expectWorkspaces = {0};
  ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey,
                  expectTilingData, expectWorkspaces);
}
