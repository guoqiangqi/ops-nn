/*
* This program is free software, you can redistribute it and/or modify.
* Copyright (c) 2025 Huawei Technologies Co., Ltd.
* This file is a part of the CANN Open Software.
* Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
* Please refer to the License for details. You may not use this file except in compliance with the License.
* THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
* See LICENSE in the root of the software repository for the full text of the License.
*/
#include <iostream>
#include <fstream>
#include <vector>
#include <gtest/gtest.h>
#include "log/log.h"
#include "platform/platform_infos_def.h"
#include "ut_op_util.h"
#include "test_cube_util.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"

using namespace ut_util;
using namespace std;
using namespace ge;

class AddLayerNormFusionPass : public testing::Test {
protected:
   static void SetUpTestCase()
   {
       std::cout << "AddLayerNormFusionPass SetUp" << std::endl;
   }

   static void TearDownTestCase()
   {
       std::cout << "AddLayerNormFusionPass TearDown" << std::endl;
   }
};

TEST_F(AddLayerNormFusionPass, add_layer_norm_fusion_pass_001)
{
    std::cout << "AddLayerNormFusionPass TearDown" << std::endl;
}