/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstddef>
#include <fstream>
#include <gtest/gtest.h>
#include <iostream>
#include <vector>

#include "log/log.h"
#include "kernel_run_context_facker.h"
#include "platform/platform_infos_def.h"
#include "test_cube_util.h"
#include "test_fused_add_rms_norm_tiling.h"
#include "exe_graph/runtime/storage_shape.h"
#include "ut_op_util.h"

class FusedAddRmsNormNullShapesTest : public testing::Test {};

TEST_F(FusedAddRmsNormNullShapesTest, tiling_rejects_each_missing_shape)
{
    gert::StorageShape input_shape_x1 = {{1}, {1}};
    gert::StorageShape input_shape_x2 = {{1}, {1}};
    gert::StorageShape gamma_shape = {{1}, {1}};
    gert::StorageShape output_shape_y = {{1}, {1}};
    gert::StorageShape output_shape_rstd = {{1}, {1}};
    gert::StorageShape output_shape_x = {{1}, {1}};

    auto op_impl = gert::OpImplRegistry::GetInstance().GetOpImpl("FusedAddRmsNorm");
    ASSERT_NE(op_impl, nullptr);
    ASSERT_NE(op_impl->tiling, nullptr);

    for (std::size_t missing_shape_index = 0; missing_shape_index < 6; ++missing_shape_index) {
        auto holder = gert::TilingContextFaker()
                          .NodeIoNum(3, 3)
                          .IrInstanceNum({1, 1, 1})
                          .InputShapes({missing_shape_index == 0 ? nullptr : &input_shape_x1,
                                        missing_shape_index == 1 ? nullptr : &input_shape_x2,
                                        missing_shape_index == 2 ? nullptr : &gamma_shape})
                          .OutputShapes({missing_shape_index == 3 ? nullptr : &output_shape_y,
                                         missing_shape_index == 4 ? nullptr : &output_shape_rstd,
                                         missing_shape_index == 5 ? nullptr : &output_shape_x})
                          .Build();
        auto tiling_context = holder.GetContext<gert::TilingContext>();
        ASSERT_NE(tiling_context, nullptr);
        EXPECT_EQ(op_impl->tiling(tiling_context), ge::GRAPH_FAILED) << "Missing shape index " << missing_shape_index;
    }
}
