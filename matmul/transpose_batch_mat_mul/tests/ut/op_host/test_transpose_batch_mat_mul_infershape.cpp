/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include <gtest/gtest.h>
#include "kernel_run_context_facker.h"
#include "../../../op_graph/transpose_batch_mat_mul_proto.h"
#include "register/op_impl_registry_base.h"
#include "register/op_impl_registry.h"
#include "log/log.h"

namespace {
class TransposeBatchMatMulRuntimeInferShape : public testing::Test {
};

TEST_F(TransposeBatchMatMulRuntimeInferShape, basic) {
  auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("TransposeBatchMatMul")->infer_shape;

  gert::StorageShape x1_shape = {{3, 6, 4}, {6, 12, 8}};
  gert::StorageShape x2_shape = {{6, 4, 5}, {12, 8, 10}};
  gert::StorageShape output_shape = {{3, 6, 5}, {6, 12, 10}};

  auto holder = gert::InferShapeContextFaker()
                    .NodeIoNum(4, 1)
                    .IrInstanceNum({1, 1, 1, 1})
                    .InputShapes({&x1_shape, &x2_shape, nullptr, nullptr})
                    .OutputShapes({&output_shape})
                    .NodeAttrs({{"perm_x1", ge::AnyValue::CreateFrom<vector<int64_t>>({1, 0, 2})},
                                {"perm_x2", ge::AnyValue::CreateFrom<vector<int64_t>>({0, 1, 2})},
                                {"perm_y", ge::AnyValue::CreateFrom<vector<int64_t>>({1, 0, 2})},
                                {"enable_hf32", ge::AnyValue::CreateFrom<bool>(true)},
                                {"batch_split_factor", ge::AnyValue::CreateFrom<int64_t>(1)}})
                    .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                    .Build();

  ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}

TEST_F(TransposeBatchMatMulRuntimeInferShape, basic_scale) {
  auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("TransposeBatchMatMul")->infer_shape;
  
  gert::StorageShape x1_shape = {{3, 6, 4}, {6, 12, 8}};
  gert::StorageShape x2_shape = {{6, 4, 5}, {12, 8, 10}};
  gert::StorageShape scale_shape = {{30}, {120}};
  gert::StorageShape output_shape = {{3, 6, 5}, {6, 12, 10}};

  auto holder = gert::InferShapeContextFaker()
                    .NodeIoNum(4, 1)
                    .IrInstanceNum({1, 1, 1, 1})
                    .InputShapes({&x1_shape, &x2_shape, nullptr, &scale_shape})
                    .OutputShapes({&output_shape})
                    .NodeAttrs({{"perm_x1", ge::AnyValue::CreateFrom<vector<int64_t>>({1, 0, 2})},
                                {"perm_x2", ge::AnyValue::CreateFrom<vector<int64_t>>({0, 1, 2})},
                                {"perm_y", ge::AnyValue::CreateFrom<vector<int64_t>>({1, 0, 2})},
                                {"enable_hf32", ge::AnyValue::CreateFrom<bool>(true)},
                                {"batch_split_factor", ge::AnyValue::CreateFrom<int64_t>(1)}})
                    .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                    .Build();

  ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}
} // namespace