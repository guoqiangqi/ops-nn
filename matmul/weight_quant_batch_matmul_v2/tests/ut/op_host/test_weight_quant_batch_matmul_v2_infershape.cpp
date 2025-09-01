/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include <gtest/gtest.h>

#include "log/log.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "kernel_run_context_facker.h"
#include "register/op_impl_registry.h"
#include "register/op_impl_registry_base.h"

namespace {
class TestWeightQuantBatchMatmulV2InferShape : public testing::Test
{
};

TEST_F(TestWeightQuantBatchMatmulV2InferShape, InferShape)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("WeightQuantBatchMatmulV2")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    gert::StorageShape xShape = {{32, 32, 96, 11264}, {32, 32, 96, 11264}};
    gert::StorageShape weightShape = {{1, 1664, 1408}, {1, 1664, 1408}};
    gert::StorageShape antiQuantScale = {{1664}, {1664}};
    gert::StorageShape antiQuantOffset = {{1664}, {1664}};
    gert::StorageShape yShape;

    auto holder =
        gert::InferShapeContextFaker()
            .NodeIoNum(7, 1)
            .IrInstanceNum({1, 1, 1, 1, 1, 1, 1})
            .InputShapes({&xShape, &weightShape, &antiQuantScale, &antiQuantOffset, nullptr, nullptr, nullptr})
            .OutputShapes({&yShape})
            .NodeAttrs(
                {{"transpose_x", ge::AnyValue::CreateFrom<bool>(false)},
                 {"transpose_weight", ge::AnyValue::CreateFrom<bool>(true)}})
            .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
            .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
    auto output = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    ASSERT_EQ(Ops::Base::ToString(*output), "[32, 32, 96, 1664]");
}

TEST_F(TestWeightQuantBatchMatmulV2InferShape, UnknownDimNum)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("WeightQuantBatchMatmulV2")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    gert::Shape xShape = {-2};
    gert::Shape weightShape = {-2};
    gert::Shape antiQuantScale = {-2};
    gert::Shape antiQuantOffset = {-2};
    gert::Shape expectYShape = {-2};

    gert::Shape yShape;

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(4, 1)
                      .IrInstanceNum({1, 1, 1, 1})
                      .InputShapes({&xShape, &weightShape, &antiQuantScale, &antiQuantOffset})
                      .OutputShapes({&yShape})
                      .NodeAttrs(
                          {{"transpose_x", ge::AnyValue::CreateFrom<bool>(false)},
                           {"transpose_weight", ge::AnyValue::CreateFrom<bool>(false)}})
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
    auto output = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    ASSERT_EQ(Ops::Base::ToString(*output), Ops::Base::ToString(expectYShape));
}
} // namespace
