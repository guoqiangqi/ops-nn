/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 *
 * InferShape UT 与算子 Host 交付约定见 docs/zh/develop/aicore_develop_guide.md。
 */

#include <iostream>
#include <gtest/gtest.h>
#include "array_ops.h"
#include "register/op_impl_registry.h"
#include "kernel_run_context_facker.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "log/log.h"

class ReluV3InfershapeTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "ReluV3InfershapeTest SetUp" << std::endl;
    }
    static void TearDownTestCase()
    {
        std::cout << "ReluV3InfershapeTest TearDown" << std::endl;
    }
};

TEST_F(ReluV3InfershapeTest, success_y_and_mask_same_shape_as_x)
{
    auto impl = gert::OpImplRegistry::GetInstance().GetOpImpl("ReluV3");
    ASSERT_NE(impl, nullptr);
    const auto inferShapeFunc = impl->infer_shape;

    gert::StorageShape xShape = {{2, 16}, {2, 16}};
    gert::StorageShape yShape = {{}, {}};
    gert::StorageShape maskShape = {{}, {}};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(1, 2)
                      .IrInstanceNum({1})
                      .InputShapes({&xShape})
                      .OutputShapes({&yShape, &maskShape})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_UINT1, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);

    gert::Shape expect = {2, 16};
    ASSERT_EQ(Ops::Base::ToString(*holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0)),
        Ops::Base::ToString(expect));
    ASSERT_EQ(Ops::Base::ToString(*holder.GetContext<gert::InferShapeContext>()->GetOutputShape(1)),
        Ops::Base::ToString(expect));
}

TEST_F(ReluV3InfershapeTest, fail_when_last_dim_not_multiple_of_8)
{
    auto impl = gert::OpImplRegistry::GetInstance().GetOpImpl("ReluV3");
    ASSERT_NE(impl, nullptr);
    const auto inferShapeFunc = impl->infer_shape;

    gert::StorageShape xShape = {{2, 7}, {2, 7}};
    gert::StorageShape yShape = {{}, {}};
    gert::StorageShape maskShape = {{}, {}};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(1, 2)
                      .IrInstanceNum({1})
                      .InputShapes({&xShape})
                      .OutputShapes({&yShape, &maskShape})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_UINT1, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}

TEST_F(ReluV3InfershapeTest, success_with_dynamic_unknown_dim_skips_static_checks)
{
    auto impl = gert::OpImplRegistry::GetInstance().GetOpImpl("ReluV3");
    ASSERT_NE(impl, nullptr);
    const auto inferShapeFunc = impl->infer_shape;

    gert::StorageShape xShape = {{-1, 8}, {-1, 8}};
    gert::StorageShape yShape = {{}, {}};
    gert::StorageShape maskShape = {{}, {}};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(1, 2)
                      .IrInstanceNum({1})
                      .InputShapes({&xShape})
                      .OutputShapes({&yShape, &maskShape})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_UINT1, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);

    gert::Shape expect = {-1, 8};
    ASSERT_EQ(Ops::Base::ToString(*holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0)),
        Ops::Base::ToString(expect));
    ASSERT_EQ(Ops::Base::ToString(*holder.GetContext<gert::InferShapeContext>()->GetOutputShape(1)),
        Ops::Base::ToString(expect));
}

TEST_F(ReluV3InfershapeTest, fail_when_input_rank_zero)
{
    auto impl = gert::OpImplRegistry::GetInstance().GetOpImpl("ReluV3");
    ASSERT_NE(impl, nullptr);
    const auto inferShapeFunc = impl->infer_shape;

    gert::Shape xShape;
    xShape.SetDimNum(0);
    gert::Shape yShape;
    gert::Shape maskShape;

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(1, 2)
                      .IrInstanceNum({1})
                      .InputShapes({&xShape})
                      .OutputShapes({&yShape, &maskShape})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_UINT1, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}

TEST_F(ReluV3InfershapeTest, success_1d_shape)
{
    auto impl = gert::OpImplRegistry::GetInstance().GetOpImpl("ReluV3");
    ASSERT_NE(impl, nullptr);
    const auto inferShapeFunc = impl->infer_shape;

    gert::StorageShape xShape = {{256}, {256}};
    gert::StorageShape yShape = {{}, {}};
    gert::StorageShape maskShape = {{}, {}};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(1, 2)
                      .IrInstanceNum({1})
                      .InputShapes({&xShape})
                      .OutputShapes({&yShape, &maskShape})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_UINT1, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);

    gert::Shape expect = {256};
    ASSERT_EQ(Ops::Base::ToString(*holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0)),
        Ops::Base::ToString(expect));
    ASSERT_EQ(Ops::Base::ToString(*holder.GetContext<gert::InferShapeContext>()->GetOutputShape(1)),
        Ops::Base::ToString(expect));
}

TEST_F(ReluV3InfershapeTest, success_3d_shape)
{
    auto impl = gert::OpImplRegistry::GetInstance().GetOpImpl("ReluV3");
    ASSERT_NE(impl, nullptr);
    const auto inferShapeFunc = impl->infer_shape;

    gert::StorageShape xShape = {{4, 8, 16}, {4, 8, 16}};
    gert::StorageShape yShape = {{}, {}};
    gert::StorageShape maskShape = {{}, {}};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(1, 2)
                      .IrInstanceNum({1})
                      .InputShapes({&xShape})
                      .OutputShapes({&yShape, &maskShape})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_UINT1, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);

    gert::Shape expect = {4, 8, 16};
    ASSERT_EQ(Ops::Base::ToString(*holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0)),
        Ops::Base::ToString(expect));
    ASSERT_EQ(Ops::Base::ToString(*holder.GetContext<gert::InferShapeContext>()->GetOutputShape(1)),
        Ops::Base::ToString(expect));
}

TEST_F(ReluV3InfershapeTest, success_empty_tensor_with_zero_first_dim)
{
    auto impl = gert::OpImplRegistry::GetInstance().GetOpImpl("ReluV3");
    ASSERT_NE(impl, nullptr);
    const auto inferShapeFunc = impl->infer_shape;

    // zero first dim, last dim divisible by 8 → empty tensor, should succeed
    gert::StorageShape xShape = {{0, 8}, {0, 8}};
    gert::StorageShape yShape = {{}, {}};
    gert::StorageShape maskShape = {{}, {}};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(1, 2)
                      .IrInstanceNum({1})
                      .InputShapes({&xShape})
                      .OutputShapes({&yShape, &maskShape})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_UINT1, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);

    gert::Shape expect = {0, 8};
    ASSERT_EQ(Ops::Base::ToString(*holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0)),
        Ops::Base::ToString(expect));
    ASSERT_EQ(Ops::Base::ToString(*holder.GetContext<gert::InferShapeContext>()->GetOutputShape(1)),
        Ops::Base::ToString(expect));
}

TEST_F(ReluV3InfershapeTest, fail_when_1d_last_dim_not_multiple_of_8)
{
    auto impl = gert::OpImplRegistry::GetInstance().GetOpImpl("ReluV3");
    ASSERT_NE(impl, nullptr);
    const auto inferShapeFunc = impl->infer_shape;

    // 1D shape, last dim = 15, not a multiple of 8
    gert::StorageShape xShape = {{15}, {15}};
    gert::StorageShape yShape = {{}, {}};
    gert::StorageShape maskShape = {{}, {}};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(1, 2)
                      .IrInstanceNum({1})
                      .InputShapes({&xShape})
                      .OutputShapes({&yShape, &maskShape})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_UINT1, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}

TEST_F(ReluV3InfershapeTest, fail_when_3d_last_dim_not_multiple_of_8)
{
    auto impl = gert::OpImplRegistry::GetInstance().GetOpImpl("ReluV3");
    ASSERT_NE(impl, nullptr);
    const auto inferShapeFunc = impl->infer_shape;

    // 3D shape, last dim = 9, not a multiple of 8
    gert::StorageShape xShape = {{2, 4, 9}, {2, 4, 9}};
    gert::StorageShape yShape = {{}, {}};
    gert::StorageShape maskShape = {{}, {}};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(1, 2)
                      .IrInstanceNum({1})
                      .InputShapes({&xShape})
                      .OutputShapes({&yShape, &maskShape})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_UINT1, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}

TEST_F(ReluV3InfershapeTest, fail_when_element_count_exceeds_limit)
{
    auto impl = gert::OpImplRegistry::GetInstance().GetOpImpl("ReluV3");
    ASSERT_NE(impl, nullptr);
    const auto inferShapeFunc = impl->infer_shape;

    // 4 * 8 * 67108872 > 2147483648, last dim divisible by 8
    gert::StorageShape xShape = {{4, 8, 67108872}, {4, 8, 67108872}};
    gert::StorageShape yShape = {{}, {}};
    gert::StorageShape maskShape = {{}, {}};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(1, 2)
                      .IrInstanceNum({1})
                      .InputShapes({&xShape})
                      .OutputShapes({&yShape, &maskShape})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_UINT1, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}

TEST_F(ReluV3InfershapeTest, success_5d_shape)
{
    auto impl = gert::OpImplRegistry::GetInstance().GetOpImpl("ReluV3");
    ASSERT_NE(impl, nullptr);
    const auto inferShapeFunc = impl->infer_shape;

    gert::StorageShape xShape = {{1, 2, 4, 8, 16}, {1, 2, 4, 8, 16}};
    gert::StorageShape yShape = {{}, {}};
    gert::StorageShape maskShape = {{}, {}};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(1, 2)
                      .IrInstanceNum({1})
                      .InputShapes({&xShape})
                      .OutputShapes({&yShape, &maskShape})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_UINT1, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);

    gert::Shape expect = {1, 2, 4, 8, 16};
    ASSERT_EQ(Ops::Base::ToString(*holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0)),
        Ops::Base::ToString(expect));
    ASSERT_EQ(Ops::Base::ToString(*holder.GetContext<gert::InferShapeContext>()->GetOutputShape(1)),
        Ops::Base::ToString(expect));
}

TEST_F(ReluV3InfershapeTest, success_element_count_exactly_at_limit)
{
    auto impl = gert::OpImplRegistry::GetInstance().GetOpImpl("ReluV3");
    ASSERT_NE(impl, nullptr);
    const auto inferShapeFunc = impl->infer_shape;

    // 268435456 * 8 = 2147483648 == MAX_ELEMENT_COUNT, should succeed
    gert::StorageShape xShape = {{268435456, 8}, {268435456, 8}};
    gert::StorageShape yShape = {{}, {}};
    gert::StorageShape maskShape = {{}, {}};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(1, 2)
                      .IrInstanceNum({1})
                      .InputShapes({&xShape})
                      .OutputShapes({&yShape, &maskShape})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_UINT1, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);

    gert::Shape expect = {268435456, 8};
    ASSERT_EQ(Ops::Base::ToString(*holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0)),
        Ops::Base::ToString(expect));
}

TEST_F(ReluV3InfershapeTest, success_last_dim_8_minimum_valid)
{
    auto impl = gert::OpImplRegistry::GetInstance().GetOpImpl("ReluV3");
    ASSERT_NE(impl, nullptr);
    const auto inferShapeFunc = impl->infer_shape;

    gert::StorageShape xShape = {{1, 8}, {1, 8}};
    gert::StorageShape yShape = {{}, {}};
    gert::StorageShape maskShape = {{}, {}};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(1, 2)
                      .IrInstanceNum({1})
                      .InputShapes({&xShape})
                      .OutputShapes({&yShape, &maskShape})
                      .NodeInputTd(0, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_UINT1, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);

    gert::Shape expect = {1, 8};
    ASSERT_EQ(Ops::Base::ToString(*holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0)),
        Ops::Base::ToString(expect));
    ASSERT_EQ(Ops::Base::ToString(*holder.GetContext<gert::InferShapeContext>()->GetOutputShape(1)),
        Ops::Base::ToString(expect));
}

TEST_F(ReluV3InfershapeTest, fail_when_element_count_exceeds_limit_by_one)
{
    auto impl = gert::OpImplRegistry::GetInstance().GetOpImpl("ReluV3");
    ASSERT_NE(impl, nullptr);
    const auto inferShapeFunc = impl->infer_shape;

    // 268435457 * 8 = 2147483656 > 2147483648
    gert::StorageShape xShape = {{268435457, 8}, {268435457, 8}};
    gert::StorageShape yShape = {{}, {}};
    gert::StorageShape maskShape = {{}, {}};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(1, 2)
                      .IrInstanceNum({1})
                      .InputShapes({&xShape})
                      .OutputShapes({&yShape, &maskShape})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_UINT1, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}
