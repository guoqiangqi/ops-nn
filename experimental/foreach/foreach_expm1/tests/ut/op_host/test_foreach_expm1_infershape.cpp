/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * Licensed under the Apache License, Version 2.0 (the "License");
 */

#include "gtest/gtest.h"
#include "exe_graph/runtime/storage_shape.h"
#include "register/op_impl_registry.h"
#include "kernel_run_context_facker.h"
#include "ut_op_common.h"
#include "infershape_test_util.h"
#include "log/log.h"

class ForeachExpm1Test : public testing::Test
{
protected:
    static void SetUpTestCase() { std::cout << "ForeachExpm1 SetUp" << std::endl; }
    static void TearDownTestCase() { std::cout << "ForeachExpm1 TearDown" << std::endl; }
};

TEST_F(ForeachExpm1Test, infer_shape_known)
{
    auto infer_shape_func = gert::OpImplRegistry::GetInstance().GetOpImpl("ForeachExpm1")->infer_shape;
    ASSERT_NE(infer_shape_func, nullptr);

    gert::StorageShape x_shape_0 = {{1}, {}};
    gert::StorageShape x_shape_1 = {{2}, {}};
    gert::StorageShape x_shape_2 = {{3}, {}};
    gert::StorageShape y_shape_0 = {{}, {}};
    gert::StorageShape y_shape_1 = {{}, {}};
    gert::StorageShape y_shape_2 = {{}, {}};

    std::vector<void*> input_shape_ref = {&x_shape_0, &x_shape_1, &x_shape_2};
    std::vector<void*> output_shape_ref = {&y_shape_0, &y_shape_1, &y_shape_2};

    auto holder = gert::InferShapeContextFaker()
                      .IrInstanceNum({3}, {3})
                      .InputShapes(input_shape_ref)
                      .OutputShapes(output_shape_ref)
                      .Build();

    auto context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_NE(context, nullptr);
    ASSERT_EQ(infer_shape_func(context), ge::GRAPH_SUCCESS);

    EXPECT_EQ(Ops::Base::ToString(*context->GetOutputShape(0)), "[1]");
    EXPECT_EQ(Ops::Base::ToString(*context->GetOutputShape(1)), "[2]");
    EXPECT_EQ(Ops::Base::ToString(*context->GetOutputShape(2)), "[3]");
}

TEST_F(ForeachExpm1Test, infer_dtype_float16)
{
    auto func = gert::OpImplRegistry::GetInstance().GetOpImpl("ForeachExpm1")->infer_datatype;
    ASSERT_NE(func, nullptr);

    ge::DataType d0 = ge::DT_FLOAT16, d1 = ge::DT_FLOAT16;
    std::vector<void*> in = {&d0, &d1}, out(2);

    auto holder = gert::InferDataTypeContextFaker()
                      .IrInstanceNum({2}, {2})
                      .InputDataTypes(in)
                      .OutputDataTypes(out)
                      .Build();

    auto c = holder.GetContext<gert::InferDataTypeContext>();
    ASSERT_NE(c, nullptr);
    ASSERT_EQ(func(c), ge::GRAPH_SUCCESS);
    EXPECT_EQ(c->GetOutputDataType(0), ge::DT_FLOAT16);
    EXPECT_EQ(c->GetOutputDataType(1), ge::DT_FLOAT16);
}

TEST_F(ForeachExpm1Test, infer_dtype_int16)
{
    auto func = gert::OpImplRegistry::GetInstance().GetOpImpl("ForeachExpm1")->infer_datatype;
    ASSERT_NE(func, nullptr);

    ge::DataType d0 = ge::DT_INT16;
    std::vector<void*> in = {&d0}, out(1);

    auto holder = gert::InferDataTypeContextFaker()
                      .IrInstanceNum({1}, {1})
                      .InputDataTypes(in)
                      .OutputDataTypes(out)
                      .Build();

    auto c = holder.GetContext<gert::InferDataTypeContext>();
    ASSERT_NE(c, nullptr);
    ASSERT_EQ(func(c), ge::GRAPH_SUCCESS);
    EXPECT_EQ(c->GetOutputDataType(0), ge::DT_INT16);
}

TEST_F(ForeachExpm1Test, infer_dtype_int8)
{
    auto func = gert::OpImplRegistry::GetInstance().GetOpImpl("ForeachExpm1")->infer_datatype;
    ASSERT_NE(func, nullptr);

    ge::DataType d0 = ge::DT_INT8;
    std::vector<void*> in = {&d0}, out(1);

    auto holder = gert::InferDataTypeContextFaker()
                      .IrInstanceNum({1}, {1})
                      .InputDataTypes(in)
                      .OutputDataTypes(out)
                      .Build();

    auto c = holder.GetContext<gert::InferDataTypeContext>();
    ASSERT_NE(c, nullptr);
    ASSERT_EQ(func(c), ge::GRAPH_SUCCESS);
    EXPECT_EQ(c->GetOutputDataType(0), ge::DT_INT8);
}

TEST_F(ForeachExpm1Test, infer_dtype_uint8)
{
    auto func = gert::OpImplRegistry::GetInstance().GetOpImpl("ForeachExpm1")->infer_datatype;
    ASSERT_NE(func, nullptr);

    ge::DataType d0 = ge::DT_UINT8;
    std::vector<void*> in = {&d0}, out(1);

    auto holder = gert::InferDataTypeContextFaker()
                      .IrInstanceNum({1}, {1})
                      .InputDataTypes(in)
                      .OutputDataTypes(out)
                      .Build();

    auto c = holder.GetContext<gert::InferDataTypeContext>();
    ASSERT_NE(c, nullptr);
    ASSERT_EQ(func(c), ge::GRAPH_SUCCESS);
    EXPECT_EQ(c->GetOutputDataType(0), ge::DT_UINT8);
}