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
 * \file test_masked_scatter_infershape.cpp
 * \brief the ut of masked_scatter infershape
 */

#include <gtest/gtest.h>
#include <iostream>
#include "log/log.h"
#include "ut_op_common.h"
#include "infershape_case_executor.h"
#include "infer_datatype_context_faker.h"

class MaskedScatterInfershape : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "MaskedScatterInfershape SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "MaskedScatterInfershape TearDown" << std::endl; }
};

static const std::string OP_NAME = "MskedScatter";

TEST_F(MaskedScatterInfershape, masked_scatter_infershape_float_2d)
{
    gert::InfershapeContextPara infershapeContextPara(OP_NAME,
        {
            {{{4, 8}, {4, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{4, 8}, {4, 8}}, ge::DT_BOOL, ge::FORMAT_ND},
            {{{4, 8}, {4, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {{4, 8}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(MaskedScatterInfershape, masked_scatter_infershape_float16_1d)
{
    gert::InfershapeContextPara infershapeContextPara(OP_NAME,
        {
            {{{16}, {16}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{16}, {16}}, ge::DT_BOOL, ge::FORMAT_ND},
            {{{16}, {16}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {{16}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(MaskedScatterInfershape, masked_scatter_infershape_int32_3d)
{
    gert::InfershapeContextPara infershapeContextPara(OP_NAME,
        {
            {{{2, 4, 8}, {2, 4, 8}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{2, 4, 8}, {2, 4, 8}}, ge::DT_BOOL, ge::FORMAT_ND},
            {{{2, 4, 8}, {2, 4, 8}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {{2, 4, 8}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(MaskedScatterInfershape, masked_scatter_infershape_int64_4d)
{
    gert::InfershapeContextPara infershapeContextPara(OP_NAME,
        {
            {{{2, 4, 8, 16}, {2, 4, 8, 16}}, ge::DT_INT64, ge::FORMAT_ND},
            {{{2, 4, 8, 16}, {2, 4, 8, 16}}, ge::DT_BOOL, ge::FORMAT_ND},
            {{{2, 4, 8, 16}, {2, 4, 8, 16}}, ge::DT_INT64, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_INT64, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {{2, 4, 8, 16}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(MaskedScatterInfershape, masked_scatter_infershape_bf16_2d)
{
    gert::InfershapeContextPara infershapeContextPara(OP_NAME,
        {
            {{{8, 16}, {8, 16}}, ge::DT_BF16, ge::FORMAT_ND},
            {{{8, 16}, {8, 16}}, ge::DT_BOOL, ge::FORMAT_ND},
            {{{8, 16}, {8, 16}}, ge::DT_BF16, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_BF16, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {{8, 16}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(MaskedScatterInfershape, masked_scatter_infershape_double_2d)
{
    gert::InfershapeContextPara infershapeContextPara(OP_NAME,
        {
            {{{8, 16}, {8, 16}}, ge::DT_DOUBLE, ge::FORMAT_ND},
            {{{8, 16}, {8, 16}}, ge::DT_BOOL, ge::FORMAT_ND},
            {{{8, 16}, {8, 16}}, ge::DT_DOUBLE, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_DOUBLE, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {{8, 16}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(MaskedScatterInfershape, masked_scatter_infershape_bool_2d)
{
    gert::InfershapeContextPara infershapeContextPara(OP_NAME,
        {
            {{{8, 16}, {8, 16}}, ge::DT_BOOL, ge::FORMAT_ND},
            {{{8, 16}, {8, 16}}, ge::DT_BOOL, ge::FORMAT_ND},
            {{{8, 16}, {8, 16}}, ge::DT_BOOL, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_BOOL, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {{8, 16}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(MaskedScatterInfershape, masked_scatter_infershape_uint8_2d)
{
    gert::InfershapeContextPara infershapeContextPara(OP_NAME,
        {
            {{{8, 16}, {8, 16}}, ge::DT_UINT8, ge::FORMAT_ND},
            {{{8, 16}, {8, 16}}, ge::DT_BOOL, ge::FORMAT_ND},
            {{{8, 16}, {8, 16}}, ge::DT_UINT8, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_UINT8, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {{8, 16}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(MaskedScatterInfershape, masked_scatter_infershape_int8_2d)
{
    gert::InfershapeContextPara infershapeContextPara(OP_NAME,
        {
            {{{8, 16}, {8, 16}}, ge::DT_INT8, ge::FORMAT_ND},
            {{{8, 16}, {8, 16}}, ge::DT_BOOL, ge::FORMAT_ND},
            {{{8, 16}, {8, 16}}, ge::DT_INT8, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_INT8, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {{8, 16}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(MaskedScatterInfershape, masked_scatter_infershape_int16_2d)
{
    gert::InfershapeContextPara infershapeContextPara(OP_NAME,
        {
            {{{8, 16}, {8, 16}}, ge::DT_INT16, ge::FORMAT_ND},
            {{{8, 16}, {8, 16}}, ge::DT_BOOL, ge::FORMAT_ND},
            {{{8, 16}, {8, 16}}, ge::DT_INT16, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_INT16, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {{8, 16}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(MaskedScatterInfershape, masked_scatter_infer_datatype_float)
{
    auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl(OP_NAME.c_str());
    ASSERT_NE(opImpl, nullptr);
    auto inferDtypeFunc = opImpl->infer_datatype;
    ASSERT_NE(inferDtypeFunc, nullptr);

    auto context_holder = gert::InferDataTypeContextFaker()
                              .NodeIoNum(3, 1)
                              .IrInstanceNum({1, 1, 1})
                              .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeInputTd(1, ge::DT_BOOL, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                              .Build();
    auto context = context_holder.GetContext<gert::InferDataTypeContext>();
    ASSERT_EQ(inferDtypeFunc(context), ge::GRAPH_SUCCESS);
    ASSERT_EQ(context->GetOutputDataType(0), ge::DT_FLOAT);
}

TEST_F(MaskedScatterInfershape, masked_scatter_infer_datatype_float16)
{
    auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl(OP_NAME.c_str());
    ASSERT_NE(opImpl, nullptr);
    auto inferDtypeFunc = opImpl->infer_datatype;
    ASSERT_NE(inferDtypeFunc, nullptr);

    auto context_holder = gert::InferDataTypeContextFaker()
                              .NodeIoNum(3, 1)
                              .IrInstanceNum({1, 1, 1})
                              .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeInputTd(1, ge::DT_BOOL, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                              .Build();
    auto context = context_holder.GetContext<gert::InferDataTypeContext>();
    ASSERT_EQ(inferDtypeFunc(context), ge::GRAPH_SUCCESS);
    ASSERT_EQ(context->GetOutputDataType(0), ge::DT_FLOAT16);
}

TEST_F(MaskedScatterInfershape, masked_scatter_infer_datatype_int32)
{
    auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl(OP_NAME.c_str());
    ASSERT_NE(opImpl, nullptr);
    auto inferDtypeFunc = opImpl->infer_datatype;
    ASSERT_NE(inferDtypeFunc, nullptr);

    auto context_holder = gert::InferDataTypeContextFaker()
                              .NodeIoNum(3, 1)
                              .IrInstanceNum({1, 1, 1})
                              .NodeInputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeInputTd(1, ge::DT_BOOL, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeInputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeOutputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                              .Build();
    auto context = context_holder.GetContext<gert::InferDataTypeContext>();
    ASSERT_EQ(inferDtypeFunc(context), ge::GRAPH_SUCCESS);
    ASSERT_EQ(context->GetOutputDataType(0), ge::DT_INT32);
}

TEST_F(MaskedScatterInfershape, masked_scatter_infer_datatype_int64)
{
    auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl(OP_NAME.c_str());
    ASSERT_NE(opImpl, nullptr);
    auto inferDtypeFunc = opImpl->infer_datatype;
    ASSERT_NE(inferDtypeFunc, nullptr);

    auto context_holder = gert::InferDataTypeContextFaker()
                              .NodeIoNum(3, 1)
                              .IrInstanceNum({1, 1, 1})
                              .NodeInputTd(0, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeInputTd(1, ge::DT_BOOL, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeInputTd(2, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeOutputTd(0, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                              .Build();
    auto context = context_holder.GetContext<gert::InferDataTypeContext>();
    ASSERT_EQ(inferDtypeFunc(context), ge::GRAPH_SUCCESS);
    ASSERT_EQ(context->GetOutputDataType(0), ge::DT_INT64);
}

TEST_F(MaskedScatterInfershape, masked_scatter_infer_datatype_bf16)
{
    auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl(OP_NAME.c_str());
    ASSERT_NE(opImpl, nullptr);
    auto inferDtypeFunc = opImpl->infer_datatype;
    ASSERT_NE(inferDtypeFunc, nullptr);

    auto context_holder = gert::InferDataTypeContextFaker()
                              .NodeIoNum(3, 1)
                              .IrInstanceNum({1, 1, 1})
                              .NodeInputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeInputTd(1, ge::DT_BOOL, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeInputTd(2, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeOutputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                              .Build();
    auto context = context_holder.GetContext<gert::InferDataTypeContext>();
    ASSERT_EQ(inferDtypeFunc(context), ge::GRAPH_SUCCESS);
    ASSERT_EQ(context->GetOutputDataType(0), ge::DT_BF16);
}

TEST_F(MaskedScatterInfershape, masked_scatter_infer_datatype_double)
{
    auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl(OP_NAME.c_str());
    ASSERT_NE(opImpl, nullptr);
    auto inferDtypeFunc = opImpl->infer_datatype;
    ASSERT_NE(inferDtypeFunc, nullptr);

    auto context_holder = gert::InferDataTypeContextFaker()
                              .NodeIoNum(3, 1)
                              .IrInstanceNum({1, 1, 1})
                              .NodeInputTd(0, ge::DT_DOUBLE, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeInputTd(1, ge::DT_BOOL, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeInputTd(2, ge::DT_DOUBLE, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeOutputTd(0, ge::DT_DOUBLE, ge::FORMAT_ND, ge::FORMAT_ND)
                              .Build();
    auto context = context_holder.GetContext<gert::InferDataTypeContext>();
    ASSERT_EQ(inferDtypeFunc(context), ge::GRAPH_SUCCESS);
    ASSERT_EQ(context->GetOutputDataType(0), ge::DT_DOUBLE);
}

TEST_F(MaskedScatterInfershape, masked_scatter_infer_datatype_bool)
{
    auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl(OP_NAME.c_str());
    ASSERT_NE(opImpl, nullptr);
    auto inferDtypeFunc = opImpl->infer_datatype;
    ASSERT_NE(inferDtypeFunc, nullptr);

    auto context_holder = gert::InferDataTypeContextFaker()
                              .NodeIoNum(3, 1)
                              .IrInstanceNum({1, 1, 1})
                              .NodeInputTd(0, ge::DT_BOOL, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeInputTd(1, ge::DT_BOOL, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeInputTd(2, ge::DT_BOOL, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeOutputTd(0, ge::DT_BOOL, ge::FORMAT_ND, ge::FORMAT_ND)
                              .Build();
    auto context = context_holder.GetContext<gert::InferDataTypeContext>();
    ASSERT_EQ(inferDtypeFunc(context), ge::GRAPH_SUCCESS);
    ASSERT_EQ(context->GetOutputDataType(0), ge::DT_BOOL);
}

TEST_F(MaskedScatterInfershape, masked_scatter_infer_datatype_uint8)
{
    auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl(OP_NAME.c_str());
    ASSERT_NE(opImpl, nullptr);
    auto inferDtypeFunc = opImpl->infer_datatype;
    ASSERT_NE(inferDtypeFunc, nullptr);

    auto context_holder = gert::InferDataTypeContextFaker()
                              .NodeIoNum(3, 1)
                              .IrInstanceNum({1, 1, 1})
                              .NodeInputTd(0, ge::DT_UINT8, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeInputTd(1, ge::DT_BOOL, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeInputTd(2, ge::DT_UINT8, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeOutputTd(0, ge::DT_UINT8, ge::FORMAT_ND, ge::FORMAT_ND)
                              .Build();
    auto context = context_holder.GetContext<gert::InferDataTypeContext>();
    ASSERT_EQ(inferDtypeFunc(context), ge::GRAPH_SUCCESS);
    ASSERT_EQ(context->GetOutputDataType(0), ge::DT_UINT8);
}

TEST_F(MaskedScatterInfershape, masked_scatter_infer_datatype_int8)
{
    auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl(OP_NAME.c_str());
    ASSERT_NE(opImpl, nullptr);
    auto inferDtypeFunc = opImpl->infer_datatype;
    ASSERT_NE(inferDtypeFunc, nullptr);

    auto context_holder = gert::InferDataTypeContextFaker()
                              .NodeIoNum(3, 1)
                              .IrInstanceNum({1, 1, 1})
                              .NodeInputTd(0, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeInputTd(1, ge::DT_BOOL, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeInputTd(2, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeOutputTd(0, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
                              .Build();
    auto context = context_holder.GetContext<gert::InferDataTypeContext>();
    ASSERT_EQ(inferDtypeFunc(context), ge::GRAPH_SUCCESS);
    ASSERT_EQ(context->GetOutputDataType(0), ge::DT_INT8);
}

TEST_F(MaskedScatterInfershape, masked_scatter_infer_datatype_int16)
{
    auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl(OP_NAME.c_str());
    ASSERT_NE(opImpl, nullptr);
    auto inferDtypeFunc = opImpl->infer_datatype;
    ASSERT_NE(inferDtypeFunc, nullptr);

    auto context_holder = gert::InferDataTypeContextFaker()
                              .NodeIoNum(3, 1)
                              .IrInstanceNum({1, 1, 1})
                              .NodeInputTd(0, ge::DT_INT16, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeInputTd(1, ge::DT_BOOL, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeInputTd(2, ge::DT_INT16, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeOutputTd(0, ge::DT_INT16, ge::FORMAT_ND, ge::FORMAT_ND)
                              .Build();
    auto context = context_holder.GetContext<gert::InferDataTypeContext>();
    ASSERT_EQ(inferDtypeFunc(context), ge::GRAPH_SUCCESS);
    ASSERT_EQ(context->GetOutputDataType(0), ge::DT_INT16);
}
