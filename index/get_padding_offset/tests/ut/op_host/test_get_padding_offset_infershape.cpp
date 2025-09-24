/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_get_padding_offset_infershape.cpp
 * \brief
 */

// #include <iostream>
// #include <gtest/gtest.h>
// #include "array_ops.h"
// #include "experiment_ops.h"
// #include "nn_other.h"
// #include "common/utils/ut_op_common.h"

// class GetPaddingOffset : public testing::Test
// {
// protected:
//     static void SetUpTestCase()
//     {
//         std::cout << "GetPaddingOffset Proto Test SetUp" << std::endl;
//     }

//     static void TearDownTestCase()
//     {
//         std::cout << "GetPaddingOffset Proto Test TearDown" << std::endl;
//     }
// };

// TEST_F(GetPaddingOffset, GetPaddingOffset_infershape)
// {
//     ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("GetPaddingOffset"), nullptr);
//     auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("GetPaddingOffset")->infer_shape;
//     ASSERT_NE(inferShapeFunc, nullptr);

//     gert::StorageShape inputIdsShape = {{3, 512}, {3, 512}};
//     gert::StorageShape cumOffsetsNowShape = {{3, 1}, {3, 1}};
//     gert::StorageShape tokenNumShape = {{1, 1}, {1, 1}};
//     gert::StorageShape seqLenShape = {{3, 1}, {3, 1}};
//     gert::StorageShape xRemovePaddingShape;
//     gert::StorageShape cumOffsetsOutShape;
//     gert::StorageShape paddingOffsetShape;

//     auto holder = gert::InferShapeContextFaker()
//                       .NodeIoNum(4, 3)
//                       .IrInstanceNum({1, 1, 1, 1})
//                       .InputShapes({&inputIdsShape, &cumOffsetsNowShape, &tokenNumShape, &seqLenShape})
//                       .OutputShapes({&xRemovePaddingShape, &cumOffsetsOutShape, &paddingOffsetShape})
//                       .Build();

//     ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
//     auto xRemovePadding = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
//     auto cumOffsetsOut = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(1);
//     auto paddingOffset = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(2);
//     ASSERT_EQ(ge::Shape2String(*xRemovePadding), "[1, 1536]");
//     ASSERT_EQ(ge::Shape2String(*cumOffsetsOut), "[3, 1]");
//     ASSERT_EQ(ge::Shape2String(*paddingOffset), "[1, 1536]");
// }

// TEST_F(GetPaddingOffset, GetPaddingOffset_inferdtype)
// {
//     ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("GetPaddingOffset"), nullptr);
//     auto data_type_func = gert::OpImplRegistry::GetInstance().GetOpImpl("GetPaddingOffset")->infer_datatype;
//     ASSERT_NE(data_type_func, nullptr);
//     ge::DataType inputIdsDtype = ge::DT_INT64;
//     ge::DataType cumOffsetsNowDtype = ge::DT_INT32;
//     ge::DataType tokenNumDtype = ge::DT_INT64;
//     ge::DataType seqLenDtype = ge::DT_INT32;
//     ge::DataType xRemovePaddingDtype = ge::DT_INT64;
//     ge::DataType cumOffsetsOutDtype = ge::DT_INT32;
//     ge::DataType paddingOffsetDtype = ge::DT_INT32;
//     auto context_holder = gert::InferDataTypeContextFaker()
//                               .IrInputNum(4)
//                               .NodeIoNum(4, 3)
//                               .NodeInputTd(0, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
//                               .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
//                               .NodeInputTd(2, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
//                               .NodeInputTd(3, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
//                               .NodeOutputTd(0, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
//                               .NodeOutputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
//                               .NodeOutputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
//                               .InputDataTypes({&inputIdsDtype, &cumOffsetsNowDtype, &tokenNumDtype, &seqLenDtype})
//                               .OutputDataTypes({&xRemovePaddingDtype, &cumOffsetsOutDtype, &paddingOffsetDtype})
//                               .Build();
//     auto context = context_holder.GetContext<gert::InferDataTypeContext>();
//     EXPECT_EQ(data_type_func(context), ge::GRAPH_SUCCESS);
//     ASSERT_NE(context, nullptr);
//     EXPECT_EQ(context->GetOutputDataType(0), ge::DT_INT64);
//     EXPECT_EQ(context->GetOutputDataType(1), ge::DT_INT32);
//     EXPECT_EQ(context->GetOutputDataType(2), ge::DT_INT32);
// }