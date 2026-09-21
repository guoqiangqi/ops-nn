/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under CANN Open Software License Agreement Version 2.0.
 */

#include <gtest/gtest.h>
#include "op_infer_datatype_context_builder.h"

namespace ops {
ge::graphStatus InferDataTypeForFastGeluV2(gert::InferDataTypeContext* context);
}

TEST(FastGeluV2GraphInfer, PropagatesDescriptorDtype)
{
    for (const auto dtype : {ge::DT_FLOAT16, ge::DT_BF16, ge::DT_FLOAT}) {
        gert::OpInferDataTypeContextBuilder builder;
        builder.OpType("FastGeluV2").OpName("FastGeluV2");
        builder.IONum(1, 1);
        builder.InputTensorDesc(0, dtype, ge::FORMAT_ND, ge::FORMAT_ND);
        builder.OutputTensorDesc(0, ge::FORMAT_ND, ge::FORMAT_ND);
        auto holder = builder.Build();
        auto* context = holder.GetContext();
        ASSERT_NE(context, nullptr);
        ASSERT_EQ(ops::InferDataTypeForFastGeluV2(context), ge::GRAPH_SUCCESS);
        EXPECT_EQ(context->GetOutputDataType(0), dtype);
    }
}

TEST(FastGeluV2GraphInfer, RejectsNullContext)
{
    EXPECT_EQ(ops::InferDataTypeForFastGeluV2(nullptr), ge::GRAPH_FAILED);
}
