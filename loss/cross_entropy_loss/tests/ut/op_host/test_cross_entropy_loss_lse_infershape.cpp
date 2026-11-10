/**
 * Copyright (c) 2026 CANN Contributors.
 * This program is free software, you can redistribute it and/or modify it under
 * the terms and conditions of CANN Open Software License Agreement Version 2.0
 * (the "License"). Please refer to the License for details. You may not use
 * this file except in compliance with the License. THIS SOFTWARE IS PROVIDED ON
 * AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS
 * FOR A PARTICULAR PURPOSE. See LICENSE in the root of the software repository
 * for the full text of the License.
 */
#ifdef CROSS_ENTROPY_LOSS_A5_LSE
#include "ut_op_common.h"
#include "ut_op_util.h"
#include <gtest/gtest.h>
using ut_util::ToVector;

TEST(CrossEntropyLossLseA5, OutputModesAndDynamicShapes)
{
    for (int64_t n : {512, 0, -1}) {
        for (bool log : {false, true}) {
            for (bool lse : {false, true}) {
                gert::StorageShape input = {{n, 155648}, {n, 155648}}, target = {{n}, {n}};
                gert::StorageShape loss = {{1}, {1}}, lp = {{1}, {1}}, z = {{1}, {1}}, l = {{1}, {1}};
                auto holder = gert::InferShapeContextFaker()
                                  .SetOpType("CrossEntropyLoss")
                                  .NodeIoNum(2, 4)
                                  .IrInstanceNum({1, 1, 0})
                                  .InputShapes({&input, &target})
                                  .OutputShapes({&loss, &lp, &z, &l})
                                  .NodeInputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                                  .NodeInputTd(1, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                                  .NodeAttrs(
                                      {{"reduction", Ops::NN::AnyValue::CreateFrom<std::string>("none")},
                                       {"ignore_index", Ops::NN::AnyValue::CreateFrom<int64_t>(-100)},
                                       {"label_smoothing", Ops::NN::AnyValue::CreateFrom<float>(0.0f)},
                                       {"lse_square_scale_for_zloss", Ops::NN::AnyValue::CreateFrom<float>(0.0f)},
                                       {"return_zloss", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                       {"return_log_prob", Ops::NN::AnyValue::CreateFrom<bool>(log)},
                                       {"return_lse", Ops::NN::AnyValue::CreateFrom<bool>(lse)}})
                                  .Build();
                auto* context = holder.GetContext<gert::InferShapeContext>();
                auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl("CrossEntropyLoss");
                ASSERT_NE(impl, nullptr);
                ASSERT_EQ(impl->infer_shape(context), ge::GRAPH_SUCCESS);
                EXPECT_EQ(ToVector(*context->GetOutputShape(0)), std::vector<int64_t>({n}));
                EXPECT_EQ(ToVector(*context->GetOutputShape(1)),
                          log ? std::vector<int64_t>({n, 155648}) : std::vector<int64_t>({0}));
                EXPECT_EQ(ToVector(*context->GetOutputShape(3)), std::vector<int64_t>({lse ? n : (log ? 1 : 0)}));
                EXPECT_EQ(ToVector(*context->GetOutputShape(2)), std::vector<int64_t>({log && !lse ? 1 : 0}));
            }
        }
    }
}
#endif
