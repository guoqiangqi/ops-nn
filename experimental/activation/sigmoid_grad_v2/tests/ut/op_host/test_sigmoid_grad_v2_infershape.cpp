/**
 * This file is part of the OpenBOAT project at Harbin Institute of Technology (HIT)
 *
 * Copyright (c) 2025 AISS Group, Harbin Institute of Technology (HIT).
 * All Rights Reserved.
 *
 * Authors (accounts):
 * - Zhang Taining <@Ja_Morant__>
 * - Su Tonghua <@sutonghua>
 * - Li Xing <@li-xingHIT>
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU Lesser General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public License
 * along with this program.  If not, see <https://www.gnu.org/licenses/>.
 * @file test_sigmoid_grad_v2_infershape.cpp
 */

#include <gtest/gtest.h>

#include "kernel_run_context_facker.h"
#include "register/op_impl_registry.h"

TEST(SigmoidGradV2InferShapeTest, copies_y_shape)
{
    auto inferShape = gert::OpImplRegistry::GetInstance().GetOpImpl("SigmoidGradV2")->infer_shape;
    ASSERT_NE(inferShape, nullptr);
    gert::StorageShape yShape = {{8, 2047}, {8, 2047}};
    gert::StorageShape dyShape = {{8, 2047}, {8, 2047}};
    gert::StorageShape dxShape;
    auto holder = gert::InferShapeContextFaker()
        .NodeIoNum(2, 1)
        .IrInstanceNum({1, 1})
        .InputShapes({&yShape, &dyShape})
        .OutputShapes({&dxShape})
        .Build();
    ASSERT_EQ(inferShape(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
    const auto* output = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    ASSERT_NE(output, nullptr);
    EXPECT_EQ(output->GetDim(0), 8);
    EXPECT_EQ(output->GetDim(1), 2047);
}
