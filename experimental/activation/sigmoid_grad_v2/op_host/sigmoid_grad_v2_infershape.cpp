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
 * @file sigmoid_grad_v2_infershape.cpp
 */
#include "log/log.h"
#include "register/op_impl_registry.h"

namespace ops {
static ge::graphStatus InferShapeSigmoidGradV2(gert::InferShapeContext* context)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE("SigmoidGradV2", "context is nullptr"), return ge::GRAPH_FAILED);
    const gert::Shape* yShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, yShape);
    gert::Shape* dxShape = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, dxShape);
    *dxShape = *yShape;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(SigmoidGradV2).InferShape(InferShapeSigmoidGradV2);
}  // namespace ops
