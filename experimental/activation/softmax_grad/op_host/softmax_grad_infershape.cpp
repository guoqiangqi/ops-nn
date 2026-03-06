/**
 * This file is part of the OpenBOAT project at Nanjing University of Information Science & Technology(NUIST)
 * and is contributed to the CANN Open Software.
 *
 * Copyright (c) 2025 AISS Group,  Nanjing University of Information Science & Technology(NUIST).
 * All Rights Reserved.
 *
 * Authors (accounts):

 * - Yu Wenbin <@yu-fachen>
 * - Liang Ke <@gcw_QGCmxkgB>
 *
 * This program is free software: you can redistribute it and/or modify it.
 * Licensed under the CANN Open Software License Agreement Version 2.0 (the "License").
 * You may not use this file except in compliance with the License.
 * See the LICENSE file at the root of the repository for the full text of the License.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTIES OF ANY KIND, EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 */

/*!
 * \file softmax_grad_infershape.cpp
 * \brief
 */
#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;

namespace ops {

    static ge::graphStatus InferShapeSoftmaxGrad(gert::InferShapeContext* context)
    {
        return GRAPH_SUCCESS;
    }

    static ge::graphStatus InferDataTypeSoftmaxGrad(gert::InferDataTypeContext* context)
    {
        return GRAPH_SUCCESS;
    }
    IMPL_OP_INFERSHAPE(SoftmaxGrad).InferShape(InferShapeSoftmaxGrad).InferDataType(InferDataTypeSoftmaxGrad);
}
