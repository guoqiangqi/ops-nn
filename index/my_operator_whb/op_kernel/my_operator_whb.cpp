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
 * \file my_operator_whb.cpp
 * \brief
 */

#include "kernel_operator.h"
#include "my_operator_whb.h"

using namespace AscendC;
using namespace MyOperatorWhb;

extern "C" __global__ __aicore__ void my_operator_whb(
    GM_ADDR x1, GM_ADDR x3, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    GM_ADDR usrWorkspace = GetUserWorkspace(workspace);
    TPipe pipe;

    MyOperatorWhbKernel<DTYPE_X1, DTYPE_X3> op;
    op.Init(x1, x3, y, usrWorkspace, &tilingData, &pipe);
    op.Process();
    pipe.Destroy();
}