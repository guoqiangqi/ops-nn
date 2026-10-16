/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "kernel_operator.h"
#include "mlp_matmul_add.h"

using namespace AscendC;
using namespace matmul;

#define EXEC_MATMUL_ADD                                                                                               \
    using xType = MatmulType<AscendC::TPosition::GM, CubeFormat::ND, tensor_type, trans_a>;                           \
    using weightType = MatmulType<AscendC::TPosition::GM, CubeFormat::ND, tensor_type, trans_b>;                      \
    using yType = MatmulType<AscendC::TPosition::GM, CubeFormat::ND, c_type>;                                         \
    using biasType = MatmulType<AscendC::TPosition::GM, CubeFormat::ND, tensor_type>;                                 \
    using matmulType = matmul::Matmul<xType, weightType, yType, biasType, CFG_MDL>;                                   \
    matmulType mm;                                                                                                    \
    REGIST_MATMUL_OBJ(&tPipe, GetSysWorkSpacePtr(), mm, mmTiling);                                                    \
    mlp_ops_matmul_add::MatmulAddCompute<decltype(mm), tensor_type, c_type, trans_a, trans_b> computeOp(mm, tPipe,    \
                                                                                                        tiling_data); \
    computeOp.Init(a, b, c, y, user);                                                                                 \
    mlp_ops_matmul_add::MatmulAddProcess<decltype(computeOp)> op(computeOp, tiling_data);                             \
    op.Init();                                                                                                        \
    op.Process();

extern "C" __global__ __aicore__ void mlp_matmul_add(GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR y, GM_ADDR workspace,
                                                     GM_ADDR tiling)
{
    GET_TILING_DATA(tiling_data, tiling);

    TPipe tPipe;
    AscendCUtils::SetOverflow(1);

    const TCubeTiling* __restrict mmTiling = &(tiling_data.mmTilingData);

    SetSysWorkspace(workspace);
    __gm__ uint8_t* user = GetUserWorkspace(workspace);

    if (TILING_KEY_IS(0)) {
        constexpr bool trans_a = false;
        constexpr bool trans_b = false;
        using tensor_type = half;
        using c_type = float;
        EXEC_MATMUL_ADD
    } else if (TILING_KEY_IS(1)) {
        constexpr bool trans_a = false;
        constexpr bool trans_b = true;
        using tensor_type = half;
        using c_type = float;
        EXEC_MATMUL_ADD
    } else if (TILING_KEY_IS(2)) {
        constexpr bool trans_a = true;
        constexpr bool trans_b = false;
        using tensor_type = half;
        using c_type = float;
        EXEC_MATMUL_ADD
    } else if (TILING_KEY_IS(3)) {
        constexpr bool trans_a = true;
        constexpr bool trans_b = true;
        using tensor_type = half;
        using c_type = float;
        EXEC_MATMUL_ADD
    } else if (TILING_KEY_IS(4)) {
        constexpr bool trans_a = false;
        constexpr bool trans_b = false;
        using tensor_type = bfloat16_t;
        using c_type = float;
        EXEC_MATMUL_ADD
    } else if (TILING_KEY_IS(5)) {
        constexpr bool trans_a = false;
        constexpr bool trans_b = true;
        using tensor_type = bfloat16_t;
        using c_type = float;
        EXEC_MATMUL_ADD
    } else if (TILING_KEY_IS(6)) {
        constexpr bool trans_a = true;
        constexpr bool trans_b = false;
        using tensor_type = bfloat16_t;
        using c_type = float;
        EXEC_MATMUL_ADD
    } else if (TILING_KEY_IS(7)) {
        constexpr bool trans_a = true;
        constexpr bool trans_b = true;
        using tensor_type = bfloat16_t;
        using c_type = float;
        EXEC_MATMUL_ADD
    }
}
