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
#include "matmul_base.h"

using namespace AscendC;
using namespace matmul;
constexpr MatmulConfig CUST_MDL = GetMDLConfig(false, false, 0, false, false, false, true);

#define EXEC_MATMUL_BASE0                                                                        \
    using xType = MatmulType<AscendC::TPosition::GM, CubeFormat::ND, tensor_type, trans_a>;      \
    using weightType = MatmulType<AscendC::TPosition::GM, CubeFormat::ND, tensor_type, trans_b>; \
    using yType = MatmulType<AscendC::TPosition::GM, CubeFormat::ND, y_type>;                    \
    using biasType = MatmulType<AscendC::TPosition::GM, CubeFormat::ND, tensor_type>;            \
    using matmulType = matmul::MatmulImpl<xType, weightType, yType, biasType, CUST_MDL>;         \
    matmulType mm;                                                                               \
    mm.SetSubBlockIdx(0);

#define EXEC_MATMUL_BASE1                                                                                           \
    mm.Init(mmTiling, &tPipe);                                                                                      \
    MATMUL_BASE::MatmulBaseCompute<decltype(mm), tensor_type, y_type, trans_a, trans_b> computeOp(mm, tiling_data); \
    computeOp.Init(a, b, y);                                                                                        \
    MATMUL_BASE::MatmulBaseProcess<decltype(computeOp)> op(computeOp, tiling_data);                                 \
    op.Init();                                                                                                      \
    op.Process();

extern "C" __global__ __aicore__ void mlp_matmul_base(GM_ADDR a, GM_ADDR b, GM_ADDR y, GM_ADDR workspace,
                                                      GM_ADDR tiling)
{
    if (g_coreType == AIV) {
        return;
    }

    GET_TILING_DATA(tiling_data, tiling);

    TPipe tPipe;
    AscendCUtils::SetOverflow(1);

    const TCubeTiling* __restrict mmTiling = &(tiling_data.mmTilingData);

    if (TILING_KEY_IS(0)) {
        constexpr bool trans_a = false;
        constexpr bool trans_b = false;
        using tensor_type = half;
        using y_type = half;
        EXEC_MATMUL_BASE0
#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 220
        PRELOAD(4); // If comment this line, the program will be blocked.
#endif
        EXEC_MATMUL_BASE1
    } else if (TILING_KEY_IS(1)) {
        constexpr bool trans_a = false;
        constexpr bool trans_b = true;
        using tensor_type = half;
        using y_type = half;
        EXEC_MATMUL_BASE0
#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 220
        PRELOAD(4); // If comment this line, the program will be blocked.
#endif
        EXEC_MATMUL_BASE1
    } else if (TILING_KEY_IS(2)) {
        constexpr bool trans_a = true;
        constexpr bool trans_b = false;
        using tensor_type = half;
        using y_type = half;
        EXEC_MATMUL_BASE0
#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 220
        PRELOAD(4); // If comment this line, the program will be blocked.
#endif
        EXEC_MATMUL_BASE1
    } else if (TILING_KEY_IS(3)) {
        constexpr bool trans_a = true;
        constexpr bool trans_b = true;
        using tensor_type = half;
        using y_type = half;
        EXEC_MATMUL_BASE0
#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 220
        PRELOAD(4); // If comment this line, the program will be blocked.
#endif
        EXEC_MATMUL_BASE1
    } else if (TILING_KEY_IS(4)) {
        constexpr bool trans_a = false;
        constexpr bool trans_b = false;
        using tensor_type = bfloat16_t;
        using y_type = bfloat16_t;
        EXEC_MATMUL_BASE0
#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 220
        PRELOAD(4); // If comment this line, the program will be blocked.
#endif
        EXEC_MATMUL_BASE1
    } else if (TILING_KEY_IS(5)) {
        constexpr bool trans_a = false;
        constexpr bool trans_b = true;
        using tensor_type = bfloat16_t;
        using y_type = bfloat16_t;
        EXEC_MATMUL_BASE0
#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 220
        PRELOAD(4); // If comment this line, the program will be blocked.
#endif
        EXEC_MATMUL_BASE1
    } else if (TILING_KEY_IS(6)) {
        constexpr bool trans_a = true;
        constexpr bool trans_b = false;
        using tensor_type = bfloat16_t;
        using y_type = bfloat16_t;
        EXEC_MATMUL_BASE0
#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 220
        PRELOAD(4); // If comment this line, the program will be blocked.
#endif
        EXEC_MATMUL_BASE1
    } else if (TILING_KEY_IS(7)) {
        constexpr bool trans_a = true;
        constexpr bool trans_b = true;
        using tensor_type = bfloat16_t;
        using y_type = bfloat16_t;
        EXEC_MATMUL_BASE0
#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 220
        PRELOAD(4); // If comment this line, the program will be blocked.
#endif
        EXEC_MATMUL_BASE1
    } else if (TILING_KEY_IS(8)) {
        constexpr bool trans_a = false;
        constexpr bool trans_b = false;
        using tensor_type = float;
        using y_type = float;
        EXEC_MATMUL_BASE0
#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 220
        PRELOAD(4); // If comment this line, the program will be blocked.
#endif
        EXEC_MATMUL_BASE1
    } else if (TILING_KEY_IS(9)) {
        constexpr bool trans_a = false;
        constexpr bool trans_b = true;
        using tensor_type = float;
        using y_type = float;
        EXEC_MATMUL_BASE0
#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 220
        PRELOAD(4); // If comment this line, the program will be blocked.
#endif
        EXEC_MATMUL_BASE1
    } else if (TILING_KEY_IS(10)) {
        constexpr bool trans_a = true;
        constexpr bool trans_b = false;
        using tensor_type = float;
        using y_type = float;
        EXEC_MATMUL_BASE0
#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 220
        PRELOAD(4); // If comment this line, the program will be blocked.
#endif
        EXEC_MATMUL_BASE1
    } else if (TILING_KEY_IS(11)) {
        constexpr bool trans_a = true;
        constexpr bool trans_b = true;
        using tensor_type = float;
        using y_type = float;
        EXEC_MATMUL_BASE0
#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 220
        PRELOAD(4); // If comment this line, the program will be blocked.
#endif
        EXEC_MATMUL_BASE1
    } else if (TILING_KEY_IS(12)) {
        constexpr bool trans_a = false;
        constexpr bool trans_b = false;
        using tensor_type = bfloat16_t;
        using y_type = float;
        EXEC_MATMUL_BASE0
#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 220
        PRELOAD(4); // If comment this line, the program will be blocked.
#endif
        EXEC_MATMUL_BASE1
    } else if (TILING_KEY_IS(13)) {
        constexpr bool trans_a = false;
        constexpr bool trans_b = true;
        using tensor_type = bfloat16_t;
        using y_type = float;
        EXEC_MATMUL_BASE0
#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 220
        PRELOAD(4); // If comment this line, the program will be blocked.
#endif
        EXEC_MATMUL_BASE1
    } else if (TILING_KEY_IS(14)) {
        constexpr bool trans_a = true;
        constexpr bool trans_b = false;
        using tensor_type = bfloat16_t;
        using y_type = float;
        EXEC_MATMUL_BASE0
#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 220
        PRELOAD(4); // If comment this line, the program will be blocked.
#endif
        EXEC_MATMUL_BASE1
    } else if (TILING_KEY_IS(15)) {
        constexpr bool trans_a = true;
        constexpr bool trans_b = true;
        using tensor_type = bfloat16_t;
        using y_type = float;
        EXEC_MATMUL_BASE0
#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 220
        PRELOAD(4); // If comment this line, the program will be blocked.
#endif
        EXEC_MATMUL_BASE1
    } else if (TILING_KEY_IS(16)) {
        constexpr bool trans_a = false;
        constexpr bool trans_b = false;
        using tensor_type = half;
        using y_type = float;
        EXEC_MATMUL_BASE0
#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 220
        PRELOAD(4); // If comment this line, the program will be blocked.
#endif
        EXEC_MATMUL_BASE1
    } else if (TILING_KEY_IS(17)) {
        constexpr bool trans_a = false;
        constexpr bool trans_b = true;
        using tensor_type = half;
        using y_type = float;
        EXEC_MATMUL_BASE0
#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 220
        PRELOAD(4); // If comment this line, the program will be blocked.
#endif
        EXEC_MATMUL_BASE1
    } else if (TILING_KEY_IS(18)) {
        constexpr bool trans_a = true;
        constexpr bool trans_b = false;
        using tensor_type = half;
        using y_type = float;
        EXEC_MATMUL_BASE0
#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 220
        PRELOAD(4); // If comment this line, the program will be blocked.
#endif
        EXEC_MATMUL_BASE1
    } else if (TILING_KEY_IS(19)) {
        constexpr bool trans_a = true;
        constexpr bool trans_b = true;
        using tensor_type = half;
        using y_type = float;
        EXEC_MATMUL_BASE0
#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 220
        PRELOAD(4); // If comment this line, the program will be blocked.
#endif
        EXEC_MATMUL_BASE1
    }
}
