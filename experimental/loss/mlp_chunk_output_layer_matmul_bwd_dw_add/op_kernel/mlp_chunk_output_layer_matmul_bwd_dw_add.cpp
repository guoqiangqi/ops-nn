/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "mlp_chunk_output_layer_matmul_bwd_dw_add.h"
#include "kernel_operator.h"
using namespace AscendC;
using namespace matmul;

constexpr MatmulConfig CUST_MDL = GetMDLConfig(false, false, 0, false, false, false, true);

// 630不支持把REGIST_MATMUL_OBJ放到类的成员函数或构造函数中(930可以),因此采用该宏定义的方式
#define EXEC_CHUNK_MATMUL(AType, BType, CType, transA, transB)                                         \
    do {                                                                                               \
        using MM_AType = matmul::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, AType, transA>;    \
        using MM_BType = matmul::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, BType, transB>;    \
        using MM_CType = matmul::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, float>;            \
        using MM_BiasType = matmul::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, CType>;         \
        using MMType = matmul::Matmul<MM_AType, MM_BType, MM_CType, MM_BiasType, CUST_MDL>;            \
        MMType mm;                                                                                     \
        REGIST_MATMUL_OBJ(&pipe, GetSysWorkSpacePtr(), mm, mmTiling);                                  \
        using MMComputeType = ChunkMatmulBwdDWAddCompute<MMType, AType, BType, CType, transA, transB>; \
        MMComputeType op(mm);                                                                          \
        op.Init(A, B, C, D, workspace, tiling_data, &pipe);                                            \
        op.Process();                                                                                  \
    } while (0)

extern "C" __global__ __aicore__ void mlp_chunk_output_layer_matmul_bwd_dw_add(GM_ADDR A, GM_ADDR B, GM_ADDR C,
                                                                               GM_ADDR D, GM_ADDR workspace,
                                                                               GM_ADDR tiling)
{
    GET_TILING_DATA(tiling_data, tiling);
    TPipe pipe;
    AscendCUtils::SetOverflow(1);
    const TCubeTiling* __restrict mmTiling = &(tiling_data.cubeTilingData);

    if (TILING_KEY_IS(0)) {
        EXEC_CHUNK_MATMUL(bfloat16_t, bfloat16_t, bfloat16_t, false, false);
    } else if (TILING_KEY_IS(1)) {
        EXEC_CHUNK_MATMUL(bfloat16_t, bfloat16_t, bfloat16_t, false, true);
    } else if (TILING_KEY_IS(2)) {
        EXEC_CHUNK_MATMUL(bfloat16_t, bfloat16_t, bfloat16_t, true, false);
    } else if (TILING_KEY_IS(3)) {
        EXEC_CHUNK_MATMUL(bfloat16_t, bfloat16_t, bfloat16_t, true, true);
    } else if (TILING_KEY_IS(4)) {
        EXEC_CHUNK_MATMUL(bfloat16_t, bfloat16_t, float, false, false);
    } else if (TILING_KEY_IS(5)) {
        EXEC_CHUNK_MATMUL(bfloat16_t, bfloat16_t, float, false, true);
    } else if (TILING_KEY_IS(6)) {
        EXEC_CHUNK_MATMUL(bfloat16_t, bfloat16_t, float, true, false);
    } else if (TILING_KEY_IS(7)) {
        EXEC_CHUNK_MATMUL(bfloat16_t, bfloat16_t, float, true, true);
    } else if (TILING_KEY_IS(8)) {
        EXEC_CHUNK_MATMUL(float, float, float, false, false);
    } else if (TILING_KEY_IS(9)) {
        EXEC_CHUNK_MATMUL(float, float, float, false, true);
    } else if (TILING_KEY_IS(10)) {
        EXEC_CHUNK_MATMUL(float, float, float, true, false);
    } else if (TILING_KEY_IS(11)) {
        EXEC_CHUNK_MATMUL(float, float, float, true, true);
    }
}
