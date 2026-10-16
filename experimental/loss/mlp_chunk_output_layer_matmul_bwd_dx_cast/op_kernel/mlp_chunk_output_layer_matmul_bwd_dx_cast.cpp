/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
// #include "mlp_chunk_output_layer_matmul_bwd_dx_cube.h"
#include "mlp_chunk_output_layer_matmul_bwd_dx_cast_mixed.h"

using namespace AscendC;
using namespace matmul;

constexpr bool isABShare = false;
constexpr MatmulConfig CUST_MDL = GetMDLConfig(false, false, 0, false, false, false, true);

// 630不支持把REGIST_MATMUL_OBJ放到类的成员函数或构造函数中(930可以),因此采用该宏定义的方式
#define EXEC_CHUNK_BF16_MIXED_MATMUL(AType, BType, CType, transA, transB)                                            \
    do {                                                                                                             \
        using MM_AType = matmul::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, AType, transA, LayoutMode::NONE, \
                                            isABShare>;                                                              \
        using MM_BType = matmul::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, float, transB, LayoutMode::NONE, \
                                            isABShare>;                                                              \
        using MM_CType = matmul::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, float>;                          \
        using MM_BiasType = matmul::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, float>;                       \
        using MMType = matmul::Matmul<MM_AType, MM_BType, MM_CType, MM_BiasType, CUST_MDL>;                          \
        MMType mm;                                                                                                   \
        REGIST_MATMUL_OBJ(&pipe, GetSysWorkSpacePtr(), mm, mmTiling);                                                \
        using MMComputeType = ChunkMatmulBwdDXMixedConvertCompute<MMType, AType, BType, CType, transA, transB>;      \
        MMComputeType op(mm);                                                                                        \
        op.Init(A, B, C, workspace, tiling_data, &pipe);                                                             \
        op.Process();                                                                                                \
    } while (0)

extern "C" __global__ __aicore__ void mlp_chunk_output_layer_matmul_bwd_dx_cast(GM_ADDR A, GM_ADDR B, GM_ADDR C,
                                                                                GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA(tiling_data, tiling);
    TPipe pipe;
    AscendCUtils::SetOverflow(1);
    const TCubeTiling* __restrict mmTiling = &(tiling_data.cubeTilingData);

    if (TILING_KEY_IS(0)) {
        EXEC_CHUNK_BF16_MIXED_MATMUL(float, bfloat16_t, float, false, false);
    } else if (TILING_KEY_IS(1)) {
        EXEC_CHUNK_BF16_MIXED_MATMUL(float, bfloat16_t, float, false, true);
    } else if (TILING_KEY_IS(2)) {
        EXEC_CHUNK_BF16_MIXED_MATMUL(float, bfloat16_t, float, true, false);
    } else if (TILING_KEY_IS(3)) {
        EXEC_CHUNK_BF16_MIXED_MATMUL(float, bfloat16_t, float, true, true);
    }
}
