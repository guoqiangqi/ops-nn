/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file fused_mat_mul.cpp
 * \brief 5162 (arch51) FusedMatMul: Blaze basic + inline (随路) activation (fp16).
 */
#include "../../../mat_mul_v3/arch35/mat_mul_tiling_data.h"
#include "../arch35/fused_mat_mul_tilingkey.h"
#include "../arch35/fused_mat_mul_tiling_key_public.h"
#include "../../../mat_mul_v3/arch35/mat_mul_pingpong_basic.h"

using namespace AscendC;

#ifndef DTYPE_BIAS
#define DTYPE_BIAS DTYPE_X1
#endif

template <int8_t API_LEVEL, int8_t TRANS_MODEL, int8_t BATCH_ITER_MODEL, int8_t MODEL, int8_t FULL_LOAD,
          int8_t L0C2OUT_MODEL, int8_t OPTYPE, int8_t INNER_PRECISE>
__global__ __aicore__ void fused_mat_mul(GM_ADDR x1GM, GM_ADDR x2GM, GM_ADDR biasGM, GM_ADDR x3GM, GM_ADDR yGM,
                                         GM_ADDR workspaceGM, GM_ADDR tilingGM)
{
    AscendC::InitSocState();
    constexpr bool aTran = (TRANS_MODEL == 1 || TRANS_MODEL == 3);
    constexpr bool bTran = (TRANS_MODEL == 2 || TRANS_MODEL == 3);
    using layoutA = AscendC::Std::conditional_t<aTran, asc::te::dn_ext_layout_ptn, asc::te::nd_ext_layout_ptn>;
    using layoutB = AscendC::Std::conditional_t<bTran, asc::te::dn_ext_layout_ptn, asc::te::nd_ext_layout_ptn>;
    using layoutC = asc::te::nd_ext_layout_ptn;

    REGISTER_TILING_DEFAULT(MatMulV3BasicTilingData);
    GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);

    // 5162 fused activation is inline (随路) in the cube path: route through the basic
    // BlockMmad and carry the op code in FUSED_OP_TYPE (codes aligned with F_OPTYPE_*).
    // Translate the op's F_OPTYPE_* code to the arch51 block's private FUSED_OP_TYPE code:
    // NONE(0)/GELU_ERF(3)/GELU_TANH(4)/RELU(5) already align with the block codes; SIGMOID(10) -> 7.
    constexpr uint64_t kBlockOpType = (OPTYPE == F_OPTYPE_SIGMOID) ?
                                          7UL :
                                          ((OPTYPE == F_OPTYPE_SILU) ? 6UL : static_cast<uint64_t>(OPTYPE));
    MatmulV3Advanced::MatMulBasicKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, layoutA, layoutB, layoutC,
                                        MAT_MUL_NO_FULL_LOAD, kBlockOpType>(x1GM, x2GM, biasGM, yGM, nullptr,
                                                                            tilingData);
}
