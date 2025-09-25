/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file layer_norm_grad_v3_apt.cpp
 * \brief
 */
#include "kernel_operator.h"
#include "arch35/layer_norm_grad_v3_recompute_gamma_beta_impl.h"
#include "arch35/layer_norm_grad_v3_recompute_backward_impl.h"
#include "arch35/layer_norm_grad_v3_grouped_reduce_big_m_impl.h"
#include "arch35/layer_norm_grad_v3_grouped_reduce_big_n_impl.h"

using namespace LayerNormGradV3;

#define RECOMPUTE_FLOAT_FLOAT 501
#define RECOMPUTE_HALF_HALF 502
#define RECOMPUTE_HALF_FLOAT 503
#define RECOMPUTE_BF16_BF16 504
#define RECOMPUTE_BF16_FLOAT 505

#define GROUPED_REDUCE_BIG_M_FLOAT_FLOAT 601
#define GROUPED_REDUCE_BIG_M_HALF_HALF 602
#define GROUPED_REDUCE_BIG_M_HALF_FLOAT 603
#define GROUPED_REDUCE_BIG_M_BF16_BF16 604
#define GROUPED_REDUCE_BIG_M_BF16_FLOAT 605

#define GROUPED_REDUCE_BIG_N_FLOAT_FLOAT 701
#define GROUPED_REDUCE_BIG_N_HALF_HALF 702
#define GROUPED_REDUCE_BIG_N_HALF_FLOAT 703
#define GROUPED_REDUCE_BIG_N_BF16_BF16 704
#define GROUPED_REDUCE_BIG_N_BF16_FLOAT 705

template <typename DY_TYPE, typename GAMMA_TYPE>
__aicore__ inline void InvokeLayerNormGradV3RecomputeImpl(
    GM_ADDR dy, GM_ADDR x, GM_ADDR rstd, GM_ADDR mean, GM_ADDR gamma, GM_ADDR pd_x, GM_ADDR pd_gamma, GM_ADDR pd_beta,
    GM_ADDR workspace, TPipe& pipeIn, GM_ADDR tiling)
{
    GET_TILING_DATA_WITH_STRUCT(LayerNormGradV3TilingDataRecompute, tiling_data_in, tiling);
    const LayerNormGradV3TilingDataRecompute* __restrict tilingData = &tiling_data_in;
    LayerNormGradV3RecomputeGammaBeta<DY_TYPE> opGammaBetaBackward;
    opGammaBetaBackward.Init(dy, x, rstd, mean, pd_gamma, pd_beta, workspace, tilingData, &pipeIn);
    opGammaBetaBackward.Process();
    pipeIn.Destroy();

    TPipe pipeBackward;
    LayerNormGradV3RecomputeBackward<DY_TYPE, GAMMA_TYPE> opBackward;
    opBackward.Init(dy, x, rstd, mean, gamma, pd_x, workspace, tilingData, &pipeBackward);
    opBackward.Process();
}

template <typename DY_TYPE, typename GAMMA_TYPE>
__aicore__ inline void InvokeLayerNormGradV3GroupedReduceBigMImpl(
    GM_ADDR dy, GM_ADDR x, GM_ADDR rstd, GM_ADDR mean, GM_ADDR gamma, GM_ADDR pd_x, GM_ADDR pd_gamma, GM_ADDR pd_beta,
    GM_ADDR workspace, TPipe& pipeIn, GM_ADDR tiling)
{
    GET_TILING_DATA_WITH_STRUCT(LayerNormGradV3TilingDataGroupedReduceBigM, tiling_data_in, tiling);
    const LayerNormGradV3TilingDataGroupedReduceBigM* __restrict tilingData = &tiling_data_in;
    LayerNormGradV3GroupedReduceBigMBackward<DY_TYPE, GAMMA_TYPE> opBackward;
    opBackward.Init(dy, x, rstd, mean, gamma, pd_x, workspace, tilingData, &pipeIn);
    opBackward.Process();
    pipeIn.Destroy();

    TPipe pipeGammaBetaBackward;
    LayerNormGradV3GroupedReduceBigMGammaBeta<DY_TYPE> opGammaBetaBackward;
    opGammaBetaBackward.Init(dy, x, rstd, mean, pd_gamma, pd_beta, workspace, tilingData, &pipeGammaBetaBackward);
    opGammaBetaBackward.Process();
}

template <typename DY_TYPE, typename GAMMA_TYPE>
__aicore__ inline void InvokeLayerNormGradV3GroupedReduceBigNImpl(
    GM_ADDR dy, GM_ADDR x, GM_ADDR rstd, GM_ADDR mean, GM_ADDR gamma, GM_ADDR pd_x, GM_ADDR pd_gamma, GM_ADDR pd_beta,
    GM_ADDR workspace, TPipe& pipeIn, GM_ADDR tiling)
{
    GET_TILING_DATA_WITH_STRUCT(LayerNormGradV3TilingDataGroupedReduceBigN, tiling_data_in, tiling);
    const LayerNormGradV3TilingDataGroupedReduceBigN* __restrict tilingData = &tiling_data_in;

    LayerNormGradV3GroupedReduceBigNGammaBeta<DY_TYPE> opGammaBetaBackward;
    opGammaBetaBackward.Init(dy, x, rstd, mean, pd_gamma, pd_beta, workspace, tilingData, &pipeIn);
    opGammaBetaBackward.Process();
    pipeIn.Destroy();

    TPipe pipeBackward;
    LayerNormGradV3GroupedReduceBigNBackward<DY_TYPE, GAMMA_TYPE> opBackward;
    opBackward.Init(dy, x, rstd, mean, gamma, pd_x, workspace, tilingData, &pipeBackward);
    opBackward.Process();
}

extern "C" __global__ __aicore__ void layer_norm_grad_v3(
    GM_ADDR dy, GM_ADDR x, GM_ADDR rstd, GM_ADDR mean, GM_ADDR gamma, GM_ADDR pd_x, GM_ADDR pd_gamma, GM_ADDR pd_beta,
    GM_ADDR workspace, GM_ADDR tiling)
{
    TPipe pipeIn;
    GM_ADDR usrWorkspace = AscendC::GetUserWorkspace(workspace);

    // RECOMPUTE
    if (TILING_KEY_IS(RECOMPUTE_FLOAT_FLOAT)) {
        InvokeLayerNormGradV3RecomputeImpl<float, float>(
            dy, x, rstd, mean, gamma, pd_x, pd_gamma, pd_beta, usrWorkspace, pipeIn, tiling);
        return;
    }
    if (TILING_KEY_IS(RECOMPUTE_HALF_HALF)) {
        InvokeLayerNormGradV3RecomputeImpl<half, half>(
            dy, x, rstd, mean, gamma, pd_x, pd_gamma, pd_beta, usrWorkspace, pipeIn, tiling);
        return;
    }
    if (TILING_KEY_IS(RECOMPUTE_HALF_FLOAT)) {
        InvokeLayerNormGradV3RecomputeImpl<half, float>(
            dy, x, rstd, mean, gamma, pd_x, pd_gamma, pd_beta, usrWorkspace, pipeIn, tiling);
        return;
    }
    if (TILING_KEY_IS(RECOMPUTE_BF16_BF16)) {
        InvokeLayerNormGradV3RecomputeImpl<bfloat16_t, bfloat16_t>(
            dy, x, rstd, mean, gamma, pd_x, pd_gamma, pd_beta, usrWorkspace, pipeIn, tiling);
        return;
    }
    if (TILING_KEY_IS(RECOMPUTE_BF16_FLOAT)) {
        InvokeLayerNormGradV3RecomputeImpl<bfloat16_t, float>(
            dy, x, rstd, mean, gamma, pd_x, pd_gamma, pd_beta, usrWorkspace, pipeIn, tiling);
        return;
    }

    // GROUPED_REDUCE_BIG_M
    if (TILING_KEY_IS(GROUPED_REDUCE_BIG_M_FLOAT_FLOAT)) {
        InvokeLayerNormGradV3GroupedReduceBigMImpl<DTYPE_DY, DTYPE_GAMMA>(
            dy, x, rstd, mean, gamma, pd_x, pd_gamma, pd_beta, usrWorkspace, pipeIn, tiling);
        return;
    }
    if (TILING_KEY_IS(GROUPED_REDUCE_BIG_M_HALF_HALF)) {
        InvokeLayerNormGradV3GroupedReduceBigMImpl<DTYPE_DY, DTYPE_GAMMA>(
            dy, x, rstd, mean, gamma, pd_x, pd_gamma, pd_beta, usrWorkspace, pipeIn, tiling);
        return;
    }
    if (TILING_KEY_IS(GROUPED_REDUCE_BIG_M_HALF_FLOAT)) {
        InvokeLayerNormGradV3GroupedReduceBigMImpl<DTYPE_DY, DTYPE_GAMMA>(
            dy, x, rstd, mean, gamma, pd_x, pd_gamma, pd_beta, usrWorkspace, pipeIn, tiling);
        return;
    }
    if (TILING_KEY_IS(GROUPED_REDUCE_BIG_M_BF16_BF16)) {
        InvokeLayerNormGradV3GroupedReduceBigMImpl<DTYPE_DY, DTYPE_GAMMA>(
            dy, x, rstd, mean, gamma, pd_x, pd_gamma, pd_beta, usrWorkspace, pipeIn, tiling);
        return;
    }
    if (TILING_KEY_IS(GROUPED_REDUCE_BIG_M_BF16_FLOAT)) {
        InvokeLayerNormGradV3GroupedReduceBigMImpl<DTYPE_DY, DTYPE_GAMMA>(
            dy, x, rstd, mean, gamma, pd_x, pd_gamma, pd_beta, usrWorkspace, pipeIn, tiling);
        return;
    }

    // GROUPED_REDUCE_BIG_N
    if (TILING_KEY_IS(GROUPED_REDUCE_BIG_N_FLOAT_FLOAT)) {
        InvokeLayerNormGradV3GroupedReduceBigNImpl<DTYPE_DY, DTYPE_GAMMA>(
            dy, x, rstd, mean, gamma, pd_x, pd_gamma, pd_beta, usrWorkspace, pipeIn, tiling);
        return;
    }
    if (TILING_KEY_IS(GROUPED_REDUCE_BIG_N_HALF_HALF)) {
        InvokeLayerNormGradV3GroupedReduceBigNImpl<DTYPE_DY, DTYPE_GAMMA>(
            dy, x, rstd, mean, gamma, pd_x, pd_gamma, pd_beta, usrWorkspace, pipeIn, tiling);
        return;
    }
    if (TILING_KEY_IS(GROUPED_REDUCE_BIG_N_HALF_FLOAT)) {
        InvokeLayerNormGradV3GroupedReduceBigNImpl<DTYPE_DY, DTYPE_GAMMA>(
            dy, x, rstd, mean, gamma, pd_x, pd_gamma, pd_beta, usrWorkspace, pipeIn, tiling);
        return;
    }
    if (TILING_KEY_IS(GROUPED_REDUCE_BIG_N_BF16_BF16)) {
        InvokeLayerNormGradV3GroupedReduceBigNImpl<DTYPE_DY, DTYPE_GAMMA>(
            dy, x, rstd, mean, gamma, pd_x, pd_gamma, pd_beta, usrWorkspace, pipeIn, tiling);
        return;
    }
    if (TILING_KEY_IS(GROUPED_REDUCE_BIG_N_BF16_FLOAT)) {
        InvokeLayerNormGradV3GroupedReduceBigNImpl<DTYPE_DY, DTYPE_GAMMA>(
            dy, x, rstd, mean, gamma, pd_x, pd_gamma, pd_beta, usrWorkspace, pipeIn, tiling);
        return;
    }

    return;
}
