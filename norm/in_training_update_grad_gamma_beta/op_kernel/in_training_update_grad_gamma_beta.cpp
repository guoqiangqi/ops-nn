/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file in_training_update_grad_gamma_beta.cpp
 * \brief arch35 kernel entry. The template parameter is instantiated by the build tool from the
 *        TPL selector list in arch35/in_training_update_grad_gamma_beta_tiling_key.h (single
 *        instance, DTYPE_MODE=0 for the only supported float32; the TilingKey is carried by the
 *        template-parameter mechanism instead of the deprecated TILING_KEY_IS macros).
 */

#include "arch35/in_training_update_grad_gamma_beta.h"

#ifdef __CCE_KT_TEST__
extern "C" __global__ __aicore__ void in_training_update_grad_gamma_beta(GM_ADDR res_gamma, GM_ADDR res_beta,
                                                                         GM_ADDR pd_gamma, GM_ADDR pd_beta,
                                                                         GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA_WITH_STRUCT(INTrainingUpdateGradGammaBetaTilingData, tilingData, tiling);
    AscendC::TPipe pipe;
    INTrainingUpdateGradGammaBeta::KernelINTrainingUpdateGradGammaBeta<float> op;
    op.Init(res_gamma, res_beta, pd_gamma, pd_beta, &tilingData, &pipe);
    op.Process();
}
#else
template <int DTYPE_MODE>
__global__ __aicore__ void in_training_update_grad_gamma_beta(GM_ADDR res_gamma, GM_ADDR res_beta, GM_ADDR pd_gamma,
                                                              GM_ADDR pd_beta, GM_ADDR workspace, GM_ADDR tiling)
{
    static_assert(DTYPE_MODE == 0, "only float32 (DTYPE_MODE=0) is supported by the REG_OP contract");
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(INTrainingUpdateGradGammaBetaTilingData);
    GET_TILING_DATA_WITH_STRUCT(INTrainingUpdateGradGammaBetaTilingData, tilingData, tiling);
    AscendC::TPipe pipe;
    INTrainingUpdateGradGammaBeta::KernelINTrainingUpdateGradGammaBeta<float> op;
    op.Init(res_gamma, res_beta, pd_gamma, pd_beta, &tilingData, &pipe);
    op.Process();
}
#endif
