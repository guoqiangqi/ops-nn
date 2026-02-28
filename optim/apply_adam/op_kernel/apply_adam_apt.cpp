/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file apply_adam_apt.cpp
 * \brief apply_adam
 */

#include "kernel_operator.h"
#include "./arch35/apply_adam_dag.h"
#include "./arch35/apply_adam_tiling_key.h"
#include "./arch35/apply_adam_tiling_data.h"
#include "atvoss/elewise/elewise_sch.h"

using namespace AscendC;
using namespace ApplyAdamOp;

template <uint64_t schMode, uint64_t useNesterov>
__global__ __aicore__ void apply_adam(GM_ADDR var, GM_ADDR m, GM_ADDR v, GM_ADDR beta1_power, GM_ADDR beta2_power,
                                      GM_ADDR lr, GM_ADDR beta1, GM_ADDR beta2, GM_ADDR epsilon, GM_ADDR grad,
                                      GM_ADDR var_out, GM_ADDR workspace, GM_ADDR tiling) {
    REGISTER_TILING_DEFAULT(ApplyAdamRegbaseTilingData);
    GET_TILING_DATA_WITH_STRUCT(ApplyAdamRegbaseTilingData, tilingData, tiling);
    TPipe pipe;
    if constexpr (static_cast<int>(useNesterov) == 0) {
        ElementwiseSch<schMode, ApplyAdamOp::ApplyAdamDag<DTYPE_VAR>::OpDag> sch(&(tilingData.elewiseTiling), &pipe);
        sch.Init(var, m, v, beta1_power, beta2_power, lr, beta1, beta2, epsilon, grad, var_out, m, v);
        sch.Process();
    } else if constexpr (static_cast<int>(useNesterov) == 1) {
        ElementwiseSch<schMode, ApplyAdamOp::ApplyNesterovAdamDag<DTYPE_VAR>::OpDag> sch(&(tilingData.elewiseTiling), &pipe);
        sch.Init(var, m, v, beta1_power, beta2_power, lr, beta1, beta2, epsilon, grad, var_out, m, v);
        sch.Process();
    }
    return;
}
