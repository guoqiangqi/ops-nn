/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file apply_ftrl_v2_apt.cpp
 * \brief apply_ftrl_v2
 */
#include "./arch35/apply_ftrl_v2_dag.h"
#include "./arch35/apply_ftrl_v2_tiling_key.h"
#include "./arch35/apply_ftrl_v2_tiling_data.h"
#include "kernel_operator.h"
#include "atvoss/elewise/elewise_sch.h"

using namespace AscendC;
using namespace ApplyFtrlV2Op;
using namespace ApplyFtrlV2OpTiling;

template <uint64_t schMode>
__global__ __aicore__ void apply_ftrl_v2(GM_ADDR var, GM_ADDR accum, GM_ADDR linear, GM_ADDR grad,
                                          GM_ADDR lr, GM_ADDR l1, GM_ADDR l2, GM_ADDR l2_shrinkage,
                                          GM_ADDR lr_power, GM_ADDR var_out, GM_ADDR workspace, GM_ADDR tiling) {
    REGISTER_TILING_DEFAULT(ApplyFtrlV2RegbaseTilingData);
    GET_TILING_DATA_WITH_STRUCT(ApplyFtrlV2RegbaseTilingData, tilingData, tiling);
    TPipe pipe;
    ElementwiseSch<schMode, ApplyFtrlV2Op::ApplyFtrlV2Dag<DTYPE_VAR>::OpDag> sch(&(tilingData.elewiseTiling), &pipe);
    sch.Init(var, accum, linear, grad, lr, l1, l2, l2_shrinkage, lr_power, var_out, accum, linear);
    sch.Process();
    return;
}
