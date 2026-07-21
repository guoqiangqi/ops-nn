/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file smooth_l1_loss.cpp
 * \brief SmoothL1Loss kernel (element-wise, no reduction)
 */
#include <cmath>
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "arch35/smooth_l1_loss_dag.h"
#include "arch35/smooth_l1_loss_tiling_key.h"
#include "arch35/smooth_l1_loss_tilingdata.h"
#include "atvoss/elewise/elewise_sch.h"
#include "atvoss/util/dfx.h"
#include "atvoss/reduce/reduce_sch.h"

using namespace AscendC;
using namespace SmoothL1Loss;

template <REDUCE_TPL_PARAM, uint32_t Dtype>
__global__ __aicore__ void smooth_l1_loss(GM_ADDR predict, GM_ADDR label, GM_ADDR y, GM_ADDR workspace,
                                          GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(SmoothL1LossTilingData);
    GET_TILING_DATA_WITH_STRUCT(SmoothL1LossTilingData, tilingData, tiling);
    TPipe pipe;
    using PromoteType = float;
    ElementwiseSch<0UL, SmoothL1Loss::SmoothL1LossOpDag<DTYPE_PREDICT>::OpDag> sch(&(tilingData.baseTiling), &pipe);
    sch.SetVar<PromoteType, 0>(tilingData.Sigma);
    sch.SetVar<PromoteType, 1>(tilingData.MultiplyValue);
    sch.SetVar<PromoteType, 2>(tilingData.AddsValue);
    sch.Init(predict, label, y);
    sch.Process();
}
