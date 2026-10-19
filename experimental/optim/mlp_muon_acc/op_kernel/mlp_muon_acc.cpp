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
 * \file mlp_muon_acc.cpp
 * \brief MlpMuonAcc kernel 入口：tilingKey 0~3 分发 Standard/Lite × fp32/bf16 模板分支
 */
#include "kernel_operator.h"
#include "mlp_muon_acc.h"

extern "C" __global__ __aicore__ void mlp_muon_acc(GM_ADDR param, GM_ADDR update, GM_ADDR exp_update_diff,
                                                   GM_ADDR param_out, GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA(tiling_data, tiling);

    // tilingKey = useLiteOptimizer + (paramIsBf16 ? 2 : 0)
    //   0 = Standard fp32   1 = Lite fp32-param
    //   2 = Standard bf16   3 = Lite bf16-param
    if (TILING_KEY_IS(0)) {
        mlp_muon_acc_ns::MlpMuonAccOp<float> op;
        op.Init(param, update, exp_update_diff, param_out, workspace, tiling_data);
        op.Process();
    } else if (TILING_KEY_IS(1)) {
        mlp_muon_acc_ns::MlpMuonAccLiteOp<float> op;
        op.Init(param, update, exp_update_diff, param_out, workspace, tiling_data);
        op.Process();
    } else if (TILING_KEY_IS(2)) {
        mlp_muon_acc_ns::MlpMuonAccOp<bfloat16_t> op;
        op.Init(param, update, exp_update_diff, param_out, workspace, tiling_data);
        op.Process();
    } else if (TILING_KEY_IS(3)) {
        mlp_muon_acc_ns::MlpMuonAccLiteOp<bfloat16_t> op;
        op.Init(param, update, exp_update_diff, param_out, workspace, tiling_data);
        op.Process();
    }
}
