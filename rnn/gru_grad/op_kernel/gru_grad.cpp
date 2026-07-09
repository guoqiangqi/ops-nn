/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file gru_grad_kernel.cpp
 * \brief GRU反向算子 Kernel entry
 *
 * matmul 接入要点:
 *   - GET_TILING_DATA 解包 tiling, 取 .dgateMMParam / .dwMMParam 两个 TCubeTiling
 *   - /*REGIST_MATMUL_OBJ 把 (对象, tiling) 两两成对绑定 (这里绑两个 matmul)
 *   - FP16/FP32 的分派: 当前 gru_grad 的 tilingKey 未编码 dtype, 暂只实例化 float;
 *     若要支持 FP16, 需在 host tiling 增加 dtype tilingKey 分支, 再加 half 实例化。
 */

#include "gru_grad.h"
#include "kernel_operator.h"
#include "lib/matmul_intf.h"

extern "C" __global__ __aicore__ void gru_grad(
    GM_ADDR x, GM_ADDR w_input, GM_ADDR w_hidden,
    GM_ADDR init_h, GM_ADDR output_h,
    GM_ADDR reset_gate, GM_ADDR update_gate, GM_ADDR new_gate,
    GM_ADDR h_n, GM_ADDR dy, GM_ADDR dh, GM_ADDR batch_sizes,
    GM_ADDR dx, GM_ADDR dh_prev,
    GM_ADDR dw_input, GM_ADDR dw_hidden,
    GM_ADDR db_input, GM_ADDR db_hidden,
    GM_ADDR workspace, GM_ADDR gruGradTiling)
{
    // ① GET_TILING_DATA 返回 host 侧定义的 GruGradTilingData 结构体副本
    GET_TILING_DATA(tiling_data, gruGradTiling);
    const GruGradTilingData* __restrict tilingData = &tiling_data;

    // 取出三个 matmul 的 TCubeTiling 指针
    const TCubeTiling* dgateMMTiling = &(tilingData->dgateMMParam);
    const TCubeTiling* dwIhMMTiling = &(tilingData->dwIhMMParam);
    const TCubeTiling* dwHhMMTiling = &(tilingData->dwHhMMParam);
    const TCubeTiling* dxMMTiling = &(tilingData->dxMMParam);

    // 当前仅 FP32; FP16 需 host 增加 dtype tilingKey 后在此分支
    GruGradKernel<float> gruGradOp;

    // ② 注册三个 matmul: 参数两两成对 (对象, tiling) 追加
    /*REGIST_MATMUL_OBJ(&gruGradOp.pipe, GetSysWorkSpacePtr(),
                      gruGradOp.dgateMM, dgateMMTiling,
                      gruGradOp.dwIhMM, dwIhMMTiling,
                      gruGradOp.dwHhMM, dwHhMMTiling,
                      gruGradOp.dxMM, dxMMTiling); */
    REGIST_MATMUL_OBJ(&gruGradOp.pipe, GetSysWorkSpacePtr(),
                      gruGradOp.dgateMM, dgateMMTiling,
                      gruGradOp.dwIhMM, dwIhMMTiling,
                      gruGradOp.dwHhMM, dwHhMMTiling,
                      gruGradOp.dxMM, dxMMTiling);

    gruGradOp.Init(x, w_input, w_hidden, init_h, output_h,
                   reset_gate, update_gate, new_gate, h_n, dy, dh, batch_sizes,
                   dx, dh_prev, dw_input, dw_hidden, db_input, db_hidden,
                   tilingData, workspace);

    // ③ Process 内部对每个 matmul 做 SetTensorA/B -> SetTail -> IterateAll
    gruGradOp.Process();
}
