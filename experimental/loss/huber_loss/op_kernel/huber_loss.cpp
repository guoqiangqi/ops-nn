/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "huber_loss.h"

// 算子编译框架按 op_def 声明的输入名生成 dtype 宏（输入名 input -> DTYPE_INPUT），
// 与 CANN 9.0.0 权威工程一致（celu_v2 输入 x -> DTYPE_X）。
// 兜底定义仅用于宏缺失的异常编译场景，正常编译路径一定由框架注入。
#ifndef DTYPE_INPUT
#define DTYPE_INPUT half
#endif

extern "C" __global__ __aicore__ void huber_loss(GM_ADDR input, GM_ADDR target, GM_ADDR output, GM_ADDR workspace,
                                                 GM_ADDR tiling)
{
    // workspace 首部是框架的系统预留区（host 侧 GetLibApiWorkSpaceSize()），
    // 其中包含 SyncAll 硬同步所用的框架标志位。用户数据必须写在系统区之后，
    // 因此必须经 SetSysWorkspace + GetUserWorkspace 取得用户区基址
    // （权威依据：ops-math reduce_sum kernel 的同一写法）。
    //
    // 曾经的错误：直接把 workspace 指针当用户区，把每核归约槽写进系统区首部，
    // 覆盖了硬同步标志位。真机实测的表现是"reduction 路径在核数由少变多时 Kernel 卡死"：
    //   mean N=2048(8核) -> mean N=65536(32核)   卡死
    //   反向（核数递减）、同核数重复、none 路径     正常
    //   对 workspace 整体 memset 0 后                正常（等于把被覆盖的标志位恢复成初值）
    // 该缺陷此前被批量驱动的 maxN=2048 上限掩盖（核数变化幅度小时不必然触发）。
    // 详见 verify/remote_src/sequence_probe.cpp 的 14 组对照实验。
    // 注意：reduction=none 路径不使用 workspace，因此这里不能在 workspace 为空时直接返回
    // （那会让逐元素路径静默不计算）。仅在 workspace 存在时解析用户区基址。
    GM_ADDR userWorkspace = nullptr;
    if (workspace != nullptr) {
        AscendC::SetSysWorkspace(workspace);
        userWorkspace = AscendC::GetUserWorkspace(workspace);
    }
    REGISTER_TILING_DEFAULT(HuberLossTilingData);
    GET_TILING_DATA_WITH_STRUCT(HuberLossTilingData, tilingData, tiling);
    NsHuberLoss::KernelHuberLoss<DTYPE_INPUT> op;
    op.Init(input, target, output, userWorkspace, &tilingData);
    op.Process();
}
