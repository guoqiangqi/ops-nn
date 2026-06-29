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
 * \file softplus_grad_apt.cpp
 * \brief softplus_grad Kernel 入口（Broadcast DAG 框架调度）
 *
 * 模板参数说明（与 softplus_grad_struct.h 中 ASCENDC_TPL_ARGS_DECL 定义对应）：
 *   - schMode: Broadcast 框架调度模式（0/1），由 BRC_TEMP_SCH_MODE_KEY_DECL 声明
 *   - dtype:   数据类型标识（FP16=1, BF16=2, FP32=3），由 ASCENDC_TPL_DTYPE_DECL 声明
 *
 * DTYPE_GRADIENTS 由框架从 GE IR 注册的第一个 input（gradients）自动推导 dtype，
 * 对应 spec.yaml dtype_policy: same_as_first_input
 */

#include "kernel_operator.h"
#include "arch35/softplus_grad_dag.h"
#include "arch35/softplus_grad_struct.h"
#include "atvoss/broadcast/broadcast_sch.h"

using namespace AscendC;
using namespace SoftplusGradOp;

template <uint64_t schMode, uint64_t dtype>
__global__ __aicore__ void softplus_grad(
    GM_ADDR gradients, GM_ADDR features, GM_ADDR backprops,
    GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    using OpDag = SoftplusGradDag<DTYPE_GRADIENTS>::OpDag;
    BroadcastSch<schMode, OpDag> sch(tiling);
    sch.Process(gradients, features, backprops);
    return;
}
