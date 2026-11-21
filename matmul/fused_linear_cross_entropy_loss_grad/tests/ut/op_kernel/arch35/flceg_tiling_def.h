/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms of conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You should not use this file compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file flceg_tiling_def.h
 * \brief fused_linear_cross_entropy_loss_grad arch35 kernel CPU 仿真 UT 的 tiling def 头。
 *
 * 仿 confusion_softmax_grad_tiling_def.h 先例（950 plain struct tiling 的 op_kernel UT 接入方式）：
 * 仅在 CPU 仿真 UT 编译中强制包含（-include），等价于 device 构建链路（asc_opc）为 kernel 编译
 * 生成的 tiling 头，提供：
 *   - GET_TILING_DATA 宏：GM tiling 指针 -> stack-resident FusedLinearCrossEntropyLossGradTilingData（plain struct 内存拷贝）；
 *   - kernel_log.h（ASCENDC_CPU_DEBUG 下的错误码字面量依赖）。
 * device 侧编译不受影响（asc_opc 自有生成链路，本文件不参与）。
 */

#ifndef FLCEG_UT_TILING_DEF_H
#define FLCEG_UT_TILING_DEF_H

#include <cstdint>
#include <cstring>
#include "kernel_tiling/kernel_tiling.h"
#ifdef ASCENDC_CPU_DEBUG
#include "kernel_log.h"
#endif
#include "flceg_tiling_data.h"

#ifndef GET_TILING_DATA
#define GET_TILING_DATA(tiling_data, tiling_arg)                        \
    FusedLinearCrossEntropyLossGradTilingData tiling_data;                                        \
    do {                                                               \
        const uint8_t *__flceg_tiling_src =                            \
            reinterpret_cast<const uint8_t *>(tiling_arg);              \
        (void)memcpy(reinterpret_cast<void *>(&tiling_data),           \
            reinterpret_cast<const void *>(__flceg_tiling_src),        \
            sizeof(FusedLinearCrossEntropyLossGradTilingData));                                   \
    } while (0)
#endif

#endif  // FLCEG_UT_TILING_DEF_H
