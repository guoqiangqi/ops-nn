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
 * \file sync_batch_norm_gather_stats_apt.cpp
 * \brief kernel 入口。唯一职责：按架构选择实现头。
 *        310P(__CCE_AICORE__==200) -> arch20/；910B 为主目标置于 op_kernel 顶层。
 *        每个实现头自带 kernel 入口与 tilingKey 派发，本文件不含运行期逻辑或入口实现。
 */

#include "kernel_operator.h"

#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 200)
#include "arch20/sync_batch_norm_gather_stats_kernel.h"
#else
#include "sync_batch_norm_gather_stats_kernel.h"
#endif
