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
 * \file chunk_loss_kernel.h
 * \brief ChunkLoss 设备侧入口头文件（转发至 arch35 实现）
 *
 * 仅支持 Ascend950（DAV_3510 / AICORE 310）。Cube 手写 matmul 流水，
 * Vector 侧大块逻辑 + 局部 Reg VF。
 */
#ifndef CHUNK_LOSS_KERNEL_H_
#define CHUNK_LOSS_KERNEL_H_

#include "arch35/chunk_loss_kernel.h"

#endif // CHUNK_LOSS_KERNEL_H_
