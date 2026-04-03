/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef AICPU_CONTEXT_COMMON_DEVICE_CPU_KERNEL_H
#define AICPU_CONTEXT_COMMON_DEVICE_CPU_KERNEL_H
#include <cstdint>

struct BlkDimInfo {
  uint32_t block_num;   // blockdim_num
  uint32_t block_id;    // blockid
};

extern "C" {
uint32_t RunCpuKernel(void *param);
uint32_t RunCpuKernelWithBlock(void *param, struct BlkDimInfo *blkdim_info);
}
#endif // AICPU_CONTEXT_COMMON_DEVICE_CPU_KERNEL_H