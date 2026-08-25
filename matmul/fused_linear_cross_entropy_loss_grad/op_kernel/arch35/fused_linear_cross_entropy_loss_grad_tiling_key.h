/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN " IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file fused_linear_cross_entropy_loss_grad_tiling_key.h
 * \brief TilingKey constants for fused_linear_cross_entropy_loss_grad (arch35 / DAV_3510)
 *
 * A5 arch35 使用与 A2/A3 相同的 TilingKey 值（100/101），通过 SetTilingKey 设置。
 * TilingKey 不编码 dtype，仅按分支（高性能/省显存）划分。
 *
 * arch35 隔离方式：
 * - Kernel 侧：主 kernel 文件通过 __NPU_ARCH__ 条件编译隔离平台差异
 * - Host 侧：arch35/fused_linear_cross_entropy_loss_grad_tiling.h 提供平台检测
 * - Tiling 算法：运行时通过 PlatformAscendC 动态获取 UB/L0C/核数，无需 arch35 专用 tiling
 */
#ifndef FUSED_LINEAR_CROSS_ENTROPY_LOSS_GRAD_ARCH35_TILING_KEY_H
#define FUSED_LINEAR_CROSS_ENTROPY_LOSS_GRAD_ARCH35_TILING_KEY_H

// A5 arch35 使用与 A2/A3 相同的 TilingKey 值
// HIGH_PERF_KEY = 100（高性能分支，softmax 非空）
// MEM_FRIENDLY_KEY = 101（省显存分支，softmax 为空）
// 定义在 fused_linear_cross_entropy_loss_grad_tiling.h 和 config.h 中，此处不重复定义

#endif // FUSED_LINEAR_CROSS_ENTROPY_LOSS_GRAD_ARCH35_TILING_KEY_H
