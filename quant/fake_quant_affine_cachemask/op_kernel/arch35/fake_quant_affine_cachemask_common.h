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
 * \file fake_quant_affine_cachemask_common.h
 * \brief 共用常量、Cast trait 引用、VL 常量、mode 枚举
 *
 * 三种 mode 实现拆分到独立头：
 *   - fake_quant_affine_cachemask_pt.h
 *   - fake_quant_affine_cachemask_pc.h
 *   - fake_quant_affine_cachemask_ph.h
 *
 * 主头 fake_quant_affine_cachemask.h 串联以上三份并提供顶层
 * `FakeQuantAffineCachemaskOp<T, MODE, HAS_ZP>::Run(...)` 入口。
 */
#ifndef FAKE_QUANT_AFFINE_CACHEMASK_COMMON_H
#define FAKE_QUANT_AFFINE_CACHEMASK_COMMON_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "fake_quant_affine_cachemask_tiling_data.h"
#include "fake_quant_affine_cachemask_tiling_key.h"

namespace NsFakeQuantAffineCachemask {

using namespace AscendC;

constexpr int32_t BUFFER_NUM    = 2;

constexpr int64_t MODE_PT       = 0;
constexpr int64_t MODE_PC       = 1;
constexpr int64_t MODE_PC_NDDMA = 2;
constexpr int64_t MODE_PH       = 3;

// VL（一次 VF 处理的 fp32 数量）= VECTOR_REG_WIDTH / sizeof(fp32) = 256/4 = 64
constexpr int32_t VL_FP32       = 256 / sizeof(float);

// AscendC 提供的 CastTrait 常量（在 AscendC::namespace，定义于 dav_c310 vconv impl）
//   layoutZSatSMrgZRndR : fp32 → int32 / fp32 → fp16 / fp32 → bf16（带 Sat + RINT）
//   layoutZMrgZRndR     : int32 → fp32（指定 RoundMode::R，不允许 UNKNOWN）
//   layoutZMrgZ         : 同位宽 / fp16<->fp32 等无 round 的变换

} // namespace NsFakeQuantAffineCachemask

#endif // FAKE_QUANT_AFFINE_CACHEMASK_COMMON_H
