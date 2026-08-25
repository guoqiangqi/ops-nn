/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not, except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file npu_clear_float_status_common.h
 * \brief Host-side constants for npu_clear_float_status
 */

#ifndef NPU_CLEAR_FLOAT_STATUS_COMMON_H_
#define NPU_CLEAR_FLOAT_STATUS_COMMON_H_

#include <cstddef>
#include <cstdint>

namespace NpuCfs {
// 输出固定为 8 个 float32 零值
constexpr int64_t OUTPUT_DIM = 8;

// 输出 data 期望维度数 (1D)
constexpr size_t EXPECTED_DIM_NUM = 1;

// input/output 索引常量
constexpr int32_t ADDR_IDX = 0;  // input addr 索引
constexpr int32_t DATA_IDX = 0;  // output data 索引
}  // namespace NpuCfs

#endif  // NPU_CLEAR_FLOAT_STATUS_COMMON_H_
