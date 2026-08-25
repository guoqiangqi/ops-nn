/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not, except in compliance with the License.
 * You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file npu_clear_float_status_common.h
 * \brief Shared host-side constants for npu_clear_float_status
 *
 * M10: 消除 infershape.cpp 和 tiling_arch35.cpp 之间 OUTPUT_DIM 的重复定义。
 * 保留类型差异：OUTPUT_DIM (int64_t) 用于 host 侧 shape 设置；
 * OUTPUT_SIZE (int32_t) 保留在 simt.h 中用于 kernel 侧，不在此处定义。
 */

#ifndef NPU_CLEAR_FLOAT_STATUS_COMMON_H_
#define NPU_CLEAR_FLOAT_STATUS_COMMON_H_

#include <cstdint>

namespace ops_npu_clear_float_status {
// SE 文档"完整输出规格": data (8,) float32
// infershape.cpp (InferShape) 和 tiling_arch35.cpp (ValidateShape) 共用
constexpr int64_t OUTPUT_DIM = 8;
}  // namespace ops_npu_clear_float_status

#endif  // NPU_CLEAR_FLOAT_STATUS_COMMON_H_
