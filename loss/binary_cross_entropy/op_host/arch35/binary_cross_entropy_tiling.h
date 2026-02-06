/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file binary_cross_entropy_tiling.h
 * \brief binary_cross_entropy head file
 */
#ifndef OPS_OP_TILING_RUNTIME_BINARY_CROSS_ENTROPY_H_
#define OPS_OP_TILING_RUNTIME_BINARY_CROSS_ENTROPY_H_

#include "atvoss/reduce/reduce_tiling.h"

namespace optiling {
struct BinaryCrossEntropyCompileInfo {
  ge::DataType dtype;
  uint64_t coreNum = 0;
  uint64_t ubSize = 0;
  Ops::Base::ReduceOpCompileInfo opInfo;
};
}  // namespace optiling
#endif  // OPS_OP_TILING_RUNTIME_BINARY_CROSS_ENTROPY_H_
