/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.

 * The code snippet comes from Huawei's open-source Ascend project.
 * Copyright (c) Huawei Technologies Co., Ltd 2021. All rights reserved.
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 */

#ifndef ADAPTIVE_AVG_POOL_2D_ASSIT_MATRIX_H
#define ADAPTIVE_AVG_POOL_2D_ASSIT_MATRIX_H

#include <string>
#include "cpu_kernel.h"
#include "cpu_kernel_utils.h"
#include "cpu_context.h"
#include "log.h"
#include "status.h"
#include "util/math_util.h"
#include "bfloat16.hpp"
#include "securec.h"
#include "kernel_util.h"

namespace aicpu {
class AssistMatrixCpuKernel : public CpuKernel {
 public:
  AssistMatrixCpuKernel() = default;
  ~AssistMatrixCpuKernel() = default;
  uint32_t Compute(CpuKernelContext &ctx) override;

 private:
  int64_t StartIndex(int64_t a, int64_t b, int64_t c) const;
  int64_t EndIndex(int64_t a, int64_t b, int64_t c) const;
  uint32_t KernelSegment(int64_t i_size, int64_t o_size,
                         std::vector<int64_t> &start_list,
                         std::vector<int64_t> &k_list);
  uint32_t ProcessLeftMatrix(int64_t i_size_h, int64_t o_size_h,
                             const std::vector<int64_t> &h_start_list,
                             const std::vector<int64_t> &h_list,
                             Tensor *left_tensor);
  uint32_t ProcessRightMatrix(int64_t i_size_w, int64_t o_size_w,
                              const std::vector<int64_t> &w_start_list,
                              const std::vector<int64_t> &w_list,
                              Tensor *right_tensor);
  uint32_t ProcessWeightMatrix(const std::vector<int64_t> &h_start_list,
                               const std::vector<int64_t> &h_list,
                               const std::vector<int64_t> &w_start_list,
                               const std::vector<int64_t> &w_list,
                               Tensor *weight_tensor);
  uint32_t DoCompute(CpuKernelContext &ctx);
};
}  // namespace aicpu

#endif // ADAPTIVE_AVG_POOL_2D_ASSIT_MATRIX_H
