/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2023. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#ifndef OPS_NN_ACTIVATION_ELU_AICPU_H
#define OPS_NN_ACTIVATION_ELU_AICPU_H

#include "cpu_kernel.h"

namespace aicpu {
struct EluAttrInfo {
  float alpha;
  float scale;
  float input_scale;
};

class EluCpuKernel : public CpuKernel {
 public:
  EluCpuKernel() = default;
  ~EluCpuKernel() override = default;
  uint32_t Compute(CpuKernelContext &ctx) override;
};
}  // namespace aicpu
#endif  // OPS_NN_ACTIVATION_ELU_AICPU_H
