/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND,
 * EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY,
 * OR FITNESS FOR A PARTICULAR PURPOSE.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#ifndef AICPU_KERNELS_DEVICE_BATCH_MATMUL_V2_H_
#define AICPU_KERNELS_DEVICE_BATCH_MATMUL_V2_H_
#include <vector>
#include "cpu_kernel.h"

namespace aicpu {
class BatchMulV2CpuKernel : public CpuKernel {
  public:
   BatchMulV2CpuKernel() = default;
   ~BatchMulV2CpuKernel() = default;
   uint32_t Compute(CpuKernelContext& ctx) override;

  private:
   uint32_t CheckParameters(CpuKernelContext& ctx);
   template <typename T>
   uint32_t DoCompute(CpuKernelContext& ctx);
   template <typename T>
   uint32_t MulBcastCompute(CpuKernelContext& ctx, Bcast& bcast) const;
   template <typename T>
   uint32_t MulNoBcastCompute(CpuKernelContext& ctx,
                              BcastShapeType& no_bcast_shape_type,
                              std::vector<int64_t>& mul_result_shape);
   template <typename T>
   uint32_t ComputeBiasAdd(CpuKernelContext& ctx,
                           std::vector<int64_t>& mul_result_shape) const;
   template <typename T>
   uint32_t AddBcastCompute(CpuKernelContext& ctx, T* bias_addr,
                            const std::vector<int64_t>& bias_shape,
                            const std::vector<int64_t>& mul_result_shape,
                            Bcast& bcast) const;

   template <typename T>
   uint32_t AddNoBcastCompute(CpuKernelContext& ctx, T* bias_addr, BcastShapeType& no_bcast_shape_type) const;

   int64_t m_{0};
   int64_t n_{0};
   int64_t k_{0};
   int64_t lda_{0};
   int64_t ldb_{0};
   int64_t ldc_{0};
   bool adj_x1_{false};
   bool adj_x2_{false};
   CBLAS_TRANSPOSE x1_trans_;
   CBLAS_TRANSPOSE x2_trans_;
   float alpha_{1.0f};
   float beta_{0.0f};
};
}  // namespace aicpu
#endif