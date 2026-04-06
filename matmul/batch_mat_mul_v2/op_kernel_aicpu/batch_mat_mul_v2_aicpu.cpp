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
#include "batch_matmul_v2.h"

#include "cpu_kernel_utils.h"
#include "utils/kernel_util.h"

namespace {
const char* const kBatchMatMulV2 = "BatchMatMulV2";
const uint32_t kInputNum = 2U;
const uint32_t kOutputNum = 1U;
const uint32_t kBiasIdx = 2U;
const uint32_t kWithBiasInputNum = 3U;
const uint32_t kWithOffsetWInputNum = 4U;
const uint32_t kOffSetWIndex = 3U;
const int64_t kBiasAddParallelDataNum = 110 * 1024;
const uint32_t kMiddleCoreNum = 9U;
const size_t MUL_SHAPE_SIZE = 2U;
int64_t GetPerUnitSize(aicpu::CpuKernelContext& ctx, int64_t total) {
  uint32_t min_core_num = 1;
  uint32_t aicpu_core_num = aicpu::CpuKernelUtils::GetCPUNum(ctx);
  // 因为1951核数较少, 因此不预留核了
  uint32_t computer_aicpu_core_num = aicpu_core_num > kMiddleCoreNum
                                         ? aicpu_core_num - aicpu::kResvCpuNum
                                         : aicpu_core_num;
  uint32_t max_core_num = std::max(min_core_num, computer_aicpu_core_num);
  return aicpu::CeilMultiple(total, max_core_num);
}

}  // namespace

namespace aicpu {

uint32_t BatchMulV2CpuKernel::CheckParameters(CpuKernelContext& ctx) {
  KERNEL_HANDLE_ERROR(NormalCheck(ctx, kInputNum, kOutputNum),
                      "Check BatchMatMulV2 params failed.");
  auto* offset_x_addr = ctx.GetAttr("offset_x");
  int64_t offset_x = (offset_x_addr == nullptr) ? 0 : offset_x_addr->GetInt();
  if (offset_x != 0) {
    KERNEL_LOG_ERROR("offset_x should be 0, but got value[%ld]", offset_x);
    return KERNEL_STATUS_PARAM_INVALID;
  }

  if (ctx.GetInputsSize() == kWithOffsetWInputNum) {
    Tensor* offset_w = ctx.Input(kOffSetWIndex);
    KERNEL_CHECK_NULLPTR(offset_w, KERNEL_STATUS_INNER_ERROR,
                         "get offset_w failed.");
    if (offset_w->NumElements() != 0) {
      KERNEL_LOG_ERROR(
          "offset_w must be empty tensor, but got the number elements is "
          "[%ld]",
          offset_w->NumElements());
      return KERNEL_STATUS_PARAM_INVALID;
    }
  }
  Tensor* x1 = ctx.Input(0);
  KERNEL_CHECK_NULLPTR(x1->GetTensorShape(), KERNEL_STATUS_INNER_ERROR,
                       "get x1 shape failed.");
  auto x1_shape = x1->GetTensorShape()->GetDimSizes();
  Tensor* x2 = ctx.Input(1);
  KERNEL_CHECK_NULLPTR(x2->GetTensorShape(), KERNEL_STATUS_INNER_ERROR,
                       "get x2 shape failed.");
  auto x2_shape = x2->GetTensorShape()->GetDimSizes();
  if (std::min(x1_shape.size(), x2_shape.size()) < MUL_SHAPE_SIZE) {
    KERNEL_LOG_ERROR(
        "x1 or x2 shape is error, x1 shape is[%s], x2 shape is[%s]",
        VectorToString(x1_shape).c_str(), VectorToString(x2_shape).c_str());
    return KERNEL_STATUS_PARAM_INVALID;
  }
  auto x1_dtype = x1->GetDataType();
  auto x2_dtype = x2->GetDataType();
  Tensor* output = ctx.Output(0);
  auto output_dtype = output->GetDataType();
  if ((x1_dtype != output_dtype) || (x2_dtype != output_dtype)) {
    KERNEL_LOG_ERROR(
        "x1, x2, output dtype shouble be same, but got x1 dtype is [%s], x2 "
        "dtype is [%s], output dtype is [%s].",
        DTypeStr(x1_dtype).c_str(), DTypeStr(x2_dtype).c_str(),
        DTypeStr(output_dtype).c_str());
    return KERNEL_STATUS_PARAM_INVALID;
  }
  auto* adj_x1_addr = ctx.GetAttr("adj_x1");
  adj_x1_ = (adj_x1_addr == nullptr) ? false : adj_x1_addr->GetBool();
  auto* adj_x2_addr = ctx.GetAttr("adj_x2");
  adj_x2_ = (adj_x2_addr == nullptr) ? false : adj_x2_addr->GetBool();
  int64_t k1 = 0;
  if (adj_x1_) {
    m_ = x1_shape[x1_shape.size() - 1];
    k1 = x1_shape[x1_shape.size() - MUL_SHAPE_SIZE];
    x1_trans_ = CblasConjTrans;
    lda_ = m_;
  } else {
    m_ = x1_shape[x1_shape.size() - MUL_SHAPE_SIZE];
    k1 = x1_shape[x1_shape.size() - 1];
    x1_trans_ = CblasConjNoTrans;
    lda_ = k1;
  }
  int64_t k2 = 0;
  if (adj_x2_) {
    k2 = x2_shape[x2_shape.size() - 1];
    n_ = x2_shape[x2_shape.size() - MUL_SHAPE_SIZE];
    x2_trans_ = CblasConjTrans;
    ldb_ = k2;
  } else {
    k2 = x2_shape[x2_shape.size() - MUL_SHAPE_SIZE];
    n_ = x2_shape[x2_shape.size() - 1];
    x2_trans_ = CblasConjNoTrans;
    ldb_ = n_;
  }
  if (k1 != k2) {
    KERNEL_LOG_ERROR(
        "x1 or x2 shape is error, x1 shape is[%s], x2 shape is[%s]",
        VectorToString(x1_shape).c_str(), VectorToString(x2_shape).c_str());
    return KERNEL_STATUS_PARAM_INVALID;
  }
  k_ = k1;
  ldc_ = n_;
  KERNEL_LOG_DEBUG(
      "m_ is %ld, n_ is %ld, k_is %ld, lda is %ld, ldb is %ld, ldc is "
      "%ld, "
      "adj_x1_ is %d, adj_x2_ is %d.",
      m_, n_, k_, lda_, ldb_, ldc_, adj_x1_, adj_x2_);
  return KERNEL_STATUS_OK;
}

template <typename T>
uint32_t BatchMulV2CpuKernel::MulBcastCompute(CpuKernelContext& ctx,
                                              Bcast& bcast) const {
  int64_t x1_offset = m_ * k_;
  int64_t x2_offset = k_ * n_;
  int64_t output_offset = m_ * n_;
  T* x1_addr = static_cast<T*>(ctx.Input(0)->GetData());
  T* x2_addr = static_cast<T*>(ctx.Input(1)->GetData());
  T* output_addr = static_cast<T*>(ctx.Output(0)->GetData());
  const std::vector<int64_t>& result_shape = bcast.ResultShape();
  int64_t output_batch_size = 1;
  for (size_t i = 0; i < result_shape.size(); i++) {
    output_batch_size *= result_shape[i];
  }
  auto sharder = [&](int64_t start, int64_t end) {
    auto output_addr_temp = output_addr + start * output_offset;
    for (int64_t i = start; i < end; i++) {
      auto x1_batch_index = bcast.GetBroadcastXIndex(i);
      auto x2_batch_index = bcast.GetBroadcastYIndex(i);
      auto x1_addr_temp = x1_addr + x1_batch_index * x1_offset;
      auto x2_addr_temp = x2_addr + x2_batch_index * x2_offset;
      cblas_sgemm(CblasRowMajor, x1_trans_, x2_trans_, m_, n_, k_, alpha_,
                  x1_addr_temp, lda_, x2_addr_temp, ldb_, beta_,
                  output_addr_temp, ldc_);
      output_addr_temp += output_offset;
    }
  };
  if (output_batch_size > 1) {
    int64_t per_unit_size = GetPerUnitSize(ctx, output_batch_size);
    KERNEL_HANDLE_ERROR(CpuKernelUtils::ParallelFor(ctx, output_batch_size,
                                                    per_unit_size, sharder),
                        "BatchMatMulV2 ParallelFor Compute failed.")
  } else {
    sharder(0, output_batch_size);
  }
  return KERNEL_STATUS_OK;
}

template <typename T>
uint32_t BatchMulV2CpuKernel::MulNoBcastCompute(
    CpuKernelContext& ctx, BcastShapeType& no_bcast_shape_type,
    std::vector<int64_t>& mul_result_shape) {
  auto x1_shape = ctx.Input(0)->GetTensorShape()->GetDimSizes();
  auto x2_shape = ctx.Input(1)->GetTensorShape()->GetDimSizes();
  int64_t x1_offset = m_ * k_;
  int64_t x2_offset = k_ * n_;
  int64_t output_offset = m_ * n_;
  T* x1_addr = static_cast<T*>(ctx.Input(0)->GetData());
  T* x2_addr = static_cast<T*>(ctx.Input(1)->GetData());
  T* output_addr = static_cast<T*>(ctx.Output(0)->GetData());
  int64_t output_batch_size = 1;
  switch (no_bcast_shape_type) {
    case BcastShapeType::SAME_SHAPE:
      for (size_t i = 0; i < x1_shape.size() - MUL_SHAPE_SIZE; i++) {
        output_batch_size *= x1_shape[i];
        mul_result_shape.push_back(x1_shape[i]);
      }
      break;
    case BcastShapeType::X_ONE_ELEMENT:
      for (size_t i = 0; i < x2_shape.size() - MUL_SHAPE_SIZE; i++) {
        output_batch_size *= x2_shape[i];
        mul_result_shape.push_back(x2_shape[i]);
      }
      break;
    case BcastShapeType::Y_ONE_ELEMENT:
      for (size_t i = 0; i < x1_shape.size() - MUL_SHAPE_SIZE; i++) {
        output_batch_size *= x1_shape[i];
        mul_result_shape.push_back(x1_shape[i]);
      }
      break;
    default:
      KERNEL_LOG_ERROR("Invalid BcastShapeType [%d].",
                       static_cast<int32_t>(no_bcast_shape_type));
      break;
  }
  mul_result_shape.push_back(m_);
  mul_result_shape.push_back(n_);
  if (output_batch_size > 1) {
    auto sharder = [&](int64_t start, int64_t end) {
      T* x1_addr_temp = nullptr;
      T* x2_addr_temp = nullptr;
      T* output_addr_temp = nullptr;
      switch (no_bcast_shape_type) {
        case BcastShapeType::SAME_SHAPE:
          x1_addr_temp = x1_addr + start * x1_offset;
          x2_addr_temp = x2_addr + start * x2_offset;
          output_addr_temp = output_addr + start * output_offset;
          for (int64_t i = start; i < end; i++) {
            cblas_sgemm(CblasRowMajor, x1_trans_, x2_trans_, m_, n_, k_, alpha_,
                        x1_addr_temp, lda_, x2_addr_temp, ldb_, beta_,
                        output_addr_temp, ldc_);
            x1_addr_temp += x1_offset;
            x2_addr_temp += x2_offset;
            output_addr_temp += output_offset;
          }
          break;
        case BcastShapeType::X_ONE_ELEMENT:
          x2_addr_temp = x2_addr + start * x2_offset;
          output_addr_temp = output_addr + start * output_offset;
          for (int64_t i = start; i < end; i++) {
            cblas_sgemm(CblasRowMajor, x1_trans_, x2_trans_, m_, n_, k_, alpha_,
                        x1_addr, lda_, x2_addr_temp, ldb_, beta_,
                        output_addr_temp, ldc_);
            x2_addr_temp += x2_offset;
            output_addr_temp += output_offset;
          }
          break;
        case BcastShapeType::Y_ONE_ELEMENT:
          x1_addr_temp = x1_addr + start * x1_offset;
          output_addr_temp = output_addr + start * output_offset;
          for (int64_t i = start; i < end; i++) {
            cblas_sgemm(CblasRowMajor, x1_trans_, x2_trans_, m_, n_, k_, alpha_,
                        x1_addr_temp, lda_, x2_addr, ldb_, beta_,
                        output_addr_temp, ldc_);
            x1_addr_temp += x1_offset;
            output_addr_temp += output_offset;
          }
          break;
        default:
          KERNEL_LOG_WARN("Invalid BcastShapeType [%d].",
                          static_cast<int32_t>(no_bcast_shape_type));
          break;
      }
    };
    auto per_unit_size = GetPerUnitSize(ctx, output_batch_size);
    KERNEL_HANDLE_ERROR(CpuKernelUtils::ParallelFor(ctx, output_batch_size,
                                                    per_unit_size, sharder),
                        "BatchMatMulV2 ParallelFor Compute failed.")
  } else {
    cblas_sgemm(CblasRowMajor, x1_trans_, x2_trans_, m_, n_, k_, alpha_,
                x1_addr, k_, x2_addr, n_, beta_, output_addr, n_);
  }
  return KERNEL_STATUS_OK;
}

template <typename T>
uint32_t BatchMulV2CpuKernel::AddBcastCompute(
    CpuKernelContext& ctx, T* bias_addr, const std::vector<int64_t>& bias_shape,
    const std::vector<int64_t>& mul_result_shape, Bcast& bcast) const {
  (void)bias_shape;
  (void)mul_result_shape;
  T* output_addr = static_cast<T*>(ctx.Output(0)->GetData());
  auto sharder = [&](int64_t start, int64_t end) {
    for (int64_t i = start; i < end; i++) {
      auto bias_index = bcast.GetBroadcastXIndex(i);
      auto output_index = bcast.GetBroadcastYIndex(i);
      *(output_addr + i) =
          *(bias_addr + bias_index) + *(output_addr + output_index);
    }
  };
  int64_t output_num_elements = ctx.Output(0)->NumElements();
  if (output_num_elements >= kBiasAddParallelDataNum) {
    auto per_unit_size = GetPerUnitSize(ctx, output_num_elements);
    KERNEL_HANDLE_ERROR(CpuKernelUtils::ParallelFor(ctx, output_num_elements,
                                                    per_unit_size, sharder),
                        "BatchMatMulV2 bias add ParallelFor Compute failed.")
  } else {
    sharder(0, output_num_elements);
  }
  return KERNEL_STATUS_OK;
}

template <typename T>
uint32_t BatchMulV2CpuKernel::AddNoBcastCompute(
    CpuKernelContext& ctx, T* bias_addr, BcastShapeType& no_bcast_shape_type) const {
  Tensor* output_tensor = ctx.Output(0);
  T* output_addr = static_cast<T*>(output_tensor->GetData());
  T output_temp = *output_addr;
  auto sharder = [&](int64_t start, int64_t end) {
    switch (no_bcast_shape_type) {
      case BcastShapeType::SAME_SHAPE:
        for (int64_t i = start; i < end; i++) {
          *(output_addr + i) += *(bias_addr + i);
        }
        break;
      case BcastShapeType::X_ONE_ELEMENT:
        for (int64_t i = start; i < end; i++) {
          *(output_addr + i) += *(bias_addr);
        }
        break;
      case BcastShapeType::Y_ONE_ELEMENT:
        for (int64_t i = start; i < end; i++) {
          *(output_addr + i) = output_temp + *(bias_addr + i);
        }
        break;
      default:
        KERNEL_LOG_WARN("Invalid BcastShapeType [%d].",
                        static_cast<int32_t>(no_bcast_shape_type));
        break;
    }
  };

  int64_t output_num_elements = output_tensor->NumElements();
  if (output_num_elements >= kBiasAddParallelDataNum) {
    auto per_unit_size = GetPerUnitSize(ctx, output_num_elements);
    KERNEL_HANDLE_ERROR(CpuKernelUtils::ParallelFor(ctx, output_num_elements,
                                                    per_unit_size, sharder),
                        "BatchMatMulV2 bias add ParallelFor Compute failed.")
  } else {
    sharder(0, output_num_elements);
  }
  return KERNEL_STATUS_OK;
}

template <typename T>
uint32_t BatchMulV2CpuKernel::ComputeBiasAdd(
    CpuKernelContext& ctx, std::vector<int64_t>& mul_result_shape) const {
  Tensor* bias = ctx.Input(kBiasIdx);
  KERNEL_CHECK_NULLPTR(bias, KERNEL_STATUS_INNER_ERROR,
                       "get bias tensor failed.");
  KERNEL_CHECK_NULLPTR(bias->GetTensorShape(), KERNEL_STATUS_INNER_ERROR,
                       "get bias shape failed.");
  auto bias_shape = bias->GetTensorShape()->GetDimSizes();
  auto bias_num_elements = bias->NumElements();
  int64_t mul_result_num_elements = 1;
  for (size_t i = 0; i < mul_result_shape.size(); i++) {
    mul_result_num_elements *= mul_result_shape[i];
  }

  BcastShapeType no_bcast_shape_type = BcastShapeType::SAME_SHAPE;
  bool need_bcast = true;
  if (bias_num_elements == 1) {
    need_bcast = false;
    no_bcast_shape_type = BcastShapeType::X_ONE_ELEMENT;
  }

  if (mul_result_num_elements == 1) {
    need_bcast = false;
    no_bcast_shape_type = BcastShapeType::Y_ONE_ELEMENT;
  }

  if (bias_shape == mul_result_shape) {
    need_bcast = false;
    no_bcast_shape_type = BcastShapeType::SAME_SHAPE;
  }
  T* bias_addr = static_cast<T*>(bias->GetData());
  KERNEL_CHECK_NULLPTR(bias_addr, KERNEL_STATUS_INNER_ERROR,
                       "get bias addr failed.");
  if (need_bcast) {
    Bcast add_bcast(bias_shape, mul_result_shape);
    if (!add_bcast.IsValid()) {
      KERNEL_LOG_ERROR(
          "bias add can't broadcast, bias shape is [%s], mul result shape "
          "is[%s].",
          VectorToString(bias_shape).c_str(),
          VectorToString(mul_result_shape).c_str());
      return KERNEL_STATUS_PARAM_INVALID;
    }
    return AddBcastCompute<T>(ctx, bias_addr, bias_shape, mul_result_shape,
                              add_bcast);
  } else {
    return AddNoBcastCompute<T>(ctx, bias_addr, no_bcast_shape_type);
  }
}

template <typename T>
uint32_t BatchMulV2CpuKernel::DoCompute(CpuKernelContext& ctx) {
  if (ctx.Output(0)->NumElements() == 0) {
    KERNEL_LOG_INFO("Output is empty tensor");
    return KERNEL_STATUS_OK;
  }

  bool need_bcast = true;
  Tensor* x1 = ctx.Input(0);
  auto x1_shape = x1->GetTensorShape()->GetDimSizes();
  Tensor* x2 = ctx.Input(1);
  auto x2_shape = x2->GetTensorShape()->GetDimSizes();
  if ((x1_shape.size() == MUL_SHAPE_SIZE) &&
      (x2_shape.size() == MUL_SHAPE_SIZE)) {
    need_bcast = false;
  }

  int64_t x1_vec_size = 1;
  int64_t x2_vec_size = 1;

  for (size_t i = 0; i < x1_shape.size() - MUL_SHAPE_SIZE; i++) {
    x1_vec_size *= x1_shape[i];
  }

  for (size_t i = 0; i < x2_shape.size() - MUL_SHAPE_SIZE; i++) {
    x2_vec_size *= x2_shape[i];
  }

  std::vector<int64_t> x1_vec(x1_shape.begin(),
                              x1_shape.end() - MUL_SHAPE_SIZE);
  std::vector<int64_t> x2_vec(x2_shape.begin(),
                              x2_shape.end() - MUL_SHAPE_SIZE);

  BcastShapeType no_bcast_shape_type = BcastShapeType::SAME_SHAPE;
  if (x1_vec_size == 1) {
    need_bcast = false;
    no_bcast_shape_type = BcastShapeType::X_ONE_ELEMENT;
  }

  if (x2_vec_size == 1) {
    need_bcast = false;
    no_bcast_shape_type = BcastShapeType::Y_ONE_ELEMENT;
  }

  if (x1_vec == x2_vec) {
    need_bcast = false;
    no_bcast_shape_type = BcastShapeType::SAME_SHAPE;
  }
  std::vector<int64_t> mul_result_shape;
  uint32_t ret = KERNEL_STATUS_OK;
  if (need_bcast) {
    Bcast mul_bcast(x1_vec, x2_vec);
    if (!mul_bcast.IsValid()) {
      KERNEL_LOG_ERROR(
          "x1 and x2 can't broadcast, x1 shape is [%s], x2 shape is [%s].",
          VectorToString(x1_shape).c_str(), VectorToString(x2_shape).c_str());
      return KERNEL_STATUS_PARAM_INVALID;
    }
    mul_result_shape = mul_bcast.ResultShape();
    mul_result_shape.push_back(m_);
    mul_result_shape.push_back(n_);
    ret = MulBcastCompute<float>(ctx, mul_bcast);
  } else {
    ret = MulNoBcastCompute<float>(ctx, no_bcast_shape_type, mul_result_shape);
  }

  if (ret != KERNEL_STATUS_OK) {
    return ret;
  }

  if (ctx.GetInputsSize() >= kWithBiasInputNum) {
    ret = ComputeBiasAdd<T>(ctx, mul_result_shape);
  }

  return ret;
}

uint32_t BatchMulV2CpuKernel::Compute(CpuKernelContext& ctx) {
  auto ret = CheckParameters(ctx);
  if (ret != KERNEL_STATUS_OK) {
    return ret;
  }

  auto output_dtype = ctx.Output(0)->GetDataType();
  switch (output_dtype) {
    case DT_FLOAT:
      return DoCompute<float>(ctx);
    default:
      KERNEL_LOG_ERROR(
          "BatchMulV2 now only support float, but got output dtype is [%s].",
          DTypeStr(output_dtype).c_str());
      return KERNEL_STATUS_PARAM_INVALID;
  }
}
REGISTER_CPU_KERNEL(kBatchMatMulV2, BatchMulV2CpuKernel);

}  // namespace aicpu