/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "elu_aicpu.h"
#include <float.h>
#include "utils/eigen_tensor.h"
#include "utils/kernel_util.h"
#include "cpu_kernel_utils.h"
#include "cpu_types.h"

namespace {
const char* const kElu = "Elu";
constexpr uint32_t kOutputNum = 1U;
constexpr uint32_t kInputNum = 1U;
constexpr int64_t kParallelDefaultDataNum = 60 * 1024;
constexpr int64_t kParallelBfloat16DataNum = 10 * 1024;
}

namespace aicpu {
template <typename T>
T TransType(float &val) {
  return T(val);
}

template <>
double TransType(float &val) {
  return atof(std::to_string(val).c_str());
}

template <typename T>
void EluDoCompute(const T *input, T *output, EluAttrInfo &elu_info, int64_t start, int64_t end) {
  const T zero_val = static_cast<T>(0);
  const T one_val = static_cast<T>(1);

  // tf api, these attr defalut val 1
  if (std::fabs(elu_info.alpha - 1.0F) < FLT_EPSILON &&
      std::fabs(elu_info.scale - 1.0F) < FLT_EPSILON &&
      std::fabs(elu_info.input_scale - 1.0F) < FLT_EPSILON) {
    for (int64_t i = start; i < end; i++) {
      if (input[i] >= zero_val) {
        output[i] = input[i];
        continue;
      }
      output[i] = Eigen::numext::exp(input[i]) - one_val;
    }
    return;
  }

  T alpha_val = TransType<T>(elu_info.alpha);
  T scale_val = TransType<T>(elu_info.scale);
  T input_scale_val = TransType<T>(elu_info.input_scale);
  if (std::fabs(elu_info.scale - 1.0F) < FLT_EPSILON &&
      std::fabs(elu_info.input_scale - 1.0F) < FLT_EPSILON) { // pytorch api, scale and input scale attr default var 1
    for (int64_t i = start; i < end; i++) {
      if (input[i] >= zero_val) {
        output[i] = input[i];
        continue;
      }
      output[i] = alpha_val * (Eigen::numext::exp(input[i]) - one_val);
    }
    return;
  }

  for (int64_t i = start; i < end; i++) {
    if (input[i] >= zero_val) {
      output[i] = input[i] * scale_val;
      continue;
    }
    output[i] = alpha_val * scale_val * (Eigen::numext::exp(input[i] * input_scale_val) - one_val);
  }
}

template <typename T>
uint32_t EluCompute(const CpuKernelContext &ctx) {
  auto data_num = ctx.Output(0)->NumElements();
  if (data_num == 0) {
    KERNEL_LOG_DEBUG("element number is zero.");
    return KERNEL_STATUS_OK;
  }

  auto data_type = ctx.Input(0)->GetDataType();
  AttrValue *attr_alpha = ctx.GetAttr("alpha");
  float alpha = attr_alpha != nullptr ? attr_alpha->GetFloat() : 1.0F;
  AttrValue *attr_scale = ctx.GetAttr("scale");
  float scale = attr_scale != nullptr ? attr_scale->GetFloat() : 1.0F;
  AttrValue *attr_input_scale = ctx.GetAttr("input_scale");
  float input_scale = attr_input_scale != nullptr ? attr_input_scale->GetFloat() : 1.0F;
  EluAttrInfo elu_attr_info = {alpha, scale, input_scale};

  auto in = reinterpret_cast<T *>(ctx.Input(0)->GetData());
  auto out = reinterpret_cast<T *>(ctx.Output(0)->GetData());
  if ((data_num <= kParallelDefaultDataNum && data_type != DT_BFLOAT16) ||
      (data_num <= kParallelBfloat16DataNum && data_type == DT_BFLOAT16)) {
    EluDoCompute(in, out, elu_attr_info, 0, data_num);
    return KERNEL_STATUS_OK;
  } else {
    uint32_t min_core_num = 1;
    int64_t max_core_num = std::max(
        min_core_num, aicpu::CpuKernelUtils::GetCPUNum(ctx) - kResvCpuNum);
    auto sharder_elu = [&](int64_t start, int64_t end) {
      EluDoCompute<T>(in, out, elu_attr_info, start, end);
    };
    KERNEL_HANDLE_ERROR(CpuKernelUtils::ParallelFor(ctx, data_num, data_num / max_core_num, sharder_elu),
                        "Elu Compute failed.")
  }

  return KERNEL_STATUS_OK;
}

static std::unordered_map<uint32_t, std::function<uint32_t(const CpuKernelContext &)>>
    kcalls = {
  {DT_FLOAT16, EluCompute<Eigen::half>},
  {DT_FLOAT, EluCompute<float_t>},
  {DT_DOUBLE, EluCompute<double_t>},
  {DT_BFLOAT16, EluCompute<Eigen::bfloat16>}
};

uint32_t EluCpuKernel::Compute(CpuKernelContext &ctx) {
  KERNEL_HANDLE_ERROR(NormalCheck(ctx, kInputNum, kOutputNum),
                      "Check Elu op params failed.");
  Tensor *input_x = ctx.Input(0);
  auto input_dtype = input_x->GetDataType();
  const auto &compute_func = kcalls.find(input_dtype);
  if (compute_func != kcalls.end()) {
    return compute_func->second(ctx);
  }
  KERNEL_LOG_ERROR("Elu kernel data type [%u] not support", input_dtype);
  return KERNEL_STATUS_PARAM_INVALID;
}

REGISTER_CPU_KERNEL(kElu, EluCpuKernel);
}  // namespace aicpu