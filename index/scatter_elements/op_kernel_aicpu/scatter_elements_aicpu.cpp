/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "scatter_elements_aicpu.h"

#include <atomic>
#include <complex>
#include <string>
#include <vector>

#include "utils/eigen_tensor.h"
#include "utils/kernel_util.h"

namespace {
using namespace aicpu;

const int32_t kInputNum = 3;
const int32_t kOutputNum = 1;
const int32_t kSplitSize = 64 * 1024;
const char *const kScatterElements = "ScatterElements";

const uint8_t kReductionNone = 0;
const uint8_t kReductionAdd = 1;
const uint8_t kReductionMul = 2;

std::vector<int64_t> GetTensorDims(const std::shared_ptr<TensorShape> &shape, int64_t &dim_num) {
  if (dim_num == 0) {
    dim_num = 1;
    return {1};
  }

  return shape->GetDimSizes();
}

uint8_t GetReductionFlag(const std::string &rdt_value) {
  if (rdt_value == "add") {
    return kReductionAdd;
  }
  if (rdt_value == "mul") {
    return kReductionMul;
  }

  return kReductionNone;
}

template <typename T>
inline void NoneCompute(const T *updates, T *output, const int64_t &index_value, const int64_t &update_index) {
  output[index_value] = updates[update_index];
}

template <typename T>
inline void AddCompute(const T *updates, T *output, const int64_t &index_value, const int64_t &update_index) {
  output[index_value] += updates[update_index];
}

template <typename T>
inline void MulCompute(const T *updates, T *output, const int64_t &index_value, const int64_t &update_index) {
  output[index_value] *= updates[update_index];
}

template <>
inline void AddCompute(const bool *updates, bool *output, const int64_t &index_value, const int64_t &update_index) {
  output[index_value] = output[index_value] || updates[update_index];
}

template <>
inline void MulCompute(const bool *updates, bool *output, const int64_t &index_value, const int64_t &update_index) {
  output[index_value] = output[index_value] && updates[update_index];
}
}  // namespace

namespace aicpu {
uint32_t ScatterElementsCpuKernel::Compute(CpuKernelContext &ctx) {
  KERNEL_HANDLE_ERROR(NormalCheck(ctx, kInputNum, kOutputNum), "ScatterElements check input or output failed");
  auto data_type = ctx.Input(0)->GetDataType();
  KERNEL_CHECK_FALSE(ctx.Input(2)->GetDataType() == data_type, KERNEL_STATUS_PARAM_INVALID,
                     "Input[0] and Input[2] data types must be the same");
  auto indices_type = ctx.Input(1)->GetDataType();
  KERNEL_CHECK_FALSE(indices_type == DT_INT32 || indices_type == DT_INT64, KERNEL_STATUS_PARAM_INVALID,
                     "Input[1] data type[%s] is unsupported", DTypeStr(indices_type).c_str());

  switch (data_type) {
    case DT_FLOAT16:
      return indices_type == DT_INT32 ? DoCompute<Eigen::half, int32_t>(ctx) : DoCompute<Eigen::half, int64_t>(ctx);
    case DT_BFLOAT16:
      return indices_type == DT_INT32 ? DoCompute<Eigen::bfloat16, int32_t>(ctx)
                                      : DoCompute<Eigen::bfloat16, int64_t>(ctx);
    case DT_FLOAT:
      return indices_type == DT_INT32 ? DoCompute<float, int32_t>(ctx) : DoCompute<float, int64_t>(ctx);
    case DT_DOUBLE:
      return indices_type == DT_INT32 ? DoCompute<double, int32_t>(ctx) : DoCompute<double, int64_t>(ctx);
    case DT_INT8:
      return indices_type == DT_INT32 ? DoCompute<int8_t, int32_t>(ctx) : DoCompute<int8_t, int64_t>(ctx);
    case DT_INT16:
      return indices_type == DT_INT32 ? DoCompute<int16_t, int32_t>(ctx) : DoCompute<int16_t, int64_t>(ctx);
    case DT_INT32:
      return indices_type == DT_INT32 ? DoCompute<int32_t, int32_t>(ctx) : DoCompute<int32_t, int64_t>(ctx);
    case DT_INT64:
      return indices_type == DT_INT32 ? DoCompute<int64_t, int32_t>(ctx) : DoCompute<int64_t, int64_t>(ctx);
    case DT_UINT8:
      return indices_type == DT_INT32 ? DoCompute<uint8_t, int32_t>(ctx) : DoCompute<uint8_t, int64_t>(ctx);
    case DT_UINT16:
      return indices_type == DT_INT32 ? DoCompute<uint16_t, int32_t>(ctx) : DoCompute<uint16_t, int64_t>(ctx);
    case DT_UINT32:
      return indices_type == DT_INT32 ? DoCompute<uint32_t, int32_t>(ctx) : DoCompute<uint32_t, int64_t>(ctx);
    case DT_UINT64:
      return indices_type == DT_INT32 ? DoCompute<uint64_t, int32_t>(ctx) : DoCompute<uint64_t, int64_t>(ctx);
    case DT_BOOL:
      return indices_type == DT_INT32 ? DoCompute<bool, int32_t>(ctx) : DoCompute<bool, int64_t>(ctx);
    case DT_COMPLEX64:
      return indices_type == DT_INT32 ? DoCompute<std::complex<float>, int32_t>(ctx)
                                      : DoCompute<std::complex<float>, int64_t>(ctx);
    case DT_COMPLEX128:
      return indices_type == DT_INT32 ? DoCompute<std::complex<double>, int32_t>(ctx)
                                      : DoCompute<std::complex<double>, int64_t>(ctx);
    default:
      KERNEL_LOG_ERROR("Input[0] data type[%s] is unsupported", DTypeStr(data_type).c_str());
      return KERNEL_STATUS_PARAM_INVALID;
  }
}

template <typename T>
uint32_t ScatterElementsCpuKernel::UpdateOutput(const CpuKernelContext &ctx, int64_t total_value_num) {
  auto *input_data = reinterpret_cast<T *>(ctx.Input(0)->GetData());
  auto *output_data = reinterpret_cast<T *>(ctx.Output(0)->GetData());
  if (total_value_num == 0) {
    return KERNEL_STATUS_OK;
  }

  int64_t initial_size = total_value_num * static_cast<int64_t>(sizeof(T));
  int64_t max_thread_num = initial_size / kSplitSize;
  if (max_thread_num > total_value_num || max_thread_num == 0) {
    max_thread_num = total_value_num;
  }

  std::atomic<uint32_t> work_ret(KERNEL_STATUS_OK);
  size_t per_core_size = static_cast<size_t>(total_value_num / max_thread_num) * sizeof(T);
  size_t last_core_size = static_cast<size_t>(total_value_num % max_thread_num) * sizeof(T) + per_core_size;
  auto shard_copy = [&](int64_t start, int64_t end) {
    for (int64_t i = start; i < end; ++i) {
      size_t core_size = i == max_thread_num - 1 ? last_core_size : per_core_size;
      int64_t ptr_offset = i * (total_value_num / max_thread_num);
      if (ptr_offset >= total_value_num) {
        work_ret = KERNEL_STATUS_PARAM_INVALID;
        KERNEL_LOG_ERROR("Pointer offset %ld more than %ld which is overflow", ptr_offset, total_value_num);
        return;
      }
      auto mem_ret = memcpy_s(output_data + ptr_offset, core_size, input_data + ptr_offset, core_size);
      if (mem_ret != EOK) {
        work_ret = KERNEL_STATUS_INNER_ERROR;
        KERNEL_LOG_ERROR("Initial memory copy failed[%d].Offerst is %ld, copy size is %lu", mem_ret, ptr_offset,
                         core_size);
        return;
      }
    }
  };
  KERNEL_HANDLE_ERROR(CpuKernelUtils::ParallelFor(ctx, max_thread_num, 1, shard_copy), "Initial output data failed!");
  return work_ret;
}

template <typename T, typename TI>
uint32_t ScatterElementsCpuKernel::DoCompute(const CpuKernelContext &ctx) {
  const uint32_t kOutputIndex = 0;
  const uint32_t kUpdateIndex = 2;
  auto *data_tensor = ctx.Input(0);
  auto *indices_tensor = ctx.Input(1);
  auto *updates_tensor = ctx.Input(kUpdateIndex);
  int64_t total_value_num = data_tensor->NumElements();
  auto *indices_data = reinterpret_cast<TI *>(indices_tensor->GetData());
  auto *output = reinterpret_cast<T *>(ctx.Output(kOutputIndex)->GetData());
  auto shape_x1 = data_tensor->GetTensorShape();
  auto shape_x2 = indices_tensor->GetTensorShape();
  auto shape_x3 = updates_tensor->GetTensorShape();
  auto *axis = ctx.GetAttr("axis");
  auto *reduction = ctx.GetAttr("reduction");
  int64_t axis_value = axis == nullptr ? 0 : axis->GetInt();
  std::string reduction_value = reduction == nullptr ? "none" : reduction->GetString();
  uint8_t reduction_flag = GetReductionFlag(reduction_value);
  int64_t value_dim_num_x1 = shape_x1->GetDims();
  int64_t value_dim_num_x2 = shape_x2->GetDims();
  int64_t value_dim_num_x3 = shape_x3->GetDims();
  std::vector<int64_t> value_dim_x1 = GetTensorDims(shape_x1, value_dim_num_x1);
  std::vector<int64_t> value_dim_x2 = GetTensorDims(shape_x2, value_dim_num_x2);
  std::vector<int64_t> value_dim_x3 = GetTensorDims(shape_x3, value_dim_num_x3);

  if (updates_tensor->GetDataSize() == 0) {
    KERNEL_LOG_INFO("[%s] input of updates is empty tensor.", ctx.GetOpType().c_str());
    return UpdateOutput<T>(ctx, total_value_num);
  }

  KERNEL_CHECK_FALSE(value_dim_x2 <= value_dim_x3, KERNEL_STATUS_PARAM_INVALID,
                     "The shape of input indices must be smaller than or equal to that of input updates");
  KERNEL_CHECK_FALSE(value_dim_num_x1 == value_dim_num_x2 && value_dim_num_x2 == value_dim_num_x3,
                     KERNEL_STATUS_PARAM_INVALID, "3 inputs dim values are different; data:%ld,indices:%ld,update:%ld",
                     value_dim_num_x1, value_dim_num_x2, value_dim_num_x3);
  KERNEL_CHECK_FALSE(axis_value >= value_dim_num_x1 * -1 && axis_value < value_dim_num_x1, KERNEL_STATUS_PARAM_INVALID,
                     "Axis_value %ld is out of range %ld", axis_value, value_dim_num_x1);

  axis_value = axis_value < 0 ? axis_value + value_dim_num_x1 : axis_value;
  std::vector<int64_t> data_dim_vec;
  std::vector<int64_t> index_dim_vec;
  std::vector<int64_t> src_dim_vec;
  int64_t sub_data_fix = 1;
  int64_t sub_index_fix = 1;
  int64_t sub_src_fix = 1;
  for (int64_t i = value_dim_num_x2 - 1; i >= 0; --i) {
    if (i != axis_value && value_dim_x1[i] < value_dim_x2[i]) {
      KERNEL_LOG_ERROR("The %ld dimension verfication failed:input0[%ld],input1[%ld]", i, value_dim_x1[i],
                       value_dim_x2[i]);
      return KERNEL_STATUS_PARAM_INVALID;
    }

    if (i > 0) {
      sub_data_fix *= value_dim_x1[i];
      data_dim_vec.push_back(sub_data_fix);
      sub_index_fix *= value_dim_x2[i];
      index_dim_vec.push_back(sub_index_fix);
      sub_src_fix *= value_dim_x3[i];
      src_dim_vec.push_back(sub_src_fix);
    }
  }

  int64_t axis_dim_value = value_dim_x1[axis_value];
  int64_t update_value_num = indices_tensor->NumElements();
  int64_t update_src_num = updates_tensor->NumElements();
  auto ret = UpdateOutput<T>(ctx, total_value_num);
  KERNEL_CHECK_FALSE(ret == KERNEL_STATUS_OK, ret, "UpdateOutput failed");
  auto *updates = reinterpret_cast<T *>(updates_tensor->GetData());
  int64_t remain_index = 0;
  int64_t index_value = 0;
  int64_t counter = 0;
  int64_t data_dim_size = static_cast<int64_t>(index_dim_vec.size()) - 1;
  if (update_value_num == update_src_num) {
    for (int64_t i = 0; i < update_value_num; ++i) {
      remain_index = i;
      index_value = 0;
      counter = 0;
      KERNEL_CHECK_FALSE(indices_data[i] >= axis_dim_value * -1 && indices_data[i] < axis_dim_value,
                         KERNEL_STATUS_PARAM_INVALID, "Indices value %ld is out of bound %ld",
                         static_cast<int64_t>(indices_data[i]), static_cast<int64_t>(axis_dim_value));
      int64_t indices_value = indices_data[i] < 0 ? indices_data[i] + axis_dim_value : indices_data[i];
      for (int64_t j = data_dim_size; j >= 0; --j) {
        index_value += ((counter == axis_value ? indices_value : remain_index / index_dim_vec[j])) * data_dim_vec[j];
        remain_index %= index_dim_vec[j];
        ++counter;
      }
      index_value += counter == axis_value ? indices_value : remain_index;
      KERNEL_CHECK_FALSE(index_value < total_value_num, KERNEL_STATUS_PARAM_INVALID,
                         "Update index %ld greater than %ld which is overflow", index_value, total_value_num);
      if (reduction_flag == kReductionNone) {
        NoneCompute<T>(updates, output, index_value, i);
      } else if (reduction_flag == kReductionAdd) {
        AddCompute<T>(updates, output, index_value, i);
      } else {
        MulCompute<T>(updates, output, index_value, i);
      }
    }
    return KERNEL_STATUS_OK;
  }

  int64_t src_index = 0;
  for (int64_t i = 0; i < update_value_num; ++i) {
    remain_index = i;
    index_value = 0;
    src_index = 0;
    counter = 0;
    KERNEL_CHECK_FALSE(indices_data[i] >= axis_dim_value * -1 && indices_data[i] < axis_dim_value,
                       KERNEL_STATUS_PARAM_INVALID, "Indices value %ld is out of bound %ld",
                       static_cast<int64_t>(indices_data[i]), static_cast<int64_t>(axis_dim_value));
    int64_t indices_value = indices_data[i] < 0 ? indices_data[i] + axis_dim_value : indices_data[i];
    for (int64_t j = data_dim_size; j >= 0; --j) {
      index_value += ((counter == axis_value ? indices_value : remain_index / index_dim_vec[j])) * data_dim_vec[j];
      src_index += (remain_index / index_dim_vec[j]) * src_dim_vec[j];
      remain_index %= index_dim_vec[j];
      ++counter;
    }
    index_value += counter == axis_value ? indices_value : remain_index;
    src_index += remain_index;
    KERNEL_CHECK_FALSE(index_value < total_value_num, KERNEL_STATUS_PARAM_INVALID,
                       "Update index %ld greater than %ld which is overflow", index_value, total_value_num);
    KERNEL_CHECK_FALSE(src_index < updates_tensor->NumElements(), KERNEL_STATUS_PARAM_INVALID,
                       "src index %ld greater than src total numbers %ld which is overflow", src_index,
                       updates_tensor->NumElements());
    if (reduction_flag == kReductionNone) {
      NoneCompute<T>(updates, output, index_value, src_index);
    } else if (reduction_flag == kReductionAdd) {
      AddCompute<T>(updates, output, index_value, src_index);
    } else {
      MulCompute<T>(updates, output, index_value, src_index);
    }
  }
  return KERNEL_STATUS_OK;
}

REGISTER_CPU_KERNEL(kScatterElements, ScatterElementsCpuKernel);
}  // namespace aicpu
