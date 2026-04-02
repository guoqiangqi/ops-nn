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

#define DO_COMPUTE_CASE(DTYPE, TYPE, ITYPE, CTX) \
  case (DTYPE): {                                \
    return (ITYPE) == DT_INT32 ? DoCompute<TYPE, int32_t>(CTX) : DoCompute<TYPE, int64_t>(CTX); \
  }

const uint8_t kReductionNone = 0;
const uint8_t kReductionAdd = 1;
const uint8_t kReductionMul = 2;

struct ScatterElementsInfo {
  int64_t axis = 0;
  int64_t total_value_num = 0;
  int64_t axis_dim_value = 0;
  int64_t update_value_num = 0;
  int64_t update_src_num = 0;
  int64_t data_dim_size = -1;
  uint8_t reduction = kReductionNone;
  std::vector<int64_t> data_dims;
  std::vector<int64_t> index_dims;
  std::vector<int64_t> update_dims;
  std::vector<int64_t> data_dim_vec;
  std::vector<int64_t> index_dim_vec;
  std::vector<int64_t> src_dim_vec;
};

std::vector<int64_t> GetTensorDims(const std::shared_ptr<aicpu::TensorShape> &shape) {
  if (shape->GetDims() == 0) {
    return {1};
  }
  return shape->GetDimSizes();
}

uint8_t GetReductionFlag(const std::string &value) {
  if (value == "add") {
    return kReductionAdd;
  }
  if (value == "mul") {
    return kReductionMul;
  }
  return kReductionNone;
}

uint32_t InitScatterInfo(const aicpu::CpuKernelContext &ctx, ScatterElementsInfo &info) {
  info.total_value_num = ctx.Input(0)->NumElements();
  info.axis = ctx.GetAttr("axis") == nullptr ? 0 : ctx.GetAttr("axis")->GetInt();
  info.reduction = GetReductionFlag(ctx.GetAttr("reduction") == nullptr ? "none" : ctx.GetAttr("reduction")->GetString());
  info.data_dims = GetTensorDims(ctx.Input(0)->GetTensorShape());
  info.index_dims = GetTensorDims(ctx.Input(1)->GetTensorShape());
  info.update_dims = GetTensorDims(ctx.Input(2)->GetTensorShape());
  KERNEL_CHECK_FALSE(info.index_dims <= info.update_dims, KERNEL_STATUS_PARAM_INVALID,
                     "The shape of indices must be smaller than or equal to updates");
  KERNEL_CHECK_FALSE(info.data_dims.size() == info.index_dims.size() && info.index_dims.size() == info.update_dims.size(),
                     KERNEL_STATUS_PARAM_INVALID, "Input ranks must be the same");
  KERNEL_CHECK_FALSE(info.axis >= -static_cast<int64_t>(info.data_dims.size()) &&
                         info.axis < static_cast<int64_t>(info.data_dims.size()),
                     KERNEL_STATUS_PARAM_INVALID, "Axis [%ld] is out of range", info.axis);
  info.axis = info.axis < 0 ? info.axis + static_cast<int64_t>(info.data_dims.size()) : info.axis;
  return KERNEL_STATUS_OK;
}

uint32_t BuildScatterOffsets(ScatterElementsInfo &info) {
  int64_t data_stride = 1;
  int64_t index_stride = 1;
  int64_t src_stride = 1;
  for (int64_t i = static_cast<int64_t>(info.index_dims.size()) - 1; i >= 0; --i) {
    KERNEL_CHECK_FALSE(i == info.axis || info.data_dims[i] >= info.index_dims[i], KERNEL_STATUS_PARAM_INVALID,
                       "The %ld dimension verification failed: data[%ld], indices[%ld]", i, info.data_dims[i],
                       info.index_dims[i]);
    if (i > 0) {
      data_stride *= info.data_dims[i];
      index_stride *= info.index_dims[i];
      src_stride *= info.update_dims[i];
      info.data_dim_vec.push_back(data_stride);
      info.index_dim_vec.push_back(index_stride);
      info.src_dim_vec.push_back(src_stride);
    }
  }
  info.axis_dim_value = info.data_dims[info.axis];
  return KERNEL_STATUS_OK;
}

template <typename T>
void ApplyReduction(const T *updates, T *output, int64_t output_index, int64_t update_index, uint8_t reduction) {
  if (reduction == kReductionNone) {
    output[output_index] = updates[update_index];
  } else if (reduction == kReductionAdd) {
    output[output_index] += updates[update_index];
  } else {
    output[output_index] *= updates[update_index];
  }
}

template <>
void ApplyReduction(const bool *updates, bool *output, int64_t output_index, int64_t update_index, uint8_t reduction) {
  if (reduction == kReductionAdd) {
    output[output_index] = output[output_index] || updates[update_index];
  } else if (reduction == kReductionMul) {
    output[output_index] = output[output_index] && updates[update_index];
  } else {
    output[output_index] = updates[update_index];
  }
}

template <typename TI>
uint32_t NormalizeIndex(TI raw_index, int64_t axis_dim_value, int64_t &index_value) {
  KERNEL_CHECK_FALSE(raw_index >= -axis_dim_value && raw_index < axis_dim_value, KERNEL_STATUS_PARAM_INVALID,
                     "Indices value %ld is out of bound %ld", static_cast<int64_t>(raw_index), axis_dim_value);
  index_value = raw_index < 0 ? raw_index + axis_dim_value : raw_index;
  return KERNEL_STATUS_OK;
}

int64_t CalcOutputIndex(const ScatterElementsInfo &info, int64_t flat_index, int64_t axis_index) {
  int64_t remain_index = flat_index;
  int64_t output_index = 0;
  int64_t counter = 0;
  for (int64_t j = info.data_dim_size; j >= 0; --j) {
    output_index += ((counter == info.axis ? axis_index : remain_index / info.index_dim_vec[j])) * info.data_dim_vec[j];
    remain_index %= info.index_dim_vec[j];
    ++counter;
  }
  return output_index + (counter == info.axis ? axis_index : remain_index);
}

int64_t CalcSourceIndex(const ScatterElementsInfo &info, int64_t flat_index) {
  int64_t remain_index = flat_index;
  int64_t source_index = 0;
  for (int64_t j = info.data_dim_size; j >= 0; --j) {
    source_index += (remain_index / info.index_dim_vec[j]) * info.src_dim_vec[j];
    remain_index %= info.index_dim_vec[j];
  }
  return source_index + remain_index;
}

template <typename T, typename TI>
uint32_t ScatterByIndex(const ScatterElementsInfo &info, const TI *indices, const T *updates, T *output) {
  for (int64_t i = 0; i < info.update_value_num; ++i) {
    int64_t axis_index = 0;
    auto ret = NormalizeIndex(indices[i], info.axis_dim_value, axis_index);
    KERNEL_CHECK_FALSE(ret == KERNEL_STATUS_OK, ret, "Normalize index failed");
    auto output_index = CalcOutputIndex(info, i, axis_index);
    KERNEL_CHECK_FALSE(output_index < info.total_value_num, KERNEL_STATUS_PARAM_INVALID,
                       "Update index %ld is out of range", output_index);
    ApplyReduction(updates, output, output_index, i, info.reduction);
  }
  return KERNEL_STATUS_OK;
}

template <typename T, typename TI>
uint32_t ScatterBySourceIndex(const ScatterElementsInfo &info, const TI *indices, const T *updates, T *output) {
  for (int64_t i = 0; i < info.update_value_num; ++i) {
    int64_t axis_index = 0;
    auto ret = NormalizeIndex(indices[i], info.axis_dim_value, axis_index);
    KERNEL_CHECK_FALSE(ret == KERNEL_STATUS_OK, ret, "Normalize index failed");
    auto output_index = CalcOutputIndex(info, i, axis_index);
    auto source_index = CalcSourceIndex(info, i);
    KERNEL_CHECK_FALSE(output_index < info.total_value_num, KERNEL_STATUS_PARAM_INVALID,
                       "Update index %ld is out of range", output_index);
    KERNEL_CHECK_FALSE(source_index < info.update_src_num, KERNEL_STATUS_PARAM_INVALID,
                       "Source index %ld is out of range", source_index);
    ApplyReduction(updates, output, output_index, source_index, info.reduction);
  }
  return KERNEL_STATUS_OK;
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
    DO_COMPUTE_CASE(DT_FLOAT16, Eigen::half, indices_type, ctx);
    DO_COMPUTE_CASE(DT_BFLOAT16, Eigen::bfloat16, indices_type, ctx);
    DO_COMPUTE_CASE(DT_FLOAT, float, indices_type, ctx);
    DO_COMPUTE_CASE(DT_DOUBLE, double, indices_type, ctx);
    DO_COMPUTE_CASE(DT_INT8, int8_t, indices_type, ctx);
    DO_COMPUTE_CASE(DT_INT16, int16_t, indices_type, ctx);
    DO_COMPUTE_CASE(DT_INT32, int32_t, indices_type, ctx);
    DO_COMPUTE_CASE(DT_INT64, int64_t, indices_type, ctx);
    DO_COMPUTE_CASE(DT_UINT8, uint8_t, indices_type, ctx);
    DO_COMPUTE_CASE(DT_UINT16, uint16_t, indices_type, ctx);
    DO_COMPUTE_CASE(DT_UINT32, uint32_t, indices_type, ctx);
    DO_COMPUTE_CASE(DT_UINT64, uint64_t, indices_type, ctx);
    DO_COMPUTE_CASE(DT_BOOL, bool, indices_type, ctx);
    DO_COMPUTE_CASE(DT_COMPLEX64, std::complex<float>, indices_type, ctx);
    DO_COMPUTE_CASE(DT_COMPLEX128, std::complex<double>, indices_type, ctx);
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
        KERNEL_LOG_ERROR("Pointer offset %ld is out of range %ld", ptr_offset, total_value_num);
        return;
      }
      if (memcpy_s(output_data + ptr_offset, core_size, input_data + ptr_offset, core_size) != EOK) {
        work_ret = KERNEL_STATUS_INNER_ERROR;
        KERNEL_LOG_ERROR("Initial memory copy failed, offset[%ld], size[%lu]", ptr_offset, core_size);
        return;
      }
    }
  };
  KERNEL_HANDLE_ERROR(CpuKernelUtils::ParallelFor(ctx, max_thread_num, 1, shard_copy), "Initial output data failed");
  return work_ret;
}

template <typename T, typename TI>
uint32_t ScatterElementsCpuKernel::DoCompute(const CpuKernelContext &ctx) {
  ScatterElementsInfo info;
  auto ret = InitScatterInfo(ctx, info);
  KERNEL_CHECK_FALSE(ret == KERNEL_STATUS_OK, ret, "InitScatterInfo failed");
  info.update_src_num = ctx.Input(2)->NumElements();
  info.update_value_num = ctx.Input(1)->NumElements();
  if (ctx.Input(2)->GetDataSize() == 0) {
    return UpdateOutput<T>(ctx, info.total_value_num);
  }

  info.data_dim_size = static_cast<int64_t>(info.index_dims.size()) - 2;
  ret = BuildScatterOffsets(info);
  KERNEL_CHECK_FALSE(ret == KERNEL_STATUS_OK, ret, "BuildScatterOffsets failed");
  auto *indices = reinterpret_cast<TI *>(ctx.Input(1)->GetData());
  auto *updates = reinterpret_cast<T *>(ctx.Input(2)->GetData());
  auto *output = reinterpret_cast<T *>(ctx.Output(0)->GetData());
  ret = UpdateOutput<T>(ctx, info.total_value_num);
  KERNEL_CHECK_FALSE(ret == KERNEL_STATUS_OK, ret, "UpdateOutput failed");
  return info.update_value_num == info.update_src_num ? ScatterByIndex(info, indices, updates, output)
                                                      : ScatterBySourceIndex(info, indices, updates, output);
}

REGISTER_CPU_KERNEL(kScatterElements, ScatterElementsCpuKernel);
}  // namespace aicpu
