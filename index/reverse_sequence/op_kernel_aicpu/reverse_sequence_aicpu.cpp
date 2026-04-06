/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "reverse_sequence_aicpu.h"
#include "Eigen/Core"
#include "cpu_kernel_utils.h"
#include "log.h"
#include "utils/kernel_util.h"

namespace {
const char *const kReverseSequence = "ReverseSequence";
const int kOutputIndex = 2;
const int64_t kEven = 2;
}

namespace aicpu {
template <typename Tlen>
static uint32_t CheckSequence(size_t seq_dim, const Tlen *seq, size_t batch_dim, std::vector<int64_t> &shape,
                              std::vector<int64_t> &seq_lengths_shape) {
  KERNEL_CHECK_FALSE((shape[seq_dim] != 0), static_cast<uint32_t>(KERNEL_STATUS_PARAM_INVALID),
                     "The shape[%zu] of input[0] cannot be 0.", seq_dim);
  KERNEL_CHECK_FALSE((shape[batch_dim] != 0), static_cast<uint32_t>(KERNEL_STATUS_PARAM_INVALID),
                     "The shape[%zu] of input[0] cannot be 0.", batch_dim);

  for (int64_t d = 0; d < static_cast<int64_t>(seq_lengths_shape[0]); d++) {
    if (seq[d] < 0) {
      KERNEL_LOG_ERROR("Invalid seq_lengths value[%ld]: [%ld]", d, static_cast<int64_t>(seq[d]));
      return KERNEL_STATUS_PARAM_INVALID;
    }
    if (seq[d] > shape[seq_dim]) {
      KERNEL_LOG_ERROR("CheckSequence, seq[%ld]: [%ld], shape[%zu]: [%ld]", d, static_cast<int64_t>(seq[d]), seq_dim, shape[seq_dim]);
      return KERNEL_STATUS_PARAM_INVALID;
    }
  }
  return KERNEL_STATUS_OK;
}

static uint32_t CalcSeqParam(size_t &seq_dim, int64_t &seq_step, int64_t &batch_size, int64_t &total_size,
    size_t &batch_dim, std::vector<int64_t> &shape) {
  size_t shape_size = shape.size();
  for (size_t i = seq_dim + 1U; i < shape_size; i++) {
    seq_step *= shape[i];
  }

  for (size_t i = batch_dim + 1U; i < shape_size; ++i) {
    batch_size *= shape[i];
  }

  for (size_t i = 0; i < shape_size; ++i) {
    total_size *= shape[i];
  }

  KERNEL_CHECK_FALSE((batch_size != 0), KERNEL_STATUS_PARAM_INVALID, "The value of batch_size cannot be 0.");
  return KERNEL_STATUS_OK;
}

template <typename T, typename Tlen>
uint32_t CalReverseSequence(size_t seq_dim, size_t batch_dim, const std::vector<void *> &ioAddrs,
                            std::vector<int64_t> &shape, std::vector<int64_t> &seq_lengths_shape,
                            const CpuKernelContext &ctx) {
  T *input = reinterpret_cast<T *>(ioAddrs[0]);
  Tlen *seq = reinterpret_cast<Tlen *>(ioAddrs[1]);
  T *output = reinterpret_cast<T *>(ioAddrs[kOutputIndex]);

  auto ret = CheckSequence(seq_dim, seq, batch_dim, shape, seq_lengths_shape);
  KERNEL_CHECK_FALSE(ret == KERNEL_STATUS_OK, ret, "Check sequence fail");

  int64_t seq_step = 1;
  int64_t batch_size = 1;
  int64_t total_size = 1;
  ret = CalcSeqParam(seq_dim, seq_step, batch_size, total_size, batch_dim, shape);
  KERNEL_CHECK_FALSE((ret == KERNEL_STATUS_OK), KERNEL_STATUS_PARAM_INVALID, "CalcSeqParam fail.");
  int64_t run_len = seq_step;

  int64_t n = total_size / (run_len * shape[seq_dim]);
  bool parallel_in = run_len > n;
  const int64_t kMaxCoreNum = std::max(static_cast<uint32_t>(1), aicpu::CpuKernelUtils::GetCPUNum(ctx) - kResvCpuNum);

  auto reverse_sequence_func = [&](int64_t offset, int64_t reverse_num) {
    for (int64_t i = 0; i < shape[seq_dim]; ++i) {
      if (i < reverse_num / kEven) {
        output[i * seq_step + offset] = input[((reverse_num - i) - 1) * seq_step + offset];
        output[((reverse_num - i) - 1) * seq_step + offset] = input[i * seq_step + offset];
      }
      if ((i >= reverse_num) || (i == reverse_num / kEven && reverse_num % kEven)) {
        output[i * seq_step + offset] = input[i * seq_step + offset];
      }
    }
  };

  auto shard = [&](const int64_t start, const int64_t end) {
    for (int64_t j = start; j < end; ++j) {
      int64_t begin = run_len * shape[seq_dim] * j;
      auto shard_in = [&](int64_t start_in, int64_t end_in) {
        for (int64_t r = start_in; r < end_in; ++r) {
          int64_t offset = r + begin;
          int64_t reverse_num = static_cast<int64_t>(seq[offset / batch_size % shape[batch_dim]]);
          reverse_sequence_func(offset, reverse_num);
        }
      };
      if (parallel_in) {
        (void)CpuKernelUtils::ParallelFor(ctx, run_len, run_len / kMaxCoreNum, shard_in);
      } else {
        shard_in(0, run_len);
      }
    }
  };

  if (parallel_in) {
    shard(0, n);
    return KERNEL_STATUS_OK;
  }

  ret = CpuKernelUtils::ParallelFor(ctx, n, n / kMaxCoreNum, shard);
  KERNEL_CHECK_FALSE(ret == KERNEL_STATUS_OK, ret, "CpuKernelUtils::ParallelFor failed", KERNEL_STATUS_INNER_ERROR);

  return static_cast<uint32_t>(KERNEL_STATUS_OK);
}

KernelStatus ReverseSequenceMsCpuKernel::GetInputAndCheck(const CpuKernelContext &ctx) {
  AttrValue *seq_dim = ctx.GetAttr("seq_dim");
  KERNEL_CHECK_NULLPTR(seq_dim, KERNEL_STATUS_PARAM_INVALID, "Get attr:[seq_dim] failed.");
  seq_dim_ = static_cast<size_t>(seq_dim->GetInt());

  AttrValue *batch_dim = ctx.GetAttr("batch_dim");
  KERNEL_CHECK_NULLPTR(batch_dim, KERNEL_STATUS_PARAM_INVALID, "Get attr:[batch_dim] failed.");
  batch_dim_ = static_cast<size_t>(batch_dim->GetInt());

  // input_0: x
  Tensor *x_tensor = ctx.Input(0);
  KERNEL_CHECK_NULLPTR(x_tensor, KERNEL_STATUS_PARAM_INVALID, "Get input:[0] failed")
  x_dtype_ = static_cast<DataType>(x_tensor->GetDataType());
  std::shared_ptr<TensorShape> x_shape = x_tensor->GetTensorShape();

  for (auto i = 0; i < x_shape->GetDims(); i++) {
    x_shape_.emplace_back(x_shape->GetDimSize(i));
  }

  // input_1: seq_lengths
  Tensor *seq_lengths_tensor = ctx.Input(1);
  KERNEL_CHECK_NULLPTR(seq_lengths_tensor, KERNEL_STATUS_PARAM_INVALID, "Get input:[1] failed")
  seq_lengths_dtype_ = static_cast<DataType>(seq_lengths_tensor->GetDataType());
  std::shared_ptr<TensorShape> seq_lengths_shape =
      seq_lengths_tensor->GetTensorShape();
  for (auto i = 0; i < seq_lengths_shape->GetDims(); i++) {
    seq_lengths_shape_.emplace_back(seq_lengths_shape->GetDimSize(i));
  }

  if (seq_lengths_dtype_ != DT_INT32 && seq_lengths_dtype_ != DT_INT64) {
    KERNEL_LOG_ERROR("Invalid type of seq_lengths: [%s]",
                     DTypeStr(seq_lengths_dtype_).c_str());
    return KERNEL_STATUS_PARAM_INVALID;
  }
  if (seq_lengths_shape_.size() != 1) { KERNEL_LOG_ERROR("Invalid seq_lengths shape size: [%ld]",
                     seq_lengths_shape_.size());
    return KERNEL_STATUS_PARAM_INVALID;
  }

  if (batch_dim_ == seq_dim_ || seq_dim_ >= x_shape_.size() || batch_dim_ >= x_shape_.size()) {
    KERNEL_LOG_ERROR("Invalid batch_dim_: [%zu], seq_dim_: [%zu], x dims:[ %zu]",
                     batch_dim_, seq_dim_, x_shape_.size());
    return KERNEL_STATUS_PARAM_INVALID;
  }

  if (seq_lengths_shape_[0] != x_shape->GetDimSize(static_cast<int32_t>(batch_dim_))) { KERNEL_LOG_ERROR("seq_lengths_shape_[0] != x_shape.dim(%zu) size: [%ld]",
                     batch_dim_, x_shape->GetDimSize(static_cast<int32_t>(batch_dim_)));
    return KERNEL_STATUS_PARAM_INVALID;
  }

  Tensor *output_tensor = ctx.Output(0);
  KERNEL_CHECK_NULLPTR(output_tensor, KERNEL_STATUS_PARAM_INVALID, "Get output:[0] failed")
  ioAddrs_.push_back(reinterpret_cast<void *>(x_tensor->GetData()));
  ioAddrs_.push_back(reinterpret_cast<void *>(seq_lengths_tensor->GetData()));
  ioAddrs_.push_back(reinterpret_cast<void *>(output_tensor->GetData()));

  KERNEL_LOG_INFO("Parse done, seq_dim: [%zu], batch_dim: %zu, x_dtype: [%d]",
                  seq_dim_, batch_dim_, static_cast<int32_t>(x_dtype_));

  return KERNEL_STATUS_OK;
}

uint32_t ReverseSequenceMsCpuKernel::Compute(CpuKernelContext &ctx) {
  KernelStatus res = GetInputAndCheck(ctx);
  if (res != KERNEL_STATUS_OK) {
    return static_cast<uint32_t>(res);
  }

  std::map<
      DataType,
      std::map<DataType, std::function<uint32_t(
                        size_t, size_t, std::vector<void *> &, std::vector<int64_t> &,
                        std::vector<int64_t> &, CpuKernelContext &)>>>
      calls;
  calls[DT_FLOAT16][DT_INT32] = CalReverseSequence<Eigen::half, int32_t>;
  calls[DT_FLOAT][DT_INT32] = CalReverseSequence<float, int32_t>;
  calls[DT_DOUBLE][DT_INT32] = CalReverseSequence<double, int32_t>;
  calls[DT_INT8][DT_INT32] = CalReverseSequence<int8_t, int32_t>;
  calls[DT_INT16][DT_INT32] = CalReverseSequence<int16_t, int32_t>;
  calls[DT_INT32][DT_INT32] = CalReverseSequence<int32_t, int32_t>;
  calls[DT_INT64][DT_INT32] = CalReverseSequence<int64_t, int32_t>;
  calls[DT_UINT8][DT_INT32] = CalReverseSequence<uint8_t, int32_t>;
  calls[DT_UINT16][DT_INT32] = CalReverseSequence<uint16_t, int32_t>;
  calls[DT_UINT32][DT_INT32] = CalReverseSequence<uint32_t, int32_t>;
  calls[DT_UINT64][DT_INT32] = CalReverseSequence<uint64_t, int32_t>;
  calls[DT_BOOL][DT_INT32] = CalReverseSequence<bool, int32_t>;

  calls[DT_FLOAT16][DT_INT64] = CalReverseSequence<Eigen::half, int64_t>;
  calls[DT_FLOAT][DT_INT64] = CalReverseSequence<float, int64_t>;
  calls[DT_DOUBLE][DT_INT64] = CalReverseSequence<double, int64_t>;
  calls[DT_INT8][DT_INT64] = CalReverseSequence<int8_t, int64_t>;
  calls[DT_INT16][DT_INT64] = CalReverseSequence<int16_t, int64_t>;
  calls[DT_INT32][DT_INT64] = CalReverseSequence<int32_t, int64_t>;
  calls[DT_INT64][DT_INT64] = CalReverseSequence<int64_t, int64_t>;
  calls[DT_UINT8][DT_INT64] = CalReverseSequence<uint8_t, int64_t>;
  calls[DT_UINT16][DT_INT64] = CalReverseSequence<uint16_t, int64_t>;
  calls[DT_UINT32][DT_INT64] = CalReverseSequence<uint32_t, int64_t>;
  calls[DT_UINT64][DT_INT64] = CalReverseSequence<uint64_t, int64_t>;
  calls[DT_BOOL][DT_INT64] = CalReverseSequence<bool, int64_t>;

  return calls[x_dtype_][seq_lengths_dtype_](seq_dim_, batch_dim_, ioAddrs_,
                                             x_shape_, seq_lengths_shape_, ctx);
}

REGISTER_CPU_KERNEL(kReverseSequence, ReverseSequenceMsCpuKernel);
}  // namespace aicpu
