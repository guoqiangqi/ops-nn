/**
* Copyright (c) Huawei Technologies Co., Ltd. 2021-2021. All rights reserved.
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
#include "spatial_transformer_aicpu.h"

#include <algorithm>
#include <chrono>
#include <securec.h>
#include "cpu_kernel_utils.h"
#include "cpu_kernel.h"

namespace {
const char *const kSpatialTransformer = "SpatialTransformer";
constexpr uint32_t kTotalThetaNumber = 6;
constexpr int32_t kDimSizeIndex0 = 0;
constexpr int32_t kDimSizeIndex1 = 1;
constexpr int32_t kDimSizeIndex2 = 2;
constexpr int32_t kDimSizeIndex3 = 3;
constexpr int32_t kDimSizeIndex4 = 4;
constexpr size_t kIndex2 = 2;
constexpr size_t kIndex3 = 3;
constexpr size_t kIndex4 = 4;
constexpr size_t kIndex5 = 5;
constexpr size_t kIndex6 = 6;
constexpr float kNumber2 = 2;
constexpr uint32_t kGridInedxOffset = 2;
constexpr uint32_t kOutputNum = 1;

#define STN_COMPUTE_CASE(DTYPE, TYPE, CTX)                             \
  case (DTYPE): {                                                      \
    if (DoCompute<TYPE>(CTX) != KERNEL_STATUS_OK) {                    \
      KERNEL_LOG_ERROR("SpatialTransformer kernel compute failed.");   \
      return static_cast<uint32_t>(KERNEL_STATUS_INNER_ERROR);                                \
    }                                                                  \
    break;                                                             \
  }

#define STN_INNER_COMPUTE_CASE(DTYPE, TYPE, CTX)                       \
  case (DTYPE): {                                                      \
    uint32_t ret = static_cast<uint32_t>(KERNEL_STATUS_OK);                                   \
    if (date_format_ == FORMAT_NCHW) {                                 \
      ret = static_cast<uint32_t>(DoCompute4D<T, TYPE>());                                 \
    } else if (date_format_ == FORMAT_NC1HWC0) {                       \
      if (stn_ori_channel_ == 1) {                                     \
        ret = static_cast<uint32_t>(DoCompute5D_C1<T, TYPE>());                            \
      } else {                                                         \
        ret = static_cast<uint32_t>(DoCompute5D<T, TYPE>());                               \
      }                                                                \
    }                                                                  \
    if (ret != static_cast<uint32_t>(KERNEL_STATUS_OK)) {                                     \
      KERNEL_LOG_ERROR("SpatialTransformer kernel compute failed.");   \
      return ret;                                                      \
    }                                                                  \
    break;                                                             \
  }
}

namespace aicpu {
KernelStatus GetInputTensors(const CpuKernelContext &ctx, const Tensor *&input_tensor,
                             const Tensor *&input_theta, const Tensor *&output_tensor) {
  input_tensor = ctx.Input(0);
  input_theta = ctx.Input(1);
  output_tensor = ctx.Output(0);
  if (input_tensor == nullptr || input_theta == nullptr || output_tensor == nullptr) {
    KERNEL_LOG_ERROR("Input or output invalid.");
    return KERNEL_STATUS_PARAM_INVALID;
  }
  return KERNEL_STATUS_OK;
}

KernelStatus InitDimsNCHW(const Tensor *input_tensor, const Tensor *output_tensor,
                          int32_t &input_n, int32_t &input_c, int32_t &input_h,
                          int32_t &input_w, int32_t &output_h, int32_t &output_w) {
  input_n = static_cast<int32_t>(input_tensor->GetTensorShape()->GetDimSize(kDimSizeIndex0));
  input_c = static_cast<int32_t>(input_tensor->GetTensorShape()->GetDimSize(kDimSizeIndex1));
  input_h = static_cast<int32_t>(input_tensor->GetTensorShape()->GetDimSize(kDimSizeIndex2));
  input_w = static_cast<int32_t>(input_tensor->GetTensorShape()->GetDimSize(kDimSizeIndex3));
  output_h = static_cast<int32_t>(output_tensor->GetTensorShape()->GetDimSize(kDimSizeIndex2));
  output_w = static_cast<int32_t>(output_tensor->GetTensorShape()->GetDimSize(kDimSizeIndex3));
  return KERNEL_STATUS_OK;
}

KernelStatus InitDimsNC1HWC0(const Tensor *input_tensor, const Tensor *output_tensor,
                             int32_t &input_n, int32_t &input_c1, int32_t &input_h,
                             int32_t &input_w, int32_t &input_c0, int32_t &input_c,
                             int32_t &output_h, int32_t &output_w) {
  input_n = static_cast<int32_t>(input_tensor->GetTensorShape()->GetDimSize(kDimSizeIndex0));
  input_c1 = static_cast<int32_t>(input_tensor->GetTensorShape()->GetDimSize(kDimSizeIndex1));
  input_h = static_cast<int32_t>(input_tensor->GetTensorShape()->GetDimSize(kDimSizeIndex2));
  input_w = static_cast<int32_t>(input_tensor->GetTensorShape()->GetDimSize(kDimSizeIndex3));
  input_c0 = static_cast<int32_t>(input_tensor->GetTensorShape()->GetDimSize(kDimSizeIndex4));
  input_c = input_c1 * input_c0;
  output_h = static_cast<int32_t>(output_tensor->GetTensorShape()->GetDimSize(kDimSizeIndex2));
  output_w = static_cast<int32_t>(output_tensor->GetTensorShape()->GetDimSize(kDimSizeIndex3));
  return KERNEL_STATUS_OK;
}

KernelStatus CheckDimsValid(int32_t input_n, int32_t input_c, int32_t input_h,
                            int32_t input_w, int32_t output_h, int32_t output_w) {
  if (input_n == 0 || input_c == 0 || input_h == 0 || input_w == 0 || output_h == 0 || output_w == 0) {
    KERNEL_LOG_ERROR("Dims error.");
    return KERNEL_STATUS_PARAM_INVALID;
  }
  return KERNEL_STATUS_OK;
}

KernelStatus CheckDataType(DataType input_type, DataType output_type) {
  if (input_type != output_type) {
    KERNEL_LOG_ERROR("Input data type[%s] and output data type[%s] are not same.",
        DTypeStr(input_type).c_str(), DTypeStr(output_type).c_str());
    return KERNEL_STATUS_PARAM_INVALID;
  }
  return KERNEL_STATUS_OK;
}

KernelStatus GetAttributes(const CpuKernelContext &ctx, std::vector<float> &theta,
                           std::vector<int64_t> &theta_valid, int32_t &stn_ori_channel) {
  AttrValue *theta_ptr = ctx.GetAttr("default_theta");
  KERNEL_CHECK_NULLPTR(theta_ptr, KERNEL_STATUS_PARAM_INVALID,
      "[%s] get attr default_theta fail.", kSpatialTransformer);
  theta = theta_ptr->GetListFloat();

  AttrValue *theta_valid_ptr = ctx.GetAttr("use_default_theta");
  KERNEL_CHECK_NULLPTR(theta_valid_ptr, KERNEL_STATUS_PARAM_INVALID,
      "[%s] get attr use_default_theta fail.", kSpatialTransformer);
  theta_valid = theta_valid_ptr->GetListInt();

  AttrValue *ori_channel_ptr = ctx.GetAttr("stn_ori_channel");
  KERNEL_CHECK_NULLPTR(ori_channel_ptr, KERNEL_STATUS_PARAM_INVALID,
      "[%s] get attr stn_ori_channel fail.", kSpatialTransformer);
  stn_ori_channel = static_cast<int32_t>(ori_channel_ptr->GetInt());

  return KERNEL_STATUS_OK;
}

bool IsInBounds(int32_t m, int32_t n, int32_t input_h, int32_t input_w) {
  return m >= 0 && m < input_h && n >= 0 && n < input_w;
}

void ComputeInputGrid(float *input_grid, int32_t output_h, int32_t output_w,
                       int32_t input_h, int32_t input_w, const std::vector<float> &theta) {
  for (int32_t s = 0; s < output_h; ++s) {
    for (int32_t t = 0; t < output_w; ++t) {
      uint32_t input_grid_idx = static_cast<uint32_t>((s * output_w + t) * 2);
      float ref_output_grid_1 = (static_cast<float>(s) / output_h) * kNumber2 - 1;
      float ref_output_grid_2 = (static_cast<float>(t) / output_w) * kNumber2 - 1;
      input_grid[input_grid_idx] = ((ref_output_grid_1 * theta[0] +
          ref_output_grid_2 * theta[1] + theta[kIndex2] + 1) / kNumber2) * input_h;
      input_grid[input_grid_idx + 1] = ((ref_output_grid_1 * theta[kIndex3] +
          ref_output_grid_2 * theta[kIndex4] + theta[kIndex5] + 1) / kNumber2) * input_w;
    }
  }
}

template <typename T1>
void InitTheta(const std::vector<float> &theta_default, const std::vector<int64_t> &theta_valid,
               const T1 *input_theta, std::vector<float> &theta, uint32_t &input_theta_idx) {
  uint32_t predf_theta_idx = 0;
  for (uint32_t j = 0; j < kTotalThetaNumber; j++) {
    if (theta_valid[j] == 1) {
      theta[j] = theta_default[predf_theta_idx];
      predf_theta_idx++;
    } else {
      theta[j] = static_cast<float>(input_theta[input_theta_idx]);
      input_theta_idx++;
    }
  }
}

template <typename T>
void BilinearInterpolateSingle(const T *input_data, int32_t input_idx, int32_t input_w,
                                int32_t input_h, float x, float y, float &res) {
  float x_floor = floor(x);
  float y_floor = floor(y);
  float x_ref_1 = x - x_floor;
  float y_ref_1 = y - y_floor;
  float x_ref_0 = 1.0f - x_ref_1;
  float y_ref_0 = 1.0f - y_ref_1;
  res = 0.0f;

  int32_t m = static_cast<int32_t>(x_floor);
  int32_t n = static_cast<int32_t>(y_floor);
  if (IsInBounds(m, n, input_h, input_w)) {
    res += x_ref_0 * y_ref_0 * static_cast<float>(input_data[input_idx + m * input_w + n]);
  }

  m = static_cast<int32_t>(x_floor);
  n = static_cast<int32_t>(y_floor + 1);
  if (IsInBounds(m, n, input_h, input_w)) {
    res += x_ref_0 * y_ref_1 * static_cast<float>(input_data[input_idx + m * input_w + n]);
  }

  m = static_cast<int32_t>(x_floor + 1);
  n = static_cast<int32_t>(y_floor);
  if (IsInBounds(m, n, input_h, input_w)) {
    res += x_ref_1 * y_ref_0 * static_cast<float>(input_data[input_idx + m * input_w + n]);
  }

  m = static_cast<int32_t>(x_floor + 1);
  n = static_cast<int32_t>(y_floor + 1);
  if (IsInBounds(m, n, input_h, input_w)) {
    res += x_ref_1 * y_ref_1 * static_cast<float>(input_data[input_idx + m * input_w + n]);
  }
}

template <typename T>
void BilinearInterpolateSingleWithStride(const T *input_data, int32_t input_idx, int32_t input_w,
                                          int32_t input_h, int32_t stride, float x, float y, float &res) {
  float x_floor = floor(x);
  float y_floor = floor(y);
  float x_ref_1 = x - x_floor;
  float y_ref_1 = y - y_floor;
  float x_ref_0 = 1.0f - x_ref_1;
  float y_ref_0 = 1.0f - y_ref_1;
  res = 0.0f;

  int32_t m = static_cast<int32_t>(x_floor);
  int32_t n = static_cast<int32_t>(y_floor);
  if (IsInBounds(m, n, input_h, input_w)) {
    res += x_ref_0 * y_ref_0 * static_cast<float>(input_data[input_idx + m * input_w * stride + n * stride]);
  }

  m = static_cast<int32_t>(x_floor);
  n = static_cast<int32_t>(y_floor + 1);
  if (IsInBounds(m, n, input_h, input_w)) {
    res += x_ref_0 * y_ref_1 * static_cast<float>(input_data[input_idx + m * input_w * stride + n * stride]);
  }

  m = static_cast<int32_t>(x_floor + 1);
  n = static_cast<int32_t>(y_floor);
  if (IsInBounds(m, n, input_h, input_w)) {
    res += x_ref_1 * y_ref_0 * static_cast<float>(input_data[input_idx + m * input_w * stride + n * stride]);
  }

  m = static_cast<int32_t>(x_floor + 1);
  n = static_cast<int32_t>(y_floor + 1);
  if (IsInBounds(m, n, input_h, input_w)) {
    res += x_ref_1 * y_ref_1 * static_cast<float>(input_data[input_idx + m * input_w * stride + n * stride]);
  }
}

template <typename T>
void BilinearInterpolateVector(const T *input_data, int32_t input_idx, int32_t input_w,
                                int32_t input_h, int32_t input_c0, float x, float y, float *res) {
  float x_floor = floor(x);
  float y_floor = floor(y);
  float x_ref_1 = x - x_floor;
  float y_ref_1 = y - y_floor;
  float x_ref_0 = 1.0f - x_ref_1;
  float y_ref_0 = 1.0f - y_ref_1;

  (void)memset_s(res, sizeof(float) * input_c0, 0.0f, sizeof(float) * input_c0);

  int32_t m = static_cast<int32_t>(x_floor);
  int32_t n = static_cast<int32_t>(y_floor);
  if (IsInBounds(m, n, input_h, input_w)) {
    int32_t input_data_spos = input_idx + m * input_w * input_c0 + n * input_c0;
    for (int32_t c0_i = 0; c0_i < input_c0; c0_i++) {
      res[c0_i] += x_ref_0 * y_ref_0 * static_cast<float>(input_data[input_data_spos + c0_i]);
    }
  }

  m = static_cast<int32_t>(x_floor);
  n = static_cast<int32_t>(y_floor + 1);
  if (IsInBounds(m, n, input_h, input_w)) {
    int32_t input_data_spos = input_idx + m * input_w * input_c0 + n * input_c0;
    for (int32_t c0_i = 0; c0_i < input_c0; c0_i++) {
      res[c0_i] += x_ref_0 * y_ref_1 * static_cast<float>(input_data[input_data_spos + c0_i]);
    }
  }

  m = static_cast<int32_t>(x_floor + 1);
  n = static_cast<int32_t>(y_floor);
  if (IsInBounds(m, n, input_h, input_w)) {
    int32_t input_data_spos = input_idx + m * input_w * input_c0 + n * input_c0;
    for (int32_t c0_i = 0; c0_i < input_c0; c0_i++) {
      res[c0_i] += x_ref_1 * y_ref_0 * static_cast<float>(input_data[input_data_spos + c0_i]);
    }
  }

  m = static_cast<int32_t>(x_floor + 1);
  n = static_cast<int32_t>(y_floor + 1);
  if (IsInBounds(m, n, input_h, input_w)) {
    int32_t input_data_spos = input_idx + m * input_w * input_c0 + n * input_c0;
    for (int32_t c0_i = 0; c0_i < input_c0; c0_i++) {
      res[c0_i] += x_ref_1 * y_ref_1 * static_cast<float>(input_data[input_data_spos + c0_i]);
    }
  }
}

KernelStatus SpatialTransformerCpuKernel::GetInputAndCheckValid(const CpuKernelContext &ctx) {
  KernelStatus status = GetInputTensors(ctx, input_tensor_, input_theta_, output_tensor_);
  if (status != KERNEL_STATUS_OK) {
    return status;
  }

  date_format_ = input_tensor_->GetTensorShape()->GetFormat();
  if (date_format_ == FORMAT_NCHW) {
    status = InitDimsNCHW(input_tensor_, output_tensor_, input_n_, input_c_, input_h_,
                          input_w_, output_h_, output_w_);
  } else if (date_format_ == FORMAT_NC1HWC0) {
    status = InitDimsNC1HWC0(input_tensor_, output_tensor_, input_n_, input_c1_, input_h_,
                              input_w_, input_c0_, input_c_, output_h_, output_w_);
  } else {
    KERNEL_LOG_ERROR("Can't support data format[%d].", static_cast<int>(date_format_));
    return KERNEL_STATUS_PARAM_INVALID;
  }
  if (status != KERNEL_STATUS_OK) {
    return status;
  }

  status = CheckDimsValid(input_n_, input_c_, input_h_, input_w_, output_h_, output_w_);
  if (status != KERNEL_STATUS_OK) {
    return status;
  }

  input_data_type_ = static_cast<DataType>(input_tensor_->GetDataType());
  input_theta_type_ = static_cast<DataType>(input_theta_->GetDataType());
  output_data_type_ = static_cast<DataType>(output_tensor_->GetDataType());

  status = CheckDataType(input_data_type_, output_data_type_);
  if (status != KERNEL_STATUS_OK) {
    return status;
  }

  return GetAttributes(ctx, theta_, theta_valid_, stn_ori_channel_);
}

template <typename T, typename T1>
KernelStatus SpatialTransformerCpuKernel::DoCompute4D() {
  KERNEL_LOG_INFO("Enter SpatialTransformerCpuKernel::DoCompute4D.");
  const T* input_data_ptr = reinterpret_cast<T *>(input_tensor_->GetData());
  const T1* input_theta = reinterpret_cast<T1 *>(input_theta_->GetData());
  T* output_data_ptr = reinterpret_cast<T *>(output_tensor_->GetData());

  float* input_grid = (float *)malloc(sizeof(float) * output_h_ * output_w_ * 2);
  KERNEL_CHECK_NULLPTR(input_grid, KERNEL_STATUS_INNER_ERROR, "Can't malloc input_grid.");

  std::vector<float> theta(kIndex6);
  uint32_t input_theta_idx = 0;
  int32_t output_idx = 0;
  int32_t input_idx = 0;
  float res = 0.0f;

  for (int32_t i = 0; i < input_n_; i++) {
    InitTheta<T1>(theta_, theta_valid_, input_theta, theta, input_theta_idx);
    ComputeInputGrid(input_grid, output_h_, output_w_, input_h_, input_w_, theta);

    for (int32_t j = 0; j < input_c_; j++) {
      uint32_t input_grid_idx = 0;

      for (int32_t k = 0; k < output_h_ * output_w_; k++) {
        float x = input_grid[input_grid_idx];
        float y = input_grid[input_grid_idx + 1];
        BilinearInterpolateSingle(input_data_ptr, input_idx, input_w_, input_h_, x, y, res);
        output_data_ptr[output_idx] = (T)res;
        input_grid_idx += kGridInedxOffset;
        output_idx++;
      }

      input_idx += input_h_ * input_w_;
    }
  }

  free(input_grid);
  input_grid = nullptr;

  return KERNEL_STATUS_OK;
}

template <typename T, typename T1>
KernelStatus SpatialTransformerCpuKernel::DoCompute5D() {
  KERNEL_LOG_INFO("Enter SpatialTransformerCpuKernel::DoCompute5D");
  const T* input_data = reinterpret_cast<T *>(input_tensor_->GetData());
  const T1* input_theta = reinterpret_cast<T1*>(input_theta_->GetData());
  T* output_data_ptr = reinterpret_cast<T*>(output_tensor_->GetData());

  float* input_grid = (float *)malloc(sizeof(float) * output_w_ * output_h_ * 2);
  KERNEL_CHECK_NULLPTR(input_grid, KERNEL_STATUS_INNER_ERROR, "Can't malloc input_grid");

  float *res = (float *)malloc(sizeof(float) * input_c0_);
  if (res == nullptr) {
    KERNEL_LOG_ERROR("Can't malloc res.");
    free(input_grid);
    return KERNEL_STATUS_INNER_ERROR;
  }

  std::vector<float> theta(kIndex6);
  uint32_t input_theta_idx = 0;
  uint32_t input_idx = 0;
  uint32_t output_index = 0;

  for (int32_t i = 0; i < input_n_; i++) {
    InitTheta<T1>(theta_, theta_valid_, input_theta, theta, input_theta_idx);
    ComputeInputGrid(input_grid, output_h_, output_w_, input_h_, input_w_, theta);

    for (int32_t j = 0; j < input_c1_; j++) {
      uint32_t input_grid_idx = 0;

      for (int32_t k = 0; k < output_h_ * output_w_; k++) {
        float x = input_grid[input_grid_idx];
        float y = input_grid[input_grid_idx + 1];
        BilinearInterpolateVector(input_data, input_idx, input_w_, input_h_, input_c0_, x, y, res);

        for (int32_t c0_i = 0; c0_i < input_c0_; c0_i++) {
          output_data_ptr[output_index + c0_i] = (T)res[c0_i];
        }
        input_grid_idx += kGridInedxOffset;
        output_index += input_c0_;
      }

      input_idx += input_h_ * input_w_ * input_c0_;
    }
  }

  free(input_grid);
  input_grid = nullptr;
  free(res);
  res = nullptr;

  return KERNEL_STATUS_OK;
}

template <typename T, typename T1>
KernelStatus SpatialTransformerCpuKernel::DoCompute5D_C1() {
  KERNEL_LOG_INFO("Enter SpatialTransformerCpuKernel::DoCompute5D_C1");
  const T* input_data_ptr = reinterpret_cast<T *>(input_tensor_->GetData());
  const T1* input_theta = reinterpret_cast<T1 *>(input_theta_->GetData());
  T* output_data_ptr = reinterpret_cast<T *>(output_tensor_->GetData());

  float* input_grid = (float *)malloc(sizeof(float) * output_h_ * output_w_ * 2);
  KERNEL_CHECK_NULLPTR(input_grid, KERNEL_STATUS_INNER_ERROR, "Can't malloc input_grid");

  std::vector<float> theta(kIndex6);
  uint32_t input_theta_idx = 0;
  int32_t output_idx = 0;
  int32_t input_idx = 0;
  float res = 0.0f;

  for (int32_t i = 0; i < input_n_; i++) {
    InitTheta<T1>(theta_, theta_valid_, input_theta, theta, input_theta_idx);
    ComputeInputGrid(input_grid, output_h_, output_w_, input_h_, input_w_, theta);

    for (int32_t j = 0; j < input_c1_; j++) {
      uint32_t input_grid_idx = 0;

      for (int32_t k = 0; k < output_h_ * output_w_; k++) {
        float x = input_grid[input_grid_idx];
        float y = input_grid[input_grid_idx + 1];
        BilinearInterpolateSingleWithStride(input_data_ptr, input_idx, input_w_, input_h_, input_c0_, x, y, res);
        output_data_ptr[output_idx] = (T)res;
        input_grid_idx += kGridInedxOffset;
        output_idx += input_c0_;
      }

      input_idx += input_h_ * input_w_ * input_c0_;
    }
  }

  free(input_grid);
  input_grid = nullptr;

  return KERNEL_STATUS_OK;
}

template <typename T>
uint32_t SpatialTransformerCpuKernel::DoCompute(CpuKernelContext &ctx) {
  KERNEL_LOG_INFO("Enter SpatialTransformerCpuKernel::DoCompute");

  switch (input_theta_type_) {
    STN_INNER_COMPUTE_CASE(DT_FLOAT16, Eigen::half, ctx)
    STN_INNER_COMPUTE_CASE(DT_FLOAT, float, ctx)
    STN_INNER_COMPUTE_CASE(DT_INT8, int8_t, ctx)
    STN_INNER_COMPUTE_CASE(DT_INT16, int16_t, ctx)
    STN_INNER_COMPUTE_CASE(DT_INT32, int32_t, ctx)
    STN_INNER_COMPUTE_CASE(DT_INT64, int64_t, ctx)
    STN_INNER_COMPUTE_CASE(DT_UINT8, uint8_t, ctx)
    STN_INNER_COMPUTE_CASE(DT_UINT16, uint16_t, ctx)
    STN_INNER_COMPUTE_CASE(DT_UINT32, uint32_t, ctx)
    STN_INNER_COMPUTE_CASE(DT_UINT64, uint64_t, ctx)
    STN_INNER_COMPUTE_CASE(DT_DOUBLE, double, ctx)
  default:
    KERNEL_LOG_ERROR("SpatialTransformer kernel data type [%s] not support.", DTypeStr(input_data_type_).c_str());
    return static_cast<uint32_t>(KERNEL_STATUS_PARAM_INVALID);
  }

  return static_cast<uint32_t>(KERNEL_STATUS_OK);
}

uint32_t SpatialTransformerCpuKernel::Compute(CpuKernelContext &ctx) {
  uint32_t realInputSize = ctx.GetInputsSize();
  KERNEL_HANDLE_ERROR(NormalCheck(ctx, realInputSize, kOutputNum),
                      "[%s] normal check params failed.", kSpatialTransformer);
  KernelStatus res = GetInputAndCheckValid(ctx);
  KERNEL_CHECK_FALSE((res == KERNEL_STATUS_OK), static_cast<uint32_t>(KERNEL_STATUS_PARAM_INVALID),
      "GetInputAndCheckValid process failed");

  switch (input_data_type_) {
    STN_COMPUTE_CASE(DT_FLOAT16, Eigen::half, ctx)
    STN_COMPUTE_CASE(DT_FLOAT, float, ctx)
    STN_COMPUTE_CASE(DT_INT8, int8_t, ctx)
    STN_COMPUTE_CASE(DT_INT16, int16_t, ctx)
    STN_COMPUTE_CASE(DT_INT32, int32_t, ctx)
    STN_COMPUTE_CASE(DT_INT64, int64_t, ctx)
    STN_COMPUTE_CASE(DT_UINT8, uint8_t, ctx)
    STN_COMPUTE_CASE(DT_UINT16, uint16_t, ctx)
    STN_COMPUTE_CASE(DT_UINT32, uint32_t, ctx)
    STN_COMPUTE_CASE(DT_UINT64, uint64_t, ctx)
    STN_COMPUTE_CASE(DT_DOUBLE, double, ctx)
  default:
    KERNEL_LOG_ERROR("SpatialTransformer kernel data type [%s] not support.", DTypeStr(input_data_type_).c_str());
    return static_cast<uint32_t>(KERNEL_STATUS_PARAM_INVALID);
  }

  return static_cast<uint32_t>(KERNEL_STATUS_OK);
}

REGISTER_CPU_KERNEL(kSpatialTransformer, SpatialTransformerCpuKernel);
}  // namespace aicpu
