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

#include "adaptive_avg_pool_2d_assist_matrix_aicpu.h"

using namespace std;

namespace {
const uint32_t kOutputNum = 3;
const uint32_t kInputNum = 1;
const int64_t LENS_TWO = 2;
const char *const ASSIST_MATRIX = "AdaptiveAvgPool2dAssistMatrix";
}  // namespace

namespace aicpu {
// 计算索引矩阵
int64_t AssistMatrixCpuKernel::StartIndex(int64_t a, int64_t b, int64_t c) const {
  return static_cast<int64_t>(std::floor(static_cast<float>(a * c) / b));
}

int64_t AssistMatrixCpuKernel::EndIndex(int64_t a, int64_t b, int64_t c) const {
  return static_cast<int64_t>(std::ceil(static_cast<float>((a + 1) * c) / b));
}

// 获取切分方案
uint32_t AssistMatrixCpuKernel::KernelSegment(int64_t i_size, int64_t o_size,
                                              vector<int64_t> &start_list,
                                              vector<int64_t> &k_list) {
  for (int64_t i = 0; i < o_size; i++) {
    int64_t istart = StartIndex(i, o_size, i_size);
    int64_t iend = EndIndex(i, o_size, i_size);
    start_list[i] = istart;
    k_list[i] = iend - istart;
    if (k_list[i] == 0) {
      KERNEL_LOG_ERROR("Failed to get KernelSegment: ZeroDivisionError.");
      return KERNEL_STATUS_INNER_ERROR;
    }
  }
  return KERNEL_STATUS_OK;
}

// 生成左辅助矩阵
uint32_t AssistMatrixCpuKernel::ProcessLeftMatrix(int64_t i_size_h, int64_t o_size_h,
                                                  const vector<int64_t> &h_start_list,
                                                  const vector<int64_t> &h_list,
                                                  Tensor *left_tensor) {
  auto left_matrix = reinterpret_cast<float *>(left_tensor->GetData());
  auto ret_mem = memset_s(left_matrix, sizeof(DT_FLOAT) * i_size_h * o_size_h,
                          0, sizeof(DT_FLOAT) * i_size_h * o_size_h);
  if (ret_mem != 0) {
    KERNEL_LOG_ERROR("memset dstData failed, ret is [%d]", ret_mem);
    return KERNEL_STATUS_INNER_ERROR;
  }
  for (int64_t i = 0; i < o_size_h; i++) {
    int64_t row = i * i_size_h;
    int64_t iend = h_start_list[i] + h_list[i];
    for (int64_t j = h_start_list[i]; j < iend && j < i_size_h; j++) {
      left_matrix[row + j] = 1.0;
    }
  }
  return KERNEL_STATUS_OK;
}

// 生成右辅助矩阵
uint32_t AssistMatrixCpuKernel::ProcessRightMatrix(int64_t i_size_w, int64_t o_size_w,
                                                   const vector<int64_t> &w_start_list,
                                                   const vector<int64_t> &w_list,
                                                   Tensor *right_tensor) {
  auto right_matrix = reinterpret_cast<float *>(right_tensor->GetData());
  auto ret_mem = memset_s(right_matrix, sizeof(DT_FLOAT) * i_size_w * o_size_w,
                          0, sizeof(DT_FLOAT) * i_size_w * o_size_w);
  if (ret_mem != 0) {
    KERNEL_LOG_ERROR("memset dstData failed, ret is [%d]", ret_mem);
    return KERNEL_STATUS_INNER_ERROR;
  }
  for (int64_t i = 0; i < o_size_w; i++) {
    int64_t iend = w_start_list[i] + w_list[i];
    for (int64_t j = w_start_list[i]; j < iend && j < i_size_w; j++) {
      right_matrix[j * o_size_w + i] = 1.0;
    }
  }
  return KERNEL_STATUS_OK;
}

// 生成乘法辅助矩阵
uint32_t AssistMatrixCpuKernel::ProcessWeightMatrix(const vector<int64_t> &h_start_list,
                                                    const vector<int64_t> &h_list,
                                                    const vector<int64_t> &w_start_list,
                                                    const vector<int64_t> &w_list,
                                                    Tensor *weight_tensor) {
  auto weight_matrix = reinterpret_cast<float *>(weight_tensor->GetData());
  int64_t oh = h_start_list.size();
  int64_t ow = w_start_list.size();
  auto ret_mem = memset_s(weight_matrix, sizeof(DT_FLOAT) * oh * ow,
                          0, sizeof(DT_FLOAT) * oh * ow);
  if (ret_mem != 0) {
    KERNEL_LOG_ERROR("memset dstData failed, ret is [%d]", ret_mem);
    return KERNEL_STATUS_INNER_ERROR;
  }
  for (int64_t i = 0; i < oh; i++) {
    int64_t row = i * ow;
    for (int64_t j = 0; j < ow; j++) {
      weight_matrix[row + j] = 1.0 / static_cast<float>(h_list[i] * w_list[j]);
    }
  }
  return KERNEL_STATUS_OK;
}

uint32_t AssistMatrixCpuKernel::DoCompute(CpuKernelContext &ctx) {
  // 创建输入输出对象
  Tensor *input_tensor = ctx.Input(0);
  AttrValue *attr_ptr = ctx.GetAttr("output_size");
  Tensor *output0_tensor = ctx.Output(0);
  Tensor *output1_tensor = ctx.Output(1);
  Tensor *output2_tensor = ctx.Output(2);

  // 获取输入及属性
  auto *input = reinterpret_cast<int64_t *>(input_tensor->GetData());
  std::vector<int64_t> attr = attr_ptr->GetListInt();

  // 校验输入及属性
  std::vector<int64_t> input_dims = input_tensor->GetTensorShape()->GetDimSizes();
  int64_t input_size = input_dims.back();
  if (input_size < LENS_TWO || attr.size() != LENS_TWO) {
    KERNEL_LOG_ERROR("Invalid input size or attribute size.");
    return KERNEL_STATUS_INNER_ERROR;
  }

  // 获取具体shape
  int64_t i_size_h = input[input_size - 2];
  int64_t i_size_w = input[input_size - 1];
  int64_t o_size_h = attr[0];
  int64_t o_size_w = attr[1];

  // 校验attr值是否为零
  if (o_size_h == 0 || o_size_w == 0) {
    KERNEL_LOG_ERROR("Invalid attribute value.");
    return KERNEL_STATUS_INNER_ERROR;
  }

  // 获取切分方案
  vector<int64_t> h_start_list(o_size_h);
  vector<int64_t> h_list(o_size_h);
  vector<int64_t> w_start_list(o_size_w);
  vector<int64_t> w_list(o_size_w);
  if (KernelSegment(i_size_h, o_size_h, h_start_list, h_list) != KERNEL_STATUS_OK ||
      KernelSegment(i_size_w, o_size_w, w_start_list, w_list) != KERNEL_STATUS_OK) {
    KERNEL_LOG_ERROR("Failed to get KernelSegment.");
    return KERNEL_STATUS_INNER_ERROR;
  }

  // 生成左、右辅助矩阵、乘法辅助矩阵
  if (ProcessLeftMatrix(i_size_h, o_size_h, h_start_list, h_list, output0_tensor) != KERNEL_STATUS_OK) {
    KERNEL_LOG_ERROR("Failed to get ProcessLeftMatrix.");
    return KERNEL_STATUS_INNER_ERROR;
  }
  if (ProcessRightMatrix(i_size_w, o_size_w, w_start_list, w_list, output1_tensor) != KERNEL_STATUS_OK) {
    KERNEL_LOG_ERROR("Failed to get ProcessRightMatrix.");
    return KERNEL_STATUS_INNER_ERROR;
  }
  if (ProcessWeightMatrix(h_start_list, h_list, w_start_list, w_list, output2_tensor) != KERNEL_STATUS_OK) {
    KERNEL_LOG_ERROR("Failed to get ProcessWeightMatrix.");
    return KERNEL_STATUS_INNER_ERROR;
  }

  return KERNEL_STATUS_OK;
}

uint32_t AssistMatrixCpuKernel::Compute(CpuKernelContext &ctx) {
  KERNEL_LOG_INFO("AssistMatrixCpuKernel start.");
  const std::vector<std::string> attr_names = {"output_size"};
  KERNEL_HANDLE_ERROR(NormalCheck(ctx, kInputNum, kOutputNum, attr_names),
                      "[%s] Failed to check input and output.", ASSIST_MATRIX);
  if (DoCompute(ctx) != KERNEL_STATUS_OK) {
    KERNEL_LOG_ERROR("Failed to compute AssistMatrixCpuKernel.");
    return KERNEL_STATUS_INNER_ERROR;
  }
  return KERNEL_STATUS_OK;
}

REGISTER_CPU_KERNEL(ASSIST_MATRIX, AssistMatrixCpuKernel);
}  // namespace aicpu