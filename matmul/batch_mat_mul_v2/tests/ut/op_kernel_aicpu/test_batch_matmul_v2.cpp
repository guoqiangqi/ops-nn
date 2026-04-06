/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See the License in the root of the software repository for the full text of the License.
 */
#include <gtest/gtest.h>
#ifndef private
#define private public
#define protected public
#endif
#include "utils/aicpu_test_utils.h"
#include "cpu_kernel_utils.h"
#include "node_def_builder.h"
#undef private
#undef protected
#include "Eigen/Core"

using namespace std;
using namespace aicpu;

class TEST_BATCH_MAT_MUL_V2_UT : public testing::Test {};

#define CREATE_NODEDEF(shapes, data_types, datas)                  \
  auto node_def = CpuKernelUtils::CpuKernelUtils::CreateNodeDef(); \
  NodeDefBuilder(node_def.get(), "BatchMatMulV2", "BatchMatMulV2")                 \
      .Input({"x1", data_types[0], shapes[0], datas[0]})            \
      .Input({"x2", data_types[1], shapes[1], datas[1]})            \
      .Output({"y", data_types[2], shapes[2], datas[2]})           \

#define CREATE_NODEDEF_WITH_BIAS(shapes, data_types, datas)                  \
  auto node_def = CpuKernelUtils::CpuKernelUtils::CreateNodeDef(); \
  NodeDefBuilder(node_def.get(), "BatchMatMulV2", "BatchMatMulV2")                 \
      .Input({"x1", data_types[0], shapes[0], datas[0]})            \
      .Input({"x2", data_types[1], shapes[1], datas[1]})            \
      .Input({"bias", data_types[2], shapes[3], datas[3]})            \
      .Output({"y", data_types[3], shapes[2], datas[2]})           \

#define ADD_CASE(case_name, base_type, aicpu_type, shape, data_num, input_data, expect_out)\
  TEST_F(TEST_BATCH_MAT_MUL_V2_UT, TestBatchMatMulV2_##case_name) {                               \
    vector<DataType> data_types = {aicpu_type, aicpu_type, aicpu_type};                      \
    base_type input1[data_num[0]];                                             \
    base_type input2[data_num[1]];                                             \
    base_type output[data_num[2]];                                             \
    memcpy(input1, input_data[0].data(), data_num[0] * sizeof(base_type));            \
    memcpy(input2, input_data[1].data(), data_num[1] * sizeof(base_type));            \
    vector<void *> datas = {(void *)input1, (void *)input2, (void *)output};                    \
    CREATE_NODEDEF(shape, data_types, datas);                                  \
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);                              \
    bool res = CompareResult<base_type>(output, expect_out.data(), data_num[2]);        \
    EXPECT_EQ(res, true);                                                      \
  }

#define ADD_CASE_WITH_BIAS(case_name, base_type, aicpu_type, shapes,          \
                             input_data, expect_out)                            \
  TEST_F(TEST_BATCH_MAT_MUL_V2_UT, TestBatchMatMulV2_WITH_BIAS_##case_name) {                    \
    vector<DataType> data_types = {aicpu_type, aicpu_type, aicpu_type, aicpu_type};                      \
    base_type input1[input_data[0].size()];                                             \
    base_type input2[input_data[1].size()];                                             \
    base_type bias[input_data[2].size()];                                             \
    base_type output[expect_out.size()];                                             \
    memcpy(input1, input_data[0].data(), input_data[0].size() * sizeof(base_type));            \
    memcpy(input2, input_data[1].data(), input_data[1].size() * sizeof(base_type));            \
    memcpy(bias, input_data[2].data(), input_data[2].size() * sizeof(base_type));            \
    vector<void *> datas = {(void *)input1, (void *)input2, (void *)output, (void *)bias};             \
    CREATE_NODEDEF_WITH_BIAS(shapes, data_types, datas);                                 \
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);                              \
    bool res = CompareResult<base_type>(output, expect_out.data(), expect_out.size());        \
    EXPECT_EQ(res, true);                                                      \
  }

TEST_F(TEST_BATCH_MAT_MUL_V2_UT, FLOAT_SUCC) {
  vector<DataType> data_types = {DT_FLOAT, DT_FLOAT, DT_FLOAT};
  vector<vector<int64_t>> shapes = {{4, 8, 512}, {4, 512, 512}, {4, 8, 512}};
  vector<int64_t> data_nums = {4 * 8 * 512, 4 * 512 * 512, 4 * 8 * 512};
  float* input1 = new float[data_nums[0]];
  float* input2 = new float[data_nums[1]];
  float* output = new float[data_nums[2]];
  for (int i = 0; i < data_nums[0]; i++) {
    input1[i] = 1.0f;
  }
  for (int i = 0; i < data_nums[1]; i++) {
    input2[i] = 1.0f;
  }
  vector<void *> datas = {(void *)input1, (void *)input2, (void *)output};
  CREATE_NODEDEF(shapes, data_types, datas);
  RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);
  delete[] input1;
  delete[] input2;
  delete[] output;
}

TEST_F(TEST_BATCH_MAT_MUL_V2_UT, FLOAT16_SUCC) {
  vector<DataType> data_types = {DT_FLOAT16, DT_FLOAT16, DT_FLOAT16};
  vector<vector<int64_t>> shapes = {{2, 4, 8}, {2, 8, 16}, {2, 4, 16}};
  vector<int64_t> data_nums = {2 * 4 * 8, 2 * 8 * 16, 2 * 4 * 16};
  Eigen::half* input1 = new Eigen::half[data_nums[0]];
  Eigen::half* input2 = new Eigen::half[data_nums[1]];
  Eigen::half* output = new Eigen::half[data_nums[2]];
  for (int i = 0; i < data_nums[0]; i++) {
    input1[i] = Eigen::half(1.0f);
  }
  for (int i = 0; i < data_nums[1]; i++) {
    input2[i] = Eigen::half(1.0f);
  }
  vector<void *> datas = {(void *)input1, (void *)input2, (void *)output};
  CREATE_NODEDEF(shapes, data_types, datas);
  RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);
  delete[] input1;
  delete[] input2;
  delete[] output;
}

TEST_F(TEST_BATCH_MAT_MUL_V2_UT, INT32_SUCC) {
  vector<DataType> data_types = {DT_INT32, DT_INT32, DT_INT32};
  vector<vector<int64_t>> shapes = {{2, 3, 5}, {2, 5, 7}, {2, 3, 7}};
  vector<int64_t> data_nums = {2 * 3 * 5, 2 * 5 * 7, 2 * 3 * 7};
  int32_t* input1 = new int32_t[data_nums[0]];
  int32_t* input2 = new int32_t[data_nums[1]];
  int32_t* output = new int32_t[data_nums[2]];
  for (int i = 0; i < data_nums[0]; i++) {
    input1[i] = 1;
  }
  for (int i = 0; i < data_nums[1]; i++) {
    input2[i] = 1;
  }
  vector<void *> datas = {(void *)input1, (void *)input2, (void *)output};
  CREATE_NODEDEF(shapes, data_types, datas);
  RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);
  delete[] input1;
  delete[] input2;
  delete[] output;
}

TEST_F(TEST_BATCH_MAT_MUL_V2_UT, INT8_SUCC) {
  vector<DataType> data_types = {DT_INT8, DT_INT8, DT_INT8};
  vector<vector<int64_t>> shapes = {{2, 2, 3}, {2, 3, 4}, {2, 2, 4}};
  vector<int64_t> data_nums = {2 * 2 * 3, 2 * 3 * 4, 2 * 2 * 4};
  int8_t* input1 = new int8_t[data_nums[0]];
  int8_t* input2 = new int8_t[data_nums[1]];
  int8_t* output = new int8_t[data_nums[2]];
  for (int i = 0; i < data_nums[0]; i++) {
    input1[i] = 1;
  }
  for (int i = 0; i < data_nums[1]; i++) {
    input2[i] = 1;
  }
  vector<void *> datas = {(void *)input1, (void *)input2, (void *)output};
  CREATE_NODEDEF(shapes, data_types, datas);
  RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);
  delete[] input1;
  delete[] input2;
  delete[] output;
}

TEST_F(TEST_BATCH_MAT_MUL_V2_UT, BIAS_SUCC) {
  vector<DataType> data_types = {DT_FLOAT, DT_FLOAT, DT_FLOAT, DT_FLOAT};
  vector<vector<int64_t>> shapes = {{2, 3, 4}, {2, 4, 5}, {2, 3, 5}, {2, 3, 5}};
  vector<int64_t> data_nums = {2 * 3 * 4, 2 * 4 * 5, 2 * 3 * 5, 2 * 3 * 5};
  float* input1 = new float[data_nums[0]];
  float* input2 = new float[data_nums[1]];
  float* bias = new float[data_nums[3]];
  float* output = new float[data_nums[2]];
  for (int i = 0; i < data_nums[0]; i++) {
    input1[i] = 1.0f;
  }
  for (int i = 0; i < data_nums[1]; i++) {
    input2[i] = 1.0f;
  }
  for (int i = 0; i < data_nums[3]; i++) {
    bias[i] = 2.0f;
  }
  vector<void *> datas = {(void *)input1, (void *)input2, (void *)output, (void *)bias};
  CREATE_NODEDEF_WITH_BIAS(shapes, data_types, datas);
  RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);
  delete[] input1;
  delete[] input2;
  delete[] bias;
  delete[] output;
}

TEST_F(TEST_BATCH_MAT_MUL_V2_UT, ADJ_X1_TRUE_SUCC) {
  vector<DataType> data_types = {DT_FLOAT, DT_FLOAT, DT_FLOAT};
  vector<vector<int64_t>> shapes = {{2, 512, 8}, {2, 512, 512}, {2, 8, 512}};
  vector<int64_t> data_nums = {2 * 512 * 8, 2 * 512 * 512, 2 * 8 * 512};
  float* input1 = new float[data_nums[0]];
  float* input2 = new float[data_nums[1]];
  float* output = new float[data_nums[2]];
  for (int i = 0; i < data_nums[0]; i++) {
    input1[i] = 1.0f;
  }
  for (int i = 0; i < data_nums[1]; i++) {
    input2[i] = 1.0f;
  }
  vector<void *> datas = {(void *)input1, (void *)input2, (void *)output};
  auto node_def = CpuKernelUtils::CpuKernelUtils::CreateNodeDef();
  NodeDefBuilder(node_def.get(), "BatchMatMulV2", "BatchMatMulV2")
      .Input({"x1", data_types[0], shapes[0], datas[0]})
      .Input({"x2", data_types[1], shapes[1], datas[1]})
      .Output({"y", data_types[2], shapes[2], datas[2]})
      .Attr("adj_x1", true)
      .Attr("adj_x2", false)
      .Attr("offset_x", 0);
  RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);
  delete[] input1;
  delete[] input2;
  delete[] output;
}

TEST_F(TEST_BATCH_MAT_MUL_V2_UT, ADJ_X2_TRUE_SUCC) {
  vector<DataType> data_types = {DT_FLOAT, DT_FLOAT, DT_FLOAT};
  vector<vector<int64_t>> shapes = {{2, 8, 512}, {2, 512, 8}, {2, 8, 512}};
  vector<int64_t> data_nums = {2 * 8 * 512, 2 * 512 * 8, 2 * 8 * 512};
  float* input1 = new float[data_nums[0]];
  float* input2 = new float[data_nums[1]];
  float* output = new float[data_nums[2]];
  for (int i = 0; i < data_nums[0]; i++) {
    input1[i] = 1.0f;
  }
  for (int i = 0; i < data_nums[1]; i++) {
    input2[i] = 1.0f;
  }
  vector<void *> datas = {(void *)input1, (void *)input2, (void *)output};
  auto node_def = CpuKernelUtils::CpuKernelUtils::CreateNodeDef();
  NodeDefBuilder( node_def.get(), "BatchMatMulV2", "BatchMatMulV2")
      .Input({"x1", data_types[0], shapes[0], datas[0]})
      .Input({"x2", data_types[1], shapes[1], datas[1]})
      .Output({"y", data_types[2], shapes[2], datas[2]})
      .Attr("adj_x1", false)
      .Attr("adj_x2", true)
      .Attr("offset_x", 0);
  RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);
  delete[] input1;
  delete[] input2;
  delete[] output;
}

TEST_F(TESTTEST_BATCH_MAT_MUL_V2_UT, EMPTY_TENSOR) {
  vector<DataType> data_types = {DT_FLOAT, DT_FLOAT, DT_FLOAT};
  vector<vector<int64_t>> shapes = {{0, 1, 512}, {0, 512, 1}, {0, 1, 1}};
  float* input1 = nullptr;
  float* input2 = nullptr;
  float* output = nullptr;
  vector<void *> datas = {(void *)input1, (void *)input2, (void *)output};
  CREATE_NODEDEF(shapes, data_types, datas);
  RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);
}

TEST_F(TEST_BATCH_MAT_MUL_V2_UT, TYPE_ERROR) {
  vector<DataType> data_types = {DT_DOUBLE, DT_DOUBLE, DT_DOUBLE};
  vector<vector<int64_t>> shapes = {{1, 1}, {1, 1}, {1, 1}};
  double input1[] = {2.0L};
  double input2[] = {2.0L};
  double output[] = {2.0L};
  vector<void *> datas = {(void *)input1, (void *)input2, (void *)output};
  CREATE_NODEDEF(shapes, data_types, datas);
  RUN_KERNEL(node_def, HOST, KERNEL_STATUS_PARAM_INVALID);
}

TEST_F(TEST_BATCH_MAT_MUL_V2_UT, OFFSET_X_ERROR) {
  vector<DataType> data_types = {DT_FLOAT, DT_FLOAT, DT_FLOAT};
  vector<vector<int64_t>> shapes = {{1, 1}, {1, 1}, {1, 1}};
  float input1[] = {1.0f};
  float input2[] = {1.0f};
  float output[] = {1.0f};
  vector<void *> datas = {(void *)input1, (void *)input2, (void *)output};
  auto node_def = CpuKernelUtils::CpuKernelUtils::CreateNodeDef();
  NodeDefBuilder(node_def.get(), "BatchMatMulV2", "BatchMatMulV2")
      .Input({"x1", data_types[0], shapes[0], datas[0]})
      .Input({"x2", data_types[1], shapes[1], datas[1]})
      .Output({"y", data_types[2], shapes[2], datas[2]})
      .Attr("adj_x1", false)
      .Attr("adj_x2", false)
      .Attr("offset_x", 1);
  RUN_KERNEL(node_def, HOST, KERNEL_STATUS_PARAM_INVALID);
}

TEST_F(TEST_BATCH_MAT_MUL_V2_UT, SHAPE_ERROR) {
  vector<DataType> data_types = {DT_FLOAT, DT_FLOAT, DT_FLOAT};
  vector<vector<int64_t>> shapes = {{1}, {1}, {1}};
  float input1[] = {1.0f};
  float input2[] = {1.0f};
  float output[] = {1.0f};
  vector<void *> datas = {(void *)input1, (void *)input2, (void *)output};
  CREATE_NODEDEF(shapes, data_types, datas);
  RUN_KERNEL(node_def, HOST, KERNEL_STATUS_PARAM_INVALID);
}