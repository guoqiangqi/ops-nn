#include "gtest/gtest.h"
#ifndef private
#define private public
#define protected public
#endif
#include "aicpu_test_utils.h"
#include "cpu_kernel_utils.h"
#include "node_def_builder.h"
#undef private
#undef protected
#include "Eigen/Core"

using namespace std;
using namespace aicpu;

class ASSIST_MATRIX_UT : public testing::Test {};

// 5x5 -> 3x3
TEST_F(ASSIST_MATRIX_UT, assist_matrix_nbatch_success_0) {
  constexpr int N = 1;
  constexpr int C = 1;
  constexpr int H_IN = 5;
  constexpr int W_IN = 5;
  constexpr int H_OUT = 3;
  constexpr int W_OUT = 3;
  constexpr int LEFT_MATRIX_SHAPE = H_OUT * H_IN;
  constexpr int RIGHT_MATRIX_SHAPE = W_IN * W_OUT;
  constexpr int WEIGHT_MATRIX_SHAPE = H_OUT * W_OUT;
  int64_t input_size[4] = {N, C, H_IN, W_IN};
  vector<int64_t> output_size{H_OUT, W_OUT};
  float left_matrix[LEFT_MATRIX_SHAPE] = {0};
  float right_matrix[RIGHT_MATRIX_SHAPE] = {0};
  float weight_matrix[WEIGHT_MATRIX_SHAPE] = {0};

  float expect_left_matrix[LEFT_MATRIX_SHAPE] = {1,1,0,0,0,0,1,1,1,0,0,0,0,1,1};
  float expect_right_matrix[RIGHT_MATRIX_SHAPE] = {1,0,0,1,1,0,0,1,0,0,1,1,0,0,1};
  float expect_weight_matrix[WEIGHT_MATRIX_SHAPE] = {0.25,0.16666667,0.25,0.16666667,0.11111111,0.16666667,0.25,0.16666667,0.25};

  auto nodeDef = CpuKernelUtils::CpuKernelUtils::CreateNodeDef();
  NodeDefBuilder(nodeDef.get(), "AdaptiveAvgPool2dAssistMatrix", "AdaptiveAvgPool2dAssistMatrix")
    .Input({"input_size", DT_INT64, {4}, (void *)input_size})
    .Output({"left_matrix", DT_FLOAT, {H_OUT, H_IN}, (void *)left_matrix})
    .Output({"right_matrix", DT_FLOAT, {W_IN, W_OUT}, (void *)right_matrix})
    .Output({"weight_matrix", DT_FLOAT, {H_OUT, W_OUT}, (void *)weight_matrix})
    .Attr("output_size", output_size);
       
  RUN_KERNEL(nodeDef, HOST, KERNEL_STATUS_OK);
  for (int i = 0; i < LEFT_MATRIX_SHAPE; i++) {
    EXPECT_NEAR(left_matrix[i], expect_left_matrix[i], 0.001);
  }
  for (int i = 0; i < RIGHT_MATRIX_SHAPE; i++) {
    EXPECT_NEAR(right_matrix[i], expect_right_matrix[i], 0.001);
  }
  for (int i = 0; i < WEIGHT_MATRIX_SHAPE; i++) {
    EXPECT_NEAR(weight_matrix[i], expect_weight_matrix[i], 0.001);
  }
}

// 4x5 -> 3x4
TEST_F(ASSIST_MATRIX_UT, assist_matrix_nbatch_success_1) {
  constexpr int N = 1;
  constexpr int C = 2;
  constexpr int H_IN = 4;
  constexpr int W_IN = 5;
  constexpr int H_OUT = 3;
  constexpr int W_OUT = 4;
  constexpr int LEFT_MATRIX_SHAPE = H_OUT * H_IN;
  constexpr int RIGHT_MATRIX_SHAPE = W_IN * W_OUT;
  constexpr int WEIGHT_MATRIX_SHAPE = H_OUT * W_OUT;
  int64_t input_size[4] = {N, C, H_IN, W_IN};
  vector<int64_t> output_size{H_OUT, W_OUT};
  float left_matrix[LEFT_MATRIX_SHAPE] = {0};
  float right_matrix[RIGHT_MATRIX_SHAPE] = {0};
  float weight_matrix[WEIGHT_MATRIX_SHAPE] = {0};

  float expect_left_matrix[LEFT_MATRIX_SHAPE] = {1,1,0,0,0,1,1,0,0,0,1,1};
  float expect_right_matrix[RIGHT_MATRIX_SHAPE] = {1,0,0,0,1,1,0,0,0,1,1,0,0,0,1,1,0,0,0,1};
  float expect_weight_matrix[WEIGHT_MATRIX_SHAPE] = {0.25,0.25,0.25,0.25,0.25,0.25,0.25,0.25,0.25,0.25,0.25,0.25};

  auto nodeDef = CpuKernelUtils::CpuKernelUtils::CreateNodeDef();
  NodeDefBuilder(nodeDef.get(), "AdaptiveAvgPool2dAssistMatrix", "AdaptiveAvgPool2dAssistMatrix")
    .Input({"input_size", DT_INT64, {4}, (void *)input_size})
    .Output({"left_matrix", DT_FLOAT, {H_OUT, H_IN}, (void *)left_matrix})
    .Output({"right_matrix", DT_FLOAT, {W_IN, W_OUT}, (void *)right_matrix})
    .Output({"weight_matrix", DT_FLOAT, {H_OUT, W_OUT}, (void *)weight_matrix})
    .Attr("output_size", output_size);
       
  RUN_KERNEL(nodeDef, HOST, KERNEL_STATUS_OK);
  for (int i = 0; i < LEFT_MATRIX_SHAPE; i++) {
    EXPECT_NEAR(left_matrix[i], expect_left_matrix[i], 0.001);
  }
  for (int i = 0; i < RIGHT_MATRIX_SHAPE; i++) {
    EXPECT_NEAR(right_matrix[i], expect_right_matrix[i], 0.001);
  }
  for (int i = 0; i < WEIGHT_MATRIX_SHAPE; i++) {
    EXPECT_NEAR(weight_matrix[i], expect_weight_matrix[i], 0.001);
  }
}