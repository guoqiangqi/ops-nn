#include "gtest/gtest.h"
#ifndef private
#define private public
#define protected public
#endif
#include "cpu_kernel_utils.h"
#include "node_def_builder.h"
#include "aicpu_test_utils.h"
#include "aicpu_read_file.h"
#include "unsupported/Eigen/CXX11/Tensor"
#include "cpu_types.h"
#undef private
#undef protected

using namespace std;
using namespace aicpu;

class TEST_ELU_UT : public testing::Test {};

template <typename T>
void EluKernelTf(vector<string> data_files, DataType data_type,
                  vector<vector<int64_t>>& shapes) {
    // read data from file for input
  string data_path = ktestcaseFilePath + data_files[0];
  uint64_t input_size = CalTotalElements(shapes, 0);
  T *input = new T[input_size];
  bool status = ReadFile(data_path, input, input_size);
  EXPECT_EQ(status, true);

  uint64_t output_size = CalTotalElements(shapes, 0);
  T* output = new T[output_size];

  auto node_def = CpuKernelUtils::CpuKernelUtils::CreateNodeDef();
  NodeDefBuilder(node_def.get(), "Elu", "Elu")
    .Input({"x", data_type, shapes[0], input})
    .Output({"y", data_type, shapes[0], output})
    .Attr("alpha", 1.0)
    .Attr("scale", 1.0)
    .Attr("input_scale", 1.0);

  RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);

  // read data from file for expect ouput
  auto data_path1 = ktestcaseFilePath + data_files[1];
  T* output_exp = new T[output_size];
  status = ReadFile(data_path1, output_exp, output_size);
  EXPECT_EQ(status, true);
  bool compare = CompareResult(output, output_exp, output_size);
  EXPECT_EQ(compare, true);
  delete[] input;
  delete[] output;
  delete[] output_exp;
}

template <typename T>
void EluKernelPytorch(vector<string> data_files, DataType data_type,
                      vector<vector<int64_t>>& shapes) {
  string data_path = ktestcaseFilePath + data_files[0];
  uint64_t input_size = CalTotalElements(shapes, 0);
  T *input = new T[input_size];
  bool status = ReadFile(data_path, input, input_size);
  EXPECT_EQ(status, true);

  uint64_t output_size = CalTotalElements(shapes, 0);
  T* output = new T[output_size];

  auto node_def = CpuKernelUtils::CpuKernelUtils::CreateNodeDef();
  NodeDefBuilder(node_def.get(), "Elu", "Elu")
    .Input({"x", data_type, shapes[0], input})
    .Output({"y", data_type, shapes[0], output})
    .Attr("alpha", 0.2)
    .Attr("scale", 1.0)
    .Attr("input_scale", 1.0);

  RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);

  // read data from file for expect ouput
  auto data_path1 = ktestcaseFilePath + data_files[1];
  T* output_exp = new T[output_size];
  status = ReadFile(data_path1, output_exp, output_size);
  EXPECT_EQ(status, true);
  bool compare = CompareResult(output, output_exp, output_size);
  EXPECT_EQ(compare, true);
  delete[] input;
  delete[] output;
  delete[] output_exp;
}

TEST_F(TEST_ELU_UT, TestElu_double_comparewith_pytorch) {
  vector<string> files{
      "elu/data/input_float64.txt",
      "elu/data/torch_output_float64.txt"};
  vector<vector<int64_t>> shapes{{2, 3}};
  EluKernelPytorch<double>(files, DT_DOUBLE, shapes);
}

TEST_F(TEST_ELU_UT, TestElu_float32_comparewith_pytorch) {
  vector<string> files{
      "elu/data/input_float32.txt",
      "elu/data/torch_output_float32.txt"};
  vector<vector<int64_t>> shapes{{2, 3}};
  EluKernelPytorch<float>(files, DT_FLOAT, shapes);
}

TEST_F(TEST_ELU_UT, TestElu_float16_comparewith_tf) {
  vector<string> files{
      "elu/data/input_float16.txt",
      "elu/data/tf_output_float16.txt"};
  vector<vector<int64_t>> shapes{{90, 1024}};
  EluKernelTf<Eigen::half>(files, DT_FLOAT16, shapes);
}

TEST_F(TEST_ELU_UT, TestElu_attr_not_default_with_bf16) {
  Eigen::bfloat16 input[2] = {Eigen::bfloat16(-2), Eigen::bfloat16(1)};
  Eigen::bfloat16 output[2];
  vector<int64_t> shape = {2};

  auto node_def = CpuKernelUtils::CpuKernelUtils::CreateNodeDef();
  NodeDefBuilder(node_def.get(), "Elu", "Elu")
    .Input({"x", DT_BFLOAT16, shape, input})
    .Output({"y", DT_BFLOAT16, shape, output})
    .Attr("alpha", 0.1)
    .Attr("scale", 0.2)
    .Attr("input_scale", 0.3);

  RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);
}

TEST_F(TEST_ELU_UT, TestElu_empty_tensor) {
  double input[2] = {-2, -1};
  double output[2];
  vector<int64_t> shape = {0};

  auto node_def = CpuKernelUtils::CpuKernelUtils::CreateNodeDef();
  NodeDefBuilder(node_def.get(), "Elu", "Elu")
    .Input({"x", DT_DOUBLE, shape, input})
    .Output({"y", DT_DOUBLE, shape, output})
    .Attr("alpha", 0.1)
    .Attr("scale", 0.2)
    .Attr("input_scale", 0.3);

  RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);
}

TEST_F(TEST_ELU_UT, TestElu_not_support_int8) {
  int8_t input[2] = {-2, 1};
  int8_t output[2] = {0};
  vector<int64_t> shape = {2};

  auto node_def = CpuKernelUtils::CpuKernelUtils::CreateNodeDef();
  NodeDefBuilder(node_def.get(), "Elu", "Elu")
    .Input({"x", DT_INT8, shape, input})
    .Output({"y", DT_INT8, shape, output})
    .Attr("alpha", 0.1)
    .Attr("scale", 0.2)
    .Attr("input_scale", 0.3);

  RUN_KERNEL(node_def, HOST, KERNEL_STATUS_PARAM_INVALID);
}