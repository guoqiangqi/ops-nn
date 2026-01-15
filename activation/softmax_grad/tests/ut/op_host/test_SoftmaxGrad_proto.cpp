#include <gtest/gtest.h>
#include <vector>
#include "op_proto_test_util.h"
#include "nn_norm_ops.h"
#include "common/utils/ut_op_common.h"
#include "graph/compute_graph.h"
#include "graph/graph.h"
#include "graph/utils/graph_utils.h"
#include "graph/utils/op_desc_utils.h"
#include "array_ops.h"
#include "util/util.h"
#include "graph_dsl/graph_dsl.h"

class SoftmaxGradTest : public testing::Test {
protected:
    static void SetUpTestCase() {
        std::cout << "SoftmaxGradTest Proto Test SetUp" << std::endl;
    }

    static void TearDownTestCase() {
        std::cout << "SoftmaxGradTest Proto Test TearDown" << std::endl;
    }
};

TEST_F(SoftmaxGradTest, softmax_grad_tsest_1) {
    ge::op::SoftmaxGrad softmax_grad_op;
    ge::TensorDesc tensor_x_desc;
    ge::Shape x_shape({16, 16});
    tensor_x_desc.SetDataType(ge::DT_FLOAT16);
    tensor_x_desc.SetShape(x_shape);
    tensor_x_desc.SetOriginShape(x_shape);
    tensor_x_desc.SetFormat(ge::FORMAT_ND);
    // update attr
    softmax_grad_op.SetAttr("axes", {-1});
    // update input
    softmax_grad_op.UpdateInputDesc("softmax", tensor_x_desc);
    softmax_grad_op.UpdateInputDesc("grad_softmax", tensor_x_desc);
    // infer
    auto ret = softmax_grad_op.InferShapeAndType();
    EXPECT_EQ(ret, ge::GRAPH_SUCCESS);
    // compare
    auto output_desc = softmax_grad_op.GetOutputDesc("grad_x");
    EXPECT_EQ(output_desc.GetDataType(), ge::DT_FLOAT16);
    std::vector<int64_t> expected_output_shape = {16, 16};
    EXPECT_EQ(output_desc.GetShape().GetDims(), expected_output_shape);
    auto output_desc1 = softmax_grad_op.GetOutputDesc(0);
    EXPECT_EQ(output_desc1.GetShape().GetDims(), expected_output_shape);
  Runtime2TestParam param{{"axes"}};
  EXPECT_EQ(InferShapeTest(softmax_grad_op, param), ge::GRAPH_SUCCESS);
  auto output0_desc = softmax_grad_op.GetOutputDesc(0);
  EXPECT_EQ(output0_desc.GetShape().GetDims(), expected_output_shape);
}

static ge::Operator BuildGraph4InferAxisType(const initializer_list<int64_t>& x_shape0,
                                             const initializer_list<int64_t>& x_shape1, const ge::DataType& dtype,
                                             const vector<int64_t>& axes) {
  auto test_op = op::SoftmaxGrad("SoftmaxGrad");

  TENSOR_INPUT_WITH_SHAPE(test_op, softmax, x_shape0, dtype, ge::FORMAT_ND, {});
  TENSOR_INPUT_WITH_SHAPE(test_op, grad_softmax, x_shape1, dtype, ge::FORMAT_ND, {});

  test_op.SetAttr("axes", axes);

  auto ret = test_op.InferShapeAndType();
  EXPECT_EQ(ret, ge::GRAPH_SUCCESS);

  return test_op;
}

TEST_F(SoftmaxGradTest, infer_axis_type_test_01) {
  auto op1 = BuildGraph4InferAxisType({6, 7, 8, 9}, {6, 7, 8, 9}, ge::DT_FLOAT16, {-1});

  ge::InferAxisTypeInfoFunc infer_func = GetInferAxisTypeFunc("SoftmaxGrad");
  EXPECT_NE(infer_func, nullptr);

  std::vector<ge::AxisTypeInfo> infos;
  const uint32_t infer_axis_ret = static_cast<uint32_t>(infer_func(op1, infos));
  EXPECT_EQ(infer_axis_ret, ge::GRAPH_SUCCESS);

  std::vector<ge::AxisTypeInfo> expect_infos = {
    ge::AxisTypeInfoBuilder()
      .AxisType(ge::AxisType::ELEMENTWISE)
      .AddInputCutInfo({0, {0}})
      .AddInputCutInfo({1, {0}})
      .AddOutputCutInfo({0, {0}})
      .Build(),
    ge::AxisTypeInfoBuilder()
      .AxisType(ge::AxisType::ELEMENTWISE)
      .AddInputCutInfo({0, {1}})
      .AddInputCutInfo({1, {1}})
      .AddOutputCutInfo({0, {1}})
      .Build(),
    ge::AxisTypeInfoBuilder()
      .AxisType(ge::AxisType::ELEMENTWISE)
      .AddInputCutInfo({0, {2}})
      .AddInputCutInfo({1, {2}})
      .AddOutputCutInfo({0, {2}})
      .Build()
  };

  EXPECT_STREQ(AxisTypeInfoToString(infos).c_str(),
               AxisTypeInfoToString(expect_infos).c_str());
}

TEST_F(SoftmaxGradTest, infer_axis_type_test_02) {
  auto op1 = BuildGraph4InferAxisType({6, 7, 8, 9}, {7, 8, 9}, ge::DT_FLOAT16, {-1});

  ge::InferAxisTypeInfoFunc infer_func = GetInferAxisTypeFunc("SoftmaxGrad");
  EXPECT_NE(infer_func, nullptr);

  std::vector<ge::AxisTypeInfo> infos;
  const uint32_t infer_axis_ret = static_cast<uint32_t>(infer_func(op1, infos));
  EXPECT_EQ(infer_axis_ret, ge::GRAPH_SUCCESS);

  std::vector<ge::AxisTypeInfo> expect_infos = {
    ge::AxisTypeInfoBuilder()
      .AxisType(ge::AxisType::ELEMENTWISE)
      .AddInputCutInfo({0, {0}})
      .AddOutputCutInfo({0, {0}})
      .Build(),
    ge::AxisTypeInfoBuilder()
      .AxisType(ge::AxisType::ELEMENTWISE)
      .AddInputCutInfo({0, {1}})
      .AddInputCutInfo({1, {0}})
      .AddOutputCutInfo({0, {1}})
      .Build(),
    ge::AxisTypeInfoBuilder()
      .AxisType(ge::AxisType::ELEMENTWISE)
      .AddInputCutInfo({0, {2}})
      .AddInputCutInfo({1, {1}})
      .AddOutputCutInfo({0, {2}})
      .Build()
  };

  EXPECT_STREQ(AxisTypeInfoToString(infos).c_str(),
               AxisTypeInfoToString(expect_infos).c_str());
}

TEST_F(SoftmaxGradTest, infer_axis_type_test_03) {
  auto test_op = op::SoftmaxGrad("SoftmaxGrad");
  vector<int64_t> shape_softmax = {6, 7, 8, 9};
  vector<int64_t> shape_grad_softmax = {6, 7, 8, 9};
  TENSOR_INPUT_WITH_SHAPE(test_op, softmax, shape_softmax, ge::DT_FLOAT16, ge::FORMAT_ND, {});
  TENSOR_INPUT_WITH_SHAPE(test_op, grad_softmax, shape_grad_softmax, ge::DT_FLOAT16, ge::FORMAT_ND, {});
  ge::TensorDesc tensor_x_desc;
  ge::Shape x_shape({6, 7, 8, 9});
  tensor_x_desc.SetDataType(ge::DT_FLOAT16);
  tensor_x_desc.SetShape(x_shape);
  test_op.SetAttr("axes", -1);
  test_op.UpdateOutputDesc("grad_x", tensor_x_desc);

  ge::InferAxisTypeInfoFunc infer_func = GetInferAxisTypeFunc("SoftmaxGrad");
  EXPECT_NE(infer_func, nullptr);

  std::vector<ge::AxisTypeInfo> infos;
  const uint32_t infer_axis_ret = static_cast<uint32_t>(infer_func(test_op, infos));
  EXPECT_EQ(infer_axis_ret, ge::GRAPH_SUCCESS);
}