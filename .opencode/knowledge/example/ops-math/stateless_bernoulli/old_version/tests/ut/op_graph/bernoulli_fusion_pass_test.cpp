#include "nn_batch_norm_ops.h"
#include "array_ops.h"
#include "random_ops.h"
#include "fusion_pass_test_utils.h"
#include "graph/compute_graph.h"
#include "graph/graph.h"
#include "graph/utils/graph_utils.h"
#include "graph/utils/graph_utils_ex.h"
#include "graph/utils/op_desc_utils.h"
#include "gtest/gtest.h"

using namespace ge;
using namespace op;

class bernoulli_fusion_pass_test : public testing::Test {
protected:
  static void SetUpTestCase() {
    std::cout << "bernoulli_fusion_pass SetUp" << std::endl;
  }

  static void TearDownTestCase() {
    std::cout << "bernoulli_fusion_pass TearDown" << std::endl;
  }
};

TEST_F(bernoulli_fusion_pass_test, bernoulli_fusion_pass_test_1) {
  ge::Graph graph("bernoulli_fusion_pass_test");

  auto inputX = op::Data("x");
  auto inputSeed = op::Data("seed");
  auto inputOffset = op::Data("offset");

  std::vector<int64_t> dimsX{-1, 3, 5, 4};
  ge::Shape shapeX(dimsX);
  ge::TensorDesc tensorDescData(shapeX, ge::FORMAT_NCHW, ge::DT_FLOAT16);
  inputX.update_input_desc_x(tensorDescData);
  inputX.update_output_desc_y(tensorDescData);

  auto statelessbernoulliV2Op = op::StatelessBernoulliV2("StatelessBernoulliV2");
  statelessbernoulliV2Op.set_input_x(inputX);
  statelessbernoulliV2Op.set_input_seed(inputSeed);
  statelessbernoulliV2Op.set_input_offset(inputOffset);
  statelessbernoulliV2Op.SetAttr("dtype", DT_UNDEFINED);

  std::vector<Operator> inputs{inputX, inputSeed, inputOffset};
  std::vector<Operator> outputs{statelessbernoulliV2Op};
  graph.SetInputs(inputs).SetOutputs(outputs);
  ge::ComputeGraphPtr computeGraphPtr = ge::GraphUtilsEx::GetComputeGraph(graph);

  fe::FusionPassTestUtils::InferShapeAndType(computeGraphPtr);
  fe::FusionPassTestUtils::RunGraphFusionPass("BernoulliFusionPass", fe::BUILT_IN_GRAPH_PASS, *computeGraphPtr);
  bool ret = false;
  for (auto node : computeGraphPtr->GetAllNodes()) {
    if (node->GetType() == "StatelessBernoulli") {
      ret = true;
    }
  }
  EXPECT_EQ(ret, true);
}

TEST_F(bernoulli_fusion_pass_test, bernoulli_fusion_pass_test_2) {
  ge::Graph graph("bernoulli_fusion_pass_test");

  auto inputX = op::Data("x");
  auto inputSeed = op::Data("seed");
  auto inputOffset = op::Data("offset");

  std::vector<int64_t> dimsX{-1, 3, 5, 4};
  ge::Shape shapeX(dimsX);
  ge::TensorDesc tensorDescData(shapeX, ge::FORMAT_NCHW, ge::DT_FLOAT);
  inputX.update_input_desc_x(tensorDescData);
  inputX.update_output_desc_y(tensorDescData);

  auto statelessbernoulliV2Op = op::StatelessBernoulliV2("StatelessBernoulliV2");
  statelessbernoulliV2Op.set_input_x(inputX);
  statelessbernoulliV2Op.set_input_seed(inputSeed);
  statelessbernoulliV2Op.set_input_offset(inputOffset);

  std::vector<Operator> inputs{inputX, inputSeed, inputOffset};
  std::vector<Operator> outputs{statelessbernoulliV2Op};
  graph.SetInputs(inputs).SetOutputs(outputs);
  ge::ComputeGraphPtr computeGraphPtr = ge::GraphUtilsEx::GetComputeGraph(graph);

  fe::FusionPassTestUtils::InferShapeAndType(computeGraphPtr);
  fe::FusionPassTestUtils::RunGraphFusionPass("BernoulliFusionPass", fe::BUILT_IN_GRAPH_PASS, *computeGraphPtr);
  bool ret = false;
  for (auto node : computeGraphPtr->GetAllNodes()) {
    if (node->GetType() == "StatelessBernoulli") {
      ret = true;
    }
  }
  EXPECT_EQ(ret, true);
}

TEST_F(bernoulli_fusion_pass_test, bernoulli_fusion_pass_test_3) {
  ge::Graph graph("bernoulli_fusion_pass_test");

  auto inputX = op::Data("x");
  auto inputSeed = op::Data("seed");
  auto inputOffset = op::Data("offset");

  std::vector<int64_t> dimsX{-1, 3, 5, 4};
  ge::Shape shapeX(dimsX);
  ge::TensorDesc tensorDescData(shapeX, ge::FORMAT_NCHW, ge::DT_FLOAT16);
  inputX.update_input_desc_x(tensorDescData);
  inputX.update_output_desc_y(tensorDescData);

  auto statelessbernoulliV2Op = op::StatelessBernoulliV2("StatelessBernoulliV2");
  statelessbernoulliV2Op.set_input_x(inputX);
  statelessbernoulliV2Op.set_input_seed(inputSeed);
  statelessbernoulliV2Op.set_input_offset(inputOffset);
  statelessbernoulliV2Op.SetAttr("dtype", DT_INT64);

  std::vector<Operator> inputs{inputX, inputSeed, inputOffset};
  std::vector<Operator> outputs{statelessbernoulliV2Op};
  graph.SetInputs(inputs).SetOutputs(outputs);
  ge::ComputeGraphPtr computeGraphPtr = ge::GraphUtilsEx::GetComputeGraph(graph);

  fe::FusionPassTestUtils::InferShapeAndType(computeGraphPtr);
  fe::FusionPassTestUtils::RunGraphFusionPass("BernoulliFusionPass", fe::BUILT_IN_GRAPH_PASS, *computeGraphPtr);
  bool ret = false;
  for (auto node : computeGraphPtr->GetAllNodes()) {
    if (node->GetType() == "StatelessBernoulli") {
      ret = true;
    }
  }
  EXPECT_EQ(ret, true);
}

TEST_F(bernoulli_fusion_pass_test, bernoulli_fusion_pass_test_4) {
  ge::Graph graph("bernoulli_fusion_pass_test");

  auto inputX = op::Data("x");
  auto inputSeed = op::Data("seed");
  auto inputOffset = op::Data("offset");

  std::vector<int64_t> dimsX{-2};
  ge::Shape shapeX(dimsX);
  ge::TensorDesc tensorDescData(shapeX, ge::FORMAT_NCHW, ge::DT_FLOAT16);
  inputX.update_input_desc_x(tensorDescData);
  inputX.update_output_desc_y(tensorDescData);

  auto statelessbernoulliV2Op = op::StatelessBernoulliV2("StatelessBernoulliV2");
  statelessbernoulliV2Op.set_input_x(inputX);
  statelessbernoulliV2Op.set_input_seed(inputSeed);
  statelessbernoulliV2Op.set_input_offset(inputOffset);
  statelessbernoulliV2Op.SetAttr("dtype", DT_INT64);

  std::vector<Operator> inputs{inputX, inputSeed, inputOffset};
  std::vector<Operator> outputs{statelessbernoulliV2Op};
  graph.SetInputs(inputs).SetOutputs(outputs);
  ge::ComputeGraphPtr computeGraphPtr = ge::GraphUtilsEx::GetComputeGraph(graph);

  fe::FusionPassTestUtils::InferShapeAndType(computeGraphPtr);
  fe::FusionPassTestUtils::RunGraphFusionPass("BernoulliFusionPass", fe::BUILT_IN_GRAPH_PASS, *computeGraphPtr);
  bool ret = false;
  for (auto node : computeGraphPtr->GetAllNodes()) {
    if (node->GetType() == "StatelessBernoulli") {
      ret = true;
    }
  }
  EXPECT_EQ(ret, true);
}

TEST_F(bernoulli_fusion_pass_test, bernoulli_fusion_pass_test_5) {
  ge::Graph graph("bernoulli_fusion_pass_test");

  auto inputX = op::Data("x");
  auto inputSeed = op::Data("seed");
  auto inputOffset = op::Data("offset");

  std::vector<int64_t> dimsX{-1, 7, 8, 6};
  ge::Shape shapeX(dimsX);
  ge::TensorDesc tensorDescData(shapeX, ge::FORMAT_NCHW, ge::DT_FLOAT);
  inputX.update_input_desc_x(tensorDescData);
  inputX.update_output_desc_y(tensorDescData);

  auto statelessbernoulliV2Op = op::StatelessBernoulliV2("StatelessBernoulliV2");
  statelessbernoulliV2Op.set_input_x(inputX);
  statelessbernoulliV2Op.set_input_seed(inputSeed);
  statelessbernoulliV2Op.set_input_offset(inputOffset);
  statelessbernoulliV2Op.SetAttr("dtype", DT_INT64);

  std::vector<Operator> inputs{inputX, inputSeed, inputOffset};
  std::vector<Operator> outputs{statelessbernoulliV2Op};
  graph.SetInputs(inputs).SetOutputs(outputs);
  ge::ComputeGraphPtr computeGraphPtr = ge::GraphUtilsEx::GetComputeGraph(graph);

  fe::FusionPassTestUtils::InferShapeAndType(computeGraphPtr);
  fe::FusionPassTestUtils::RunGraphFusionPass("BernoulliFusionPass", fe::BUILT_IN_GRAPH_PASS, *computeGraphPtr);
  bool ret = false;
  for (auto node : computeGraphPtr->GetAllNodes()) {
    if (node->GetType() == "StatelessBernoulli") {
      ret = true;
    }
  }
  EXPECT_EQ(ret, true);
}

TEST_F(bernoulli_fusion_pass_test, bernoulli_fusion_pass_test_6) {
  ge::Graph graph("bernoulli_fusion_pass_test");

  auto inputX = op::Data("x");
  auto inputSeed = op::Data("seed");
  auto inputOffset = op::Data("offset");

  std::vector<int64_t> dimsX{-1, 3, 5, 4, 4, 2, 2};
  ge::Shape shapeX(dimsX);
  ge::TensorDesc tensorDescData(shapeX, ge::FORMAT_NCHW, ge::DT_FLOAT16);
  inputX.update_input_desc_x(tensorDescData);
  inputX.update_output_desc_y(tensorDescData);

  auto statelessbernoulliV2Op = op::StatelessBernoulliV2("StatelessBernoulliV2");
  statelessbernoulliV2Op.set_input_x(inputX);
  statelessbernoulliV2Op.set_input_seed(inputSeed);
  statelessbernoulliV2Op.set_input_offset(inputOffset);
  statelessbernoulliV2Op.SetAttr("dtype", DT_INT64);

  std::vector<Operator> inputs{inputX, inputSeed, inputOffset};
  std::vector<Operator> outputs{statelessbernoulliV2Op};
  graph.SetInputs(inputs).SetOutputs(outputs);
  ge::ComputeGraphPtr computeGraphPtr = ge::GraphUtilsEx::GetComputeGraph(graph);

  fe::FusionPassTestUtils::InferShapeAndType(computeGraphPtr);
  fe::FusionPassTestUtils::RunGraphFusionPass("BernoulliFusionPass", fe::BUILT_IN_GRAPH_PASS, *computeGraphPtr);
  bool ret = false;
  for (auto node : computeGraphPtr->GetAllNodes()) {
    if (node->GetType() == "StatelessBernoulli") {
      ret = true;
    }
  }
  EXPECT_EQ(ret, true);
}
