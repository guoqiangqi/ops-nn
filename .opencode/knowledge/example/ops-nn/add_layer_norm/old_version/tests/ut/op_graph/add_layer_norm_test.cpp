#include "gtest/gtest.h"
#include "graph/compute_graph.h"
#include "graph/graph.h"
#include "graph/utils/op_desc_utils.h"
#include "graph/utils/graph_utils_ex.h"
#include "graph/ge_context.h"
#include "graph/ge_local_context.h"
#include "array_ops.h"
#include "elewise_calculation_ops.h"
#include "nn_norm_ops.h"
#include "platform_info_stub.h"
#include "fusion_pass_test_utils.h"
#define private public
#include "common/configuration.h"
#include "toolchain/slog.h"
#include "op_log.h"
#undef protected
#undef private

using namespace ge;
using namespace op;

class add_layer_norm_fusion_test : public testing::Test {
 protected:
  static void SetUpTestCase() {
    std::cout << "add_layer_norm_fusion_test SetUp" << std::endl;
  }

  static void TearDownTestCase() {
    std::cout << "add_layer_norm_fusion_test TearDown" << std::endl;
  }
};

TEST_F(add_layer_norm_fusion_test, add_layer_norm_fusion_test_1) {
  // set soc_version
  fe::PlatformInfo platform_info;
  fe::OptionalInfo opti_compilation_info;
  platform_info.soc_info.ai_core_cnt = 40;
  opti_compilation_info.soc_version = "Ascend910B1";
  platform_info.str_info.short_soc_version = "Ascend910";
  fe::PlatformInfoManager::Instance().platform_info_map_["Ascend910B1"] = platform_info;
  fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(opti_compilation_info);

  ge::Graph graph("add_layer_norm_fusion_test_1");

  auto input_x1_data = op::Data("input_x1_data").set_attr_index(0);;
  auto input_x2_data = op::Data("input_x2_data").set_attr_index(1);;
  auto input_gamma_data = op::Data("input_gamma_data").set_attr_index(2);;
  auto input_beta_data = op::Data("input_beta_data").set_attr_index(3);;

  std::vector<int64_t> dims_x{1, 128, 256};
  std::vector<int64_t> dims_gamma{256};
  ge::Shape shape_x(dims_x);
  ge::Shape shape_gamma(dims_gamma);
  ge::TensorDesc tensorDescX1(shape_x, FORMAT_ND, DT_FLOAT16);
  ge::TensorDesc tensorDescX2(shape_x, FORMAT_ND, DT_FLOAT16);
  ge::TensorDesc tensorDescGamma(shape_gamma, FORMAT_ND, DT_FLOAT16);
  ge::TensorDesc tensorDescBeta(shape_gamma, FORMAT_ND, DT_FLOAT16);

  input_x1_data.update_input_desc_x(tensorDescX1);
  input_x1_data.update_output_desc_y(tensorDescX1);

  input_x2_data.update_input_desc_x(tensorDescX2);
  input_x2_data.update_output_desc_y(tensorDescX2);

  input_gamma_data.update_input_desc_x(tensorDescGamma);
  input_gamma_data.update_output_desc_y(tensorDescGamma);

  input_beta_data.update_input_desc_x(tensorDescBeta);
  input_beta_data.update_output_desc_y(tensorDescBeta);

  auto add_op = op::Add("add1");
  add_op.set_input_x1(input_x1_data).set_input_x2(input_x2_data);

  auto layernorm_op = op::LayerNorm("layerNorm1");
  layernorm_op.set_input_x(add_op)
      .set_input_gamma(input_gamma_data)
      .set_input_beta(input_beta_data)
      .set_attr_epsilon(1e-5)
      .set_attr_begin_norm_axis(2);

  std::vector<Operator> inputs{input_x1_data, input_x2_data, input_gamma_data, input_beta_data};
  std::vector<Operator> outputs{layernorm_op};
  graph.SetInputs(inputs).SetOutputs(outputs);

  ge::ComputeGraphPtr compute_graph_ptr = ge::GraphUtilsEx::GetComputeGraph(graph);
  auto status = fe::FusionPassTestUtils::InferShapeAndType(compute_graph_ptr);
  EXPECT_EQ(status, SUCCESS);
  status = fe::FusionPassTestUtils::RunGraphFusionPass("AddLayerNormFusionPass", fe::BUILT_IN_GRAPH_PASS,
                                                       *compute_graph_ptr);
  EXPECT_EQ(status, SUCCESS);
  bool findAddLayerNorm = false;
  for (auto node : compute_graph_ptr->GetAllNodes()) {
    if (node->GetType() == "AddLayerNorm") {
      findAddLayerNorm = true;
    }
  }
  EXPECT_EQ(findAddLayerNorm, true);
}

TEST_F(add_layer_norm_fusion_test, add_layer_norm_fusion_test_2) {
  // set soc_version
  fe::PlatformInfo platform_info;
  fe::OptionalInfo opti_compilation_info;
  platform_info.soc_info.ai_core_cnt = 40;
  opti_compilation_info.soc_version = "Ascend910B1";
  platform_info.str_info.short_soc_version = "Ascend910";
  fe::PlatformInfoManager::Instance().platform_info_map_["Ascend910B1"] = platform_info;
  fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(opti_compilation_info);

  ge::Graph graph("add_layer_norm_fusion_test_1");

  auto input_x1_data = op::Data("input_x1_data").set_attr_index(0);;
  auto input_x2_data = op::Data("input_x2_data").set_attr_index(1);;
  auto input_gamma_data = op::Data("input_gamma_data").set_attr_index(2);;
  auto input_beta_data = op::Data("input_beta_data").set_attr_index(3);;

  std::vector<int64_t> dims_x{1, 128, 256};
  std::vector<int64_t> dims_gamma{256};
  ge::Shape shape_x(dims_x);
  ge::Shape shape_gamma(dims_gamma);
  ge::TensorDesc tensorDescX1(shape_x, FORMAT_ND, DT_FLOAT16);
  ge::TensorDesc tensorDescX2(shape_x, FORMAT_ND, DT_FLOAT16);
  ge::TensorDesc tensorDescGamma(shape_gamma, FORMAT_ND, DT_FLOAT);
  ge::TensorDesc tensorDescBeta(shape_gamma, FORMAT_ND, DT_FLOAT);

  input_x1_data.update_input_desc_x(tensorDescX1);
  input_x1_data.update_output_desc_y(tensorDescX1);

  input_x2_data.update_input_desc_x(tensorDescX2);
  input_x2_data.update_output_desc_y(tensorDescX2);

  input_gamma_data.update_input_desc_x(tensorDescGamma);
  input_gamma_data.update_output_desc_y(tensorDescGamma);

  input_beta_data.update_input_desc_x(tensorDescBeta);
  input_beta_data.update_output_desc_y(tensorDescBeta);

  auto add_op = op::Add("add1");
  add_op.set_input_x1(input_x1_data).set_input_x2(input_x2_data);

  auto add_op2 = op::Add("add2");
  add_op2.set_input_x1(add_op).set_input_x2(input_x2_data);

  auto cast_op = op::Cast("cast1");
  cast_op.set_input_x(add_op);
  cast_op.set_attr_dst_type(DT_FLOAT);

  auto layernorm_op = op::LayerNorm("layerNorm1");
  layernorm_op.set_input_x(cast_op)
      .set_input_gamma(input_gamma_data)
      .set_input_beta(input_beta_data)
      .set_attr_epsilon(1e-5)
      .set_attr_begin_norm_axis(2);

  std::vector<Operator> inputs{input_x1_data, input_x2_data, input_gamma_data, input_beta_data};
  std::vector<Operator> outputs{layernorm_op, add_op2};
  graph.SetInputs(inputs).SetOutputs(outputs);

  ge::ComputeGraphPtr compute_graph_ptr = ge::GraphUtilsEx::GetComputeGraph(graph);
  auto status = fe::FusionPassTestUtils::InferShapeAndType(compute_graph_ptr);
  EXPECT_EQ(status, SUCCESS);
  status = fe::FusionPassTestUtils::RunGraphFusionPass("AddLayerNormFusionPass", fe::BUILT_IN_GRAPH_PASS, *compute_graph_ptr);
  EXPECT_EQ(status, SUCCESS);

  bool findAddLayerNorm = false;
  for (auto node : compute_graph_ptr->GetAllNodes()) {
    if (node->GetType() == "AddLayerNorm") {
      findAddLayerNorm = true;
    }
  }
  EXPECT_EQ(findAddLayerNorm, true);
}

TEST_F(add_layer_norm_fusion_test, add_layer_norm_fusion_test_3) {
  // set soc_version
  fe::PlatformInfo platform_info;
  fe::OptionalInfo opti_compilation_info;
  platform_info.soc_info.ai_core_cnt = 40;
  opti_compilation_info.soc_version = "Ascend910B1";
  platform_info.str_info.short_soc_version = "Ascend910";
  fe::PlatformInfoManager::Instance().platform_info_map_["Ascend910B1"] = platform_info;
  fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(opti_compilation_info);

  ge::Graph graph("add_layer_norm_fusion_test_1");

  auto input_x1_data = op::Data("input_x1_data").set_attr_index(0);;
  auto input_x2_data = op::Data("input_x2_data").set_attr_index(1);;
  auto input_gamma_data = op::Data("input_gamma_data").set_attr_index(2);;
  auto input_beta_data = op::Data("input_beta_data").set_attr_index(3);;

  std::vector<int64_t> dims_x{1, 128, 256};
  std::vector<int64_t> dims_gamma{256};
  ge::Shape shape_x(dims_x);
  ge::Shape shape_gamma(dims_gamma);
  ge::TensorDesc tensorDescX1(shape_x, FORMAT_ND, DT_FLOAT16);
  ge::TensorDesc tensorDescX2(shape_x, FORMAT_ND, DT_FLOAT16);
  ge::TensorDesc tensorDescGamma(shape_gamma, FORMAT_ND, DT_FLOAT16);
  ge::TensorDesc tensorDescBeta(shape_gamma, FORMAT_ND, DT_FLOAT16);

  input_x1_data.update_input_desc_x(tensorDescX1);
  input_x1_data.update_output_desc_y(tensorDescX1);

  input_x2_data.update_input_desc_x(tensorDescX2);
  input_x2_data.update_output_desc_y(tensorDescX2);

  input_gamma_data.update_input_desc_x(tensorDescGamma);
  input_gamma_data.update_output_desc_y(tensorDescGamma);

  input_beta_data.update_input_desc_x(tensorDescBeta);
  input_beta_data.update_output_desc_y(tensorDescBeta);

  auto add_op = op::Add("add1");
  add_op.set_input_x1(input_x1_data).set_input_x2(input_x2_data);

  auto add_op2 = op::Add("add2");
  add_op2.set_input_x1(add_op).set_input_x2(input_x2_data);

  auto layernorm_op = op::LayerNorm("layerNorm1");
  layernorm_op.set_input_x(add_op)
      .set_input_gamma(input_gamma_data)
      .set_input_beta(input_beta_data)
      .set_attr_epsilon(1e-5)
      .set_attr_begin_norm_axis(2);

  std::vector<Operator> inputs{input_x1_data, input_x2_data, input_gamma_data, input_beta_data};
  std::vector<Operator> outputs{layernorm_op, add_op2};
  graph.SetInputs(inputs).SetOutputs(outputs);

  ge::ComputeGraphPtr compute_graph_ptr = ge::GraphUtilsEx::GetComputeGraph(graph);
  auto status = fe::FusionPassTestUtils::InferShapeAndType(compute_graph_ptr);
  EXPECT_EQ(status, SUCCESS);
  status = fe::FusionPassTestUtils::RunGraphFusionPass("AddLayerNormFusionPass", fe::BUILT_IN_GRAPH_PASS, *compute_graph_ptr);
  EXPECT_EQ(status, SUCCESS);

  bool findAddLayerNorm = false;
  for (auto node : compute_graph_ptr->GetAllNodes()) {
    if (node->GetType() == "AddLayerNorm") {
      findAddLayerNorm = true;
    }
  }
  EXPECT_EQ(findAddLayerNorm, true);
}

TEST_F(add_layer_norm_fusion_test, add_layer_norm_fusion_test_4) {
  // set soc_version
  fe::PlatformInfo platform_info;
  fe::OptionalInfo opti_compilation_info;
  platform_info.soc_info.ai_core_cnt = 40;
  opti_compilation_info.soc_version = "Ascend910B1";
  platform_info.str_info.short_soc_version = "Ascend910";
  fe::PlatformInfoManager::Instance().platform_info_map_["Ascend910B1"] = platform_info;
  fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(opti_compilation_info);

  ge::Graph graph("add_layer_norm_fusion_test_1");

  auto input_x1_data = op::Data("input_x1_data").set_attr_index(0);;
  auto input_x2_data = op::Data("input_x2_data").set_attr_index(1);;
  auto input_gamma_data = op::Data("input_gamma_data").set_attr_index(2);;
  auto input_beta_data = op::Data("input_beta_data").set_attr_index(3);;

  std::vector<int64_t> dims_x{1, 128, 256};
  std::vector<int64_t> dims_gamma{256};
  ge::Shape shape_x(dims_x);
  ge::Shape shape_gamma(dims_gamma);
  ge::TensorDesc tensorDescX1(shape_x, FORMAT_ND, DT_FLOAT16);
  ge::TensorDesc tensorDescX2(shape_x, FORMAT_ND, DT_FLOAT16);
  ge::TensorDesc tensorDescGamma(shape_gamma, FORMAT_ND, DT_FLOAT16);
  ge::TensorDesc tensorDescBeta(shape_gamma, FORMAT_ND, DT_FLOAT16);

  input_x1_data.update_input_desc_x(tensorDescX1);
  input_x1_data.update_output_desc_y(tensorDescX1);

  input_x2_data.update_input_desc_x(tensorDescX2);
  input_x2_data.update_output_desc_y(tensorDescX2);

  input_gamma_data.update_input_desc_x(tensorDescGamma);
  input_gamma_data.update_output_desc_y(tensorDescGamma);

  input_beta_data.update_input_desc_x(tensorDescBeta);
  input_beta_data.update_output_desc_y(tensorDescBeta);

  auto add_op = op::Add("add1");
  add_op.set_input_x1(input_x1_data).set_input_x2(input_x2_data);

  auto add_op2 = op::Add("add2");
  add_op2.set_input_x1(add_op).set_input_x2(input_x2_data);

  auto layernorm_op = op::LayerNorm("layerNorm1");
  layernorm_op.set_input_x(add_op)
      .set_input_gamma(input_gamma_data)
      .set_input_beta(input_beta_data)
      .set_attr_epsilon(1e-5)
      .set_attr_begin_norm_axis(2);

  auto add_op3 = op::Add("add3");
  add_op3.set_input_x1(layernorm_op, 0).set_input_x2(add_op2);

  std::vector<Operator> inputs{input_x1_data, input_x2_data, input_gamma_data, input_beta_data};
  std::vector<Operator> outputs{layernorm_op, add_op3};
  graph.SetInputs(inputs).SetOutputs(outputs);

  auto options = ge::GetThreadLocalContext().GetAllGraphOptions();
  options["ge.graphRunMode"] = "1";
  ge::GetThreadLocalContext().SetGraphOption(options);

  ge::ComputeGraphPtr compute_graph_ptr = ge::GraphUtilsEx::GetComputeGraph(graph);
  auto status = fe::FusionPassTestUtils::InferShapeAndType(compute_graph_ptr);
  EXPECT_EQ(status, SUCCESS);
  status = fe::FusionPassTestUtils::RunGraphFusionPass("AddLayerNormFusionPass", fe::BUILT_IN_GRAPH_PASS, *compute_graph_ptr);
  EXPECT_EQ(status, fe::NOT_CHANGED);

  bool findAddLayerNorm = false;
  for (auto node : compute_graph_ptr->GetAllNodes()) {
    if (node->GetType() == "AddLayerNorm") {
      findAddLayerNorm = true;
    }
  }
  EXPECT_EQ(findAddLayerNorm, false);
}

TEST_F(add_layer_norm_fusion_test, add_layer_norm_fusion_test_bias) {
  // set soc_version
  fe::PlatformInfo platform_info;
  fe::OptionalInfo opti_compilation_info;
  platform_info.soc_info.ai_core_cnt = 40;
  opti_compilation_info.soc_version = "Ascend910B1";
  platform_info.str_info.short_soc_version = "Ascend910";
  fe::PlatformInfoManager::Instance().platform_info_map_["Ascend910B1"] = platform_info;
  fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(opti_compilation_info);

  ge::Graph graph("add_layer_norm_fusion_test_1");

  auto input_x1_data = op::Data("input_x1_data").set_attr_index(0);
  auto input_x2_data = op::Data("input_x2_data").set_attr_index(1);
  auto input_x3_data = op::Data("input_x3_data").set_attr_index(2);
  auto input_gamma_data = op::Data("input_gamma_data").set_attr_index(3);
  auto input_beta_data = op::Data("input_beta_data").set_attr_index(4);

  std::vector<int64_t> dims_x{1, 128, 256};
  std::vector<int64_t> dims_gamma{256};
  ge::Shape shape_x(dims_x);
  ge::Shape shape_gamma(dims_gamma);
  ge::TensorDesc tensorDescX1(shape_x, FORMAT_ND, DT_FLOAT16);
  ge::TensorDesc tensorDescX2(shape_x, FORMAT_ND, DT_FLOAT16);
  ge::TensorDesc tensorDescGamma(shape_gamma, FORMAT_ND, DT_FLOAT16);
  ge::TensorDesc tensorDescBeta(shape_gamma, FORMAT_ND, DT_FLOAT16);

  input_x1_data.update_input_desc_x(tensorDescX1);
  input_x1_data.update_output_desc_y(tensorDescX1);

  input_x2_data.update_input_desc_x(tensorDescX2);
  input_x2_data.update_output_desc_y(tensorDescX2);

  input_x3_data.update_input_desc_x(tensorDescX2);
  input_x3_data.update_output_desc_y(tensorDescX2);

  input_gamma_data.update_input_desc_x(tensorDescGamma);
  input_gamma_data.update_output_desc_y(tensorDescGamma);

  input_beta_data.update_input_desc_x(tensorDescBeta);
  input_beta_data.update_output_desc_y(tensorDescBeta);

  auto add_op = op::Add("add1");
  add_op.set_input_x1(input_x1_data).set_input_x2(input_x2_data);

  auto add_op2 = op::Add("add2");
  add_op2.set_input_x1(add_op).set_input_x2(input_x3_data);

  auto layernorm_op = op::LayerNorm("layerNorm1");
  layernorm_op.set_input_x(add_op2)
      .set_input_gamma(input_gamma_data)
      .set_input_beta(input_beta_data)
      .set_attr_epsilon(1e-5)
      .set_attr_begin_norm_axis(2);

  auto add_op3 = op::Add("add3");
  add_op3.set_input_x1(layernorm_op, 0).set_input_x2(add_op2);

  std::vector<Operator> inputs{input_x1_data, input_x2_data, input_gamma_data, input_beta_data};
  std::vector<Operator> outputs{layernorm_op, add_op3};
  graph.SetInputs(inputs).SetOutputs(outputs);

  auto options = ge::GetThreadLocalContext().GetAllGraphOptions();
  options["ge.graphRunMode"] = "0";
  ge::GetThreadLocalContext().SetGraphOption(options);

  ge::ComputeGraphPtr compute_graph_ptr = ge::GraphUtilsEx::GetComputeGraph(graph);
  auto status = fe::FusionPassTestUtils::InferShapeAndType(compute_graph_ptr);
  EXPECT_EQ(status, SUCCESS);
  status = fe::FusionPassTestUtils::RunGraphFusionPass("AddLayerNormFusionPass", fe::BUILT_IN_GRAPH_PASS, *compute_graph_ptr);
  EXPECT_EQ(status, SUCCESS);

  bool findAddLayerNorm = false;
  for (auto node : compute_graph_ptr->GetAllNodes()) {
    if (node->GetType() == "AddLayerNorm") {
      findAddLayerNorm = true;
    }
  }
  EXPECT_EQ(findAddLayerNorm, true);
}

TEST_F(add_layer_norm_fusion_test, add_layer_norm_fusion_test_bias_bc) {
  // set soc_version
  fe::PlatformInfo platform_info;
  fe::OptionalInfo opti_compilation_info;
  platform_info.soc_info.ai_core_cnt = 40;
  opti_compilation_info.soc_version = "Ascend910B1";
  platform_info.str_info.short_soc_version = "Ascend910";
  fe::PlatformInfoManager::Instance().platform_info_map_["Ascend910B1"] = platform_info;
  fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(opti_compilation_info);

  ge::Graph graph("add_layer_norm_fusion_test_1");

  auto input_x1_data = op::Data("input_x1_data").set_attr_index(0);
  auto input_x2_data = op::Data("input_x2_data").set_attr_index(1);
  auto input_x3_data = op::Data("input_x3_data").set_attr_index(2);
  auto input_gamma_data = op::Data("input_gamma_data").set_attr_index(3);
  auto input_beta_data = op::Data("input_beta_data").set_attr_index(4);

  std::vector<int64_t> dims_x{1, 128, 256};
  std::vector<int64_t> dims_gamma{256};
  ge::Shape shape_x(dims_x);
  ge::Shape shape_gamma(dims_gamma);
  ge::TensorDesc tensorDescX1(shape_x, FORMAT_ND, DT_FLOAT16);
  ge::TensorDesc tensorDescX2(shape_x, FORMAT_ND, DT_FLOAT16);
  ge::TensorDesc tensorDescX3(shape_gamma, FORMAT_ND, DT_FLOAT16);
  ge::TensorDesc tensorDescGamma(shape_gamma, FORMAT_ND, DT_FLOAT16);
  ge::TensorDesc tensorDescBeta(shape_gamma, FORMAT_ND, DT_FLOAT16);

  input_x1_data.update_input_desc_x(tensorDescX1);
  input_x1_data.update_output_desc_y(tensorDescX1);

  input_x2_data.update_input_desc_x(tensorDescX2);
  input_x2_data.update_output_desc_y(tensorDescX2);

  input_x3_data.update_input_desc_x(tensorDescX3);
  input_x3_data.update_output_desc_y(tensorDescX3);

  input_gamma_data.update_input_desc_x(tensorDescGamma);
  input_gamma_data.update_output_desc_y(tensorDescGamma);

  input_beta_data.update_input_desc_x(tensorDescBeta);
  input_beta_data.update_output_desc_y(tensorDescBeta);

  auto add_op = op::Add("add1");
  add_op.set_input_x1(input_x2_data).set_input_x2(input_x3_data);

  int len_reshape = 3;
  ge::TensorDesc reshape_tensor_desc(ge::Shape({len_reshape}), FORMAT_ND, DT_INT32);
  int32_t reshape_data[3] = {1, 128, 256};
  ge::Tensor reshape_tensor(reshape_tensor_desc, reinterpret_cast<uint8_t*>(&reshape_data), len_reshape * 4);
  auto reshape_const_op = op::Constant("reshape_const").set_attr_value(reshape_tensor);

  auto reshape_op = op::Reshape("reshape");
  reshape_op.set_input_x(add_op).set_input_shape(reshape_const_op);

  auto add_op2 = op::Add("add2");
  add_op2.set_input_x1(input_x1_data).set_input_x2(reshape_op);

  auto layernorm_op = op::LayerNorm("layerNorm1");
  layernorm_op.set_input_x(add_op2)
      .set_input_gamma(input_gamma_data)
      .set_input_beta(input_beta_data)
      .set_attr_epsilon(1e-5)
      .set_attr_begin_norm_axis(2);

  auto add_op3 = op::Add("add3");
  add_op3.set_input_x1(layernorm_op, 0).set_input_x2(add_op2);

  std::vector<Operator> inputs{input_x1_data, input_x2_data, input_x3_data, input_gamma_data, input_beta_data};
  std::vector<Operator> outputs{add_op3};
  graph.SetInputs(inputs).SetOutputs(outputs);

  auto options = ge::GetThreadLocalContext().GetAllGraphOptions();
  options["ge.graphRunMode"] = "0";
  ge::GetThreadLocalContext().SetGraphOption(options);

  ge::ComputeGraphPtr compute_graph_ptr = ge::GraphUtilsEx::GetComputeGraph(graph);
  auto status = fe::FusionPassTestUtils::InferShapeAndType(compute_graph_ptr);
  EXPECT_EQ(status, SUCCESS);
  status = fe::FusionPassTestUtils::RunGraphFusionPass("AddLayerNormFusionPass", fe::BUILT_IN_GRAPH_PASS, *compute_graph_ptr);
  EXPECT_EQ(status, SUCCESS);

  bool findAddLayerNorm = false;
  for (auto node : compute_graph_ptr->GetAllNodes()) {
    if (node->GetType() == "AddLayerNorm") {
      findAddLayerNorm = true;
    }
  }
  EXPECT_EQ(findAddLayerNorm, true);
}

TEST_F(add_layer_norm_fusion_test, add_layer_norm_fusion_test_mix_x1_with_cast) {
  // set soc_version
  fe::PlatformInfo platform_info;
  fe::OptionalInfo opti_compilation_info;
  platform_info.soc_info.ai_core_cnt = 40;
  opti_compilation_info.soc_version = "Ascend910B1";
  platform_info.str_info.short_soc_version = "Ascend910";
  fe::PlatformInfoManager::Instance().platform_info_map_["Ascend910B1"] = platform_info;
  fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(opti_compilation_info);

  ge::Graph graph("add_layer_norm_fusion_test_mix_x1_with_cast");
  // config precision mode
  auto options = ge::GetThreadLocalContext().GetAllGraphOptions();
  options[ge::PRECISION_MODE] = "allow_mix_precision_fp16";
  ge::GetThreadLocalContext().SetGraphOption(options);

  auto input_x1_data = op::Data("input_x1_data").set_attr_index(0);;
  auto input_x2_data = op::Data("input_x2_data").set_attr_index(1);;
  auto input_gamma_data = op::Data("input_gamma_data").set_attr_index(2);;
  auto input_beta_data = op::Data("input_beta_data").set_attr_index(3);;

  std::vector<int64_t> dims_x{1, 128, 256};
  std::vector<int64_t> dims_gamma{256};
  ge::Shape shape_x(dims_x);
  ge::Shape shape_gamma(dims_gamma);
  ge::TensorDesc tensorDescX1(shape_x, FORMAT_ND, DT_BF16);
  ge::TensorDesc tensorDescX2(shape_x, FORMAT_ND, DT_FLOAT);
  ge::TensorDesc tensorDescGamma(shape_gamma, FORMAT_ND, DT_FLOAT);
  ge::TensorDesc tensorDescBeta(shape_gamma, FORMAT_ND, DT_FLOAT);

  input_x1_data.update_input_desc_x(tensorDescX1);
  input_x1_data.update_output_desc_y(tensorDescX1);

  input_x2_data.update_input_desc_x(tensorDescX2);
  input_x2_data.update_output_desc_y(tensorDescX2);

  input_gamma_data.update_input_desc_x(tensorDescGamma);
  input_gamma_data.update_output_desc_y(tensorDescGamma);

  input_beta_data.update_input_desc_x(tensorDescBeta);
  input_beta_data.update_output_desc_y(tensorDescBeta);

  auto cast_op = op::Cast("cast1");
  cast_op.set_input_x(input_x1_data);
  cast_op.set_attr_dst_type(DT_FLOAT);

  auto add_op = op::Add("add1");
  add_op.set_input_x1(cast_op).set_input_x2(input_x2_data);

  auto add_op2 = op::Add("add2");
  add_op2.set_input_x1(add_op).set_input_x2(input_x2_data);

  auto layernorm_op = op::LayerNorm("layerNorm1");
  layernorm_op.set_input_x(add_op)
      .set_input_gamma(input_gamma_data)
      .set_input_beta(input_beta_data)
      .set_attr_epsilon(1e-5)
      .set_attr_begin_norm_axis(2);

  std::vector<Operator> inputs{input_x1_data, input_x2_data, input_gamma_data, input_beta_data};
  std::vector<Operator> outputs{layernorm_op, add_op2};
  graph.SetInputs(inputs).SetOutputs(outputs);

  ge::ComputeGraphPtr compute_graph_ptr = ge::GraphUtilsEx::GetComputeGraph(graph);
  auto status = fe::FusionPassTestUtils::InferShapeAndType(compute_graph_ptr);
  EXPECT_EQ(status, SUCCESS);
  status = fe::FusionPassTestUtils::RunGraphFusionPass("AddLayerNormFusionPass", fe::BUILT_IN_GRAPH_PASS,
                                                       *compute_graph_ptr);
  EXPECT_EQ(status, SUCCESS);
  bool findAddLayerNorm = false;
  for (auto node : compute_graph_ptr->GetAllNodes()) {
    if (node->GetType() == "AddLayerNorm") {
      findAddLayerNorm = true;
    }
  }
  EXPECT_EQ(findAddLayerNorm, true);
}

TEST_F(add_layer_norm_fusion_test, add_layer_norm_fusion_test_gamma_with_cast) {
  // set soc_version
  fe::PlatformInfo platform_info;
  fe::OptionalInfo opti_compilation_info;
  platform_info.soc_info.ai_core_cnt = 40;
  opti_compilation_info.soc_version = "Ascend910B1";
  platform_info.str_info.short_soc_version = "Ascend910";
  fe::PlatformInfoManager::Instance().platform_info_map_["Ascend910B1"] = platform_info;
  fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(opti_compilation_info);

  ge::Graph graph("add_layer_norm_fusion_test_gamma_with_cast");

  auto input_x1_data = op::Data("input_x1_data").set_attr_index(0);;
  auto input_x2_data = op::Data("input_x2_data").set_attr_index(1);;
  auto input_gamma_data = op::Data("input_gamma_data").set_attr_index(2);;
  auto input_beta_data = op::Data("input_beta_data").set_attr_index(3);;

  std::vector<int64_t> dims_x{1, 128, 256};
  std::vector<int64_t> dims_gamma{256};
  ge::Shape shape_x(dims_x);
  ge::Shape shape_gamma(dims_gamma);
  ge::TensorDesc tensorDescX1(shape_x, FORMAT_ND, DT_FLOAT16);
  ge::TensorDesc tensorDescX2(shape_x, FORMAT_ND, DT_FLOAT16);
  ge::TensorDesc tensorDescGamma(shape_gamma, FORMAT_ND, DT_FLOAT);
  ge::TensorDesc tensorDescBeta(shape_gamma, FORMAT_ND, DT_FLOAT);

  input_x1_data.update_input_desc_x(tensorDescX1);
  input_x1_data.update_output_desc_y(tensorDescX1);

  input_x2_data.update_input_desc_x(tensorDescX2);
  input_x2_data.update_output_desc_y(tensorDescX2);

  input_gamma_data.update_input_desc_x(tensorDescGamma);
  input_gamma_data.update_output_desc_y(tensorDescGamma);

  input_beta_data.update_input_desc_x(tensorDescBeta);
  input_beta_data.update_output_desc_y(tensorDescBeta);

  auto cast_op_gamma = op::Cast("cast1");
  cast_op_gamma.set_input_x(input_gamma_data);
  cast_op_gamma.set_attr_dst_type(DT_FLOAT16);

  auto cast_op_beta = op::Cast("cast2");
  cast_op_beta.set_input_x(input_beta_data);
  cast_op_beta.set_attr_dst_type(DT_FLOAT16);

  auto add_op = op::Add("add1");
  add_op.set_input_x1(input_x1_data).set_input_x2(input_x2_data);

  auto layernorm_op = op::LayerNorm("layerNorm1");
  layernorm_op.set_input_x(add_op)
      .set_input_gamma(cast_op_gamma)
      .set_input_beta(cast_op_beta)
      .set_attr_epsilon(1e-5)
      .set_attr_begin_norm_axis(2);

  std::vector<Operator> inputs{input_x1_data, input_x2_data, input_gamma_data, input_beta_data};
  std::vector<Operator> outputs{layernorm_op};
  graph.SetInputs(inputs).SetOutputs(outputs);

  ge::ComputeGraphPtr compute_graph_ptr = ge::GraphUtilsEx::GetComputeGraph(graph);
  auto status = fe::FusionPassTestUtils::InferShapeAndType(compute_graph_ptr);
  EXPECT_EQ(status, SUCCESS);
  status = fe::FusionPassTestUtils::RunGraphFusionPass("AddLayerNormFusionPass", fe::BUILT_IN_GRAPH_PASS,
                                                       *compute_graph_ptr);
  EXPECT_EQ(status, SUCCESS);
  bool findAddLayerNorm = false;
  for (auto node : compute_graph_ptr->GetAllNodes()) {
    if (node->GetType() == "AddLayerNorm") {
      findAddLayerNorm = true;
    }
  }
  EXPECT_EQ(findAddLayerNorm, true);
}

TEST_F(add_layer_norm_fusion_test, add_layer_norm_fusion_test_all_fp32) {
  // set soc_version
  fe::PlatformInfo platform_info;
  fe::OptionalInfo opti_compilation_info;
  platform_info.soc_info.ai_core_cnt = 40;
  opti_compilation_info.soc_version = "Ascend910B1";
  platform_info.str_info.short_soc_version = "Ascend910";
  fe::PlatformInfoManager::Instance().platform_info_map_["Ascend910B1"] = platform_info;
  fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(opti_compilation_info);

  ge::Graph graph("add_layer_norm_fusion_test_all_fp32");

  auto input_x1_data = op::Data("input_x1_data").set_attr_index(0);;
  auto input_x2_data = op::Data("input_x2_data").set_attr_index(1);;
  auto input_gamma_data = op::Data("input_gamma_data").set_attr_index(2);;
  auto input_beta_data = op::Data("input_beta_data").set_attr_index(3);;

  std::vector<int64_t> dims_x{1, 128, 256};
  std::vector<int64_t> dims_gamma{256};
  ge::Shape shape_x(dims_x);
  ge::Shape shape_gamma(dims_gamma);
  ge::TensorDesc tensorDescX1(shape_x, FORMAT_ND, DT_FLOAT);
  ge::TensorDesc tensorDescX2(shape_x, FORMAT_ND, DT_FLOAT);
  ge::TensorDesc tensorDescGamma(shape_gamma, FORMAT_ND, DT_FLOAT);
  ge::TensorDesc tensorDescBeta(shape_gamma, FORMAT_ND, DT_FLOAT);

  input_x1_data.update_input_desc_x(tensorDescX1);
  input_x1_data.update_output_desc_y(tensorDescX1);

  input_x2_data.update_input_desc_x(tensorDescX2);
  input_x2_data.update_output_desc_y(tensorDescX2);

  input_gamma_data.update_input_desc_x(tensorDescGamma);
  input_gamma_data.update_output_desc_y(tensorDescGamma);

  input_beta_data.update_input_desc_x(tensorDescBeta);
  input_beta_data.update_output_desc_y(tensorDescBeta);

  auto add_op = op::Add("add1");
  add_op.set_input_x1(input_x1_data).set_input_x2(input_x2_data);

  auto layernorm_op = op::LayerNorm("layerNorm1");
  layernorm_op.set_input_x(add_op)
      .set_input_gamma(input_gamma_data)
      .set_input_beta(input_beta_data)
      .set_attr_epsilon(1e-5)
      .set_attr_begin_norm_axis(2);

  std::vector<Operator> inputs{input_x1_data, input_x2_data, input_gamma_data, input_beta_data};
  std::vector<Operator> outputs{layernorm_op};
  graph.SetInputs(inputs).SetOutputs(outputs);

  ge::ComputeGraphPtr compute_graph_ptr = ge::GraphUtilsEx::GetComputeGraph(graph);
  auto status = fe::FusionPassTestUtils::InferShapeAndType(compute_graph_ptr);
  EXPECT_EQ(status, SUCCESS);
  status = fe::FusionPassTestUtils::RunGraphFusionPass("AddLayerNormFusionPass", fe::BUILT_IN_GRAPH_PASS,
                                                       *compute_graph_ptr);
  EXPECT_EQ(status, fe::NOT_CHANGED);
  bool findAddLayerNorm = false;
  for (auto node : compute_graph_ptr->GetAllNodes()) {
    if (node->GetType() == "AddLayerNorm") {
      findAddLayerNorm = true;
    }
  }
  EXPECT_EQ(findAddLayerNorm, false);
}

TEST_F(add_layer_norm_fusion_test, add_layer_norm_fusion_third_patten) {
  // set soc_version
  fe::PlatformInfo platform_info;
  fe::OptionalInfo opti_compilation_info;
  platform_info.soc_info.ai_core_cnt = 40;
  opti_compilation_info.soc_version = "Ascend910_93";
  platform_info.str_info.short_soc_version = "Ascend910_93";
  fe::PlatformInfoManager::Instance().platform_info_map_["Ascend910_93"] = platform_info;
  fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(opti_compilation_info);

  ge::Graph graph("add_layer_norm_fusion_third_patten");

  auto input_x1_data = op::Data("input_x1_data").set_attr_index(0);
  auto input_x2_data = op::Data("input_x2_data").set_attr_index(1);
  auto input_x3_data = op::Data("input_x3_data").set_attr_index(2);
  auto input_gamma_data = op::Data("input_gamma_data").set_attr_index(3);
  auto input_beta_data = op::Data("input_beta_data").set_attr_index(4);

  std::vector<int64_t> dims_x{1, 128, 256};
  std::vector<int64_t> dims_gamma{256};
  ge::Shape shape_x(dims_x);
  ge::Shape shape_bias_gamma(dims_gamma);
  ge::TensorDesc tensorDescX1(shape_x, FORMAT_ND, DT_FLOAT16);
  ge::TensorDesc tensorDescX2(shape_x, FORMAT_ND, DT_FLOAT16);
  ge::TensorDesc tensorDescX3(shape_bias_gamma, FORMAT_ND, DT_FLOAT16);
  ge::TensorDesc tensorDescGamma(shape_bias_gamma, FORMAT_ND, DT_FLOAT);
  ge::TensorDesc tensorDescBeta(shape_bias_gamma, FORMAT_ND, DT_FLOAT);

  input_x1_data.update_input_desc_x(tensorDescX1);
  input_x1_data.update_output_desc_y(tensorDescX1);

  input_x2_data.update_input_desc_x(tensorDescX2);
  input_x2_data.update_output_desc_y(tensorDescX2);

  input_x3_data.update_input_desc_x(tensorDescX3);
  input_x3_data.update_output_desc_y(tensorDescX3);

  input_gamma_data.update_input_desc_x(tensorDescGamma);
  input_gamma_data.update_output_desc_y(tensorDescGamma);

  input_beta_data.update_input_desc_x(tensorDescBeta);
  input_beta_data.update_output_desc_y(tensorDescBeta);

  auto bias_add_op = op::Add("add1");
  bias_add_op.set_input_x1(input_x2_data).set_input_x2(input_x3_data);

  auto add_op = op::Add("add2");
  add_op.set_input_x1(input_x1_data).set_input_x2(bias_add_op);

  auto cast_op = op::Cast("cast1");
  cast_op.set_input_x(add_op);
  cast_op.set_attr_dst_type(DT_FLOAT);

  // must be layernorm v3
  auto layernorm_op = op::LayerNormV3("layerNorm1");
  layernorm_op.set_input_x(cast_op)
      .set_input_gamma(input_gamma_data)
      .set_input_beta(input_beta_data)
      .set_attr_epsilon(1e-5)
      .set_attr_begin_norm_axis(2);

  auto cast_y_op = op::Cast("cast2");
  cast_y_op.set_input_x_by_name(layernorm_op, "y");
  cast_y_op.set_attr_dst_type(DT_FLOAT16);

  std::vector<Operator> inputs{input_x1_data, input_x2_data, input_x3_data, input_gamma_data, input_beta_data};
  std::vector<Operator> outputs{cast_y_op, add_op, cast_op};
  graph.SetInputs(inputs).SetOutputs(outputs);

  auto options = ge::GetThreadLocalContext().GetAllGraphOptions();
  options["ge.graphRunMode"] = "0";
  ge::GetThreadLocalContext().SetGraphOption(options);

  ge::ComputeGraphPtr compute_graph_ptr = ge::GraphUtilsEx::GetComputeGraph(graph);
  auto status = fe::FusionPassTestUtils::InferShapeAndType(compute_graph_ptr);
  EXPECT_EQ(status, SUCCESS);
  status = fe::FusionPassTestUtils::RunGraphFusionPass("AddLayerNormFusionPass", fe::BUILT_IN_GRAPH_PASS, *compute_graph_ptr);
  EXPECT_EQ(status, SUCCESS);

  bool findAddLayerNorm = false;
  for (auto node : compute_graph_ptr->GetAllNodes()) {
    if (node->GetType() == "AddLayerNorm") {
      findAddLayerNorm = true;
    }
  }
  EXPECT_EQ(findAddLayerNorm, true);
}

TEST_F(add_layer_norm_fusion_test, add_layer_norm_fusion_third_patten_with_x_cast) {
  // set soc_version
  fe::PlatformInfo platform_info;
  fe::OptionalInfo opti_compilation_info;
  platform_info.soc_info.ai_core_cnt = 40;
  opti_compilation_info.soc_version = "Ascend910_93";
  platform_info.str_info.short_soc_version = "Ascend910_93";
  fe::PlatformInfoManager::Instance().platform_info_map_["Ascend910_93"] = platform_info;
  fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(opti_compilation_info);

  ge::Graph graph("add_layer_norm_fusion_third_patten");

  auto input_x1_data = op::Data("input_x1_data").set_attr_index(0);
  auto input_x2_data = op::Data("input_x2_data").set_attr_index(1);
  auto input_x3_data = op::Data("input_x3_data").set_attr_index(2);
  auto input_gamma_data = op::Data("input_gamma_data").set_attr_index(3);
  auto input_beta_data = op::Data("input_beta_data").set_attr_index(4);

  std::vector<int64_t> dims_x{1, 128, 256};
  std::vector<int64_t> dims_gamma{256};
  ge::Shape shape_x(dims_x);
  ge::Shape shape_bias_gamma(dims_gamma);
  ge::TensorDesc tensorDescX1(shape_x, FORMAT_ND, DT_FLOAT16);
  ge::TensorDesc tensorDescX2(shape_x, FORMAT_ND, DT_FLOAT16);
  ge::TensorDesc tensorDescX3(shape_bias_gamma, FORMAT_ND, DT_FLOAT16);
  ge::TensorDesc tensorDescGamma(shape_bias_gamma, FORMAT_ND, DT_FLOAT);
  ge::TensorDesc tensorDescBeta(shape_bias_gamma, FORMAT_ND, DT_FLOAT);

  input_x1_data.update_input_desc_x(tensorDescX1);
  input_x1_data.update_output_desc_y(tensorDescX1);

  input_x2_data.update_input_desc_x(tensorDescX2);
  input_x2_data.update_output_desc_y(tensorDescX2);

  input_x3_data.update_input_desc_x(tensorDescX3);
  input_x3_data.update_output_desc_y(tensorDescX3);

  input_gamma_data.update_input_desc_x(tensorDescGamma);
  input_gamma_data.update_output_desc_y(tensorDescGamma);

  input_beta_data.update_input_desc_x(tensorDescBeta);
  input_beta_data.update_output_desc_y(tensorDescBeta);

  auto bias_add_op = op::Add("add1");
  bias_add_op.set_input_x1(input_x2_data).set_input_x2(input_x3_data);

  auto add_op = op::Add("add2");
  add_op.set_input_x1(input_x1_data).set_input_x2(bias_add_op);

  auto cast_op = op::Cast("cast1");
  cast_op.set_input_x(add_op);
  cast_op.set_attr_dst_type(DT_FLOAT);

  // cast have muti out
  auto add_op_other = op::Add("add3");
  add_op_other.set_input_x1(cast_op).set_input_x2(cast_op);

  auto layernorm_op = op::LayerNormV3("layerNorm1");
  layernorm_op.set_input_x(cast_op)
      .set_input_gamma(input_gamma_data)
      .set_input_beta(input_beta_data)
      .set_attr_epsilon(1e-5)
      .set_attr_begin_norm_axis(2);

  auto cast_y_op = op::Cast("cast2");
  cast_y_op.set_input_x_by_name(layernorm_op, "y");
  cast_y_op.set_attr_dst_type(DT_FLOAT16);

  std::vector<Operator> inputs{input_x1_data, input_x2_data, input_x3_data, input_gamma_data, input_beta_data};
  std::vector<Operator> outputs{cast_y_op, add_op, add_op_other};
  graph.SetInputs(inputs).SetOutputs(outputs);

  auto options = ge::GetThreadLocalContext().GetAllGraphOptions();
  options["ge.graphRunMode"] = "0";
  ge::GetThreadLocalContext().SetGraphOption(options);

  ge::ComputeGraphPtr compute_graph_ptr = ge::GraphUtilsEx::GetComputeGraph(graph);
  auto status = fe::FusionPassTestUtils::InferShapeAndType(compute_graph_ptr);
  EXPECT_EQ(status, SUCCESS);
  status = fe::FusionPassTestUtils::RunGraphFusionPass("AddLayerNormFusionPass", fe::BUILT_IN_GRAPH_PASS, *compute_graph_ptr);
  EXPECT_EQ(status, SUCCESS);

  bool findAddLayerNorm = false;
  for (auto node : compute_graph_ptr->GetAllNodes()) {
    if (node->GetType() == "AddLayerNorm") {
      findAddLayerNorm = true;
    }
  }
  EXPECT_EQ(findAddLayerNorm, true);
}

TEST_F(add_layer_norm_fusion_test, add_layer_norm_fusion_test_david) {
  // set soc_version
  fe::PlatformInfo platform_info;
  fe::OptionalInfo opti_compilation_info;
  platform_info.soc_info.ai_core_cnt = 40;
  opti_compilation_info.soc_version = "Ascend910_9589";
  platform_info.str_info.short_soc_version = "Ascend910_95";
  fe::PlatformInfoManager::Instance().platform_info_map_["Ascend910_9589"] = platform_info;
  fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(opti_compilation_info);

  ge::Graph graph("add_layer_norm_fusion_test_david");

  auto input_x1_data = op::Data("input_x1_data").set_attr_index(0);;
  auto input_x2_data = op::Data("input_x2_data").set_attr_index(1);;
  auto input_gamma_data = op::Data("input_gamma_data").set_attr_index(2);;
  auto input_beta_data = op::Data("input_beta_data").set_attr_index(3);;

  std::vector<int64_t> dims_x{1, 128, 256};
  std::vector<int64_t> dims_gamma{256};
  ge::Shape shape_x(dims_x);
  ge::Shape shape_gamma(dims_gamma);
  ge::TensorDesc tensorDescX1(shape_x, FORMAT_ND, DT_FLOAT);
  ge::TensorDesc tensorDescX2(shape_x, FORMAT_ND, DT_FLOAT);
  ge::TensorDesc tensorDescGamma(shape_gamma, FORMAT_ND, DT_FLOAT);
  ge::TensorDesc tensorDescBeta(shape_gamma, FORMAT_ND, DT_FLOAT);

  input_x1_data.update_input_desc_x(tensorDescX1);
  input_x1_data.update_output_desc_y(tensorDescX1);

  input_x2_data.update_input_desc_x(tensorDescX2);
  input_x2_data.update_output_desc_y(tensorDescX2);

  input_gamma_data.update_input_desc_x(tensorDescGamma);
  input_gamma_data.update_output_desc_y(tensorDescGamma);

  input_beta_data.update_input_desc_x(tensorDescBeta);
  input_beta_data.update_output_desc_y(tensorDescBeta);

  auto add_op = op::Add("add1");
  add_op.set_input_x1(input_x1_data).set_input_x2(input_x2_data);

  auto layernorm_op = op::LayerNorm("layerNorm1");
  layernorm_op.set_input_x(add_op)
      .set_input_gamma(input_gamma_data)
      .set_input_beta(input_beta_data)
      .set_attr_epsilon(1e-5)
      .set_attr_begin_norm_axis(2);

  std::vector<Operator> inputs{input_x1_data, input_x2_data, input_gamma_data, input_beta_data};
  std::vector<Operator> outputs{layernorm_op};
  graph.SetInputs(inputs).SetOutputs(outputs);

  ge::ComputeGraphPtr compute_graph_ptr = ge::GraphUtilsEx::GetComputeGraph(graph);
  auto status = fe::FusionPassTestUtils::InferShapeAndType(compute_graph_ptr);
  EXPECT_EQ(status, SUCCESS);
  status = fe::FusionPassTestUtils::RunGraphFusionPass("AddLayerNormFusionPass", fe::BUILT_IN_GRAPH_PASS,
                                                       *compute_graph_ptr);
  EXPECT_EQ(status, fe::NOT_CHANGED);
  bool findAddLayerNorm = false;
  for (auto node : compute_graph_ptr->GetAllNodes()) {
    if (node->GetType() == "AddLayerNorm") {
      findAddLayerNorm = true;
    }
  }
  EXPECT_EQ(findAddLayerNorm, false);
}

// TEST_F(add_layer_norm_fusion_test, add_layer_norm_fusion_test_v4_1) {
//   // set soc_version
//   std::string soc = "Ascend910_95";
//   fe::Configuration::Instance("AIcoreEngine").soc_version_ = soc;
//   fe::PlatformInfo platformInfo;
//   platformInfo.str_info.short_soc_version = soc;
//   fe::OptionalInfo optiCompilationInfo;
//   optiCompilationInfo.soc_version = soc;
//   fe::PlatformInfoManager::Instance().platform_info_map_[soc] = platformInfo;
//   fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);

//   ge::Graph graph("add_layer_norm_fusion_test_v4_1");

//   auto input_x1_data = op::Data("input_x1_data");
//   auto input_x2_data = op::Data("input_x2_data");
//   auto input_gamma_data = op::Data("input_gamma_data");
//   auto input_beta_data = op::Data("input_beta_data");

//   std::vector<int64_t> dims_x{1, 128, 256};
//   std::vector<int64_t> dims_gamma{256};
//   ge::Shape shape_x(dims_x);
//   ge::Shape shape_gamma(dims_gamma);
//   ge::TensorDesc tensorDescX1(shape_x, FORMAT_ND, DT_FLOAT16);
//   ge::TensorDesc tensorDescX2(shape_x, FORMAT_ND, DT_FLOAT16);
//   ge::TensorDesc tensorDescGamma(shape_gamma, FORMAT_ND, DT_FLOAT16);
//   ge::TensorDesc tensorDescBeta(shape_gamma, FORMAT_ND, DT_FLOAT16);

//   input_x1_data.update_input_desc_x(tensorDescX1);
//   input_x1_data.update_output_desc_y(tensorDescX1);

//   input_x2_data.update_input_desc_x(tensorDescX2);
//   input_x2_data.update_output_desc_y(tensorDescX2);

//   input_gamma_data.update_input_desc_x(tensorDescGamma);
//   input_gamma_data.update_output_desc_y(tensorDescGamma);

//   input_beta_data.update_input_desc_x(tensorDescBeta);
//   input_beta_data.update_output_desc_y(tensorDescBeta);

//   auto sum_const = op::Constant("sum_const");
//   Tensor sum_consttensor;
//   int64_t * dataValue1 = new int64_t[1];
//   * dataValue1 = 256;
//   sum_consttensor.SetTensorDesc(TensorDesc(ge::Shape({1}), ge::FORMAT_ND, ge::DT_INT64));
//   sum_consttensor.SetData((uint8_t*)dataValue1, 1 * sizeof(int64_t));
//   sum_const.set_attr_value(sum_consttensor);
//   delete []dataValue1;

//   auto add_op = op::Add("add_0");
//   add_op.set_input_x1(input_x1_data).set_input_x2(input_x2_data);

//   auto layernorm_op = op::LayerNormV4("layerNormv4_1");
//   layernorm_op.set_input_x(add_op)
//       .set_input_normalized_shape(sum_const)
//       .set_input_gamma(input_gamma_data)
//       .set_input_beta(input_beta_data)
//       .set_attr_epsilon(1e-5);

//   std::vector<Operator> inputs{input_x1_data, input_x2_data, sum_const, input_gamma_data, input_beta_data};
//   std::vector<Operator> outputs{layernorm_op};
//   graph.SetInputs(inputs).SetOutputs(outputs);

//   ge::ComputeGraphPtr compute_graph_ptr = ge::GraphUtilsEx::GetComputeGraph(graph);
//   auto status = fe::FusionPassTestUtils::InferShapeAndType(compute_graph_ptr);
//   EXPECT_EQ(status, SUCCESS);
//   status = fe::FusionPassTestUtils::RunGraphFusionPass("AddLayerNormFusionPass", fe::BUILT_IN_GRAPH_PASS,
//                                                        *compute_graph_ptr);
//   EXPECT_EQ(status, SUCCESS);
//   bool findAddLayerNorm = false;
//   bool findFill = false;
//   bool findLayerNormV4 = false;
//   for (auto node : compute_graph_ptr->GetAllNodes()) {
//     if (node->GetType() == "AddLayerNorm") {
//       findAddLayerNorm = true;
//     }
//     if (node->GetType() == "Fill") {
//       findFill = true;
//     }
//     if (node->GetType() == "LayerNormV4") {
//       findLayerNormV4 = true;
//     }
//   }
//   EXPECT_EQ(findAddLayerNorm, true);
//   EXPECT_EQ(findFill, false);
//   EXPECT_EQ(findLayerNormV4, false);
// }

// TEST_F(add_layer_norm_fusion_test, add_layer_norm_fusion_test_v4_2) {
//   // set soc_version
//   std::string soc = "Ascend910_95";
//   fe::Configuration::Instance("AIcoreEngine").soc_version_ = soc;
//   fe::PlatformInfo platformInfo;
//   platformInfo.str_info.short_soc_version = soc;
//   fe::OptionalInfo optiCompilationInfo;
//   optiCompilationInfo.soc_version = soc;
//   fe::PlatformInfoManager::Instance().platform_info_map_[soc] = platformInfo;
//   fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);

//   ge::Graph graph("add_layer_norm_fusion_test_v4_2");

//   auto input_x1_data = op::Data("input_x1_data");
//   auto input_x2_data = op::Data("input_x2_data");
//   auto input_gamma_data = op::Data("input_gamma_data");

//   std::vector<int64_t> dims_x{1, 128, 256};
//   std::vector<int64_t> dims_gamma{256};
//   ge::Shape shape_x(dims_x);
//   ge::Shape shape_gamma(dims_gamma);
//   ge::TensorDesc tensorDescX1(shape_x, FORMAT_ND, DT_FLOAT16);
//   ge::TensorDesc tensorDescX2(shape_x, FORMAT_ND, DT_FLOAT16);
//   ge::TensorDesc tensorDescGamma(shape_gamma, FORMAT_ND, DT_FLOAT16);

//   input_x1_data.update_input_desc_x(tensorDescX1);
//   input_x1_data.update_output_desc_y(tensorDescX1);

//   input_x2_data.update_input_desc_x(tensorDescX2);
//   input_x2_data.update_output_desc_y(tensorDescX2);

//   input_gamma_data.update_input_desc_x(tensorDescGamma);
//   input_gamma_data.update_output_desc_y(tensorDescGamma);

//   auto sum_const = op::Constant("sum_const");
//   Tensor sum_consttensor;
//   int64_t * dataValue1 = new int64_t[1];
//   * dataValue1 = 256;
//   sum_consttensor.SetTensorDesc(TensorDesc(ge::Shape({1}), ge::FORMAT_ND, ge::DT_INT64));
//   sum_consttensor.SetData((uint8_t*)dataValue1, 1 * sizeof(int64_t));
//   sum_const.set_attr_value(sum_consttensor);
//   delete []dataValue1;


//   auto add_op = op::Add("add_0");
//   add_op.set_input_x1(input_x1_data).set_input_x2(input_x2_data);

//   auto layernorm_op = op::LayerNormV4("layerNormv4_1");
//   layernorm_op.set_input_x(add_op)
//       .set_input_normalized_shape(sum_const)
//       .set_input_gamma(input_gamma_data)
//       .set_attr_epsilon(1e-5);

//   std::vector<Operator> inputs{input_x1_data, input_x2_data, sum_const, input_gamma_data};
//   std::vector<Operator> outputs{layernorm_op};
//   graph.SetInputs(inputs).SetOutputs(outputs);

//   ge::ComputeGraphPtr compute_graph_ptr = ge::GraphUtilsEx::GetComputeGraph(graph);
//   auto status = fe::FusionPassTestUtils::InferShapeAndType(compute_graph_ptr);
//   EXPECT_EQ(status, SUCCESS);
//   status = fe::FusionPassTestUtils::RunGraphFusionPass("AddLayerNormFusionPass", fe::BUILT_IN_GRAPH_PASS,
//                                                        *compute_graph_ptr);
//   EXPECT_EQ(status, SUCCESS);
//   bool findAddLayerNorm = false;
//   bool findFill = false;
//   bool findLayerNormV4 = false;
//   for (auto node : compute_graph_ptr->GetAllNodes()) {
//     if (node->GetType() == "AddLayerNorm") {
//       findAddLayerNorm = true;
//     }
//     if (node->GetType() == "Fill") {
//       findFill = true;
//     }
//     if (node->GetType() == "LayerNormV4") {
//       findLayerNormV4 = true;
//     }
//   }
//   EXPECT_EQ(findAddLayerNorm, true);
//   EXPECT_EQ(findFill, true);
//   EXPECT_EQ(findLayerNormV4, false);
// }

// TEST_F(add_layer_norm_fusion_test, add_layer_norm_fusion_test_v4_3) {
//   // set soc_version
//   std::string soc = "Ascend910_95";
//   fe::Configuration::Instance("AIcoreEngine").soc_version_ = soc;
//   fe::PlatformInfo platformInfo;
//   platformInfo.str_info.short_soc_version = soc;
//   fe::OptionalInfo optiCompilationInfo;
//   optiCompilationInfo.soc_version = soc;
//   fe::PlatformInfoManager::Instance().platform_info_map_[soc] = platformInfo;
//   fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);

//   ge::Graph graph("add_layer_norm_fusion_test_v4_3");

//   auto input_x1_data = op::Data("input_x1_data");
//   auto input_x2_data = op::Data("input_x2_data");
//   auto input_beta_data = op::Data("input_beta_data");

//   std::vector<int64_t> dims_x{1, 128, 256};
//   std::vector<int64_t> dims_gamma{256};
//   ge::Shape shape_x(dims_x);
//   ge::Shape shape_gamma(dims_gamma);
//   ge::TensorDesc tensorDescX1(shape_x, FORMAT_ND, DT_FLOAT16);
//   ge::TensorDesc tensorDescX2(shape_x, FORMAT_ND, DT_FLOAT16);
//   ge::TensorDesc tensorDescBeta(shape_gamma, FORMAT_ND, DT_FLOAT16);

//   input_x1_data.update_input_desc_x(tensorDescX1);
//   input_x1_data.update_output_desc_y(tensorDescX1);

//   input_x2_data.update_input_desc_x(tensorDescX2);
//   input_x2_data.update_output_desc_y(tensorDescX2);

//   input_beta_data.update_input_desc_x(tensorDescBeta);
//   input_beta_data.update_output_desc_y(tensorDescBeta);

//   auto sum_const = op::Constant("sum_const");
//   Tensor sum_consttensor;
//   int64_t * dataValue1 = new int64_t[1];
//   * dataValue1 = 256;
//   sum_consttensor.SetTensorDesc(TensorDesc(ge::Shape({1}), ge::FORMAT_ND, ge::DT_INT64));
//   sum_consttensor.SetData((uint8_t*)dataValue1, 1 * sizeof(int64_t));
//   sum_const.set_attr_value(sum_consttensor);
//   delete []dataValue1;

//   auto add_op = op::Add("add_0");
//   add_op.set_input_x1(input_x1_data).set_input_x2(input_x2_data);

//   auto layernorm_op = op::LayerNormV4("layerNormv4_1");
//   layernorm_op.set_input_x(add_op)
//       .set_input_normalized_shape(sum_const)
//       .set_input_beta(input_beta_data)
//       .set_attr_epsilon(1e-5);

//   std::vector<Operator> inputs{input_x1_data, input_x2_data, sum_const, input_beta_data};
//   std::vector<Operator> outputs{layernorm_op};
//   graph.SetInputs(inputs).SetOutputs(outputs);

//   ge::ComputeGraphPtr compute_graph_ptr = ge::GraphUtilsEx::GetComputeGraph(graph);
//   auto status = fe::FusionPassTestUtils::InferShapeAndType(compute_graph_ptr);
//   EXPECT_EQ(status, SUCCESS);
//   status = fe::FusionPassTestUtils::RunGraphFusionPass("AddLayerNormFusionPass", fe::BUILT_IN_GRAPH_PASS,
//                                                        *compute_graph_ptr);
//   EXPECT_EQ(status, SUCCESS);
//   bool findAddLayerNorm = false;
//   bool findFill = false;
//   bool findLayerNormV4 = false;
//   for (auto node : compute_graph_ptr->GetAllNodes()) {
//     if (node->GetType() == "AddLayerNorm") {
//       findAddLayerNorm = true;
//     }
//     if (node->GetType() == "Fill") {
//       findFill = true;
//     }
//     if (node->GetType() == "LayerNormV4") {
//       findLayerNormV4 = true;
//     }
//   }
//   EXPECT_EQ(findAddLayerNorm, true);
//   EXPECT_EQ(findFill, true);
//   EXPECT_EQ(findLayerNormV4, false);
// }

TEST_F(add_layer_norm_fusion_test, add_layer_norm_fusion_test_v4_4) {
  // set soc_version
  std::string soc = "Ascend910_95";
  fe::Configuration::Instance("AIcoreEngine").soc_version_ = soc;
  fe::PlatformInfo platformInfo;
  platformInfo.str_info.short_soc_version = soc;
  fe::OptionalInfo optiCompilationInfo;
  optiCompilationInfo.soc_version = soc;
  fe::PlatformInfoManager::Instance().platform_info_map_[soc] = platformInfo;
  fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);

  ge::Graph graph("add_layer_norm_fusion_test_v4_4");

  auto input_x1_data = op::Data("input_x1_data");
  auto input_x2_data = op::Data("input_x2_data");

  std::vector<int64_t> dims_x{1, 128, 256};
  ge::Shape shape_x(dims_x);
  ge::TensorDesc tensorDescX1(shape_x, FORMAT_ND, DT_FLOAT16);
  ge::TensorDesc tensorDescX2(shape_x, FORMAT_ND, DT_FLOAT16);

  input_x1_data.update_input_desc_x(tensorDescX1);
  input_x1_data.update_output_desc_y(tensorDescX1);

  input_x2_data.update_input_desc_x(tensorDescX2);
  input_x2_data.update_output_desc_y(tensorDescX2);

  auto sum_const = op::Constant("sum_const");
  Tensor sum_consttensor;
  int64_t * dataValue1 = new int64_t[1];
  * dataValue1 = 256;
  sum_consttensor.SetTensorDesc(TensorDesc(ge::Shape({1}), ge::FORMAT_ND, ge::DT_INT64));
  sum_consttensor.SetData((uint8_t*)dataValue1, 1 * sizeof(int64_t));
  sum_const.set_attr_value(sum_consttensor);
  delete []dataValue1;

  auto add_op = op::Add("add_0");
  add_op.set_input_x1(input_x1_data).set_input_x2(input_x2_data);

  auto layernorm_op = op::LayerNormV4("layerNormv4_1");
  layernorm_op.set_input_x(add_op)
      .set_input_normalized_shape(sum_const)
      .set_attr_epsilon(1e-5);

  std::vector<Operator> inputs{input_x1_data, input_x2_data, sum_const};
  std::vector<Operator> outputs{layernorm_op};
  graph.SetInputs(inputs).SetOutputs(outputs);

  ge::ComputeGraphPtr compute_graph_ptr = ge::GraphUtilsEx::GetComputeGraph(graph);
  auto status = fe::FusionPassTestUtils::InferShapeAndType(compute_graph_ptr);
  status = fe::FusionPassTestUtils::RunGraphFusionPass("AddLayerNormFusionPass", fe::BUILT_IN_GRAPH_PASS,
                                                       *compute_graph_ptr);
  EXPECT_EQ(status, SUCCESS);
  bool findAddLayerNorm = false;
  bool findFill = false;
  bool findLayerNormV4 = false;
  for (auto node : compute_graph_ptr->GetAllNodes()) {
    if (node->GetType() == "AddLayerNorm") {
      findAddLayerNorm = true;
    }
    if (node->GetType() == "Fill") {
      findFill = true;
    }
    if (node->GetType() == "LayerNormV4") {
      findLayerNormV4 = true;
    }
  }
  EXPECT_EQ(findAddLayerNorm, true);
  EXPECT_EQ(findFill, true);
  EXPECT_EQ(findLayerNormV4, false);
}

TEST_F(add_layer_norm_fusion_test, add_layer_norm_fusion_test_v4_5) {
  // set soc_version
  std::string soc = "Ascend910_95";
  fe::Configuration::Instance("AIcoreEngine").soc_version_ = soc;
  fe::PlatformInfo platformInfo;
  platformInfo.str_info.short_soc_version = soc;
  fe::OptionalInfo optiCompilationInfo;
  optiCompilationInfo.soc_version = soc;
  fe::PlatformInfoManager::Instance().platform_info_map_[soc] = platformInfo;
  fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);

  ge::Graph graph("add_layer_norm_fusion_test_v4_5");

  auto input_x1_data = op::Data("input_x1_data");
  auto input_x2_data = op::Data("input_x2_data");

  std::vector<int64_t> dims_x{1, 128, 256};
  ge::Shape shape_x(dims_x);
  ge::TensorDesc tensorDescX1(shape_x, FORMAT_ND, DT_FLOAT16);
  ge::TensorDesc tensorDescX2(shape_x, FORMAT_ND, DT_FLOAT16);

  input_x1_data.update_input_desc_x(tensorDescX1);
  input_x1_data.update_output_desc_y(tensorDescX1);

  input_x2_data.update_input_desc_x(tensorDescX2);
  input_x2_data.update_output_desc_y(tensorDescX2);

  auto sum_const = op::Constant("sum_const");
  Tensor sum_consttensor;
  int64_t * dataValue1 = new int64_t[1];
  * dataValue1 = 512;
  sum_consttensor.SetTensorDesc(TensorDesc(ge::Shape({1}), ge::FORMAT_ND, ge::DT_INT64));
  sum_consttensor.SetData((uint8_t*)dataValue1, 1 * sizeof(int64_t));
  sum_const.set_attr_value(sum_consttensor);
  delete []dataValue1;

  auto add_op = op::Add("add_0");
  add_op.set_input_x1(input_x1_data).set_input_x2(input_x2_data);

  auto layernorm_op = op::LayerNormV4("layerNormv4_1");
  layernorm_op.set_input_x(add_op)
      .set_input_normalized_shape(sum_const)
      .set_attr_epsilon(1e-5);

  std::vector<Operator> inputs{input_x1_data, input_x2_data, sum_const};
  std::vector<Operator> outputs{layernorm_op};
  graph.SetInputs(inputs).SetOutputs(outputs);

  ge::ComputeGraphPtr compute_graph_ptr = ge::GraphUtilsEx::GetComputeGraph(graph);
  auto status = fe::FusionPassTestUtils::InferShapeAndType(compute_graph_ptr);
  status = fe::FusionPassTestUtils::RunGraphFusionPass("AddLayerNormFusionPass", fe::BUILT_IN_GRAPH_PASS,
                                                       *compute_graph_ptr);
  EXPECT_EQ(status, fe::NOT_CHANGED);
  bool findAddLayerNorm = false;
  bool findFill = false;
  bool findLayerNormV4 = false;
  for (auto node : compute_graph_ptr->GetAllNodes()) {
    if (node->GetType() == "AddLayerNorm") {
      findAddLayerNorm = true;
    }
    if (node->GetType() == "Fill") {
      findFill = true;
    }
    if (node->GetType() == "LayerNormV4") {
      findLayerNormV4 = true;
    }
  }
  EXPECT_EQ(findAddLayerNorm, false);
  EXPECT_EQ(findFill, false);
  EXPECT_EQ(findLayerNormV4, true);
}

// TEST_F(add_layer_norm_fusion_test, add_layer_norm_fusion_test_v4_6) {
//   // set soc_version
//   std::string soc = "Ascend910_95";
//   fe::Configuration::Instance("AIcoreEngine").soc_version_ = soc;
//   fe::PlatformInfo platformInfo;
//   platformInfo.str_info.short_soc_version = soc;
//   fe::OptionalInfo optiCompilationInfo;
//   optiCompilationInfo.soc_version = soc;
//   fe::PlatformInfoManager::Instance().platform_info_map_[soc] = platformInfo;
//   fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);

//   ge::Graph graph("add_layer_norm_fusion_test_6");

//   auto input_x1_data = op::Data("input_x1_data");
//   auto input_x2_data = op::Data("input_x2_data");
//   auto input_gamma_data = op::Data("input_gamma_data");
//   auto input_beta_data = op::Data("input_beta_data");

//   std::vector<int64_t> dims_x{1, 128, 256};
//   std::vector<int64_t> dims_gamma{256};
//   ge::Shape shape_x(dims_x);
//   ge::Shape shape_gamma(dims_gamma);
//   ge::TensorDesc tensorDescX1(shape_x, FORMAT_ND, DT_FLOAT16);
//   ge::TensorDesc tensorDescX2(shape_x, FORMAT_ND, DT_FLOAT16);
//   ge::TensorDesc tensorDescGamma(shape_gamma, FORMAT_ND, DT_FLOAT);
//   ge::TensorDesc tensorDescBeta(shape_gamma, FORMAT_ND, DT_FLOAT);

//   input_x1_data.update_input_desc_x(tensorDescX1);
//   input_x1_data.update_output_desc_y(tensorDescX1);

//   input_x2_data.update_input_desc_x(tensorDescX2);
//   input_x2_data.update_output_desc_y(tensorDescX2);

//   input_gamma_data.update_input_desc_x(tensorDescGamma);
//   input_gamma_data.update_output_desc_y(tensorDescGamma);

//   input_beta_data.update_input_desc_x(tensorDescBeta);
//   input_beta_data.update_output_desc_y(tensorDescBeta);

//   auto sum_const = op::Constant("sum_const");
//   Tensor sum_consttensor;
//   int64_t * dataValue1 = new int64_t[1];
//   * dataValue1 = 256;
//   sum_consttensor.SetTensorDesc(TensorDesc(ge::Shape({1}), ge::FORMAT_ND, ge::DT_INT64));
//   sum_consttensor.SetData((uint8_t*)dataValue1, 1 * sizeof(int64_t));
//   sum_const.set_attr_value(sum_consttensor);
//   delete []dataValue1;

//   auto add_op = op::Add("add_0");
//   add_op.set_input_x1(input_x1_data).set_input_x2(input_x2_data);

//   auto add_op2 = op::Add("add_1");
//   add_op2.set_input_x1(add_op).set_input_x2(input_x2_data);

//   auto cast_op = op::Cast("cast_2");
//   cast_op.set_input_x(add_op2);
//   cast_op.set_attr_dst_type(DT_FLOAT);

//   auto layernorm_op = op::LayerNormV4("layerNormv4_3");
//   layernorm_op.set_input_x(add_op2)
//       .set_input_normalized_shape(sum_const)
//       .set_input_gamma(input_gamma_data)
//       .set_input_beta(input_beta_data)
//       .set_attr_epsilon(1e-5);

//   std::vector<Operator> inputs{input_x1_data, input_x2_data, sum_const, input_gamma_data, input_beta_data};
//   std::vector<Operator> outputs{layernorm_op, add_op2};
//   graph.SetInputs(inputs).SetOutputs(outputs);

//   ge::ComputeGraphPtr compute_graph_ptr = ge::GraphUtilsEx::GetComputeGraph(graph);
//   auto status = fe::FusionPassTestUtils::InferShapeAndType(compute_graph_ptr);
//   EXPECT_EQ(status, SUCCESS);
//   status = fe::FusionPassTestUtils::RunGraphFusionPass("AddLayerNormFusionPass", fe::BUILT_IN_GRAPH_PASS, *compute_graph_ptr);
//   EXPECT_EQ(status, SUCCESS);

//   bool findAddLayerNorm = false;
//   bool findFill = false;
//   bool findLayerNormV4 = false;
//   bool findCast = false;
//   for (auto node : compute_graph_ptr->GetAllNodes()) {
//     if (node->GetType() == "AddLayerNorm") {
//       findAddLayerNorm = true;
//     }
//     if (node->GetType() == "Fill") {
//       findFill = true;
//     }
//     if (node->GetType() == "LayerNormV4") {
//       findLayerNormV4 = true;
//     }
//     if (node->GetType() == "Cast") {
//       findCast = true;
//     }
//   }
//   EXPECT_EQ(findAddLayerNorm, true);
//   EXPECT_EQ(findFill, false);
//   EXPECT_EQ(findLayerNormV4, false);
//   // y cast to fp16
//   EXPECT_EQ(findCast, true);
// }

// TEST_F(add_layer_norm_fusion_test, add_layer_norm_fusion_test_v4_7) {
//   // set soc_version
//   std::string soc = "Ascend910_95";
//   fe::Configuration::Instance("AIcoreEngine").soc_version_ = soc;
//   fe::PlatformInfo platformInfo;
//   platformInfo.str_info.short_soc_version = soc;
//   fe::OptionalInfo optiCompilationInfo;
//   optiCompilationInfo.soc_version = soc;
//   fe::PlatformInfoManager::Instance().platform_info_map_[soc] = platformInfo;
//   fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);

//   ge::Graph graph("add_layer_norm_fusion_test_7");
//   // config precision mode
//   auto options = ge::GetThreadLocalContext().GetAllGraphOptions();
//   options[ge::PRECISION_MODE] = "allow_mix_precision_fp16";
//   ge::GetThreadLocalContext().SetGraphOption(options);

//   auto input_x1_data = op::Data("input_x1_data");
//   auto input_x2_data = op::Data("input_x2_data");

//   std::vector<int64_t> dims_x{1, 128, 256};
//   std::vector<int64_t> dims_gamma{256};
//   ge::Shape shape_x(dims_x);
//   ge::Shape shape_gamma(dims_gamma);
//   ge::TensorDesc tensorDescX1(shape_x, FORMAT_ND, DT_BF16);
//   ge::TensorDesc tensorDescX2(shape_x, FORMAT_ND, DT_FLOAT);

//   input_x1_data.update_input_desc_x(tensorDescX1);
//   input_x1_data.update_output_desc_y(tensorDescX1);

//   input_x2_data.update_input_desc_x(tensorDescX2);
//   input_x2_data.update_output_desc_y(tensorDescX2);

//   auto sum_const = op::Constant("sum_const");
//   Tensor sum_consttensor;
//   int64_t * dataValue1 = new int64_t[1];
//   * dataValue1 = 256;
//   sum_consttensor.SetTensorDesc(TensorDesc(ge::Shape({1}), ge::FORMAT_ND, ge::DT_INT64));
//   sum_consttensor.SetData((uint8_t*)dataValue1, 1 * sizeof(int64_t));
//   sum_const.set_attr_value(sum_consttensor);
//   delete []dataValue1;

//   auto cast_op = op::Cast("cast_0");
//   cast_op.set_input_x(input_x1_data);
//   cast_op.set_attr_dst_type(DT_FLOAT);

//   auto add_op = op::Add("add_1");
//   add_op.set_input_x1(cast_op).set_input_x2(input_x2_data);

//   auto add_op2 = op::Add("add_2");
//   add_op2.set_input_x1(add_op).set_input_x2(input_x2_data);

//   auto layernorm_op = op::LayerNormV4("layerNormv4_3");
//   layernorm_op.set_input_x(add_op)
//       .set_input_normalized_shape(sum_const)
//       .set_attr_epsilon(1e-5);

//   std::vector<Operator> inputs{input_x1_data, input_x2_data, sum_const};
//   std::vector<Operator> outputs{layernorm_op, add_op2};
//   graph.SetInputs(inputs).SetOutputs(outputs);

//   ge::ComputeGraphPtr compute_graph_ptr = ge::GraphUtilsEx::GetComputeGraph(graph);
//   auto status = fe::FusionPassTestUtils::InferShapeAndType(compute_graph_ptr);
//   EXPECT_EQ(status, SUCCESS);
//   status = fe::FusionPassTestUtils::RunGraphFusionPass("AddLayerNormFusionPass", fe::BUILT_IN_GRAPH_PASS,
//                                                        *compute_graph_ptr);
//   EXPECT_EQ(status, SUCCESS);
//   bool findAddLayerNorm = false;
//   bool findFill = false;
//   bool findLayerNormV4 = false;
//   bool findCast = false;
//   for (auto node : compute_graph_ptr->GetAllNodes()) {
//     if (node->GetType() == "AddLayerNorm") {
//       findAddLayerNorm = true;
//     }
//     if (node->GetType() == "Fill") {
//       findFill = true;
//     }
//     if (node->GetType() == "LayerNormV4") {
//       findLayerNormV4 = true;
//     }
//     if (node->GetType() == "Cast") {
//       findCast = true;
//     }
//   }
//   EXPECT_EQ(findAddLayerNorm, true);
//   EXPECT_EQ(findFill, true);
//   EXPECT_EQ(findLayerNormV4, false);
//   EXPECT_EQ(findCast, false);
// }

// TEST_F(add_layer_norm_fusion_test, add_layer_norm_fusion_test_v4_8) {
//   // set soc_version
//   std::string soc = "Ascend910_95";
//   fe::Configuration::Instance("AIcoreEngine").soc_version_ = soc;
//   fe::PlatformInfo platformInfo;
//   platformInfo.str_info.short_soc_version = soc;
//   fe::OptionalInfo optiCompilationInfo;
//   optiCompilationInfo.soc_version = soc;
//   fe::PlatformInfoManager::Instance().platform_info_map_[soc] = platformInfo;
//   fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);

//   ge::Graph graph("add_layer_norm_fusion_test_v4_8");

//   auto input_x1_data = op::Data("input_x1_data");
//   auto input_x2_data = op::Data("input_x2_data");
//   auto input_x3_data = op::Data("input_x3_data");
//   auto input_gamma_data = op::Data("input_gamma_data");
//   auto input_beta_data = op::Data("input_beta_data");

//   std::vector<int64_t> dims_x{1, 128, 256};
//   std::vector<int64_t> dims_gamma{256};
//   ge::Shape shape_x(dims_x);
//   ge::Shape shape_bias_gamma(dims_gamma);
//   ge::TensorDesc tensorDescX1(shape_x, FORMAT_ND, DT_FLOAT16);
//   ge::TensorDesc tensorDescX2(shape_x, FORMAT_ND, DT_FLOAT16);
//   ge::TensorDesc tensorDescX3(shape_bias_gamma, FORMAT_ND, DT_FLOAT16);
//   ge::TensorDesc tensorDescGamma(shape_bias_gamma, FORMAT_ND, DT_FLOAT);
//   ge::TensorDesc tensorDescBeta(shape_bias_gamma, FORMAT_ND, DT_FLOAT);

//   input_x1_data.update_input_desc_x(tensorDescX1);
//   input_x1_data.update_output_desc_y(tensorDescX1);

//   input_x2_data.update_input_desc_x(tensorDescX2);
//   input_x2_data.update_output_desc_y(tensorDescX2);

//   input_x3_data.update_input_desc_x(tensorDescX3);
//   input_x3_data.update_output_desc_y(tensorDescX3);

//   input_gamma_data.update_input_desc_x(tensorDescGamma);
//   input_gamma_data.update_output_desc_y(tensorDescGamma);

//   input_beta_data.update_input_desc_x(tensorDescBeta);
//   input_beta_data.update_output_desc_y(tensorDescBeta);

//   auto bias_add_op = op::Add("add_1");
//   bias_add_op.set_input_x1(input_x2_data).set_input_x2(input_x3_data);

//   auto add_op = op::Add("add_2");
//   add_op.set_input_x1(input_x1_data).set_input_x2(bias_add_op);

//   auto cast_op = op::Cast("cast_3");
//   cast_op.set_input_x(add_op);
//   cast_op.set_attr_dst_type(DT_FLOAT);

//   // cast have muti out
//   auto add_op_other = op::Add("add_4");
//   add_op_other.set_input_x1(cast_op).set_input_x2(cast_op);

//   auto sum_const = op::Constant("sum_const");
//   Tensor sum_consttensor;
//   int64_t * dataValue1 = new int64_t[1];
//   * dataValue1 = 256;
//   sum_consttensor.SetTensorDesc(TensorDesc(ge::Shape({1}), ge::FORMAT_ND, ge::DT_INT64));
//   sum_consttensor.SetData((uint8_t*)dataValue1, 1 * sizeof(int64_t));
//   sum_const.set_attr_value(sum_consttensor);
//   delete []dataValue1;

//   auto layernorm_op = op::LayerNormV4("layerNormv4_5");
//   layernorm_op.set_input_x(cast_op)
//       .set_input_normalized_shape(sum_const)
//       .set_input_gamma(input_gamma_data)
//       .set_input_beta(input_beta_data)
//       .set_attr_epsilon(1e-5);

//   auto cast_y_op = op::Cast("cast_6");
//   cast_y_op.set_input_x_by_name(layernorm_op, "y");
//   cast_y_op.set_attr_dst_type(DT_FLOAT16);

//   std::vector<Operator> inputs{input_x1_data, input_x2_data, input_x3_data, sum_const, input_gamma_data, input_beta_data};
//   std::vector<Operator> outputs{cast_y_op, add_op, add_op_other};
//   graph.SetInputs(inputs).SetOutputs(outputs);

//   auto options = ge::GetThreadLocalContext().GetAllGraphOptions();
//   options["ge.graphRunMode"] = "0";
//   ge::GetThreadLocalContext().SetGraphOption(options);

//   ge::ComputeGraphPtr compute_graph_ptr = ge::GraphUtilsEx::GetComputeGraph(graph);
//   auto status = fe::FusionPassTestUtils::InferShapeAndType(compute_graph_ptr);
//   EXPECT_EQ(status, SUCCESS);
//   status = fe::FusionPassTestUtils::RunGraphFusionPass("AddLayerNormFusionPass", fe::BUILT_IN_GRAPH_PASS, *compute_graph_ptr);
//   EXPECT_EQ(status, SUCCESS);

//   bool findAddLayerNorm = false;
//   bool findFill = false;
//   bool findLayerNormV4 = false;
//   bool findCast = false;
//   for (auto node : compute_graph_ptr->GetAllNodes()) {
//     if (node->GetType() == "AddLayerNorm") {
//       findAddLayerNorm = true;
//     }
//     if (node->GetType() == "Fill") {
//       findFill = true;
//     }
//     if (node->GetType() == "LayerNormV4") {
//       findLayerNormV4 = true;
//     }
//     if (node->GetType() == "Cast") {
//       findCast = true;
//     }
//   }
//   EXPECT_EQ(findAddLayerNorm, true);
//   EXPECT_EQ(findFill, false);
//   EXPECT_EQ(findLayerNormV4, false);
//   EXPECT_EQ(findCast, true);
// }

// TEST_F(add_layer_norm_fusion_test, add_layer_norm_fusion_test_v4_9) {
//   // set soc_version
//   std::string soc = "Ascend910_95";
//   fe::Configuration::Instance("AIcoreEngine").soc_version_ = soc;
//   fe::PlatformInfo platformInfo;
//   platformInfo.str_info.short_soc_version = soc;
//   fe::OptionalInfo optiCompilationInfo;
//   optiCompilationInfo.soc_version = soc;
//   fe::PlatformInfoManager::Instance().platform_info_map_[soc] = platformInfo;
//   fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);

//   ge::Graph graph("add_layer_norm_fusion_test_v4_9");

//   auto input_x1_data = op::Data("input_x1_data");
//   auto input_x2_data = op::Data("input_x2_data");
//   auto input_x3_data = op::Data("input_x3_data");

//   std::vector<int64_t> dims_x{1, 128, 256};
//   std::vector<int64_t> dims_gamma{256};
//   ge::Shape shape_x(dims_x);
//   ge::Shape shape_bias_gamma(dims_gamma);
//   ge::TensorDesc tensorDescX1(shape_x, FORMAT_ND, DT_FLOAT16);
//   ge::TensorDesc tensorDescX2(shape_x, FORMAT_ND, DT_FLOAT16);
//   ge::TensorDesc tensorDescX3(shape_bias_gamma, FORMAT_ND, DT_FLOAT16);

//   input_x1_data.update_input_desc_x(tensorDescX1);
//   input_x1_data.update_output_desc_y(tensorDescX1);

//   input_x2_data.update_input_desc_x(tensorDescX2);
//   input_x2_data.update_output_desc_y(tensorDescX2);

//   input_x3_data.update_input_desc_x(tensorDescX3);
//   input_x3_data.update_output_desc_y(tensorDescX3);

//   auto bias_add_op = op::Add("add_1");
//   bias_add_op.set_input_x1(input_x2_data).set_input_x2(input_x3_data);

//   auto add_op = op::Add("add_2");
//   add_op.set_input_x1(input_x1_data).set_input_x2(bias_add_op);

//   auto cast_op = op::Cast("cast_3");
//   cast_op.set_input_x(add_op);
//   cast_op.set_attr_dst_type(DT_FLOAT);

//   auto sum_const = op::Constant("sum_const");
//   Tensor sum_consttensor;
//   int64_t * dataValue1 = new int64_t[1];
//   * dataValue1 = 256;
//   sum_consttensor.SetTensorDesc(TensorDesc(ge::Shape({1}), ge::FORMAT_ND, ge::DT_INT64));
//   sum_consttensor.SetData((uint8_t*)dataValue1, 1 * sizeof(int64_t));
//   sum_const.set_attr_value(sum_consttensor);
//   delete []dataValue1;

//   auto layernorm_op = op::LayerNormV4("layerNormv4_4");
//   layernorm_op.set_input_x(cast_op)
//       .set_input_normalized_shape(sum_const)
//       .set_attr_epsilon(1e-5);

//   auto cast_y_op = op::Cast("cast_5");
//   cast_y_op.set_input_x_by_name(layernorm_op, "y");
//   cast_y_op.set_attr_dst_type(DT_FLOAT16);

//   std::vector<Operator> inputs{input_x1_data, input_x2_data, input_x3_data, sum_const};
//   std::vector<Operator> outputs{cast_y_op, add_op, cast_op};
//   graph.SetInputs(inputs).SetOutputs(outputs);

//   auto options = ge::GetThreadLocalContext().GetAllGraphOptions();
//   options["ge.graphRunMode"] = "0";
//   ge::GetThreadLocalContext().SetGraphOption(options);

//   ge::ComputeGraphPtr compute_graph_ptr = ge::GraphUtilsEx::GetComputeGraph(graph);
//   auto status = fe::FusionPassTestUtils::InferShapeAndType(compute_graph_ptr);
//   EXPECT_EQ(status, SUCCESS);
//   status = fe::FusionPassTestUtils::RunGraphFusionPass("AddLayerNormFusionPass", fe::BUILT_IN_GRAPH_PASS, *compute_graph_ptr);
//   EXPECT_EQ(status, SUCCESS);

//   bool findAddLayerNorm = false;
//   bool findFill = false;
//   bool findLayerNormV4 = false;
//   bool findCast = false;
//   for (auto node : compute_graph_ptr->GetAllNodes()) {
//     if (node->GetType() == "AddLayerNorm") {
//       findAddLayerNorm = true;
//     }
//     if (node->GetType() == "Fill") {
//       findFill = true;
//     }
//     if (node->GetType() == "LayerNormV4") {
//       findLayerNormV4 = true;
//     }
//     if (node->GetType() == "Cast") {
//       findCast = true;
//     }
//   }
//   EXPECT_EQ(findAddLayerNorm, true);
//   EXPECT_EQ(findFill, true);
//   EXPECT_EQ(findLayerNormV4, false);
//   EXPECT_EQ(findCast, false);
// }
