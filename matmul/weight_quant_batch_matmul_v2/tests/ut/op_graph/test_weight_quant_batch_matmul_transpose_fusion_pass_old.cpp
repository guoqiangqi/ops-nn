#include "array_ops.h"
#include "transformation_ops.h"
#include "fusion_ops.h"
#include "gtest/gtest.h"
#include "graph/compute_graph.h"
#include "graph/graph.h"
#include "graph/utils/op_desc_utils.h"
#include "graph/utils/graph_utils.h"
#include "graph/utils/graph_utils_ex.h"
#include "fusion_pass_test_utils.h"

#define private public
#include "platform/platform_info.h"

using namespace ge;
using namespace op;

class weight_quant_batchmatmul_v2_transpose_fusion_pass_test : public testing::Test {
protected:
    static void SetUpTestCase() {
        std::cout << "weight_quant_batchmatmul_v2_transpose_fusion_pass_test SetUp" << std::endl;
    }

    static void TearDownTestCase() {
        std::cout << "weight_quant_batchmatmul_v2_transpose_fusion_pass_test TearDown" << std::endl;
    }
};

void SetPlatForm() {
  fe::PlatformInfo platform_info;
  fe::OptionalInfo opti_compilation_info;
  platform_info.ai_core_intrinsic_dtype_map["Intrinsic_fix_pipe_l0c2out"] = {"float16"};
  opti_compilation_info.soc_version = "soc_version";
  fe::PlatformInfoManager::Instance().platform_info_map_["soc_version"] = platform_info;
  fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(opti_compilation_info);
}

void SetPlatFormNZ() {
  fe::PlatformInfo platform_info;
  fe::OptionalInfo opti_compilation_info;
  platform_info.ai_core_intrinsic_dtype_map["Intrinsic_fix_pipe_ub2out"] = {"float16"};
  opti_compilation_info.soc_version = "soc_version";
  fe::PlatformInfoManager::Instance().platform_info_map_["soc_version"] = platform_info;
  fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(opti_compilation_info);
}

TEST_F(weight_quant_batchmatmul_v2_transpose_fusion_pass_test, weight_quant_batchmatmul_v2_with_x_transpose) {
  ge::Graph graph("weight_quant_batchmatmul_v2_with_x_transpose");
  //data_x_desc
  auto x_ori_shape = vector<int64_t>({-1, -1});
  std::vector<std::pair<int64_t, int64_t>> x_ori_range = {{1, -1}, {1, -1}};
  ge::TensorDesc x_desc(ge::Shape(x_ori_shape), FORMAT_ND, DT_BF16);
  x_desc.SetOriginFormat(FORMAT_ND);
  x_desc.SetOriginShape(ge::Shape(x_ori_shape));
  x_desc.SetShapeRange(x_ori_range);
  //data_weight_desc
  auto weight_ori_shape = vector<int64_t>({-1, -1});
  std::vector<std::pair<int64_t, int64_t>> weight_ori_range = {{1, -1}, {1, -1}};
  ge::TensorDesc weight_desc(ge::Shape(weight_ori_shape), FORMAT_ND, DT_INT8);
  weight_desc.SetOriginFormat(FORMAT_ND);
  weight_desc.SetOriginShape(ge::Shape(weight_ori_shape));
  weight_desc.SetShapeRange(weight_ori_range);
  //data_antiquant_scale_desc
  auto scale_ori_shape = vector<int64_t>({-1, -1});
  std::vector<std::pair<int64_t, int64_t>> scale_ori_range = {{1, -1}, {1, -1}};
  ge::TensorDesc scale_desc(ge::Shape(scale_ori_shape), FORMAT_ND, DT_BF16);
  scale_desc.SetOriginFormat(FORMAT_ND);
  scale_desc.SetOriginShape(ge::Shape(scale_ori_shape));
  scale_desc.SetShapeRange(scale_ori_range);
  //data_antiquant_offset_desc
  auto offset_ori_shape = vector<int64_t>({-1, -1});
  std::vector<std::pair<int64_t, int64_t>> offset_ori_range = {{1, -1}, {1, -1}};
  ge::TensorDesc offset_desc(ge::Shape(offset_ori_shape), FORMAT_ND, DT_BF16);
  offset_desc.SetOriginFormat(FORMAT_ND);
  offset_desc.SetOriginShape(ge::Shape(offset_ori_shape));
  offset_desc.SetShapeRange(offset_ori_range);

  // data of x, weight, scale and offset
  auto data_x = op::Data("data_x").set_attr_index(0);
  data_x.update_input_desc_x(x_desc);
  data_x.update_output_desc_y(x_desc);
  auto data_weight = op::Data("data_weight").set_attr_index(1);
  data_weight.update_input_desc_x(weight_desc);
  data_weight.update_output_desc_y(weight_desc);
  auto data_scale = op::Data("data_scale").set_attr_index(2);
  data_scale.update_input_desc_x(scale_desc);
  data_scale.update_output_desc_y(scale_desc);
  auto data_offset = op::Data("data_offset").set_attr_index(3);
  data_offset.update_input_desc_x(offset_desc);
  data_offset.update_output_desc_y(offset_desc);

  // node of transpose_x
  ge::Tensor transpose_perm_tensor;
  auto perm_shape = vector<int64_t>({2});
  ge::TensorDesc transpose_perm_desc(ge::Shape(perm_shape), FORMAT_ND, DT_INT32);
  transpose_perm_desc.SetSize(2 * sizeof(int32_t));
  transpose_perm_tensor.SetTensorDesc(transpose_perm_desc);
  int32_t* perm_data = nullptr;
  perm_data = new int32_t[2];
  *(perm_data + 0) = 1;
  *(perm_data + 1) = 0;
  transpose_perm_tensor.SetData((uint8_t*)perm_data, 2 * sizeof(int32_t));
  auto transpose_x_perm_const = op::Constant("transpose_x_perm").set_attr_value(transpose_perm_tensor);
  auto transpose_x = op::Transpose("transpose_x").set_input_x(data_x).set_input_perm(transpose_x_perm_const);


  auto WeightQuantBatchMatmulV2 = op::WeightQuantBatchMatmulV2("WeightQuantBatchMatmulV2")
      .set_input_x(transpose_x)
      .set_input_weight(data_weight)
      .set_input_antiquant_scale(data_scale)
      .set_input_antiquant_offset(data_offset)
      .set_attr_transpose_x(false)
      .set_attr_transpose_weight(false);

  auto out_ori_shape = vector<int64_t>({-1, -1});
  std::vector<std::pair<int64_t, int64_t>> out_ori_range = {{1, -1}, {1, -1}};
  ge::TensorDesc out_desc(ge::Shape(out_ori_shape), FORMAT_ND, DT_BF16);
  out_desc.SetOriginFormat(FORMAT_ND);
  out_desc.SetOriginShape(ge::Shape(out_ori_shape));
  out_desc.SetShapeRange(out_ori_range);
  WeightQuantBatchMatmulV2.update_output_desc_y(out_desc);

  std::vector<Operator> inputs{data_x, data_weight, data_scale, data_offset};
  std::vector<Operator> outputs{WeightQuantBatchMatmulV2};
  graph.SetInputs(inputs).SetOutputs(outputs);
  ge::ComputeGraphPtr compute_graph_ptr = ge::GraphUtilsEx::GetComputeGraph(graph);

  //set soc_version
  SetPlatForm();
  fe::FusionPassTestUtils::InferShapeAndType(compute_graph_ptr);
  fe::FusionPassTestUtils::RunGraphFusionPass("WeightQuantBatchMatmulV2TransposeFusionPass", fe::BUILT_IN_GRAPH_PASS, *compute_graph_ptr);
  fe::PlatformInfoManager::Instance().platform_info_map_.clear();



  bool find_node = false;
  for (auto node: compute_graph_ptr->GetAllNodes()) {
    if (node->GetType() == "Transpose") {
      find_node = true;
    }
  }
  EXPECT_EQ(find_node, false);
}

TEST_F(weight_quant_batchmatmul_v2_transpose_fusion_pass_test, weight_quant_batchmatmul_v2_with_weight_transpose) {
  ge::Graph graph("weight_quant_batchmatmul_v2_with_weight_transpose");
  //data_x_desc
  auto x_ori_shape = vector<int64_t>({-1, -1});
  std::vector<std::pair<int64_t, int64_t>> x_ori_range = {{1, -1}, {1, -1}};
  ge::TensorDesc x_desc(ge::Shape(x_ori_shape), FORMAT_ND, DT_BF16);
  x_desc.SetOriginFormat(FORMAT_ND);
  x_desc.SetOriginShape(ge::Shape(x_ori_shape));
  x_desc.SetShapeRange(x_ori_range);
  //data_weight_desc
  auto weight_ori_shape = vector<int64_t>({-1, -1});
  std::vector<std::pair<int64_t, int64_t>> weight_ori_range = {{1, -1}, {1, -1}};
  ge::TensorDesc weight_desc(ge::Shape(weight_ori_shape), FORMAT_ND, DT_INT8);
  weight_desc.SetOriginFormat(FORMAT_ND);
  weight_desc.SetOriginShape(ge::Shape(weight_ori_shape));
  weight_desc.SetShapeRange(weight_ori_range);
  //data_antiquant_scale_desc
  auto scale_ori_shape = vector<int64_t>({-1, -1});
  std::vector<std::pair<int64_t, int64_t>> scale_ori_range = {{1, -1}, {1, -1}};
  ge::TensorDesc scale_desc(ge::Shape(scale_ori_shape), FORMAT_ND, DT_BF16);
  scale_desc.SetOriginFormat(FORMAT_ND);
  scale_desc.SetOriginShape(ge::Shape(scale_ori_shape));
  scale_desc.SetShapeRange(scale_ori_range);
  //data_antiquant_offset_desc
  auto offset_ori_shape = vector<int64_t>({-1, -1});
  std::vector<std::pair<int64_t, int64_t>> offset_ori_range = {{1, -1}, {1, -1}};
  ge::TensorDesc offset_desc(ge::Shape(offset_ori_shape), FORMAT_ND, DT_BF16);
  offset_desc.SetOriginFormat(FORMAT_ND);
  offset_desc.SetOriginShape(ge::Shape(offset_ori_shape));
  offset_desc.SetShapeRange(offset_ori_range);

  // data of x, weight, scale and offset
  auto data_x = op::Data("data_x").set_attr_index(0);
  data_x.update_input_desc_x(x_desc);
  data_x.update_output_desc_y(x_desc);
  auto data_weight = op::Data("data_weight").set_attr_index(1);
  data_weight.update_input_desc_x(weight_desc);
  data_weight.update_output_desc_y(weight_desc);
  auto data_scale = op::Data("data_scale").set_attr_index(2);
  data_scale.update_input_desc_x(scale_desc);
  data_scale.update_output_desc_y(scale_desc);
  auto data_offset = op::Data("data_offset").set_attr_index(3);
  data_offset.update_input_desc_x(offset_desc);
  data_offset.update_output_desc_y(offset_desc);

  // node of transpose_w
  ge::Tensor transpose_perm_tensor;
  auto perm_shape = vector<int64_t>({2});
  ge::TensorDesc transpose_perm_desc(ge::Shape(perm_shape), FORMAT_ND, DT_INT32);
  transpose_perm_desc.SetSize(2 * sizeof(int32_t));
  transpose_perm_tensor.SetTensorDesc(transpose_perm_desc);
  int32_t* perm_data = nullptr;
  perm_data = new int32_t[2];
  *(perm_data + 0) = 1;
  *(perm_data + 1) = 0;
  transpose_perm_tensor.SetData((uint8_t*)perm_data, 2 * sizeof(int32_t));

  auto transpose_w_perm_const = op::Constant("transpose_w_perm").set_attr_value(transpose_perm_tensor);
  auto transpose_w = op::Transpose("transpose_w").set_input_x(data_weight).set_input_perm(transpose_w_perm_const);
  auto transpose_s_perm_const = op::Constant("transpose_s_perm").set_attr_value(transpose_perm_tensor);
  auto transpose_s = op::Transpose("transpose_s").set_input_x(data_scale).set_input_perm(transpose_s_perm_const);
  auto transpose_o_perm_const = op::Constant("transpose_o_perm").set_attr_value(transpose_perm_tensor);
  auto transpose_o = op::Transpose("transpose_o").set_input_x(data_offset).set_input_perm(transpose_o_perm_const);



  auto WeightQuantBatchMatmulV2 = op::WeightQuantBatchMatmulV2("WeightQuantBatchMatmulV2")
      .set_input_x(data_x)
      .set_input_weight(transpose_w)
      .set_input_antiquant_scale(transpose_s)
      .set_input_antiquant_offset(transpose_o)
      .set_attr_transpose_x(false)
      .set_attr_transpose_weight(false);

  auto out_ori_shape = vector<int64_t>({-1, -1});
  std::vector<std::pair<int64_t, int64_t>> out_ori_range = {{1, -1}, {1, -1}};
  ge::TensorDesc out_desc(ge::Shape(out_ori_shape), FORMAT_ND, DT_BF16);
  out_desc.SetOriginFormat(FORMAT_ND);
  out_desc.SetOriginShape(ge::Shape(out_ori_shape));
  out_desc.SetShapeRange(out_ori_range);
  WeightQuantBatchMatmulV2.update_output_desc_y(out_desc);

  std::vector<Operator> inputs{data_x, data_weight, data_scale, data_offset};
  std::vector<Operator> outputs{WeightQuantBatchMatmulV2};
  graph.SetInputs(inputs).SetOutputs(outputs);
  ge::ComputeGraphPtr compute_graph_ptr = ge::GraphUtilsEx::GetComputeGraph(graph);

  //set soc_version
  SetPlatForm();
  fe::FusionPassTestUtils::InferShapeAndType(compute_graph_ptr);
  fe::FusionPassTestUtils::RunGraphFusionPass("WeightQuantBatchMatmulV2TransposeFusionPass", fe::BUILT_IN_GRAPH_PASS, *compute_graph_ptr);
  fe::PlatformInfoManager::Instance().platform_info_map_.clear();



  bool find_node = false;
  for (auto node: compute_graph_ptr->GetAllNodes()) {
    if (node->GetType() == "Transpose") {
      find_node = true;
    }
  }
  EXPECT_EQ(find_node, false);
}

TEST_F(weight_quant_batchmatmul_v2_transpose_fusion_pass_test, weight_quant_batchmatmul_v2_with_x_weight_transpose) {
  ge::Graph graph("weight_quant_batchmatmul_v2_with_x_weight_transpose");
  //data_x_desc
  auto x_ori_shape = vector<int64_t>({-1, -1});
  std::vector<std::pair<int64_t, int64_t>> x_ori_range = {{1, -1}, {1, -1}};
  ge::TensorDesc x_desc(ge::Shape(x_ori_shape), FORMAT_ND, DT_BF16);
  x_desc.SetOriginFormat(FORMAT_ND);
  x_desc.SetOriginShape(ge::Shape(x_ori_shape));
  x_desc.SetShapeRange(x_ori_range);
  //data_weight_desc
  auto weight_ori_shape = vector<int64_t>({-1, -1});
  std::vector<std::pair<int64_t, int64_t>> weight_ori_range = {{1, -1}, {1, -1}};
  ge::TensorDesc weight_desc(ge::Shape(weight_ori_shape), FORMAT_ND, DT_INT8);
  weight_desc.SetOriginFormat(FORMAT_ND);
  weight_desc.SetOriginShape(ge::Shape(weight_ori_shape));
  weight_desc.SetShapeRange(weight_ori_range);
  //data_antiquant_scale_desc
  auto scale_ori_shape = vector<int64_t>({-1, -1});
  std::vector<std::pair<int64_t, int64_t>> scale_ori_range = {{1, -1}, {1, -1}};
  ge::TensorDesc scale_desc(ge::Shape(scale_ori_shape), FORMAT_ND, DT_BF16);
  scale_desc.SetOriginFormat(FORMAT_ND);
  scale_desc.SetOriginShape(ge::Shape(scale_ori_shape));
  scale_desc.SetShapeRange(scale_ori_range);
  //data_antiquant_offset_desc
  auto offset_ori_shape = vector<int64_t>({-1, -1});
  std::vector<std::pair<int64_t, int64_t>> offset_ori_range = {{1, -1}, {1, -1}};
  ge::TensorDesc offset_desc(ge::Shape(offset_ori_shape), FORMAT_ND, DT_BF16);
  offset_desc.SetOriginFormat(FORMAT_ND);
  offset_desc.SetOriginShape(ge::Shape(offset_ori_shape));
  offset_desc.SetShapeRange(offset_ori_range);

  // data of x, weight, scale and offset
  auto data_x = op::Data("data_x").set_attr_index(0);
  data_x.update_input_desc_x(x_desc);
  data_x.update_output_desc_y(x_desc);
  auto data_weight = op::Data("data_weight").set_attr_index(1);
  data_weight.update_input_desc_x(weight_desc);
  data_weight.update_output_desc_y(weight_desc);
  auto data_scale = op::Data("data_scale").set_attr_index(2);
  data_scale.update_input_desc_x(scale_desc);
  data_scale.update_output_desc_y(scale_desc);
  auto data_offset = op::Data("data_offset").set_attr_index(3);
  data_offset.update_input_desc_x(offset_desc);
  data_offset.update_output_desc_y(offset_desc);

  // node of transpose_w
  ge::Tensor transpose_perm_tensor;
  auto perm_shape = vector<int64_t>({2});
  ge::TensorDesc transpose_perm_desc(ge::Shape(perm_shape), FORMAT_ND, DT_INT32);
  transpose_perm_desc.SetSize(2 * sizeof(int32_t));
  transpose_perm_tensor.SetTensorDesc(transpose_perm_desc);
  int32_t* perm_data = nullptr;
  perm_data = new int32_t[2];
  *(perm_data + 0) = 1;
  *(perm_data + 1) = 0;
  transpose_perm_tensor.SetData((uint8_t*)perm_data, 2 * sizeof(int32_t));

  auto transpose_x_perm_const = op::Constant("transpose_x_perm").set_attr_value(transpose_perm_tensor);
  auto transpose_x = op::Transpose("transpose_x").set_input_x(data_x).set_input_perm(transpose_x_perm_const);
  auto transpose_w_perm_const = op::Constant("transpose_w_perm").set_attr_value(transpose_perm_tensor);
  auto transpose_w = op::Transpose("transpose_w").set_input_x(data_weight).set_input_perm(transpose_w_perm_const);
  auto transpose_s_perm_const = op::Constant("transpose_s_perm").set_attr_value(transpose_perm_tensor);
  auto transpose_s = op::Transpose("transpose_s").set_input_x(data_scale).set_input_perm(transpose_s_perm_const);
  auto transpose_o_perm_const = op::Constant("transpose_o_perm").set_attr_value(transpose_perm_tensor);
  auto transpose_o = op::Transpose("transpose_o").set_input_x(data_offset).set_input_perm(transpose_o_perm_const);



  auto WeightQuantBatchMatmulV2 = op::WeightQuantBatchMatmulV2("WeightQuantBatchMatmulV2")
      .set_input_x(transpose_x)
      .set_input_weight(transpose_w)
      .set_input_antiquant_scale(transpose_s)
      .set_input_antiquant_offset(transpose_o)
      .set_attr_transpose_x(false)
      .set_attr_transpose_weight(false);

  auto out_ori_shape = vector<int64_t>({-1, -1});
  std::vector<std::pair<int64_t, int64_t>> out_ori_range = {{1, -1}, {1, -1}};
  ge::TensorDesc out_desc(ge::Shape(out_ori_shape), FORMAT_ND, DT_BF16);
  out_desc.SetOriginFormat(FORMAT_ND);
  out_desc.SetOriginShape(ge::Shape(out_ori_shape));
  out_desc.SetShapeRange(out_ori_range);
  WeightQuantBatchMatmulV2.update_output_desc_y(out_desc);

  std::vector<Operator> inputs{data_x, data_weight, data_scale, data_offset};
  std::vector<Operator> outputs{WeightQuantBatchMatmulV2};
  graph.SetInputs(inputs).SetOutputs(outputs);
  ge::ComputeGraphPtr compute_graph_ptr = ge::GraphUtilsEx::GetComputeGraph(graph);

  //set soc_version
  SetPlatForm();
  fe::FusionPassTestUtils::InferShapeAndType(compute_graph_ptr);
  fe::FusionPassTestUtils::RunGraphFusionPass("WeightQuantBatchMatmulV2TransposeFusionPass", fe::BUILT_IN_GRAPH_PASS, *compute_graph_ptr);
  fe::PlatformInfoManager::Instance().platform_info_map_.clear();



  bool find_node = false;
  for (auto node: compute_graph_ptr->GetAllNodes()) {
    if (node->GetType() == "Transpose") {
      find_node = true;
    }
  }
  EXPECT_EQ(find_node, false);
}

TEST_F(weight_quant_batchmatmul_v2_transpose_fusion_pass_test,
       weight_quant_batchmatmul_v2_with_weight_transpose_antiquant_reshape) {
  ge::Graph graph("weight_quant_batchmatmul_v2_with_weight_transpose_antiquant_reshape");
  //data_x_desc
  int64_t m = 32;
  int64_t k = 128;
  int64_t n = 256;
  auto x_ori_shape = vector<int64_t>({m, k});
  std::vector<std::pair<int64_t, int64_t>> x_ori_range = {{1, -1}, {1, -1}};
  ge::TensorDesc x_desc(ge::Shape(x_ori_shape), FORMAT_ND, DT_BF16);
  x_desc.SetOriginFormat(FORMAT_ND);
  x_desc.SetOriginShape(ge::Shape(x_ori_shape));
  x_desc.SetShapeRange(x_ori_range);
  //data_weight_desc
  auto weight_ori_shape = vector<int64_t>({n, k});
  std::vector<std::pair<int64_t, int64_t>> weight_ori_range = {{1, -1}, {1, -1}};
  ge::TensorDesc weight_desc(ge::Shape(weight_ori_shape), FORMAT_ND, DT_INT8);
  weight_desc.SetOriginFormat(FORMAT_ND);
  weight_desc.SetOriginShape(ge::Shape(weight_ori_shape));
  weight_desc.SetShapeRange(weight_ori_range);
  //data_antiquant_scale_desc
  auto scale_ori_shape = vector<int64_t>({n, 1});
  std::vector<std::pair<int64_t, int64_t>> scale_ori_range = {{1, -1}, {1, -1}};
  ge::TensorDesc scale_desc(ge::Shape(scale_ori_shape), FORMAT_ND, DT_BF16);
  scale_desc.SetOriginFormat(FORMAT_ND);
  scale_desc.SetOriginShape(ge::Shape(scale_ori_shape));
  scale_desc.SetShapeRange(scale_ori_range);
  //data_antiquant_offset_desc
  auto offset_ori_shape = vector<int64_t>({n, 1});
  std::vector<std::pair<int64_t, int64_t>> offset_ori_range = {{1, -1}, {1, -1}};
  ge::TensorDesc offset_desc(ge::Shape(offset_ori_shape), FORMAT_ND, DT_BF16);
  offset_desc.SetOriginFormat(FORMAT_ND);
  offset_desc.SetOriginShape(ge::Shape(offset_ori_shape));
  offset_desc.SetShapeRange(offset_ori_range);

  // data of x, weight, scale and offset
  auto data_x = op::Data("data_x").set_attr_index(0);
  data_x.update_input_desc_x(x_desc);
  data_x.update_output_desc_y(x_desc);
  auto data_weight = op::Data("data_weight").set_attr_index(1);
  data_weight.update_input_desc_x(weight_desc);
  data_weight.update_output_desc_y(weight_desc);
  auto data_scale = op::Data("data_scale").set_attr_index(2);
  data_scale.update_input_desc_x(scale_desc);
  data_scale.update_output_desc_y(scale_desc);
  auto data_offset = op::Data("data_offset").set_attr_index(3);
  data_offset.update_input_desc_x(offset_desc);
  data_offset.update_output_desc_y(offset_desc);

  // node of transpose_w
  ge::Tensor transpose_perm_tensor;
  auto perm_shape = vector<int64_t>({2});
  ge::TensorDesc transpose_perm_desc(ge::Shape(perm_shape), FORMAT_ND, DT_INT32);
  transpose_perm_desc.SetSize(2 * sizeof(int32_t));
  transpose_perm_tensor.SetTensorDesc(transpose_perm_desc);
  int32_t* perm_data = nullptr;
  perm_data = new int32_t[2];
  *(perm_data + 0) = 1;
  *(perm_data + 1) = 0;
  transpose_perm_tensor.SetData((uint8_t*)perm_data, 2 * sizeof(int32_t));

  auto transpose_w_perm_const = op::Constant("transpose_w_perm").set_attr_value(transpose_perm_tensor);
  auto transpose_w = op::Transpose("transpose_w").set_input_x(data_weight).set_input_perm(transpose_w_perm_const);

  // node of reshape_antiquant
  std::vector<int64_t> dims{1, n};
  ge::Shape reshape_shape(dims);
  ge::TensorDesc tensorDesc_reshape(reshape_shape, ge::FORMAT_ND, ge::DT_BF16);

  int len_reshape = 2;
  ge::TensorDesc reshape_tensor_desc(ge::Shape({len_reshape}), FORMAT_ND, DT_INT32);
  int64_t reshape_size = reshape_tensor_desc.GetShape().GetShapeSize();
  int32_t reshape_data[2] = {1, static_cast<int32_t>(n)};
  ge::Tensor reshape_tensor(reshape_tensor_desc, reinterpret_cast<uint8_t*>(&reshape_data), len_reshape * 4);
  auto reshape_const = op::Const("reshape_const").set_attr_value(reshape_tensor);
  auto reshape_scale = op::Reshape("reshape_scale").set_input_x(data_scale).set_input_shape(reshape_const);
  reshape_scale.update_output_desc_y(tensorDesc_reshape);

  auto reshape_offset = op::Reshape("reshape_offset").set_input_x(data_offset).set_input_shape(reshape_const);
  reshape_offset.update_output_desc_y(tensorDesc_reshape);



  auto WeightQuantBatchMatmulV2 = op::WeightQuantBatchMatmulV2("WeightQuantBatchMatmulV2")
      .set_input_x(data_x)
      .set_input_weight(transpose_w)
      .set_input_antiquant_scale(reshape_scale)
      .set_input_antiquant_offset(reshape_offset)
      .set_attr_transpose_x(false)
      .set_attr_transpose_weight(false);

  auto out_ori_shape = vector<int64_t>({m, n});
  std::vector<std::pair<int64_t, int64_t>> out_ori_range = {{1, -1}, {1, -1}};
  ge::TensorDesc out_desc(ge::Shape(out_ori_shape), FORMAT_ND, DT_BF16);
  out_desc.SetOriginFormat(FORMAT_ND);
  out_desc.SetOriginShape(ge::Shape(out_ori_shape));
  out_desc.SetShapeRange(out_ori_range);
  WeightQuantBatchMatmulV2.update_output_desc_y(out_desc);

  std::vector<Operator> inputs{data_x, data_weight, data_scale, data_offset};
  std::vector<Operator> outputs{WeightQuantBatchMatmulV2};
  graph.SetInputs(inputs).SetOutputs(outputs);
  ge::ComputeGraphPtr compute_graph_ptr = ge::GraphUtilsEx::GetComputeGraph(graph);

  //set soc_version
  SetPlatForm();
  fe::FusionPassTestUtils::InferShapeAndType(compute_graph_ptr);
  fe::FusionPassTestUtils::RunGraphFusionPass("WeightQuantBatchMatmulV2TransposeFusionPass", fe::BUILT_IN_GRAPH_PASS, *compute_graph_ptr);
  fe::PlatformInfoManager::Instance().platform_info_map_.clear();



  bool find_node = false;
  for (auto node: compute_graph_ptr->GetAllNodes()) {
    if (node->GetType() == "Reshape") {
      find_node = true;
    }
  }
  EXPECT_EQ(find_node, false);
}

TEST_F(weight_quant_batchmatmul_v2_transpose_fusion_pass_test, weight_quant_batchmatmul_v2_with_weight_nz_transpose) {
  ge::Graph graph("weight_quant_batchmatmul_v2_with_weight_nz_transpose");
  //data_x_desc
  auto x_ori_shape = vector<int64_t>({-1, -1});
  std::vector<std::pair<int64_t, int64_t>> x_ori_range = {{1, -1}, {1, -1}};
  ge::TensorDesc x_desc(ge::Shape(x_ori_shape), FORMAT_ND, DT_BF16);
  x_desc.SetOriginFormat(FORMAT_ND);
  x_desc.SetOriginShape(ge::Shape(x_ori_shape));
  x_desc.SetShapeRange(x_ori_range);
  //data_weight_desc
  auto weight_ori_shape = vector<int64_t>({-1, -1});
  std::vector<std::pair<int64_t, int64_t>> weight_ori_range = {{1, -1}, {1, -1}};
  ge::TensorDesc weight_desc(ge::Shape(weight_ori_shape), FORMAT_ND, DT_INT8);
  weight_desc.SetOriginFormat(FORMAT_ND);
  weight_desc.SetOriginShape(ge::Shape(weight_ori_shape));
  weight_desc.SetShapeRange(weight_ori_range);
  //data_antiquant_scale_desc
  auto scale_ori_shape = vector<int64_t>({-1, -1});
  std::vector<std::pair<int64_t, int64_t>> scale_ori_range = {{1, -1}, {1, -1}};
  ge::TensorDesc scale_desc(ge::Shape(scale_ori_shape), FORMAT_ND, DT_BF16);
  scale_desc.SetOriginFormat(FORMAT_ND);
  scale_desc.SetOriginShape(ge::Shape(scale_ori_shape));
  scale_desc.SetShapeRange(scale_ori_range);
  //data_antiquant_offset_desc
  auto offset_ori_shape = vector<int64_t>({-1, -1});
  std::vector<std::pair<int64_t, int64_t>> offset_ori_range = {{1, -1}, {1, -1}};
  ge::TensorDesc offset_desc(ge::Shape(offset_ori_shape), FORMAT_ND, DT_BF16);
  offset_desc.SetOriginFormat(FORMAT_ND);
  offset_desc.SetOriginShape(ge::Shape(offset_ori_shape));
  offset_desc.SetShapeRange(offset_ori_range);

  // data of x, weight, scale and offset
  auto data_x = op::Data("data_x").set_attr_index(0);
  data_x.update_input_desc_x(x_desc);
  data_x.update_output_desc_y(x_desc);
  auto data_weight = op::Data("data_weight").set_attr_index(1);
  data_weight.update_input_desc_x(weight_desc);
  data_weight.update_output_desc_y(weight_desc);
  auto data_scale = op::Data("data_scale").set_attr_index(2);
  data_scale.update_input_desc_x(scale_desc);
  data_scale.update_output_desc_y(scale_desc);
  auto data_offset = op::Data("data_offset").set_attr_index(3);
  data_offset.update_input_desc_x(offset_desc);
  data_offset.update_output_desc_y(offset_desc);

  // node of transpose_w
  ge::Tensor transpose_perm_tensor;
  auto perm_shape = vector<int64_t>({2});
  ge::TensorDesc transpose_perm_desc(ge::Shape(perm_shape), FORMAT_ND, DT_INT32);
  transpose_perm_desc.SetSize(2 * sizeof(int32_t));
  transpose_perm_tensor.SetTensorDesc(transpose_perm_desc);
  int32_t* perm_data = nullptr;
  perm_data = new int32_t[2];
  *(perm_data + 0) = 1;
  *(perm_data + 1) = 0;
  transpose_perm_tensor.SetData((uint8_t*)perm_data, 2 * sizeof(int32_t));

  auto transpose_w_perm_const = op::Constant("transpose_w_perm").set_attr_value(transpose_perm_tensor);
  auto transpose_w = op::Transpose("transpose_w").set_input_x(data_weight).set_input_perm(transpose_w_perm_const);
  auto transpose_s_perm_const = op::Constant("transpose_s_perm").set_attr_value(transpose_perm_tensor);
  auto transpose_s = op::Transpose("transpose_s").set_input_x(data_scale).set_input_perm(transpose_s_perm_const);
  auto transpose_o_perm_const = op::Constant("transpose_o_perm").set_attr_value(transpose_perm_tensor);
  auto transpose_o = op::Transpose("transpose_o").set_input_x(data_offset).set_input_perm(transpose_o_perm_const);



  auto WeightQuantBatchMatmulV2 = op::WeightQuantBatchMatmulV2("WeightQuantBatchMatmulV2")
      .set_input_x(data_x)
      .set_input_weight(transpose_w)
      .set_input_antiquant_scale(transpose_s)
      .set_input_antiquant_offset(transpose_o)
      .set_attr_transpose_x(false)
      .set_attr_transpose_weight(false);

  auto out_ori_shape = vector<int64_t>({-1, -1});
  std::vector<std::pair<int64_t, int64_t>> out_ori_range = {{1, -1}, {1, -1}};
  ge::TensorDesc out_desc(ge::Shape(out_ori_shape), FORMAT_ND, DT_BF16);
  out_desc.SetOriginFormat(FORMAT_ND);
  out_desc.SetOriginShape(ge::Shape(out_ori_shape));
  out_desc.SetShapeRange(out_ori_range);
  WeightQuantBatchMatmulV2.update_output_desc_y(out_desc);

  std::vector<Operator> inputs{data_x, data_weight, data_scale, data_offset};
  std::vector<Operator> outputs{WeightQuantBatchMatmulV2};
  graph.SetInputs(inputs).SetOutputs(outputs);
  ge::ComputeGraphPtr compute_graph_ptr = ge::GraphUtilsEx::GetComputeGraph(graph);

  //set soc_version
  SetPlatFormNZ();
  fe::FusionPassTestUtils::InferShapeAndType(compute_graph_ptr);
  fe::FusionPassTestUtils::RunGraphFusionPass(
    "WeightQuantBatchMatmulV2TransposeNZFusionPass", fe::BUILT_IN_GRAPH_PASS, *compute_graph_ptr);
  fe::PlatformInfoManager::Instance().platform_info_map_.clear();



  bool find_node = false;
  for (auto node: compute_graph_ptr->GetAllNodes()) {
    if (node->GetType() == "Transpose") {
      find_node = true;
    }
  }
  EXPECT_EQ(find_node, false);
}
