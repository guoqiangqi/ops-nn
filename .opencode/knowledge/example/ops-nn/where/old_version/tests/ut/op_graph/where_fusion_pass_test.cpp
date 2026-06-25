#include <iostream>
#include "gtest/gtest.h"
#include "graph/compute_graph.h"
#include "graph/graph.h"
#include "graph/utils/op_desc_utils.h"
#include "graph/utils/graph_utils.h"
#include "graph/utils/graph_utils_ex.h"
#include "elewise_calculation_ops.h"
#include "matrix_calculation_ops.h"
#include "array_ops.h"
#include "nn_pooling_ops.h"
#include "selection_ops.h"
#include "fusion_pass_test_utils.h"
#include "platform/platform_info.h"
#include "common/configuration.h"
#include "platform_info_stub.h"
#include "register/graph_optimizer/fusion_common/fusion_statistic_recorder.h"

using namespace ge;
using namespace op;

class where_fusion_pass_test : public testing::Test {
 protected:
  static void SetUpTestCase() {
    std::cout << "matrix_diag_fusion_test SetUp" << std::endl;
  }

  static void TearDownTestCase() {
    std::cout << "matrix_diag_fusion_test TearDown" << std::endl;
  }
};

TEST_F(where_fusion_pass_test, where_fusion_pass_test_1) {
  ge::Graph graph("where_fusion_pass_test_1");
  fe::PlatformInfo platform_info;
  fe::OptionalInfo opti_info;
  opti_info.soc_version = "Ascend910_95";
  platform_info.str_info.short_soc_version = "Ascend910_95";
  fe::PlatformInfoManager::Instance().platform_info_map_["Ascend910_95"] = platform_info;
  fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(opti_info);

  auto xData = op::Data("xData");
  std::vector<int64_t> xDims{13,128};
  ge::Shape xShape(xDims);
  ge::TensorDesc tensorDescX(xShape, ge::FORMAT_ND, ge::DT_FLOAT);
  xData.update_input_desc_x(tensorDescX);
  xData.update_output_desc_y(tensorDescX);

  auto whereOp = op::Where("Where");
  whereOp.set_input_x(xData);

  auto yData = op::Data("yData");
  yData.set_input_x(whereOp);

  // 执行融合
  std::vector<Operator> inputs{xData};
  std::vector<Operator> outputs{yData};
  graph.SetInputs(inputs).SetOutputs(outputs);
  ge::ComputeGraphPtr computeGraphPtr = ge::GraphUtilsEx::GetComputeGraph(graph);
  // fe::FusionPassTestUtils::InferShapeAndType(computeGraphPtr);
  fe::FusionPassTestUtils::RunGraphFusionPass("WhereFusionPass", fe::BUILT_IN_GRAPH_PASS, *computeGraphPtr);

  // 融合后结果判断
  bool findV2 = false;
  for (auto node: computeGraphPtr->GetAllNodes()) {
      if (node->GetType() == "NonZero") {
          findV2 = true;
      }
  }
  EXPECT_EQ(findV2, true);
}
