#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "onnx_parser.h"
#include "parser_common.h"

using namespace ge;

class npu_add_rms_norm_onnx_plugin_test : public testing::Test {
 protected:
  static void SetUpTestCase() {
    std::cout << "npu_add_rms_norm_onnx_plugin_test SetUp" << std::endl;
  }

  static void TearDownTestCase() {
    std::cout << "npu_add_rms_norm_onnx_plugin_test TearDown" << std::endl;
  }
};

TEST_F(npu_add_rms_norm_onnx_plugin_test, npu_add_rms_norm_onnx_plugin_test_case1) {
  CleanGlobal();
  ge::Graph graph;

  std::cout << __FILE__ << std::endl;
  std::string caseDir = __FILE__;
  std::size_t idx = caseDir.find_last_of("/");
  caseDir = caseDir.substr(0, idx);
  std::string scriptFile = caseDir + "/test_add_rms_norm_gen.py";
  std::string command = "python3 " + scriptFile;
  std::cout << "command is: " << command << std::endl;
  int ret = system(command.c_str());
  std::string modelFile = caseDir + "/model_add_rms_norm.onnx";
  std::map<ge::AscendString, ge::AscendString> parser_params;
  std::cout << "modelFile is: " << modelFile << std::endl;
  auto status = aclgrphParseONNX(modelFile.c_str(), parser_params, graph);

  EXPECT_EQ(status, ge::GRAPH_SUCCESS);
  // check op count, some op need check op attr, op input count.
  std::vector<ge::GNode> nodes = graph.GetAllNodes();
  EXPECT_EQ(nodes.size(), 4);
}
