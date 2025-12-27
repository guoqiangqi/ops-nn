#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "onnx_parser.h"
#include "parser_common.h"

using namespace ge;

class test_quant_batch_matmulV3_onnx_plugin_test : public testing::Test {
 protected:
  static void SetUpTestCase() {
    std::cout << "test_quant_batch_matmulV3_onnx_plugin_test SetUp" << std::endl;
  }

  static void TearDownTestCase() {
    std::cout << "test_quant_batch_matmulV3_onnx_plugin_test TearDown" << std::endl;
  }
};

TEST_F(test_quant_batch_matmulV3_onnx_plugin_test, test_quant_batch_matmulV3_onnx_plugin_test_case_1) {
  CleanGlobal();
  ge::Graph graph;

  std::cout << __FILE__ << std::endl;
  std::string caseDir = __FILE__;
  std::size_t idx = caseDir.find_last_of("/");
  caseDir = caseDir.substr(0, idx);
  std::string scriptFile = caseDir + "/test_quant_batch_matmulV3_onnx_gen.py";
  std::string command = "python3 " + scriptFile;
  int ret = system(command.c_str());
  std::string modelFile = caseDir + "/model_quant_batch_matmulV3.onnx";
  std::map<ge::AscendString, ge::AscendString> parser_params;

  auto status = aclgrphParseONNX(modelFile.c_str(), parser_params, graph);
  EXPECT_EQ(status, ge::GRAPH_SUCCESS);
}
