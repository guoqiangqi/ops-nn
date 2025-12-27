#include <string>
#include <vector>
#include <cstdlib>

#include "gtest/gtest.h"
#include "onnx_parser.h"
#include "parser_common.h"
#include "nn_recurrent.h"

using namespace ge;
class basic_lstm_inplace_fill_window_cache_plugin_onnx_test : public testing::Test 
{
 protected:
  static void SetUpTestCase() {
    std::cout << "basic_lstm_inplace_fill_window_cache_plugin_onnx_test SetUp" << std::endl;
  }

  static void TearDownTestCase() {
    std::cout << "basic_lstm_inplace_fill_window_cache_plugin_onnx_test TearDown" << std::endl;
  }
};

TEST_F(basic_lstm_inplace_fill_window_cache_plugin_onnx_test, basic_lstm_inplace_fill_window_cache_plugin_onnx_test_0) 
{
  CleanGlobal();
  ge::Graph graph;

  std::cout << __FILE__ << std::endl;
  std::string caseDir = __FILE__;
  std::size_t idx = caseDir.find_last_of("/");
  caseDir = caseDir.substr(0, idx);
  std::string scriptFile = caseDir + "/test_basic_lstm_inplace_fill_window_cache_onnx_gen.py";
  std::string command = "python3 " + scriptFile;
  int ret = system(command.c_str());
  std::string modelFile = caseDir + "/test_basic_lstm_inplace_fill_window_cache_case_000.onnx";
  std::map<ge::AscendString, ge::AscendString> parser_params;

  auto status = aclgrphParseONNX(modelFile.c_str(), parser_params, graph);

  EXPECT_EQ(status, ge::GRAPH_SUCCESS);
  // check op count, some op need check op attr, op input count.
  std::vector<ge::GNode> nodes = graph.GetAllNodes();
  EXPECT_EQ(nodes.size(), 10);
}