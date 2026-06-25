#include "gtest/gtest.h"
#include "graph/compute_graph.h"
#include "graph/graph.h"
#include "graph/utils/op_desc_utils.h"
#include "graph/utils/graph_utils.h"
#include "graph/utils/graph_utils_ex.h"
#include "fusion_pass_test_utils.h"
#include "register/graph_optimizer/fusion_common/fusion_statistic_recorder.h"
#include "array_ops.h"
#include "experiment_ops.h"
#include "matrix_calculation_ops.h"
#include "graph/operator_reg.h"

using namespace ge;
using namespace op;

class trilu_fusion_test : public testing::Test{
protected:
    static void SetUpTestCase(){
        std::cout << "trilu_fusion_test SetUp" << std::endl;
    }

    static void TearDownTestCase() {
        std::cout << "trilu_fusion_test TearDown" << std::endl;
    }
};

TensorDesc SimpleTensorDesc(const std::string& name, const std::vector<int64_t>& dims, const Format& format,
                            const DataType& dataType) {
  ge::Shape shape0(dims);

  TensorDesc tensorDesc(shape0, format, dataType);
  tensorDesc.SetName(name.c_str());
  tensorDesc.SetOriginShape(shape0);
  tensorDesc.SetOriginFormat(format);

  return tensorDesc;
}

Data CreateDataNode(const std::string& nodeName, const std::vector<int64_t>& dims, const Format& format,
                    const DataType& dataType) {
  Data data = Data(nodeName.c_str());
  data.update_input_desc_x(SimpleTensorDesc(nodeName, dims, format, dataType));
  data.update_output_desc_y(SimpleTensorDesc(nodeName, dims, format, dataType));
  return data;
}

TEST_F(trilu_fusion_test, trilu_fusion_test_legal_input_k_one_dim){
    ge::Tensor k_tensor;
    std::vector<int64_t> k_vec{1};
    ge::Shape k_shape(k_vec);
    ge::TensorDesc k_desc(k_shape, FORMAT_ND, DT_INT32);
    int32_t k_size = k_desc.GetShape().GetShapeSize();
    k_desc.SetSize(k_size);
    k_tensor.SetTensorDesc(k_desc);
    int32_t* k_data = nullptr;
    k_data = new int32_t[k_size];
    *(k_data) = 0;
    k_tensor.SetData((uint8_t*)k_data, k_size * sizeof(int32_t));
    delete [] k_data;
    
    auto x = CreateDataNode("x", {10,10}, FORMAT_ND, DT_FLOAT16);
    auto k = op::Constant().set_attr_value(k_tensor);
    auto triluOp = op::Trilu("trilu_0");
    triluOp.set_input_x(x)
           .set_input_k(k)
           .set_attr_upper(0);
    
    std::vector<Operator> inputs{x, k};
    std::vector<Operator> outputs{triluOp};

    ge::Graph graph("trilu_fusion_test_legal_input_k_one_dim");
    graph.SetInputs(inputs).SetOutputs(outputs);
    ge::ComputeGraphPtr computeGraph = ge::GraphUtilsEx::GetComputeGraph(graph);
    fe::FusionPassTestUtils::InferShapeAndType(computeGraph);

    bool findTrilu0 = false;
    bool findTril0 = false;
    bool findTriu0 = false;

    for (auto node: computeGraph->GetAllNodes()){
        if (node->GetType() == "Trilu"){
            findTrilu0 = true;
        }
        if (node->GetType() == "Tril"){
            findTril0 = true;
        }
        if (node->GetType() == "Triu"){
            findTriu0 = true;
        }
    }

    EXPECT_EQ(findTrilu0, true);
    EXPECT_EQ(findTril0, false);
    EXPECT_EQ(findTriu0, false);

    fe::FusionPassTestUtils::RunGraphFusionPass("TriluFusionPass", fe::BUILT_IN_GRAPH_PASS,
                                              *computeGraph);

    bool findTrilu1 = false;
    bool findTril1 = false;
    bool findTriu1 = false;

    for (auto node: computeGraph->GetAllNodes()){
        if (node->GetType() == "Trilu"){
            findTrilu1 = true;
        }
        if (node->GetType() == "Tril"){
            findTril1 = true;
        }
        if (node->GetType() == "Triu"){
            findTriu1 = true;
        }
    }

    EXPECT_EQ(findTrilu1, false);
    EXPECT_EQ(findTril1 || findTriu1, true);
}

TEST_F(trilu_fusion_test, trilu_fusion_test_legal_input_no_k){
    auto x = CreateDataNode("x", {10,10}, FORMAT_ND, DT_FLOAT16);

    auto triluOp = op::Trilu("trilu_1");
    triluOp.set_input_x(x)
           .set_attr_upper(1);
    
    std::vector<Operator> inputs{x};
    std::vector<Operator> outputs{triluOp};

    ge::Graph graph("trilu_fusion_test_legal_input_no_k");
    graph.SetInputs(inputs).SetOutputs(outputs);
    ge::ComputeGraphPtr computeGraph = ge::GraphUtilsEx::GetComputeGraph(graph);
    fe::FusionPassTestUtils::InferShapeAndType(computeGraph);

    bool findTrilu0 = false;
    bool findTril0 = false;
    bool findTriu0 = false;

    for (auto node: computeGraph->GetAllNodes()){
        if (node->GetType() == "Trilu"){
            findTrilu0 = true;
        }
        if (node->GetType() == "Tril"){
            findTril0 = true;
        }
        if (node->GetType() == "Triu"){
            findTriu0 = true;
        }
    }

    EXPECT_EQ(findTrilu0, true);
    EXPECT_EQ(findTril0, false);
    EXPECT_EQ(findTriu0, false);

    fe::FusionPassTestUtils::RunGraphFusionPass("TriluFusionPass", fe::BUILT_IN_GRAPH_PASS,
                                              *computeGraph);

    bool findTrilu1 = false;
    bool findTril1 = false;
    bool findTriu1 = false;

    for (auto node: computeGraph->GetAllNodes()){
        if (node->GetType() == "Trilu"){
            findTrilu1 = true;
        }
        if (node->GetType() == "Tril"){
            findTril1 = true;
        }
        if (node->GetType() == "Triu"){
            findTriu1 = true;
        }
    }

    EXPECT_EQ(findTrilu1, false);
    EXPECT_EQ(findTril1 || findTriu1, true);
}


TEST_F(trilu_fusion_test, trilu_fusion_test_fp32){
    auto x = CreateDataNode("x", {10, 10}, FORMAT_ND, DT_FLOAT);

    auto triluOp = op::Trilu("trilu_2");
    triluOp.set_input_x(x)
           .set_attr_upper(0);
    
    std::vector<Operator> inputs{x};
    std::vector<Operator> outputs{triluOp};

    ge::Graph graph("trilu_fusion_test_fp32");
    graph.SetInputs(inputs).SetOutputs(outputs);
    ge::ComputeGraphPtr computeGraph = ge::GraphUtilsEx::GetComputeGraph(graph);
    fe::FusionPassTestUtils::InferShapeAndType(computeGraph);
    fe::FusionPassTestUtils::RunGraphFusionPass("TriluFusionPass", fe::BUILT_IN_GRAPH_PASS,
                                              *computeGraph);
}

TEST_F(trilu_fusion_test, trilu_fusion_test_no_attr){
    auto x = CreateDataNode("x", {10,10}, FORMAT_ND, DT_FLOAT);

    auto triluOp = op::Trilu("trilu_3");
    triluOp.set_input_x(x);
    
    std::vector<Operator> inputs{x};
    std::vector<Operator> outputs{triluOp};

    ge::Graph graph("trilu_fusion_test_no_attr");
    graph.SetInputs(inputs).SetOutputs(outputs);
    ge::ComputeGraphPtr computeGraph = ge::GraphUtilsEx::GetComputeGraph(graph);
    fe::FusionPassTestUtils::InferShapeAndType(computeGraph);
    fe::FusionPassTestUtils::RunGraphFusionPass("TriluFusionPass", fe::BUILT_IN_GRAPH_PASS,
                                              *computeGraph);
}

TEST_F(trilu_fusion_test, trilu_fusion_test_invalid){
    auto x = CreateDataNode("x", {10,10}, FORMAT_ND, DT_FLOAT);

    auto triluOp = op::Trilu("trilu_4");
    triluOp.set_input_x(x)
         .set_attr_upper(-1);
    
    std::vector<Operator> inputs{x};
    std::vector<Operator> outputs{triluOp};

    ge::Graph graph("trilu_fusion_test_invalid");
    graph.SetInputs(inputs).SetOutputs(outputs);
    ge::ComputeGraphPtr computeGraph = ge::GraphUtilsEx::GetComputeGraph(graph);
    fe::FusionPassTestUtils::InferShapeAndType(computeGraph);
    fe::FusionPassTestUtils::RunGraphFusionPass("TriluFusionPass", fe::BUILT_IN_GRAPH_PASS,
                                              *computeGraph);
}
