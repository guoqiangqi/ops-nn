#include <cstdint>
#include <cstring>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "ge/compliant_node_builder.h"
#include "graph/graph.h"
#include "graph/tensor.h"

namespace {
using ge::DataType;
using ge::Format;
using ge::GNode;
using ge::Graph;
using ge::GraphPtr;
using ge::Shape;
using ge::Tensor;
using ge::TensorDesc;
using ProbeOperator = ge::es::CompliantNodeBuilder::AnyTypeOperator;

constexpr char kParentIndexAttr[] = "_parent_node_index";
constexpr char kChildGraphIrName[] = "f";
constexpr int32_t kMappedInputIndex = 0;

struct ProbeResult {
    ge::graphStatus status;
    bool parentRelationValid;
    Tensor tensor;
};

TensorDesc MakeTensorDesc()
{
    TensorDesc desc(Shape({2}), Format::FORMAT_ND, DataType::DT_FLOAT);
    desc.SetOriginShape(Shape({2}));
    desc.SetOriginFormat(Format::FORMAT_ND);
    return desc;
}

Tensor MakeConstTensor()
{
    const std::vector<float> values = {1.25F, -2.5F};
    std::vector<uint8_t> bytes(sizeof(float) * values.size());
    std::memcpy(bytes.data(), values.data(), bytes.size());
    return Tensor(MakeTensorDesc(), bytes);
}

GNode AddSourceNode(Graph &graph, bool isConst)
{
    ProbeOperator sourceOp(isConst ? "parentConst" : "parentData", isConst ? "Const" : "Data");
    sourceOp.OutputRegister("y");
    sourceOp.UpdateOutputDesc(static_cast<uint32_t>(0), MakeTensorDesc());
    if (isConst) {
        sourceOp.SetAttr("value", MakeConstTensor());
    }
    return graph.AddNodeByOp(sourceOp);
}

GNode AddParentNode(Graph &graph)
{
    ProbeOperator parentOp("parentCall", "PartitionedCall");
    parentOp.DynamicInputRegister("args", 1);
    parentOp.DynamicOutputRegister("output", 1);
    parentOp.SubgraphRegister(kChildGraphIrName, false);
    parentOp.SubgraphCountRegister(kChildGraphIrName, 1);
    parentOp.UpdateInputDesc(static_cast<uint32_t>(0), MakeTensorDesc());
    parentOp.UpdateOutputDesc(static_cast<uint32_t>(0), MakeTensorDesc());
    parentOp.SetSubgraphInstanceName(0, "childGraph");
    return graph.AddNodeByOp(parentOp);
}

std::pair<Graph, GNode> BuildChildGraph(bool setParentIndex)
{
    Graph childGraph("childGraph");

    ProbeOperator dataOp("childData", "Data");
    dataOp.OutputRegister("y");
    dataOp.UpdateOutputDesc(static_cast<uint32_t>(0), MakeTensorDesc());
    if (setParentIndex) {
        dataOp.SetAttr(kParentIndexAttr, static_cast<int64_t>(kMappedInputIndex));
    }
    GNode dataNode = childGraph.AddNodeByOp(dataOp);

    ProbeOperator consumerOp("childConsumer", "Identity");
    consumerOp.InputRegister("x");
    consumerOp.OutputRegister("y");
    consumerOp.UpdateInputDesc(static_cast<uint32_t>(0), MakeTensorDesc());
    consumerOp.UpdateOutputDesc(static_cast<uint32_t>(0), MakeTensorDesc());
    GNode consumerNode = childGraph.AddNodeByOp(consumerOp);

    if (childGraph.AddDataEdge(dataNode, 0, consumerNode, 0) != ge::GRAPH_SUCCESS) {
        std::cerr << "Failed to add child data edge." << std::endl;
    }
    return {childGraph, consumerNode};
}

ProbeResult RunMappedProbe(bool parentIsConst)
{
    Graph parentGraph(parentIsConst ? "parentGraphConst" : "parentGraphData");
    GNode sourceNode = AddSourceNode(parentGraph, parentIsConst);
    GNode parentNode = AddParentNode(parentGraph);
    if (parentGraph.AddDataEdge(sourceNode, 0, parentNode, 0) != ge::GRAPH_SUCCESS) {
        std::cerr << "Failed to add parent data edge." << std::endl;
    }

    auto [childGraph, unusedConsumerNode] = BuildChildGraph(true);
    (void)unusedConsumerNode;
    const ge::graphStatus attachStatus = parentNode.SetSubgraph(kChildGraphIrName, childGraph);
    if (attachStatus != ge::GRAPH_SUCCESS) {
        std::cerr << "SetSubgraph failed, status=" << attachStatus << std::endl;
        return {attachStatus, false, Tensor()};
    }

    GraphPtr attachedChild;
    const ge::graphStatus getSubgraphStatus = parentNode.GetSubgraph(0, attachedChild);
    if ((getSubgraphStatus != ge::GRAPH_SUCCESS) || (attachedChild == nullptr)) {
        std::cerr << "GetSubgraph failed, status=" << getSubgraphStatus << std::endl;
        return {getSubgraphStatus, false, Tensor()};
    }

    const bool parentRelationValid = attachedChild->GetParentNode() != nullptr;
    const auto consumerNode = attachedChild->FindNodeByName(ge::AscendString("childConsumer"));
    if (consumerNode == nullptr) {
        std::cerr << "Attached child consumer was not found." << std::endl;
        return {ge::GRAPH_FAILED, parentRelationValid, Tensor()};
    }

    Tensor tensor;
    const ge::graphStatus status = consumerNode->GetInputConstData(0, tensor);
    return {status, parentRelationValid, tensor};
}

ProbeResult RunTopLevelDataProbe()
{
    auto [childGraph, consumerNode] = BuildChildGraph(false);
    Tensor tensor;
    const ge::graphStatus status = consumerNode.GetInputConstData(0, tensor);
    return {status, childGraph.GetParentNode() != nullptr, tensor};
}

bool ConstTensorMatches(const Tensor &tensor)
{
    const std::vector<float> expected = {1.25F, -2.5F};
    if ((tensor.GetData() == nullptr) || (tensor.GetSize() != sizeof(float) * expected.size())) {
        return false;
    }
    const TensorDesc desc = tensor.GetTensorDesc();
    const bool dataMatches = std::memcmp(tensor.GetData(), expected.data(), tensor.GetSize()) == 0;
    const bool shapeMatches = desc.GetShape().GetDims() == std::vector<int64_t>({2});
    const bool originShapeMatches = desc.GetOriginShape().GetDims() == std::vector<int64_t>({2});
    const bool typeMatches = desc.GetDataType() == DataType::DT_FLOAT;
    const bool formatMatches = (desc.GetFormat() == Format::FORMAT_ND) &&
        (desc.GetOriginFormat() == Format::FORMAT_ND);
    return dataMatches && shapeMatches && originShapeMatches && typeMatches && formatMatches;
}

void PrintResult(const char *name, const ProbeResult &result)
{
    std::cout << name << ": status=" << result.status
              << ", parentRelationValid=" << (result.parentRelationValid ? "true" : "false")
              << ", tensorBytes=" << result.tensor.GetSize() << std::endl;
}
}  // namespace

int main()
{
    const ProbeResult mappedConst = RunMappedProbe(true);
    const ProbeResult mappedData = RunMappedProbe(false);
    const ProbeResult topLevelData = RunTopLevelDataProbe();

    PrintResult("mappedConst", mappedConst);
    PrintResult("mappedData", mappedData);
    PrintResult("topLevelData", topLevelData);

    const bool mappedConstPassed = mappedConst.parentRelationValid &&
        (mappedConst.status == ge::GRAPH_SUCCESS) && ConstTensorMatches(mappedConst.tensor);
    const bool mappedDataPassed = mappedData.parentRelationValid &&
        (mappedData.status != ge::GRAPH_SUCCESS);
    const bool topLevelDataPassed = !topLevelData.parentRelationValid &&
        (topLevelData.status != ge::GRAPH_SUCCESS);

    std::cout << "mappedConstExpectedSuccess=" << (mappedConstPassed ? "true" : "false") << std::endl;
    std::cout << "mappedDataExpectedFailure=" << (mappedDataPassed ? "true" : "false") << std::endl;
    std::cout << "topLevelDataExpectedFailure=" << (topLevelDataPassed ? "true" : "false") << std::endl;

    return (mappedConstPassed && mappedDataPassed && topLevelDataPassed) ? 0 : 2;
}
