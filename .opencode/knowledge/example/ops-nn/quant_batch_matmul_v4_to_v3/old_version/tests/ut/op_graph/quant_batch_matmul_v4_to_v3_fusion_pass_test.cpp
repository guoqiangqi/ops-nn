#include "array_ops.h"
#include "fusion_pass_test_utils.h"
#include "graph/compute_graph.h"
#include "graph/graph.h"
#include "graph/utils/graph_utils.h"
#include "graph/utils/graph_utils_ex.h"
#include "graph/utils/op_desc_utils.h"
#include "gtest/gtest.h"
#include "matrix_calculation_ops.h"
#include "fusion_ops.h"
#include "transformation_ops.h"

#define private public
#include "platform/platform_info.h"

using namespace ge;
using namespace op;

class quant_batch_matmul_v4_to_v3_fusion_pass_test : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "quant_batch_matmul_v4_to_v3_fusion_pass_test SetUp" << std::endl; }

    static void TearDownTestCase()
    {
        std::cout << "quant_batch_matmul_v4_to_v3_fusion_pass_test TearDown" << std::endl;
    }
};

void SetPlatForm()
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo opti_compilation_info;
    platformInfo.ai_core_intrinsic_dtype_map["Intrinsic_fix_pipe_l0c2out"] = {"float16"};
    opti_compilation_info.soc_version = "soc_version";
    fe::PlatformInfoManager::Instance().platform_info_map_["soc_version"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(opti_compilation_info);
}

TEST_F(quant_batch_matmul_v4_to_v3_fusion_pass_test, quant_bmm_v4_x1_int8_x2_int8_out_float16)
{
    ge::Graph graph("quant_bmm_v4_x1_int8_x2_int8_out_float16");
    // data_x1_desc
    auto x1OriShape = vector<int64_t>({-1, -1});
    std::vector<std::pair<int64_t, int64_t>> x1OriRange = {{1, -1}, {1, -1}};
    ge::TensorDesc x1Desc(ge::Shape(x1OriShape), FORMAT_ND, DT_INT8);
    x1Desc.SetOriginFormat(FORMAT_ND);
    x1Desc.SetOriginShape(ge::Shape(x1OriShape));
    x1Desc.SetShapeRange(x1OriRange);
    // data_x2_desc
    auto x2OriShape = vector<int64_t>({-1, -1});
    std::vector<std::pair<int64_t, int64_t>> x2OriRange = {{1, -1}, {1, -1}};
    ge::TensorDesc x2Desc(ge::Shape(x2OriShape), FORMAT_ND, DT_INT8);
    x2Desc.SetOriginFormat(FORMAT_ND);
    x2Desc.SetOriginShape(ge::Shape(x2OriShape));
    x2Desc.SetShapeRange(x2OriRange);
    // data_scale_desc
    auto scaleOriShape = vector<int64_t>({-1});
    std::vector<std::pair<int64_t, int64_t>> scaleOriRange = {{1, -1}};
    ge::TensorDesc scaleDesc(ge::Shape(scaleOriShape), FORMAT_ND, DT_UINT64);
    scaleDesc.SetOriginFormat(FORMAT_ND);
    scaleDesc.SetOriginShape(ge::Shape(scaleOriShape));
    scaleDesc.SetShapeRange(scaleOriRange);

    // data of x1, x2, scale and offset
    auto dataX1 = op::Data("dataX1").set_attr_index(0);
    dataX1.update_input_desc_x(x1Desc);
    dataX1.update_output_desc_y(x1Desc);
    auto dataX2 = op::Data("dataX2").set_attr_index(1);
    dataX2.update_input_desc_x(x2Desc);
    dataX2.update_output_desc_y(x2Desc);
    auto dataScale = op::Data("dataScale").set_attr_index(2);
    dataScale.update_input_desc_x(scaleDesc);
    dataScale.update_output_desc_y(scaleDesc);

    auto QuantBmmV4 = op::QuantBatchMatmulV4("QuantBatchMatmulV4")
                          .set_input_x1(dataX1)
                          .set_input_x2(dataX2)
                          .set_input_x2_scale(dataScale)
                          .set_attr_dtype(DT_FLOAT16)
                          .set_attr_transpose_x1(false)
                          .set_attr_transpose_x2(false);

    auto outOriShape = vector<int64_t>({-1, -1});
    std::vector<std::pair<int64_t, int64_t>> outOriRange = {{1, -1}, {1, -1}};
    ge::TensorDesc outDesc(ge::Shape(outOriShape), FORMAT_ND, DT_FLOAT16);
    outDesc.SetOriginFormat(FORMAT_ND);
    outDesc.SetOriginShape(ge::Shape(outOriShape));
    outDesc.SetShapeRange(outOriRange);
    QuantBmmV4.update_output_desc_y(outDesc);

    std::vector<Operator> inputs{dataX1, dataX2, dataScale};
    std::vector<Operator> outputs{QuantBmmV4};
    graph.SetInputs(inputs).SetOutputs(outputs);
    ge::ComputeGraphPtr computGraphPtr = ge::GraphUtilsEx::GetComputeGraph(graph);

    // set soc_version
    SetPlatForm();
    fe::FusionPassTestUtils::InferShapeAndType(computGraphPtr);
    fe::FusionPassTestUtils::RunGraphFusionPass("QuantBatchMatmulV4ToV3FusionPass", fe::BUILT_IN_GRAPH_PASS,
                                                *computGraphPtr);
    fe::PlatformInfoManager::Instance().platform_info_map_.clear();

    bool existed = false;
    for (auto node : computGraphPtr->GetAllNodes()) {
        if (node->GetType() == "QuantBatchMatmulV4") {
            existed = true;
        }
    }
    EXPECT_EQ(existed, false);
}

TEST_F(quant_batch_matmul_v4_to_v3_fusion_pass_test, quant_bmm_v4_x1_fp8_e4m3_x2_fp4_e2m1_out_bfloat16)
{
    ge::Graph graph("quant_bmm_v4_x1_fp8_e4m3_x2_fp4_e2m1_out_bfloat16");
    // data_x1_desc
    auto x1OriShape = vector<int64_t>({-1, -1});
    std::vector<std::pair<int64_t, int64_t>> x1OriRange = {{1, -1}, {1, -1}};
    ge::TensorDesc x1Desc(ge::Shape(x1OriShape), FORMAT_ND, DT_FLOAT8_E4M3FN);
    x1Desc.SetOriginFormat(FORMAT_ND);
    x1Desc.SetOriginShape(ge::Shape(x1OriShape));
    x1Desc.SetShapeRange(x1OriRange);
    // data_x2_desc
    auto x2OriShape = vector<int64_t>({-1, -1});
    std::vector<std::pair<int64_t, int64_t>> x2OriRange = {{1, -1}, {1, -1}};
    ge::TensorDesc x2Desc(ge::Shape(x2OriShape), FORMAT_ND, DT_FLOAT4_E2M1);
    x2Desc.SetOriginFormat(FORMAT_ND);
    x2Desc.SetOriginShape(ge::Shape(x2OriShape));
    x2Desc.SetShapeRange(x2OriRange);
    // data_scale_desc
    auto scaleOriShape = vector<int64_t>({-1});
    std::vector<std::pair<int64_t, int64_t>> scaleOriRange = {{1, -1}};
    ge::TensorDesc scaleDesc(ge::Shape(scaleOriShape), FORMAT_ND, DT_UINT64);
    scaleDesc.SetOriginFormat(FORMAT_ND);
    scaleDesc.SetOriginShape(ge::Shape(scaleOriShape));
    scaleDesc.SetShapeRange(scaleOriRange);

    // data of x1, x2, scale and offset
    auto dataX1 = op::Data("dataX1").set_attr_index(0);
    dataX1.update_input_desc_x(x1Desc);
    dataX1.update_output_desc_y(x1Desc);
    auto dataX2 = op::Data("dataX2").set_attr_index(1);
    dataX2.update_input_desc_x(x2Desc);
    dataX2.update_output_desc_y(x2Desc);
    auto dataScale = op::Data("dataScale").set_attr_index(2);
    dataScale.update_input_desc_x(scaleDesc);
    dataScale.update_output_desc_y(scaleDesc);

    auto QuantBmmV4 = op::QuantBatchMatmulV4("QuantBatchMatmulV4")
                          .set_input_x1(dataX1)
                          .set_input_x2(dataX2)
                          .set_input_x2_scale(dataScale)
                          .set_attr_dtype(DT_BF16)
                          .set_attr_transpose_x1(false)
                          .set_attr_transpose_x2(false);

    auto outOriShape = vector<int64_t>({-1, -1});
    std::vector<std::pair<int64_t, int64_t>> outOriRange = {{1, -1}, {1, -1}};
    ge::TensorDesc outDesc(ge::Shape(outOriShape), FORMAT_ND, DT_BF16);
    outDesc.SetOriginFormat(FORMAT_ND);
    outDesc.SetOriginShape(ge::Shape(outOriShape));
    outDesc.SetShapeRange(outOriRange);
    QuantBmmV4.update_output_desc_y(outDesc);

    std::vector<Operator> inputs{dataX1, dataX2, dataScale};
    std::vector<Operator> outputs{QuantBmmV4};
    graph.SetInputs(inputs).SetOutputs(outputs);
    ge::ComputeGraphPtr computGraphPtr = ge::GraphUtilsEx::GetComputeGraph(graph);

    // set soc_version
    SetPlatForm();
    fe::FusionPassTestUtils::InferShapeAndType(computGraphPtr);
    fe::FusionPassTestUtils::RunGraphFusionPass("QuantBatchMatmulV4ToV3FusionPass", fe::BUILT_IN_GRAPH_PASS,
                                                *computGraphPtr);
    fe::PlatformInfoManager::Instance().platform_info_map_.clear();

    bool existed = false;
    for (auto node : computGraphPtr->GetAllNodes()) {
        if (node->GetType() == "QuantBatchMatmulV4") {
            existed = true;
        }
    }
    EXPECT_EQ(existed, true);
}