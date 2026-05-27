#include "array_ops.h"
#include "nn_quantize.h"
#include "experiment_ops.h"
#include "matrix_calculation_ops.h"
#include "fusion_ops.h"
#include "elewise_calculation_ops.h"
#include "selection_ops.h"
#include "fusion_pass_test_utils.h"
#include "graph_dsl/graph_checker.h"
#include "graph_dsl/graph_dsl.h"
#include "graph/utils/graph_utils.h"
#include "graph/utils/graph_utils_ex.h"
#include "gtest/gtest.h"
#include "graph_builder_utils.h"
#include "platform_info_stub.h"
#include "graph/compute_graph.h"
#include "graph/graph.h"
#include "graph/utils/op_desc_utils.h"
#include "graph/operator.h"
#include "util/util.h"
#include "platform/platform_info.h"
#include "common/configuration.h"
#include "common/utils/ut_op_util.h"
#include "graph/utils/attr_utils.h"
#include "register/graph_optimizer/fusion_common/fusion_statistic_recorder.h"
#include "graph/ge_context.h"
#include "graph/ge_local_context.h"
#include "nn_norm_ops.h"
#include "nn_norm.h"

using namespace ge;
using namespace op;

#define DESC_DATA(name, shape_in, format_in, shape_out, format_out, dtype) \
    ge::GeTensorDesc desc_##name(shape_out, format_out, dtype);            \
    desc_##name.SetOriginFormat(format_in);                                \
    desc_##name.SetOriginShape(shape_in)

class multi_add_rms_norm_dynamic_quant_fusion_test : public testing::Test
{
protected:
    static void SetUpTestCase()
    {
        std::cout << "multi_add_rms_norm_dynamic_quant_fusion_test SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "multi_add_rms_norm_dynamic_quant_fusion_test TearDown" << std::endl;
    }
};

TEST_F(multi_add_rms_norm_dynamic_quant_fusion_test, multi_add_rms_norm_dynamic_quant_fusion_test_dual)
{
    // set soc_version
    fe::PlatformInfo platform_info;
    fe::OptionalInfo opti_compilation_info;
    platform_info.soc_info.ai_core_cnt = 40;
    opti_compilation_info.soc_version = "Ascend910B1";
    platform_info.str_info.short_soc_version = "Ascend910B";
    fe::PlatformInfoManager::Instance().platform_info_map_["Ascend910B1"] = platform_info;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(opti_compilation_info);

    auto compute_graph_ptr = std::make_shared<ge::ComputeGraph>(this->test_info_->name());

    DESC_DATA(x2, ge::GeShape({1, 1024, 8192}), FORMAT_ND, ge::GeShape({1, 1024, 8192}), FORMAT_ND, DT_FLOAT16);
    DESC_DATA(gamma, ge::GeShape({8192}), FORMAT_ND, ge::GeShape({8192}), FORMAT_ND, DT_FLOAT16);
    DESC_DATA(scale, ge::GeShape({1, 1024}), FORMAT_ND, ge::GeShape({1, 1024}), FORMAT_ND, DT_FLOAT);
    DESC_DATA(y, ge::GeShape({1, 1024, 8192}), FORMAT_ND, ge::GeShape({1, 1024}), FORMAT_ND, DT_INT8);

    ge::OpDescPtr data_x11 = std::make_shared<ge::OpDesc>("data_x11", "Data");
    ge::OpDescPtr data_x12 = std::make_shared<ge::OpDesc>("data_x12", "Data");
    ge::OpDescPtr data_x13 = std::make_shared<ge::OpDesc>("data_x13", "Data");
    ge::OpDescPtr data_x2 = std::make_shared<ge::OpDesc>("data_x2", "Data");
    ge::OpDescPtr data_gamma = std::make_shared<ge::OpDesc>("data_gamma", "Data");
    ge::OpDescPtr data_smooth_scales1 = std::make_shared<ge::OpDesc>("data_smooth_scales1", "Data");
    ge::OpDescPtr data_smooth_scales2 = std::make_shared<ge::OpDesc>("data_smooth_scales2", "Data");
    ge::OpDescPtr add_1 = std::make_shared<ge::OpDesc>("add_1", "Add");
    ge::OpDescPtr add_2 = std::make_shared<ge::OpDesc>("add_2", "Add");
    ge::OpDescPtr add_rms_norm = std::make_shared<ge::OpDesc>("add_rms_norm", "AddRmsNorm");
    ge::OpDescPtr dynamic_quant_1 = std::make_shared<ge::OpDesc>("dynamic_quant_1", "DynamicQuant");
    ge::OpDescPtr dynamic_quant_2 = std::make_shared<ge::OpDesc>("dynamic_quant_2", "DynamicQuant");
    ge::OpDescPtr netoutput = std::make_shared<ge::OpDesc>("output", "NetOutput");

    data_x11->AddOutputDesc(desc_x2);
    data_x12->AddOutputDesc(desc_x2);
    data_x13->AddOutputDesc(desc_x2);
    data_x2->AddOutputDesc(desc_x2);
    data_gamma->AddOutputDesc(desc_gamma);
    data_smooth_scales1->AddOutputDesc(desc_gamma);
    data_smooth_scales2->AddOutputDesc(desc_gamma);
    add_1->AddInputDesc("x1", desc_x2);
    add_1->AddInputDesc("x2", desc_x2);
    add_1->AddOutputDesc("y", desc_x2);
    add_2->AddInputDesc("x1", desc_x2);
    add_2->AddInputDesc("x2", desc_x2);
    add_2->AddOutputDesc("y", desc_x2);
    add_rms_norm->AddInputDesc("x1", desc_x2);
    add_rms_norm->AddInputDesc("x2", desc_x2);
    add_rms_norm->AddInputDesc("gamma", desc_gamma);
    add_rms_norm->AddOutputDesc("y", desc_x2);
    add_rms_norm->AddOutputDesc("x", desc_x2);
    dynamic_quant_1->AddInputDesc("x", desc_x2);
    dynamic_quant_1->AddInputDesc("smooth_scales", desc_gamma);
    dynamic_quant_1->AddOutputDesc("y", desc_y);
    dynamic_quant_1->AddOutputDesc("scale", desc_scale);
    dynamic_quant_2->AddInputDesc("x", desc_x2);
    dynamic_quant_2->AddInputDesc("smooth_scales", desc_gamma);
    dynamic_quant_2->AddOutputDesc("y", desc_y);
    dynamic_quant_2->AddOutputDesc("scale", desc_scale);
    netoutput->AddInputDesc(desc_y);
    netoutput->AddInputDesc(desc_y);
    netoutput->AddInputDesc(desc_x2);
    netoutput->AddInputDesc(desc_x2);
    netoutput->AddInputDesc(desc_scale);
    netoutput->AddInputDesc(desc_scale);

    ge::NodePtr data_x11_node = compute_graph_ptr->AddNode(data_x11);
    ge::NodePtr data_x12_node = compute_graph_ptr->AddNode(data_x12);
    ge::NodePtr data_x13_node = compute_graph_ptr->AddNode(data_x13);
    ge::NodePtr data_x2_node = compute_graph_ptr->AddNode(data_x2);
    ge::NodePtr data_gamma_node = compute_graph_ptr->AddNode(data_gamma);
    ge::NodePtr data_smooth_scales1_node = compute_graph_ptr->AddNode(data_smooth_scales1);
    ge::NodePtr data_smooth_scales2_node = compute_graph_ptr->AddNode(data_smooth_scales2);
    ge::NodePtr add_1_node = compute_graph_ptr->AddNode(add_1);
    ge::NodePtr add_2_node = compute_graph_ptr->AddNode(add_2);
    ge::NodePtr add_rms_norm_node = compute_graph_ptr->AddNode(add_rms_norm);
    ge::NodePtr dynamic_quant_1_node = compute_graph_ptr->AddNode(dynamic_quant_1);
    ge::NodePtr dynamic_quant_2_node = compute_graph_ptr->AddNode(dynamic_quant_2);
    ge::NodePtr netoutput_node = compute_graph_ptr->AddNode(netoutput);

    // link node
    ge::GraphUtils::AddEdge(data_x11_node->GetOutDataAnchor(0), add_1_node->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(data_x12_node->GetOutDataAnchor(0), add_1_node->GetInDataAnchor(1));
    ge::GraphUtils::AddEdge(add_1_node->GetOutDataAnchor(0), add_2_node->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(data_x13_node->GetOutDataAnchor(0), add_2_node->GetInDataAnchor(1));
    ge::GraphUtils::AddEdge(add_2_node->GetOutDataAnchor(0), add_rms_norm_node->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(data_x2_node->GetOutDataAnchor(0), add_rms_norm_node->GetInDataAnchor(1));
    ge::GraphUtils::AddEdge(data_gamma_node->GetOutDataAnchor(0), add_rms_norm_node->GetInDataAnchor(2));
    ge::GraphUtils::AddEdge(add_rms_norm_node->GetOutDataAnchor(0), dynamic_quant_1_node->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(add_rms_norm_node->GetOutDataAnchor(0), dynamic_quant_2_node->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(data_smooth_scales1_node->GetOutDataAnchor(0), dynamic_quant_1_node->GetInDataAnchor(1));
    ge::GraphUtils::AddEdge(data_smooth_scales2_node->GetOutDataAnchor(0), dynamic_quant_2_node->GetInDataAnchor(1));
    ge::GraphUtils::AddEdge(dynamic_quant_1_node->GetOutDataAnchor(0), netoutput_node->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(dynamic_quant_2_node->GetOutDataAnchor(0), netoutput_node->GetInDataAnchor(1));
    ge::GraphUtils::AddEdge(add_rms_norm_node->GetOutDataAnchor(1), netoutput_node->GetInDataAnchor(2));
    ge::GraphUtils::AddEdge(add_rms_norm_node->GetOutDataAnchor(0), netoutput_node->GetInDataAnchor(3));
    ge::GraphUtils::AddEdge(dynamic_quant_1_node->GetOutDataAnchor(1), netoutput_node->GetInDataAnchor(4));
    ge::GraphUtils::AddEdge(dynamic_quant_2_node->GetOutDataAnchor(1), netoutput_node->GetInDataAnchor(5));

    auto ret = fe::FusionPassTestUtils::RunGraphFusionPass(
        "MultiAddRmsNormDynamicQuantFusionPass", fe::BUILT_IN_GRAPH_PASS, *compute_graph_ptr);
    fe::PlatformInfoManager::Instance().platform_info_map_.clear();
    EXPECT_EQ(ret, fe::SUCCESS);
}

TEST_F(multi_add_rms_norm_dynamic_quant_fusion_test, multi_add_rms_norm_dynamic_quant_fusion_test_dual_reshape)
{
    // set soc_version
    fe::PlatformInfo platform_info;
    fe::OptionalInfo opti_compilation_info;
    platform_info.soc_info.ai_core_cnt = 40;
    opti_compilation_info.soc_version = "Ascend910B1";
    platform_info.str_info.short_soc_version = "Ascend910B";
    fe::PlatformInfoManager::Instance().platform_info_map_["Ascend910B1"] = platform_info;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(opti_compilation_info);

    auto compute_graph_ptr = std::make_shared<ge::ComputeGraph>(this->test_info_->name());

    DESC_DATA(x2, ge::GeShape({1, 1024, 8192}), FORMAT_ND, ge::GeShape({1, 1024, 8192}), FORMAT_ND, DT_FLOAT16);
    DESC_DATA(gamma, ge::GeShape({8192}), FORMAT_ND, ge::GeShape({8192}), FORMAT_ND, DT_FLOAT16);
    DESC_DATA(scale, ge::GeShape({1, 1024}), FORMAT_ND, ge::GeShape({1, 1024}), FORMAT_ND, DT_FLOAT);
    DESC_DATA(y, ge::GeShape({1, 1024, 8192}), FORMAT_ND, ge::GeShape({1, 1024}), FORMAT_ND, DT_INT8);
    DESC_DATA(reshape, ge::GeShape({1024, 8192}), FORMAT_ND, ge::GeShape({1024, 8192}), FORMAT_ND, DT_FLOAT);

    ge::OpDescPtr data_x11 = std::make_shared<ge::OpDesc>("data_x11", "Data");
    ge::OpDescPtr data_x12 = std::make_shared<ge::OpDesc>("data_x12", "Data");
    ge::OpDescPtr data_x13 = std::make_shared<ge::OpDesc>("data_x13", "Data");
    ge::OpDescPtr data_x2 = std::make_shared<ge::OpDesc>("data_x2", "Data");
    ge::OpDescPtr data_gamma = std::make_shared<ge::OpDesc>("data_gamma", "Data");
    ge::OpDescPtr data_smooth_scales1 = std::make_shared<ge::OpDesc>("data_smooth_scales1", "Data");
    ge::OpDescPtr data_smooth_scales2 = std::make_shared<ge::OpDesc>("data_smooth_scales2", "Data");
    ge::OpDescPtr add_1 = std::make_shared<ge::OpDesc>("add_1", "Add");
    ge::OpDescPtr add_2 = std::make_shared<ge::OpDesc>("add_2", "Add");
    ge::OpDescPtr add_rms_norm = std::make_shared<ge::OpDesc>("add_rms_norm", "AddRmsNorm");
    ge::OpDescPtr reshape = std::make_shared<ge::OpDesc>("reshape", "Reshape");
    ge::OpDescPtr dynamic_quant_1 = std::make_shared<ge::OpDesc>("dynamic_quant_1", "DynamicQuant");
    ge::OpDescPtr dynamic_quant_2 = std::make_shared<ge::OpDesc>("dynamic_quant_2", "DynamicQuant");
    ge::OpDescPtr netoutput = std::make_shared<ge::OpDesc>("output", "NetOutput");

    data_x11->AddOutputDesc(desc_x2);
    data_x12->AddOutputDesc(desc_x2);
    data_x13->AddOutputDesc(desc_x2);
    data_x2->AddOutputDesc(desc_x2);
    data_gamma->AddOutputDesc(desc_gamma);
    data_smooth_scales1->AddOutputDesc(desc_gamma);
    data_smooth_scales2->AddOutputDesc(desc_gamma);
    add_1->AddInputDesc("x1", desc_x2);
    add_1->AddInputDesc("x2", desc_x2);
    add_1->AddOutputDesc("y", desc_x2);
    add_2->AddInputDesc("x1", desc_x2);
    add_2->AddInputDesc("x2", desc_x2);
    add_2->AddOutputDesc("y", desc_x2);
    add_rms_norm->AddInputDesc("x1", desc_x2);
    add_rms_norm->AddInputDesc("x2", desc_x2);
    add_rms_norm->AddInputDesc("gamma", desc_gamma);
    add_rms_norm->AddOutputDesc("y", desc_x2);
    add_rms_norm->AddOutputDesc("x", desc_x2);
    reshape->AddInputDesc("x", desc_x2);
    reshape->AddOutputDesc("y", desc_reshape);
    dynamic_quant_1->AddInputDesc("x", desc_x2);
    dynamic_quant_1->AddInputDesc("smooth_scales", desc_gamma);
    dynamic_quant_1->AddOutputDesc("y", desc_y);
    dynamic_quant_1->AddOutputDesc("scale", desc_scale);
    dynamic_quant_2->AddInputDesc("x", desc_x2);
    dynamic_quant_2->AddInputDesc("smooth_scales", desc_gamma);
    dynamic_quant_2->AddOutputDesc("y", desc_y);
    dynamic_quant_2->AddOutputDesc("scale", desc_scale);
    netoutput->AddInputDesc(desc_y);
    netoutput->AddInputDesc(desc_y);
    netoutput->AddInputDesc(desc_x2);
    netoutput->AddInputDesc(desc_x2);
    netoutput->AddInputDesc(desc_scale);
    netoutput->AddInputDesc(desc_scale);

    ge::NodePtr data_x11_node = compute_graph_ptr->AddNode(data_x11);
    ge::NodePtr data_x12_node = compute_graph_ptr->AddNode(data_x12);
    ge::NodePtr data_x13_node = compute_graph_ptr->AddNode(data_x13);
    ge::NodePtr data_x2_node = compute_graph_ptr->AddNode(data_x2);
    ge::NodePtr data_gamma_node = compute_graph_ptr->AddNode(data_gamma);
    ge::NodePtr data_smooth_scales1_node = compute_graph_ptr->AddNode(data_smooth_scales1);
    ge::NodePtr data_smooth_scales2_node = compute_graph_ptr->AddNode(data_smooth_scales2);
    ge::NodePtr add_1_node = compute_graph_ptr->AddNode(add_1);
    ge::NodePtr add_2_node = compute_graph_ptr->AddNode(add_2);
    ge::NodePtr add_rms_norm_node = compute_graph_ptr->AddNode(add_rms_norm);
    ge::NodePtr reshape_node = compute_graph_ptr->AddNode(reshape);
    ge::NodePtr dynamic_quant_1_node = compute_graph_ptr->AddNode(dynamic_quant_1);
    ge::NodePtr dynamic_quant_2_node = compute_graph_ptr->AddNode(dynamic_quant_2);
    ge::NodePtr netoutput_node = compute_graph_ptr->AddNode(netoutput);

    // link node
    ge::GraphUtils::AddEdge(data_x11_node->GetOutDataAnchor(0), add_1_node->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(data_x12_node->GetOutDataAnchor(0), add_1_node->GetInDataAnchor(1));
    ge::GraphUtils::AddEdge(add_1_node->GetOutDataAnchor(0), add_2_node->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(data_x13_node->GetOutDataAnchor(0), add_2_node->GetInDataAnchor(1));
    ge::GraphUtils::AddEdge(add_2_node->GetOutDataAnchor(0), add_rms_norm_node->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(data_x2_node->GetOutDataAnchor(0), add_rms_norm_node->GetInDataAnchor(1));
    ge::GraphUtils::AddEdge(data_gamma_node->GetOutDataAnchor(0), add_rms_norm_node->GetInDataAnchor(2));
    ge::GraphUtils::AddEdge(add_rms_norm_node->GetOutDataAnchor(0), dynamic_quant_1_node->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(add_rms_norm_node->GetOutDataAnchor(0), dynamic_quant_2_node->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(add_rms_norm_node->GetOutDataAnchor(0), reshape_node->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(reshape_node->GetOutDataAnchor(0), dynamic_quant_1_node->GetInDataAnchor(1));
    ge::GraphUtils::AddEdge(reshape_node->GetOutDataAnchor(0), dynamic_quant_2_node->GetInDataAnchor(1));
    ge::GraphUtils::AddEdge(dynamic_quant_1_node->GetOutDataAnchor(0), netoutput_node->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(dynamic_quant_2_node->GetOutDataAnchor(0), netoutput_node->GetInDataAnchor(1));
    ge::GraphUtils::AddEdge(add_rms_norm_node->GetOutDataAnchor(1), netoutput_node->GetInDataAnchor(2));
    ge::GraphUtils::AddEdge(reshape_node->GetOutDataAnchor(0), netoutput_node->GetInDataAnchor(3));
    ge::GraphUtils::AddEdge(dynamic_quant_1_node->GetOutDataAnchor(1), netoutput_node->GetInDataAnchor(4));
    ge::GraphUtils::AddEdge(dynamic_quant_2_node->GetOutDataAnchor(1), netoutput_node->GetInDataAnchor(5));

    auto ret = fe::FusionPassTestUtils::RunGraphFusionPass(
        "MultiAddRmsNormDynamicQuantFusionPass", fe::BUILT_IN_GRAPH_PASS, *compute_graph_ptr);
    fe::PlatformInfoManager::Instance().platform_info_map_.clear();
    EXPECT_EQ(ret, fe::SUCCESS);
}

TEST_F(multi_add_rms_norm_dynamic_quant_fusion_test, multi_add_rms_norm_dynamic_quant_fusion_test_sole)
{
    // set soc_version
    fe::PlatformInfo platform_info;
    fe::OptionalInfo opti_compilation_info;
    platform_info.soc_info.ai_core_cnt = 40;
    opti_compilation_info.soc_version = "Ascend910B1";
    platform_info.str_info.short_soc_version = "Ascend910B";
    fe::PlatformInfoManager::Instance().platform_info_map_["Ascend910B1"] = platform_info;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(opti_compilation_info);

    auto compute_graph_ptr = std::make_shared<ge::ComputeGraph>(this->test_info_->name());

    DESC_DATA(x2, ge::GeShape({1, 1024, 8192}), FORMAT_ND, ge::GeShape({1, 1024, 8192}), FORMAT_ND, DT_FLOAT16);
    DESC_DATA(gamma, ge::GeShape({8192}), FORMAT_ND, ge::GeShape({8192}), FORMAT_ND, DT_FLOAT16);
    DESC_DATA(scale, ge::GeShape({1, 1024}), FORMAT_ND, ge::GeShape({1, 1024}), FORMAT_ND, DT_FLOAT);
    DESC_DATA(y, ge::GeShape({1, 1024, 8192}), FORMAT_ND, ge::GeShape({1, 1024}), FORMAT_ND, DT_INT8);

    ge::OpDescPtr data_x11 = std::make_shared<ge::OpDesc>("data_x11", "Data");
    ge::OpDescPtr data_x12 = std::make_shared<ge::OpDesc>("data_x12", "Data");
    ge::OpDescPtr data_x13 = std::make_shared<ge::OpDesc>("data_x13", "Data");
    ge::OpDescPtr data_x2 = std::make_shared<ge::OpDesc>("data_x2", "Data");
    ge::OpDescPtr data_gamma = std::make_shared<ge::OpDesc>("data_gamma", "Data");
    ge::OpDescPtr data_smooth_scales = std::make_shared<ge::OpDesc>("data_smooth_scales", "Data");
    ge::OpDescPtr add_1 = std::make_shared<ge::OpDesc>("add_1", "Add");
    ge::OpDescPtr add_2 = std::make_shared<ge::OpDesc>("add_2", "Add");
    ge::OpDescPtr add_rms_norm = std::make_shared<ge::OpDesc>("add_rms_norm", "AddRmsNorm");
    ge::OpDescPtr dynamic_quant_1 = std::make_shared<ge::OpDesc>("dynamic_quant_1", "DynamicQuant");
    ge::OpDescPtr netoutput = std::make_shared<ge::OpDesc>("output", "NetOutput");

    data_x11->AddOutputDesc(desc_x2);
    data_x12->AddOutputDesc(desc_x2);
    data_x13->AddOutputDesc(desc_x2);
    data_x2->AddOutputDesc(desc_x2);
    data_gamma->AddOutputDesc(desc_gamma);
    data_smooth_scales->AddOutputDesc(desc_gamma);
    add_1->AddInputDesc("x1", desc_x2);
    add_1->AddInputDesc("x2", desc_x2);
    add_1->AddOutputDesc("y", desc_x2);
    add_2->AddInputDesc("x1", desc_x2);
    add_2->AddInputDesc("x2", desc_x2);
    add_2->AddOutputDesc("y", desc_x2);
    add_rms_norm->AddInputDesc("x1", desc_x2);
    add_rms_norm->AddInputDesc("x2", desc_x2);
    add_rms_norm->AddInputDesc("gamma", desc_gamma);
    add_rms_norm->AddOutputDesc("y", desc_x2);
    add_rms_norm->AddOutputDesc("x", desc_x2);
    dynamic_quant_1->AddInputDesc("x", desc_x2);
    dynamic_quant_1->AddInputDesc("smooth_scales", desc_gamma);
    dynamic_quant_1->AddOutputDesc("y", desc_y);
    dynamic_quant_1->AddOutputDesc("scale", desc_scale);
    netoutput->AddInputDesc(desc_y);
    netoutput->AddInputDesc(desc_x2);
    netoutput->AddInputDesc(desc_x2);
    netoutput->AddInputDesc(desc_scale);

    ge::NodePtr data_x11_node = compute_graph_ptr->AddNode(data_x11);
    ge::NodePtr data_x12_node = compute_graph_ptr->AddNode(data_x12);
    ge::NodePtr data_x13_node = compute_graph_ptr->AddNode(data_x13);
    ge::NodePtr data_x2_node = compute_graph_ptr->AddNode(data_x2);
    ge::NodePtr data_gamma_node = compute_graph_ptr->AddNode(data_gamma);
    ge::NodePtr data_smooth_scales_node = compute_graph_ptr->AddNode(data_smooth_scales);
    ge::NodePtr add_1_node = compute_graph_ptr->AddNode(add_1);
    ge::NodePtr add_2_node = compute_graph_ptr->AddNode(add_2);
    ge::NodePtr add_rms_norm_node = compute_graph_ptr->AddNode(add_rms_norm);
    ge::NodePtr dynamic_quant_1_node = compute_graph_ptr->AddNode(dynamic_quant_1);
    ge::NodePtr netoutput_node = compute_graph_ptr->AddNode(netoutput);

    ge::GraphUtils::AddEdge(data_x11_node->GetOutDataAnchor(0), add_1_node->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(data_x12_node->GetOutDataAnchor(0), add_1_node->GetInDataAnchor(1));
    ge::GraphUtils::AddEdge(add_1_node->GetOutDataAnchor(0), add_2_node->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(data_x13_node->GetOutDataAnchor(0), add_2_node->GetInDataAnchor(1));
    ge::GraphUtils::AddEdge(add_2_node->GetOutDataAnchor(0), add_rms_norm_node->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(data_x2_node->GetOutDataAnchor(0), add_rms_norm_node->GetInDataAnchor(1));
    ge::GraphUtils::AddEdge(data_gamma_node->GetOutDataAnchor(0), add_rms_norm_node->GetInDataAnchor(2));
    ge::GraphUtils::AddEdge(add_rms_norm_node->GetOutDataAnchor(0), dynamic_quant_1_node->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(data_smooth_scales_node->GetOutDataAnchor(0), dynamic_quant_1_node->GetInDataAnchor(1));
    ge::GraphUtils::AddEdge(dynamic_quant_1_node->GetOutDataAnchor(0), netoutput_node->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(add_rms_norm_node->GetOutDataAnchor(1), netoutput_node->GetInDataAnchor(1));
    ge::GraphUtils::AddEdge(add_rms_norm_node->GetOutDataAnchor(0), netoutput_node->GetInDataAnchor(2));
    ge::GraphUtils::AddEdge(dynamic_quant_1_node->GetOutDataAnchor(1), netoutput_node->GetInDataAnchor(3));

    auto ret = fe::FusionPassTestUtils::RunGraphFusionPass(
        "MultiAddRmsNormDynamicQuantFusionPass", fe::BUILT_IN_GRAPH_PASS, *compute_graph_ptr);
    fe::PlatformInfoManager::Instance().platform_info_map_.clear();
    EXPECT_EQ(ret, fe::SUCCESS);
}
