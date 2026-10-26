/** Copyright (c) 2026 Huawei Technologies Co., Ltd. See LICENSE for licensing details. */
/*
 * Empty-Tensor delta case for the AddRmsNormQuant 3510 fusion pass.
 * Case set source: run/design/Validation.md §2.3 (FUSION-01).
 * Guards that a leading-dim empty shape (0,64) still passes the fusion guards
 * (tail dim 0 % 16 == 0; quant param element count equality) and the fused node
 * keeps the empty output shapes derived via InferShape (A-11). Expected green
 * on the pre-change implementation (fusion pass is zero-change for this increment).
 */
#include <gtest/gtest.h>
#include <map>
#include <string>
#include <vector>
#include "es_nn_ops.h"
#include "es_math_ops.h"
#include "ge/es_graph_builder.h"
#include "platform/platform_info.h"
#include "register/register_custom_pass.h"
#include "../../../op_graph/fusion_pass/add_rms_norm_quant_fusion_pass.h"

namespace ops {
namespace {
using ge::es::EsGraphBuilder;
using ge::es::EsTensorHolder;
constexpr float kEpsilon = 1e-5f;
const std::vector<int64_t> kEmptyShape{0, 64};
const std::vector<int64_t> kEmptyRstdShape{0, 1};
struct Config {
    ge::DataType dtype = ge::DT_FLOAT16;
    const std::vector<int64_t>* shape = &kEmptyShape;
    const std::vector<int64_t>* rstdShape = &kEmptyRstdShape;
};
std::string Type(const ge::GNode& node)
{
    ge::AscendString type;
    node.GetType(type);
    return type.GetString() ? type.GetString() : "";
}
void Describe(const EsTensorHolder& tensor, ge::DataType dtype, const std::vector<int64_t>& shape)
{
    ASSERT_EQ(tensor.GetProducer()->UpdateOutputDesc(tensor.GetProducerOutIndex(),
                                                     ge::TensorDesc(ge::Shape(shape), ge::FORMAT_ND, dtype)),
              ge::GRAPH_SUCCESS);
}
ge::GraphPtr Build(const Config& config)
{
    const std::vector<int64_t>& shape = *config.shape;
    EsGraphBuilder builder("AddRmsNormQuantEmptyFusionTest");
    int index = 0;
    auto input = [&](const std::string& name, ge::DataType dtype, const std::vector<int64_t>& tensorShape) {
        return builder.CreateInput(index++, name.c_str(), dtype, ge::FORMAT_ND, tensorShape);
    };
    auto x1 = input("x1", config.dtype, shape);
    auto x2 = input("x2", config.dtype, shape);
    auto gamma = input("gamma", config.dtype, {shape.back()});
    auto norm = ge::es::AddRmsNorm(x1, x2, gamma, kEpsilon);
    Describe(norm.y, config.dtype, shape);
    Describe(norm.x, config.dtype, shape);
    Describe(norm.rstd, ge::DT_FLOAT, *config.rstdShape);
    auto scale = input("scale", ge::DT_FLOAT, {shape.back()});
    auto quant = ge::es::Quantize(norm.y, scale, EsTensorHolder(nullptr), "torch.qint8", -1);
    Describe(quant, ge::DT_INT8, shape);
    auto graph = builder.BuildAndReset({quant, norm.x});
    // Supply the connected input descriptors available at the pass execution stage.
    for (auto node : graph->GetAllNodes()) {
        for (int port = 0; port < static_cast<int>(node.GetInputsSize()); ++port) {
            auto source = node.GetInDataNodesAndPortIndexs(port);
            if (source.first == nullptr) {
                continue;
            }
            ge::TensorDesc desc;
            EXPECT_EQ(source.first->GetOutputDesc(source.second, desc), ge::GRAPH_SUCCESS);
            EXPECT_EQ(node.UpdateInputDesc(port, desc), ge::GRAPH_SUCCESS);
        }
    }
    return graph;
}
int Count(const ge::GraphPtr& graph, const std::string& type)
{
    int count = 0;
    for (const auto& node : graph->GetAllNodes()) {
        count += Type(node) == type;
    }
    return count;
}
class AddRmsNormQuantEmptyFusionTest : public testing::Test {
protected:
    fe::OptionalInfo saved_legacy_;
    fe::OptionalInfos saved_options_;
    void SetUp() override
    {
        auto& manager = fe::PlatformInfoManager::Instance();
        saved_legacy_ = manager.opti_compilation_info_;
        saved_options_ = manager.opti_compilation_infos_;
        fe::PlatformInfo legacy;
        legacy.str_info.short_soc_version = "Ascend950";
        manager.platform_info_map_["AddRmsNormQuantEmptyFusionTest"] = legacy;
        fe::OptionalInfo legacy_options;
        legacy_options.soc_version = "AddRmsNormQuantEmptyFusionTest";
        manager.SetOptionalCompilationInfo(legacy_options);
        fe::PlatFormInfos platform;
        ASSERT_TRUE(platform.Init());
        std::map<std::string, std::string> version{{"NpuArch", "3510"}};
        platform.SetPlatformRes("version", version);
        manager.platform_infos_map_["AddRmsNormQuantEmptyFusionTest"] = platform;
        fe::OptionalInfos options;
        ASSERT_TRUE(options.Init());
        options.SetSocVersion("AddRmsNormQuantEmptyFusionTest");
        manager.SetOptionalCompilationInfo(options);
    }
    void TearDown() override
    {
        auto& manager = fe::PlatformInfoManager::Instance();
        manager.opti_compilation_info_ = saved_legacy_;
        manager.opti_compilation_infos_ = saved_options_;
        manager.platform_info_map_.erase("AddRmsNormQuantEmptyFusionTest");
        manager.platform_infos_map_.erase("AddRmsNormQuantEmptyFusionTest");
    }
};

// FUSION-01: leading-dim empty (0,64) graph must still fuse into one AddRmsNormQuant node and the
// fused outputs must keep the empty shapes (InferShape-derived; framework handles empty execution).
TEST_F(AddRmsNormQuantEmptyFusionTest, fuses_leading_empty_shape)
{
    Config config;
    auto graph = Build(config);
    ASSERT_NE(graph, nullptr);
    std::vector<ge::TensorDesc> expected_outputs;
    for (const auto& node : graph->GetAllNodes()) {
        if (Type(node) != "NetOutput") {
            continue;
        }
        for (int port = 0; port < static_cast<int>(node.GetInputsSize()); ++port) {
            auto source = node.GetInDataNodesAndPortIndexs(port);
            ASSERT_NE(source.first, nullptr);
            ge::TensorDesc desc;
            ASSERT_EQ(source.first->GetOutputDesc(source.second, desc), ge::GRAPH_SUCCESS);
            expected_outputs.push_back(desc);
        }
    }
    ge::CustomPassContext context;
    context.SetPassName("AddRmsNormQuantFusionPass");
    AddRmsNormQuantFusionPass pass;
    const auto status = pass.Run(graph, context);
    ASSERT_EQ(status, ge::SUCCESS);
    EXPECT_EQ(Count(graph, "AddRmsNormQuant"), 1);
    EXPECT_EQ(Count(graph, "AddRmsNorm"), 0);
    EXPECT_EQ(Count(graph, "Quantize"), 0);
    for (const auto& node : graph->GetAllNodes()) {
        if (Type(node) != "NetOutput") {
            continue;
        }
        ASSERT_EQ(node.GetInputsSize(), expected_outputs.size());
        for (int port = 0; port < static_cast<int>(node.GetInputsSize()); ++port) {
            auto source = node.GetInDataNodesAndPortIndexs(port);
            ASSERT_NE(source.first, nullptr);
            ge::TensorDesc desc;
            ASSERT_EQ(source.first->GetOutputDesc(source.second, desc), ge::GRAPH_SUCCESS);
            // Empty shapes must be preserved through the fused node (0-dim propagation).
            EXPECT_EQ(desc.GetShape().GetDims(), expected_outputs[port].GetShape().GetDims());
            EXPECT_EQ(desc.GetDataType(), expected_outputs[port].GetDataType());
        }
    }
}
} // namespace
} // namespace ops
