#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <string>
#include <vector>
#include <gtest/gtest.h>
#include "kernel_run_context_facker.h"
#include "platform/platform_infos_def.h"
#include "test_cube_util.h"
#include "ut_op_util.h"
#include "../../../../op_kernel/arch35/hard_sigmoid_grad_tiling_data.h"
#include "../../../../op_kernel/arch35/hard_sigmoid_grad_tiling_key.h"

namespace optiling { struct HardSigmoidGradCompileInfo {}; }

namespace {
constexpr const char* kCompileInfo = R"({"hardware_info":{"UB_SIZE":245760,"CORE_NUM":64}})";

struct TilingResult {
    ge::graphStatus status;
    uint32_t blockDim;
    uint64_t key;
    HardSigmoidGradTilingData data;
    size_t workspace;
};

TilingResult RunCase(const std::vector<int64_t>& gradDims, const std::vector<int64_t>& selfDims,
                     const std::vector<int64_t>& outputDims, ge::DataType gradType, ge::DataType selfType,
                     ge::DataType outputType, float alpha = 1.0f / 6.0f, float beta = 0.5f)
{
    gert::StorageShape grad;
    gert::StorageShape self;
    gert::StorageShape output;
    for (const auto dim : gradDims) {
        grad.MutableOriginShape().AppendDim(dim);
        grad.MutableStorageShape().AppendDim(dim);
    }
    for (const auto dim : selfDims) {
        self.MutableOriginShape().AppendDim(dim);
        self.MutableStorageShape().AppendDim(dim);
    }
    for (const auto dim : outputDims) {
        output.MutableOriginShape().AppendDim(dim);
        output.MutableStorageShape().AppendDim(dim);
    }
    std::map<std::string, std::string> socInfos, aicoreSpec, intrinsics;
    GetPlatFormInfos(kCompileInfo, socInfos, aicoreSpec, intrinsics);
    fe::PlatFormInfos platformInfo;
    platformInfo.Init();
    optiling::HardSigmoidGradCompileInfo compileInfo;
    auto tiling = gert::TilingData::CreateCap(4096);
    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(1);
    auto* workspace = reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get());
    auto holder = gert::TilingContextFaker()
                      .SetOpType("HardSigmoidGrad").NodeIoNum(2, 1).IrInstanceNum({1, 1})
                      .InputShapes({&grad, &self}).OutputShapes({&output}).CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, gradType, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, selfType, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, outputType, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"alpha", Ops::NN::AnyValue::CreateFrom<float>(alpha)},
                                  {"beta", Ops::NN::AnyValue::CreateFrom<float>(beta)}})
                      .TilingData(tiling.get()).Workspace(workspace).Build();
    auto* context = holder.GetContext<gert::TilingContext>();
    context->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl("HardSigmoidGrad");
    TilingResult result{impl == nullptr ? ge::GRAPH_FAILED : impl->tiling(context), context->GetBlockDim(),
                        context->GetTilingKey(), {}, reinterpret_cast<const size_t*>(workspace->GetData())[0]};
    if (result.status == ge::GRAPH_SUCCESS) {
        std::memcpy(&result.data, context->GetRawTilingData()->GetData(), sizeof(result.data));
    }
    return result;
}
}

TEST(HardSigmoidGradTilingTest, RejectsShapeOutputAndOverflow)
{
    EXPECT_EQ(RunCase({2, 6}, {3, 4}, {2, 6}, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT).status,
              ge::GRAPH_FAILED);
    EXPECT_EQ(RunCase({2, 3}, {2, 3}, {2, 4}, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT).status,
              ge::GRAPH_FAILED);
    EXPECT_EQ(RunCase({std::numeric_limits<int64_t>::max(), 2},
                      {std::numeric_limits<int64_t>::max(), 2},
                      {std::numeric_limits<int64_t>::max(), 2}, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT).status,
              ge::GRAPH_FAILED);
}

TEST(HardSigmoidGradTilingTest, ThreeDtypesSetFieldsKeyBlockDimAndWorkspace)
{
    const ge::DataType types[] = {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16};
    for (size_t i = 0; i < 3; ++i) {
        const auto result = RunCase({1025}, {1025}, {1025}, types[i], types[i], types[i], 0.25f, 0.5f);
        ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
        EXPECT_EQ(result.data.totalLength, 1025);
        EXPECT_GT(result.data.blockFactor, 0);
        EXPECT_GT(result.data.ubFactor, 0);
        EXPECT_FLOAT_EQ(result.data.alpha, 0.25f);
        EXPECT_FLOAT_EQ(result.data.beta, 0.5f);
        EXPECT_EQ(result.key, i);
        EXPECT_GT(result.blockDim, 0U);
        EXPECT_EQ(result.workspace, 0U);
    }
}

TEST(HardSigmoidGradTilingTest, RejectsInvalidAttributes)
{
    EXPECT_EQ(RunCase({16}, {16}, {16}, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT,
                       std::numeric_limits<float>::infinity()).status, ge::GRAPH_FAILED);
    EXPECT_EQ(RunCase({16}, {16}, {16}, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, 0.0f).status,
              ge::GRAPH_FAILED);
}
