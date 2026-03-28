#include <iostream>
#include <gtest/gtest.h>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "soft_shrink_grad_tiling_data.h"

namespace SoftShrinkGradUT {
using namespace std;
using namespace ge;
using namespace gert;
static const std::string OP_NAME = "SoftShrinkGrad";

struct SoftShrinkGradTestParam {
    std::string caseName;
    std::initializer_list<int64_t> gradOutputShape;
    ge::DataType gradOutputDtype;
    ge::Format gradOutputFormat;
    std::initializer_list<int64_t> selfShape;
    ge::DataType selfDtype;
    ge::Format selfFormat;
    std::initializer_list<int64_t> gradInputShape;
    ge::DataType gradInputDtype;
    ge::Format gradInputFormat;
    std::string socVersion;
    ge::graphStatus status;
    uint64_t expectTilingKey;
    std::string expectTilingData;
    std::vector<size_t> expectWorkspaces;
    uint64_t maxAIVNum;
    uint64_t ubSize;
    uint64_t tilingDataMaxSize;
    // Attr: lambd
    float lambd;
};

// TilingKey encoding: D_T_X(8bits) | BUFFER_MODE(8bits, at bit8+)
//   DT_FLOAT=0, DT_FLOAT16=1, DT_BF16=27; single=0, double=1
//   fp32 double: (1<<8)|0 = 256, fp16 double: (1<<8)|1 = 257, bf16 double: (1<<8)|27 = 283
//   fp32 single: (0<<8)|0 = 0,   fp16 single: (0<<8)|1 = 1,   bf16 single: (0<<8)|27 = 27
// TilingData serialized as int64_t array; float lambd stored as bit pattern:
//   0.5f=1056964608, 0.0f=0, 10.0f=1092616192
//
// Core allocation: effectiveCoreNum = min(coreNum, max(1, totalIdx/1024))
// Double buffer when blockFactor > 1024
//
// bufferNum: double=8, single=5 (same for fp32, fp16, bf16)
// fp32 single: ubSize=262144, typeSize=4, bufferNum=5 → 262144/4/5=13107→align64→13056
// fp16 single: ubSize=262144, typeSize=2, bufferNum=5 → 262144/2/5=26214→align64→26176
// bf16 single: ubSize=262144, typeSize=2, bufferNum=5 → 262144/2/5=26214→align64→26176
// fp32 double: ubSize=262144, typeSize=4, bufferNum=8 → 262144/4/8=8192
// fp16 double: ubSize=262144, typeSize=2, bufferNum=8 → 262144/2/8=16384
static SoftShrinkGradTestParam testCases[] = {
    // FP32, shape [32,64]=2048 elements, 2 cores (2048/1024=2), blockFactor=1024, single buffer
    {"fp32_2d_32x64",
     {32, 64}, ge::DT_FLOAT, ge::FORMAT_ND,
     {32, 64}, ge::DT_FLOAT, ge::FORMAT_ND,
     {32, 64}, ge::DT_FLOAT, ge::FORMAT_ND,
     "Ascend910B", ge::GRAPH_SUCCESS, 0UL, "2048 1024 13056 1056964608 ",
     {0}, 64, 262144, 4096, 0.5f},

    // FP16, shape [32,64]=2048 elements, 2 cores, single buffer
    {"fp16_2d_32x64",
     {32, 64}, ge::DT_FLOAT16, ge::FORMAT_ND,
     {32, 64}, ge::DT_FLOAT16, ge::FORMAT_ND,
     {32, 64}, ge::DT_FLOAT16, ge::FORMAT_ND,
     "Ascend910B", ge::GRAPH_SUCCESS, 1UL, "2048 1024 26176 1056964608 ",
     {0}, 64, 262144, 4096, 0.5f},

    // BF16, shape [32,64]=2048 elements, 2 cores, single buffer
    {"bf16_2d_32x64",
     {32, 64}, ge::DT_BF16, ge::FORMAT_ND,
     {32, 64}, ge::DT_BF16, ge::FORMAT_ND,
     {32, 64}, ge::DT_BF16, ge::FORMAT_ND,
     "Ascend910B", ge::GRAPH_SUCCESS, 27UL, "2048 1024 26176 1056964608 ",
     {0}, 64, 262144, 4096, 0.5f},

    // FP32, small shape [4,8]=32 elements, 1 core, single buffer
    {"fp32_small_single_buffer",
     {4, 8}, ge::DT_FLOAT, ge::FORMAT_ND,
     {4, 8}, ge::DT_FLOAT, ge::FORMAT_ND,
     {4, 8}, ge::DT_FLOAT, ge::FORMAT_ND,
     "Ascend910B", ge::GRAPH_SUCCESS, 0UL, "32 32 13056 1056964608 ",
     {0}, 64, 262144, 4096, 0.5f},

    // BF16, small shape [4,8]=32 elements, 1 core, single buffer
    {"bf16_small_single_buffer",
     {4, 8}, ge::DT_BF16, ge::FORMAT_ND,
     {4, 8}, ge::DT_BF16, ge::FORMAT_ND,
     {4, 8}, ge::DT_BF16, ge::FORMAT_ND,
     "Ascend910B", ge::GRAPH_SUCCESS, 27UL, "32 32 26176 1056964608 ",
     {0}, 64, 262144, 4096, 0.5f},

    // FP32 with lambd=0.0, 2048 elements, 2 cores, single buffer
    {"fp32_lambd_zero",
     {32, 64}, ge::DT_FLOAT, ge::FORMAT_ND,
     {32, 64}, ge::DT_FLOAT, ge::FORMAT_ND,
     {32, 64}, ge::DT_FLOAT, ge::FORMAT_ND,
     "Ascend910B", ge::GRAPH_SUCCESS, 0UL, "2048 1024 13056 0 ",
     {0}, 64, 262144, 4096, 0.0f},

    // FP32 with lambd=10.0, 2048 elements, 2 cores, single buffer
    {"fp32_lambd_large",
     {32, 64}, ge::DT_FLOAT, ge::FORMAT_ND,
     {32, 64}, ge::DT_FLOAT, ge::FORMAT_ND,
     {32, 64}, ge::DT_FLOAT, ge::FORMAT_ND,
     "Ascend910B", ge::GRAPH_SUCCESS, 0UL, "2048 1024 13056 1092616192 ",
     {0}, 64, 262144, 4096, 10.0f},

    // BF16 with lambd=0.0, 2048 elements, 2 cores, single buffer
    {"bf16_lambd_zero",
     {32, 64}, ge::DT_BF16, ge::FORMAT_ND,
     {32, 64}, ge::DT_BF16, ge::FORMAT_ND,
     {32, 64}, ge::DT_BF16, ge::FORMAT_ND,
     "Ascend910B", ge::GRAPH_SUCCESS, 27UL, "2048 1024 26176 0 ",
     {0}, 64, 262144, 4096, 0.0f},
};

class SoftShrinkGradTilingTest : public testing::TestWithParam<SoftShrinkGradTestParam> {
protected:
    static void SetUpTestCase() {
        std::cout << "SoftShrinkGradTilingTest SetUp." << std::endl;
    }
    static void TearDownTestCase() {
        std::cout << "SoftShrinkGradTilingTest TearDown." << std::endl;
    }
};

struct SoftShrinkGradCompileInfo {} compileInfo;

static void TestOneParamCase(const SoftShrinkGradTestParam &param)
{
    std::cout << "[TEST_CASE] " << param.caseName << " (lambd=" << param.lambd << ")" << std::endl;
    gert::StorageShape gradOutputShape = {param.gradOutputShape, param.gradOutputShape};
    gert::StorageShape selfShape = {param.selfShape, param.selfShape};
    gert::StorageShape gradInputShape = {param.gradInputShape, param.gradInputShape};
    std::vector<gert::TilingContextPara::TensorDescription> inputTensorDesc_(
        {{gradOutputShape, param.gradOutputDtype, param.gradOutputFormat},
         {selfShape, param.selfDtype, param.selfFormat}});
    std::vector<gert::TilingContextPara::TensorDescription> outputTensorDesc_(
        {{gradInputShape, param.gradInputDtype, param.gradInputFormat}});

    // Attr: lambd (float)
    std::vector<gert::TilingContextPara::OpAttr> attrs_;
    attrs_.push_back(gert::TilingContextPara::OpAttr("lambd", Ops::Math::AnyValue::CreateFrom<float>(param.lambd)));

    gert::TilingContextPara tilingContextPara(
        OP_NAME,
        inputTensorDesc_,
        outputTensorDesc_,
        attrs_,
        &compileInfo,
        param.maxAIVNum,
        param.ubSize,
        param.tilingDataMaxSize);

    ExecuteTestCase(tilingContextPara, param.status, param.expectTilingKey,
                    param.expectTilingData, param.expectWorkspaces);
}

TEST_P(SoftShrinkGradTilingTest, tiling_test)
{
    const SoftShrinkGradTestParam &param = GetParam();
    TestOneParamCase(param);
}

INSTANTIATE_TEST_SUITE_P(
    SoftShrinkGradTilingTests,
    SoftShrinkGradTilingTest,
    testing::ValuesIn(testCases));

}
