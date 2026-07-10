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
    std::initializer_list<int64_t> input_gradShape;
    ge::DataType input_gradDtype;
    ge::Format input_gradFormat;
    std::initializer_list<int64_t> input_xShape;
    ge::DataType input_xDtype;
    ge::Format input_xFormat;
    std::initializer_list<int64_t> output_yShape;
    ge::DataType output_yDtype;
    ge::Format output_yFormat;
    std::string socVersion;
    ge::graphStatus status;
    uint64_t expectTilingKey;
    std::string expectTilingData;
    std::vector<size_t> expectWorkspaces;
    uint64_t maxAIVNum;
    uint64_t ubSize;
    uint64_t tilingDataMaxSize;
};

static SoftShrinkGradTestParam testCases[] = {
    {"soft_shrink_grad_0", {5}, ge::DT_FLOAT16, ge::FORMAT_ND, {5}, ge::DT_FLOAT16, ge::FORMAT_ND, {5}, ge::DT_FLOAT16, ge::FORMAT_ND, "Ascend910B", ge::GRAPH_SUCCESS, 0UL, "0 1 0 ", {0}, 64, 262144, 4096},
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
    gert::StorageShape input_gradShape = {param.input_gradShape, param.input_gradShape};
    gert::StorageShape input_xShape = {param.input_xShape, param.input_xShape};
    gert::StorageShape output_yShape = {param.output_yShape, param.output_yShape};
    std::vector<gert::TilingContextPara::TensorDescription> inputTensorDesc_(
        {{input_gradShape, param.input_gradDtype, param.input_gradFormat},
        {input_xShape, param.input_xDtype, param.input_xFormat}});
    std::vector<gert::TilingContextPara::TensorDescription> outputTensorDesc_(
        {{output_yShape, param.output_yDtype, param.output_yFormat}});
    std::vector<gert::TilingContextPara::OpAttr> attrs_;
    attrs_.push_back(gert::TilingContextPara::OpAttr("lambd", Ops::Math::AnyValue::CreateFrom<float>(0.5f)));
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
