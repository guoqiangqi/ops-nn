#include <iostream>
#include <gtest/gtest.h>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "mse_loss_tiling_data.h"

namespace MseLossUT {
using namespace std;
using namespace ge;
using namespace gert;
static const std::string OP_NAME = "MseLoss";

struct MseLossTestParam {
    std::string caseName;
    std::initializer_list<int64_t> predictShape;
    ge::DataType predictDtype;
    ge::Format predictFormat;
    std::initializer_list<int64_t> labelShape;
    ge::DataType labelDtype;
    ge::Format labelFormat;
    std::initializer_list<int64_t> yShape;
    ge::DataType yDtype;
    ge::Format yFormat;
    std::string socVersion;
    ge::graphStatus status;
    uint64_t expectTilingKey;
    std::string expectTilingData;
    std::vector<size_t> expectWorkspaces;
    uint64_t maxAIVNum;
    uint64_t ubSize;
    uint64_t tilingDataMaxSize;
};

static MseLossTestParam testCases[] = {
    {"mse_loss_0", {3, 5}, ge::DT_FLOAT16, ge::FORMAT_ND, {3, 5}, ge::DT_FLOAT16, ge::FORMAT_ND, {1}, ge::DT_FLOAT16, ge::FORMAT_ND, "Ascend910B", ge::GRAPH_SUCCESS, 0UL, "0 1 0 ", {0}, 64, 262144, 4096},
};

class MseLossTilingTest : public testing::TestWithParam<MseLossTestParam> {
protected:
    static void SetUpTestCase() {
        std::cout << "MseLossTilingTest SetUp." << std::endl;
    }
    static void TearDownTestCase() {
        std::cout << "MseLossTilingTest TearDown." << std::endl;
    }
};

struct MseLossCompileInfo {} compileInfo;

static void TestOneParamCase(const MseLossTestParam &param)
{
    gert::StorageShape predictShape = {param.predictShape, param.predictShape};
    gert::StorageShape labelShape = {param.labelShape, param.labelShape};
    gert::StorageShape yShape = {param.yShape, param.yShape};
    std::vector<gert::TilingContextPara::TensorDescription> inputTensorDesc_(
        {{predictShape, param.predictDtype, param.predictFormat},
        {labelShape, param.labelDtype, param.labelFormat}});
    std::vector<gert::TilingContextPara::TensorDescription> outputTensorDesc_(
        {{yShape, param.yDtype, param.yFormat}});
    std::vector<gert::TilingContextPara::OpAttr> attrs_;
    attrs_.push_back(gert::TilingContextPara::OpAttr("reduction", Ops::Math::AnyValue::CreateFrom<std::string>("mean")));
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

TEST_P(MseLossTilingTest, tiling_test)
{
    const MseLossTestParam &param = GetParam();
    TestOneParamCase(param);
}

INSTANTIATE_TEST_SUITE_P(
    MseLossTilingTests,
    MseLossTilingTest,
    testing::ValuesIn(testCases));

}
