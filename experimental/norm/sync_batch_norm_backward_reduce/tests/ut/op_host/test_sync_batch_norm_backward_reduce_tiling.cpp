#include <iostream>
#include <gtest/gtest.h>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "sync_batch_norm_backward_reduce_tiling_data.h"

namespace SyncBatchNormBackwardReduceUT {
using namespace std;
using namespace ge;
using namespace gert;
static const std::string OP_NAME = "SyncBatchNormBackwardReduce";

struct SyncBatchNormBackwardReduceTestParam {
    std::string caseName;
    std::initializer_list<int64_t> sum_dyShape;
    ge::DataType sum_dyDtype;
    ge::Format sum_dyFormat;
    std::initializer_list<int64_t> sum_dy_dx_padShape;
    ge::DataType sum_dy_dx_padDtype;
    ge::Format sum_dy_dx_padFormat;
    std::initializer_list<int64_t> meanShape;
    ge::DataType meanDtype;
    ge::Format meanFormat;
    std::initializer_list<int64_t> invert_stdShape;
    ge::DataType invert_stdDtype;
    ge::Format invert_stdFormat;
    std::initializer_list<int64_t> sum_dy_xmuShape;
    ge::DataType sum_dy_xmuDtype;
    ge::Format sum_dy_xmuFormat;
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

static SyncBatchNormBackwardReduceTestParam testCases[] = {
    {"sync_batch_norm_backward_reduce_0", {5}, ge::DT_FLOAT16, ge::FORMAT_ND, {5}, ge::DT_FLOAT16, ge::FORMAT_ND, {5}, ge::DT_FLOAT16, ge::FORMAT_ND, {5}, ge::DT_FLOAT16, ge::FORMAT_ND, {5}, ge::DT_FLOAT16, ge::FORMAT_ND, {5}, ge::DT_FLOAT16, ge::FORMAT_ND, "Ascend910B", ge::GRAPH_SUCCESS, 0UL, "0 1 0 ", {0}, 64, 262144, 4096},
};

class SyncBatchNormBackwardReduceTilingTest : public testing::TestWithParam<SyncBatchNormBackwardReduceTestParam> {
protected:
    static void SetUpTestCase() {
        std::cout << "SyncBatchNormBackwardReduceTilingTest SetUp." << std::endl;
    }
    static void TearDownTestCase() {
        std::cout << "SyncBatchNormBackwardReduceTilingTest TearDown." << std::endl;
    }
};

struct SyncBatchNormBackwardReduceCompileInfo {} compileInfo;

static void TestOneParamCase(const SyncBatchNormBackwardReduceTestParam &param)
{
    gert::StorageShape sum_dyShape = {param.sum_dyShape, param.sum_dyShape};
    gert::StorageShape sum_dy_dx_padShape = {param.sum_dy_dx_padShape, param.sum_dy_dx_padShape};
    gert::StorageShape meanShape = {param.meanShape, param.meanShape};
    gert::StorageShape invert_stdShape = {param.invert_stdShape, param.invert_stdShape};
    gert::StorageShape sum_dy_xmuShape = {param.sum_dy_xmuShape, param.sum_dy_xmuShape};
    gert::StorageShape yShape = {param.yShape, param.yShape};
    std::vector<gert::TilingContextPara::TensorDescription> inputTensorDesc_(
        {{sum_dyShape, param.sum_dyDtype, param.sum_dyFormat},
        {sum_dy_dx_padShape, param.sum_dy_dx_padDtype, param.sum_dy_dx_padFormat},
        {meanShape, param.meanDtype, param.meanFormat},
        {invert_stdShape, param.invert_stdDtype, param.invert_stdFormat}});
    std::vector<gert::TilingContextPara::TensorDescription> outputTensorDesc_(
        {{sum_dy_xmuShape, param.sum_dy_xmuDtype, param.sum_dy_xmuFormat},
        {yShape, param.yDtype, param.yFormat}});
    std::vector<gert::TilingContextPara::OpAttr> attrs_;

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

TEST_P(SyncBatchNormBackwardReduceTilingTest, tiling_test)
{
    const SyncBatchNormBackwardReduceTestParam &param = GetParam();
    TestOneParamCase(param);
}

INSTANTIATE_TEST_SUITE_P(
    SyncBatchNormBackwardReduceTilingTests,
    SyncBatchNormBackwardReduceTilingTest,
    testing::ValuesIn(testCases));

}
