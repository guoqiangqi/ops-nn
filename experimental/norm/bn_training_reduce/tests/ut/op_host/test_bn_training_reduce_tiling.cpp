#include "gtest/gtest.h"
#include <iostream>
#include <cstring>
#include "tiling_case_executor.h"

using namespace std;
using TensorDesc = gert::TilingContextPara::TensorDescription;
using OpAttr = gert::TilingContextPara::OpAttr;

struct LocalTilingData {
    uint32_t core_num;
    uint32_t channels;
    uint32_t reduceDim;
};

struct BnTrainingReduceCompileInfo {};
static BnTrainingReduceCompileInfo g_compileInfo;

class BnTrainingReduceTilingTest : public testing::Test {
protected:
    void SetUp() override {}
    void TearDown() override {}

    void RunTilingTestCase(std::initializer_list<int64_t> shape, uint32_t exp_core_num, uint32_t exp_channels, uint32_t exp_reduceDim) {
        gert::StorageShape x_shape(shape, shape);
        
        std::vector<TensorDesc> inputs;
        inputs.emplace_back(TensorDesc(x_shape, ge::DT_FLOAT, ge::FORMAT_ND));

        gert::StorageShape out_shape({(int64_t)exp_channels}, {(int64_t)exp_channels});

        std::vector<TensorDesc> outputs;
        outputs.emplace_back(TensorDesc(out_shape, ge::DT_FLOAT, ge::FORMAT_ND)); // sum
        outputs.emplace_back(TensorDesc(out_shape, ge::DT_FLOAT, ge::FORMAT_ND)); // square_sum
        
        std::vector<OpAttr> attrs;

        gert::TilingContextPara para("BnTrainingReduce", inputs, outputs, attrs, &g_compileInfo);

        TilingInfo info;
        bool ok = ExecuteTiling(para, info);
        ASSERT_TRUE(ok);
        ASSERT_GE(info.tilingDataSize, sizeof(LocalTilingData)) << "Tiling data size too small";

        LocalTilingData td;
        memcpy(&td, info.tilingData.get(), sizeof(LocalTilingData));

        EXPECT_EQ(td.core_num, exp_core_num);
        EXPECT_EQ(td.channels, exp_channels);
        EXPECT_EQ(td.reduceDim, exp_reduceDim);
    }
};

TEST_F(BnTrainingReduceTilingTest, Normal4D) {
    RunTilingTestCase({3, 2, 4, 4}, 1, 3, 32);
}

TEST_F(BnTrainingReduceTilingTest, SingleDim) {
    RunTilingTestCase({5}, 1, 5, 1);
}

TEST_F(BnTrainingReduceTilingTest, Scalar) {
    RunTilingTestCase({}, 1, 1, 1);
}

TEST_F(BnTrainingReduceTilingTest, TwoDims) {
    RunTilingTestCase({256, 1024}, 1, 256, 1024);
}

TEST_F(BnTrainingReduceTilingTest, ManyDims) {
    RunTilingTestCase({8, 2, 3, 4, 5}, 1, 8, 120);
}

TEST_F(BnTrainingReduceTilingTest, ZeroSizeDim) {
    RunTilingTestCase({3, 0, 4}, 1, 3, 0);
}

TEST_F(BnTrainingReduceTilingTest, LargeNetwork) {
    RunTilingTestCase({1024, 256, 14, 14}, 1, 1024, 50176);
}

TEST_F(BnTrainingReduceTilingTest, PrimeDims) {
    RunTilingTestCase({7, 13, 23}, 1, 7, 299);
}

TEST_F(BnTrainingReduceTilingTest, OnesDims) {
    RunTilingTestCase({1, 1, 1, 1}, 1, 1, 1);
}
