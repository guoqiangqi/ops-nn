#include <iostream>
#include <vector>
#include <gtest/gtest.h>
#include "log/log.h"
#include "kernel_run_context_holder.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "test_cube_util.h"
#include "register/op_impl_registry.h"
#include "ut_op_util.h"
#include "ut_op_common.h"
#include "platform/platform_infos_def.h"
#include "tiling_context_faker.h"

using namespace ut_util;
using namespace std;
using namespace ge;

struct LocalTilingData {
    uint32_t core_num;
    uint32_t channels;
    uint32_t reduceDim;
};

class BnTrainingReduceTilingTest : public testing::Test {
protected:
    void SetUp() override {}
    void TearDown() override {}

    void RunTilingTestCase(std::initializer_list<int64_t> shape, uint32_t exp_core_num, uint32_t exp_channels, uint32_t exp_reduceDim, ge::DataType dtype = ge::DT_FLOAT, ge::Format format = ge::FORMAT_ND) {
        gert::StorageShape x_shape = {shape, shape};
        gert::StorageShape y1_shape = {{exp_channels}, {exp_channels}};
        gert::StorageShape y2_shape = {{exp_channels}, {exp_channels}};
        
        string compile_info_string = R"({
                "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                                "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true, "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                                "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                                "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                                "CORE_NUM": 48}
                                })";
        map<string, string> soc_infos;
        map<string, string> aicore_spec;
        map<string, string> intrinsics;
        GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

        // platform info
        fe::PlatFormInfos platform_info;
        platform_info.Init();

        // compile info
        struct BnTrainingReduceCompileInfo {};
        BnTrainingReduceCompileInfo compile_info;

        std::string op_type("BnTrainingReduce");
        auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;

        // tilingParseFunc simulate
        auto kernel_holder = gert::KernelRunContextHolder(); // Mock

        // tilingFunc simulate
        auto param = gert::TilingData::CreateCap(4096);
        auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
        auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
        ASSERT_NE(param, nullptr);
        auto holder = gert::TilingContextFaker()
                            .SetOpType("BnTrainingReduce")
                            .NodeIoNum(1, 2)
                            .IrInstanceNum({1}, {1, 1})
                            .InputShapes({&x_shape})
                            .OutputShapes({&y1_shape, &y2_shape})
                            .CompileInfo(&compile_info)
                            .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                            .NodeInputTd(0, dtype, format, format)
                            .NodeOutputTd(0, ge::DT_FLOAT, format, format)
                            .NodeOutputTd(1, ge::DT_FLOAT, format, format)
                            .TilingData(param.get())
                            .Workspace(ws_size)
                            .Build();
        
        gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
        
        ASSERT_NE(tiling_context, nullptr);
        EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);

        LocalTilingData td;
        memcpy(&td, tiling_context->GetRawTilingData()->GetData(), sizeof(LocalTilingData));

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

TEST_F(BnTrainingReduceTilingTest, FormatNCHW_FP16) {
    // shape NCHW: {N, C, H, W}, C = dim(1) = 3, reduceDim = N*H*W = 2 * 4 * 5 = 40
    RunTilingTestCase({2, 3, 4, 5}, 1, 3, 40, ge::DT_FLOAT16, ge::FORMAT_NCHW);
}

TEST_F(BnTrainingReduceTilingTest, FormatNHWC_FP32) {
    // shape NHWC: {N, H, W, C}, C = dim(3) = 6, reduceDim = N*H*W = 2 * 3 * 4 = 24
    RunTilingTestCase({2, 3, 4, 6}, 1, 6, 24, ge::DT_FLOAT, ge::FORMAT_NHWC);
}

TEST_F(BnTrainingReduceTilingTest, FormatNCDHW_BF16) {
    // shape NCDHW: {N, C, D, H, W}, C = dim(1) = 4, reduceDim = N*D*H*W = 2 * 3 * 4 * 5 = 120
    RunTilingTestCase({2, 4, 3, 4, 5}, 1, 4, 120, ge::DT_BF16, ge::FORMAT_NCDHW);
}

TEST_F(BnTrainingReduceTilingTest, FormatNC1HWC0_FP32) {
    // shape NC1HWC0: (N, C1, H, W, C0). channels = C1*C0 = 3*16 = 48, reduceDim = N*H*W = 40
    RunTilingTestCase({2, 3, 4, 5, 16}, 1, 48, 40, ge::DT_FLOAT, ge::FORMAT_NC1HWC0);
}

TEST_F(BnTrainingReduceTilingTest, FormatNDC1HWC0_FP32) {
    // shape NDC1HWC0: (N, D, C1, H, W, C0). channels = C1*C0 = 5*16 = 80, reduceDim = N*D*H*W = 252
    RunTilingTestCase({2, 3, 5, 6, 7, 16}, 1, 80, 252, ge::DT_FLOAT, ge::FORMAT_NDC1HWC0);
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
