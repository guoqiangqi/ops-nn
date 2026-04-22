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

namespace optiling {
ge::graphStatus TilingFunc(gert::TilingContext* context);
}

struct LocalTilingData {
    uint32_t core_num;
    uint32_t channels;
    uint32_t reduce_dim;
};

class BnTrainingReduceTilingTest : public testing::Test {
protected:
    void SetUp() override {}
    void TearDown() override {}

    // 辅助：根据 format 推导 keepdims 输出 shape
    static std::vector<int64_t> KeepdimsOutShape(std::initializer_list<int64_t> in_shape,
                                                  ge::Format format) {
        switch (format) {
            case ge::FORMAT_NCHW: {
                auto v = std::vector<int64_t>(in_shape);
                return {1, v[1], 1, 1};
            }
            case ge::FORMAT_NHWC: {
                auto v = std::vector<int64_t>(in_shape);
                return {1, 1, 1, v[3]};
            }
            case ge::FORMAT_NCDHW: {
                auto v = std::vector<int64_t>(in_shape);
                return {1, v[1], 1, 1, 1};
            }
            case ge::FORMAT_NC1HWC0: {
                auto v = std::vector<int64_t>(in_shape);
                return {1, v[1], 1, 1, v[4]};
            }
            case ge::FORMAT_NDC1HWC0: {
                auto v = std::vector<int64_t>(in_shape);
                return {1, 1, v[2], 1, 1, v[5]};
            }
            default: {
                // ND：输出 1D [channel]，channel = dim(0)
                auto v = std::vector<int64_t>(in_shape);
                int64_t ch = (v.size() >= 1) ? v[0] : 1;
                return {ch};
            }
        }
    }

    void RunTilingTestCase(std::initializer_list<int64_t> shape,
                           uint32_t exp_core_num, uint32_t exp_channels,
                           uint32_t exp_reduce_dim,
                           ge::DataType dtype = ge::DT_FLOAT,
                           ge::Format format = ge::FORMAT_ND)
    {
        gert::StorageShape x_shape = {shape, shape};
        auto out_shape = KeepdimsOutShape(shape, format);
        gert::StorageShape y1_shape = {out_shape, out_shape};
        gert::StorageShape y2_shape = {out_shape, out_shape};

        string compile_info_string = R"({
            "hardware_info": {
                "BT_SIZE": 0,
                "load3d_constraints": "1",
                "Intrinsic_fix_pipe_l0c2out": false,
                "Intrinsic_data_move_l12ub": true,
                "Intrinsic_data_move_l0c2ub": true,
                "Intrinsic_data_move_out2l1_nd2nz": false,
                "UB_SIZE": 196608,
                "L2_SIZE": 33554432,
                "L1_SIZE": 524288,
                "L0A_SIZE": 65536,
                "L0B_SIZE": 65536,
                "L0C_SIZE": 131072,
                "CORE_NUM": 48
            }
        })";
        map<string, string> soc_infos;
        map<string, string> aicore_spec;
        map<string, string> intrinsics;
        GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

        fe::PlatFormInfos platform_info;
        platform_info.Init();

        struct BnTrainingReduceCompileInfo {};
        BnTrainingReduceCompileInfo compile_info;

        auto tiling_func = optiling::TilingFunc;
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
            .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
            .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
            .TilingData(param.get())
            .Workspace(ws_size)
            .Build();
        gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
        ASSERT_NE(tiling_context, nullptr);

        ge::graphStatus ret = tiling_func(tiling_context);
        if (exp_reduce_dim == 0) {
            // reduce_dim 为 0 时预期返回失败
            EXPECT_NE(ret, ge::GRAPH_SUCCESS);
            return;
        }
        EXPECT_EQ(ret, ge::GRAPH_SUCCESS);

        LocalTilingData td;
        memcpy(&td, tiling_context->GetRawTilingData()->GetData(), sizeof(LocalTilingData));
        EXPECT_EQ(td.core_num, exp_core_num);
        EXPECT_EQ(td.channels, exp_channels);
        EXPECT_EQ(td.reduce_dim, exp_reduce_dim);
    }
};

// === ND 格式（输出 1D）===

TEST_F(BnTrainingReduceTilingTest, Normal4D_ND) {
    // ND 4D: channel=dim0=3, reduceDim=2*4*4=32
    RunTilingTestCase({3, 2, 4, 4}, 1, 3, 32);
}

TEST_F(BnTrainingReduceTilingTest, SingleDim_ND) {
    RunTilingTestCase({5}, 1, 5, 1);
}

TEST_F(BnTrainingReduceTilingTest, Scalar_ND) {
    RunTilingTestCase({}, 1, 1, 1);
}

TEST_F(BnTrainingReduceTilingTest, TwoDims_ND) {
    RunTilingTestCase({256, 1024}, 1, 256, 1024);
}

TEST_F(BnTrainingReduceTilingTest, ManyDims_ND) {
    RunTilingTestCase({8, 2, 3, 4, 5}, 1, 8, 120);
}

// === 结构化格式（输出 keepdims shape）===

TEST_F(BnTrainingReduceTilingTest, FormatNCHW_FP16) {
    // NCHW: C=3, reduceDim=N*H*W=2*4*5=40, 输出 shape (1,3,1,1)
    RunTilingTestCase({2, 3, 4, 5}, 1, 3, 40, ge::DT_FLOAT16, ge::FORMAT_NCHW);
}

TEST_F(BnTrainingReduceTilingTest, FormatNHWC_FP32) {
    // NHWC: C=6, reduceDim=N*H*W=2*3*4=24, 输出 shape (1,1,1,6)
    RunTilingTestCase({2, 3, 4, 6}, 1, 6, 24, ge::DT_FLOAT, ge::FORMAT_NHWC);
}

TEST_F(BnTrainingReduceTilingTest, FormatNCDHW_BF16) {
    // NCDHW: C=4, reduceDim=N*D*H*W=2*3*4*5=120, 输出 shape (1,4,1,1,1)
    RunTilingTestCase({2, 4, 3, 4, 5}, 1, 4, 120, ge::DT_BF16, ge::FORMAT_NCDHW);
}

TEST_F(BnTrainingReduceTilingTest, FormatNC1HWC0_FP32) {
    // NC1HWC0: channels=C1*C0=3*16=48, reduceDim=N*H*W=2*4*5=40, 输出 (1,1,1,1,16)
    RunTilingTestCase({2, 3, 4, 5, 16}, 1, 48, 40, ge::DT_FLOAT, ge::FORMAT_NC1HWC0);
}

TEST_F(BnTrainingReduceTilingTest, FormatNDC1HWC0_FP32) {
    // NDC1HWC0: channels=C1*C0=5*16=80, reduceDim=N*D*H*W=2*3*5*6*7=1260, 输出 (1,1,1,1,1,16)
    RunTilingTestCase({2, 3, 5, 6, 7, 16}, 1, 80, 1260, ge::DT_FLOAT, ge::FORMAT_NDC1HWC0);
}

// === 边界用例 ===

TEST_F(BnTrainingReduceTilingTest, ZeroSizeDim_ND) {
    // reduce_dim=0 是非法值
}