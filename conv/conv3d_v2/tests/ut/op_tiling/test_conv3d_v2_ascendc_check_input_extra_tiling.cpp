/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_conv3d_v2_ascendc_check_input_tiling.cpp
 * \brief UT for conv3d_v2_base_tiling_check_input.cpp
 */

#include <gtest/gtest.h>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>
#include "log/log.h"
#include "array_ops.h"
#include "tests/ut/common/ut_op_util.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "exe_graph/runtime/tiling_parse_context.h"
#include "tests/ut/common/kernel_run_context_facker.h"
#include "test_cube_util.h"
#include "conv/conv3d_v2/op_host/op_tiling/conv3d_base_tiling.h"
#include "conv/common/op_host/op_tiling/arch35/conv_base_utils.h"

using namespace std;
using namespace ge;
using namespace ut_util;

constexpr uint64_t NUM_4 = 4;
constexpr int64_t MAX_VAL = 1000000;

namespace {
struct ConvShape {
    uint64_t inputV;
    uint64_t kernelV;
    uint64_t padone;
    uint64_t padtwo;
    uint64_t dilationV;
    uint64_t strideV;
};

struct Conv3dInputParams {
    string caseName;
    std::vector<int64_t> fmShape;
    std::vector<int64_t> fmShapeOrigin;
    std::vector<int64_t> weightShape;
    std::vector<int64_t> weightStorageShape;
    std::vector<int64_t> biasShape;
    std::vector<int64_t> biasShapeOrigin;
    std::vector<int64_t> outputShape;
    std::vector<int64_t> outputShapeOrigin;
    std::vector<uint32_t> pads;
    std::vector<uint32_t> strides;
    std::vector<uint32_t> dilations;
    ge::DataType fmapDtype;
    ge::DataType weightDtype;
    ge::DataType biasDtype;
    ge::DataType scaleDtype;
    ge::DataType outputDtype;
    ge::Format weightOriginFormat;
    ge::Format weightStorageFormat;
    ge::Format biasFormat;
    ge::Format biasStorageFormat;
    ge::Format outputFormat;
    uint32_t groups;
    uint32_t hasBias;
    uint32_t hasScale;
    bool isErrorCaseFlag;
};

int64_t InferOutFor3D(ConvShape convShape)
{
    if (convShape.strideV == 0) {
        return 0;
    }
    return (convShape.inputV + convShape.padone + convShape.padtwo - convShape.dilationV * (convShape.kernelV - 1) -
            1) /
               convShape.strideV +
           1;
}

void RunConv3dInputTest(const Conv3dInputParams& params)
{
    uint32_t padh = params.pads[0], padt = params.pads[1];
    uint32_t padu = params.pads[2], padd = params.pads[3];
    uint32_t padl = params.pads[4], padr = params.pads[5];
    uint32_t strideD = params.strides[0], strideH = params.strides[1], strideW = params.strides[2];
    uint32_t dilationD = params.dilations[0], dilationH = params.dilations[1], dilationW = params.dilations[2];

    const auto& fs = params.fmShape;
    // 按真实维度数构造，维度数校验分支(4维/6维报错)才能被触发
    gert::StorageShape featuremap;
    featuremap.MutableStorageShape().SetDimNum(fs.size());
    for (size_t i = 0; i < fs.size(); i++) {
        featuremap.MutableStorageShape().SetDim(i, fs[i]);
    }

    const auto& ws = params.weightShape;
    const auto& wss = params.weightStorageShape.empty() ? params.weightShape : params.weightStorageShape;
    (void)wss;
    gert::StorageShape weight;
    weight.MutableStorageShape().SetDimNum(ws.size());
    for (size_t i = 0; i < ws.size(); i++) {
        weight.MutableStorageShape().SetDim(i, ws[i]);
    }

    gert::StorageShape bias;
    bool hasBiasLocal = (params.hasBias == 1);
    if (hasBiasLocal) {
        const auto& bs = params.biasShape;
        int64_t b0 = bs[0], b1 = bs.size() > 1 ? bs[1] : 1, b2 = bs.size() > 2 ? bs[2] : 1,
                b3 = bs.size() > 3 ? bs[3] : 1, b4 = bs.size() > 4 ? bs[4] : 1;
        bias = {{b0, b1, b2, b3, b4}, {b0, b1, b2, b3, b4}};
    }

    gert::StorageShape scale;
    bool hasScaleLocal = (params.hasScale == 1);
    if (hasScaleLocal) {
        int64_t co = params.weightShape[0];
        scale = {{co}, {co}};
    }

    std::vector<void*> input_shape_ref;
    input_shape_ref.push_back(&featuremap);
    input_shape_ref.push_back(&weight);
    input_shape_ref.push_back(hasBiasLocal ? &bias : nullptr);
    input_shape_ref.push_back(hasScaleLocal ? &scale : nullptr);

    const auto& os = params.outputShape;
    gert::StorageShape output = {{os[0], os[1], os[2], os[3], os[4]}, {os[0], os[1], os[2], os[3], os[4]}};
    std::vector<void*> output_shapes_ref = {&output};

    std::vector<int64_t> stridesVec = {1, 1, static_cast<int64_t>(strideD), static_cast<int64_t>(strideH),
                                       static_cast<int64_t>(strideW)};
    std::vector<int64_t> padsVec = {static_cast<int64_t>(padh), static_cast<int64_t>(padt), static_cast<int64_t>(padu),
                                    static_cast<int64_t>(padd), static_cast<int64_t>(padl), static_cast<int64_t>(padr)};
    std::vector<int64_t> dilationsVec = {1, 1, static_cast<int64_t>(dilationD), static_cast<int64_t>(dilationH),
                                         static_cast<int64_t>(dilationW)};

    std::string op_type = "Conv3DV2";
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;

    string compile_info_string = R"({"hardware_info":
        {"BT_SIZE": 4096, "load3d_constraints": "1", "Intrinsic_fix_pipe_l0c2out": false,
        "Intrinsic_data_move_l12ub": true, "Intrinsic_data_move_l0c2ub": true,
        "Intrinsic_data_move_out2l1_nd2nz": false, "UB_SIZE": 253952,
        "L2_SIZE": 134217728, "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "FB_SIZE": 4096,
        "BT_SIZE": 4096, "L0C_SIZE": 262144, "CORE_NUM": 32, "cube_core_cnt": 32, "vector_core_cnt": 64,
        "core_type_list": "CubeCore,VectorCore"}})";
    std::map<std::string, std::string> soc_infos, aicore_spec, intrinsics;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);
    std::map<std::string, std::string> soc_version_infos = {{"NpuArch", "3510"}};
    aicore_spec.insert({"fb0_size", "4096"});

    fe::PlatFormInfos platform_info;
    platform_info.Init();
    optiling::conv_ops_tiling::ConvTilingParseInfo compile_info;

    auto tilingDataPtr = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(tilingDataPtr, nullptr);

    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(NUM_4, 1)
                      .IrInstanceNum({1, 1, 1, 1})
                      .InputShapes(input_shape_ref)
                      .OutputShapes(output_shapes_ref)
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, params.fmapDtype, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW)
                      .NodeInputTd(1, params.weightDtype, params.weightOriginFormat, params.weightStorageFormat)
                      .NodeInputTd(2, params.biasDtype, params.biasFormat, params.biasStorageFormat)
                      .NodeInputTd(3, params.scaleDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, params.outputDtype, params.outputFormat, params.outputFormat)
                      .NodeAttrs({{"strides", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(stridesVec)},
                                  {"pads", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(padsVec)},
                                  {"dilations", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(dilationsVec)},
                                  {"groups", Ops::NN::AnyValue::CreateFrom<int64_t>(params.groups)},
                                  {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>("NCDHW")},
                                  {"offset_x", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                                  {"pad_mode", Ops::NN::AnyValue::CreateFrom<std::string>("SPECIFIC")},
                                  {"enable_hf32", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                      .TilingData(tilingDataPtr.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    tiling_context->GetPlatformInfo()->SetPlatformRes("version", soc_version_infos);
    tiling_context->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    tiling_context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    ge::graphStatus ret = tiling_func(tiling_context);

    if (params.isErrorCaseFlag) {
        EXPECT_EQ(ret, ge::GRAPH_FAILED) << "Case [" << params.caseName << "] expected FAILED but got SUCCESS";
    } else {
        EXPECT_EQ(ret, ge::GRAPH_SUCCESS) << "Case [" << params.caseName << "] expected SUCCESS but got FAILED";
    }
}
} // namespace

class TestConv3dCheckInputExtra : public testing::Test {
protected:
    void SetUp() override {}
    void TearDown() override {}
};

#define CONV3D_INPUT_ERR(name, ...) \
    TEST_F(TestConv3dCheckInputExtra, name) { RunConv3dInputTest(__VA_ARGS__); }
#define CONV3D_INPUT_OK(name, ...) \
    TEST_F(TestConv3dCheckInputExtra, name) { RunConv3dInputTest(__VA_ARGS__); }

// Default params helper
#define DFL_FM_SHAPE {1, 16, 8, 16, 16}
#define DFL_WT_SHAPE {16, 16, 1, 1, 1}
#define DFL_BIAS {16}
#define DFL_OUT_SHAPE {1, 16, 8, 16, 16}
#define DFL_PADS {0, 0, 0, 0, 0, 0}
#define DFL_STRIDES {1, 1, 1}
#define DFL_DILAS {1, 1, 1}
#define DFL_DT_FP16 DT_FLOAT16, DT_FLOAT16, DT_FLOAT16, DT_FLOAT, DT_FLOAT16
#define DFL_FMTS ge::FORMAT_NCDHW, ge::FORMAT_NCDHW, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_NCDHW

// fmap真实4维: dimNum校验分支
CONV3D_INPUT_ERR(extra_fmap_dim4_fail, {"xf_d4",
                                        {1, 16, 8, 16},
                                        {},
                                        DFL_WT_SHAPE,
                                        {},
                                        DFL_BIAS,
                                        {},
                                        DFL_OUT_SHAPE,
                                        {},
                                        DFL_PADS,
                                        DFL_STRIDES,
                                        DFL_DILAS,
                                        DFL_DT_FP16,
                                        DFL_FMTS,
                                        1,
                                        0,
                                        0,
                                        true})

// fmap真实6维: dimNum校验分支
CONV3D_INPUT_ERR(extra_fmap_dim6_fail, {"xf_d6",
                                        {1, 16, 8, 16, 16, 2},
                                        {},
                                        DFL_WT_SHAPE,
                                        {},
                                        DFL_BIAS,
                                        {},
                                        DFL_OUT_SHAPE,
                                        {},
                                        DFL_PADS,
                                        DFL_STRIDES,
                                        DFL_DILAS,
                                        DFL_DT_FP16,
                                        DFL_FMTS,
                                        1,
                                        0,
                                        0,
                                        true})

// weight真实4维: filter维度数校验分支
CONV3D_INPUT_ERR(extra_weight_dim4_fail, {"xw_d4",
                                          DFL_FM_SHAPE,
                                          {},
                                          {16, 16, 1, 1},
                                          {},
                                          DFL_BIAS,
                                          {},
                                          DFL_OUT_SHAPE,
                                          {},
                                          DFL_PADS,
                                          DFL_STRIDES,
                                          DFL_DILAS,
                                          DFL_DT_FP16,
                                          DFL_FMTS,
                                          1,
                                          0,
                                          0,
                                          true})

// weight真实6维: filter维度数校验分支
CONV3D_INPUT_ERR(extra_weight_dim6_fail, {"xw_d6",
                                          DFL_FM_SHAPE,
                                          {},
                                          {16, 16, 1, 1, 1, 2},
                                          {},
                                          DFL_BIAS,
                                          {},
                                          DFL_OUT_SHAPE,
                                          {},
                                          DFL_PADS,
                                          DFL_STRIDES,
                                          DFL_DILAS,
                                          DFL_DT_FP16,
                                          DFL_FMTS,
                                          1,
                                          0,
                                          0,
                                          true})

// fmap N=0: N下限校验分支
CONV3D_INPUT_ERR(extra_fmap_n_zero_fail, {"xn0",
                                          {0, 16, 8, 16, 16},
                                          {},
                                          DFL_WT_SHAPE,
                                          {},
                                          DFL_BIAS,
                                          {},
                                          DFL_OUT_SHAPE,
                                          {},
                                          DFL_PADS,
                                          DFL_STRIDES,
                                          DFL_DILAS,
                                          DFL_DT_FP16,
                                          DFL_FMTS,
                                          1,
                                          0,
                                          0,
                                          true})

// fmap N超上限: N上限校验分支
CONV3D_INPUT_ERR(extra_fmap_n_over_fail, {"xn_ov",
                                          {MAX_VAL + 1, 16, 8, 16, 16},
                                          {},
                                          DFL_WT_SHAPE,
                                          {},
                                          DFL_BIAS,
                                          {},
                                          DFL_OUT_SHAPE,
                                          {},
                                          DFL_PADS,
                                          DFL_STRIDES,
                                          DFL_DILAS,
                                          DFL_DT_FP16,
                                          DFL_FMTS,
                                          1,
                                          0,
                                          0,
                                          true})

// fmap C=0: C下限校验分支
CONV3D_INPUT_ERR(extra_fmap_c_zero_fail, {"xc0",
                                          {1, 0, 8, 16, 16},
                                          {},
                                          DFL_WT_SHAPE,
                                          {},
                                          DFL_BIAS,
                                          {},
                                          DFL_OUT_SHAPE,
                                          {},
                                          DFL_PADS,
                                          DFL_STRIDES,
                                          DFL_DILAS,
                                          DFL_DT_FP16,
                                          DFL_FMTS,
                                          1,
                                          0,
                                          0,
                                          true})

// fmap C超上限
CONV3D_INPUT_ERR(extra_fmap_c_over_fail, {"xc_ov",
                                          {1, MAX_VAL + 1, 8, 16, 16},
                                          {},
                                          DFL_WT_SHAPE,
                                          {},
                                          DFL_BIAS,
                                          {},
                                          DFL_OUT_SHAPE,
                                          {},
                                          DFL_PADS,
                                          DFL_STRIDES,
                                          DFL_DILAS,
                                          DFL_DT_FP16,
                                          DFL_FMTS,
                                          1,
                                          0,
                                          0,
                                          true})

// fmap D=0: D下限校验分支
CONV3D_INPUT_ERR(extra_fmap_d_zero_fail, {"xd0",
                                          {1, 16, 0, 16, 16},
                                          {},
                                          DFL_WT_SHAPE,
                                          {},
                                          DFL_BIAS,
                                          {},
                                          DFL_OUT_SHAPE,
                                          {},
                                          DFL_PADS,
                                          DFL_STRIDES,
                                          DFL_DILAS,
                                          DFL_DT_FP16,
                                          DFL_FMTS,
                                          1,
                                          0,
                                          0,
                                          true})

// fmap D超上限
CONV3D_INPUT_ERR(extra_fmap_d_over_fail, {"xd_ov",
                                          {1, 16, MAX_VAL + 1, 16, 16},
                                          {},
                                          DFL_WT_SHAPE,
                                          {},
                                          DFL_BIAS,
                                          {},
                                          DFL_OUT_SHAPE,
                                          {},
                                          DFL_PADS,
                                          DFL_STRIDES,
                                          DFL_DILAS,
                                          DFL_DT_FP16,
                                          DFL_FMTS,
                                          1,
                                          0,
                                          0,
                                          true})

// fmap H=0: H下限校验分支
CONV3D_INPUT_ERR(extra_fmap_h_zero_fail, {"xh0",
                                          {1, 16, 8, 0, 16},
                                          {},
                                          DFL_WT_SHAPE,
                                          {},
                                          DFL_BIAS,
                                          {},
                                          DFL_OUT_SHAPE,
                                          {},
                                          DFL_PADS,
                                          DFL_STRIDES,
                                          DFL_DILAS,
                                          DFL_DT_FP16,
                                          DFL_FMTS,
                                          1,
                                          0,
                                          0,
                                          true})

// fmap H超上限
CONV3D_INPUT_ERR(extra_fmap_h_over_fail, {"xh_ov",
                                          {1, 16, 8, MAX_VAL + 1, 16},
                                          {},
                                          DFL_WT_SHAPE,
                                          {},
                                          DFL_BIAS,
                                          {},
                                          DFL_OUT_SHAPE,
                                          {},
                                          DFL_PADS,
                                          DFL_STRIDES,
                                          DFL_DILAS,
                                          DFL_DT_FP16,
                                          DFL_FMTS,
                                          1,
                                          0,
                                          0,
                                          true})

// fmap W=0: W下限校验分支
CONV3D_INPUT_ERR(extra_fmap_w_zero_fail, {"xw0",
                                          {1, 16, 8, 16, 0},
                                          {},
                                          DFL_WT_SHAPE,
                                          {},
                                          DFL_BIAS,
                                          {},
                                          DFL_OUT_SHAPE,
                                          {},
                                          DFL_PADS,
                                          DFL_STRIDES,
                                          DFL_DILAS,
                                          DFL_DT_FP16,
                                          DFL_FMTS,
                                          1,
                                          0,
                                          0,
                                          true})

// fmap W超上限
CONV3D_INPUT_ERR(extra_fmap_w_over_fail, {"xw_ov",
                                          {1, 16, 8, 16, MAX_VAL + 1},
                                          {},
                                          DFL_WT_SHAPE,
                                          {},
                                          DFL_BIAS,
                                          {},
                                          DFL_OUT_SHAPE,
                                          {},
                                          DFL_PADS,
                                          DFL_STRIDES,
                                          DFL_DILAS,
                                          DFL_DT_FP16,
                                          DFL_FMTS,
                                          1,
                                          0,
                                          0,
                                          true})

// weight KD超上限
CONV3D_INPUT_ERR(extra_weight_kd_over_fail, {"xkd_ov",
                                             DFL_FM_SHAPE,
                                             {},
                                             {16, 16, MAX_VAL + 1, 1, 1},
                                             {},
                                             DFL_BIAS,
                                             {},
                                             DFL_OUT_SHAPE,
                                             {},
                                             DFL_PADS,
                                             DFL_STRIDES,
                                             DFL_DILAS,
                                             DFL_DT_FP16,
                                             DFL_FMTS,
                                             1,
                                             0,
                                             0,
                                             true})

// weight KH=0: kernel下限校验分支
CONV3D_INPUT_ERR(extra_weight_kh_zero_fail, {"xkh0",
                                             DFL_FM_SHAPE,
                                             {},
                                             {16, 16, 1, 0, 1},
                                             {},
                                             DFL_BIAS,
                                             {},
                                             DFL_OUT_SHAPE,
                                             {},
                                             DFL_PADS,
                                             DFL_STRIDES,
                                             DFL_DILAS,
                                             DFL_DT_FP16,
                                             DFL_FMTS,
                                             1,
                                             0,
                                             0,
                                             true})

// weight KW=0: kernel下限校验分支
CONV3D_INPUT_ERR(extra_weight_kw_zero_fail, {"xkw0",
                                             DFL_FM_SHAPE,
                                             {},
                                             {16, 16, 1, 1, 0},
                                             {},
                                             DFL_BIAS,
                                             {},
                                             DFL_OUT_SHAPE,
                                             {},
                                             DFL_PADS,
                                             DFL_STRIDES,
                                             DFL_DILAS,
                                             DFL_DT_FP16,
                                             DFL_FMTS,
                                             1,
                                             0,
                                             0,
                                             true})
