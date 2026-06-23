/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_gru_tiling.cpp
 * \brief
 */
#include <gtest/gtest.h>
#include <vector>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "register/tilingdata_base.h"
#include "op_host/tiling_templates_registry.h"

namespace {

const std::vector<uint32_t> kInputIrInstance{1, 1, 1, 1, 1, 0, 1};
const std::vector<uint32_t> kOutputIrInstance{1, 1, 1, 1, 1, 1};

using TensorDesc = gert::TilingContextPara::TensorDescription;
using OpAttr = gert::TilingContextPara::OpAttr;

// GruCompileInfo must match the struct defined in gru_tiling.h
struct GruCompileInfo {
    int64_t test;
};

} // namespace

class GruTiling : public testing::Test {
protected:
    void SetUp() override {}
    void TearDown() override {}
};

// 正例：3D定长输入 FP16，带bias和init_h
TEST_F(GruTiling, case_3d_fp16_with_bias_inith) {
    int64_t T = 3;
    int64_t B = 2;
    int64_t I = 8;
    int64_t H = 4;

    std::vector<TensorDesc> inputs = {
        {{ {T, B, I}, {T, B, I} }, ge::DT_FLOAT16, ge::FORMAT_ND},            // x
        {{ {3 * H, I}, {3 * H, I} }, ge::DT_FLOAT16, ge::FORMAT_ND},           // wi
        {{ {3 * H, H}, {3 * H, H} }, ge::DT_FLOAT16, ge::FORMAT_ND},           // wh
        {{ {3 * H}, {3 * H} }, ge::DT_FLOAT16, ge::FORMAT_ND},                 // bi
        {{ {3 * H}, {3 * H} }, ge::DT_FLOAT16, ge::FORMAT_ND},                 // bh
        {{ {}, {} }, ge::DT_INT64, ge::FORMAT_ND},                              // batch_sizes (optional not passed)
        {{ {B, H}, {B, H} }, ge::DT_FLOAT16, ge::FORMAT_ND},                   // init_h
    };
    std::vector<TensorDesc> outputs = {
        {{ {T, B, H}, {T, B, H} }, ge::DT_FLOAT16, ge::FORMAT_ND},   // y
        {{ {T, B, H}, {T, B, H} }, ge::DT_FLOAT16, ge::FORMAT_ND},   // output_h
        {{ {T, B, H}, {T, B, H} }, ge::DT_FLOAT16, ge::FORMAT_ND},   // r
        {{ {T, B, H}, {T, B, H} }, ge::DT_FLOAT16, ge::FORMAT_ND},   // z
        {{ {T, B, H}, {T, B, H} }, ge::DT_FLOAT16, ge::FORMAT_ND},   // n
        {{ {T, B, H}, {T, B, H} }, ge::DT_FLOAT16, ge::FORMAT_ND},   // n_h
    };
    std::vector<OpAttr> attrs = {
        {"direction", Ops::NN::AnyValue::CreateFrom<std::string>("UNIDIRECTIONAL")},
        {"is_training", Ops::NN::AnyValue::CreateFrom<bool>(true)},
    };

    GruCompileInfo compileInfo{};
    // Ascend910B: UB_SIZE=196608, AiCore count=40 (AivCore=80)
    gert::TilingContextPara para(
        "Gru", inputs, outputs, attrs, kInputIrInstance, kOutputIrInstance,
        &compileInfo, "Ascend910b", 40U, 196608ULL, 8192);

    // MM_FP16_SPLIT = 10000001
    uint64_t expectTilingKey = 10000001ULL;
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, expectTilingKey);
}

// 正例：3D定长输入 FP32
TEST_F(GruTiling, case_3d_fp32) {
    int64_t T = 2;
    int64_t B = 4;
    int64_t I = 32;
    int64_t H = 16;

    std::vector<TensorDesc> inputs = {
        {{ {T, B, I}, {T, B, I} }, ge::DT_FLOAT, ge::FORMAT_ND},
        {{ {3 * H, I}, {3 * H, I} }, ge::DT_FLOAT, ge::FORMAT_ND},
        {{ {3 * H, H}, {3 * H, H} }, ge::DT_FLOAT, ge::FORMAT_ND},
        {{ {3 * H}, {3 * H} }, ge::DT_FLOAT, ge::FORMAT_ND},
        {{ {3 * H}, {3 * H} }, ge::DT_FLOAT, ge::FORMAT_ND},
        {{ {}, {} }, ge::DT_INT64, ge::FORMAT_ND},
        {{ {B, H}, {B, H} }, ge::DT_FLOAT, ge::FORMAT_ND},
    };
    std::vector<TensorDesc> outputs = {
        {{ {T, B, H}, {T, B, H} }, ge::DT_FLOAT, ge::FORMAT_ND},
        {{ {T, B, H}, {T, B, H} }, ge::DT_FLOAT, ge::FORMAT_ND},
        {{ {T, B, H}, {T, B, H} }, ge::DT_FLOAT, ge::FORMAT_ND},
        {{ {T, B, H}, {T, B, H} }, ge::DT_FLOAT, ge::FORMAT_ND},
        {{ {T, B, H}, {T, B, H} }, ge::DT_FLOAT, ge::FORMAT_ND},
        {{ {T, B, H}, {T, B, H} }, ge::DT_FLOAT, ge::FORMAT_ND},
    };
    std::vector<OpAttr> attrs = {
        {"direction", Ops::NN::AnyValue::CreateFrom<std::string>("UNIDIRECTIONAL")},
        {"is_training", Ops::NN::AnyValue::CreateFrom<bool>(true)},
    };

    GruCompileInfo compileInfo{};
    gert::TilingContextPara para(
        "Gru", inputs, outputs, attrs, kInputIrInstance, kOutputIrInstance,
        &compileInfo, "Ascend910b", 40U, 196608ULL, 8192);

    // MM_FP32_SPLIT = 10000002
    uint64_t expectTilingKey = 10000002ULL;
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, expectTilingKey);
}

// 正例：3D无bias无init_h
TEST_F(GruTiling, case_3d_no_bias_no_inith) {
    int64_t T = 5;
    int64_t B = 3;
    int64_t I = 16;
    int64_t H = 8;

    const std::vector<uint32_t> inputIr{1, 1, 1, 0, 0, 0, 0};

    std::vector<TensorDesc> inputs = {
        {{ {T, B, I}, {T, B, I} }, ge::DT_FLOAT16, ge::FORMAT_ND},
        {{ {3 * H, I}, {3 * H, I} }, ge::DT_FLOAT16, ge::FORMAT_ND},
        {{ {3 * H, H}, {3 * H, H} }, ge::DT_FLOAT16, ge::FORMAT_ND},
        {{ {}, {} }, ge::DT_FLOAT16, ge::FORMAT_ND},                            // bi (not passed)
        {{ {}, {} }, ge::DT_FLOAT16, ge::FORMAT_ND},                            // bh (not passed)
        {{ {}, {} }, ge::DT_INT64, ge::FORMAT_ND},
        {{ {}, {} }, ge::DT_FLOAT16, ge::FORMAT_ND},                            // init_h (not passed)
    };
    std::vector<TensorDesc> outputs = {
        {{ {T, B, H}, {T, B, H} }, ge::DT_FLOAT16, ge::FORMAT_ND},
        {{ {T, B, H}, {T, B, H} }, ge::DT_FLOAT16, ge::FORMAT_ND},
        {{ {T, B, H}, {T, B, H} }, ge::DT_FLOAT16, ge::FORMAT_ND},
        {{ {T, B, H}, {T, B, H} }, ge::DT_FLOAT16, ge::FORMAT_ND},
        {{ {T, B, H}, {T, B, H} }, ge::DT_FLOAT16, ge::FORMAT_ND},
        {{ {T, B, H}, {T, B, H} }, ge::DT_FLOAT16, ge::FORMAT_ND},
    };
    std::vector<OpAttr> attrs = {
        {"direction", Ops::NN::AnyValue::CreateFrom<std::string>("UNIDIRECTIONAL")},
        {"is_training", Ops::NN::AnyValue::CreateFrom<bool>(true)},
    };

    GruCompileInfo compileInfo{};
    gert::TilingContextPara para(
        "Gru", inputs, outputs, attrs, inputIr, kOutputIrInstance,
        &compileInfo, "Ascend910b", 40U, 196608ULL, 8192);

    uint64_t expectTilingKey = 10000001ULL;
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, expectTilingKey);
}

// 正例：2D不定长输入 FP16
TEST_F(GruTiling, case_2d_seqlen_fp16) {
    int64_t T = 3;
    int64_t B = 2;
    int64_t I = 8;
    int64_t H = 4;
    int64_t totalSteps = T * B;  // sum(batch_sizes)

    const std::vector<uint32_t> inputIr{1, 1, 1, 1, 1, 1, 1};

    std::vector<TensorDesc> inputs = {
        {{ {totalSteps, I}, {totalSteps, I} }, ge::DT_FLOAT16, ge::FORMAT_ND},   // x (2D)
        {{ {3 * H, I}, {3 * H, I} }, ge::DT_FLOAT16, ge::FORMAT_ND},              // wi
        {{ {3 * H, H}, {3 * H, H} }, ge::DT_FLOAT16, ge::FORMAT_ND},              // wh
        {{ {3 * H}, {3 * H} }, ge::DT_FLOAT16, ge::FORMAT_ND},                    // bi
        {{ {3 * H}, {3 * H} }, ge::DT_FLOAT16, ge::FORMAT_ND},                    // bh
        {{ {T}, {T} }, ge::DT_INT64, ge::FORMAT_ND},                               // batch_sizes
        {{ {B, H}, {B, H} }, ge::DT_FLOAT16, ge::FORMAT_ND},                      // init_h
    };
    std::vector<TensorDesc> outputs = {
        {{ {totalSteps, H}, {totalSteps, H} }, ge::DT_FLOAT16, ge::FORMAT_ND},   // y
        {{ {B, H}, {B, H} }, ge::DT_FLOAT16, ge::FORMAT_ND},                      // output_h
        {{ {totalSteps, H}, {totalSteps, H} }, ge::DT_FLOAT16, ge::FORMAT_ND},   // r
        {{ {totalSteps, H}, {totalSteps, H} }, ge::DT_FLOAT16, ge::FORMAT_ND},   // z
        {{ {totalSteps, H}, {totalSteps, H} }, ge::DT_FLOAT16, ge::FORMAT_ND},   // n
        {{ {totalSteps, H}, {totalSteps, H} }, ge::DT_FLOAT16, ge::FORMAT_ND},   // n_h
    };
    std::vector<OpAttr> attrs = {
        {"direction", Ops::NN::AnyValue::CreateFrom<std::string>("UNIDIRECTIONAL")},
        {"is_training", Ops::NN::AnyValue::CreateFrom<bool>(true)},
    };

    GruCompileInfo compileInfo{};
    gert::TilingContextPara para(
        "Gru", inputs, outputs, attrs, inputIr, kOutputIrInstance,
        &compileInfo, "Ascend910b", 40U, 196608ULL, 8192);

    uint64_t expectTilingKey = 10000001ULL;
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, expectTilingKey);
}

// 负例：x维度不为2D或3D
TEST_F(GruTiling, case_invalid_x_dims) {
    int64_t H = 4;
    int64_t I = 8;

    std::vector<TensorDesc> inputs = {
        {{ {2, 3, 4, 5}, {2, 3, 4, 5} }, ge::DT_FLOAT16, ge::FORMAT_ND},      // x (4D, invalid)
        {{ {3 * H, I}, {3 * H, I} }, ge::DT_FLOAT16, ge::FORMAT_ND},
        {{ {3 * H, H}, {3 * H, H} }, ge::DT_FLOAT16, ge::FORMAT_ND},
        {{ {}, {} }, ge::DT_FLOAT16, ge::FORMAT_ND},
        {{ {}, {} }, ge::DT_FLOAT16, ge::FORMAT_ND},
        {{ {}, {} }, ge::DT_INT64, ge::FORMAT_ND},
        {{ {}, {} }, ge::DT_FLOAT16, ge::FORMAT_ND},
    };
    std::vector<TensorDesc> outputs = {
        {{ {2, 3, H}, {2, 3, H} }, ge::DT_FLOAT16, ge::FORMAT_ND},
        {{ {2, 3, H}, {2, 3, H} }, ge::DT_FLOAT16, ge::FORMAT_ND},
        {{ {2, 3, H}, {2, 3, H} }, ge::DT_FLOAT16, ge::FORMAT_ND},
        {{ {2, 3, H}, {2, 3, H} }, ge::DT_FLOAT16, ge::FORMAT_ND},
        {{ {2, 3, H}, {2, 3, H} }, ge::DT_FLOAT16, ge::FORMAT_ND},
        {{ {2, 3, H}, {2, 3, H} }, ge::DT_FLOAT16, ge::FORMAT_ND},
    };
    std::vector<OpAttr> attrs = {
        {"direction", Ops::NN::AnyValue::CreateFrom<std::string>("UNIDIRECTIONAL")},
        {"is_training", Ops::NN::AnyValue::CreateFrom<bool>(true)},
    };

    const std::vector<uint32_t> inputIr{1, 1, 1, 0, 0, 0, 0};
    GruCompileInfo compileInfo{};
    gert::TilingContextPara para(
        "Gru", inputs, outputs, attrs, inputIr, kOutputIrInstance,
        &compileInfo, "Ascend910b", 40U, 196608ULL, 8192);

    // Expect GRAPH_FAILED due to invalid x dims
    ExecuteTestCase(para, ge::GRAPH_FAILED);
}