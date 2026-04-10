/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * NOTE: Portions of this code were AI-generated and have been
 * technically reviewed for functional accuracy and security
 */

/*!
 * \file test_softsign_grad_tiling.cpp
 * \brief SoftsignGrad Tiling UT tests (iteration 3: full coverage)
 *
 * Iteration 3 full test coverage (builds on iteration 1+2):
 *   - FP16 single buffer (small shapes, totalNum <= 1024)
 *   - FP16 double buffer (large shapes, totalNum > 1024)
 *   - FP32 single buffer (small shapes)
 *   - FP32 double buffer (large shapes)
 *   - BF16 single buffer (small shapes)
 *   - BF16 double buffer (large shapes, NEW in iteration 3)
 *   - BF16 threshold boundary (1024/1025, NEW in iteration 3)
 *   - Extreme large shapes (NEW in iteration 3)
 *   - Error cases: dtype mismatch, shape mismatch, unsupported dtype, output shape mismatch
 *
 * TilingKey encoding: dType | (BUFFER_MODE << 8)
 *   - FP32 single buffer: 0 | (0 << 8) = 0
 *   - FP16 single buffer: 1 | (0 << 8) = 1
 *   - BF16 single buffer: 27 | (0 << 8) = 27
 *   - FP32 double buffer: 0 | (1 << 8) = 256
 *   - FP16 double buffer: 1 | (1 << 8) = 257
 *   - BF16 double buffer: 27 | (1 << 8) = 283
 *
 * Tiling formula (ubSize=253952, FP32_SIZE=4, ubBlockSize=32):
 *   FP16/BF16 single buffer (bufferNum=5): ubFactor = FloorAlign(63488/5, 32) = 12672
 *   FP16/BF16 double buffer (bufferNum=6): ubFactor = FloorAlign(63488/6, 32) = 10560
 *   FP32 single buffer     (bufferNum=4): ubFactor = FloorAlign(63488/4, 32) = 15872
 *   FP32 double buffer     (bufferNum=7): ubFactor = FloorAlign(63488/7, 32) = 9056
 */

#include <iostream>
#include <gtest/gtest.h>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "softsign_grad_tiling_data.h"

namespace SoftsignGradUT {
using namespace std;
using namespace ge;
using namespace gert;

static const std::string OP_NAME = "SoftsignGrad";

struct SoftsignGradTestParam {
    std::string caseName;
    // gradients (input 0)
    std::initializer_list<int64_t> gradientsShape;
    ge::DataType gradientsDtype;
    ge::Format gradientsFormat;
    // features (input 1)
    std::initializer_list<int64_t> featuresShape;
    ge::DataType featuresDtype;
    ge::Format featuresFormat;
    // output
    std::initializer_list<int64_t> outputShape;
    ge::DataType outputDtype;
    ge::Format outputFormat;
    // platform
    std::string socVersion;
    // expected results
    ge::graphStatus status;
    uint64_t expectTilingKey;
    std::string expectTilingData;
    std::vector<size_t> expectWorkspaces;
    // platform config
    uint64_t maxAIVNum;
    uint64_t ubSize;
    uint64_t tilingDataMaxSize;
};

// =============================================================================
// Platform constants for Ascend950 (arch35):
//   ubSize = 253952 (248 KB)
//   coreNum = 20 (maxAIVNum)
//   ubBlockSize = 32 (returned by GetUbBlockSize)
//   FP32_SIZE = 4
//   FloorDiv(253952/4, N) = FloorDiv(63488, N)
//   MIN_SPLIT_THRESHOLD = 1024 (double buffer when totalNum > 1024)
//
// bufferNum by dtype and buffer mode:
//   FP16/BF16 single: 5   -> ubFactor = FloorAlign(12697, 32) = 12672
//   FP16/BF16 double: 6   -> ubFactor = FloorAlign(10581, 32) = 10560
//   FP32 single:      4   -> ubFactor = FloorAlign(15872, 32) = 15872
//   FP32 double:      7   -> ubFactor = FloorAlign(9069,  32) = 9056
//
// TilingKey values (all 6 variants):
//   FP32 single: 0,  FP32 double: 256
//   FP16 single: 1,  FP16 double: 257
//   BF16 single: 27, BF16 double: 283
// =============================================================================

static SoftsignGradTestParam testCases[] = {
    // =========================================================================
    // Group 1: FP16 single buffer (totalNum <= 1024)
    //   TilingKey = 1 (DT_FLOAT16=1, BUFFER_MODE=0)
    //   bufferNum = 5, ubFactor = 12672
    // =========================================================================

    // Case 0: FP16 basic 2D shape {8, 16} = 128 elements
    {
        "fp16_single_basic_8x16",
        {8, 16}, ge::DT_FLOAT16, ge::FORMAT_ND,
        {8, 16}, ge::DT_FLOAT16, ge::FORMAT_ND,
        {8, 16}, ge::DT_FLOAT16, ge::FORMAT_ND,
        "Ascend950",
        ge::GRAPH_SUCCESS,
        1UL,   // DT_FLOAT16=1, BUFFER_MODE=0
        "128 7 12672 ",
        {0},
        20, 253952, 4096
    },
    // Case 1: FP16 single element {1} = 1 element
    {
        "fp16_single_element",
        {1}, ge::DT_FLOAT16, ge::FORMAT_ND,
        {1}, ge::DT_FLOAT16, ge::FORMAT_ND,
        {1}, ge::DT_FLOAT16, ge::FORMAT_ND,
        "Ascend950",
        ge::GRAPH_SUCCESS,
        1UL,
        "1 1 12672 ",
        {0},
        20, 253952, 4096
    },
    // Case 2: FP16 4D shape {2, 3, 4, 8} = 192 elements
    {
        "fp16_single_4d_2x3x4x8",
        {2, 3, 4, 8}, ge::DT_FLOAT16, ge::FORMAT_ND,
        {2, 3, 4, 8}, ge::DT_FLOAT16, ge::FORMAT_ND,
        {2, 3, 4, 8}, ge::DT_FLOAT16, ge::FORMAT_ND,
        "Ascend950",
        ge::GRAPH_SUCCESS,
        1UL,
        "192 10 12672 ",
        {0},
        20, 253952, 4096
    },
    // Case 3: FP16 at threshold boundary {1024} = 1024 elements (exactly at threshold, single buffer)
    {
        "fp16_single_threshold_1024",
        {1024}, ge::DT_FLOAT16, ge::FORMAT_ND,
        {1024}, ge::DT_FLOAT16, ge::FORMAT_ND,
        {1024}, ge::DT_FLOAT16, ge::FORMAT_ND,
        "Ascend950",
        ge::GRAPH_SUCCESS,
        1UL,   // single buffer (1024 is NOT > 1024)
        "1024 52 12672 ",  // blockFactor = CeilDiv(1024, 20) = 52
        {0},
        20, 253952, 4096
    },

    // =========================================================================
    // Group 2: FP16 double buffer (totalNum > 1024)
    //   TilingKey = 257 (DT_FLOAT16=1, BUFFER_MODE=1 -> 1 | (1<<8) = 257)
    //   bufferNum = 6, ubFactor = 10560
    // =========================================================================

    // Case 4: FP16 just above threshold {1025} = 1025 elements
    {
        "fp16_double_threshold_1025",
        {1025}, ge::DT_FLOAT16, ge::FORMAT_ND,
        {1025}, ge::DT_FLOAT16, ge::FORMAT_ND,
        {1025}, ge::DT_FLOAT16, ge::FORMAT_ND,
        "Ascend950",
        ge::GRAPH_SUCCESS,
        257UL,  // double buffer: 1 | (1<<8) = 257
        "1025 52 10560 ",  // blockFactor = CeilDiv(1025, 20) = ceil(51.25) = 52
        {0},
        20, 253952, 4096
    },
    // Case 5: FP16 medium {32, 64} = 2048 elements (double buffer)
    {
        "fp16_double_medium_32x64",
        {32, 64}, ge::DT_FLOAT16, ge::FORMAT_ND,
        {32, 64}, ge::DT_FLOAT16, ge::FORMAT_ND,
        {32, 64}, ge::DT_FLOAT16, ge::FORMAT_ND,
        "Ascend950",
        ge::GRAPH_SUCCESS,
        257UL,
        "2048 103 10560 ",  // blockFactor = CeilDiv(2048, 20) = ceil(102.4) = 103
        {0},
        20, 253952, 4096
    },
    // Case 6: FP16 large {65536} = 65536 elements (double buffer)
    {
        "fp16_double_large_65536",
        {65536}, ge::DT_FLOAT16, ge::FORMAT_ND,
        {65536}, ge::DT_FLOAT16, ge::FORMAT_ND,
        {65536}, ge::DT_FLOAT16, ge::FORMAT_ND,
        "Ascend950",
        ge::GRAPH_SUCCESS,
        257UL,
        "65536 3277 10560 ",  // blockFactor = CeilDiv(65536, 20) = 3277
        {0},
        20, 253952, 4096
    },

    // =========================================================================
    // Group 3: FP32 single buffer (totalNum <= 1024)
    //   TilingKey = 0 (DT_FLOAT=0, BUFFER_MODE=0)
    //   bufferNum = 4, ubFactor = 15872
    // =========================================================================

    // Case 7: FP32 basic 2D shape {8, 16} = 128 elements
    {
        "fp32_single_basic_8x16",
        {8, 16}, ge::DT_FLOAT, ge::FORMAT_ND,
        {8, 16}, ge::DT_FLOAT, ge::FORMAT_ND,
        {8, 16}, ge::DT_FLOAT, ge::FORMAT_ND,
        "Ascend950",
        ge::GRAPH_SUCCESS,
        0UL,   // DT_FLOAT=0, BUFFER_MODE=0
        "128 7 15872 ",
        {0},
        20, 253952, 4096
    },
    // Case 8: FP32 single element {1}
    {
        "fp32_single_element",
        {1}, ge::DT_FLOAT, ge::FORMAT_ND,
        {1}, ge::DT_FLOAT, ge::FORMAT_ND,
        {1}, ge::DT_FLOAT, ge::FORMAT_ND,
        "Ascend950",
        ge::GRAPH_SUCCESS,
        0UL,
        "1 1 15872 ",
        {0},
        20, 253952, 4096
    },
    // Case 9: FP32 at threshold {1024} = 1024 elements (single buffer)
    {
        "fp32_single_threshold_1024",
        {1024}, ge::DT_FLOAT, ge::FORMAT_ND,
        {1024}, ge::DT_FLOAT, ge::FORMAT_ND,
        {1024}, ge::DT_FLOAT, ge::FORMAT_ND,
        "Ascend950",
        ge::GRAPH_SUCCESS,
        0UL,
        "1024 52 15872 ",
        {0},
        20, 253952, 4096
    },

    // =========================================================================
    // Group 4: FP32 double buffer (totalNum > 1024)
    //   TilingKey = 256 (DT_FLOAT=0, BUFFER_MODE=1 -> 0 | (1<<8) = 256)
    //   bufferNum = 7, ubFactor = 9056
    // =========================================================================

    // Case 10: FP32 just above threshold {1025} = 1025 elements
    {
        "fp32_double_threshold_1025",
        {1025}, ge::DT_FLOAT, ge::FORMAT_ND,
        {1025}, ge::DT_FLOAT, ge::FORMAT_ND,
        {1025}, ge::DT_FLOAT, ge::FORMAT_ND,
        "Ascend950",
        ge::GRAPH_SUCCESS,
        256UL,  // 0 | (1<<8) = 256
        "1025 52 9056 ",
        {0},
        20, 253952, 4096
    },
    // Case 11: FP32 medium {32, 64} = 2048 elements (double buffer)
    {
        "fp32_double_medium_32x64",
        {32, 64}, ge::DT_FLOAT, ge::FORMAT_ND,
        {32, 64}, ge::DT_FLOAT, ge::FORMAT_ND,
        {32, 64}, ge::DT_FLOAT, ge::FORMAT_ND,
        "Ascend950",
        ge::GRAPH_SUCCESS,
        256UL,
        "2048 103 9056 ",
        {0},
        20, 253952, 4096
    },
    // Case 12: FP32 large {65536} = 65536 elements (double buffer)
    {
        "fp32_double_large_65536",
        {65536}, ge::DT_FLOAT, ge::FORMAT_ND,
        {65536}, ge::DT_FLOAT, ge::FORMAT_ND,
        {65536}, ge::DT_FLOAT, ge::FORMAT_ND,
        "Ascend950",
        ge::GRAPH_SUCCESS,
        256UL,
        "65536 3277 9056 ",
        {0},
        20, 253952, 4096
    },

    // =========================================================================
    // Group 5: BF16 single buffer (totalNum <= 1024)
    //   TilingKey = 27 (DT_BF16=27, BUFFER_MODE=0)
    //   bufferNum = 5, ubFactor = 12672 (same as FP16 single buffer)
    // =========================================================================

    // Case 13: BF16 basic 2D shape {8, 16} = 128 elements
    {
        "bf16_single_basic_8x16",
        {8, 16}, ge::DT_BF16, ge::FORMAT_ND,
        {8, 16}, ge::DT_BF16, ge::FORMAT_ND,
        {8, 16}, ge::DT_BF16, ge::FORMAT_ND,
        "Ascend950",
        ge::GRAPH_SUCCESS,
        27UL,  // DT_BF16=27, BUFFER_MODE=0
        "128 7 12672 ",
        {0},
        20, 253952, 4096
    },
    // Case 14: BF16 single element {1}
    {
        "bf16_single_element",
        {1}, ge::DT_BF16, ge::FORMAT_ND,
        {1}, ge::DT_BF16, ge::FORMAT_ND,
        {1}, ge::DT_BF16, ge::FORMAT_ND,
        "Ascend950",
        ge::GRAPH_SUCCESS,
        27UL,
        "1 1 12672 ",
        {0},
        20, 253952, 4096
    },
    // Case 15: BF16 medium shape {16, 32} = 512 elements (still single buffer)
    {
        "bf16_single_medium_16x32",
        {16, 32}, ge::DT_BF16, ge::FORMAT_ND,
        {16, 32}, ge::DT_BF16, ge::FORMAT_ND,
        {16, 32}, ge::DT_BF16, ge::FORMAT_ND,
        "Ascend950",
        ge::GRAPH_SUCCESS,
        27UL,
        "512 26 12672 ",  // blockFactor = CeilDiv(512, 20) = 26
        {0},
        20, 253952, 4096
    },
    // Case 16: BF16 at threshold boundary {1024} = 1024 elements (single buffer)
    {
        "bf16_single_threshold_1024",
        {1024}, ge::DT_BF16, ge::FORMAT_ND,
        {1024}, ge::DT_BF16, ge::FORMAT_ND,
        {1024}, ge::DT_BF16, ge::FORMAT_ND,
        "Ascend950",
        ge::GRAPH_SUCCESS,
        27UL,   // single buffer (1024 is NOT > 1024)
        "1024 52 12672 ",  // blockFactor = CeilDiv(1024, 20) = 52
        {0},
        20, 253952, 4096
    },

    // =========================================================================
    // Group 6: BF16 double buffer (totalNum > 1024, NEW in iteration 3)
    //   TilingKey = 283 (DT_BF16=27, BUFFER_MODE=1 -> 27 | (1<<8) = 283)
    //   bufferNum = 6, ubFactor = 10560 (same as FP16 double buffer)
    // =========================================================================

    // Case 17: BF16 just above threshold {1025} = 1025 elements
    {
        "bf16_double_threshold_1025",
        {1025}, ge::DT_BF16, ge::FORMAT_ND,
        {1025}, ge::DT_BF16, ge::FORMAT_ND,
        {1025}, ge::DT_BF16, ge::FORMAT_ND,
        "Ascend950",
        ge::GRAPH_SUCCESS,
        283UL,  // double buffer: 27 | (1<<8) = 283
        "1025 52 10560 ",  // blockFactor = CeilDiv(1025, 20) = 52
        {0},
        20, 253952, 4096
    },
    // Case 18: BF16 medium {32, 64} = 2048 elements (double buffer)
    {
        "bf16_double_medium_32x64",
        {32, 64}, ge::DT_BF16, ge::FORMAT_ND,
        {32, 64}, ge::DT_BF16, ge::FORMAT_ND,
        {32, 64}, ge::DT_BF16, ge::FORMAT_ND,
        "Ascend950",
        ge::GRAPH_SUCCESS,
        283UL,
        "2048 103 10560 ",  // blockFactor = CeilDiv(2048, 20) = 103
        {0},
        20, 253952, 4096
    },
    // Case 19: BF16 large {65536} = 65536 elements (double buffer)
    {
        "bf16_double_large_65536",
        {65536}, ge::DT_BF16, ge::FORMAT_ND,
        {65536}, ge::DT_BF16, ge::FORMAT_ND,
        {65536}, ge::DT_BF16, ge::FORMAT_ND,
        "Ascend950",
        ge::GRAPH_SUCCESS,
        283UL,
        "65536 3277 10560 ",  // blockFactor = CeilDiv(65536, 20) = 3277
        {0},
        20, 253952, 4096
    },
    // Case 20: BF16 4D shape {2, 4, 8, 16} = 1024 elements (single buffer - at boundary)
    {
        "bf16_single_4d_2x4x8x16",
        {2, 4, 8, 16}, ge::DT_BF16, ge::FORMAT_ND,
        {2, 4, 8, 16}, ge::DT_BF16, ge::FORMAT_ND,
        {2, 4, 8, 16}, ge::DT_BF16, ge::FORMAT_ND,
        "Ascend950",
        ge::GRAPH_SUCCESS,
        27UL,
        "1024 52 12672 ",  // blockFactor = CeilDiv(1024, 20) = 52
        {0},
        20, 253952, 4096
    },

    // =========================================================================
    // Group 7: Multi-dimensional and boundary shape verification
    // =========================================================================

    // Case 21: FP32 5D shape {2, 2, 2, 2, 2} = 32 elements (single buffer)
    {
        "fp32_single_5d_2x2x2x2x2",
        {2, 2, 2, 2, 2}, ge::DT_FLOAT, ge::FORMAT_ND,
        {2, 2, 2, 2, 2}, ge::DT_FLOAT, ge::FORMAT_ND,
        {2, 2, 2, 2, 2}, ge::DT_FLOAT, ge::FORMAT_ND,
        "Ascend950",
        ge::GRAPH_SUCCESS,
        0UL,
        "32 2 15872 ",  // blockFactor = CeilDiv(32, 20) = 2
        {0},
        20, 253952, 4096
    },
    // Case 22: FP16 3D large shape {4, 16, 64} = 4096 elements (double buffer)
    {
        "fp16_double_3d_4x16x64",
        {4, 16, 64}, ge::DT_FLOAT16, ge::FORMAT_ND,
        {4, 16, 64}, ge::DT_FLOAT16, ge::FORMAT_ND,
        {4, 16, 64}, ge::DT_FLOAT16, ge::FORMAT_ND,
        "Ascend950",
        ge::GRAPH_SUCCESS,
        257UL,
        "4096 205 10560 ",  // blockFactor = CeilDiv(4096, 20) = 205
        {0},
        20, 253952, 4096
    },

    // =========================================================================
    // Group 8: Extreme large shapes (NEW in iteration 3)
    //   Verify multi-core splitting with very large element counts
    // =========================================================================

    // Case 23: FP32 extreme large 1D {1048576} = 1M elements (double buffer)
    {
        "fp32_double_extreme_1M",
        {1048576}, ge::DT_FLOAT, ge::FORMAT_ND,
        {1048576}, ge::DT_FLOAT, ge::FORMAT_ND,
        {1048576}, ge::DT_FLOAT, ge::FORMAT_ND,
        "Ascend950",
        ge::GRAPH_SUCCESS,
        256UL,
        "1048576 52429 9056 ",  // blockFactor = CeilDiv(1048576, 20) = 52429
        {0},
        20, 253952, 4096
    },
    // Case 24: FP16 extreme large 2D {1024, 1024} = 1M elements (double buffer)
    {
        "fp16_double_extreme_1024x1024",
        {1024, 1024}, ge::DT_FLOAT16, ge::FORMAT_ND,
        {1024, 1024}, ge::DT_FLOAT16, ge::FORMAT_ND,
        {1024, 1024}, ge::DT_FLOAT16, ge::FORMAT_ND,
        "Ascend950",
        ge::GRAPH_SUCCESS,
        257UL,
        "1048576 52429 10560 ",  // blockFactor = CeilDiv(1048576, 20) = 52429
        {0},
        20, 253952, 4096
    },
    // Case 25: BF16 extreme large {1048576} = 1M elements (double buffer)
    {
        "bf16_double_extreme_1M",
        {1048576}, ge::DT_BF16, ge::FORMAT_ND,
        {1048576}, ge::DT_BF16, ge::FORMAT_ND,
        {1048576}, ge::DT_BF16, ge::FORMAT_ND,
        "Ascend950",
        ge::GRAPH_SUCCESS,
        283UL,
        "1048576 52429 10560 ",  // blockFactor = CeilDiv(1048576, 20) = 52429
        {0},
        20, 253952, 4096
    },

    // =========================================================================
    // Group 9: BF16 multi-dimensional shapes (NEW in iteration 3)
    //   Verify BF16 with various dimensionalities
    // =========================================================================

    // Case 26: BF16 3D double buffer {4, 16, 64} = 4096 elements
    {
        "bf16_double_3d_4x16x64",
        {4, 16, 64}, ge::DT_BF16, ge::FORMAT_ND,
        {4, 16, 64}, ge::DT_BF16, ge::FORMAT_ND,
        {4, 16, 64}, ge::DT_BF16, ge::FORMAT_ND,
        "Ascend950",
        ge::GRAPH_SUCCESS,
        283UL,
        "4096 205 10560 ",  // blockFactor = CeilDiv(4096, 20) = 205
        {0},
        20, 253952, 4096
    },
    // Case 27: BF16 5D shape {2, 2, 2, 2, 2} = 32 elements (single buffer)
    {
        "bf16_single_5d_2x2x2x2x2",
        {2, 2, 2, 2, 2}, ge::DT_BF16, ge::FORMAT_ND,
        {2, 2, 2, 2, 2}, ge::DT_BF16, ge::FORMAT_ND,
        {2, 2, 2, 2, 2}, ge::DT_BF16, ge::FORMAT_ND,
        "Ascend950",
        ge::GRAPH_SUCCESS,
        27UL,
        "32 2 12672 ",  // blockFactor = CeilDiv(32, 20) = 2
        {0},
        20, 253952, 4096
    },
};

class SoftsignGradTilingTest : public testing::TestWithParam<SoftsignGradTestParam> {
protected:
    static void SetUpTestCase()
    {
        std::cout << "SoftsignGradTilingTest SetUp." << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "SoftsignGradTilingTest TearDown." << std::endl;
    }
};

struct SoftsignGradCompileInfo {
} compileInfo;

static void TestOneParamCase(const SoftsignGradTestParam& param)
{
    std::cout << "[TEST_CASE] " << param.caseName << std::endl;
    gert::StorageShape gradientsStorageShape = {param.gradientsShape, param.gradientsShape};
    gert::StorageShape featuresStorageShape = {param.featuresShape, param.featuresShape};
    gert::StorageShape outputStorageShape = {param.outputShape, param.outputShape};
    std::vector<gert::TilingContextPara::TensorDescription> inputTensorDesc_(
        {{gradientsStorageShape, param.gradientsDtype, param.gradientsFormat},
         {featuresStorageShape, param.featuresDtype, param.featuresFormat}});
    std::vector<gert::TilingContextPara::TensorDescription> outputTensorDesc_(
        {{outputStorageShape, param.outputDtype, param.outputFormat}});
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

TEST_P(SoftsignGradTilingTest, tiling_test)
{
    const SoftsignGradTestParam& param = GetParam();
    TestOneParamCase(param);
}

INSTANTIATE_TEST_SUITE_P(
    SoftsignGradTilingTests,
    SoftsignGradTilingTest,
    testing::ValuesIn(testCases));

// =============================================================================
// Error cases: dtype mismatch, shape mismatch, unsupported dtype
// =============================================================================

class SoftsignGradTilingErrorTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "SoftsignGradTilingErrorTest SetUp." << std::endl;
    }
    static void TearDownTestCase()
    {
        std::cout << "SoftsignGradTilingErrorTest TearDown." << std::endl;
    }
};

TEST_F(SoftsignGradTilingErrorTest, dtype_mismatch_fp16_fp32)
{
    // gradients = FP16, features = FP32 -> should fail
    SoftsignGradTestParam param = {
        "dtype_mismatch_fp16_fp32",
        {8, 16}, ge::DT_FLOAT16, ge::FORMAT_ND,
        {8, 16}, ge::DT_FLOAT, ge::FORMAT_ND,    // mismatch!
        {8, 16}, ge::DT_FLOAT16, ge::FORMAT_ND,
        "Ascend950",
        ge::GRAPH_FAILED,  // expect failure
        0UL, "", {0},
        20, 253952, 4096
    };
    TestOneParamCase(param);
}

TEST_F(SoftsignGradTilingErrorTest, shape_mismatch_gradients_features)
{
    // gradients shape {8,16}=128, features shape {4,16}=64 -> should fail
    SoftsignGradTestParam param = {
        "shape_mismatch",
        {8, 16}, ge::DT_FLOAT16, ge::FORMAT_ND,
        {4, 16}, ge::DT_FLOAT16, ge::FORMAT_ND,  // different shape!
        {8, 16}, ge::DT_FLOAT16, ge::FORMAT_ND,
        "Ascend950",
        ge::GRAPH_FAILED,
        0UL, "", {0},
        20, 253952, 4096
    };
    TestOneParamCase(param);
}

// ---- NEW iteration 3 error cases ----

TEST_F(SoftsignGradTilingErrorTest, unsupported_dtype_int32)
{
    // INT32 is not a supported dtype -> should fail
    SoftsignGradTestParam param = {
        "unsupported_dtype_int32",
        {8, 16}, ge::DT_INT32, ge::FORMAT_ND,
        {8, 16}, ge::DT_INT32, ge::FORMAT_ND,
        {8, 16}, ge::DT_INT32, ge::FORMAT_ND,
        "Ascend950",
        ge::GRAPH_FAILED,
        0UL, "", {0},
        20, 253952, 4096
    };
    TestOneParamCase(param);
}

TEST_F(SoftsignGradTilingErrorTest, unsupported_dtype_int8)
{
    // INT8 is not a supported dtype -> should fail
    SoftsignGradTestParam param = {
        "unsupported_dtype_int8",
        {8, 16}, ge::DT_INT8, ge::FORMAT_ND,
        {8, 16}, ge::DT_INT8, ge::FORMAT_ND,
        {8, 16}, ge::DT_INT8, ge::FORMAT_ND,
        "Ascend950",
        ge::GRAPH_FAILED,
        0UL, "", {0},
        20, 253952, 4096
    };
    TestOneParamCase(param);
}

TEST_F(SoftsignGradTilingErrorTest, dtype_mismatch_fp32_bf16)
{
    // gradients = FP32, features = BF16 -> should fail
    SoftsignGradTestParam param = {
        "dtype_mismatch_fp32_bf16",
        {8, 16}, ge::DT_FLOAT, ge::FORMAT_ND,
        {8, 16}, ge::DT_BF16, ge::FORMAT_ND,     // mismatch!
        {8, 16}, ge::DT_FLOAT, ge::FORMAT_ND,
        "Ascend950",
        ge::GRAPH_FAILED,
        0UL, "", {0},
        20, 253952, 4096
    };
    TestOneParamCase(param);
}

TEST_F(SoftsignGradTilingErrorTest, dtype_mismatch_bf16_fp16)
{
    // gradients = BF16, features = FP16 -> should fail
    SoftsignGradTestParam param = {
        "dtype_mismatch_bf16_fp16",
        {8, 16}, ge::DT_BF16, ge::FORMAT_ND,
        {8, 16}, ge::DT_FLOAT16, ge::FORMAT_ND,  // mismatch!
        {8, 16}, ge::DT_BF16, ge::FORMAT_ND,
        "Ascend950",
        ge::GRAPH_FAILED,
        0UL, "", {0},
        20, 253952, 4096
    };
    TestOneParamCase(param);
}

TEST_F(SoftsignGradTilingErrorTest, output_shape_mismatch)
{
    // output shape {4,16}=64 differs from input {8,16}=128 -> should fail
    SoftsignGradTestParam param = {
        "output_shape_mismatch",
        {8, 16}, ge::DT_FLOAT16, ge::FORMAT_ND,
        {8, 16}, ge::DT_FLOAT16, ge::FORMAT_ND,
        {4, 16}, ge::DT_FLOAT16, ge::FORMAT_ND,  // output shape mismatch!
        "Ascend950",
        ge::GRAPH_FAILED,
        0UL, "", {0},
        20, 253952, 4096
    };
    TestOneParamCase(param);
}

} // namespace SoftsignGradUT
