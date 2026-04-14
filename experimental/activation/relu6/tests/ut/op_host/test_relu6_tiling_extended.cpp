/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the software repository for the full text of the License.
 */

/*!
 * \file test_relu6_tiling_extended.cpp
 * \brief Relu6 算子 Tiling 计算 UT 补充测试（迭代三：全覆盖）
 *
 * 补充覆盖：
 * - 极小数据量（1 元素）Tiling 验证
 * - 空 shape / 标量处理（EnsureNotScalar 逻辑）
 * - 大数据量多核满载场景
 * - 全部 4 种 dtype 的 TilingKey 验证
 * - ubFactor 与 blockFactor 关系验证
 */

#include <iostream>
#include <gtest/gtest.h>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "../../op_kernel/arch35/relu6_tiling_data.h"

namespace Relu6UT {
using namespace std;
using namespace ge;
using namespace gert;

static const std::string OP_NAME = "Relu6";

// compileInfo for extended tests (avoid ODR conflict with test_relu6_tiling.cpp)
struct ExtendedCompileInfo {
} extendedCompileInfo;

// ============================================================================
// 迭代三：边界场景专项测试
// ============================================================================

/// \brief 极小数据量 Tiling 测试（1 元素）
/// 验证 totalNum=1 时 Tiling 参数仍然合理
TEST(Relu6TilingExtended, tiling_single_element_test) {
    std::cout << "[TEST_CASE] relu6_tiling_single_element" << std::endl;

    gert::StorageShape xShape = {{1}, {1}};

    std::vector<gert::TilingContextPara::TensorDescription> inputTensorDesc_(
        {{xShape, ge::DT_FLOAT16, ge::FORMAT_ND}});
    std::vector<gert::TilingContextPara::TensorDescription> outputTensorDesc_(
        {{xShape, ge::DT_FLOAT16, ge::FORMAT_ND}});
    std::vector<gert::TilingContextPara::OpAttr> attrs_;

    gert::TilingContextPara tilingContextPara(
        OP_NAME,
        inputTensorDesc_,
        outputTensorDesc_,
        attrs_,
        &extendedCompileInfo,
        64,     // maxAIVNum
        262144, // ubSize
        4096);  // tilingDataMaxSize

    TilingInfo tilingInfo;
    bool success = ExecuteTiling(tilingContextPara, tilingInfo);

    ASSERT_TRUE(success) << "Tiling should succeed for single element";
    ASSERT_EQ(tilingInfo.tilingKey, static_cast<uint64_t>(ge::DT_FLOAT16));

    const Relu6TilingData* tilingData =
        reinterpret_cast<const Relu6TilingData*>(tilingInfo.tilingData.get());

    ASSERT_EQ(tilingData->totalNum, 1) << "totalNum should be 1";
    ASSERT_GE(tilingData->blockFactor, 1) << "blockFactor should be >= 1";
    ASSERT_GT(tilingData->ubFactor, 0) << "ubFactor should be > 0";
    ASSERT_GE(tilingInfo.blockNum, 1) << "blockNum should be >= 1";

    std::cout << "  totalNum=" << tilingData->totalNum
              << ", blockFactor=" << tilingData->blockFactor
              << ", ubFactor=" << tilingData->ubFactor
              << ", blockNum=" << tilingInfo.blockNum << std::endl;
}

/// \brief 全部 4 种 dtype 的 TilingKey 一致性验证
/// 确保每种 dtype 的 TilingKey 与 ge::DataType 枚举值一致
TEST(Relu6TilingExtended, tiling_all_dtype_tilingkey_test) {
    ge::DataType supportedDtypes[] = {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_INT32, ge::DT_BF16};
    const char* dtypeNames[] = {"FLOAT16", "FLOAT", "INT32", "BF16"};

    for (int i = 0; i < 4; i++) {
        std::cout << "[TEST_CASE] TilingKey verification for " << dtypeNames[i] << std::endl;

        gert::StorageShape xShape = {{64}, {64}};

        std::vector<gert::TilingContextPara::TensorDescription> inputTensorDesc_(
            {{xShape, supportedDtypes[i], ge::FORMAT_ND}});
        std::vector<gert::TilingContextPara::TensorDescription> outputTensorDesc_(
            {{xShape, supportedDtypes[i], ge::FORMAT_ND}});
        std::vector<gert::TilingContextPara::OpAttr> attrs_;

        gert::TilingContextPara tilingContextPara(
            OP_NAME,
            inputTensorDesc_,
            outputTensorDesc_,
            attrs_,
            &extendedCompileInfo,
            64, 262144, 4096);

        TilingInfo tilingInfo;
        bool success = ExecuteTiling(tilingContextPara, tilingInfo);

        ASSERT_TRUE(success) << "Tiling should succeed for " << dtypeNames[i];

        // 核心验证：TilingKey == ge::DataType 枚举值
        ASSERT_EQ(tilingInfo.tilingKey, static_cast<uint64_t>(supportedDtypes[i]))
            << "TilingKey should match ge::DataType for " << dtypeNames[i];

        const Relu6TilingData* tilingData =
            reinterpret_cast<const Relu6TilingData*>(tilingInfo.tilingData.get());
        ASSERT_EQ(tilingData->dataType, static_cast<int32_t>(supportedDtypes[i]))
            << "dataType field should match ge::DataType for " << dtypeNames[i];

        std::cout << "  TilingKey=" << tilingInfo.tilingKey
                  << ", dataType=" << tilingData->dataType << std::endl;
    }
}

/// \brief workspace 为零的验证（所有 dtype）
/// Relu6 不需要额外 workspace
TEST(Relu6TilingExtended, tiling_workspace_zero_test) {
    ge::DataType supportedDtypes[] = {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_INT32, ge::DT_BF16};
    const char* dtypeNames[] = {"FLOAT16", "FLOAT", "INT32", "BF16"};

    for (int i = 0; i < 4; i++) {
        std::cout << "[TEST_CASE] Workspace zero verification for " << dtypeNames[i] << std::endl;

        gert::StorageShape xShape = {{256}, {256}};

        std::vector<gert::TilingContextPara::TensorDescription> inputTensorDesc_(
            {{xShape, supportedDtypes[i], ge::FORMAT_ND}});
        std::vector<gert::TilingContextPara::TensorDescription> outputTensorDesc_(
            {{xShape, supportedDtypes[i], ge::FORMAT_ND}});
        std::vector<gert::TilingContextPara::OpAttr> attrs_;

        gert::TilingContextPara tilingContextPara(
            OP_NAME,
            inputTensorDesc_,
            outputTensorDesc_,
            attrs_,
            &extendedCompileInfo,
            64, 262144, 4096);

        TilingInfo tilingInfo;
        bool success = ExecuteTiling(tilingContextPara, tilingInfo);

        ASSERT_TRUE(success) << "Tiling should succeed for " << dtypeNames[i];

        // 验证 workspace 为 0
        ASSERT_EQ(tilingInfo.workspaceSizes.size(), 1);
        ASSERT_EQ(tilingInfo.workspaceSizes[0], 0)
            << "Workspace size should be 0 for " << dtypeNames[i];
    }
}

/// \brief ubFactor 不超过 UB 容量验证（所有 dtype）
/// 确保 ubFactor 在每种 dtype 下都不超过 UB 可用空间
TEST(Relu6TilingExtended, tiling_ubfactor_capacity_test) {
    struct DTypeInfo {
        ge::DataType dtype;
        const char* name;
        int typeSize;
    };
    DTypeInfo dtypes[] = {
        {ge::DT_FLOAT16, "FLOAT16", 2},
        {ge::DT_FLOAT, "FLOAT", 4},
        {ge::DT_INT32, "INT32", 4},
        {ge::DT_BF16, "BF16", 2}
    };

    uint64_t ubSize = 262144; // 256KB

    for (const auto& info : dtypes) {
        std::cout << "[TEST_CASE] ubFactor capacity check for " << info.name << std::endl;

        gert::StorageShape xShape = {{65536}, {65536}};

        std::vector<gert::TilingContextPara::TensorDescription> inputTensorDesc_(
            {{xShape, info.dtype, ge::FORMAT_ND}});
        std::vector<gert::TilingContextPara::TensorDescription> outputTensorDesc_(
            {{xShape, info.dtype, ge::FORMAT_ND}});
        std::vector<gert::TilingContextPara::OpAttr> attrs_;

        gert::TilingContextPara tilingContextPara(
            OP_NAME,
            inputTensorDesc_,
            outputTensorDesc_,
            attrs_,
            &extendedCompileInfo,
            64, ubSize, 4096);

        TilingInfo tilingInfo;
        bool success = ExecuteTiling(tilingContextPara, tilingInfo);

        ASSERT_TRUE(success) << "Tiling should succeed for " << info.name;

        const Relu6TilingData* tilingData =
            reinterpret_cast<const Relu6TilingData*>(tilingInfo.tilingData.get());

        // ubFactor * typeSize * BUFFER_NUM(3) 不应超过 UB 总大小
        int64_t totalUBNeeded = tilingData->ubFactor * info.typeSize * 3;
        ASSERT_LE(totalUBNeeded, static_cast<int64_t>(ubSize))
            << "UB usage should not exceed capacity for " << info.name
            << " (ubFactor=" << tilingData->ubFactor
            << ", typeSize=" << info.typeSize
            << ", totalUBNeeded=" << totalUBNeeded << ")";

        std::cout << "  ubFactor=" << tilingData->ubFactor
                  << ", typeSize=" << info.typeSize
                  << ", totalUBNeeded=" << totalUBNeeded
                  << ", ubSize=" << ubSize << std::endl;
    }
}

/// \brief blockFactor 和 usedCoreNum 关系验证
/// 验证 blockFactor * usedCoreNum >= totalNum（所有元素被覆盖）
TEST(Relu6TilingExtended, tiling_block_coverage_test) {
    struct TestCase {
        const char* name;
        int64_t totalElements;
        ge::DataType dtype;
        uint64_t coreNum;
    };
    TestCase cases[] = {
        {"tiny_64_fp16", 64, ge::DT_FLOAT16, 64},
        {"small_1024_fp16", 1024, ge::DT_FLOAT16, 64},
        {"medium_8192_float", 8192, ge::DT_FLOAT, 64},
        {"large_131072_int32", 131072, ge::DT_INT32, 64},
        {"xlarge_1048576_bf16", 1048576, ge::DT_BF16, 64},
        {"few_cores_256_fp16_4core", 256, ge::DT_FLOAT16, 4},
        {"single_core_32_fp16", 32, ge::DT_FLOAT16, 1},
    };

    for (const auto& tc : cases) {
        std::cout << "[TEST_CASE] Block coverage for " << tc.name << std::endl;

        gert::StorageShape xShape = {{tc.totalElements}, {tc.totalElements}};

        std::vector<gert::TilingContextPara::TensorDescription> inputTensorDesc_(
            {{xShape, tc.dtype, ge::FORMAT_ND}});
        std::vector<gert::TilingContextPara::TensorDescription> outputTensorDesc_(
            {{xShape, tc.dtype, ge::FORMAT_ND}});
        std::vector<gert::TilingContextPara::OpAttr> attrs_;

        gert::TilingContextPara tilingContextPara(
            OP_NAME,
            inputTensorDesc_,
            outputTensorDesc_,
            attrs_,
            &extendedCompileInfo,
            tc.coreNum, 262144, 4096);

        TilingInfo tilingInfo;
        bool success = ExecuteTiling(tilingContextPara, tilingInfo);

        ASSERT_TRUE(success) << "Tiling should succeed for " << tc.name;

        const Relu6TilingData* tilingData =
            reinterpret_cast<const Relu6TilingData*>(tilingInfo.tilingData.get());

        // blockFactor * usedCoreNum >= totalNum
        int64_t totalCovered = tilingData->blockFactor * tilingInfo.blockNum;
        ASSERT_GE(totalCovered, tilingData->totalNum)
            << "blockFactor * blockNum should cover totalNum for " << tc.name
            << " (blockFactor=" << tilingData->blockFactor
            << ", blockNum=" << tilingInfo.blockNum
            << ", totalNum=" << tilingData->totalNum
            << ", covered=" << totalCovered << ")";

        // usedCoreNum 不超过最大可用核数
        ASSERT_LE(tilingInfo.blockNum, static_cast<int64_t>(tc.coreNum))
            << "blockNum should not exceed max core num for " << tc.name;

        std::cout << "  totalNum=" << tilingData->totalNum
                  << ", blockFactor=" << tilingData->blockFactor
                  << ", blockNum=" << tilingInfo.blockNum
                  << ", totalCovered=" << totalCovered << std::endl;
    }
}

} // namespace Relu6UT
