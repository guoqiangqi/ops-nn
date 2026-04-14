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
 * \file test_relu6_tiling.cpp
 * \brief Relu6 算子 Tiling 计算 UT 测试
 *
 * 测试覆盖：
 * - totalNum 计算正确（等于输入元素总数）
 * - blockFactor 在合理范围内
 * - ubFactor 不超过 UB 容量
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

/// \brief Tiling 测试参数结构体
struct Relu6TilingTestParam {
    std::string caseName;           // 用例名称
    std::initializer_list<int64_t> xShape;  // 输入 shape
    ge::DataType xDtype;            // 输入 dtype
    ge::Format xFormat;             // 输入 format
    std::string socVersion;         // SOC 版本
    ge::graphStatus status;         // 期望状态
    uint64_t expectTilingKey;       // 期望 TilingKey（dtype 值）
    uint64_t maxAIVNum;             // 最大 AIV 核数
    uint64_t ubSize;                // UB 大小
    uint64_t tilingDataMaxSize;     // TilingData 最大大小
    int64_t expectTotalNum;         // 期望 totalNum
};

struct Relu6CompileInfo {
} compileInfo;

/// \brief 执行单个 Tiling 测试用例并验证 TilingData 字段
static void TestOneParamCase(const Relu6TilingTestParam &param) {
    std::cout << "[TEST_CASE] " << param.caseName << std::endl;

    gert::StorageShape xShape = {param.xShape, param.xShape};

    std::vector<gert::TilingContextPara::TensorDescription> inputTensorDesc_(
        {{xShape, param.xDtype, param.xFormat}});
    std::vector<gert::TilingContextPara::TensorDescription> outputTensorDesc_(
        {{xShape, param.xDtype, param.xFormat}});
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

    // 执行 Tiling
    TilingInfo tilingInfo;
    bool success = ExecuteTiling(tilingContextPara, tilingInfo);

    // 验证 Tiling 执行成功
    ASSERT_TRUE(success) << "Tiling execution should succeed for case: " << param.caseName;

    // 验证 TilingKey 与 dtype 一致
    ASSERT_EQ(tilingInfo.tilingKey, param.expectTilingKey)
        << "TilingKey should match dtype for case: " << param.caseName;

    // 验证 workspace 为 0（Relu6 不需要额外 workspace）
    ASSERT_EQ(tilingInfo.workspaceSizes.size(), 1);
    ASSERT_EQ(tilingInfo.workspaceSizes[0], 0)
        << "Workspace size should be 0 for Relu6";

    // 验证 TilingData 可以正确解析为 Relu6TilingData
    ASSERT_GE(tilingInfo.tilingDataSize, sizeof(Relu6TilingData))
        << "TilingData size should be at least sizeof(Relu6TilingData)";

    const Relu6TilingData* tilingData =
        reinterpret_cast<const Relu6TilingData*>(tilingInfo.tilingData.get());

    // 验证 totalNum 等于输入元素总数
    ASSERT_EQ(tilingData->totalNum, param.expectTotalNum)
        << "totalNum should equal input shape size for case: " << param.caseName;

    // 验证 blockFactor 在合理范围内：1 <= blockFactor <= totalNum
    ASSERT_GT(tilingData->blockFactor, 0)
        << "blockFactor should be > 0 for case: " << param.caseName;
    ASSERT_LE(tilingData->blockFactor, tilingData->totalNum)
        << "blockFactor should be <= totalNum for case: " << param.caseName;

    // 验证 ubFactor 在合理范围内：> 0 且不超过 UB 容量（以元素数计算）
    // 注意：ubFactor 是 UB buffer 容量，Kernel 中通过 min(ubFactor, remaining) 控制实际处理量
    ASSERT_GT(tilingData->ubFactor, 0)
        << "ubFactor should be > 0 for case: " << param.caseName;

    // 验证 ubFactor 不超过 UB 容量（以元素数计算）
    int64_t typeSize = ge::GetSizeByDataType(param.xDtype);
    int64_t maxElementsByUB = param.ubSize / typeSize;
    ASSERT_LE(tilingData->ubFactor, maxElementsByUB)
        << "ubFactor should not exceed UB capacity for case: " << param.caseName;

    // 验证 blockDim（使用的核数）>= 1
    ASSERT_GT(tilingInfo.blockNum, 0)
        << "blockNum should be > 0 for case: " << param.caseName;

    std::cout << "  totalNum=" << tilingData->totalNum
              << ", blockFactor=" << tilingData->blockFactor
              << ", ubFactor=" << tilingData->ubFactor
              << ", blockNum=" << tilingInfo.blockNum << std::endl;
}

/// \brief Tiling 参数化测试 Fixture
class Relu6TilingTest : public testing::TestWithParam<Relu6TilingTestParam> {
protected:
    static void SetUpTestCase() {
        std::cout << "Relu6TilingTest SetUp." << std::endl;
    }

    static void TearDownTestCase() {
        std::cout << "Relu6TilingTest TearDown." << std::endl;
    }
};

/// \brief 参数化 Tiling 测试
TEST_P(Relu6TilingTest, tiling_test) {
    const Relu6TilingTestParam &param = GetParam();
    TestOneParamCase(param);
}

// ============================================================================
// 测试用例定义 - 迭代二：多 dtype + 多核分发覆盖
// ============================================================================

// --- 多 dtype 小数据量测试（单核场景）---
static Relu6TilingTestParam testCases[] = {
    // 1D 张量，float16
    {"relu6_tiling_1d_small_fp16", {1024}, ge::DT_FLOAT16, ge::FORMAT_ND,
     "Ascend950", ge::GRAPH_SUCCESS, static_cast<uint64_t>(ge::DT_FLOAT16),
     64, 262144, 4096, 1024},

    // 2D 张量，float16
    {"relu6_tiling_2d_small_fp16", {32, 32}, ge::DT_FLOAT16, ge::FORMAT_ND,
     "Ascend950", ge::GRAPH_SUCCESS, static_cast<uint64_t>(ge::DT_FLOAT16),
     64, 262144, 4096, 1024},

    // 2D 张量，float
    {"relu6_tiling_2d_small_float", {64, 64}, ge::DT_FLOAT, ge::FORMAT_ND,
     "Ascend950", ge::GRAPH_SUCCESS, static_cast<uint64_t>(ge::DT_FLOAT),
     64, 262144, 4096, 4096},

    // 2D 张量，int32
    {"relu6_tiling_2d_small_int32", {128, 128}, ge::DT_INT32, ge::FORMAT_ND,
     "Ascend950", ge::GRAPH_SUCCESS, static_cast<uint64_t>(ge::DT_INT32),
     64, 262144, 4096, 16384},

    // 1D 张量，bfloat16（迭代二新增）
    {"relu6_tiling_1d_small_bf16", {512}, ge::DT_BF16, ge::FORMAT_ND,
     "Ascend950", ge::GRAPH_SUCCESS, static_cast<uint64_t>(ge::DT_BF16),
     64, 262144, 4096, 512},

    // 2D 张量，bfloat16（迭代二新增）
    {"relu6_tiling_2d_small_bf16", {16, 32}, ge::DT_BF16, ge::FORMAT_ND,
     "Ascend950", ge::GRAPH_SUCCESS, static_cast<uint64_t>(ge::DT_BF16),
     64, 262144, 4096, 512},

    // 1D 张量，大数据量（多核场景）
    {"relu6_tiling_1d_large_fp16", {65536}, ge::DT_FLOAT16, ge::FORMAT_ND,
     "Ascend950", ge::GRAPH_SUCCESS, static_cast<uint64_t>(ge::DT_FLOAT16),
     64, 262144, 4096, 65536},

    // 4D 张量，CV 场景
    {"relu6_tiling_4d_cv_fp16", {1, 3, 224, 224}, ge::DT_FLOAT16, ge::FORMAT_ND,
     "Ascend950", ge::GRAPH_SUCCESS, static_cast<uint64_t>(ge::DT_FLOAT16),
     64, 262144, 4096, 150528},
};

INSTANTIATE_TEST_SUITE_P(
    Relu6TilingTests,
    Relu6TilingTest,
    testing::ValuesIn(testCases));

// ============================================================================
// 迭代二：多核分发专项测试
// 验证不同数据量下的 blockFactor 和 usedCoreNum 计算正确性
// ============================================================================

/// \brief 多核分发测试参数结构体
struct MultiCoreDispatchParam {
    std::string caseName;           // 用例名称
    std::initializer_list<int64_t> xShape;  // 输入 shape
    ge::DataType xDtype;            // 输入 dtype
    uint64_t maxAIVNum;             // 最大 AIV 核数
    int64_t expectTotalNum;         // 期望 totalNum
    uint64_t ubSize;                // UB 大小
};

/// \brief 多核分发测试 Fixture
class Relu6MultiCoreDispatchTest : public testing::TestWithParam<MultiCoreDispatchParam> {
protected:
    static void SetUpTestCase() {
        std::cout << "Relu6MultiCoreDispatchTest SetUp." << std::endl;
    }

    static void TearDownTestCase() {
        std::cout << "Relu6MultiCoreDispatchTest TearDown." << std::endl;
    }
};

/// \brief 辅助函数：计算 ceil(a/b)
static inline int64_t CeilDivHelper(int64_t a, int64_t b) {
    return (a + b - 1) / b;
}

/// \brief 多核分发验证：验证 blockFactor 和 usedCoreNum 计算正确
TEST_P(Relu6MultiCoreDispatchTest, multi_core_dispatch_test) {
    const MultiCoreDispatchParam &param = GetParam();
    std::cout << "[TEST_CASE] " << param.caseName << std::endl;

    gert::StorageShape xShape = {param.xShape, param.xShape};

    std::vector<gert::TilingContextPara::TensorDescription> inputTensorDesc_(
        {{xShape, param.xDtype, ge::FORMAT_ND}});
    std::vector<gert::TilingContextPara::TensorDescription> outputTensorDesc_(
        {{xShape, param.xDtype, ge::FORMAT_ND}});
    std::vector<gert::TilingContextPara::OpAttr> attrs_;

    gert::TilingContextPara tilingContextPara(
        OP_NAME,
        inputTensorDesc_,
        outputTensorDesc_,
        attrs_,
        &compileInfo,
        param.maxAIVNum,
        param.ubSize,
        4096);

    // 执行 Tiling
    TilingInfo tilingInfo;
    bool success = ExecuteTiling(tilingContextPara, tilingInfo);
    ASSERT_TRUE(success) << "Tiling execution should succeed";

    const Relu6TilingData* tilingData =
        reinterpret_cast<const Relu6TilingData*>(tilingInfo.tilingData.get());

    // 验证 totalNum
    ASSERT_EQ(tilingData->totalNum, param.expectTotalNum)
        << "totalNum should equal input shape size";

    int64_t typeSize = ge::GetSizeByDataType(param.xDtype);
    int64_t coreNum = param.maxAIVNum;

    // 验证 blockFactor 计算：blockFactor = ceil(totalNum / coreNum)
    int64_t expectedBlockFactor = CeilDivHelper(tilingData->totalNum, coreNum);
    ASSERT_EQ(tilingData->blockFactor, expectedBlockFactor)
        << "blockFactor should be ceil(totalNum / coreNum)";

    // 验证 usedCoreNum 计算：usedCoreNum = ceil(totalNum / blockFactor)
    int64_t expectedUsedCoreNum = CeilDivHelper(tilingData->totalNum, tilingData->blockFactor);
    ASSERT_EQ(tilingInfo.blockNum, expectedUsedCoreNum)
        << "blockNum (usedCoreNum) should be ceil(totalNum / blockFactor)";

    // 验证 usedCoreNum 不超过最大可用核数
    ASSERT_LE(tilingInfo.blockNum, param.maxAIVNum)
        << "usedCoreNum should not exceed max AIV num";

    // 验证 blockFactor * usedCoreNum >= totalNum（确保所有元素被覆盖）
    ASSERT_GE(tilingData->blockFactor * tilingInfo.blockNum, tilingData->totalNum)
        << "blockFactor * usedCoreNum should cover totalNum";

    // 验证 dataType 字段
    ASSERT_EQ(tilingData->dataType, static_cast<int32_t>(param.xDtype))
        << "dataType field should match input dtype";

    std::cout << "  totalNum=" << tilingData->totalNum
              << ", blockFactor=" << tilingData->blockFactor
              << ", blockNum(usedCoreNum)=" << tilingInfo.blockNum
              << ", expectedBlockFactor=" << expectedBlockFactor
              << ", expectedUsedCoreNum=" << expectedUsedCoreNum
              << ", dataType=" << tilingData->dataType << std::endl;
}

// --- 多核分发测试用例 ---
static MultiCoreDispatchParam multiCoreCases[] = {
    // 小数据量：数据量 < 核数，每个核分配 1 个元素
    {"relu6_dispatch_tiny_256_fp16", {256}, ge::DT_FLOAT16,
     64, 256, 262144},

    // 中等数据量：触发真正的多核分发
    {"relu6_dispatch_medium_4096_fp16", {4096}, ge::DT_FLOAT16,
     64, 4096, 262144},

    // 大数据量：float 类型
    {"relu6_dispatch_large_65536_float", {65536}, ge::DT_FLOAT,
     64, 65536, 262144},

    // 大数据量：int32 类型
    {"relu6_dispatch_large_32768_int32", {32768}, ge::DT_INT32,
     64, 32768, 262144},

    // 大数据量：bfloat16 类型（迭代二新增 dtype 验证）
    {"relu6_dispatch_large_32768_bf16", {32768}, ge::DT_BF16,
     64, 32768, 262144},

    // 4D 大数据量：模拟真实 CV 场景
    {"relu6_dispatch_4d_large", {2, 64, 112, 112}, ge::DT_FLOAT16,
     64, 1605632, 262144},

    // 少核场景：模拟 4 核分发
    {"relu6_dispatch_4core_1024_fp16", {1024}, ge::DT_FLOAT16,
     4, 1024, 262144},

    // 单核场景：数据量恰好等于 1 核容量
    {"relu6_dispatch_1core_64_fp16", {64}, ge::DT_FLOAT16,
     64, 64, 262144},
};

INSTANTIATE_TEST_SUITE_P(
    Relu6MultiCoreDispatchTests,
    Relu6MultiCoreDispatchTest,
    testing::ValuesIn(multiCoreCases));

// ============================================================================
// 迭代二：dataType 字段专项测试
// 验证 TilingData 中 dataType 字段与 ge::DataType 枚举值一致
// ============================================================================

/// \brief dataType 字段测试 Fixture
class Relu6DataTypeFieldTest : public testing::TestWithParam<ge::DataType> {
protected:
    static void SetUpTestCase() {
        std::cout << "Relu6DataTypeFieldTest SetUp." << std::endl;
    }

    static void TearDownTestCase() {
        std::cout << "Relu6DataTypeFieldTest TearDown." << std::endl;
    }
};

/// \brief dataType 字段验证测试
TEST_P(Relu6DataTypeFieldTest, datatype_field_test) {
    ge::DataType dtype = GetParam();

    std::string dtypeName;
    switch (dtype) {
        case ge::DT_FLOAT16: dtypeName = "FLOAT16"; break;
        case ge::DT_FLOAT:   dtypeName = "FLOAT"; break;
        case ge::DT_INT32:   dtypeName = "INT32"; break;
        case ge::DT_BF16:    dtypeName = "BF16"; break;
        default:             dtypeName = "UNKNOWN"; break;
    }
    std::cout << "[TEST_CASE] dataType field verification for " << dtypeName << std::endl;

    gert::StorageShape xShape = {{1024}, {1024}};

    std::vector<gert::TilingContextPara::TensorDescription> inputTensorDesc_(
        {{xShape, dtype, ge::FORMAT_ND}});
    std::vector<gert::TilingContextPara::TensorDescription> outputTensorDesc_(
        {{xShape, dtype, ge::FORMAT_ND}});
    std::vector<gert::TilingContextPara::OpAttr> attrs_;

    gert::TilingContextPara tilingContextPara(
        OP_NAME,
        inputTensorDesc_,
        outputTensorDesc_,
        attrs_,
        &compileInfo,
        64,     // maxAIVNum
        262144, // ubSize
        4096);  // tilingDataMaxSize

    // 执行 Tiling
    TilingInfo tilingInfo;
    bool success = ExecuteTiling(tilingContextPara, tilingInfo);
    ASSERT_TRUE(success) << "Tiling should succeed for dtype: " << dtypeName;

    const Relu6TilingData* tilingData =
        reinterpret_cast<const Relu6TilingData*>(tilingInfo.tilingData.get());

    // 核心验证：dataType 字段值与 ge::DataType 枚举值完全一致
    ASSERT_EQ(tilingData->dataType, static_cast<int32_t>(dtype))
        << "dataType field (" << tilingData->dataType
        << ") should match ge::DataType enum value (" << static_cast<int32_t>(dtype)
        << ") for " << dtypeName;

    // 验证 TilingKey 也与 dtype 一致
    ASSERT_EQ(tilingInfo.tilingKey, static_cast<uint64_t>(dtype))
        << "TilingKey should match dtype for " << dtypeName;

    std::cout << "  dataType=" << tilingData->dataType
              << ", TilingKey=" << tilingInfo.tilingKey
              << ", expected=" << static_cast<int32_t>(dtype) << std::endl;
}

// --- dataType 字段测试用例：覆盖全部 4 种支持的 dtype ---
static ge::DataType dataTypeCases[] = {
    ge::DT_FLOAT16,
    ge::DT_FLOAT,
    ge::DT_INT32,
    ge::DT_BF16,
};

INSTANTIATE_TEST_SUITE_P(
    Relu6DataTypeFieldTests,
    Relu6DataTypeFieldTest,
    testing::ValuesIn(dataTypeCases));

} // namespace Relu6UT
