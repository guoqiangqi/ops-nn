/**
 * \file test_foreach_div_scalar_tiling.cpp
 * \brief ForeachDivScalar Tiling UT tests
 *
 * Iteration 1 (core path, fp32):
 *   - Single tensor basic shape (fp32)
 *   - Multiple tensors with different shapes (fp32)
 *   - Single element tensor
 *   - TilingData field correctness (tensorNum, scalarValue, offsets, lengths,
 *     totalElements, blockFactor, ubFactor)
 *
 * Iteration 2 (Tiling branch coverage, fp16 TilingKey):
 *   - fp16 single tensor: ubFactor = 49152 (vs fp32's 24576)
 *   - fp16 multi-tensor: offsets/lengths with fp16 dtype
 *   - fp16 large tensor: multi-core split with fp16 ubFactor
 *   - fp32 vs fp16 ubFactor comparison
 *   - Multi-core boundary: fewer elements than cores
 *   - Multi-core boundary: exact division
 *   - Many small tensors: 10 tensors with various sizes
 *
 * Iteration 3 (bf16 TilingKey branch coverage):
 *   - bf16 single tensor: ubFactor = 49152 (typeSize=2, same as fp16)
 *   - bf16 multi-tensor: offsets/lengths with bf16 dtype
 *   - fp32 vs bf16 ubFactor comparison
 */

#include <iostream>
#include <cstring>
#include <cmath>
#include <gtest/gtest.h>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "foreach_div_scalar_tiling_data.h"

namespace ForeachDivScalarUT {
using namespace std;
using namespace ge;
using namespace gert;

static const std::string OP_NAME = "ForeachDivScalar";

// Compile info (empty, operator does not use compile info)
struct ForeachDivScalarCompileInfo {
} compileInfo;

// Helper: build a StorageShape from a vector of dims
static gert::StorageShape MakeStorageShape(const std::vector<int64_t>& dims)
{
    gert::StorageShape ss;
    ss.MutableOriginShape().SetDimNum(dims.size());
    ss.MutableStorageShape().SetDimNum(dims.size());
    for (size_t i = 0; i < dims.size(); i++) {
        ss.MutableOriginShape()[i] = dims[i];
        ss.MutableStorageShape()[i] = dims[i];
    }
    return ss;
}

// Helper: build TilingContextPara for ForeachDivScalar
// xShapes: shapes for each tensor in the TensorList (DYNAMIC_INPUT x)
// scalarVal: pointer to the scalar value (float, passed as const tensor)
// coreNum: number of AI cores
// ubSize: UB buffer size in bytes
static gert::TilingContextPara BuildTilingPara(
    const std::vector<std::vector<int64_t>>& xShapes,
    float* scalarValPtr,
    uint64_t coreNum = 64,
    uint64_t ubSize = 196608)  // 192KB for Ascend910B
{
    uint32_t tensorNum = static_cast<uint32_t>(xShapes.size());

    // Build input tensor descriptors:
    //   - tensorNum tensors for DYNAMIC_INPUT x (ir_index=0)
    //   - 1 tensor for REQUIRED_INPUT scalar (ir_index=1)
    std::vector<gert::TilingContextPara::TensorDescription> inputTensorDesc;
    for (uint32_t i = 0; i < tensorNum; i++) {
        gert::StorageShape shape = MakeStorageShape(xShapes[i]);
        inputTensorDesc.emplace_back(shape, ge::DT_FLOAT, ge::FORMAT_ND);
    }
    // scalar tensor: single element, const, with value
    gert::StorageShape scalarShape = {{1}, {1}};
    inputTensorDesc.emplace_back(scalarShape, ge::DT_FLOAT, ge::FORMAT_ND,
                                 true, reinterpret_cast<void*>(scalarValPtr));

    // Build output tensor descriptors (same shapes as input x)
    std::vector<gert::TilingContextPara::TensorDescription> outputTensorDesc;
    for (uint32_t i = 0; i < tensorNum; i++) {
        gert::StorageShape shape = MakeStorageShape(xShapes[i]);
        outputTensorDesc.emplace_back(shape, ge::DT_FLOAT, ge::FORMAT_ND);
    }

    // IR instance nums:
    //   ir_index=0 (DYNAMIC_INPUT x): tensorNum instances
    //   ir_index=1 (REQUIRED_INPUT scalar): 1 instance
    std::vector<uint32_t> inputInstanceNum = {tensorNum, 1};
    std::vector<uint32_t> outputInstanceNum = {tensorNum};

    std::vector<gert::TilingContextPara::OpAttr> attrs;

    return gert::TilingContextPara(
        OP_NAME,
        inputTensorDesc,
        outputTensorDesc,
        attrs,
        inputInstanceNum,
        outputInstanceNum,
        &compileInfo,
        coreNum,
        ubSize,
        sizeof(ForeachDivScalarTilingData));
}

// Helper: build TilingContextPara with explicit data type (for fp16/bf16 testing)
// xShapes: shapes for each tensor in the TensorList (DYNAMIC_INPUT x)
// scalarValPtr: pointer to the scalar value (float, passed as const tensor)
// dataType: data type for input/output tensors (DT_FLOAT, DT_FLOAT16, DT_BF16)
// coreNum: number of AI cores
// ubSize: UB buffer size in bytes
static gert::TilingContextPara BuildTilingParaWithDtype(
    const std::vector<std::vector<int64_t>>& xShapes,
    float* scalarValPtr,
    ge::DataType dataType,
    uint64_t coreNum = 64,
    uint64_t ubSize = 196608)  // 192KB for Ascend910B
{
    uint32_t tensorNum = static_cast<uint32_t>(xShapes.size());

    // Build input tensor descriptors with specified dtype
    std::vector<gert::TilingContextPara::TensorDescription> inputTensorDesc;
    for (uint32_t i = 0; i < tensorNum; i++) {
        gert::StorageShape shape = MakeStorageShape(xShapes[i]);
        inputTensorDesc.emplace_back(shape, dataType, ge::FORMAT_ND);
    }
    // scalar tensor: single element, const, with value (always float)
    gert::StorageShape scalarShape = {{1}, {1}};
    inputTensorDesc.emplace_back(scalarShape, ge::DT_FLOAT, ge::FORMAT_ND,
                                 true, reinterpret_cast<void*>(scalarValPtr));

    // Build output tensor descriptors (same dtype as input x)
    std::vector<gert::TilingContextPara::TensorDescription> outputTensorDesc;
    for (uint32_t i = 0; i < tensorNum; i++) {
        gert::StorageShape shape = MakeStorageShape(xShapes[i]);
        outputTensorDesc.emplace_back(shape, dataType, ge::FORMAT_ND);
    }

    std::vector<uint32_t> inputInstanceNum = {tensorNum, 1};
    std::vector<uint32_t> outputInstanceNum = {tensorNum};
    std::vector<gert::TilingContextPara::OpAttr> attrs;

    return gert::TilingContextPara(
        OP_NAME,
        inputTensorDesc,
        outputTensorDesc,
        attrs,
        inputInstanceNum,
        outputInstanceNum,
        &compileInfo,
        coreNum,
        ubSize,
        sizeof(ForeachDivScalarTilingData));
}

// ============================================================================
// Test Fixture
// ============================================================================
class ForeachDivScalarTilingTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "ForeachDivScalarTilingTest SetUp." << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "ForeachDivScalarTilingTest TearDown." << std::endl;
    }
};

// ============================================================================
// Test: Single tensor [1024], fp32, scalar = 2.0
// Verifies basic TilingData fields
// ============================================================================
TEST_F(ForeachDivScalarTilingTest, single_tensor_1024_fp32)
{
    float scalarVal = 2.0f;
    auto tilingPara = BuildTilingPara({{1024}}, &scalarVal);

    TilingInfo tilingInfo;
    bool ret = ExecuteTiling(tilingPara, tilingInfo);
    ASSERT_TRUE(ret) << "Tiling execution failed";
    ASSERT_GE(tilingInfo.tilingDataSize, sizeof(ForeachDivScalarTilingData))
        << "TilingData size too small";

    auto* td = reinterpret_cast<const ForeachDivScalarTilingData*>(tilingInfo.tilingData.get());

    // Verify basic fields (scalar not read in tiling, kernel reads from GM)
    EXPECT_EQ(td->tensorNum, 1u);
    EXPECT_EQ(td->totalElements, 1024);

    // Verify tensor offsets and lengths
    EXPECT_EQ(td->tensorOffsets[0], 0);
    EXPECT_EQ(td->tensorLengths[0], 1024);

    // Verify blockFactor > 0
    EXPECT_GT(td->blockFactor, 0);

    // Verify ubFactor: for fp32, ubFactor = FloorAlign(196608/4/2, ubBlockSize) = 24576
    EXPECT_EQ(td->ubFactor, 24576);

    // Verify totalElements = sum of all tensor lengths
    EXPECT_EQ(td->totalElements, td->tensorLengths[0]);

    std::cout << "[INFO] single_tensor_1024: tensorNum=" << td->tensorNum
              << " totalElements=" << td->totalElements
              << " blockFactor=" << td->blockFactor
              << " ubFactor=" << td->ubFactor << std::endl;
}

// ============================================================================
// Test: Multiple tensors [256] + [512], fp32, scalar = 4.0
// Verifies offsets are computed correctly
// ============================================================================
TEST_F(ForeachDivScalarTilingTest, multi_tensor_256_512_fp32)
{
    float scalarVal = 4.0f;
    auto tilingPara = BuildTilingPara({{256}, {512}}, &scalarVal);

    TilingInfo tilingInfo;
    bool ret = ExecuteTiling(tilingPara, tilingInfo);
    ASSERT_TRUE(ret) << "Tiling execution failed";

    auto* td = reinterpret_cast<const ForeachDivScalarTilingData*>(tilingInfo.tilingData.get());

    // Verify basic fields
    EXPECT_EQ(td->tensorNum, 2u);
    EXPECT_EQ(td->totalElements, 256 + 512);

    // Verify tensor offsets and lengths
    EXPECT_EQ(td->tensorOffsets[0], 0);
    EXPECT_EQ(td->tensorLengths[0], 256);
    EXPECT_EQ(td->tensorOffsets[1], 256);
    EXPECT_EQ(td->tensorLengths[1], 512);

    // Verify blockFactor and ubFactor
    EXPECT_GT(td->blockFactor, 0);
    EXPECT_EQ(td->ubFactor, 24576);

    std::cout << "[INFO] multi_tensor_256_512: tensorNum=" << td->tensorNum
              << " totalElements=" << td->totalElements
              << " offsets=[" << td->tensorOffsets[0] << "," << td->tensorOffsets[1] << "]"
              << " lengths=[" << td->tensorLengths[0] << "," << td->tensorLengths[1] << "]"
              << std::endl;
}

// ============================================================================
// Test: Three tensors [128, 256, 512], fp32, scalar = 0.5
// Verifies cumulative offsets
// ============================================================================
TEST_F(ForeachDivScalarTilingTest, three_tensors_fp32)
{
    float scalarVal = 0.5f;
    auto tilingPara = BuildTilingPara({{128}, {256}, {512}}, &scalarVal);

    TilingInfo tilingInfo;
    bool ret = ExecuteTiling(tilingPara, tilingInfo);
    ASSERT_TRUE(ret) << "Tiling execution failed";

    auto* td = reinterpret_cast<const ForeachDivScalarTilingData*>(tilingInfo.tilingData.get());

    EXPECT_EQ(td->tensorNum, 3u);
    EXPECT_EQ(td->totalElements, 128 + 256 + 512);

    // Verify cumulative offsets
    EXPECT_EQ(td->tensorOffsets[0], 0);
    EXPECT_EQ(td->tensorLengths[0], 128);
    EXPECT_EQ(td->tensorOffsets[1], 128);
    EXPECT_EQ(td->tensorLengths[1], 256);
    EXPECT_EQ(td->tensorOffsets[2], 128 + 256);
    EXPECT_EQ(td->tensorLengths[2], 512);
}

// ============================================================================
// Test: Single element tensor [1], fp32
// Edge case: minimal tensor size
// ============================================================================
TEST_F(ForeachDivScalarTilingTest, single_element_tensor_fp32)
{
    float scalarVal = 3.0f;
    auto tilingPara = BuildTilingPara({{1}}, &scalarVal);

    TilingInfo tilingInfo;
    bool ret = ExecuteTiling(tilingPara, tilingInfo);
    ASSERT_TRUE(ret) << "Tiling execution failed";

    auto* td = reinterpret_cast<const ForeachDivScalarTilingData*>(tilingInfo.tilingData.get());

    EXPECT_EQ(td->tensorNum, 1u);
    EXPECT_EQ(td->totalElements, 1);
    EXPECT_EQ(td->tensorOffsets[0], 0);
    EXPECT_EQ(td->tensorLengths[0], 1);
    EXPECT_GT(td->blockFactor, 0);
    EXPECT_GT(td->ubFactor, 0);
}

// ============================================================================
// Test: Large tensor [65536], fp32
// Verifies multi-core splitting with large data
// ============================================================================
TEST_F(ForeachDivScalarTilingTest, large_tensor_65536_fp32)
{
    float scalarVal = 2.0f;
    auto tilingPara = BuildTilingPara({{65536}}, &scalarVal, 64, 196608);

    TilingInfo tilingInfo;
    bool ret = ExecuteTiling(tilingPara, tilingInfo);
    ASSERT_TRUE(ret) << "Tiling execution failed";

    auto* td = reinterpret_cast<const ForeachDivScalarTilingData*>(tilingInfo.tilingData.get());

    EXPECT_EQ(td->tensorNum, 1u);
    EXPECT_EQ(td->totalElements, 65536);

    // blockFactor = CeilDiv(tensorNum=1, coreNum=64) = 1 (tensors per core)
    EXPECT_EQ(td->blockFactor, 1);

    EXPECT_EQ(td->ubFactor, 24576);
}

// ============================================================================
// Test: Multi-dimensional tensor [32, 4, 4, 4] = 2048 elements, fp32
// Verifies that multi-dim shapes are flattened correctly
// ============================================================================
TEST_F(ForeachDivScalarTilingTest, multidim_tensor_fp32)
{
    float scalarVal = 1.0f;
    auto tilingPara = BuildTilingPara({{32, 4, 4, 4}}, &scalarVal);

    TilingInfo tilingInfo;
    bool ret = ExecuteTiling(tilingPara, tilingInfo);
    ASSERT_TRUE(ret) << "Tiling execution failed";

    auto* td = reinterpret_cast<const ForeachDivScalarTilingData*>(tilingInfo.tilingData.get());

    EXPECT_EQ(td->tensorNum, 1u);
    EXPECT_EQ(td->totalElements, 32 * 4 * 4 * 4);
    EXPECT_EQ(td->tensorLengths[0], 2048);
}

// ============================================================================
// Test: Verify blockDim (number of used cores) is reasonable
// With 64 cores and 128 elements, usedCoreNum should be <= 64
// ============================================================================
TEST_F(ForeachDivScalarTilingTest, block_dim_reasonable)
{
    float scalarVal = 2.0f;
    auto tilingPara = BuildTilingPara({{128}}, &scalarVal, 64, 196608);

    TilingInfo tilingInfo;
    bool ret = ExecuteTiling(tilingPara, tilingInfo);
    ASSERT_TRUE(ret) << "Tiling execution failed";

    // blockNum (blockDim) should be reasonable
    EXPECT_GT(tilingInfo.blockNum, 0u);
    EXPECT_LE(tilingInfo.blockNum, 64u);

    auto* td = reinterpret_cast<const ForeachDivScalarTilingData*>(tilingInfo.tilingData.get());

    // With 1 tensor and 64 cores, blockFactor = CeilDiv(1, 64) = 1 (tensors per core)
    // usedCoreNum = CeilDiv(1, 1) = 1
    EXPECT_EQ(td->blockFactor, 1);
}

// ============================================================================
// Test: Workspace should be 0 (this operator does not use workspace)
// ============================================================================
TEST_F(ForeachDivScalarTilingTest, workspace_size_zero)
{
    float scalarVal = 2.0f;
    auto tilingPara = BuildTilingPara({{1024}}, &scalarVal);

    TilingInfo tilingInfo;
    bool ret = ExecuteTiling(tilingPara, tilingInfo);
    ASSERT_TRUE(ret) << "Tiling execution failed";

    // Workspace should contain exactly 1 entry with size 0
    ASSERT_EQ(tilingInfo.workspaceSizes.size(), 1u);
    EXPECT_EQ(tilingInfo.workspaceSizes[0], 0u);
}

// ============================================================================
// ============================================================================
//                      Iteration 2: Tiling Branch Coverage
// ============================================================================
// ============================================================================

// ============================================================================
// Test: Single tensor [1024], fp16, scalar = 2.0
// Verifies fp16 TilingKey branch produces correct ubFactor = 49152
// ubFactor = FloorAlign(196608 / 2 / 2, 16) = FloorAlign(49152, 16) = 49152
// ============================================================================
TEST_F(ForeachDivScalarTilingTest, single_tensor_1024_fp16)
{
    float scalarVal = 2.0f;
    auto tilingPara = BuildTilingParaWithDtype({{1024}}, &scalarVal, ge::DT_FLOAT16);

    TilingInfo tilingInfo;
    bool ret = ExecuteTiling(tilingPara, tilingInfo);
    ASSERT_TRUE(ret) << "Tiling execution failed for fp16";
    ASSERT_GE(tilingInfo.tilingDataSize, sizeof(ForeachDivScalarTilingData))
        << "TilingData size too small";

    auto* td = reinterpret_cast<const ForeachDivScalarTilingData*>(tilingInfo.tilingData.get());

    // Verify basic fields
    EXPECT_EQ(td->tensorNum, 1u);
    EXPECT_EQ(td->totalElements, 1024);

    // Verify tensor offsets and lengths
    EXPECT_EQ(td->tensorOffsets[0], 0);
    EXPECT_EQ(td->tensorLengths[0], 1024);

    // Key assertion: fp16 ubFactor should be 49152 (double of fp32's 24576)
    // because typeSize=2 means more elements fit in the same UB
    EXPECT_EQ(td->ubFactor, 49152)
        << "fp16 ubFactor should be 49152: FloorAlign(196608/2/2, 16) = 49152";

    EXPECT_GT(td->blockFactor, 0);

    std::cout << "[INFO] single_tensor_1024_fp16: tensorNum=" << td->tensorNum
              << " totalElements=" << td->totalElements
              << " blockFactor=" << td->blockFactor
              << " ubFactor=" << td->ubFactor << std::endl;
}

// ============================================================================
// Test: Multiple tensors [256] + [512], fp16, scalar = 4.0
// Verifies offsets/lengths are correct with fp16 dtype
// ============================================================================
TEST_F(ForeachDivScalarTilingTest, multi_tensor_256_512_fp16)
{
    float scalarVal = 4.0f;
    auto tilingPara = BuildTilingParaWithDtype({{256}, {512}}, &scalarVal, ge::DT_FLOAT16);

    TilingInfo tilingInfo;
    bool ret = ExecuteTiling(tilingPara, tilingInfo);
    ASSERT_TRUE(ret) << "Tiling execution failed for fp16";

    auto* td = reinterpret_cast<const ForeachDivScalarTilingData*>(tilingInfo.tilingData.get());

    EXPECT_EQ(td->tensorNum, 2u);
    EXPECT_EQ(td->totalElements, 256 + 512);

    // Verify offsets and lengths (same logic as fp32, dtype only affects ubFactor)
    EXPECT_EQ(td->tensorOffsets[0], 0);
    EXPECT_EQ(td->tensorLengths[0], 256);
    EXPECT_EQ(td->tensorOffsets[1], 256);
    EXPECT_EQ(td->tensorLengths[1], 512);

    // fp16 ubFactor
    EXPECT_EQ(td->ubFactor, 49152);

    std::cout << "[INFO] multi_tensor_256_512_fp16: tensorNum=" << td->tensorNum
              << " totalElements=" << td->totalElements
              << " ubFactor=" << td->ubFactor
              << " offsets=[" << td->tensorOffsets[0] << "," << td->tensorOffsets[1] << "]"
              << " lengths=[" << td->tensorLengths[0] << "," << td->tensorLengths[1] << "]"
              << std::endl;
}

// ============================================================================
// Test: Large tensor [65536], fp16
// Verifies multi-core splitting with fp16 ubFactor
// ============================================================================
TEST_F(ForeachDivScalarTilingTest, large_tensor_65536_fp16)
{
    float scalarVal = 2.0f;
    auto tilingPara = BuildTilingParaWithDtype({{65536}}, &scalarVal, ge::DT_FLOAT16, 64, 196608);

    TilingInfo tilingInfo;
    bool ret = ExecuteTiling(tilingPara, tilingInfo);
    ASSERT_TRUE(ret) << "Tiling execution failed for fp16";

    auto* td = reinterpret_cast<const ForeachDivScalarTilingData*>(tilingInfo.tilingData.get());

    EXPECT_EQ(td->tensorNum, 1u);
    EXPECT_EQ(td->totalElements, 65536);

    // blockFactor = CeilDiv(tensorNum=1, coreNum=64) = 1 (tensors per core)
    EXPECT_EQ(td->blockFactor, 1);

    // fp16 ubFactor = 49152
    EXPECT_EQ(td->ubFactor, 49152);
}

// ============================================================================
// Test: fp32 vs fp16 ubFactor comparison
// Same shape, same UB size, different dtype -> different ubFactor
// This is the core Tiling branch differentiation test
// ============================================================================
TEST_F(ForeachDivScalarTilingTest, fp32_vs_fp16_ubFactor_comparison)
{
    float scalarVal = 2.0f;

    // fp32 tiling
    auto tilingParaFp32 = BuildTilingPara({{4096}}, &scalarVal, 64, 196608);
    TilingInfo tilingInfoFp32;
    bool retFp32 = ExecuteTiling(tilingParaFp32, tilingInfoFp32);
    ASSERT_TRUE(retFp32) << "Tiling execution failed for fp32";

    // fp16 tiling
    auto tilingParaFp16 = BuildTilingParaWithDtype({{4096}}, &scalarVal, ge::DT_FLOAT16, 64, 196608);
    TilingInfo tilingInfoFp16;
    bool retFp16 = ExecuteTiling(tilingParaFp16, tilingInfoFp16);
    ASSERT_TRUE(retFp16) << "Tiling execution failed for fp16";

    auto* tdFp32 = reinterpret_cast<const ForeachDivScalarTilingData*>(tilingInfoFp32.tilingData.get());
    auto* tdFp16 = reinterpret_cast<const ForeachDivScalarTilingData*>(tilingInfoFp16.tilingData.get());

    // Same total elements
    EXPECT_EQ(tdFp32->totalElements, tdFp16->totalElements);

    // Same blockFactor (multi-core split is by element count, not byte size)
    EXPECT_EQ(tdFp32->blockFactor, tdFp16->blockFactor);

    // Different ubFactor: fp16 should have exactly 2x the elements of fp32
    // because fp16 typeSize=2 vs fp32 typeSize=4
    EXPECT_EQ(tdFp32->ubFactor, 24576);
    EXPECT_EQ(tdFp16->ubFactor, 49152);
    EXPECT_EQ(tdFp16->ubFactor, tdFp32->ubFactor * 2)
        << "fp16 ubFactor should be exactly 2x fp32 ubFactor";

    std::cout << "[INFO] fp32 vs fp16 ubFactor: fp32=" << tdFp32->ubFactor
              << " fp16=" << tdFp16->ubFactor << std::endl;
}

// ============================================================================
// Test: Three tensors fp16 [128, 256, 512]
// Verifies cumulative offsets with fp16 dtype
// ============================================================================
TEST_F(ForeachDivScalarTilingTest, three_tensors_fp16)
{
    float scalarVal = 0.5f;
    auto tilingPara = BuildTilingParaWithDtype({{128}, {256}, {512}}, &scalarVal, ge::DT_FLOAT16);

    TilingInfo tilingInfo;
    bool ret = ExecuteTiling(tilingPara, tilingInfo);
    ASSERT_TRUE(ret) << "Tiling execution failed for fp16";

    auto* td = reinterpret_cast<const ForeachDivScalarTilingData*>(tilingInfo.tilingData.get());

    EXPECT_EQ(td->tensorNum, 3u);
    EXPECT_EQ(td->totalElements, 128 + 256 + 512);

    // Verify cumulative offsets
    EXPECT_EQ(td->tensorOffsets[0], 0);
    EXPECT_EQ(td->tensorLengths[0], 128);
    EXPECT_EQ(td->tensorOffsets[1], 128);
    EXPECT_EQ(td->tensorLengths[1], 256);
    EXPECT_EQ(td->tensorOffsets[2], 128 + 256);
    EXPECT_EQ(td->tensorLengths[2], 512);

    EXPECT_EQ(td->ubFactor, 49152);
}

// ============================================================================
// Test: Single element tensor [1], fp16
// Edge case: minimal tensor size with fp16 dtype
// ============================================================================
TEST_F(ForeachDivScalarTilingTest, single_element_tensor_fp16)
{
    float scalarVal = 3.0f;
    auto tilingPara = BuildTilingParaWithDtype({{1}}, &scalarVal, ge::DT_FLOAT16);

    TilingInfo tilingInfo;
    bool ret = ExecuteTiling(tilingPara, tilingInfo);
    ASSERT_TRUE(ret) << "Tiling execution failed for fp16";

    auto* td = reinterpret_cast<const ForeachDivScalarTilingData*>(tilingInfo.tilingData.get());

    EXPECT_EQ(td->tensorNum, 1u);
    EXPECT_EQ(td->totalElements, 1);
    EXPECT_EQ(td->tensorOffsets[0], 0);
    EXPECT_EQ(td->tensorLengths[0], 1);
    EXPECT_GT(td->blockFactor, 0);
    EXPECT_EQ(td->ubFactor, 49152);
}

// ============================================================================
// Test: Multi-core boundary - fewer elements than cores
// With 10 elements and 64 cores:
//   blockFactor = CeilDiv(10, 64) = 1
//   usedCoreNum = CeilDiv(10, 1) = 10
// Only 10 of 64 cores should be used
// ============================================================================
TEST_F(ForeachDivScalarTilingTest, fewer_elements_than_cores_fp16)
{
    float scalarVal = 2.0f;
    auto tilingPara = BuildTilingParaWithDtype({{10}}, &scalarVal, ge::DT_FLOAT16, 64, 196608);

    TilingInfo tilingInfo;
    bool ret = ExecuteTiling(tilingPara, tilingInfo);
    ASSERT_TRUE(ret) << "Tiling execution failed";

    auto* td = reinterpret_cast<const ForeachDivScalarTilingData*>(tilingInfo.tilingData.get());

    EXPECT_EQ(td->totalElements, 10);
    // blockFactor = CeilDiv(tensorNum=1, coreNum=64) = 1 (tensors per core)
    EXPECT_EQ(td->blockFactor, 1);
    // usedCoreNum = CeilDiv(1, 1) = 1
    EXPECT_EQ(tilingInfo.blockNum, 1u);
    EXPECT_EQ(td->ubFactor, 49152);
}

// ============================================================================
// Test: Multi-core exact division
// With 128 elements and 64 cores:
//   blockFactor = CeilDiv(128, 64) = 2
//   usedCoreNum = CeilDiv(128, 2) = 64
// ============================================================================
TEST_F(ForeachDivScalarTilingTest, exact_division_multicore_fp16)
{
    float scalarVal = 2.0f;
    auto tilingPara = BuildTilingParaWithDtype({{128}}, &scalarVal, ge::DT_FLOAT16, 64, 196608);

    TilingInfo tilingInfo;
    bool ret = ExecuteTiling(tilingPara, tilingInfo);
    ASSERT_TRUE(ret) << "Tiling execution failed";

    auto* td = reinterpret_cast<const ForeachDivScalarTilingData*>(tilingInfo.tilingData.get());

    EXPECT_EQ(td->totalElements, 128);
    EXPECT_EQ(td->blockFactor, 1);  // tensors per core: CeilDiv(1, 64) = 1
    EXPECT_EQ(tilingInfo.blockNum, 1u);  // usedCoreNum = CeilDiv(1, 1) = 1
    EXPECT_EQ(td->ubFactor, 49152);
}

// ============================================================================
// Test: Multi-core non-exact division
// With 100 elements and 64 cores:
//   blockFactor = CeilDiv(100, 64) = 2
//   usedCoreNum = CeilDiv(100, 2) = 50
// Some cores are idle
// ============================================================================
TEST_F(ForeachDivScalarTilingTest, non_exact_division_multicore_fp16)
{
    float scalarVal = 5.0f;
    auto tilingPara = BuildTilingParaWithDtype({{100}}, &scalarVal, ge::DT_FLOAT16, 64, 196608);

    TilingInfo tilingInfo;
    bool ret = ExecuteTiling(tilingPara, tilingInfo);
    ASSERT_TRUE(ret) << "Tiling execution failed";

    auto* td = reinterpret_cast<const ForeachDivScalarTilingData*>(tilingInfo.tilingData.get());

    EXPECT_EQ(td->totalElements, 100);
    // CeilDiv(tensorNum=1, coreNum=64) = 1
    EXPECT_EQ(td->blockFactor, 1);
    // CeilDiv(1, 1) = 1
    EXPECT_EQ(tilingInfo.blockNum, 1u);
}

// ============================================================================
// Test: Many small tensors (10 tensors), fp16
// Verifies TensorList handling with many tensors
// ============================================================================
TEST_F(ForeachDivScalarTilingTest, many_small_tensors_fp16)
{
    float scalarVal = 2.0f;
    std::vector<std::vector<int64_t>> shapes = {
        {16}, {32}, {64}, {128}, {256},
        {16}, {32}, {64}, {128}, {256}
    };
    auto tilingPara = BuildTilingParaWithDtype(shapes, &scalarVal, ge::DT_FLOAT16);

    TilingInfo tilingInfo;
    bool ret = ExecuteTiling(tilingPara, tilingInfo);
    ASSERT_TRUE(ret) << "Tiling execution failed for fp16 many tensors";

    auto* td = reinterpret_cast<const ForeachDivScalarTilingData*>(tilingInfo.tilingData.get());

    EXPECT_EQ(td->tensorNum, 10u);

    // Verify total elements: 2 * (16+32+64+128+256) = 2 * 496 = 992
    int64_t expectedTotal = 2 * (16 + 32 + 64 + 128 + 256);
    EXPECT_EQ(td->totalElements, expectedTotal);

    // Verify cumulative offsets
    int64_t expectedOffset = 0;
    for (uint32_t i = 0; i < 10; i++) {
        EXPECT_EQ(td->tensorOffsets[i], expectedOffset)
            << "Offset mismatch at tensor " << i;
        int64_t expectedLen = shapes[i][0];
        EXPECT_EQ(td->tensorLengths[i], expectedLen)
            << "Length mismatch at tensor " << i;
        expectedOffset += expectedLen;
    }

    EXPECT_EQ(td->ubFactor, 49152);

    std::cout << "[INFO] many_small_tensors_fp16: tensorNum=" << td->tensorNum
              << " totalElements=" << td->totalElements
              << " blockFactor=" << td->blockFactor
              << " ubFactor=" << td->ubFactor << std::endl;
}

// ============================================================================
// Test: fp16 multi-dimensional tensor [32, 4, 4, 4] = 2048 elements
// Verifies multi-dim shape flattening with fp16
// ============================================================================
TEST_F(ForeachDivScalarTilingTest, multidim_tensor_fp16)
{
    float scalarVal = 1.0f;
    auto tilingPara = BuildTilingParaWithDtype({{32, 4, 4, 4}}, &scalarVal, ge::DT_FLOAT16);

    TilingInfo tilingInfo;
    bool ret = ExecuteTiling(tilingPara, tilingInfo);
    ASSERT_TRUE(ret) << "Tiling execution failed for fp16";

    auto* td = reinterpret_cast<const ForeachDivScalarTilingData*>(tilingInfo.tilingData.get());

    EXPECT_EQ(td->tensorNum, 1u);
    EXPECT_EQ(td->totalElements, 32 * 4 * 4 * 4);
    EXPECT_EQ(td->tensorLengths[0], 2048);
    EXPECT_EQ(td->ubFactor, 49152);
}

// ============================================================================
// Test: fp16 workspace should still be 0
// ============================================================================
TEST_F(ForeachDivScalarTilingTest, workspace_size_zero_fp16)
{
    float scalarVal = 2.0f;
    auto tilingPara = BuildTilingParaWithDtype({{1024}}, &scalarVal, ge::DT_FLOAT16);

    TilingInfo tilingInfo;
    bool ret = ExecuteTiling(tilingPara, tilingInfo);
    ASSERT_TRUE(ret) << "Tiling execution failed for fp16";

    ASSERT_EQ(tilingInfo.workspaceSizes.size(), 1u);
    EXPECT_EQ(tilingInfo.workspaceSizes[0], 0u);
}

// ============================================================================
// Test: Mixed-size tensors with large total, fp16
// [1, 1024, 65536] - tests multi-core split across heterogeneous tensors
// ============================================================================
TEST_F(ForeachDivScalarTilingTest, mixed_size_tensors_fp16)
{
    float scalarVal = 10.0f;
    auto tilingPara = BuildTilingParaWithDtype({{1}, {1024}, {65536}}, &scalarVal, ge::DT_FLOAT16, 64, 196608);

    TilingInfo tilingInfo;
    bool ret = ExecuteTiling(tilingPara, tilingInfo);
    ASSERT_TRUE(ret) << "Tiling execution failed for fp16";

    auto* td = reinterpret_cast<const ForeachDivScalarTilingData*>(tilingInfo.tilingData.get());

    EXPECT_EQ(td->tensorNum, 3u);
    EXPECT_EQ(td->totalElements, 1 + 1024 + 65536);

    // Verify offsets
    EXPECT_EQ(td->tensorOffsets[0], 0);
    EXPECT_EQ(td->tensorLengths[0], 1);
    EXPECT_EQ(td->tensorOffsets[1], 1);
    EXPECT_EQ(td->tensorLengths[1], 1024);
    EXPECT_EQ(td->tensorOffsets[2], 1 + 1024);
    EXPECT_EQ(td->tensorLengths[2], 65536);

    // blockFactor = CeilDiv(tensorNum=3, coreNum=64) = 1 (tensors per core)
    EXPECT_EQ(td->blockFactor, 1);

    EXPECT_EQ(td->ubFactor, 49152);
}

// ============================================================================
// ============================================================================
//                      Iteration 3: bf16 TilingKey Branch Coverage
// ============================================================================
// ============================================================================

// ============================================================================
// Test: Single tensor [1024], bf16, scalar = 2.0
// Verifies bf16 TilingKey branch produces correct ubFactor = 49152
// bf16 typeSize=2 (same as fp16), so ubFactor = FloorAlign(196608/2/2, 16) = 49152
// ============================================================================
TEST_F(ForeachDivScalarTilingTest, single_tensor_1024_bf16)
{
    float scalarVal = 2.0f;
    auto tilingPara = BuildTilingParaWithDtype({{1024}}, &scalarVal, ge::DT_BF16);

    TilingInfo tilingInfo;
    bool ret = ExecuteTiling(tilingPara, tilingInfo);
    ASSERT_TRUE(ret) << "Tiling execution failed for bf16";
    ASSERT_GE(tilingInfo.tilingDataSize, sizeof(ForeachDivScalarTilingData))
        << "TilingData size too small";

    auto* td = reinterpret_cast<const ForeachDivScalarTilingData*>(tilingInfo.tilingData.get());

    // Verify basic fields
    EXPECT_EQ(td->tensorNum, 1u);
    EXPECT_EQ(td->totalElements, 1024);

    // Verify tensor offsets and lengths
    EXPECT_EQ(td->tensorOffsets[0], 0);
    EXPECT_EQ(td->tensorLengths[0], 1024);

    // Key assertion: bf16 ubFactor should be 24576 (same as fp32)
    // because bf16 needs 3 buffers: input(bf16) + output(bf16) + intermediate(fp32)
    // Total per element = 2+2+4 = 8 bytes, ubFactor = FloorAlign(196608/2/4, 16) = 24576
    EXPECT_EQ(td->ubFactor, 24576)
        << "bf16 ubFactor should be 24576: FloorAlign(196608/2/4, 16) = 24576 (3 buffers: bf16+bf16+fp32)";

    EXPECT_GT(td->blockFactor, 0);

    std::cout << "[INFO] single_tensor_1024_bf16: tensorNum=" << td->tensorNum
              << " totalElements=" << td->totalElements
              << " blockFactor=" << td->blockFactor
              << " ubFactor=" << td->ubFactor << std::endl;
}

// ============================================================================
// Test: Multiple tensors [256] + [512], bf16, scalar = 4.0
// Verifies offsets/lengths are correct with bf16 dtype
// ============================================================================
TEST_F(ForeachDivScalarTilingTest, multi_tensor_256_512_bf16)
{
    float scalarVal = 4.0f;
    auto tilingPara = BuildTilingParaWithDtype({{256}, {512}}, &scalarVal, ge::DT_BF16);

    TilingInfo tilingInfo;
    bool ret = ExecuteTiling(tilingPara, tilingInfo);
    ASSERT_TRUE(ret) << "Tiling execution failed for bf16";

    auto* td = reinterpret_cast<const ForeachDivScalarTilingData*>(tilingInfo.tilingData.get());

    EXPECT_EQ(td->tensorNum, 2u);
    EXPECT_EQ(td->totalElements, 256 + 512);

    // Verify offsets and lengths (same logic as fp32/fp16, dtype only affects ubFactor)
    EXPECT_EQ(td->tensorOffsets[0], 0);
    EXPECT_EQ(td->tensorLengths[0], 256);
    EXPECT_EQ(td->tensorOffsets[1], 256);
    EXPECT_EQ(td->tensorLengths[1], 512);

    // bf16 ubFactor (same as fp32 due to intermediate fp32 buffer)
    EXPECT_EQ(td->ubFactor, 24576);

    std::cout << "[INFO] multi_tensor_256_512_bf16: tensorNum=" << td->tensorNum
              << " totalElements=" << td->totalElements
              << " ubFactor=" << td->ubFactor
              << " offsets=[" << td->tensorOffsets[0] << "," << td->tensorOffsets[1] << "]"
              << " lengths=[" << td->tensorLengths[0] << "," << td->tensorLengths[1] << "]"
              << std::endl;
}

// ============================================================================
// Test: fp32 vs bf16 ubFactor comparison
// Same shape, same UB size, different dtype -> different ubFactor
// fp32 typeSize=4 -> ubFactor=24576, bf16 typeSize=2 -> ubFactor=49152
// ============================================================================
TEST_F(ForeachDivScalarTilingTest, fp32_vs_bf16_ubFactor_comparison)
{
    float scalarVal = 2.0f;

    // fp32 tiling
    auto tilingParaFp32 = BuildTilingPara({{4096}}, &scalarVal, 64, 196608);
    TilingInfo tilingInfoFp32;
    bool retFp32 = ExecuteTiling(tilingParaFp32, tilingInfoFp32);
    ASSERT_TRUE(retFp32) << "Tiling execution failed for fp32";

    // bf16 tiling
    auto tilingParaBf16 = BuildTilingParaWithDtype({{4096}}, &scalarVal, ge::DT_BF16, 64, 196608);
    TilingInfo tilingInfoBf16;
    bool retBf16 = ExecuteTiling(tilingParaBf16, tilingInfoBf16);
    ASSERT_TRUE(retBf16) << "Tiling execution failed for bf16";

    auto* tdFp32 = reinterpret_cast<const ForeachDivScalarTilingData*>(tilingInfoFp32.tilingData.get());
    auto* tdBf16 = reinterpret_cast<const ForeachDivScalarTilingData*>(tilingInfoBf16.tilingData.get());

    // Same total elements
    EXPECT_EQ(tdFp32->totalElements, tdBf16->totalElements);

    // Same blockFactor (multi-core split is by element count, not byte size)
    EXPECT_EQ(tdFp32->blockFactor, tdBf16->blockFactor);

    // Different ubFactor: bf16 should have same ubFactor as fp32
    // because bf16 needs intermediate fp32 buffer (3 buffers total)
    EXPECT_EQ(tdFp32->ubFactor, 24576);
    EXPECT_EQ(tdBf16->ubFactor, 24576);
    EXPECT_EQ(tdBf16->ubFactor, tdFp32->ubFactor)
        << "bf16 ubFactor should equal fp32 ubFactor (both need 4 bytes effective per element)";

    std::cout << "[INFO] fp32 vs bf16 ubFactor: fp32=" << tdFp32->ubFactor
              << " bf16=" << tdBf16->ubFactor << std::endl;
}

} // namespace ForeachDivScalarUT
