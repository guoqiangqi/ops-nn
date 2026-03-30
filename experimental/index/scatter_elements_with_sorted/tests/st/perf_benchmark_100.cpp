/**
 * @file perf_benchmark_100.cpp
 * @brief Comprehensive performance benchmark: 100 test cases comparing
 *        CANN built-in aclnnScatter vs custom aclnnScatterElementsWithSorted
 *
 * Test case groups:
 *   A (1-20): Small shapes (total elements < 1000)
 *   B (1-20): Medium shapes (total elements 1000~50000)
 *   C (1-20): Large shapes (total elements > 50000)
 *   D (1-20): Multi-core scenarios (large outerSize)
 *   E (1-20): Special scenarios (density, axis=0, int64 indices, mixed)
 *
 * Outputs:
 *   - perf_cases.csv:   Test case configuration
 *   - perf_results.csv: Performance results (with bandwidth utilization)
 *   - stdout:           Summary report
 *
 * Methodology:
 *   - Warmup: 3 iterations, Measurement: 10 iterations, average reported
 *   - aclrtSynchronizeStream after each kernel call
 *   - chrono::high_resolution_clock for timing
 *   - aclnnScatter only supports reduction 0(none) and 1(add); others skipped for v2
 *   - NPU Sort (aclnnSort only, no Gather) for fair comparison
 *   - Bandwidth utilization: data_bytes / (time_us * 1e-6 * peak_bw)
 *     Ascend910B HBM peak bandwidth ~ 1 TB/s
 */

#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <cstdint>
#include <cstring>
#include <algorithm>
#include <numeric>
#include <random>
#include <chrono>
#include <cmath>
#include <cassert>
#include <sstream>
#include <iomanip>
#include <functional>

#include "acl/acl.h"
#include "aclnnop/aclnn_scatter.h"
#include "aclnnop/aclnn_sort.h"
#include "aclnn_scatter_elements_with_sorted.h"

// Ascend910B HBM peak bandwidth in bytes/second (approximately 1 TB/s)
static constexpr double PEAK_BW_BYTES_PER_SEC = 1.0e12;

#define LOG_PRINT(fmt, ...) printf(fmt "\n", ##__VA_ARGS__)
#define CHECK_RET(cond, msg) \
    do { if (!(cond)) { LOG_PRINT("ERROR: %s", msg); return -1; } } while(0)
#define CHECK_ACL(call, msg) \
    do { auto _ret = (call); if (_ret != ACL_SUCCESS) { \
        LOG_PRINT("ERROR: %s failed with %d, msg: %s", msg, _ret, \
                  aclGetRecentErrMsg() ? aclGetRecentErrMsg() : "null"); return -1; } } while(0)

// ============================================================================
// Data type utilities
// ============================================================================

struct DTypeInfo {
    aclDataType aclType;
    const char* name;
    size_t byteSize;
};

static const DTypeInfo DTYPE_FLOAT32 = {ACL_FLOAT, "float32", 4};
static const DTypeInfo DTYPE_FLOAT16 = {ACL_FLOAT16, "float16", 2};
static const DTypeInfo DTYPE_BF16    = {ACL_BF16, "bfloat16", 2};
static const DTypeInfo DTYPE_INT32   = {ACL_INT32, "int32", 4};
static const DTypeInfo DTYPE_INT16   = {ACL_INT16, "int16", 2};
static const DTypeInfo DTYPE_INT8    = {ACL_INT8, "int8", 1};

// ============================================================================
// Test case configuration
// ============================================================================

struct BenchCase {
    std::string id;          // e.g. "A1", "B15"
    std::string group;       // e.g. "Small", "Medium"
    std::vector<int64_t> dataShape;
    std::vector<int64_t> idxShape;
    int64_t axis;
    DTypeInfo dtype;
    DTypeInfo idxType;
    int64_t reduction;       // 0=none, 1=add, 2=mul, 3=min, 4=max
    std::string reductionName;
    double idxDensity;       // indices elements along axis / data dim along axis
};

static std::string ShapeToStr(const std::vector<int64_t>& s) {
    std::string r = "[";
    for (size_t i = 0; i < s.size(); i++) {
        if (i > 0) r += ",";
        r += std::to_string(s[i]);
    }
    r += "]";
    return r;
}

static int64_t ShapeSize(const std::vector<int64_t>& shape) {
    int64_t s = 1;
    for (auto d : shape) s *= d;
    return s;
}

static std::vector<int64_t> ComputeStrides(const std::vector<int64_t>& shape) {
    std::vector<int64_t> strides(shape.size(), 1);
    for (int i = (int)shape.size() - 2; i >= 0; i--)
        strides[i] = shape[i + 1] * strides[i + 1];
    return strides;
}

// Helper to compute indices shape from data shape with a density factor along axis
static std::vector<int64_t> MakeIdxShape(const std::vector<int64_t>& dataShape, int64_t axis, double density) {
    std::vector<int64_t> idxShape = dataShape;
    int64_t normalAxis = axis < 0 ? axis + (int64_t)dataShape.size() : axis;
    int64_t idxAlongAxis = std::max((int64_t)1, (int64_t)(dataShape[normalAxis] * density));
    idxShape[normalAxis] = idxAlongAxis;
    return idxShape;
}

// ============================================================================
// Define 100 test cases
// ============================================================================

static std::vector<BenchCase> BuildTestCases() {
    std::vector<BenchCase> cases;
    cases.reserve(100);

    auto addCase = [&](const std::string& id, const std::string& group,
                       std::vector<int64_t> dataShape, std::vector<int64_t> idxShape,
                       int64_t axis, DTypeInfo dtype, DTypeInfo idxType,
                       int64_t reduction, const std::string& redName, double density) {
        cases.push_back({id, group, dataShape, idxShape, axis, dtype, idxType, reduction, redName, density});
    };

    // ========================================================================
    // Group A: Small shapes (total elements < 1000) - 20 cases
    // ========================================================================

    // A1-A5: 1D shape, different sizes, axis=0, float32, add
    addCase("A1",  "Small", {100},  {50},   0, DTYPE_FLOAT32, DTYPE_INT32, 1, "add", 0.5);
    addCase("A2",  "Small", {200},  {100},  0, DTYPE_FLOAT32, DTYPE_INT32, 1, "add", 0.5);
    addCase("A3",  "Small", {500},  {250},  0, DTYPE_FLOAT32, DTYPE_INT32, 1, "add", 0.5);
    addCase("A4",  "Small", {800},  {400},  0, DTYPE_FLOAT32, DTYPE_INT32, 1, "add", 0.5);
    addCase("A5",  "Small", {1000}, {500},  0, DTYPE_FLOAT32, DTYPE_INT32, 1, "add", 0.5);

    // A6-A10: 2D shape, different ratios, axis=1, float32, add
    addCase("A6",  "Small", {4, 8},   {4, 4},   1, DTYPE_FLOAT32, DTYPE_INT32, 1, "add", 0.5);
    addCase("A7",  "Small", {8, 16},  {8, 8},   1, DTYPE_FLOAT32, DTYPE_INT32, 1, "add", 0.5);
    addCase("A8",  "Small", {16, 32}, {16, 16}, 1, DTYPE_FLOAT32, DTYPE_INT32, 1, "add", 0.5);
    addCase("A9",  "Small", {10, 50}, {10, 25}, 1, DTYPE_FLOAT32, DTYPE_INT32, 1, "add", 0.5);
    addCase("A10", "Small", {32, 32}, {32, 16}, 1, DTYPE_FLOAT32, DTYPE_INT32, 1, "add", 0.5);

    // A11-A15: Different data types, shape=[16,32], axis=1, add
    addCase("A11", "Small", {16, 32}, {16, 16}, 1, DTYPE_FLOAT16, DTYPE_INT32, 1, "add", 0.5);
    addCase("A12", "Small", {16, 32}, {16, 16}, 1, DTYPE_BF16,    DTYPE_INT32, 1, "add", 0.5);
    addCase("A13", "Small", {16, 32}, {16, 16}, 1, DTYPE_INT32,   DTYPE_INT32, 1, "add", 0.5);
    addCase("A14", "Small", {16, 32}, {16, 16}, 1, DTYPE_INT16,   DTYPE_INT32, 1, "add", 0.5);
    addCase("A15", "Small", {16, 32}, {16, 16}, 1, DTYPE_INT8,    DTYPE_INT32, 1, "add", 0.5);

    // A16-A20: Different reduction modes, different shapes, float32
    addCase("A16", "Small", {8, 16},  {8, 8},   1, DTYPE_FLOAT32, DTYPE_INT32, 0, "none", 0.5);
    addCase("A17", "Small", {16, 16}, {16, 8},  1, DTYPE_FLOAT32, DTYPE_INT32, 1, "add",  0.5);
    addCase("A18", "Small", {8, 32},  {8, 16},  1, DTYPE_FLOAT32, DTYPE_INT32, 0, "none", 0.5);
    addCase("A19", "Small", {4, 64},  {4, 32},  1, DTYPE_FLOAT32, DTYPE_INT32, 1, "add",  0.5);
    addCase("A20", "Small", {32, 16}, {32, 8},  1, DTYPE_FLOAT32, DTYPE_INT32, 0, "none", 0.5);

    // ========================================================================
    // Group B: Medium shapes (total elements 1000~50000) - 20 cases
    // ========================================================================

    // B1-B5: Square-ish shapes, axis=1, float32, add
    addCase("B1",  "Medium", {32, 64},   {32, 32},   1, DTYPE_FLOAT32, DTYPE_INT32, 1, "add", 0.5);
    addCase("B2",  "Medium", {64, 128},  {64, 64},   1, DTYPE_FLOAT32, DTYPE_INT32, 1, "add", 0.5);
    addCase("B3",  "Medium", {100, 100}, {100, 50},  1, DTYPE_FLOAT32, DTYPE_INT32, 1, "add", 0.5);
    addCase("B4",  "Medium", {128, 256}, {128, 128}, 1, DTYPE_FLOAT32, DTYPE_INT32, 1, "add", 0.5);
    addCase("B5",  "Medium", {256, 256}, {256, 128}, 1, DTYPE_FLOAT32, DTYPE_INT32, 1, "add", 0.5);

    // B6-B10: Long-row shapes, axis=1, float32, add
    addCase("B6",  "Medium", {1, 5000},  {1, 2500},  1, DTYPE_FLOAT32, DTYPE_INT32, 1, "add", 0.5);
    addCase("B7",  "Medium", {1, 10000}, {1, 5000},  1, DTYPE_FLOAT32, DTYPE_INT32, 1, "add", 0.5);
    addCase("B8",  "Medium", {2, 5000},  {2, 2500},  1, DTYPE_FLOAT32, DTYPE_INT32, 1, "add", 0.5);
    addCase("B9",  "Medium", {4, 2500},  {4, 1250},  1, DTYPE_FLOAT32, DTYPE_INT32, 1, "add", 0.5);
    addCase("B10", "Medium", {8, 2000},  {8, 1000},  1, DTYPE_FLOAT32, DTYPE_INT32, 1, "add", 0.5);

    // B11-B15: Many-row shapes, axis=1, float32, add
    addCase("B11", "Medium", {100, 100}, {100, 50},  1, DTYPE_FLOAT32, DTYPE_INT32, 1, "add", 0.5);
    addCase("B12", "Medium", {200, 50},  {200, 25},  1, DTYPE_FLOAT32, DTYPE_INT32, 1, "add", 0.5);
    addCase("B13", "Medium", {500, 20},  {500, 10},  1, DTYPE_FLOAT32, DTYPE_INT32, 1, "add", 0.5);
    addCase("B14", "Medium", {1000, 10}, {1000, 5},  1, DTYPE_FLOAT32, DTYPE_INT32, 1, "add", 0.5);
    addCase("B15", "Medium", {50, 200},  {50, 100},  1, DTYPE_FLOAT32, DTYPE_INT32, 1, "add", 0.5);

    // B16-B20: Different data types, medium shape, add
    addCase("B16", "Medium", {64, 128},  {64, 64},   1, DTYPE_FLOAT16, DTYPE_INT32, 1, "add", 0.5);
    addCase("B17", "Medium", {64, 128},  {64, 64},   1, DTYPE_BF16,    DTYPE_INT32, 1, "add", 0.5);
    addCase("B18", "Medium", {64, 128},  {64, 64},   1, DTYPE_INT32,   DTYPE_INT32, 1, "add", 0.5);
    addCase("B19", "Medium", {64, 128},  {64, 64},   1, DTYPE_INT16,   DTYPE_INT32, 1, "add", 0.5);
    addCase("B20", "Medium", {64, 128},  {64, 64},   1, DTYPE_INT8,    DTYPE_INT32, 1, "add", 0.5);

    // ========================================================================
    // Group C: Large shapes (total elements > 50000) - 20 cases
    // ========================================================================

    // C1-C5: Single-row large shapes, axis=1, float32, add
    addCase("C1",  "Large", {1, 60000},  {1, 30000},  1, DTYPE_FLOAT32, DTYPE_INT32, 1, "add", 0.5);
    addCase("C2",  "Large", {1, 80000},  {1, 40000},  1, DTYPE_FLOAT32, DTYPE_INT32, 1, "add", 0.5);
    addCase("C3",  "Large", {1, 100000}, {1, 50000},  1, DTYPE_FLOAT32, DTYPE_INT32, 1, "add", 0.5);
    addCase("C4",  "Large", {1, 150000}, {1, 75000},  1, DTYPE_FLOAT32, DTYPE_INT32, 1, "add", 0.5);
    addCase("C5",  "Large", {1, 200000}, {1, 100000}, 1, DTYPE_FLOAT32, DTYPE_INT32, 1, "add", 0.5);

    // C6-C10: Multi-row large shapes, axis=1, float32, add
    addCase("C6",  "Large", {16, 5000},  {16, 2500},  1, DTYPE_FLOAT32, DTYPE_INT32, 1, "add", 0.5);
    addCase("C7",  "Large", {32, 4000},  {32, 2000},  1, DTYPE_FLOAT32, DTYPE_INT32, 1, "add", 0.5);
    addCase("C8",  "Large", {64, 2000},  {64, 1000},  1, DTYPE_FLOAT32, DTYPE_INT32, 1, "add", 0.5);
    addCase("C9",  "Large", {128, 1000}, {128, 500},  1, DTYPE_FLOAT32, DTYPE_INT32, 1, "add", 0.5);
    addCase("C10", "Large", {256, 500},  {256, 250},  1, DTYPE_FLOAT32, DTYPE_INT32, 1, "add", 0.5);

    // C11-C15: Large square-ish shapes, axis=1, float32, add
    addCase("C11", "Large", {256, 256},  {256, 128},  1, DTYPE_FLOAT32, DTYPE_INT32, 1, "add", 0.5);
    addCase("C12", "Large", {512, 256},  {512, 128},  1, DTYPE_FLOAT32, DTYPE_INT32, 1, "add", 0.5);
    addCase("C13", "Large", {256, 512},  {256, 256},  1, DTYPE_FLOAT32, DTYPE_INT32, 1, "add", 0.5);
    addCase("C14", "Large", {500, 500},  {500, 250},  1, DTYPE_FLOAT32, DTYPE_INT32, 1, "add", 0.5);
    addCase("C15", "Large", {1024, 128}, {1024, 64},  1, DTYPE_FLOAT32, DTYPE_INT32, 1, "add", 0.5);

    // C16-C20: Different data types, large shapes
    addCase("C16", "Large", {64, 2000},  {64, 1000},  1, DTYPE_FLOAT16, DTYPE_INT32, 1, "add", 0.5);
    addCase("C17", "Large", {64, 2000},  {64, 1000},  1, DTYPE_BF16,    DTYPE_INT32, 1, "add", 0.5);
    addCase("C18", "Large", {64, 2000},  {64, 1000},  1, DTYPE_INT32,   DTYPE_INT32, 1, "add", 0.5);
    addCase("C19", "Large", {128, 1000}, {128, 500},  1, DTYPE_FLOAT32, DTYPE_INT32, 1, "add", 0.5);
    addCase("C20", "Large", {256, 500},  {256, 250},  1, DTYPE_FLOAT32, DTYPE_INT32, 1, "add", 0.5);

    // ========================================================================
    // Group D: Multi-core scenarios (large outerSize) - 20 cases
    // ========================================================================

    // D1-D5: Growing outerSize, axis=1, float32, add
    addCase("D1",  "MultiCore", {32, 256},  {32, 128},  1, DTYPE_FLOAT32, DTYPE_INT32, 1, "add", 0.5);
    addCase("D2",  "MultiCore", {64, 256},  {64, 128},  1, DTYPE_FLOAT32, DTYPE_INT32, 1, "add", 0.5);
    addCase("D3",  "MultiCore", {128, 256}, {128, 128}, 1, DTYPE_FLOAT32, DTYPE_INT32, 1, "add", 0.5);
    addCase("D4",  "MultiCore", {256, 256}, {256, 128}, 1, DTYPE_FLOAT32, DTYPE_INT32, 1, "add", 0.5);
    addCase("D5",  "MultiCore", {512, 256}, {512, 128}, 1, DTYPE_FLOAT32, DTYPE_INT32, 1, "add", 0.5);

    // D6-D10: Growing outerSize + large innerSize, axis=1, float32, add
    addCase("D6",  "MultiCore", {32, 1024}, {32, 512},  1, DTYPE_FLOAT32, DTYPE_INT32, 1, "add", 0.5);
    addCase("D7",  "MultiCore", {64, 512},  {64, 256},  1, DTYPE_FLOAT32, DTYPE_INT32, 1, "add", 0.5);
    addCase("D8",  "MultiCore", {128, 256}, {128, 128}, 1, DTYPE_FLOAT32, DTYPE_INT32, 1, "add", 0.5);
    addCase("D9",  "MultiCore", {256, 128}, {256, 64},  1, DTYPE_FLOAT32, DTYPE_INT32, 1, "add", 0.5);
    addCase("D10", "MultiCore", {512, 64},  {512, 32},  1, DTYPE_FLOAT32, DTYPE_INT32, 1, "add", 0.5);

    // D11-D15: 3D shapes, different axes
    addCase("D11", "MultiCore", {8, 32, 16},  {8, 32, 8},   2, DTYPE_FLOAT32, DTYPE_INT32, 1, "add", 0.5);
    addCase("D12", "MultiCore", {16, 16, 16}, {16, 8, 16},  1, DTYPE_FLOAT32, DTYPE_INT32, 1, "add", 0.5);
    addCase("D13", "MultiCore", {32, 8, 16},  {32, 4, 16},  1, DTYPE_FLOAT32, DTYPE_INT32, 1, "add", 0.5);
    addCase("D14", "MultiCore", {4, 64, 8},   {4, 64, 4},   2, DTYPE_FLOAT32, DTYPE_INT32, 1, "add", 0.5);
    addCase("D15", "MultiCore", {8, 8, 64},   {8, 8, 32},   2, DTYPE_FLOAT32, DTYPE_INT32, 1, "add", 0.5);

    // D16-D20: 4D shapes, different axes
    addCase("D16", "MultiCore", {2, 4, 8, 16},  {2, 4, 8, 8},  3, DTYPE_FLOAT32, DTYPE_INT32, 1, "add", 0.5);
    addCase("D17", "MultiCore", {4, 4, 4, 16},  {4, 4, 4, 8},  3, DTYPE_FLOAT32, DTYPE_INT32, 1, "add", 0.5);
    addCase("D18", "MultiCore", {8, 4, 4, 8},   {8, 4, 2, 8},  2, DTYPE_FLOAT32, DTYPE_INT32, 1, "add", 0.5);
    addCase("D19", "MultiCore", {2, 8, 4, 8},   {2, 8, 2, 8},  2, DTYPE_FLOAT32, DTYPE_INT32, 1, "add", 0.5);
    addCase("D20", "MultiCore", {4, 2, 8, 8},   {4, 2, 8, 4},  3, DTYPE_FLOAT32, DTYPE_INT32, 1, "add", 0.5);

    // ========================================================================
    // Group E: Special scenarios - 20 cases
    // ========================================================================

    // E1-E5: Indices density variation (10%, 25%, 50%, 75%, 100%), shape=[64,256]
    addCase("E1",  "Special", {64, 256}, {64, 26},  1, DTYPE_FLOAT32, DTYPE_INT32, 1, "add", 0.10);
    addCase("E2",  "Special", {64, 256}, {64, 64},  1, DTYPE_FLOAT32, DTYPE_INT32, 1, "add", 0.25);
    addCase("E3",  "Special", {64, 256}, {64, 128}, 1, DTYPE_FLOAT32, DTYPE_INT32, 1, "add", 0.50);
    addCase("E4",  "Special", {64, 256}, {64, 192}, 1, DTYPE_FLOAT32, DTYPE_INT32, 1, "add", 0.75);
    addCase("E5",  "Special", {64, 256}, {64, 256}, 1, DTYPE_FLOAT32, DTYPE_INT32, 1, "add", 1.00);

    // E6-E10: axis=0 scenarios, different shapes
    addCase("E6",  "Special", {64, 128},  {32, 128},  0, DTYPE_FLOAT32, DTYPE_INT32, 1, "add", 0.5);
    addCase("E7",  "Special", {128, 64},  {64, 64},   0, DTYPE_FLOAT32, DTYPE_INT32, 1, "add", 0.5);
    addCase("E8",  "Special", {256, 32},  {128, 32},  0, DTYPE_FLOAT32, DTYPE_INT32, 1, "add", 0.5);
    addCase("E9",  "Special", {512, 16},  {256, 16},  0, DTYPE_FLOAT32, DTYPE_INT32, 1, "add", 0.5);
    addCase("E10", "Special", {1024, 8},  {512, 8},   0, DTYPE_FLOAT32, DTYPE_INT32, 1, "add", 0.5);

    // E11-E15: int64 indices type, different shapes
    addCase("E11", "Special", {64, 256},  {64, 128},  1, DTYPE_FLOAT32, {ACL_INT64, "int64", 8}, 1, "add", 0.5);
    addCase("E12", "Special", {128, 128}, {128, 64},  1, DTYPE_FLOAT32, {ACL_INT64, "int64", 8}, 1, "add", 0.5);
    addCase("E13", "Special", {256, 64},  {256, 32},  1, DTYPE_FLOAT32, {ACL_INT64, "int64", 8}, 1, "add", 0.5);
    addCase("E14", "Special", {32, 512},  {32, 256},  1, DTYPE_FLOAT32, {ACL_INT64, "int64", 8}, 1, "add", 0.5);
    addCase("E15", "Special", {16, 1024}, {16, 512},  1, DTYPE_FLOAT32, {ACL_INT64, "int64", 8}, 1, "add", 0.5);

    // E16-E20: Mixed: different dtype + different reduction + different shape
    addCase("E16", "Special", {32, 128},  {32, 64},   1, DTYPE_FLOAT16, DTYPE_INT32, 0, "none", 0.5);
    addCase("E17", "Special", {64, 64},   {64, 32},   1, DTYPE_BF16,    DTYPE_INT32, 1, "add",  0.5);
    addCase("E18", "Special", {128, 128}, {128, 64},  1, DTYPE_FLOAT32, DTYPE_INT32, 0, "none", 0.5);
    addCase("E19", "Special", {256, 64},  {256, 32},  1, DTYPE_INT32,   DTYPE_INT32, 1, "add",  0.5);
    addCase("E20", "Special", {64, 256},  {64, 128},  1, DTYPE_FLOAT16, DTYPE_INT32, 1, "add",  0.5);

    return cases;
}

// ============================================================================
// Helpers: create/free device tensors
// ============================================================================

static int CreateDeviceTensor(const void* hostData, size_t byteSize,
                              const std::vector<int64_t>& shape, aclDataType dtype,
                              void** devAddr, aclTensor** tensor) {
    auto ret = aclrtMalloc(devAddr, byteSize, ACL_MEM_MALLOC_HUGE_FIRST);
    if (ret != ACL_SUCCESS) return ret;
    ret = aclrtMemcpy(*devAddr, byteSize, hostData, byteSize, ACL_MEMCPY_HOST_TO_DEVICE);
    if (ret != ACL_SUCCESS) return ret;
    auto strides = ComputeStrides(shape);
    *tensor = aclCreateTensor(shape.data(), shape.size(), dtype, strides.data(),
                              0, aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(), *devAddr);
    return ACL_SUCCESS;
}

static void FreeDeviceTensor(void* devAddr, aclTensor* tensor) {
    if (tensor) aclDestroyTensor(tensor);
    if (devAddr) aclrtFree(devAddr);
}

// ============================================================================
// Test data generation (type-generic using byte buffers)
// ============================================================================

struct TestData {
    std::vector<uint8_t> dataHost;          // raw bytes for data tensor
    std::vector<uint8_t> unsortedIdxHost;   // raw bytes for unsorted indices
    std::vector<uint8_t> unsortedUpdHost;   // raw bytes for unsorted updates
    std::vector<uint8_t> sortedIdxHost;     // raw bytes for sorted indices (from NPU sort)
    std::vector<uint8_t> permutationHost;   // raw bytes for permutation (int64, from NPU sort)
    double npuSortTimeUs;                   // NPU sort time (aclnnSort only, no Gather)
};

// Fill a buffer with random float32 values, then convert if needed.
// For simplicity, we generate float32 and memcpy (the NPU will interpret the bit pattern).
// For integer types we generate random integers.
static void FillRandomData(std::vector<uint8_t>& buf, int64_t count, const DTypeInfo& dt, std::mt19937& rng) {
    buf.resize(count * dt.byteSize);
    if (dt.aclType == ACL_FLOAT) {
        auto* p = reinterpret_cast<float*>(buf.data());
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        for (int64_t i = 0; i < count; i++) p[i] = dist(rng);
    } else if (dt.aclType == ACL_FLOAT16) {
        // Fill with uint16_t pattern for float16: use small integer values that are exact in fp16
        auto* p = reinterpret_cast<uint16_t*>(buf.data());
        std::uniform_int_distribution<int> dist(-100, 100);
        for (int64_t i = 0; i < count; i++) {
            // Convert int to float16 bit pattern via float
            float val = (float)dist(rng) * 0.01f;
            // Simple float->fp16: just store float bytes and let NPU handle it
            // Actually, we need proper fp16. Use a simple conversion.
            uint32_t fbits;
            memcpy(&fbits, &val, 4);
            uint16_t sign = (fbits >> 16) & 0x8000;
            int exp = ((fbits >> 23) & 0xFF) - 127 + 15;
            uint16_t mant = (fbits >> 13) & 0x03FF;
            if (exp <= 0) { p[i] = sign; }
            else if (exp >= 31) { p[i] = sign | 0x7C00; }
            else { p[i] = sign | (uint16_t)(exp << 10) | mant; }
        }
    } else if (dt.aclType == ACL_BF16) {
        auto* p = reinterpret_cast<uint16_t*>(buf.data());
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        for (int64_t i = 0; i < count; i++) {
            float val = dist(rng);
            uint32_t fbits;
            memcpy(&fbits, &val, 4);
            p[i] = (uint16_t)(fbits >> 16); // bf16 is upper 16 bits of float32
        }
    } else if (dt.aclType == ACL_INT32) {
        auto* p = reinterpret_cast<int32_t*>(buf.data());
        std::uniform_int_distribution<int32_t> dist(-100, 100);
        for (int64_t i = 0; i < count; i++) p[i] = dist(rng);
    } else if (dt.aclType == ACL_INT16) {
        auto* p = reinterpret_cast<int16_t*>(buf.data());
        std::uniform_int_distribution<int16_t> dist(-100, 100);
        for (int64_t i = 0; i < count; i++) p[i] = dist(rng);
    } else if (dt.aclType == ACL_INT8) {
        auto* p = reinterpret_cast<int8_t*>(buf.data());
        std::uniform_int_distribution<int> dist(-50, 50);
        for (int64_t i = 0; i < count; i++) p[i] = (int8_t)dist(rng);
    }
}

static void FillRandomIndices(std::vector<uint8_t>& buf, int64_t count, int64_t maxVal,
                              const DTypeInfo& idxType, std::mt19937& rng) {
    buf.resize(count * idxType.byteSize);
    if (idxType.aclType == ACL_INT32) {
        auto* p = reinterpret_cast<int32_t*>(buf.data());
        std::uniform_int_distribution<int32_t> dist(0, (int32_t)(maxVal - 1));
        for (int64_t i = 0; i < count; i++) p[i] = dist(rng);
    } else if (idxType.aclType == ACL_INT64) {
        auto* p = reinterpret_cast<int64_t*>(buf.data());
        std::uniform_int_distribution<int64_t> dist(0, maxVal - 1);
        for (int64_t i = 0; i < count; i++) p[i] = dist(rng);
    }
}

// ============================================================================
// NPU Sort: aclnnSort + aclnnGather to sort indices and reorder updates on NPU
// ============================================================================

// Execute an aclnn two-phase op: GetWorkspaceSize + Execute, with workspace.
// Helper to reduce boilerplate for Sort and Gather calls.
static int RunAclnnOp(
    std::function<aclnnStatus(uint64_t*, aclOpExecutor**)> getWsFunc,
    std::function<aclnnStatus(void*, uint64_t, aclOpExecutor*, aclrtStream)> execFunc,
    aclrtStream stream)
{
    uint64_t wsSize = 0;
    aclOpExecutor* exec = nullptr;
    auto r = getWsFunc(&wsSize, &exec);
    if (r != ACL_SUCCESS) {
        LOG_PRINT("  ERROR: GetWorkspaceSize failed: %d, msg: %s", r,
                  aclGetRecentErrMsg() ? aclGetRecentErrMsg() : "null");
        return -1;
    }
    void* ws = nullptr;
    if (wsSize > 0) {
        auto ret = aclrtMalloc(&ws, wsSize, ACL_MEM_MALLOC_HUGE_FIRST);
        if (ret != ACL_SUCCESS) {
            LOG_PRINT("  ERROR: workspace malloc failed: %d", ret);
            return -1;
        }
    }
    r = execFunc(ws, wsSize, exec, stream);
    if (r != ACL_SUCCESS) {
        LOG_PRINT("  ERROR: Execute failed: %d, msg: %s", r,
                  aclGetRecentErrMsg() ? aclGetRecentErrMsg() : "null");
        if (ws) aclrtFree(ws);
        return -1;
    }
    aclrtSynchronizeStream(stream);
    if (ws) aclrtFree(ws);
    return 0;
}

// NPU Sort: aclnnSort to sort indices along axis, returning sorted_indices + permutation.
// No aclnnGather needed -- the kernel uses permutation for indirect addressing.
// Returns sorted_indices (same dtype as input indices) and permutation (int64) via host buffers.
static int NPUSortIndicesAlongAxis(const BenchCase& tc,
                                    const std::vector<uint8_t>& unsortedIdx,
                                    std::vector<uint8_t>& sortedIdx,
                                    std::vector<uint8_t>& permutation,
                                    double& npuSortTimeUs,
                                    aclrtStream stream,
                                    int warmup) {
    int64_t rank = (int64_t)tc.idxShape.size();
    int64_t axis = tc.axis < 0 ? tc.axis + rank : tc.axis;
    int64_t idxCount = ShapeSize(tc.idxShape);
    size_t idxBytes = idxCount * tc.idxType.byteSize;
    size_t permBytes = idxCount * 8; // int64

    // --- Allocate device memory for Sort inputs/outputs ---
    void *idxDev = nullptr, *sortedValDev = nullptr, *sortPermDev = nullptr;
    aclTensor *idxT = nullptr, *sortedValT = nullptr, *sortPermT = nullptr;

    auto strides = ComputeStrides(tc.idxShape);

    // Input indices on device
    auto ret = aclrtMalloc(&idxDev, idxBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    if (ret != ACL_SUCCESS) return -1;
    aclrtMemcpy(idxDev, idxBytes, unsortedIdx.data(), idxBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    idxT = aclCreateTensor(tc.idxShape.data(), tc.idxShape.size(), tc.idxType.aclType,
                           strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                           tc.idxShape.data(), tc.idxShape.size(), idxDev);

    // Output: sorted values (same type as indices)
    ret = aclrtMalloc(&sortedValDev, idxBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    if (ret != ACL_SUCCESS) goto cleanup;
    sortedValT = aclCreateTensor(tc.idxShape.data(), tc.idxShape.size(), tc.idxType.aclType,
                                 strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                                 tc.idxShape.data(), tc.idxShape.size(), sortedValDev);

    // Output: sort permutation indices (INT64)
    {
        ret = aclrtMalloc(&sortPermDev, permBytes, ACL_MEM_MALLOC_HUGE_FIRST);
        if (ret != ACL_SUCCESS) goto cleanup;
        sortPermT = aclCreateTensor(tc.idxShape.data(), tc.idxShape.size(), ACL_INT64,
                                    strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                                    tc.idxShape.data(), tc.idxShape.size(), sortPermDev);
    }

    // --- Warmup (Sort only) ---
    for (int w = 0; w < warmup; w++) {
        RunAclnnOp(
            [&](uint64_t* ws, aclOpExecutor** ex) {
                return aclnnSortGetWorkspaceSize(idxT, true, axis, false, sortedValT, sortPermT, ws, ex);
            },
            [](void* ws, uint64_t wsz, aclOpExecutor* ex, aclrtStream s) {
                return aclnnSort(ws, wsz, ex, s);
            },
            stream);
    }

    // --- Timed execution: Sort only (no Gather) ---
    {
        const int SORT_ITERS = 10;
        std::vector<double> times(SORT_ITERS);
        for (int i = 0; i < SORT_ITERS; i++) {
            // Re-upload unsorted indices each iteration
            aclrtMemcpy(idxDev, idxBytes, unsortedIdx.data(), idxBytes, ACL_MEMCPY_HOST_TO_DEVICE);
            aclrtSynchronizeStream(stream);

            auto t0 = std::chrono::high_resolution_clock::now();

            // aclnnSort only
            {
                uint64_t wsSize = 0;
                aclOpExecutor* exec = nullptr;
                aclnnSortGetWorkspaceSize(idxT, true, axis, false, sortedValT, sortPermT, &wsSize, &exec);
                void* ws = nullptr;
                if (wsSize > 0) aclrtMalloc(&ws, wsSize, ACL_MEM_MALLOC_HUGE_FIRST);
                aclnnSort(ws, wsSize, exec, stream);
                aclrtSynchronizeStream(stream);
                if (ws) aclrtFree(ws);
            }

            auto t1 = std::chrono::high_resolution_clock::now();
            times[i] = std::chrono::duration<double, std::micro>(t1 - t0).count();
        }
        double sum = 0;
        for (auto t : times) sum += t;
        npuSortTimeUs = sum / SORT_ITERS;
    }

    // --- Copy results back to host ---
    sortedIdx.resize(idxBytes);
    permutation.resize(permBytes);
    aclrtMemcpy(sortedIdx.data(), idxBytes, sortedValDev, idxBytes, ACL_MEMCPY_DEVICE_TO_HOST);
    aclrtMemcpy(permutation.data(), permBytes, sortPermDev, permBytes, ACL_MEMCPY_DEVICE_TO_HOST);

cleanup:
    FreeDeviceTensor(idxDev, idxT);
    FreeDeviceTensor(sortedValDev, sortedValT);
    FreeDeviceTensor(sortPermDev, sortPermT);

    return 0;
}

static TestData GenerateTestData(const BenchCase& tc, std::mt19937& rng) {
    TestData td;
    int64_t dataCount = ShapeSize(tc.dataShape);
    int64_t idxCount = ShapeSize(tc.idxShape);
    int64_t rank = (int64_t)tc.dataShape.size();
    int64_t axis = tc.axis < 0 ? tc.axis + rank : tc.axis;
    int64_t axisDataSize = tc.dataShape[axis];

    FillRandomData(td.dataHost, dataCount, tc.dtype, rng);
    FillRandomIndices(td.unsortedIdxHost, idxCount, axisDataSize, tc.idxType, rng);
    FillRandomData(td.unsortedUpdHost, idxCount, tc.dtype, rng);

    // NPU sort will be performed later (needs stream); initialize placeholders
    td.npuSortTimeUs = 0;
    return td;
}

// ============================================================================
// Benchmark: aclnnScatter (built-in)
// ============================================================================

static int BenchmarkScatter(const BenchCase& tc, const TestData& td,
                            aclrtStream stream, int warmup, int iters,
                            double& avgTimeUs) {
    int64_t dataCount = ShapeSize(tc.dataShape);
    int64_t idxCount = ShapeSize(tc.idxShape);
    size_t dataBytes = dataCount * tc.dtype.byteSize;
    size_t idxBytes = idxCount * tc.idxType.byteSize;
    size_t updBytes = idxCount * tc.dtype.byteSize;

    void *selfDev = nullptr, *idxDev = nullptr, *srcDev = nullptr, *outDev = nullptr;
    aclTensor *selfT = nullptr, *idxT = nullptr, *srcT = nullptr, *outT = nullptr;

    // aclnnScatter uses unsorted data
    auto ret = CreateDeviceTensor(td.dataHost.data(), dataBytes, tc.dataShape, tc.dtype.aclType,
                                  &selfDev, &selfT);
    if (ret != ACL_SUCCESS) return -1;
    ret = CreateDeviceTensor(td.unsortedIdxHost.data(), idxBytes, tc.idxShape, tc.idxType.aclType,
                             &idxDev, &idxT);
    if (ret != ACL_SUCCESS) { FreeDeviceTensor(selfDev, selfT); return -1; }
    ret = CreateDeviceTensor(td.unsortedUpdHost.data(), updBytes, tc.idxShape, tc.dtype.aclType,
                             &srcDev, &srcT);
    if (ret != ACL_SUCCESS) { FreeDeviceTensor(selfDev, selfT); FreeDeviceTensor(idxDev, idxT); return -1; }

    std::vector<uint8_t> outHost(dataBytes);
    memcpy(outHost.data(), td.dataHost.data(), dataBytes);
    ret = CreateDeviceTensor(outHost.data(), dataBytes, tc.dataShape, tc.dtype.aclType,
                             &outDev, &outT);
    if (ret != ACL_SUCCESS) {
        FreeDeviceTensor(selfDev, selfT); FreeDeviceTensor(idxDev, idxT); FreeDeviceTensor(srcDev, srcT);
        return -1;
    }

    // Warmup
    for (int w = 0; w < warmup; w++) {
        aclrtMemcpy(outDev, dataBytes, td.dataHost.data(), dataBytes, ACL_MEMCPY_HOST_TO_DEVICE);
        uint64_t wsSize = 0;
        aclOpExecutor* exec = nullptr;
        auto r = aclnnScatterGetWorkspaceSize(selfT, tc.axis, idxT, srcT, tc.reduction, outT,
                                              &wsSize, &exec);
        if (r != ACL_SUCCESS) {
            FreeDeviceTensor(selfDev, selfT); FreeDeviceTensor(idxDev, idxT);
            FreeDeviceTensor(srcDev, srcT); FreeDeviceTensor(outDev, outT);
            return -1;
        }
        void* ws = nullptr;
        if (wsSize > 0) aclrtMalloc(&ws, wsSize, ACL_MEM_MALLOC_HUGE_FIRST);
        aclnnScatter(ws, wsSize, exec, stream);
        aclrtSynchronizeStream(stream);
        if (ws) aclrtFree(ws);
    }

    // Measurement
    std::vector<double> times(iters);
    for (int i = 0; i < iters; i++) {
        aclrtMemcpy(outDev, dataBytes, td.dataHost.data(), dataBytes, ACL_MEMCPY_HOST_TO_DEVICE);
        uint64_t wsSize = 0;
        aclOpExecutor* exec = nullptr;
        aclnnScatterGetWorkspaceSize(selfT, tc.axis, idxT, srcT, tc.reduction, outT, &wsSize, &exec);
        void* ws = nullptr;
        if (wsSize > 0) aclrtMalloc(&ws, wsSize, ACL_MEM_MALLOC_HUGE_FIRST);

        auto t0 = std::chrono::high_resolution_clock::now();
        aclnnScatter(ws, wsSize, exec, stream);
        aclrtSynchronizeStream(stream);
        auto t1 = std::chrono::high_resolution_clock::now();
        times[i] = std::chrono::duration<double, std::micro>(t1 - t0).count();

        if (ws) aclrtFree(ws);
    }

    FreeDeviceTensor(selfDev, selfT); FreeDeviceTensor(idxDev, idxT);
    FreeDeviceTensor(srcDev, srcT); FreeDeviceTensor(outDev, outT);

    double sum = 0;
    for (auto t : times) sum += t;
    avgTimeUs = sum / iters;
    return 0;
}

// ============================================================================
// Benchmark: aclnnScatterElementsWithSorted (custom)
// ============================================================================

static int BenchmarkScatterSorted(const BenchCase& tc, const TestData& td,
                                  aclrtStream stream, int warmup, int iters,
                                  double& avgTimeUs) {
    int64_t dataCount = ShapeSize(tc.dataShape);
    int64_t idxCount = ShapeSize(tc.idxShape);
    size_t dataBytes = dataCount * tc.dtype.byteSize;
    size_t idxBytes = idxCount * tc.idxType.byteSize;
    size_t updBytes = idxCount * tc.dtype.byteSize;
    size_t permBytes = idxCount * 8; // int64

    void *dataDev = nullptr, *idxDev = nullptr, *updDev = nullptr, *permDev = nullptr, *outDev = nullptr;
    aclTensor *dataT = nullptr, *idxT = nullptr, *updT = nullptr, *permT = nullptr, *outT = nullptr;

    auto ret = CreateDeviceTensor(td.dataHost.data(), dataBytes, tc.dataShape, tc.dtype.aclType,
                                  &dataDev, &dataT);
    if (ret != ACL_SUCCESS) return -1;
    ret = CreateDeviceTensor(td.sortedIdxHost.data(), idxBytes, tc.idxShape, tc.idxType.aclType,
                             &idxDev, &idxT);
    if (ret != ACL_SUCCESS) { FreeDeviceTensor(dataDev, dataT); return -1; }
    // Use unsorted updates (kernel will use permutation for indirect addressing)
    ret = CreateDeviceTensor(td.unsortedUpdHost.data(), updBytes, tc.idxShape, tc.dtype.aclType,
                             &updDev, &updT);
    if (ret != ACL_SUCCESS) { FreeDeviceTensor(dataDev, dataT); FreeDeviceTensor(idxDev, idxT); return -1; }
    // Permutation tensor (int64)
    ret = CreateDeviceTensor(td.permutationHost.data(), permBytes, tc.idxShape, ACL_INT64,
                             &permDev, &permT);
    if (ret != ACL_SUCCESS) {
        FreeDeviceTensor(dataDev, dataT); FreeDeviceTensor(idxDev, idxT); FreeDeviceTensor(updDev, updT);
        return -1;
    }

    std::vector<uint8_t> outHost(dataBytes);
    memcpy(outHost.data(), td.dataHost.data(), dataBytes);
    ret = CreateDeviceTensor(outHost.data(), dataBytes, tc.dataShape, tc.dtype.aclType,
                             &outDev, &outT);
    if (ret != ACL_SUCCESS) {
        FreeDeviceTensor(dataDev, dataT); FreeDeviceTensor(idxDev, idxT);
        FreeDeviceTensor(updDev, updT); FreeDeviceTensor(permDev, permT);
        return -1;
    }

    LOG_PRINT("  [DEBUG] Tensors: data=%p idx=%p upd=%p perm=%p out=%p", dataT, idxT, updT, permT, outT);
    LOG_PRINT("  [DEBUG] axis=%ld reduction=%ld", (long)tc.axis, (long)tc.reduction);

    // Warmup
    for (int w = 0; w < warmup; w++) {
        aclrtMemcpy(outDev, dataBytes, td.dataHost.data(), dataBytes, ACL_MEMCPY_HOST_TO_DEVICE);
        uint64_t wsSize = 0;
        aclOpExecutor* exec = nullptr;
        auto r = aclnnScatterElementsWithSortedGetWorkspaceSize(
            dataT, idxT, updT, permT, tc.axis, tc.reduction, outT, &wsSize, &exec);
        if (r != ACL_SUCCESS) {
            LOG_PRINT("  [DEBUG] GetWorkspaceSize failed: ret=%d, msg=%s", r,
                      aclGetRecentErrMsg() ? aclGetRecentErrMsg() : "null");
            FreeDeviceTensor(dataDev, dataT); FreeDeviceTensor(idxDev, idxT);
            FreeDeviceTensor(updDev, updT); FreeDeviceTensor(permDev, permT);
            FreeDeviceTensor(outDev, outT);
            return -1;
        }
        void* ws = nullptr;
        if (wsSize > 0) aclrtMalloc(&ws, wsSize, ACL_MEM_MALLOC_HUGE_FIRST);
        aclnnScatterElementsWithSorted(ws, wsSize, exec, stream);
        aclrtSynchronizeStream(stream);
        if (ws) aclrtFree(ws);
    }

    // Measurement
    std::vector<double> times(iters);
    for (int i = 0; i < iters; i++) {
        aclrtMemcpy(outDev, dataBytes, td.dataHost.data(), dataBytes, ACL_MEMCPY_HOST_TO_DEVICE);
        uint64_t wsSize = 0;
        aclOpExecutor* exec = nullptr;
        aclnnScatterElementsWithSortedGetWorkspaceSize(
            dataT, idxT, updT, permT, tc.axis, tc.reduction, outT, &wsSize, &exec);
        void* ws = nullptr;
        if (wsSize > 0) aclrtMalloc(&ws, wsSize, ACL_MEM_MALLOC_HUGE_FIRST);

        auto t0 = std::chrono::high_resolution_clock::now();
        aclnnScatterElementsWithSorted(ws, wsSize, exec, stream);
        aclrtSynchronizeStream(stream);
        auto t1 = std::chrono::high_resolution_clock::now();
        times[i] = std::chrono::duration<double, std::micro>(t1 - t0).count();

        if (ws) aclrtFree(ws);
    }

    FreeDeviceTensor(dataDev, dataT); FreeDeviceTensor(idxDev, idxT);
    FreeDeviceTensor(updDev, updT); FreeDeviceTensor(permDev, permT);
    FreeDeviceTensor(outDev, outT);

    double sum = 0;
    for (auto t : times) sum += t;
    avgTimeUs = sum / iters;
    return 0;
}

// ============================================================================
// Result structure
// ============================================================================

struct BenchResult {
    std::string id;
    std::string group;
    std::string dataShapeStr;
    std::string idxShapeStr;
    int64_t axis;
    std::string dtypeName;
    std::string idxTypeName;
    std::string reductionName;
    double idxDensity;
    double scatterV2Us;
    double withSortedKernelUs;
    double npuSortUs;           // NPU sort + gather time
    double withSortedTotalUs;   // NPU sort + WithSorted kernel
    bool scatterV2Ok;
    bool withSortedOk;
    bool scatterV2Skipped;      // true if reduction not supported by v2
    // Bandwidth utilization
    int64_t dataBytes;          // theoretical data transfer bytes for scatter kernel
    double v2BwUtil;            // V2 bandwidth utilization %
    double withSortedBwUtil;    // WithSorted kernel bandwidth utilization %
};

// ============================================================================
// CSV output
// ============================================================================

static void WriteCasesCSV(const std::string& path, const std::vector<BenchCase>& cases) {
    std::ofstream f(path);
    f << "ID,Group,DataShape,IdxShape,Axis,DType,IdxType,Reduction,IdxDensity\n";
    for (const auto& c : cases) {
        f << c.id << "," << c.group << ","
          << ShapeToStr(c.dataShape) << "," << ShapeToStr(c.idxShape) << ","
          << c.axis << "," << c.dtype.name << "," << c.idxType.name << ","
          << c.reductionName << ","
          << std::fixed << std::setprecision(2) << c.idxDensity << "\n";
    }
    f.close();
    LOG_PRINT("Written: %s", path.c_str());
}

static void WriteResultsCSV(const std::string& path, const std::vector<BenchResult>& results) {
    std::ofstream f(path);
    f << "ID,Group,DataShape,Axis,DType,IdxType,Reduction,"
      << "ScatterV2_us,WithSorted_kernel_us,NPUSort_us,WithSorted_total_us,"
      << "KernelSpeedup,TotalSpeedup,"
      << "DataBytes,V2_BW_util,WithSorted_BW_util,"
      << "Status\n";
    for (const auto& r : results) {
        f << r.id << "," << r.group << "," << r.dataShapeStr << ","
          << r.axis << "," << r.dtypeName << "," << r.idxTypeName << "," << r.reductionName << ",";
        if (r.scatterV2Skipped) {
            f << "SKIP,";
        } else if (r.scatterV2Ok) {
            f << std::fixed << std::setprecision(1) << r.scatterV2Us << ",";
        } else {
            f << "FAIL,";
        }
        if (r.withSortedOk) {
            f << std::fixed << std::setprecision(1) << r.withSortedKernelUs << ","
              << r.npuSortUs << "," << r.withSortedTotalUs << ",";
        } else {
            f << "FAIL,FAIL,FAIL,";
        }
        // Speedup
        if (!r.scatterV2Skipped && r.scatterV2Ok && r.withSortedOk && r.withSortedKernelUs > 0) {
            f << std::fixed << std::setprecision(2)
              << (r.scatterV2Us / r.withSortedKernelUs) << ","
              << (r.scatterV2Us / r.withSortedTotalUs) << ",";
        } else {
            f << "N/A,N/A,";
        }
        // DataBytes and bandwidth utilization
        f << r.dataBytes << ",";
        if (!r.scatterV2Skipped && r.scatterV2Ok && r.scatterV2Us > 0) {
            f << std::fixed << std::setprecision(2) << r.v2BwUtil << ",";
        } else {
            f << "N/A,";
        }
        if (r.withSortedOk && r.withSortedKernelUs > 0) {
            f << std::fixed << std::setprecision(2) << r.withSortedBwUtil << ",";
        } else {
            f << "N/A,";
        }
        // Status
        if (r.scatterV2Skipped) f << "V2_SKIP";
        else if (r.scatterV2Ok && r.withSortedOk) f << "OK";
        else if (!r.scatterV2Ok && r.withSortedOk) f << "V2_FAIL";
        else if (r.scatterV2Ok && !r.withSortedOk) f << "SORTED_FAIL";
        else f << "BOTH_FAIL";
        f << "\n";
    }
    f.close();
    LOG_PRINT("Written: %s", path.c_str());
}

// ============================================================================
// Main
// ============================================================================

int main(int argc, char** argv) {
    LOG_PRINT("================================================================");
    LOG_PRINT("  Performance Benchmark: 100 Test Cases");
    LOG_PRINT("  aclnnScatter (built-in) vs ScatterElementsWithSorted (custom)");
    LOG_PRINT("================================================================");
    LOG_PRINT("");
    LOG_PRINT("Methodology:");
    LOG_PRINT("  - Warmup: 3 iterations, Measurement: 10 iterations");
    LOG_PRINT("  - Timing: chrono::high_resolution_clock + aclrtSynchronizeStream");
    LOG_PRINT("  - aclnnScatter: unsorted indices (built-in CANN operator)");
    LOG_PRINT("  - WithSorted: pre-sorted indices (custom operator)");
    LOG_PRINT("  - NPU Sort: aclnnSort only (permutation passed to kernel, no Gather)");
    LOG_PRINT("  - Bandwidth utilization: data_bytes / (time * peak_bw), peak_bw=1TB/s");
    LOG_PRINT("  - aclnnScatter only supports reduction=none(0) and add(1)");
    LOG_PRINT("");

    // Parse optional output directory
    std::string outDir = ".";
    if (argc > 1) outDir = argv[1];

    // Initialize ACL
    auto ret = aclInit(nullptr);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("aclInit failed: %d", ret);
        return 1;
    }
    ret = aclrtSetDevice(0);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("aclrtSetDevice failed: %d", ret);
        aclFinalize();
        return 1;
    }
    aclrtStream stream = nullptr;
    ret = aclrtCreateStream(&stream);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("aclrtCreateStream failed: %d", ret);
        aclrtResetDevice(0);
        aclFinalize();
        return 1;
    }

    // Build test cases
    auto cases = BuildTestCases();
    LOG_PRINT("Total test cases: %zu", cases.size());
    LOG_PRINT("");

    const int WARMUP = 3;
    const int ITERS = 10;
    std::mt19937 rng(42);

    std::vector<BenchResult> results;
    results.reserve(cases.size());

    for (size_t ci = 0; ci < cases.size(); ci++) {
        const auto& tc = cases[ci];
        LOG_PRINT("----------------------------------------------------------------");
        LOG_PRINT("[%zu/%zu] %s (%s): data=%s, idx=%s, axis=%ld, dtype=%s, idx_type=%s, reduce=%s, density=%.2f",
                  ci + 1, cases.size(), tc.id.c_str(), tc.group.c_str(),
                  ShapeToStr(tc.dataShape).c_str(), ShapeToStr(tc.idxShape).c_str(),
                  tc.axis, tc.dtype.name, tc.idxType.name, tc.reductionName.c_str(), tc.idxDensity);

        // Generate test data (unsorted only; NPU sort will produce sorted data)
        TestData td = GenerateTestData(tc, rng);

        // Compute theoretical data transfer bytes for scatter kernel:
        // read(data) + read(indices) + read(updates) + write(output)
        int64_t dataCount = ShapeSize(tc.dataShape);
        int64_t idxCount = ShapeSize(tc.idxShape);
        int64_t theoryDataBytes = dataCount * tc.dtype.byteSize   // read data
                                + idxCount * tc.idxType.byteSize  // read indices
                                + idxCount * tc.dtype.byteSize    // read updates
                                + dataCount * tc.dtype.byteSize;  // write output

        BenchResult res;
        res.id = tc.id;
        res.group = tc.group;
        res.dataShapeStr = ShapeToStr(tc.dataShape);
        res.idxShapeStr = ShapeToStr(tc.idxShape);
        res.axis = tc.axis;
        res.dtypeName = tc.dtype.name;
        res.idxTypeName = tc.idxType.name;
        res.reductionName = tc.reductionName;
        res.idxDensity = tc.idxDensity;
        res.npuSortUs = 0;
        res.scatterV2Ok = false;
        res.withSortedOk = false;
        res.scatterV2Skipped = false;
        res.scatterV2Us = 0;
        res.withSortedKernelUs = 0;
        res.withSortedTotalUs = 0;
        res.dataBytes = theoryDataBytes;
        res.v2BwUtil = 0;
        res.withSortedBwUtil = 0;

        // --- NPU Sort: sort indices on NPU, get permutation (no Gather needed) ---
        int sortRet = NPUSortIndicesAlongAxis(tc, td.unsortedIdxHost,
                                               td.sortedIdxHost, td.permutationHost,
                                               td.npuSortTimeUs, stream, WARMUP);
        if (sortRet != 0) {
            LOG_PRINT("  NPU Sort:            FAILED");
            res.withSortedOk = false;
            res.npuSortUs = 0;
        } else {
            res.npuSortUs = td.npuSortTimeUs;
            LOG_PRINT("  NPU Sort time:       %.1f us (aclnnSort only)", td.npuSortTimeUs);
        }

        // aclnnScatter only supports reduction 0 (none) and 1 (add)
        bool v2Supported = (tc.reduction == 0 || tc.reduction == 1);

        if (v2Supported) {
            double scatterTime = 0;
            int scatterRet = BenchmarkScatter(tc, td, stream, WARMUP, ITERS, scatterTime);
            res.scatterV2Ok = (scatterRet == 0);
            res.scatterV2Us = scatterTime;
            if (scatterRet == 0) {
                LOG_PRINT("  aclnnScatter:        avg = %.1f us", scatterTime);
                // Bandwidth utilization
                res.v2BwUtil = (double)theoryDataBytes / (scatterTime * 1e-6 * PEAK_BW_BYTES_PER_SEC) * 100.0;
                LOG_PRINT("  V2 BW utilization:   %.2f%%", res.v2BwUtil);
            } else {
                LOG_PRINT("  aclnnScatter:        FAILED");
            }
        } else {
            res.scatterV2Skipped = true;
            LOG_PRINT("  aclnnScatter:        SKIPPED (reduction=%s not supported)", tc.reductionName.c_str());
        }

        // Benchmark custom operator (only if NPU sort succeeded)
        if (sortRet == 0) {
            double sortedTime = 0;
            int sortedRet = BenchmarkScatterSorted(tc, td, stream, WARMUP, ITERS, sortedTime);
            res.withSortedOk = (sortedRet == 0);
            res.withSortedKernelUs = sortedTime;
            res.withSortedTotalUs = sortedTime + td.npuSortTimeUs;
            if (sortedRet == 0) {
                LOG_PRINT("  WithSorted:          avg = %.1f us (kernel)", sortedTime);
                LOG_PRINT("  WithSorted+Sort:     avg = %.1f us (kernel + NPU sort)", res.withSortedTotalUs);
                // Bandwidth utilization (kernel only)
                res.withSortedBwUtil = (double)theoryDataBytes / (sortedTime * 1e-6 * PEAK_BW_BYTES_PER_SEC) * 100.0;
                LOG_PRINT("  Sorted BW util:      %.2f%%", res.withSortedBwUtil);
            } else {
                LOG_PRINT("  WithSorted:          FAILED");
            }
        }

        // Speedup
        if (v2Supported && res.scatterV2Ok && res.withSortedOk && res.scatterV2Us > 0) {
            double spdK = res.scatterV2Us / res.withSortedKernelUs;
            double spdT = res.scatterV2Us / res.withSortedTotalUs;
            LOG_PRINT("  Speedup (kernel):    %.2fx", spdK);
            LOG_PRINT("  Speedup (total):     %.2fx", spdT);
        }

        results.push_back(res);
    }

    // ========================================================================
    // Write CSV files
    // ========================================================================

    std::string casesPath = outDir + "/perf_cases.csv";
    std::string resultsPath = outDir + "/perf_results.csv";
    WriteCasesCSV(casesPath, cases);
    WriteResultsCSV(resultsPath, results);

    // ========================================================================
    // Print summary report
    // ========================================================================

    LOG_PRINT("");
    LOG_PRINT("================================================================");
    LOG_PRINT("  Summary Report");
    LOG_PRINT("================================================================");
    LOG_PRINT("");

    // Group-level statistics
    std::string groups[] = {"Small", "Medium", "Large", "MultiCore", "Special"};
    for (const auto& grp : groups) {
        int total = 0, bothOk = 0, v2Skip = 0, v2Fail = 0, sortedFail = 0;
        double sumKernelSpeedup = 0, sumTotalSpeedup = 0;
        double maxKernelSpeedup = 0, minKernelSpeedup = 1e9;
        double sumV2Bw = 0, sumSortedBw = 0;
        int bwCount = 0;

        for (const auto& r : results) {
            if (r.group != grp) continue;
            total++;
            if (r.scatterV2Skipped) { v2Skip++; continue; }
            if (!r.scatterV2Ok) { v2Fail++; continue; }
            if (!r.withSortedOk) { sortedFail++; continue; }
            bothOk++;
            double spdK = r.scatterV2Us / r.withSortedKernelUs;
            double spdT = r.scatterV2Us / r.withSortedTotalUs;
            sumKernelSpeedup += spdK;
            sumTotalSpeedup += spdT;
            maxKernelSpeedup = std::max(maxKernelSpeedup, spdK);
            minKernelSpeedup = std::min(minKernelSpeedup, spdK);
            if (r.v2BwUtil > 0 && r.withSortedBwUtil > 0) {
                sumV2Bw += r.v2BwUtil;
                sumSortedBw += r.withSortedBwUtil;
                bwCount++;
            }
        }

        LOG_PRINT("--- %s (total=%d, compared=%d, v2_skip=%d, v2_fail=%d, sorted_fail=%d) ---",
                  grp.c_str(), total, bothOk, v2Skip, v2Fail, sortedFail);
        if (bothOk > 0) {
            LOG_PRINT("  Kernel speedup:  avg=%.2fx  min=%.2fx  max=%.2fx",
                      sumKernelSpeedup / bothOk, minKernelSpeedup, maxKernelSpeedup);
            LOG_PRINT("  Total speedup:   avg=%.2fx",
                      sumTotalSpeedup / bothOk);
        }
        if (bwCount > 0) {
            LOG_PRINT("  Avg BW util:     V2=%.2f%%  WithSorted=%.2f%%",
                      sumV2Bw / bwCount, sumSortedBw / bwCount);
        }
        LOG_PRINT("");
    }

    // Detailed table
    LOG_PRINT("================================================================");
    LOG_PRINT("  Detailed Results Table");
    LOG_PRINT("================================================================");
    LOG_PRINT("");
    LOG_PRINT("%-5s %-10s %-16s %5s %-8s %-6s %10s %10s %10s %10s %8s %8s %7s %7s",
              "ID", "Group", "DataShape", "Axis", "DType", "Reduce",
              "V2(us)", "Kern(us)", "Sort(us)", "Total(us)", "Spd(K)", "Spd(T)",
              "V2BW%", "SoBW%");
    LOG_PRINT("%-5s-%-10s-%-16s-%5s-%-8s-%-6s-%10s-%10s-%10s-%10s-%8s-%8s-%7s-%7s",
              "-----", "----------", "----------------", "-----", "--------", "------",
              "----------", "----------", "----------", "----------", "--------", "--------",
              "-------", "-------");

    for (const auto& r : results) {
        char v2Str[16], kernStr[16], sortStr[16], totStr[16], spdK[12], spdT[12];
        char v2bw[12], sobw[12];

        if (r.scatterV2Skipped) snprintf(v2Str, sizeof(v2Str), "%10s", "SKIP");
        else if (r.scatterV2Ok) snprintf(v2Str, sizeof(v2Str), "%10.1f", r.scatterV2Us);
        else snprintf(v2Str, sizeof(v2Str), "%10s", "FAIL");

        if (r.withSortedOk) {
            snprintf(kernStr, sizeof(kernStr), "%10.1f", r.withSortedKernelUs);
            snprintf(sortStr, sizeof(sortStr), "%10.1f", r.npuSortUs);
            snprintf(totStr, sizeof(totStr), "%10.1f", r.withSortedTotalUs);
        } else {
            snprintf(kernStr, sizeof(kernStr), "%10s", "FAIL");
            snprintf(sortStr, sizeof(sortStr), "%10s", "-");
            snprintf(totStr, sizeof(totStr), "%10s", "FAIL");
        }

        if (!r.scatterV2Skipped && r.scatterV2Ok && r.withSortedOk && r.withSortedKernelUs > 0) {
            snprintf(spdK, sizeof(spdK), "%7.2fx", r.scatterV2Us / r.withSortedKernelUs);
            snprintf(spdT, sizeof(spdT), "%7.2fx", r.scatterV2Us / r.withSortedTotalUs);
        } else {
            snprintf(spdK, sizeof(spdK), "%8s", "-");
            snprintf(spdT, sizeof(spdT), "%8s", "-");
        }

        if (!r.scatterV2Skipped && r.scatterV2Ok && r.v2BwUtil > 0) {
            snprintf(v2bw, sizeof(v2bw), "%6.1f%%", r.v2BwUtil);
        } else {
            snprintf(v2bw, sizeof(v2bw), "%7s", "-");
        }

        if (r.withSortedOk && r.withSortedBwUtil > 0) {
            snprintf(sobw, sizeof(sobw), "%6.1f%%", r.withSortedBwUtil);
        } else {
            snprintf(sobw, sizeof(sobw), "%7s", "-");
        }

        LOG_PRINT("%-5s %-10s %-16s %5ld %-8s %-6s %s %s %s %s %s %s %s %s",
                  r.id.c_str(), r.group.c_str(), r.dataShapeStr.c_str(),
                  r.axis, r.dtypeName.c_str(), r.reductionName.c_str(),
                  v2Str, kernStr, sortStr, totStr, spdK, spdT, v2bw, sobw);
    }

    LOG_PRINT("");
    LOG_PRINT("Notes:");
    LOG_PRINT("  V2(us):    aclnnScatter built-in operator average time");
    LOG_PRINT("  Kern(us):  ScatterElementsWithSorted kernel-only average time");
    LOG_PRINT("  Sort(us):  NPU sorting time (aclnnSort only)");
    LOG_PRINT("  Total(us): Kernel + NPU sort time");
    LOG_PRINT("  Spd(K):    Kernel-only speedup (V2/Kern, higher is better)");
    LOG_PRINT("  Spd(T):    Total speedup including NPU sort (V2/Total, higher is better)");
    LOG_PRINT("  V2BW%%:     aclnnScatter bandwidth utilization (data_bytes / time / 1TB/s)");
    LOG_PRINT("  SoBW%%:     WithSorted kernel bandwidth utilization");
    LOG_PRINT("  SKIP:      aclnnScatter does not support this reduction mode");
    LOG_PRINT("");

    // Overall statistics
    {
        int total = 0, bothOk = 0;
        double sumK = 0, sumT = 0;
        int kernelWins = 0, totalWins = 0;
        for (const auto& r : results) {
            if (r.scatterV2Skipped || !r.scatterV2Ok || !r.withSortedOk) continue;
            total++;
            double sK = r.scatterV2Us / r.withSortedKernelUs;
            double sT = r.scatterV2Us / r.withSortedTotalUs;
            sumK += sK;
            sumT += sT;
            if (sK > 1.0) kernelWins++;
            if (sT > 1.0) totalWins++;
        }
        LOG_PRINT("Overall (cases with both operators successful: %d):", total);
        if (total > 0) {
            LOG_PRINT("  Average kernel speedup: %.2fx", sumK / total);
            LOG_PRINT("  Average total speedup:  %.2fx", sumT / total);
            LOG_PRINT("  Kernel wins (>1x): %d/%d (%.0f%%)", kernelWins, total, 100.0 * kernelWins / total);
            LOG_PRINT("  Total wins (>1x):  %d/%d (%.0f%%)", totalWins, total, 100.0 * totalWins / total);
        }
    }

    LOG_PRINT("");
    LOG_PRINT("CSV output: %s, %s", casesPath.c_str(), resultsPath.c_str());

    // Cleanup
    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();

    LOG_PRINT("");
    LOG_PRINT("Performance benchmark completed successfully.");
    return 0;
}
