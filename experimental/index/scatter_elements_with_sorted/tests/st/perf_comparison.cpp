/**
 * @file perf_comparison.cpp
 * @brief Performance comparison: CANN built-in aclnnScatter vs custom aclnnScatterElementsWithSorted
 *
 * Methodology:
 *   - Both operators receive identical logical data (data, indices, updates)
 *   - aclnnScatter receives unsorted (original) indices/updates
 *   - aclnnScatterElementsWithSorted receives sorted indices/updates
 *   - Sorting time on CPU is measured separately for fairness
 *   - Each case: 3 warmup + 10 measurement iterations, average reported in microseconds
 *   - aclrtSynchronizeStream after each kernel call to ensure completion
 *
 * Test shapes (all float32, axis=1, reduction=add):
 *   1. Small:     data=[8,8],       indices=[8,4]
 *   2. Medium:    data=[64,256],    indices=[64,128]
 *   3. Large-1:   data=[1,80000],   indices=[1,40000]
 *   4. Large-2:   data=[16,5000],   indices=[16,2500]
 *   5. MultiCore: data=[128,1024],  indices=[128,512]
 */

#include <iostream>
#include <vector>
#include <cstdint>
#include <cstring>
#include <algorithm>
#include <numeric>
#include <random>
#include <chrono>
#include <cmath>

#include "acl/acl.h"
#include "aclnnop/aclnn_scatter.h"
#include "aclnn_scatter_elements_with_sorted.h"

#define LOG_PRINT(fmt, ...) printf(fmt "\n", ##__VA_ARGS__)
#define CHECK_RET(cond, msg) \
    do { if (!(cond)) { LOG_PRINT("ERROR: %s", msg); return -1; } } while(0)
#define CHECK_ACL(call, msg) \
    do { auto _ret = (call); if (_ret != ACL_SUCCESS) { \
        LOG_PRINT("ERROR: %s failed with %d, msg: %s", msg, _ret, \
                  aclGetRecentErrMsg() ? aclGetRecentErrMsg() : "null"); return -1; } } while(0)

// ============================================================================
// Helpers
// ============================================================================

int64_t ShapeSize(const std::vector<int64_t>& shape) {
    int64_t s = 1;
    for (auto d : shape) s *= d;
    return s;
}

std::vector<int64_t> ComputeStrides(const std::vector<int64_t>& shape) {
    std::vector<int64_t> strides(shape.size(), 1);
    for (int i = (int)shape.size() - 2; i >= 0; i--)
        strides[i] = shape[i + 1] * strides[i + 1];
    return strides;
}

int CreateDeviceTensor(const void* hostData, size_t byteSize,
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

void FreeDeviceTensor(void* devAddr, aclTensor* tensor) {
    if (tensor) aclDestroyTensor(tensor);
    if (devAddr) aclrtFree(devAddr);
}

// ============================================================================
// Test case definition
// ============================================================================

struct PerfTestCase {
    std::string name;
    std::vector<int64_t> dataShape;
    std::vector<int64_t> indicesShape;
    int64_t axis;
    int64_t reduction; // 0=none, 1=add
};

// ============================================================================
// Generate random test data
// ============================================================================

struct TestData {
    std::vector<float> data;
    std::vector<int32_t> unsortedIndices;
    std::vector<float> unsortedUpdates;
    std::vector<int32_t> sortedIndices;
    std::vector<float> sortedUpdates;
    double sortTimeUs; // CPU sorting time in microseconds
};

TestData GenerateTestData(const PerfTestCase& tc, std::mt19937& rng) {
    TestData td;
    int64_t dataSize = ShapeSize(tc.dataShape);
    int64_t idxSize = ShapeSize(tc.indicesShape);

    int64_t rank = tc.dataShape.size();
    int64_t axis = tc.axis < 0 ? tc.axis + rank : tc.axis;
    int64_t axisDataSize = tc.dataShape[axis];

    // Generate random data
    std::uniform_real_distribution<float> dataDist(-1.0f, 1.0f);
    td.data.resize(dataSize);
    for (auto& v : td.data) v = dataDist(rng);

    // Generate random unsorted indices in [0, axisDataSize)
    std::uniform_int_distribution<int32_t> idxDist(0, (int32_t)(axisDataSize - 1));
    td.unsortedIndices.resize(idxSize);
    for (auto& v : td.unsortedIndices) v = idxDist(rng);

    // Generate random updates
    td.unsortedUpdates.resize(idxSize);
    for (auto& v : td.unsortedUpdates) v = dataDist(rng);

    // Sort indices along axis (keeping updates paired)
    // For axis=1 with shape [outerSize, axisIdxSize], sort each row independently
    int64_t outerSize = 1, innerSize = 1;
    for (int64_t i = 0; i < axis; i++) outerSize *= tc.indicesShape[i];
    int64_t axisIdxSize = tc.indicesShape[axis];
    for (int64_t i = axis + 1; i < rank; i++) innerSize *= tc.indicesShape[i];

    td.sortedIndices = td.unsortedIndices;
    td.sortedUpdates = td.unsortedUpdates;

    auto sortStart = std::chrono::high_resolution_clock::now();

    for (int64_t outer = 0; outer < outerSize; outer++) {
        for (int64_t inner = 0; inner < innerSize; inner++) {
            // Collect (index, position) pairs for this slice
            std::vector<std::pair<int32_t, int64_t>> pairs(axisIdxSize);
            for (int64_t a = 0; a < axisIdxSize; a++) {
                int64_t offset = outer * axisIdxSize * innerSize + a * innerSize + inner;
                pairs[a] = {td.unsortedIndices[offset], a};
            }
            // Stable sort by index value
            std::stable_sort(pairs.begin(), pairs.end(),
                [](const auto& a, const auto& b) { return a.first < b.first; });
            // Write back sorted indices and reordered updates
            for (int64_t a = 0; a < axisIdxSize; a++) {
                int64_t dstOffset = outer * axisIdxSize * innerSize + a * innerSize + inner;
                int64_t srcOffset = outer * axisIdxSize * innerSize + pairs[a].second * innerSize + inner;
                td.sortedIndices[dstOffset] = pairs[a].first;
                td.sortedUpdates[dstOffset] = td.unsortedUpdates[srcOffset];
            }
        }
    }

    auto sortEnd = std::chrono::high_resolution_clock::now();
    td.sortTimeUs = std::chrono::duration<double, std::micro>(sortEnd - sortStart).count();

    return td;
}

// ============================================================================
// Run a single benchmark: aclnnScatter (built-in)
// ============================================================================

int BenchmarkScatter(const PerfTestCase& tc, const TestData& td,
                     aclrtStream stream, int warmup, int iters,
                     double& avgTimeUs) {
    int64_t dataSize = ShapeSize(tc.dataShape);
    int64_t idxSize = ShapeSize(tc.indicesShape);
    size_t dataBytes = dataSize * sizeof(float);
    size_t idxBytes = idxSize * sizeof(int32_t);
    size_t updBytes = idxSize * sizeof(float);

    // Prepare host output (copy of data, for inplace-style operation)
    std::vector<float> outHost(dataSize);

    void *selfDev = nullptr, *idxDev = nullptr, *srcDev = nullptr, *outDev = nullptr;
    aclTensor *selfT = nullptr, *idxT = nullptr, *srcT = nullptr, *outT = nullptr;

    // self = data, src = unsorted updates, index = unsorted indices
    CHECK_ACL(CreateDeviceTensor(td.data.data(), dataBytes, tc.dataShape, ACL_FLOAT,
              &selfDev, &selfT), "aclnnScatter: create self tensor");
    CHECK_ACL(CreateDeviceTensor(td.unsortedIndices.data(), idxBytes, tc.indicesShape, ACL_INT32,
              &idxDev, &idxT), "aclnnScatter: create index tensor");
    CHECK_ACL(CreateDeviceTensor(td.unsortedUpdates.data(), updBytes, tc.indicesShape, ACL_FLOAT,
              &srcDev, &srcT), "aclnnScatter: create src tensor");

    // Output tensor: initialize as copy of data
    memcpy(outHost.data(), td.data.data(), dataBytes);
    CHECK_ACL(CreateDeviceTensor(outHost.data(), dataBytes, tc.dataShape, ACL_FLOAT,
              &outDev, &outT), "aclnnScatter: create out tensor");

    // Warmup
    for (int w = 0; w < warmup; w++) {
        // Re-upload data to output (reset)
        aclrtMemcpy(outDev, dataBytes, td.data.data(), dataBytes, ACL_MEMCPY_HOST_TO_DEVICE);

        uint64_t wsSize = 0;
        aclOpExecutor* exec = nullptr;
        auto ret = aclnnScatterGetWorkspaceSize(selfT, tc.axis, idxT, srcT, tc.reduction, outT,
                                                &wsSize, &exec);
        if (ret != ACL_SUCCESS) {
            LOG_PRINT("  aclnnScatter GetWorkspaceSize failed: %d, msg: %s",
                      ret, aclGetRecentErrMsg() ? aclGetRecentErrMsg() : "null");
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
        // Re-upload data to output (reset)
        aclrtMemcpy(outDev, dataBytes, td.data.data(), dataBytes, ACL_MEMCPY_HOST_TO_DEVICE);

        uint64_t wsSize = 0;
        aclOpExecutor* exec = nullptr;
        aclnnScatterGetWorkspaceSize(selfT, tc.axis, idxT, srcT, tc.reduction, outT,
                                     &wsSize, &exec);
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
// Run a single benchmark: aclnnScatterElementsWithSorted (custom)
// ============================================================================

int BenchmarkScatterSorted(const PerfTestCase& tc, const TestData& td,
                           aclrtStream stream, int warmup, int iters,
                           double& avgTimeUs) {
    int64_t dataSize = ShapeSize(tc.dataShape);
    int64_t idxSize = ShapeSize(tc.indicesShape);
    size_t dataBytes = dataSize * sizeof(float);
    size_t idxBytes = idxSize * sizeof(int32_t);
    size_t updBytes = idxSize * sizeof(float);

    std::vector<float> outHost(dataSize);

    void *dataDev = nullptr, *idxDev = nullptr, *updDev = nullptr, *outDev = nullptr;
    aclTensor *dataT = nullptr, *idxT = nullptr, *updT = nullptr, *outT = nullptr;

    CHECK_ACL(CreateDeviceTensor(td.data.data(), dataBytes, tc.dataShape, ACL_FLOAT,
              &dataDev, &dataT), "ScatterSorted: create data tensor");
    CHECK_ACL(CreateDeviceTensor(td.sortedIndices.data(), idxBytes, tc.indicesShape, ACL_INT32,
              &idxDev, &idxT), "ScatterSorted: create idx tensor");
    CHECK_ACL(CreateDeviceTensor(td.sortedUpdates.data(), updBytes, tc.indicesShape, ACL_FLOAT,
              &updDev, &updT), "ScatterSorted: create upd tensor");

    memcpy(outHost.data(), td.data.data(), dataBytes);
    CHECK_ACL(CreateDeviceTensor(outHost.data(), dataBytes, tc.dataShape, ACL_FLOAT,
              &outDev, &outT), "ScatterSorted: create out tensor");

    // Warmup
    for (int w = 0; w < warmup; w++) {
        aclrtMemcpy(outDev, dataBytes, td.data.data(), dataBytes, ACL_MEMCPY_HOST_TO_DEVICE);

        uint64_t wsSize = 0;
        aclOpExecutor* exec = nullptr;
        auto ret = aclnnScatterElementsWithSortedGetWorkspaceSize(
            dataT, idxT, updT, tc.axis, tc.reduction, outT, &wsSize, &exec);
        if (ret != ACL_SUCCESS) {
            LOG_PRINT("  ScatterSorted GetWorkspaceSize failed: %d, msg: %s",
                      ret, aclGetRecentErrMsg() ? aclGetRecentErrMsg() : "null");
            FreeDeviceTensor(dataDev, dataT); FreeDeviceTensor(idxDev, idxT);
            FreeDeviceTensor(updDev, updT); FreeDeviceTensor(outDev, outT);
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
        aclrtMemcpy(outDev, dataBytes, td.data.data(), dataBytes, ACL_MEMCPY_HOST_TO_DEVICE);

        uint64_t wsSize = 0;
        aclOpExecutor* exec = nullptr;
        aclnnScatterElementsWithSortedGetWorkspaceSize(
            dataT, idxT, updT, tc.axis, tc.reduction, outT, &wsSize, &exec);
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
    FreeDeviceTensor(updDev, updT); FreeDeviceTensor(outDev, outT);

    double sum = 0;
    for (auto t : times) sum += t;
    avgTimeUs = sum / iters;
    return 0;
}

// ============================================================================
// Main
// ============================================================================

int main() {
    LOG_PRINT("================================================================");
    LOG_PRINT("  Performance Comparison: aclnnScatter vs ScatterElementsWithSorted");
    LOG_PRINT("================================================================");
    LOG_PRINT("");
    LOG_PRINT("Methodology:");
    LOG_PRINT("  - Warmup: 3 iterations, Measurement: 10 iterations");
    LOG_PRINT("  - Timing: chrono::high_resolution_clock + aclrtSynchronizeStream");
    LOG_PRINT("  - Both operators process identical logical data");
    LOG_PRINT("  - aclnnScatter: unsorted indices, built-in CANN operator");
    LOG_PRINT("  - ScatterSorted: pre-sorted indices, custom operator");
    LOG_PRINT("  - Sorting time measured separately on CPU");
    LOG_PRINT("");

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

    // Define test cases
    std::vector<PerfTestCase> testCases = {
        {"Small_8x8_idx4",       {8, 8},       {8, 4},      1, 1},
        {"Medium_64x256_idx128", {64, 256},    {64, 128},   1, 1},
        {"Large_1x80000_idx40k", {1, 80000},   {1, 40000},  1, 1},
        {"Large_16x5000_idx2500",{16, 5000},   {16, 2500},  1, 1},
        {"MultiCore_128x1024",   {128, 1024},  {128, 512},  1, 1},
    };

    // Also test reduction=none (0) for the large cases
    testCases.push_back({"Large_1x80000_none",    {1, 80000},  {1, 40000}, 1, 0});
    testCases.push_back({"MultiCore_128x1024_none",{128, 1024}, {128, 512}, 1, 0});

    const int WARMUP = 3;
    const int ITERS = 10;
    std::mt19937 rng(42);

    // Result storage
    struct Result {
        std::string name;
        std::string dataShapeStr;
        std::string idxShapeStr;
        int64_t reduction;
        double scatterTimeUs;
        double sortedTimeUs;
        double cpuSortTimeUs;
        double sortedTotalUs; // sorted kernel + CPU sort
        bool scatterOk;
        bool sortedOk;
    };
    std::vector<Result> results;

    for (const auto& tc : testCases) {
        LOG_PRINT("----------------------------------------------------------------");
        LOG_PRINT("Test: %s", tc.name.c_str());
        LOG_PRINT("  data=%ldx%ld, indices=%ldx%ld, axis=%ld, reduction=%s",
                  tc.dataShape[0], tc.dataShape[1],
                  tc.indicesShape[0], tc.indicesShape[1],
                  tc.axis, tc.reduction == 0 ? "none" : "add");

        // Generate data
        TestData td = GenerateTestData(tc, rng);
        LOG_PRINT("  CPU sort time: %.1f us", td.sortTimeUs);

        Result res;
        res.name = tc.name;
        {
            std::string s;
            for (size_t i = 0; i < tc.dataShape.size(); i++) {
                if (i > 0) s += "x";
                s += std::to_string(tc.dataShape[i]);
            }
            res.dataShapeStr = s;
        }
        {
            std::string s;
            for (size_t i = 0; i < tc.indicesShape.size(); i++) {
                if (i > 0) s += "x";
                s += std::to_string(tc.indicesShape[i]);
            }
            res.idxShapeStr = s;
        }
        res.reduction = tc.reduction;
        res.cpuSortTimeUs = td.sortTimeUs;

        // Benchmark aclnnScatter (built-in)
        double scatterTime = 0;
        int scatterRet = BenchmarkScatter(tc, td, stream, WARMUP, ITERS, scatterTime);
        res.scatterOk = (scatterRet == 0);
        res.scatterTimeUs = scatterTime;
        if (scatterRet == 0) {
            LOG_PRINT("  aclnnScatter:        avg = %.1f us", scatterTime);
        } else {
            LOG_PRINT("  aclnnScatter:        FAILED");
        }

        // Benchmark aclnnScatterElementsWithSorted (custom)
        double sortedTime = 0;
        int sortedRet = BenchmarkScatterSorted(tc, td, stream, WARMUP, ITERS, sortedTime);
        res.sortedOk = (sortedRet == 0);
        res.sortedTimeUs = sortedTime;
        res.sortedTotalUs = sortedTime + td.sortTimeUs;
        if (sortedRet == 0) {
            LOG_PRINT("  ScatterSorted:       avg = %.1f us (kernel only)", sortedTime);
            LOG_PRINT("  ScatterSorted+Sort:  avg = %.1f us (kernel + CPU sort)", res.sortedTotalUs);
        } else {
            LOG_PRINT("  ScatterSorted:       FAILED");
        }

        // Speedup
        if (scatterRet == 0 && sortedRet == 0 && scatterTime > 0) {
            double speedupKernel = scatterTime / sortedTime;
            double speedupTotal = scatterTime / res.sortedTotalUs;
            LOG_PRINT("  Speedup (kernel only):  %.2fx", speedupKernel);
            LOG_PRINT("  Speedup (with sort):    %.2fx", speedupTotal);
        }

        results.push_back(res);
    }

    // Print summary table
    LOG_PRINT("");
    LOG_PRINT("================================================================");
    LOG_PRINT("  Summary Table");
    LOG_PRINT("================================================================");
    LOG_PRINT("");
    LOG_PRINT("%-30s | %-10s | %-10s | %-6s | %12s | %12s | %12s | %12s | %8s | %8s",
              "Test Name", "Data Shape", "Idx Shape", "Reduce",
              "Scatter(us)", "Sorted(us)", "Sort(us)", "Sorted+Sort",
              "Spd(kern)", "Spd(tot)");
    LOG_PRINT("%-30s-+-%-10s-+-%-10s-+-%-6s-+-%12s-+-%12s-+-%12s-+-%12s-+-%8s-+-%8s",
              "------------------------------", "----------", "----------", "------",
              "------------", "------------", "------------", "------------",
              "--------", "--------");

    for (const auto& r : results) {
        char scatterStr[32], sortedStr[32], sortStr[32], totalStr[32], spdK[16], spdT[16];

        if (r.scatterOk)
            snprintf(scatterStr, sizeof(scatterStr), "%12.1f", r.scatterTimeUs);
        else
            snprintf(scatterStr, sizeof(scatterStr), "%12s", "FAIL");

        if (r.sortedOk) {
            snprintf(sortedStr, sizeof(sortedStr), "%12.1f", r.sortedTimeUs);
            snprintf(sortStr, sizeof(sortStr), "%12.1f", r.cpuSortTimeUs);
            snprintf(totalStr, sizeof(totalStr), "%12.1f", r.sortedTotalUs);
        } else {
            snprintf(sortedStr, sizeof(sortedStr), "%12s", "FAIL");
            snprintf(sortStr, sizeof(sortStr), "%12s", "-");
            snprintf(totalStr, sizeof(totalStr), "%12s", "FAIL");
        }

        if (r.scatterOk && r.sortedOk && r.scatterTimeUs > 0) {
            snprintf(spdK, sizeof(spdK), "%7.2fx", r.scatterTimeUs / r.sortedTimeUs);
            snprintf(spdT, sizeof(spdT), "%7.2fx", r.scatterTimeUs / r.sortedTotalUs);
        } else {
            snprintf(spdK, sizeof(spdK), "%8s", "-");
            snprintf(spdT, sizeof(spdT), "%8s", "-");
        }

        LOG_PRINT("%-30s | %-10s | %-10s | %-6s | %s | %s | %s | %s | %s | %s",
                  r.name.c_str(), r.dataShapeStr.c_str(), r.idxShapeStr.c_str(),
                  r.reduction == 0 ? "none" : "add",
                  scatterStr, sortedStr, sortStr, totalStr, spdK, spdT);
    }

    LOG_PRINT("");
    LOG_PRINT("Notes:");
    LOG_PRINT("  - Scatter(us): aclnnScatter built-in operator average time");
    LOG_PRINT("  - Sorted(us):  aclnnScatterElementsWithSorted kernel-only average time");
    LOG_PRINT("  - Sort(us):    CPU sorting time for indices (one-time cost)");
    LOG_PRINT("  - Sorted+Sort: Total time including CPU sort + kernel execution");
    LOG_PRINT("  - Spd(kern):   Speedup of sorted kernel vs built-in (higher is better)");
    LOG_PRINT("  - Spd(tot):    Speedup including sort overhead (higher is better)");
    LOG_PRINT("  - dtype=float32, axis=1 for all tests");
    LOG_PRINT("");

    // Cleanup
    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();

    LOG_PRINT("Performance comparison completed successfully.");
    return 0;
}
