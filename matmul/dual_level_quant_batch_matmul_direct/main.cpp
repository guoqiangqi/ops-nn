/**
 * main.cpp
 *
 * Standalone host driver for dual_level_quant_batch_matmul <<<>>> direct-invoke.
 * Tests MxFP4 x MxFP4 matmul with weight NZ format on DAV_3510.
 *
 * Runs multiple (M, K, N) shapes with random data + golden verification.
 */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "acl/acl.h"

#include "dual_level_quant_batch_matmul_launcher.h"
#include "dual_level_quant_batch_matmul_host_tiling.h"

#define CHECK_RET(cond, return_expr) \
    do {                             \
        if (!(cond)) {               \
            return_expr;             \
        }                            \
    } while (0)

#define LOG_PRINT(message, ...)         \
    do {                                \
        printf(message, ##__VA_ARGS__); \
    } while (0)

namespace {

// Fixed kernel constraints
constexpr int64_t LEVEL0_GROUP_SIZE = 512;
constexpr int64_t LEVEL1_GROUP_SIZE = 32;
constexpr bool TRANS_A = false;
constexpr bool TRANS_B = true;

// NZ layout constants
constexpr int BLOCK_CUBE = 16;
constexpr int C0_SIZE = 64;

int64_t GetShapeSize(const std::vector<int64_t>& shape)
{
    int64_t size = 1;
    for (auto d : shape) {
        size *= d;
    }
    return size;
}

float Fp16ToFloat(uint16_t h)
{
    uint32_t sign = (uint32_t)(h >> 15) << 31;
    uint32_t exp16 = (h >> 10) & 0x1F;
    uint32_t mant16 = h & 0x3FF;
    uint32_t exp32, mant32;

    if (exp16 == 0) {
        if (mant16 == 0) { exp32 = 0; mant32 = 0; }
        else {
            exp32 = 127 - 14;
            mant32 = mant16 << 13;
            while (!(mant32 & (1u << 23))) { mant32 <<= 1; exp32--; }
            mant32 &= 0x7FFFFFu;
        }
    } else if (exp16 == 31) {
        exp32 = 255; mant32 = mant16 << 13;
    } else {
        exp32 = exp16 + (127 - 15);
        mant32 = mant16 << 13;
    }

    uint32_t f = sign | (exp32 << 23) | mant32;
    float result;
    std::memcpy(&result, &f, sizeof(result));
    return result;
}

float DecodeFp4E2M1(uint8_t nibble)
{
    static constexpr float table[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    float val = table[nibble & 0x7];
    return (nibble & 0x8) ? -val : val;
}

float DecodeFp8E8M0(uint8_t byte)
{
    if (byte == 0) return 0.0f;
    if (byte == 255) return 1.0f;
    int exp = (int)byte - 127;
    if (exp >= 0) {
        float result = 1.0f;
        for (int i = 0; i < exp; i++) result *= 2.0f;
        return result;
    } else {
        float result = 1.0f;
        for (int i = 0; i < -exp; i++) result *= 0.5f;
        return result;
    }
}

std::vector<uint8_t> GenerateRandomFp4(int rows, int cols, std::mt19937& rng)
{
    static constexpr uint8_t nibbles[] = {0x0, 0x1, 0x2, 0x9, 0xA, 0x3, 0xB, 0x4};
    std::uniform_int_distribution<int> dist(0, 7);
    int totalBytes = rows * cols / 2;
    std::vector<uint8_t> data(totalBytes);
    for (int i = 0; i < totalBytes; i++) {
        data[i] = (nibbles[dist(rng)] << 4) | nibbles[dist(rng)];
    }
    return data;
}

std::vector<uint8_t> GenerateOnesE8M0(int count) { return std::vector<uint8_t>(count, 127); }
std::vector<float> GenerateOnesFloat(int count) { return std::vector<float>(count, 1.0f); }

std::vector<uint8_t> GenerateRandomE8M0(int count, std::mt19937& rng)
{
    std::uniform_int_distribution<int> dist(-2, 2);
    std::vector<uint8_t> data(count);
    for (int i = 0; i < count; i++) data[i] = (uint8_t)(127 + dist(rng));
    return data;
}

std::vector<float> GenerateRandomFloatScales(int count, std::mt19937& rng)
{
    std::uniform_real_distribution<float> dist(0.5f, 1.5f);
    std::vector<float> data(count);
    for (int i = 0; i < count; i++) data[i] = dist(rng);
    return data;
}

std::vector<float> DecodeFp4Matrix(const std::vector<uint8_t>& data, int rows, int cols)
{
    std::vector<float> mat(rows * cols);
    for (int r = 0; r < rows; r++) {
        for (int c = 0; c < cols; c += 2) {
            uint8_t byte = data[r * (cols / 2) + c / 2];
            mat[r * cols + c]     = DecodeFp4E2M1((byte >> 4) & 0xF);
            mat[r * cols + c + 1] = DecodeFp4E2M1(byte & 0xF);
        }
    }
    return mat;
}

int Init(int32_t deviceId, aclrtStream* stream)
{
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
    ret = aclrtCreateStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);
    return 0;
}

void Finalize(int32_t deviceId, aclrtStream stream)
{
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
}

template <typename T>
void* AllocAndCopy(const std::vector<T>& hostData)
{
    void* devAddr = nullptr;
    auto size = hostData.size() * sizeof(T);
    aclrtMalloc(&devAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMemcpy(devAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    return devAddr;
}

/**
 * ND → Fractal NZ conversion for the weight matrix (x2/B).
 * byte_offset = (kw/32) * (N*32) + n * 32 + (kw%32)
 */
std::vector<uint8_t> ConvertNdToNz(const std::vector<uint8_t>& ndData, int rows, int cols_fp4)
{
    int K_w = cols_fp4 / 2;
    int stripSizeBytes = rows * 32;
    int totalBytes = (cols_fp4 / 64) * stripSizeBytes;

    std::vector<uint8_t> nzData(totalBytes, 0);
    for (int n = 0; n < rows; n++) {
        for (int kw = 0; kw < K_w; kw++) {
            int dstIdx = (kw / 32) * stripSizeBytes + n * 32 + (kw % 32);
            nzData[dstIdx] = ndData[n * K_w + kw];
        }
    }
    return nzData;
}

/**
 * Golden reference with full dual-level dequantization.
 * y[m][n] = sum_{l0g} { [sum_{l1g} { dot(x1[m], x2[n])_{l1g} * l1_x1 * l1_x2 }] * l0_x1 * l0_x2 }
 */
std::vector<float> ComputeGolden(
    int mSize, int kSize, int nSize,
    const std::vector<float>& x1Float,
    const std::vector<float>& x2Float,
    const std::vector<uint8_t>& x1L1Scale,
    const std::vector<uint8_t>& x2L1Scale,
    const std::vector<float>& x1L0Scale,
    const std::vector<float>& x2L0Scale)
{
    int l1GroupsPerRow = kSize / LEVEL1_GROUP_SIZE;
    int l1ScalePairs = l1GroupsPerRow / 2;
    int l0GroupsPerRow = kSize / LEVEL0_GROUP_SIZE;

    std::vector<float> golden(mSize * nSize, 0.0f);

    for (int m = 0; m < mSize; m++) {
        for (int n = 0; n < nSize; n++) {
            float accL0 = 0.0f;
            for (int l0g = 0; l0g < l0GroupsPerRow; l0g++) {
                int kStart = l0g * LEVEL0_GROUP_SIZE;
                int kEnd = kStart + LEVEL0_GROUP_SIZE;
                float accL1 = 0.0f;
                for (int l1g = kStart / LEVEL1_GROUP_SIZE; l1g < kEnd / LEVEL1_GROUP_SIZE; l1g++) {
                    int lkStart = l1g * LEVEL1_GROUP_SIZE;
                    int pairIdx = l1g / 2;
                    int whichInPair = l1g % 2;
                    float x1S = DecodeFp8E8M0(x1L1Scale[m * l1ScalePairs * 2 + pairIdx * 2 + whichInPair]);
                    float x2S = DecodeFp8E8M0(x2L1Scale[n * l1ScalePairs * 2 + pairIdx * 2 + whichInPair]);
                    float rawSum = 0.0f;
                    for (int k = lkStart; k < lkStart + (int)LEVEL1_GROUP_SIZE; k++) {
                        rawSum += x1Float[m * kSize + k] * x2Float[n * kSize + k];
                    }
                    accL1 += rawSum * x1S * x2S;
                }
                float x1L0 = x1L0Scale[m * l0GroupsPerRow + l0g];
                float x2L0 = x2L0Scale[l0g * nSize + n];
                accL0 += accL1 * x1L0 * x2L0;
            }
            golden[m * nSize + n] = accL0;
        }
    }
    return golden;
}

/**
 * Compare fp16 output against fp32 golden.
 */
int CompareOutput(
    int mSize, int nSize,
    const std::vector<uint16_t>& actual, const std::vector<float>& golden,
    float rtol, float atol, int maxPrint)
{
    int mismatch = 0;
    float maxRelErr = 0.0f;
    float maxAbsErr = 0.0f;

    for (size_t i = 0; i < actual.size(); i++) {
        float actVal = Fp16ToFloat(actual[i]);
        float expVal = golden[i];
        float absErr = std::fabs(actVal - expVal);
        float relErr = (std::fabs(expVal) > 1e-6f) ? absErr / std::fabs(expVal) : absErr;

        maxAbsErr = std::max(maxAbsErr, absErr);
        maxRelErr = std::max(maxRelErr, relErr);

        if (absErr > atol && relErr > rtol) {
            if (mismatch < maxPrint) {
                int row = i / nSize;
                int col = i % nSize;
                printf("  MISMATCH[%d,%d]: expected=%.4f, actual=%.4f, absErr=%.4f, relErr=%.6f\n",
                       row, col, expVal, actVal, absErr, relErr);
            }
            mismatch++;
        }
    }

    printf("  Verification: total=%ld, mismatch=%d, maxAbsErr=%.4f, maxRelErr=%.4f%%\n",
           (long)actual.size(), mismatch, maxAbsErr, maxRelErr * 100.0f);
    return mismatch;
}

/**
 * Run a single test case with given shape, seed, and scale mode.
 * Returns 0 on PASS, 1 on FAIL.
 */
int RunTest(int32_t deviceId, aclrtStream stream,
            int mSize, int kSize, int nSize,
            uint32_t seed, bool randomScales)
{
    std::mt19937 rng(seed);

    printf("--- M=%d, K=%d, N=%d, seed=%u, %s scales ---\n",
           mSize, kSize, nSize, seed, randomScales ? "random" : "unity");

    int l0Groups = kSize / LEVEL0_GROUP_SIZE;
    int l1ScalePairs = kSize / LEVEL1_GROUP_SIZE / 2;
    int outSize = mSize * nSize;

    // Generate data
    auto x1Host = GenerateRandomFp4(mSize, kSize, rng);
    auto x2NdHost = GenerateRandomFp4(nSize, kSize, rng);

    int x1L1Count = mSize * l1ScalePairs * 2;
    int x2L1Count = nSize * l1ScalePairs * 2;
    int x1L0Count = mSize * l0Groups;
    int x2L0Count = l0Groups * nSize;

    std::vector<uint8_t> x1L1ScaleHost, x2L1ScaleHost;
    std::vector<float> x1L0ScaleHost, x2L0ScaleHost;
    if (randomScales) {
        x1L1ScaleHost = GenerateRandomE8M0(x1L1Count, rng);
        x2L1ScaleHost = GenerateRandomE8M0(x2L1Count, rng);
        x1L0ScaleHost = GenerateRandomFloatScales(x1L0Count, rng);
        x2L0ScaleHost = GenerateRandomFloatScales(x2L0Count, rng);
    } else {
        x1L1ScaleHost = GenerateOnesE8M0(x1L1Count);
        x2L1ScaleHost = GenerateOnesE8M0(x2L1Count);
        x1L0ScaleHost = GenerateOnesFloat(x1L0Count);
        x2L0ScaleHost = GenerateOnesFloat(x2L0Count);
    }

    // Decode for golden
    auto x1Float = DecodeFp4Matrix(x1Host, mSize, kSize);
    auto x2Float = DecodeFp4Matrix(x2NdHost, nSize, kSize);

    // ND → NZ for weight
    auto x2NzHost = ConvertNdToNz(x2NdHost, nSize, kSize);

    // Golden
    auto golden = ComputeGolden(mSize, kSize, nSize,
                                 x1Float, x2Float,
                                 x1L1ScaleHost, x2L1ScaleHost,
                                 x1L0ScaleHost, x2L0ScaleHost);

    // Tiling
    uint64_t blockDim = 0;
    auto tilingData = ComputeDualLevelQuantBatchMatmulTiling(
        mSize, kSize, nSize, TRANS_A, TRANS_B, LEVEL0_GROUP_SIZE, blockDim);

    // Device memory
    void* x1Dev = AllocAndCopy(x1Host);
    void* x2Dev = AllocAndCopy(x2NzHost);
    void* x1L0Dev = AllocAndCopy(x1L0ScaleHost);
    void* x2L0Dev = AllocAndCopy(x2L0ScaleHost);
    void* x1L1Dev = AllocAndCopy(x1L1ScaleHost);
    void* x2L1Dev = AllocAndCopy(x2L1ScaleHost);

    void* outDev = nullptr;
    aclrtMalloc(&outDev, outSize * sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST);

    void* workspaceDev = nullptr;
    aclrtMalloc(&workspaceDev, 1024 * 1024, ACL_MEM_MALLOC_HUGE_FIRST);

    // Launch
    launch_dual_level_quant_batch_matmul_fp16(
        (uint8_t*)x1Dev, (uint8_t*)x2Dev,
        (uint8_t*)x1L0Dev, (uint8_t*)x1L1Dev,
        (uint8_t*)x2L0Dev, (uint8_t*)x2L1Dev,
        (uint8_t*)outDev, (uint8_t*)workspaceDev,
        tilingData, static_cast<uint32_t>(tilingData.usedCoreNum), stream);

    auto syncRet = aclrtSynchronizeStream(stream);
    if (syncRet != ACL_SUCCESS) {
        printf("  ✗ FAIL: Kernel execution error (aclrtSynchronizeStream returned %d)\n", syncRet);
        aclrtFree(x1Dev); aclrtFree(x2Dev);
        aclrtFree(x1L0Dev); aclrtFree(x2L0Dev);
        aclrtFree(x1L1Dev); aclrtFree(x2L1Dev);
        aclrtFree(outDev); aclrtFree(workspaceDev);
        return 1;
    }

    // D2H
    std::vector<uint16_t> outHost(outSize, 0);
    aclrtMemcpy(outHost.data(), outSize * sizeof(uint16_t),
                outDev, outSize * sizeof(uint16_t), ACL_MEMCPY_DEVICE_TO_HOST);

    // Verify
    // For larger K, fp16 accumulation error grows. Scale tolerance with sqrt(K).
    float atol = std::max(2.0f, (float)kSize / 512.0f * 2.0f);
    float rtol = 0.05f;
    int mismatches = CompareOutput(mSize, nSize, outHost, golden, rtol, atol, 5);

    int result;
    if (mismatches == 0) {
        printf("  ✓ PASS\n");
        result = 0;
    } else {
        printf("  ✗ FAIL: %d/%d mismatches\n", mismatches, outSize);
        result = 1;
    }

    // Cleanup
    aclrtFree(x1Dev); aclrtFree(x2Dev);
    aclrtFree(x1L0Dev); aclrtFree(x2L0Dev);
    aclrtFree(x1L1Dev); aclrtFree(x2L1Dev);
    aclrtFree(outDev); aclrtFree(workspaceDev);

    return result;
}

} // namespace

int main()
{
    int32_t deviceId = 0;
    aclrtStream stream = nullptr;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == 0, LOG_PRINT("Init failed. ERROR: %d\n", ret); return ret);

    // Shape configurations to test:
    // {M, K, N, description}
    struct TestCase { int m, k, n; const char* desc; };
    TestCase shapes[] = {
        // Small: single basic block per dimension
        { 64,  512,  64,  "small (1 tile)" },
        // Original shape
        {256, 1024, 512,  "original" },
        // Non-square
        { 64, 1024, 512,  "tall A, wide B" },
        {512,  512,  64,  "wide A, tall B" },
        // Larger
        {512, 1024, 512,  "large" },
        // Non-aligned to 256 (tail block in M/N)
        {192,  512, 128,  "tail blocks" },
        {320, 1024, 384,  "non-power-of-2" },
        // K = 2048 (4 level0 groups)
        {128, 2048, 128,  "K=2048" },
    };

    int passCount = 0, failCount = 0, totalCount = 0;
    std::vector<std::string> failedCases;

    try {
        for (auto& tc : shapes) {
            printf("\n====== Shape: %s (M=%d, K=%d, N=%d) ======\n", tc.desc, tc.m, tc.k, tc.n);

            // Unity scales test
            totalCount++;
            int r1 = RunTest(deviceId, stream, tc.m, tc.k, tc.n, 42, false);
            if (r1 == 0) passCount++; else { failCount++; failedCases.push_back(std::string(tc.desc) + " unity"); }

            // Random scales test
            totalCount++;
            int r2 = RunTest(deviceId, stream, tc.m, tc.k, tc.n, 42, true);
            if (r2 == 0) passCount++; else { failCount++; failedCases.push_back(std::string(tc.desc) + " random"); }

            // Different seed
            totalCount++;
            int r3 = RunTest(deviceId, stream, tc.m, tc.k, tc.n, 999, true);
            if (r3 == 0) passCount++; else { failCount++; failedCases.push_back(std::string(tc.desc) + " seed999"); }
        }

        printf("\n============================================================\n");
        printf("SUMMARY: %d/%d PASSED", passCount, totalCount);
        if (failCount > 0) {
            printf(", %d FAILED:\n", failCount);
            for (auto& f : failedCases) printf("  ✗ %s\n", f.c_str());
        } else {
            printf(" — ALL PASSED!\n");
        }
        printf("============================================================\n");

    } catch (const std::exception& ex) {
        std::cerr << "ERROR: " << ex.what() << std::endl;
        ret = 1;
    }

    Finalize(deviceId, stream);
    return (failCount > 0) ? 1 : ret;
}
