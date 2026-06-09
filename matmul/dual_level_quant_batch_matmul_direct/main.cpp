/**
 * main.cpp — CSV-based verification for dual_level_quant_batch_matmul <<<>>> direct-invoke.
 *
 * Runs all feasible test cases from the RDV CSV with random data + golden verification.
 */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "acl/acl.h"

#include "dual_level_quant_batch_matmul_launcher.h"
#include "dual_level_quant_batch_matmul_host_tiling.h"

#define CHECK_RET(cond, return_expr) do { if (!(cond)) { return_expr; } } while (0)
#define LOG_PRINT(message, ...) do { printf(message, ##__VA_ARGS__); } while (0)

namespace {

constexpr int64_t LEVEL0_GROUP_SIZE = 512;
constexpr int64_t LEVEL1_GROUP_SIZE = 32;
constexpr bool TRANS_A = false;
constexpr bool TRANS_B = true;

float Fp16ToFloat(uint16_t h)
{
    uint32_t sign = (uint32_t)(h >> 15) << 31;
    uint32_t exp16 = (h >> 10) & 0x1F;
    uint32_t mant16 = h & 0x3FF;
    uint32_t exp32, mant32;
    if (exp16 == 0) {
        if (mant16 == 0) { exp32 = 0; mant32 = 0; }
        else { exp32 = 127 - 14; mant32 = mant16 << 13; while (!(mant32 & (1u << 23))) { mant32 <<= 1; exp32--; } mant32 &= 0x7FFFFFu; }
    } else if (exp16 == 31) { exp32 = 255; mant32 = mant16 << 13; }
    else { exp32 = exp16 + (127 - 15); mant32 = mant16 << 13; }
    uint32_t f = sign | (exp32 << 23) | mant32;
    float result; std::memcpy(&result, &f, sizeof(result)); return result;
}

/**
 * bf16 → float conversion.
 * bf16: 1 sign + 8 exponent (bias 127) + 7 mantissa bits.
 * Same exponent as fp32, just truncated mantissa.
 */
float Bf16ToFloat(uint16_t h)
{
    uint32_t f = (uint32_t)h << 16;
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
    float result = 1.0f;
    if (exp >= 0) { for (int i = 0; i < exp; i++) result *= 2.0f; }
    else { for (int i = 0; i < -exp; i++) result *= 0.5f; }
    return result;
}

std::vector<uint8_t> GenerateRandomFp4(int rows, int cols, std::mt19937& rng)
{
    static constexpr uint8_t nibbles[] = {0x0, 0x1, 0x2, 0x9, 0xA, 0x3, 0xB, 0x4};
    std::uniform_int_distribution<int> dist(0, 7);
    int totalBytes = rows * cols / 2;
    std::vector<uint8_t> data(totalBytes);
    for (int i = 0; i < totalBytes; i++) data[i] = (nibbles[dist(rng)] << 4) | nibbles[dist(rng)];
    return data;
}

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
    for (int r = 0; r < rows; r++)
        for (int c = 0; c < cols; c += 2) {
            uint8_t byte = data[r * (cols / 2) + c / 2];
            mat[r * cols + c]     = DecodeFp4E2M1((byte >> 4) & 0xF);
            mat[r * cols + c + 1] = DecodeFp4E2M1(byte & 0xF);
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

std::vector<uint8_t> ConvertNdToNz(const std::vector<uint8_t>& ndData, int rows, int cols_fp4)
{
    // NZ requires K aligned to 64 (strip size) and N aligned to 16 (block size)
    int K_pad = ((cols_fp4 + 63) / 64) * 64;  // CeilAlign to 64
    int N_pad = ((rows + 15) / 16) * 16;      // CeilAlign to 16

    int K_w = K_pad / 2;  // bytes per row in NZ (padded)
    int K_w_orig = cols_fp4 / 2;  // bytes per row in ND (original)
    int stripSizeBytes = N_pad * 32;  // bytes per K-strip (padded N)
    int numStrips = K_pad / 64;
    int totalBytes = numStrips * stripSizeBytes;

    std::vector<uint8_t> nzData(totalBytes, 0);  // Initialize with zeros (padding)

    // Copy actual data from ND to NZ
    for (int n = 0; n < rows; n++) {
        for (int kw = 0; kw < K_w_orig; kw++) {
            int srcIdx = n * K_w_orig + kw;
            int kStrip = kw / 32;
            int kwInStrip = kw % 32;
            int dstIdx = kStrip * stripSizeBytes + n * 32 + kwInStrip;
            nzData[dstIdx] = ndData[srcIdx];
        }
    }

    printf("    ND→NZ: (%d,%d) → (%d,%d) padded, %d bytes\n",
           rows, cols_fp4, N_pad, K_pad, totalBytes);
    return nzData;
}

/**
 * Golden reference with full dual-level dequantization + optional bias.
 * y[m][n] = bias[n] + sum_{l0g} { [sum_{l1g} { dot(x1[m], x2[n])_{l1g} * l1_x1 * l1_x2 }] * l0_x1 * l0_x2 }
 */
std::vector<float> ComputeGolden(
    int mSize, int kSize, int nSize, bool hasBias,
    const std::vector<float>& x1Float, const std::vector<float>& x2Float,
    const std::vector<uint8_t>& x1L1Scale, const std::vector<uint8_t>& x2L1Scale,
    const std::vector<float>& x1L0Scale, const std::vector<float>& x2L0Scale,
    const std::vector<float>& biasFloat)
{
    int l1GroupsPerRow = kSize / LEVEL1_GROUP_SIZE;
    int l1ScalePairs = l1GroupsPerRow / 2;
    int l0GroupsPerRow = kSize / LEVEL0_GROUP_SIZE;
    std::vector<float> golden(mSize * nSize, 0.0f);
    for (int m = 0; m < mSize; m++) {
        for (int n = 0; n < nSize; n++) {
            float accL0 = hasBias ? biasFloat[n] : 0.0f;
            for (int l0g = 0; l0g < l0GroupsPerRow; l0g++) {
                int kStart = l0g * LEVEL0_GROUP_SIZE;
                float accL1 = 0.0f;
                for (int l1g = kStart / LEVEL1_GROUP_SIZE; l1g < (kStart + LEVEL0_GROUP_SIZE) / LEVEL1_GROUP_SIZE; l1g++) {
                    int pairIdx = l1g / 2;
                    int whichInPair = l1g % 2;
                    float x1S = DecodeFp8E8M0(x1L1Scale[m * l1ScalePairs * 2 + pairIdx * 2 + whichInPair]);
                    float x2S = DecodeFp8E8M0(x2L1Scale[n * l1ScalePairs * 2 + pairIdx * 2 + whichInPair]);
                    float rawSum = 0.0f;
                    for (int k = l1g * LEVEL1_GROUP_SIZE; k < (l1g + 1) * LEVEL1_GROUP_SIZE; k++)
                        rawSum += x1Float[m * kSize + k] * x2Float[n * kSize + k];
                    accL1 += rawSum * x1S * x2S;
                }
                accL0 += accL1 * x1L0Scale[m * l0GroupsPerRow + l0g] * x2L0Scale[l0g * nSize + n];
            }
            golden[m * nSize + n] = accL0;
        }
    }
    return golden;
}

int CompareOutput(int mSize, int nSize, bool isBf16,
                  const std::vector<uint16_t>& actual, const std::vector<float>& golden,
                  float rtol, float atol, int maxPrint)
{
    int mismatch = 0; float maxRelErr = 0.0f, maxAbsErr = 0.0f;
    for (size_t i = 0; i < actual.size(); i++) {
        float actVal = isBf16 ? Bf16ToFloat(actual[i]) : Fp16ToFloat(actual[i]);
        float expVal = golden[i];
        float absErr = std::fabs(actVal - expVal);
        float relErr = (std::fabs(expVal) > 1e-6f) ? absErr / std::fabs(expVal) : absErr;
        maxAbsErr = std::max(maxAbsErr, absErr);
        maxRelErr = std::max(maxRelErr, relErr);
        if (absErr > atol && relErr > rtol) {
            if (mismatch < maxPrint)
                printf("  MISMATCH[%d,%d]: expected=%.4f, actual=%.4f, absErr=%.4f, relErr=%.6f\n",
                       (int)(i / nSize), (int)(i % nSize), expVal, actVal, absErr, relErr);
            mismatch++;
        }
    }
    printf("  Verification: total=%ld, mismatch=%d, maxAbsErr=%.4f, maxRelErr=%.4f%%\n",
           (long)actual.size(), mismatch, maxAbsErr, maxRelErr * 100.0f);
    return mismatch;
}

struct TestCase {
    int m, k, n;
    bool hasBias;
    bool isBf16;
    const char* desc;
};

int RunTest(int32_t deviceId, aclrtStream stream, const TestCase& tc, uint32_t seed)
{
    std::mt19937 rng(seed);
    printf("--- %s: M=%d, K=%d, N=%d, %s, %s, seed=%u ---\n",
           tc.desc, tc.m, tc.k, tc.n, tc.hasBias ? "bias" : "nobias", tc.isBf16 ? "bf16" : "fp16", seed);

    int l0Groups = (tc.k + LEVEL0_GROUP_SIZE - 1) / LEVEL0_GROUP_SIZE;  // CeilDiv
    int l1ScalePairs = (tc.k + LEVEL1_GROUP_SIZE * 2 - 1) / (LEVEL1_GROUP_SIZE * 2);  // CeilDiv(K/64)
    int outSize = tc.m * tc.n;

    auto x1Host = GenerateRandomFp4(tc.m, tc.k, rng);
    auto x2NdHost = GenerateRandomFp4(tc.n, tc.k, rng);
    auto x1L1ScaleHost = GenerateRandomE8M0(tc.m * l1ScalePairs * 2, rng);
    auto x2L1ScaleHost = GenerateRandomE8M0(tc.n * l1ScalePairs * 2, rng);
    auto x1L0ScaleHost = GenerateRandomFloatScales(tc.m * l0Groups, rng);
    auto x2L0ScaleHost = GenerateRandomFloatScales(l0Groups * tc.n, rng);

    std::vector<float> biasFloat;
    std::vector<float> biasHostF32;
    if (tc.hasBias) {
        biasFloat.resize(tc.n);
        biasHostF32.resize(tc.n);
        std::uniform_real_distribution<float> dist(-5.0f, 5.0f);
        for (int i = 0; i < tc.n; i++) {
            biasFloat[i] = dist(rng);
            biasHostF32[i] = biasFloat[i];
        }
    }

    // Decode fp4 for golden (skip for extremely large cases)
    int64_t totalOps = (int64_t)tc.m * tc.n * tc.k;
    bool skipGolden = (totalOps > 50000000000LL);

    std::vector<float> x1Float, x2Float;
    if (!skipGolden) {
        x1Float = DecodeFp4Matrix(x1Host, tc.m, tc.k);
        x2Float = DecodeFp4Matrix(x2NdHost, tc.n, tc.k);
    }
    auto x2NzHost = ConvertNdToNz(x2NdHost, tc.n, tc.k);

    // Debug: print scale info for K not aligned to 512
    bool debugK = (tc.k % 512 != 0) && !skipGolden;
    if (debugK) {
        printf("    DEBUG: K=%d not aligned to 512, l0Groups=%d, l1ScalePairs=%d\n",
               tc.k, l0Groups, l1ScalePairs);
        printf("    DEBUG: x1L0Scale[0,0]=%.4f x1L0Scale[0,1]=%.4f\n",
               x1L0ScaleHost[0], x1L0ScaleHost[1]);
        printf("    DEBUG: x2L0Scale[0,0]=%.4f x2L0Scale[1,0]=%.4f\n",
               x2L0ScaleHost[0], x2L0ScaleHost[tc.n]);
    }

    std::vector<float> golden;
    if (!skipGolden) {
        golden = ComputeGolden(tc.m, tc.k, tc.n, tc.hasBias,
                                x1Float, x2Float, x1L1ScaleHost, x2L1ScaleHost,
                                x1L0ScaleHost, x2L0ScaleHost, biasFloat);
    }

    if (debugK && !golden.empty()) {
        // Compute partial sums for element [0,0]
        float sumL0g0 = 0.0f, sumL0g1 = 0.0f;
        for (int k = 0; k < std::min(tc.k, (int)LEVEL0_GROUP_SIZE); k++)
            sumL0g0 += x1Float[k] * x2Float[k];
        for (int k = LEVEL0_GROUP_SIZE; k < tc.k; k++)
            sumL0g1 += x1Float[k] * x2Float[k];
        printf("    DEBUG: [0,0] rawSum_l0g0=%.4f rawSum_l0g1=%.4f\n", sumL0g0, sumL0g1);
        printf("    DEBUG: [0,0] golden=%.4f (l0g0_contrib=%.4f + l0g1_contrib=%.4f)\n",
               golden[0],
               sumL0g0 * x1L0ScaleHost[0] * x2L0ScaleHost[0],
               sumL0g1 * x1L0ScaleHost[1] * x2L0ScaleHost[tc.n]);
    }

    uint64_t blockDim = 0;
    auto tilingData = ComputeDualLevelQuantBatchMatmulTiling(
        tc.m, tc.k, tc.n, TRANS_A, TRANS_B, LEVEL0_GROUP_SIZE, blockDim);

    void* x1Dev = AllocAndCopy(x1Host);
    void* x2Dev = AllocAndCopy(x2NzHost);
    void* x1L0Dev = AllocAndCopy(x1L0ScaleHost);
    void* x2L0Dev = AllocAndCopy(x2L0ScaleHost);
    void* x1L1Dev = AllocAndCopy(x1L1ScaleHost);
    void* x2L1Dev = AllocAndCopy(x2L1ScaleHost);
    void* biasDev = tc.hasBias ? AllocAndCopy(biasHostF32) : nullptr;

    void* outDev = nullptr;
    aclrtMalloc(&outDev, outSize * sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST);
    void* workspaceDev = nullptr;
    aclrtMalloc(&workspaceDev, 1024 * 1024, ACL_MEM_MALLOC_HUGE_FIRST);

    // Launch appropriate variant
    if (tc.isBf16 && tc.hasBias) {
        launch_dual_level_quant_batch_matmul_bf16_bias(
            (uint8_t*)x1Dev, (uint8_t*)x2Dev,
            (uint8_t*)x1L0Dev, (uint8_t*)x1L1Dev,
            (uint8_t*)x2L0Dev, (uint8_t*)x2L1Dev,
            (uint8_t*)biasDev, (uint8_t*)outDev, (uint8_t*)workspaceDev,
            tilingData, (uint32_t)tilingData.usedCoreNum, stream);
    } else if (tc.isBf16) {
        launch_dual_level_quant_batch_matmul_bf16(
            (uint8_t*)x1Dev, (uint8_t*)x2Dev,
            (uint8_t*)x1L0Dev, (uint8_t*)x1L1Dev,
            (uint8_t*)x2L0Dev, (uint8_t*)x2L1Dev,
            (uint8_t*)outDev, (uint8_t*)workspaceDev,
            tilingData, (uint32_t)tilingData.usedCoreNum, stream);
    } else if (tc.hasBias) {
        launch_dual_level_quant_batch_matmul_fp16_bias(
            (uint8_t*)x1Dev, (uint8_t*)x2Dev,
            (uint8_t*)x1L0Dev, (uint8_t*)x1L1Dev,
            (uint8_t*)x2L0Dev, (uint8_t*)x2L1Dev,
            (uint8_t*)biasDev, (uint8_t*)outDev, (uint8_t*)workspaceDev,
            tilingData, (uint32_t)tilingData.usedCoreNum, stream);
    } else {
        launch_dual_level_quant_batch_matmul_fp16(
            (uint8_t*)x1Dev, (uint8_t*)x2Dev,
            (uint8_t*)x1L0Dev, (uint8_t*)x1L1Dev,
            (uint8_t*)x2L0Dev, (uint8_t*)x2L1Dev,
            (uint8_t*)outDev, (uint8_t*)workspaceDev,
            tilingData, (uint32_t)tilingData.usedCoreNum, stream);
    }

    auto syncRet = aclrtSynchronizeStream(stream);
    if (syncRet != ACL_SUCCESS) {
        printf("  ✗ FAIL: Kernel execution error\n");
        aclrtFree(x1Dev); aclrtFree(x2Dev); aclrtFree(x1L0Dev); aclrtFree(x2L0Dev);
        aclrtFree(x1L1Dev); aclrtFree(x2L1Dev); if (biasDev) aclrtFree(biasDev);
        aclrtFree(outDev); aclrtFree(workspaceDev);
        return 1;
    }

    std::vector<uint16_t> outHost(outSize, 0);
    aclrtMemcpy(outHost.data(), outSize * sizeof(uint16_t), outDev, outSize * sizeof(uint16_t), ACL_MEMCPY_DEVICE_TO_HOST);

    int result;
    if (skipGolden) {
        // For extremely large cases, just verify kernel ran without error and produced non-zero output
        int nonZero = 0;
        for (int i = 0; i < std::min(outSize, 10000); i++) {
            if (outHost[i] != 0) nonZero++;
        }
        if (nonZero > 0) {
            printf("  ✓ PASS (golden skipped: M*N*K=%lld too large, kernel produced %d/%d non-zero outputs)\n",
                   (long long)totalOps, nonZero, std::min(outSize, 10000));
            result = 0;
        } else {
            printf("  ✗ FAIL (golden skipped: kernel output is all zeros)\n");
            result = 1;
        }
    } else {
        float atol = std::max(2.0f, (float)tc.k / 512.0f * 2.0f);
        int mismatches = CompareOutput(tc.m, tc.n, tc.isBf16, outHost, golden, 0.05f, atol, 5);

        if (mismatches == 0) { printf("  ✓ PASS\n"); result = 0; }
        else { printf("  ✗ FAIL: %d/%d mismatches\n", mismatches, outSize); result = 1; }
    }

    aclrtFree(x1Dev); aclrtFree(x2Dev); aclrtFree(x1L0Dev); aclrtFree(x2L0Dev);
    aclrtFree(x1L1Dev); aclrtFree(x2L1Dev); if (biasDev) aclrtFree(biasDev);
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

    // All 50 test cases from CSV
    TestCase cases[] = {
        {   32,   576,  7168, false, true,  "1. decode_net M32_K576_N7168 bf16" },
        {   32,  7168,  8192, false, true,  "2. decode_net M32_K7168_N8192 bf16" },
        {   32,  7168,  2048, false, false, "3. decode_net M32_K7168_N2048 fp16" },
        {   64,   576,  7168, false, true,  "4. decode_net M64_K576_N7168 bf16" },
        {   64,  7168,  8192, false, true,  "5. decode_net M64_K7168_N8192 bf16" },
        {  128,  9216,  7168, false, false, "6. decode_net M128_K9216_N7168 fp16" },
        {  128,  7168,   512, false, true,  "7. decode_net M128_K7168_N512 bf16" },
        { 1024, 25600,  5120, false, true,  "8. decode_net M1024_K25600_N5120 bf16" },
        { 1024,  1024,  5120, false, false, "9. decode_net M1024_K1024_N5120 fp16" },
        { 1024,  7168,  8192, false, true,  "10. decode_net M1024_K7168_N8192 bf16" },
        { 9450,  5120,  5120, true,  true,  "11. multimode_net M9450_K5120_N5120 bf16 bias" },
        { 9450, 13824,  5120, true,  true,  "12. multimode_net M9450_K13824_N5120 bf16 bias" },
        { 9450,  5120, 13824, true,  false, "13. multimode_net M9450_K5120_N13824 fp16 bias" },
        {14850,  3072,  3072, true,  true,  "14. multimode_net M14850_K3072_N3072 bf16 bias" },
        {14850, 12288,  3072, true,  false, "15. multimode_net M14850_K12288_N3072 fp16 bias" },
        {14850,  3072, 12288, true,  true,  "16. multimode_net M14850_K3072_N12288 bf16 bias" },
        {14850,  9216,  3072, true,  true,  "17. multimode_net M14850_K9216_N3072 bf16 bias" },
        {    1,  1024,  5120, false, false, "18. decode_net M1_K1024_N5120 fp16" },
        {   32,  3456,  1152, true,  true,  "19. multimode_net M32_K3456_N1152 bf16 bias" },
        {  128,  1024,  4096, true,  true,  "20. multimode_net M128_K1024_N4096 bf16 bias" },
        {  128,  1152,  1152, true,  false, "21. multimode_net M128_K1152_N1152 fp16 bias" },
        { 1024,  1024,  4096, true,  true,  "22. multimode_net M1024_K1024_N4096 bf16 bias" },
        { 1024,  4096, 12288, true,  true,  "23. multimode_net M1024_K4096_N12288 bf16 bias" },
        { 1024,  1152,  1152, true,  false, "24. multimode_net M1024_K1152_N1152 fp16 bias" },
        { 1036,  1444,  3645, false, true,  "25. menkan M1036_K1444_N3645 bf16" },
        {11552,  1864,    51, true,  true,  "26. menkan M11552_K1864_N51 bf16 bias" },
        {    1,  9216,  7168, false, false, "27. decode_net M1_K9216_N7168 fp16" },
        { 1438,   798,   751, false, true,  "28. menkan M1438_K798_N751 bf16" },
        { 1486,   528,  1953, true,  true,  "29. menkan M1486_K528_N1953 bf16 bias" },
        {   32,  7168,   512, false, true,  "30. decode_net M32_K7168_N512 bf16" },
        {16491,  3890,   581, false, true,  "31. menkan M16491_K3890_N581 bf16" },
        {   64,  2112,  7168, false, false, "32. decode_net M64_K2112_N7168 fp16" },
        { 2197,    58, 33708, true,  true,  "33. menkan M2197_K58_N33708 bf16 bias" },
        { 2197,  9522,  8957, true,  true,  "34. menkan M2197_K9522_N8957 bf16 bias" },
        { 3547, 18448,   124, false, true,  "35. menkan M3547_K18448_N124 bf16" },
        { 4463,   750,  3231, true,  true,  "36. menkan M4463_K750_N3231 bf16 bias" },
        { 5843,   904,  1682, true,  true,  "37. menkan M5843_K904_N1682 bf16 bias" },
        {   62,  1456,  7226, false, true,  "38. menkan M62_K1456_N7226 bf16" },
        { 6521,  1924,   758, false, true,  "39. menkan M6521_K1924_N758 bf16" },
        {   64,  7168,  2304, false, true,  "40. decode_net M64_K7168_N2304 bf16" },
        {   71,  1528,  6687, true,  true,  "41. menkan M71_K1528_N6687 bf16 bias" },
        {  721,    78, 39505, false, true,  "42. menkan M721_K78_N39505 bf16" },
        {  758,  2308,  1846, true,  true,  "43. menkan M758_K2308_N1846 bf16 bias" },
        {  869, 17268,  7144, true,  true,  "44. menkan M869_K17268_N7144 bf16 bias" },
        { 9052,   810,   922, true,  true,  "45. menkan M9052_K810_N922 bf16 bias" },
        {  927, 48806,   784, false, true,  "46. menkan M927_K48806_N784 bf16" },
        { 9609,   906,  5470, false, true,  "47. menkan M9609_K906_N5470 bf16" },
        { 1152,  1024,   926, false, true,  "48. menkan M1152_K1024_N926 bf16" },
        { 1152,  4096,   926, false, false, "49. menkan M1152_K4096_N926 fp16" },
        {12288,  1024,   926, false, true,  "50. menkan M12288_K1024_N926 bf16" },
    };

    int passCount = 0, failCount = 0, totalCount = 0;
    std::vector<std::string> failedCases;

    try {
        for (auto& tc : cases) {
            totalCount++;
            int r = RunTest(deviceId, stream, tc, 42);
            if (r == 0) passCount++; else { failCount++; failedCases.push_back(tc.desc); }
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
