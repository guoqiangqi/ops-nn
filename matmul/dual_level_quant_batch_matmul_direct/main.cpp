/**
 * main.cpp
 *
 * Standalone host driver for dual_level_quant_batch_matmul <<<>>> direct-invoke.
 * Tests MxFP4 x MxFP4 matmul with weight NZ format on DAV_3510.
 *
 * Flow:
 *   1. ACL init
 *   2. Generate host data (MxFP4 E2M1 inputs, float scales)
 *   3. Host-side ND→NZ format conversion for x2 (weight)
 *   4. Compute tiling via standalone ASW algorithm
 *   5. Allocate device memory + H2D copy
 *   6. Launch kernel via launcher wrapper (<<<>>> inside)
 *   7. D2H copy + golden verification
 */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "acl/acl.h"

#include "dual_level_quant_batch_matmul_launcher.h"
#include "dual_level_quant_batch_matmul_host_tiling.h"

// GM_ADDR is __gm__ uint8_t* — available because main.cpp is compiled with -xasc
// For aclrtMalloc, we use (void**) cast pattern as recommended by the skill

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

// Problem dimensions
constexpr int64_t M = 256;
constexpr int64_t K = 1024;
constexpr int64_t N = 512;
constexpr int64_t LEVEL0_GROUP_SIZE = 512;
constexpr int64_t LEVEL1_GROUP_SIZE = 32;
constexpr bool TRANS_A = false;
constexpr bool TRANS_B = true;
constexpr bool HAS_BIAS = false;

// fp4 1.0 = 0b0010, two fp4 per byte
constexpr uint8_t FP4_ONE = 0b0010'0010;
// fp8 e8m0 1.0 = 0b0111'1111
constexpr uint8_t E8M0_ONE = 0b0111'1111;

// NZ layout constants (from kernel analysis)
constexpr int BLOCK_CUBE = 16;
constexpr int C0_SIZE = 64; // wType (fp4x2) elements per fractal column

int64_t GetShapeSize(const std::vector<int64_t>& shape)
{
    int64_t size = 1;
    for (auto d : shape) {
        size *= d;
    }
    return size;
}

/**
 * Convert fp16 (half precision, IEEE 754 binary16) to float.
 * fp16: 1 sign + 5 exponent (bias 15) + 10 mantissa bits.
 * fp32: 1 sign + 8 exponent (bias 127) + 23 mantissa bits.
 */
float Fp16ToFloat(uint16_t h)
{
    uint32_t sign = (uint32_t)(h >> 15) << 31;
    uint32_t exp16 = (h >> 10) & 0x1F;
    uint32_t mant16 = h & 0x3FF;

    uint32_t exp32, mant32;

    if (exp16 == 0) {
        if (mant16 == 0) {
            // Zero
            exp32 = 0;
            mant32 = 0;
        } else {
            // Subnormal fp16 → normalize to fp32
            exp32 = 127 - 14; // 113
            mant32 = mant16 << 13;
            // Normalize: shift mantissa until implicit leading 1
            while (!(mant32 & (1u << 23))) {
                mant32 <<= 1;
                exp32--;
            }
            mant32 &= 0x7FFFFFu; // Remove implicit leading 1
        }
    } else if (exp16 == 31) {
        // Inf or NaN
        exp32 = 255;
        mant32 = mant16 << 13;
    } else {
        // Normal number: rebias exponent from bias-15 to bias-127
        exp32 = exp16 + (127 - 15);
        mant32 = mant16 << 13;
    }

    uint32_t f = sign | (exp32 << 23) | mant32;
    float result;
    std::memcpy(&result, &f, sizeof(result));
    return result;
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

// Helper: allocate device memory and copy host data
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
 * Convert ND layout to Fractal NZ layout for the weight matrix (x2/B).
 *
 * ND shape: (rows=N, cols=K_fp4) in fp4, stored as (N, K_fp4/2) in bytes.
 * NZ layout: (outer_K, outer_N, inner_N=16, inner_K=64) in wType (fp4x2).
 *
 * Mapping: ND(n, k_fp4) → NZ offset in wType elements:
 *   k_w = k_fp4 / 2
 *   outer_k = k_w / C0_SIZE
 *   outer_n = n / BLOCK_CUBE
 *   inner_n = n % BLOCK_CUBE
 *   inner_k = k_w % C0_SIZE
 *   offset = outer_k * (nAlign * C0_SIZE) + outer_n * (BLOCK_CUBE * C0_SIZE)
 *          + inner_n * C0_SIZE + inner_k
 */
std::vector<uint8_t> ConvertNdToNz(const std::vector<uint8_t>& ndData, int rows, int cols_fp4)
{
    int K_w = cols_fp4 / 2; // number of wType (fp4x2) elements per row
    int nAlign = ((rows + BLOCK_CUBE - 1) / BLOCK_CUBE) * BLOCK_CUBE;

    // Total wType elements in NZ layout
    int outerK = (K_w + C0_SIZE - 1) / C0_SIZE;
    int outerN = (rows + BLOCK_CUBE - 1) / BLOCK_CUBE;
    int totalWType = outerK * outerN * BLOCK_CUBE * C0_SIZE;

    std::vector<uint8_t> nzData(totalWType, 0);

    for (int n = 0; n < rows; n++) {
        for (int kw = 0; kw < K_w; kw++) {
            // Source: ND layout, one byte = one wType element
            int srcIdx = n * K_w + kw;
            uint8_t byte = ndData[srcIdx];

            // Destination: NZ layout
            int outer_k = kw / C0_SIZE;
            int outer_n = n / BLOCK_CUBE;
            int inner_n = n % BLOCK_CUBE;
            int inner_k = kw % C0_SIZE;

            int dstIdx = outer_k * (nAlign * C0_SIZE)
                       + outer_n * (BLOCK_CUBE * C0_SIZE)
                       + inner_n * C0_SIZE
                       + inner_k;

            nzData[dstIdx] = byte;
        }
    }

    printf("ND→NZ conversion: ND(%d, %d) → NZ(%d, %d, %d, %d) = %d wType elements\n",
           rows, cols_fp4, outerK, outerN, BLOCK_CUBE, C0_SIZE, totalWType);

    return nzData;
}

/**
 * Compute golden reference: y = x1 * x2^T (since transB=true)
 * All inputs are fp4 1.0 with scale 1.0, so y[m][n] = K * 1.0 * 1.0 = K.
 * Output type is fp16.
 */
std::vector<float> ComputeGolden()
{
    std::vector<float> golden(M * N);
    for (int m = 0; m < M; m++) {
        for (int n = 0; n < N; n++) {
            // sum_k(x1[m][k] * x2[n][k]) = sum_k(1.0 * 1.0) = K
            golden[m * N + n] = static_cast<float>(K);
        }
    }
    return golden;
}

/**
 * Compare fp16 output against fp32 golden.
 * Returns number of mismatches.
 */
int CompareOutput(
    const std::vector<uint16_t>& actual, const std::vector<float>& golden,
    float rtol, float atol, int maxPrint)
{
    int mismatch = 0;
    float maxRelErr = 0.0f;
    float maxAbsErr = 0.0f;

    for (size_t i = 0; i < actual.size(); i++) {
        // Convert fp16 to float using proper conversion
        float actVal = Fp16ToFloat(actual[i]);

        float expVal = golden[i];
        float absErr = std::fabs(actVal - expVal);
        float relErr = (expVal != 0.0f) ? absErr / std::fabs(expVal) : absErr;

        maxAbsErr = std::max(maxAbsErr, absErr);
        maxRelErr = std::max(maxRelErr, relErr);

        if (absErr > atol && relErr > rtol) {
            if (mismatch < maxPrint) {
                int row = i / N;
                int col = i % N;
                printf("  MISMATCH[%d,%d]: expected=%.2f, actual=%.2f, absErr=%.4f, relErr=%.4f\n",
                       row, col, expVal, actVal, absErr, relErr);
            }
            mismatch++;
        }
    }

    printf("Verification: total=%ld, mismatch=%d, maxAbsErr=%.4f, maxRelErr=%.6f\n",
           (long)actual.size(), mismatch, maxAbsErr, maxRelErr);
    return mismatch;
}

void RunTest(int32_t deviceId, aclrtStream stream)
{
    int ret = 0;

    // ========================================================================
    // 1. Generate host data
    // ========================================================================
    std::vector<int64_t> x1Shape = {M, K};
    std::vector<int64_t> x2Shape = {N, K}; // transB=true, so x2 is [N, K]
    std::vector<int64_t> outShape = {M, N};
    std::vector<int64_t> x1Level0ScaleShape = {M, K / LEVEL0_GROUP_SIZE};
    std::vector<int64_t> x1Level1ScaleShape = {M, K / LEVEL1_GROUP_SIZE / 2, 2};
    std::vector<int64_t> x2Level0ScaleShape = {K / LEVEL0_GROUP_SIZE, N};
    std::vector<int64_t> x2Level1ScaleShape = {N, K / LEVEL1_GROUP_SIZE / 2, 2};

    // x1: MxFP4 E2M1 in ND format, [M, K], each byte holds 2 fp4 values
    std::vector<uint8_t> x1Host(GetShapeSize(x1Shape) / 2, FP4_ONE);

    // x2: MxFP4 E2M1 in ND format, [N, K], each byte holds 2 fp4 values
    std::vector<uint8_t> x2NdHost(GetShapeSize(x2Shape) / 2, FP4_ONE);

    // Convert x2 from ND to NZ format on host
    std::vector<uint8_t> x2NzHost = ConvertNdToNz(x2NdHost, N, K);

    // Scales: all 1.0
    std::vector<float> x1Level0ScaleHost(GetShapeSize(x1Level0ScaleShape), 1.0f);
    std::vector<float> x2Level0ScaleHost(GetShapeSize(x2Level0ScaleShape), 1.0f);
    std::vector<uint8_t> x1Level1ScaleHost(GetShapeSize(x1Level1ScaleShape), E8M0_ONE);
    std::vector<uint8_t> x2Level1ScaleHost(GetShapeSize(x2Level1ScaleShape), E8M0_ONE);
    // Output buffer (fp16)
    std::vector<uint16_t> outHost(GetShapeSize(outShape), 0);

    printf("Data generated: M=%ld, K=%ld, N=%ld\n", (long)M, (long)K, (long)N);

    // ========================================================================
    // 2. Compute tiling
    // ========================================================================
    uint64_t blockDim = 0;
    auto tilingData = ComputeDualLevelQuantBatchMatmulTiling(
        M, K, N, TRANS_A, TRANS_B, HAS_BIAS, LEVEL0_GROUP_SIZE, blockDim);
    printf("Tiling computed: blockDim=%lu\n", blockDim);

    // ========================================================================
    // 3. Allocate device memory and upload data
    // ========================================================================
    void* x1Dev = AllocAndCopy(x1Host);
    void* x2Dev = AllocAndCopy(x2NzHost); // NZ format!
    void* x1L0ScaleDev = AllocAndCopy(x1Level0ScaleHost);
    void* x2L0ScaleDev = AllocAndCopy(x2Level0ScaleHost);
    void* x1L1ScaleDev = AllocAndCopy(x1Level1ScaleHost);
    void* x2L1ScaleDev = AllocAndCopy(x2Level1ScaleHost);

    // Output buffer
    void* outDev = nullptr;
    aclrtMalloc(&outDev, outHost.size() * sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST);

    // Workspace (kernel requires non-null workspace)
    void* workspaceDev = nullptr;
    constexpr size_t WORKSPACE_SIZE = 1024 * 1024; // 1MB
    aclrtMalloc(&workspaceDev, WORKSPACE_SIZE, ACL_MEM_MALLOC_HUGE_FIRST);

    printf("Device memory allocated, launching kernel...\n");

    // ========================================================================
    // 4. Launch kernel via launcher wrapper (<<<>>> is inside the launcher)
    // ========================================================================
    launch_dual_level_quant_batch_matmul_fp16(
        (uint8_t*)x1Dev,
        (uint8_t*)x2Dev,
        (uint8_t*)x1L0ScaleDev,
        (uint8_t*)x1L1ScaleDev,
        (uint8_t*)x2L0ScaleDev,
        (uint8_t*)x2L1ScaleDev,
        nullptr, // no bias
        (uint8_t*)outDev,
        (uint8_t*)workspaceDev,
        tilingData,
        static_cast<uint32_t>(tilingData.usedCoreNum),
        stream);

    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, throw std::runtime_error("Kernel execution failed"));
    printf("Kernel executed successfully.\n");

    // ========================================================================
    // 5. Copy result back and verify against golden
    // ========================================================================
    aclrtMemcpy(outHost.data(), outHost.size() * sizeof(uint16_t),
                outDev, outHost.size() * sizeof(uint16_t), ACL_MEMCPY_DEVICE_TO_HOST);

    // Compute golden reference
    auto golden = ComputeGolden();

    // Compare output
    // For fp16 with K=1024 accumulation, allow ~1% relative tolerance
    int mismatches = CompareOutput(outHost, golden, 0.02f, 1.0f, 10);

    if (mismatches == 0) {
        printf("\n✓ PASS: All %ld output elements match golden reference!\n", (long)outHost.size());
    } else {
        printf("\n✗ FAIL: %d/%ld output elements mismatch golden reference.\n",
               mismatches, (long)outHost.size());
    }

    // Print first 4x4 output block
    printf("First 4x4 output block (expected: %.1f):\n", (float)K);
    for (int i = 0; i < std::min(4L, M); i++) {
        printf("  [");
        for (int j = 0; j < std::min(4L, N); j++) {
            float fval = Fp16ToFloat(outHost[i * N + j]);
            printf("%.1f%s", fval, j < std::min(4L, N) - 1 ? ", " : "");
        }
        printf("]\n");
    }

    // Debug: print raw fp16 hex of first 8 elements
    printf("Raw fp16 hex (first 8 elements): ");
    for (int i = 0; i < 8 && i < (int)outHost.size(); i++) {
        printf("0x%04X ", outHost[i]);
    }
    printf("\n");

    // Cleanup
    aclrtFree(x1Dev);
    aclrtFree(x2Dev);
    aclrtFree(x1L0ScaleDev);
    aclrtFree(x2L0ScaleDev);
    aclrtFree(x1L1ScaleDev);
    aclrtFree(x2L1ScaleDev);
    aclrtFree(outDev);
    aclrtFree(workspaceDev);
}

} // namespace

int main()
{
    int32_t deviceId = 0;
    aclrtStream stream = nullptr;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == 0, LOG_PRINT("Init failed. ERROR: %d\n", ret); return ret);

    try {
        RunTest(deviceId, stream);
    } catch (const std::exception& ex) {
        std::cerr << "ERROR: " << ex.what() << std::endl;
        ret = 1;
    }

    Finalize(deviceId, stream);
    return ret;
}
