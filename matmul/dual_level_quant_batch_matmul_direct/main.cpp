/**
 * main.cpp
 *
 * Standalone host driver for dual_level_quant_batch_matmul <<<>>> direct-invoke.
 * Tests MxFP4 x MxFP4 matmul with weight NZ format on DAV_3510.
 *
 * Flow:
 *   1. ACL init
 *   2. Generate random host data (fp4 E2M1, random e8m0 scales, random float scales)
 *   3. Host-side ND→NZ format conversion for x2 (weight)
 *   4. Compute tiling via standalone ASW algorithm
 *   5. Allocate device memory + H2D copy
 *   6. Launch kernel via launcher wrapper (<<<>>> inside)
 *   7. D2H copy + golden verification with full dequant reference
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

// Problem dimensions
constexpr int64_t M = 256;
constexpr int64_t K = 1024;
constexpr int64_t N = 512;
constexpr int64_t LEVEL0_GROUP_SIZE = 512;
constexpr int64_t LEVEL1_GROUP_SIZE = 32;
constexpr bool TRANS_A = false;
constexpr bool TRANS_B = true;

// NZ layout constants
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
 * fp16 → float conversion (IEEE 754 binary16 → binary32).
 */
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

/**
 * float → fp16 conversion (for golden clamping).
 */
uint16_t FloatToFp16(float val)
{
    uint32_t f;
    std::memcpy(&f, &val, sizeof(f));
    uint32_t sign = (f >> 31) & 1;
    int32_t exp32 = (int32_t)((f >> 23) & 0xFF) - 127;
    uint32_t mant32 = f & 0x7FFFFF;

    uint16_t h;
    if (exp32 > 15) {
        // Overflow → Inf
        h = (uint16_t)((sign << 15) | (0x1F << 10));
    } else if (exp32 < -14) {
        // Underflow → zero (or subnormal, simplify to 0)
        h = (uint16_t)(sign << 15);
    } else {
        uint32_t exp16 = (uint32_t)(exp32 + 15);
        uint32_t mant16 = mant32 >> 13;
        h = (uint16_t)((sign << 15) | (exp16 << 10) | mant16);
    }
    return h;
}

/**
 * Decode a single fp4 E2M1 nibble to float.
 * E2M1 format: sign(1) | exp(2) | mant(1), bias=1
 * Table: 0000=0, 0001=0.5, 0010=1.0, 0011=1.5, 0100=2.0, 0101=3.0, 0110=4.0, 0111=6.0
 */
float DecodeFp4E2M1(uint8_t nibble)
{
    static constexpr float table[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    float val = table[nibble & 0x7];
    return (nibble & 0x8) ? -val : val;
}

/**
 * Decode fp8 E8M0 byte to float.
 * E8M0 format: exp(8), bias=127, no mantissa. value = 2^(exp - 127)
 * Special: exp=0 → 0 (or denorm), exp=255 → NaN/Inf
 */
float DecodeFp8E8M0(uint8_t byte)
{
    if (byte == 0) return 0.0f;
    if (byte == 255) return 1.0f; // treat NaN as 1.0 for simplicity
    int exp = (int)byte - 127;
    // Compute 2^exp manually to avoid libm dependency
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

/**
 * Generate random fp4 data packed as bytes (2 fp4 per byte).
 * High nibble = first element, low nibble = second element.
 * Uses a restricted subset of fp4 values to avoid overflow in accumulation.
 */
std::vector<uint8_t> GenerateRandomFp4(int rows, int cols, std::mt19937& rng)
{
    // Use values: 0, 0.5, 1.0, -0.5, -1.0, 1.5, -1.5, 2.0
    // Nibbles:   0000, 0001, 0010, 1001, 1010, 0011, 1011, 0100
    static constexpr uint8_t nibbles[] = {0x0, 0x1, 0x2, 0x9, 0xA, 0x3, 0xB, 0x4};
    std::uniform_int_distribution<int> dist(0, 7);

    int totalBytes = rows * cols / 2;
    std::vector<uint8_t> data(totalBytes);
    for (int i = 0; i < totalBytes; i++) {
        uint8_t hi = nibbles[dist(rng)];
        uint8_t lo = nibbles[dist(rng)];
        data[i] = (hi << 4) | lo;
    }
    return data;
}

/**
 * Generate all-1.0 fp8 E8M0 scale data (byte = 127 → 2^0 = 1.0).
 */
std::vector<uint8_t> GenerateOnesE8M0(int count)
{
    return std::vector<uint8_t>(count, 127);
}

/**
 * Generate all-1.0 float scales.
 */
std::vector<float> GenerateOnesFloat(int count)
{
    return std::vector<float>(count, 1.0f);
}

/**
 * Generate random fp8 E8M0 scale data.
 * Restricts exponents to a small range around 1.0 to avoid overflow/underflow.
 * Biases range: [125, 129] → values [0.25, 0.5, 1.0, 2.0, 4.0]
 */
std::vector<uint8_t> GenerateRandomE8M0(int count, std::mt19937& rng)
{
    std::uniform_int_distribution<int> dist(-2, 2); // exponent offset from 127
    std::vector<uint8_t> data(count);
    for (int i = 0; i < count; i++) {
        data[i] = (uint8_t)(127 + dist(rng));
    }
    return data;
}

/**
 * Generate random float level0 scales close to 1.0.
 * Range: [0.5, 1.5]
 */
std::vector<float> GenerateRandomFloatScales(int count, std::mt19937& rng)
{
    std::uniform_real_distribution<float> dist(0.5f, 1.5f);
    std::vector<float> data(count);
    for (int i = 0; i < count; i++) {
        data[i] = dist(rng);
    }
    return data;
}

/**
 * Decode fp4 data to float matrix.
 * data is packed: byte[i] = (fp4[row*K + k*2] << 4) | fp4[row*K + k*2 + 1]
 */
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
 *
 * NZ layout (from kernel GlobalTensor<fp4x2_e2m1_t> pointer arithmetic):
 *   byte_offset = (k/64) * (N * 32) + n * 32 + (k%64) / 2
 *
 * Each K-strip covers 64 fp4 elements (32 bytes), each N-position has 32 bytes.
 * ND byte at (n, kw) where kw=k/2 maps to NZ byte at:
 *   (kw/32) * (N*32) + n * 32 + (kw%32)
 */
std::vector<uint8_t> ConvertNdToNz(const std::vector<uint8_t>& ndData, int rows, int cols_fp4)
{
    int K_w = cols_fp4 / 2; // bytes per row in ND
    int stripSizeBytes = rows * 32; // bytes per K-strip = N * 32
    int totalBytes = (cols_fp4 / 64) * stripSizeBytes; // K-strips * bytes per strip

    std::vector<uint8_t> nzData(totalBytes, 0);

    for (int n = 0; n < rows; n++) {
        for (int kw = 0; kw < K_w; kw++) {
            int srcIdx = n * K_w + kw;
            int kStrip = kw / 32;       // which K-strip (32 bytes = 64 fp4)
            int kwInStrip = kw % 32;    // byte within K-strip

            int dstIdx = kStrip * stripSizeBytes + n * 32 + kwInStrip;
            nzData[dstIdx] = ndData[srcIdx];
        }
    }

    printf("ND→NZ conversion: ND(%d, %d) → NZ(%d strips × %d bytes) = %d total bytes\n",
           rows, cols_fp4, cols_fp4 / 64, stripSizeBytes, totalBytes);
    return nzData;
}

/**
 * Compute golden reference with full dual-level dequantization.
 *
 * The kernel computes (for transA=false, transB=true):
 *   y[m][n] = sum_k { x1[m][k] * x2[n][k] * l1_scale_x1[m][k_l1_group] * l1_scale_x2[n][k_l1_group] }
 *             * l0_scale_x1[m][k_l0_group] * l0_scale_x2[k_l0_group][n]
 *
 * The anti-quantization applies level1 scales per 32-element group inside the Mmad,
 * then level0 scales per 512-element group during vector post-processing.
 *
 * Level1 scales layout: [rows, K/64, 2] in e8m0 bytes
 *   - K/64 = K / (LEVEL1_GROUP_SIZE * 2)  because 2 fp4 per byte
 *   - The trailing '2' dimension stores 2 e8m0 values per pair
 *   - Scale for element k: x1Level1Scale[m * (K/64) * 2 + (k/32) + (k%32 >= 16 ? 1 : 0)]
 *     Actually, the 2-element grouping covers pairs of level1 groups in the packed storage.
 *
 * For the golden, we compute the exact same accumulation order as the kernel.
 */
std::vector<float> ComputeGolden(
    const std::vector<float>& x1Float,   // [M, K] decoded fp4
    const std::vector<float>& x2Float,   // [N, K] decoded fp4
    const std::vector<uint8_t>& x1L1Scale, // [M, K/64, 2] e8m0
    const std::vector<uint8_t>& x2L1Scale, // [N, K/64, 2] e8m0
    const std::vector<float>& x1L0Scale,   // [M, K/L0GROUP]
    const std::vector<float>& x2L0Scale)   // [K/L0GROUP, N]
{
    int l1GroupsPerRow = K / LEVEL1_GROUP_SIZE;       // 32
    int l1ScalePairs = l1GroupsPerRow / 2;             // 16  (pairs of level1 groups per row)
    int l0GroupsPerRow = K / LEVEL0_GROUP_SIZE;       // 2

    std::vector<float> golden(M * N, 0.0f);

    for (int m = 0; m < M; m++) {
        for (int n = 0; n < N; n++) {
            // Accumulate over K in level0-group granularity
            float accL0 = 0.0f;

            for (int l0g = 0; l0g < l0GroupsPerRow; l0g++) {
                int kStart = l0g * LEVEL0_GROUP_SIZE;
                int kEnd = kStart + LEVEL0_GROUP_SIZE;

                // Within each level0 group, accumulate with level1 scaling
                float accL1 = 0.0f;
                for (int l1g = kStart / LEVEL1_GROUP_SIZE; l1g < kEnd / LEVEL1_GROUP_SIZE; l1g++) {
                    int lkStart = l1g * LEVEL1_GROUP_SIZE;
                    int lkEnd = lkStart + LEVEL1_GROUP_SIZE;

                    int pairIdx = l1g / 2;
                    int whichInPair = l1g % 2;

                    float x1Scale = DecodeFp8E8M0(x1L1Scale[m * l1ScalePairs * 2 + pairIdx * 2 + whichInPair]);
                    float x2Scale = DecodeFp8E8M0(x2L1Scale[n * l1ScalePairs * 2 + pairIdx * 2 + whichInPair]);

                    // Accumulate within level1 group, then scale independently
                    float rawSum = 0.0f;
                    for (int k = lkStart; k < lkEnd; k++) {
                        rawSum += x1Float[m * K + k] * x2Float[n * K + k];
                    }
                    accL1 += rawSum * x1Scale * x2Scale;
                }

                // Apply level0 scales
                float x1L0 = x1L0Scale[m * l0GroupsPerRow + l0g];
                float x2L0 = x2L0Scale[l0g * N + n];
                accL0 += accL1 * x1L0 * x2L0;
            }

            golden[m * N + n] = accL0;
        }
    }

    return golden;
}

/**
 * Compare fp16 output against fp32 golden.
 */
int CompareOutput(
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
                int row = i / N;
                int col = i % N;
                printf("  MISMATCH[%d,%d]: expected=%.4f, actual=%.4f, absErr=%.4f, relErr=%.6f\n",
                       row, col, expVal, actVal, absErr, relErr);
            }
            mismatch++;
        }
    }

    printf("Verification: total=%ld, mismatch=%d, maxAbsErr=%.4f, maxRelErr=%.6f\n",
           (long)actual.size(), mismatch, maxAbsErr, maxRelErr);
    return mismatch;
}

void RunTest(int32_t deviceId, aclrtStream stream, uint32_t seed, bool randomScales)
{
    int ret = 0;

    std::mt19937 rng(seed);
    printf("=== %s test with seed=%u ===\n", randomScales ? "Random scales" : "Unity scales", seed);

    // ========================================================================
    // 1. Generate random host data
    // ========================================================================
    std::vector<int64_t> x1Shape = {M, K};
    std::vector<int64_t> x2Shape = {N, K};
    std::vector<int64_t> outShape = {M, N};
    int l0Groups = K / LEVEL0_GROUP_SIZE;               // 2
    int l1ScalePairs = K / LEVEL1_GROUP_SIZE / 2;       // 16
    std::vector<int64_t> x1Level0ScaleShape = {M, l0Groups};
    std::vector<int64_t> x1Level1ScaleShape = {M, l1ScalePairs, 2};
    std::vector<int64_t> x2Level0ScaleShape = {l0Groups, N};
    std::vector<int64_t> x2Level1ScaleShape = {N, l1ScalePairs, 2};

    // Random fp4 data (always random)
    auto x1Host = GenerateRandomFp4(M, K, rng);
    auto x2NdHost = GenerateRandomFp4(N, K, rng);

    // Scales: random or all-1.0
    std::vector<uint8_t> x1L1ScaleHost, x2L1ScaleHost;
    std::vector<float> x1L0ScaleHost, x2L0ScaleHost;
    if (randomScales) {
        x1L1ScaleHost = GenerateRandomE8M0(GetShapeSize(x1Level1ScaleShape), rng);
        x2L1ScaleHost = GenerateRandomE8M0(GetShapeSize(x2Level1ScaleShape), rng);
        x1L0ScaleHost = GenerateRandomFloatScales(GetShapeSize(x1Level0ScaleShape), rng);
        x2L0ScaleHost = GenerateRandomFloatScales(GetShapeSize(x2Level0ScaleShape), rng);
    } else {
        x1L1ScaleHost = GenerateOnesE8M0(GetShapeSize(x1Level1ScaleShape));
        x2L1ScaleHost = GenerateOnesE8M0(GetShapeSize(x2Level1ScaleShape));
        x1L0ScaleHost = GenerateOnesFloat(GetShapeSize(x1Level0ScaleShape));
        x2L0ScaleHost = GenerateOnesFloat(GetShapeSize(x2Level0ScaleShape));
    }

    // Decode fp4 data to float for golden computation
    auto x1Float = DecodeFp4Matrix(x1Host, M, K);
    auto x2Float = DecodeFp4Matrix(x2NdHost, N, K);

    // Convert x2 from ND to NZ format
    auto x2NzHost = ConvertNdToNz(x2NdHost, N, K);

    // Output buffer
    std::vector<uint16_t> outHost(GetShapeSize(outShape), 0);

    printf("Data generated: M=%ld, K=%ld, N=%ld (random fp4 + %s scales)\n",
           (long)M, (long)K, (long)N, randomScales ? "random" : "unity");

    // ========================================================================
    // 2. Compute golden reference
    // ========================================================================
    auto golden = ComputeGolden(x1Float, x2Float, x1L1ScaleHost, x2L1ScaleHost, x1L0ScaleHost, x2L0ScaleHost);

    // Print golden stats
    float goldenMax = 0, goldenSum = 0;
    for (auto v : golden) { goldenMax = std::max(goldenMax, std::fabs(v)); goldenSum += std::fabs(v); }
    printf("Golden stats: maxAbs=%.4f, meanAbs=%.4f\n", goldenMax, goldenSum / golden.size());

    // ========================================================================
    // 3. Compute tiling
    // ========================================================================
    uint64_t blockDim = 0;
    auto tilingData = ComputeDualLevelQuantBatchMatmulTiling(
        M, K, N, TRANS_A, TRANS_B, LEVEL0_GROUP_SIZE, blockDim);

    // ========================================================================
    // 4. Allocate device memory and upload
    // ========================================================================
    void* x1Dev = AllocAndCopy(x1Host);
    void* x2Dev = AllocAndCopy(x2NzHost);
    void* x1L0ScaleDev = AllocAndCopy(x1L0ScaleHost);
    void* x2L0ScaleDev = AllocAndCopy(x2L0ScaleHost);
    void* x1L1ScaleDev = AllocAndCopy(x1L1ScaleHost);
    void* x2L1ScaleDev = AllocAndCopy(x2L1ScaleHost);

    void* outDev = nullptr;
    aclrtMalloc(&outDev, outHost.size() * sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST);

    void* workspaceDev = nullptr;
    constexpr size_t WORKSPACE_SIZE = 1024 * 1024;
    aclrtMalloc(&workspaceDev, WORKSPACE_SIZE, ACL_MEM_MALLOC_HUGE_FIRST);

    // ========================================================================
    // 5. Launch kernel
    // ========================================================================
    launch_dual_level_quant_batch_matmul_fp16(
        (uint8_t*)x1Dev, (uint8_t*)x2Dev,
        (uint8_t*)x1L0ScaleDev, (uint8_t*)x1L1ScaleDev,
        (uint8_t*)x2L0ScaleDev, (uint8_t*)x2L1ScaleDev,
        (uint8_t*)outDev, (uint8_t*)workspaceDev,
        tilingData, static_cast<uint32_t>(tilingData.usedCoreNum), stream);

    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, throw std::runtime_error("Kernel execution failed"));

    // ========================================================================
    // 6. D2H + verify
    // ========================================================================
    aclrtMemcpy(outHost.data(), outHost.size() * sizeof(uint16_t),
                outDev, outHost.size() * sizeof(uint16_t), ACL_MEMCPY_DEVICE_TO_HOST);

    // fp16 quantization + accumulation across K=1024 with random data:
    // Use 5% relative tolerance and 2.0 absolute tolerance
    int mismatches = CompareOutput(outHost, golden, 0.05f, 2.0f, 10);

    if (mismatches == 0) {
        printf("\n✓ PASS: All %ld output elements match golden reference!\n", (long)outHost.size());
    } else {
        printf("\n✗ FAIL: %d/%ld output elements mismatch golden reference.\n",
               mismatches, (long)outHost.size());
    }

    // Print first 4x4 comparison
    printf("First 4x4 comparison (golden vs actual):\n");
    for (int i = 0; i < 4; i++) {
        printf("  golden: [");
        for (int j = 0; j < 4; j++) printf("%.2f%s", golden[i * N + j], j < 3 ? ", " : "");
        printf("]\n");
        printf("  actual: [");
        for (int j = 0; j < 4; j++) printf("%.2f%s", Fp16ToFloat(outHost[i * N + j]), j < 3 ? ", " : "");
        printf("]\n");
    }

    // Cleanup
    aclrtFree(x1Dev); aclrtFree(x2Dev);
    aclrtFree(x1L0ScaleDev); aclrtFree(x2L0ScaleDev);
    aclrtFree(x1L1ScaleDev); aclrtFree(x2L1ScaleDev);
    aclrtFree(outDev); aclrtFree(workspaceDev);
}

} // namespace

int main()
{
    int32_t deviceId = 0;
    aclrtStream stream = nullptr;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == 0, LOG_PRINT("Init failed. ERROR: %d\n", ret); return ret);

    try {
        // Test 1: Random fp4 data + unity scales (validates fp4 decoding + basic matmul + NZ)
        RunTest(deviceId, stream, 42, false);
        printf("\n");

        // Test 2-4: Random fp4 data + random scales with different seeds
        RunTest(deviceId, stream, 42, true);
        printf("\n");
        RunTest(deviceId, stream, 123, true);
        printf("\n");
        RunTest(deviceId, stream, 7777, true);
    } catch (const std::exception& ex) {
        std::cerr << "ERROR: " << ex.what() << std::endl;
        ret = 1;
    }

    Finalize(deviceId, stream);
    return ret;
}
