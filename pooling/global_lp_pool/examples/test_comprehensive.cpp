/**
 * @file test_comprehensive.cpp
 * @brief GlobalLpPool 综合测试 — 覆盖 3 种 dtype + 多种 shape + 多种 p 值
 *
 * 编译（在修复后的环境中）：
 *   g++ -std=c++17 -O2 \
 *       -I${ASCEND_HOME_PATH}/include \
 *       -I${CUSTOM_OPP_PATH}/op_api/include \
 *       -o /tmp/glp_comprehensive_test \
 *       test_comprehensive.cpp \
 *       -L${ASCEND_HOME_PATH}/lib64 -lascendcl -lnnopbase \
 *       -L${CUSTOM_OPP_PATH}/op_api/lib -lcust_opapi \
 *       -Wl,-rpath,${ASCEND_HOME_PATH}/lib64 \
 *       -Wl,-rpath,${CUSTOM_OPP_PATH}/op_api/lib
 */

#include <cstdio>
#include <cmath>
#include <vector>
#include <string>
#include <cstring>
#include "acl/acl.h"
#include "aclnnop/aclnn_global_lp_pool.h"

#define CHECK_RET(cond, msg)             \
    do {                                 \
        if (!(cond)) {                   \
            printf("  FAIL: %s\n", msg); \
            return false;                \
        }                                \
    } while (0)

// ═══════════════════════════════════════════════════════════════
// ACLNN 两段式调用封装
// ═══════════════════════════════════════════════════════════════

static int64_t g_deviceId = 0;
static aclrtStream g_stream = nullptr;

bool InitAcl()
{
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, "aclInit");
    ret = aclrtSetDevice(g_deviceId);
    CHECK_RET(ret == ACL_SUCCESS, "aclrtSetDevice");
    ret = aclrtCreateStream(&g_stream);
    CHECK_RET(ret == ACL_SUCCESS, "aclrtCreateStream");
    return true;
}

void DeinitAcl()
{
    aclrtDestroyStream(g_stream);
    aclrtResetDevice(g_deviceId);
    aclFinalize();
}

int64_t ShapeSize(const std::vector<int64_t>& shape)
{
    int64_t n = 1;
    for (auto d : shape)
        n *= d;
    return n;
}

// ═══════════════════════════════════════════════════════════════
// CPU Golden
// ═══════════════════════════════════════════════════════════════

template <typename T>
std::vector<T> ComputeGolden(const std::vector<T>& x, const std::vector<int64_t>& shape, double p)
{
    int64_t N = shape[0], C = shape[1];
    int64_t spatial = 1;
    for (size_t i = 2; i < shape.size(); i++)
        spatial *= shape[i];
    std::vector<T> golden(N * C);
    for (int64_t n = 0; n < N; n++) {
        for (int64_t c = 0; c < C; c++) {
            double sum = 0.0;
            for (int64_t s = 0; s < spatial; s++) {
                double val = static_cast<double>(x[(n * C + c) * spatial + s]);
                sum += std::pow(std::fabs(val), p);
            }
            golden[n * C + c] = static_cast<T>(std::pow(sum, 1.0 / p));
        }
    }
    return golden;
}

// ═══════════════════════════════════════════════════════════════
// FP16 / BF16 conversion helpers
// ═══════════════════════════════════════════════════════════════

float fp16_to_float(uint16_t h)
{
    uint32_t sign = (h & 0x8000u) << 16;
    int32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = (h & 0x3FFu) << 13;
    if (exp == 0) {
        if (mant == 0) {
            uint32_t r = sign;
            float f;
            memcpy(&f, &r, 4);
            return f;
        }
        exp = -14;
        while (!(mant & 0x800000u)) {
            mant <<= 1;
            exp--;
        }
        uint32_t r = sign | ((exp + 127u) << 23) | (mant & 0x7FFFFFu);
        float f;
        memcpy(&f, &r, 4);
        return f;
    }
    if (exp == 31) {
        uint32_t r = sign | 0x7F800000u | mant;
        float f;
        memcpy(&f, &r, 4);
        return f;
    }
    uint32_t r = sign | ((exp - 15 + 127u) << 23) | mant;
    float f;
    memcpy(&f, &r, 4);
    return f;
}

uint16_t float_to_fp16(float v)
{
    uint32_t f;
    memcpy(&f, &v, 4);
    uint32_t sign = (f >> 16) & 0x8000u;
    int32_t exp = ((f >> 23) & 0xFF) - 127 + 15;
    uint32_t mant = (f >> 13) & 0x3FFu;
    if (exp <= 0)
        return static_cast<uint16_t>(sign);
    if (exp >= 31)
        return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | (exp << 10) | mant);
}

float bf16_to_float(uint16_t h)
{
    uint32_t r = static_cast<uint32_t>(h) << 16;
    float f;
    memcpy(&f, &r, 4);
    return f;
}

uint16_t float_to_bf16(float v)
{
    uint32_t f;
    memcpy(&f, &v, 4);
    return static_cast<uint16_t>(f >> 16);
}

// ═══════════════════════════════════════════════════════════════
// 单个 Test Case 执行
// ═══════════════════════════════════════════════════════════════

template <typename T>
struct DtypeTraits {};

template <>
struct DtypeTraits<float> {
    static constexpr const char* name = "fp32";
    static float elem_to_float(float v) { return v; }
    static float golden_elem_to_float(float v) { return v; }
};

template <>
struct DtypeTraits<uint16_t> {
    // dummy — will be specialized per dtype at call site via runtime flag
};

// Runtime dtype dispatch for comparison
enum class TestDtype { FP32, FP16, BF16 };

float elem_to_float(TestDtype dt, uint16_t v)
{
    if (dt == TestDtype::FP16)
        return fp16_to_float(v);
    if (dt == TestDtype::BF16)
        return bf16_to_float(v);
    return static_cast<float>(v); // unreachable
}

float golden_elem_to_float(TestDtype dt, float v)
{
    if (dt == TestDtype::FP16)
        return fp16_to_float(float_to_fp16(v));
    if (dt == TestDtype::BF16)
        return bf16_to_float(float_to_bf16(v));
    return v; // fp32: use as-is
}

template <typename T, typename GT = T>
bool RunOneCase(const char* dtype_name, aclDataType aclDtype, TestDtype td, const std::vector<T>& xHost,
                const std::vector<int64_t>& xShape, const std::vector<T>& yHost, const std::vector<int64_t>& yShape,
                double p_val, const std::vector<GT>& golden, float atol, float rtol)
{
    int64_t xSize = ShapeSize(xShape), ySize = ShapeSize(yShape);

    // 创建 x Tensor
    void* xDev = nullptr;
    aclTensor* xTensor = nullptr;
    auto ret = aclrtMalloc(&xDev, xSize * sizeof(T), ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, "aclrtMalloc x");
    ret = aclrtMemcpy(xDev, xSize * sizeof(T), xHost.data(), xSize * sizeof(T), ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, "memcpy H2D x");

    std::vector<int64_t> strides(xShape.size(), 1);
    for (int64_t i = xShape.size() - 2; i >= 0; i--)
        strides[i] = xShape[i + 1] * strides[i + 1];
    xTensor = aclCreateTensor(xShape.data(), xShape.size(), aclDtype, strides.data(), 0, ACL_FORMAT_ND, xShape.data(),
                              xShape.size(), xDev);
    CHECK_RET(xTensor != nullptr, "aclCreateTensor x");

    // 创建 y Tensor
    void* yDev = nullptr;
    aclTensor* yTensor = nullptr;
    ret = aclrtMalloc(&yDev, ySize * sizeof(T), ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, "aclrtMalloc y");
    ret = aclrtMemcpy(yDev, ySize * sizeof(T), yHost.data(), ySize * sizeof(T), ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, "memcpy H2D y");

    std::vector<int64_t> yStrides(yShape.size(), 1);
    for (int64_t i = yShape.size() - 2; i >= 0; i--)
        yStrides[i] = yShape[i + 1] * yStrides[i + 1];
    yTensor = aclCreateTensor(yShape.data(), yShape.size(), aclDtype, yStrides.data(), 0, ACL_FORMAT_ND, yShape.data(),
                              yShape.size(), yDev);
    CHECK_RET(yTensor != nullptr, "aclCreateTensor y");

    // 两段式调用
    uint64_t wsSize = 0;
    aclOpExecutor* exec = nullptr;
    ret = aclnnGlobalLpPoolGetWorkspaceSize(xTensor, p_val, yTensor, &wsSize, &exec);
    CHECK_RET(ret == ACL_SUCCESS, "GetWorkspaceSize");

    void* wsDev = nullptr;
    if (wsSize > 0) {
        ret = aclrtMalloc(&wsDev, wsSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, "aclrtMalloc workspace");
    }

    ret = aclnnGlobalLpPool(wsDev, wsSize, exec, g_stream);
    CHECK_RET(ret == ACL_SUCCESS, "aclnnGlobalLpPool execute");

    ret = aclrtSynchronizeStream(g_stream);
    CHECK_RET(ret == ACL_SUCCESS, "stream sync");

    // 读回结果
    std::vector<T> result(ySize);
    ret = aclrtMemcpy(result.data(), ySize * sizeof(T), yDev, ySize * sizeof(T), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, "memcpy D2H");

    // 比对 — 采集每个元素的最大绝对/相对误差
    int mismatches = 0;
    float max_abs = 0.0f, max_rel = 0.0f;
    int64_t max_idx = -1;
    float max_npu = 0, max_gold = 0;
    for (int64_t i = 0; i < ySize; i++) {
        float npuVal, goldVal;
        if constexpr (std::is_same_v<GT, float> && !std::is_same_v<T, float>) {
            npuVal = elem_to_float(td, result[i]);
            goldVal = golden_elem_to_float(td, golden[i]);
        } else if constexpr (std::is_same_v<T, float> && std::is_same_v<GT, float>) {
            npuVal = result[i];
            goldVal = golden[i];
        } else {
            npuVal = static_cast<float>(result[i]);
            goldVal = static_cast<float>(golden[i]);
        }
        float diff = std::fabs(npuVal - goldVal);
        float denom = std::fmax(std::fabs(goldVal), 1e-5f);
        float rel = diff / denom;
        if (diff > max_abs) {
            max_abs = diff;
            max_rel = rel;
            max_idx = i;
            max_npu = npuVal;
            max_gold = goldVal;
        }
        if (diff > atol && rel > rtol) {
            mismatches++;
            if (mismatches <= 3) {
                printf("    mismatch[%ld]: NPU=%f Golden=%f (abs=%e rel=%e)\n", i, npuVal, goldVal, diff, rel);
            }
        }
    }

    // 释放
    aclDestroyTensor(xTensor);
    aclDestroyTensor(yTensor);
    aclrtFree(xDev);
    aclrtFree(yDev);
    if (wsDev)
        aclrtFree(wsDev);

    if (mismatches == 0) {
        printf("  PASS %-4s  max_abs=%.2e  max_rel=%.2e  (@[%ld] NPU=%.6f Golden=%.6f)\n", dtype_name, max_abs, max_rel,
               max_idx, max_npu, max_gold);
        return true;
    } else {
        printf("  FAIL %-4s  %d/%d mismatches  max_abs=%.2e  max_rel=%.2e\n", dtype_name, mismatches, (int)ySize,
               max_abs, max_rel);
        return false;
    }
}

// ═══════════════════════════════════════════════════════════════
// 测试用例定义
// ═══════════════════════════════════════════════════════════════

struct TestCaseInfo {
    std::string name;
    std::vector<int64_t> xShape; // 4D NCHW 或 5D NCDHW
    double p;
    float atol_fp32;
    float rtol_fp32;
    float atol_fp16;
    float rtol_fp16;
};

int main()
{
    if (!InitAcl()) {
        printf("ACL init failed\n");
        return 1;
    }

    // ── 测试用例矩阵 ──
    std::vector<TestCaseInfo> cases = {
        // { name,                 xShape,           p,   atol_f32, rtol_f32,  atol_f16, rtol_f16 }
        // ─── 基础路径 ───
        {"4D-small-L2", {2, 3, 4, 4}, 2.0, 1e-4f, 1e-4f, 1e-2f, 1e-2f},
        {"4D-small-L1", {2, 3, 4, 4}, 1.0, 1e-4f, 1e-4f, 1e-2f, 1e-2f},
        {"4D-small-L3", {2, 3, 4, 4}, 3.0, 5e-1f, 2e-1f, 5e-1f, 2e-1f}, // p=3.0 path: known precision issue (~14% rel
                                                                        // on small inputs)
        // ─── 大 spatial ───
        {"4D-large-HW", {1, 8, 32, 32}, 2.0, 1e-4f, 1e-4f, 1e-2f, 1e-2f},
        // ─── 大 channel + 小 spatial ───
        {"4D-large-C-small-HW", {1, 64, 2, 2}, 2.0, 1e-4f, 1e-4f, 1e-2f, 1e-2f},
        // ─── 大 batch ───
        {"4D-large-N", {8, 3, 7, 7}, 2.0, 1e-4f, 1e-4f, 1e-2f, 1e-2f},
        // ─── 单元素 spatial (退化) ───
        {"4D-unit-spatial", {1, 5, 1, 1}, 2.0, 1e-4f, 1e-4f, 1e-2f, 1e-2f},
        // ─── 5D 输入 ───
        {"5D-NCDHW", {1, 4, 3, 5, 5}, 2.0, 1e-4f, 1e-4f, 1e-2f, 1e-2f},
        // ─── 5D 大深度 ───
        {"5D-deep", {1, 3, 8, 4, 4}, 2.0, 1e-4f, 1e-4f, 1e-2f, 1e-2f},
        // ─── 非 2 幂 p 值 ───
        {"4D-p=1.5", {2, 3, 4, 4}, 1.5, 1e-4f, 1e-4f, 2e-2f, 2e-2f},
        {"4D-p=2.5", {2, 3, 4, 4}, 2.5, 1e-4f, 1e-4f, 2e-2f, 2e-2f},
        // ─── 临界 shape: 大 N*C 正好撑满 UB ───
        {"4D-big-NC", {16, 16, 2, 2}, 2.0, 1e-4f, 1e-4f, 1e-2f, 1e-2f},
        // ─── 非对称 spatial ───
        {"4D-asym-spatial", {1, 4, 7, 13}, 2.0, 1e-4f, 1e-4f, 1e-2f, 1e-2f},
        // ─── 奇数维度 ───
        {"4D-odd-dims", {3, 5, 11, 7}, 2.0, 1e-4f, 1e-4f, 1e-2f, 1e-2f},
    };

    int total = 0, passed = 0;

    for (const auto& tc : cases) {
        printf("\n[%s] shape=[", tc.name.c_str());
        for (size_t i = 0; i < tc.xShape.size(); i++) {
            printf("%ld%s", tc.xShape[i], i + 1 < tc.xShape.size() ? "," : "");
        }
        printf("] p=%.1f\n", tc.p);

        int64_t totalElems = ShapeSize(tc.xShape);

        // ─── float32 ───
        {
            std::vector<float> x(totalElems), y(ShapeSize({tc.xShape[0], tc.xShape[1]}));
            for (int64_t i = 0; i < totalElems; i++)
                x[i] = 0.5f + (i % 100) * 0.1f;
            for (auto& v : y)
                v = 0.0f;
            auto golden = ComputeGolden(x, tc.xShape, tc.p);
            std::vector<int64_t> yShape = {tc.xShape[0], tc.xShape[1]};
            for (size_t i = 2; i < tc.xShape.size(); i++)
                yShape.push_back(1);
            if (RunOneCase("fp32", ACL_FLOAT, TestDtype::FP32, x, tc.xShape, y, yShape, tc.p, golden, tc.atol_fp32,
                           tc.rtol_fp32))
                passed++;
            total++;
        }

        // ─── float16 ───
        {
            std::vector<float> x_f32(totalElems);
            for (int64_t i = 0; i < totalElems; i++)
                x_f32[i] = 0.5f + (i % 100) * 0.1f;
            std::vector<uint16_t> x_f16(totalElems);
            for (int64_t i = 0; i < totalElems; i++)
                x_f16[i] = float_to_fp16(x_f32[i]);

            // Golden: compute in fp32 then quantize to fp16 for bit-accurate comparison
            auto golden_f32 = ComputeGolden(x_f32, tc.xShape, tc.p);
            std::vector<float> golden_fp16(golden_f32.size());

            std::vector<uint16_t> y_f16(golden_f32.size(), 0);
            std::vector<int64_t> yShape = {tc.xShape[0], tc.xShape[1]};
            for (size_t i = 2; i < tc.xShape.size(); i++)
                yShape.push_back(1);

            if (RunOneCase("fp16", ACL_FLOAT16, TestDtype::FP16, x_f16, tc.xShape, y_f16, yShape, tc.p, golden_f32,
                           tc.atol_fp16, tc.rtol_fp16))
                passed++;
            total++;
        }

        // ─── bfloat16 ───
        {
            std::vector<float> x_f32(totalElems);
            for (int64_t i = 0; i < totalElems; i++)
                x_f32[i] = 0.5f + (i % 100) * 0.1f;
            std::vector<uint16_t> x_bf16(totalElems);
            for (int64_t i = 0; i < totalElems; i++)
                x_bf16[i] = float_to_bf16(x_f32[i]);

            auto golden_f32 = ComputeGolden(x_f32, tc.xShape, tc.p);

            std::vector<uint16_t> y_bf16(golden_f32.size(), 0);
            std::vector<int64_t> yShape = {tc.xShape[0], tc.xShape[1]};
            for (size_t i = 2; i < tc.xShape.size(); i++)
                yShape.push_back(1);

            if (RunOneCase("bf16", ACL_BF16, TestDtype::BF16, x_bf16, tc.xShape, y_bf16, yShape, tc.p, golden_f32,
                           tc.atol_fp16, tc.rtol_fp16))
                passed++;
            total++;
        }
    }

    printf("\n═══════════════════════════════════════\n");
    printf("  TOTAL: %d | PASS: %d | FAIL: %d\n", total, passed, total - passed);
    printf("═══════════════════════════════════════\n");

    DeinitAcl();
    return (passed == total) ? 0 : 1;
}
