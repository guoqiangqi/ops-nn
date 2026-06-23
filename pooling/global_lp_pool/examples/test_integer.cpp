/**
 * @file test_integer.cpp
 * @brief GlobalLpPool 整数输入精度验证 — 输入全为浮点格式的整数，消除量化误差
 *
 * 整数在 fp32 (≤2^24)、fp16 (≤2048)、bf16 (≤256) 范围内精确可表示。
 * 用整数输入可隔离计算路径本身的精度，不受输入量化噪声影响。
 */

#include <cstdio>
#include <cmath>
#include <vector>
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
int64_t ShapeSize(const std::vector<int64_t>& s)
{
    int64_t n = 1;
    for (auto d : s)
        n *= d;
    return n;
}

// ─── fp16 / bf16 conversion ───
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
    uint32_t s = (f >> 16) & 0x8000u;
    int32_t e = ((f >> 23) & 0xFF) - 127 + 15;
    uint32_t m = (f >> 13) & 0x3FFu;
    if (e <= 0)
        return (uint16_t)s;
    if (e >= 31)
        return (uint16_t)(s | 0x7C00u);
    return (uint16_t)(s | (e << 10) | m);
}
float bf16_to_float(uint16_t h)
{
    uint32_t r = (uint32_t)h << 16;
    float f;
    memcpy(&f, &r, 4);
    return f;
}
uint16_t float_to_bf16(float v)
{
    uint32_t f;
    memcpy(&f, &v, 4);
    return (uint16_t)(f >> 16);
}

enum class TD { FP32, FP16, BF16 };
float e2f(TD dt, uint16_t v)
{
    return dt == TD::FP16 ? fp16_to_float(v) : dt == TD::BF16 ? bf16_to_float(v) : (float)v;
}
float g2f(TD dt, float v)
{
    return dt == TD::FP16 ? fp16_to_float(float_to_fp16(v)) : dt == TD::BF16 ? bf16_to_float(float_to_bf16(v)) : v;
}

// ─── CPU Golden ───
template <typename T>
std::vector<T> Golden(const std::vector<T>& x, const std::vector<int64_t>& sh, double p)
{
    int64_t N = sh[0], C = sh[1], sp = 1;
    for (size_t i = 2; i < sh.size(); i++)
        sp *= sh[i];
    std::vector<T> g(N * C);
    for (int64_t n = 0; n < N; n++)
        for (int64_t c = 0; c < C; c++) {
            double s = 0;
            for (int64_t k = 0; k < sp; k++)
                s += std::pow(std::fabs((double)x[(n * C + c) * sp + k]), p);
            g[n * C + c] = (T)std::pow(s, 1.0 / p);
        }
    return g;
}

// ─── Run one ───
template <typename T, typename GT = T>
bool Run(const char* dn, aclDataType adt, TD td, const std::vector<T>& xH, const std::vector<int64_t>& xS,
         const std::vector<T>& yH, const std::vector<int64_t>& yS, double p, const std::vector<GT>& golden,
         const char* extra, float atol, float rtol, float* out_max_abs, float* out_max_rel)
{
    int64_t xSz = ShapeSize(xS), ySz = ShapeSize(yS);
    void *xD = nullptr, *yD = nullptr;
    aclTensor *xT = nullptr, *yT = nullptr;
    auto ret = aclrtMalloc(&xD, xSz * sizeof(T), ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == 0, "malloc x");
    ret = aclrtMemcpy(xD, xSz * sizeof(T), xH.data(), xSz * sizeof(T), ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == 0, "H2D x");
    std::vector<int64_t> st(xS.size(), 1);
    for (int64_t i = xS.size() - 2; i >= 0; i--)
        st[i] = xS[i + 1] * st[i + 1];
    xT = aclCreateTensor(xS.data(), xS.size(), adt, st.data(), 0, ACL_FORMAT_ND, xS.data(), xS.size(), xD);
    CHECK_RET(xT, "xT");
    ret = aclrtMalloc(&yD, ySz * sizeof(T), ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == 0, "malloc y");
    ret = aclrtMemcpy(yD, ySz * sizeof(T), yH.data(), ySz * sizeof(T), ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == 0, "H2D y");
    std::vector<int64_t> yst(yS.size(), 1);
    for (int64_t i = yS.size() - 2; i >= 0; i--)
        yst[i] = yS[i + 1] * yst[i + 1];
    yT = aclCreateTensor(yS.data(), yS.size(), adt, yst.data(), 0, ACL_FORMAT_ND, yS.data(), yS.size(), yD);
    CHECK_RET(yT, "yT");
    uint64_t ws = 0;
    aclOpExecutor* ex = nullptr;
    ret = aclnnGlobalLpPoolGetWorkspaceSize(xT, p, yT, &ws, &ex);
    CHECK_RET(ret == 0, "GetWS");
    void* wD = nullptr;
    if (ws > 0) {
        ret = aclrtMalloc(&wD, ws, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == 0, "malloc ws");
    }
    ret = aclnnGlobalLpPool(wD, ws, ex, g_stream);
    CHECK_RET(ret == 0, "exec");
    ret = aclrtSynchronizeStream(g_stream);
    CHECK_RET(ret == 0, "sync");
    std::vector<T> result(ySz);
    ret = aclrtMemcpy(result.data(), ySz * sizeof(T), yD, ySz * sizeof(T), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == 0, "D2H");
    aclDestroyTensor(xT);
    aclDestroyTensor(yT);
    aclrtFree(xD);
    aclrtFree(yD);
    if (wD)
        aclrtFree(wD);

    float mx_abs = 0, mx_rel = 0;
    int mism = 0;
    for (int64_t i = 0; i < ySz; i++) {
        float npuVal, goldVal;
        if constexpr (std::is_same_v<GT, float> && !std::is_same_v<T, float>) {
            npuVal = e2f(td, result[i]);
            goldVal = g2f(td, golden[i]);
        } else if constexpr (std::is_same_v<T, float> && std::is_same_v<GT, float>) {
            npuVal = result[i];
            goldVal = golden[i];
        } else {
            npuVal = (float)result[i];
            goldVal = (float)golden[i];
        }
        float d = std::fabs(npuVal - goldVal), r = d / std::fmax(std::fabs(goldVal), 1e-5f);
        if (d > mx_abs) {
            mx_abs = d;
            mx_rel = r;
        }
        if (d > atol && r > rtol)
            mism++;
    }
    *out_max_abs = mx_abs;
    *out_max_rel = mx_rel;
    if (mism == 0)
        printf("  PASS %-4s %s max_abs=%.1e max_rel=%.1e\n", dn, extra, mx_abs, mx_rel);
    else
        printf("  FAIL %-4s %s %d mismatches max_abs=%.1e max_rel=%.1e\n", dn, extra, mism, mx_abs, mx_rel);
    return mism == 0;
}

int main()
{
    if (!InitAcl()) {
        printf("ACL init failed\n");
        return 1;
    }
    int total = 0, passed = 0;

    // ═══════════════════════════════════════════════════════════
    // Case 1: small integers [1,2,3,4], p=2.0
    //   A=1,R=4 → sum(1²+2²+3²+4²)=30, sqrt(30)=5.477225575...
    // ═══════════════════════════════════════════════════════════
    {
        printf("\n[Case1] 4D [1,1,2,2] integers [1,2,3,4] p=2.0  →  sqrt(30)=5.477226\n");
        std::vector<int64_t> xS = {1, 1, 2, 2}, yS = {1, 1, 1, 1};
        std::vector<float> xF = {1.0f, 2.0f, 3.0f, 4.0f}, yF = {0}, gF = Golden(xF, xS, 2.0);
        float ma, mr;
        if (Run("fp32", ACL_FLOAT, TD::FP32, xF, xS, yF, yS, 2.0, gF, "sqrt(30)=5.477226", 1e-5f, 1e-6f, &ma, &mr))
            passed++;
        total++;
        // fp16
        std::vector<uint16_t> x16(4);
        for (int i = 0; i < 4; i++)
            x16[i] = float_to_fp16((float)(i + 1));
        std::vector<uint16_t> y16(1);
        auto gf16 = Golden(xF, xS, 2.0);
        if (Run("fp16", ACL_FLOAT16, TD::FP16, x16, xS, y16, yS, 2.0, gf16, "", 2e-2f, 1e-2f, &ma, &mr))
            passed++;
        total++;
        // bf16
        std::vector<uint16_t> xb16(4);
        for (int i = 0; i < 4; i++)
            xb16[i] = float_to_bf16((float)(i + 1));
        std::vector<uint16_t> yb16(1);
        if (Run("bf16", ACL_BF16, TD::BF16, xb16, xS, yb16, yS, 2.0, gf16, "", 5e-2f, 1e-2f, &ma, &mr))
            passed++;
        total++;
    }

    // ═══════════════════════════════════════════════════════════
    // Case 2: L1 norm — integer inputs → exact integer outputs
    //   [1,2,3,4,5] → |1|+|2|+|3|+|4|+|5|=15 (exact)
    // ═══════════════════════════════════════════════════════════
    {
        printf("\n[Case2] 4D [1,1,1,5] integers [1..5] p=1.0  →  15 (exact integer)\n");
        std::vector<int64_t> xS = {1, 1, 1, 5}, yS = {1, 1, 1, 1};
        std::vector<float> xF = {1, 2, 3, 4, 5}, yF = {0}, gF = Golden(xF, xS, 1.0);
        float ma, mr;
        if (Run("fp32", ACL_FLOAT, TD::FP32, xF, xS, yF, yS, 1.0, gF, "sum=15 exact", 1e-6f, 1e-7f, &ma, &mr))
            passed++;
        total++;
        std::vector<uint16_t> x16(5);
        for (int i = 0; i < 5; i++)
            x16[i] = float_to_fp16((float)(i + 1));
        std::vector<uint16_t> y16(1);
        auto gf16 = Golden(xF, xS, 1.0);
        if (Run("fp16", ACL_FLOAT16, TD::FP16, x16, xS, y16, yS, 1.0, gf16, "", 2e-2f, 1e-2f, &ma, &mr))
            passed++;
        total++;
        std::vector<uint16_t> xb16(5);
        for (int i = 0; i < 5; i++)
            xb16[i] = float_to_bf16((float)(i + 1));
        std::vector<uint16_t> yb16(1);
        if (Run("bf16", ACL_BF16, TD::BF16, xb16, xS, yb16, yS, 1.0, gf16, "", 5e-2f, 1e-2f, &ma, &mr))
            passed++;
        total++;
    }

    // ═══════════════════════════════════════════════════════════
    // Case 3: 多 A 位置整数，p=2.0 → 每位置独立 L2 范数
    //   A=3,R=2: [1,2] [3,4] [5,6]
    //   → sqrt(5)=2.236068, sqrt(25)=5.0, sqrt(61)=7.810250
    // ═══════════════════════════════════════════════════════════
    {
        printf("\n[Case3] 4D [1,3,1,2] integers p=2.0  →  sqrt(5),5,sqrt(61)\n");
        std::vector<int64_t> xS = {1, 3, 1, 2}, yS = {1, 3, 1, 1};
        std::vector<float> xF = {1, 2, 3, 4, 5, 6}, yF(3, 0), gF = Golden(xF, xS, 2.0);
        float ma, mr;
        if (Run("fp32", ACL_FLOAT, TD::FP32, xF, xS, yF, yS, 2.0, gF, "[2.236,5.0,7.810]", 1e-5f, 1e-6f, &ma, &mr))
            passed++;
        total++;
        std::vector<uint16_t> x16(6);
        for (int i = 0; i < 6; i++)
            x16[i] = float_to_fp16((float)(i + 1));
        std::vector<uint16_t> y16(3);
        auto gf16 = Golden(xF, xS, 2.0);
        if (Run("fp16", ACL_FLOAT16, TD::FP16, x16, xS, y16, yS, 2.0, gf16, "", 2e-2f, 1e-2f, &ma, &mr))
            passed++;
        total++;
        std::vector<uint16_t> xb16(6);
        for (int i = 0; i < 6; i++)
            xb16[i] = float_to_bf16((float)(i + 1));
        std::vector<uint16_t> yb16(3);
        if (Run("bf16", ACL_BF16, TD::BF16, xb16, xS, yb16, yS, 2.0, gf16, "", 5e-2f, 1e-2f, &ma, &mr))
            passed++;
        total++;
    }

    // ═══════════════════════════════════════════════════════════
    // Case 4: 全 1 输入, p=2.0 → sqrt(R) — 验证 padding 不污染
    //   N=1,C=4,H=3,W=3: A=4,R=9 全1 → sqrt(9)=3.0 (exact)
    // ═══════════════════════════════════════════════════════════
    {
        printf("\n[Case4] 4D [1,4,3,3] all-ones p=2.0  →  [3,3,3,3]\n");
        std::vector<int64_t> xS = {1, 4, 3, 3}, yS = {1, 4, 1, 1};
        std::vector<float> xF(36, 1.0f), yF(4, 0), gF = Golden(xF, xS, 2.0);
        float ma, mr;
        if (Run("fp32", ACL_FLOAT, TD::FP32, xF, xS, yF, yS, 2.0, gF, "all 3.0 exact", 1e-6f, 1e-7f, &ma, &mr))
            passed++;
        total++;
        std::vector<uint16_t> x16(36, float_to_fp16(1.0f)), y16(4);
        if (Run("fp16", ACL_FLOAT16, TD::FP16, x16, xS, y16, yS, 2.0, gF, "", 2e-2f, 1e-2f, &ma, &mr))
            passed++;
        total++;
        std::vector<uint16_t> xb16(36, float_to_bf16(1.0f)), yb16(4);
        if (Run("bf16", ACL_BF16, TD::BF16, xb16, xS, yb16, yS, 2.0, gF, "", 5e-2f, 1e-2f, &ma, &mr))
            passed++;
        total++;
    }

    // ═══════════════════════════════════════════════════════════
    // Case 5: 2 的幂整数, p=3.0 → x³ 精确可表示
    //   [1,2,4,8]: 1³+8+64+512=585, 585^(1/3)=8.363...
    // ═══════════════════════════════════════════════════════════
    {
        printf("\n[Case5] 4D [1,1,2,2] pow2 ints [1,2,4,8] p=3.0\n");
        std::vector<int64_t> xS = {1, 1, 2, 2}, yS = {1, 1, 1, 1};
        std::vector<float> xF = {1, 2, 4, 8}, yF = {0}, gF = Golden(xF, xS, 3.0);
        float ma, mr;
        if (Run("fp32", ACL_FLOAT, TD::FP32, xF, xS, yF, yS, 3.0, gF, "585^(1/3)=8.363", 1e-4f, 1e-5f, &ma, &mr))
            passed++;
        total++;
        std::vector<uint16_t> x16(4);
        x16[0] = float_to_fp16(1.f);
        x16[1] = float_to_fp16(2.f);
        x16[2] = float_to_fp16(4.f);
        x16[3] = float_to_fp16(8.f);
        std::vector<uint16_t> y16(1);
        if (Run("fp16", ACL_FLOAT16, TD::FP16, x16, xS, y16, yS, 3.0, gF, "", 5e-2f, 2e-2f, &ma, &mr))
            passed++;
        total++;
        std::vector<uint16_t> xb16(4);
        xb16[0] = float_to_bf16(1.f);
        xb16[1] = float_to_bf16(2.f);
        xb16[2] = float_to_bf16(4.f);
        xb16[3] = float_to_bf16(8.f);
        std::vector<uint16_t> yb16(1);
        if (Run("bf16", ACL_BF16, TD::BF16, xb16, xS, yb16, yS, 3.0, gF, "", 1e-1f, 5e-2f, &ma, &mr))
            passed++;
        total++;
    }

    // ═══════════════════════════════════════════════════════════
    // Case 6: 含 0 整数, p=2.0 → 验证 0 值不污染
    //   A=2,R=4: [0,3,0,4] [5,0,12,0] → sqrt(25)=5, sqrt(169)=13
    // ═══════════════════════════════════════════════════════════
    {
        printf("\n[Case6] 4D [1,2,2,2] zeros+ints p=2.0  →  5, 13\n");
        std::vector<int64_t> xS = {1, 2, 2, 2}, yS = {1, 2, 1, 1};
        std::vector<float> xF = {0, 3, 0, 4, 5, 0, 12, 0}, yF(2, 0), gF = Golden(xF, xS, 2.0);
        float ma, mr;
        if (Run("fp32", ACL_FLOAT, TD::FP32, xF, xS, yF, yS, 2.0, gF, "[5,13] exact", 1e-5f, 1e-6f, &ma, &mr))
            passed++;
        total++;
        std::vector<uint16_t> x16(8);
        for (int i = 0; i < 8; i++)
            x16[i] = float_to_fp16(xF[i]);
        std::vector<uint16_t> y16(2);
        if (Run("fp16", ACL_FLOAT16, TD::FP16, x16, xS, y16, yS, 2.0, gF, "", 2e-2f, 1e-2f, &ma, &mr))
            passed++;
        total++;
        std::vector<uint16_t> xb16(8);
        for (int i = 0; i < 8; i++)
            xb16[i] = float_to_bf16(xF[i]);
        std::vector<uint16_t> yb16(2);
        if (Run("bf16", ACL_BF16, TD::BF16, xb16, xS, yb16, yS, 2.0, gF, "", 5e-2f, 1e-2f, &ma, &mr))
            passed++;
        total++;
    }

    // ═══════════════════════════════════════════════════════════
    // Case 7: 大整数 (接近 fp16 极限 2048), p=2.0
    //   [1024,2048] → sqrt(1024²+2048²)=sqrt(5242880)=2289.73...
    // ═══════════════════════════════════════════════════════════
    {
        printf("\n[Case7] 4D [1,1,1,2] large ints [1024,2048] p=2.0\n");
        std::vector<int64_t> xS = {1, 1, 1, 2}, yS = {1, 1, 1, 1};
        std::vector<float> xF = {1024, 2048}, yF = {0}, gF = Golden(xF, xS, 2.0);
        float ma, mr;
        if (Run("fp32", ACL_FLOAT, TD::FP32, xF, xS, yF, yS, 2.0, gF, "sqrt(5242880)", 1e-4f, 1e-6f, &ma, &mr))
            passed++;
        total++;
        std::vector<uint16_t> x16 = {float_to_fp16(1024.f), float_to_fp16(2048.f)}, y16(1);
        if (Run("fp16", ACL_FLOAT16, TD::FP16, x16, xS, y16, yS, 2.0, gF, "", 5e-2f, 2e-2f, &ma, &mr))
            passed++;
        total++;
        std::vector<uint16_t> xb16 = {float_to_bf16(1024.f), float_to_bf16(2048.f)}, yb16(1);
        if (Run("bf16", ACL_BF16, TD::BF16, xb16, xS, yb16, yS, 2.0, gF, "", 1e-1f, 5e-2f, &ma, &mr))
            passed++;
        total++;
    }

    // ═══════════════════════════════════════════════════════════
    // Case 8: 多 R chunk 触发二分 (R=1024 用 rUb 非全载)
    //   全 1 输入, A=2, 验证二分累加正确
    // ═══════════════════════════════════════════════════════════
    {
        printf("\n[Case8] 5D [1,2,2,16,16] all-ones 大R 触发二分  p=2.0\n");
        std::vector<int64_t> xS = {1, 2, 2, 16, 16}, yS = {1, 2, 1, 1, 1};
        int64_t tot = ShapeSize(xS);
        std::vector<float> xF(tot, 1.0f), yF(2, 0), gF = Golden(xF, xS, 2.0);
        float ma, mr;
        if (Run("fp32", ACL_FLOAT, TD::FP32, xF, xS, yF, yS, 2.0, gF, "", 1e-4f, 1e-5f, &ma, &mr))
            passed++;
        total++;
    }

    printf("\n══════════════════════════\n  TOTAL: %d | PASS: %d | FAIL: %d\n══════════════════════════\n", total,
           passed, total - passed);
    DeinitAcl();
    return (passed == total) ? 0 : 1;
}
