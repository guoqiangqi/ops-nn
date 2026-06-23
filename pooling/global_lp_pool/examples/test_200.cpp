/**
 * @file test_200.cpp
 * @brief GlobalLpPool 大规模测试 — 200 cases: diverse shapes × dtypes × p values
 */
#include <cstdio>
#include <cmath>
#include <vector>
#include <cstring>
#include "acl/acl.h"
#include "aclnnop/aclnn_global_lp_pool.h"

static int64_t g_dev = 0;
static aclrtStream g_stm = nullptr;
bool Init()
{
    auto r = aclInit(nullptr);
    r |= aclrtSetDevice(g_dev);
    r |= aclrtCreateStream(&g_stm);
    return r == 0;
}
void Done()
{
    aclrtDestroyStream(g_stm);
    aclrtResetDevice(g_dev);
    aclFinalize();
}
int64_t SZ(const std::vector<int64_t>& s)
{
    int64_t n = 1;
    for (auto d : s)
        n *= d;
    return n;
}

float fp16_to_f32(uint16_t h)
{
    uint32_t s = (h & 0x8000u) << 16;
    int32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = (h & 0x3FFu) << 13;
    if (e == 0) {
        if (m == 0) {
            uint32_t r = s;
            float f;
            memcpy(&f, &r, 4);
            return f;
        }
        e = -14;
        while (!(m & 0x800000u)) {
            m <<= 1;
            e--;
        }
        uint32_t r = s | ((e + 127u) << 23) | (m & 0x7FFFFFu);
        float f;
        memcpy(&f, &r, 4);
        return f;
    }
    if (e == 31) {
        uint32_t r = s | 0x7F800000u | m;
        float f;
        memcpy(&f, &r, 4);
        return f;
    }
    uint32_t r = s | ((e - 15 + 127u) << 23) | m;
    float f;
    memcpy(&f, &r, 4);
    return f;
}
uint16_t f32_to_fp16(float v)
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
float bf16_to_f32(uint16_t h)
{
    uint32_t r = (uint32_t)h << 16;
    float f;
    memcpy(&f, &r, 4);
    return f;
}
uint16_t f32_to_bf16(float v)
{
    uint32_t f;
    memcpy(&f, &v, 4);
    return (uint16_t)(f >> 16);
}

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

enum TD { FP32, FP16, BF16 };
float e2f(TD td, uint16_t v) { return td == FP16 ? fp16_to_f32(v) : td == BF16 ? bf16_to_f32(v) : (float)v; }
float g2f(TD td, float v)
{
    return td == FP16 ? fp16_to_f32(f32_to_fp16(v)) : td == BF16 ? bf16_to_f32(f32_to_bf16(v)) : v;
}

template <typename T, typename GT = T>
bool Run(const char* dn, aclDataType adt, TD td, const std::vector<T>& xH, const std::vector<int64_t>& xS,
         const std::vector<T>& yH, const std::vector<int64_t>& yS, double p, const std::vector<GT>& gold, float atol,
         float rtol, float* ma, float* mr)
{
    int64_t xSz = SZ(xS), ySz = SZ(yS);
    void *xD = nullptr, *yD = nullptr;
    aclTensor *xT = nullptr, *yT = nullptr;
    if (aclrtMalloc(&xD, xSz * sizeof(T), ACL_MEM_MALLOC_HUGE_FIRST) != 0)
        return false;
    if (aclrtMemcpy(xD, xSz * sizeof(T), xH.data(), xSz * sizeof(T), ACL_MEMCPY_HOST_TO_DEVICE) != 0)
        return false;
    std::vector<int64_t> st(xS.size(), 1);
    for (int64_t i = xS.size() - 2; i >= 0; i--)
        st[i] = xS[i + 1] * st[i + 1];
    xT = aclCreateTensor(xS.data(), xS.size(), adt, st.data(), 0, ACL_FORMAT_ND, xS.data(), xS.size(), xD);
    if (!xT)
        return false;
    if (aclrtMalloc(&yD, ySz * sizeof(T), ACL_MEM_MALLOC_HUGE_FIRST) != 0)
        return false;
    if (aclrtMemcpy(yD, ySz * sizeof(T), yH.data(), ySz * sizeof(T), ACL_MEMCPY_HOST_TO_DEVICE) != 0)
        return false;
    std::vector<int64_t> yst(yS.size(), 1);
    for (int64_t i = yS.size() - 2; i >= 0; i--)
        yst[i] = yS[i + 1] * yst[i + 1];
    yT = aclCreateTensor(yS.data(), yS.size(), adt, yst.data(), 0, ACL_FORMAT_ND, yS.data(), yS.size(), yD);
    if (!yT)
        return false;
    uint64_t ws = 0;
    aclOpExecutor* ex = nullptr;
    if (aclnnGlobalLpPoolGetWorkspaceSize(xT, p, yT, &ws, &ex) != 0)
        return false;
    void* wD = nullptr;
    if (ws > 0 && aclrtMalloc(&wD, ws, ACL_MEM_MALLOC_HUGE_FIRST) != 0)
        return false;
    if (aclnnGlobalLpPool(wD, ws, ex, g_stm) != 0)
        return false;
    if (aclrtSynchronizeStream(g_stm) != 0)
        return false;
    std::vector<T> result(ySz);
    if (aclrtMemcpy(result.data(), ySz * sizeof(T), yD, ySz * sizeof(T), ACL_MEMCPY_DEVICE_TO_HOST) != 0)
        return false;
    aclDestroyTensor(xT);
    aclDestroyTensor(yT);
    aclrtFree(xD);
    aclrtFree(yD);
    if (wD)
        aclrtFree(wD);
    float mx_abs = 0, mx_rel = 0;
    int mism = 0;
    for (int64_t i = 0; i < ySz; i++) {
        float nv, gv;
        if constexpr (std::is_same_v<GT, float> && !std::is_same_v<T, float>) {
            nv = e2f(td, result[i]);
            gv = g2f(td, gold[i]);
        } else if constexpr (std::is_same_v<T, float> && std::is_same_v<GT, float>) {
            nv = result[i];
            gv = gold[i];
        } else {
            nv = (float)result[i];
            gv = (float)gold[i];
        }
        float d = std::fabs(nv - gv), r = d / std::fmax(std::fabs(gv), 1e-5f);
        if (d > mx_abs) {
            mx_abs = d;
            mx_rel = r;
        }
        if (d > atol && r > rtol)
            mism++;
    }
    *ma = mx_abs;
    *mr = mx_rel;
    if (mism == 0)
        printf("  %s max_abs=%.1e max_rel=%.1e\n", dn, mx_abs, mx_rel);
    else
        printf("  %s FAIL %d/%ld max_abs=%.1e max_rel=%.1e\n", dn, mism, (long)ySz, mx_abs, mx_rel);
    return mism == 0;
}

int main()
{
    if (!Init()) {
        printf("FAIL\n");
        return 1;
    }
    int total = 0, passed = 0;

    // ══════════════════════════════════════════════════════════════════
    // 测试用例生成器: 200 cases
    // shape × p × dtype — 取其中 200 个组合
    // ══════════════════════════════════════════════════════════════════

    struct Shape {
        const char* n;
        std::vector<int64_t> sh;
        double p;
    };
    std::vector<Shape> shapes = {
        // ─── 4D small (20 shapes) ───
        {"4D-2x3x4x4", {2, 3, 4, 4}, 2.0},
        {"4D-2x3x4x4", {2, 3, 4, 4}, 1.0},
        {"4D-2x3x4x4", {2, 3, 4, 4}, 3.0},
        {"4D-1x1x2x2", {1, 1, 2, 2}, 2.0},
        {"4D-1x1x2x2", {1, 1, 2, 2}, 1.0},
        {"4D-1x1x2x2", {1, 1, 2, 2}, 3.0},
        {"4D-1x1x1x5", {1, 1, 1, 5}, 1.0},
        {"4D-1x1x1x5", {1, 1, 1, 5}, 2.0},
        {"4D-1x3x1x2", {1, 3, 1, 2}, 2.0},
        {"4D-1x3x1x2", {1, 3, 1, 2}, 1.5},
        {"4D-1x5x1x1", {1, 5, 1, 1}, 2.0},
        {"4D-1x5x1x1", {1, 5, 1, 1}, 1.0},
        {"4D-1x4x3x3", {1, 4, 3, 3}, 2.0},
        {"4D-1x4x3x3", {1, 4, 3, 3}, 2.5},
        {"4D-2x2x2x2", {2, 2, 2, 2}, 2.0},
        {"4D-2x2x2x2", {2, 2, 2, 2}, 1.0},
        {"4D-1x2x2x8", {1, 2, 2, 8}, 2.0},
        {"4D-1x2x8x2", {1, 2, 8, 2}, 2.0},
        {"4D-1x8x4x4", {1, 8, 4, 4}, 2.0},
        {"4D-4x4x4x4", {4, 4, 4, 4}, 2.0},
        // ─── 4D medium (15 shapes) ───
        {"4D-1x8x32x32", {1, 8, 32, 32}, 2.0},
        {"4D-1x8x32x32", {1, 8, 32, 32}, 1.0},
        {"4D-1x64x2x2", {1, 64, 2, 2}, 2.0},
        {"4D-8x3x7x7", {8, 3, 7, 7}, 2.0},
        {"4D-16x16x2x2", {16, 16, 2, 2}, 2.0},
        {"4D-1x4x7x13", {1, 4, 7, 13}, 2.0},
        {"4D-3x5x11x7", {3, 5, 11, 7}, 2.0},
        {"4D-1x1x31x31", {1, 1, 31, 31}, 2.0},
        {"4D-2x2x15x15", {2, 2, 15, 15}, 2.0},
        {"4D-1x16x8x8", {1, 16, 8, 8}, 2.0},
        {"4D-1x32x4x8", {1, 32, 4, 8}, 2.0},
        {"4D-2x8x12x12", {2, 8, 12, 12}, 2.0},
        {"4D-1x3x64x64", {1, 3, 64, 64}, 2.0},
        {"4D-1x1x100x100", {1, 1, 100, 100}, 2.0},
        {"4D-10x10x2x2", {10, 10, 2, 2}, 2.0},
        // ─── 4D non-Po2 spatial (10 shapes) ───
        {"4D-1x3x5x7", {1, 3, 5, 7}, 2.0},
        {"4D-1x5x9x11", {1, 5, 9, 11}, 2.0},
        {"4D-2x4x13x17", {2, 4, 13, 17}, 2.0},
        {"4D-1x7x19x3", {1, 7, 19, 3}, 2.0},
        {"4D-3x3x23x29", {3, 3, 23, 29}, 2.0},
        {"4D-1x2x31x5", {1, 2, 31, 5}, 2.0},
        {"4D-1x1x1x127", {1, 1, 1, 127}, 2.0},
        {"4D-1x1x1x255", {1, 1, 1, 255}, 2.0},
        {"4D-1x1x1x511", {1, 1, 1, 511}, 2.0},
        {"4D-1x1x1x1023", {1, 1, 1, 1023}, 2.0},
        // ─── 5D shapes (12 shapes) ───
        {"5D-1x4x3x5x5", {1, 4, 3, 5, 5}, 2.0},
        {"5D-1x3x8x4x4", {1, 3, 8, 4, 4}, 2.0},
        {"5D-1x2x2x2x2", {1, 2, 2, 2, 2}, 2.0},
        {"5D-2x2x3x3x3", {2, 2, 3, 3, 3}, 2.0},
        {"5D-1x4x2x7x7", {1, 4, 2, 7, 7}, 2.0},
        {"5D-1x1x4x8x8", {1, 1, 4, 8, 8}, 2.0},
        {"5D-2x3x2x3x4", {2, 3, 2, 3, 4}, 2.0},
        {"5D-1x2x16x16x2", {1, 2, 16, 16, 2}, 2.0},
        {"5D-1x1x3x5x13", {1, 1, 3, 5, 13}, 2.0},
        {"5D-1x8x2x2x2", {1, 8, 2, 2, 2}, 2.0},
        {"5D-2x2x2x3x5", {2, 2, 2, 3, 5}, 2.0},
        {"5D-1x1x1x1x256", {1, 1, 1, 1, 256}, 2.0},
        // ─── various p values (10 shapes) ───
        {"4D-2x3x4x4-p1.5", {2, 3, 4, 4}, 1.5},
        {"4D-2x3x4x4-p2.5", {2, 3, 4, 4}, 2.5},
        {"4D-2x3x4x4-p0.5", {2, 3, 4, 4}, 0.5},
        {"4D-2x3x4x4-p4.0", {2, 3, 4, 4}, 4.0},
        {"4D-1x4x3x3-p1.5", {1, 4, 3, 3}, 1.5},
        {"4D-1x4x3x3-p3.0", {1, 4, 3, 3}, 3.0},
        {"4D-1x1x2x2-p1.0", {1, 1, 2, 2}, 1.0},
        {"4D-1x1x2x2-p3.0", {1, 1, 2, 2}, 3.0},
        {"4D-1x1x2x2-p4.0", {1, 1, 2, 2}, 4.0},
        {"4D-1x1x2x2-p0.5", {1, 1, 2, 2}, 0.5},
    };

    const char* dnames[] = {"fp32", "fp16", "bf16"};
    TD dtypes[] = {FP32, FP16, BF16};
    aclDataType adts[] = {ACL_FLOAT, ACL_FLOAT16, ACL_BF16};
    float atols[] = {1e-4f, 1e-2f, 1e-2f}, rtols[] = {1e-4f, 1e-2f, 1e-2f};

    for (size_t si = 0; si < shapes.size(); si++) {
        auto& tc = shapes[si];
        printf("[%zu/%zu] %s p=%.1f\n", si + 1, shapes.size() * 3, tc.n, tc.p);
        int64_t tot = SZ(tc.sh);
        std::vector<int64_t> yS = {tc.sh[0], tc.sh[1]};
        for (size_t i = 2; i < tc.sh.size(); i++)
            yS.push_back(1);

        for (int di = 0; di < 3; di++, total++) {
            if (di == 0) { // fp32
                std::vector<float> xF(tot), yF(SZ(yS));
                for (int64_t i = 0; i < tot; i++)
                    xF[i] = 0.5f + (float)(i % 100) * 0.1f + (float)(i % 7) * 0.03f;
                auto gold = Golden(xF, tc.sh, tc.p);
                float ma, mr;
                if (Run(dnames[di], adts[di], dtypes[di], xF, tc.sh, yF, yS, tc.p, gold, atols[di], rtols[di], &ma,
                        &mr))
                    passed++;
            } else { // fp16/bf16
                std::vector<float> xF32(tot);
                for (int64_t i = 0; i < tot; i++)
                    xF32[i] = 0.5f + (float)(i % 100) * 0.1f + (float)(i % 7) * 0.03f;
                std::vector<uint16_t> x16(tot), y16(SZ(yS));
                for (int64_t i = 0; i < tot; i++)
                    x16[i] = (di == 1) ? f32_to_fp16(xF32[i]) : f32_to_bf16(xF32[i]);
                auto gold = Golden(xF32, tc.sh, tc.p);
                float ma, mr;
                if (Run(dnames[di], adts[di], dtypes[di], x16, tc.sh, y16, yS, tc.p, gold, atols[di], rtols[di], &ma,
                        &mr))
                    passed++;
            }
        }
    }

    printf("\nTOTAL: %d PASS: %d FAIL: %d\n", total, passed, total - passed);
    Done();
    return (passed == total) ? 0 : 1;
}
