#pragma once
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>

// ---- 错误检查: ACL 调用失败时打印行号并退出 ----
#define CHECK_ACL(expr)                                              \
    do {                                                             \
        auto _ret = (expr);                                          \
        if (_ret != 0) {                                             \
            fprintf(stderr, "[ACL ERR] %s:%d  code=%d  expr: %s\n", \
                    __FILE__, __LINE__, (int)_ret, #expr);           \
            exit(1);                                                 \
        }                                                            \
    } while (0)

// ---- 文件读取: 读取 expectBytes 字节到 buf ----
static inline void ReadFile(const char* path, size_t expectBytes,
                             void* buf, size_t /*bufBytes*/)
{
    FILE* fp = fopen(path, "rb");
    if (!fp) {
        fprintf(stderr, "[ERROR] Cannot open: %s\n", path);
        exit(1);
    }
    size_t n = fread(buf, 1, expectBytes, fp);
    fclose(fp);
    if (n != expectBytes) {
        fprintf(stderr, "[ERROR] %s: expected %zu bytes, got %zu\n",
                path, expectBytes, n);
        exit(1);
    }
}

// ---- 文件写入 ----
static inline void WriteFile(const char* path, const void* buf, size_t size)
{
    FILE* fp = fopen(path, "wb");
    if (!fp) {
        fprintf(stderr, "[ERROR] Cannot write: %s\n", path);
        exit(1);
    }
    fwrite(buf, 1, size, fp);
    fclose(fp);
}

// ---- fp16 → float32 转换 ----
static inline float Fp16ToFloat(uint16_t h)
{
    uint32_t sign = (h >> 15) & 1u;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t man  = h & 0x3FFu;
    if (exp == 0u) {
        float v = (float)man / 16777216.0f;
        return sign ? -v : v;
    }
    if (exp == 31u) return sign ? -65504.0f : 65504.0f;
    uint32_t f32 = (sign << 31) | ((exp + 112u) << 23) | (man << 13);
    float v;
    memcpy(&v, &f32, sizeof(v));
    return v;
}

// ---- 精度校验: fp16 kernel 标准混合容差 ----
// 通过条件: |o - g| <= rtol * |g| + atol
// fp16 默认: rtol=0.05 (5%), atol=1e-3
// 纯相对误差 (denominator=atol) 用于打印诊断信息, 避免除以零
static inline void VerifyResult(const char* outputPath, const char* goldenPath,
                                 size_t nElements,
                                 float rtol = 0.05f, float atol = 1e-3f)
{
    size_t bytes = nElements * sizeof(uint16_t);
    uint16_t* out    = (uint16_t*)malloc(bytes);
    uint16_t* golden = (uint16_t*)malloc(bytes);
    ReadFile(outputPath, bytes, out,    bytes);
    ReadFile(goldenPath, bytes, golden, bytes);

    size_t errCnt = 0;
    float  maxAbs = 0.0f;
    float  maxRel = 0.0f;
    for (size_t i = 0; i < nElements; i++) {
        float o      = Fp16ToFloat(out[i]);
        float g      = Fp16ToFloat(golden[i]);
        float abs_e  = fabsf(o - g);
        float rel_e  = abs_e / (fabsf(g) + atol);
        if (abs_e > maxAbs) maxAbs = abs_e;
        if (rel_e > maxRel) maxRel = rel_e;
        if (abs_e > rtol * fabsf(g) + atol) errCnt++;
    }
    printf("[VERIFY] max_abs=%.5f  max_rel=%.5f  errors=%zu/%zu  -> %s\n",
           maxAbs, maxRel, errCnt, nElements, errCnt == 0 ? "PASS" : "FAIL");

    free(out);
    free(golden);
}

enum class PrintType { HALF, FLOAT32 };

// ---- 打印前 n 个元素 ----
static inline void PrintData(const void* buf, size_t n, PrintType type)
{
    for (size_t i = 0; i < n; i++) {
        if (type == PrintType::HALF)
            printf("%.4f ", Fp16ToFloat(((const uint16_t*)buf)[i]));
        else
            printf("%.4f ", ((const float*)buf)[i]);
    }
    printf("\n");
}
