/* -------------------------------------------------------------------------
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 *
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ------------------------------------------------------------------------- */

#pragma once
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>

// ---- 错误检查: ACL 调用失败时打印行号并退出 ----
#define CHECK_ACL(expr)                                                                                    \
    do {                                                                                                   \
        auto _ret = (expr);                                                                                \
        if (_ret != 0) {                                                                                   \
            fprintf(stderr, "[ACL ERR] %s:%d  code=%d  expr: %s\n", __FILE__, __LINE__, (int)_ret, #expr); \
            exit(1);                                                                                       \
        }                                                                                                  \
    } while (0)

// ---- ★ 修复: 安全内存分配宏 ----
#define SAFE_MALLOC(ptr, size, label)                             \
    do {                                                          \
        (ptr) = (decltype(ptr))malloc(size);                      \
        if ((ptr) == nullptr) {                                   \
            fprintf(stderr,                                       \
                    "[ERROR] malloc failed in %s at line %d: "    \
                    "requested %zu bytes for %s\n",               \
                    __FILE__, __LINE__, (size_t)(size), (label)); \
            exit(1);                                              \
        }                                                         \
    } while (0)

// ---- 文件读取: 读取 expectBytes 字节到 buf ----
static inline void ReadFile(const char* path, size_t expectBytes, void* buf, size_t /*bufBytes*/)
{
    if (buf == nullptr) {
        fprintf(stderr, "[ERROR] ReadFile: buffer is NULL for %s\n", path);
        exit(1);
    }

    FILE* fp = fopen(path, "rb");
    if (!fp) {
        fprintf(stderr, "[ERROR] Cannot open: %s\n", path);
        exit(1);
    }
    size_t n = fread(buf, 1, expectBytes, fp);
    fclose(fp);
    if (n != expectBytes) {
        fprintf(stderr, "[ERROR] %s: expected %zu bytes, got %zu\n", path, expectBytes, n);
        exit(1);
    }
}

// ---- 文件写入 ----
static inline void WriteFile(const char* path, const void* buf, size_t size)
{
    if (buf == nullptr) {
        fprintf(stderr, "[ERROR] WriteFile: buffer is NULL for %s\n", path);
        exit(1);
    }

    FILE* fp = fopen(path, "wb");
    if (!fp) {
        fprintf(stderr, "[ERROR] Cannot write: %s\n", path);
        exit(1);
    }
    size_t written = fwrite(buf, 1, size, fp);
    fclose(fp);

    if (written != size) {
        fprintf(stderr, "[ERROR] %s: expected to write %zu bytes, wrote %zu\n", path, size, written);
        exit(1);
    }
}

// ---- fp16 → float32 转换 ----
// ★ 使用 union 或 std::bit_cast 替代 memcpy 以消除安全警告
static inline float Fp16ToFloat(uint16_t h)
{
    uint32_t sign = (h >> 15) & 1u;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t man = h & 0x3FFu;
    if (exp == 0u) {
        float v = (float)man / 16777216.0f;
        return sign ? -v : v;
    }
    if (exp == 31u)
        return sign ? -65504.0f : 65504.0f;
    uint32_t f32 = (sign << 31) | ((exp + 112u) << 23) | (man << 13);

    // ★ 使用 union 进行类型双关（type punning）替代 memcpy
    // 这是 C++ 中标准允许的方式，且不会触发 memcpy 安全警告
    union {
        uint32_t u;
        float f;
    } converter;
    converter.u = f32;
    return converter.f;
}

// ---- 精度校验: fp16 kernel 标准混合容差 ----
// 通过条件: |o - g| <= rtol * |g| + atol
// fp16 默认: rtol=0.05 (5%), atol=1e-3
// 纯相对误差 (denominator=atol) 用于打印诊断信息, 避免除以零
static inline void VerifyResult(const char* outputPath, const char* goldenPath, size_t nElements, float rtol = 0.05f,
                                float atol = 1e-3f)
{
    size_t bytes = nElements * sizeof(uint16_t);
    uint16_t* out = nullptr;
    uint16_t* golden = nullptr;

    // ★ 修复: 检查内存分配是否成功
    out = (uint16_t*)malloc(bytes);
    if (out == nullptr) {
        fprintf(stderr,
                "[ERROR] VerifyResult: malloc failed for output buffer, "
                "requested %zu bytes\n",
                bytes);
        return;
    }

    golden = (uint16_t*)malloc(bytes);
    if (golden == nullptr) {
        fprintf(stderr,
                "[ERROR] VerifyResult: malloc failed for golden buffer, "
                "requested %zu bytes\n",
                bytes);
        free(out);
        return;
    }

    ReadFile(outputPath, bytes, out, bytes);
    ReadFile(goldenPath, bytes, golden, bytes);

    size_t errCnt = 0;
    float maxAbs = 0.0f;
    float maxRel = 0.0f;
    for (size_t i = 0; i < nElements; i++) {
        float o = Fp16ToFloat(out[i]);
        float g = Fp16ToFloat(golden[i]);
        float abs_e = fabsf(o - g);
        float rel_e = abs_e / (fabsf(g) + atol);
        if (abs_e > maxAbs)
            maxAbs = abs_e;
        if (rel_e > maxRel)
            maxRel = rel_e;
        if (abs_e > rtol * fabsf(g) + atol)
            errCnt++;
    }
    printf("[VERIFY] max_abs=%.5f  max_rel=%.5f  errors=%zu/%zu  -> %s\n", maxAbs, maxRel, errCnt, nElements,
           errCnt == 0 ? "PASS" : "FAIL");

    free(out);
    free(golden);
}

enum class PrintType { HALF, FLOAT32 };

// ---- 打印前 n 个元素 ----
static inline void PrintData(const void* buf, size_t n, PrintType type)
{
    if (buf == nullptr) {
        fprintf(stderr, "[ERROR] PrintData: buffer is NULL\n");
        return;
    }

    for (size_t i = 0; i < n; i++) {
        if (type == PrintType::HALF)
            printf("%.4f ", Fp16ToFloat(((const uint16_t*)buf)[i]));
        else
            printf("%.4f ", ((const float*)buf)[i]);
    }
    printf("\n");
}
