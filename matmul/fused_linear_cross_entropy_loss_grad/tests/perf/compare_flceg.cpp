/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms of conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You should not use this file compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED.
 * See the LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file compare_flceg.cpp
 * \brief 两版本 flceg 输出 dump（原始 fp16 位流）max_abs / max_rel / 容差匹配率比对工具。
 *
 * 用法: compare_flceg <fileA.f16> <fileB.f16> <numel> [atol] [rtol]
 * 输出: numel / max_abs / max_rel / mismatch(@atol+rtol) / 首个失配位置与值。
 * fp16 解码为 fp32 后计算（宿主无 half 依赖，位型手写）。
 */

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

float Fp16ToFloat(uint16_t h)
{
    const uint32_t sign = static_cast<uint32_t>((h >> 15) & 0x1U) << 31;
    int32_t exp = static_cast<int32_t>((h >> 10) & 0x1FU) - 15 + 127;
    uint32_t mant = static_cast<uint32_t>(h & 0x3FFU) << 13;
    if (((h >> 10) & 0x1FU) == 0) {  // subnormal / zero
        if ((h & 0x3FFU) == 0) {
            uint32_t bits = sign;
            float f;
            memcpy(&f, &bits, 4);
            return f;
        }
        // subnormal fp16: (mant/1024) * 2^-14
        const float m = static_cast<float>(h & 0x3FFU) / 1024.0f;
        const float v = m * 6.103515625e-05f;  // 2^-14
        float f = (sign != 0U) ? -v : v;
        return f;
    }
    if (((h >> 10) & 0x1FU) == 0x1FU) {  // inf / nan
        uint32_t bits = sign | 0x7F800000U | ((h & 0x3FFU) ? 0x7FU : 0U);
        float f;
        memcpy(&f, &bits, 4);
        return f;
    }
    uint32_t bits = sign | (static_cast<uint32_t>(exp) << 23) | mant;
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

int LoadFile(const char *path, std::vector<uint8_t> &buf)
{
    FILE *f = fopen(path, "rb");
    if (f == nullptr) {
        printf("[cmp][ERROR] open %s failed\n", path);
        return 1;
    }
    fseek(f, 0, SEEK_END);
    const long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    buf.resize(static_cast<size_t>(sz));
    const size_t rd = fread(buf.data(), 1, buf.size(), f);
    fclose(f);
    if (rd != buf.size()) {
        printf("[cmp][ERROR] read %s short: %zu/%zu\n", path, rd, buf.size());
        return 1;
    }
    return 0;
}

}  // namespace

int main(int argc, char **argv)
{
    if (argc < 4) {
        printf("usage: %s <fileA.f16> <fileB.f16> <numel> [atol] [rtol]\n", argv[0]);
        return 2;
    }
    const size_t numel = static_cast<size_t>(strtoull(argv[3], nullptr, 10));
    const double atol = (argc > 4) ? atof(argv[4]) : 0.01;
    const double rtol = (argc > 5) ? atof(argv[5]) : 0.01;

    std::vector<uint8_t> a;
    std::vector<uint8_t> b;
    if (LoadFile(argv[1], a) != 0 || LoadFile(argv[2], b) != 0) {
        return 1;
    }
    if (a.size() != numel * 2 || b.size() != numel * 2) {
        printf("[cmp][ERROR] size mismatch: A=%zu B=%zu expected=%zu bytes\n", a.size(), b.size(),
               numel * 2);
        return 1;
    }

    double maxAbs = 0.0;
    double maxRel = 0.0;
    size_t mismatch = 0;
    size_t nanA = 0;
    size_t nanB = 0;
    size_t firstMismatchIdx = SIZE_MAX;
    double firstA = 0.0;
    double firstB = 0.0;
    for (size_t i = 0; i < numel; i++) {
        uint16_t ha;
        uint16_t hb;
        memcpy(&ha, a.data() + i * 2, 2);
        memcpy(&hb, b.data() + i * 2, 2);
        const double va = Fp16ToFloat(ha);
        const double vb = Fp16ToFloat(hb);
        const bool badA = std::isnan(va) || std::isinf(va);
        const bool badB = std::isnan(vb) || std::isinf(vb);
        if (badA) {
            nanA++;
        }
        if (badB) {
            nanB++;
        }
        if (badA || badB || ha != hb) {
            // NaN/Inf 任一侧非法，或位型不同（含双侧 NaN 位型差异）均计入失配
            const double denom = std::max(std::fabs(va), std::fabs(vb));
            if (badA || badB || std::fabs(va - vb) > atol + rtol * denom) {
                mismatch++;
                if (firstMismatchIdx == SIZE_MAX) {
                    firstMismatchIdx = i;
                    firstA = va;
                    firstB = vb;
                }
            }
        }
        if (!badA && !badB) {
            const double d = std::fabs(va - vb);
            if (d > maxAbs) {
                maxAbs = d;
            }
            const double denom = std::max(std::fabs(va), std::fabs(vb));
            if (denom > 0.0) {
                const double rel = d / denom;
                if (rel > maxRel) {
                    maxRel = rel;
                }
            }
        }
    }

    printf("[cmp] numel=%zu max_abs=%.6g max_rel=%.6g mismatch=%zu (%.4f%%) nanA=%zu nanB=%zu "
           "tol=(atol=%g rtol=%g)\n",
           numel, maxAbs, maxRel, mismatch, 100.0 * static_cast<double>(mismatch) /
           static_cast<double>(numel), nanA, nanB, atol, rtol);
    if (firstMismatchIdx != SIZE_MAX) {
        printf("[cmp] first_mismatch idx=%zu A=%.6g B=%.6g\n", firstMismatchIdx, firstA, firstB);
        return 1;
    }
    printf("[cmp] PASS: 两版本输出在容差内一致\n");
    return 0;
}
