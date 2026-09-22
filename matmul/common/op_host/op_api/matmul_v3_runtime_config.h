/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#pragma once

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <mutex>
#include <string>
#include <unordered_set>
#include <vector>

namespace mm_v3_cfg {

// 环境变量：A2/A3 全量切 V3。默认关闭。aclnn 每次读取；图融合在构图时读取。
constexpr const char* kForceV3Env = "ASCEND_MATMUL_FORCE_V3";
// 环境变量：额外白名单 JSON 路径。进程内按路径缓存，路径不变不重复读文件。
constexpr const char* kWhitelistPathEnv = "ASCEND_MATMUL_V3_WHITELIST_PATH";

// JSON 与编译期白名单对齐：
// {
//   "matmul": [[m, k, n, transposeX1, transposeX2, hasBias, dtypeFlag], ...],
//   "batch_matmul": [[bA0, bA1, bA2, bA3, bB0, bB1, bB2, bB3, m, k, n, t1, t2, hasBias, dtypeFlag], ...]
// }
// dtypeFlag: 0=FP32, 1=FP16/BF16
constexpr std::size_t kMmKeySize = 7U;
constexpr std::size_t kBmmKeySize = 15U;
using MmKey = std::array<int64_t, kMmKeySize>;
using BmmKey = std::array<int64_t, kBmmKeySize>;

inline bool EnvFlagTrue(const char* raw)
{
    if (raw == nullptr || raw[0] == '\0') {
        return false;
    }
    auto eq = [](const char* a, const char* b) {
        while (*a != '\0' && *b != '\0') {
            if (std::tolower(static_cast<unsigned char>(*a)) != std::tolower(static_cast<unsigned char>(*b))) {
                return false;
            }
            ++a;
            ++b;
        }
        return *a == *b;
    };
    return eq(raw, "1") || eq(raw, "true") || eq(raw, "on") || eq(raw, "yes");
}

inline bool IsForceMatMulV3Switch() { return EnvFlagTrue(std::getenv(kForceV3Env)); }

struct KeyHash {
    template <typename Arr>
    std::size_t operator()(const Arr& key) const
    {
        std::size_t h = 0;
        for (auto v : key) {
            h = h * 131U + static_cast<std::size_t>(v);
        }
        return h;
    }
};

struct ExtraWhiteList {
    std::unordered_set<MmKey, KeyHash> mm;
    std::unordered_set<BmmKey, KeyHash> bmm;
};

inline ExtraWhiteList& MutableExtra()
{
    static ExtraWhiteList extra;
    return extra;
}

inline void SkipWs(const std::string& text, std::size_t& idx)
{
    while (idx < text.size() && std::isspace(static_cast<unsigned char>(text[idx])) != 0) {
        ++idx;
    }
}

inline bool ParseInt64(const std::string& text, std::size_t& idx, int64_t& value)
{
    SkipWs(text, idx);
    if (idx >= text.size()) {
        return false;
    }
    char* end = nullptr;
    value = std::strtoll(text.c_str() + idx, &end, 10);
    if (end == text.c_str() + static_cast<std::ptrdiff_t>(idx)) {
        return false;
    }
    idx = static_cast<std::size_t>(end - text.c_str());
    return true;
}

inline bool ParseIntArray(const std::string& text, std::size_t& idx, std::vector<int64_t>& values)
{
    SkipWs(text, idx);
    if (idx >= text.size() || text[idx] != '[') {
        return false;
    }
    ++idx;
    values.clear();
    SkipWs(text, idx);
    if (idx < text.size() && text[idx] == ']') {
        ++idx;
        return true;
    }
    while (idx < text.size()) {
        int64_t value = 0;
        if (!ParseInt64(text, idx, value)) {
            return false;
        }
        values.push_back(value);
        SkipWs(text, idx);
        if (idx < text.size() && text[idx] == ',') {
            ++idx;
            continue;
        }
        if (idx < text.size() && text[idx] == ']') {
            ++idx;
            return true;
        }
        return false;
    }
    return false;
}

inline bool ConsumeKey(const std::string& text, std::size_t& idx, const char* key)
{
    SkipWs(text, idx);
    const std::string quoted = std::string("\"") + key + "\"";
    if (idx + quoted.size() > text.size() || text.compare(idx, quoted.size(), quoted) != 0) {
        return false;
    }
    idx += quoted.size();
    SkipWs(text, idx);
    if (idx >= text.size() || text[idx] != ':') {
        return false;
    }
    ++idx;
    return true;
}

inline void LoadFromText(const std::string& text, ExtraWhiteList& extra)
{
    std::size_t idx = 0;
    SkipWs(text, idx);
    if (idx >= text.size() || text[idx] != '{') {
        return;
    }
    ++idx;
    while (idx < text.size()) {
        SkipWs(text, idx);
        if (idx < text.size() && text[idx] == '}') {
            return;
        }
        const bool isMm = ConsumeKey(text, idx, "matmul");
        const bool isBmm = !isMm && ConsumeKey(text, idx, "batch_matmul");
        if (!isMm && !isBmm) {
            // 跳过未知字段：找到下一个逗号或结束
            while (idx < text.size() && text[idx] != ',' && text[idx] != '}') {
                ++idx;
            }
            if (idx < text.size() && text[idx] == ',') {
                ++idx;
            }
            continue;
        }
        SkipWs(text, idx);
        if (idx >= text.size() || text[idx] != '[') {
            return;
        }
        ++idx;
        SkipWs(text, idx);
        if (idx < text.size() && text[idx] == ']') {
            ++idx;
        } else {
            while (idx < text.size()) {
                std::vector<int64_t> row;
                if (!ParseIntArray(text, idx, row)) {
                    return;
                }
                if (isMm && row.size() == kMmKeySize) {
                    MmKey key{};
                    std::copy(row.begin(), row.end(), key.begin());
                    extra.mm.insert(key);
                } else if (isBmm && row.size() == kBmmKeySize) {
                    BmmKey key{};
                    std::copy(row.begin(), row.end(), key.begin());
                    extra.bmm.insert(key);
                }
                SkipWs(text, idx);
                if (idx < text.size() && text[idx] == ',') {
                    ++idx;
                    continue;
                }
                if (idx < text.size() && text[idx] == ']') {
                    ++idx;
                    break;
                }
                return;
            }
        }
        SkipWs(text, idx);
        if (idx < text.size() && text[idx] == ',') {
            ++idx;
        }
    }
}

inline void EnsureExtraWhiteListLoaded()
{
    static std::mutex mutex;
    static std::string lastPath;
    std::lock_guard<std::mutex> lock(mutex);
    const char* rawPath = std::getenv(kWhitelistPathEnv);
    const std::string path = (rawPath == nullptr) ? "" : rawPath;
    if (path == lastPath) {
        return;
    }
    lastPath = path;
    MutableExtra().mm.clear();
    MutableExtra().bmm.clear();
    if (path.empty()) {
        return;
    }
    std::ifstream ifs(path);
    if (!ifs.is_open()) {
        return;
    }
    const std::string text((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    LoadFromText(text, MutableExtra());
}

inline bool HitMmExtraWhiteList(const MmKey& key)
{
    EnsureExtraWhiteListLoaded();
    return MutableExtra().mm.find(key) != MutableExtra().mm.end();
}

inline bool HitBmmExtraWhiteList(const BmmKey& key)
{
    EnsureExtraWhiteListLoaded();
    return MutableExtra().bmm.find(key) != MutableExtra().bmm.end();
}

inline MmKey MakeMmKey(int64_t m, int64_t k, int64_t n, bool transX1, bool transX2, bool hasBias, bool isFp32)
{
    return MmKey{m, k, n, transX1 ? 1 : 0, transX2 ? 1 : 0, hasBias ? 1 : 0, isFp32 ? 0 : 1};
}

inline BmmKey MakeBmmKey(const std::vector<int64_t>& aDims, const std::vector<int64_t>& bDims, bool transX1,
                         bool transX2, bool hasBias, bool isFp32)
{
    auto batch4 = [](const std::vector<int64_t>& dims) {
        std::array<int64_t, 4> batch{1, 1, 1, 1};
        const std::size_t rank = dims.size();
        if (rank > 2) {
            batch[3] = dims[rank - 3];
        }
        if (rank > 3) {
            batch[2] = dims[rank - 4];
        }
        if (rank > 4) {
            batch[1] = dims[rank - 5];
        }
        if (rank > 5) {
            batch[0] = dims[rank - 6];
        }
        return batch;
    };
    const auto batchA = batch4(aDims);
    const auto batchB = batch4(bDims);
    const int64_t m = transX1 ? aDims.back() : aDims[aDims.size() - 2];
    const int64_t k = transX1 ? aDims[aDims.size() - 2] : aDims.back();
    const int64_t n = transX2 ? bDims[bDims.size() - 2] : bDims.back();
    return BmmKey{batchA[0],     batchA[1], batchA[2], batchA[3], batchB[0],       batchB[1],       batchB[2],
                  batchB[3],     m,         k,         n,         transX1 ? 1 : 0, transX2 ? 1 : 0, hasBias ? 1 : 0,
                  isFp32 ? 0 : 1};
}

inline bool HitMmExtraWhiteList(int64_t m, int64_t k, int64_t n, bool transX1, bool transX2, bool hasBias, bool isFp32)
{
    return HitMmExtraWhiteList(MakeMmKey(m, k, n, transX1, transX2, hasBias, isFp32));
}

inline bool HitMmExtraFromShapes(const std::vector<int64_t>& aDims, const std::vector<int64_t>& bDims, bool transX1,
                                 bool transX2, bool hasBias, bool isFp32)
{
    if (aDims.size() < 2 || bDims.size() < 2) {
        return false;
    }
    const int64_t m = transX1 ? aDims.back() : aDims[aDims.size() - 2];
    const int64_t k = transX1 ? aDims[aDims.size() - 2] : aDims.back();
    const int64_t n = transX2 ? bDims[bDims.size() - 2] : bDims.back();
    return HitMmExtraWhiteList(m, k, n, transX1, transX2, hasBias, isFp32);
}

inline bool HitBmmExtraFromShapes(const std::vector<int64_t>& aDims, const std::vector<int64_t>& bDims, bool transX1,
                                  bool transX2, bool hasBias, bool isFp32)
{
    if (aDims.size() < 2 || bDims.size() < 2) {
        return false;
    }
    return HitBmmExtraWhiteList(MakeBmmKey(aDims, bDims, transX1, transX2, hasBias, isFp32));
}

} // namespace mm_v3_cfg
