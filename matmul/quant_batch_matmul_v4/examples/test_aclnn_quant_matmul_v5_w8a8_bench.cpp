/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*
 * 310P W8A8 KG(pergroup) 单算子耗时 bench:
 *   每组 (m,k,n,gs): 预热 warmup 次 + 计时 iters 次(含 aclrtSynchronizeStream),
 *   输出 host 墙钟 us/call 与 GFLOPS(2*m*n*k)。可再被 msprof 包裹采集设备侧 Task Duration。
 *
 * shape 集合: 覆盖 Qwen3.5-2B 真实线性层维度(decode/prefill/ffn_down/attn_v/ffn_gate),
 * 并含 gs=128 对照组(验证组循环缩减收益)。见 w8a8-perf-report.md。
 */

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <vector>

#include "acl/acl.h"
#include "aclnnop/aclnn_quant_matmul_v5.h"

#define CHECK_RET(cond, return_expr) \
    do {                             \
        if (!(cond)) {               \
            return_expr;             \
        }                            \
    } while (0)

static int64_t ShapeSize(const std::vector<int64_t>& s)
{
    int64_t v = 1;
    for (auto d : s) v *= d;
    return v;
}

struct Lcg {
    uint64_t s;
    explicit Lcg(uint64_t seed) : s(seed) {}
    uint64_t Next() { s = s * 6364136223846793005ULL + 1442695040888963407ULL; return s >> 33; }
    int8_t Int8() { return static_cast<int8_t>(Next() % 239 - 119); }
    float F32() { return static_cast<float>(Next() % 10000) / 1000000.0f + 1e-5f; }
};

template <typename T>
static int CreateAclTensor(const std::vector<T>& host, const std::vector<int64_t>& shape, void** dev,
                           aclDataType dtype, aclTensor** t)
{
    size_t sz = ShapeSize(shape) * sizeof(T);
    auto ret = aclrtMalloc(dev, sz, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, printf("malloc fail\n"); return -1);
    ret = aclrtMemcpy(*dev, sz, host.data(), sz, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, printf("memcpy fail\n"); return -1);
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; i--) strides[i] = strides[i + 1] * shape[i + 1];
    *t = aclCreateTensor(shape.data(), shape.size(), dtype, strides.data(), 0, ACL_FORMAT_ND, shape.data(),
                         shape.size(), *dev);
    return 0;
}

struct CaseDef {
    const char* tag;
    int64_t m, k, n, gs;
    int warmup, iters;
};

int main(int argc, char** argv)
{
    int32_t devId = (argc > 1) ? atoi(argv[1]) : 0;
    CHECK_RET(aclInit(nullptr) == ACL_SUCCESS, printf("aclInit fail\n"); return 1);
    CHECK_RET(aclrtSetDevice(devId) == ACL_SUCCESS, printf("setDevice fail\n"); return 1);
    aclrtStream stream;
    CHECK_RET(aclrtCreateStream(&stream) == ACL_SUCCESS, printf("createStream fail\n"); return 1);

    std::vector<CaseDef> cases = {
        { "decode_qkv",       1, 2048, 2048, 32, 20, 200 },
        { "decode_ffn_gate",  1, 2048, 6144, 32, 20, 200 },
        { "decode_ffn_down",  1, 6144, 2048, 32, 20, 200 },
        { "decode_ffn_down_g128", 1, 6144, 2048, 128, 20, 200 },
        { "batch16_qkv",     16, 2048, 2048, 32, 20, 100 },
        { "batch32_qkv",     32, 2048, 2048, 32, 20, 100 },
        { "prefill128_qkv", 128, 2048, 2048, 32, 10, 50 },
        { "prefill128_ffn_down", 128, 6144, 2048, 32, 10, 50 },
        { "prefill2048_ffn_down", 2048, 6144, 2048, 32, 5, 20 },
        { "prefill2048_qkv", 2048, 2048, 2048, 32, 5, 20 },
        { "prefill4096_ffn_gate", 4096, 2048, 6144, 32, 3, 10 },
        { "prefill128_attn_v", 128, 2048, 512, 32, 10, 50 },
    };

    printf("%-22s %6s %6s %6s %4s | %10s %10s %8s | %s\n", "case", "m", "k", "n", "gs", "avg_us", "min_us", "GFLOPS",
           "flops");
    printf("-----------------------------------------------------------------------------\n");

    for (auto& c : cases) {
        Lcg rng(42u);
        std::vector<int64_t> x1Shape = { c.m, c.k };
        std::vector<int64_t> x2Shape = { c.n, c.k };
        std::vector<int64_t> x1sShape = { c.m };
        std::vector<int64_t> x2sShape = { c.k / c.gs, c.n };
        std::vector<int64_t> yShape = { c.m, c.n };

        std::vector<int8_t> x1(ShapeSize(x1Shape));
        std::vector<int8_t> x2(ShapeSize(x2Shape));
        std::vector<float> x1s(ShapeSize(x1sShape));
        std::vector<float> x2s(ShapeSize(x2sShape));
        std::vector<uint16_t> y(ShapeSize(yShape), 0);
        for (auto& v : x1) v = rng.Int8();
        for (auto& v : x2) v = rng.Int8();
        for (auto& v : x1s) v = rng.F32();
        for (auto& v : x2s) v = rng.F32();

        void* ws = nullptr;
        void *d1 = nullptr, *d2 = nullptr, *d1s = nullptr, *d2s = nullptr, *dy = nullptr;
        aclTensor *t1 = nullptr, *t2 = nullptr, *t1s = nullptr, *t2s = nullptr, *ty = nullptr;
        CreateAclTensor(x1, x1Shape, &d1, ACL_INT8, &t1);
        /* 对齐诊断(N1): 真实权重 tensor 在 llama buffer 内偏移仅 32B 对齐, 而 aclrtMalloc
         * 天然大页对齐 —— 用 X2_MISALIGN 环境变量模拟未对齐基址(默认 0 = 对齐对照) */
        {
            const char * mis = getenv("X2_MISALIGN");
            const size_t misBytes = (mis != nullptr) ? (size_t) atoi(mis) : 0;
            size_t sz = x2.size();
            if (aclrtMalloc(&d2, sz + 512, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) return 1;
            if (aclrtMemcpy((char *) d2 + misBytes, sz, x2.data(), sz, ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS)
                return 1;
            std::vector<int64_t> strides(x2Shape.size(), 1);
            for (int64_t i = (int64_t) x2Shape.size() - 2; i >= 0; i--)
                strides[i] = strides[i + 1] * x2Shape[i + 1];
            t2 = aclCreateTensor(x2Shape.data(), (int64_t) x2Shape.size(), ACL_INT8, strides.data(), 0,
                                 ACL_FORMAT_ND, x2Shape.data(), (int64_t) x2Shape.size(),
                                 (char *) d2 + misBytes);
        }
        CreateAclTensor(x1s, x1sShape, &d1s, ACL_FLOAT, &t1s);
        CreateAclTensor(x2s, x2sShape, &d2s, ACL_FLOAT, &t2s);
        CreateAclTensor(y, yShape, &dy, ACL_FLOAT16, &ty);

        // 两段式接口: executor 会被第二段消费, 每次迭代必须重建
        // (与 llama.cpp 真实路径一致, host 墙钟含 GetWorkspaceSize 开销)
        // N4 实验: EXEC_CACHE=1 时第二次起直接复用缓存的 executor(+同指针校验)
        static aclOpExecutor* gExec = nullptr;
        static uint64_t gWsSize = 0;
        static void* gWs = nullptr;
        static const bool gUseCache = (getenv("EXEC_CACHE") != nullptr);
        auto runOnce = [&]() -> int {
            if (gUseCache && gExec != nullptr) {
                return (aclnnQuantMatmulV5(gWs, gWsSize, gExec, stream) == 0) ? 0 : -1;
            }
            uint64_t wsSize = 0;
            aclOpExecutor* exec = nullptr;
            auto st = aclnnQuantMatmulV5GetWorkspaceSize(t1, t2, t1s, t2s, nullptr, nullptr, nullptr, nullptr,
                                                         nullptr, false, true, c.gs, ty, &wsSize, &exec);
            if (st != 0) return -1;
            if (wsSize > 0 && ws == nullptr) {
                if (aclrtMalloc(&ws, wsSize, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) return -1;
            }
            gExec = exec;
            gWsSize = wsSize;
            gWs = ws;
            return (aclnnQuantMatmulV5(ws, wsSize, exec, stream) == 0) ? 0 : -1;
        };

        // warmup
        for (int i = 0; i < c.warmup; i++) {
            CHECK_RET(runOnce() == 0, printf("warmup fail\n"); return 1);
        }
        CHECK_RET(aclrtSynchronizeStream(stream) == ACL_SUCCESS, printf("sync fail\n"); return 1);

        /* N4 语义校验(仅 EXEC_CACHE 模式): 复用提交的输出稳定性 + 换数据跟随性 */
        if (gUseCache) {
            std::vector<uint16_t> outA((size_t) (c.m * c.n));
            std::vector<uint16_t> outB(outA.size());
            aclrtMemcpy(outA.data(), outA.size() * 2, dy, outA.size() * 2, ACL_MEMCPY_DEVICE_TO_HOST);
            CHECK_RET(runOnce() == 0, printf("cache submit fail\n"); return 1);
            CHECK_RET(aclrtSynchronizeStream(stream) == ACL_SUCCESS, printf("sync fail\n"); return 1);
            aclrtMemcpy(outB.data(), outB.size() * 2, dy, outB.size() * 2, ACL_MEMCPY_DEVICE_TO_HOST);
            size_t diff = 0;
            for (size_t i = 0; i < outA.size(); i++) diff += (outA[i] != outB[i]);
            /* 换数据(同指针): x1 首块翻转符号 */
            std::vector<int8_t> x1b = x1;
            for (size_t i = 0; i < x1b.size(); i++) x1b[i] = (int8_t) (-x1b[i]);
            aclrtMemcpy(d1, x1b.size(), x1b.data(), x1b.size(), ACL_MEMCPY_HOST_TO_DEVICE);
            CHECK_RET(runOnce() == 0, printf("cache submit2 fail\n"); return 1);
            CHECK_RET(aclrtSynchronizeStream(stream) == ACL_SUCCESS, printf("sync fail\n"); return 1);
            std::vector<uint16_t> outC(outA.size());
            aclrtMemcpy(outC.data(), outC.size() * 2, dy, outC.size() * 2, ACL_MEMCPY_DEVICE_TO_HOST);
            size_t changed = 0;
            for (size_t i = 0; i < outA.size(); i++) changed += (outC[i] != outA[i]);
            printf("[EXEC_CACHE] %s m=%lld k=%lld n=%lld: reuse-stable-diff=%zu newdata-changed=%zu %s\n",
                   c.tag, (long long) c.m, (long long) c.k, (long long) c.n, diff, changed,
                   (changed > outA.size() / 2) ? "READS-PTR(cache usable)" : "SNAPSHOT(unusable)");
            /* 数据还原, 重新 warm 一遍(数据已变, 结果仍应稳定) */
            aclrtMemcpy(d1, x1.size(), x1.data(), x1.size(), ACL_MEMCPY_HOST_TO_DEVICE);
        }

        // timed
        std::vector<double> us;
        for (int i = 0; i < c.iters; i++) {
            auto t0 = std::chrono::steady_clock::now();
            CHECK_RET(runOnce() == 0, printf("exec fail\n"); return 1);
            CHECK_RET(aclrtSynchronizeStream(stream) == ACL_SUCCESS, printf("sync fail\n"); return 1);
            auto t1c = std::chrono::steady_clock::now();
            us.push_back(std::chrono::duration<double, std::micro>(t1c - t0).count());
        }
        double sum = 0, mn = 1e18;
        for (auto v : us) { sum += v; if (v < mn) mn = v; }
        double avg = sum / us.size();
        double gflops = 2.0 * (double) c.m * (double) c.n * (double) c.k / (avg * 1e3);
        printf("%-22s %6lld %6lld %6lld %4lld | %10.1f %10.1f %8.1f | %lld\n", c.tag, (long long) c.m,
               (long long) c.k, (long long) c.n, (long long) c.gs, avg, mn, gflops,
               (long long) (2 * c.m * c.n * c.k));

        aclDestroyTensor(t1); aclDestroyTensor(t2); aclDestroyTensor(t1s); aclDestroyTensor(t2s); aclDestroyTensor(ty);
        aclrtFree(d1); aclrtFree(d2); aclrtFree(d1s); aclrtFree(d2s); aclrtFree(dy);
        if (ws) aclrtFree(ws);
        (void)fflush(stdout);
    }

    aclrtDestroyStream(stream);
    aclrtResetDevice(devId);
    aclFinalize();
    return 0;
}
