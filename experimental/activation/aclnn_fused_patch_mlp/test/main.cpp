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

#include "aclnn_fused_patch_mlp_test_utils.h"

#ifndef __CCE_KT_TEST__
#include "acl/acl.h"
#include "aclnn/acl_meta.h"
#include "aclnn_fused_patch_mlp.h"
#else
#include "tikicpulib.h"
#include "../op_host/aclnn_fused_patch_mlp_tiling.h"
extern "C" __global__ __aicore__ void fused_patch_mlp(GM_ADDR x, GM_ADDR weights, GM_ADDR biases, GM_ADDR y,
                                                      GM_ADDR workspace, GM_ADDR tiling);
#endif

static constexpr uint32_t BLOCK_DIM = 8u;
static constexpr uint32_t N_PATCHES = BLOCK_DIM * 64u;
static constexpr uint32_t IN_FEAT = 64u;
static constexpr uint32_t HIDDEN = 256u;
static constexpr uint32_t NUM_LAYERS = 3u;

// ---- ★ 辅助函数: 安全的内存分配与检查 ----
#ifdef __CCE_KT_TEST__
static inline uint8_t* SafeGmAlloc(size_t size, const char* name)
{
    uint8_t* ptr = (uint8_t*)AscendC::GmAlloc(size);
    if (ptr == nullptr) {
        fprintf(stderr, "[ERROR] Failed to allocate %zu bytes for %s\n", size, name);
        exit(1);
    }
    return ptr;
}
#endif

// ---- ★ 辅助函数: CPU 仿真模式 ----
#ifdef __CCE_KT_TEST__
static void RunCpuSimulation()
{
    size_t xBytes = (size_t)N_PATCHES * IN_FEAT * sizeof(uint16_t);
    size_t yBytes = (size_t)N_PATCHES * HIDDEN * sizeof(uint16_t);
    size_t totW = ((size_t)IN_FEAT + (size_t)(NUM_LAYERS - 1u) * HIDDEN) * HIDDEN;
    size_t wBytes = totW * sizeof(uint16_t);
    size_t bBytes = (size_t)NUM_LAYERS * HIDDEN * sizeof(uint16_t);
    static constexpr size_t tilingBytes = 8u * sizeof(uint32_t);
    constexpr size_t wsBytes = 16u * 1024u * 1024u;

    // 安全分配所有缓冲区
    uint8_t* x = SafeGmAlloc(xBytes, "x");
    uint8_t* weights = SafeGmAlloc(wBytes, "weights");
    uint8_t* biases = SafeGmAlloc(bBytes, "biases");
    uint8_t* y = SafeGmAlloc(yBytes, "y");
    uint8_t* ws = SafeGmAlloc(wsBytes, "workspace");
    uint8_t* tiling = SafeGmAlloc(tilingBytes, "tiling");

    // 读取输入数据
    ReadFile("./input/input_x.bin", xBytes, x, xBytes);
    ReadFile("./input/input_weights.bin", wBytes, weights, wBytes);
    ReadFile("./input/input_biases.bin", bBytes, biases, bBytes);
    ReadFile("./input/tiling.bin", tilingBytes, tiling, tilingBytes);

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(fused_patch_mlp, BLOCK_DIM, x, weights, biases, y, ws, tiling);

    WriteFile("./output/output_y.bin", y, yBytes);
    printf("[CPU] kernel executed, output written.\n");
    printf("[OUTPUT first 5] ");
    PrintData(y, 5, PrintType::HALF);

    // 释放所有分配的内存
    AscendC::GmFree(x);
    AscendC::GmFree(weights);
    AscendC::GmFree(biases);
    AscendC::GmFree(y);
    AscendC::GmFree(ws);
    AscendC::GmFree(tiling);
}
#endif

// ---- ★ NPU 辅助函数: 计算大小 ----
#ifndef __CCE_KT_TEST__
static void GetNpuSizes(size_t& xBytes, size_t& yBytes, size_t& wBytes, size_t& bBytes, size_t& totW)
{
    xBytes = (size_t)N_PATCHES * IN_FEAT * sizeof(uint16_t);
    yBytes = (size_t)N_PATCHES * HIDDEN * sizeof(uint16_t);
    totW = ((size_t)IN_FEAT + (size_t)(NUM_LAYERS - 1u) * HIDDEN) * HIDDEN;
    wBytes = totW * sizeof(uint16_t);
    bBytes = (size_t)NUM_LAYERS * HIDDEN * sizeof(uint16_t);
}
#endif

// ---- ★ NPU 辅助函数: 初始化 NPU 上下文 ----
#ifndef __CCE_KT_TEST__
static void InitNpuContext(aclrtContext& ctx, aclrtStream& stream)
{
    CHECK_ACL(aclInit(nullptr));

    int32_t devId = 0;
    CHECK_ACL(aclrtSetDevice(devId));
    CHECK_ACL(aclrtCreateContext(&ctx, devId));
    CHECK_ACL(aclrtCreateStream(&stream));
}
#endif

// ---- ★ NPU 辅助函数: 分配 Host 内存并读取数据 ----
#ifndef __CCE_KT_TEST__
static void AllocHostAndReadData(size_t xBytes, size_t wBytes, size_t bBytes, size_t yBytes, uint8_t*& xHost,
                                 uint8_t*& wHost, uint8_t*& bHost, uint8_t*& yHost)
{
    CHECK_ACL(aclrtMallocHost((void**)&xHost, xBytes));
    CHECK_ACL(aclrtMallocHost((void**)&wHost, wBytes));
    CHECK_ACL(aclrtMallocHost((void**)&bHost, bBytes));
    CHECK_ACL(aclrtMallocHost((void**)&yHost, yBytes));

    ReadFile("./input/input_x.bin", xBytes, xHost, xBytes);
    ReadFile("./input/input_weights.bin", wBytes, wHost, wBytes);
    ReadFile("./input/input_biases.bin", bBytes, bHost, bBytes);
}
#endif

// ---- ★ NPU 辅助函数: 分配 Device 内存并拷贝数据 ----
#ifndef __CCE_KT_TEST__
static void AllocDeviceAndCopyData(size_t xBytes, size_t wBytes, size_t bBytes, size_t yBytes, uint8_t* xHost,
                                   uint8_t* wHost, uint8_t* bHost, void*& xDev, void*& wDev, void*& bDev, void*& yDev)
{
    CHECK_ACL(aclrtMalloc(&xDev, xBytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc(&wDev, wBytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc(&bDev, bBytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc(&yDev, yBytes, ACL_MEM_MALLOC_HUGE_FIRST));

    CHECK_ACL(aclrtMemcpy(xDev, xBytes, xHost, xBytes, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy(wDev, wBytes, wHost, wBytes, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy(bDev, bBytes, bHost, bBytes, ACL_MEMCPY_HOST_TO_DEVICE));
}
#endif

// ---- ★ NPU 辅助函数: 创建张量 ----
#ifndef __CCE_KT_TEST__
static void CreateNpuTensors(size_t totW, void* xDev, void* wDev, void* bDev, void* yDev, aclTensor*& xT,
                             aclTensor*& wT, aclTensor*& bT, aclTensor*& yT)
{
    int64_t xShape[] = {(int64_t)N_PATCHES, (int64_t)IN_FEAT};
    int64_t xStr[] = {(int64_t)IN_FEAT, 1};
    int64_t wShape[] = {(int64_t)totW};
    int64_t wStr[] = {1};
    int64_t bShape[] = {(int64_t)NUM_LAYERS * (int64_t)HIDDEN};
    int64_t bStr[] = {1};
    int64_t yShape[] = {(int64_t)N_PATCHES, (int64_t)HIDDEN};
    int64_t yStr[] = {(int64_t)HIDDEN, 1};

    xT = aclCreateTensor(xShape, 2, ACL_FLOAT16, xStr, 0, ACL_FORMAT_ND, xShape, 2, xDev);
    wT = aclCreateTensor(wShape, 1, ACL_FLOAT16, wStr, 0, ACL_FORMAT_ND, wShape, 1, wDev);
    bT = aclCreateTensor(bShape, 1, ACL_FLOAT16, bStr, 0, ACL_FORMAT_ND, bShape, 1, bDev);
    yT = aclCreateTensor(yShape, 2, ACL_FLOAT16, yStr, 0, ACL_FORMAT_ND, yShape, 2, yDev);
}
#endif

// ---- ★ NPU 辅助函数: 执行内核 ----
#ifndef __CCE_KT_TEST__
static void ExecuteNpuKernel(aclTensor* xT, aclTensor* wT, aclTensor* bT, aclTensor* yT, aclrtStream stream,
                             uint8_t* yHost, size_t yBytes, void* yDev)
{
    uint64_t wsSize = 0u;
    aclOpExecutor* executor = nullptr;
    CHECK_ACL(aclnnFusedPatchMlpGetWorkspaceSize(xT, wT, bT, (int64_t)NUM_LAYERS, yT, &wsSize, &executor));

    void* wsDev = nullptr;
    if (wsSize > 0u) {
        CHECK_ACL(aclrtMalloc(&wsDev, wsSize, ACL_MEM_MALLOC_HUGE_FIRST));
    }

    CHECK_ACL(aclnnFusedPatchMlp(wsDev, wsSize, executor, stream));
    CHECK_ACL(aclrtSynchronizeStream(stream));

    CHECK_ACL(aclrtMemcpy(yHost, yBytes, yDev, yBytes, ACL_MEMCPY_DEVICE_TO_HOST));
    WriteFile("./output/output_y.bin", yHost, yBytes);
    printf("[NPU] kernel executed, output written.\n");
    printf("[OUTPUT first 5] ");
    PrintData(yHost, 5, PrintType::HALF);

    if (wsDev) {
        CHECK_ACL(aclrtFree(wsDev));
    }
}
#endif

// ---- ★ NPU 辅助函数: 清理资源 ----
#ifndef __CCE_KT_TEST__
static void CleanupNpuResources(aclTensor* xT, aclTensor* wT, aclTensor* bT, aclTensor* yT, void* xDev, void* wDev,
                                void* bDev, void* yDev, uint8_t* xHost, uint8_t* wHost, uint8_t* bHost, uint8_t* yHost,
                                aclrtStream stream, aclrtContext ctx)
{
    aclDestroyTensor(xT);
    aclDestroyTensor(wT);
    aclDestroyTensor(bT);
    aclDestroyTensor(yT);

    CHECK_ACL(aclrtFree(xDev));
    CHECK_ACL(aclrtFree(wDev));
    CHECK_ACL(aclrtFree(bDev));
    CHECK_ACL(aclrtFree(yDev));
    CHECK_ACL(aclrtFreeHost(xHost));
    CHECK_ACL(aclrtFreeHost(wHost));
    CHECK_ACL(aclrtFreeHost(bHost));
    CHECK_ACL(aclrtFreeHost(yHost));
    CHECK_ACL(aclrtDestroyStream(stream));
    CHECK_ACL(aclrtDestroyContext(ctx));
    CHECK_ACL(aclrtResetDevice(0));
    CHECK_ACL(aclFinalize());
}
#endif

// ---- ★ 辅助函数: 验证结果 ----
static void VerifyAndPrintGolden()
{
    VerifyResult("./output/output_y.bin", "./output/golden.bin", (size_t)N_PATCHES * HIDDEN);

    uint16_t g5[5];
    ReadFile("./output/golden.bin", sizeof(g5), g5, sizeof(g5));
    printf("[GOLDEN  first 5] ");
    PrintData(g5, 5, PrintType::HALF);
}

// ---- ★ main 函数 ----
int main()
{
#ifdef __CCE_KT_TEST__
    RunCpuSimulation();
#else
    // 1. 计算大小
    size_t xBytes, yBytes, wBytes, bBytes, totW;
    GetNpuSizes(xBytes, yBytes, wBytes, bBytes, totW);

    // 2. 初始化 NPU 上下文
    aclrtContext ctx = nullptr;
    aclrtStream stream = nullptr;
    InitNpuContext(ctx, stream);

    // 3. 分配 Host 内存并读取数据
    uint8_t *xHost = nullptr, *wHost = nullptr, *bHost = nullptr, *yHost = nullptr;
    AllocHostAndReadData(xBytes, wBytes, bBytes, yBytes, xHost, wHost, bHost, yHost);

    // 4. 分配 Device 内存并拷贝数据
    void *xDev = nullptr, *wDev = nullptr, *bDev = nullptr, *yDev = nullptr;
    AllocDeviceAndCopyData(xBytes, wBytes, bBytes, yBytes, xHost, wHost, bHost, xDev, wDev, bDev, yDev);

    // 5. 创建张量
    aclTensor *xT = nullptr, *wT = nullptr, *bT = nullptr, *yT = nullptr;
    CreateNpuTensors(totW, xDev, wDev, bDev, yDev, xT, wT, bT, yT);

    // 6. 执行内核
    ExecuteNpuKernel(xT, wT, bT, yT, stream, yHost, yBytes, yDev);

    // 7. 清理资源
    CleanupNpuResources(xT, wT, bT, yT, xDev, wDev, bDev, yDev, xHost, wHost, bHost, yHost, stream, ctx);
#endif

    VerifyAndPrintGolden();
    return 0;
}
