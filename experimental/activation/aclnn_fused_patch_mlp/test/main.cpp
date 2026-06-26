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

#include "data_utils.h"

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

// ---- ★ 辅助函数: NPU 模式 ----
#ifndef __CCE_KT_TEST__
static void RunNpuMode()
{
    size_t xBytes = (size_t)N_PATCHES * IN_FEAT * sizeof(uint16_t);
    size_t yBytes = (size_t)N_PATCHES * HIDDEN * sizeof(uint16_t);
    size_t totW = ((size_t)IN_FEAT + (size_t)(NUM_LAYERS - 1u) * HIDDEN) * HIDDEN;
    size_t wBytes = totW * sizeof(uint16_t);
    size_t bBytes = (size_t)NUM_LAYERS * HIDDEN * sizeof(uint16_t);

    CHECK_ACL(aclInit(nullptr));

    int32_t devId = 0;
    aclrtContext ctx = nullptr;
    CHECK_ACL(aclrtSetDevice(devId));
    CHECK_ACL(aclrtCreateContext(&ctx, devId));

    aclrtStream stream = nullptr;
    CHECK_ACL(aclrtCreateStream(&stream));

    uint8_t *xHost, *wHost, *bHost, *yHost;
    CHECK_ACL(aclrtMallocHost((void**)&xHost, xBytes));
    CHECK_ACL(aclrtMallocHost((void**)&wHost, wBytes));
    CHECK_ACL(aclrtMallocHost((void**)&bHost, bBytes));
    CHECK_ACL(aclrtMallocHost((void**)&yHost, yBytes));

    ReadFile("./input/input_x.bin", xBytes, xHost, xBytes);
    ReadFile("./input/input_weights.bin", wBytes, wHost, wBytes);
    ReadFile("./input/input_biases.bin", bBytes, bHost, bBytes);

    void *xDev, *wDev, *bDev, *yDev;
    CHECK_ACL(aclrtMalloc(&xDev, xBytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc(&wDev, wBytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc(&bDev, bBytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc(&yDev, yBytes, ACL_MEM_MALLOC_HUGE_FIRST));

    CHECK_ACL(aclrtMemcpy(xDev, xBytes, xHost, xBytes, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy(wDev, wBytes, wHost, wBytes, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy(bDev, bBytes, bHost, bBytes, ACL_MEMCPY_HOST_TO_DEVICE));

    int64_t xShape[] = {(int64_t)N_PATCHES, (int64_t)IN_FEAT};
    int64_t xStr[] = {(int64_t)IN_FEAT, 1};
    int64_t wShape[] = {(int64_t)totW};
    int64_t wStr[] = {1};
    int64_t bShape[] = {(int64_t)NUM_LAYERS * (int64_t)HIDDEN};
    int64_t bStr[] = {1};
    int64_t yShape[] = {(int64_t)N_PATCHES, (int64_t)HIDDEN};
    int64_t yStr[] = {(int64_t)HIDDEN, 1};

    aclTensor* xT = aclCreateTensor(xShape, 2, ACL_FLOAT16, xStr, 0, ACL_FORMAT_ND, xShape, 2, xDev);
    aclTensor* wT = aclCreateTensor(wShape, 1, ACL_FLOAT16, wStr, 0, ACL_FORMAT_ND, wShape, 1, wDev);
    aclTensor* bT = aclCreateTensor(bShape, 1, ACL_FLOAT16, bStr, 0, ACL_FORMAT_ND, bShape, 1, bDev);
    aclTensor* yT = aclCreateTensor(yShape, 2, ACL_FLOAT16, yStr, 0, ACL_FORMAT_ND, yShape, 2, yDev);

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

    aclDestroyTensor(xT);
    aclDestroyTensor(wT);
    aclDestroyTensor(bT);
    aclDestroyTensor(yT);

    if (wsDev)
        CHECK_ACL(aclrtFree(wsDev));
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
    CHECK_ACL(aclrtResetDevice(devId));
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

// ---- ★ main 函数现在只有 20 行 ----
int main()
{
#ifdef __CCE_KT_TEST__
    RunCpuSimulation();
#else
    RunNpuMode();
#endif

    VerifyAndPrintGolden();
    return 0;
}