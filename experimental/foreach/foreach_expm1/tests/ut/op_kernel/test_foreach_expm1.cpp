/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * Licensed under the Apache License, Version 2.0 (the "License");
 */

#include <array>
#include <vector>
#include <iostream>
#include <cstdint>
#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "../../../../foreach_utils/op_host/foreach_tiling_def.h"
#include "kernel_operator.h"

extern "C" __global__ __aicore__ void foreach_expm1(
    GM_ADDR inputs_1, GM_ADDR outputs, GM_ADDR workspace, GM_ADDR tiling);

class foreach_expm1_test : public testing::Test
{
protected:
    static void SetUpTestCase() { std::cout << "foreach_expm1_test SetUp\n" << std::endl; }
    static void TearDownTestCase() { std::cout << "foreach_expm1_test TearDown\n" << std::endl; }
};

TEST_F(foreach_expm1_test, test_case_float16)
{
    size_t dataCount = 128;
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    uint32_t blockDim = 1;

    size_t sysWorkspaceSize = 1024 * 1024;
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(sysWorkspaceSize);
    size_t tilingSize = sizeof(ForeachCommonTilingData);
    uint8_t* tilingBuf = (uint8_t*)AscendC::GmAlloc(tilingSize);
    auto* tiling = reinterpret_cast<ForeachCommonTilingData*>(tilingBuf);
    tiling->inputsTensorUbSize = dataCount;
    tiling->tensorDataCountList[0] = dataCount;

    uint8_t* x1 = (uint8_t*)AscendC::GmAlloc(dataCount * sizeof(half));
    uint8_t* x2 = (uint8_t*)AscendC::GmAlloc(dataCount * sizeof(half));

    ICPU_SET_TILING_KEY(1);
    ICPU_RUN_KF(foreach_expm1, blockDim, x1, x2, workspace, tilingBuf);

    AscendC::GmFree((void*)x1);
    AscendC::GmFree((void*)x2);
    AscendC::GmFree((void*)workspace);
    AscendC::GmFree((void*)tilingBuf);
}

TEST_F(foreach_expm1_test, test_case_int16)
{
    size_t dataCount = 32;
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    uint32_t blockDim = 1;

    size_t sysWorkspaceSize = 1024 * 1024;
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(sysWorkspaceSize);
    size_t tilingSize = sizeof(ForeachCommonTilingData);
    uint8_t* tilingBuf = (uint8_t*)AscendC::GmAlloc(tilingSize);
    auto* tiling = reinterpret_cast<ForeachCommonTilingData*>(tilingBuf);
    tiling->inputsTensorUbSize = dataCount;
    tiling->tensorDataCountList[0] = dataCount;

    uint8_t* x1 = (uint8_t*)AscendC::GmAlloc(dataCount * sizeof(int16_t));
    uint8_t* x2 = (uint8_t*)AscendC::GmAlloc(dataCount * sizeof(int16_t));

    ICPU_SET_TILING_KEY(5);
    ICPU_RUN_KF(foreach_expm1, blockDim, x1, x2, workspace, tilingBuf);

    AscendC::GmFree((void*)x1);
    AscendC::GmFree((void*)x2);
    AscendC::GmFree((void*)workspace);
    AscendC::GmFree((void*)tilingBuf);
}