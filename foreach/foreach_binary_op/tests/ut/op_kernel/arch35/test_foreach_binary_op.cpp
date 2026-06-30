/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_foreach_binary_op.cpp
 * \brief arch35 (Ascend950) SIMT kernel UT for foreach_binary_op.
 *        Drives the per-core multi-tensor process functions on the CPU simulator
 *        (tikicpulib). Inputs/expected outputs are built in-memory (no python ref).
 *        Covers op_code add/sub/mul/div (fp32), int32 mul + integer div-by-zero guard,
 *        and fp16/bf16 add smoke (exact-integer inputs).
 */

#include <array>
#include <vector>
#include <iostream>
#include <string>
#include <cstdint>
#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "data_utils.h"

// Skip the host-only tiling template header (ASCENDC_TPL_*) when compiling the kernel for CPU UT.
#define FOREACH_BINARY_OP_TILING_KEY_H
#include "../../../../op_kernel/arch35/foreach_binary_op_simt.h"

using namespace std;
using namespace NsForeachBinaryOp;

namespace {
template <typename T1, typename T2>
inline T1 CeilA2B(T1 a, T2 b) { return (a + b - 1) / b; }

// Build a ListTensorDesc GM buffer (same layout the kernel's ListTensorDesc expects),
// filling each tensor's data from hostData. Returns the descriptor GM pointer.
template <typename T>
uint8_t* CreateTensorList(const std::vector<std::vector<uint64_t>>& shapeInfos,
                          const std::vector<std::vector<T>>& hostData)
{
    uint64_t tensorListDescCount = 1 + shapeInfos.size() * 2;
    for (auto& s : shapeInfos) tensorListDescCount += s.size();
    std::vector<uint64_t> shapeSizeList;
    uint64_t* desc = (uint64_t*)AscendC::GmAlloc(tensorListDescCount * sizeof(uint64_t));
    *desc = (tensorListDescCount - shapeInfos.size()) * sizeof(uint64_t);
    uint64_t addrIndex = 0;
    for (size_t i = 0; i < shapeInfos.size(); i++) {
        addrIndex++;
        uint16_t dimCount = shapeInfos[i].size();
        *(desc + addrIndex) = ((uint64_t)(i) << 32) + dimCount;
        uint64_t shapeSize = 1;
        for (size_t j = 0; j < dimCount; j++) {
            addrIndex++;
            *(desc + addrIndex) = shapeInfos[i][j];
            shapeSize *= shapeInfos[i][j];
        }
        shapeSizeList.push_back(shapeSize);
    }
    for (size_t i = 0; i < shapeInfos.size(); i++) {
        addrIndex++;
        uint64_t dataSize = shapeSizeList[i] * sizeof(T);
        uint8_t* dataPtr = (uint8_t*)AscendC::GmAlloc(CeilA2B(dataSize, 32) * 32);
        T* tp = reinterpret_cast<T*>(dataPtr);
        for (uint64_t e = 0; e < shapeSizeList[i]; ++e) tp[e] = hostData[i][e];
        *(desc + addrIndex) = (uint64_t)dataPtr;
    }
    return (uint8_t*)desc;
}

template <typename T>
T* GetTensorPtr(uint8_t* addr, size_t i)
{
    uint64_t off = *((uint64_t*)addr);
    uint8_t* dataAddr = addr + off;
    return reinterpret_cast<T*>(*((uint64_t*)dataAddr + i));
}

void FreeTensorList(uint8_t* addr, size_t numTensors)
{
    uint64_t off = *((uint64_t*)addr);
    uint8_t* dataAddr = addr + off;
    for (size_t i = 0; i < numTensors; i++) AscendC::GmFree((void*)(*((uint64_t*)dataAddr + i)));
    AscendC::GmFree((void*)addr);
}

// Fill a single-core tiling-data covering the whole tensor list.
uint8_t* MakeTiling(const std::vector<uint64_t>& counts)
{
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(sizeof(ForeachBinaryOpTilingData));
    ForeachBinaryOpTilingData* td = reinterpret_cast<ForeachBinaryOpTilingData*>(tiling);
    int64_t total = 0;
    for (size_t i = 0; i < counts.size(); ++i) {
        td->tensorDataCountList[i] = static_cast<int64_t>(counts[i]);
        total += static_cast<int64_t>(counts[i]);
    }
    td->needCoreNum = 1;
    td->tensorCount = static_cast<int32_t>(counts.size());
    td->totalElements = total;
    td->tensorStartList[0] = 0;
    td->tensorEndList[0] = static_cast<uint16_t>(counts.size() - 1);
    td->tensorStartOffsetList[0] = 0;
    td->tensorEndOffsetList[0] = static_cast<int64_t>(counts.back()) - 1;
    return tiling;
}

template <uint32_t OP>
void run_fp32(GM_ADDR x1, GM_ADDR x2, GM_ADDR y, GM_ADDR ws, GM_ADDR tiling)
{
    auto* td = reinterpret_cast<const ForeachBinaryOpTilingData*>(tiling);
    ForeachBinaryOpProcessFp32<OP>(x1, x2, y, td);
}
template <uint32_t OP>
void run_int32(GM_ADDR x1, GM_ADDR x2, GM_ADDR y, GM_ADDR ws, GM_ADDR tiling)
{
    auto* td = reinterpret_cast<const ForeachBinaryOpTilingData*>(tiling);
    ForeachBinaryOpProcessInt32<OP>(x1, x2, y, td);
}
template <uint32_t OP>
void run_fp16(GM_ADDR x1, GM_ADDR x2, GM_ADDR y, GM_ADDR ws, GM_ADDR tiling)
{
    auto* td = reinterpret_cast<const ForeachBinaryOpTilingData*>(tiling);
    ForeachBinaryOpProcessFp16<OP>(x1, x2, y, td);
}
template <uint32_t OP>
void run_bf16(GM_ADDR x1, GM_ADDR x2, GM_ADDR y, GM_ADDR ws, GM_ADDR tiling)
{
    auto* td = reinterpret_cast<const ForeachBinaryOpTilingData*>(tiling);
    ForeachBinaryOpProcessBf16<OP>(x1, x2, y, td);
}

float ApplyF(float a, float b, uint32_t op)
{
    switch (op) {
        case 0: return a + b;
        case 1: return a - b;
        case 2: return a * b;
        default: return a / b;
    }
}
}  // namespace

class foreach_binary_op_test : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "foreach_binary_op_test SetUp\n" << std::endl; }
    static void TearDownTestCase() { std::cout << "foreach_binary_op_test TearDown\n" << std::endl; }
};

// ---- fp32: add / sub / mul / div over 2 tensors ----
template <uint32_t OP>
static void RunFp32Case()
{
    std::vector<std::vector<uint64_t>> shapes = {{4, 4}, {2, 8}};
    std::vector<uint64_t> counts = {16, 16};
    std::vector<std::vector<float>> x1(2), x2(2), zero(2);
    for (size_t t = 0; t < 2; ++t) {
        x1[t].resize(counts[t]);
        x2[t].resize(counts[t]);
        zero[t].assign(counts[t], 0.0f);
        for (uint64_t e = 0; e < counts[t]; ++e) {
            x1[t][e] = static_cast<float>(e + 1);
            x2[t][e] = static_cast<float>((e % 5) + 2);  // nonzero divisor
        }
    }
    uint8_t* gx1 = CreateTensorList<float>(shapes, x1);
    uint8_t* gx2 = CreateTensorList<float>(shapes, x2);
    uint8_t* gy = CreateTensorList<float>(shapes, zero);
    uint8_t* ws = (uint8_t*)AscendC::GmAlloc(16 * 1024 * 1024);
    uint8_t* tiling = MakeTiling(counts);

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    auto kf = [](GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR w, GM_ADDR t) { run_fp32<OP>(a, b, c, w, t); };
    ICPU_RUN_KF(kf, 1, gx1, gx2, gy, ws, tiling);

    for (size_t t = 0; t < 2; ++t) {
        float* yp = GetTensorPtr<float>(gy, t);
        for (uint64_t e = 0; e < counts[t]; ++e) {
            EXPECT_NEAR(yp[e], ApplyF(x1[t][e], x2[t][e], OP), 1e-4f) << "tensor " << t << " elem " << e;
        }
    }
    FreeTensorList(gx1, 2); FreeTensorList(gx2, 2); FreeTensorList(gy, 2);
    AscendC::GmFree(ws); AscendC::GmFree(tiling);
}

TEST_F(foreach_binary_op_test, fp32_add) { RunFp32Case<OP_CODE_ADD>(); }
TEST_F(foreach_binary_op_test, fp32_sub) { RunFp32Case<OP_CODE_SUB>(); }
TEST_F(foreach_binary_op_test, fp32_mul) { RunFp32Case<OP_CODE_MUL>(); }
TEST_F(foreach_binary_op_test, fp32_div) { RunFp32Case<OP_CODE_DIV>(); }

// ---- int32 mul (exact) ----
TEST_F(foreach_binary_op_test, int32_mul)
{
    std::vector<std::vector<uint64_t>> shapes = {{8}};
    std::vector<uint64_t> counts = {8};
    std::vector<std::vector<int32_t>> x1(1), x2(1), zero(1);
    x1[0] = {1, 2, 3, 4, 5, 6, 7, 8};
    x2[0] = {2, 2, 2, 2, 3, 3, 3, 3};
    zero[0].assign(8, 0);
    uint8_t* gx1 = CreateTensorList<int32_t>(shapes, x1);
    uint8_t* gx2 = CreateTensorList<int32_t>(shapes, x2);
    uint8_t* gy = CreateTensorList<int32_t>(shapes, zero);
    uint8_t* ws = (uint8_t*)AscendC::GmAlloc(16 * 1024 * 1024);
    uint8_t* tiling = MakeTiling(counts);

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    auto kf = [](GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR w, GM_ADDR t) { run_int32<OP_CODE_MUL>(a, b, c, w, t); };
    ICPU_RUN_KF(kf, 1, gx1, gx2, gy, ws, tiling);

    int32_t* yp = GetTensorPtr<int32_t>(gy, 0);
    for (int i = 0; i < 8; ++i) EXPECT_EQ(yp[i], x1[0][i] * x2[0][i]) << "elem " << i;
    FreeTensorList(gx1, 1); FreeTensorList(gx2, 1); FreeTensorList(gy, 1);
    AscendC::GmFree(ws); AscendC::GmFree(tiling);
}

// ---- int32 div with divisor 0: kernel guards integer div-by-zero -> result 0 ----
TEST_F(foreach_binary_op_test, int32_div_zero_guard)
{
    std::vector<std::vector<uint64_t>> shapes = {{6}};
    std::vector<uint64_t> counts = {6};
    std::vector<std::vector<int32_t>> x1(1), x2(1), zero(1);
    x1[0] = {10, 20, 30, 40, 50, 60};
    x2[0] = {2, 0, 5, 0, 10, 3};   // some zero divisors
    zero[0].assign(6, -1);
    uint8_t* gx1 = CreateTensorList<int32_t>(shapes, x1);
    uint8_t* gx2 = CreateTensorList<int32_t>(shapes, x2);
    uint8_t* gy = CreateTensorList<int32_t>(shapes, zero);
    uint8_t* ws = (uint8_t*)AscendC::GmAlloc(16 * 1024 * 1024);
    uint8_t* tiling = MakeTiling(counts);

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    auto kf = [](GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR w, GM_ADDR t) { run_int32<OP_CODE_DIV>(a, b, c, w, t); };
    ICPU_RUN_KF(kf, 1, gx1, gx2, gy, ws, tiling);

    int32_t* yp = GetTensorPtr<int32_t>(gy, 0);
    for (int i = 0; i < 6; ++i) {
        int32_t expect = (x2[0][i] == 0) ? 0 : (x1[0][i] / x2[0][i]);
        EXPECT_EQ(yp[i], expect) << "elem " << i;
    }
    FreeTensorList(gx1, 1); FreeTensorList(gx2, 1); FreeTensorList(gy, 1);
    AscendC::GmFree(ws); AscendC::GmFree(tiling);
}

// ---- fp16 add smoke (exact-integer inputs so float<->half is lossless) ----
TEST_F(foreach_binary_op_test, fp16_add)
{
    std::vector<std::vector<uint64_t>> shapes = {{8}};
    std::vector<uint64_t> counts = {8};
    std::vector<std::vector<half>> x1(1), x2(1), zero(1);
    for (int i = 0; i < 8; ++i) {
        x1[0].push_back(static_cast<half>(static_cast<float>(i + 1)));
        x2[0].push_back(static_cast<half>(static_cast<float>(2)));
        zero[0].push_back(static_cast<half>(0.0f));
    }
    uint8_t* gx1 = CreateTensorList<half>(shapes, x1);
    uint8_t* gx2 = CreateTensorList<half>(shapes, x2);
    uint8_t* gy = CreateTensorList<half>(shapes, zero);
    uint8_t* ws = (uint8_t*)AscendC::GmAlloc(16 * 1024 * 1024);
    uint8_t* tiling = MakeTiling(counts);

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    auto kf = [](GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR w, GM_ADDR t) { run_fp16<OP_CODE_ADD>(a, b, c, w, t); };
    ICPU_RUN_KF(kf, 1, gx1, gx2, gy, ws, tiling);

    half* yp = GetTensorPtr<half>(gy, 0);
    for (int i = 0; i < 8; ++i) {
        EXPECT_NEAR(static_cast<float>(yp[i]), static_cast<float>(i + 1) + 2.0f, 1e-2f) << "elem " << i;
    }
    FreeTensorList(gx1, 1); FreeTensorList(gx2, 1); FreeTensorList(gy, 1);
    AscendC::GmFree(ws); AscendC::GmFree(tiling);
}

// ---- bf16 add smoke (exact-integer inputs) ----
TEST_F(foreach_binary_op_test, bf16_add)
{
    std::vector<std::vector<uint64_t>> shapes = {{8}};
    std::vector<uint64_t> counts = {8};
    std::vector<std::vector<bfloat16_t>> x1(1), x2(1), zero(1);
    for (int i = 0; i < 8; ++i) {
        x1[0].push_back(static_cast<bfloat16_t>(static_cast<float>(i + 1)));
        x2[0].push_back(static_cast<bfloat16_t>(static_cast<float>(3)));
        zero[0].push_back(static_cast<bfloat16_t>(0.0f));
    }
    uint8_t* gx1 = CreateTensorList<bfloat16_t>(shapes, x1);
    uint8_t* gx2 = CreateTensorList<bfloat16_t>(shapes, x2);
    uint8_t* gy = CreateTensorList<bfloat16_t>(shapes, zero);
    uint8_t* ws = (uint8_t*)AscendC::GmAlloc(16 * 1024 * 1024);
    uint8_t* tiling = MakeTiling(counts);

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    auto kf = [](GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR w, GM_ADDR t) { run_bf16<OP_CODE_ADD>(a, b, c, w, t); };
    ICPU_RUN_KF(kf, 1, gx1, gx2, gy, ws, tiling);

    bfloat16_t* yp = GetTensorPtr<bfloat16_t>(gy, 0);
    for (int i = 0; i < 8; ++i) {
        EXPECT_NEAR(static_cast<float>(yp[i]), static_cast<float>(i + 1) + 3.0f, 1e-1f) << "elem " << i;
    }
    FreeTensorList(gx1, 1); FreeTensorList(gx2, 1); FreeTensorList(gy, 1);
    AscendC::GmFree(ws); AscendC::GmFree(tiling);
}
