/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <array>
#include <cmath>
#include <algorithm>
#include <limits>
#include <type_traits>
#include <vector>
#include <iostream>
#include <string>
#include <cstdint>
#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "data_utils.h"

#include <cstdint>

using namespace std;

extern "C" __global__ __aicore__ void silu_grad(GM_ADDR dy, GM_ADDR x, GM_ADDR dx, GM_ADDR workspace, GM_ADDR tiling);

class silu_grad_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "silu_grad_test SetUp\n" << endl; }
    static void TearDownTestCase() { cout << "silu_grad_test TearDown\n" << endl; }
};

namespace {
double ReferenceSiluGrad(double dy, double x)
{
    const double e = std::exp(x < 0.0 ? x : -x);
    const double sigmoid = x < 0.0 ? e / (1.0 + e) : 1.0 / (1.0 + e);
    return dy * sigmoid * (1.0 + x * (1.0 - sigmoid));
}

template <typename Dy, typename X, typename Dx>
void CheckNumerics(uint64_t combination, bool withLoops, uint32_t elementNum, bool broadcastDy, bool special = false,
                   bool largeGradient = false)
{
    const float largest = std::is_same_v<X, float> ? std::numeric_limits<float>::max() :
                                                     (std::is_same_v<X, half> ? 65504.0f : 0x1.fep127f);
    const float largestDy = std::is_same_v<Dy, float> ? std::numeric_limits<float>::max() :
                                                        (std::is_same_v<Dy, half> ? 65504.0f : 0x1.fep127f);
    const std::array<float, 23> values = {-largest, -109.1875f, -100.0f, -90.0f,   -88.75f, -80.0f,    -20.0f,  -12.0f,
                                          -5.0f,    -1.28f,     -1.0f,   -0.0001f, -0.0f,   0.0f,      0.0001f, 1.0f,
                                          2.4f,     5.0f,       12.0f,   20.0f,    80.0f,   109.1875f, largest};
    auto* dy = reinterpret_cast<Dy*>(AscendC::GmAlloc(elementNum * sizeof(Dy)));
    auto* x = reinterpret_cast<X*>(AscendC::GmAlloc(elementNum * sizeof(X)));
    auto* dx = reinterpret_cast<Dx*>(AscendC::GmAlloc(elementNum * sizeof(Dx)));
    auto* workspace = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(16 * 1024 * 1024));
    auto* data = reinterpret_cast<SiluGradTilingData*>(AscendC::GmAlloc(sizeof(SiluGradTilingData)));
    *data = {};
    const uint32_t tileNum = 64;
    const uint32_t tileCount = (elementNum + tileNum - 1) / tileNum;
    data->blockFormer = tileCount;
    data->blockTail = tileCount;
    data->ubFormer = tileNum;
    data->ubOuter = tileCount;
    data->ubTail = (elementNum - 1) % tileNum + 1;
    data->shapeLen = withLoops ? 6 : 5;
    data->ubSplitAxis = 0;
    data->dimProductBeforeUbInner = 1;
    data->elemNum = tileNum;
    for (int dim = 0; dim < data->shapeLen; ++dim) {
        data->input0Dims[dim] = (dim == 0 && !broadcastDy) ? elementNum : 1;
        data->input1Dims[dim] = dim == 0 ? elementNum : 1;
        data->outputDims[dim] = dim == 0 ? elementNum : 1;
        data->input0Strides[dim] = (dim == 0 && broadcastDy) ? 0 : 1;
        data->input1Strides[dim] = 1;
        data->outputStrides[dim] = 1;
    }
    for (uint32_t i = 0; i < elementNum; ++i) {
        dy[i] = static_cast<Dy>((i % 3 == 0) ? -0.03125f : 1.0f);
        x[i] = static_cast<X>(values[i % values.size()]);
        dx[i] = static_cast<Dx>(123.0f);
    }
    if (largeGradient) {
        const std::array<float, 8> tailX = {-20.0f, -88.0f, -90.0f, -100.0f, -109.1875f, -150.0f, -180.0f, -181.0f};
        for (uint32_t i = 0; i < elementNum; ++i) {
            x[i] = static_cast<X>(tailX[i % tailX.size()]);
            dy[i] = static_cast<Dy>(largestDy);
        }
    }
    if (special) {
        const float inf = std::numeric_limits<float>::infinity();
        const float nan = std::numeric_limits<float>::quiet_NaN();
        const std::array<float, 9> specialX = {-inf, inf, nan, 0.0f, -0.0f, 2.4f, 2.4f, -5.0f, 1.0f};
        const std::array<float, 9> specialDy = {1.0f, 1.0f, 1.0f, inf, -inf, largestDy, -largestDy, nan, largestDy};
        for (uint32_t i = 0; i < elementNum; ++i) {
            x[i] = static_cast<X>(specialX[i % specialX.size()]);
            dy[i] = static_cast<Dy>(specialDy[i % specialDy.size()]);
        }
    }
    const uint64_t key = combination * 100000000000000ULL + 1000100ULL + (withLoops ? 1000ULL : 0ULL);
    ICPU_SET_TILING_KEY(key);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(silu_grad, 1, reinterpret_cast<GM_ADDR>(dy), reinterpret_cast<GM_ADDR>(x),
                reinterpret_cast<GM_ADDR>(dx), reinterpret_cast<GM_ADDR>(workspace), reinterpret_cast<GM_ADDR>(data));
    const double tolerance = std::is_same_v<Dx, float> ? 2e-6 : (std::is_same_v<Dx, half> ? 8e-4 : 6e-3);
    for (uint32_t i = 0; i < elementNum; ++i) {
        const double expected = ReferenceSiluGrad(static_cast<float>(dy[broadcastDy ? 0 : i]),
                                                  static_cast<float>(x[i]));
        const double actual = static_cast<float>(dx[i]);
        const double largestOutput = std::is_same_v<Dx, float> ?
                                         std::numeric_limits<float>::max() :
                                         (std::is_same_v<Dx, half> ? 65504.0 : static_cast<double>(0x1.fep127f));
        // Use the independent double reference, not the simulator's scalar low-precision conversion.
        const double rounded = std::isfinite(expected) && std::abs(expected) > largestOutput ?
                                   std::copysign(std::numeric_limits<double>::infinity(), expected) :
                                   expected;
        if (std::isnan(rounded)) {
            // Low-precision casts follow the caller's saturation policy (NaN or zero).
            const bool validNan = std::isnan(actual) || (!std::is_same_v<Dx, float> && actual == 0.0);
            EXPECT_TRUE(validNan) << "index=" << i << " actual=" << actual;
        } else if (std::isinf(rounded)) {
            // The SDK permits Inf or the signed dtype maximum for low-precision overflow.
            const bool validOverflow = std::isinf(actual) ||
                                       (!std::is_same_v<Dx, float> && std::abs(actual) == largestOutput);
            EXPECT_TRUE(validOverflow) << "index=" << i << " actual=" << actual;
            EXPECT_EQ(std::signbit(actual), std::signbit(rounded)) << "index=" << i;
        } else {
            EXPECT_TRUE(std::isfinite(actual)) << "index=" << i;
            if (largeGradient) {
                const double smallest = std::is_same_v<Dx, half> ? 0x1p-14 : 0x1p-126;
                // Device FTZ behavior is allowed for subnormal outputs, not normal tail results.
                if (std::abs(rounded) >= smallest) {
                    const double relativeTolerance = std::is_same_v<Dx, float> ? 1e-4 : tolerance;
                    EXPECT_NEAR(actual, rounded, relativeTolerance * std::abs(rounded))
                        << "index=" << i << " x=" << static_cast<float>(x[i]);
                }
            } else {
                EXPECT_NEAR(actual, rounded, tolerance * std::max(1.0, std::abs(rounded)))
                    << "index=" << i << " x=" << static_cast<float>(x[i]);
            }
        }
    }
    AscendC::GmFree(dy);
    AscendC::GmFree(x);
    AscendC::GmFree(dx);
    AscendC::GmFree(workspace);
    AscendC::GmFree(data);
}

template <typename Dy, typename X, typename Dx>
void CheckCombination(uint64_t combination)
{
    CheckNumerics<Dy, X, Dx>(combination, false, 32, false);
    CheckNumerics<Dy, X, Dx>(combination, true, 257, false);
    CheckNumerics<Dy, X, Dx>(combination, false, 257, true);
    CheckNumerics<Dy, X, Dx>(combination, true, 257, true);
    CheckNumerics<Dy, X, Dx>(combination, false, 32, false, true);
    CheckNumerics<Dy, X, Dx>(combination, true, 32, false, true);
    CheckNumerics<Dy, X, Dx>(combination, false, 32, false, false, true);
    CheckNumerics<Dy, X, Dx>(combination, true, 257, true, false, true);
}
} // namespace

TEST_F(silu_grad_test, numerics_combination_1) { CheckCombination<half, half, half>(1); }

TEST_F(silu_grad_test, numerics_combination_2) { CheckCombination<bfloat16_t, bfloat16_t, bfloat16_t>(2); }

TEST_F(silu_grad_test, numerics_combination_3) { CheckCombination<float, float, float>(3); }

TEST_F(silu_grad_test, numerics_combination_4) { CheckCombination<half, bfloat16_t, float>(4); }

TEST_F(silu_grad_test, numerics_combination_5) { CheckCombination<half, float, float>(5); }

TEST_F(silu_grad_test, numerics_combination_6) { CheckCombination<bfloat16_t, half, float>(6); }

TEST_F(silu_grad_test, numerics_combination_7) { CheckCombination<bfloat16_t, float, float>(7); }

TEST_F(silu_grad_test, numerics_combination_8) { CheckCombination<float, half, float>(8); }

TEST_F(silu_grad_test, numerics_combination_9) { CheckCombination<float, bfloat16_t, float>(9); }
