/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <array>
#include <vector>
#include "gtest/gtest.h"

#ifdef __CCE_KT_TEST__
#include "tikicpulib.h"
#include "data_utils.h"
#include "string.h"
#include <iostream>
#include <string>
#endif
#include "../../../op_kernel/silu_grad.h"
#include <cstdint>
#include <cmath>
#include <algorithm>
#include <limits>
#include <type_traits>

using namespace std;

class silu_grad_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "silu_grad_test SetUp\n" << endl; }
    static void TearDownTestCase() { cout << "silu_grad_test TearDown\n" << endl; }
};

namespace {
template <typename T, uint32_t Schedule>
__global__ __aicore__ void SiluGradNumerics(GM_ADDR dy, GM_ADDR x, GM_ADDR dx, GM_ADDR tiling)
{
    GET_TILING_DATA_WITH_STRUCT(SiluGradTilingData, data, tiling);
    NsSiluGrad::KernelSiluGrad<T> op;
    op.Init(dy, x, dx, data.smallCoreDataNum, data.bigCoreDataNum, data.tileDataNum, data.tailBlockNum, Schedule);
    op.Process();
}

double ReferenceSiluGrad(double dy, double x)
{
    double e = std::exp(x < 0.0 ? x : -x);
    double sigmoid = x < 0.0 ? e / (1.0 + e) : 1.0 / (1.0 + e);
    return dy * sigmoid * (1.0 + x * (1.0 - sigmoid));
}

template <typename T, uint32_t Schedule>
void CheckNumerics(uint32_t elementNum, uint32_t tileNum, float largest, bool special = false,
                   bool largeGradient = false)
{
    const std::array<float, 23> values = {-largest, -109.1875f, -100.0f, -90.0f,   -88.75f, -80.0f,    -20.0f,  -12.0f,
                                          -5.0f,    -1.28f,     -1.0f,   -0.0001f, -0.0f,   0.0f,      0.0001f, 1.0f,
                                          2.4f,     5.0f,       12.0f,   20.0f,    80.0f,   109.1875f, largest};
    auto* dy = reinterpret_cast<T*>(AscendC::GmAlloc(elementNum * sizeof(T)));
    auto* x = reinterpret_cast<T*>(AscendC::GmAlloc(elementNum * sizeof(T)));
    auto* dx = reinterpret_cast<T*>(AscendC::GmAlloc(elementNum * sizeof(T)));
    auto* data = reinterpret_cast<SiluGradTilingData*>(AscendC::GmAlloc(sizeof(SiluGradTilingData)));
    *data = {elementNum, elementNum, tileNum, 0};
    for (uint32_t i = 0; i < elementNum; ++i) {
        x[i] = static_cast<T>(values[i % values.size()]);
        dy[i] = static_cast<T>((i % 3 == 0) ? -0.03125f : 1.0f);
        dx[i] = static_cast<T>(123.0f);
    }
    if (largeGradient) {
        const std::array<float, 8> tailX = {-20.0f, -88.0f, -90.0f, -100.0f, -109.1875f, -150.0f, -180.0f, -181.0f};
        for (uint32_t i = 0; i < elementNum; ++i) {
            x[i] = static_cast<T>(tailX[i % tailX.size()]);
            dy[i] = static_cast<T>(largest);
        }
    }
    if (special) {
        const float inf = std::numeric_limits<float>::infinity();
        const float nan = std::numeric_limits<float>::quiet_NaN();
        const std::array<float, 9> specialX = {-inf, inf, nan, 0.0f, -0.0f, 2.4f, 2.4f, -5.0f, 1.0f};
        const std::array<float, 9> specialDy = {1.0f, 1.0f, 1.0f, inf, -inf, largest, -largest, nan, largest};
        for (uint32_t i = 0; i < elementNum; ++i) {
            x[i] = static_cast<T>(specialX[i % specialX.size()]);
            dy[i] = static_cast<T>(specialDy[i % specialDy.size()]);
        }
    }
    auto kernel = SiluGradNumerics<T, Schedule>;
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(kernel, 1, reinterpret_cast<GM_ADDR>(dy), reinterpret_cast<GM_ADDR>(x), reinterpret_cast<GM_ADDR>(dx),
                reinterpret_cast<GM_ADDR>(data));
    const double tolerance = std::is_same_v<T, float> ? 2e-6 : (std::is_same_v<T, half> ? 8e-4 : 6e-3);
    for (uint32_t i = 0; i < elementNum; ++i) {
        const double expected = ReferenceSiluGrad(static_cast<float>(dy[i]), static_cast<float>(x[i]));
        const double actual = static_cast<float>(dx[i]);
        const double largestOutput = std::is_same_v<T, float> ?
                                         std::numeric_limits<float>::max() :
                                         (std::is_same_v<T, half> ? 65504.0 : static_cast<double>(0x1.fep127f));
        // Use the independent double reference, not the simulator's scalar low-precision conversion.
        const double rounded = std::isfinite(expected) && std::abs(expected) > largestOutput ?
                                   std::copysign(std::numeric_limits<double>::infinity(), expected) :
                                   expected;
        if (std::isnan(rounded)) {
            // Low-precision casts follow the caller's saturation policy (NaN or zero).
            const bool validNan = std::isnan(actual) || (!std::is_same_v<T, float> && actual == 0.0);
            EXPECT_TRUE(validNan) << "index=" << i << " actual=" << actual;
        } else if (std::isinf(rounded)) {
            // The SDK permits Inf or the signed dtype maximum for low-precision overflow.
            const bool validOverflow = std::isinf(actual) ||
                                       (!std::is_same_v<T, float> && std::abs(actual) == largestOutput);
            EXPECT_TRUE(validOverflow) << "index=" << i << " actual=" << actual;
            EXPECT_EQ(std::signbit(actual), std::signbit(rounded)) << "index=" << i;
        } else {
            EXPECT_TRUE(std::isfinite(actual)) << "index=" << i;
            if (largeGradient) {
                const double smallest = std::is_same_v<T, half> ? 0x1p-14 : 0x1p-126;
                // Device FTZ behavior is allowed for subnormal outputs, not normal tail results.
                if (std::abs(rounded) >= smallest) {
                    const double relativeTolerance = std::is_same_v<T, float> ? 1e-4 : tolerance;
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
    AscendC::GmFree(data);
}
} // namespace

TEST_F(silu_grad_test, fp32_finite_range_single_buffer)
{
    CheckNumerics<float, 0>(32, 32, std::numeric_limits<float>::max());
    CheckNumerics<float, 0>(257, 64, std::numeric_limits<float>::max());
    CheckNumerics<float, 0>(32, 32, std::numeric_limits<float>::max(), true);
    CheckNumerics<float, 0>(32, 32, std::numeric_limits<float>::max(), false, true);
}

TEST_F(silu_grad_test, fp32_finite_range_double_buffer)
{
    CheckNumerics<float, 1>(32, 32, std::numeric_limits<float>::max());
    CheckNumerics<float, 1>(257, 64, std::numeric_limits<float>::max());
    CheckNumerics<float, 1>(32, 32, std::numeric_limits<float>::max(), true);
    CheckNumerics<float, 1>(32, 32, std::numeric_limits<float>::max(), false, true);
}

TEST_F(silu_grad_test, fp16_finite_range_single_buffer)
{
    CheckNumerics<half, 0>(32, 32, 65504.0f);
    CheckNumerics<half, 0>(257, 64, 65504.0f);
    CheckNumerics<half, 0>(32, 32, 65504.0f, true);
    CheckNumerics<half, 0>(32, 32, 65504.0f, false, true);
}

TEST_F(silu_grad_test, fp16_finite_range_double_buffer)
{
    CheckNumerics<half, 1>(32, 32, 65504.0f);
    CheckNumerics<half, 1>(257, 64, 65504.0f);
    CheckNumerics<half, 1>(32, 32, 65504.0f, true);
    CheckNumerics<half, 1>(32, 32, 65504.0f, false, true);
}

TEST_F(silu_grad_test, bf16_finite_range_single_buffer)
{
    CheckNumerics<bfloat16_t, 0>(32, 32, 0x1.fep127f);
    CheckNumerics<bfloat16_t, 0>(257, 64, 0x1.fep127f);
    CheckNumerics<bfloat16_t, 0>(32, 32, 0x1.fep127f, true);
    CheckNumerics<bfloat16_t, 0>(32, 32, 0x1.fep127f, false, true);
}

TEST_F(silu_grad_test, bf16_finite_range_double_buffer)
{
    CheckNumerics<bfloat16_t, 1>(32, 32, 0x1.fep127f);
    CheckNumerics<bfloat16_t, 1>(257, 64, 0x1.fep127f);
    CheckNumerics<bfloat16_t, 1>(32, 32, 0x1.fep127f, true);
    CheckNumerics<bfloat16_t, 1>(32, 32, 0x1.fep127f, false, true);
}
