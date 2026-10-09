/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.openhuawei.com
 *
 * Unless required by applicable law or agreed to in writing, software distributed under the License is
 * distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and limitations under the License.
 */

/*!
 * \file test_aclnn_grouped_matmul_situ_quant.cpp
 * \brief End-to-end example of aclnnGroupedMatmulSituQuant (ascend950).
 *
 * Demonstrates the business-side input preparation:
 *   - weight is packed offline into the legacy C0=64 KN-NZ int4 layout, i.e. the torch
 *     int32 5D (E, ceil(N/64), ceil(K/16), 16, 8) carrier; the aclTensor is created with
 *     the logical 3D shape (E, K, N), dtype INT4, format FRACTAL_NZ, sharing the carrier
 *     storage (same bytes, no movement).
 *   - deqScale is encoded per the 950 FixPipe uint64 convention: low 32 bits hold the
 *     fp32 scale and bit 46 (0x4000 << 32) selects the M1 quantization mode, mirroring
 *     FIXPIPE_SCALE_ONE = 0x000040003F800000ULL from the ops-tensor UT.
 *   - groupList is the length type (group_list_type = 1).
 *
 * Golden reference (float emulation, tolerant thresholds for half/bf16 rounding):
 *   gmmOut = bf16( half(sum_k x*w8 * scaleF32) * perTokenScale )
 *   y = 4*tanh(gate/4)*sigmoid(gate) * 25*tanh(up/25), quantized by absmax/127 (rint).
 */
#include <cstring>
#include <iostream>
#include <memory>
#include <cmath>
#include <vector>

#include "acl/acl.h"
#include "aclnnop/aclnn_grouped_matmul_situ_quant.h"

#define CHECK_RET(cond, return_expr) \
    do {                             \
        if (!(cond)) {               \
            return_expr;             \
        }                            \
    } while (0)
#define CHECK_CONT(cond, msg)       \
    do {                            \
        if (!(cond)) {              \
            std::cout << msg << std::endl; \
            return 1;               \
        }                           \
    } while (0)

namespace {
constexpr int64_t NUM_EXPERTS = 2;
constexpr int64_t TOTAL_M = 8;   // tokens, 4 per expert
constexpr int64_t K_DIM = 256;
constexpr int64_t N_DIM = 64;    // must be even; y width = 32
constexpr double BETA = 4.0;
constexpr double LINEAR_BETA = 25.0;
constexpr float TOL_Y = 1.0f;        // one int8 step
constexpr float TOL_SCALE = 1e-2f;  // relative

int32_t Finalize(int32_t deviceId, aclrtStream stream)
{
    (void)aclrtDestroyStream(stream);
    (void)aclrtResetDevice(deviceId);
    (void)aclFinalize();
    return 0;
}

uint64_t EncodeFixpipeScale(float scaleF32)
{
    uint32_t bits = 0;
    std::memcpy(&bits, &scaleF32, sizeof(bits));
    // bit46 selects the M1 quantization mode; low 32 bits hold the fp32 scale.
    return (0x4000ULL << 32) | static_cast<uint64_t>(bits);
}

// Contiguous row-major strides of a logical view shape (elements).
std::vector<int64_t> ContiguousStrides(const std::vector<int64_t>& shape)
{
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; --i) {
        strides[static_cast<size_t>(i)] = shape[static_cast<size_t>(i + 1)] * strides[static_cast<size_t>(i + 1)];
    }
    return strides;
}
} // namespace

int32_t main()
{
    // 1. acl init
    int32_t deviceId = 0;
    CHECK_CONT(aclInit(nullptr) == ACL_SUCCESS, "aclInit failed");
    CHECK_CONT(aclrtSetDevice(deviceId) == ACL_SUCCESS, "SetDevice failed");
    aclrtStream stream = nullptr;
    CHECK_CONT(aclrtCreateStream(&stream) == ACL_SUCCESS, "CreateStream failed");
    aclrtContext context = nullptr;
    CHECK_CONT(aclrtGetCurrentContext(&context) == ACL_SUCCESS, "GetContext failed");

    // 2. host data -------------------------------------------------------------
    const int64_t m = TOTAL_M;
    const int64_t k = K_DIM;
    const int64_t n = N_DIM;
    const int64_t e = NUM_EXPERTS;
    const int64_t h = n / 2;

    std::vector<int8_t> xHost(static_cast<size_t>(m * k));
    for (int64_t i = 0; i < m * k; ++i) {
        xHost[static_cast<size_t>(i)] = static_cast<int8_t>((i % 13) - 6);
    }
    std::vector<int8_t> w8Host(static_cast<size_t>(e * k * n)); // logical int8 view of int4
    for (int64_t idx = 0; idx < e * k * n; ++idx) {
        w8Host[static_cast<size_t>(idx)] = static_cast<int8_t>((idx % 7) - 3);
    }
    std::vector<float> scaleF32Host(static_cast<size_t>(e * n), 0.01f);
    for (int64_t idx = 0; idx < e * n; ++idx) {
        scaleF32Host[static_cast<size_t>(idx)] = 0.005f + 0.001f * static_cast<float>(idx % 5);
    }
    std::vector<float> perTokenHost(static_cast<size_t>(m), 1.0f);
    for (int64_t i = 0; i < m; ++i) {
        perTokenHost[static_cast<size_t>(i)] = 0.5f + 0.1f * static_cast<float>(i);
    }
    std::vector<int64_t> groupListHost(static_cast<size_t>(e), m / e); // length type

    // Pack w8 into the legacy C0=64 KN-NZ int4 carrier:
    // int32 5D (E, ceil(N/64), ceil(K/16), 16, 8). Each k0 row (16 rows per K block)
    // holds 64 int4 values packed into 8 uint32s (8 nibbles each, little-endian);
    // element nn sits at nibble nn%8 of word nn/8, i.e. the even element takes the
    // low nibble of its byte. Matches the kernel's ConvertNzTile (K0=16, N0=64) read order.
    const int64_t n1 = (n + 63) / 64;
    const int64_t k2 = (k + 15) / 16;
    std::vector<uint32_t> weightCarrier(static_cast<size_t>(e * n1 * k2 * 16 * 8), 0);
    auto PackInt4 = [](int8_t v) -> uint32_t { return static_cast<uint32_t>(v & 0xF); };
    for (int64_t g = 0; g < e; ++g) {
        for (int64_t kb = 0; kb < k2; ++kb) {
            for (int64_t r = 0; r < 16; ++r) {
                for (int64_t nb = 0; nb < n1; ++nb) {
                    for (int64_t c = 0; c < 64; c += 2) {
                        const int64_t kk = kb * 16 + r;
                        const int64_t nn = nb * 64 + c;
                        const int64_t w0 = (kk < k && nn < n) ? w8Host[static_cast<size_t>((g * k + kk) * n + nn)] : 0;
                        const int64_t w1 =
                            (kk < k && nn + 1 < n) ? w8Host[static_cast<size_t>((g * k + kk) * n + nn + 1)] : 0;
                        const size_t slot = static_cast<size_t>((((g * n1 + nb) * k2 + kb) * 16 + r) * 8 + c / 8);
                        const uint32_t shift = static_cast<uint32_t>((c % 8) * 4U);
                        weightCarrier[slot] |= PackInt4(static_cast<int8_t>(w0)) << shift;
                        weightCarrier[slot] |= PackInt4(static_cast<int8_t>(w1)) << (shift + 4U);
                    }
                }
            }
        }
    }
    // uint64 deqScale encoding (see EncodeFixpipeScale).
    std::vector<uint64_t> deqScaleHost(static_cast<size_t>(e * n));
    for (int64_t idx = 0; idx < e * n; ++idx) {
        deqScaleHost[static_cast<size_t>(idx)] = EncodeFixpipeScale(scaleF32Host[static_cast<size_t>(idx)]);
    }

    // 3. golden ---------------------------------------------------------------
    std::vector<int8_t> yGolden(static_cast<size_t>(m * h), 0);
    std::vector<float> yScaleGolden(static_cast<size_t>(m), 0.0f);
    for (int64_t row = 0; row < m; ++row) {
        const int64_t g = row / (m / e);
        std::vector<float> gmm(static_cast<size_t>(n), 0.0f);
        for (int64_t col = 0; col < n; ++col) {
            int32_t acc = 0;
            for (int64_t kk = 0; kk < k; ++kk) {
                acc += static_cast<int32_t>(xHost[static_cast<size_t>(row * k + kk)]) *
                       static_cast<int32_t>(w8Host[static_cast<size_t>((g * k + kk) * n + col)]);
            }
            gmm[static_cast<size_t>(col)] =
                static_cast<float>(acc) * scaleF32Host[static_cast<size_t>(g * n + col)] * perTokenHost[static_cast<size_t>(row)];
        }
        std::vector<float> yv(static_cast<size_t>(h), 0.0f);
        float absmax = 0.0f;
        for (int64_t col = 0; col < h; ++col) {
            const double gate = gmm[static_cast<size_t>(col)];
            const double up = gmm[static_cast<size_t>(h + col)];
            const double tg = BETA * std::tanh(gate / BETA);
            const double sg = 1.0 / (1.0 + std::exp(-gate));
            const double tu = LINEAR_BETA * std::tanh(up / LINEAR_BETA);
            const double val = tg * sg * tu;
            yv[static_cast<size_t>(col)] = static_cast<float>(val);
            absmax = std::max(absmax, std::fabs(static_cast<float>(val)));
        }
        float ys = absmax / 127.0f;
        if (ys <= 0.0f) {
            ys = 1.0f;
        }
        yScaleGolden[static_cast<size_t>(row)] = ys;
        for (int64_t col = 0; col < h; ++col) {
            float q = std::nearbyint(yv[static_cast<size_t>(col)] / ys);
            q = std::min(127.0f, std::max(-128.0f, q));
            yGolden[static_cast<size_t>(row * h + col)] = static_cast<int8_t>(q);
        }
    }

    // 4. device tensors ---------------------------------------------------------
    void* xDev = nullptr;
    void* weightDev = nullptr;
    void* deqScaleDev = nullptr;
    void* perTokenDev = nullptr;
    void* groupListDev = nullptr;
    void* yDev = nullptr;
    void* yScaleDev = nullptr;
    CHECK_CONT(aclrtMalloc(&xDev, xHost.size() * sizeof(int8_t), ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS, "malloc x");
    CHECK_CONT(aclrtMalloc(&weightDev, weightCarrier.size() * sizeof(uint32_t), ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS, "malloc w");
    CHECK_CONT(aclrtMalloc(&deqScaleDev, deqScaleHost.size() * sizeof(uint64_t), ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS, "malloc scale");
    CHECK_CONT(aclrtMalloc(&perTokenDev, perTokenHost.size() * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS, "malloc pts");
    CHECK_CONT(aclrtMalloc(&groupListDev, groupListHost.size() * sizeof(int64_t), ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS, "malloc gl");
    CHECK_CONT(aclrtMalloc(&yDev, yGolden.size() * sizeof(int8_t), ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS, "malloc y");
    CHECK_CONT(aclrtMalloc(&yScaleDev, yScaleGolden.size() * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS, "malloc ys");
    CHECK_CONT(aclrtMemcpy(xDev, xHost.size() * sizeof(int8_t), xHost.data(), xHost.size() * sizeof(int8_t),
                           ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS, "copy x");
    CHECK_CONT(aclrtMemcpy(weightDev, weightCarrier.size() * sizeof(uint32_t), weightCarrier.data(),
                           weightCarrier.size() * sizeof(uint32_t), ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS, "copy w");
    CHECK_CONT(aclrtMemcpy(deqScaleDev, deqScaleHost.size() * sizeof(uint64_t), deqScaleHost.data(),
                           deqScaleHost.size() * sizeof(uint64_t), ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS, "copy scale");
    CHECK_CONT(aclrtMemcpy(perTokenDev, perTokenHost.size() * sizeof(float), perTokenHost.data(),
                           perTokenHost.size() * sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS, "copy pts");
    CHECK_CONT(aclrtMemcpy(groupListDev, groupListHost.size() * sizeof(int64_t), groupListHost.data(),
                           groupListHost.size() * sizeof(int64_t), ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS, "copy gl");

    // aclTensors. weight carries the logical 3D view (E, K, N) with INT4 dtype; its
    // storage shape must be given explicitly as the physical NZ layout
    // (E, ceil(N/64), ceil(K/16), 16, 64) -- C0=64 for INT4. All tensors pass explicit
    // contiguous strides (nullptr strides / storageDims break the launcher in CANN 9.2).
    const std::vector<int64_t> xShape = {m, k};
    const std::vector<int64_t> wShape = {e, k, n};
    const std::vector<int64_t> scaleShape = {e, 1, n};
    const std::vector<int64_t> ptsShape = {m};
    const std::vector<int64_t> glShape = {e};
    const std::vector<int64_t> yShape = {m, h};
    const std::vector<int64_t> ysShape = {m};
    const std::vector<int64_t> wStorageShape = {e, n1, k2, 16, 64}; // int4 elements
    const std::vector<int64_t> xStrides = ContiguousStrides(xShape);
    const std::vector<int64_t> wStrides = ContiguousStrides(wShape);
    const std::vector<int64_t> scaleStrides = ContiguousStrides(scaleShape);
    const std::vector<int64_t> ptsStrides = ContiguousStrides(ptsShape);
    const std::vector<int64_t> glStrides = ContiguousStrides(glShape);
    const std::vector<int64_t> yStrides = ContiguousStrides(yShape);
    const std::vector<int64_t> ysStrides = ContiguousStrides(ysShape);
    auto xTensor = aclCreateTensor(xShape.data(), xShape.size(), ACL_INT8, xStrides.data(), 0, ACL_FORMAT_ND,
                                   xShape.data(), xShape.size(), xDev);
    auto wTensor = aclCreateTensor(wShape.data(), wShape.size(), ACL_INT4, wStrides.data(), 0,
                                   ACL_FORMAT_FRACTAL_NZ, wStorageShape.data(), wStorageShape.size(), weightDev);
    auto sTensor = aclCreateTensor(scaleShape.data(), scaleShape.size(), ACL_UINT64, scaleStrides.data(), 0,
                                   ACL_FORMAT_ND, scaleShape.data(), scaleShape.size(), deqScaleDev);
    auto pTensor = aclCreateTensor(ptsShape.data(), ptsShape.size(), ACL_FLOAT, ptsStrides.data(), 0, ACL_FORMAT_ND,
                                   ptsShape.data(), ptsShape.size(), perTokenDev);
    auto glTensor = aclCreateTensor(glShape.data(), glShape.size(), ACL_INT64, glStrides.data(), 0, ACL_FORMAT_ND,
                                    glShape.data(), glShape.size(), groupListDev);
    auto yTensor = aclCreateTensor(yShape.data(), yShape.size(), ACL_INT8, yStrides.data(), 0, ACL_FORMAT_ND,
                                   yShape.data(), yShape.size(), yDev);
    auto ysTensor = aclCreateTensor(ysShape.data(), ysShape.size(), ACL_FLOAT, ysStrides.data(), 0, ACL_FORMAT_ND,
                                    ysShape.data(), ysShape.size(), yScaleDev);

    // 5. launch ------------------------------------------------------------------
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    auto ret = aclnnGroupedMatmulSituQuantGetWorkspaceSize(
        xTensor, wTensor, sTensor, pTensor, glTensor, BETA, LINEAR_BETA, true, 1, yTensor, ysTensor, &workspaceSize,
        &executor);
    CHECK_CONT(ret == ACL_SUCCESS, "GetWorkspaceSize failed, ret=" << ret);
    void* workspace = nullptr;
    if (workspaceSize > 0) {
        CHECK_CONT(aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS, "malloc ws");
    }
    ret = aclnnGroupedMatmulSituQuant(workspace, workspaceSize, executor, stream);
    CHECK_CONT(ret == ACL_SUCCESS, "Execute failed, ret=" << ret);
    CHECK_CONT(aclrtSynchronizeStream(stream) == ACL_SUCCESS, "SyncStream failed");

    // 6. compare -----------------------------------------------------------------
    std::vector<int8_t> yOut(yGolden.size(), 0);
    std::vector<float> yScaleOut(yScaleGolden.size(), 0.0f);
    CHECK_CONT(aclrtMemcpy(yOut.data(), yOut.size() * sizeof(int8_t), yDev, yOut.size() * sizeof(int8_t),
                           ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS, "copy y back");
    CHECK_CONT(aclrtMemcpy(yScaleOut.data(), yScaleOut.size() * sizeof(float), yScaleDev,
                           yScaleOut.size() * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS, "copy ys back");

    int64_t yBad = 0;
    int64_t ysBad = 0;
    for (size_t i = 0; i < yOut.size(); ++i) {
        if (std::abs(static_cast<int32_t>(yOut[i]) - static_cast<int32_t>(yGolden[i])) > TOL_Y) {
            ++yBad;
        }
    }
    for (size_t i = 0; i < yScaleOut.size(); ++i) {
        const float ref = yScaleGolden[i];
        const float diff = std::fabs(yScaleOut[i] - ref);
        if (ref > 0.0f ? diff / ref > TOL_SCALE : diff > TOL_SCALE) {
            ++ysBad;
        }
    }
    std::cout << "grouped_matmul_situ_quant example: y mismatch = " << yBad << "/" << yOut.size()
              << ", yScale mismatch = " << ysBad << "/" << yScaleOut.size() << std::endl;
    const bool pass = (yBad == 0) && (ysBad == 0);

    // 7. teardown
    (void)aclDestroyTensor(xTensor);
    (void)aclDestroyTensor(wTensor);
    (void)aclDestroyTensor(sTensor);
    (void)aclDestroyTensor(pTensor);
    (void)aclDestroyTensor(glTensor);
    (void)aclDestroyTensor(yTensor);
    (void)aclDestroyTensor(ysTensor);
    if (workspace != nullptr) {
        (void)aclrtFree(workspace);
    }
    (void)aclrtFree(xDev);
    (void)aclrtFree(weightDev);
    (void)aclrtFree(deqScaleDev);
    (void)aclrtFree(perTokenDev);
    (void)aclrtFree(groupListDev);
    (void)aclrtFree(yDev);
    (void)aclrtFree(yScaleDev);
    Finalize(deviceId, stream);
    std::cout << (pass ? "TEST PASS" : "TEST FAIL") << std::endl;
    return pass ? 0 : 1;
}
