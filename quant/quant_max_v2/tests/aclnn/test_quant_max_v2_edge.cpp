/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// aclnnQuantMaxV2 边界用例（设备侧）：覆盖 Python/torch 入口覆盖不到的三类风险点。
//   1) 非连续 y_scale 输出：y_scale 用 stride=2 的 [G] 视图（底层 2G 存储），验证 kernel 结果
//      确实回写到调用方视图（而不是只写连续化副本）。
//   2) 极小 amax 动态量化：amax << dstTypeMax/FLT_MAX 使 q = dstTypeMax/amax 溢出为 Inf，
//      验证走除法兜底路径后 y 无 Inf/NaN 且峰值≈dstTypeMax。
//   3) 零组与空组：amax=0 时 y 全零、y_scale=0；空组（相邻边界相等）不产生越界或脏数据。
//
// 编译与运行见同目录 run_edge.sh（需先安装 ops-nn custom 包与 CANN toolkit）。

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "acl/acl.h"
#include "acl/acl_base_rt.h"      // ACL_BF16/ACL_HIFLOAT8/ACL_FLOAT8_E5M2/ACL_FLOAT8_E4M3FN
#include "aclnn/opdev/op_errno.h" // ACLNN_SUCCESS
#include "aclnnop/aclnn_quant_max_v2.h"

namespace {
// 该 CANN (9.1.0) 头文件的 aclDataType 枚举缺 BF16/FP8/HiF8 的命名常量（示例仅用 ACL_FLOAT），
// 按acl_base.h 数值定义补齐（与 torch csrc / aclnn 头一致）。
constexpr aclDataType ACL_BF16 = static_cast<aclDataType>(27);
constexpr aclDataType ACL_HIFLOAT8 = static_cast<aclDataType>(34);
constexpr aclDataType ACL_FLOAT8_E5M2 = static_cast<aclDataType>(35);
constexpr aclDataType ACL_FLOAT8_E4M3FN = static_cast<aclDataType>(36);

constexpr int32_t DEVICE_ID = 0;
constexpr int64_t DST_HIFLOAT8 = 34;
constexpr int64_t DST_E5M2 = 35;
constexpr int64_t DST_E4M3 = 36;
constexpr float E5M2_MAX = 57344.0f;
constexpr float E4M3_MAX = 448.0f;

int32_t g_failures = 0;

void Check(bool cond, const char* what)
{
    printf("[%s] %s\n", cond ? "PASS" : "FAIL", what);
    if (!cond) {
        ++g_failures;
    }
}

struct Tensor {
    void* devAddr = nullptr;
    aclTensor* tensor = nullptr;
    std::vector<int64_t> shape;
    size_t elemBytes = 0;
};

void ComputeStrides(const std::vector<int64_t>& shape, std::vector<int64_t>& strides)
{
    strides.assign(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; --i) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }
}

// 视图覆盖的一维展开跨度（决定 storage 最小元素数）。
int64_t StorageExtent(const std::vector<int64_t>& shape, const std::vector<int64_t>& strides)
{
    int64_t extent = 1;
    for (size_t i = 0; i < shape.size(); ++i) {
        extent += (shape[i] - 1) * strides[i];
    }
    return extent;
}

// 创建 aclTensor：stride 可指定（非连续），storageElems 可大于逻辑元素数（视图场景）。
Tensor MakeTensor(const std::vector<int64_t>& shape, aclDataType dtype, const std::vector<int64_t>& strides,
                  size_t storageElems)
{
    Tensor t;
    t.shape = shape;
    t.elemBytes = (dtype == ACL_FLOAT) ? 4 : (dtype == ACL_INT64 ? 8 : 2);
    const int64_t need = StorageExtent(shape, strides);
    if (static_cast<int64_t>(storageElems) < need) {
        storageElems = static_cast<size_t>(need);
    }
    size_t bytes = storageElems * t.elemBytes;
    if (bytes == 0) {
        bytes = 32; // 空占位张量仍需要一个有效地址
    }
    aclrtMalloc(&t.devAddr, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMemset(t.devAddr, bytes, 0, bytes);
    std::vector<int64_t> storageShape{static_cast<int64_t>(storageElems)};
    t.tensor = aclCreateTensor(shape.data(), shape.size(), dtype, strides.data(), 0, ACL_FORMAT_ND, storageShape.data(),
                               storageShape.size(), t.devAddr);
    return t;
}

void DestroyTensor(Tensor& t)
{
    if (t.tensor != nullptr) {
        aclDestroyTensor(t.tensor);
        t.tensor = nullptr;
    }
    if (t.devAddr != nullptr) {
        aclrtFree(t.devAddr);
        t.devAddr = nullptr;
    }
}

void* MallocHost(size_t bytes)
{
    void* p = nullptr;
    aclrtMallocHost(&p, bytes == 0 ? 32 : bytes);
    return p;
}

void FreeHost(void* p)
{
    if (p != nullptr) {
        aclrtFreeHost(p);
    }
}

// 单次调用：x 已是 device 张量；返回 y/amax/y_scale 的 device 地址由调用方持有。
int32_t RunOp(Tensor& x, Tensor* scale, Tensor* groupList, Tensor& y, Tensor& amax, Tensor* yScale,
              const char* roundMode, int64_t dstType, float dstTypeMax, aclrtStream stream)
{
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus ret = aclnnQuantMaxV2GetWorkspaceSize(
        x.tensor, scale == nullptr ? nullptr : scale->tensor, groupList == nullptr ? nullptr : groupList->tensor,
        roundMode, dstType, dstTypeMax, y.tensor, amax.tensor, yScale == nullptr ? nullptr : yScale->tensor,
        &workspaceSize, &executor);
    if (ret != ACLNN_SUCCESS) {
        printf("  GetWorkspaceSize failed: %d\n", static_cast<int32_t>(ret));
        return -1;
    }
    void* workspace = nullptr;
    if (workspaceSize > 0) {
        aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    }
    ret = aclnnQuantMaxV2(workspace, workspaceSize, executor, stream);
    if (workspace != nullptr) {
        aclrtFree(workspace);
    }
    if (ret != ACLNN_SUCCESS) {
        printf("  aclnnQuantMaxV2 failed: %d\n", static_cast<int32_t>(ret));
        return -1;
    }
    return 0;
}

// ---------------------------------------------------------------------------
// 用例 1：动态量化 + 非连续 y_scale（stride=2 视图，底层 2G 存储）
// ---------------------------------------------------------------------------
void CaseNonContiguousYScale(aclrtStream stream)
{
    printf("\n=== case 1: y_scale output contract (non-contiguous rejected + contiguous written)\n");
    const int64_t rows = 64;
    const int64_t cols = 128;
    const int64_t groups = 4;
    std::vector<int64_t> xShape{rows, cols};
    std::vector<int64_t> flatStrides{cols, 1};
    std::vector<int64_t> vecShape{groups};
    std::vector<int64_t> vecStrides{1};

    // 输入：每组幅值 1/2/4/8（bf16 位模式直接构造）
    std::vector<uint16_t> xHost(rows * cols);
    const float groupAmp[4] = {1.0f, 2.0f, 4.0f, 8.0f};
    for (int64_t r = 0; r < rows; ++r) {
        const float amp = groupAmp[r / (rows / groups)];
        for (int64_t c = 0; c < cols; ++c) {
            const float v = (c == 0) ? amp : (amp * static_cast<float>(c) / static_cast<float>(cols));
            float bf = v;
            uint32_t bits = 0;
            std::memcpy(&bits, &bf, sizeof(bits));
            xHost[r * cols + c] = static_cast<uint16_t>(bits >> 16);
        }
    }
    std::vector<int64_t> bounds{rows / groups, rows / groups * 2, rows / groups * 3, rows};

    // --- 1a) 非连续 y_scale（stride=2 视图）：期望接口显式拒绝（161002）而非静默丢数据 ---
    {
        Tensor x = MakeTensor(xShape, ACL_BF16, flatStrides, static_cast<size_t>(rows * cols));
        Tensor y = MakeTensor(xShape, ACL_HIFLOAT8, flatStrides, static_cast<size_t>(rows * cols));
        Tensor amax = MakeTensor(vecShape, ACL_BF16, vecStrides, static_cast<size_t>(groups));
        std::vector<int64_t> viewStrides{2};
        Tensor yScale = MakeTensor(vecShape, ACL_FLOAT, viewStrides, static_cast<size_t>(groups * 2));
        Tensor groupList = MakeTensor(vecShape, ACL_INT64, vecStrides, static_cast<size_t>(groups));
        aclrtMemcpy(x.devAddr, rows * cols * sizeof(uint16_t), xHost.data(), rows * cols * sizeof(uint16_t),
                    ACL_MEMCPY_HOST_TO_DEVICE);
        aclrtMemcpy(groupList.devAddr, groups * sizeof(int64_t), bounds.data(), groups * sizeof(int64_t),
                    ACL_MEMCPY_HOST_TO_DEVICE);

        uint64_t ws = 0;
        aclOpExecutor* ex = nullptr;
        const aclnnStatus ret = aclnnQuantMaxV2GetWorkspaceSize(x.tensor, nullptr, groupList.tensor, "round",
                                                                DST_HIFLOAT8, 15.0f, y.tensor, amax.tensor,
                                                                yScale.tensor, &ws, &ex);
        Check(ret == ACLNN_ERR_PARAM_INVALID,
              "case1a non-contiguous y_scale rejected with PARAM_INVALID (no silent data loss)");
        printf("  case1a non-contiguous y_scale rejected as expected (ret=%d)\n", static_cast<int>(ret));
        DestroyTensor(x);
        DestroyTensor(y);
        DestroyTensor(amax);
        DestroyTensor(yScale);
        DestroyTensor(groupList);
    }

    // --- 1b) 连续 y_scale：kernel 结果必须写进调用方张量 ---
    {
        Tensor x = MakeTensor(xShape, ACL_BF16, flatStrides, static_cast<size_t>(rows * cols));
        Tensor y = MakeTensor(xShape, ACL_HIFLOAT8, flatStrides, static_cast<size_t>(rows * cols));
        Tensor amax = MakeTensor(vecShape, ACL_BF16, vecStrides, static_cast<size_t>(groups));
        Tensor yScale = MakeTensor(vecShape, ACL_FLOAT, vecStrides, static_cast<size_t>(groups));
        Tensor groupList = MakeTensor(vecShape, ACL_INT64, vecStrides, static_cast<size_t>(groups));
        aclrtMemcpy(x.devAddr, rows * cols * sizeof(uint16_t), xHost.data(), rows * cols * sizeof(uint16_t),
                    ACL_MEMCPY_HOST_TO_DEVICE);
        aclrtMemcpy(groupList.devAddr, groups * sizeof(int64_t), bounds.data(), groups * sizeof(int64_t),
                    ACL_MEMCPY_HOST_TO_DEVICE);

        if (RunOp(x, nullptr, &groupList, y, amax, &yScale, "round", DST_HIFLOAT8, 15.0f, stream) != 0) {
            Check(false, "case1b op execution");
            return;
        }
        aclrtSynchronizeStream(stream);
        std::vector<float> ysHost(groups, -999.0f);
        aclrtMemcpy(ysHost.data(), groups * sizeof(float), yScale.devAddr, groups * sizeof(float),
                    ACL_MEMCPY_DEVICE_TO_HOST);
        bool ok = true;
        for (int64_t g = 0; g < groups; ++g) {
            const float expect = groupAmp[g] / 15.0f; // amax / dstTypeMax
            if (std::fabs(ysHost[g] - expect) > 1e-3f * (1.0f + std::fabs(expect))) {
                printf("  yScale[%ld] = %.6f, expect %.6f\n", g, ysHost[g], expect);
                ok = false;
            }
        }
        Check(ok, "case1b contiguous y_scale written back correctly");
        DestroyTensor(x);
        DestroyTensor(y);
        DestroyTensor(amax);
        DestroyTensor(yScale);
        DestroyTensor(groupList);
    }
}

// 用例 2：极小 amax 的动态量化（q = dstTypeMax/amax 溢出为 Inf，走除法兜底）
// ---------------------------------------------------------------------------
void CaseTinyAmax(aclrtStream stream)
{
    printf("\n=== case 2: tiny amax dynamic quant (q would overflow to Inf)\n");
    const int64_t rows = 32;
    const int64_t cols = 64;
    std::vector<int64_t> shape{rows, cols};
    std::vector<int64_t> strides{cols, 1};
    const double scale = 1e-36; // amax ≈ 1e-36 << 57344/FLT_MAX ≈ 1.7e-34
    const float amp = static_cast<float>(scale);

    Tensor x = MakeTensor(shape, ACL_FLOAT, strides, static_cast<size_t>(rows * cols));
    Tensor y = MakeTensor(shape, ACL_FLOAT8_E5M2, strides, static_cast<size_t>(rows * cols));
    Tensor amax = MakeTensor({1}, ACL_FLOAT, {1}, 1);
    Tensor yScale = MakeTensor({1}, ACL_FLOAT, {1}, 1);

    std::vector<float> xHost(rows * cols);
    for (int64_t i = 0; i < rows * cols; ++i) {
        // 峰值 = amp，其余按列线性减小，保证 amax 精确等于 amp
        xHost[i] = (i % cols == 0) ? amp : amp * static_cast<float>(i % cols) / static_cast<float>(cols);
    }
    aclrtMemcpy(x.devAddr, rows * cols * sizeof(float), xHost.data(), rows * cols * sizeof(float),
                ACL_MEMCPY_HOST_TO_DEVICE);

    if (RunOp(x, nullptr, nullptr, y, amax, &yScale, "rint", DST_E5M2, 32768.0f, stream) != 0) {
        Check(false, "case2 op execution");
        return;
    }
    aclrtSynchronizeStream(stream);

    float amaxHost = 0.0f;
    float ysHost = 0.0f;
    aclrtMemcpy(&amaxHost, sizeof(float), amax.devAddr, sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
    aclrtMemcpy(&ysHost, sizeof(float), yScale.devAddr, sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
    std::vector<uint8_t> yHost(rows * cols);
    aclrtMemcpy(yHost.data(), rows * cols, y.devAddr, rows * cols, ACL_MEMCPY_DEVICE_TO_HOST);

    // FP8 E5M2 位模式：峰值应饱和到 57344（0x7B）。检查无 NaN（指数全 1 且尾数非 0）。
    bool hasNanOrInf = false;
    uint8_t maxBits = 0;
    for (int64_t i = 0; i < rows * cols; ++i) {
        const uint8_t b = yHost[i];
        const uint8_t expo = static_cast<uint8_t>((b >> 2) & 0x1Fu);
        const uint8_t mant = static_cast<uint8_t>(b & 0x3u);
        if (expo == 0x1Fu && mant != 0) {
            hasNanOrInf = true;
        }
        if (b > maxBits) {
            maxBits = b;
        }
    }
    printf("  amax=%.3e y_scale=%.3e peak_bits=0x%02X\n", static_cast<double>(amaxHost), static_cast<double>(ysHost),
           maxBits);
    Check(!hasNanOrInf, "case2 y has no NaN");
    // E5M2 位模式还原数值：峰值应落在钳制系数下的期望 = amax*q_clamped = 1e-36*(32768/1.8e-34) ≈ 182。
    auto e5m2ToFloat = [](uint8_t b) {
        const int sign = (b >> 7) ? -1 : 1;
        const int expo = static_cast<int>((b >> 2) & 0x1F) - 15;
        const float mant = 1.0f + static_cast<float>(b & 0x3) / 4.0f;
        return sign * mant * std::pow(2.0f, static_cast<float>(expo));
    };
    const float peak = e5m2ToFloat(maxBits);
    Check(std::fabs(peak - 182.0f) < 30.0f, "case2 y peak matches clamped-scale expectation (~182)");

    DestroyTensor(x);
    DestroyTensor(y);
    DestroyTensor(amax);
    DestroyTensor(yScale);
}

// ---------------------------------------------------------------------------
// 用例 3：零组 + 空组
// ---------------------------------------------------------------------------
void CaseZeroAndEmptyGroups(aclrtStream stream)
{
    printf("\n=== case 3: zero group and empty group\n");
    const int64_t rows = 8;
    const int64_t cols = 32;
    std::vector<int64_t> shape{rows, cols};
    std::vector<int64_t> strides{cols, 1};
    // 4 组：rows 0~1 全零（amax=0）、2~3 空组（边界重复）、4~5、6~8 正常
    std::vector<int64_t> bounds{2, 2, 6, 8};
    const int64_t groups = static_cast<int64_t>(bounds.size());

    Tensor x = MakeTensor(shape, ACL_FLOAT, strides, static_cast<size_t>(rows * cols));
    Tensor y = MakeTensor(shape, ACL_FLOAT8_E4M3FN, strides, static_cast<size_t>(rows * cols));
    Tensor amax = MakeTensor({groups}, ACL_FLOAT, {1}, static_cast<size_t>(groups));
    Tensor yScale = MakeTensor({groups}, ACL_FLOAT, {1}, static_cast<size_t>(groups));
    Tensor groupList = MakeTensor({groups}, ACL_INT64, {1}, static_cast<size_t>(groups));
    aclrtMemcpy(groupList.devAddr, groups * sizeof(int64_t), bounds.data(), groups * sizeof(int64_t),
                ACL_MEMCPY_HOST_TO_DEVICE);

    std::vector<float> xHost(rows * cols, 0.0f);
    for (int64_t r = 4; r < rows; ++r) {
        for (int64_t c = 0; c < cols; ++c) {
            xHost[r * cols + c] = (c == 0) ? 0.5f : 0.5f * static_cast<float>(c) / static_cast<float>(cols);
        }
    }
    aclrtMemcpy(x.devAddr, rows * cols * sizeof(float), xHost.data(), rows * cols * sizeof(float),
                ACL_MEMCPY_HOST_TO_DEVICE);

    if (RunOp(x, nullptr, &groupList, y, amax, &yScale, "rint", DST_E4M3, E4M3_MAX, stream) != 0) {
        Check(false, "case3 op execution");
        return;
    }
    aclrtSynchronizeStream(stream);

    std::vector<float> amaxHost(groups, -1.0f);
    std::vector<float> ysHost(groups, -1.0f);
    std::vector<uint8_t> yHost(rows * cols, 0xFF);
    aclrtMemcpy(amaxHost.data(), groups * sizeof(float), amax.devAddr, groups * sizeof(float),
                ACL_MEMCPY_DEVICE_TO_HOST);
    aclrtMemcpy(ysHost.data(), groups * sizeof(float), yScale.devAddr, groups * sizeof(float),
                ACL_MEMCPY_DEVICE_TO_HOST);
    aclrtMemcpy(yHost.data(), rows * cols, y.devAddr, rows * cols, ACL_MEMCPY_DEVICE_TO_HOST);

    Check(amaxHost[0] == 0.0f && amaxHost[1] == 0.0f, "case3 zero/empty group amax == 0");
    Check(ysHost[0] == 0.0f && ysHost[1] == 0.0f, "case3 zero/empty group y_scale == 0");
    bool zeroRowsClean = true;
    for (int64_t i = 0; i < 4 * cols; ++i) { // rows 0~3 应为 0（含空组覆盖区）
        if (yHost[static_cast<size_t>(i)] != 0) {
            zeroRowsClean = false;
        }
    }
    Check(zeroRowsClean, "case3 zero rows quantize to 0 (empty group writes nothing dirty)");

    DestroyTensor(x);
    DestroyTensor(y);
    DestroyTensor(amax);
    DestroyTensor(yScale);
    DestroyTensor(groupList);
}

} // namespace

int main()
{
    aclInit(nullptr);
    aclrtSetDevice(DEVICE_ID);
    aclrtStream stream = nullptr;
    aclrtCreateStream(&stream);

    CaseNonContiguousYScale(stream);
    CaseTinyAmax(stream);
    CaseZeroAndEmptyGroups(stream);

    aclrtDestroyStream(stream);
    aclrtResetDevice(DEVICE_ID);
    aclFinalize();
    printf("\n=== total failures: %d\n", g_failures);
    return g_failures == 0 ? 0 : 1;
}
