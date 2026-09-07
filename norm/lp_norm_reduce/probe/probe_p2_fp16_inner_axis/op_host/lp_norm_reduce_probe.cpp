/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
// ============================================================================
// lp_norm_reduce P2 × fp16 × 非全轴（内层轴 + 负轴归一）Kernel 直调 Host 入口
//
// 穿刺验证点（PLAN.md 迭代一穿刺2）：
//   1. axes=[-1] 负轴归一（-1 + rank(x) = 1）→ 归一后与 axes=[1] 等价，输出一致
//   2. 非全轴 reduce（AR pattern：R=尾轴 DIM1，A=DIM0），keepdim=false → [2,3] 输出 [2]
//   3. fp16 升 fp32 累加后 cast 回 fp16（RINT）精度
//
// 启动方式：kernel .asc 经 --aicore-only 编译为 device binary（.o），host 侧经
// aclrtBinaryLoadFromData → aclrtBinaryGetFunction → aclrtLaunchKernelWithArgsArray
// 加载启动（atvoss 头含 __CCE_AICORE__ 保护，与 ccec <<<>>> 混合编译模式不兼容，
// 不走 stub 路线）。
//
// Host 侧 tiling 构造模拟 op_host/arch35 tiling 层（lp_norm_v2 先例 GetAndCheckReduceAxis
// 的 axes 负轴归一 + std::set 去重逻辑），AR pattern 字段语义按 atvoss 框架消费逻辑
// （reduce_sch.h / reduce_sch_aux*.h 白盒推导）填充。
// ============================================================================

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <set>
#include <vector>
#include "acl/acl.h"
#include "../op_kernel/lp_norm_reduce_probe_tiling.h"
#include "data_utils.h"

namespace {

constexpr size_t WORKSPACE_SIZE = 16UL * 1024 * 1024; // atvoss 框架固定 16MB
constexpr const char* KERNEL_NAME = "lp_norm_reduce_probe";

// ---------------------------------------------------------------------------
// axes 归一：空 → 全轴；负轴按 axis + rank 归一；std::set 去重（V2 tiling 先例）
// ---------------------------------------------------------------------------
std::vector<int64_t> NormalizeAxes(const std::vector<int64_t>& rawAxes, int64_t rank)
{
    if (rawAxes.empty()) {
        std::vector<int64_t> all(rank);
        for (int64_t i = 0; i < rank; i++) {
            all[i] = i;
        }
        return all;
    }
    std::set<int64_t> dimSet;
    std::vector<int64_t> out;
    for (auto a : rawAxes) {
        if (a < -rank || a >= rank) {
            std::cerr << "axes value out of range: " << a << " (rank=" << rank << ")" << std::endl;
            exit(1);
        }
        int64_t d = (a < 0) ? (a + rank) : a;
        if (dimSet.insert(d).second) {
            out.push_back(d);
        }
    }
    return out;
}

// 判断归一后的 axes 是否构成尾轴连续归约（AR pattern 适用域）
bool IsTailAxisReduce(const std::vector<int64_t>& axes, int64_t rank)
{
    return axes.size() == 1 && axes[0] == rank - 1;
}

// ---------------------------------------------------------------------------
// AR pattern（尾轴归约）normal 全载 tiling 构造
//   A = shape[0]（非归约维乘积），R = shape[1]（末轴长度）
//   全载条件：A ≤ ubFactorA 且 R ≤ ubFactorR（本穿刺 shape 均满足）
// 字段消费依据（kernel 侧白盒）：
//   - SetLoopRange: loopAAxisStep_ = CeilDiv(shape[0], ubFactorA)（全载 = 1）
//   - SetIterRRange: rCount = factorRCntPerCore（全载 = 1，bisection 单块）
//   - InitView: view.axis[0].repeat = iterAddr_[1].stride × stride[1] = R（burstLen）
//   - CalculateViewARMode: UB 行距 = CeilAlign(R, 32B/sizeof(half))，R 方向 32B 对齐
//   - basicBlock ≥ A × CeilAlign(R,16) × sizeof(half)（CopyIn 块字节）
// ---------------------------------------------------------------------------
void BuildArNormalTiling(optiling::LpNormReduceProbeTilingData& t, int64_t aSize, int64_t rSize)
{
    memset(&t, 0, sizeof(t));
    auto& rt = t.reduceTiling;
    rt.shape[0] = static_cast<uint64_t>(aSize);
    rt.shape[1] = static_cast<uint64_t>(rSize);
    rt.stride[0] = rSize; // 连续 ND：行 stride = R
    rt.stride[1] = 1;
    rt.dstStride[0] = 1; // 输出 [A] 连续（keepdim=false）
    rt.dstStride[1] = 1;

    rt.ubFactorA = static_cast<uint64_t>(aSize); // A 全载（ubFactorA ≥ A → 单 A 块）
    rt.ubFactorR = static_cast<uint64_t>(rSize); // R 全载（LoopInnerARCount=0，R 不切块）
    rt.factorATotalCnt = 1;
    rt.factorACntPerCore = 1;
    rt.factorRTotalCnt = 1;
    rt.factorRCntPerCore = 1; // rCount=1 → LinearComputeR 单次迭代（R 整行一次 ReduceSum）
    rt.groupR = 1;            // normal（非 group 两阶段）
    rt.outSize = static_cast<uint64_t>(aSize);

    // basicBlock：CopyIn 块字节 ≥ aSize × CeilAlign(rSize,16) × 2B（fp16），32B 对齐，留裕量
    uint64_t rowAlign = ((static_cast<uint64_t>(rSize) + 15) / 16) * 16;
    uint64_t needBytes = static_cast<uint64_t>(aSize) * rowAlign * sizeof(uint16_t);
    rt.basicBlock = (needBytes + 2047) / 2048 * 2048; // ≥2KB，2048B 对齐
    // resultBlock：resBuf(fp32, A 个) + post Cast/CopyOut(fp16)，32B 对齐
    rt.resultBlock = 256;

    rt.coreNum = 1; // 单 block launch
    rt.realCoreNum = 1;
    rt.useNddma = 0;   // 块对齐（MoveAlign 路径）
    rt.meanVar = 0.0f; // 无 mean 语义，不消费

    t.p = 2.0f; // P2（仅记录，P2 分支不消费）
}

float Fp16BitsToFloat(uint16_t h)
{
    uint32_t sign = (h >> 15) & 0x1;
    uint32_t exp = (h >> 10) & 0x1F;
    uint32_t frac = h & 0x3FF;
    if (exp == 0) {
        return (frac == 0) ? 0.0f : (static_cast<float>(frac) / 8388608.0f); // 次正规
    }
    if (exp == 31) {
        return (frac == 0) ? std::numeric_limits<float>::infinity() : std::numeric_limits<float>::quiet_NaN();
    }
    uint32_t f32 = (sign << 31) | ((exp - 15 + 127) << 23) | (frac << 13);
    float v;
    memcpy(&v, &f32, sizeof(v));
    return v;
}

// ---------------------------------------------------------------------------
// 单 case 执行：读输入 → 构造 tiling → launch → 写输出
// ---------------------------------------------------------------------------
bool RunCase(const std::string& tag, const std::string& inputPath, const std::string& outputPath,
             const std::vector<int64_t>& xShape, const std::vector<int64_t>& axes, aclrtFuncHandle funcHandle,
             aclrtStream stream)
{
    const int64_t rank = static_cast<int64_t>(xShape.size());
    int64_t xSize = 1;
    for (auto d : xShape) {
        xSize *= d;
    }
    const size_t xBytes = static_cast<size_t>(xSize) * sizeof(uint16_t); // fp16

    // axes 归一（负轴 + rank，去重）——模拟 op_host tiling 层
    std::vector<int64_t> normAxes = NormalizeAxes(axes, rank);
    std::cout << "[" << tag << "] raw axes=[" << axes[0] << "] rank=" << rank << " -> normalized axes=[" << normAxes[0]
              << "]" << std::endl;

    if (!IsTailAxisReduce(normAxes, rank)) {
        std::cerr << "[" << tag << "] normalized axes is not tail-axis reduce (AR pattern out of probe scope)"
                  << std::endl;
        return false;
    }

    // AR pattern：A = 非归约维乘积（前缀维），R = 末轴长度
    int64_t aSize = 1;
    for (int64_t i = 0; i < rank - 1; i++) {
        aSize *= xShape[i];
    }
    int64_t rSize = xShape[rank - 1];

    optiling::LpNormReduceProbeTilingData tiling;
    BuildArNormalTiling(tiling, aSize, rSize);

    const size_t yBytes = static_cast<size_t>(aSize) * sizeof(uint16_t); // 输出 [A] fp16
    const size_t xBytesAligned = (xBytes + 31) / 32 * 32;
    const size_t yBytesAligned = (yBytes + 31) / 32 * 32;

    void* xHost = nullptr;
    void* yHost = nullptr;
    void* xDev = nullptr;
    void* yDev = nullptr;
    void* wsDev = nullptr;
    void* tilingDev = nullptr;

    auto cleanup = [&]() {
        if (xHost != nullptr)
            aclrtFreeHost(xHost);
        if (yHost != nullptr)
            aclrtFreeHost(yHost);
        if (xDev != nullptr)
            aclrtFree(xDev);
        if (yDev != nullptr)
            aclrtFree(yDev);
        if (wsDev != nullptr)
            aclrtFree(wsDev);
        if (tilingDev != nullptr)
            aclrtFree(tilingDev);
    };

    if (aclrtMallocHost(&xHost, xBytesAligned) != ACL_SUCCESS ||
        aclrtMallocHost(&yHost, yBytesAligned) != ACL_SUCCESS) {
        std::cerr << "[" << tag << "] malloc host failed" << std::endl;
        cleanup();
        return false;
    }
    if (!ReadFile(inputPath, xBytes, xHost, xBytesAligned)) {
        std::cerr << "[" << tag << "] read input failed: " << inputPath << std::endl;
        cleanup();
        return false;
    }
    if (aclrtMalloc(&xDev, xBytesAligned, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS ||
        aclrtMalloc(&yDev, yBytesAligned, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS ||
        aclrtMalloc(&wsDev, WORKSPACE_SIZE, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS ||
        aclrtMalloc(&tilingDev, sizeof(tiling), ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
        std::cerr << "[" << tag << "] malloc device failed" << std::endl;
        cleanup();
        return false;
    }
    if (aclrtMemset(yDev, yBytesAligned, 0, yBytesAligned) != ACL_SUCCESS ||
        aclrtMemset(wsDev, WORKSPACE_SIZE, 0, WORKSPACE_SIZE) != ACL_SUCCESS) {
        std::cerr << "[" << tag << "] memset device failed" << std::endl;
        cleanup();
        return false;
    }
    if (aclrtMemcpy(xDev, xBytesAligned, xHost, xBytes, ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS ||
        aclrtMemcpy(tilingDev, sizeof(tiling), &tiling, sizeof(tiling), ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS) {
        std::cerr << "[" << tag << "] memcpy H2D failed" << std::endl;
        cleanup();
        return false;
    }

    // kernel 直调：AR normal 单核全载（A、R 均不跨核/核内切块），单 block launch
    std::cout << "[" << tag << "] launch kernel: A=" << aSize << " R=" << rSize
              << " basicBlock=" << tiling.reduceTiling.basicBlock << std::endl;
    void* args[] = {&xDev, &yDev, &wsDev, &tilingDev};
    auto ret = aclrtLaunchKernelWithArgsArray(reinterpret_cast<void*>(funcHandle), 1, stream, nullptr, args);
    if (ret != ACL_SUCCESS) {
        std::cerr << "[" << tag << "] kernel launch failed, ret=" << ret << std::endl;
        cleanup();
        return false;
    }
    ret = aclrtSynchronizeStream(stream);
    if (ret != ACL_SUCCESS) {
        std::cerr << "[" << tag << "] kernel run failed, ret=" << ret << std::endl;
        cleanup();
        return false;
    }

    if (aclrtMemcpy(yHost, yBytes, yDev, yBytes, ACL_MEMCPY_DEVICE_TO_HOST) != ACL_SUCCESS) {
        std::cerr << "[" << tag << "] memcpy D2H failed" << std::endl;
        cleanup();
        return false;
    }
    if (!WriteFile(outputPath, yHost, yBytes)) {
        std::cerr << "[" << tag << "] write output failed: " << outputPath << std::endl;
        cleanup();
        return false;
    }

    // 打印前几个输出元素（fp16 位型 → float 解码）
    const uint16_t* y16 = reinterpret_cast<const uint16_t*>(yHost);
    std::cout << "[" << tag << "] output[0.." << std::min<int64_t>(aSize, 4) << "): ";
    for (int64_t i = 0; i < std::min<int64_t>(aSize, 4); i++) {
        std::cout << Fp16BitsToFloat(y16[i]) << " ";
    }
    std::cout << std::endl;

    cleanup();
    return true;
}

// 读 device binary 文件（--aicore-only 编译产物）
bool ReadBinaryFile(const std::string& path, std::vector<uint8_t>& buf)
{
    std::ifstream f(path, std::ios::binary);
    if (!f.is_open()) {
        std::cerr << "open kernel binary failed: " << path << std::endl;
        return false;
    }
    f.seekg(0, std::ios::end);
    size_t sz = static_cast<size_t>(f.tellg());
    f.seekg(0, std::ios::beg);
    buf.resize(sz);
    f.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(sz));
    return f.good() || sz == 0;
}

} // namespace

int32_t main(int32_t argc, char* argv[])
{
    const std::string baseDir = (argc > 1) ? argv[1] : "./";
    const std::string kernelBin = (argc > 2) ? argv[2] : (baseDir + "/lp_norm_reduce_probe_kernel.aicore.o");

    if (aclInit(nullptr) != ACL_SUCCESS) {
        std::cerr << "aclInit failed" << std::endl;
        return 1;
    }
    int32_t deviceId = 0;
    if (aclrtSetDevice(deviceId) != ACL_SUCCESS) {
        std::cerr << "aclrtSetDevice failed" << std::endl;
        aclFinalize();
        return 1;
    }

    // 加载 device binary 并按名获取 kernel 函数句柄
    std::vector<uint8_t> bin;
    if (!ReadBinaryFile(kernelBin, bin)) {
        aclrtResetDevice(deviceId);
        aclFinalize();
        return 1;
    }
    std::cout << "kernel binary: " << kernelBin << " (" << bin.size() << " bytes)" << std::endl;
    aclrtBinHandle binHandle = nullptr;
    auto ret = aclrtBinaryLoadFromData(bin.data(), bin.size(), nullptr, &binHandle);
    if (ret != ACL_SUCCESS) {
        std::cerr << "aclrtBinaryLoadFromData failed, ret=" << ret << std::endl;
        aclrtResetDevice(deviceId);
        aclFinalize();
        return 1;
    }
    aclrtFuncHandle funcHandle = nullptr;
    ret = aclrtBinaryGetFunction(binHandle, KERNEL_NAME, &funcHandle);
    if (ret != ACL_SUCCESS) {
        std::cerr << "aclrtBinaryGetFunction(" << KERNEL_NAME << ") failed, ret=" << ret << std::endl;
        aclrtResetDevice(deviceId);
        aclFinalize();
        return 1;
    }
    std::cout << "kernel function loaded: " << KERNEL_NAME << std::endl;

    aclrtStream stream = nullptr;
    if (aclrtCreateStream(&stream) != ACL_SUCCESS) {
        std::cerr << "aclrtCreateStream failed" << std::endl;
        aclrtResetDevice(deviceId);
        aclFinalize();
        return 1;
    }

    bool allOk = true;

    // case 1：axes=[-1]（负轴归一 → [1]，R=尾轴 DIM1），[2,3] fp16 → 输出 [2]
    allOk = allOk && RunCase("case_axis_neg", baseDir + "/input/input_axis_neg.bin",
                             baseDir + "/output/output_axis_neg.bin", {2, 3}, {-1}, funcHandle, stream);

    // case 2：axes=[1]（正轴，与 case 1 归一后等价），同输入 → 输出应与 case 1 一致
    allOk = allOk && RunCase("case_axis_pos", baseDir + "/input/input_axis_neg.bin",
                             baseDir + "/output/output_axis_pos.bin", {2, 3}, {1}, funcHandle, stream);

    // case 3：axes=[-1]，[4,100] fp16 → 输出 [4]（较大 R + 尾块非 32B 对齐 padding 路径）
    allOk = allOk && RunCase("case_r100", baseDir + "/input/input_r100.bin", baseDir + "/output/output_r100.bin",
                             {4, 100}, {-1}, funcHandle, stream);

    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();

    if (!allOk) {
        std::cerr << "probe FAILED" << std::endl;
        return 1;
    }
    std::cout << "probe kernel run done" << std::endl;
    return 0;
}
