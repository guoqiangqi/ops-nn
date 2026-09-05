/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
// ============================================================================
// lp_norm_reduce P_INF × bf16 × axes=空（全轴归约）Kernel 直调 Host 入口
//
// 穿刺验证点（PLAN.md 迭代二穿刺2 / 任务书 probe_pinf_bf16）：
//   1. bf16 升精度结构等价：Dag<bfloat16_t, float, bfloat16_t>
//      （V2 tiling L170-173 先例 Dag<half, float, half> 的结构等价用法，DESIGN_PREP §3.5(a)，
//      本穿刺以真实 bf16 dtype 直接实例化实测——Cast bf16↔fp32 双向 + Abs + ReduceMax）
//   2. max 路径无累加误差：y = max|x|（选择语义），误差仅来自升精度与输出 cast 舍入
//      ——bf16→fp32 精确、max 结果为精确 bf16 值、fp32→bf16 RINT 回转精确，期望 bitwise
//   3. max(abs) 语义：含负值/混合幅值输入（[-3.5,3.5,-2,2] → 3.5；混合幅值 → 最大幅值）
//   4. R 分载路径（LoopInnerARCount=1：大 R 分 chunk + Max 跨 chunk 合并
//      DoCaching→MicroAPI::Max + BisectionPreHandle 配对，8193/10000/100000 三档）
//   5. 非常规 shape（[7,5,3]）与 0 维标量输入（storage shape {1}，EnsureNotScalar 先例）
//
// 启动方式：kernel .asc 经 --aicore-only 编译为 device binary（.o），host 侧经
// aclrtBinaryLoadFromData → aclrtBinaryGetFunction → aclrtLaunchKernelWithArgsArray
// 加载启动（atvoss 头含 __CCE_AICORE__ 保护，与 ccec <<<>>> 混合编译模式不兼容，
// 不走 stub 路线——姊妹穿刺 probe_p2_fp16_inner_axis 先例）。
//
// Host 侧 tiling 构造模拟 op_host/arch35 tiling 层的输出（axes 空 → 全轴归约），
// AR pattern 字段语义按 atvoss 框架消费逻辑（reduce_sch.h / reduce_sch_aux*.h）白盒推导
// （probe_p2_fp32_fullaxis NPU 实测闭环的同款构造，dtype 无关字段语义 + bf16 字节适配）：
//   合轴后（全轴归约）A0=1、R=totalNum → AR normal 单核；
//   LoopInnerARCount=1 → 核内 R 按 ubFactorR 分块（LinearComputeR chunk 循环
//   + UpdateCache 二分折叠——P_INF 下合并算子为 Max）。
// ============================================================================

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <vector>
#include "acl/acl.h"
#include "../op_kernel/lp_norm_reduce_probe_tiling.h"
#include "data_utils.h"

namespace {

constexpr size_t WORKSPACE_SIZE = 16UL * 1024 * 1024; // atvoss 框架固定 16MB（reduce_tiling.h L35）
constexpr const char* KERNEL_NAME = "lp_norm_reduce_probe";

// ---------------------------------------------------------------------------
// 全轴归约 AR normal（A1R0 + 核内 R 分块）tiling 构造
//   合轴后：shape[0]=A0=1（全轴归约无非归约维）、shape[1]=R=totalNum
//   字段消费依据（kernel 侧白盒，probe_p2_fp32_fullaxis NPU 实测闭环）：
//   - SetLoopRange: loopAAxisStep_=CeilDiv(shape[0],ubFactorA)=1；loopRAxisStep_=CeilDiv(shape[1],ubFactorR)
//   - SetIterRRange: rCount=factorRCntPerCore（= R chunk 数 → bisectionPos/tail/cacheCount）
//   - CalculateInnerIterR<1>(i): chunk start=i*ubFactorR，stride=min(ubFactorR, 剩余)
//   - InitView: view.axis[0].repeat = iterAddr_[1].stride*stride[1]（R chunk 有效长，burstLen）
//   - CalculateViewARMode: UB 行距 dstStride = CeilAlign(ubFactorR, 16)（bf16 DAG MinDtypeBytes=2
//     → 32B/2B=16 元素对齐；ubFactorR=512 已为 16 倍数）
//   - DoCaching/GetCacheAux: cache 层距 = CeilAlign(value[1], VL_ELEMS=64)（fp32 归约域），
//     cacheCount 层 ≤ 16KB → ubFactorR=512（层距 512*4B=2KB，8 层内安全）
// ---------------------------------------------------------------------------
void BuildArNormalTiling(optiling::LpNormReduceProbeTilingData& t, int64_t totalNum)
{
    memset(&t, 0, sizeof(t));
    auto& rt = t.reduceTiling;
    // AR 布局（合轴后两维）：A0=1，R=totalNum
    rt.shape[0] = 1;
    rt.shape[1] = static_cast<uint64_t>(totalNum);
    rt.stride[0] = static_cast<int64_t>(totalNum); // 连续 ND：A 轴行 stride = 整个 R
    rt.stride[1] = 1;
    rt.dstStride[0] = 1; // 输出 0 维标量（keepdim=false，storage 1 元素）
    rt.dstStride[1] = 1;

    rt.ubFactorA = 1;   // A0=1 单块
    rt.ubFactorR = 512; // 核内 R 分块（分载 chunk 步长；512 元素，bf16 2B 输入 / fp32 4B 计算域）
    rt.factorATotalCnt = 1;
    rt.factorACntPerCore = 1;
    const uint64_t rChunks = (static_cast<uint64_t>(totalNum) + rt.ubFactorR - 1) / rt.ubFactorR;
    rt.factorRTotalCnt = rChunks;
    rt.factorRCntPerCore = rChunks; // rCount = chunk 数（LinearComputeR 迭代次数）
    rt.groupR = 1;                  // normal（非 group 两阶段）
    rt.outSize = 1;                 // 全轴归约输出 0 维标量（1 元素）

    // basicBlock：CopyIn 块字节 ≥ ubFactorR*2B（bf16 单 chunk 装入 = 1KB），32B 对齐，留裕量。
    // P_INF bf16 DAG pre 阶段：CopyIn(乒乓×2) + Cast(fp32) + Abs —— preBuf 系数 ≤ P2 fp32
    // 先例（无二元 Mul 双输入），basicBlock=8192B 下 preBuf ≤ 4*8KB=32KB，总 UB ≪ 248KB
    rt.basicBlock = 8192;
    // resultBlock：resBuf（fp32 归约域，A 块×CeilAlign(ubFactorR,8) = 1×512×4B = 2KB）+ post Cast/CopyOut
    rt.resultBlock = 2048;

    rt.coreNum = 1; // 单 block launch（A0=1 单 A 工作单元，多核空转）
    rt.realCoreNum = 1;
    rt.useNddma = 0;   // 块对齐（MoveAlign 路径）
    rt.meanVar = 0.0f; // 无 mean 语义，不消费

    t.p = 2147483647.0f; // P_INF（p=INT_MAX；仅记录，P_INF 分支不消费）
}

// bf16 位型 → float 解码（bf16 = fp32 高 16 位截断，host 侧打印/校验用）
float Bf16BitsToFloat(uint16_t b)
{
    uint32_t f32 = static_cast<uint32_t>(b) << 16;
    float v;
    memcpy(&v, &f32, sizeof(v));
    return v;
}

// ---------------------------------------------------------------------------
// 单 case 执行：读输入 → 构造 tiling → launch → 写输出
// ---------------------------------------------------------------------------
bool RunCase(const std::string& tag, const std::string& inputPath, const std::string& outputPath, int64_t totalNum,
             aclrtFuncHandle funcHandle, aclrtStream stream)
{
    const size_t xBytes = static_cast<size_t>(totalNum) * sizeof(uint16_t); // bf16
    const size_t yBytes = sizeof(uint16_t);                                 // 全轴归约输出 1 元素 bf16

    optiling::LpNormReduceProbeTilingData tiling;
    BuildArNormalTiling(tiling, totalNum);

    const size_t xBytesAligned = (xBytes + 31) / 32 * 32;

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

    if (aclrtMallocHost(&xHost, xBytesAligned) != ACL_SUCCESS || aclrtMallocHost(&yHost, 32) != ACL_SUCCESS) {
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
        aclrtMalloc(&yDev, 32, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS ||
        aclrtMalloc(&wsDev, WORKSPACE_SIZE, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS ||
        aclrtMalloc(&tilingDev, sizeof(tiling), ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
        std::cerr << "[" << tag << "] malloc device failed" << std::endl;
        cleanup();
        return false;
    }
    if (aclrtMemset(yDev, 32, 0, 32) != ACL_SUCCESS ||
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

    std::cout << "[" << tag << "] launch kernel: R=" << totalNum << " rChunks=" << tiling.reduceTiling.factorRCntPerCore
              << " ubFactorR=" << tiling.reduceTiling.ubFactorR << std::endl;
    // kernel 直调：AR normal 单核（A0=1 单 A 工作单元；R 核内按 ubFactorR 分块，Max 跨 chunk 合并）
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

    const uint16_t outBits = *reinterpret_cast<const uint16_t*>(yHost);
    std::cout << "[" << tag << "] output = " << Bf16BitsToFloat(outBits) << " (bf16 bits 0x" << std::hex << outBits
              << std::dec << ")" << std::endl;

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

    // case 1：[4] all_same(2.5)，p=INT_MAX，axes=[] → 全轴 max|x| = 2.5（任务书锚定用例）
    allOk = allOk && RunCase("case_basic", baseDir + "/input/input_basic.bin", baseDir + "/output/output_basic.bin", 4,
                             funcHandle, stream);

    // case 2：[4] [-3.5, 3.5, -2.0, 2.0] → max|x| = 3.5（负值不改变 max(abs) 语义）
    allOk = allOk && RunCase("case_neg", baseDir + "/input/input_neg.bin", baseDir + "/output/output_neg.bin", 4,
                             funcHandle, stream);

    // case 3：[6] [0.5, -8.25, 3.0, -1.0, 8.25, -0.125] → max|x| = 8.25（混合幅值，最大幅值为负值元素）
    allOk = allOk && RunCase("case_mixed", baseDir + "/input/input_mixed.bin", baseDir + "/output/output_mixed.bin", 6,
                             funcHandle, stream);

    // case 4：[4] 全零输入 → max|x| = 0（zero_input 不变量锚定）
    allOk = allOk && RunCase("case_zero", baseDir + "/input/input_zero.bin", baseDir + "/output/output_zero.bin", 4,
                             funcHandle, stream);

    // case 5：0 维标量输入（storage shape {1}，EnsureNotScalar 先例），x=3.5 → max|x| = 3.5
    allOk = allOk && RunCase("case_scalar", baseDir + "/input/input_scalar.bin", baseDir + "/output/output_scalar.bin",
                             1, funcHandle, stream);

    // case 6：[7,5,3] 随机数据（非常规 shape，105 元素，单 chunk 尾块非 32B 对齐 padding 路径）
    allOk = allOk && RunCase("case_3d", baseDir + "/input/input_3d.bin", baseDir + "/output/output_3d.bin", 7 * 5 * 3,
                             funcHandle, stream);

    // case 7：[8193] 随机（17 chunks：bisectionPos=16 + tail=1，覆盖 Max 二分尾部配对路径）
    allOk = allOk && RunCase("case_r8193", baseDir + "/input/input_r8193.bin", baseDir + "/output/output_r8193.bin",
                             8193, funcHandle, stream);

    // case 8：[10000] 随机（20 chunks，Max 跨 chunk 合并主体路径）
    allOk = allOk && RunCase("case_r10000", baseDir + "/input/input_r10000.bin", baseDir + "/output/output_r10000.bin",
                             10000, funcHandle, stream);

    // case 9：[100000] 随机（196 chunks，cacheCount=8 层边界；单核 normal 路径 R 上界锚定）
    allOk = allOk && RunCase("case_r100k", baseDir + "/input/input_r100k.bin", baseDir + "/output/output_r100k.bin",
                             100000, funcHandle, stream);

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
