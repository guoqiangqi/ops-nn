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
// InplaceApplyCenteredRMSProp 调用示例（Kernel 直调方式）
// ============================================================================
//
// 说明:
//   本算子 aclnnAPI = 否（不开发 aclnn 接口），通过 GE IR 图模式调用。
//   GE IR 独立编译依赖完整 GE 运行时环境，本示例改用 Kernel 直调方式
//   （<<<>>> 内核调用，不经过 aclnn / GE），展示算子核心计算逻辑的调用方法。
//   Kernel 直调与 GE IR 共用同一份 Kernel 实现（op_kernel/），数学语义完全一致。
//
// 数学公式（epsilon 在 sqrt 内部，对标 TF）:
//   mg_out  = rho * mg + (1 - rho) * grad
//   ms_out  = rho * ms + (1 - rho) * grad^2
//   mom_out = momentum * mom + lr * grad / sqrt(ms_out - mg_out^2 + epsilon)
//   var_out = var - mom_out
//
// 用法:
//   ./test_geir_inplace_apply_centered_rms_prop <dtype> <total_length> <lr> <rho> <momentum> <epsilon>
//     dtype:         0=FP32, 1=FP16
//     total_length:  元素总数（5 个 Tensor shape 一致）
//     lr/rho/momentum/epsilon: 标量参数（FP32 域）
//
// 输入文件（由 scripts/gen_data.py 生成）:
//   input/input_var.bin, input/input_mg.bin, input/input_ms.bin,
//   input/input_mom.bin, input/input_grad.bin
//
// 输出文件:
//   output/output_var.bin, output/output_mg.bin,
//   output/output_ms.bin, output/output_mom.bin
//
// in-place alias: 输出 GM 地址 = 输入 GM 地址（varOut=var, mgOut=mg, msOut=ms, momOut=mom）
// ============================================================================

#include <cstdint>
#include <iostream>
#include <vector>
#include <string>
#include <cstdlib>
#include "acl/acl.h"
#include "../op_kernel/inplace_apply_centered_rms_prop_tiling.h"
#include "data_utils.h"

// 引用 Kernel 实现
#include "../op_kernel/inplace_apply_centered_rms_prop_kernel.asc"

// ============================================================================
// Host 端代码 - 运行在 CPU 上
// ============================================================================

struct ArgInfo {
    std::string fileName;
    size_t length;
};

// KernelCall 封装 - 处理完整的核函数调用流程
void KernelCall(uint32_t blockNum, uint32_t dtypeFlag, aclrtStream stream,
    std::vector<ArgInfo> &inputsInfo, std::vector<ArgInfo> &outputsInfo,
    uint8_t *tilingData)
{
    size_t inputCount = inputsInfo.size();
    size_t outputCount = outputsInfo.size();

    std::vector<uint8_t *> inputHost(inputCount);
    std::vector<uint8_t *> inputDevice(inputCount);
    std::vector<uint8_t *> outputHost(outputCount);
    std::vector<uint8_t *> outputDevice(outputCount);
    uint8_t *tilingDevice = nullptr;

    // TilingData 拷贝到 device
    aclrtMalloc((void **)&tilingDevice, sizeof(InplaceApplyCenteredRmsPropTilingData),
                ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMemcpy(tilingDevice, sizeof(InplaceApplyCenteredRmsPropTilingData), tilingData,
        sizeof(InplaceApplyCenteredRmsPropTilingData), ACL_MEMCPY_HOST_TO_DEVICE);

    // 输入数据: host → device
    for (size_t i = 0; i < inputCount; i++) {
        aclrtMallocHost((void **)&inputHost[i], inputsInfo[i].length);
        aclrtMalloc((void **)&inputDevice[i], inputsInfo[i].length, ACL_MEM_MALLOC_HUGE_FIRST);
        ReadFile(inputsInfo[i].fileName, inputsInfo[i].length, inputHost[i], inputsInfo[i].length);
        aclrtMemcpy(inputDevice[i], inputsInfo[i].length, inputHost[i],
            inputsInfo[i].length, ACL_MEMCPY_HOST_TO_DEVICE);
    }

    // 输出 buffer: 分配 device 内存
    for (size_t i = 0; i < outputCount; i++) {
        aclrtMallocHost((void **)&outputHost[i], outputsInfo[i].length);
        aclrtMalloc((void **)&outputDevice[i], outputsInfo[i].length, ACL_MEM_MALLOC_HUGE_FIRST);
    }

    // 调用 Kernel（根据 dtype 选择 FP32 或 FP16 入口）
    if (dtypeFlag == DTYPE_FP32) {
        inplace_apply_centered_rms_prop_kernel_fp32<<<blockNum, nullptr, stream>>>(
            inputDevice[0], inputDevice[1], inputDevice[2], inputDevice[3],
            inputDevice[4],  // 5 Tensor 输入: var, mg, ms, mom, grad
            outputDevice[0], outputDevice[1], outputDevice[2], outputDevice[3],  // 4 输出
            tilingDevice);
    } else {
        inplace_apply_centered_rms_prop_kernel_fp16<<<blockNum, nullptr, stream>>>(
            inputDevice[0], inputDevice[1], inputDevice[2], inputDevice[3],
            inputDevice[4],
            outputDevice[0], outputDevice[1], outputDevice[2], outputDevice[3],
            tilingDevice);
    }
    aclrtSynchronizeStream(stream);

    // 输出数据: device → host → file
    aclrtFree(tilingDevice);
    for (size_t i = 0; i < outputCount; i++) {
        aclrtMemcpy(outputHost[i], outputsInfo[i].length, outputDevice[i],
            outputsInfo[i].length, ACL_MEMCPY_DEVICE_TO_HOST);
        WriteFile(outputsInfo[i].fileName, outputHost[i], outputsInfo[i].length);
        aclrtFree(outputDevice[i]);
        aclrtFreeHost(outputHost[i]);
    }

    // 释放输入
    for (size_t i = 0; i < inputCount; i++) {
        aclrtFree(inputDevice[i]);
        aclrtFreeHost(inputHost[i]);
    }
}

// ACL 标准初始化流程
int32_t main(int32_t argc, char *argv[])
{
    // 参数解析: <dtype> <total_length> <lr> <rho> <momentum> <epsilon>
    if (argc < 7) {
        std::cerr << "Usage: " << argv[0]
                  << " <dtype(0=FP32,1=FP16)> <total_length> <lr> <rho> <momentum> <epsilon>"
                  << std::endl;
        return 1;
    }

    uint32_t dtypeFlag = static_cast<uint32_t>(std::atoi(argv[1]));
    uint64_t totalLength = static_cast<uint64_t>(std::atoll(argv[2]));
    float lr = static_cast<float>(std::atof(argv[3]));
    float rho = static_cast<float>(std::atof(argv[4]));
    float momentum = static_cast<float>(std::atof(argv[5]));
    float epsilon = static_cast<float>(std::atof(argv[6]));

    // dtype 对应的字节大小
    size_t elemSize = (dtypeFlag == DTYPE_FP32) ? sizeof(float) : sizeof(uint16_t);  // half = 2 bytes
    size_t tensorByteSize = totalLength * elemSize;

    // ACL 初始化
    aclInit(nullptr);
    int32_t deviceId = 0;
    auto ret = aclrtSetDevice(deviceId);
    if (ret != ACL_SUCCESS) {
        std::cerr << "aclrtSetDevice failed, ret=" << ret << std::endl;
        return ret;
    }

    // 获取设备最大核数
    int64_t availableCoreNum = 0;
    ret = aclrtGetDeviceInfo(deviceId, ACL_DEV_ATTR_VECTOR_CORE_NUM, &availableCoreNum);
    if (ret != ACL_SUCCESS) {
        std::cerr << "aclrtGetDeviceInfo failed, ret=" << ret << std::endl;
        aclrtResetDevice(deviceId);
        return ret;
    }

    // Tiling 计算
    InplaceApplyCenteredRmsPropTilingData tiling;
    tiling.totalLength = totalLength;
    tiling.dtypeFlag = dtypeFlag;
    tiling.lr = lr;
    tiling.rho = rho;
    tiling.momentum = momentum;
    tiling.epsilon = epsilon;

    // 多核切分（按 TILE_LENGTH 对齐）
    uint64_t totalTiles = (totalLength + TILE_LENGTH - 1) / TILE_LENGTH;
    uint64_t tilesPerCore = (totalTiles + availableCoreNum - 1) / availableCoreNum;
    if (tilesPerCore == 0) tilesPerCore = 1;  // 防止 totalLength=0 时除零
    tiling.blockNum = static_cast<uint32_t>((totalTiles + tilesPerCore - 1) / tilesPerCore);
    if (tiling.blockNum == 0) tiling.blockNum = 1;  // 至少 1 个核
    tiling.numPerCore = tilesPerCore * TILE_LENGTH;
    tiling.tailNumLastCore = totalLength - tiling.numPerCore * (tiling.blockNum - 1);

    std::cout << "Tiling: blockNum=" << tiling.blockNum
              << ", totalLength=" << tiling.totalLength
              << ", numPerCore=" << tiling.numPerCore
              << ", tailNumLastCore=" << tiling.tailNumLastCore
              << ", dtypeFlag=" << tiling.dtypeFlag
              << ", lr=" << tiling.lr << ", rho=" << tiling.rho
              << ", momentum=" << tiling.momentum << ", epsilon=" << tiling.epsilon
              << std::endl;

    // 输入/输出文件配置
    std::vector<ArgInfo> inputsInfo = {
        {"./input/input_var.bin", tensorByteSize},
        {"./input/input_mg.bin", tensorByteSize},
        {"./input/input_ms.bin", tensorByteSize},
        {"./input/input_mom.bin", tensorByteSize},
        {"./input/input_grad.bin", tensorByteSize}
    };
    std::vector<ArgInfo> outputsInfo = {
        {"./output/output_var.bin", tensorByteSize},
        {"./output/output_mg.bin", tensorByteSize},
        {"./output/output_ms.bin", tensorByteSize},
        {"./output/output_mom.bin", tensorByteSize}
    };

    // 创建 stream 并执行
    aclrtStream stream = nullptr;
    aclrtCreateStream(&stream);

    KernelCall(tiling.blockNum, dtypeFlag, stream, inputsInfo, outputsInfo,
               (uint8_t *)&tiling);

    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();

    std::cout << "Kernel execution completed." << std::endl;
    return 0;
}
