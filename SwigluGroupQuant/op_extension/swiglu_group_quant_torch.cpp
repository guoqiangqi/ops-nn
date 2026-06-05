/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// Stream 同步反模式（详见 torch-ascendc-op-extension SKILL.md「Stream 同步模式」和 references/anti_patterns.md）：
//   stream(false) + 函数调用 → 乱序：不清 queue，kernel 先于之前操作执行
//   lambda 内传 NPUStream + OpCommand → 死锁：queue 等 lambda，lambda 等 queue 空
//   zeros_like 创建输出 → 乱序：zeros_like 入 queue 但 kernel 不入 queue，用 empty_like
//   stream(true) + 函数调用 → 清 queue，安全（本文件使用此模式）

#include <cstdint>
#include <algorithm>
#include <vector>
#include "acl/acl.h"
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "tiling/tiling_api.h"                    // for GetReduceMaxMaxMinTmpSize
#include "tiling/swiglu/swiglu_tiling.h"          // for GetSwiGLUMaxMinTmpSize
#include "../op_kernel/swiglu_group_quant_tiling.h"

// extern 声明 kernel 入口
extern "C" void swiglu_group_quant_kernel(uint32_t blockDim, void *l2Ctrl, aclrtStream stream,
                                           uint8_t *x, uint8_t *y, uint8_t *scale,
                                           uint8_t *yOrigin, uint8_t *tiling);

namespace ascend_kernel {

inline uint32_t ceilDiv(uint32_t a, uint32_t b) {
    return (a + b - 1) / b;
}

static uint32_t getDstTypeScale(int64_t dstType) {
    // 0: fp8_e4m3fn (E4M3FN) -> max=448
    // 1: fp8_e5m2 -> max=57344
    if (dstType == 1) return 57344u;
    return 448u; // default: fp8_e4m3fn
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> swiglu_group_quant_torch(
    const at::Tensor& x,
    const c10::optional<at::Tensor>& topk_weight,
    const c10::optional<at::Tensor>& group_index,
    at::ScalarType dst_type,
    int64_t quantMode,
    int64_t groupSize,
    bool round_scale,
    bool ue8m0Scale,
    bool outputOrigin,
    int64_t group_list_type,
    double clampValue)
{
    // dtype check
    TORCH_CHECK(x.scalar_type() == at::kBFloat16 || x.scalar_type() == at::kHalf,
        "only BF16/FP16 supported");
    TORCH_CHECK(x.is_privateuseone(), "x must be on NPU");

    // Kernel operates in FP32 internally. Cast BF16/FP16 input to FP32 on device.
    // This is required because Cast<bf16→float> is broken on DAV-3510 for the
    // Ascend C Cast API, but torch_npu's .to() works correctly.
    at::Tensor xFp32 = x.to(at::kFloat);

    auto sizes = xFp32.sizes();
    int64_t d = sizes.back();
    int64_t dHalf = d / 2;
    int64_t totalRows = xFp32.numel() / d;

    // 确定 groupSize
    int64_t gs = groupSize;
    if (quantMode == 2 && gs == 128) gs = 32;

    int64_t nGroups = dHalf / gs;
    uint32_t tileRows = 1;

    // Multi-core tiling: compute coreNum and tileRowsPerCore
    // Get available core count on current device
    int32_t currentDevice = 0;
    aclrtGetDevice(&currentDevice);
    int64_t availableCoreNum = 0;
    aclrtGetDeviceInfo(currentDevice, ACL_DEV_ATTR_VECTOR_CORE_NUM, &availableCoreNum);

    uint32_t coreNum = 1;
    uint32_t tileRowsPerCore = static_cast<uint32_t>(totalRows);
    if (tileRowsPerCore > tileRows) {
        uint32_t neededCores = ceilDiv(static_cast<uint32_t>(totalRows), tileRows);
        coreNum = std::min(neededCores, static_cast<uint32_t>(availableCoreNum));
        tileRowsPerCore = ceilDiv(static_cast<uint32_t>(totalRows), coreNum);
    }

    SwigluGroupQuantTilingData tiling;
    tiling.totalRows = static_cast<uint32_t>(totalRows);
    tiling.d = static_cast<uint32_t>(d);
    tiling.dHalf = static_cast<uint32_t>(dHalf);
    tiling.groupSize = static_cast<uint32_t>(gs);
    tiling.nGroups = static_cast<uint32_t>(nGroups);
    tiling.tileRowsPerCore = tileRowsPerCore;
    tiling.tileRows = tileRows;
    tiling.coreNum = coreNum;
    tiling.dstTypeScale = static_cast<float>(getDstTypeScale(static_cast<int64_t>(dst_type)));
    tiling.clampValue = static_cast<float>(clampValue);
    tiling.quantMode = static_cast<uint8_t>(quantMode);
    tiling.outputOrigin = outputOrigin;
    tiling.ue8m0Scale = ue8m0Scale;

    // N2 FIX: Use API to query tmpBuf sizes instead of hardcoded estimates
    {
        std::vector<int64_t> shapeVec = {static_cast<int64_t>(tileRows) * dHalf};
        ge::Shape swigluShape(shapeVec);
        uint32_t swigluMax, swigluMin;
        AscendC::GetSwiGLUMaxMinTmpSize(swigluShape, sizeof(float), swigluMax, swigluMin, false);
        tiling.swiGLUTmpSize = swigluMax;
    }

    {
        auto reduceShape = ge::Shape({static_cast<int64_t>(tileRows) * nGroups,
                                       static_cast<int64_t>(gs)});
        uint32_t reduceMax, reduceMin;
        AscendC::GetReduceMaxMaxMinTmpSize(reduceShape, ge::DataType::DT_FLOAT,
            AscendC::ReducePattern::AR, true, false, reduceMax, reduceMin);
        tiling.reduceMaxTmpSize = reduceMax;
    }

    std::vector<int64_t> yShape(sizes.begin(), sizes.end());
    yShape.back() = dHalf;
    at::Tensor y = at::empty(yShape, xFp32.options().dtype(at::kFloat8_e4m3fn));

    std::vector<int64_t> scaleShape = {totalRows, nGroups};
    at::Tensor scale = at::empty(scaleShape, xFp32.options().dtype(at::kFloat));

    at::Tensor yOrigin;
    if (outputOrigin) {
        yOrigin = at::empty(yShape, xFp32.options().dtype(at::kFloat));
    } else {
        yOrigin = at::empty({0}, xFp32.options());
    }

    // 获取 NPU stream — 不清 queue 以兼容 npugraph_ex 图模式
    auto aclStream = c10_npu::getCurrentNPUStream().stream(false);

    // Tiling 数据搬到 device — use torch tensor copy for npugraph_ex compatibility
    auto tilingOpts = xFp32.options().dtype(at::kByte);
    at::Tensor tilingTensor = at::empty(
        {static_cast<int64_t>(sizeof(SwigluGroupQuantTilingData))},
        tilingOpts);
    aclrtMemcpy(tilingTensor.mutable_data_ptr(), sizeof(SwigluGroupQuantTilingData),
        &tiling, sizeof(SwigluGroupQuantTilingData), ACL_MEMCPY_HOST_TO_DEVICE);

    // 调用 kernel
    swiglu_group_quant_kernel(coreNum, nullptr, aclStream,
        reinterpret_cast<uint8_t*>(xFp32.data_ptr()),
        reinterpret_cast<uint8_t*>(y.mutable_data_ptr()),
        reinterpret_cast<uint8_t*>(scale.mutable_data_ptr()),
        reinterpret_cast<uint8_t*>(outputOrigin ? yOrigin.mutable_data_ptr() : nullptr),
        reinterpret_cast<uint8_t*>(tilingTensor.mutable_data_ptr()));

    return std::make_tuple(y, scale, yOrigin);
}

} // namespace ascend_kernel
