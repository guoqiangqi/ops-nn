/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * NOTE: Portions of this code were AI-generated and have been
 * technically reviewed for functional accuracy and security
 */

/*!
 * \file hard_shrink_tiling.cpp
 * \brief HardShrink 算子 Tiling 实现
 *
 * Tiling 策略：
 *   - 多核切分：totalNum / coreNum
 *   - UB 切分：ubSize / bufferNum / typeSize，256B 对齐
 *   - 双缓冲阈值：totalLength > 1024 → BUFFER_MODE=1
 *   - bf16 处理：TilingKey 用 D_T=float + IS_BF16=1
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include <cmath>
#include "../op_kernel/hard_shrink_tiling_data.h"
#include "../op_kernel/hard_shrink_tiling_key.h"

namespace optiling {

using Ops::Base::CeilDiv;
using Ops::Base::FloorDiv;
using Ops::Base::FloorAlign;
using Ops::Base::GetUbBlockSize;

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr int64_t MIN_SPLIT_THRESHOLD = 1024;

static const gert::Shape g_vec_1_shape = {1};

static inline const gert::Shape EnsureNotScalar(const gert::Shape& in_shape) {
    if (in_shape.GetDimNum() == 0) {
        return g_vec_1_shape;
    }
    return in_shape;
}

static ge::graphStatus HardShrinkTilingFunc(gert::TilingContext* context)
{
    // 1. 获取平台信息
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    int64_t coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum == 0, OP_LOGE(context, "coreNum is 0"), return ge::GRAPH_FAILED);
    uint64_t ubSize = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize == 0, OP_LOGE(context, "ubSize is 0"), return ge::GRAPH_FAILED);

    // 2. 获取输入信息
    auto inputSelf = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputSelf);
    auto inputShape = EnsureNotScalar(inputSelf->GetStorageShape());
    int64_t totalNum = inputShape.GetShapeSize();

    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    ge::DataType dataType = inputDesc->GetDataType();
    if (dataType != ge::DT_FLOAT16 && dataType != ge::DT_FLOAT && dataType != ge::DT_BF16) {
        OP_LOGE(context, "HardShrink: unsupported dtype=%d, expected FLOAT16/FLOAT/BF16",
                static_cast<int>(dataType));
        return ge::GRAPH_FAILED;
    }

    // 3. 获取 lambd 标量值（通过 Attr 机制，index=0 对应 def 中第一个 Attr("lambd")）
    float lambd = 0.5f;  // 默认值
    auto attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const float* lambdPtr = attrs->GetFloat(0);
        if (lambdPtr != nullptr) {
            lambd = *lambdPtr;
        }
    }
    // 特殊值防御性检查（WARNING 级别，不阻断执行，与 PyTorch 行为一致）
    if (std::isnan(lambd) || std::isinf(lambd)) {
        OP_LOGW(context, "lambd is special value (nan/inf): %f, output may be all zeros", lambd);
    }

    // 4. 空 Tensor 处理
    if (totalNum == 0) {
        context->SetBlockDim(1);
        HardShrinkTilingData* tiling = context->GetTilingData<HardShrinkTilingData>();
        OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
        auto msRet = memset_s(tiling, sizeof(HardShrinkTilingData), 0, sizeof(HardShrinkTilingData));
        OP_CHECK_IF(msRet != EOK, OP_LOGE(context, "memset_s failed, ret=%d", msRet), return ge::GRAPH_FAILED);
        size_t* currentWorkspace = context->GetWorkspaceSizes(1);
        OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
        currentWorkspace[0] = WS_SYS_SIZE;
        uint32_t dType = static_cast<uint32_t>(dataType);
        uint32_t bufferMode = 0;
        uint32_t isBf16 = (dataType == ge::DT_BF16) ? 1 : 0;
        ASCENDC_TPL_SEL_PARAM(context, dType, bufferMode, isBf16);
        return ge::GRAPH_SUCCESS;
    }

    // 5. Workspace
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = WS_SYS_SIZE;

    // 6. 计算 Tiling 参数
    bool isBf16 = (dataType == ge::DT_BF16);
    int64_t computeTypeSize = (isBf16 || dataType == ge::DT_FLOAT) ? 4 : 2;

    // 多核切分
    HardShrinkTilingData* tiling = context->GetTilingData<HardShrinkTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    auto msRet2 = memset_s(tiling, sizeof(HardShrinkTilingData), 0, sizeof(HardShrinkTilingData));
    OP_CHECK_IF(msRet2 != EOK, OP_LOGE(context, "memset_s failed, ret=%d", msRet2), return ge::GRAPH_FAILED);

    tiling->totalNum = totalNum;
    tiling->blockFactor = CeilDiv(totalNum, coreNum);
    int64_t usedCoreNum = CeilDiv(totalNum, tiling->blockFactor);

    // UB 切分
    // Buffer 规划:
    //   非bf16: inputQueue(BM) + outputQueue(BM) + lambdBuf(1) + negLambdBuf(1) + tmpBuf(1) + cmpMask
    //   bf16:   inputQueue(BM,bf16) + outputQueue(BM,bf16) + lambdBuf(1) + negLambdBuf(1) + tmpBuf(1) + cmpMask
    // cmpMask 大小 = CeilAlign(ubFactor / 8, 32) 字节，需预留
    uint32_t bufferMode = (totalNum > MIN_SPLIT_THRESHOLD) ? 1 : 0;
    int64_t BM = bufferMode ? 2 : 1;
    int64_t alignElems = 256 / computeTypeSize;  // fp32: 64, fp16: 128

    // 先用主 buffer 数估算 ubFactor，再扣除 cmpMaskBuf 的实际开销
    // 主 buffer 总字节 = ubFactor * (ioSize * 2 * BM + computeTypeSize * 3)
    // cmpMask 字节 ≈ ubFactor / 8 + 32（向上 32B 对齐）
    // 总字节 ≤ ubSize
    // → ubFactor * (ioSize * 2 * BM + computeTypeSize * 3) + ubFactor / 8 + 32 ≤ ubSize
    // → ubFactor ≤ (ubSize - 32) / (ioSize * 2 * BM + computeTypeSize * 3 + 1.0/8)
    int64_t mainBufBytesPerElem;
    if (isBf16) {
        // io: bf16(2B) * 2 sides * BM, compute: float(4B) * 3
        mainBufBytesPerElem = 2 * 2 * BM + computeTypeSize * 3;
    } else {
        // io: computeType * 2 sides * BM, compute: computeType * 3
        mainBufBytesPerElem = computeTypeSize * 2 * BM + computeTypeSize * 3;
    }
    // 用整数近似：ubFactor * (mainBufBytesPerElem * 8 + 1) / 8 + 32 ≤ ubSize
    // → ubFactor ≤ (ubSize - 32) * 8 / (mainBufBytesPerElem * 8 + 1)
    // 预留安全余量给 pipe InitBuffer 的内部管理开销
    // TQue 每个 slot 有管理 header，TBuf 也有
    // 实测需要较大余量（UB 使用接近上限时 pipe 内部管理可能溢出）
    int64_t pipeOverhead = 8192;
    // ISSUE-004: ubSize 上限防御，防止 * 8 溢出 int64_t
    constexpr uint64_t MAX_UB_SIZE = 512 * 1024 * 1024ULL;  // 512MB 上限防御
    OP_CHECK_IF(ubSize > MAX_UB_SIZE,
        OP_LOGE(context, "ubSize=%lu exceeds max expected size %lu", ubSize, MAX_UB_SIZE),
        return ge::GRAPH_FAILED);
    int64_t ubFactorRaw = ((static_cast<int64_t>(ubSize) - pipeOverhead) * 8) / (mainBufBytesPerElem * 8 + 1);
    tiling->ubFactor = FloorAlign(ubFactorRaw, alignElems);
    // ISSUE-002: ubFactor 有效性校验，防止 Kernel 侧除零
    OP_CHECK_IF(tiling->ubFactor <= 0,
        OP_LOGE(context, "ubFactor is %ld, invalid (ubSize=%lu, pipeOverhead=%ld)",
                tiling->ubFactor, ubSize, pipeOverhead),
        return ge::GRAPH_FAILED);
    tiling->lambd = lambd;

    context->SetBlockDim(usedCoreNum);

    // 7. 设置 TilingKey
    uint32_t dType = static_cast<uint32_t>(dataType);
    uint32_t isBf16Flag = isBf16 ? 1 : 0;
    ASCENDC_TPL_SEL_PARAM(context, dType, bufferMode, isBf16Flag);

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForHardShrink([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct HardShrinkCompileInfo {};

IMPL_OP_OPTILING(HardShrink)
    .Tiling(HardShrinkTilingFunc)
    .TilingParse<HardShrinkCompileInfo>(TilingParseForHardShrink);

} // namespace optiling
