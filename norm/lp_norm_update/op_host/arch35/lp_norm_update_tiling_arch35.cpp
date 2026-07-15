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
 * \file lp_norm_update_tiling_arch35.cpp
 * \brief LpNormUpdate 算子 tiling 实现（arch35 架构）
 *
 * Host 侧 GetWorkspaceSize 完成：
 *   1. 读取输入 shape/dtype/属性
 *   2. 校验
 *   3. 计算 eps_eff（自适应）
 *   4. 设置 TilingKey（按 p 值分派恒等/Sqrt/Power）
 *   5. 多核切分
 *   6. UB 切分
 *   7. 获取 Power sharedTmpBuffer 大小（仅 TilingKey=2）
 *   8. 填充 TilingData
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "adv_api/math/power_tiling.h"
#include "graph/utils/type_utils.h"
#include "../../op_kernel/arch35/lp_norm_update_tiling_data.h"
#include "../../op_kernel/arch35/lp_norm_update_tiling_key.h"

#include <cmath>
#include <limits>

namespace optiling {

using Ops::Base::CeilDiv;
using Ops::Base::CeilAlign;
using Ops::Base::FloorDiv;
using Ops::Base::FloorAlign;
using Ops::Base::GetUbBlockSize;

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr size_t WORKSPACE_NUM = 1;
constexpr int64_t ELEM_ALIGN_FACTOR = 512;  // 多核切分元素对齐因子
constexpr int64_t ALIGN_256 = 256;          // UB 块对齐字节数
constexpr int64_t MIN_TILING_BITS = 32768;  // 4KB，单位 bits
constexpr int64_t UB_HEADROOM = 8192;       // 8KB UB 预留（TQue 队列管理开销）
constexpr int64_t FP16_TYPE_SIZE = 2;
constexpr int64_t FP32_TYPE_SIZE = 4;

static const gert::Shape g_vec_1_shape = {1};

static inline const gert::Shape EnsureNotScalar(const gert::Shape& in_shape) {
    if (in_shape.GetDimNum() == 0) {
        return g_vec_1_shape;
    }
    return in_shape;
}

// 获取平台信息
static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t* ubSize, int64_t* coreNum)
{
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    *coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(*coreNum == 0, OP_LOGE(context, "coreNum is 0"), return ge::GRAPH_FAILED);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, *ubSize);
    OP_CHECK_IF(*ubSize == 0, OP_LOGE(context, "ubSize is 0"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

// 获取属性和 shape 信息
static ge::graphStatus GetShapeAttrsInfo(gert::TilingContext* context,
                                          int64_t* totalNum,
                                          ge::DataType* dataType,
                                          float* p,
                                          float* epsilon)
{
    auto inputX = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputX);
    auto inputShapeX = EnsureNotScalar(inputX->GetStorageShape());
    *totalNum = inputShapeX.GetShapeSize();

    auto outY = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, outY);
    auto outShapeY = EnsureNotScalar(outY->GetStorageShape());
    OP_CHECK_IF(
        inputShapeX.GetShapeSize() != outShapeY.GetShapeSize(),
        OP_LOGE(context, "LpNormUpdate: input and output shape size mismatch: x=%ld, y=%ld",
                inputShapeX.GetShapeSize(), outShapeY.GetShapeSize()),
        return ge::GRAPH_FAILED);

    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    *dataType = inputDesc->GetDataType();

    // 获取属性 p 和 epsilon
    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    auto pPtr = attrs->GetAttrPointer<float>(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, pPtr);
    *p = *pPtr;
    auto epsilonPtr = attrs->GetAttrPointer<float>(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, epsilonPtr);
    *epsilon = *epsilonPtr;

    // 校验 p >= 0 或 ±inf（spec attributes[0].machine_constraint: lower_inclusive: 0，
    // ±inf 为 LpNorm 特殊值，由 CalcTilingKey 路由到恒等路径）
    OP_CHECK_IF(*p < 0.0f && !std::isinf(*p),
                OP_LOGE(context, "LpNormUpdate: p must be >= 0 or ±inf, got p=%f", *p),
                return ge::GRAPH_FAILED);
    // 校验 epsilon >= 0
    OP_CHECK_IF(*epsilon < 0.0f,
                OP_LOGE(context, "LpNormUpdate: epsilon must be >= 0, got epsilon=%f", *epsilon),
                return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

// 计算 eps_eff（自适应，承接 DESIGN.md §3.4 Step 3）
static float CalcEpsEff(ge::DataType dtype, float epsilon)
{
    if (dtype == ge::DT_FLOAT16) {
        if (epsilon <= 1e-7f) {
            // eps ≈ 0 → eps_eff = 0；否则 → eps_eff = 1e-7
            return (epsilon == 0.0f) ? 0.0f : 1e-7f;
        }
        return epsilon;
    }
    // FP32 / BF16(AICPU 侧处理)
    return epsilon;
}

// 判断 p 是否为 ±inf
static bool IsPosInf(float p)
{
    return std::isinf(p) && p > 0.0f;
}
static bool IsNegInf(float p)
{
    return std::isinf(p) && p < 0.0f;
}

// 设置 TilingKey（按 p 值分派计算路径）
static int32_t CalcTilingKey(float p, float* invP)
{
    if (IsPosInf(p) || IsNegInf(p) || p == 0.0f || p == 1.0f) {
        // p ∈ {0, 1, ±inf} → 恒等路径
        *invP = 0.0f;
        return 0;
    }
    if (p == 2.0f) {
        // p == 2 → Sqrt 快速路径
        *invP = 0.5f;
        return 1;
    }
    // 其他有限正 p → Power 路径
    *invP = 1.0f / p;
    return 2;
}

// workspace 声明
static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
{
    size_t* currentWorkspace = context->GetWorkspaceSizes(WORKSPACE_NUM);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = WS_SYS_SIZE;
    return ge::GRAPH_SUCCESS;
}

// tiling 分发入口
static ge::graphStatus LpNormUpdateTilingFunc(gert::TilingContext* context)
{
    OP_LOGI(context->GetNodeName(), "Enter LpNormUpdateTilingFunc");
    // 1、获取平台运行信息
    uint64_t ubSize;
    int64_t coreNum;
    OP_CHECK_IF(
        GetPlatformInfo(context, &ubSize, &coreNum) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetPlatformInfo error"), return ge::GRAPH_FAILED);

    // 2、获取 shape、属性信息
    int64_t totalNum;
    ge::DataType dataType;
    float pVal;
    float epsilonVal;
    OP_CHECK_IF(
        GetShapeAttrsInfo(context, &totalNum, &dataType, &pVal, &epsilonVal) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetShapeAttrsInfo error"), return ge::GRAPH_FAILED);

    // 3、获取 WorkspaceSize 信息
    OP_CHECK_IF(
        GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetWorkspaceSize error"), return ge::GRAPH_FAILED);

    // 4、设置 TilingData
    LpNormUpdateTilingData* tiling = context->GetTilingData<LpNormUpdateTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_IF(
        memset_s(tiling, sizeof(LpNormUpdateTilingData), 0, sizeof(LpNormUpdateTilingData)) != EOK,
        OP_LOGE(context, "set tiling data error"), return ge::GRAPH_FAILED);

    // 5、计算 eps_eff（自适应）
    float epsEff = CalcEpsEff(dataType, epsilonVal);

    // 6、设置 TilingKey（按 p 值分派计算路径）
    float invP = 0.0f;
    int32_t tilingKey = CalcTilingKey(pVal, &invP);

    // 空 Tensor 检查
    if (totalNum == 0) {
        context->SetBlockDim(1);
        ASCENDC_TPL_SEL_PARAM(context, static_cast<uint64_t>(tilingKey));
        OP_LOGD(context, "LpNormUpdate: empty tensor path | tilingKey=%d", tilingKey);
        return ge::GRAPH_SUCCESS;
    }

    // 7、多核切分（承接 DESIGN.md §3.4 Step 5）
    int64_t elemBytes = (dataType == ge::DT_FLOAT16) ? FP16_TYPE_SIZE : FP32_TYPE_SIZE;
    int64_t minDtypeBits = elemBytes * 8;

    // 每核至少 4KB 数据
    int64_t calcCoreNum = (totalNum * minDtypeBits + MIN_TILING_BITS - 1) / MIN_TILING_BITS;
    int64_t usedCoreNum = std::min(calcCoreNum, coreNum);
    if (usedCoreNum < 1) {
        usedCoreNum = 1;
    }

    // 每核基础元素数，对齐到 512
    int64_t blockFactor = CeilAlign(CeilDiv(totalNum, usedCoreNum), ELEM_ALIGN_FACTOR);
    // 实际使用的核数
    usedCoreNum = CeilDiv(totalNum, blockFactor);
    if (usedCoreNum < 1) {
        usedCoreNum = 1;
    }

    // 8、UB 切分（承接 DESIGN.md §3.4 Step 6）
    int64_t bufferNum = 1; // 单缓冲
    int64_t bufferDivisor;
    if (dataType == ge::DT_FLOAT16) {
        // FP16 升精度：bufferDivisor = bufferNum * 2 * elemBytes + K * sizeof(float)，K=3
        int64_t K = 3;
        bufferDivisor = bufferNum * 2 * elemBytes + K * FP32_TYPE_SIZE;
    } else {
        // FP32 原生：inputQueue + outputQueue = 2 份；TilingKey=1/2 额外 tBuf = 3 份
        int64_t bufferCount = (tilingKey == 0) ? 2 : 3;
        bufferDivisor = bufferNum * bufferCount * elemBytes;
    }

    // Power 路径 sharedTmpBuffer：通过 GetPowerTmpBufferFactorSize 获取精确的 per-element 开销和固定开销
    // Power 在 FP16/FP32 路径中均操作 float（FP16 先 Cast 到 float），故 typeSize=sizeof(float)=4
    constexpr uint32_t POWER_TYPE_SIZE = 4; // sizeof(float)
    int64_t powerExtraSize = 0;       // Power 固定开销（extraBuffer）
    int64_t powerPerElemDivisor = 0;  // Power per-element 开销（maxLiveNodeCount * typeSize）
    uint32_t powerTmpBufferSize = 0;
    uint32_t maxLiveNodeCount = 0;
    uint32_t extraBuffer = 0;
    if (tilingKey == 2) {
        // baseIsTensor=true, expIsTensor=false（标量指数）, typeIsInt=false, typeSize=4(float)
        AscendC::GetPowerTmpBufferFactorSize(true, false, false, POWER_TYPE_SIZE, maxLiveNodeCount, extraBuffer);
        powerExtraSize = static_cast<int64_t>(extraBuffer);
        powerPerElemDivisor = static_cast<int64_t>(maxLiveNodeCount) * static_cast<int64_t>(POWER_TYPE_SIZE);
    }

    // UB 公式：maxElemNum = (ubSize - powerExtraSize - UB_HEADROOM) / (bufferDivisor + powerPerElemDivisor)
    // bufferDivisor 编码已有 buffer 的 per-element 字节开销；
    // powerPerElemDivisor 编码 Power sharedTmpBuffer 的 per-element 字节开销；
    // UB_HEADROOM 预留 TQue 队列管理开销，防止 buffer 分配填满 UB 导致溢出
    int64_t totalDivisor = bufferDivisor + powerPerElemDivisor;
    int64_t maxElemNum = (static_cast<int64_t>(ubSize) - powerExtraSize - UB_HEADROOM) / totalDivisor;
    int64_t alignFactor = ALIGN_256 / elemBytes; // FP32=64, FP16=128
    int64_t ubFactor = FloorAlign(maxElemNum, alignFactor);

    OP_CHECK_IF(ubFactor <= 0,
                OP_LOGE(context, "LpNormUpdate: ubFactor=%ld invalid (ubSize=%lu, totalDivisor=%ld, powerExtraSize=%ld)",
                        ubFactor, ubSize, totalDivisor, powerExtraSize),
                return ge::GRAPH_FAILED);

    // Power 路径：计算精确 sharedTmpBuffer 大小 = maxLiveNodeCount * ubFactor * typeSize + extraBuffer
    if (tilingKey == 2) {
        powerTmpBufferSize = maxLiveNodeCount * static_cast<uint32_t>(ubFactor) * POWER_TYPE_SIZE + extraBuffer;
    }

    // 9、填充 TilingData
    tiling->totalNum = totalNum;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = ubFactor;
    tiling->epsEff = epsEff;
    tiling->invP = invP;
    tiling->powerTmpBufferSize = powerTmpBufferSize;

    context->SetBlockDim(usedCoreNum);

    // 10、设置 TilingKey
    ASCENDC_TPL_SEL_PARAM(context, static_cast<uint64_t>(tilingKey));

    OP_LOGD(context,
            "LpNormUpdate: tilingKey=%d | dtype=%s | p=%f, eps=%f, epsEff=%f, invP=%f | "
            "totalNum=%ld, blockFactor=%ld, ubFactor=%ld, usedCoreNum=%ld, "
            "bufferDivisor=%ld, totalDivisor=%ld, powerExtraSize=%ld, powerTmpBufferSize=%u",
            tilingKey,
            ge::TypeUtils::DataTypeToAscendString(dataType).GetString(),
            pVal, epsilonVal, epsEff, invP,
            totalNum, blockFactor, ubFactor, usedCoreNum,
            bufferDivisor, totalDivisor, powerExtraSize, powerTmpBufferSize);

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForLpNormUpdate([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct LpNormUpdateCompileInfo {};

IMPL_OP_OPTILING(LpNormUpdate)
    .Tiling(LpNormUpdateTilingFunc)
    .TilingParse<LpNormUpdateCompileInfo>(TilingParseForLpNormUpdate);

} // namespace optiling
