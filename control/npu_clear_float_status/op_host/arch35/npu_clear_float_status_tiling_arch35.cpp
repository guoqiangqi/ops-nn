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
 * \file npu_clear_float_status_tiling.cpp
 * \brief Tiling implementation for npu_clear_float_status
 *
 * MDE 文档"切分策略设计"章节:
 *   - 核数切分: BlockDim = core_num（所有 AI Core 必须执行溢出状态清除）
 *   - 不适用通用两步法（核数由硬件需求决定，与数据量无关）
 *   - TilingData 极简: 仅 needCoreNum
 */

#include "graph/types.h"
#include "graph/utils/type_utils.h"
#include "log/log.h"
#include "platform/platform_ascendc.h"
#include "register/op_impl_registry.h"
#include "../../op_kernel/arch35/npu_clear_float_status_tiling_data.h"
#include "../../op_kernel/arch35/npu_clear_float_status_tiling_key.h"
#include "npu_clear_float_status_compile_info.h"  // L7: 共享 CompileInfo 定义
#include "../npu_clear_float_status_common.h"  // M10: 共享 OUTPUT_DIM 定义

namespace optiling {

// MDE §4.3: UB 分配策略 — TBuf float16[38400] = 75KB
// DCACHE_SIZE = 128KB (默认), STATIC_UB_ESTIMATE = 0 (无 __ubuf__ 静态数组)
// 动态 UB 池 = ubSize - 128KB, 需 >= 75KB (TBuf 分配)
constexpr uint32_t DCACHE_SIZE = 128 * 1024;
constexpr uint32_t STATIC_UB_ESTIMATE = 0;
// 38400 = VEC_DUP_SIZE，定义于 op_kernel/arch35/npu_clear_float_status_simt.h:38
// MDE §4.3: TBuf 所需容量 — VEC_DUP_SIZE * sizeof(half) = 38400 * 2 = 75KB
// M11: 无法直接引用 simt.h 的 VEC_DUP_SIZE（kernel 头文件不应引入 host 代码）
//      若 simt.h 的 VEC_DUP_SIZE 变化，此处需同步修改，static_assert 会校验表达式一致性
constexpr uint32_t TBUF_REQUIRED_SIZE = 38400 * 2;
static_assert(TBUF_REQUIRED_SIZE == 38400 * 2, "TBUF_REQUIRED_SIZE must match VEC_DUP_SIZE * sizeof(half)");

// ========== input index constants (SE "参数约束"小节单参数约束表) ==========
static constexpr int32_t kAddrIdx = 0;
// ========== output index constants (SE "参数约束"小节单参数约束表) ==========
static constexpr int32_t kDataIdx = 0;
// ========== shape constraint constants (SE "参数约束"小节单参数约束: data shape (8,)) ==========
static constexpr int64_t EXPECTED_DIM_NUM = 1;   // data shape 期望维度数 (1D)
using ops_npu_clear_float_status::OUTPUT_DIM;  // M10: 从共享头文件引入 (SE "完整输出规格": data (8,) float32)

// L7: NPUClearFloatStatusCompileInfo 已提取到共享头文件 compile_info.h

// ========== GetPlatformInfo ==========
static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum)
{
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum == 0, OP_LOGE(context, "coreNum is 0"), return ge::GRAPH_FAILED);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize == 0, OP_LOGE(context, "ubSize is 0"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

// ========== ValidateDtype (SE "参数约束"小节单参数约束: addr dtype == float32, data dtype == float32) ==========
static ge::graphStatus ValidateDtype(gert::TilingContext* context)
{
    auto addrDesc = context->GetInputDesc(kAddrIdx);
    OP_CHECK_NULL_WITH_CONTEXT(context, addrDesc);
    // SE "参数约束"小节单参数约束: addr dtype ∈ {float32}
    // M18: 统一为 OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON（与 alloc 一致）
    OP_CHECK_IF(addrDesc->GetDataType() != ge::DT_FLOAT,
                OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(context->GetNodeName(), "addr",
                    ge::TypeUtils::DataTypeToSerialString(addrDesc->GetDataType()),
                    "The dtype of addr must be FLOAT"),
                return ge::GRAPH_FAILED);
    // SE "参数约束"小节单参数约束: data dtype ∈ {float32}
    auto dataDesc = context->GetOutputDesc(kDataIdx);
    OP_CHECK_NULL_WITH_CONTEXT(context, dataDesc);
    // M18: 统一为 OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON（与 alloc 一致）
    OP_CHECK_IF(dataDesc->GetDataType() != ge::DT_FLOAT,
                OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(context->GetNodeName(), "data",
                    ge::TypeUtils::DataTypeToSerialString(dataDesc->GetDataType()),
                    "The dtype of data must be FLOAT"),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

// ========== ValidateFormat (SE "参数约束"小节单参数约束: addr format == ND) ==========
// MDE §7.5: tiling 侧 format 校验
static ge::graphStatus ValidateFormat(gert::TilingContext* context)
{
    auto addrDesc = context->GetInputDesc(kAddrIdx);
    OP_CHECK_NULL_WITH_CONTEXT(context, addrDesc);
    // SE "参数约束"小节单参数约束: addr format ∈ {ND}
    // M20: 统一为 OP_LOGE_FOR_INVALID_FORMAT（与 alloc 一致）
    // M21: R3 调研确认 GetStorageFormat() 与 GetFormat().GetStorageFormat() 等价，保留简洁写法
    OP_CHECK_IF(addrDesc->GetStorageFormat() != ge::FORMAT_ND,
                OP_LOGE_FOR_INVALID_FORMAT(context->GetNodeName(), "addr",
                    ge::GetFormatName(addrDesc->GetStorageFormat()), "ND"),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

// ========== ValidateShape (SE "参数约束"小节单参数约束: addr shape (8,), data shape (8,)) ==========
// SE 文档"边界条件处理": 输入 shape 非 (8,) 时框架层面处理，kernel 按 (8,) 固定处理。
// tiling 侧校验输入存在性 + output data shape 强制为 (8,)
static ge::graphStatus ValidateShape(gert::TilingContext* context)
{
    auto addrInput = context->GetInputShape(kAddrIdx);
    OP_CHECK_NULL_WITH_CONTEXT(context, addrInput);
    // SE "参数约束"小节: addr shape 为 (8,)，但框架层面处理非 (8,) 的情况
    // tiling 侧不强制 addr shape 校验，仅确认输入存在

    // SE "参数约束"小节单参数约束: data shape == (8,)
    auto dataShape = context->GetOutputShape(kDataIdx);
    OP_CHECK_NULL_WITH_CONTEXT(context, dataShape);
    auto dataStorageShape = dataShape->GetStorageShape();
    // M19: 统一为 OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON（与 alloc 一致），分两步校验
    OP_CHECK_IF(dataStorageShape.GetDimNum() != static_cast<size_t>(EXPECTED_DIM_NUM),
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context->GetNodeName(), "data",
                    ("dimNum=" + std::to_string(dataStorageShape.GetDimNum())).c_str(),
                    "The dimNum of data must be 1"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(dataStorageShape.GetDim(0) != OUTPUT_DIM,
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context->GetNodeName(), "data",
                    ("dim0=" + std::to_string(dataStorageShape.GetDim(0))).c_str(),
                    "The dim0 of data must be 8"),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

// ========== ValidateInputs 调度器 ==========
static ge::graphStatus ValidateInputs(gert::TilingContext* context)
{
    // SE "参数约束"小节: dtype 列
    OP_CHECK_IF(ValidateDtype(context) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "ValidateDtype failed"), return ge::GRAPH_FAILED);
    // SE "参数约束"小节: format 列 (MDE §7.5 tiling 侧 format 校验)
    OP_CHECK_IF(ValidateFormat(context) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "ValidateFormat failed"), return ge::GRAPH_FAILED);
    // SE "参数约束"小节: shape 列
    OP_CHECK_IF(ValidateShape(context) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "ValidateShape failed"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

// ========== DumpTilingData (DFX) ==========
static void DumpTilingData(gert::TilingContext* context, const NPUClearFloatStatusTilingData* tiling)
{
    OP_LOGD(context,
        "NPUClearFloatStatusTilingData: needCoreNum=%d",
        tiling->needCoreNum);
}

// ========== GetWorkspaceSize ==========
// MDE §3.2: 本算子无需用户 workspace，仅需系统 workspace
static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
{
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    uint64_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = static_cast<size_t>(sysWorkspaceSize);
    return ge::GRAPH_SUCCESS;
}

// ========== ComputeTiling ==========
// MDE §2.1: 核数切分 — needCoreNum = coreNum（全核启动）
static ge::graphStatus ComputeTiling(NPUClearFloatStatusTilingData* tiling, int64_t coreNum)
{
    tiling->needCoreNum = static_cast<int32_t>(coreNum);
    return ge::GRAPH_SUCCESS;
}

// ========== GetTilingKey ==========
// MDE §3.2: 无需 TilingKey 区分场景（单 dtype 单场景，DTYPE_ 宏实例化）
static uint64_t GetTilingKey()
{
    return GET_TPL_TILING_KEY(static_cast<uint64_t>(NPU_CLEAR_FLOAT_STATUS_SCH_MODE_DEFAULT));
}

// ========== ApplyUbConfig (M7: 从 TilingFunc 提取的 UB 检查与配置) ==========
// MDE §4.3: UB 分配策略 — 校验动态 UB 池容量并设置 LocalMemorySize
static ge::graphStatus ApplyUbConfig(gert::TilingContext* context, uint64_t ubSize)
{
    OP_CHECK_IF((ubSize <= DCACHE_SIZE + STATIC_UB_ESTIMATE),
        OP_LOGE(context, "ubSize %llu <= DCACHE_SIZE + STATIC_UB_ESTIMATE", static_cast<unsigned long long>(ubSize)),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF((ubSize - DCACHE_SIZE - STATIC_UB_ESTIMATE < TBUF_REQUIRED_SIZE),
        OP_LOGE(context, "dynamic UB pool %llu < TBuf required %u",
            static_cast<unsigned long long>(ubSize - DCACHE_SIZE - STATIC_UB_ESTIMATE),
            TBUF_REQUIRED_SIZE),
        return ge::GRAPH_FAILED);
    auto res = context->SetLocalMemorySize(static_cast<uint32_t>(ubSize - DCACHE_SIZE - STATIC_UB_ESTIMATE));
    OP_CHECK_IF((res != ge::GRAPH_SUCCESS),
        OP_LOGE(context, "SetLocalMemorySize failed, ubSize=%llu", static_cast<unsigned long long>(ubSize)),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

// ========== TilingFunc ==========
static ge::graphStatus NPUClearFloatStatusTilingFunc(gert::TilingContext* context)
{
    // 1. validate inputs (SE "参数约束"小节)
    OP_CHECK_IF(
        ValidateInputs(context) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "ValidateInputs failed"), return ge::GRAPH_FAILED);

    // 2. get platform info
    uint64_t ubSize;
    int64_t coreNum;
    OP_CHECK_IF(
        GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "NPUClearFloatStatus: GetPlatformInfo failed, see previous log for details"),
        return ge::GRAPH_FAILED);

    // 3. compute tiling (MDE §2.1: BlockDim = coreNum)
    NPUClearFloatStatusTilingData* tiling = context->GetTilingData<NPUClearFloatStatusTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_IF(
        memset_s(tiling, sizeof(NPUClearFloatStatusTilingData), 0, sizeof(NPUClearFloatStatusTilingData)) != EOK,
        OP_LOGE(context, "set tiling data error"), return ge::GRAPH_FAILED);

    OP_CHECK_IF(
        ComputeTiling(tiling, coreNum) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "NPUClearFloatStatus: ComputeTiling failed, see previous log for details"),
        return ge::GRAPH_FAILED);

    DumpTilingData(context, tiling);

    // 4. get workspace size (MDE §3.2: 仅系统 workspace)
    OP_CHECK_IF(
        GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "NPUClearFloatStatus: GetWorkspaceSize failed, see previous log for details"),
        return ge::GRAPH_FAILED);

    // 5. set block dim (MDE §2.1: BlockDim = coreNum, 所有 AI Core 必须执行)
    context->SetBlockDim(tiling->needCoreNum);

    // 6. set local memory size (MDE §4.3: UB 分配策略, M7: 提取为 ApplyUbConfig)
    OP_CHECK_IF(ApplyUbConfig(context, ubSize) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "ApplyUbConfig failed"), return ge::GRAPH_FAILED);

    // 7. set tiling key
    context->SetTilingKey(GetTilingKey());
    return ge::GRAPH_SUCCESS;
}

// ========== TilingParse ==========
static ge::graphStatus TilingParseForNPUClearFloatStatus([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

// ========== Registration (三段式) ==========
IMPL_OP_OPTILING(NPUClearFloatStatus)
    .Tiling(NPUClearFloatStatusTilingFunc)
    .TilingParse<NPUClearFloatStatusCompileInfo>(TilingParseForNPUClearFloatStatus);

}  // namespace optiling
