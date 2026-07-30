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
 * \file fused_sgd_tiling_arch35.cpp
 * \brief A5 (Ascend950 / DAV_3510) RegBase host tiling。
 *        复用 FusedSgdTiling 的 Get 与 SetTilingData 逻辑，仅 UB 字节模型不同：
 *        RegBase 的中间计算全部在寄存器完成，不需要 MemBase 为 fp16/bf16 预留的 fp32 中间 buffer。
 */
#include "fused_sgd_tiling.h"
#include "register/op_impl_registry.h"
#include "log/log.h"
#include "tiling/platform/platform_ascendc.h"
#include "platform/platform_infos_def.h"

using namespace std;
namespace optiling {
constexpr uint32_t REGBASE_INPUT_PARAMS_IDX = 0;
constexpr uint32_t REGBASE_ONE_BLK_NUM = 16;
constexpr uint32_t REGBASE_ONE_BLK_NUM_FP32 = 8;
constexpr uint32_t REGBASE_BYTE_ONE_BLK = 32;
constexpr uint32_t REGBASE_BUFFER_NUM = 2;
constexpr uint32_t REGBASE_FP16_BF16_DTYPE_SIZE = 2;
constexpr uint32_t REGBASE_FP32_DTYPE_SIZE = 4;
constexpr uint32_t REGBASE_NUM_TWO = 2;
constexpr uint32_t REGBASE_NUM_THREE = 3;

// A5 RegBase 的 UB 字节模型。usedCoreNum_/tensorsPerCore_/alignSize/coreCalcMax_ 算法与
// CalculateOutputInfo() 相同，唯一差异是 coreOnesize：RegBase 无 fp32 中间预留，
// 单一公式 dtypeSize * 3(槽) * 2(收发) * BUFFER_NUM。fp32=48（与 MemBase 一致），
// fp16/bf16=24（MemBase 为 60），故 coreCalcMax_ 约增大 2.5×。
ge::graphStatus FusedSgdTiling::CalculateOutputInfoRegbase()
{
    usedCoreNum_ = tensorNum_ < static_cast<uint64_t>(coreNum_) ? tensorNum_ : static_cast<uint64_t>(coreNum_);
    tensorsPerCore_ = static_cast<uint32_t>((tensorNum_ + usedCoreNum_ - 1) / usedCoreNum_);

    dtypeSize_ = context_->GetDynamicInputDesc(REGBASE_INPUT_PARAMS_IDX, 0)->GetDataType() == ge::DT_FLOAT ?
                     REGBASE_FP32_DTYPE_SIZE :
                     REGBASE_FP16_BF16_DTYPE_SIZE;
    uint64_t tBuffersize = REGBASE_BUFFER_NUM * REGBASE_BYTE_ONE_BLK;
    uint64_t bufferSize = ubSize_ - tBuffersize;
    // VF 拆分实验：新增单块 fp32 临时 UB（单缓冲，coreCalcMax 个 fp32）缓存组间中间值，
    // 每元素额外预留 sizeof(float) 字节（不乘 BUFFER_NUM）。
    uint64_t coreOnesize = static_cast<uint64_t>(dtypeSize_) * REGBASE_NUM_THREE * REGBASE_NUM_TWO *
                               REGBASE_BUFFER_NUM +
                           REGBASE_FP32_DTYPE_SIZE;
    uint64_t alignSize = dtypeSize_ == REGBASE_FP32_DTYPE_SIZE ? REGBASE_ONE_BLK_NUM_FP32 : REGBASE_ONE_BLK_NUM;
    OP_LOGI(context_, "regbase bufferSize = %lu", bufferSize);
    OP_LOGI(context_, "regbase coreOnesize = %lu", coreOnesize);
    OP_LOGI(context_, "regbase alignSize = %lu", alignSize);
    coreCalcMax_ = bufferSize / coreOnesize / alignSize * alignSize;
    OP_LOGI(context_, "regbase coreCalcMax_ = %lu", coreCalcMax_);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus Tiling4FusedSgdRegbase(gert::TilingContext* context)
{
    OP_LOGD(context, "Tiling4FusedSgdRegbase");
    FusedSgdTiling tiling(context);
    OP_CHECK_IF(tiling.GetPlatformInfo() != ge::GRAPH_SUCCESS, OP_LOGE(context, "GetPlatformInfo error"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(tiling.GetAttrInfo() != ge::GRAPH_SUCCESS, OP_LOGE(context, "GetAttrInfo error"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(tiling.GetInputTensorInfo() != ge::GRAPH_SUCCESS, OP_LOGE(context, "GetInputTensorInfo error"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(tiling.CalculateOutputInfoRegbase() != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "CalculateOutputInfoRegbase error"), return ge::GRAPH_FAILED);

    FusedSgdTilingData* tilingData = context->GetTilingData<FusedSgdTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tilingData);
    OP_CHECK_IF(memset_s(tilingData, sizeof(FusedSgdTilingData), 0, sizeof(FusedSgdTilingData)) != EOK,
                OP_LOGE(context, "set tiling data error"), return ge::GRAPH_FAILED);
    tiling.SetTilingData(tilingData);
    OP_LOGD(context, "tiling data: %s", tiling.TilingDataToString().c_str());
    return ge::GRAPH_SUCCESS;
}
} // namespace optiling
