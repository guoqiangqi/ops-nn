/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file rms_norm_grad_regbase_small_n_trans_tiling.cpp
 * \brief RmsNormGrad 小 N 转置模板 tiling：dy/x 按 [A,R] 行主序搬入，VF 内转成 [R,A] 后 dx 与 dgamma 一遍算完。
 */

#include <algorithm>
#include <limits>

#include "op_common/log/log.h"
#include "op_common/op_host/util/platform_util.h"
#include "util/math_util.h"
#include "rms_norm_grad_tiling.h"

namespace optiling {
// Tiling阶段框架契约类失败(框架对象为空/平台信息异常/策略失败)统一上报EZ1008, 不再上报EZ9999内部码
static void ReportTilingStageError(const char* opName, const std::string& reason)
{
    const std::vector<const char*> msgKey = {"opName", "reason"};
    const std::vector<const char*> msgValue = {opName != nullptr ? opName : "RmsNormGrad", reason.c_str()};
    REPORT_PREDEFINED_ERR_MSG("EZ1008", msgKey, msgValue);
}

namespace {
constexpr int64_t CONST_ZERO = 0;
constexpr int64_t CONST_ONE = 1;
constexpr uint32_t TILING_KEY_SMALL_N_TRANS = 9200;
// R 最多占两个 UB block，转置地址表按 rTileBase 分块。
constexpr int64_t TRANS_R_MAX_BLOCKS = 2;
// 每核至少 8 个 FP32 向量长度的行，摊薄转置与跨核同步开销。
constexpr int64_t TRANS_MIN_VL_PER_CORE = 8;
constexpr uint64_t RETAINED_SIZE_1K = 1024;
// 每个核的部分和按一个 FP32 向量长度对齐写入 workspace。
constexpr int64_t WS_PARTIAL_ALIGN = 64;
// 16 位 dy/x 的 UB 预算（每 A 行，按 rAligned 个元素）：dy/x 行主序各双缓冲 2+2，转置结果 2+2，
// dx 转置结果 2，dx 行主序单缓冲 2；rstd 双缓冲 2*4 字节。
constexpr int64_t BYTES_PER_R_ELEMENT = 16;
constexpr int64_t BYTES_PER_A_ROW_FIX = 2 * sizeof(float);
} // namespace

int64_t RmsNormGradSmallNTransTiling::CalcMaxTileALen() const
{
    // IsCapable 阶段成员尚未赋值，这里按 blockSize 自行推导 R 对齐粒度。
    const int64_t rTileBase = static_cast<int64_t>(blockSize_) / static_cast<int64_t>(sizeof(uint16_t));
    if (rTileBase <= 0) {
        return 0;
    }
    int64_t rAligned = Ops::Base::CeilDiv(cols_, rTileBase) * rTileBase;
    // 固定开销：gamma、q/xhat 两个 [R,VL] FP32 缓冲、dgamma 累加 [R,VL]、部分和 [VL]。
    int64_t fixedBytes = rAligned * sizeof(float) + static_cast<int64_t>(vlFp32_) * rAligned * sizeof(float) * 3 +
                         static_cast<int64_t>(vlFp32_) * sizeof(float);
    int64_t bytesPerRow = rAligned * BYTES_PER_R_ELEMENT + BYTES_PER_A_ROW_FIX;
    int64_t maxTileALen = (static_cast<int64_t>(ubSize_) - RETAINED_SIZE_1K - fixedBytes) / bytesPerRow;
    // repeatTimes 为 uint8_t，超出部分由 kernel 外层循环处理。
    maxTileALen = std::min(maxTileALen, static_cast<int64_t>(std::numeric_limits<uint8_t>::max()) * rTileBase);
    return maxTileALen / rTileBase * rTileBase;
}

bool RmsNormGradSmallNTransTiling::IsCapable()
{
    // 仅 16 位 dy/x 走该模板；FP32 保持原模板。
    if (dyDtype_ != ge::DataType::DT_FLOAT16 && dyDtype_ != ge::DataType::DT_BF16) {
        return false;
    }
    // 合轴后（m, n）R 最多占两个 UB block，且每核行数满足向量化门槛。
    int64_t maxR = static_cast<int64_t>(blockSize_) / static_cast<int64_t>(sizeof(uint16_t));
    if (cols_ <= 0 || rows_ <= 0 || maxR <= 0 || cols_ > maxR * TRANS_R_MAX_BLOCKS) {
        return false;
    }
    if (aivCoreNum_ == 0 || vlFp32_ == 0 ||
        vlFp32_ > static_cast<uint32_t>(std::numeric_limits<int64_t>::max() / TRANS_MIN_VL_PER_CORE)) {
        return false;
    }
    int64_t minRowsPerCore = static_cast<int64_t>(vlFp32_) * TRANS_MIN_VL_PER_CORE;
    if (rows_ / static_cast<int64_t>(aivCoreNum_) < minRowsPerCore) {
        return false;
    }
    // UB 至少能放下一个 R block 的行，否则交给原模板。
    return CalcMaxTileALen() > 0;
}

ge::graphStatus RmsNormGradSmallNTransTiling::DoOpTiling()
{
    rTileBase_ = static_cast<int64_t>(blockSize_) / static_cast<int64_t>(sizeof(uint16_t));
    rAligned_ = Ops::Base::CeilDiv(cols_, rTileBase_) * rTileBase_;
    usedCoreNum_ = rows_ < static_cast<int64_t>(aivCoreNum_) ? rows_ : static_cast<int64_t>(aivCoreNum_);

    // 按核均分行（商余法），单核行数决定 tile 数。
    int64_t maxRowsPerCore = Ops::Base::CeilDiv(rows_, usedCoreNum_);
    int64_t maxTileALen = CalcMaxTileALen();

    // 单核行数不超上限时整核一个 tile，否则按上限切分。
    tileALen_ = std::min(maxRowsPerCore, maxTileALen);
    tileALen_ = Ops::Base::CeilDiv(tileALen_, rTileBase_) * rTileBase_;
    tileALen_ = std::min(tileALen_, maxTileALen);
    // 列间步长取奇数个 UB block：逐列访问 UB 时让各列落到不同 bank。
    if (tileALen_ > rTileBase_ && (tileALen_ / rTileBase_) % 2 == 0) {
        tileALen_ -= rTileBase_;
    }

    tilingData_.set_numRow(rows_);
    tilingData_.set_numCol(cols_);
    tilingData_.set_rAligned(rAligned_);
    tilingData_.set_rTileBase(rTileBase_);
    tilingData_.set_tileALen(tileALen_);
    tilingData_.set_usedCoreNum(static_cast<int32_t>(usedCoreNum_));
    tilingData_.set_avgFactor(cols_ == 0 ? 0.0f : 1.0f / static_cast<float>(cols_));
    OP_LOGI(context_->GetNodeName(),
            "SmallN trans tiling rows: %ld, cols: %ld, usedCoreNum: %ld, rAligned: %ld, tileALen: %ld.", rows_, cols_,
            usedCoreNum_, rAligned_, tileALen_);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus RmsNormGradSmallNTransTiling::DoLibApiTiling() { return ge::GRAPH_SUCCESS; }

uint64_t RmsNormGradSmallNTransTiling::GetTilingKey() const { return TILING_KEY_SMALL_N_TRANS; }

ge::graphStatus RmsNormGradSmallNTransTiling::GetWorkspaceSize()
{
    auto platformInfo = context_->GetPlatformInfo();
    OP_CHECK_IF(platformInfo == nullptr,
                ReportTilingStageError(context_->GetNodeName(),
                                       "GetWorkspaceSize: platform info is null; check the platform info query and the "
                                       "OPP/SoC installation"),
                return ge::GRAPH_FAILED);
    // 各核 dgamma 部分和 [usedCoreNum, VL] FP32，加上 SyncAll 所需的系统 workspace。
    int64_t userWorkspaceSize = usedCoreNum_ * WS_PARTIAL_ALIGN * sizeof(float);
    const uint64_t systemWorkspaceSize = static_cast<uint64_t>(
        platform_ascendc::PlatformAscendC(platformInfo).GetLibApiWorkSpaceSize());
    OP_CHECK_IF(static_cast<uint64_t>(userWorkspaceSize) > std::numeric_limits<size_t>::max() - systemWorkspaceSize,
                OP_LOGE(context_, "The SmallN trans workspace size overflows size_t."), return ge::GRAPH_FAILED);
    size_t* workspace = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, workspace);
    workspace[0] = systemWorkspaceSize + static_cast<uint64_t>(userWorkspaceSize);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus RmsNormGradSmallNTransTiling::PostTiling()
{
    context_->SetBlockDim(static_cast<uint32_t>(usedCoreNum_));
    // 批处理调度模式，所有核同时启动，保证 SyncAll 不会因核未启动而互等。
    context_->SetScheduleMode(1);
    tilingData_.SaveToBuffer(context_->GetRawTilingData()->GetData(), context_->GetRawTilingData()->GetCapacity());
    context_->GetRawTilingData()->SetDataSize(tilingData_.GetDataSize());
    return ge::GRAPH_SUCCESS;
}

REGISTER_TILING_TEMPLATE("RmsNormGrad", RmsNormGradSmallNTransTiling, 50);

} // namespace optiling
