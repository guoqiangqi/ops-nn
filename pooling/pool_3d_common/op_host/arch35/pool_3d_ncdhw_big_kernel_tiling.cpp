/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file pool_3d_ncdhw_big_kernel_tiling.cpp
 * \brief
 */

#include "exe_graph/runtime/shape.h"
#include "pool_tiling_templates_registry.h"
#include "error_util.h"
#include "platform/platform_info.h"
#include "pool_3d_ncdhw_big_kernel_tiling.h"
#include "op_common/op_host/util/platform_util.h"
#include "util/math_util.h"

using namespace AscendC;
using namespace ge;

namespace optiling {

static constexpr uint64_t POOL_3D_TILING_KEY_BIG_KERNEL_NCHW = 511110;
static constexpr int64_t OUT_BUFFER_LEN = 1024;
static constexpr int64_t NUM256 = 256;
static constexpr int64_t BUFFER_NUM = 2;
static constexpr int64_t TREE = 3;
static constexpr int64_t TWO = 2;
static constexpr int64_t FOUR = 4;
static constexpr int64_t ONE = 1;
bool Pool3DNcdhwBigKernelTiling::IsCapable()
{
    if (inputData_.inputFormat != ge::Format::FORMAT_NCDHW) {
        return false;
    }
    // ksize==stride(无重叠精确切块)且无 pad、dilation==1 的情况:
    // 逐点整窗/滑窗/批处理都不占优(窗口互不重叠, 大核逐点 DMA 微小化是反模式),
    // 让位给 SIMT(优先级19, A5 厂商 SPMD per-output 模板, 每元素恰读一次)。
    // 若真机基准表明大核更优, 删除本分支即可(可逆)。
    const int64_t kD = inputData_.kernelSize[D_DIM];
    const int64_t kH = inputData_.kernelSize[H_DIM];
    const int64_t kW = inputData_.kernelSize[W_DIM];
    const bool strideEqualsKernel =
        (inputData_.stride[D_DIM] == kD && inputData_.stride[H_DIM] == kH && inputData_.stride[W_DIM] == kW);
    const bool noPadding = inputData_.pad[FRONT_PAD_INDEX] == 0 && inputData_.pad[BACKEND_PAD_INDEX] == 0 &&
                           inputData_.pad[TOP_PAD_INDEX] == 0 && inputData_.pad[BOTTOM_PAD_INDEX] == 0 &&
                           inputData_.pad[LEFT_PAD_INDEX] == 0 && inputData_.pad[RIGHT_PAD_INDEX] == 0;
    const bool noDilation = inputData_.dilation[D_DIM] == 1 && inputData_.dilation[H_DIM] == 1 &&
                            inputData_.dilation[W_DIM] == 1;
    if (strideEqualsKernel && noPadding && noDilation) {
        return false;
    }
    if (inputData_.batches * inputData_.outShape[D_DIM] * inputData_.outShape[H_DIM] * inputData_.outShape[W_DIM] <
        static_cast<int64_t>(coreNum_ * TWO)) {
        return true;
    }
    if (inputData_.kernelSize[D_DIM] * inputData_.kernelSize[H_DIM] * inputData_.kernelSize[W_DIM] *
            inputData_.dtypeSize <
        NUM256) {
        return false;
    }
    return true;
}

void Pool3DNcdhwBigKernelTiling::DoUBTiling()
{
    totalIdx_ = inputData_.batches * inputData_.outShape[D_DIM] * inputData_.outShape[H_DIM] *
                inputData_.outShape[W_DIM];
    // coreNum已在tiling_base中校验过非0
    blockFactor_ = totalIdx_ / static_cast<int64_t>(coreNum_);
    blockTail_ = totalIdx_ % static_cast<int64_t>(coreNum_);
    if (blockFactor_ == 0) {
        coreNums_ = totalIdx_;
    } else {
        coreNums_ = static_cast<int64_t>(coreNum_);
    }
    isSigOut_ = (inputData_.outShape[D_DIM] == 1 && inputData_.outShape[H_DIM] == 1 &&
                 inputData_.outShape[W_DIM] == 1) ?
                    1 :
                    0;

    int64_t ubAvailable = static_cast<int64_t>(ubSize_) - static_cast<int64_t>(inputData_.dtypeSize) * OUT_BUFFER_LEN;
    int64_t ubBlockSize = Ops::Base::GetUbBlockSize(context_);
    maxCount_ = ubAvailable / BUFFER_NUM - NUM256;
    int64_t divisor = ONE;
    if (inputData_.dtypeSize == TWO) {
        divisor = TREE;
    }
    maxCount_ = Ops::Base::FloorAlign(maxCount_ / divisor, ubBlockSize) / inputData_.dtypeSize;
    // W 维滑动窗口优化(相邻输出窗口重叠时复用已加载列求和):
    // 仅当 dilation==1、1 <= sW < kW(部分重叠)、滑缓冲不超 UB 预算时启用。
    // sW==kW 由批处理路径接管(enableWBatch), sW>kW 无重叠收益且会回落旧路径。
    enableWSlide_ = 0;
    if (inputData_.dilation[D_DIM] == ONE && inputData_.dilation[H_DIM] == ONE && inputData_.dilation[W_DIM] == ONE) {
        const int64_t kD = inputData_.kernelSize[D_DIM];
        const int64_t kH = inputData_.kernelSize[H_DIM];
        const int64_t kW = inputData_.kernelSize[W_DIM];
        const int64_t sW = inputData_.stride[W_DIM];
        const int64_t colMax = kD * kH;
        if (kW > ONE && sW >= ONE && sW < kW) {
            // 滑动模式下的缓冲开销: 输入列缓冲(2*colMax*T) + 输出(OUT*T) + 循环缓冲(NUM256) +
            // cast(colMax*4, fp16/bf16) + 列Sum环形缓冲(kW*4) + 滑动累计(4)
            const int64_t used = BUFFER_NUM * colMax * inputData_.dtypeSize + OUT_BUFFER_LEN * inputData_.dtypeSize +
                                 NUM256 + (inputData_.dtypeSize == TWO ? colMax * FOUR : 0) + kW * FOUR + FOUR;
            if (used + NUM256 <= static_cast<int64_t>(ubSize_)) {
                enableWSlide_ = 1;
            }
        }
    }
    // W 维批处理优化(kernelSize==stride, 无重叠精确切块场景):
    // 相邻输出的 W 窗口在输入中紧邻连续, 每批 B 个输出共享一次行段连续加载,
    // 收益在摊薄每输出的 strided DMA/队列/写回固定开销。仅当窗口正好连续切块
    // (sW==kW, dilation==1)且 W 内部区非空、缓冲预算足够时启用。
    enableWBatch_ = 0;
    wBatchB_ = 0;
    if (inputData_.dilation[D_DIM] == ONE && inputData_.dilation[H_DIM] == ONE && inputData_.dilation[W_DIM] == ONE &&
        inputData_.stride[W_DIM] == inputData_.kernelSize[W_DIM]) {
        const int64_t kD = inputData_.kernelSize[D_DIM];
        const int64_t kH = inputData_.kernelSize[H_DIM];
        const int64_t kW = inputData_.kernelSize[W_DIM];
        const int64_t wIn = inputData_.inputShape[W_DIM];
        const int64_t wOut = inputData_.outShape[W_DIM];
        const int64_t lPad = inputData_.pad[LEFT_PAD_INDEX];
        if (kW > ONE && kD >= ONE && kH >= ONE) {
            // W 内部输出区间: 窗口 [w*kW - lPad, w*kW - lPad + kW) 完整落在输入内
            const int64_t lo = (lPad + kW - ONE) / kW;  // ceil(lPad/kW)
            int64_t hi = (wIn - kW + lPad) / kW + ONE;  // 独占上界
            if (hi > wOut) {
                hi = wOut;
            }
            if (hi > lo) {
                // 批缓冲按最大段 Lp = ceil32(B*kW) 分配:
                // acc(float) + rolling(float) + seg(T) + cast(float, fp16/bf16)
                const int64_t wTypeCost = FOUR + FOUR + inputData_.dtypeSize +
                                          (inputData_.dtypeSize == TWO ? FOUR : 0) + FOUR +
                                          (inputData_.dtypeSize == TWO ? inputData_.dtypeSize : 0);
                const int64_t avail =
                    static_cast<int64_t>(ubSize_) - OUT_BUFFER_LEN * inputData_.dtypeSize - NUM256 - NUM256;
                int64_t maxB = avail / (kW * wTypeCost);
                maxB += 32 / kW;  // 允许一个 ceil32 对齐的余量, 之后取整为安全值
                int64_t batch = (maxB < (hi - lo)) ? maxB : (hi - lo);
                if (batch >= TWO) {
                    const int64_t lpadAlign = ((batch * kW + 31) / 32) * 32;
                    const int64_t used = lpadAlign * wTypeCost + OUT_BUFFER_LEN * inputData_.dtypeSize + NUM256;
                    if (used + NUM256 <= static_cast<int64_t>(ubSize_)) {
                        enableWBatch_ = 1;
                        wBatchB_ = batch;
                    }
                }
            }
        }
    }
}

ge::graphStatus Pool3DNcdhwBigKernelTiling::DoOpTiling()
{
    DoUBTiling();
    SetTilingData();
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus Pool3DNcdhwBigKernelTiling::DoLibApiTiling() { return ge::GRAPH_SUCCESS; }

uint64_t Pool3DNcdhwBigKernelTiling::GetTilingKey() const { return POOL_3D_TILING_KEY_BIG_KERNEL_NCHW; }

ge::graphStatus Pool3DNcdhwBigKernelTiling::GetWorkspaceSize()
{
    uint32_t sysWorkspace = WS_SYS_SIZE;
    size_t* currentWorkspace = context_->GetWorkspaceSizes(1);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, currentWorkspace);
    currentWorkspace[0] = sysWorkspace;

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus Pool3DNcdhwBigKernelTiling::PostTiling()
{
    context_->SetBlockDim(coreNums_);
    tiling.SaveToBuffer(context_->GetRawTilingData()->GetData(), context_->GetRawTilingData()->GetCapacity());
    context_->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    return ge::GRAPH_SUCCESS;
}

void Pool3DNcdhwBigKernelTiling::SetTilingData()
{
    tiling.set_dInDim(inputData_.inputShape[D_DIM]);
    tiling.set_hInDim(inputData_.inputShape[H_DIM]);
    tiling.set_wInDim(inputData_.inputShape[W_DIM]);
    tiling.set_dOutDim(inputData_.outShape[D_DIM]);
    tiling.set_hOutDim(inputData_.outShape[H_DIM]);
    tiling.set_wOutDim(inputData_.outShape[W_DIM]);
    tiling.set_kD(inputData_.kernelSize[D_DIM]);
    tiling.set_kH(inputData_.kernelSize[H_DIM]);
    tiling.set_kW(inputData_.kernelSize[W_DIM]);
    tiling.set_sD(inputData_.stride[D_DIM]);
    tiling.set_sH(inputData_.stride[H_DIM]);
    tiling.set_sW(inputData_.stride[W_DIM]);
    tiling.set_dD(inputData_.dilation[D_DIM]);
    tiling.set_dH(inputData_.dilation[H_DIM]);
    tiling.set_dW(inputData_.dilation[W_DIM]);
    tiling.set_fPad(inputData_.pad[FRONT_PAD_INDEX]);
    tiling.set_bkPad(inputData_.pad[BACKEND_PAD_INDEX]);
    tiling.set_tPad(inputData_.pad[TOP_PAD_INDEX]);
    tiling.set_bPad(inputData_.pad[BOTTOM_PAD_INDEX]);
    tiling.set_lPad(inputData_.pad[LEFT_PAD_INDEX]);
    tiling.set_rPad(inputData_.pad[RIGHT_PAD_INDEX]);
    tiling.set_divisorOverride(inputData_.divisorOverride);
    tiling.set_countIncludePad(int64_t(inputData_.countIncludePad));
    tiling.set_blockFactor(blockFactor_);
    tiling.set_blockTail(blockTail_);
    tiling.set_totalIdx(totalIdx_);
    tiling.set_coreNums(coreNums_);
    tiling.set_maxCount(maxCount_);
    tiling.set_isSigOut(isSigOut_);
    tiling.set_enableWSlide(enableWSlide_);
    tiling.set_enableWBatch(enableWBatch_);
    tiling.set_wBatchB(wBatchB_);
}

void Pool3DNcdhwBigKernelTiling::DumpTilingInfo()
{
    std::string str;
    str += " dInDim:" + std::to_string(tiling.get_dInDim());
    str += " hInDim:" + std::to_string(tiling.get_hInDim());
    str += " wInDim:" + std::to_string(tiling.get_wInDim());
    str += " dOutDim:" + std::to_string(tiling.get_dOutDim());
    str += " hOutDim:" + std::to_string(tiling.get_hOutDim());
    str += " wOutDim:" + std::to_string(tiling.get_wOutDim());
    str += " kD:" + std::to_string(tiling.get_kD());
    str += " kH:" + std::to_string(tiling.get_kH());
    str += " kW:" + std::to_string(tiling.get_kW());
    str += " sD:" + std::to_string(tiling.get_sD());
    str += " sH:" + std::to_string(tiling.get_sH());
    str += " sW:" + std::to_string(tiling.get_sW());
    str += " dD:" + std::to_string(tiling.get_dD());
    str += " dH:" + std::to_string(tiling.get_dH());
    str += " dW:" + std::to_string(tiling.get_dW());
    str += " fPad:" + std::to_string(tiling.get_fPad());
    str += " bkPad:" + std::to_string(tiling.get_bkPad());
    str += " tPad:" + std::to_string(tiling.get_tPad());
    str += " bPad:" + std::to_string(tiling.get_bPad());
    str += " lPad:" + std::to_string(tiling.get_lPad());
    str += " rPad:" + std::to_string(tiling.get_rPad());
    str += " divisorOverride:" + std::to_string(tiling.get_divisorOverride());
    str += " countIncludePad:" + std::to_string(tiling.get_countIncludePad());
    str += " blockFactor:" + std::to_string(tiling.get_blockFactor());
    str += " blockTail:" + std::to_string(tiling.get_blockTail());
    str += " totalIdx:" + std::to_string(tiling.get_totalIdx());
    str += " coreNums:" + std::to_string(tiling.get_coreNums());
    str += " maxCount:" + std::to_string(tiling.get_maxCount());
    str += " isSigOut:" + std::to_string(tiling.get_isSigOut());
    str += " enableWSlide:" + std::to_string(tiling.get_enableWSlide());
    str += " enableWBatch:" + std::to_string(tiling.get_enableWBatch());
    str += " wBatchB:" + std::to_string(tiling.get_wBatchB());
    OP_LOGI(context_, "%s", str.c_str());
}

//////////////////////////////// AvgPool3DNcdhwBigKernelTiling /////////////////////////////////
ge::graphStatus AvgPool3DNcdhwBigKernelTiling::GetPlatformInfo()
{
    return GetAvgPool3DPlatformInfo(context_, ubSize_, coreNum_);
}

ge::graphStatus AvgPool3DNcdhwBigKernelTiling::GetShapeAttrsInfo()
{
    return GetAvgPool3DShapeAttrsInfo(context_, inputData_);
}

REGISTER_POOL_TILING_TEMPLATE("AvgPool3D", AvgPool3DNcdhwBigKernelTiling, 15);

//////////////////////////////// MaxPool3DNcdhwBigKernelTiling /////////////////////////////////
ge::graphStatus MaxPool3DNcdhwBigKernelTiling::GetPlatformInfo()
{
    return GetMaxPool3DPlatformInfo(context_, ubSize_, coreNum_);
}

ge::graphStatus MaxPool3DNcdhwBigKernelTiling::GetShapeAttrsInfo()
{
    return GetMaxPool3DShapeAttrsInfo(context_, inputData_);
}

REGISTER_OPS_POOL_TILING_TEMPLATE(MaxPool3D, MaxPool3DNcdhwBigKernelTiling, 15);
} // namespace optiling