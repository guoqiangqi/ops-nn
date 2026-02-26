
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
 * \file max_pool3d_grad_with_argmax_simd_tiling.cpp
 * \brief
 */
#include "platform/platform_info.h"
#include "tiling_base/tiling_templates_registry.h"
#include "max_pool3d_grad_tiling.h"
#include "max_pool3d_grad_big_kernel_tiling.h"

using namespace std;
static const gert::Shape g_vec_1_shape = {1};

namespace optiling {

//检查是否为标量
static const gert::Shape &EnsureNotScalar(const gert::Shape &inShape) {
  if (inShape.IsScalar()) {
    return g_vec_1_shape;
  }
  return inShape;
}
static constexpr int64_t MAX_POOL3D_GRAD_BIG_KERNEL_FORMAT_NCDHW = 611110;
static constexpr int64_t FLOAT16_SIZE = 2;
static constexpr int64_t FLOAT32_SIZE = 4;
static constexpr int64_t INT32_SIZE = 4;
static constexpr int64_t INT64_SIZE = 8;
static constexpr int64_t UB_RESVERVED_SIZE = 2048;
static constexpr int64_t T3_INT64 = 10;
static constexpr int64_t DOUBLE_BUFFER = 2;
static constexpr int64_t THRESHOLD= 2;


// max、grad的维度信息是不是还需要获取
bool MaxPool3DGradNCDHWBigKernelTiling::IsCapable()
{
    int64_t inDHW = inputData.nX * inputData.cX * inputData.dX * inputData.hX * inputData.wX;
    int64_t ubAvailable = static_cast<int64_t>(ubSize) - static_cast<int64_t>(inputData_.dtypeSize) * OUT_BUFFER_LEN * 3;
    if (inputData.inputFormat != ge::Format::FORMAT_NCDHW)
    {
        return false;
    }
    if (inDHW < 4096 || inDHW > ubAvailable / 2) {  // 4k < inDHW < ubAvailable / 2时才进入模板
        return false;
    }
    return true;
}

void MaxPool3DGradNCDHWBigKernelTiling::DoUBTiling()
{
    // 可以先按照max分核试试
    totalIdx_ = inputData.nMax * inputData.cMax * inputData.dMax * inputData.hMax * inputData.wMax;
    // totalIdx_ = inputData.batches * inputData.outShape[D_DIM] * inputData.outShape[H_DIM] * inputData.outShape[W_DIM];
    blockFactor_ = totalIdx_ / coreNum;
    blockTail_ = totalIdx_ % coreNum;
    coreNums_ = blockFactor_ == 0 ? totalIdx_ : static_cast<int64_t>(coreNum_); // 根据totalIdx_设置核数

    int64_t ubAvailable = static_cast<int64_t>(ubSize) - static_cast<int64_t>(inputData_.dtypeSize) * OUT_BUFFER_LEN * 3;   // max、grad、indices预留，这里的数据类型还需要确定一下
    int64_t ubBlockSize = platform::GetUbBlockSize(context_);
    maxCount_ = ubAvailable / BUFFER_NUM;   // 输入暂时没开double_buffer，除2是因为给输出预留相同的空间
    maxCount_ = ops::FloorAlign(maxCount_, ubBlockSize) / inputData_.dtypeSize;     // 向下取整


    isSigOut_ = (inputData.dMax == 1 && inputData.hMax == 1 && inputData.wMax == 1) ? 1 : 0;
    // isSigOut_ = (inputData.outShape[D_DIM] == 1 && inputData.outShape[H_DIM] == 1 && inputData.outShape[W_DIM] == 1) ? 1 : 0;
}

void MaxPool3DGradNCDHWBigKernelTiling::SetTilingData()
{
    tilingData_
}

ge::graphStatus MaxPool3DGradNCDHWBigKernelTiling::DoOpTiling()
{
    return base->DoOpTiling(context_);
}

ge::graphStatus MaxPool3DGradNCDHWBigKernelTiling::PostTiling()
{
    return base->PostTiling(context_, GetTilingKey());
}

uint64_t MaxPool3DGradNCDHWBigKernelTiling::GetTilingKey() const
{
    GELOGD("%s MaxPool3DGradNCDHWBigKernelTiling GetTilingKey is %" PRIu64 "", context_->GetNodeName(), MAX_POOL3D_GRAD_BIG_KERNEL_FORMAT_NCDHW);
    return MAX_POOL3D_GRAD_BIG_KERNEL_FORMAT_NCDHW;
}

REGISTER_TILING_TEMPLATE("MaxPool3DGrad", MaxPool3DGradNCDHWBigKernelTiling, 0);

} // namespace optiling
