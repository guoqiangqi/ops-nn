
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

namespace optiling {
static constexpr int64_t FLOAT16_SIZE = 2;
static constexpr int64_t FLOAT32_SIZE = 4;
static constexpr int64_t INT32_SIZE = 4;
static constexpr int64_t INT64_SIZE = 8;
static constexpr int64_t UB_RESVERVED_SIZE = 2048;
static constexpr int64_t T3_INT64 = 10;
static constexpr int64_t DOUBLE_BUFFER = 2;
static constexpr int64_t THRESHOLD= 2;

bool MaxPool3DGradNCDHWSmallKernelTiling::IsCapable()
{
    // --- 1. 初始化基础变量 ---
    // 调用基类的初始化函数，计算上一段代码中提到的 ubBlockSize, isOverlap, ProBatchSize 等关键参数
    base->InitializationVars(context_, ubSize_, coreNum_);

    // --- 2. 校验数据格式 ---
    // 强制要求输入格式必须是 NCDHW。
    // 如果是 NDHWC 或其他格式，这个小核策略不支持，直接退出。
    if (inputData.inputFormat != ge::Format::FORMAT_NCDHW)
    {
        return false;
    }

    // --- 3. 过滤极端小图/大Kernel场景 ---
    // 这是一个非常特殊的判断逻辑。
    // ProBatchSize: 一个输入像素被多少个滑窗覆盖（Kernel与Stride的比率）。
    // inputData.*Grad: 梯度图（Output Grad）的尺寸，即输出特征图的大小。
    
    // 如果覆盖倍数（ProBatchSize）比输出特征图本身的尺寸还要大，说明 Kernel 极大或者 Output 极小。
    // 在这种情况下，Small Kernel 的优化假设可能失效，或者计算逻辑会变得低效/越界。
    // 举例：Kernel=10, Stride=1 -> ProBatchSize=10。但如果输出宽度只有 5，
    // 说明滑窗比整个图还大很多，这种极端场景被判定为不支持。
    if (base->GetBaseData().hProBatchSize >= inputData.hGrad &&
        base->GetBaseData().wProBatchSize >= inputData.wGrad && 
        base->GetBaseData().dProBatchSize >= inputData.dGrad) {
        return false;
    }

    // --- 4. 校验空洞卷积（Dilation） ---
    // 检查 D、H、W 三个维度的 Dilation 是否都为 1。
    // 目前这个 Small Kernel 策略显然不支持空洞池化（Dilated Pooling）。
    // 如果 Dilation != 1，直接返回 false。
    if(inputData.dDilation != 1 || inputData.hDilation != 1 || inputData.wDilation != 1) {
        return false;
    }
    // ub is not enough
    // 只处理 1 个 batch, 1 个 channel (highAxisInner=1)
    base->GetSplitData().highAxisInner = 1;
    // D 方向处理 1 个切片
    base->GetSplitData().dOutputInner = 1;
    // H 方向处理 1 个切片
    base->GetSplitData().hOutputInner = 1;
    // W 方向处理：取 "W维度的总宽度" 和 "一个指令周期(beat)能处理的T2数据量" 的较小值。
    // 意思是：至少要能处理 W 维度上的一小段数据，或者如果 W 很小，就处理整个 W。
    // 整个w or regbase最小值
    base->GetSplitData().wOutputInner = std::min(inputData.wX, base->GetBaseData().proDataNumInOneBeatT2);
    // double buffer计算之后的大小
    base->DoBufferCalculate();
    // 是否能装得下
    return base->GetSplitData().totalBufferSize <= base->GetBaseData().availableUb;
}

uint64_t MaxPool3DGradNCDHWSmallKernelTiling::GetTilingKey() const
{
    // 1. 计算总数据量
    // 计算输入 Tensor 的总元素个数 (N * C * D * H * W)。
    int64_t outDataCount = inputData.nX * inputData.cX * inputData.dX * inputData.hX * inputData.wX;
    // 2. 决定索引数据类型 (idxDtype)
    // 逻辑：如果数据总量小于 21亿 (MAX_INT32)，就用 32位整数做索引；否则必须用 64位。
    // 目的：int32 的计算比 int64 快，且占用寄存器更少。只要数据量没超标，优先用 int32 优化性能。
    // TPL_INT32 / TPL_INT64 对应 Kernel 模板参数 <typename IndexType>。
    uint32_t idxDtype = outDataCount <= static_cast<int64_t>(MAX_INT32) ? TPL_INT32 : TPL_INT64;
    // 3. 决定数据排布 (isChannelLast)
    // 这里的类名包含 "NCDHW"，说明是 "Channel First" 格式。
    // 所以 isChannelLast 设为 0（False）。
    // 如果是 NDHWC 格式，这里就会是 1。
    uint32_t isChannelLast = 0;
    // 4. 决定硬件执行模式 (isSimt)
    // SIMT (Single Instruction Multiple Threads) 通常对应 GPU 风格或某些特定硬件模式。
    // 这里设为 0，隐含表示使用标准的 SIMD (Vector Core) 模式。
    uint32_t isSimt = 0;
    
    return GET_TPL_TILING_KEY(idxDtype, isSimt, isChannelLast, base->GetSplitData().isCheckRange);
}

ge::graphStatus MaxPool3DGradNCDHWSmallKernelTiling::DoOpTiling()
{
    return base->DoOpTiling(context_);
}

ge::graphStatus MaxPool3DGradNCDHWSmallKernelTiling::PostTiling()
{
    return base->PostTiling(context_, GetTilingKey());
}

REGISTER_TILING_TEMPLATE("MaxPool3DGrad", MaxPool3DGradNCDHWSmallKernelTiling, 0);

} // namespace optiling
