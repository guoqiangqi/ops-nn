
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
#include "pool3d_grad_ncdhw_small_kernel_tiling.h"
#include "ascendc/host_api/tiling/template_argument.h"

namespace optiling {
static constexpr int64_t FLOAT16_SIZE = 2;
static constexpr int64_t FLOAT32_SIZE = 4;
static constexpr int64_t INT32_SIZE = 4;
static constexpr int64_t INT64_SIZE = 8;
static constexpr int64_t UB_RESVERVED_SIZE = 2048;
static constexpr int64_t T3_INT64 = 10;
static constexpr int64_t DOUBLE_BUFFER = 2;
static constexpr int64_t THRESHOLD= 2;

void Pool3DGradNCDHWSmallKernelCommonTiling::InitializationVars(gert::TilingContext* context_, int64_t ubSize_, int64_t coreNum_)
{
    // 获取向量regbase的大小
    baseData.vRegSize = Ops::Base::GetVRegSize(context_);
    // UB对齐大小
    baseData.ubBlockSize = Ops::Base::GetUbBlockSize(context_);
    // 获取输入的字节大小
    baseData.inputBytes = inputData->inputDtype == ge::DT_FLOAT ? FLOAT32_SIZE : FLOAT16_SIZE; 
    // 计算可用的UB空间
    baseData.availableUb = ubSize_ - UB_RESVERVED_SIZE; 
    // AICore数量
    baseData.totalCoreNum = coreNum_; 
    // 初始化满核
    baseData.coreUsedForBestPerformance = baseData.totalCoreNum; 
    // 一个UB block能容纳多少个input元素
    int64_t oneBlockNumT1 = baseData.ubBlockSize / baseData.inputBytes; 
    // 一个UB block能容纳多少个index元素
    int64_t oneBlockNumT2 = baseData.ubBlockSize / baseData.indexBytes; 
    // 取个最大
    baseData.maxDataNumInOneBlock = std::max(oneBlockNumT1, oneBlockNumT2); 
    // 一次regbase中能处理的index数量
    baseData.proDataNumInOneBeatT2 = baseData.vRegSize / baseData.ubBlockSize * oneBlockNumT2;  
    // NC总维度大小
    baseData.inputNCSize = inputData->nX * inputData->cX;
    // 初始化不需要padding
    baseData.isPad = 0;
    // 任意方向需要padding 标志为1
    if (inputData->hPad != 0 || inputData->wPad != 0 || inputData->dPad != 0) {
        baseData.isPad = 1;
    }
    // --- Overlap（重叠）计算逻辑 ---
    // 在池化反向传播中，我们需要知道一个 Input 元素对应多少个 Output 元素。
    // 如果 Kernel > Stride，说明正向滑窗有重叠，Input 元素会被复用。
    // ProBatchSize 这里的含义并非 N 维度的 Batch，而是 "Processing Batch"，
    // 即：为了计算 1 个 Input 梯度，需要聚合多少个 Output 梯度。
    // 1. Depth (D) 维度处理
    baseData.dProBatchSize = 1; // 默认为1，即无重叠，一对一关系
    if (inputData->dKernel > inputData->dStride) {
        // 如果核大小大于步长，计算重叠因子。
        // CeilDiv(3, 1) = 3 -> 一个点被3个窗覆盖
        // CeilDiv(4, 2) = 2 -> 一个点被2个窗覆盖
        baseData.dProBatchSize = Ops::Base::CeilDiv(inputData->dKernel, inputData->dStride);
    }
    // 2. Height (H) 维度处理
    baseData.hProBatchSize = 1;
    if (inputData->hKernel > inputData->hStride) {
        baseData.hProBatchSize = Ops::Base::CeilDiv(inputData->hKernel, inputData->hStride);
    }
    // 3. Width (W) 维度处理
    baseData.wProBatchSize = 1;
    if (inputData->wKernel > inputData->wStride) {
        baseData.wProBatchSize = Ops::Base::CeilDiv(inputData->wKernel, inputData->wStride);
    }
    // 4. 设置全局重叠标志位
    baseData.isOverlap = 0;
    if (baseData.wProBatchSize != 1 || baseData.hProBatchSize != 1 || baseData.dProBatchSize != 1) {
        baseData.isOverlap = 1;
    }
}

void Pool3DGradNCDHWSmallKernelCommonTiling::DoBufferCalculate()
{
    // The calculation only involves inner.
    // 核心逻辑：为了计算 splitData.dOutputInner 这么大的“输出”，需要多大的“输入”视野？
    // 公式：InputSize = ceil((OutputSize + Kernel - 1) / Stride)
    // 这是池化公式 Output = (Input - Kernel)/Stride + 1 的逆运算。
    int64_t dInputInner = Ops::Base::CeilDiv(splitData.dOutputInner + inputData->dKernel - 1, inputData->dStride); 
    int64_t hInputInner = Ops::Base::CeilDiv(splitData.hOutputInner + inputData->hKernel - 1, inputData->hStride); 
    int64_t wInputInner = Ops::Base::CeilDiv(splitData.wOutputInner + inputData->wKernel - 1, inputData->wStride); 
    // 只有最内层维度（W维度）需要做对齐。
    // maxDataNumInOneBlock：一个 Block（32B）能放多少个数据。
    // CeilAlign：向上对齐。例如需要 10 个 float16，对齐到 16 个（32B）。
    int64_t wInputInnerAligned = Ops::Base::CeilAlign(wInputInner, baseData.maxDataNumInOneBlock); 
    int64_t wOutputInnerAligned = Ops::Base::CeilAlign(splitData.wOutputInner, baseData.maxDataNumInOneBlock);
    // 简单的体积公式：D * H * W(对齐后) 这里 D H 都是1 w它是“整个 W 维度的宽度”和“一个指令周期（Beat）能处理的数据量”之间的较小值
    int64_t inputPlaneSizeDHW = dInputInner * hInputInner * wInputInnerAligned;   
    int64_t outputPlaneSizeDHW = splitData.dOutputInner * splitData.hOutputInner * wOutputInnerAligned;
    // 1. 结果梯度 Buffer (gradBufferSize)
    // 存放计算好的梯度，准备搬出到 Global Memory。
    // 大小 = (N*C切分) * Input体积 * 数据类型大小(FP16/FP32)
    splitData.gradBufferSize = splitData.highAxisInner * inputPlaneSizeDHW * baseData.inputBytes;
    // 2. 索引 Buffer (argmaxBufferSize)
    // 存放正向传播时保存的 "最大值位置索引"。
    // 反向传播必须知道正向时谁是最大值，才能把梯度传给它。
    // 大小 = (N*C切分) * Input体积 * 索引类型大小(UInt16/UInt32)
    splitData.argmaxBufferSize = splitData.highAxisInner * inputPlaneSizeDHW * baseData.indexBytes;
    // 3. 输入梯度 Buffer (outputBufferSize)
    // 存放从 Global Memory 搬进来的上游梯度。
    // 这里乘以 FLOAT32_SIZE，说明无论输入是 FP16 还是 FP32，在计算时可能统一转为 FP32 存储以保证精度或方便计算。
    splitData.outputBufferSize = splitData.highAxisInner * outputPlaneSizeDHW * FLOAT32_SIZE; 
    // 汇总单次计算所需的总内存
    int64_t tmpTotalBufferSize = splitData.outputBufferSize + splitData.gradBufferSize + splitData.argmaxBufferSize;
    // 乘以 2 (DOUBLE_BUFFER)
    splitData.totalBufferSize = tmpTotalBufferSize * DOUBLE_BUFFER;
}

bool Pool3DGradNCDHWSmallKernelCommonTiling::IsMeetTargetCoreNum() const
{
    // 计算 W 维度被切成了几份（Outer = 总大小 / 切分大小）
    // CeilDiv 向上取整，保证最后不够一份的数据也被算作一份
    int64_t tmpWOutputOuter = Ops::Base::CeilDiv(inputData->wX, splitData.wOutputInner); 
    int64_t tmpHOutputOuter = Ops::Base::CeilDiv(inputData->hX, splitData.hOutputInner);
    int64_t tmpDOutputOuter = Ops::Base::CeilDiv(inputData->dX, splitData.dOutputInner);
    // 计算 NC 维度被切成了几份
    int64_t tmpHighAxisOutputOuter = Ops::Base::CeilDiv(baseData.inputNCSize, splitData.highAxisInner);
    // 计算总的任务块数量（Total Tiles）
    // 只有当 总任务数 >= 核心数 (coreUsedForBestPerformance) 时，
    // 才能保证每个核都有活干，避免出现“有的核在干活，有的核在围观”的情况。
    return tmpDOutputOuter * tmpWOutputOuter * tmpHOutputOuter * tmpHighAxisOutputOuter >= baseData.coreUsedForBestPerformance;
}

bool Pool3DGradNCDHWSmallKernelCommonTiling::IsMeetUBSize()
{
    // 根据 inner 大小计算所需的 Buffer 总量
    DoBufferCalculate();
    return splitData.totalBufferSize <= baseData.availableUb;
}

bool Pool3DGradNCDHWSmallKernelCommonTiling::TrySplitNC()
{
    // --- 步骤 1：设置初始状态（DHW 不切分） ---
    // 将 D、H、W 的 Inner（切分块大小）直接设为输入的全尺寸
    splitData.wOutputInner = inputData->wX;
    splitData.hOutputInner = inputData->hX;
    splitData.dOutputInner = inputData->dX;
    // --- 步骤 2：尝试“理想均匀切分” ---
    // 理想情况下，我们将 NC 数据平均分给所有 Core。
    // 例如：总数据量 100，有 4 个核，那每块处理 25。
    splitData.highAxisInner = Ops::Base::CeilDiv(baseData.inputNCSize, baseData.coreUsedForBestPerformance);
    // 检查这个理想切分是否满足：内存够用？任务数够分？
    if (IsMeetUBSize() && IsMeetTargetCoreNum()) {
        return true;
    }
    // 先试探“底线”：如果每次只处理 1 个 NC 数据（highAxisInner = 1）
    splitData.highAxisInner = 1;
    // 如果连“切成最小单位”都无法满足条件（要么内存还是不够，要么任务数居然不够分），
    // 那说明只切 NC 这条路走不通（可能 D/H/W 太大，必须切空间维度）。
    if (IsMeetUBSize() && IsMeetTargetCoreNum()) { // 判断准则 内存是否够用 核心是否吃饱
        // --- 步骤 4：二分查找“最佳切分点” ---
        // 既然 highAxisInner=1 能行，我们希望能把这个值搞大一点。
        // 为什么？因为块越大，搬运效率越高，循环开销越小。
        // 目标：找到满足条件的最大 highAxisInner。
        int64_t left = 1;
        int64_t right = baseData.inputNCSize;
        int64_t bestSplit = 1;  // 记录当前找到的最好的值
        while (left <= right) {
            int64_t mid = left + (right - left) / 2;
            splitData.highAxisInner = mid;
            // 检查中点 mid 是否可行
            // 两个约束在拉锯：
            // 1. IsMeetUBSize: 块越大，越容易 false (内存溢出)
            // 2. IsMeetTargetCoreNum: 块越大，切出来的总份数越少，越容易 false (任务数不够分核)
            if (IsMeetUBSize() && IsMeetTargetCoreNum()) {
                // 如果可行，说明 mid 这个大小还可以，尝试更大的（向右找）
                bestSplit = mid;
                left = mid + 1;
            } else {
                // 如果不可行（内存爆了 或者 任务不够分），需要减小块大小（向左找）
                right = mid - 1;
            }
        }
        // 循环结束，bestSplit 就是我们能找到的、满足所有条件的最大块大小
        splitData.highAxisInner = bestSplit;
        return true;
    } else {
        // 连 highAxisInner=1 都不行，说明必须切分 D/H/W 了，返回 false
        return false;
    }
}

bool Pool3DGradNCDHWSmallKernelCommonTiling::TrySplitAlignD()
{
    splitData.highAxisInner = 1;
    splitData.hOutputInner = inputData->hX;
    splitData.wOutputInner = inputData->wX;
    int64_t halfInput = inputData->dX / 2;
    splitData.dOutputInner = inputData->dStride; 
    if (IsMeetUBSize() && IsMeetTargetCoreNum()) {
        int64_t left = 1;
        int64_t right = Ops::Base::CeilDiv(halfInput, inputData->dStride);
        int64_t bestSplit = 1;

        while (left <= right) {
            int64_t mid = left + (right - left) / 2;
            splitData.dOutputInner = mid * inputData->dStride;

            if (IsMeetUBSize() && IsMeetTargetCoreNum()) {
                bestSplit = mid;
                left = mid + 1;
            } else {
                right = mid - 1;
            }
        }

        splitData.dOutputInner = bestSplit * inputData->dStride; 
        return true;
    } else {
        return false;
    }
}

bool Pool3DGradNCDHWSmallKernelCommonTiling::TrySplitAlignH()
{
    splitData.highAxisInner = 1;
    splitData.dOutputInner = inputData->dX;
    splitData.wOutputInner = inputData->wX;

    splitData.hOutputInner = inputData->hStride;
    int64_t halfInput = inputData->hX / 2;
    if (IsMeetUBSize() && IsMeetTargetCoreNum()) {
        int64_t left = 1;
        int64_t right = Ops::Base::CeilDiv(halfInput, inputData->hStride);
        int64_t bestSplit = 1;

        while (left <= right) {
            int64_t mid = left + (right - left) / 2;
            splitData.hOutputInner = mid * inputData->hStride;

            if (IsMeetUBSize() && IsMeetTargetCoreNum()) {
                bestSplit = mid;
                left = mid + 1;
            } else {
                right = mid - 1;
            }
        }

        splitData.hOutputInner = bestSplit * inputData->hStride;
        return true;
    } else {
        return false;
    }
}

bool Pool3DGradNCDHWSmallKernelCommonTiling::TrySplitAlignW()
{
    splitData.highAxisInner = 1;
    splitData.hOutputInner = inputData->hStride;
    splitData.dOutputInner = inputData->dStride;
    splitData.wOutputInner = inputData->wStride;
    int64_t halfInput = inputData->wX / 2;
    if (IsMeetUBSize() && IsMeetTargetCoreNum()) {
        int64_t left = 1;
        int64_t right = Ops::Base::CeilDiv(halfInput, inputData->wStride);
        int64_t bestSplit = 1;

        while (left <= right) {
            int64_t mid = left + (right - left) / 2;
            splitData.wOutputInner = mid * inputData->wStride;

            if (IsMeetUBSize() && IsMeetTargetCoreNum()) {
                bestSplit = mid;
                left = mid + 1;
            } else {
                right = mid - 1;
            }
        }

        splitData.wOutputInner = bestSplit * inputData->wStride;
        return true;
    } else {
        return false;
    }
}

void Pool3DGradNCDHWSmallKernelCommonTiling::SplitUnalignDHW()
{
    // 既然要切空间维度，NC 维度就锁定为最小（1），优先把 UB 留给空间数据
    splitData.highAxisInner = 1;
    // --- 初始化切分参数 ---
    if (baseData.isPad == 0 && baseData.isOverlap == 0) {
        // 无 Pad/Overlap 场景：即使是对齐策略失败进来的，
        // 我们也先尝试以 Stride 为基准作为起始点（这通常比较小，容易成功）。
        splitData.hOutputInner = inputData->hStride;
        splitData.wOutputInner = inputData->wStride;
        splitData.dOutputInner = inputData->dStride;
    } else {
        // 有 Pad/Overlap 场景：从“最大可能”开始尝试，即整个 Feature Map。
        // 然后会在下面的循环中通过 DynamicAdjustmentDWH 慢慢切小。
        splitData.hOutputInner = inputData->hX;
        splitData.wOutputInner = inputData->wX;
        splitData.dOutputInner = inputData->dX;
    }
    // 根据 Inner 计算初始的 Outer（切分份数）
    splitData.wOutputOuter = Ops::Base::CeilDiv(inputData->wX, splitData.wOutputInner); 
    splitData.hOutputOuter = Ops::Base::CeilDiv(inputData->hX, splitData.hOutputInner);
    splitData.dOutputOuter = Ops::Base::CeilDiv(inputData->dX, splitData.dOutputInner);
    // --- 迭代收缩循环 ---
    // 只要还没有切到极限（极限是 1x1xMinW），就不断尝试调整
    while (splitData.hOutputInner != 1 || splitData.dOutputInner != 1 || splitData.wOutputInner > baseData.proDataNumInOneBeatT2) {
        // 检查当前配置是否合格
        if (!IsMeetTargetCoreNum() || !IsMeetUBSize()) {
            // 如果不合格（内存爆了 或 任务不够分），调用调整函数“切一刀”
            DynamicAdjustmentDWH();
        } else {
            // 如果合格，直接返回当前配置
            return;
        }
    }
    // 如果循环结束还没 return，说明被逼到了极限。
    // 只能把 W 设为允许的最小值（proDataNumInOneBeatT2，保证向量指令能跑的最小粒度）。
    splitData.wOutputInner = std::min(inputData->wX, baseData.proDataNumInOneBeatT2);
    return;
}

void Pool3DGradNCDHWSmallKernelCommonTiling::DynamicAdjustmentDWH()
{
    // 1. 如果 D 还没切到 1，优先增加 D 的切分份数
    if (splitData.dOutputInner != 1) {
        splitData.dOutputOuter++;   // 份数 +1
        // 重新计算每份的大小： 总长 / 份数
        splitData.dOutputInner = Ops::Base::CeilDiv(inputData->dX, splitData.dOutputOuter);
        return; // 每次只调整一个维度，然后回去检查是否满足条件
    } 
    // 2. 如果 D 已经切到 1 了，开始切 H
    if (splitData.hOutputInner != 1) {
        splitData.hOutputOuter++;
        splitData.hOutputInner = Ops::Base::CeilDiv(inputData->hX, splitData.hOutputOuter);
        return;
    }
    // 3. 如果 D 和 H 都切成 1 了，实在没办法了，只能切 W
    splitData.wOutputOuter++;
    splitData.wOutputInner = Ops::Base::CeilDiv(inputData->wX, splitData.wOutputOuter);
}

void Pool3DGradNCDHWSmallKernelCommonTiling::SearchBestTiling()
{
    // 

    // --- 策略 1：尝试仅切分 N 和 C 维度 ---
    // 这是最高效的方案。因为它保留了 D/H/W 的完整性，不需要处理空间切分的 Ghost区域（Overlap）问题。
    splitData.isCheckRange = 0; 
    if (TrySplitNC()) {
        return;
    }
    // --- 策略 2：尝试“对齐切分”（Align Split） ---
    // 前提：没有 Padding 且没有 Overlap（Kernel <= Stride）。
    // 在这种简单场景下，我们可以按 Stride 的倍数来切分，这样切出来的块边界非常整齐，计算最高效。
    if (baseData.isPad == 0 && baseData.isOverlap == 0) {
        // 优先切 D 维度（按 Stride 对齐）
        if (TrySplitAlignD()) {
            return;
        }
        // D 切不动了（或者 D 已经很小了），试着切 H 维度
        if (TrySplitAlignH()) {
            return;
        }
        // H 也切不动了，试着切 W 维度
        if (TrySplitAlignW()) {
            return;
        }
    }
    // --- 策略 3：非对齐切分（Unalign Split） ---
    // 到了这里，说明前面的优雅方案都不行（内存不够，或者有 Padding/Overlap 导致不能简单对齐）。
    // 只能启动“暴力”切分模式：开启边界检查，并动态缩小切分块大小。
    splitData.isCheckRange = 1;
    SplitUnalignDHW();
    return;
}

void Pool3DGradNCDHWSmallKernelCommonTiling::DoUBTiling()
{
    // 1. 再次确认最优切分策略
    // 这里的 SearchBestTiling 负责计算出最优的 splitData.wOutputInner 等值（即每次搬运多大一块）。
    // 在这行代码之前，Inner 只是个建议值；执行完这行，Inner 就被最终敲定。
    SearchBestTiling();
    // 2. 刷新 Buffer 大小
    // 因为 Inner 可能在 SearchBestTiling 中被微调（比如为了对齐），
    // 这里必须重新计算一次需要的内存大小，确保后续分配内存时不越界。
    DoBufferCalculate();
    // --- W 维度切分计算 ---
    // 计算 W 维度一共要循环几次（Outer）。
    // 公式：总宽度 / 每次处理宽度，向上取整。
    // 例如：总长 100，每次处理 32 --> Ceil(100/32) = 4 次循环
    splitData.wOutputOuter = Ops::Base::CeilDiv(inputData->wX, splitData.wOutputInner); 
    // 计算 W 维度的“余数”。
    // 例如：100 % 32 = 4
    int64_t tempWOutputTail = inputData->wX % splitData.wOutputInner; 
    // 处理整除的情况（关键逻辑）：
    // 如果 tempWOutputTail == 0（能整除，比如 64 % 32 = 0），
    // 那么最后一次循环处理的数据量应该等于 Inner（32），而不是 0。
    // 如果不处理，Kernel 里最后一次循环就会处理 0 个数据，导致错误。
    splitData.wOutputTail = tempWOutputTail == 0 ? splitData.wOutputInner : tempWOutputTail; 
    // --- H 维度切分计算（逻辑同 W）---
    splitData.hOutputOuter = Ops::Base::CeilDiv(inputData->hX, splitData.hOutputInner);
    int64_t tempHOutputTail = inputData->hX % splitData.hOutputInner;
    splitData.hOutputTail = tempHOutputTail == 0 ? splitData.hOutputInner : tempHOutputTail;
    // --- D 维度切分计算（逻辑同 W）---
    splitData.dOutputOuter = Ops::Base::CeilDiv(inputData->dX, splitData.dOutputInner);
    int64_t tempDOutputTail = inputData->dX % splitData.dOutputInner;
    splitData.dOutputTail = tempDOutputTail == 0 ? splitData.dOutputInner : tempDOutputTail;
    // --- N/C 维度（HighAxis）切分计算（逻辑同 W）---
    // inputNCSize 通常是 N * C 的总大小
    splitData.highAxisOuter = Ops::Base::CeilDiv(baseData.inputNCSize, splitData.highAxisInner);
    int64_t tempHighAxisTail = baseData.inputNCSize % splitData.highAxisInner;
    splitData.highAxisTail = tempHighAxisTail == 0 ? splitData.highAxisInner : tempHighAxisTail;
}

void Pool3DGradNCDHWSmallKernelCommonTiling::DoBlockTiling()
{
    // 1. 计算总任务块数量 (Total Tiles)
    // 这是一个排列组合乘积。
    // 比如：NC切2份，D切1份，H切2份，W切2份 --> 总共有 2*1*2*2 = 8 个小任务块。
    // 每个任务块都是一次独立的计算流程（CopyIn -> Compute -> CopyOut）。
    splitData.totalBaseBlockNum = splitData.highAxisOuter * splitData.hOutputOuter * splitData.wOutputOuter * splitData.dOutputOuter; 
    // 2. 计算“普通核”的任务负载 (Normal Core Load)
    // 假设总任务(totalBaseBlockNum) = 10 个，物理核(totalCoreNum) = 4 个。
    // 按照向上取整分配：Ceil(10 / 4) = 3。
    // 这意味着大多数核（Normal Core）每人要领 3 个任务包。
    splitData.normalCoreProcessNum = Ops::Base::CeilDiv(splitData.totalBaseBlockNum, baseData.totalCoreNum); 
    // 3. 计算实际启动的核心数 (Used Cores)
    // 继续上面的例子：每人干 3 个，总活 10 个。
    // 需要几个人？ Ceil(10 / 3) = 4 个人。
    // 这里是为了处理“核多活少”的情况，比如只有 2 个任务，有 32 个核，那 usedCoreNum 就是 2，剩下 30 个核休息。
    splitData.usedCoreNum = Ops::Base::CeilDiv(splitData.totalBaseBlockNum, splitData.normalCoreProcessNum); 
    // 4. 计算“尾核”的任务负载 (Tail Core Load)
    // 这是为了处理除不尽的情况。
    // 逻辑：总任务 - (前 n-1 个核领走的总数) = 最后一个核剩下的。
    // 例子：
    //   - Used Cores = 4
    //   - Normal Process = 3
    //   - 前 3 个核一共领走：3 * 3 = 9 个任务。
    //   - 最后一个核（Tail Core）领走：10 - 9 = 1 个任务。
    // 结果：Core0(3), Core1(3), Core2(3), Core3(1)。负载比较均衡。
    splitData.tailCoreProcessNum =
        splitData.totalBaseBlockNum - splitData.normalCoreProcessNum * (splitData.usedCoreNum - 1); 
}

void Pool3DGradNCDHWSmallKernelCommonTiling::PrintBaseData() const
{
    OP_LOGD("MaxPool3DGradNCDHWSmallKernel", "[MaxPool3DGradNCDHWSmallKernel] PrintBaseData start running");

    std::ostringstream info;
    info << "baseData.vRegSize: " << baseData.vRegSize << std::endl;
    info << "baseData.ubBlockSize: " << baseData.ubBlockSize << std::endl;
    info << "baseData.inputBytes: " << baseData.inputBytes << std::endl;
    info << "baseData.indexBytes: " << baseData.indexBytes << std::endl;
    info << "baseData.availableUb: " << baseData.availableUb << std::endl;
    info << "baseData.maxDataNumInOneBlock: " << baseData.maxDataNumInOneBlock << std::endl;
    info << "baseData.proDataNumInOneBeatT2: " << baseData.proDataNumInOneBeatT2 << std::endl;
    info << "baseData.totalCoreNum: " << baseData.totalCoreNum << std::endl;
    info << "baseData.coreUsedForBestPerformance: " << baseData.coreUsedForBestPerformance << std::endl;
    info << "baseData.isPad: " << baseData.isPad << std::endl;
    info << "baseData.isOverlap: " << baseData.isOverlap << std::endl;
    info << "baseData.hProBatchSize: " << baseData.hProBatchSize << std::endl;
    info << "baseData.wProBatchSize: " << baseData.wProBatchSize << std::endl;
    info << "baseData.dProBatchSize: " << baseData.dProBatchSize << std::endl;
    info << "baseData.inputNCSize: " << baseData.inputNCSize << std::endl;

    OP_LOGI("MaxPool3DGradNCDHWSmallKernel", "%s", info.str().c_str());
}

void Pool3DGradNCDHWSmallKernelCommonTiling::PrintSplitData() const
{
    OP_LOGD("MaxPool3DGradNCDHWSmallKernel", "[MaxPool3DGradNCDHWSmallKernel] PrintSplitData start running");

    std::ostringstream info;
    info << "splitData.isCheckRange: " << splitData.isCheckRange << std::endl;

    info << "splitData.highAxisInner: " << splitData.highAxisInner << std::endl;
    info << "splitData.highAxisTail: " << splitData.highAxisTail << std::endl;
    info << "splitData.highAxisOuter: " << splitData.highAxisOuter << std::endl;

    info << "splitData.hOutputInner: " << splitData.hOutputInner << std::endl;
    info << "splitData.hOutputTail: " << splitData.hOutputTail << std::endl;
    info << "splitData.hOutputOuter: " << splitData.hOutputOuter << std::endl;

    info << "splitData.wOutputInner: " << splitData.wOutputInner << std::endl;
    info << "splitData.wOutputTail: " << splitData.wOutputTail << std::endl;
    info << "splitData.wOutputOuter: " << splitData.wOutputOuter << std::endl;

    info << "splitData.dOutputInner: " << splitData.dOutputInner << std::endl;
    info << "splitData.dOutputTail: " << splitData.dOutputTail << std::endl;
    info << "splitData.dOutputOuter: " << splitData.dOutputOuter << std::endl;

    info << "splitData.normalCoreProcessNum: " << splitData.normalCoreProcessNum << std::endl;
    info << "splitData.tailCoreProcessNum: " << splitData.tailCoreProcessNum << std::endl;
    info << "splitData.usedCoreNum: " << splitData.usedCoreNum << std::endl;
    info << "splitData.totalBaseBlockNum: " << splitData.totalBaseBlockNum << std::endl;

    info << "splitData.outputBufferSize: " << splitData.outputBufferSize << std::endl;
    info << "splitData.gradBufferSize: " << splitData.gradBufferSize << std::endl;
    info << "splitData.argmaxBufferSize: " << splitData.argmaxBufferSize << std::endl;
    info << "splitData.totalBufferSize: " << splitData.totalBufferSize << std::endl;

    OP_LOGI("MaxPool3DGradNCDHWSmallKernel", "%s", info.str().c_str());
}

void Pool3DGradNCDHWSmallKernelCommonTiling::SetTilingData(gert::TilingContext* context)
{
    Pool3DGradNameSpace::Pool3DGradNCDHWTilingData* tilingData = context->GetTilingData<Pool3DGradNameSpace::Pool3DGradNCDHWTilingData>();
    // Argmax 对应的是 Forward 过程的 Output 形状，也就是反向传播的 Input Gradient (dGrad) 形状。
    // Kernel 需要知道输入的梯度有多大
    tilingData->dArgmax=inputData->dGrad;
    tilingData->hArgmax=inputData->hGrad;
    tilingData->wArgmax=inputData->wGrad;
    // Output 对应的是 Forward 过程的 Input 形状，也就是反向传播要算出来的结果 (dX)。
    // Kernel 需要知道计算出的梯度通过 Padding 还原后是多大。
    tilingData->dOutput=inputData->dX;
    tilingData->hOutput=inputData->hX;
    tilingData->wOutput=inputData->wX;
    // 填写卷积/池化窗口参数 (Kernel Size, Stride, Padding, Dilation)
    // 这些决定了梯度的映射关系。
    tilingData->dKernel=inputData->dKernel;
    tilingData->hKernel=inputData->hKernel;
    tilingData->wKernel=inputData->wKernel;
    tilingData->dStride=inputData->dStride;
    tilingData->hStride=inputData->hStride;
    tilingData->wStride=inputData->wStride;
    tilingData->padD=inputData->dPad;
    tilingData->padH=inputData->hPad;
    tilingData->padW=inputData->wPad;
    tilingData->dilationD=inputData->dDilation;
    tilingData->dilationH=inputData->hDilation;
    tilingData->dilationW=inputData->wDilation;
    // --- 3. 填写切分策略参数 (Tiling Strategy) ---
    // 这些是我们在之前的函数 (SearchBestTiling/DoUBTiling) 中辛苦算出来的。
    // 告诉 Kernel：每个维度切成几份(Outer)，每份多大(Inner)，最后一份剩多少(Tail)。

    // Nc 维度
    tilingData->highAxisInner=splitData.highAxisInner;  
    tilingData->highAxisTail=splitData.highAxisTail;    
    tilingData->highAxisOuter=splitData.highAxisOuter;
    // D 维度 
    tilingData->dOutputInner=splitData.dOutputInner;    // UB 单次处理的数据长度 也是一块的长度
    tilingData->dOutputTail=splitData.dOutputTail;      // 最后一次UB处理的数据长度
    tilingData->dOutputOuter=splitData.dOutputOuter;    // d总共被切成了多少块
    // H 维度
    tilingData->hOutputInner=splitData.hOutputInner;
    tilingData->hOutputTail=splitData.hOutputTail;
    tilingData->hOutputOuter=splitData.hOutputOuter;
    // W 维度
    tilingData->wOutputInner=splitData.wOutputInner;
    tilingData->wOutputTail=splitData.wOutputTail;
    tilingData->wOutputOuter=splitData.wOutputOuter;
    // --- 4. 填写多核调度参数 (Block Scheduling) ---
    // 这些是在 DoBlockTiling 中算出来的。
    // 告诉 Kernel：我当前所在的这个 Core 应该领多少个任务包。
    tilingData->normalCoreProcessNum=splitData.normalCoreProcessNum;    // 正常核心处理的块数
    tilingData->tailCoreProcessNum=splitData.tailCoreProcessNum;    // 尾核处理的块数
    tilingData->usedCoreNum=splitData.usedCoreNum;
    // --- 5. 填写内存 Buffer 大小 ---
    // 告诉 Kernel：你需要申请多大的 Global Memory / Local Memory 来存放这些数据。
    // (注意：这里传的通常是 size，Kernel 里会用来算偏移量或申请临时空间)
    tilingData->outputBufferSize=splitData.outputBufferSize;
    tilingData->gradBufferSize=splitData.gradBufferSize;
    tilingData->argmaxBufferSize=splitData.argmaxBufferSize;
    // --- 6. 填写批处理优化参数 ---
    // 某些情况下为了指令流水线优化，可能会把几个数据合在一起处理 (ProBatch)。
    tilingData->dProBatchSize=baseData.dProBatchSize;
    tilingData->hProBatchSize=baseData.hProBatchSize;
    tilingData->wProBatchSize=baseData.wProBatchSize;
}

ge::graphStatus Pool3DGradNCDHWSmallKernelCommonTiling::DoOpTiling(gert::TilingContext* context)
{
    DoUBTiling();
    DoBlockTiling();
    SetTilingData(context);
    PrintBaseData();
    PrintSplitData();
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus Pool3DGradNCDHWSmallKernelCommonTiling::PostTiling(gert::TilingContext* context_, uint64_t key)
{
    Pool3DGradNameSpace::Pool3DGradNCDHWTilingData* tilingData = context_->GetTilingData<Pool3DGradNameSpace::Pool3DGradNCDHWTilingData>();
    context_->SetTilingKey(key);
    context_->SetBlockDim(tilingData->usedCoreNum);
    return ge::GRAPH_SUCCESS;
}

Pool3DGradNCDHWSplitInfo& Pool3DGradNCDHWSmallKernelCommonTiling::GetSplitData()
{
    return splitData;
}

Pool3DGradNCDHWBaseInfo& Pool3DGradNCDHWSmallKernelCommonTiling::GetBaseData() {
    return baseData;
}

} // namespace optiling
