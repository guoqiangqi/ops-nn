/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef HUBER_LOSS_H_
#define HUBER_LOSS_H_
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "huber_loss_tiling_data.h"
#include <type_traits>

namespace NsHuberLoss {
using namespace AscendC;
constexpr int32_t BUFFER_NUM = 2;
constexpr uint32_t SCALAR_OUT_BUF_BYTES = 32;
constexpr uint64_t FLOAT_ELEMENTS_PER_BLOCK = 8; // 32B / sizeof(float)
constexpr int32_t REDUCE_SLOT_NUM = 8;           // 每核累加器槽位数（正好一个 32B block）
// 归约缓冲分四段，每段 8 个 float（32B 对齐）：
//   [0] Kahan 累加器  [1] Kahan 补偿量  [2] 临时量  [3] 朴素累加器
//
// 为什么需要第 4 段（朴素累加器）：Kahan 补偿在遇到非有限值时会自毁——
//   y = val - c;  t = accum + y;  c = (t - accum) - y
// 当 val = Inf 时 c = (Inf - accum) - Inf = Inf - Inf = NaN，
// 于是**后续所有 tile** 都被污染成 NaN（y = val - NaN = NaN），
// 而 PyTorch 对含 Inf 的求和给出的是 Inf 而非 NaN。
// 因此并行维护一路不带补偿的朴素累加（Inf/NaN 按 IEEE 正确传播），
// 全部 tile 结束后逐槽选择：朴素和非有限则取朴素和，否则取精度更高的 Kahan 和。
constexpr uint32_t REDUCE_BUF_SEGMENTS = 4;
// workspace 用户区首部预留的 sync region（每核 2×32B）。本 kernel 用无参硬同步 SyncAll()，
// 并不读写该区域；保留是为与已合入的 smooth_l1_loss_v2 布局一致，成本极低（48 核 3KB）。
constexpr uint32_t SYNC_WORKSPACE_REGION_NUM = 2;

// FP16/BF16 归约路径：在累加前把逐元素 loss 量化到输出 dtype。
//
// PyTorch 的 huber_loss 等价于 apply_loss_reduction(elementwise_loss, reduction)，
// 其中 elementwise_loss 是与输入同 dtype 的张量，因此归约作用在**已量化**的逐元素结果上。
// 实测（torch 2.10.0 CPU，fp16，delta=10，input=[65504,1,1,1]，target=0）：
//   reduction=none -> [inf, 0.5, 0.5, 0.5]   逐元素 loss 654990 溢出 fp16 即为 Inf
//   reduction=mean -> inf
// 若归约全程保持 FP32，同一用例得到有限值 10232，与 CPU 结果不一致。
//
// 任务书要求「精度满足 AscendOpTest 默认阈值，且与 CPU aten::huber_loss 结果对齐」，
// 精度为硬性条件，而性能「不满足要求的场景需要特别说明」，故此处取 true。
// 代价：每 tile 增加两条全长 Cast，fp16/bf16 归约路径有效带宽由约 840 GB/s 降至约 720 GB/s
// （实测 256MB 用例 636.7us -> 745.3us），该项已在自测报告中作为特别说明列出。
constexpr bool kQuantizeElemBeforeReduce = true;

// tile 内归约实现：true = 硬件 BlockReduceSum（依赖链短、性能好）
//                  false = 手写级联二叉树 Add（依赖链长）
// 该开关用于 A/B 验证两者的数值精度差异（性能数据见 design.md）。
constexpr bool kUseHwBlockReduce = true;

__aicore__ inline uint64_t AlignUpValue(uint64_t value, uint64_t align)
{
    if (align == 0) {
        return value;
    }
    return ((value + align - 1) / align) * align;
}

// 空张量在 reduction=mean 时结果为 0/0；直接构造 quiet NaN，避免依赖标量单元的除零行为。
__aicore__ inline float QuietNaNValue()
{
    const uint32_t bits = 0x7FC00000U;
    float value = 0.0f;
    __builtin_memcpy(&value, &bits, sizeof(bits));
    return value;
}

template <typename DST>
__aicore__ inline DST FromFloatValue(float val)
{
    if constexpr (std::is_same_v<DST, bfloat16_t>) {
        uint32_t fp32Bits = 0;
        __builtin_memcpy(&fp32Bits, &val, sizeof(fp32Bits));
        const uint32_t exponentMask = 0x7F800000U;
        const uint32_t mantissaMask = 0x007FFFFFU;

        uint16_t bf16Bits;
        // Keep Inf/NaN payload class stable instead of feeding cast with exceptional values.
        if ((fp32Bits & exponentMask) == exponentMask) {
            bf16Bits = static_cast<uint16_t>(fp32Bits >> 16);
            if ((fp32Bits & mantissaMask) != 0) {
                bf16Bits |= 0x0040U; // force qNaN payload bit
            }
        } else {
            uint32_t lsb = (fp32Bits >> 16) & 0x1U;
            uint32_t roundingBias = 0x00007FFFU + lsb;
            bf16Bits = static_cast<uint16_t>((fp32Bits + roundingBias) >> 16);
        }

        bfloat16_t out;
        __builtin_memcpy(&out, &bf16Bits, sizeof(bf16Bits));
        return out;
    }
    return static_cast<DST>(val);
}

template <typename T>
class KernelHuberLoss {
    using IoT = T;
    static constexpr bool kUpcast = !std::is_same<IoT, float>::value;

    // BFLOAT16 专属：误差 e = input - target 计算后需量化回 bfloat16 再继续。
    //
    // 依据（实测 torch 2.10.0 CPU，20000 样本 × 3 delta × 2 值域，见
    // verify/remote_src/probe_torch_bf16_path.py）：
    //   float16 : "全程 float32 计算、仅最终 cast 一次" 与 CPU 输出 20000/20000 逐 bit 一致
    //   bfloat16: 同一模型仅 13060~18224/20000 命中；而"先把 a-b 量化回 bfloat16、
    //             其后在 float32 域计算"可达 20000/20000 逐 bit 一致
    // 即 PyTorch CPU 对 bfloat16 的减法结果会落回 bfloat16 网格，对 float16 则不会。
    //
    // 任务书要求「精度满足 AscendOpTest 默认阈值，且与 CPU aten::huber_loss 结果对齐」，
    // 而 bfloat16 的 1 ulp 相对误差（2^-8 ~ 2^-7）已达 AscendOpTest 的 4e-3 阈值量级，
    // 因此必须复刻该量化步骤，否则 bf16 用例会成片超差。
    static constexpr bool kQuantizeDiffToDtype = std::is_same<IoT, bfloat16_t>::value;

public:
    // workspace 必须是用户区首地址（调用侧经 AscendC::GetUserWorkspace 取得），
    // 用户区布局：[每核 8 个 float 归约槽]，共 coreNum * 32B。
    __aicore__ inline void Init(GM_ADDR input, GM_ADDR target, GM_ADDR output, GM_ADDR workspace,
                                const HuberLossTilingData* t)
    {
        ASSERT(AscendC::GetBlockNum() != 0 && "block dim can not be zero!");
        this->blockBytes = t->blockBytes;
        this->delta = t->delta;
        this->reduction = t->reduction;
        this->totalDataNum = t->totalDataNum;
        this->coreNum = static_cast<uint64_t>(AscendC::GetBlockNum());
        // 每 32B 块可容纳的输入元素数：float 8 个、fp16/bf16 16 个，均为 8 的整数倍，
        // 因此按块对齐的计算长度天然满足 tile 内归约所需的 8 元素对齐。
        this->ioElementsPerBlock = (this->blockBytes == 0) ? 1 : (this->blockBytes / sizeof(IoT));
        this->totalReduceCount = static_cast<uint32_t>(this->coreNum * 8ULL);
        if (this->reduction != 0) {
            // workspace 形参已是**用户区**基址（入口经 SetSysWorkspace + GetUserWorkspace 解析），
            // 系统预留区（含 SyncAll 硬同步的框架标志位）在其之前，不会被本算子覆盖。
            //
            // 用户区布局：[sync region coreNum*64B][每核归约槽 coreNum*8 float]
            //
            // 本 kernel 用的是**无参硬同步** `SyncAll()`，因此 sync region 并未被本算子读写。
            // 之所以仍然保留这段 GM 预留：与已合入的 smooth_l1_loss_v2 的 workspace 布局一致，
            // 且成本极低（48 核仅 3KB）；作为跨版本行为差异的安全冗余。
            // 注意历史上曾因删除它而怀疑死锁，后查明真因是缺少 SetSysWorkspace/GetUserWorkspace
            // 导致写坏系统预留区（见 op_kernel/huber_loss.cpp 入口注释），与本预留无关。
            this->workspaceFloatOffset =
                (this->coreNum * this->blockBytes * SYNC_WORKSPACE_REGION_NUM) / sizeof(float);
            workspaceGm.SetGlobalBuffer((__gm__ float*)workspace + this->workspaceFloatOffset,
                                        this->totalReduceCount);
        }

        // 核切分直接采用 host 侧 tiling 的结论（单一事实来源），粒度为 512B 对齐块：
        // 前 tailBlockNum 个核各多一个对齐块，使每个核的 GM 起始地址保持 512B 对齐
        // （官方要求 GM 地址 512B 对齐以最大化带宽效率）。
        const uint64_t coreId = AscendC::GetBlockIdx();
        const uint64_t alignElements = (t->coreAlignElements == 0) ? 1 : t->coreAlignElements;
        const uint64_t tailCoreNum = t->tailBlockNum;
        uint64_t globalBufferIndex =
            coreId * t->smallCoreDataNum + ((coreId < tailCoreNum) ? coreId : tailCoreNum) * alignElements;
        const uint64_t coreSpan = t->smallCoreDataNum + ((coreId < tailCoreNum) ? alignElements : 0ULL);
        if (globalBufferIndex >= this->totalDataNum) {
            // 尾部对齐块可能落在总量之外，该核无数据但仍需参与跨核同步。
            globalBufferIndex = 0;
            this->coreDataNum = 0;
        } else {
            const uint64_t remaining = this->totalDataNum - globalBufferIndex;
            this->coreDataNum = (coreSpan < remaining) ? coreSpan : remaining;
        }

        this->tileDataNum = t->tileDataNum;
        if (this->coreDataNum > 0 && this->tileDataNum > this->coreDataNum) {
            // 单 tile 即可覆盖本核数据时收缩 tile，但必须保持 32B 对齐：
            // DataCopyPad 的尾部补齐与 tile 内归约的 8 元素补零都会写到对齐边界。
            const uint64_t alignedCoreDataNum = AlignUpValue(this->coreDataNum, this->ioElementsPerBlock);
            this->tileDataNum = (alignedCoreDataNum < this->tileDataNum) ? alignedCoreDataNum : this->tileDataNum;
        }
        if (this->tileDataNum == 0 || this->coreDataNum == 0) {
            this->tileNum = 0;
            this->tailDataNum = 0;
        } else {
            this->tileNum = (this->coreDataNum + this->tileDataNum - 1) / this->tileDataNum;
            this->tailDataNum = this->coreDataNum - this->tileDataNum * (this->tileNum - 1);
        }

        inputGm.SetGlobalBuffer((__gm__ IoT*)input + globalBufferIndex, this->coreDataNum);
        targetGm.SetGlobalBuffer((__gm__ IoT*)target + globalBufferIndex, this->coreDataNum);
        if (this->reduction == 0) {
            outputGm.SetGlobalBuffer((__gm__ IoT*)output + globalBufferIndex, this->coreDataNum);
        } else {
            // 归约输出为标量；保持长度为 1 防止归约路径覆盖其它数据。
            outputGm.SetGlobalBuffer((__gm__ IoT*)output, 1);
        }

        pipe.InitBuffer(inQueueInput, BUFFER_NUM, this->tileDataNum * sizeof(IoT));
        pipe.InitBuffer(inQueueTarget, BUFFER_NUM, this->tileDataNum * sizeof(IoT));
        if (this->reduction == 0) {
            pipe.InitBuffer(outQueueOutput, BUFFER_NUM, this->tileDataNum * sizeof(IoT));
        } else {
            pipe.InitBuffer(reduceAccumBuf, sizeof(float) * REDUCE_SLOT_NUM * REDUCE_BUF_SEGMENTS);
            pipe.InitBuffer(crossCoreReduceBuf, sizeof(float) * this->totalReduceCount);
            pipe.InitBuffer(scalarOutBuf, SCALAR_OUT_BUF_BYTES);
            // 不再为 SyncAll 分配 ubWorkspace：本 kernel 用的是**无参硬同步** `SyncAll()`，
            // 它不接受 gmWorkspace/ubWorkspace 参数（那是软同步原型
            // `SyncAll(gmWorkspace, ubWorkspace, usedCores)` 才需要的）。
            // 此前按核数分配的 coreNum×32B UB 从未被使用，纯属白占 UB 预算
            // （48 核时 1536B），会压缩可用 tile 长度。
        }
        // float 临时缓冲按 8 元素（32B）向上对齐：tile 内归约会把尾部补零到 8 的倍数。
        const uint64_t alignedTileFloats = AlignUpValue(this->tileDataNum, FLOAT_ELEMENTS_PER_BLOCK);
        // float 逐元素路径直接计算到输出缓冲，无需 tmp1。
        const uint64_t tmp1Size =
            (kUpcast || this->reduction != 0) ? alignedTileFloats * sizeof(float) : FLOAT_ELEMENTS_PER_BLOCK *
                                                                                       sizeof(float);
        pipe.InitBuffer(tmp1, tmp1Size);
        pipe.InitBuffer(tmp2, alignedTileFloats * sizeof(float));
    }

    __aicore__ inline void Process()
    {
        // 归约路径：每核 8 槽向量累加器（消除每 tile 标量 GetValue 与重 barrier）。
        // 归约缓冲分三段，每段 8 个 float（32B 对齐）：累加器 / Kahan 补偿量 / 临时量。
        LocalTensor<float> accumBuf;
        LocalTensor<float> compensationBuf;
        LocalTensor<float> scratchBuf;
        LocalTensor<float> naiveBuf;
        if (this->reduction != 0) {
            LocalTensor<float> reduceBuf = reduceAccumBuf.Get<float>();
            accumBuf = reduceBuf;
            compensationBuf = reduceBuf[REDUCE_SLOT_NUM];
            scratchBuf = reduceBuf[REDUCE_SLOT_NUM * 2];
            naiveBuf = reduceBuf[REDUCE_SLOT_NUM * 3];
            AscendC::Duplicate(accumBuf, 0.0f, REDUCE_SLOT_NUM);
            AscendC::Duplicate(compensationBuf, 0.0f, REDUCE_SLOT_NUM);
            AscendC::Duplicate(naiveBuf, 0.0f, REDUCE_SLOT_NUM);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
        if (this->coreDataNum == 0) {
            if (this->reduction != 0) {
                GlobalReduction();
            }
            return;
        }

        for (uint32_t i = 0; i < this->tileNum; ++i) {
            this->processDataNum = (i + 1 == this->tileNum) ? this->tailDataNum : this->tileDataNum;
            // 计算长度按 32B 块对齐：DataCopyPad 已把尾部补零，多算的元素结果恒为 0，
            // 向量指令按块执行因此不产生额外开销，却省掉尾部的标量补零与重同步。
            this->computeDataNum = AlignUpValue(this->processDataNum, this->ioElementsPerBlock);
            CopyIn(i);
            if (this->reduction == 0) {
                Compute(i);
                CopyOut(i);
            } else {
                ComputeReduceAccumulate(i, accumBuf, compensationBuf, scratchBuf, naiveBuf);
            }
        }

        if (this->reduction != 0) {
            // Kahan 补偿在遇到 Inf 时会退化为 NaN 并污染后续 tile，故用朴素和兜底修正
            ResolveNonFiniteAccum(accumBuf, naiveBuf);
            GlobalReduction();
        }
    }

private:
    // padElements：右侧显式补零的元素个数，必须使 (count + padElements) 达到 32B 对齐。
    //
    // 官方 DataCopyPad 语义：当 blockLen + leftPadding + rightPadding 不满足 32B 对齐，
    // 且 leftPadding/rightPadding 均为 0 时，框架追加的 dummy 取"待搬运数据块的第一个元素值"，
    // 而不是 0。若依赖尾部为 0 做按块对齐的计算与归约，会把 Huber(input[0]-target[0]) 多算进结果。
    // 因此这里显式指定 rightPadding，使填充落在"已对齐 + isPad"的确定分支上，填入 paddingValue=0。
    // rightPadding 为 uint8_t 且官方约束其字节数不超过 32B：本算子补齐量最多 7 个 float 或 15 个 half，满足。
    template <typename LOCAL_T>
    __aicore__ inline void CopyGmToLocalAligned(LocalTensor<LOCAL_T> dst, GlobalTensor<LOCAL_T> src, uint64_t count,
                                                uint64_t padElements)
    {
        if (count == 0) {
            return;
        }
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(count * sizeof(LOCAL_T)), 0, 0, 0};
        DataCopyPadExtParams<LOCAL_T> padParams{true, 0, static_cast<uint8_t>(padElements),
                                               static_cast<LOCAL_T>(0)};
        DataCopyPad(dst, src, copyParams, padParams);
    }

    template <typename LOCAL_T>
    __aicore__ inline void CopyLocalToGmAligned(GlobalTensor<LOCAL_T> dst, LocalTensor<LOCAL_T> src, uint64_t count)
    {
        if (count == 0) {
            return;
        }
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(count * sizeof(LOCAL_T)), 0, 0, 0};
        DataCopyPad(dst, src, copyParams);
    }

    __aicore__ inline void ComputeHuberFloat(LocalTensor<float> out, LocalTensor<float> absDiff,
                                             LocalTensor<IoT> inputLocal, LocalTensor<IoT> targetLocal)
    {
        const int32_t count = static_cast<int32_t>(this->computeDataNum);
        if constexpr (kUpcast) {
            // FP16/BF16 先升精度到 FP32，再在 FP32 域相减，避免低精度相减的舍入损失。
            Cast(out, inputLocal, RoundMode::CAST_NONE, count);
            Cast(absDiff, targetLocal, RoundMode::CAST_NONE, count);
            AscendC::PipeBarrier<PIPE_V>();
            // e = input - target
            AscendC::Sub(out, out, absDiff, count);
            if constexpr (kQuantizeDiffToDtype) {
                // bfloat16 专属：把 e 量化回 bfloat16 网格，复刻 PyTorch CPU 语义（见类内常量注释）。
                // inputLocal 的内容已被上面的 Cast 消费完，可直接复用为中转缓冲，不额外占用 UB。
                AscendC::PipeBarrier<PIPE_V>();
                Cast(inputLocal, out, RoundMode::CAST_RINT, count);
                AscendC::PipeBarrier<PIPE_V>();
                Cast(out, inputLocal, RoundMode::CAST_NONE, count);
                AscendC::PipeBarrier<PIPE_V>();
            }
        } else {
            // float 路径直接从队列缓冲计算，消除两次 UB->UB 预拷贝。
            AscendC::Sub(out, inputLocal, targetLocal, count);
        }
        // 去掉中间 PipeBarrier：官方文档说算子工程默认开启自动同步（BiSheng 编译器自动插入）。
        // 手动 PipeBarrier 是冗余的，去掉后流水重叠更好。与官方已合入算子 celu_v2 一致（celu_v2 也手动加，但
        // 官方最佳实践文档建议依赖自动同步）。真机实测去掉后精度不变（UT + 200 泛化测例全过）。
        // |e|
        AscendC::Abs(absDiff, out, count);
        // m = min(|e|, delta)
        AscendC::Mins(out, absDiff, this->delta, count);
        // |e| - m (>= 0)
        AscendC::Sub(absDiff, absDiff, out, count);
        // m^2
        AscendC::Mul(out, out, out, count);
        // 0.5 * m^2
        AscendC::Muls(out, out, 0.5f, count);
        // delta * (|e| - m)
        AscendC::Muls(absDiff, absDiff, this->delta, count);
        // loss = 0.5 * m^2 + delta * (|e| - m)
        AscendC::Add(out, out, absDiff, count);
    }

    __aicore__ inline void CopyIn(uint32_t progress)
    {
        LocalTensor<IoT> inputLocal = inQueueInput.AllocTensor<IoT>();
        LocalTensor<IoT> targetLocal = inQueueTarget.AllocTensor<IoT>();
        // 补零到 computeDataNum，使按块对齐的计算区间尾部恒为 Huber(0-0)=0。
        const uint64_t padElements = this->computeDataNum - this->processDataNum;
        CopyGmToLocalAligned(inputLocal, inputGm[progress * this->tileDataNum], this->processDataNum, padElements);
        CopyGmToLocalAligned(targetLocal, targetGm[progress * this->tileDataNum], this->processDataNum, padElements);
        inQueueInput.EnQue(inputLocal);
        inQueueTarget.EnQue(targetLocal);
    }

    __aicore__ inline void Compute(uint32_t progress)
    {
        (void)progress;
        LocalTensor<IoT> inputLocal = inQueueInput.DeQue<IoT>();
        LocalTensor<IoT> targetLocal = inQueueTarget.DeQue<IoT>();
        LocalTensor<IoT> outputLocal = outQueueOutput.AllocTensor<IoT>();
        LocalTensor<float> absDiff = tmp2.Get<float>();

        if constexpr (kUpcast) {
            // upcast 路径：计算在 tmp1 进行，结果 Cast 回输出 dtype。
            LocalTensor<float> diff = tmp1.Get<float>();
            ComputeHuberFloat(diff, absDiff, inputLocal, targetLocal);
            Cast(outputLocal, diff, RoundMode::CAST_RINT, static_cast<int32_t>(this->computeDataNum));
        } else {
            // float 路径：直接计算到输出缓冲，消除输出 UB->UB 拷贝。
            ComputeHuberFloat(outputLocal, absDiff, inputLocal, targetLocal);
        }
        outQueueOutput.EnQue(outputLocal);
        inQueueInput.FreeTensor(inputLocal);
        inQueueTarget.FreeTensor(targetLocal);
    }

    __aicore__ inline void CopyOut(uint32_t progress)
    {
        LocalTensor<IoT> outputLocal = outQueueOutput.DeQue<IoT>();
        CopyLocalToGmAligned(outputGm[progress * this->tileDataNum], outputLocal, this->processDataNum);
        outQueueOutput.FreeTensor(outputLocal);
    }

    // 级联二叉树归约到 8 个部分和，然后以 Kahan 补偿求和累加到每核 8 槽累加器。
    //
    // alignLen 必须是 8 的倍数且 [processDataNum, alignLen) 区间已为 0 ——
    // 这由 DataCopyPad 的显式 rightPadding 补零 + 按块对齐的计算长度共同保证，
    // 因此不需要标量补零，也不需要 S<->V 的重 barrier。
    //
    // 为什么需要 Kahan：AscendOpTest 默认阈值对 FLOAT32 的容差与错误率均为 1e-4，
    // 且归约输出只有 1 个元素（错误率无法摊薄，超差即判失败）。tile 间朴素顺序累加的
    // 相对误差约为 tileNum * eps，在 1e8 量级元素时仅剩约 3 倍余量；Kahan 补偿把误差
    // 拉回 eps 量级，代价是每 tile 增加 4 条 8 元素向量指令（相对 tile 主体可忽略）。
    __aicore__ inline void ReduceSumTileAccum(LocalTensor<float>& val, uint64_t alignLen,
                                              LocalTensor<float>& accum, LocalTensor<float>& compensation,
                                              LocalTensor<float>& scratch, LocalTensor<float>& pong,
                                              LocalTensor<float>& naive)
    {
        // 归约链设计：先用硬件 BlockReduceSum 每步压缩 8 倍，长度降到一个 repeat 以下后
        // 再用级联 Add 收尾到 8 槽。
        //
        // 为什么不用纯级联二叉树：级联每步只压缩 2 倍，tile 长约 8192 时需约 10 步，
        // 且步间存在真实数据依赖，形成串行依赖链，造成向量流水气泡（实测 fp32 mean 用例
        // Task Duration 364.7us，而 max(aiv_vec 250.2us, aiv_mte2 232.8us) 下界为 250us）。
        // 改用 BlockReduceSum 后依赖链降为 8192→1024→128→16 共 3 步 + 1 步收尾 = 4 步，
        // 且总处理元素数从约 16384 降到约 9344。
        //
        // 官方依据：ReduceSum 文档指出其为软件仿真实现，"某些场景下性能可能不及直接使用
        // 硬件指令实现的 BlockReduceSum 和 WholeReduceSum 接口"；BlockReduceSum 的产品
        // 支持列表包含 Atlas A2 训练系列。
        //
        // BlockReduceSum 语义：每个 datablock（32B = 8 个 float）内二叉树求和得 1 个值；
        // 一个 repeat = 8 个 datablock = 64 个 float，输出 8 个值且连续占 1 个 datablock，
        // 故 dstRepStride=1、srcBlkStride=1、srcRepStride=8。
        // dst 与 src 不可重叠，因此用 pong 缓冲乒乓（传入的是本 tile 已消费完的 absDiff）。
        //
        // 不手工插入 PipeBarrier<PIPE_V>：算子工程默认开启自动同步，BiSheng 会按依赖自动插入。
        // 正确性由全量 97909 用例回归守护。
        if (alignLen == 0) {
            return;
        }

        // BlockReduceSum 一次只处理整数个 repeat（每 repeat 64 个 float），因此每一轮都必须
        // 显式处理不足一个 repeat 的尾部——否则 len/64 的整数除法会静默丢弃它
        // （例如 len=1000 时只处理 960 个，丢掉 40 个）。
        //
        // 尾部处理方式：把残余先用一条 Add 折叠进前段，而不是补零到 64 的倍数。
        // 补零方案会越界：kernel 在单 tile 覆盖本核数据时把 tile 缓冲收缩到
        // AlignUp(coreDataNum, ioElementsPerBlock)（bf16/fp16 为 16 元素、float 为 8 元素），
        // 该值不保证是 64 的倍数。例如 bf16 末核 coreDataNum=1000 时缓冲仅 1008 个 float，
        // 而补齐目标是 1024，会越过缓冲边界踩到相邻 UB。
        // 实测（N=33000/33008 末核元素数 %64!=0 vs N=32960/33024 %64==0）：
        // 前者 bf16 sum 出现 4~6/300 超差，后者 0/300——已据此定位并修复。
        //
        // 折叠的合规性：rest <= 56 < 64 <= whole，故 dst[0,rest) 与 src[whole,whole+rest)
        // 不重叠；rest 与 whole 均为 8 的倍数，两侧起始地址天然 32B 对齐。
        uint64_t len = alignLen;
        LocalTensor<float> src = val;
        LocalTensor<float> dst = pong;
        if constexpr (kUseHwBlockReduce) {
            while (len > 8) {
                if (len >= 64) {
                    const uint64_t whole = (len / 64) * 64;
                    const uint64_t rest = len - whole;
                    if (rest > 0) {
                        AscendC::Add<float>(src, src, src[whole], static_cast<int32_t>(rest));
                    }
                    AscendC::BlockReduceSum<float>(dst, src, static_cast<int32_t>(whole / 64), 64, 1, 1, 8);
                    len = whole / 8;
                    LocalTensor<float> tmp = src;
                    src = dst;
                    dst = tmp;
                } else {
                    // 余下不足一个 repeat，用级联 Add 收尾到 8 个部分和
                    const uint64_t half = ((len + 15) >> 4) << 3;
                    AscendC::Add<float>(src, src, src[half], static_cast<int32_t>(len - half));
                    len = half;
                }
            }
        } else {
            // 手写级联二叉树：每步长度减半，两两相加
            while (len > 8) {
                const uint64_t half = ((len + 15) >> 4) << 3;
                AscendC::Add<float>(src, src, src[half], static_cast<int32_t>(len - half));
                len = half;
            }
        }

        // 朴素累加（无补偿）：Inf/NaN 按 IEEE 正确传播，用于兜住非有限场景
        AscendC::Add<float>(naive, naive, src, 8);

        // Kahan 求和（逐槽并行）：y = val - c; t = accum + y; c = (t - accum) - y; accum = t
        AscendC::Sub<float>(scratch, src, compensation, 8);
        AscendC::Add<float>(src, accum, scratch, 8);
        AscendC::Sub<float>(compensation, src, accum, 8);
        AscendC::Sub<float>(compensation, compensation, scratch, 8);
        // accum = t（Adds 加 0 作为一条 UB->UB 的向量拷贝）
        AscendC::Adds<float>(accum, src, 0.0f, 8);
    }

    // 全部 tile 累加完成后逐槽收敛：朴素和非有限（Inf/NaN）时改用朴素和。
    // 只在每核所有 tile 结束后执行一次，8 次标量访问的开销可忽略。
    // 判据 nv - nv != 0：有限值得 0；±Inf 与 NaN 均得 NaN，而 NaN != 0 为真。
    __aicore__ inline void ResolveNonFiniteAccum(LocalTensor<float>& accum, LocalTensor<float>& naive)
    {
        AscendC::PipeBarrier<PIPE_ALL>();
        for (int32_t i = 0; i < REDUCE_SLOT_NUM; ++i) {
            const float nv = naive.GetValue(i);
            if (nv - nv != 0.0f) {
                accum.SetValue(i, nv);
            }
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    // 级联归约到 8 个部分和，再标量求和（仅 core0 一次性使用）。alignLen 必须是 8 的倍数。
    __aicore__ inline float ReduceSumTileToScalar(LocalTensor<float>& val, uint64_t alignLen)
    {
        if (alignLen == 0) {
            return 0.0f;
        }
        uint64_t currentLen = alignLen;
        while (currentLen > 8) {
            const uint64_t half = ((currentLen + 15) >> 4) << 3;
            const uint64_t rightLen = currentLen - half;
            AscendC::Add<float>(val, val, val[half], rightLen);
            currentLen = half;
        }

        AscendC::PipeBarrier<PIPE_ALL>();
        float tileSum = 0.0f;
        for (uint64_t i = 0; i < 8; ++i) {
            tileSum += val.GetValue(i);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        return tileSum;
    }

    __aicore__ inline void ComputeReduceAccumulate(uint32_t progress, LocalTensor<float>& accum,
                                                   LocalTensor<float>& compensation, LocalTensor<float>& scratch,
                                                   LocalTensor<float>& naive)
    {
        (void)progress;
        LocalTensor<IoT> inputLocal = inQueueInput.DeQue<IoT>();
        LocalTensor<IoT> targetLocal = inQueueTarget.DeQue<IoT>();
        LocalTensor<float> diff = tmp1.Get<float>();
        LocalTensor<float> absDiff = tmp2.Get<float>();

        ComputeHuberFloat(diff, absDiff, inputLocal, targetLocal);

        if constexpr (kUpcast && kQuantizeElemBeforeReduce) {
            // 对齐 PyTorch aten::huber_loss 语义：逐元素 loss 先量化到输出 dtype，再参与归约。
            //
            // PyTorch 的 huber_loss 是"先算 elementwise loss（输出与输入同 dtype），
            // 再对该 dtype 张量做 reduction"。实测（torch 2.10.0 CPU）：
            //   fp16, delta=10, input=[65504,1,1,1], target=0
            //   reduction=none -> [inf, 0.5, 0.5, 0.5]   (逐元素 loss 654990 溢出 fp16 -> inf)
            //   reduction=mean -> inf                    (对含 inf 的 fp16 张量求均值)
            // 若归约全程保持 FP32（此前实现），同一用例得到有限值 10232，与 PyTorch 不一致。
            // 除溢出场景外，bf16 也会因此产生 1 ulp 级别的系统性偏差（实测 639 个用例）。
            //
            // 因此这里插入一次 dtype 往返：FP32 -> IoT(CAST_RINT) -> FP32(CAST_NONE)。
            // inputLocal 在 ComputeHuberFloat 内已被 Cast 消费完，可直接复用为中转缓冲，
            // 不额外占用 UB。溢出元素在往返后成为 Inf，随累加自然传播，与 PyTorch 一致。
            const int32_t count = static_cast<int32_t>(this->computeDataNum);
            AscendC::PipeBarrier<PIPE_V>();
            Cast(inputLocal, diff, RoundMode::CAST_RINT, count);
            AscendC::PipeBarrier<PIPE_V>();
            Cast(diff, inputLocal, RoundMode::CAST_NONE, count);
            AscendC::PipeBarrier<PIPE_V>();
        }

        // 归约长度对齐到 8：ioElementsPerBlock 至少为 8，因此 [processDataNum, alignLen) 已为 0。
        // absDiff 在 ComputeHuberFloat 内已消费完，此处复用为 BlockReduceSum 的乒乓缓冲。
        ReduceSumTileAccum(diff, AlignUpValue(this->processDataNum, FLOAT_ELEMENTS_PER_BLOCK), accum, compensation,
                           scratch, absDiff, naive);

        inQueueInput.FreeTensor(inputLocal);
        inQueueTarget.FreeTensor(targetLocal);
    }

    // mean 除以元素总数；空张量遵循 PyTorch 语义返回 NaN（sum 保持 0）。
    __aicore__ inline float ApplyReductionScale(float totalSum)
    {
        if (this->reduction != 1) {
            return totalSum;
        }
        if (this->totalDataNum == 0) {
            return QuietNaNValue();
        }
        return totalSum / static_cast<float>(static_cast<int64_t>(this->totalDataNum));
    }

    __aicore__ inline void StoreReductionResult(float totalSum)
    {
        LocalTensor<IoT> outBuf = scalarOutBuf.Get<IoT>();
        if constexpr (kUpcast) {
            outBuf.SetValue(0, FromFloatValue<IoT>(totalSum));
        } else {
            outBuf.SetValue(0, totalSum);
        }
        // 标量写入 UB 后由 MTE3 读出，需等待标量流水完成。
        AscendC::PipeBarrier<PIPE_ALL>();
        // 经 DataCopyPad(MTE3) 直写 GM。GlobalTensor::SetValue 只更新核内 DCache，
        // 必须额外配 DataCacheCleanAndInvalid 才能落到 GM；这里改走 MTE3 从根上规避一致性问题。
        CopyLocalToGmAligned(outputGm, outBuf, 1);
    }

    __aicore__ inline void GlobalReduction()
    {
        LocalTensor<float> accum = reduceAccumBuf.Get<float>();
        if (this->coreNum <= 1) {
            AscendC::PipeBarrier<PIPE_ALL>();
            float totalSum = 0.0f;
            for (uint32_t i = 0; i < 8U; ++i) {
                totalSum += accum.GetValue(i);
            }
            AscendC::PipeBarrier<PIPE_ALL>();
            StoreReductionResult(ApplyReductionScale(totalSum));
            return;
        }

        // 局部和落盘：与 smooth_l1_loss_v2 完全一致——PipeBarrier → DataCopy → SyncAll()，
        // smooth_l1_loss_v2 用无参硬同步 SyncAll()，无 KERNEL_TASK_TYPE 声明，910B3 上正常工作。
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::DataCopy(workspaceGm[AscendC::GetBlockIdx() * 8ULL], accum, 8U);
        AscendC::SyncAll();

        if (AscendC::GetBlockIdx() != 0) {
            return;
        }

        LocalTensor<float> allCoreSums = crossCoreReduceBuf.Get<float>();
        AscendC::DataCopy(allCoreSums, workspaceGm, this->totalReduceCount);
        AscendC::PipeBarrier<PIPE_ALL>();

        // 向量级联归约（每核 8 float 槽全部参与逐槽 Kahan 累加，均为有效部分和）。
        const float globalSum = ReduceSumTileToScalar(allCoreSums, this->coreNum * 8ULL);
        StoreReductionResult(ApplyReductionScale(globalSum));
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueInput;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueTarget;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueOutput;
    TBuf<QuePosition::VECCALC> tmp1;
    TBuf<QuePosition::VECCALC> tmp2;
    TBuf<QuePosition::VECCALC> reduceAccumBuf;
    TBuf<QuePosition::VECCALC> crossCoreReduceBuf;
    TBuf<QuePosition::VECCALC> scalarOutBuf;
    GlobalTensor<IoT> inputGm;
    GlobalTensor<IoT> targetGm;
    GlobalTensor<IoT> outputGm;
    GlobalTensor<float> workspaceGm;
    uint64_t workspaceFloatOffset = 0;
    uint64_t coreDataNum = 0;
    uint64_t tileNum = 0;
    uint64_t tileDataNum = 0;
    uint64_t tailDataNum = 0;
    uint64_t processDataNum = 0;
    uint64_t computeDataNum = 0;
    uint64_t ioElementsPerBlock = 1;
    uint64_t totalDataNum = 0;
    uint64_t coreNum = 0;
    uint32_t totalReduceCount = 0;
    uint32_t blockBytes = 0;
    float delta = 1.0f;
    int32_t reduction = 1;
};
} // namespace NsHuberLoss
#endif
