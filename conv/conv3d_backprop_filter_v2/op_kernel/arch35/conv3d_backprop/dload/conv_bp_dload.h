/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef CONV_BP_DLOAD_H
#define CONV_BP_DLOAD_H

#include "conv_bp_dload_config.h"
#include "conv_bp_dload_compute.h"
#include "../util/conv_bp_common_data_blocks.h" // 蛇形分核 BlockIterator（原空壳转发头已删除）

namespace BpDLoad {

// DLoad 顶层串联类：DLoadCompute（单块 K 全载计算）+ 蛇形分核块走位（BpUtils::BlockIterator）。
// 调用契约（顺序不可变；三个 GM 地址均裸传，调用侧不构造 GlobalTensor）：
//   1. Init 一次：fmapGm/dyGm + config + blockNum（0 = GetBlockNum()；直调/UT 场景
//      <<<blockNum>>> 寄存器可能未按 aclnn 语义填充，显式传入更稳）
//   2. Process 一次：yGm（[cout][cin][dhwK] 全局 ND，恒 fp32），内部完成全部块循环
//   3. End 必须调用：消费背压残留 Set，否则残留 flag 污染同核后续 kernel
// kStreamK（TPL_DLOAD_STREAMK 实例：主轮全量 + 尾轮切K，块走位拆两段——主轮（flatten < calRound*coreNum）单核单块、batch 全量、
// fixpipe 直写（与不切K逐位一致）；尾轮（tailCnt=totalCnt%coreNum 块，host 准入
// tailCnt≤coreNum/2 时由主轮迭代 onlyIterMainBlocks 让出）每块由
// coreStreamK(=coreNum/tailCnt) 个核共块，各核消费 batch 等份
// [kIdx*CeilDiv(batch,coreStreamK), +len)（dout 恒全量——DLoad 的 L1 批驻留布局下按批
// 切分 GM 流量成对中性、dk 段 init/pad 逻辑与全量路径完全一致），块尾 fixpipe 随路
// atomic 累加到同一 y 区，依赖入口清零（Conv3dDwInitOutput）。calRound==0
// （totalCnt<coreNum）时主轮为空、全部块走尾轮切K（全量切特例，对齐主模板 calRound==0
// 分支）；尾轮空闲核未过半（GetTailBlockCnt()==0，含 host 准入外防御 shape）时主轮迭代
// 已消费全部块、无尾轮工作。blockDim=coreNum（host 恒 usedCoreNum=0），主轮尾轮同
template <typename SrcT, bool kStreamK = false>
class ConvBackpropFilterDLoad {
public:
    inline __aicore__ void Init(GM_ADDR fmapGm, GM_ADDR dyGm, const DLoadConfig& config, uint32_t blockNum = 0)
    {
        config_ = config;
        blockNum_ = blockNum;
        // batch 窗口默认全量 [0, batch)：主轮块直接用；尾轮块由 Process 按 kIdx 改写本核
        // 等份（odd batch 时首核取 ceil、其余取 floor，与 host 侧 singleCoreBatchDout 口径一致）
        config_.batchStart = 0;
        config_.batchCnt = config_.shape.batch;
        // GM 地址即用即传（compute 类自持 GlobalTensor）
        AscendC::GlobalTensor<SrcT> fmap;
        fmap.SetGlobalBuffer(reinterpret_cast<__gm__ SrcT*>(fmapGm));
        AscendC::GlobalTensor<SrcT> dy;
        dy.SetGlobalBuffer(reinterpret_cast<__gm__ SrcT*>(dyGm));
        computer_.Init(fmap, dy, config_);
    }

    inline __aicore__ void Process(GM_ADDR yGm)
    {
        // 纯 Cube 模板：AIV 核直接跳出（块循环不得在 AIV 上执行）
        if ASCEND_IS_AIV {
            return;
        }
        y_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(yGm));
        const uint32_t coreNum = blockNum_ != 0 ? blockNum_ : static_cast<uint32_t>(AscendC::GetBlockNum());
        // 蛇形分核（IterDir=CIN：cout 块沿拓扑 H、cin 块沿 W，L2 友好）；空块跳过
        // （valid=false 时 length=0，IterateK 不调用，事件链不受影响）。kStreamK 实例
        // onlyIterMainBlocks=true：尾轮块让出主轮迭代、由下方切K分核消费
        auto blockIter = BpUtils::BlockIterator<BpUtils::BlockIterDirection::CIN>::Create(
            kStreamK, config_.shape.cout, config_.shape.cin, config_.tiling.singleShapeAligned16Cout,
            config_.tiling.singleShapeAligned16Cin, coreNum);
        while (blockIter.More()) {
            BpUtils::CoutCinRange cRange;
            if (blockIter.GetLocalBlock(cRange)) {
                // 主轮：batch 全量（Init 已置 [0, batch)）、单写直写
                computer_.IterateK(config_, cRange, y_, CalcYBase(cRange), false);
            }
            blockIter.Next();
        }
        if constexpr (!kStreamK) {
            return;
        }
        TailIterate(blockIter, coreNum);
    }

    inline __aicore__ void End() { computer_.End(); }

private:
    // 尾轮切K分发：tailSlot（核号/coreStreamK）为尾块序、kIdx（核号%coreStreamK）为 batch
    // 份序；尾块 flatten = mainCnt + tailSlot（主轮让出的连续尾区，与主轮同一蛇形拓扑）。
    // GetTailBlockCnt() 为 0（无尾轮，或尾轮空闲核未过半被主轮迭代消费——防御 host 准入
    // 外 shape）时无尾轮工作；tailCnt≤coreNum/2 保证 coreStreamK≥2
    inline __aicore__ void TailIterate(const BpUtils::BlockIterator<BpUtils::BlockIterDirection::CIN>& blockIter,
                                       uint32_t coreNum)
    {
        const uint32_t tailCnt = blockIter.GetTailBlockCnt();
        if (tailCnt == 0) {
            return;
        }
        const uint32_t coreStreamK = coreNum / tailCnt;
        const uint32_t coreId = BpUtils::AicCoreId();
        const uint32_t tailSlot = coreId / coreStreamK;
        if (tailSlot >= tailCnt) {
            return; // 尾轮空闲核（tailCnt*coreStreamK<coreNum 时存在，如 64 核 tailCnt=30）
        }
        const uint32_t totalCnt = blockIter.GetSwizzleTopology().TotalCnt();
        BpUtils::CoutCinRange cRange;
        if (!BpUtils::GetBlockFromSwizzle2DFlatten<BpUtils::BlockIterDirection::CIN>(
                blockIter.GetSwizzleTopology(), totalCnt - tailCnt + tailSlot,
                config_.tiling.singleShapeAligned16Cout, config_.tiling.singleShapeAligned16Cin,
                config_.shape.cout, config_.shape.cin, cRange)) {
            return;
        }
        // batch 等份切片：本核份 [kIdx*CeilDiv(batch,coreStreamK), +len)；host 准入
        // batch≥coreStreamK 保证份内非空，防御空份（bStart 越界/长度 0）直接跳过
        const uint32_t batchSeg = Ops::Base::CeilDiv(config_.shape.batch, coreStreamK);
        const uint32_t bStart = (coreId % coreStreamK) * batchSeg;
        if (bStart >= config_.shape.batch) {
            return;
        }
        config_.batchStart = bStart;
        config_.batchCnt = AscendC::Std::min(batchSeg, config_.shape.batch - bStart);
        // 尾轮：batch 等份、随路 atomic 累加（共块另一核写互补份，和即终值）
        computer_.IterateK(config_, cRange, y_, CalcYBase(cRange), true);
    }

    // 本块 y 基址 = coutIdx*cin*dhwK + cinIdx*dhwK（生产布局，与 host golden 同式）
    inline __aicore__ uint64_t CalcYBase(const BpUtils::CoutCinRange& cRange) const
    {
        const uint32_t dhwk = config_.shape.dk * config_.shape.hk * config_.shape.wk;
        return static_cast<uint64_t>(cRange.coutIdx) * config_.shape.cin * dhwk +
               static_cast<uint64_t>(cRange.cinIdx) * dhwk;
    }

    DLoadConfig config_ = {};
    uint32_t blockNum_ = 0;
    AscendC::GlobalTensor<float> y_; // y 输出恒 fp32
    DLoadCompute<SrcT> computer_;
};

} // namespace BpDLoad
#endif // CONV_BP_DLOAD_H
