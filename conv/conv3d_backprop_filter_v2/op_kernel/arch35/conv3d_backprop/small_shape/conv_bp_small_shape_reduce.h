/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the License).
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file conv_bp_small_shape_reduce.h
 * \brief ReduceOut模块（N>=3核间切K的AIV确定性归约）：每tile的N个AIC各将本核部分和
 *        紧凑落盘到workspace slot[tile*N+i]（见StoreOutWs），本模块在AIV侧按固定slot顺序
 *        （0..N-1）累加出y——同一y元素每次运行累加顺序恒定，结果逐位确定；且每元素恰由
 *        其行归属AIV单次写出（无atomic）。
 * 同步纪律（与主模板streamk确定性路径同构）：
 *   AIC侧（串联类Process尾部）：M_FIX→fixpipe落盘→SetFlag4+WaitFlag4（全AIC栅栏，PIPE_FIX
 *   保证Set晚于fixpipe完成）→SetFlag8(MODE2定向通知)；
 *   AIV侧（本模块入口）：WaitFlag8(MODE2,PIPE_MTE2)——任意AIV开读时全部slot恒就绪。
 *   全部AIV（含空行段者）都执行WaitFlag8，flag纪律与AIC侧Set次数配对，不悬空。
 * 行分段：tile的mLen个dn行按piece均分认领（行归属唯一）；
 *   3510（AIC:AIV=1:2）：piece=(block_idx%N)*2+GetSubBlockIdx()，共2N片；
 *   其余arch（1:1）：piece=block_idx%N，共N片。
 *   AIV的block_idx与配对AIC一致（子块模型，主模板AIV路径同款事实），tile=block_idx/N。
 * 分块流水（每rowsPerIt行）：MTE2读slot0→acc；逐slot MTE2读tmp→Add(acc,tmp)（V/MTE2乒乓）；
 * MTE3写y（dhwK==1行内ciSlice连续；否则ciSlice块×hwK、块距dhwK）；事件对Set/Wait逐段配对。
 * ws读/y写均走DataCopyPad<Compact>（尾块ciSlice可非16对齐）。
 */

#ifndef CONV_BP_SMALL_SHAPE_REDUCE_H
#define CONV_BP_SMALL_SHAPE_REDUCE_H

#include "conv_bp_small_shape_config.h"

namespace BpSmallShape {

// 确定性归约：仅kSplit2Core且ctx.kSplitCoreNum>=3时由wrapper调用（AIV侧）
template <typename SrcT>
__aicore__ inline void ReduceOut(const SmallShapeCtx<SrcT>& ctx)
{
    // 等全部AIC落盘完成（AIC侧SetFlag8前经flag4全AIC栅栏，见串联类Process）
    CrossCoreWaitFlag<SS_DET_SYNC_MODE2, PIPE_MTE2>(SS_DET_AIC_NOTIFY_FLAG);

    const uint32_t coreSplitNum = ctx.kSplitCoreNum; // N（>=3，wrapper保证）
    const uint32_t mLen = ctx.mLen;
    const uint32_t nLen = ctx.nLen;
    if (mLen == 0 || nLen == 0) {
        return; // 防御：tile段为0无归约工作（flag8已消费，不破坏flag纪律）
    }

    // 行分段认领（行归属唯一→y每元素恰单次写出）
    uint32_t pieceCnt = coreSplitNum;
    uint32_t piece = block_idx % coreSplitNum;
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
    pieceCnt = coreSplitNum * 2;
    piece = (block_idx % coreSplitNum) * 2 + static_cast<uint32_t>(GetSubBlockIdx());
#endif
    const uint32_t rowBegin = CeilDivU64(static_cast<uint64_t>(piece) * mLen, pieceCnt);
    const uint32_t rowEnd = CeilDivU64((static_cast<uint64_t>(piece) + 1) * mLen, pieceCnt);
    if (rowBegin >= rowEnd) {
        return; // 行数少于piece数：空段仅消费flag后退出
    }

    // 本tile的N个slot基址：block[tile*N+i]（block_idx=N*tile+kCoreIdx，与AIC侧落盘一致）
    const uint64_t tileBlockBase = static_cast<uint64_t>(block_idx / coreSplitNum) * coreSplitNum;

    const uint32_t rowsPerIt = (SS_REDUCE_CHUNK / nLen > 0) ? SS_REDUCE_CHUNK / nLen : 1;
    TPipe pipe;
    TBuf<TPosition::VECIN> accBuf;
    TBuf<TPosition::VECIN> tmpBuf;
    pipe.InitBuffer(accBuf, SS_REDUCE_CHUNK * sizeof(float));
    pipe.InitBuffer(tmpBuf, SS_REDUCE_CHUNK * sizeof(float));
    auto acc = accBuf.Get<float>();
    auto tmp = tmpBuf.Get<float>();

    DataCopyExtParams cpPad = {};
    DataCopyPadExtParams<float> cpExt = {}; // isPad=false：Compact语义，无左右填充
    DataCopyExtParams yPad = {};
    cpPad.blockCount = 1;
    cpPad.srcStride = 0;
    cpPad.dstStride = 0;
    yPad.srcStride = 0;
    if (ctx.dhwK == 1) {
        yPad.blockCount = 1;
        yPad.blockLen = ctx.ciSlice * sizeof(float); // 行内ciSlice连续（hwK==1）
        yPad.dstStride = 0;
    } else {
        yPad.blockCount = ctx.ciSlice;
        yPad.blockLen = ctx.hwK * sizeof(float);
        yPad.dstStride = (ctx.dhwK - ctx.hwK) * sizeof(float);
    }

    for (uint32_t r = rowBegin; r < rowEnd; r += rowsPerIt) {
        const uint32_t rows = (r + rowsPerIt <= rowEnd) ? rowsPerIt : (rowEnd - r);
        const uint32_t cnt = rows * nLen;
        cpPad.blockLen = cnt * sizeof(float);
        // 固定slot顺序累加：acc=slot0，acc+=slot_i（i=1..N-1），顺序恒定→逐位确定
        DataCopyPad<float, PaddingMode::Compact>(acc, ctx.wsGm[tileBlockBase * SS_CUBE_WORKSPACE + r * nLen],
                                                  cpPad, cpExt);
        for (uint32_t i = 1; i < coreSplitNum; i++) {
            DataCopyPad<float, PaddingMode::Compact>(
                tmp, ctx.wsGm[(tileBlockBase + i) * SS_CUBE_WORKSPACE + r * nLen], cpPad, cpExt);
            SetFlag<HardEvent::MTE2_V>(0);
            WaitFlag<HardEvent::MTE2_V>(0);
            Add(acc, acc, tmp, cnt);
            SetFlag<HardEvent::V_MTE2>(0);
            WaitFlag<HardEvent::V_MTE2>(0); // V读毕tmp，下轮MTE2可覆写
        }
        SetFlag<HardEvent::MTE2_V>(0);
        WaitFlag<HardEvent::MTE2_V>(0); // 首个acc读入完成（与tmp同MTE2队列）
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0); // Add结果对MTE3可见

        // 逐行写y（行内布局与StoreOutWs紧凑布局互逆）：
        //   dhwK==1：行=ciSlice连续（y行距cin）；否则行=ciSlice块×hwK、块距dhwK（y行距cin*dhwK）
        const bool isDkOne = ctx.dhwK == 1;
        for (uint32_t rr = 0; rr < rows; rr++) {
            const uint32_t dn = r + rr;
            if (isDkOne) {
                DataCopyPad<float, PaddingMode::Compact>(ctx.yGm[ctx.yBase + dn * ctx.cfg.cin], acc[rr * nLen],
                                                          yPad);
            } else {
                DataCopyPad<float, PaddingMode::Compact>(
                    ctx.yGm[ctx.yBase + dn * ctx.cfg.cin * ctx.dhwK], acc[rr * nLen], yPad);
            }
        }
        SetFlag<HardEvent::MTE3_MTE2>(0);
        WaitFlag<HardEvent::MTE3_MTE2>(0); // MTE3读毕acc，下轮MTE2可覆写acc
    }
}

} // namespace BpSmallShape

#endif // CONV_BP_SMALL_SHAPE_REDUCE_H
