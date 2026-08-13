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
 * \file conv_bp_sub_func_load_gm_to_l1a.h
 * \brief
 */

#ifndef CONV3D_BP_INPUT_SUB_FUNC_LOAD_GM_TO_L1A_ADVANCE_H
#define CONV3D_BP_INPUT_SUB_FUNC_LOAD_GM_TO_L1A_ADVANCE_H

#include "conv_bp_input_sub_func_utils.h"
#include "conv_bp_input_sub_func_index_calc.h"
#include "conv_bp_input_sub_func_load_gm_to_l1.h"

using AscendC::DivCeil;
using AscendC::Dn2NzParams;
using AscendC::GlobalTensor;
using AscendC::LocalTensor;
using AscendC::Nd2NzParams;

namespace Convolution3DBackpropFunc {
// 设置fmatrix参数
template <class Intf>
static __aicore__ inline void CalcSetFmatrixParams(Intf* self, uint32_t fmapH, uint32_t fmapW)
{
    // W
    self->ctx.load3d_.l1W = fmapW;
    // H
    self->ctx.load3d_.l1H = fmapH;
    // 设置pad, pad列表[left, right, top, down], 默认是0, 范围[0, 255]
    if constexpr (Intf::conv3dConfig.kernelSplitMode == TPL_SPLIT_KERNEL_HW) {
        uint32_t splitIndex = self->ctx.splitHIndex_ * self->ctx.tiling_->strideW + self->ctx.splitWIndex_;
        self->ctx.load3d_.padList[0] = self->ctx.subPadLeftList_[splitIndex] < 0 ?
                                           0 :
                                           self->ctx.subPadLeftList_[splitIndex];
        self->ctx.load3d_.padList[1] = self->ctx.subPadRightList_[splitIndex] < 0 ?
                                           0 :
                                           self->ctx.subPadRightList_[splitIndex];
        if (self->ctx.curHoIdx_ < 0) {
            self->ctx.load3d_.padList[2] = self->ctx.subPadUpList_[splitIndex] < 0 ?
                                               0 :
                                               self->ctx.subPadUpList_[splitIndex];
        } else {
            self->ctx.load3d_.padList[2] = 0;
        }
    } else {
        if (self->ctx.tiling_->backpropPadLeft < 0) {
            self->ctx.load3d_.padList[0] = DivCeil(abs(self->ctx.tiling_->backpropPadLeft),
                                                   self->ctx.tiling_->strideW) *
                                               self->ctx.tiling_->strideW +
                                           self->ctx.tiling_->backpropPadLeft;
        } else {
            self->ctx.load3d_.padList[0] = self->ctx.tiling_->backpropPadLeft;
        }

        if (self->ctx.tiling_->backpropPadRight < 0) {
            uint32_t woExpand = ((self->ctx.tiling_->wo - 1) * self->ctx.tiling_->strideW) + 1;
            uint32_t woEnd = DivCeil((woExpand + self->ctx.tiling_->backpropPadRight), self->ctx.tiling_->strideW);
            self->ctx.load3d_.padList[1] = woExpand + self->ctx.tiling_->backpropPadRight -
                                           ((woEnd - 1) * self->ctx.tiling_->strideW + 1);
        } else {
            self->ctx.load3d_.padList[1] = self->ctx.tiling_->backpropPadRight;
        }

        if (self->ctx.curHoIdx_ < 0) {
            self->ctx.load3d_.padList[2] = abs(self->ctx.curHoIdx_);
        } else {
            self->ctx.load3d_.padList[2] = 0;
        }

        if constexpr (Intf::conv3dConfig.loadB1Condition == TPL_GM_TO_L1_NO_HK_WK) {
            self->ctx.load3d_.padList[0] = self->ctx.curWoLeftIdx_ < 0 ? abs(self->ctx.curWoLeftIdx_) : 0;
            self->ctx.load3d_.padList[1] = self->ctx.curWoRightIdx_ > 0 ? abs(self->ctx.curWoRightIdx_) : 0;
        }
    }
    self->ctx.load3d_.padList[3] = 255;
}

template <class Intf, bool ksCoutFullLoad>
static __aicore__ inline void CalcCurCoutSizeA1(Intf* self, const uint64_t kIdx, const uint32_t curCoutIdx,
                                                uint32_t& curCoutSize)
{
    if constexpr (Intf::conv3dConfig.kernelSplitMode == TPL_SPLIT_KERNEL_HW) {
        if (ksCoutFullLoad) { // cout全载场景
            curCoutSize = self->ctx.tiling_->singleCoreCout;
            return;
        }
    }

    // 考虑到Preload的场景，L1的载入量要根据传入的KIdx确定，不能使用全局变量
    uint32_t kaL1Size = 0;
    if (unlikely(kIdx >= self->ctx.kIterStepKaTail)) {
        kaL1Size = (self->ctx.stepKaTail - 1) * self->ctx.tiling_->baseK + self->ctx.tailK_;
    } else {
        kaL1Size = self->ctx.curStepKa_ * self->ctx.tiling_->baseK;
    }
    if constexpr (Intf::conv3dConfig.enableC04Flag) {
        curCoutSize = C04_COUT_SIZE;
    } else {
        curCoutSize = DivHkWk<Intf>(self, kaL1Size);
    }

    if (self->ctx.enableSplitK_) {
        uint32_t coutRemain = self->ctx.singleShapeCout_ - (curCoutIdx - self->ctx.curCoutStartIdx_);
        curCoutSize = curCoutSize < coutRemain ? curCoutSize : coutRemain;
    } else {
        curCoutSize = (curCoutSize < self->ctx.singleShapeCout_ - curCoutIdx) ?
                          curCoutSize :
                          (self->ctx.singleShapeCout_ - curCoutIdx);
    }
}

template <class Intf>
static __aicore__ inline void CalcRealWo4KernelSplit(Intf* self, uint32_t& realWo)
{
    uint32_t splitIndex = self->ctx.splitHIndex_ * self->ctx.tiling_->strideW + self->ctx.splitWIndex_;
    if (self->ctx.tiling_->hk == 4 || self->ctx.tiling_->hk == 2) { // 4: kernel size 4*4 2: kernel size 2*2
        if ((self->ctx.tiling_->wi & 0x1) == 1) {
            if (self->ctx.subPadLeftList_[splitIndex] < 0) {
                --realWo;
            }
        } else {
            --realWo;
        }
    } else if (self->ctx.tiling_->hk == 3) { // 3: kernel size 3*3
        if (self->ctx.subPadLeftList_[splitIndex] < 0) {
            --realWo;
        }
    }
}

template <class Intf>
static __aicore__ inline void CalcCurHoSize4KernelSplit(Intf* self, uint32_t curDoutIdx, int64_t curOriHoIdx,
                                                        uint64_t woOffset, uint32_t realWo, uint32_t& curHoSize)
{
    bool isLastTail = (self->ctx.curBatchCoreIdx_ == self->ctx.tiling_->batch - 1) &&
                      (curDoutIdx == self->ctx.tiling_->dout - 1);
    if (isLastTail && curHoSize > 0) {
        uint64_t curStartHoWo = static_cast<uint64_t>(self->ctx.curHoStartIdx_) * self->ctx.tiling_->wo;
        // 反向leftpad为0的场景下，根据dn2nz的参数计算该指令在howo方向上的总偏移量
        // dn2nz指令在howo的偏移：源地址偏移（hoOffset+woOffset）+ 搬移矩阵的偏移（第一个矩阵的列数 + 后续矩阵数量*wo）
        uint64_t dn2nzHoWo = curOriHoIdx * self->ctx.tiling_->wo + woOffset + realWo +
                             static_cast<uint64_t>(self->ctx.tiling_->wo) * (curHoSize - 1);
        int64_t extraHoWo = curStartHoWo + dn2nzHoWo - self->ctx.hoWo_;
        // 最后一个尾块的场景下，如果在howo方向上有额外的偏移，需要减小curHoSize防止多余的搬运
        if (extraHoWo > 0) {
            curHoSize -= extraHoWo / self->ctx.tiling_->wo;
        }
    }
}

template <class Intf, bool ksCoutFullLoad>
static __aicore__ inline void CalcLoadToA1Dn2NzParams4KernelSplit(Intf* self, uint32_t kIdx, Dn2NzParams& dn2NzParams,
                                                                  uint32_t curDoutIdx, int64_t& curOriHoIdx,
                                                                  uint64_t& woOffset)
{
    // 功能：为 HW kernel-split 路径计算 out_backprop(GM) -> A1 的 Dn2Nz 搬运参数。
    //
    // 两套坐标需要区分：
    // 1. tiling_->backpropPad* 是整个反向卷积换算后的内部 pad；负值表示中间展开数据需要裁边。
    // 2. subPad*List_ 是当前 H/W 子 kernel 的实际 pad；不同子 kernel 的裁边量可能不同。
    // 因此不能只用全局 backpropPadLeft 推导一次源地址，必须按 splitIndex 计算当前子 kernel 的
    // leftCrop/rightCrop，并同步修改 GM 起始列和每行有效宽度。
    uint32_t curHoSize = self->ctx.curHoSize_;
    uint32_t realWo = self->ctx.tiling_->wo;
    // splitIndex 将二维子 kernel 坐标 (splitHIndex_, splitWIndex_) 映射到各 subPad 数组。
    uint32_t splitIndex = self->ctx.splitHIndex_ * self->ctx.tiling_->strideW + self->ctx.splitWIndex_;
    if (self->ctx.tiling_->backpropPadUp == 0) {
        if (self->ctx.subPadUpList_[splitIndex] < 0) {
            // subPadUp<0 表示当前子 kernel 顶部存在无效行；向下移动实际 H 起点以跳过该区域。
            curOriHoIdx -= self->ctx.subPadUpList_[splitIndex];
        }
    }
    // =============================================================================================
    // 【修复前原写法｜OLD｜仅供对照，不参与编译】
    // OLD | if (self->ctx.tiling_->backpropPadLeft == 0) {
    // OLD |     if (self->ctx.subPadLeftList_[splitIndex] < 0) {
    // OLD |         woOffset -= self->ctx.subPadLeftList_[splitIndex];
    // OLD |     }
    // OLD |     CalcRealWo4KernelSplit(self, realWo);
    // OLD | }
    // OLD | 问题：全局 backpropPadLeft/Right<0 时不会进入这段逻辑，既没有移动当前子 kernel
    // OLD |       的 GM 起始列，也没有扣除左右裁掉的列数。
    // 【修复后现用代码｜NEW｜从下一行开始】
    // =============================================================================================
    // 任一侧全局 W backprop pad 为负，即进入 W 裁边场景。
    bool isNegativeWPad =
        self->ctx.tiling_->backpropPadLeft < 0 || self->ctx.tiling_->backpropPadRight < 0;
    if (isNegativeWPad) {
        // subPad 为负时，其绝对值是当前子 kernel 在 out_backprop 坐标中需要裁掉的列数。
        // subPad 非负的一侧无需裁剪，对应 crop 取 0。
        uint32_t leftCrop = self->ctx.subPadLeftList_[splitIndex] < 0 ?
                                static_cast<uint32_t>(-self->ctx.subPadLeftList_[splitIndex]) :
                                0;
        uint32_t rightCrop = self->ctx.subPadRightList_[splitIndex] < 0 ?
                                 static_cast<uint32_t>(-self->ctx.subPadRightList_[splitIndex]) :
                                 0;
        // 左裁剪改变本行 GM 起始列；左右裁剪共同缩短本行真正需要搬运的宽度。
        woOffset += leftCrop;
        realWo -= leftCrop + rightCrop;
    } else if (self->ctx.tiling_->backpropPadLeft == 0) {
        // 保留既有 backpropPadLeft==0 分支：按子 kernel 跳过无效列并计算有效 W。
        if (self->ctx.subPadLeftList_[splitIndex] < 0) {
            woOffset -= self->ctx.subPadLeftList_[splitIndex];
        }
        CalcRealWo4KernelSplit(self, realWo);
    }

    uint32_t curCoutIdx = DivHkWk<Intf>(self, kIdx * self->ctx.tiling_->baseK);
    uint32_t curCoutSize = 0;
    CalcCurCoutSizeA1<Intf, ksCoutFullLoad>(self, kIdx, curCoutIdx, curCoutSize);
    CalcCurHoSize4KernelSplit(self, curDoutIdx, curOriHoIdx, woOffset, realWo, curHoSize);
    // =============================================================================================
    // 【修复前原写法｜OLD｜仅供对照，不参与编译】
    // OLD | // 目前只支持各方向pad相等，只判断左pad，简化计算，kernel=1*1 只需要搬第一块子dedy，不用分开搬运
    // OLD | if (self->ctx.tiling_->backpropPadLeft == 0 &&
    // OLD |     (self->ctx.tiling_->wk != 1 || self->ctx.tiling_->hk != 1)) {
    // OLD |     // 下方 dn2NzParams 的逐行搬运参数与现代码相同。
    // OLD | } else {
    // OLD |     // 负 W pad 会错误落到这里，按 dnNum=1、nValue=curHoSize*realWo 连续搬运。
    // OLD | }
    // 【修复后现用代码｜NEW｜从下一行开始】
    // =============================================================================================
    // W 方向裁剪后，GM 中相邻有效行并不连续：本行有效尾部与下一行有效头部之间还隔着
    // 被裁掉的列。此时必须把每个 H 行描述为一个独立 Dn 矩阵，并用原始 wo 作为源行跨度。
    // 如果仍使用 dnNum=1、nValue=curHoSize*realWo 连续搬运，源起点右移后会跨越真实行边界，
    // 将上一行尾部和下一行头部拼错；这正是对称 W pad>=2 时出现全宽精度错误的原因。
    // backpropPadLeft==0 且 kernel 非 1x1 时继续沿用原有逐行逻辑，用于跳过子 kernel 脏数据。
    bool needRowByRowCopy = isNegativeWPad ||
                             (self->ctx.tiling_->backpropPadLeft == 0 &&
                              (self->ctx.tiling_->wk != 1 || self->ctx.tiling_->hk != 1));
    if (needRowByRowCopy) {
        // 每个 H 行搬一个 Dn 矩阵；每行只搬 realWo 个有效 W 元素。
        dn2NzParams.dnNum = curHoSize;
        dn2NzParams.nValue = realWo;
        dn2NzParams.dValue = curCoutSize;
        // 下一源行仍按 GM 原始整行宽度 wo 前进，不能按裁剪后的 realWo 前进。
        dn2NzParams.srcDnMatrixStride = self->ctx.tiling_->wo;
        dn2NzParams.srcDValue = self->ctx.doHoWo_;
        // A1 中只保存有效区域，所以目的布局按 curHoSize*realWo 紧凑排列。
        dn2NzParams.dstNzC0Stride = curHoSize * realWo;
        dn2NzParams.dstNzNStride = 1;
        dn2NzParams.dstNzMatrixStride = realWo << self->ctx.tiling_->c0BitsA;
    } else {
        // 无 W 裁剪且无需跳脏数据时，Ho*Wo 在 GM 中连续，可合成一次搬运。
        dn2NzParams.dnNum = 1;
        dn2NzParams.nValue = curHoSize * realWo; // A1全载，howo连续
        dn2NzParams.dValue = curCoutSize;
        dn2NzParams.srcDnMatrixStride = 0;
        dn2NzParams.srcDValue = self->ctx.doHoWo_;
        dn2NzParams.dstNzC0Stride = curHoSize * realWo;
        dn2NzParams.dstNzNStride = 1;
        dn2NzParams.dstNzMatrixStride = 0;
    }
    CalcSetFmatrixParams(self, curHoSize, realWo);
}

template <class Intf>
static __aicore__ inline void CalcLoadToA1Nd2NzParams4KernelSplit(Intf* self, Nd2NzParams& nd2NzParams)
{
    uint32_t curHoSize = self->ctx.curHoSize_;
    uint32_t hoExpand = self->ctx.tiling_->ho;

    nd2NzParams.ndNum = 1;
    nd2NzParams.nValue = curHoSize * self->ctx.tiling_->wo; // A1全载，howo连续
    nd2NzParams.dValue = self->ctx.channelSize_;
    nd2NzParams.srcNdMatrixStride = 0;
    nd2NzParams.srcDValue = self->ctx.tiling_->cout;
    nd2NzParams.dstNzC0Stride = curHoSize * self->ctx.tiling_->wo;
    nd2NzParams.dstNzNStride = 1;
    nd2NzParams.dstNzMatrixStride = 0;

    CalcSetFmatrixParams(self, curHoSize, self->ctx.tiling_->wo);
}

template <class Intf>
static __aicore__ inline void CalcOutToA1DstAddr(Intf* self, const uint32_t strideH, const uint32_t curHoSize,
                                                 uint32_t& loadToA1HLoop, uint64_t& out2A1DstAddrOffset,
                                                 uint32_t& woExpand)
{
    uint32_t hDstDataSkipLine = 0;
    uint32_t actualDstDataStartIdx = (self->ctx.curHoIdx_ < 0) ? 0 : self->ctx.curHoIdx_;
    if (strideH > 1 && actualDstDataStartIdx % strideH) {
        hDstDataSkipLine = AlignUp(actualDstDataStartIdx, strideH) - actualDstDataStartIdx;
    }

    loadToA1HLoop = DivCeil(curHoSize - hDstDataSkipLine, strideH);
    if constexpr (Intf::conv3dConfig.enableC04Flag) {
        out2A1DstAddrOffset = static_cast<uint64_t>(hDstDataSkipLine) * woExpand * C04_COUT_SIZE;
    } else {
        out2A1DstAddrOffset = static_cast<uint64_t>(hDstDataSkipLine) * woExpand << self->ctx.tiling_->c0BitsA;
    }

    if constexpr (Intf::conv3dConfig.loadB1Condition == TPL_GM_TO_L1_NO_HK_WK) {
        loadToA1HLoop = 1; // 此时只需加载一行
        uint32_t allWoExpand = woExpand;
        woExpand = ((self->ctx.realWoSize_ - 1) * self->ctx.tiling_->strideW) + 1;
        // 子wk可能不需要加载完整地wo参与计算，计算右侧wo跳过部分
        uint32_t actualDstWoEndIdx = self->ctx.curWoRightIdx_ < 0 ? allWoExpand - 1 + self->ctx.curWoRightIdx_ : 0;
        if (self->ctx.tiling_->strideW > 1 && actualDstWoEndIdx % self->ctx.tiling_->strideW) {
            // stride大于1时，可能存在结束位置刚好在前放大补0位置处，需要加载这一部分wo
            woExpand += (actualDstWoEndIdx - AlignDown(actualDstWoEndIdx, self->ctx.tiling_->strideW));
        }

        // 子wk可能不需要加载完整地wo参与计算，计算左侧wo跳过部分
        uint32_t wDstDataSkipPoint = 0;
        uint32_t actualDstWoStartIdx = self->ctx.curWoLeftIdx_ < 0 ? 0 : self->ctx.curWoLeftIdx_;
        if (self->ctx.tiling_->strideW > 1 && actualDstWoStartIdx % self->ctx.tiling_->strideW) {
            wDstDataSkipPoint = AlignUp(actualDstWoStartIdx, self->ctx.tiling_->strideW) - actualDstWoStartIdx;
            // stride大于1时，可能存在结束位置刚好在前放大补0位置处，需要加载这一部分wo
            woExpand += wDstDataSkipPoint;
        }

        if (hDstDataSkipLine > 0 && woExpand < allWoExpand) { // h方向最开始补0时地址需要去除跳过Wo的部分
            out2A1DstAddrOffset -= (hDstDataSkipLine * (allWoExpand - woExpand)) << self->ctx.tiling_->c0BitsA;
        }
        out2A1DstAddrOffset += wDstDataSkipPoint << self->ctx.tiling_->c0BitsA;
    }
}

template <class Intf, class src0_T>
static __aicore__ inline void CalcLoadToA1Dn2NzParams(Intf* self, Dn2NzParams& dn2NzParams,
                                                      uint64_t& out2A1DstAddrOffset, uint32_t& curCoutIdx,
                                                      uint32_t kIdx)
{
    uint32_t strideH = self->ctx.tiling_->strideH;
    if constexpr (Intf::conv3dConfig.kernelSplitMode == TPL_SPLIT_KERNEL_H) {
        strideH = 1;
    }

    uint32_t curHoSize = self->ctx.curHoSize_;
    uint32_t curCoutSize = 0;
    CalcCurCoutSizeA1<Intf, false>(self, kIdx, curCoutIdx, curCoutSize);
    uint32_t loadToA1HLoop = 0;
    uint32_t woExpand = ((self->ctx.tiling_->wo - 1) * self->ctx.tiling_->strideW) + 1;
    bool resetWoExpand = self->ctx.tiling_->backpropPadLeft < 0 || self->ctx.tiling_->backpropPadRight < 0;
    uint32_t woStart = self->ctx.tiling_->backpropPadLeft < 0 ?
                           DivCeil(abs(self->ctx.tiling_->backpropPadLeft), self->ctx.tiling_->strideW) :
                           0;
    uint32_t woEnd = self->ctx.tiling_->backpropPadRight < 0 ?
                         DivCeil((woExpand + self->ctx.tiling_->backpropPadRight), self->ctx.tiling_->strideW) :
                         DivCeil(woExpand, self->ctx.tiling_->strideW);

    if (resetWoExpand) {
        woExpand = woEnd == woStart ? 1 : (woEnd - woStart - 1) * self->ctx.tiling_->strideW + 1;
    }
    CalcOutToA1DstAddr(self, strideH, curHoSize, loadToA1HLoop, out2A1DstAddrOffset, woExpand);

    if (unlikely(self->ctx.tiling_->strideW * strideH > 1 || self->ctx.realWoSize_ != self->ctx.tiling_->wo ||
                 resetWoExpand)) {
        dn2NzParams.dnNum = loadToA1HLoop;
        if (resetWoExpand) {
            self->ctx.realWoSize_ = woEnd - woStart;
        }
        dn2NzParams.nValue = self->ctx.realWoSize_;
        dn2NzParams.dValue = curCoutSize;
        dn2NzParams.srcDnMatrixStride = self->ctx.tiling_->wo;
        dn2NzParams.srcDValue = self->ctx.doHoWo_;
        dn2NzParams.dstNzC0Stride = curHoSize * woExpand;
        dn2NzParams.dstNzNStride = self->ctx.tiling_->strideW;
        dn2NzParams.dstNzMatrixStride = strideH * woExpand << self->ctx.tiling_->c0BitsA;
    } else {
        dn2NzParams.dnNum = 1;
        dn2NzParams.nValue = loadToA1HLoop * self->ctx.tiling_->wo;
        dn2NzParams.dValue = curCoutSize;
        dn2NzParams.srcDnMatrixStride = 0;
        dn2NzParams.srcDValue = self->ctx.doHoWo_;
        dn2NzParams.dstNzC0Stride = curHoSize * woExpand;
        dn2NzParams.dstNzNStride = 1;
        dn2NzParams.dstNzMatrixStride = 0;
    }

    CalcSetFmatrixParams(self, curHoSize, woExpand);
}

template <class Intf, class src0_T>
static __aicore__ inline void CalcLoadToA1Nd2NzParams(Intf* self, Nd2NzParams& nd2NzParams,
                                                      uint64_t& out2A1DstAddrOffset, uint32_t& curCoutIdx,
                                                      uint64_t kIdx)
{
    uint32_t curHoSize = self->ctx.curHoSize_;
    uint32_t curCoutSize = 0;
    uint32_t strideH = self->ctx.tiling_->strideH;
    if constexpr (Intf::conv3dConfig.kernelSplitMode == TPL_SPLIT_KERNEL_H) {
        strideH = 1;
    }
    CalcCurCoutSizeA1<Intf, false>(self, kIdx, curCoutIdx, curCoutSize);
    uint32_t loadToA1HLoop = 0;
    uint32_t woExpand = ((self->ctx.tiling_->wo - 1) * self->ctx.tiling_->strideW) + 1;
    uint32_t woStart = 0;
    uint32_t woEnd = DivCeil(woExpand, self->ctx.tiling_->strideW);
    bool resetWoExpand = false;
    if (self->ctx.tiling_->backpropPadLeft < 0) {
        resetWoExpand = true;
        woStart = DivCeil(abs(self->ctx.tiling_->backpropPadLeft), self->ctx.tiling_->strideW);
    }
    if (self->ctx.tiling_->backpropPadRight < 0) {
        resetWoExpand = true;
        woEnd = DivCeil((woExpand + self->ctx.tiling_->backpropPadRight), self->ctx.tiling_->strideW);
    }

    if (resetWoExpand) {
        woExpand = woEnd == woStart ? 1 : (woEnd - woStart - 1) * self->ctx.tiling_->strideW + 1;
    }
    CalcOutToA1DstAddr(self, strideH, curHoSize, loadToA1HLoop, out2A1DstAddrOffset, woExpand);

    if (unlikely(self->ctx.tiling_->strideW * strideH > 1 || self->ctx.realWoSize_ != self->ctx.tiling_->wo ||
                 resetWoExpand)) {
        nd2NzParams.ndNum = loadToA1HLoop;
        if (resetWoExpand) {
            self->ctx.realWoSize_ = woEnd - woStart;
        }
        nd2NzParams.nValue = self->ctx.realWoSize_;
        nd2NzParams.dValue = curCoutSize;
        nd2NzParams.srcNdMatrixStride = self->ctx.tiling_->wo * self->ctx.tiling_->cout;
        nd2NzParams.srcDValue = self->ctx.tiling_->cout;
        nd2NzParams.dstNzC0Stride = curHoSize * woExpand;
        nd2NzParams.dstNzNStride = self->ctx.tiling_->strideW;
        nd2NzParams.dstNzMatrixStride = strideH * woExpand << self->ctx.tiling_->c0BitsA;
    } else {
        nd2NzParams.ndNum = 1;
        nd2NzParams.nValue = loadToA1HLoop * self->ctx.tiling_->wo;
        nd2NzParams.dValue = curCoutSize;
        nd2NzParams.srcNdMatrixStride = 0;
        nd2NzParams.srcDValue = self->ctx.tiling_->cout;
        nd2NzParams.dstNzC0Stride = curHoSize * woExpand;
        nd2NzParams.dstNzNStride = 1;
        nd2NzParams.dstNzMatrixStride = 0;
    }

    CalcSetFmatrixParams(self, curHoSize, woExpand);
}

template <class Intf, class src0_T, bool ksCoutFullLoad>
__aicore__ inline void LoadToA1ForDn2Nz(Intf* self, LocalTensor<typename Intf::SrcAT>& useA1Buf, uint32_t kIdx,
                                        uint32_t curDoutIdx)
{
    // 功能：根据 tiling 分支计算 A1 搬运参数和 GM 源地址，然后执行 out_backprop -> A1 的 Dn2Nz 搬运。
    // 本轮修复的关键约束是：HW kernel-split 的负 W pad 偏移已由
    // CalcLoadToA1Dn2NzParams4KernelSplit 按当前子 kernel 写入 woOffset，这里不能再次叠加全局偏移。
    Dn2NzParams dn2NzParams;
    uint64_t out2A1DstAddrOffset = 0;
    uint64_t coOffset = 0;
    uint64_t hoOffset = 0;
    uint64_t woOffset = 0;
    // GM的绝对地址已经在API外部计算，这里采用绝对坐标时，需要去除起始坐标
    int64_t curHoStartOffset = self->ctx.curHoStartIdx_ < 0 ? 0 : self->ctx.curHoStartIdx_;
    int64_t curHoIdx = self->ctx.curHoIdx_ < 0 ? 0 : (self->ctx.curHoIdx_ - curHoStartOffset);
    // 换算回放大前的相对Ho坐标（以单核HoStartIdx为原点）
    int64_t curOriHoIdx = curHoIdx;
    uint32_t curCoutIdx = 0;
    if constexpr (!Intf::conv3dConfig.enableC04Flag) {
        curCoutIdx = DivHkWk<Intf>(self, kIdx * self->ctx.tiling_->baseK);
        curCoutIdx += self->ctx.enableSplitK_ ? self->ctx.curCoutStartIdx_ : 0;
    }
    coOffset = curCoutIdx * self->ctx.doHoWo_;
    if constexpr (Intf::conv3dConfig.kernelSplitMode == TPL_SPLIT_KERNEL_HW) {
        CalcLoadToA1Dn2NzParams4KernelSplit<Intf, ksCoutFullLoad>(self, kIdx, dn2NzParams, curDoutIdx, curOriHoIdx,
                                                                  woOffset);
    } else {
        uint32_t strideH = self->ctx.tiling_->strideH;
        if constexpr (Intf::conv3dConfig.kernelSplitMode == TPL_SPLIT_KERNEL_H) {
            strideH = 1;
        }
        if (unlikely(self->ctx.tiling_->strideW * strideH > 1)) {
            InitZeroValue<Intf, typename Intf::SrcAT>(self, useA1Buf, true);
        }
        CalcLoadToA1Dn2NzParams<Intf, typename Intf::SrcAT>(self, dn2NzParams, out2A1DstAddrOffset, curCoutIdx, kIdx);
        if (strideH > 1) {
            curHoIdx = self->ctx.curHoIdx_ < 0 ? 0 : self->ctx.curHoIdx_;
            // 换算回放大前的相对Ho坐标（以单核HoStartIdx为原点, 用当前Ho的坐标（均是放大前的坐标）,
            // 减去当前分核起始点的坐标,获取当前点的src ho偏移（相对偏移）
            curOriHoIdx = DivCeil(curHoIdx, strideH) - DivCeil(curHoStartOffset, strideH);
        }
    }
    hoOffset = curOriHoIdx * self->ctx.tiling_->wo;
    // =============================================================================================
    // 【修复前原写法｜OLD｜仅供对照，不参与编译】
    // OLD | if constexpr (Intf::conv3dConfig.loadB1Condition == TPL_GM_TO_L1_NO_HK_WK) {
    // OLD |     woOffset +=
    // OLD |         (self->ctx.curWoLeftIdx_ <= 0 ? 0 :
    // OLD |          DivCeil(self->ctx.curWoLeftIdx_, self->ctx.tiling_->strideW));
    // OLD | } else if (self->ctx.tiling_->backpropPadLeft < 0) {
    // OLD |     woOffset += DivCeil(abs(self->ctx.tiling_->backpropPadLeft),
    // OLD |                         self->ctx.tiling_->strideW);
    // OLD | }
    // OLD | 问题：HW kernel-split 已按 subPadLeftList_ 加过 leftCrop，这里又叠加一次全局偏移。
    // 【修复后现用代码｜NEW｜从下一行开始】
    // =============================================================================================
    if constexpr (Intf::conv3dConfig.loadB1Condition == TPL_GM_TO_L1_NO_HK_WK) {
        woOffset += (self->ctx.curWoLeftIdx_ <= 0 ? 0 : DivCeil(self->ctx.curWoLeftIdx_, self->ctx.tiling_->strideW));
    } else if (self->ctx.tiling_->backpropPadLeft < 0) {
        // no-split/H-split 没有在 HW 子 kernel 参数函数中处理裁剪，仍在这里加全局左偏移。
        // HW-split 已经用 subPadLeftList_[splitIndex] 计算过 leftCrop；若再次叠加会导致源地址二次右移。
        if constexpr (Intf::conv3dConfig.kernelSplitMode != TPL_SPLIT_KERNEL_HW) {
            woOffset += DivCeil(abs(self->ctx.tiling_->backpropPadLeft), self->ctx.tiling_->strideW);
        }
    }
    uint64_t doOffset = static_cast<uint64_t>(curDoutIdx) * self->ctx.hoWo_;
    uint64_t out2A1SrcAddrOffset = coOffset + doOffset + hoOffset + woOffset;
    if (dn2NzParams.dnNum > 0) { // dn2nz参数有效时，才执行加载，否则先跳过；后续考虑提前计算dn2nz参数减少无效计算
        if constexpr (Intf::conv3dConfig.enableC04Flag) {
            DataCopy<typename Intf::SrcAT, true>(useA1Buf[out2A1DstAddrOffset],
                                                 self->ctx.outBackPropGlobal_[out2A1SrcAddrOffset], dn2NzParams);
        } else {
            DataCopy(useA1Buf[out2A1DstAddrOffset], self->ctx.outBackPropGlobal_[out2A1SrcAddrOffset], dn2NzParams);
        }
    }
}

template <class Intf, class src0_T>
__aicore__ inline void LoadToA1ForNd2Nz(Intf* self, LocalTensor<typename Intf::SrcAT>& useA1Buf, uint32_t kIdx,
                                        uint32_t curDoutIdx)
{
    Nd2NzParams nd2NzParams;
    uint64_t out2A1DstAddrOffset = 0;
    uint64_t coOffset = 0;
    uint64_t hoOffset = 0;
    // GM的绝对地址已经在API外部计算，这里采用绝对坐标时，需要去除起始坐标
    int64_t curHoStartOffset = self->ctx.curHoStartIdx_ < 0 ? 0 : self->ctx.curHoStartIdx_;
    int64_t curHoIdx = self->ctx.curHoIdx_ < 0 ? 0 : (self->ctx.curHoIdx_ - curHoStartOffset);
    // 换算回放大前的相对Ho坐标（以单核HoStartIdx为原点）
    int64_t curOriHoIdx = curHoIdx;
    if constexpr (Intf::conv3dConfig.kernelSplitMode == TPL_SPLIT_KERNEL_HW) {
        CalcLoadToA1Nd2NzParams4KernelSplit(self, nd2NzParams);
    } else {
        uint32_t strideH = self->ctx.tiling_->strideH;
        if constexpr (Intf::conv3dConfig.kernelSplitMode == TPL_SPLIT_KERNEL_H) {
            strideH = 1;
        }
        if (unlikely(self->ctx.tiling_->strideW * strideH > 1)) {
            InitZeroValue<Intf, typename Intf::SrcAT>(self, useA1Buf, true);
        }
        uint32_t curCoutIdx = 0;
        if constexpr (!Intf::conv3dConfig.enableC04Flag) {
            curCoutIdx = DivHkWk<Intf>(self, kIdx * self->ctx.tiling_->baseK);
            curCoutIdx += self->ctx.enableSplitK_ ? self->ctx.curCoutStartIdx_ : 0;
        }
        CalcLoadToA1Nd2NzParams<Intf, typename Intf::SrcAT>(self, nd2NzParams, out2A1DstAddrOffset, curCoutIdx, kIdx);
        coOffset = curCoutIdx;
        if (strideH > 1) {
            curHoIdx = self->ctx.curHoIdx_ < 0 ? 0 : self->ctx.curHoIdx_;
            // 换算回放大前的相对Ho坐标（以单核HoStartIdx为原点, 用当前Ho的坐标（均是放大前的坐标）,
            // 减去当前分核起始点的坐标,获取当前点的src ho偏移（相对偏移）
            curOriHoIdx = DivCeil(curHoIdx, strideH) - DivCeil(curHoStartOffset, strideH);
        }
    }
    hoOffset = curOriHoIdx * self->ctx.tiling_->wo * self->ctx.tiling_->cout;
    uint64_t woOffset = 0;
    if constexpr (Intf::conv3dConfig.loadB1Condition == TPL_GM_TO_L1_NO_HK_WK) {
        woOffset = (self->ctx.curWoLeftIdx_ <= 0 ?
                        0 :
                        DivCeil(self->ctx.curWoLeftIdx_, self->ctx.tiling_->strideW) * self->ctx.tiling_->cout);
    } else if (self->ctx.tiling_->backpropPadLeft < 0) {
        woOffset += DivCeil(abs(self->ctx.tiling_->backpropPadLeft), self->ctx.tiling_->strideW) *
                    self->ctx.tiling_->cout;
    }
    uint64_t doOffset = static_cast<uint64_t>(curDoutIdx) * self->ctx.hoWo_ * self->ctx.tiling_->cout;
    uint64_t out2A1SrcAddrOffset = coOffset + doOffset + hoOffset + woOffset;
    if (nd2NzParams.ndNum > 0) { // nd2nz参数有效时，才执行加载，否则先跳过；后续考虑提前计算dn2nz参数减少无效计算
        if constexpr (Intf::conv3dConfig.enableC04Flag) {
            DataCopy<typename Intf::SrcAT, true>(useA1Buf[out2A1DstAddrOffset],
                                                 self->ctx.outBackPropGlobal_[out2A1SrcAddrOffset], nd2NzParams);
        } else {
            DataCopy(useA1Buf[out2A1DstAddrOffset], self->ctx.outBackPropGlobal_[out2A1SrcAddrOffset], nd2NzParams);
        }
    }
}

template <class Intf, class src0_T, bool ksCoutFullLoad>
__aicore__ inline void LoadToA1(Intf* self, uint32_t kIdx, uint32_t curDoutIdx, bool loadFlag)
{
    if (!loadFlag || unlikely(kIdx >= self->ctx.kIter_ || (self->ctx.isA1FullLoadFlag_ && !self->ctx.isLoadA1_))) {
        return;
    }
    LocalTensor<typename Intf::SrcAT> useA1Buf = self->ctx.inQueL1A_.template AllocTensor<typename Intf::SrcAT>();

    if constexpr (Intf::Config::cType::format == Convolution3DBackprop::CubeFormat::NCDHW) {
        LoadToA1ForDn2Nz<Intf, typename Intf::SrcAT, ksCoutFullLoad>(self, useA1Buf, kIdx, curDoutIdx);
    } else {
        LoadToA1ForNd2Nz<Intf, typename Intf::SrcAT>(self, useA1Buf, kIdx, curDoutIdx);
    }
    self->ctx.inQueL1A_.EnQue(useA1Buf);
}
} // namespace Convolution3DBackpropFunc

#endif
