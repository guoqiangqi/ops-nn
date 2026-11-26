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
 * \file conv_bp_small_shape_store.h
 * \brief StoreOut模块：L0C→GM直出（fixpipe，NCDHW y布局[co][ci][dk][hk][wk]）。
 * 单子块（curM/curN子块索引恒0）下通用路径两变体的定参数式：
 *   1) dhwK==1（kd=1且1x1）：ROW_MAJOR，(ci1,co1,co0,ci0)->(co,ci)，
 *      ndNum=1、mSize=mLen、nSize=ciSlice、srcStride=Ceil(mLen,16)*16、dstStride=cin
 *   2) 否则（baseN为hk*wk*16整倍，host准入保证）：COLUMN_MAJOR单次调用（curSingleCoreDk==1），
 *      dnNum=mLen、mSize=hwK、nSize=ciSlice、srcNzC0Stride=Ceil(mLen,16)*16、
 *      srcStride=hwK*Ceil(mLen,16)*16、dstStride=dhwK、dstDnMatrixStride=cin*dhwK
 * 尾块截断：nSize/dnNum取真实段长（cinG=cin，group=1），mLen==1补16产生的L0C多余列由真实dnNum/mSize截断。
 * atomic：与入口清零（Conv3dDwInitOutput）配合，覆盖对齐尾块多写相邻核区域的场景。
 */

#ifndef CONV_BP_SMALL_SHAPE_STORE_H
#define CONV_BP_SMALL_SHAPE_STORE_H

#include "conv_bp_small_shape_config.h"
#include "../impl/conv_bp_sub_func_deterministic_def.h"
#include "../conv_bp_util_arch35.h"

namespace BpSmallShape {

template <typename SrcT>
__aicore__ inline void StoreOut(const SmallShapeCtx<SrcT>& ctx)
{
    SetAtomicAdd<float>();

    FixpipeParamsArch3510<CO2Layout::ROW_MAJOR> fpEqOne = {};
    FixpipeParamsArch3510<CO2Layout::COLUMN_MAJOR> fpNormal = {};
    if (ctx.dhwK == 1) {
        fpEqOne.params.ndNum = 1;
        fpEqOne.mSize = static_cast<uint16_t>(ctx.mLen);
        fpEqOne.nSize = static_cast<uint16_t>(ctx.ciSlice);
        fpEqOne.srcStride = CeilDivU64(ctx.mLen, SS_C0) * SS_C0; // N轴源步长（M16对齐）
        fpEqOne.dstStride = ctx.cfg.cin;                         // D轴目的步长（相邻co）
        fpEqOne.quantPre = QuantMode_t::NoQuant;
        fpEqOne.unitFlag = 0;
        Fixpipe<float, float, CFG_ROW_MAJOR>(ctx.yGm[ctx.yBase], ctx.l0c, fpEqOne);
    } else {
        fpNormal.params.dnNum = static_cast<uint16_t>(ctx.mLen);
        fpNormal.mSize = static_cast<uint16_t>(ctx.hwK);
        fpNormal.nSize = static_cast<uint16_t>(ctx.ciSlice);
        fpNormal.params.srcNzMatrixStride = 1;
        fpNormal.params.srcNzC0Stride = CeilDivU64(ctx.mLen, SS_C0) * SS_C0;
        fpNormal.srcStride = ctx.hwK * CeilDivU64(ctx.mLen, SS_C0) * SS_C0;
        fpNormal.dstStride = ctx.dhwK;
        fpNormal.params.dstDnMatrixStride = static_cast<uint64_t>(ctx.cfg.cin) * ctx.dhwK;
        fpNormal.quantPre = QuantMode_t::NoQuant;
        fpNormal.unitFlag = 0;
        Fixpipe<float, float, CFG_COLUMN_MAJOR>(ctx.yGm[ctx.yBase], ctx.l0c, fpNormal);
    }

    SetAtomicNone();
}

// 小shape核间切K泛化模板的块尾搬出：L0C→workspace独占段顺序写（无atomic，段基址=
// block_idx*CUBE_WORKSPACE，由调用方传入 wsGm 已偏移到段首）。切分/fixpipe参数照抄
// MovOutL0cForDeterministicRefactor（impl/conv_bp_sub_func_deterministic_common.h:73，
// 双向同步修改），与AIV读侧 GetCutShape（同文件:33）+VecAddFunc addrOffset 严格配对：
//   baseUseM=mLen；baseUseN=ShiftCeilM0(ciSlice)*16*hwK % baseN 的dw_派生态（整除取baseN，
//   即InitStepNParams tailN_链——REV1-D1：禁止用裸nLen=ciSlice*hwK，会与读侧16对齐量错位）
//   非groupEnlarge按DivTwoNumersInHalf切2份；3510且cl0Pbuffer<=1再对切成4份
//   l0c地址=i*cutNSize*alignedUseM+ShiftMulM0(j*cutMSize)，NZ单次Fixpipe，mSize/nSize真实段长
template <typename SrcT>
__aicore__ inline void StoreOutToWorkspace(const SmallShapeCtx<SrcT>& ctx, const GlobalTensor<float>& wsGm)
{
    namespace DeterFunc = ConvolutionBackpropFunc;
    const uint64_t baseUseM = ctx.mLen;
    // dw_读侧baseUseN_复刻：curNWithoutDk=ShiftCeilM0(ciSlice)*16*hwK（n0=16），小shape下
    // nIter_恒1、cinHkWkLoop_恒1 → baseUseN_=tailN_=curNWithoutDk%baseN，整除(=baseN)取baseN
    const uint64_t curNWithoutDk = DeterFunc::ShiftCeilM0(ctx.ciSlice, SS_C0) * SS_C0 * ctx.hwK;
    const uint64_t baseN = ctx.cfg.baseN;
    uint64_t baseUseN = curNWithoutDk % baseN;
    if (baseUseN == 0) {
        baseUseN = baseN;
    }
    constexpr uint64_t curSingleCoreDk = 1; // dk折叠进块索引轴（dkIdx），N内Dk恒1

    uint64_t splitedCin1 = DeterFunc::ShiftCeilM0(
        DeterFunc::Ceil(DeterFunc::Ceil(baseUseN, curSingleCoreDk), ctx.hwK), SS_C0);
    uint64_t splitedCout1 = DeterFunc::ShiftCeilM0(baseUseM, SS_C0);
    DeterFunc::DivTwoNumersInHalf(splitedCin1, splitedCout1);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
    if (ctx.cfg.cl0Pbuffer <= 1) {
        DeterFunc::DivTwoNumersInHalf(splitedCin1, splitedCout1);
    }
#endif
    uint64_t cutNSize = DeterFunc::ShiftMulM0(splitedCin1 * curSingleCoreDk * ctx.hwK, SS_C0);
    cutNSize = baseUseN < cutNSize ? baseUseN : cutNSize;
    uint64_t cutMSize = DeterFunc::ShiftMulM0(splitedCout1, SS_C0);
    const uint64_t alignedUseM = DeterFunc::ShiftMulM0(DeterFunc::ShiftCeilM0(baseUseM, SS_C0), SS_C0);
    const uint64_t splitedMIter = DeterFunc::Ceil(baseUseM, cutMSize);
    const uint64_t splitedNIter = DeterFunc::Ceil(baseUseN, cutNSize);

    FixpipeParamsArch3510<CO2Layout::NZ> fixPipeParams = {};
    fixPipeParams.quantPre = QuantMode_t::NoQuant;
    fixPipeParams.unitFlag = 0;
    uint64_t workspaceOffset = 0;
    for (uint64_t i = 0; i < splitedNIter; i++) {
        fixPipeParams.nSize = static_cast<uint16_t>((i == (splitedNIter - 1)) ?
            (baseUseN - cutNSize * i) : cutNSize);
        for (uint64_t j = 0; j < splitedMIter; j++) {
            fixPipeParams.mSize = static_cast<uint16_t>((j == (splitedMIter - 1)) ?
                (baseUseM - cutMSize * j) : cutMSize);
            fixPipeParams.srcStride = alignedUseM;
            fixPipeParams.dstStride = DeterFunc::ShiftMulM0(fixPipeParams.mSize, SS_C0);
            const uint64_t l0cAddress = i * cutNSize * alignedUseM + DeterFunc::ShiftMulM0(j * cutMSize, SS_C0);
            Fixpipe<float, float, ConvolutionBackpropFunc::CFG_NZ>(wsGm[workspaceOffset], ctx.l0c[l0cAddress],
                                                                  fixPipeParams);
            workspaceOffset += static_cast<uint64_t>(fixPipeParams.mSize) * fixPipeParams.nSize;
        }
    }
}

} // namespace BpSmallShape

#endif // CONV_BP_SMALL_SHAPE_STORE_H
