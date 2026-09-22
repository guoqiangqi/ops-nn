/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED on an "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GRU_BLOCK_CELL_CUBE_H
#define GRU_BLOCK_CELL_CUBE_H

// AIC 侧数据通路（namespace gru_block_cell::cube）。
// GM→L1→L0A/L0B/BT→Mmad→L0C→UB，全部由 cube 发射，原语走 AscendC::Te 张量原子层
// （无 TPipe / Matmul<> / REGIST_MATMUL_OBJ）。本层只保留算子几何：槽偏移、窗口、
// 种子模式。Te 原子发射的仍是 MTE2/MTE1/M/FIX 管指令，与 sync:: 定向事件配对兼容。

#include "kernel_operator.h"
#include "tensor_api/tensor.h"
#include "gru_block_cell_layout.h"

// ===========================================================================
// gbc::cube:: — AIC 侧数据通路（GM→L1→L0A/L0B/BT→Mmad→L0C→UB，全部由 cube 发射）。
// 原语走 AscendC::Te 张量原子层（无 TPipe / Matmul<> / REGIST_MATMUL_OBJ）：
// Te 承载布局推导（NZ/ZN/ND 分形参数与「跨步==extent」不变量）、splitM 的
// dualDstCtl trait、字节精确搬运；本层只保留算子几何（槽偏移、窗口、种子模式）。
// Te 原子发射的仍是 MTE2/MTE1/M/FIX 管指令，与 gbc::sync:: 定向事件配对兼容。
// 唯一裸路：gbc::vector::FeedbackToL1——Te ub_to_l1 无 ND→NZ 路由。
// ===========================================================================
namespace gbc {
namespace cube {

using gbc::layout::C0F;
using gbc::layout::CeilAlign;
using gbc::layout::CUBE_BLOCK;

// BT 表足迹（元素）：按 64B 突发粒度向上取整（Bump 槽容量/host 同源）。
__aicore__ inline uint32_t BtElems(uint32_t n)
{
    return gbc::layout::CeilAlign(n * sizeof(float), gbc::layout::BT_ALIGN) / sizeof(float);
}

// Mmad 的 m 有下限 2（m=1 实测静默错数；多余输出行落在 L0C pad 行，drain 按真实
// m 交付、不读 pad 行）。
__aicore__ inline uint32_t MmadM(uint32_t m) { return (m < 2) ? 2 : m; }

// ---------------------------------------------------------------------------
// 布局构造捷径
// ---------------------------------------------------------------------------

// 带 pitch 的 ND 布局（Blaze per_token_scale 同款公开形态）：rowPitch=行元素距。
// 跨步 GM 源（权重列切片）与 UB 平面列片落点（行距=全平面宽）共用此构造。
__aicore__ inline auto NdPitchLayout(uint32_t rows, uint32_t cols, uint32_t rowPitch)
{
    auto shape = AscendC::Te::MakeShape(AscendC::Te::MakeShape(AscendC::Std::Int<1>{}, rows),
                                        AscendC::Te::MakeShape(AscendC::Std::Int<1>{}, cols));
    auto stride = AscendC::Te::MakeStride(AscendC::Te::MakeStride(AscendC::Std::Int<0>{}, rowPitch),
                                          AscendC::Te::MakeStride(AscendC::Std::Int<0>{}, AscendC::Std::Int<1>{}));
    return AscendC::Te::MakePatternLayout<AscendC::Te::NDExtLayoutPtn, AscendC::Te::LayoutTraitDefault<float>>(shape,
                                                                                                               stride);
}

// fp32 NZ 帧布局（c0=8；rowsAligned=CeilAlign(rows,16) 由布局代数承载——原
// gbc::layout::NzLayout 公式 (k/c0)*rowsAligned*c0 + m*c0 + k%c0 与 Te NZ 帧逐项一致）
__aicore__ inline auto NzLayoutF(uint32_t rows, uint32_t cols)
{
    return AscendC::Te::MakeFrameLayout<AscendC::Te::NZLayoutPtn, AscendC::Te::LayoutTraitDefault<float>>(rows, cols);
}

// L0C 帧布局（NZ + c0=16：L0C 原生 16 元素 C0；Blaze bl1_full_load 同款）
__aicore__ inline auto L0cLayoutF(uint32_t rows, uint32_t cols)
{
    return AscendC::Te::FrameLayoutFormat<AscendC::Te::NZLayoutPtn, AscendC::Std::Int<16>>{}(rows, cols);
}

// ---------------------------------------------------------------------------
// Mmad 三态（Te::Mmad；MmadParams{m,n,k,unitFlag,cmatrixInitVal} 与
// 裸 MmadParams 逐字段同名同义——cmatrixInitVal→init_with_zero 直映，bias 形式
// 的 init 硬编码 false 与原「cmatrixInitVal 必须 false——true 丢弃 BT 种子」一致）
// seedMode：0=Bias（BT 种子，段/门首块）/ 1=Plain（覆写从零起，组 g≥1 首块）/
// 2=Accum（续累加，同链后续段）。
// ---------------------------------------------------------------------------
__aicore__ inline void MmadGate(uint32_t mNow, uint32_t sliceN, uint32_t n0, uint32_t ns, uint32_t kcNow,
                                uint32_t seedMode, bool firstChunk)
{
    constexpr auto atom = AscendC::Te::MakeMmad(AscendC::Te::MmadOperation{});
    const uint32_t nAl = gbc::layout::CeilAlign(ns, gbc::layout::CUBE_BLOCK);
    auto cParent = AscendC::Te::MakeTensor(AscendC::Te::MakeMemPtr<AscendC::Te::Location::L0C, float>(0u),
                                           L0cLayoutF(mNow, sliceN));
    auto cTile = cParent.Slice(AscendC::Te::MakeCoord(0u, n0), AscendC::Te::MakeShape(mNow, ns));
    auto aTile = AscendC::Te::MakeTensor(AscendC::Te::MakeMemPtr<AscendC::Te::Location::L0A, float>(0u),
                                         NzLayoutF(mNow, kcNow));
    auto bTile = AscendC::Te::MakeTensor(
        AscendC::Te::MakeMemPtr<AscendC::Te::Location::L0B, float>(0u),
        AscendC::Te::MakeFrameLayout<AscendC::Te::ZNLayoutPtn, AscendC::Te::LayoutTraitDefault<float>>(kcNow, ns));
    if (seedMode == 0 && firstChunk) {
        auto bias = AscendC::Te::MakeTensor(AscendC::Te::MakeMemPtr<AscendC::Te::Location::BIAS, float>(0u),
                                            AscendC::Te::MakeFrameLayout<AscendC::Te::NDExtLayoutPtn>(1u, ns));
        AscendC::Te::Mmad(
            atom.with(AscendC::Te::MmadParams{static_cast<uint16_t>(MmadM(mNow)), static_cast<uint16_t>(nAl),
                                              static_cast<uint16_t>(kcNow), 0, false}),
            cTile, aTile, bTile, bias);
    } else if (seedMode == 1 && firstChunk) {
        AscendC::Te::Mmad(
            atom.with(AscendC::Te::MmadParams{static_cast<uint16_t>(MmadM(mNow)), static_cast<uint16_t>(nAl),
                                              static_cast<uint16_t>(kcNow), 0, true}),
            cTile, aTile, bTile);
    } else {
        AscendC::Te::Mmad(
            atom.with(AscendC::Te::MmadParams{static_cast<uint16_t>(MmadM(mNow)), static_cast<uint16_t>(nAl),
                                              static_cast<uint16_t>(kcNow), 0, false}),
            cTile, aTile, bTile);
    }
}

// ---------------------------------------------------------------------------
// 搬运原语（Te 原子；签名从 LocalTensor 视图改为 Layout 槽偏移 + 窗口标量）
// ---------------------------------------------------------------------------

// GM(ND 跨步窗口) → L1 NZ tile（CopyGM2L1 的 nd2nz 路由；行距由 pitch 布局
// 承载——原 srcDValue/gw 防截断防线与 dstNzC0Stride 推导全部内化于布局代数。
// parentRows==rows 于全部调用点成立，NZ 帧布局按自身 rows 推导 rowsAligned）。
__aicore__ inline void CopyInNd2Nz(const AscendC::GlobalTensor<float>& gm, uint32_t srcRow, uint32_t srcCol,
                                   uint32_t rows, uint32_t cols, uint32_t rowPitch, uint32_t l1Off)
{
    auto src = AscendC::Te::MakeTensor(AscendC::Te::MakeMemPtr<AscendC::Te::Location::GM>(
                                           gm.GetPhyAddr(static_cast<uint64_t>(srcRow) * rowPitch + srcCol)),
                                       NdPitchLayout(rows, cols, rowPitch));
    auto dst = AscendC::Te::MakeTensor(AscendC::Te::MakeMemPtr<AscendC::Te::Location::L1, float>(l1Off),
                                       NzLayoutF(rows, cols));
    AscendC::Te::Copy(AscendC::Te::MakeCopy(AscendC::Te::CopyGM2L1{}), dst, src);
}

// GM(ND 一行窗口，字节精确) → L1 bias 表（nd2nd 路由；blockLen=elems*4 字节
// 精确——范式不变量 #7 由 Te 的 align_v2 字节块承载）
__aicore__ inline void CopyInBiasPad(const AscendC::GlobalTensor<float>& gm, uint32_t srcCol, uint32_t gmCols,
                                     uint32_t elems, uint32_t l1Off)
{
    auto src = AscendC::Te::MakeTensor(AscendC::Te::MakeMemPtr<AscendC::Te::Location::GM>(gm.GetPhyAddr(srcCol)),
                                       NdPitchLayout(1u, elems, gmCols));
    auto dst = AscendC::Te::MakeTensor(AscendC::Te::MakeMemPtr<AscendC::Te::Location::L1, float>(l1Off),
                                       NdPitchLayout(1u, elems, elems));
    AscendC::Te::Copy(AscendC::Te::MakeCopy(AscendC::Te::CopyGM2L1{}), dst, src);
}

// L1 NZ 父 tile 列块切片 → L0A NZ（CopyL12L0A 的 nz←nz 路由。「parent
// extent == SplitA m == Mmad m」不变量由父布局+Slice 承载——原 LoadData2DParamsV2
// 四参数同步推导内化；k0 恒 16 对齐（kg/kgH 构造保证））。
__aicore__ inline void SplitA(uint32_t a1Off, uint32_t a1Cols, uint32_t k0, uint32_t kcNow, uint32_t mNow)
{
    auto src = AscendC::Te::MakeTensor(AscendC::Te::MakeMemPtr<AscendC::Te::Location::L1, float>(a1Off),
                                       NzLayoutF(mNow, a1Cols));
    auto tile = src.Slice(AscendC::Te::MakeCoord(0u, k0), AscendC::Te::MakeShape(mNow, kcNow));
    auto dst = AscendC::Te::MakeTensor(AscendC::Te::MakeMemPtr<AscendC::Te::Location::L0A, float>(0u),
                                       NzLayoutF(mNow, kcNow));
    AscendC::Te::Copy(AscendC::Te::MakeCopy(AscendC::Te::CopyL12L0A{}), dst, tile);
}

// L1 NZ tile → L0B ZN（CopyL12L0B 的 zn←nz 路由。转置分形参数
// （srcStride=2×kFrac/dstFracGap=nRep−1/srcFracGap=kFrac−1）由 NZ/ZN 布局模式
// 推导——V1/V2 参数陷阱与 n0 列片寻址全部消失）。
__aicore__ inline void SplitB(uint32_t b1Off, uint32_t kcNow, uint32_t ns)
{
    auto src = AscendC::Te::MakeTensor(AscendC::Te::MakeMemPtr<AscendC::Te::Location::L1, float>(b1Off),
                                       NzLayoutF(kcNow, ns));
    auto dst = AscendC::Te::MakeTensor(
        AscendC::Te::MakeMemPtr<AscendC::Te::Location::L0B, float>(0u),
        AscendC::Te::MakeFrameLayout<AscendC::Te::ZNLayoutPtn, AscendC::Te::LayoutTraitDefault<float>>(kcNow, ns));
    AscendC::Te::Copy(AscendC::Te::MakeCopy(AscendC::Te::CopyL12L0B{}), dst, src);
}

// L1 bias 列段 → BT（CopyL12BT 路由；64B 突发对齐由 BtElems 槽容量 + Te 承载）
__aicore__ inline void LoadBiasToBT(uint32_t biasL1Off, uint32_t n0, uint32_t ns)
{
    auto src = AscendC::Te::MakeTensor(
        AscendC::Te::MakeMemPtr<AscendC::Te::Location::L1, float>(biasL1Off + n0 * sizeof(float)),
        AscendC::Te::MakeFrameLayout<AscendC::Te::NDExtLayoutPtn>(1u, ns));
    auto dst = AscendC::Te::MakeTensor(AscendC::Te::MakeMemPtr<AscendC::Te::Location::BIAS, float>(0u),
                                       AscendC::Te::MakeFrameLayout<AscendC::Te::NDExtLayoutPtn>(1u, ns));
    AscendC::Te::Copy(AscendC::Te::MakeCopy(AscendC::Te::CopyL12BT{}), dst, src);
}

// ---------------------------------------------------------------------------
// L0C → UB drain（CopyL0C2UB + SplitM trait。裸路三件套全部由 Te 内化：
// ① CFG_ROW_MAJOR_UB/isToUB——nz→nd_ext 路由即 fixpipe 落 UB 形态；
// ② DRAIN_CHUNK=2048 分段——Te 内部 main_loop_n_size=512 自动分段；
// ③ splitM mSize=CeilAlign(m,2)/dualDstCtl=0b01——trait + 两侧布局行数承载。
// dst 为 UB 全宽平面的列片：行距=planePitch（全平面宽）由 pitch 布局承载。
// ---------------------------------------------------------------------------
constexpr AscendC::Te::CopyL0C2UBTrait GRU_L0C2UB_SPLITM_TRAIT = AscendC::Te::CopyL0C2UBTrait{
    AscendC::Te::RoundMode::DEFAULT, false, false, AscendC::Te::DUAL_DST_SPLIT_M};

struct GruL0c2UbSplitMTrait {
    using TraitType = AscendC::Te::CopyL0C2UBTrait;
    static constexpr const TraitType value = GRU_L0C2UB_SPLITM_TRAIT;
};

// ubOff：UB 平面基偏移；colOff/width：列片；mNow：行数。⚠ dst 张量行数必须取
// 逻辑全高 mEven=CeilAlign(mNow,2)（fixpipe 的 m_size=min(src,dst) 行数——若 dst
// 呈现每 AIV 半高 rowsMax 会被钳到半数，splitM 半区投递残缺：实测 AIV0 行对、
// AIV1 行全错）。物理平面每 AIV 仅 m/2 行，硬件按 dualDstCtl 对半投递，逻辑全高
// 不越界；行距=planePitch（全平面宽）由 pitch 布局承载。
__aicore__ inline void DrainToUB(uint32_t ubOff, uint32_t colOff, uint32_t width, uint32_t mNow, uint32_t nL0c,
                                 uint32_t planePitch)
{
    const uint32_t mEven = gbc::layout::CeilAlign(mNow, 2);
    // 源恒在 L0C 帧基 [0, width)——mmad 列片写帧内 [0, sliceN)（MmadGate 的
    // cTile 以帧内 n0 为偏移，outBase 不进帧坐标）；目的在 UB 平面列段
    // [colOff, colOff+width)。sliced 尾片（colOff≥nL0c）若把源也切在 colOff
    // 会越出 [mEven, nL0c] 帧 → CCU instruction address check error（实测
    // H=4097 error 263 subErrType 0x4）。
    auto src = AscendC::Te::MakeTensor(AscendC::Te::MakeMemPtr<AscendC::Te::Location::L0C, float>(0u),
                                       L0cLayoutF(mEven, nL0c));
    auto dst = AscendC::Te::MakeTensor(AscendC::Te::MakeMemPtr<AscendC::Te::Location::UB, float>(ubOff),
                                       NdPitchLayout(mEven, planePitch, planePitch));
    for (uint32_t off = 0; off < width; off += gbc::layout::DRAIN_CHUNK) {
        const uint32_t cn = gbc::layout::MinU(gbc::layout::DRAIN_CHUNK, width - off);
        auto srcTile = src.Slice(AscendC::Te::MakeCoord(0u, off), AscendC::Te::MakeShape(mEven, cn));
        auto dstTile = dst.Slice(AscendC::Te::MakeCoord(0u, colOff + off), AscendC::Te::MakeShape(mEven, cn));
        AscendC::Te::Copy(AscendC::Te::MakeCopy(AscendC::Te::CopyL0C2UB{}, GruL0c2UbSplitMTrait{}), dstTile, srcTile);
    }
}

// ---------------------------------------------------------------------------
// cube 通路全部走 AscendC::Te 张量原子层（CopyInNd2Nz / CopyInBiasPad / SplitA /
// SplitB / LoadBiasToBT / Mmad / DrainToUB）。gbc::vector::FeedbackToL1 为唯一手摆循环——
// Te ub_to_l1 无 ND→NZ 路由（底层 DataCopyUB2L1ND2NZImpl 存在但未暴露）。
} // namespace cube
} // namespace gbc

#endif // GRU_BLOCK_CELL_CUBE_H
