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
 * \file swi_glu_bf16.hpp
 * \brief
 */
#ifndef OPP_SWI_GLU_BF16_HPP
#define OPP_SWI_GLU_BF16_HPP
#include "kernel_operator.h"

using namespace AscendC;

// swiglu-r2-vfhalf-predtile: bf16/fp16 Compute 整链寄存器化（ascend950/arch35 专用），
// 在 swiglu-r1-rowcontig 合并 buffer 拷贝布局上按行段运行（整 tile 形态已由 round1
// swiglu-r1-vfchain 在本工程真实构建链编译并过 40/40 功能 + 压测 + mixed 精度门禁；
// 行段寻址为本轮 VF 编译探针先验证后再集成）。链体保持基线逐元素指令序列与 round mode：
//   Cast 入 (CAST_NONE) -> Muls(-1) -> Exp -> Adds(1) -> Div(a,s) -> Mul(b) -> Cast 出 (CAST_RINT)
// （基线 bf16/fp16 路径本身即 Div(a,s) 形态，无 Duplicate；入口/出口 round mode 与基线一致，
//   出口 trait {ZERO, NO_SAT, ZEROING, CAST_RINT} 镜像 SDK castTraitB32ToB16）。
// 单一 __simd_vf__ 域内 LoadAlign<DIST_UNPACK_B16> unpack / StoreAlign<DIST_PACK_B32> pack，
// 消除 inputTemp/outputTemp 两个 fp32 UB 中转 TBuf 与链内 PipeBarrier<PIPE_V>；
// 结构镜像 SDK adv API swiglu_3510_impl.h（SwiGLUImplVF，950PR 已验证形态）。
// A/B/C TQue 双缓冲流水与 rowcontig 合并 buffer 结构不变，MTE<->V 依赖仍由 TQue EnQue/DeQue 事件保证。
// fp32 模板（swi_glu_impl.hpp 的 SwigluVector<float,float,N>）本方案不动。
template <typename inType>
__simd_vf__ inline void SwiGluComputeVectorBF16VF(__ubuf__ inType* dst, __ubuf__ inType* srcA, __ubuf__ inType* srcB,
                                                  const float beta, uint32_t count, const uint16_t repeatTimes)
{
    // 入向 widening cast 忽略 round/sat 字段（layoutMerge 路径），round 按 CAST_NONE 声明镜像基线；
    // 出向 narrowing cast 必须非 CAST_NONE，取 CAST_RINT 与基线 RoundMode::CAST_RINT 一致。
    static constexpr Reg::CastTrait kB16ToB32CastTrait = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                                                          Reg::MaskMergeMode::ZEROING, RoundMode::CAST_NONE};
    static constexpr Reg::CastTrait kB32ToB16CastTrait = {Reg::RegLayout::ZERO, Reg::SatMode::NO_SAT,
                                                          Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

    Reg::RegTensor<float> aF;
    Reg::RegTensor<float> bF;
    Reg::RegTensor<float> sF;
    Reg::RegTensor<float> dF;
    Reg::RegTensor<inType> packedF;
    Reg::MaskReg preg;
    constexpr uint32_t oneRepElm = static_cast<uint32_t>(GetVecLen() / sizeof(float));
    for (uint16_t i = 0; i < repeatTimes; ++i) {
        preg = Reg::UpdateMask<float>(count);
        Reg::LoadAlign<inType, Reg::LoadDist::DIST_UNPACK_B16>(packedF, srcA + i * oneRepElm);
        Reg::Cast<float, inType, kB16ToB32CastTrait>(aF, packedF, preg);
        Reg::LoadAlign<inType, Reg::LoadDist::DIST_UNPACK_B16>(packedF, srcB + i * oneRepElm);
        Reg::Cast<float, inType, kB16ToB32CastTrait>(bF, packedF, preg);
        Reg::Muls(sF, aF, beta, preg);
        Reg::Exp(sF, sF, preg);
        Reg::Adds(sF, sF, 1.0f, preg);
        Reg::Div(dF, aF, sF, preg);
        Reg::Mul(dF, dF, bF, preg);
        Reg::Cast<inType, float, kB32ToB16CastTrait>(packedF, dF, preg);
        Reg::StoreAlign<inType, Reg::StoreDist::DIST_PACK_B32>(dst + i * oneRepElm, packedF, preg);
    }
}

template <typename inType, typename calcType, typename outType, uint16_t bufferNum>
class SwigluVectorBF16 {
public:
    __aicore__ inline SwigluVectorBF16() {}
    __aicore__ inline ~SwigluVectorBF16() = default;

protected:
    __aicore__ inline void InitUbBuffer(uint64_t tileLength);
    __aicore__ inline void Compute(uint64_t curTileLen);
    // swiglu-r1-rowcontig: 合并buffer(2*tileLength)初始化 + 按行段计算
    // swiglu-r2-vfhalf-predtile: 行段计算改为 __simd_vf__ 寄存器链，temp TBuf 删除
    __aicore__ inline void InitUbBufferRowContig(uint64_t tileLength);
    __aicore__ inline void ComputeRowContig(uint64_t curTileLen, uint64_t colLen);

    float beta = 1.0;
    TPipe pipe;
    TQue<QuePosition::VECIN, bufferNum> inQueueA;
    TQue<QuePosition::VECIN, bufferNum> inQueueB;
    TQue<QuePosition::VECOUT, bufferNum> outQueueC;

    GlobalTensor<inType> aGm;
    GlobalTensor<inType> bGm;
    GlobalTensor<outType> cGm;
};

// swiglu-r2-vfhalf-predtile: 回落路径（colTileNum>1 / 非对齐）队列初始化，
// inputTemp/outputTemp 已随 VF 化删除（host 侧 TBuf 记账由谓词化 tile 放大同构处理）
template <typename inType, typename calcType, typename outType, uint16_t bufferNum>
__aicore__ inline void SwigluVectorBF16<inType, calcType, outType, bufferNum>::InitUbBuffer(uint64_t tileLength)
{
    // pipe alloc memory to queue, the unit is Bytes
    pipe.InitBuffer(inQueueA, bufferNum, tileLength * sizeof(inType));
    pipe.InitBuffer(inQueueB, bufferNum, tileLength * sizeof(inType));
    pipe.InitBuffer(outQueueC, bufferNum, tileLength * sizeof(outType));
}

// swiglu-r1-rowcontig: inQueueA单buffer容纳2*tileLength(A|B合并行)，inQueueB不初始化不使用；
// swiglu-r2-vfhalf-predtile: temp TBuf 删除后队列字节总量 bufferNum*(2+1)*tileLength*2B = 12B/输出元素
template <typename inType, typename calcType, typename outType, uint16_t bufferNum>
__aicore__ inline void SwigluVectorBF16<inType, calcType, outType, bufferNum>::InitUbBufferRowContig(
    uint64_t tileLength)
{
    pipe.InitBuffer(inQueueA, bufferNum, tileLength * 2 * sizeof(inType));
    pipe.InitBuffer(outQueueC, bufferNum, tileLength * sizeof(outType));
}

// swiglu-r2-vfhalf-predtile: 合并buffer第r行布局为[A_r(colLen)|B_r(colLen)]，
// 第r行A段=abLocal_[r*2*colLen]，B段=abLocal_[r*2*colLen+colLen]，输出段=cLocal_[r*colLen]。
// rowcontig 谓词保证 is32BAligned==1（colLen 为 ubMinBlockLen 的整数倍，bf16/fp16 即 16 元素=32B），
// 故所有行段首地址 32B 对齐；VF 链按行段 LoadAlign 寻址，链内无 PipeBarrier、无 TBuf 中转，
// MTE2->V / V->MTE3 仍由 TQue DeQue/EnQue 事件链定序；行间段互不相交无依赖边；
// 跨 tile 的 buffer 复用由 TQue 事件链定序（与基线结构一致）。
template <typename inType, typename calcType, typename outType, uint16_t bufferNum>
__aicore__ inline void SwigluVectorBF16<inType, calcType, outType, bufferNum>::ComputeRowContig(uint64_t curTileLen,
                                                                                                uint64_t colLen)
{
    LocalTensor<inType> abLocal_ = inQueueA.template DeQue<inType>();
    LocalTensor<outType> cLocal_ = outQueueC.template AllocTensor<outType>();

    constexpr uint32_t oneRepElm = static_cast<uint32_t>(GetVecLen() / sizeof(float));
    const uint32_t calCount = static_cast<uint32_t>(colLen);
    const uint16_t repeatTimes = static_cast<uint16_t>((calCount + oneRepElm - 1U) / oneRepElm);
    __ubuf__ inType* abBase = (__ubuf__ inType*)abLocal_.GetPhyAddr();
    __ubuf__ outType* cBase = (__ubuf__ outType*)cLocal_.GetPhyAddr();
    uint64_t rowNum = curTileLen / colLen;
    for (uint64_t rowIdx = 0; rowIdx < rowNum; rowIdx++) {
        SwiGluComputeVectorBF16VF<inType>(cBase + rowIdx * colLen, abBase + rowIdx * 2 * colLen,
                                          abBase + rowIdx * 2 * colLen + colLen, this->beta, calCount, repeatTimes);
    }
    inQueueA.template FreeTensor(abLocal_);
    // enque the output tensor to VECOUT queue (V->MTE3 由 TQue EnQue 事件交接，无需额外barrier)
    outQueueC.template EnQue<outType>(cLocal_);
}

// swiglu-r2-vfhalf-predtile: 回落路径整 tile VF 链（形态取自 round1 swiglu-r1-vfchain，
// 已过全功能门禁），逐元素序列与基线 Compute 一致（CAST_NONE入/Muls/Exp/Adds/Div(a,s)/Mul/CAST_RINT出）
template <typename inType, typename calcType, typename outType, uint16_t bufferNum>
__aicore__ inline void SwigluVectorBF16<inType, calcType, outType, bufferNum>::Compute(uint64_t curTileLen)
{
    LocalTensor<inType> aLocal_ = inQueueA.template DeQue<inType>();
    LocalTensor<inType> bLocal_ = inQueueB.template DeQue<inType>();
    LocalTensor<outType> cLocal_ = outQueueC.template AllocTensor<outType>();

    constexpr uint32_t oneRepElm = static_cast<uint32_t>(GetVecLen() / sizeof(float));
    const uint32_t calCount = static_cast<uint32_t>(curTileLen);
    const uint16_t repeatTimes = static_cast<uint16_t>((calCount + oneRepElm - 1U) / oneRepElm);
    SwiGluComputeVectorBF16VF<inType>((__ubuf__ inType*)cLocal_.GetPhyAddr(), (__ubuf__ inType*)aLocal_.GetPhyAddr(),
                                      (__ubuf__ inType*)bLocal_.GetPhyAddr(), this->beta, calCount, repeatTimes);

    inQueueA.template FreeTensor(aLocal_);
    inQueueB.template FreeTensor(bLocal_);
    // enque the output tensor to VECOUT queue (V->MTE3 由 TQue EnQue 事件交接，无需额外barrier)
    outQueueC.template EnQue<outType>(cLocal_);
    // free input tensors for reuse
}
#endif // OPP_SWI_GLU_BF16_HPP
