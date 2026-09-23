/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file dua_quantize_add_layer_norm_base.h
 * \brief Base branch kernel: AR pattern, two-pass LayerNorm and dual-path quantize
 */
#ifndef DUA_QUANTIZE_ADD_LAYER_NORM_BASE_H_
#define DUA_QUANTIZE_ADD_LAYER_NORM_BASE_H_

#include "kernel_operator.h"
#include "op_common/op_kernel/platform_util.h"   // Ops::Base::GetVRegSize/GetUbBlockSize
#include "dua_quantize_add_layer_norm_tiling_data.h"

namespace NsDuaQuantizeAddLayerNorm {

using namespace AscendC;

// 平台常量取自工具链权威 API，不写死：arch35 下 GetVRegSize 返回 AscendC::VECTOR_REG_WIDTH，
// 与 blockSize 一样属于平台属性，硬编码会随平台变化失效。
constexpr uint32_t kVlBytes    = Ops::Base::GetVRegSize();             // VF 寄存器字节数
constexpr uint32_t kRepF32     = kVlBytes / sizeof(float);             // fp32 lane 数
constexpr uint16_t kRepF32U    = static_cast<uint16_t>(kRepF32);
constexpr uint32_t kBlockBytes = Ops::Base::GetUbBlockSize();          // UB datablock 字节
constexpr uint32_t kBlockF32   = kBlockBytes / sizeof(float);         // 8

// 向上对齐到 a 的倍数（a <= 0 时原值返回）
__aicore__ inline int64_t CeilAlign(int64_t v, int64_t a)
{
    return (a <= 0) ? v : ((v + a - 1) / a) * a;
}

// CastTrait
constexpr AscendC::Reg::CastTrait kCastTraitB16ToF32{          // b16→fp32 扩位
    AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::UNKNOWN,
    AscendC::Reg::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_NONE};
constexpr AscendC::Reg::CastTrait kCastTraitF32ToB16{          // fp32→b16 缩位（XO 输出）
    AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::NO_SAT,
    AscendC::Reg::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};
constexpr AscendC::Reg::CastTrait kCastTraitF32ToInt32Rint{    // rint 步1：就近舍入/偶
    AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::NO_SAT,
    AscendC::Reg::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};
constexpr AscendC::Reg::CastTrait kCastTraitInt32ToF32{        // rint 步2：i32→f32 精确还原
    AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::UNKNOWN,
    AscendC::Reg::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_TRUNC};
constexpr AscendC::Reg::CastTrait kCastTraitF32ToHalfTrunc{    // 饱和转 int8 步1
    AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::NO_SAT,
    AscendC::Reg::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_TRUNC};
constexpr AscendC::Reg::CastTrait kCastTraitHalfToInt8Sat{     // 饱和转 int8 步2（clip 语义）
    AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::SAT,
    AscendC::Reg::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_TRUNC};

constexpr float kPadClearValue = 0.0f;   // pad_value（sum reducer 用）

// UB 池槽位数：prePool_ / postIn_ / postOut_ 各占 kPoolSlotCnt 槽（连同 preRes_/preTail_ 共 5 pre + 6 post 槽），
// 与 host tiling 的 UB 预算槽数一一对应，槽数变更须两侧同步。
constexpr int32_t kPoolSlotCnt = 3;

// VF impl 函数（__simd_vf__；链长 ≤7）。
// [RegBase-native] 下列函数为 RegBase 原生实现：直接操作 RegBase 向量寄存器与 mask（AscendC::Reg::* 原语），
// 不经过高阶 vector API；架构适用面为 arch35（dav-c310），跨代际复用前须逐条复核原语可用性。
// 只读入参按规则 10.6 声明为 const 指针；LoadAlign 的源地址形参为非 const（__ubuf__ T*），故各 impl 内
// 以 const_cast 取回只读别名（<名>Rd）供加载使用，语义上只读、绝不写穿该内存。
// VF10 post_norm：LoadBRC(mu)→Sub→LoadBRC(rstd)→Mul→Cast→Mul→Cast→Add
// mu/rstd 回扩契约（VF7/VF10 同构）：DIST_BRC_B32 载入 1 个 b32 元素并广播到整个 VL，
// 一个寄存器只能承载一行，故必须外层每轮一行（行索引=轮号）、行内按 kRepF32 分块、mask 每行重置；
// 扁平循环配标量行索引在 rowW 非 kRepF32 整数倍时会让一个寄存器横跨多行、只取首行值。
// 布局分派走模板参数而非运行期 if（VF 内禁运行时 if/else）。
// IS_TAIL_R=true （A 在外，AR） ：rowCnt = laneA，rowW = rUbFactorAlign；mu 取 mu[r] 标量广播
// IS_TAIL_R=false（A 在内，ARA）: rowCnt = 1，rowW = laneA；mu 沿 off 连续加载
// （退化路 rDim=1 ⇒ rUbFactorAlign=1 ⇒ A 索引 = 行内偏移 off）
template <typename D_T, bool IS_TAIL_R>
__simd_vf__ inline void VF10PostNormImpl(const __ubuf__ float* xf, const __ubuf__ float* mu,
                                         const __ubuf__ float* rstd, const __ubuf__ D_T* gb,
                                         const __ubuf__ D_T* bb, __ubuf__ float* no,
                                         uint16_t rowCnt, uint32_t rowW)
{
    // [RegBase-native] b32 数据不得用 DIST_UNPACK_B16（2B 单元）加载：架构未定义该组合，可能不 retire 致挂死。
    // 与 VF1/VF7/VF9 一致按 IsFp32 分派：fp32 普通加载，b16 才 UNPACK + Cast。
    constexpr bool IsFp32 = std::is_same_v<D_T, float>;
    __ubuf__ float* xfRd = const_cast<__ubuf__ float*>(xf);
    __ubuf__ float* muRd = const_cast<__ubuf__ float*>(mu);
    __ubuf__ float* rstdRd = const_cast<__ubuf__ float*>(rstd);
    __ubuf__ D_T* gbRd = const_cast<__ubuf__ D_T*>(gb);
    __ubuf__ D_T* bbRd = const_cast<__ubuf__ D_T*>(bb);
    AscendC::Reg::RegTensor<float> vXF, vMu, vRstd, vGb, vBb, vNo;
    AscendC::Reg::RegTensor<D_T> vRaw;
    AscendC::Reg::MaskReg mask;
    const uint16_t rowRep = static_cast<uint16_t>((rowW + kRepF32 - 1) / kRepF32);
    for (uint16_t r = 0; r < rowCnt; ++r) {
        int32_t rowOff = static_cast<int32_t>(r) * static_cast<int32_t>(rowW);
        if constexpr (IS_TAIL_R) {
            // 行索引 = 轮号 r：整行共用，标量广播与按行广播在此无条件等价
            AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(vMu,  muRd   + r);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(vRstd, rstdRd + r);
        }
        uint32_t remainInRow = rowW;                    // 每行重置：UpdateMask 会递减其引用
        for (uint16_t j = 0; j < rowRep; ++j) {
            int32_t off = rowOff + static_cast<int32_t>(j) * static_cast<int32_t>(kRepF32);
            mask = AscendC::Reg::UpdateMask<float>(remainInRow);
            if constexpr (!IS_TAIL_R) {
                AscendC::Reg::LoadAlign(vMu,   muRd   + off);   // A 在内：mu/rstd 沿 off 连续
                AscendC::Reg::LoadAlign(vRstd, rstdRd + off);
            }
            AscendC::Reg::LoadAlign(vXF,  xfRd + off);
            AscendC::Reg::Sub(vNo, vXF, vMu, mask);                            // xc = x_f32 − mu
            AscendC::Reg::Mul(vNo, vNo, vRstd, mask);                          // nml = xc·rstd
            if constexpr (IsFp32) {
                AscendC::Reg::LoadAlign(vGb, gbRd + off);
            } else {
                AscendC::Reg::LoadAlign<D_T, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(vRaw, gbRd + off);
                AscendC::Reg::Cast<float, D_T, kCastTraitB16ToF32>(vGb, vRaw, mask);
            }
            AscendC::Reg::Mul(vNo, vNo, vGb, mask);                            // nmg = nml·γ
            if constexpr (IsFp32) {
                AscendC::Reg::LoadAlign(vBb, bbRd + off);
            } else {
                AscendC::Reg::LoadAlign<D_T, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(vRaw, bbRd + off);
                AscendC::Reg::Cast<float, D_T, kCastTraitB16ToF32>(vBb, vRaw, mask);
            }
            AscendC::Reg::Add(vNo, vNo, vBb, mask);                            // norm_out = nmg+β
            AscendC::Reg::StoreAlign(no + off, vNo, mask);
        }
    }
}

// VF11/VF13 量化缩放+rint（IS_MUL_MODE 编译期两实例；链长 4/3）
template <typename D_T, bool IS_MUL_MODE>
__simd_vf__ inline void VFQuantScaleImpl(const __ubuf__ float* no, const __ubuf__ D_T* s,
                                         __ubuf__ float* m, uint32_t total, uint16_t rep)
{
    // 同 VF10：b32 不得用 DIST_UNPACK_B16，按 IsFp32 分派。
    constexpr bool IsFp32 = std::is_same_v<D_T, float>;
    __ubuf__ float* noRd = const_cast<__ubuf__ float*>(no);
    __ubuf__ D_T* sRd = const_cast<__ubuf__ D_T*>(s);
    AscendC::Reg::RegTensor<float> vNo, vS, vM;
    AscendC::Reg::RegTensor<float> vOne;   // TOPK-6 非零守卫：常量 1.0f（仅 IS_MUL_MODE=false 实例使用）
    AscendC::Reg::RegTensor<int32_t> vI32;
    AscendC::Reg::RegTensor<D_T> vRaw;
    AscendC::Reg::MaskReg mask;
    AscendC::Reg::MaskReg zeroS;           // TOPK-6 非零守卫：s == 0 的 lane 掩码
    uint32_t remaining = total;
    for (uint16_t i = 0; i < rep; ++i) {
        int32_t off = static_cast<int32_t>(i) * kRepF32;
        mask = AscendC::Reg::UpdateMask<float>(remaining);
        if constexpr (IsFp32) {
            AscendC::Reg::LoadAlign(vS, sRd + off);
        } else {
            AscendC::Reg::LoadAlign<D_T, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(vRaw, sRd + off);
            AscendC::Reg::Cast<float, D_T, kCastTraitB16ToF32>(vS, vRaw, mask);
        }
        AscendC::Reg::LoadAlign(vNo, noRd + off);
        if constexpr (IS_MUL_MODE) {
            AscendC::Reg::Mul(vM, vNo, vS, mask);   // P1：norm_out·s
        } else {
            // [TOPK-6] s 取自用户输入 scales，可能含 0；除零得 ±inf/NaN，而下游 rint Cast 为 NO_SAT 不饱和，
            // 越界值经 i32 回绕后无法恢复（+inf 可能落成 -128 而非 README 承诺的饱和 127）且不报错。
            // 守卫只把 s==0 的 lane 替换为 1.0f，语义等价 dequant_situ_quant.h:674 标量写法
            // (scaleVal == 0.0f) ? 1.0f；s 非零时 EQ 比较全假 ⇒ Select 取回 src1（vS 原值），逐比特不变；
            // NaN 比较为假故原样保留（不做 NaN 夹取）；MUL 分支不加此步。
            AscendC::Reg::Compares<float, AscendC::CMPMODE::EQ>(zeroS, vS, 0.0f, mask);
            AscendC::Reg::Duplicate(vOne, 1.0f);
            AscendC::Reg::Select<float>(vS, vOne, vS, zeroS);
            AscendC::Reg::Div(vM, vNo, vS, mask);   // D1：norm_out/s
        }
        AscendC::Reg::Cast<int32_t, float, kCastTraitF32ToInt32Rint>(vI32, vM, mask);  // rint 步1
        AscendC::Reg::Cast<float, int32_t, kCastTraitInt32ToF32>(vM, vI32, mask);      // rint 步2
        AscendC::Reg::StoreAlign(m + off, vM, mask);
    }
}

// VF12/VF14 zp+饱和转 int8（HAS_ZP 两实例；链长 4/2）
template <typename D_T, bool HAS_ZP>
__simd_vf__ inline void VFQuantSatZpImpl(const __ubuf__ float* m, const __ubuf__ D_T* z,
                                         __ubuf__ int8_t* y, uint32_t total, uint16_t rep)
{
    // 同 VF10：b32 不得用 DIST_UNPACK_B16，按 IsFp32 分派。
    constexpr bool IsFp32 = std::is_same_v<D_T, float>;
    __ubuf__ float* mRd = const_cast<__ubuf__ float*>(m);
    __ubuf__ D_T* zRd = const_cast<__ubuf__ D_T*>(z);
    AscendC::Reg::RegTensor<float> vM, vZ;
    AscendC::Reg::RegTensor<half> vH;
    AscendC::Reg::RegTensor<D_T> vRaw;
    AscendC::Reg::RegTensor<int8_t> vY;
    AscendC::Reg::MaskReg mask;
    uint32_t remaining = total;
    for (uint16_t i = 0; i < rep; ++i) {
        int32_t off = static_cast<int32_t>(i) * kRepF32;
        mask = AscendC::Reg::UpdateMask<float>(remaining);
        AscendC::Reg::LoadAlign(vM, mRd + off);
        if constexpr (HAS_ZP) {
            if constexpr (IsFp32) {
                AscendC::Reg::LoadAlign(vZ, zRd + off);
            } else {
                AscendC::Reg::LoadAlign<D_T, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(vRaw, zRd + off);
                AscendC::Reg::Cast<float, D_T, kCastTraitB16ToF32>(vZ, vRaw, mask);
            }
            AscendC::Reg::Add(vM, vM, vZ, mask);                           // Z1：+zp（缺省实例无此步）
        }
        AscendC::Reg::Cast<half, float, kCastTraitF32ToHalfTrunc>(vH, vM, mask);   // T1 步1：f32→half TRUNC
        AscendC::Reg::Cast<int8_t, half, kCastTraitHalfToInt8Sat>(vY, vH, mask);   // T1/Y1 步2：TRUNC+SAT=clip
        AscendC::Reg::StoreAlign<int8_t, AscendC::Reg::StoreDist::DIST_PACK4_B32>(y + off, vY, mask);
    }
}

// VF1 pass1_pre（链长 5/2）：x_f32 = Cast(x1)+Cast(x2)+Cast(bias)（fp32 域累加）
template <typename D_T>
__simd_vf__ inline void VF1PreImpl(const __ubuf__ D_T* t1, const __ubuf__ D_T* t2, const __ubuf__ D_T* tb,
                                   __ubuf__ float* xf, uint32_t total, uint16_t rep)
{
    constexpr bool IsFp32 = std::is_same_v<D_T, float>;
    __ubuf__ D_T* t1Rd = const_cast<__ubuf__ D_T*>(t1);
    __ubuf__ D_T* t2Rd = const_cast<__ubuf__ D_T*>(t2);
    __ubuf__ D_T* tbRd = const_cast<__ubuf__ D_T*>(tb);
    AscendC::Reg::RegTensor<float> vAcc, vAdd;
    AscendC::Reg::RegTensor<D_T> vRaw;
    AscendC::Reg::MaskReg mask;
    uint32_t remaining = total;
    for (uint16_t i = 0; i < rep; ++i) {
        int32_t off = static_cast<int32_t>(i) * static_cast<int32_t>(kRepF32);
        mask = AscendC::Reg::UpdateMask<float>(remaining);
        if constexpr (IsFp32) {
            AscendC::Reg::LoadAlign(vAcc, t1Rd + off);
            AscendC::Reg::LoadAlign(vAdd, t2Rd + off);
            AscendC::Reg::Add(vAcc, vAcc, vAdd, mask);
            AscendC::Reg::LoadAlign(vAdd, tbRd + off);
            AscendC::Reg::Add(vAcc, vAcc, vAdd, mask);
        } else {
            AscendC::Reg::LoadAlign<D_T, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(vRaw, t1Rd + off);
            AscendC::Reg::Cast<float, D_T, kCastTraitB16ToF32>(vAcc, vRaw, mask);
            AscendC::Reg::LoadAlign<D_T, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(vRaw, t2Rd + off);
            AscendC::Reg::Cast<float, D_T, kCastTraitB16ToF32>(vAdd, vRaw, mask);
            AscendC::Reg::Add(vAcc, vAcc, vAdd, mask);
            AscendC::Reg::LoadAlign<D_T, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(vRaw, tbRd + off);
            AscendC::Reg::Cast<float, D_T, kCastTraitB16ToF32>(vAdd, vRaw, mask);
            AscendC::Reg::Add(vAcc, vAcc, vAdd, mask);
        }
        AscendC::Reg::StoreAlign(xf + off, vAcc, mask);
    }
}

// VF7 pass2_center（链长 7/4）：x_f32 重算 → xc = x_f32 − mu(BRC) → xc²（居中方差）
// mu 回扩循环契约同 VF10：外层每轮一行、行索引=轮号、mask 每行重置。
// 布局分派走模板参数 IS_TAIL_R（VF 内禁运行时 if/else）。
template <typename D_T, bool IS_TAIL_R>
__simd_vf__ inline void VF7CenterImpl(const __ubuf__ D_T* t1, const __ubuf__ D_T* t2, const __ubuf__ D_T* tb,
                                      const __ubuf__ float* mu, __ubuf__ float* out,
                                      uint16_t rowCnt, uint32_t rowW)
{
    constexpr bool IsFp32 = std::is_same_v<D_T, float>;
    __ubuf__ D_T* t1Rd = const_cast<__ubuf__ D_T*>(t1);
    __ubuf__ D_T* t2Rd = const_cast<__ubuf__ D_T*>(t2);
    __ubuf__ D_T* tbRd = const_cast<__ubuf__ D_T*>(tb);
    __ubuf__ float* muRd = const_cast<__ubuf__ float*>(mu);
    AscendC::Reg::RegTensor<float> vAcc, vAdd, vMu;
    AscendC::Reg::RegTensor<D_T> vRaw;
    AscendC::Reg::MaskReg mask;
    const uint16_t rowRep = static_cast<uint16_t>((rowW + kRepF32 - 1) / kRepF32);
    for (uint16_t r = 0; r < rowCnt; ++r) {
        int32_t rowOff = static_cast<int32_t>(r) * static_cast<int32_t>(rowW);
        if constexpr (IS_TAIL_R) {
            // 行索引 = 轮号 r：整行共用，标量广播与按行广播在此无条件等价
            AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(vMu, muRd + r);
        }
        uint32_t remainInRow = rowW;                    // 每行重置：UpdateMask 会递减其引用
        for (uint16_t j = 0; j < rowRep; ++j) {
            int32_t off = rowOff + static_cast<int32_t>(j) * static_cast<int32_t>(kRepF32);
            mask = AscendC::Reg::UpdateMask<float>(remainInRow);
            if constexpr (!IS_TAIL_R) {
                AscendC::Reg::LoadAlign(vMu, muRd + off);        // A 在内：mu 沿 off 连续
            }
            if constexpr (IsFp32) {
                AscendC::Reg::LoadAlign(vAcc, t1Rd + off);
                AscendC::Reg::LoadAlign(vAdd, t2Rd + off);
                AscendC::Reg::Add(vAcc, vAcc, vAdd, mask);
                AscendC::Reg::LoadAlign(vAdd, tbRd + off);
                AscendC::Reg::Add(vAcc, vAcc, vAdd, mask);
            } else {
                AscendC::Reg::LoadAlign<D_T, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(vRaw, t1Rd + off);
                AscendC::Reg::Cast<float, D_T, kCastTraitB16ToF32>(vAcc, vRaw, mask);
                AscendC::Reg::LoadAlign<D_T, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(vRaw, t2Rd + off);
                AscendC::Reg::Cast<float, D_T, kCastTraitB16ToF32>(vAdd, vRaw, mask);
                AscendC::Reg::Add(vAcc, vAcc, vAdd, mask);
                AscendC::Reg::LoadAlign<D_T, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(vRaw, tbRd + off);
                AscendC::Reg::Cast<float, D_T, kCastTraitB16ToF32>(vAdd, vRaw, mask);
                AscendC::Reg::Add(vAcc, vAcc, vAdd, mask);
            }
            AscendC::Reg::Sub(vAcc, vAcc, vMu, mask);          // xc = x_f32 − mu
            AscendC::Reg::Mul(vAcc, vAcc, vAcc, mask);         // xc²
            AscendC::Reg::StoreAlign(out + off, vAcc, mask);
        }
    }
}

// VF9 post_recompute_xo（链长 6/2）：x_f32 重算 → Store(x_f32) + Cast(→D_T) → Store(x_out)
template <typename D_T>
__simd_vf__ inline void VF9RecomputeImpl(const __ubuf__ D_T* t1, const __ubuf__ D_T* t2, const __ubuf__ D_T* tb,
                                         __ubuf__ float* xf, __ubuf__ D_T* xo,
                                         uint32_t total, uint16_t rep)
{
    constexpr bool IsFp32 = std::is_same_v<D_T, float>;
    __ubuf__ D_T* t1Rd = const_cast<__ubuf__ D_T*>(t1);
    __ubuf__ D_T* t2Rd = const_cast<__ubuf__ D_T*>(t2);
    __ubuf__ D_T* tbRd = const_cast<__ubuf__ D_T*>(tb);
    AscendC::Reg::RegTensor<float> vAcc, vAdd;
    AscendC::Reg::RegTensor<D_T> vRaw, vOut;
    AscendC::Reg::MaskReg mask;
    uint32_t remaining = total;
    for (uint16_t i = 0; i < rep; ++i) {
        int32_t off = static_cast<int32_t>(i) * static_cast<int32_t>(kRepF32);
        mask = AscendC::Reg::UpdateMask<float>(remaining);
        if constexpr (IsFp32) {
            AscendC::Reg::LoadAlign(vAcc, t1Rd + off);
            AscendC::Reg::LoadAlign(vAdd, t2Rd + off);
            AscendC::Reg::Add(vAcc, vAcc, vAdd, mask);
            AscendC::Reg::LoadAlign(vAdd, tbRd + off);
            AscendC::Reg::Add(vAcc, vAcc, vAdd, mask);
            AscendC::Reg::StoreAlign(xf + off, vAcc, mask);
            AscendC::Reg::StoreAlign(xo + off, vAcc, mask);          // fp32 输入直存
        } else {
            AscendC::Reg::LoadAlign<D_T, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(vRaw, t1Rd + off);
            AscendC::Reg::Cast<float, D_T, kCastTraitB16ToF32>(vAcc, vRaw, mask);
            AscendC::Reg::LoadAlign<D_T, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(vRaw, t2Rd + off);
            AscendC::Reg::Cast<float, D_T, kCastTraitB16ToF32>(vAdd, vRaw, mask);
            AscendC::Reg::Add(vAcc, vAcc, vAdd, mask);
            AscendC::Reg::LoadAlign<D_T, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(vRaw, tbRd + off);
            AscendC::Reg::Cast<float, D_T, kCastTraitB16ToF32>(vAdd, vRaw, mask);
            AscendC::Reg::Add(vAcc, vAcc, vAdd, mask);
            AscendC::Reg::StoreAlign(xf + off, vAcc, mask);
            AscendC::Reg::Cast<D_T, float, kCastTraitF32ToB16>(vOut, vAcc, mask);   // 缩位输出
            AscendC::Reg::StoreAlign<D_T, AscendC::Reg::StoreDist::DIST_PACK_B32>(xo + off, vOut, mask);
        }
    }
}

// VF5 DoCaching：cacheBuf 内就地吸收低层后覆写
__simd_vf__ inline void DoCachingVfImpl(__ubuf__ float* cacheBuf, uint32_t laneN, uint32_t levelStride,
                                        int32_t levelOff, uint16_t repeatTime, uint16_t cacheLvlU16)
{
    AscendC::Reg::RegTensor<float> aReg, bReg;
    AscendC::Reg::MaskReg mask;
    uint32_t remaining = laneN;
    for (uint16_t i = 0; i < repeatTime; ++i) {
        int32_t off = static_cast<int32_t>(i) * static_cast<int32_t>(kRepF32);
        mask = AscendC::Reg::UpdateMask<float>(remaining);
        AscendC::Reg::LoadAlign(aReg, cacheBuf + levelOff + off);
        for (uint16_t j = 0; j < cacheLvlU16; ++j) {
            int32_t jOff = static_cast<int32_t>(j) * static_cast<int32_t>(levelStride) + off;
            AscendC::Reg::LoadAlign(bReg, cacheBuf + jOff);
            AscendC::Reg::Add(aReg, aReg, bReg, mask);
        }
        AscendC::Reg::StoreAlign(cacheBuf + levelOff + off, aReg, mask);
    }
}

// 尾块累加（Phase A）：cacheBuf[levelOff] += 尾块 reduce 结果（VF4 Merge 语义，reduce 后累加变体）
__simd_vf__ inline void AccumIntoImpl(__ubuf__ float* dst, const __ubuf__ float* src, uint32_t laneN, uint16_t rep)
{
    __ubuf__ float* srcRd = const_cast<__ubuf__ float*>(src);
    AscendC::Reg::RegTensor<float> aReg, bReg;
    AscendC::Reg::MaskReg mask;
    uint32_t remaining = laneN;
    for (uint16_t i = 0; i < rep; ++i) {
        int32_t off = static_cast<int32_t>(i) * static_cast<int32_t>(kRepF32);
        mask = AscendC::Reg::UpdateMask<float>(remaining);
        AscendC::Reg::LoadAlign(aReg, dst + off);
        AscendC::Reg::LoadAlign(bReg, srcRd + off);
        AscendC::Reg::Add(aReg, aReg, bReg, mask);
        AscendC::Reg::StoreAlign(dst + off, aReg, mask);
    }
}

// VF2 ClearChunkExtension（tail-R 分支）：ExtensionPad 逐 A entry 清零
__simd_vf__ inline void ClearChunkExtTailRVfImpl(__ubuf__ float* base, uint32_t extStart, uint32_t aStride,
                                                 uint32_t extLanes, uint16_t aU16, uint16_t repPerA)
{
    AscendC::Reg::RegTensor<float> idReg;
    AscendC::Reg::Duplicate(idReg, kPadClearValue);
    for (uint16_t a = 0; a < aU16; ++a) {
        int32_t aOff = static_cast<int32_t>(a) * static_cast<int32_t>(aStride);
        uint32_t remaining = extLanes;
        for (uint16_t r = 0; r < repPerA; ++r) {
            int32_t off = aOff + static_cast<int32_t>(extStart) +
                          static_cast<int32_t>(r) * static_cast<int32_t>(kRepF32);
            auto mask = AscendC::Reg::UpdateMask<float>(remaining);
            AscendC::Reg::StoreAlign(base + off, idReg, mask);
        }
    }
}

// VF2 ClearChunkExtension（tail-A 分支）：ExtensionPad 线性清零
__simd_vf__ inline void ClearChunkExtTailAVfImpl(__ubuf__ float* base, uint32_t startElem, uint32_t totalClear,
                                                 uint16_t repCount)
{
    AscendC::Reg::RegTensor<float> idReg;
    AscendC::Reg::Duplicate(idReg, kPadClearValue);
    AscendC::Reg::MaskReg mask;
    uint32_t remaining = totalClear;
    for (uint16_t i = 0; i < repCount; ++i) {
        int32_t off = static_cast<int32_t>(startElem) + static_cast<int32_t>(i) * static_cast<int32_t>(kRepF32);
        mask = AscendC::Reg::UpdateMask<float>(remaining);
        AscendC::Reg::StoreAlign(base + off, idReg, mask);
    }
}

// VF3 ClearInnerBurstTailPad：tail-R burst 尾块 sub-block pad 位清零（mask 代数，verbatim 参考实现）
__simd_vf__ inline void ClearInnerBurstTailPadVfImpl(__ubuf__ float* base, uint16_t rowCntU16, int32_t rowStrideI,
                                                     int32_t windowOff, uint32_t padEnd, uint32_t partialStartInBlock)
{
    AscendC::Reg::RegTensor<float> idReg;
    AscendC::Reg::Duplicate(idReg, kPadClearValue);
    uint32_t cntEnd = padEnd;
    uint32_t cntStart = partialStartInBlock;
    auto maskEnd = AscendC::Reg::UpdateMask<float>(cntEnd);
    auto maskStart = AscendC::Reg::UpdateMask<float>(cntStart);
    auto allMask = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
    AscendC::Reg::MaskReg notStart, padMask;
    AscendC::Reg::Not(notStart, maskStart, allMask);
    AscendC::Reg::And(padMask, maskEnd, notStart, allMask);
    for (uint16_t row = 0; row < rowCntU16; ++row) {
        int32_t rowOff = static_cast<int32_t>(row) * rowStrideI;
        AscendC::Reg::StoreAlign(base + rowOff + windowOff, idReg, padMask);
    }
}

// VF6 mu = 树根 × invRTotal（treeFinal）
__simd_vf__ inline void VF6MuImpl(const __ubuf__ float* root, __ubuf__ float* mu, float invR, uint32_t laneN,
                                  uint16_t rep)
{
    __ubuf__ float* rootRd = const_cast<__ubuf__ float*>(root);
    AscendC::Reg::RegTensor<float> v;
    AscendC::Reg::MaskReg mask;
    uint32_t remaining = laneN;
    for (uint16_t i = 0; i < rep; ++i) {
        int32_t off = static_cast<int32_t>(i) * static_cast<int32_t>(kRepF32);
        mask = AscendC::Reg::UpdateMask<float>(remaining);
        AscendC::Reg::LoadAlign(v, rootRd + off);
        AscendC::Reg::Muls(v, v, invR, mask);
        AscendC::Reg::StoreAlign(mu + off, v, mask);
    }
}

// VF8 rstd = 1/sqrt(var+ε)（treeFinal，Rsqrt 拆解 Sqrt+Duplicate(1)+Div）
// [RegBase-native] 拆解源于本代际 Reg 无 Rsqrt/Reciprocal 原语的架构缺口，属 arch35 实现约束，
// 不是通用算法选择；跨代际复用前须先复核该缺口是否仍然存在。
__simd_vf__ inline void VF8RstdImpl(const __ubuf__ float* root, __ubuf__ float* rstd, float invR, float eps,
                                    uint32_t laneN, uint16_t rep)
{
    __ubuf__ float* rootRd = const_cast<__ubuf__ float*>(root);
    AscendC::Reg::RegTensor<float> v, one;
    AscendC::Reg::MaskReg mask;
    uint32_t remaining = laneN;
    for (uint16_t i = 0; i < rep; ++i) {
        int32_t off = static_cast<int32_t>(i) * static_cast<int32_t>(kRepF32);
        mask = AscendC::Reg::UpdateMask<float>(remaining);
        AscendC::Reg::LoadAlign(v, rootRd + off);
        AscendC::Reg::Muls(v, v, invR, mask);       // var = Σ(xc²)/W
        AscendC::Reg::Adds(v, v, eps, mask);         // ve = var + ε
        AscendC::Reg::Sqrt(v, v, mask);              // sqrt(ve)
        AscendC::Reg::Duplicate(one, 1.0f);
        AscendC::Reg::Div(v, one, v, mask);          // rstd = 1/sqrt(ve)
        AscendC::Reg::StoreAlign(rstd + off, v, mask);
    }
}

// Kernel 类
template <typename D_T, bool IS_MUL_MODE>   // D_T=DTYPE_X1 编译期实例；IS_MUL_MODE=C1/C2 特化
class DuaQuantizeAddLayerNormBaseKernel {
public:
    __aicore__ inline void Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR gamma, GM_ADDR beta, GM_ADDR bias,
                                GM_ADDR scales1, GM_ADDR scales2, GM_ADDR zp1, GM_ADDR zp2,
                                GM_ADDR y1, GM_ADDR y2, GM_ADDR x,
                                const DuaQuantizeAddLayerNormTilingData* td, TPipe* pipe);
    __aicore__ inline void Process();

private:
    // 调度与偏移辅助
    __aicore__ inline void UnravelBlockLoop(int64_t& aLoopStart, int64_t& aLoopEnd);
    __aicore__ inline void UnravelALoop(int64_t aLoopIdx, int64_t& aIdx, int64_t& aSplitChunkIdx);
    __aicore__ inline int64_t InGmOffMain(int64_t aIdx, int64_t aChunk, int64_t rOff) const;
    __aicore__ inline int64_t InGmOffParam(int64_t rOff) const;
    __aicore__ inline int64_t OutGmOff(int64_t aIdx, int64_t aChunk, int64_t rOff) const;
    // 特殊算法辅助（两遍法二分缓存树）
    __aicore__ inline uint16_t GetCacheID(int64_t idx) const;
    __aicore__ inline static int64_t FindNearestPower2(uint64_t n);
    __aicore__ inline static int64_t CalLog2(uint64_t n);
    __aicore__ inline void DoCachingVf(uint16_t cacheID);
    __aicore__ inline void ClearChunkExtensionVf(__ubuf__ float* base, int64_t rLen);
    __aicore__ inline void ClearInnerBurstTailPadVf(__ubuf__ float* base, int64_t rLen);
    __aicore__ inline void ProcessOneRChunk(int64_t rOff, int64_t aLen, int64_t rLen, bool pass2);
    __aicore__ inline void TreeEpilogueMu();
    __aicore__ inline void TreeEpilogueRstd();
    __aicore__ inline void PostChunk(int64_t a0, int64_t aLen, int64_t rOff, int64_t rLen);
    // UB 排布与搬运
    __aicore__ inline void DoCopyInMain(int64_t gmOff, int64_t aLen, int64_t rLen,
                                        const GlobalTensor<D_T>& srcGm, TBuf<TPosition::VECCALC>& dst);
    __aicore__ inline void DoCopyInParam(int64_t gmOff, int64_t aLen, int64_t rLen,
                                         const GlobalTensor<D_T>& paramGm, TBuf<TPosition::VECCALC>& dst);
    template <typename ET>
    __aicore__ inline void DoCopyOutMain(const LocalTensor<ET>& src, GlobalTensor<ET> dstGm,
                                         int64_t aLen, int64_t rLen);

    // GM 绑定成员
    GlobalTensor<D_T> x1Gm_, x2Gm_, xGm_;
    GlobalTensor<D_T> gammaGm_, betaGm_, biasGm_, scales1Gm_, scales2Gm_;
    GlobalTensor<D_T> zp1Gm_, zp2Gm_;              // hasZp=false 时不绑定
    GlobalTensor<int8_t> y1Gm_, y2Gm_;
    // UB buffer 成员
    TBuf<TPosition::VECCALC> preRes_, preTail_;    // preBufSize
    TBuf<TPosition::VECCALC> cacheBuf_;            // cacheBufUbSize（16KB）
    TBuf<TPosition::VECCALC> muBuf_, rstdBuf_;     // redBufSize
    TBuf<TPosition::VECCALC> prePool_[kPoolSlotCnt];    // preBufSize ×kPoolSlotCnt（preInBuf 复用池）
    TBuf<TPosition::VECCALC> postIn_[kPoolSlotCnt];     // postBufSize ×kPoolSlotCnt
    TBuf<TPosition::VECCALC> postOut_[kPoolSlotCnt];    // postBufSize ×kPoolSlotCnt
    // 调度状态
    const DuaQuantizeAddLayerNormTilingData* td_ = nullptr;
    TPipe* pipe_ = nullptr;
    bool isTailR_ = false;                         // axisNum 偶→tail-R（ARA 退化→tail-A）
    int64_t bisectionPos_ = 0;
    int64_t bisectionTail_ = 0;
    int64_t cacheCount_ = 0;
    int64_t levelStride_ = 0;
    int64_t treePos_ = 0;
    int64_t curA0_ = 0;                            // 本 tile 起始行（Process 设，chunk 处理消费）
    // 同步 eventID（只用 4 类）
    int32_t evMTE2toV_ = 0;
    int32_t evVtoMTE2_ = 0;
    int32_t evVtoMTE3_ = 0;
    int32_t evMte3toV_ = 0;
};

// Init
template <typename D_T, bool IS_MUL_MODE>
__aicore__ inline void DuaQuantizeAddLayerNormBaseKernel<D_T, IS_MUL_MODE>::Init(
    GM_ADDR x1, GM_ADDR x2, GM_ADDR gamma, GM_ADDR beta, GM_ADDR bias,
    GM_ADDR scales1, GM_ADDR scales2, GM_ADDR zp1, GM_ADDR zp2,
    GM_ADDR y1, GM_ADDR y2, GM_ADDR x,
    const DuaQuantizeAddLayerNormTilingData* td, TPipe* pipe)
{
    td_ = td;
    pipe_ = pipe;
    isTailR_ = (td->axisNum % 2 == 0);                       // B9：偶→tail-R（AR），奇→tail-A（ARA 退化）

    x1Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ D_T*>(x1));
    x2Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ D_T*>(x2));
    gammaGm_.SetGlobalBuffer(reinterpret_cast<__gm__ D_T*>(gamma));
    betaGm_.SetGlobalBuffer(reinterpret_cast<__gm__ D_T*>(beta));
    biasGm_.SetGlobalBuffer(reinterpret_cast<__gm__ D_T*>(bias));
    scales1Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ D_T*>(scales1));
    scales2Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ D_T*>(scales2));
    if (td->hasZp1) {
        zp1Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ D_T*>(zp1));
    }
    if (td->hasZp2) {
        zp2Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ D_T*>(zp2));
    }
    y1Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(y1));
    y2Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(y2));
    xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ D_T*>(x));

    bisectionPos_  = FindNearestPower2(static_cast<uint64_t>(td->rLoopCntTotal));
    bisectionTail_ = td->rLoopCntTotal - bisectionPos_;
    cacheCount_    = CalLog2(static_cast<uint64_t>(bisectionPos_)) + 1;
    treePos_       = bisectionPos_;
    const int64_t aUnit = td->aUbFactor * td->innerAProdAlign;
    levelStride_   = CeilAlign(aUnit, static_cast<int64_t>(kBlockF32));

    pipe_->InitBuffer(preRes_,  td->preBufSize);
    pipe_->InitBuffer(preTail_, td->preBufSize);
    pipe_->InitBuffer(cacheBuf_, td->cacheBufUbSize);
    pipe_->InitBuffer(muBuf_,   td->redBufSize);
    pipe_->InitBuffer(rstdBuf_, td->redBufSize);
    for (int32_t k = 0; k < kPoolSlotCnt; k++) {
        pipe_->InitBuffer(prePool_[k], td->preBufSize);
    }
    for (int32_t k = 0; k < kPoolSlotCnt; k++) {
        pipe_->InitBuffer(postIn_[k], td->postBufSize);
    }
    for (int32_t k = 0; k < kPoolSlotCnt; k++) {
        pipe_->InitBuffer(postOut_[k], td->postBufSize);
    }

    evMTE2toV_ = static_cast<int32_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
    evVtoMTE2_ = static_cast<int32_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE2));
    evVtoMTE3_ = static_cast<int32_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
    evMte3toV_ = static_cast<int32_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_V));
}

// 调度偏移
template <typename D_T, bool IS_MUL_MODE>
__aicore__ inline void DuaQuantizeAddLayerNormBaseKernel<D_T, IS_MUL_MODE>::UnravelBlockLoop(
    int64_t& aLoopStart, int64_t& aLoopEnd)
{
    const int64_t blockIdx = GetBlockIdx();
    if (blockIdx < td_->aBigCoreCnt) {
        aLoopStart = blockIdx * td_->aBigCoreLoopCnt;
        aLoopEnd   = aLoopStart + td_->aBigCoreLoopCnt;
    } else {
        aLoopStart = td_->aBigCoreCnt * td_->aBigCoreLoopCnt +
                     (blockIdx - td_->aBigCoreCnt) * td_->aSmallCoreLoopCnt;
        aLoopEnd   = aLoopStart + td_->aSmallCoreLoopCnt;
    }
}

template <typename D_T, bool IS_MUL_MODE>
__aicore__ inline void DuaQuantizeAddLayerNormBaseKernel<D_T, IS_MUL_MODE>::UnravelALoop(
    int64_t aLoopIdx, int64_t& aIdx, int64_t& aSplitChunkIdx)
{
    aSplitChunkIdx = aLoopIdx % td_->aSplitChunkCnt;
    aIdx = aLoopIdx / td_->aSplitChunkCnt;
}

template <typename D_T, bool IS_MUL_MODE>
__aicore__ inline int64_t DuaQuantizeAddLayerNormBaseKernel<D_T, IS_MUL_MODE>::InGmOffMain(
    int64_t aIdx, int64_t aChunk, int64_t rOff) const
{
    return aIdx * td_->rDim + aChunk * td_->aUbFactor + rOff;
}

template <typename D_T, bool IS_MUL_MODE>
__aicore__ inline int64_t DuaQuantizeAddLayerNormBaseKernel<D_T, IS_MUL_MODE>::InGmOffParam(
    int64_t rOff) const
{
    return rOff;   // [W] 参数 1D，沿 A 广播（strideA=0）
}

template <typename D_T, bool IS_MUL_MODE>
__aicore__ inline int64_t DuaQuantizeAddLayerNormBaseKernel<D_T, IS_MUL_MODE>::OutGmOff(
    int64_t aIdx, int64_t aChunk, int64_t rOff) const
{
    return aIdx * td_->rDim + aChunk * td_->aUbFactor + rOff;   // N1 变体三输出全形 [A,W]
}

template <typename D_T, bool IS_MUL_MODE>
__aicore__ inline uint16_t DuaQuantizeAddLayerNormBaseKernel<D_T, IS_MUL_MODE>::GetCacheID(
    int64_t idx) const
{
    // count_ones(idx ^ (idx+1)) − 1（二分树叶到根路径编号）
    uint64_t x = static_cast<uint64_t>(idx) ^ static_cast<uint64_t>(idx + 1);
    uint16_t c = 0;
    while (x) {
        c += static_cast<uint16_t>(x & 1U);
        x >>= 1U;
    }
    return static_cast<uint16_t>(c - 1);
}

template <typename D_T, bool IS_MUL_MODE>
__aicore__ inline int64_t DuaQuantizeAddLayerNormBaseKernel<D_T, IS_MUL_MODE>::FindNearestPower2(uint64_t n)
{
    // 严格小于 n 的最大 2 幂
    if (n == 0) {
        return 0;
    }
    if (n <= 2) {
        return 1;
    }
    int64_t p = 1;
    while (p * 2 < static_cast<int64_t>(n)) {
        p *= 2;
    }
    return p;
}

template <typename D_T, bool IS_MUL_MODE>
__aicore__ inline int64_t DuaQuantizeAddLayerNormBaseKernel<D_T, IS_MUL_MODE>::CalLog2(uint64_t n)
{
    int64_t l = 0;
    while ((1ULL << l) < n) {
        l++;
    }
    return l;
}

// Process
template <typename D_T, bool IS_MUL_MODE>
__aicore__ inline void DuaQuantizeAddLayerNormBaseKernel<D_T, IS_MUL_MODE>::Process()
{
    // 早退守卫
    if (static_cast<int64_t>(GetBlockIdx()) >= static_cast<int64_t>(td_->usedCoreNum)) {
        return;
    }

    int64_t aLoopStart;
    int64_t aLoopEnd;
    UnravelBlockLoop(aLoopStart, aLoopEnd);              // B1：blockIdx ≥ usedCoreNum → 空范围

    for (int64_t aLoopIdx = aLoopStart; aLoopIdx < aLoopEnd; ++aLoopIdx) {
        int64_t aIdx;
        int64_t aSplitChunkIdx;
        UnravelALoop(aLoopIdx, aIdx, aSplitChunkIdx);
        const int64_t a0   = aIdx + aSplitChunkIdx * td_->aUbFactor;   // 本 tile 起始行
        const int64_t aLen = min(td_->aUbFactor, td_->aDim - a0);       // B2：aLoop 尾块
        curA0_ = a0;                                                    // 供 pass1/pass2 chunk 处理定位 GM 行
        // pass1（sum 遍）：x_f32 树归约 → mu
        for (int64_t rIdx = 0; rIdx < bisectionPos_; ++rIdx) {
            ProcessOneRChunk(rIdx * td_->rUbFactor, aLen,
                             min(td_->rUbFactor, td_->rDim - rIdx * td_->rUbFactor), /*pass2=*/false);
            if (rIdx < bisectionTail_) {                     // B8 Phase A：配对二分尾块
                ProcessOneRChunk((rIdx + bisectionPos_) * td_->rUbFactor, aLen,
                                 min(td_->rUbFactor, td_->rDim - (rIdx + bisectionPos_) * td_->rUbFactor),
                                 /*pass2=*/false);
            }
            DoCachingVf(GetCacheID(rIdx));
        }
        TreeEpilogueMu();                                    // VF6：mu = 树根×invRTotal → ub_mu

        // pass2（sumsq 遍，cacheBuf 串行复用）
        for (int64_t rIdx = 0; rIdx < bisectionPos_; ++rIdx) {
            ProcessOneRChunk(rIdx * td_->rUbFactor, aLen,
                             min(td_->rUbFactor, td_->rDim - rIdx * td_->rUbFactor), /*pass2=*/true);
            if (rIdx < bisectionTail_) {
                ProcessOneRChunk((rIdx + bisectionPos_) * td_->rUbFactor, aLen,
                                 min(td_->rUbFactor, td_->rDim - (rIdx + bisectionPos_) * td_->rUbFactor),
                                 /*pass2=*/true);
            }
            DoCachingVf(GetCacheID(rIdx));
        }
        TreeEpilogueRstd();                                  // VF8：var→ve→rstd → ub_rstd

        // pass3（post：归一化+双路量化+三输出，晚用前置）
        for (int64_t rChunk = 0; rChunk < td_->rLoopCntTotal; ++rChunk) {
            const int64_t rOff = rChunk * td_->rUbFactor;
            const int64_t rLen = min(td_->rUbFactor, td_->rDim - rOff);   // B3：partial chunk
            PostChunk(a0, aLen, rOff, rLen);                  // VF9→VF10→VF11~VF14 + CopyOut ×3
        }
    }
}

// 段函数体实现

template <typename D_T, bool IS_MUL_MODE>
__aicore__ inline void DuaQuantizeAddLayerNormBaseKernel<D_T, IS_MUL_MODE>::ProcessOneRChunk(
    int64_t rOff, int64_t aLen, int64_t rLen, bool pass2)
{
    // 本 chunk 归属：main（globalRIdx<bisectionPos，覆盖写 cache 槽）/ tail（Phase A，累加进配对槽）
    const int64_t globalRIdx = rOff / td_->rUbFactor;
    const bool isTail = (globalRIdx >= bisectionPos_);
    const int64_t pairIdx = isTail ? (globalRIdx - bisectionPos_) : globalRIdx;
    const uint16_t cacheID = GetCacheID(pairIdx);

    const int64_t inGmOff = InGmOffMain(curA0_, 0, rOff);

    // CopyIn x1/x2/bias → prePool（晚用前置：VF1 融合要求三输入同时就位）
    DoCopyInMain(inGmOff, aLen, rLen, x1Gm_, prePool_[0]);
    DoCopyInMain(inGmOff, aLen, rLen, x2Gm_, prePool_[1]);
    DoCopyInParam(InGmOffParam(rOff), aLen, rLen, biasGm_, prePool_[2]);
    SetFlag<HardEvent::MTE2_V>(evMTE2toV_);
    WaitFlag<HardEvent::MTE2_V>(evMTE2toV_);

    __ubuf__ D_T* t1 = reinterpret_cast<__ubuf__ D_T*>(prePool_[0].Get<D_T>().GetPhyAddr());
    __ubuf__ D_T* t2 = reinterpret_cast<__ubuf__ D_T*>(prePool_[1].Get<D_T>().GetPhyAddr());
    __ubuf__ D_T* tb = reinterpret_cast<__ubuf__ D_T*>(prePool_[2].Get<D_T>().GetPhyAddr());
    __ubuf__ float* preRes = reinterpret_cast<__ubuf__ float*>(preRes_.Get<float>().GetPhyAddr());

    const uint32_t total = static_cast<uint32_t>(td_->aUbFactor * td_->innerAProdAlign *
                                                 td_->rUbFactorAlign * td_->innerRProdAlign);
    const uint16_t rep = static_cast<uint16_t>((total + kRepF32U - 1) / kRepF32U);
    const uint32_t rowF32 = static_cast<uint32_t>(td_->rUbFactorAlign * td_->innerRProdAlign);
    const uint32_t laneA  = static_cast<uint32_t>(td_->aUbFactor * td_->innerAProdAlign);  // mu/rstd 行数

    if (!pass2) {
        asc_vf_call<VF1PreImpl<D_T>>(t1, t2, tb, preRes, total, rep);        // VF1：x_f32
    } else {
        __ubuf__ float* mu = reinterpret_cast<__ubuf__ float*>(muBuf_.Get<float>().GetPhyAddr());
        // VF7：xc²。mu 回扩契约：外层每轮一行、行索引 = 轮号 —— 调用侧按 isTailR_
        // 二选一（VF 内禁运行时 if/else，故布局走模板参数；）。laneA ≤ 500（UB 预算所限）→ uint16_t 安全。
        if (isTailR_) {
            asc_vf_call<VF7CenterImpl<D_T, true>>(t1, t2, tb, mu, preRes,
                static_cast<uint16_t>(laneA), rowF32);           // A 在外：rowCnt=laneA, rowW=rowF32
        } else {
            asc_vf_call<VF7CenterImpl<D_T, false>>(t1, t2, tb, mu, preRes,
                static_cast<uint16_t>(1), laneA);                // A 在内：rowCnt=1, rowW=laneA
        }
    }

    // pad 清零
    // 门控只在函数内（rLen < rUbFactorAlign），此处不得再前置 rLen < rUbFactor 的拦截：
    // rLen == rUbFactor < rUbFactorAlign 时 pad 区非空，多一层拦截会让整个 VF2 被跳过、漏清。
    ClearChunkExtensionVf(preRes, rLen);
    if (isTailR_) {
        ClearInnerBurstTailPadVf(preRes, rLen);
    }

    // ReduceSum 高阶（AR/RA）：src=preRes_，sharedTmp=preTail_，dst=cache 槽 或 tail scratch(rstdBuf_)
    const int32_t levelOff = static_cast<int32_t>(cacheID) * static_cast<int32_t>(levelStride_);
    if (!isTail) {
        if (isTailR_) {
            uint32_t srcShape[2] = {laneA, rowF32};
            AscendC::ReduceSum<float, AscendC::Pattern::Reduce::AR, /*isReuseSource=*/true>(
                cacheBuf_.Get<float>()[levelOff], preRes_.Get<float>(),
                preTail_.Get<uint8_t>(), srcShape, /*srcInnerPad=*/true);
        } else {
            uint32_t srcShape[2] = {rowF32, laneA};
            AscendC::ReduceSum<float, AscendC::Pattern::Reduce::RA, /*isReuseSource=*/true>(
                cacheBuf_.Get<float>()[levelOff], preRes_.Get<float>(),
                preTail_.Get<uint8_t>(), srcShape, /*srcInnerPad=*/true);
        }
    } else {
        if (isTailR_) {
            uint32_t srcShape[2] = {laneA, rowF32};
            AscendC::ReduceSum<float, AscendC::Pattern::Reduce::AR, /*isReuseSource=*/true>(
                rstdBuf_.Get<float>(), preRes_.Get<float>(),
                preTail_.Get<uint8_t>(), srcShape, /*srcInnerPad=*/true);
        } else {
            uint32_t srcShape[2] = {rowF32, laneA};
            AscendC::ReduceSum<float, AscendC::Pattern::Reduce::RA, /*isReuseSource=*/true>(
                rstdBuf_.Get<float>(), preRes_.Get<float>(),
                preTail_.Get<uint8_t>(), srcShape, /*srcInnerPad=*/true);
        }
        // 尾块累加进配对 cache 槽（Phase A：cacheBuf[cacheID] += tail reduce）
        __ubuf__ float* cachePtr = reinterpret_cast<__ubuf__ float*>(cacheBuf_.Get<float>().GetPhyAddr());
        __ubuf__ float* tailPtr = reinterpret_cast<__ubuf__ float*>(rstdBuf_.Get<float>().GetPhyAddr());
        const uint16_t repA = static_cast<uint16_t>((laneA + kRepF32U - 1) / kRepF32U);
        asc_vf_call<AccumIntoImpl>(cachePtr + levelOff, tailPtr, laneA, repA);
    }

    // prePool 释放：本轮 VF 已消费完，发屏障供下轮 CopyIn 覆写（自足屏障，保守正确）
    SetFlag<HardEvent::V_MTE2>(evVtoMTE2_);
    WaitFlag<HardEvent::V_MTE2>(evVtoMTE2_);
}

// ExtensionPad 清零（partial chunk）：tail-R 逐 A entry 清尾 / tail-A 线性清尾
template <typename D_T, bool IS_MUL_MODE>
__aicore__ inline void DuaQuantizeAddLayerNormBaseKernel<D_T, IS_MUL_MODE>::ClearChunkExtensionVf(
    __ubuf__ float* base, int64_t rLen)
{
    // 门控按区间判空：pad 区为 [rLen, rUbFactorAlign)。rUbFactorAlign 被抬到 ≥32 后，
    // rLen == rUbFactor < rUbFactorAlign 同样是非空 pad 区，而 ReduceSum 会整行 rUbFactorAlign
    // 个元素求和，漏清即污染 mu/rstd。
    // 本函数与 ClearInnerBurstTailPadVf（清 [rLen, CeilAlign(rLen, bsInput))）成对，
    // 两者并集恰好覆盖 [rLen, rUbFactorAlign)，任一单独都不足。
    if (rLen >= td_->rUbFactorAlign) {
        return;
    }
    if (isTailR_) {
        const uint32_t aBundleEntries = static_cast<uint32_t>(td_->aUbFactor * td_->innerAProdAlign);
        const uint32_t innerRPA = static_cast<uint32_t>(td_->innerRProdAlign);
        const uint32_t rLenInner = static_cast<uint32_t>(rLen) * innerRPA;
        const uint32_t extStart = ((rLenInner + kBlockF32 - 1) / kBlockF32) * kBlockF32;
        const uint32_t aStride = static_cast<uint32_t>(td_->rUbFactorAlign) * innerRPA;
        if (extStart >= aStride) {
            return;
        }
        const uint32_t extLanes = aStride - extStart;
        const uint32_t repPerA = (extLanes + kRepF32 - 1) / kRepF32;
        asc_vf_call<ClearChunkExtTailRVfImpl>(base, extStart, aStride, extLanes,
                                              static_cast<uint16_t>(aBundleEntries), static_cast<uint16_t>(repPerA));
    } else {
        const uint32_t cellElems = static_cast<uint32_t>(td_->aUbFactor * td_->innerAProdAlign * td_->innerRProdAlign);
        const uint32_t startElem = static_cast<uint32_t>(rLen) * cellElems;
        const uint32_t totalClear = (static_cast<uint32_t>(td_->rUbFactor) - static_cast<uint32_t>(rLen)) * cellElems;
        const uint32_t repCount = (totalClear + kRepF32 - 1) / kRepF32;
        asc_vf_call<ClearChunkExtTailAVfImpl>(base, startElem, totalClear, static_cast<uint16_t>(repCount));
    }
}

// BurstPad 清零（tail-R 尾轴非 block 对齐）：sub-block pad 位逐行清零
template <typename D_T, bool IS_MUL_MODE>
__aicore__ inline void DuaQuantizeAddLayerNormBaseKernel<D_T, IS_MUL_MODE>::ClearInnerBurstTailPadVf(
    __ubuf__ float* base, int64_t rLen)
{
    const uint32_t bsInput = kBlockBytes / static_cast<uint32_t>(sizeof(D_T));
    const uint32_t validR = static_cast<uint32_t>(rLen);   // 本算子单 R 轴：rSplit 即 lastR
    if (validR % bsInput == 0) {
        return;
    }
    const uint32_t rowStride = static_cast<uint32_t>(td_->rUbFactorAlign * td_->innerRProdAlign);
    const uint32_t rowCnt = static_cast<uint32_t>(td_->aUbFactor * td_->innerAProdAlign);
    const uint32_t padEndInRow = ((validR + bsInput - 1) / bsInput) * bsInput;
    const uint32_t partialBlockIdx = validR / kBlockF32;
    const uint32_t partialStartInBlock = validR % kBlockF32;
    const uint32_t padEnd = padEndInRow - partialBlockIdx * kBlockF32;
    asc_vf_call<ClearInnerBurstTailPadVfImpl>(base, static_cast<uint16_t>(rowCnt), static_cast<int32_t>(rowStride),
                                              static_cast<int32_t>(partialBlockIdx * kBlockF32), padEnd,
                                              partialStartInBlock);
}

template <typename D_T, bool IS_MUL_MODE>
__aicore__ inline void DuaQuantizeAddLayerNormBaseKernel<D_T, IS_MUL_MODE>::DoCachingVf(uint16_t cacheID)
{
    const uint32_t laneN = static_cast<uint32_t>(td_->aUbFactor * td_->innerAProdAlign);
    const uint32_t levelStride = static_cast<uint32_t>(levelStride_);
    const int32_t levelOff = static_cast<int32_t>(cacheID) * static_cast<int32_t>(levelStride);
    const uint16_t repeatTime = static_cast<uint16_t>((laneN + kRepF32U - 1) / kRepF32U);
    __ubuf__ float* cachePtr = reinterpret_cast<__ubuf__ float*>(cacheBuf_.Get<float>().GetPhyAddr());
    asc_vf_call<DoCachingVfImpl>(cachePtr, laneN, levelStride, levelOff, repeatTime, cacheID);
}

template <typename D_T, bool IS_MUL_MODE>
__aicore__ inline void DuaQuantizeAddLayerNormBaseKernel<D_T, IS_MUL_MODE>::TreeEpilogueMu()
{
    const uint32_t laneN = static_cast<uint32_t>(td_->aUbFactor * td_->innerAProdAlign);
    const int32_t rootOff = static_cast<int32_t>(cacheCount_ - 1) * static_cast<int32_t>(levelStride_);
    const uint16_t rep = static_cast<uint16_t>((laneN + kRepF32U - 1) / kRepF32U);
    __ubuf__ float* root = reinterpret_cast<__ubuf__ float*>(cacheBuf_.Get<float>().GetPhyAddr()) + rootOff;
    __ubuf__ float* mu = reinterpret_cast<__ubuf__ float*>(muBuf_.Get<float>().GetPhyAddr());
    asc_vf_call<VF6MuImpl>(root, mu, td_->invRTotal, laneN, rep);
}

template <typename D_T, bool IS_MUL_MODE>
__aicore__ inline void DuaQuantizeAddLayerNormBaseKernel<D_T, IS_MUL_MODE>::TreeEpilogueRstd()
{
    const uint32_t laneN = static_cast<uint32_t>(td_->aUbFactor * td_->innerAProdAlign);
    const int32_t rootOff = static_cast<int32_t>(cacheCount_ - 1) * static_cast<int32_t>(levelStride_);
    const uint16_t rep = static_cast<uint16_t>((laneN + kRepF32U - 1) / kRepF32U);
    __ubuf__ float* root = reinterpret_cast<__ubuf__ float*>(cacheBuf_.Get<float>().GetPhyAddr()) + rootOff;
    __ubuf__ float* rstd = reinterpret_cast<__ubuf__ float*>(rstdBuf_.Get<float>().GetPhyAddr());
    asc_vf_call<VF8RstdImpl>(root, rstd, td_->invRTotal, td_->epsilon, laneN, rep);
}

template <typename D_T, bool IS_MUL_MODE>
__aicore__ inline void DuaQuantizeAddLayerNormBaseKernel<D_T, IS_MUL_MODE>::PostChunk(
    int64_t a0, int64_t aLen, int64_t rOff, int64_t rLen)
{
    const int64_t inGmOff  = InGmOffMain(a0, 0, rOff);
    const int64_t parGmOff = InGmOffParam(rOff);
    const int64_t outGmOff = OutGmOff(a0, 0, rOff);

    const uint32_t total = static_cast<uint32_t>(td_->aUbFactor * td_->innerAProdAlign *
                                                 td_->rUbFactorAlign * td_->innerRProdAlign);
    const uint16_t rep = static_cast<uint16_t>((total + kRepF32U - 1) / kRepF32U);
    const uint32_t rowF32 = static_cast<uint32_t>(td_->rUbFactorAlign * td_->innerRProdAlign);
    const uint32_t laneA  = static_cast<uint32_t>(td_->aUbFactor * td_->innerAProdAlign);  // mu/rstd 行数

    // 槽角色：I1..I3=postIn_[0..2]（搬入，段间覆写）；O4=postOut_[0](x_f32)
    // O5=postOut_[1](norm_out，跨双路量化驻留)；O6=postOut_[2](x_out/mul staging)
    __ubuf__ D_T*    i1 = reinterpret_cast<__ubuf__ D_T*>(postIn_[0].Get<D_T>().GetPhyAddr());
    __ubuf__ D_T*    i2 = reinterpret_cast<__ubuf__ D_T*>(postIn_[1].Get<D_T>().GetPhyAddr());
    __ubuf__ D_T*    i3 = reinterpret_cast<__ubuf__ D_T*>(postIn_[2].Get<D_T>().GetPhyAddr());
    __ubuf__ float*  o4 = reinterpret_cast<__ubuf__ float*>(postOut_[0].Get<float>().GetPhyAddr());
    __ubuf__ float*  o5 = reinterpret_cast<__ubuf__ float*>(postOut_[1].Get<float>().GetPhyAddr());
    __ubuf__ float*  o6 = reinterpret_cast<__ubuf__ float*>(postOut_[2].Get<float>().GetPhyAddr());
    __ubuf__ float*  mu   = reinterpret_cast<__ubuf__ float*>(muBuf_.Get<float>().GetPhyAddr());
    __ubuf__ float*  rstd = reinterpret_cast<__ubuf__ float*>(rstdBuf_.Get<float>().GetPhyAddr());

    // 段首 WAR（V→MTE2）：post 池 postIn_[0..2] 在上一轮 PostChunk 已被 V 读过，
    // 本轮首次 CopyIn 必须等这些 V 读完成，否则 MTE2 覆写可与 V 读乱序（段间覆写前恒发 Set）。
    SetFlag<HardEvent::V_MTE2>(evVtoMTE2_);
    WaitFlag<HardEvent::V_MTE2>(evVtoMTE2_);

    // CopyIn x1/x2/bias → VF9（x_f32=O4 重算 + x_out=O6 缩位）
    DoCopyInMain(inGmOff, aLen, rLen, x1Gm_, postIn_[0]);
    DoCopyInMain(inGmOff, aLen, rLen, x2Gm_, postIn_[1]);
    DoCopyInParam(parGmOff, aLen, rLen, biasGm_, postIn_[2]);
    SetFlag<HardEvent::MTE2_V>(evMTE2toV_);
    WaitFlag<HardEvent::MTE2_V>(evMTE2toV_);
    __ubuf__ D_T* xo = reinterpret_cast<__ubuf__ D_T*>(postOut_[2].Get<D_T>().GetPhyAddr());
    asc_vf_call<VF9RecomputeImpl<D_T>>(i1, i2, i3, o4, xo, total, rep);

    // CopyOut x
    SetFlag<HardEvent::V_MTE3>(evVtoMTE3_);
    WaitFlag<HardEvent::V_MTE3>(evVtoMTE3_);
    DoCopyOutMain(postOut_[2].Get<D_T>(), xGm_[outGmOff], aLen, rLen);
    SetFlag<HardEvent::MTE3_V>(evMte3toV_);
    WaitFlag<HardEvent::MTE3_V>(evMte3toV_);

    // post 池 WAR V_MTE2：VF9 已消费 i1/i2/i3，覆写前必须释放 V 读
    SetFlag<HardEvent::V_MTE2>(evVtoMTE2_);
    WaitFlag<HardEvent::V_MTE2>(evVtoMTE2_);

    // CopyIn gamma/beta → VF10（归一化 norm_out=O5）
    DoCopyInParam(parGmOff, aLen, rLen, gammaGm_, postIn_[0]);
    DoCopyInParam(parGmOff, aLen, rLen, betaGm_,  postIn_[1]);
    SetFlag<HardEvent::MTE2_V>(evMTE2toV_);
    WaitFlag<HardEvent::MTE2_V>(evMTE2toV_);
    // VF10 归一化。mu/rstd 回扩契约：外层每轮一行、行索引 = 轮号，布局走模板参数
    if (isTailR_) {
        asc_vf_call<VF10PostNormImpl<D_T, true>>(o4, mu, rstd, i1, i2, o5,
            static_cast<uint16_t>(laneA), rowF32);               // A 在外：rowCnt=laneA, rowW=rowF32
    } else {
        asc_vf_call<VF10PostNormImpl<D_T, false>>(o4, mu, rstd, i1, i2, o5,
            static_cast<uint16_t>(1), laneA);                    // A 在内：rowCnt=1, rowW=laneA
    }

    // post 池 WAR V_MTE2：VF10 已消费 i1/i2，覆写前释放
    SetFlag<HardEvent::V_MTE2>(evVtoMTE2_);
    WaitFlag<HardEvent::V_MTE2>(evVtoMTE2_);

    // 量化路 1：scales1 → VF11(mul1=O6) → zp1 → VF12(y1=O4 int8) → CopyOut y1
    DoCopyInParam(parGmOff, aLen, rLen, scales1Gm_, postIn_[0]);
    SetFlag<HardEvent::MTE2_V>(evMTE2toV_);
    WaitFlag<HardEvent::MTE2_V>(evMTE2toV_);
    asc_vf_call<VFQuantScaleImpl<D_T, IS_MUL_MODE>>(o5, i1, o6, total, rep);
    // WAR（V→MTE2）：VF11 是 i1(scales1) 的末次消费，同一槽被 scales2 覆写前必须无条件发此 Set，
    // 不得关进 hasZp1 分支：否则 hasZp1==false 时 scales2 的 CopyIn 可与 VF11 的读乱序，
    // 使 y1 用 scales2 量化（y2 本就用 s2 故不受影响）。
    SetFlag<HardEvent::V_MTE2>(evVtoMTE2_);
    WaitFlag<HardEvent::V_MTE2>(evVtoMTE2_);
    if (td_->hasZp1) {
        DoCopyInParam(parGmOff, aLen, rLen, zp1Gm_, postIn_[1]);
        SetFlag<HardEvent::MTE2_V>(evMTE2toV_);
        WaitFlag<HardEvent::MTE2_V>(evMTE2toV_);
        __ubuf__ int8_t* y = reinterpret_cast<__ubuf__ int8_t*>(postOut_[0].Get<int8_t>().GetPhyAddr());
        asc_vf_call<VFQuantSatZpImpl<D_T, true>>(o6, i2, y, total, rep);
    } else {
        __ubuf__ int8_t* y = reinterpret_cast<__ubuf__ int8_t*>(postOut_[0].Get<int8_t>().GetPhyAddr());
        asc_vf_call<VFQuantSatZpImpl<D_T, false>>(o6, i2, y, total, rep);
    }
    SetFlag<HardEvent::V_MTE3>(evVtoMTE3_);
    WaitFlag<HardEvent::V_MTE3>(evVtoMTE3_);
    DoCopyOutMain(postOut_[0].Get<int8_t>(), y1Gm_[outGmOff], aLen, rLen);
    SetFlag<HardEvent::MTE3_V>(evMte3toV_);
    WaitFlag<HardEvent::MTE3_V>(evMte3toV_);

    // 量化路 2：scales2 → VF13(mul2=O6) → zp2 → VF14(y2=O4 int8) → CopyOut y2
    DoCopyInParam(parGmOff, aLen, rLen, scales2Gm_, postIn_[0]);
    SetFlag<HardEvent::MTE2_V>(evMTE2toV_);
    WaitFlag<HardEvent::MTE2_V>(evMTE2toV_);
    asc_vf_call<VFQuantScaleImpl<D_T, IS_MUL_MODE>>(o5, i1, o6, total, rep);
    if (td_->hasZp2) {
        // WAR（V→MTE2）：VF12 是 i2(zp1) 的末次消费，同一槽被 zp2 覆写前必须发此 Set：
        // 否则 zp2 的 CopyIn 可与 VF12 的读乱序，使 y1 用 zp2 偏移（y2 本就用 zp2 故不受影响）。
        SetFlag<HardEvent::V_MTE2>(evVtoMTE2_);
        WaitFlag<HardEvent::V_MTE2>(evVtoMTE2_);
        DoCopyInParam(parGmOff, aLen, rLen, zp2Gm_, postIn_[1]);
        SetFlag<HardEvent::MTE2_V>(evMTE2toV_);
        WaitFlag<HardEvent::MTE2_V>(evMTE2toV_);
        __ubuf__ int8_t* y = reinterpret_cast<__ubuf__ int8_t*>(postOut_[0].Get<int8_t>().GetPhyAddr());
        asc_vf_call<VFQuantSatZpImpl<D_T, true>>(o6, i2, y, total, rep);
    } else {
        __ubuf__ int8_t* y = reinterpret_cast<__ubuf__ int8_t*>(postOut_[0].Get<int8_t>().GetPhyAddr());
        asc_vf_call<VFQuantSatZpImpl<D_T, false>>(o6, i2, y, total, rep);
    }
    SetFlag<HardEvent::V_MTE3>(evVtoMTE3_);
    WaitFlag<HardEvent::V_MTE3>(evVtoMTE3_);
    DoCopyOutMain(postOut_[0].Get<int8_t>(), y2Gm_[outGmOff], aLen, rLen);
    SetFlag<HardEvent::MTE3_V>(evMte3toV_);
    WaitFlag<HardEvent::MTE3_V>(evMte3toV_);
}

template <typename D_T, bool IS_MUL_MODE>
__aicore__ inline void DuaQuantizeAddLayerNormBaseKernel<D_T, IS_MUL_MODE>::DoCopyInMain(
    int64_t gmOff, int64_t aLen, int64_t rLen, const GlobalTensor<D_T>& srcGm, TBuf<TPosition::VECCALC>& dst)
{
    // 主数据 [aLen, rLen] 2D 转置装入：GM 行距=rDim，UB 行距=rUbFactorAlign（统一布局契约）
    // isPad=false，partial chunk pad 区由 VF2/VF3 承接
    const int64_t dtBytes = static_cast<int64_t>(sizeof(D_T));
    // tail-A（ARA 退化，A 内层布局）整块 1D 连续搬运，不走下面的 2D 行距：
    // 该路 rDim=1、rLen=1、rUbFactorAlign=1，2D 式会退化成 srcStride=0（每"行"读同一地址）、
    // dstStride=(4-32)/32 → uint32 极大。A 维在 GM 上连续（axisStride=1），
    // 故整块即 [gmOff, gmOff+aLen*rLen) 一段。
    if (!isTailR_) {
        DataCopyExtParams e1{};
        e1.blockCount = 1;
        e1.blockLen   = static_cast<uint32_t>(aLen * rLen * dtBytes);
        e1.srcStride = 0;
        e1.dstStride = 0;
        e1.rsv = 0;
        DataCopyPadExtParams<D_T> p1{false, 0, 0, 0};
        DataCopyPad(dst.Get<D_T>(), srcGm[gmOff], e1, p1);
        return;
    }
    DataCopyExtParams ext{};
    ext.blockCount = static_cast<uint16_t>(aLen);
    ext.blockLen   = static_cast<uint32_t>(rLen * dtBytes);
    ext.srcStride  = static_cast<int64_t>((td_->rDim - rLen) * dtBytes);
    const int64_t rowBytes  = td_->rUbFactorAlign * dtBytes;
    const int64_t copyBytes = CeilAlign(rLen * dtBytes, static_cast<int64_t>(kBlockBytes));
    ext.dstStride  = static_cast<uint32_t>((rowBytes - copyBytes) / static_cast<int64_t>(kBlockBytes));
    ext.rsv        = 0;
    DataCopyPadExtParams<D_T> pad{false, 0, 0, 0};
    DataCopyPad(dst.Get<D_T>(), srcGm[gmOff], ext, pad);
}

template <typename D_T, bool IS_MUL_MODE>
__aicore__ inline void DuaQuantizeAddLayerNormBaseKernel<D_T, IS_MUL_MODE>::DoCopyInParam(
    int64_t gmOff, int64_t aLen, int64_t rLen, const GlobalTensor<D_T>& paramGm,
    TBuf<TPosition::VECCALC>& dst)
{
    // [W] 参数随路 A 广播（NDDMA DataCopy<D_T,2>）：内层 W 连续 srcStride=1，外层 A srcStride=0 原地重读。
    // UB 外层落位行距与主数据一致（= rUbFactorAlign），单位=元素数（非字节）。
    // 外层落位行距按布局分派：AR（A 在外）用 UF 行距；tail-A（A 在内）用 1（A 连续落位）。
    // ARA 退化路 rDim=1、UF=1，用 UF 行距会把 A 维落错位（同 DoCopyInMain）。
    const int64_t dstOuterStride = isTailR_ ? td_->rUbFactorAlign : 1;
    NdDmaLoopInfo<2> loopInfo{
        {1, 0},
        {1, static_cast<uint32_t>(dstOuterStride)},
        {static_cast<uint32_t>(rLen), static_cast<uint32_t>(aLen)},
        {0, 0}, {0, 0}};
    NdDmaParams<D_T, 2> params{loopInfo, 0};
    // [RegBase-native] 本段不经高阶 DataCopyPad，直接下发 NDDMA 描述符（NdDmaLoopInfo/NdDmaParams）；
    // NdDmaDci 刷新 NDDMA cache，DataCopy 前必调。
    NdDmaDci();
    DataCopy<D_T, 2>(dst.Get<D_T>(), paramGm[gmOff], params);
}

template <typename D_T, bool IS_MUL_MODE>
template <typename ET>
__aicore__ inline void DuaQuantizeAddLayerNormBaseKernel<D_T, IS_MUL_MODE>::DoCopyOutMain(
    const LocalTensor<ET>& src, GlobalTensor<ET> dstGm, int64_t aLen, int64_t rLen)
{
    // UB→GM：UB 行距=rUbFactorAlign×sizeof(D_T)（统一布局契约），行占=CeilAlign(rLen×sizeof(ET),32)
    // GM dense [A,W] 行距=rDim×sizeof(ET)。MTE3 无 padParams。
    const int64_t etBytes = static_cast<int64_t>(sizeof(ET));
    // tail-A（ARA 退化，A 内层布局）整块 1D 连续写回，不走下面的 2D 行距
    // （同 DoCopyInMain：该路 rDim=1/rLen=1/rUbFactorAlign=1，2D 式退化出负 stride）。
    if (!isTailR_) {
        DataCopyExtParams o1{};
        o1.blockCount = 1;
        o1.blockLen   = static_cast<uint32_t>(aLen * rLen * etBytes);
        o1.srcStride = 0;
        o1.dstStride = 0;
        o1.rsv = 0;
        DataCopyPad(dstGm[0], src, o1);
        return;
    }
    DataCopyExtParams out{};
    out.blockCount = static_cast<uint16_t>(aLen);
    out.blockLen   = static_cast<uint32_t>(rLen * etBytes);
    // UB 侧行跨距按输出元素类型 ET 计算：int8 输出时行宽 = rUbFactorAlign × 1B，
    // 不是 × sizeof(D_T)；用 sizeof(D_T) 会使 y1/y2 从第 2 行起读错 UB 位置。
    const int64_t rowBytes  = td_->rUbFactorAlign * etBytes;
    const int64_t copyBytes = CeilAlign(rLen * etBytes, static_cast<int64_t>(kBlockBytes));
    // 行距契约：UB 侧 stride 不允许负值。若 rowBytes < copyBytes（即
    // rUbFactorAlign × etBytes < CeilAlign(rLen × etBytes, 32)），本式为负，
    // 会被整数除法向零截断成 0，令块按 copyBytes 递进而真实行距为 rowBytes，第 2 行起整行读错。
    // host tiling 保证 rUbFactorAlign ≡ 0 (mod 32)，故 rowBytes ≥ copyBytes，本式恒非负。
    out.srcStride  = static_cast<uint32_t>((rowBytes - copyBytes) / static_cast<int64_t>(kBlockBytes));
    out.dstStride  = static_cast<int64_t>((td_->rDim - rLen) * etBytes);
    out.rsv        = 0;
    DataCopyPad(dstGm[0], src, out);
}

} // namespace NsDuaQuantizeAddLayerNorm

#endif // DUA_QUANTIZE_ADD_LAYER_NORM_BASE_H_
