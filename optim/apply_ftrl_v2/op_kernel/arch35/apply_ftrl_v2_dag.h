/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it
 * under the terms of the CANN Open Software License Agreement Version 2.0
 * (the "License"). You may not use this file except in compliance with the License.
 * Please refer to the License for details.
 */

/* !
 * \file apply_ftrl_v2_dag.h
 * \brief ApplyFtrlV2算子的DAG计算图定义（使用自定义Op实现）
 */

#ifndef CANN_CUSTOM_OPS_APPLY_FTRL_V2_DAG_H
#define CANN_CUSTOM_OPS_APPLY_FTRL_V2_DAG_H

#include "atvoss/util/dag.h"
#include "atvoss/util/vec.h"
#include "atvoss/util/placeholder.h"

#ifdef __CCE_AICORE__
#include "kernel_operator.h"
#include "op_kernel/math_util.h"
#endif

namespace ApplyFtrlV2CustomCalc {
    #ifdef __CCE_AICORE__
    using namespace Ops::Base;
    using namespace AscendC;

    constexpr static uint32_t VECTOR_LENGTH = AscendC::GetVecLen();
    constexpr static MicroAPI::CastTrait CAST_B16_TO_B32 = {MicroAPI::RegLayout::ZERO,
                                                            MicroAPI::SatMode::UNKNOWN,
                                                            MicroAPI::MaskMergeMode::ZEROING,
                                                            RoundMode::UNKNOWN};  // bf16/fp16 --> float
    constexpr static MicroAPI::CastTrait CAST_B32_TO_B16 = {MicroAPI::RegLayout::ZERO,
                                                            MicroAPI::SatMode::NO_SAT,
                                                            MicroAPI::MaskMergeMode::ZEROING,
                                                            RoundMode::CAST_RINT};  // float --> bf16/fp16

    /**
     * \brief 加载单个张量，支持精度提升
     * \tparam U 输入数据类型（原始类型）
     * \tparam T 目标数据类型（float32）
     */
    template <typename U, typename T>
    __aicore__ inline void LoadOneTensor(MicroAPI::RegTensor<T> &dst, __ubuf__ U *&input,
                                        MicroAPI::MaskReg &pregUp, uint32_t oneRepeat) {
        MicroAPI::RegTensor<U> regTmp;
        MicroAPI::RegTensor<U> regCopyIn;
        if constexpr (IsSameType<T, float>::value && !IsSameType<U, T>::value) {
            MicroAPI::DataCopy<U, MicroAPI::PostLiteral::POST_MODE_UPDATE>(regCopyIn, input, oneRepeat);
            MicroAPI::UnPack((MicroAPI::RegTensor<int32_t> &)regTmp, (MicroAPI::RegTensor<int16_t> &)regCopyIn);
            MicroAPI::Cast<T, U, CAST_B16_TO_B32>(dst, regTmp, pregUp);
        } else {
            MicroAPI::DataCopy<U, MicroAPI::PostLiteral::POST_MODE_UPDATE>(dst, input, oneRepeat);
        }
    }

    /**
     * \brief 存储单个张量，自动处理精度转换
     * \tparam U 输出数据类型
     * \tparam T 输入数据类型
     * 当T=float且U!=T时降精度，否则直接存储
     */
    template <typename U, typename T>
    __aicore__ inline void StoreOneTensor(__ubuf__ U *&output, MicroAPI::RegTensor<T> &src,
                                        MicroAPI::MaskReg &pregUp, uint32_t oneRepeat) {
        MicroAPI::RegTensor<U> regTmp;
        MicroAPI::RegTensor<U> regCopyOut;
        MicroAPI::MaskReg pregT;

        if constexpr (IsSameType<T, float>::value && !IsSameType<U, T>::value) {
            MicroAPI::Cast<U, T, CAST_B32_TO_B16>(regTmp, src, pregUp);
            MicroAPI::Pack((MicroAPI::RegTensor<uint16_t> &)regCopyOut, (MicroAPI::RegTensor<uint32_t> &)regTmp);
            MicroAPI::MaskPack(pregT, pregUp);
            MicroAPI::DataCopy<U, MicroAPI::PostLiteral::POST_MODE_UPDATE>(output, regCopyOut, oneRepeat, pregT);
        } else {
            MicroAPI::DataCopy<U, MicroAPI::PostLiteral::POST_MODE_UPDATE>(output, src, oneRepeat, pregUp);
        }
    }

    /**
     * \brief 底层计算函数：CalcAccum - 计算accum_new
     * accum_new = accum + grad * grad
     *
     * 输入：accum(T,已升精度), grad(原始类型)
     * 输出：accum_new (float32，保持高精度用于后续计算)
     */
    template <typename U, typename T>
    __aicore__ inline void CalcAccum(__ubuf__ T* accumAddr, __ubuf__ U* gradAddr, __ubuf__ T* accumResAddr,
                                     uint32_t repeatTimes, uint32_t sizePerRepeat, uint32_t totalLen) {
        MicroAPI::MaskReg pregUp;
        MicroAPI::RegTensor<T> regAccum;
        MicroAPI::RegTensor<T> regGrad;
        MicroAPI::RegTensor<T> regGradSquare;
        MicroAPI::RegTensor<T> regAccumNew;

        for (uint32_t vfRepeat = 0; vfRepeat < repeatTimes; vfRepeat++) {
            pregUp = MicroAPI::UpdateMask<uint32_t>(totalLen);

            // 加载 accum (已升精度) 和 grad，grad升精度到 float32
            LoadOneTensor<T, T>(regAccum, accumAddr, pregUp, sizePerRepeat);
            LoadOneTensor<U, T>(regGrad, gradAddr, pregUp, sizePerRepeat);

            // accum_new = accum + grad * grad
            MicroAPI::Mul(regGradSquare, regGrad, regGrad, pregUp);
            MicroAPI::Add(regAccumNew, regAccum, regGradSquare, pregUp);

            // 存储accum_new（float32类型，不降精度）
            StoreOneTensor<T, T>(accumResAddr, regAccumNew, pregUp, sizePerRepeat);
        }
    }

    /**
     * \brief 底层计算函数：CalcLinear - 计算linear_new
     * linear += grad_with_shrinkage - (accum_new_pow - accum_pow) / lr * var
     * 其中 grad_with_shrinkage = grad + 2 * l2_shrinkage * var
     * accum_pow 和 accum_new_pow 在 DAG 中通过 Power 计算得到
     *
     * 输入：
     *   - accum(T,已升精度), var(U), linear(U), grad(U) (张量地址)
     *   - accum_new, accum_pow, accum_new_pow (float32，accum_new来自CalcAccum输出，pow来自DAG)
     *   - l2_shrinkage, lr (标量值)
     * 输出：linear_new (float32，保持高精度用于后续计算)
     */
    template <typename U, typename T>
    __aicore__ inline void CalcLinear(__ubuf__ T* accumAddr, __ubuf__ U* varAddr,
                                      __ubuf__ U* linearAddr, __ubuf__ U* gradAddr,
                                      __ubuf__ T* accumNewAddr,
                                      __ubuf__ T* accumPowAddr,
                                      __ubuf__ T* accumNewPowAddr,
                                      T l2ShrinkageUp, T lrUp,
                                      __ubuf__ T* linearResAddr,
                                      uint32_t repeatTimes, uint32_t sizePerRepeat, uint32_t totalLen) {
        MicroAPI::MaskReg pregUp;
        MicroAPI::RegTensor<T> regAccum;
        MicroAPI::RegTensor<T> regVar;
        MicroAPI::RegTensor<T> regGrad;
        MicroAPI::RegTensor<T> regAccumNew;
        MicroAPI::RegTensor<T> regL2Shrinkage;
        MicroAPI::RegTensor<T> regGradWithShrinkage;
        MicroAPI::RegTensor<T> regGradSub;
        MicroAPI::RegTensor<T> regLinearNew;

        for (uint32_t vfRepeat = 0; vfRepeat < repeatTimes; vfRepeat++) {
            pregUp = MicroAPI::UpdateMask<uint32_t>(totalLen);

            // 加载输入张量
            LoadOneTensor<T, T>(regAccum, accumAddr, pregUp, sizePerRepeat);
            LoadOneTensor<U, T>(regVar, varAddr, pregUp, sizePerRepeat);
            LoadOneTensor<U, T>(regGrad, gradAddr, pregUp, sizePerRepeat);
            LoadOneTensor<T, T>(regAccumNew, accumNewAddr, pregUp, sizePerRepeat);

            // 计算 grad_with_shrinkage = grad + 2 * l2_shrinkage * var
            // 使用张量-标量微指令：Muls(reg, scalar) 直接计算 reg * scalar
            MicroAPI::Muls(regL2Shrinkage, regVar, l2ShrinkageUp, pregUp);
            MicroAPI::Muls(regL2Shrinkage, regL2Shrinkage, (T)2.0, pregUp);
            MicroAPI::Add(regGradWithShrinkage, regGrad, regL2Shrinkage, pregUp);

            // 计算linear_new = linear + grad_with_shrinkage - (accum_new_pow - accum_pow) / lr * var
            // accum_pow 和 accum_new_pow 已在 DAG 中通过 Power 计算得到，直接加载
            MicroAPI::RegTensor<T> regAccPow;
            LoadOneTensor<T, T>(regAccPow, accumPowAddr, pregUp, sizePerRepeat);
            MicroAPI::RegTensor<T> regAccNewPow;
            LoadOneTensor<T, T>(regAccNewPow, accumNewPowAddr, pregUp, sizePerRepeat);
            MicroAPI::RegTensor<T> regAccSub;
            MicroAPI::Sub(regAccSub, regAccNewPow, regAccPow, pregUp);
            MicroAPI::RegTensor<T> regAccSMulVar;
            MicroAPI::Mul(regAccSMulVar, regAccSub, regVar, pregUp);
            // Divs 精度不满足要求，使用 Duplicate 将标量扩展为张量，再使用 Div
            MicroAPI::RegTensor<T> regLr;
            MicroAPI::Duplicate<T>(regLr, lrUp, pregUp);
            MicroAPI::RegTensor<T> regAccSMulVarDivLr;
            MicroAPI::Div(regAccSMulVarDivLr, regAccSMulVar, regLr, pregUp);
            MicroAPI::Sub(regGradSub, regGradWithShrinkage, regAccSMulVarDivLr, pregUp);

            // 加载linear并更新
            MicroAPI::RegTensor<T> regLinear;
            LoadOneTensor<U, T>(regLinear, linearAddr, pregUp, sizePerRepeat);
            MicroAPI::Add(regLinearNew, regLinear, regGradSub, pregUp);

            // 存储linear_new（float32类型，不降精度）
            StoreOneTensor<T, T>(linearResAddr, regLinearNew, pregUp, sizePerRepeat);
        }
    }

    /**
     * \brief 底层计算函数：CalcVar - 计算var_new
     * var = (sign(linear) * l1 - linear) / quadratic if |linear| > l1 else 0.0
     * quadratic = 1.0 / (accum_new_pow * lr) + 2 * l2
     * accum_new_pow 在 DAG 中通过 Power 计算得到
     *
     * 输入：
     *   - linear_new (float32，来自CalcLinear输出)
     *   - accum_new_pow (float32，来自DAG的Power计算)
     *   - l1, l2, lr (原始类型标量)
     * 输出：var_new (原始类型，已降精度)
     */
    template <typename U, typename T>
    __aicore__ inline void CalcVar(__ubuf__ T* linearNewAddr, __ubuf__ T* accumNewPowAddr,
                                   T l1Up, T l2Up, T lrUp,
                                   __ubuf__ U* varResAddr,
                                   uint32_t repeatTimes, uint32_t sizePerRepeat, uint32_t totalLen) {
        MicroAPI::MaskReg pregUp;
        MicroAPI::RegTensor<T> regLinearNew;
        MicroAPI::RegTensor<T> regOne;
        MicroAPI::RegTensor<T> regZeroTensor;
        MicroAPI::MaskReg regSignCmpPos;      // Compare 结果应该是 MaskReg
        MicroAPI::MaskReg regSignCmpNeg;      // Compare 结果应该是 MaskReg
        MicroAPI::RegTensor<T> regSignSelectPos;
        MicroAPI::RegTensor<T> regSignSelectNeg;
        MicroAPI::RegTensor<T> regSign;
        MicroAPI::RegTensor<T> regSignMulL1;
        MicroAPI::RegTensor<T> regMulL1SubLinear;
        MicroAPI::RegTensor<T> regDivResult;
        MicroAPI::RegTensor<T> regLinearAbs;
        MicroAPI::MaskReg regAbsCmpL1;        // Compare 结果应该是 MaskReg
        MicroAPI::RegTensor<T> regVarNew;

        for (uint32_t vfRepeat = 0; vfRepeat < repeatTimes; vfRepeat++) {
            pregUp = MicroAPI::UpdateMask<uint32_t>(totalLen);

            // 加载输入张量
            LoadOneTensor<T, T>(regLinearNew, linearNewAddr, pregUp, sizePerRepeat);
            MicroAPI::RegTensor<T> regAccumNewPow;
            LoadOneTensor<T, T>(regAccumNewPow, accumNewPowAddr, pregUp, sizePerRepeat);

            // quadratic = 1.0 / (accum_new_pow * lr) + 2 * l2
            // accum_new_pow 已在 DAG 中通过 Power 计算得到，直接加载
            // 使用张量-标量微指令：Muls(reg, scalar) 直接计算 reg * scalar
            MicroAPI::RegTensor<T> regLinearLrPowerMulLr;
            MicroAPI::Muls(regLinearLrPowerMulLr, regAccumNewPow, lrUp, pregUp);
            // 1.0 / (accum_new_pow * lr) - Divs 精度不满足要求，使用 Duplicate + Div
            MicroAPI::Duplicate<T>(regOne, (T)1.0, pregUp);
            MicroAPI::RegTensor<T> regInvLinearLrPowerMulLr;
            MicroAPI::Div(regInvLinearLrPowerMulLr, regOne, regLinearLrPowerMulLr, pregUp);
            // 使用张量-标量微指令：Muls(reg, scalar) 直接计算 scalar * scalar (结果为张量)
            MicroAPI::RegTensor<T> regL2;
            MicroAPI::Duplicate<T>(regL2, l2Up, pregUp);
            MicroAPI::RegTensor<T> regL2Mul2;
            MicroAPI::Muls(regL2Mul2, regL2, (T)2.0, pregUp);
            MicroAPI::RegTensor<T> regAdd2L2;
            MicroAPI::Add(regAdd2L2, regInvLinearLrPowerMulLr, regL2Mul2, pregUp);

            // var = (sign(linear) * l1 - linear) / quadratic if |linear| > l1 else 0.0
            MicroAPI::Duplicate<T>(regZeroTensor, (T)0.0, pregUp);
            MicroAPI::Compare<T, CMPMODE::GT>(regSignCmpPos, regLinearNew, regZeroTensor, pregUp);
            MicroAPI::Compare<T, CMPMODE::LT>(regSignCmpNeg, regLinearNew, regZeroTensor, pregUp);
            MicroAPI::Select(regSignSelectPos, regOne, regZeroTensor, regSignCmpPos);
            MicroAPI::Select(regSignSelectNeg, regOne, regZeroTensor, regSignCmpNeg);
            MicroAPI::Sub(regSign, regSignSelectPos, regSignSelectNeg, pregUp);
            // 使用张量-标量微指令：Muls(reg, scalar) 直接计算 reg * scalar
            MicroAPI::Muls(regSignMulL1, regSign, l1Up, pregUp);
            MicroAPI::Sub(regMulL1SubLinear, regSignMulL1, regLinearNew, pregUp);
            MicroAPI::Div(regDivResult, regMulL1SubLinear, regAdd2L2, pregUp);

            // 条件判断：|linear| > l1 ? var : 0
            MicroAPI::Abs(regLinearAbs, regLinearNew, pregUp);
            // Compare 操作数需要是寄存器，将 l1 加载为寄存器
            MicroAPI::RegTensor<T> regL1;
            MicroAPI::Duplicate<T>(regL1, l1Up, pregUp);
            MicroAPI::Compare<T, CMPMODE::GT>(regAbsCmpL1, regLinearAbs, regL1, pregUp);
            MicroAPI::Select(regVarNew, regDivResult, regZeroTensor, regAbsCmpL1);

            // 存储var_new（需要降精度到原始类型）
            StoreOneTensor<U, T>(varResAddr, regVarNew, pregUp, sizePerRepeat);
        }
    }

    #endif // __CCE_AICORE__

    /**
     * \brief 自定义Op：CalcAccumOp - 计算accum_new
     * accum_new = accum + grad * grad
     *
     * 输入：accum(T,已升精度), grad(原始类型)
     * 输出：accum_new (float32，保持高精度用于后续计算)
     */
    template <typename U, typename T>
    struct CalcAccumOp : public Ops::Base::Vec::ElemwiseBinaryOP<T, T, U> {
        __aicore__ inline CalcAccumOp(Ops::Base::LocalTensor<T> &accumRes, Ops::Base::LocalTensor<T> &accum,
                                      Ops::Base::LocalTensor<U> &grad, int32_t count) {
        #ifdef __CCE_AICORE__
            uint32_t totalLen = count;
            uint32_t sizePerRepeat = VECTOR_LENGTH / sizeof(T);
            uint32_t repeatTimes = Ops::Base::CeilDiv<uint32_t>(totalLen, sizePerRepeat);

            __ubuf__ T *accumAddr = (__ubuf__ T *)accum.GetPhyAddr();
            __ubuf__ U *gradAddr = (__ubuf__ U *)grad.GetPhyAddr();
            __ubuf__ T *accumResAddr = (__ubuf__ T *)accumRes.GetPhyAddr();

            VF_CALL<CalcAccum<U, T>>(accumAddr, gradAddr, accumResAddr, repeatTimes, sizePerRepeat, totalLen);
        #endif
        }
    };

    /**
     * \brief 自定义Op：CalcLinearOp - 计算linear_new
     * linear += grad_with_shrinkage - (accum_new_pow - accum_pow) / lr * var
     * 其中 grad_with_shrinkage = grad + 2 * l2_shrinkage * var
     * accum_pow 和 accum_new_pow 在 DAG 中通过 Power 计算得到
     *
     * 基类：Elemwise9OP (1个输出 + 9个输入)
     * 输入：accum(T), var(U), linear(U), grad(U), accum_new(T), accum_pow(T), accum_new_pow(T), l2_shrinkage(U), lr(U)
     * 输出：linear_new (float32)
     */
    template <typename U, typename T>
    struct CalcLinearOp : public Ops::Base::Vec::Elemwise9OP<T, T, U, U, U, T, T, T, U, U> {
        __aicore__ inline CalcLinearOp(const Ops::Base::LocalTensor<T> &linearRes,
                                      const Ops::Base::LocalTensor<T> &accum,
                                      const Ops::Base::LocalTensor<U> &var,
                                      const Ops::Base::LocalTensor<U> &linear,
                                      const Ops::Base::LocalTensor<U> &grad,
                                      const Ops::Base::LocalTensor<T> &accumNew,
                                      const Ops::Base::LocalTensor<T> &accumPow,
                                      const Ops::Base::LocalTensor<T> &accumNewPow,
                                      const U &l2Shrinkage,
                                      const U &lr,
                                      const int32_t count) {
        #ifdef __CCE_AICORE__
            uint32_t totalLen = count;
            uint32_t sizePerRepeat = VECTOR_LENGTH / sizeof(T);
            uint32_t repeatTimes = Ops::Base::CeilDiv<uint32_t>(totalLen, sizePerRepeat);

            __ubuf__ T *accumAddr = (__ubuf__ T *)accum.GetPhyAddr();
            __ubuf__ U *varAddr = (__ubuf__ U *)var.GetPhyAddr();
            __ubuf__ U *linearAddr = (__ubuf__ U *)linear.GetPhyAddr();
            __ubuf__ U *gradAddr = (__ubuf__ U *)grad.GetPhyAddr();
            __ubuf__ T *accumNewAddr = (__ubuf__ T *)accumNew.GetPhyAddr();
            __ubuf__ T *accumPowAddr = (__ubuf__ T *)accumPow.GetPhyAddr();
            __ubuf__ T *accumNewPowAddr = (__ubuf__ T *)accumNewPow.GetPhyAddr();
            __ubuf__ T *linearResAddr = (__ubuf__ T *)linearRes.GetPhyAddr();

            // 标量类型转换
            T l2ShrinkageUp = 0.0f;
            T lrUp = 0.0f;
            if constexpr (IsSameType<U, bfloat16_t>::value && IsSameType<T, float>::value) {
                l2ShrinkageUp = ToFloat(l2Shrinkage);
                lrUp = ToFloat(lr);
            } else if constexpr (IsSameType<U, half>::value && IsSameType<T, float>::value) {
                l2ShrinkageUp = static_cast<T>(l2Shrinkage);
                lrUp = static_cast<T>(lr);
            } else {
                l2ShrinkageUp = l2Shrinkage;
                lrUp = lr;
            }

            VF_CALL<CalcLinear<U, T>>(accumAddr, varAddr, linearAddr, gradAddr,
                                      accumNewAddr, accumPowAddr, accumNewPowAddr,
                                      l2ShrinkageUp, lrUp, linearResAddr,
                                      repeatTimes, sizePerRepeat, totalLen);
        #endif
        }
    };

    /**
     * \brief 自定义Op：CalcVarOp - 计算var_new
     * var = (sign(linear) * l1 - linear) / quadratic if |linear| > l1 else 0.0
     * quadratic = 1.0 / (accum_new_pow * lr) + 2 * l2
     * accum_new_pow 在 DAG 中通过 Power 计算得到
     *
     * 基类：ElemwiseQuinaryOP (1个输出 + 5个输入)
     * 输入：linear_new(T), accum_new_pow(T), l1(U), l2(U), lr(U)
     * 输出：var_new (原始类型U)
     */
    template <typename U, typename T>
    struct CalcVarOp : public Ops::Base::Vec::ElemwiseQuinaryOP<U, T, T, U, U, U> {
        __aicore__ inline CalcVarOp(const Ops::Base::LocalTensor<U> &varRes,
                                    const Ops::Base::LocalTensor<T> &linearNew,
                                    const Ops::Base::LocalTensor<T> &accumNewPow,
                                    const U &l1,
                                    const U &l2,
                                    const U &lr,
                                    const int32_t count) {
        #ifdef __CCE_AICORE__
            uint32_t totalLen = count;
            uint32_t sizePerRepeat = VECTOR_LENGTH / sizeof(T);
            uint32_t repeatTimes = Ops::Base::CeilDiv<uint32_t>(totalLen, sizePerRepeat);

            // 标量类型转换
            T l1Up = 0.0f;
            T l2Up = 0.0f;
            T lrUp = 0.0f;
            if constexpr (IsSameType<U, bfloat16_t>::value && IsSameType<T, float>::value) {
                l1Up = ToFloat(l1);
                l2Up = ToFloat(l2);
                lrUp = ToFloat(lr);
            } else if constexpr (IsSameType<U, half>::value && IsSameType<T, float>::value) {
                l1Up = static_cast<T>(l1);
                l2Up = static_cast<T>(l2);
                lrUp = static_cast<T>(lr);
            } else {
                l1Up = l1;
                l2Up = l2;
                lrUp = lr;
            }

            __ubuf__ T *linearNewAddr = (__ubuf__ T *)linearNew.GetPhyAddr();
            __ubuf__ T *accumNewPowAddr = (__ubuf__ T *)accumNewPow.GetPhyAddr();
            __ubuf__ U *varResAddr = (__ubuf__ U *)varRes.GetPhyAddr();

            VF_CALL<CalcVar<U, T>>(linearNewAddr, accumNewPowAddr, l1Up, l2Up, lrUp, varResAddr,
                                   repeatTimes, sizePerRepeat, totalLen);
        #endif
        }
    };
}  // namespace ApplyFtrlV2CustomCalc

namespace ApplyFtrlV2Op {
    using namespace Ops::Base;

    template <typename U, typename T = float>
    struct ApplyFtrlV2Dag {
        using OpCopyInVar = Bind<Vec::CopyIn<U>, Placeholder::In0<U>>;
        using OpCopyInAccum = Bind<Vec::CopyIn<U>, Placeholder::In1<U>>;
        using OpCopyInLinear = Bind<Vec::CopyIn<U>, Placeholder::In2<U>>;
        using OpCopyInGrad = Bind<Vec::CopyIn<U>, Placeholder::In3<U>>;

        // 在DAG中计算 accum^(-lr_power) 和 accum_new^(-lr_power)
        // 注意：Power操作需要T类型(float32)，需要先Cast
        // lr_power 是 U 类型的标量，Vec::Cast 无法处理 bfloat16 标量，需要先用 Duplicate 转为张量
        using OpLrPowerDup = Bind<Vec::Duplicate<U>, Placeholder::In8<U, Placeholder::ScalarAttr<true>>>;
        using OpLrPowerCast = Bind<Vec::Cast<T, U, 0>, OpLrPowerDup>;
        using OpNegOne = MAKE_CONST(T, -1);
        using OpNegLrPower = Bind<Vec::Muls<T>, OpLrPowerCast, OpNegOne>;
        using OpAccumCast = Bind<Vec::Cast<T, U, 0>, OpCopyInAccum>;
        using OpAccumPow = Bind<Vec::Power<T>, OpAccumCast, OpNegLrPower>;

        // 使用自定义Op计算accum_new (float32)
        // CalcAccumOp(T accum, U grad) -> T accum_new
        using OpCalcAccum = Bind<ApplyFtrlV2CustomCalc::CalcAccumOp<U, T>, OpAccumCast, OpCopyInGrad>;
        using OpAccumNewPow = Bind<Vec::Power<T>, OpCalcAccum, OpNegLrPower>;

        // 使用自定义Op计算linear_new (float32)
        // CalcLinearOp(T accum, U var, U linear, U grad, T accum_new, T accum_pow, T accum_new_pow, U l2_shrinkage, U lr) -> T linear_new
        using OpCalcLinear = Bind<ApplyFtrlV2CustomCalc::CalcLinearOp<U, T>, OpAccumCast, OpCopyInVar,
                                  OpCopyInLinear, OpCopyInGrad, OpCalcAccum, OpAccumPow, OpAccumNewPow,
                                  Placeholder::In7<U, Placeholder::ScalarAttr<true>>,  // l2_shrinkage
                                  Placeholder::In4<U, Placeholder::ScalarAttr<true>>>; // lr

        // 将linear_new转换为原始类型（用于输出）
        using OpLinearOutCast = Bind<Vec::Cast<U, T, 1>, OpCalcLinear>;

        // 使用自定义Op计算var_new (原始类型)
        // CalcVarOp(T linear_new, T accum_new_pow, U l1, U l2, U lr) -> U var_new
        using OpCalcVar = Bind<ApplyFtrlV2CustomCalc::CalcVarOp<U, T>, OpCalcLinear, OpAccumNewPow,
                               Placeholder::In5<U, Placeholder::ScalarAttr<true>>,  // l1
                               Placeholder::In6<U, Placeholder::ScalarAttr<true>>,  // l2
                               Placeholder::In4<U, Placeholder::ScalarAttr<true>>>; // lr

        // accum输出需要降精度到原始类型
        using OpAccumOutCast = Bind<Vec::Cast<U, T, 1>, OpCalcAccum>;
        using OpCopyOutAccum = Bind<Vec::CopyOut<U>, Placeholder::Out1<U>, OpAccumOutCast>;
        using OpCopyOutLinear = Bind<Vec::CopyOut<U>, Placeholder::Out2<U>, OpLinearOutCast>;
        using OpCopyOutVar = Bind<Vec::CopyOut<U>, Placeholder::Out0<U>, OpCalcVar>;

        using Outputs = Elems<OpCopyOutVar, OpCopyOutAccum, OpCopyOutLinear>;
        using MemCfg = MemOptCfg<MemLevel::LEVEL_2>;
        using OpDag = DAGSch<Outputs, void, MemCfg>;
    };
}

#endif  // CANN_CUSTOM_OPS_APPLY_FTRL_V2_DAG_H
