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
 * \file    adam_apply_one_dag.h
 * \brief adam_apply_one_dag head file
 */

#ifndef ADAM_APPLY_ONE_DAG_H
#define ADAM_APPLY_ONE_DAG_H
#include "atvoss/util/dag.h"
#include "atvoss/util/vec.h"
#include "atvoss/util/placeholder.h"

#ifdef __CCE_AICORE__
#include "kernel_operator.h"
#include "op_kernel/math_util.h"
#include "op_kernel/platform_util.h"
#endif

namespace AscendC {
namespace Vec {
#ifdef __CCE_AICORE__
using MicroAPI::RegTensor;

constexpr static uint16_t VECTOR_LENGTH = Ops::Base::GetVRegSize();
#endif

template <typename T, typename U = float>
struct CalcOutput0Op : public Ops::Base::Vec::ElemwiseQuinaryOP<U, U, U, U, U, U> {
    __aicore__ inline CalcOutput0Op(Ops::Base::LocalTensor<U>& output0, Ops::Base::LocalTensor<U>& input0,
                                    Ops::Base::LocalTensor<U>& input1, Ops::Base::LocalTensor<U>& mul2x,
                                    Ops::Base::LocalTensor<U>& mul3x, int32_t count)
    {
#ifdef __CCE_AICORE__
        uint32_t oneRepeat = VECTOR_LENGTH / sizeof(U);
        uint32_t totalLen = count;
        uint32_t repeatTimes = Ops::Base::CeilDiv<uint32_t>(totalLen, oneRepeat);

        __ubuf__ U* input0Addr = (__ubuf__ U*)input0.GetPhyAddr();
        __ubuf__ U* input1Addr = (__ubuf__ U*)input1.GetPhyAddr();
        __ubuf__ U* mul2xAddr = (__ubuf__ U*)mul2x.GetPhyAddr();
        __ubuf__ U* mul3xAddr = (__ubuf__ U*)mul3x.GetPhyAddr();
        __ubuf__ U* output0Addr = (__ubuf__ U*)output0.GetPhyAddr();

        __VEC_SCOPE__
        {
            MicroAPI::MaskReg pregUp;
            MicroAPI::RegTensor<U> regInput0;
            MicroAPI::RegTensor<U> regInput1;
            MicroAPI::RegTensor<U> regMul2x;
            MicroAPI::RegTensor<U> regMul3x;
            MicroAPI::RegTensor<U> regPower;
            MicroAPI::RegTensor<U> regTmp1;
            MicroAPI::RegTensor<U> regTmp2;
            MicroAPI::RegTensor<U> regOutput0;

            for (uint16_t loop = 0; loop < (uint16_t)repeatTimes; loop++) {
                pregUp = MicroAPI::UpdateMask<U>(totalLen);

                MicroAPI::DataCopy<U, MicroAPI::PostLiteral::POST_MODE_UPDATE>(regInput0, input0Addr,
                                                                               (int32_t)oneRepeat);
                MicroAPI::DataCopy<U, MicroAPI::PostLiteral::POST_MODE_UPDATE>(regInput1, input1Addr,
                                                                               (int32_t)oneRepeat);
                MicroAPI::DataCopy<U, MicroAPI::PostLiteral::POST_MODE_UPDATE>(regMul2x, mul2xAddr, (int32_t)oneRepeat);
                MicroAPI::DataCopy<U, MicroAPI::PostLiteral::POST_MODE_UPDATE>(regMul3x, mul3xAddr, (int32_t)oneRepeat);

                MicroAPI::Mul(regPower, regInput0, regInput0, pregUp);
                MicroAPI::Mul(regTmp1, regPower, regMul3x, pregUp);
                MicroAPI::Mul(regTmp2, regInput1, regMul2x, pregUp);
                MicroAPI::Add(regOutput0, regTmp1, regTmp2, pregUp);

                MicroAPI::DataCopy<U, MicroAPI::PostLiteral::POST_MODE_UPDATE>(output0Addr, regOutput0,
                                                                               (int32_t)oneRepeat, pregUp);
            }
        }
#endif
    }
};

template <typename T, typename U = float>
struct CalcOutput1Op : public Ops::Base::Vec::ElemwiseQuinaryOP<U, U, U, U, U, U> {
    __aicore__ inline CalcOutput1Op(Ops::Base::LocalTensor<U>& output1, Ops::Base::LocalTensor<U>& input0,
                                    Ops::Base::LocalTensor<U>& input2, Ops::Base::LocalTensor<U>& mul0x,
                                    Ops::Base::LocalTensor<U>& mul1x, int32_t count)
    {
#ifdef __CCE_AICORE__
        uint32_t oneRepeat = VECTOR_LENGTH / sizeof(U);
        uint32_t totalLen = count;
        uint32_t repeatTimes = Ops::Base::CeilDiv<uint32_t>(totalLen, oneRepeat);

        __ubuf__ U* input0Addr = (__ubuf__ U*)input0.GetPhyAddr();
        __ubuf__ U* input2Addr = (__ubuf__ U*)input2.GetPhyAddr();
        __ubuf__ U* mul0xAddr = (__ubuf__ U*)mul0x.GetPhyAddr();
        __ubuf__ U* mul1xAddr = (__ubuf__ U*)mul1x.GetPhyAddr();
        __ubuf__ U* output1Addr = (__ubuf__ U*)output1.GetPhyAddr();

        __VEC_SCOPE__
        {
            MicroAPI::MaskReg pregUp;
            MicroAPI::RegTensor<U> regInput0;
            MicroAPI::RegTensor<U> regInput2;
            MicroAPI::RegTensor<U> regMul0x;
            MicroAPI::RegTensor<U> regMul1x;
            MicroAPI::RegTensor<U> regTmp3;
            MicroAPI::RegTensor<U> regTmp4;
            MicroAPI::RegTensor<U> regOutput1;

            for (uint16_t loop = 0; loop < (uint16_t)repeatTimes; loop++) {
                pregUp = MicroAPI::UpdateMask<U>(totalLen);

                MicroAPI::DataCopy<U, MicroAPI::PostLiteral::POST_MODE_UPDATE>(regInput0, input0Addr,
                                                                               (int32_t)oneRepeat);
                MicroAPI::DataCopy<U, MicroAPI::PostLiteral::POST_MODE_UPDATE>(regInput2, input2Addr,
                                                                               (int32_t)oneRepeat);
                MicroAPI::DataCopy<U, MicroAPI::PostLiteral::POST_MODE_UPDATE>(regMul0x, mul0xAddr, (int32_t)oneRepeat);
                MicroAPI::DataCopy<U, MicroAPI::PostLiteral::POST_MODE_UPDATE>(regMul1x, mul1xAddr, (int32_t)oneRepeat);

                MicroAPI::Mul(regTmp3, regInput2, regMul0x, pregUp);
                MicroAPI::Mul(regTmp4, regInput0, regMul1x, pregUp);
                MicroAPI::Add(regOutput1, regTmp3, regTmp4, pregUp);

                MicroAPI::DataCopy<U, MicroAPI::PostLiteral::POST_MODE_UPDATE>(output1Addr, regOutput1,
                                                                               (int32_t)oneRepeat, pregUp);
            }
        }
#endif
    }
};

template <typename T, typename U = float>
struct CalcOutput2Op : public Ops::Base::Vec::Elemwise7OP<U, U, U, U, U, U, U, U> {
    __aicore__ inline CalcOutput2Op(Ops::Base::LocalTensor<U>& output2, Ops::Base::LocalTensor<U>& output0,
                                    Ops::Base::LocalTensor<U>& output1, Ops::Base::LocalTensor<U>& input3,
                                    Ops::Base::LocalTensor<U>& input4, Ops::Base::LocalTensor<U>& add2y, int32_t count)
    {
#ifdef __CCE_AICORE__
        uint32_t oneRepeat = VECTOR_LENGTH / sizeof(U);
        uint32_t totalLen = count;
        uint32_t repeatTimes = Ops::Base::CeilDiv<uint32_t>(totalLen, oneRepeat);

        __ubuf__ U* output0Addr = (__ubuf__ U*)output0.GetPhyAddr();
        __ubuf__ U* output1Addr = (__ubuf__ U*)output1.GetPhyAddr();
        __ubuf__ U* input3Addr = (__ubuf__ U*)input3.GetPhyAddr();
        __ubuf__ U* input4Addr = (__ubuf__ U*)input4.GetPhyAddr();
        __ubuf__ U* add2yAddr = (__ubuf__ U*)add2y.GetPhyAddr();
        __ubuf__ U* output2Addr = (__ubuf__ U*)output2.GetPhyAddr();

        __VEC_SCOPE__
        {
            MicroAPI::MaskReg pregUp;
            MicroAPI::RegTensor<U> regOutput0;
            MicroAPI::RegTensor<U> regOutput1;
            MicroAPI::RegTensor<U> regInput3;
            MicroAPI::RegTensor<U> regInput4;
            MicroAPI::RegTensor<U> regAdd2y;
            MicroAPI::RegTensor<U> regSqrt;
            MicroAPI::RegTensor<U> regTmpAdd;
            MicroAPI::RegTensor<U> regTmpDiv;
            MicroAPI::RegTensor<U> regTmpMul;
            MicroAPI::RegTensor<U> regOutput2;

            for (uint16_t loop = 0; loop < (uint16_t)repeatTimes; loop++) {
                pregUp = MicroAPI::UpdateMask<U>(totalLen);

                MicroAPI::DataCopy<U, MicroAPI::PostLiteral::POST_MODE_UPDATE>(regOutput0, output0Addr,
                                                                               (int32_t)oneRepeat);
                MicroAPI::DataCopy<U, MicroAPI::PostLiteral::POST_MODE_UPDATE>(regOutput1, output1Addr,
                                                                               (int32_t)oneRepeat);
                MicroAPI::DataCopy<U, MicroAPI::PostLiteral::POST_MODE_UPDATE>(regInput3, input3Addr,
                                                                               (int32_t)oneRepeat);
                MicroAPI::DataCopy<U, MicroAPI::PostLiteral::POST_MODE_UPDATE>(regInput4, input4Addr,
                                                                               (int32_t)oneRepeat);
                MicroAPI::DataCopy<U, MicroAPI::PostLiteral::POST_MODE_UPDATE>(regAdd2y, add2yAddr, (int32_t)oneRepeat);

                MicroAPI::Sqrt(regSqrt, regOutput0, pregUp);
                MicroAPI::Add(regTmpAdd, regSqrt, regAdd2y, pregUp);
                MicroAPI::Div(regTmpDiv, regOutput1, regTmpAdd, pregUp);
                MicroAPI::Mul(regTmpMul, regTmpDiv, regInput4, pregUp);
                MicroAPI::Sub(regOutput2, regInput3, regTmpMul, pregUp);

                MicroAPI::DataCopy<U, MicroAPI::PostLiteral::POST_MODE_UPDATE>(output2Addr, regOutput2,
                                                                               (int32_t)oneRepeat, pregUp);
            }
        }
#endif
    }
};

} // namespace Vec
} // namespace AscendC

namespace AdamApplyOneOp {
template <typename T, typename U>
struct AdamApplyOneCompute {
    using OpInput0 = Ops::Base::Bind<Ops::Base::Vec::CopyInBrc<T>, Ops::Base::Placeholder::In0<T>>;
    using OpInput1 = Ops::Base::Bind<Ops::Base::Vec::CopyInBrc<T>, Ops::Base::Placeholder::In1<T>>;
    using OpInput2 = Ops::Base::Bind<Ops::Base::Vec::CopyInBrc<T>, Ops::Base::Placeholder::In2<T>>;
    using OpInput3 = Ops::Base::Bind<Ops::Base::Vec::CopyInBrc<T>, Ops::Base::Placeholder::In3<T>>;
    using OpInput4 = Ops::Base::Bind<Ops::Base::Vec::CopyInBrc<T>, Ops::Base::Placeholder::In4<T>>;
    using OpMul0X = Ops::Base::Bind<Ops::Base::Vec::CopyInBrc<T>, Ops::Base::Placeholder::In5<T>>;
    using OpMul1X = Ops::Base::Bind<Ops::Base::Vec::CopyInBrc<T>, Ops::Base::Placeholder::In6<T>>;
    using OpMul2X = Ops::Base::Bind<Ops::Base::Vec::CopyInBrc<T>, Ops::Base::Placeholder::In7<T>>;
    using OpMul3X = Ops::Base::Bind<Ops::Base::Vec::CopyInBrc<T>, Ops::Base::Placeholder::In8<T>>;
    using OpAdd2Y = Ops::Base::Bind<Ops::Base::Vec::CopyInBrc<T>, Ops::Base::Placeholder::In9<T>>;

    using OpInput0Cast = Ops::Base::Bind<Ops::Base::Vec::Cast<U, T, 0>, OpInput0>;
    using OpInput1Cast = Ops::Base::Bind<Ops::Base::Vec::Cast<U, T, 0>, OpInput1>;
    using OpInput2Cast = Ops::Base::Bind<Ops::Base::Vec::Cast<U, T, 0>, OpInput2>;
    using OpInput3Cast = Ops::Base::Bind<Ops::Base::Vec::Cast<U, T, 0>, OpInput3>;
    using OpInput4Cast = Ops::Base::Bind<Ops::Base::Vec::Cast<U, T, 0>, OpInput4>;
    using OpMul0XCast = Ops::Base::Bind<Ops::Base::Vec::Cast<U, T, 0>, OpMul0X>;
    using OpMul1XCast = Ops::Base::Bind<Ops::Base::Vec::Cast<U, T, 0>, OpMul1X>;
    using OpMul2XCast = Ops::Base::Bind<Ops::Base::Vec::Cast<U, T, 0>, OpMul2X>;
    using OpMul3XCast = Ops::Base::Bind<Ops::Base::Vec::Cast<U, T, 0>, OpMul3X>;
    using OpAdd2YCast = Ops::Base::Bind<Ops::Base::Vec::Cast<U, T, 0>, OpAdd2Y>;

    using OpOutput0 = Ops::Base::Bind<AscendC::Vec::CalcOutput0Op<T, U>, OpInput0Cast, OpInput1Cast, OpMul2XCast,
                                      OpMul3XCast>;
    using OpOutput1 = Ops::Base::Bind<AscendC::Vec::CalcOutput1Op<T, U>, OpInput0Cast, OpInput2Cast, OpMul0XCast,
                                      OpMul1XCast>;
    using OpOutput2 = Ops::Base::Bind<AscendC::Vec::CalcOutput2Op<T, U>, OpOutput0, OpOutput1, OpInput3Cast,
                                      OpInput4Cast, OpAdd2YCast>;

    using OpOutput0Cast = Ops::Base::Bind<Ops::Base::Vec::Cast<T, U, 1>, OpOutput0>;
    using OpOutput1Cast = Ops::Base::Bind<Ops::Base::Vec::Cast<T, U, 1>, OpOutput1>;
    using OpOutput2Cast = Ops::Base::Bind<Ops::Base::Vec::Cast<T, U, 1>, OpOutput2>;

    using OpCopyOut0 = Ops::Base::Bind<Ops::Base::Vec::CopyOut<T>, Ops::Base::Placeholder::Out0<T>, OpOutput0Cast>;
    using OpCopyOut1 = Ops::Base::Bind<Ops::Base::Vec::CopyOut<T>, Ops::Base::Placeholder::Out1<T>, OpOutput1Cast>;
    using OpCopyOut2 = Ops::Base::Bind<Ops::Base::Vec::CopyOut<T>, Ops::Base::Placeholder::Out2<T>, OpOutput2Cast>;

    using Outputs = Ops::Base::Elems<OpCopyOut0, OpCopyOut1, OpCopyOut2>;
    using MemCfg = Ops::Base::MemOptCfg<Ops::Base::MemLevel::LEVEL_2>;
    using OpDag = Ops::Base::DAGSch<Outputs, void, MemCfg>;
};
} // namespace AdamApplyOneOp
#endif // ADAM_APPLY_ONE_DAG_H
