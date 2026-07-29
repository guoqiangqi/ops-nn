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
 * \file fused_sgd_regbase.h
 * \brief A5 (Ascend950 / DAV_3510) RegBase 实现：逐 tensor 逐元素融合 SGD。
 *        数学语义、边界、回写时序逐行对齐 A2/A3 权威基线
 *        （op_kernel/fused_sgd_f32.h / fused_sgd_f16_bf16.h）。
 */

#ifndef FUSED_SGD_REGBASE_H
#define FUSED_SGD_REGBASE_H

#include "kernel_operator.h"
#include "kernel_operator_list_tensor_intf.h"
#include "../inc/platform.h"
#include "../inc/load_store_utils.h"
#include "../fused_sgd_tiling_data.h"

namespace FusedSgdRegbaseNs {
using namespace AscendC;
using AscendC::MicroAPI::MaskReg;
using AscendC::MicroAPI::RegTensor;
using AscendC::MicroAPI::UpdateMask;

constexpr int32_t BUFFER_NUM = 2;
constexpr int32_t INDEX_PARAMS = 0;
constexpr int32_t INDEX_GRADS = 1;
constexpr int32_t INDEX_MOMENTUM = 2;
constexpr int32_t VL_SIZE = platform::GetVRegSize();

// T = 输入/输出窄类型（float / half / bfloat16_t）；ScalarT 恒 float（fp32 中间计算）。
template <typename T, typename ScalarT>
class FusedSgdRegbase {
public:
    __aicore__ inline FusedSgdRegbase(TPipe* pipe) : pipe_(pipe) {}

    __aicore__ inline void Init(GM_ADDR params, GM_ADDR grads, GM_ADDR momentum_buffer_list, GM_ADDR grad_scale,
                                GM_ADDR params_ref, GM_ADDR grads_ref, GM_ADDR momentum_buffer_list_out,
                                const FusedSgdTilingData& tiling, uint64_t tensorStart, uint64_t tensorEnd)
    {
        weightDecay_ = tiling.weightDecay;
        momentum_ = tiling.momentum;
        lr_ = tiling.lr;
        dampening_ = tiling.dampening;
        nesterov_ = tiling.nesterov;
        maximize_ = tiling.maximize;
        isFirstStep_ = tiling.isFirstStep;
        useGradScale_ = tiling.useGradScale;
        useMomentum_ = tiling.useMomentum;
        tensorNum_ = tiling.tensorNum;
        coreCalcMax_ = tiling.coreCalcMax;
        tensorStart_ = tensorStart;
        tensorEnd_ = tensorEnd;

        paramsList_ = ListTensorDesc(reinterpret_cast<__gm__ void*>(params));
        gradsList_ = ListTensorDesc(reinterpret_cast<__gm__ void*>(grads));
        paramsRefList_ = ListTensorDesc(reinterpret_cast<__gm__ void*>(params_ref));
        gradsRefList_ = ListTensorDesc(reinterpret_cast<__gm__ void*>(grads_ref));
        if (useMomentum_) {
            momentumList_ = ListTensorDesc(reinterpret_cast<__gm__ void*>(momentum_buffer_list));
            momentumOutList_ = ListTensorDesc(reinterpret_cast<__gm__ void*>(momentum_buffer_list_out));
        }

        // UB 布局对齐 A2/A3：
        //  - FP32 分支：inQue = outQue = coreCalcMax * sizeof(T) * 3
        //  - FP16/BF16 分支：inQue = coreCalcMax*(sizeof(T)+sizeof(float))*3，outQue = coreCalcMax*sizeof(float)*3
        if constexpr (IsSameType<T, float>::value) {
            pipe_->InitBuffer(inQue_, BUFFER_NUM, coreCalcMax_ * sizeof(T) * 3);
            pipe_->InitBuffer(outQue_, BUFFER_NUM, coreCalcMax_ * sizeof(T) * 3);
        } else {
            pipe_->InitBuffer(inQue_, BUFFER_NUM, coreCalcMax_ * (sizeof(T) + sizeof(float)) * 3);
            pipe_->InitBuffer(outQue_, BUFFER_NUM, coreCalcMax_ * sizeof(float) * 3);
        }

        paramsOffset_ = coreCalcMax_ * INDEX_PARAMS;
        gradsOffset_ = coreCalcMax_ * INDEX_GRADS;
        momentumOffset_ = coreCalcMax_ * INDEX_MOMENTUM;

        hasGradScale_ = 0;
        invGradScale_ = 1.0f;
        if (useGradScale_) {
            gmGradScale_.SetGlobalBuffer((__gm__ float*)grad_scale, 1);
            float gradScaleValue = static_cast<float>(gmGradScale_.GetValue(0));
            invGradScale_ = 1.0f / gradScaleValue;
            hasGradScale_ = 1;
        }
    }

    __aicore__ inline void Process()
    {
        for (uint64_t idx = tensorStart_; idx < tensorEnd_; idx++) {
            uint64_t buf[10];
            desc_.SetShapeAddr(&buf[0]);
            paramsList_.GetDesc(desc_, static_cast<uint32_t>(idx));

            uint64_t tensorDataNum = 1;
            for (uint32_t j = 0; j < desc_.GetDim(); j++) {
                tensorDataNum *= desc_.GetShape(j);
            }
            if (tensorDataNum == 0) {
                continue;  // 空 tensor 跳过（对齐 A2/A3）
            }

            gmParams_.SetGlobalBuffer(paramsList_.GetDataPtr<T>(idx), tensorDataNum);
            gmGrads_.SetGlobalBuffer(gradsList_.GetDataPtr<T>(idx), tensorDataNum);
            gmParamsRef_.SetGlobalBuffer(paramsRefList_.GetDataPtr<T>(idx), tensorDataNum);
            gmGradsRef_.SetGlobalBuffer(gradsRefList_.GetDataPtr<T>(idx), tensorDataNum);
            if (useMomentum_) {
                gmMomentum_.SetGlobalBuffer(momentumList_.GetDataPtr<T>(idx), tensorDataNum);
                gmMomentumOut_.SetGlobalBuffer(momentumOutList_.GetDataPtr<T>(idx), tensorDataNum);
            }

            uint64_t loopNum = (tensorDataNum + coreCalcMax_ - 1) / coreCalcMax_;
            for (uint64_t n = 0; n < loopNum - 1; n++) {
                ComputeTile(n, coreCalcMax_);
            }
            uint64_t lastCount = tensorDataNum - coreCalcMax_ * (loopNum - 1);
            ComputeTile(loopNum - 1, lastCount);
        }
    }

private:
    template <AscendC::HardEvent hardEvent>
    __aicore__ inline void PipeSync()
    {
        int32_t eventID = static_cast<int32_t>(GetTPipePtr()->FetchEventID(hardEvent));
        AscendC::SetFlag<hardEvent>(eventID);
        AscendC::WaitFlag<hardEvent>(eventID);
    }

    __aicore__ inline void ComputeTile(const uint64_t index, const uint64_t dataCount)
    {
        uint64_t offset = index * coreCalcMax_;
        DataCopyParams copyParams = {1, static_cast<uint16_t>(dataCount * sizeof(T)), 0, 0};
        DataCopyPadParams padParams = {false, 0, 0, 0};

        LocalTensor<T> inLocal = inQue_.template AllocTensor<T>();
        LocalTensor<T> outLocal = outQue_.template AllocTensor<T>();

        // CopyIn：GM -> UB（params/grads，有动量时 x）
        PipeSync<AscendC::HardEvent::MTE3_MTE2>();
        PipeSync<AscendC::HardEvent::S_MTE2>();
        PipeSync<AscendC::HardEvent::V_MTE2>();
        DataCopyPad(inLocal[paramsOffset_], gmParams_[offset], copyParams, padParams);
        DataCopyPad(inLocal[gradsOffset_], gmGrads_[offset], copyParams, padParams);
        if (useMomentum_) {
            DataCopyPad(inLocal[momentumOffset_], gmMomentum_[offset], copyParams, padParams);
        }
        PipeSync<AscendC::HardEvent::MTE2_V>();

        // 窄类型输出槽（out UB 为 fp32 中间区，Store 时由 helper Cast 回窄类型；
        // fp32 分支 out UB 即窄类型本身）。out 三槽复用为 g̃ / momentum / params 输出。
        __local_mem__ T* inUb = (__ubuf__ T*)inLocal.GetPhyAddr();
        __local_mem__ T* outUb = (__ubuf__ T*)outLocal.GetPhyAddr();

        // 三个输出 UB 槽（窄类型视角偏移与输入一致）
        __local_mem__ T* outGradsUb = outUb + gradsOffset_;      // g̃ 输出
        __local_mem__ T* outMomentumUb = outUb + momentumOffset_; // v_next 输出
        __local_mem__ T* outParamsUb = outUb + paramsOffset_;     // params 输出

        __local_mem__ T* inParamsUb = inUb + paramsOffset_;
        __local_mem__ T* inGradsUb = inUb + gradsOffset_;
        __local_mem__ T* inMomentumUb = inUb + momentumOffset_;

        uint32_t dataCountPerLoop = VL_SIZE / sizeof(float);
        uint16_t repeatTimes = static_cast<uint16_t>((dataCount + dataCountPerLoop - 1) / dataCountPerLoop);
        uint32_t sreg = static_cast<uint32_t>(dataCount);

        float invGradScale = invGradScale_;
        float weightDecay = weightDecay_;
        float momentum = momentum_;
        float lr = lr_;
        float oneMinusDampening = 1.0f - dampening_;
        bool hasGradScale = (hasGradScale_ != 0);
        bool maximize = (maximize_ != 0);
        bool hasWeightDecay = (weightDecay_ != 0.0f);
        bool useMomentum = (useMomentum_ != 0);
        bool isFirstStep = (isFirstStep_ != 0);
        bool nesterov = (nesterov_ != 0);

        // 单 VF 作用域完成整条融合链：所有中间值保留在 RegTensor<float>。
        // g̃（缩放后、maximize 前）在寄存器内捕获后 Store 到 out grads 槽；
        // GM 回写全部在 VF 作用域外、按 A2/A3 时序执行。
        __VEC_SCOPE__
        {
            MaskReg maskReg;
            RegTensor<float> paramReg;
            RegTensor<float> gradReg;
            RegTensor<float> momReg;
            RegTensor<float> gScaledReg;  // g̃：缩放后未取负，用于回写 grads_ref
            RegTensor<float> tmpReg;

            for (uint16_t i = 0; i < repeatTimes; i++) {
                uint32_t off = i * dataCountPerLoop;
                maskReg = UpdateMask<float>(sreg);

                // Load + (fp16/bf16) Cast 升 fp32
                ops::LoadOneTensorForDtypeT<T>(inParamsUb, paramReg, maskReg, off);
                ops::LoadOneTensorForDtypeT<T>(inGradsUb, gradReg, maskReg, off);
                if (useMomentum) {
                    ops::LoadOneTensorForDtypeT<T>(inMomentumUb, momReg, maskReg, off);
                }

                // Step 1: 梯度缩放 g_scaled = grads * (1/grad_scale)
                if (hasGradScale) {
                    Muls(gradReg, gradReg, invGradScale, maskReg);
                }
                // 捕获 g̃（= g_scaled，缩放后未取负），Store 到 out grads 槽用于回写 grads_ref
                if (hasGradScale) {
                    Muls(gScaledReg, gradReg, 1.0f, maskReg);
                    ops::StoreOneTensorForDtypeT<T>(outGradsUb, gScaledReg, maskReg, off);
                }

                // Step 2: 最大化 g_max = -g_scaled（在 g̃ 捕获之后，不污染回写值）
                if (maximize) {
                    Muls(gradReg, gradReg, -1.0f, maskReg);
                }

                // Step 3: 权重衰减 g_wd = g_max + weight_decay * params
                if (hasWeightDecay) {
                    Muls(tmpReg, paramReg, weightDecay, maskReg);
                    Add(gradReg, gradReg, tmpReg, maskReg);
                }

                // Step 4: 动量更新
                if (useMomentum) {
                    if (isFirstStep) {
                        // v_next = g_wd
                        Muls(momReg, gradReg, 1.0f, maskReg);
                    } else {
                        // v_next = momentum * x + (1 - dampening) * g_wd
                        Muls(momReg, momReg, momentum, maskReg);
                        Muls(tmpReg, gradReg, oneMinusDampening, maskReg);
                        Add(momReg, momReg, tmpReg, maskReg);
                    }
                    // 动量写回 out momentum 槽（GM 回写在作用域外）
                    ops::StoreOneTensorForDtypeT<T>(outMomentumUb, momReg, maskReg, off);

                    // Step 5: nesterov / final grad
                    if (nesterov) {
                        // g_final = g_wd + momentum * v_next
                        Muls(tmpReg, momReg, momentum, maskReg);
                        Add(gradReg, gradReg, tmpReg, maskReg);
                    } else {
                        // g_final = v_next
                        Muls(gradReg, momReg, 1.0f, maskReg);
                    }
                }
                // 无动量：gradReg 保持 g_wd，即 g_final（对齐 A2/A3）

                // Step 6: 参数更新 params = params - lr * g_final
                Muls(gradReg, gradReg, lr, maskReg);
                Sub(paramReg, paramReg, gradReg, maskReg);
                ops::StoreOneTensorForDtypeT<T>(outParamsUb, paramReg, maskReg, off);
            }
        }

        // GM 回写（VF 作用域外，时序对齐 A2/A3）：
        //  ① grads（g̃）仅缩放生效时回写；② momentum 有动量时回写；③ params 始终回写。
        PipeSync<AscendC::HardEvent::V_MTE3>();
        if (hasGradScale_) {
            DataCopyPad(gmGradsRef_[offset], outLocal[gradsOffset_], copyParams);
        }
        if (useMomentum_) {
            DataCopyPad(gmMomentumOut_[offset], outLocal[momentumOffset_], copyParams);
        }
        DataCopyPad(gmParamsRef_[offset], outLocal[paramsOffset_], copyParams);
        PipeSync<AscendC::HardEvent::MTE3_V>();

        inQue_.FreeTensor(inLocal);
        outQue_.FreeTensor(outLocal);
    }

    TPipe* pipe_;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQue_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQue_;

    GlobalTensor<T> gmParams_;
    GlobalTensor<T> gmGrads_;
    GlobalTensor<T> gmMomentum_;
    GlobalTensor<float> gmGradScale_;
    GlobalTensor<T> gmParamsRef_;
    GlobalTensor<T> gmGradsRef_;
    GlobalTensor<T> gmMomentumOut_;

    ListTensorDesc paramsList_;
    ListTensorDesc gradsList_;
    ListTensorDesc momentumList_;
    ListTensorDesc paramsRefList_;
    ListTensorDesc gradsRefList_;
    ListTensorDesc momentumOutList_;
    TensorDesc<uint64_t> desc_;

    float weightDecay_;
    float momentum_;
    float lr_;
    float dampening_;
    uint64_t nesterov_;
    uint64_t maximize_;
    uint64_t isFirstStep_;
    uint64_t useGradScale_;
    uint64_t useMomentum_;
    uint64_t tensorNum_;
    uint64_t coreCalcMax_;
    uint64_t tensorStart_;
    uint64_t tensorEnd_;

    int64_t paramsOffset_;
    int64_t gradsOffset_;
    int64_t momentumOffset_;

    uint64_t hasGradScale_;
    float invGradScale_;
};

}  // namespace FusedSgdRegbaseNs

#endif  // FUSED_SGD_REGBASE_H
