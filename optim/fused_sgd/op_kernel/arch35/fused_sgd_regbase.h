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

// ===========================================================================
// VF 拆分（VF_CALL 风格）：融合链拆为 3 组阶段 __simd_vf__ 自由函数，经 asc_vf_call 调用。
//   组间 fp32 中间值经单块 fp32 临时 UB（tmpUb）缓存；Load/Store 用 ops_vf:: 的
//   __simd_callee__ 辅助（VF 内合法调用，传 RegTensor 引用）。数学语义、边界、
//   g̃/mom/param 回写值与单 VF 版本逐步对齐。
// ---------------------------------------------------------------------------

// 组 A：gradscale + 捕获 g̃ + maximize + weight_decay → g_wd，Store 到 fp32 临时 UB。
template <typename T>
__simd_vf__ inline void FusedSgdStageAVF(__local_mem__ T* inParamsUb, __local_mem__ T* inGradsUb,
                                         __local_mem__ T* outGradsUb, __local_mem__ float* tmpUb, float invGradScale,
                                         float weightDecay, bool hasGradScale, bool maximize, bool hasWeightDecay,
                                         uint32_t count, uint32_t oneRepeatSize, uint16_t repeatTimes)
{
    using AscendC::MicroAPI::Add, AscendC::MicroAPI::Muls;
    MaskReg maskReg;
    RegTensor<float> paramReg;
    RegTensor<float> gradReg;
    RegTensor<float> gScaledReg;  // g̃：缩放后未取负，用于回写 grads_ref
    RegTensor<float> tmpReg;
    uint32_t sreg = count;
    for (uint16_t i = 0; i < repeatTimes; i++) {
        uint32_t off = i * oneRepeatSize;
        maskReg = UpdateMask<float>(sreg);
        ops_vf::LoadOneTensorForDtypeT<T>(inParamsUb, paramReg, maskReg, off);
        ops_vf::LoadOneTensorForDtypeT<T>(inGradsUb, gradReg, maskReg, off);
        // Step 1: g_scaled = grads * (1/grad_scale)，并捕获 g̃ 回写 out grads 槽
        if (hasGradScale) {
            Muls(gradReg, gradReg, invGradScale, maskReg);
            Muls(gScaledReg, gradReg, 1.0f, maskReg);
            ops_vf::StoreOneTensorForDtypeT<T>(outGradsUb, gScaledReg, maskReg, off);
        }
        // Step 2: 最大化 g_max = -g_scaled（在 g̃ 捕获之后）
        if (maximize) {
            Muls(gradReg, gradReg, -1.0f, maskReg);
        }
        // Step 3: 权重衰减 g_wd = g_max + weight_decay * params
        if (hasWeightDecay) {
            Muls(tmpReg, paramReg, weightDecay, maskReg);
            Add(gradReg, gradReg, tmpReg, maskReg);
        }
        // g_wd → fp32 临时 UB（fp32 helper 无 cast）
        ops_vf::StoreOneTensorForDtypeT<float>(tmpUb, gradReg, maskReg, off);
    }
}

// 组 B：动量更新（读 g_wd + mom）→ 回写 mom + 计算 g_final → 覆盖临时 UB。
template <typename T>
__simd_vf__ inline void FusedSgdStageBVF(__local_mem__ T* inMomentumUb, __local_mem__ T* outMomentumUb,
                                         __local_mem__ float* tmpUb, float momentum, float oneMinusDampening,
                                         bool isFirstStep, bool nesterov, uint32_t count, uint32_t oneRepeatSize,
                                         uint16_t repeatTimes)
{
    using AscendC::MicroAPI::Add, AscendC::MicroAPI::Muls;
    MaskReg maskReg;
    RegTensor<float> gradReg;  // 入：g_wd；出：g_final
    RegTensor<float> momReg;
    RegTensor<float> tmpReg;
    uint32_t sreg = count;
    for (uint16_t i = 0; i < repeatTimes; i++) {
        uint32_t off = i * oneRepeatSize;
        maskReg = UpdateMask<float>(sreg);
        ops_vf::LoadOneTensorForDtypeT<float>(tmpUb, gradReg, maskReg, off);
        ops_vf::LoadOneTensorForDtypeT<T>(inMomentumUb, momReg, maskReg, off);
        // Step 4: 动量更新
        if (isFirstStep) {
            Muls(momReg, gradReg, 1.0f, maskReg);  // v_next = g_wd
        } else {
            // v_next = momentum * x + (1 - dampening) * g_wd
            Muls(momReg, momReg, momentum, maskReg);
            Muls(tmpReg, gradReg, oneMinusDampening, maskReg);
            Add(momReg, momReg, tmpReg, maskReg);
        }
        ops_vf::StoreOneTensorForDtypeT<T>(outMomentumUb, momReg, maskReg, off);
        // Step 5: nesterov / final grad
        if (nesterov) {
            Muls(tmpReg, momReg, momentum, maskReg);  // g_final = g_wd + momentum * v_next
            Add(gradReg, gradReg, tmpReg, maskReg);
        } else {
            Muls(gradReg, momReg, 1.0f, maskReg);  // g_final = v_next
        }
        ops_vf::StoreOneTensorForDtypeT<float>(tmpUb, gradReg, maskReg, off);
    }
}

// 组 C：读 param + g_final → params = params - lr * g_final，Store 到 out params 槽。
template <typename T>
__simd_vf__ inline void FusedSgdStageCVF(__local_mem__ T* inParamsUb, __local_mem__ T* outParamsUb,
                                         __local_mem__ float* tmpUb, float lr, uint32_t count, uint32_t oneRepeatSize,
                                         uint16_t repeatTimes)
{
    using AscendC::MicroAPI::Muls, AscendC::MicroAPI::Sub;
    MaskReg maskReg;
    RegTensor<float> paramReg;
    RegTensor<float> gradReg;  // g_final
    uint32_t sreg = count;
    for (uint16_t i = 0; i < repeatTimes; i++) {
        uint32_t off = i * oneRepeatSize;
        maskReg = UpdateMask<float>(sreg);
        ops_vf::LoadOneTensorForDtypeT<T>(inParamsUb, paramReg, maskReg, off);
        ops_vf::LoadOneTensorForDtypeT<float>(tmpUb, gradReg, maskReg, off);
        // Step 6: 参数更新 params = params - lr * g_final
        Muls(gradReg, gradReg, lr, maskReg);
        Sub(paramReg, paramReg, gradReg, maskReg);
        ops_vf::StoreOneTensorForDtypeT<T>(outParamsUb, paramReg, maskReg, off);
    }
}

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

        // UB 布局（RegBase 专用字节模型，与 host CalculateOutputInfoRegbase 一致）：
        //  窄类型槽即为最终布局，inQue = outQue = coreCalcMax * sizeof(T) * 3（3 槽：params/grads/momentum）。
        //  VF 拆分实验：融合链拆为 3 组阶段 VF，组间 fp32 中间值经单块 fp32 临时 UB 缓存
        //  （单缓冲，coreCalcMax 个 fp32；host coreOnesize 已 +sizeof(float) 预留）。
        pipe_->InitBuffer(inQue_, BUFFER_NUM, coreCalcMax_ * sizeof(T) * 3);
        pipe_->InitBuffer(outQue_, BUFFER_NUM, coreCalcMax_ * sizeof(T) * 3);
        pipe_->InitBuffer(tmpBuf_, coreCalcMax_ * sizeof(float));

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
    // 三段式流水（CopyIn / Compute / CopyOut），经 TQue EnQue/DeQue 让框架自动插入跨流水依赖并
    // 启用双缓冲（BUFFER_NUM=2）：MTE2(N+1) ∥ V(N) ∥ MTE3(N-1) 在 tile / tensor 间重叠。
    // 取代旧的逐点 PipeSync 全栅栏（SetFlag 紧接 WaitFlag）串行模型。
    __aicore__ inline void CopyIn(const uint64_t offset, const uint64_t dataCount)
    {
        DataCopyParams copyParams = {1, static_cast<uint16_t>(dataCount * sizeof(T)), 0, 0};
        DataCopyPadParams padParams = {false, 0, 0, 0};
        LocalTensor<T> inLocal = inQue_.template AllocTensor<T>();
        DataCopyPad(inLocal[paramsOffset_], gmParams_[offset], copyParams, padParams);
        DataCopyPad(inLocal[gradsOffset_], gmGrads_[offset], copyParams, padParams);
        if (useMomentum_) {
            DataCopyPad(inLocal[momentumOffset_], gmMomentum_[offset], copyParams, padParams);
        }
        inQue_.EnQue(inLocal);
    }

    __aicore__ inline void Compute(const uint64_t dataCount)
    {
        LocalTensor<T> inLocal = inQue_.template DeQue<T>();
        LocalTensor<T> outLocal = outQue_.template AllocTensor<T>();

        // 窄类型输出槽（out UB 为 fp32 中间区，Store 时由 helper Cast 回窄类型；
        // fp32 分支 out UB 即窄类型本身）。out 三槽复用为 g̃ / momentum / params 输出。
        __local_mem__ T* inUb = (__ubuf__ T*)inLocal.GetPhyAddr();
        __local_mem__ T* outUb = (__ubuf__ T*)outLocal.GetPhyAddr();

        // 三个输出 UB 槽（窄类型视角偏移与输入一致）
        __local_mem__ T* outGradsUb = outUb + gradsOffset_;       // g̃ 输出
        __local_mem__ T* outMomentumUb = outUb + momentumOffset_; // v_next 输出
        __local_mem__ T* outParamsUb = outUb + paramsOffset_;     // params 输出

        __local_mem__ T* inParamsUb = inUb + paramsOffset_;
        __local_mem__ T* inGradsUb = inUb + gradsOffset_;
        __local_mem__ T* inMomentumUb = inUb + momentumOffset_;

        uint32_t dataCountPerLoop = VL_SIZE / sizeof(float);
        uint16_t repeatTimes = static_cast<uint16_t>((dataCount + dataCountPerLoop - 1) / dataCountPerLoop);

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

        // VF 拆分（VF_CALL 风格）：融合链拆为 3 组阶段 __simd_vf__ 自由函数，经 asc_vf_call 调用；
        // 组间 fp32 中间值经单块 fp32 临时 UB（tmpUb）缓存（Compute 内产生并消费，故保持 TBuf）。
        LocalTensor<float> tmpLocal = tmpBuf_.Get<float>();
        __local_mem__ float* tmpUb = (__ubuf__ float*)tmpLocal.GetPhyAddr();

        // 组 A：gradscale + 捕获 g̃ + maximize + weight_decay → g_wd → fp32 临时 UB
        asc_vf_call<FusedSgdStageAVF<T>>(inParamsUb, inGradsUb, outGradsUb, tmpUb, invGradScale, weightDecay,
                                         hasGradScale, maximize, hasWeightDecay, static_cast<uint32_t>(dataCount),
                                         dataCountPerLoop, repeatTimes);

        // 组 B：动量更新 → 回写 mom + g_final → 覆盖临时 UB（无动量则临时 UB 已持有 g_wd == g_final）
        if (useMomentum) {
            asc_vf_call<FusedSgdStageBVF<T>>(inMomentumUb, outMomentumUb, tmpUb, momentum, oneMinusDampening,
                                             isFirstStep, nesterov, static_cast<uint32_t>(dataCount), dataCountPerLoop,
                                             repeatTimes);
        }

        // 组 C：params = params - lr * g_final → out params 槽
        asc_vf_call<FusedSgdStageCVF<T>>(inParamsUb, outParamsUb, tmpUb, lr, static_cast<uint32_t>(dataCount),
                                         dataCountPerLoop, repeatTimes);

        outQue_.EnQue(outLocal);
        inQue_.FreeTensor(inLocal);
    }

    __aicore__ inline void CopyOut(const uint64_t offset, const uint64_t dataCount)
    {
        DataCopyParams copyParams = {1, static_cast<uint16_t>(dataCount * sizeof(T)), 0, 0};
        LocalTensor<T> outLocal = outQue_.template DeQue<T>();
        // GM 回写：① grads（g̃）仅缩放生效时回写；② momentum 有动量时回写；③ params 始终回写。
        if (hasGradScale_) {
            DataCopyPad(gmGradsRef_[offset], outLocal[gradsOffset_], copyParams);
        }
        if (useMomentum_) {
            DataCopyPad(gmMomentumOut_[offset], outLocal[momentumOffset_], copyParams);
        }
        DataCopyPad(gmParamsRef_[offset], outLocal[paramsOffset_], copyParams);
        outQue_.FreeTensor(outLocal);
    }

    __aicore__ inline void ComputeTile(const uint64_t index, const uint64_t dataCount)
    {
        uint64_t offset = index * coreCalcMax_;
        CopyIn(offset, dataCount);
        Compute(dataCount);
        CopyOut(offset, dataCount);
    }

    TPipe* pipe_;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQue_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQue_;
    TBuf<TPosition::VECCALC> tmpBuf_;  // VF 组间 fp32 中间值缓存（单缓冲，coreCalcMax 个 fp32）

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
