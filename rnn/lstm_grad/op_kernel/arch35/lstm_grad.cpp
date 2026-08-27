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
 * \file lstm_grad.cpp
 * \brief Kernel entry for LstmGrad -- single layer BPTT, fp32, ONE launch, ascend950.
 *
 *   phase A   reverse recurrence -> dG, dh/dc carries, db accumulated in UB   lstm_grad_impl.h
 *   phase B   dx = dG @ w[0:I]^T                                             lstm_grad_impl.h
 *   phase C   dw += xh^T @ dG   (GM atomic add)   +   db flushed              lstm_grad_impl.h
 *
 * WHY ONE LAUNCH FOR THE WHOLE LAYER. Of the backward's five products only two are T-serial:
 * dh = dG_t @ W_hh and dc_prev = dc * f_t. Once the sequence is swept, dw, dx and db are each a
 * single GEMM or reduction over all of T. Packaging the layer as one autograd unit rather than
 * differentiating step by step is worth a measured 2.0x.
 *
 * dw AND db MUST BE ZERO ON ENTRY -- they are accumulated into. aclnnLstmBackwardV2 zeroes them
 * before launching. Zeroing them inside the kernel would need a grid barrier between the zeroing and
 * the first atomic, and this design deliberately has none.
 *
 * THIS OPERATOR IS NOT DETERMINISTIC. Atomic add fixes no summation order, so dw and db move in their
 * last bits between runs. That is normal for a parallel fp32 reduction and is not a defect; asserting
 * bit-reproducibility on it would be.
 *
 * NO REGIST_MATMUL_OBJ. Every matmul is hand-driven through the `ch::` chain -- a kernel carrying the
 * KFC framework deadlocks (RC=124) if it also drives a MatmulImpl by hand, and the fused L0C->UB
 * drain this design rests on requires the hand-driven form.
 *
 * The kernel CMake passes -DENABLE_CV_COMM_VIA_SSBUF=1 -D__MIX_CORE_AIC_RATION__=2, bound to the
 * KERNEL_TASK_TYPE_DEFAULT line below.
 */

#include "kernel_operator.h"
#include "lstm_grad_tiling_data.h"
#include "lstm_grad_impl.h"

/* `__aicore__` + KERNEL_TASK_TYPE_DEFAULT, NOT `__mix__(1, 2)` -- see the long note on the same line
 * of rnn/lstm/op_kernel/arch35/lstm.cpp. The attribute form is rejected once the operator framework
 * renames the entry, and arch35 does not derive the task type, so the macro is the one spelling both
 * launch paths accept. */
extern "C" __global__ __aicore__ void lstm_grad(GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR init_h, GM_ADDR init_c,
                                                GM_ADDR h, GM_ADDR c, GM_ADDR in_i, GM_ADDR in_j, GM_ADDR in_f,
                                                GM_ADDR in_o, GM_ADDR tanhc, GM_ADDR dy, GM_ADDR dh, GM_ADDR dc,
                                                GM_ADDR seq_length, GM_ADDR dw, GM_ADDR db, GM_ADDR dx, GM_ADDR dh_prev,
                                                GM_ADDR dc_prev, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    REGISTER_TILING_DEFAULT(LstmGradTilingData);
    GET_TILING_DATA_WITH_STRUCT(LstmGradTilingData, tilingData, tiling);
    AscendC::InitSocState();

    /* `b` is the forward's bias: the backward never reads its VALUE, only its shape, which db shares.
     * seq_length reached the host through tiling; its device buffer is not read here. */
    (void)b;
    (void)seq_length;

    const lgrad::Layout L(tilingData.batch, tilingData.inputSize, tilingData.hiddenSize, tilingData.timeStep,
                          tilingData.seqLenMax, tilingData.rowsPerBlock, tilingData.tChunkX, tilingData.iChunk,
                          tilingData.tChunkW, tilingData.jChunk);

    /* ascend950 core-index convention, NOT the Atlas A2 one: an AIV's GetBlockIdx() is ALREADY the
     * flat subcore index, so the A2 idiom yields {0,3,4,7,...} and half the clusters silently process
     * nothing. */
    uint32_t cluster;
    if ASCEND_IS_AIV {
        cluster = AscendC::GetBlockIdx() / AscendC::GetTaskRation();
    } else {
        cluster = AscendC::GetBlockIdx();
    }
    const uint32_t blockBase = cluster * L.mBlk;
    if (blockBase >= L.b) {
        return; // no rows: this cluster shares no flag with any other, so leaving is safe
    }

    /* `workspace` IS THE BASE OF THIS OPERATOR'S OWN AREA, and the offsets in TilingData are relative
     * to it. The framework consumes its own reserve and hands the kernel a pointer PAST it. Getting
     * that backwards puts every AIV exactly one reserve past the end of the allocation: 507015, "The
     * DDR address of the MTE instruction is out of range". */
    __gm__ float* ws = reinterpret_cast<__gm__ float*>(workspace);

    AscendC::GlobalTensor<float> xGM, initHGM, initCGM, wGM, fiGM, fjGM, ffGM, foGM, ftanhcGM, fhGM, fcGM;
    AscendC::GlobalTensor<float> dyGM, dhInGM, dcInGM, dgGM, xhTGM, oXGM, oDcPrevGM, oDhPrevGM, oWGM, oBGM;
    xGM.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(x));
    wGM.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(w));
    initHGM.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(init_h));
    initCGM.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(init_c));
    fhGM.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(h));
    fcGM.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(c));
    fiGM.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(in_i));
    fjGM.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(in_j));
    ffGM.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(in_f));
    foGM.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(in_o));
    ftanhcGM.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(tanhc));
    dyGM.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dy));
    dhInGM.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dh));
    dcInGM.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dc));
    dgGM.SetGlobalBuffer(ws + tilingData.offDg);
    /* ONE xh^T SLICE PER CLUSTER, so its (t, b) axis is contiguous -- see BuildXhT. */
    xhTGM.SetGlobalBuffer(ws + tilingData.offXhT + static_cast<size_t>(cluster) * (L.in + L.hid) * L.kTot);
    oWGM.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dw));
    oBGM.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(db));
    oXGM.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dx));
    oDhPrevGM.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dh_prev));
    oDcPrevGM.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dc_prev));

    /* L.recCub, not 0. VECOUT and VECCALC name the same physical UB, so the drain destination must
     * come out of the same bump allocator as the vector planes -- see lstm_grad_layout.h. */
    AscendC::LocalTensor<float> cUB(AscendC::TPosition::VECOUT, L.recCub, L.rowsMax * L.hid);

    if ASCEND_IS_AIC {
        lgrad::RecCube(wGM, cUB, L);
        lgrad::DxCube(wGM, dgGM, blockBase, L);
        lgrad::DwCube(xhTGM, dgGM, blockBase, L);
    }
    if ASCEND_IS_AIV {
        const uint32_t sub = AscendC::GetSubBlockIdx();
        AscendC::LocalTensor<float> dbAcc(AscendC::TPosition::VECCALC, L.db, L.n4);
        AscendC::LocalTensor<float> zbuf(AscendC::TPosition::VECCALC, L.zbuf, L.in);
        AscendC::Duplicate(dbAcc, 0.0f, L.n4);
        AscendC::Duplicate(zbuf, 0.0f, L.in);
        AscendC::PipeBarrier<PIPE_ALL>();

        lgrad::RecVector(cUB, ch::DrainStripe(L.mBlk, lgrad::SPLIT, sub), blockBase, fiGM, fjGM, ffGM, foGM, ftanhcGM,
                         fcGM, initCGM, dyGM, dhInGM, dcInGM, dgGM, oDcPrevGM, oDhPrevGM, L);

        /* dx is zero past seq_length. No handshake here -- this touches only rows this AIV owns and
         * nothing on the cube waits for it. An output the kernel skips returns whatever was in the
         * caller's buffer, which is not the same thing as returning zero. */
        if (L.seqMax < L.steps) {
            const ch::RowStripe st = ch::DrainStripe(L.mBlk, lgrad::SPLIT, sub);
            for (uint32_t t = L.seqMax; t < L.steps; ++t) {
                for (uint32_t r = 0; r < st.count; ++r) {
                    AscendC::DataCopy(oXGM[(t * L.mAll + blockBase + st.base + r) * L.in], zbuf, L.in);
                }
            }
            AscendC::PipeBarrier<PIPE_ALL>();
        }

        lgrad::DxVector(oXGM, blockBase, sub, L);
        lgrad::BuildXhT(xGM, initHGM, fhGM, xhTGM, ch::DrainStripe(L.mBlk, lgrad::SPLIT, sub), blockBase, L);
        lgrad::DwVector(oWGM, sub, L);

        /* The one flush of the bias accumulator. Both subcores of every cluster add here, so db must
         * be zero on entry -- same contract as dw. */
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::SetAtomicAdd<float>();
        AscendC::DataCopy(oBGM, dbAcc, L.n4);
        AscendC::PipeBarrier<PIPE_ALL>(); // see DwVector: clearing the mode bit can outrun the copy
        AscendC::SetAtomicNone();
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}
