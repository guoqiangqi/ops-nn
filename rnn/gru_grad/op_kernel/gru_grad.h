/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file gru_grad_kernel.h
 * \brief GRU反向算子 Kernel —— matmul 接入骨架
 *
 * matmul 在 kernel 里的三步固定套路:
 *   ① 类成员声明 matmul::Matmul<...> 对象(模板参数描述 A/B/C 的位置/格式/dtype)
 *   ② entry 里 REGIST_MATMUL_OBJ 把 TCubeTiling 绑到对象(多个对象两两成对追加)
 *   ③ Process 里 SetTensorA/B -> SetTail -> IterateAll 调用
 *
 * 两个 matmul:
 *   MM1 dgateMM : grad_h_prev = d_gh × w_hh        [B,3H]×[3H,H]=[B,H]   (逐时间步)
 *   MM2 dwMM    : dw         = d_gi^T × [x|h]      [3H,BT]×[BT,I+H]=[3H,I+H] (一次性)
 *
 * 注意: d_gh / d_gi / [x|h] 都是 vector 阶段产出的中间量, 不是直接输入,
 *       这里 A/B tensor 指向 workspace 对应区域, 生产逻辑见各 TODO。
 */
#ifndef _GRU_GRAD_KERNEL_H_
#define _GRU_GRAD_KERNEL_H_

#include "kernel_operator.h"
#include "lib/matmul_intf.h"
using namespace AscendC;

constexpr int64_t GRU_GATE_SIZE = 3;
constexpr int64_t FLOAT_BYTES = 4;

// kernel 侧 tiling 结构由 host 侧 gru_grad_tiling.h 的 BEGIN_TILING_DATA_DEF 提供,
// GET_TILING_DATA 宏自动包含正确类型定义, 无需手动重复声明。

// matmul 各 tensor 在 GM 上的偏移
struct GRnnOffsets {
    int64_t AOffset{0};
    int64_t BOffset{0};
    int64_t COffset{0};
};

// matmul 分块尾核信息 (沿用 gru 前向 tailSize 思路)
struct GRnnTail {
    int64_t tailSingleCoreM{0};     // M 维尾块大小
    int64_t tailSingleCoreN{0};     // N 维尾块大小
    int64_t notTailMCoreCount{0};   // M 维非尾核数量
    int64_t notTailNCoreCount{0};   // N 维非尾核数量
    int32_t mCoreLoop{0};
    int32_t nCoreLoop{0};
    int64_t mCoreIndx{0};
    int64_t nCoreIndx{0};
};

template <typename DTYPE>
class GruGradKernel {
public:
    __aicore__ inline GruGradKernel() = default;

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR w_input, GM_ADDR w_hidden,
                                GM_ADDR init_h, GM_ADDR output_h,
                                GM_ADDR reset_gate, GM_ADDR update_gate, GM_ADDR new_gate,
                                GM_ADDR h_n, GM_ADDR dy, GM_ADDR dh, GM_ADDR batch_sizes,
                                GM_ADDR dx, GM_ADDR dh_prev,
                                GM_ADDR dw_input, GM_ADDR dw_hidden,
                                GM_ADDR db_input, GM_ADDR db_hidden,
                                const GruGradTilingData* __restrict tiling, GM_ADDR workspace) {
        this->tiling = tiling;
        // 取出各 matmul 的 TCubeTiling (host 侧 GetMatmulTiling 填充)
        this->dgateMMTiling = tiling->dgateMMParam;
        this->dwIhMMTiling = tiling->dwIhMMParam;
        this->dwHhMMTiling = tiling->dwHhMMParam;
        this->dxMMTiling = tiling->dxMMParam;

        this->InitGlobalBuffers(x, w_input, w_hidden, init_h, output_h,
                                reset_gate, update_gate, new_gate, h_n, dy, dh, batch_sizes,
                                dx, dh_prev, dw_input, dw_hidden, db_input, db_hidden, workspace);
        this->InitVectorBuf();
    }

    __aicore__ inline void Process() {
<<<<<<< HEAD
=======
        if (GetBlockIdx() == 0) {
            DumpTensor(this->inputGm.xGm,         190, 8);  // x
            DumpTensor(this->inputGm.wInputGm,    191, 8);  // w_ih
            DumpTensor(this->inputGm.wHiddenGm,   192, 8);  // w_hh
        }
>>>>>>> ac1a6b337 (gru_grad: implement GRU backward operator, vector phase correct, matmul transpose broken)
        for (int64_t tIdx = this->tiling->timeStep - 1; tIdx >= 0; tIdx--) {
            SyncAll();
            this->ProcessVector(tIdx);
            SyncAll();
            this->ProcessDgateMM(tIdx);
            SyncAll();
            if (true && GetBlockIdx() == 0) {
                DumpTensor(this->workGm.dhPrevWsGm, 701, 10);
                DumpTensor(this->workGm.dGhGm, 702, 30);
            }
            SyncAll();
            this->AccumulateDhPrev();
        }
        SyncAll();
        this->StoreDhPrev();
        if (true && GetBlockIdx() == 0) {
            DumpTensor(this->outputGm.dhPrevGm, 704, 10);
        }
        SyncAll();
<<<<<<< HEAD
        if (GetBlockIdx() == 0) {
            int64_t TB = this->tiling->timeStep * this->tiling->batch;
            int64_t I = this->tiling->inputSize;
            int64_t H = this->tiling->hiddenSize;
            int64_t cols = H * GRU_GATE_SIZE;
            DumpTensor(this->workGm.dGiGm, 910, TB * cols);      // d_gi for dwIhMM B
            DumpTensor(this->workGm.xRevWsGm, 911, TB * I);       // xRev for dwIhMM A
            DumpTensor(this->workGm.dGhGm, 912, TB * cols);      // d_gh for dwHhMM B
            DumpTensor(this->workGm.hPrevWsGm, 913, TB * H);     // h_prev for dwHhMM A
        }
        this->ProcessDwIhMM();

        this->ProcessDwHhMM();
=======
        this->ProcessDwIhMM();
        // skip ProcessDwHhMM for now
>>>>>>> ac1a6b337 (gru_grad: implement GRU backward operator, vector phase correct, matmul transpose broken)
        SyncAll();
        this->ProcessDxMM();
        SyncAll();
        if (true && GetBlockIdx() == 0) {
            DumpTensor(this->outputGm.dxGm, 803, 8);
        }
<<<<<<< HEAD
        SyncAll();
        int64_t TB = this->tiling->timeStep * this->tiling->batch;
        int64_t cols = this->tiling->hiddenSize * GRU_GATE_SIZE;
        this->ProcessBiasReduce(this->workGm.dGiGm, this->outputGm.dbInputGm, TB, cols);
        SyncAll();
        this->ProcessBiasReduce(this->workGm.dGhGm, this->outputGm.dbHiddenGm, TB, cols);
=======
>>>>>>> ac1a6b337 (gru_grad: implement GRU backward operator, vector phase correct, matmul transpose broken)
    }

    TPipe pipe;

    // ====== matmul 对象声明 ======
<<<<<<< HEAD
    // IS_TRANS=true: 存为 [K,M] 或 [N,K]; false: 存为 [M,K] 或 [K,N]
    // dgateMM: A=d_gh[M,K], B=w_hh 存 [H,3H]=[N,K] IS_TRANS_B=true
    matmul::Matmul<matmul::MatmulType<TPosition::GM, CubeFormat::ND, DTYPE, false>,
                   matmul::MatmulType<TPosition::GM, CubeFormat::ND, DTYPE, true>,
                   matmul::MatmulType<TPosition::GM, CubeFormat::ND, float>,
                   matmul::MatmulType<TPosition::GM, CubeFormat::ND, DTYPE>> dgateMM;

    // dwIhMM: A=xRev 存 [TB,I]=[K,M] IS_TRANS_A=true, B=dgi[K,N]
    matmul::Matmul<matmul::MatmulType<TPosition::GM, CubeFormat::ND, DTYPE, true>,
                   matmul::MatmulType<TPosition::GM, CubeFormat::ND, DTYPE, false>,
                   matmul::MatmulType<TPosition::GM, CubeFormat::ND, float>,
                   matmul::MatmulType<TPosition::GM, CubeFormat::ND, DTYPE>> dwIhMM;

    // dwHhMM: A=hPrev 存 [TB,H]=[K,M] IS_TRANS_A=true, B=dgh[K,N]
    matmul::Matmul<matmul::MatmulType<TPosition::GM, CubeFormat::ND, DTYPE, true>,
                   matmul::MatmulType<TPosition::GM, CubeFormat::ND, DTYPE, false>,
                   matmul::MatmulType<TPosition::GM, CubeFormat::ND, float>,
                   matmul::MatmulType<TPosition::GM, CubeFormat::ND, DTYPE>> dwHhMM;

    // MM2b: dw_hh = d_gh^T @ h_prev  [3H,TB]×[TB,H]=[3H,H]
    __aicore__ inline void ProcessDwHhMM() {
        if (GetBlockIdx() >= this->dwHhMMTiling.usedCoreNum) { return; }
        if (GetBlockIdx() == 0) {
            int64_t TB = this->tiling->timeStep * this->tiling->batch;
            int64_t H = this->tiling->hiddenSize;
            DumpTensor(this->workGm.dGhGm, 820, TB * H * GRU_GATE_SIZE);
            DumpTensor(this->workGm.hPrevWsGm, 821, TB * H);
        }
        this->dwHhMM.SetTensorA(this->workGm.dGhGm[this->dwHhOffsets.AOffset], true);
        this->dwHhMM.SetTensorB(this->workGm.hPrevWsGm[this->dwHhOffsets.BOffset], false);
        this->ApplyTail(this->dwHhMM, this->dwHhMMTiling, this->dwHhTail);
        this->dwHhMM.IterateAll(this->outputGm.dwHiddenGm[this->dwHhOffsets.COffset], false);
        if (GetBlockIdx() == 0) {
            int64_t H = this->tiling->hiddenSize;
            DumpTensor(this->outputGm.dwHiddenGm, 822, H * H * GRU_GATE_SIZE);
        }
    }

    // MM3: dx = dgi @ w_ih^T  [TB,3H]×[3H,I]=[TB,I]
    // A=dgi[M,K], B=w_ih 存 [I,3H]=[N,K] IS_TRANS_B=true
    matmul::Matmul<matmul::MatmulType<TPosition::GM, CubeFormat::ND, DTYPE, false>,
                   matmul::MatmulType<TPosition::GM, CubeFormat::ND, DTYPE, true>,
=======
    // 模板参数顺序: AType, BType, CType, BiasType (位置/格式/dtype)
    // C 恒为 float (与前向一致), matmul 不带 bias(bias 梯度走 reduce)
    matmul::Matmul<matmul::MatmulType<TPosition::GM, CubeFormat::ND, DTYPE>,
                   matmul::MatmulType<TPosition::GM, CubeFormat::ND, DTYPE>,
                   matmul::MatmulType<TPosition::GM, CubeFormat::ND, float>,
                   matmul::MatmulType<TPosition::GM, CubeFormat::ND, DTYPE>> dgateMM;

    matmul::Matmul<matmul::MatmulType<TPosition::GM, CubeFormat::ND, DTYPE>,
                   matmul::MatmulType<TPosition::GM, CubeFormat::ND, DTYPE>,
                   matmul::MatmulType<TPosition::GM, CubeFormat::ND, float>,
                   matmul::MatmulType<TPosition::GM, CubeFormat::ND, DTYPE>> dwIhMM;

    matmul::Matmul<matmul::MatmulType<TPosition::GM, CubeFormat::ND, DTYPE>,
                   matmul::MatmulType<TPosition::GM, CubeFormat::ND, DTYPE>,
                   matmul::MatmulType<TPosition::GM, CubeFormat::ND, float>,
                   matmul::MatmulType<TPosition::GM, CubeFormat::ND, DTYPE>> dwHhMM;

    // MM2b: dw_hh = h^T × d_gh  [H,TB]×[TB,3H]=[H,3H]  (gru.py:94)
    __aicore__ inline void ProcessDwHhMM() {
        if (GetBlockIdx() >= this->dwHhMMTiling.usedCoreNum) { return; }
        this->dwHhMM.SetTensorA(this->inputGm.initHGm[this->dwHhOffsets.AOffset]);
        this->dwHhMM.SetTensorB(this->workGm.dGhGm[this->dwHhOffsets.BOffset]);
        this->ApplyTail(this->dwHhMM, this->dwHhMMTiling, this->dwHhTail);
        this->dwHhMM.IterateAll(this->outputGm.dwHiddenGm[this->dwHhOffsets.COffset], false);
    }

    // MM3: dx = d_gi × w_input^T  [T*B,3H]×[3H,I]=[T*B,I]  -> 直接写回 dx 输出
    matmul::Matmul<matmul::MatmulType<TPosition::GM, CubeFormat::ND, DTYPE>,
                   matmul::MatmulType<TPosition::GM, CubeFormat::ND, DTYPE>,
>>>>>>> ac1a6b337 (gru_grad: implement GRU backward operator, vector phase correct, matmul transpose broken)
                   matmul::MatmulType<TPosition::GM, CubeFormat::ND, float>,
                   matmul::MatmulType<TPosition::GM, CubeFormat::ND, DTYPE>> dxMM;

private:
    struct InputGm {
        __aicore__ inline InputGm() = default;
        GlobalTensor<DTYPE> xGm;            // [T,B,I]
        GlobalTensor<DTYPE> wInputGm;       // [I,3H]
        GlobalTensor<DTYPE> wHiddenGm;      // [H,3H]
        GlobalTensor<DTYPE> outputHGm;      // [T,B,H] 前向 h 状态
        GlobalTensor<DTYPE> dyGm;           // [T,B,H]
        GlobalTensor<DTYPE> dhGm;           // [1,B,H]
        GlobalTensor<DTYPE> initHGm;        // [1,B,H] 初始隐藏态
        GlobalTensor<DTYPE> resetGateGm;    // [T,B,H] r
        GlobalTensor<DTYPE> updateGateGm;   // [T,B,H] z
        GlobalTensor<DTYPE> newGateGm;      // [T,B,H] n
        GlobalTensor<DTYPE> hNGm;           // [T,B,H] hidden 侧 new-gate 预激活 h_n
    };
    struct OutputGm {
        __aicore__ inline OutputGm() = default;
        GlobalTensor<DTYPE> dxGm;
        GlobalTensor<DTYPE> dhPrevGm;
        GlobalTensor<DTYPE> dwInputGm;
        GlobalTensor<DTYPE> dwHiddenGm;
<<<<<<< HEAD
        GlobalTensor<DTYPE> dbInputGm;
        GlobalTensor<DTYPE> dbHiddenGm;
    };
    struct WorkGm {
        __aicore__ inline WorkGm() = default;
        GlobalTensor<float> dGhGm;      // [TB,3H]    dgateMM A (per step), dwHhMM B, db_hh src
        GlobalTensor<float> dGiGm;      // [TB,3H]    dwIhMM B, dxMM A, db_ih src
        GlobalTensor<float> hPrevWsGm;  // [TB,H]     h_prev for dwHhMM B
        GlobalTensor<float> xRevWsGm;   // [TB,I]     x in [t2,t1,t0] order for dwIhMM B
=======
    };
    struct WorkGm {
        __aicore__ inline WorkGm() = default;
        GlobalTensor<float> dGhGm;      // [B,3H]     dgateMM A, dwHhMM B
        GlobalTensor<float> dGiGm;      // [T*B,3H]  dwIhMM B, dxMM A
>>>>>>> ac1a6b337 (gru_grad: implement GRU backward operator, vector phase correct, matmul transpose broken)
        GlobalTensor<float> dhPrevWsGm; // [B,H]      dgateMM C
            };

    InputGm inputGm;
    OutputGm outputGm;
    WorkGm workGm;

    // ====== UB buffers (vector phase, 复用减少 UB 占用) ======
    // ubDHPrevFromH: 先暂存 d_i_new, 最后写 dh_prev_h (两者不重叠)
    // ubGate: 单 gate 输出, 先初始化为 constant-1, 后续逐 gate 覆盖
    TBuf<TPosition::VECCALC> vbGradH, vbHPrev, vbReset, vbUpdate, vbNew, vbHN, vbDHPrevFromH;
    TBuf<TPosition::VECCALC> vbTmp, vbTmp2, vbTmp3;               // 3 scratch
    TBuf<TPosition::VECCALC> vbGate;
    LocalTensor<float> ubGradH, ubHPrev, ubReset, ubUpdate, ubNew, ubHN, ubDHPrevFromH;
    LocalTensor<float> ubTmp, ubTmp2, ubTmp3;
    LocalTensor<float> ubGate;

    GRnnOffsets dgateOffsets;
    GRnnOffsets dwIhOffsets;
    GRnnOffsets dwHhOffsets;
    GRnnOffsets dxOffsets;
    GRnnTail dgateTail;
    GRnnTail dwIhTail;
    GRnnTail dwHhTail;
    GRnnTail dxTail;

    const GruGradTilingData* __restrict tiling{nullptr};
    TCubeTiling dgateMMTiling;
    TCubeTiling dwIhMMTiling;
    TCubeTiling dwHhMMTiling;
    TCubeTiling dxMMTiling;

    __aicore__ inline int64_t Ceil(int64_t x, int64_t y) {
        return (y == 0) ? x : (x + y - 1) / y;
    }

    // 计算各核在 M/N 方向的分块偏移与尾块(沿用 gru 前向 CalcGMOffset)
    __aicore__ inline void CalcGMOffset(TCubeTiling& param, GRnnOffsets& off,
                                        GRnnTail& t, int64_t kSize) {
        t.mCoreLoop = static_cast<int32_t>(this->Ceil(param.M, param.singleCoreM));
        t.nCoreLoop = static_cast<int32_t>(this->Ceil(param.N, param.singleCoreN));

        int64_t blockIdx = GetBlockIdx();
<<<<<<< HEAD
        // K-split cores: clamp to valid M/N range
        t.mCoreIndx = (t.mCoreLoop <= 1) ? 0 : (blockIdx / t.nCoreLoop);
        t.nCoreIndx = (t.nCoreLoop <= 1) ? 0 : (blockIdx % t.nCoreLoop);
=======
        t.mCoreIndx = blockIdx / t.nCoreLoop;
        t.nCoreIndx = blockIdx % t.nCoreLoop;
>>>>>>> ac1a6b337 (gru_grad: implement GRU backward operator, vector phase correct, matmul transpose broken)

        t.tailSingleCoreM = param.M - (t.mCoreLoop - 1) * param.singleCoreM;
        t.tailSingleCoreN = param.N - (t.nCoreLoop - 1) * param.singleCoreN;
        t.notTailMCoreCount = t.mCoreLoop - 1;
        t.notTailNCoreCount = t.nCoreLoop - 1;

        off.AOffset = t.mCoreIndx * kSize * param.singleCoreM;   // [M,K] 行偏移
        off.BOffset = t.nCoreIndx * param.singleCoreN;          // [K,N] 列偏移
        off.COffset = t.mCoreIndx * param.N * param.singleCoreM + t.nCoreIndx * param.singleCoreN;
    }

    // 设置当前核的尾块大小(4 种 M/N 是否为尾的组合)
    __aicore__ inline void ApplyTail(matmul::Matmul<matmul::MatmulType<TPosition::GM, CubeFormat::ND, DTYPE>,
                                                     matmul::MatmulType<TPosition::GM, CubeFormat::ND, DTYPE>,
                                                     matmul::MatmulType<TPosition::GM, CubeFormat::ND, float>,
                                                     matmul::MatmulType<TPosition::GM, CubeFormat::ND, DTYPE>>& mm,
                                     TCubeTiling& param, GRnnTail& t) {
        if (t.nCoreIndx == t.notTailNCoreCount && t.mCoreIndx == t.notTailMCoreCount) {
            mm.SetTail(t.tailSingleCoreM, t.tailSingleCoreN);              // M,N 都尾
        } else if (t.nCoreIndx == t.notTailNCoreCount) {
            mm.SetTail(param.singleCoreM, t.tailSingleCoreN);              // 仅 N 尾
        } else if (t.mCoreIndx == t.notTailMCoreCount) {
            mm.SetTail(t.tailSingleCoreM, param.singleCoreN);              // 仅 M 尾
        }
    }

    __aicore__ inline void InitGlobalBuffers(GM_ADDR x, GM_ADDR w_input, GM_ADDR w_hidden,
                                             GM_ADDR init_h, GM_ADDR output_h,
                                             GM_ADDR reset_gate, GM_ADDR update_gate, GM_ADDR new_gate,
                                             GM_ADDR h_n, GM_ADDR dy, GM_ADDR dh, GM_ADDR batch_sizes,
                                             GM_ADDR dx, GM_ADDR dh_prev,
                                             GM_ADDR dw_input, GM_ADDR dw_hidden,
                                             GM_ADDR db_input, GM_ADDR db_hidden, GM_ADDR workspace) {
        int64_t T = this->tiling->timeStep;
        int64_t B = this->tiling->batch;
        int64_t I = this->tiling->inputSize;
        int64_t H = this->tiling->hiddenSize;

        // 三个 matmul 的分块偏移(K 维: dgate 用 3H, dw 用 B*T, dx 用 3H)
        this->CalcGMOffset(this->dgateMMTiling, this->dgateOffsets, this->dgateTail, H * GRU_GATE_SIZE);
<<<<<<< HEAD
        this->CalcGMOffset(this->dwIhMMTiling, this->dwIhOffsets, this->dwIhTail, H * GRU_GATE_SIZE);  // dGiGm [TB,3H]
        this->CalcGMOffset(this->dwHhMMTiling, this->dwHhOffsets, this->dwHhTail, H * GRU_GATE_SIZE);  // d_gh [TB,3H]
=======
        this->CalcGMOffset(this->dwIhMMTiling, this->dwIhOffsets, this->dwIhTail, B * T);
        this->CalcGMOffset(this->dwHhMMTiling, this->dwHhOffsets, this->dwHhTail, B * T);
>>>>>>> ac1a6b337 (gru_grad: implement GRU backward operator, vector phase correct, matmul transpose broken)
        this->CalcGMOffset(this->dxMMTiling, this->dxOffsets, this->dxTail, H * GRU_GATE_SIZE);

        // 输入
        this->inputGm.xGm.SetGlobalBuffer(reinterpret_cast<__gm__ DTYPE*>(x), T * B * I);
        this->inputGm.wInputGm.SetGlobalBuffer(reinterpret_cast<__gm__ DTYPE*>(w_input), I * H * GRU_GATE_SIZE);
        this->inputGm.wHiddenGm.SetGlobalBuffer(reinterpret_cast<__gm__ DTYPE*>(w_hidden), H * H * GRU_GATE_SIZE);
        this->inputGm.outputHGm.SetGlobalBuffer(reinterpret_cast<__gm__ DTYPE*>(output_h), T * B * H);
        this->inputGm.dyGm.SetGlobalBuffer(reinterpret_cast<__gm__ DTYPE*>(dy), T * B * H);
        this->inputGm.dhGm.SetGlobalBuffer(reinterpret_cast<__gm__ DTYPE*>(dh), B * H);
        this->inputGm.initHGm.SetGlobalBuffer(reinterpret_cast<__gm__ DTYPE*>(init_h), B * H);
        this->inputGm.resetGateGm.SetGlobalBuffer(reinterpret_cast<__gm__ DTYPE*>(reset_gate), T * B * H);
        this->inputGm.updateGateGm.SetGlobalBuffer(reinterpret_cast<__gm__ DTYPE*>(update_gate), T * B * H);
        this->inputGm.newGateGm.SetGlobalBuffer(reinterpret_cast<__gm__ DTYPE*>(new_gate), T * B * H);
        this->inputGm.hNGm.SetGlobalBuffer(reinterpret_cast<__gm__ DTYPE*>(h_n), T * B * H);

        // 输出
        this->outputGm.dxGm.SetGlobalBuffer(reinterpret_cast<__gm__ DTYPE*>(dx), T * B * I);
        this->outputGm.dhPrevGm.SetGlobalBuffer(reinterpret_cast<__gm__ DTYPE*>(dh_prev), B * H);
        this->outputGm.dwInputGm.SetGlobalBuffer(reinterpret_cast<__gm__ DTYPE*>(dw_input), I * H * GRU_GATE_SIZE);
        this->outputGm.dwHiddenGm.SetGlobalBuffer(reinterpret_cast<__gm__ DTYPE*>(dw_hidden), H * H * GRU_GATE_SIZE);
<<<<<<< HEAD
        this->outputGm.dbInputGm.SetGlobalBuffer(reinterpret_cast<__gm__ DTYPE*>(db_input), I * H * GRU_GATE_SIZE);
        this->outputGm.dbHiddenGm.SetGlobalBuffer(reinterpret_cast<__gm__ DTYPE*>(db_hidden), H * H * GRU_GATE_SIZE);
        (void)batch_sizes;

        // workspace 分区(与 host GetWorkspaceSize 完全一致)
        //   R1 dghAll [TB,3H]   -> dGhGm (all time steps)
        //   R2 dGiAll [TB,3H]   -> dGiGm
        //   R3 hPrevAll [TB,H]  -> hPrevWsGm
        //   R4 xRev    [TB,I]   -> xRevWsGm
        //   R5 dhp     [B,H]    -> dhPrevWsGm
        auto ws = reinterpret_cast<__gm__ float*>(workspace);
        int64_t off = 0;
        int64_t TB = T * B;
        this->workGm.dGhGm.SetGlobalBuffer(ws + off, TB * H * GRU_GATE_SIZE);      off += TB * H * GRU_GATE_SIZE;   // R1
        this->workGm.dGiGm.SetGlobalBuffer(ws + off, TB * H * GRU_GATE_SIZE);      off += TB * H * GRU_GATE_SIZE;   // R2
        this->workGm.hPrevWsGm.SetGlobalBuffer(ws + off, TB * H);                  off += TB * H;                  // R3
        this->workGm.xRevWsGm.SetGlobalBuffer(ws + off, TB * I);                   off += TB * I;                  // R4
        this->workGm.dhPrevWsGm.SetGlobalBuffer(ws + off, B * H);                                                      // R5
=======
        (void)batch_sizes; (void)db_input; (void)db_hidden;

        // workspace 分区(与 host GetWorkspaceSize 完全一致)
        //   R1 dGiAll [T*B,3H]  -> dGiGm
        //   R2 dgh    [B,3H]    -> dGhGm
        //   R3 dhp    [B,H]     -> dhPrevWsGm
        auto ws = reinterpret_cast<__gm__ float*>(workspace);
        int64_t off = 0;
        this->workGm.dGiGm.SetGlobalBuffer(ws + off, T * B * H * GRU_GATE_SIZE); off += T * B * H * GRU_GATE_SIZE;   // R1
        this->workGm.dGhGm.SetGlobalBuffer(ws + off, B * H * GRU_GATE_SIZE);      off += B * H * GRU_GATE_SIZE;        // R2
        this->workGm.dhPrevWsGm.SetGlobalBuffer(ws + off, B * H);                                                      // R3
>>>>>>> ac1a6b337 (gru_grad: implement GRU backward operator, vector phase correct, matmul transpose broken)
    }

    // MM1: grad_h_prev = d_gh × w_hh  [B,3H]×[3H,H]=[B,H]
    __aicore__ inline void ProcessDgateMM(int64_t tIdx) {
        (void)tIdx;  // 预留给 vector 阶段(本步 d_gh/d_gi 计算用)
        if (GetBlockIdx() >= this->dgateMMTiling.usedCoreNum) {
            return;
        }

<<<<<<< HEAD
        // A = d_gh [B,3H] at time step tIdx in dGhGm [TB,3H] (workspace in [t2,t1,t0] order)
        int64_t revT = this->tiling->timeStep - 1 - tIdx;
        int64_t tAOff = revT * this->tiling->batch * this->tiling->hiddenSize * GRU_GATE_SIZE;
        this->dgateMM.SetTensorA(this->workGm.dGhGm[tAOff + this->dgateOffsets.AOffset], false);
        this->dgateMM.SetTensorB(this->inputGm.wHiddenGm[this->dgateOffsets.BOffset], true);
=======
        // A = d_gh [B,3H]
        this->dgateMM.SetTensorA(this->workGm.dGhGm[this->dgateOffsets.AOffset]);
        this->dgateMM.SetTensorB(this->inputGm.wHiddenGm[this->dgateOffsets.BOffset]);
>>>>>>> ac1a6b337 (gru_grad: implement GRU backward operator, vector phase correct, matmul transpose broken)
        this->ApplyTail(this->dgateMM, this->dgateMMTiling, this->dgateTail);

        // C = 逐步 grad_h_prev [B,H] -> workspace R5
        this->dgateMM.IterateAll(this->workGm.dhPrevWsGm[this->dgateOffsets.COffset], false);
    }

<<<<<<< HEAD
    // MM2a: dw_ih = x^T @ d_gi  [I,TB]×[TB,3H]=[I,3H]
=======
    // MM2a: dw_ih = x^T × d_gi  [I,TB]×[TB,3H]=[I,3H]  (gru.py:93)
>>>>>>> ac1a6b337 (gru_grad: implement GRU backward operator, vector phase correct, matmul transpose broken)
    __aicore__ inline void ProcessDwIhMM() {
        if (GetBlockIdx() >= this->dwIhMMTiling.usedCoreNum) { return; }
        if (GetBlockIdx() == 0) {
            int64_t TB = this->tiling->timeStep * this->tiling->batch;
<<<<<<< HEAD
            int64_t H = this->tiling->hiddenSize;
            DumpTensor(this->workGm.xRevWsGm, 920, TB * H * GRU_GATE_SIZE);
            DumpTensor(this->workGm.dGiGm, 921, TB * H);
        }
        this->dwIhMM.SetTensorA(this->workGm.dGiGm[this->dwIhOffsets.AOffset], true);
        this->dwIhMM.SetTensorB(this->workGm.xRevWsGm[this->dwIhOffsets.BOffset], false);
        this->ApplyTail(this->dwIhMM, this->dwIhMMTiling, this->dwIhTail);
        this->dwIhMM.IterateAll(this->outputGm.dwInputGm[this->dwIhOffsets.COffset], false);
        if (GetBlockIdx() == 0) {
            int64_t H = this->tiling->hiddenSize;
            DumpTensor(this->outputGm.dwInputGm, 922, H * H * GRU_GATE_SIZE);
=======
            int64_t I = this->tiling->inputSize;
            int64_t H = this->tiling->hiddenSize;
            AscendC::printf("=== dwIhMM Tiling ===\n");
            AscendC::printf("  T=%lld B=%lld I=%lld H=%lld TB=%lld\n",
                this->tiling->timeStep, this->tiling->batch, I, H, TB);
            AscendC::printf("  M=%d N=%d Ka=%d Kb=%d\n",
                this->dwIhMMTiling.M, this->dwIhMMTiling.N,
                this->dwIhMMTiling.Ka, this->dwIhMMTiling.Kb);
            AscendC::printf("  singleCoreM=%d singleCoreN=%d singleCoreK=%d\n",
                this->dwIhMMTiling.singleCoreM, this->dwIhMMTiling.singleCoreN,
                this->dwIhMMTiling.singleCoreK);
            AscendC::printf("  baseM=%d baseN=%d baseK=%d\n",
                this->dwIhMMTiling.baseM, this->dwIhMMTiling.baseN, this->dwIhMMTiling.baseK);
            AscendC::printf("  usedCoreNum=%d isBias=%d shareMode=%d\n",
                this->dwIhMMTiling.usedCoreNum, this->dwIhMMTiling.isBias,
                this->dwIhMMTiling.shareMode);
            AscendC::printf("  transLength=%d iterateOrder=%d\n",
                this->dwIhMMTiling.transLength, this->dwIhMMTiling.iterateOrder);
            AscendC::printf("  stepM=%d stepN=%d stepKa=%d stepKb=%d\n",
                this->dwIhMMTiling.stepM, this->dwIhMMTiling.stepN,
                this->dwIhMMTiling.stepKa, this->dwIhMMTiling.stepKb);
            AscendC::printf("  ALayout: B=%d S=%d N=%d G=%d D=%d\n",
                this->dwIhMMTiling.ALayoutInfoB, this->dwIhMMTiling.ALayoutInfoS,
                this->dwIhMMTiling.ALayoutInfoN, this->dwIhMMTiling.ALayoutInfoG,
                this->dwIhMMTiling.ALayoutInfoD);
            AscendC::printf("  BLayout: B=%d S=%d N=%d G=%d D=%d\n",
                this->dwIhMMTiling.BLayoutInfoB, this->dwIhMMTiling.BLayoutInfoS,
                this->dwIhMMTiling.BLayoutInfoN, this->dwIhMMTiling.BLayoutInfoG,
                this->dwIhMMTiling.BLayoutInfoD);
            AscendC::printf("  CLayout: B=%d S1=%d N=%d G=%d S2=%d\n",
                this->dwIhMMTiling.CLayoutInfoB, this->dwIhMMTiling.CLayoutInfoS1,
                this->dwIhMMTiling.CLayoutInfoN, this->dwIhMMTiling.CLayoutInfoG,
                this->dwIhMMTiling.CLayoutInfoS2);
            AscendC::printf("=== dwIhMM Offset ===\n");
            AscendC::printf("  AOffset=%lld BOffset=%lld COffset=%lld\n",
                this->dwIhOffsets.AOffset, this->dwIhOffsets.BOffset, this->dwIhOffsets.COffset);
            AscendC::printf("  Tail: M=%lld N=%lld notTailM=%lld notTailN=%lld mLoop=%d nLoop=%d mIdx=%lld nIdx=%lld\n",
                this->dwIhTail.tailSingleCoreM, this->dwIhTail.tailSingleCoreN,
                this->dwIhTail.notTailMCoreCount, this->dwIhTail.notTailNCoreCount,
                this->dwIhTail.mCoreLoop, this->dwIhTail.nCoreLoop,
                this->dwIhTail.mCoreIndx, this->dwIhTail.nCoreIndx);
            AscendC::printf("=== dwIhMM Input Dump ===\n");
            DumpTensor(this->inputGm.xGm, 800, TB * I);            // A input: x [TB,I]
            DumpTensor(this->workGm.dGiGm, 810, TB * H * 3);       // B input: d_gi [TB,3H]
        }
        this->dwIhMM.SetTensorA(this->inputGm.xGm[this->dwIhOffsets.AOffset]);
        this->dwIhMM.SetTensorB(this->workGm.dGiGm[this->dwIhOffsets.BOffset]);
        this->ApplyTail(this->dwIhMM, this->dwIhMMTiling, this->dwIhTail);
        this->dwIhMM.IterateAll(this->outputGm.dwInputGm[this->dwIhOffsets.COffset], false);
        if (GetBlockIdx() == 0) {
            int64_t I = this->tiling->inputSize;
            int64_t H = this->tiling->hiddenSize;
            DumpTensor(this->outputGm.dwInputGm, 801, I * H * 3);  // C output: dw_ih [I,3H]
>>>>>>> ac1a6b337 (gru_grad: implement GRU backward operator, vector phase correct, matmul transpose broken)
        }
    }

    // ====== vector phase ======

    // UB buffer 初始化 (大小按 singleCoreM*H, 32B 对齐)
    __aicore__ inline void InitVectorBuf() {
        int64_t singleM = this->dgateMMTiling.singleCoreM;
        int64_t H = this->tiling->hiddenSize;
        int64_t I = this->tiling->inputSize;
        int64_t H_aligned = ((H + 7) / 8) * 8;
        int64_t I_aligned = ((I + 7) / 8) * 8;
        int64_t blkAligned = singleM * H_aligned;

        this->pipe.InitBuffer(this->vbGradH, blkAligned * FLOAT_BYTES);
        this->pipe.InitBuffer(this->vbHPrev, blkAligned * FLOAT_BYTES);
        this->pipe.InitBuffer(this->vbReset, blkAligned * FLOAT_BYTES);
        this->pipe.InitBuffer(this->vbUpdate, blkAligned * FLOAT_BYTES);
        this->pipe.InitBuffer(this->vbNew, blkAligned * FLOAT_BYTES);
        this->pipe.InitBuffer(this->vbHN, blkAligned * FLOAT_BYTES);
        this->pipe.InitBuffer(this->vbDHPrevFromH, blkAligned * FLOAT_BYTES);
        this->pipe.InitBuffer(this->vbTmp, blkAligned * FLOAT_BYTES);
        this->pipe.InitBuffer(this->vbTmp2, blkAligned * FLOAT_BYTES);
        this->pipe.InitBuffer(this->vbTmp3, blkAligned * FLOAT_BYTES);
        this->pipe.InitBuffer(this->vbGate, blkAligned * FLOAT_BYTES);

        this->ubGradH = this->vbGradH.template Get<float>();
        this->ubHPrev = this->vbHPrev.template Get<float>();
        this->ubReset = this->vbReset.template Get<float>();
        this->ubUpdate = this->vbUpdate.template Get<float>();
        this->ubNew = this->vbNew.template Get<float>();
        this->ubHN = this->vbHN.template Get<float>();
        this->ubDHPrevFromH = this->vbDHPrevFromH.template Get<float>();
        this->ubTmp = this->vbTmp.template Get<float>();
        this->ubTmp2 = this->vbTmp2.template Get<float>();
        this->ubTmp3 = this->vbTmp3.template Get<float>();
        this->ubGate = this->vbGate.template Get<float>();
    }

    // 本核负责的 M 行区间 (与 dgateMM 同切分). 假设 dgateMM 不切 N(nCoreLoop==1),
    // 此时各核在 [B,H] 上占连续行 mStart..mStart+mCnt, COffset == mStart*H.
    __aicore__ inline bool GetCoreRows(int64_t singleM, int64_t &mStart, int64_t &mCnt) {
        int64_t mIdx = this->dgateTail.mCoreIndx;
        mStart = mIdx * singleM;
        mCnt = (mIdx == this->dgateTail.notTailMCoreCount) ? this->dgateTail.tailSingleCoreM : singleM;
        return mCnt > 0;
    }

    // ===== CopyIn / CopyOut =====
    // rows: 行数, length: 每行有效元素数, alignedLen: 每行32B对齐元素数
    // gmStride: GM行跨步(字节,0=连续), ubStride: UB行跨步(32B块,0=连续)
    template <typename T>
    __aicore__ inline void CopyInRow(GlobalTensor<T>& gm, LocalTensor<T>& ub,
                                      int64_t gmOffset, int64_t ubOffset,
                                      int64_t rows, int64_t length, int64_t alignedLen,
                                      int64_t gmStride) {
        DataCopyExtParams cp(static_cast<uint16_t>(rows),
            static_cast<uint32_t>(length * sizeof(T)),
            static_cast<uint32_t>(gmStride),
            static_cast<uint32_t>(0), 0);
        DataCopyPadExtParams<T> pp(true, 0,
            static_cast<uint8_t>(alignedLen - length), 0); // tail pad=0
        DataCopyPad(ub[ubOffset], gm[gmOffset], cp, pp);
    }
    template <typename T>
    __aicore__ inline void CopyOutRow(GlobalTensor<T>& gm, LocalTensor<T>& ub,
                                       int64_t gmOffset, int64_t ubOffset,
                                       int64_t rows, int64_t length,
                                       int64_t gmStride, int64_t ubRowStride) {
<<<<<<< HEAD
        // srcStride: gap between UB rows in bytes. UB rows at 0, ubRowStride, 2*ubRowStride (elements).
        // gap = (ubRowStride - length) * sizeof(T), but never exceed next 32B boundary.
        // DataCopyPad srcStride unit: 32B blocks. If gap < 32B, srcStride=0 (single 32B block per row).
        int64_t ubGapBytes = (ubRowStride - length) * static_cast<int64_t>(sizeof(T));
        DataCopyExtParams cp(static_cast<uint16_t>(rows),
            static_cast<uint32_t>(length * sizeof(T)),
            static_cast<uint32_t>(0),  // srcStride=0: UB is 32B-block aligned, consecutive blocks
            static_cast<uint32_t>(gmStride),
            static_cast<uint32_t>(ubOffset * sizeof(T)));
=======
        
        DataCopyExtParams cp(rows,
            static_cast<uint32_t>(length * sizeof(T)),
            static_cast<uint32_t>(0),
            static_cast<uint32_t>(gmStride), 0);
>>>>>>> ac1a6b337 (gru_grad: implement GRU backward operator, vector phase correct, matmul transpose broken)
        DataCopyPad(gm[gmOffset], ub, cp);
    }

    // CopyOut 快捷版: rows=1, ubRowStride=0
    template <typename T>
    __aicore__ inline void CopyOutSingle(GlobalTensor<T>& gm, LocalTensor<T>& ub,
                                          int64_t gmOffset, int64_t ubOffset,
                                          int64_t length) {
        DataCopyExtParams cp(1,
            static_cast<uint32_t>(length * sizeof(T)),
            static_cast<uint32_t>(0),
            static_cast<uint32_t>(0), 0);
        DataCopyPad(gm[gmOffset], ub[ubOffset], cp);
    }

    // ===== ProcessVector: 对应 gru.py manual_gru_cell_backward_external (lines 17-45) =====
    // grad_h_t  = dy[t] + dh_next           (gru.py:74)
    // dn(d_new) = grad_h_t * (1 - z)        (gru.py:26)
    // dz_raw    = grad_h_t * (hp - n)       (gru.py:27)
    // dh_prev_from_h = grad_h_t * z         (gru.py:28)
    // d_i_new   = dn * (1 - n^2)            (gru.py:31)
    // d_reset   = (d_i_new * h_n) * r * (1-r) (gru.py:33)
    // d_update  = dz_raw * z * (1 - z)      (gru.py:34)
    // d_gi = [d_reset, d_update, d_i_new]    (gru.py:37)
    // d_gh = [d_reset, d_update, d_i_new*r]  (gru.py:38)
    __aicore__ inline void ProcessVector(int64_t tIdx) {
        if (GetBlockIdx() >= this->dgateMMTiling.usedCoreNum) {
            return;
        }
        const int64_t B = this->tiling->batch;
        const int64_t H = this->tiling->hiddenSize;
        const int64_t I = this->tiling->inputSize;
        const int64_t T = this->tiling->timeStep;
        const int64_t singleM = this->dgateMMTiling.singleCoreM;

        int64_t mStart = 0;
        int64_t mCnt = 0;
        if (!this->GetCoreRows(singleM, mStart, mCnt)) {
            return;
        }
        const int64_t blk = mCnt * H;                           // per-gate total (mCnt rows * H)
        const int64_t H_aligned = ((H + 7) / 8) * 8;            // 32B aligned per batch row
        const int64_t blkAligned = mCnt * H_aligned;            // 32B aligned total
        const int64_t blk3Aligned = blkAligned * GRU_GATE_SIZE; // d_gi/d_gh UB stride
        const int64_t gmRowStride = H * (int64_t)sizeof(float); // GM stride between batch rows in [T,B,H]
        const int64_t ghOff = tIdx * B * H + mStart * H;        // [T,B,H] row-major offset

        // ---- grad_h_t (gru.py:26) ----
        CopyInRow(this->inputGm.dyGm, this->ubGradH, ghOff, 0, mCnt, H, H_aligned, 0);
        if (true && GetBlockIdx() == 0) { DumpTensor(this->inputGm.dyGm, 500, 8); }
        if (tIdx == T - 1) {
            CopyInRow(this->inputGm.dhGm, this->ubTmp, mStart * H, 0, mCnt, H, H_aligned, 0);
        } else {
            CopyInRow(this->workGm.dhPrevWsGm, this->ubTmp, mStart * H, 0, mCnt, H, H_aligned, 0);
        }
        PipeBarrier<PIPE_ALL>();
        Add(this->ubGradH, this->ubGradH, this->ubTmp, blkAligned);
        PipeBarrier<PIPE_V>();

        // ---- load gates ----
        CopyInRow(this->inputGm.updateGateGm, this->ubUpdate, ghOff, 0, mCnt, H, H_aligned, 0);
        CopyInRow(this->inputGm.newGateGm,    this->ubNew,    ghOff, 0, mCnt, H, H_aligned, 0);
        CopyInRow(this->inputGm.resetGateGm,  this->ubReset,  ghOff, 0, mCnt, H, H_aligned, 0);
        CopyInRow(this->inputGm.hNGm,         this->ubHN,     ghOff, 0, mCnt, H, H_aligned, 0);
        AscendC::printf("ghOff  is %d \n", ghOff);
        AscendC::printf("mCnt  is %d \n", mCnt);
        AscendC::printf("H  is %d \n", H);
        AscendC::printf("H_aligned  is %d \n", H_aligned);
        AscendC::printf("gmRowStride  is %d \n", gmRowStride);
        DumpTensor(this->ubUpdate, 473, 32); // d_i_new written to dGiGm[2H]
        if (tIdx == 0) {
            CopyInRow(this->inputGm.initHGm, this->ubHPrev, mStart * H, 0, mCnt, H, H_aligned, 0);
        } else {
            CopyInRow(this->inputGm.outputHGm, this->ubHPrev, (tIdx - 1) * B * H + mStart * H, 0, mCnt, H, H_aligned, 0);
        }
        PipeBarrier<PIPE_ALL>();
        if (true && GetBlockIdx() == 0) {
            PipeBarrier<PIPE_MTE3>();
        }
        Duplicate(this->ubGate, 1.0f, blkAligned);

        int64_t gmRowStrideGate = H * 2 * (int64_t)sizeof(float);
<<<<<<< HEAD
        int64_t revT = this->tiling->timeStep - 1 - tIdx;
        int64_t gmOffGi = revT * B * H * GRU_GATE_SIZE + mStart * H * GRU_GATE_SIZE;
        int64_t gmOffGh = revT * B * H * GRU_GATE_SIZE + mStart * H * GRU_GATE_SIZE;
=======
        int64_t gmOffGi = tIdx * B * H * GRU_GATE_SIZE + mStart * H * GRU_GATE_SIZE;
        int64_t gmOffGh = mStart * H * GRU_GATE_SIZE;
>>>>>>> ac1a6b337 (gru_grad: implement GRU backward operator, vector phase correct, matmul transpose broken)

        // ==== 1) d_i_new (gru.py:31) ====
        Sub(this->ubTmp, this->ubGate, this->ubUpdate, blkAligned);
        Mul(this->ubTmp2, this->ubGradH, this->ubTmp, blkAligned);
        Mul(this->ubTmp, this->ubNew, this->ubNew, blkAligned);
        Sub(this->ubTmp, this->ubGate, this->ubTmp, blkAligned);
        Mul(this->ubDHPrevFromH, this->ubTmp2, this->ubTmp, blkAligned);  // d_i_new
        PipeBarrier<PIPE_ALL>();
        CopyOutRow(this->workGm.dGiGm, this->ubDHPrevFromH, gmOffGi + 2 * H, 0, mCnt, H, gmRowStrideGate, H_aligned);
        if (true && GetBlockIdx() == 0) {
            PipeBarrier<PIPE_MTE3>();
            AscendC::printf("mCnt : %d", mCnt);
            DumpTensor(this->ubDHPrevFromH, 650, 32); // d_i_new written to dGiGm[2H]
            DumpTensor(this->workGm.dGiGm, 650, 30); // d_i_new written to dGiGm[2H]
        }

        // ==== 2) d_reset (gru.py:33) ====
        Mul(this->ubTmp, this->ubDHPrevFromH, this->ubHN, blkAligned);
        Mul(this->ubTmp2, this->ubTmp, this->ubReset, blkAligned);
        Sub(this->ubTmp, this->ubGate, this->ubReset, blkAligned);
        Mul(this->ubTmp3, this->ubTmp2, this->ubTmp, blkAligned);  // d_reset
        PipeBarrier<PIPE_ALL>();
        CopyOutRow(this->workGm.dGiGm, this->ubTmp3, gmOffGi, 0, mCnt, H, gmRowStrideGate, H_aligned);
        CopyOutRow(this->workGm.dGhGm, this->ubTmp3, gmOffGh, 0, mCnt, H, gmRowStrideGate, H_aligned);
        if (true && GetBlockIdx() == 0) {
            PipeBarrier<PIPE_MTE3>();
            DumpTensor(this->workGm.dGiGm, 651, 30); // d_reset written to dGiGm[0], dGhGm[0]
            DumpTensor(this->workGm.dGhGm, 652, 30);
        }

        // ==== 3) d_update (gru.py:27,34) ====
        Sub(this->ubTmp, this->ubHPrev, this->ubNew, blkAligned);
        Mul(this->ubTmp2, this->ubGradH, this->ubTmp, blkAligned);
        Mul(this->ubTmp, this->ubTmp2, this->ubUpdate, blkAligned);
        Sub(this->ubTmp2, this->ubGate, this->ubUpdate, blkAligned);
        Mul(this->ubTmp3, this->ubTmp, this->ubTmp2, blkAligned);  // d_update
        PipeBarrier<PIPE_ALL>();
        CopyOutRow(this->workGm.dGiGm, this->ubTmp3, gmOffGi + H, 0, mCnt, H, gmRowStrideGate, H_aligned);
        CopyOutRow(this->workGm.dGhGm, this->ubTmp3, gmOffGh + H, 0, mCnt, H, gmRowStrideGate, H_aligned);
        if (true && GetBlockIdx() == 0) {
            PipeBarrier<PIPE_MTE3>();
            DumpTensor(this->ubNew, 653, 16);
            DumpTensor(this->ubGradH, 653, 16);
            DumpTensor(this->ubHPrev, 653, 16);
            DumpTensor(this->ubTmp3, 653, 16);
            DumpTensor(this->workGm.dGiGm, 653, 30); // d_update written
            DumpTensor(this->workGm.dGhGm, 654, 30);
        }

        // ==== 4) d_reset_h_n = d_i_new * r (gru.py:38) ====
        Mul(this->ubTmp3, this->ubDHPrevFromH, this->ubReset, blkAligned);  // drh
        PipeBarrier<PIPE_ALL>();
        CopyOutRow(this->workGm.dGhGm, this->ubTmp3, gmOffGh + 2 * H, 0, mCnt, H, gmRowStrideGate, H_aligned);
        if (true && GetBlockIdx() == 0) {
            PipeBarrier<PIPE_MTE3>();
            DumpTensor(this->workGm.dGhGm, 655, 30); // drh written
        }
        PipeBarrier<PIPE_MTE3>();

        // ==== dh_prev_from_h (gru.py:28) ====
        Mul(this->ubDHPrevFromH, this->ubGradH, this->ubUpdate, blkAligned);
        PipeBarrier<PIPE_ALL>();

<<<<<<< HEAD
        int64_t I_aligned = ((I + 7) / 8) * 8;
        // Write h_prev to hPrevWsGm for dwHhMM (accumulate across time steps)
        // Zero ubTmp2 first: previous (1-z) computation left residues in padding area
        Duplicate(this->ubTmp2, 0.0f, blkAligned);
        if (tIdx == 0) {
            CopyInRow(this->inputGm.initHGm, this->ubTmp2, mStart * H, 0, mCnt, H, H_aligned, 0);
            AscendC::printf("mStart * H=%lld mCnt=%lld H=%lld H_aligned=%lld", mStart * H, mCnt, H, H_aligned);
        } else {
            CopyInRow(this->inputGm.outputHGm, this->ubTmp2, (tIdx - 1) * B * H + mStart * H, 0, mCnt, H, H_aligned, 0);
            AscendC::printf("(tIdx - 1) * B * H + mStart * H=%lld mCnt=%lld H=%lld H_aligned=%lld", (tIdx - 1) * B * H + mStart * H, mCnt, H, H_aligned);
        }
        PipeBarrier<PIPE_MTE2>();
        CopyOutRow(this->workGm.hPrevWsGm, this->ubTmp2, revT * B * H + mStart * H, 0, mCnt, H, 0, H_aligned);
        if (true && GetBlockIdx() == 0) {
            PipeBarrier<PIPE_MTE3>();
            DumpTensor(this->ubTmp2, 621, 10);
            DumpTensor(this->workGm.hPrevWsGm, 621, 30); // drh written
        }
        PipeBarrier<PIPE_MTE3>();
        // Also write x[tIdx] to xRevWsGm in reversed order for dwIhMM
        int64_t xGmOff = tIdx * B * I + mStart * I;
        Duplicate(this->ubTmp2, 0.0f, blkAligned);
        PipeBarrier<PIPE_V>();
        CopyInRow(this->inputGm.xGm, this->ubTmp2, xGmOff, 0, mCnt, I, I_aligned, 0);
        PipeBarrier<PIPE_MTE2>();
        if (GetBlockIdx() == 0) {
            AscendC::printf("xRev after CopyIn tIdx=%lld: ubTmp2[0]=%f ubTmp2[4]=%f\n",
                tIdx, this->ubTmp2.GetValue(0), this->ubTmp2.GetValue(4));
        }
        CopyOutRow(this->workGm.xRevWsGm, this->ubTmp2, revT * B * I + mStart * I, 0, mCnt, I, 0, I_aligned);
        PipeBarrier<PIPE_MTE3>();
        if (GetBlockIdx() == 0 ) {
            DumpTensor(this->workGm.xRevWsGm, 952, 30); // trigger after
        }
=======
        // dwIhMM uses xGm directly (x is [T,B,I] = [TB,I] in row-major)
        // dwHhMM uses initHGm for T=1 (h_prev = init_h), needs hWsGm for T>1
>>>>>>> ac1a6b337 (gru_grad: implement GRU backward operator, vector phase correct, matmul transpose broken)
    }

    // grad_h_prev = dgateMM_result + dh_prev_from_h (gru.py:42)
    __aicore__ inline void AccumulateDhPrev() {
        if (GetBlockIdx() >= this->dgateMMTiling.usedCoreNum) {
            return;
        }
        const int64_t H = this->tiling->hiddenSize;
        const int64_t singleM = this->dgateMMTiling.singleCoreM;
        int64_t mStart = 0;
        int64_t mCnt = 0;
        if (!this->GetCoreRows(singleM, mStart, mCnt)) {
            return;
        }
        int64_t H_aligned = ((H + 7) / 8) * 8;
        int64_t blk = mCnt * H;
        int64_t blkAligned = mCnt * H_aligned;
        CopyInRow(this->workGm.dhPrevWsGm, this->ubTmp, mStart * H, 0,
                  mCnt, H, H_aligned, 0);
        PipeBarrier<PIPE_ALL>();                                        // MTE2(GM->UB) -> V
        Add(this->ubTmp2, this->ubTmp, this->ubDHPrevFromH, blkAligned); // + dh_prev_from_h
        PipeBarrier<PIPE_ALL>();                                         // V -> MTE3(UB->GM)
        CopyOutRow(this->workGm.dhPrevWsGm, this->ubTmp2, mStart * H, 0,
                   mCnt, H, 0, H_aligned);
    }

    // t=0 的 grad_h_prev 写回输出 dh_prev
    __aicore__ inline void StoreDhPrev() {
        if (GetBlockIdx() >= this->dgateMMTiling.usedCoreNum) {
            return;
        }
        const int64_t H = this->tiling->hiddenSize;
        const int64_t singleM = this->dgateMMTiling.singleCoreM;
        int64_t mStart = 0;
        int64_t mCnt = 0;
        if (!this->GetCoreRows(singleM, mStart, mCnt)) {
            return;
        }
        int64_t H_aligned = ((H + 7) / 8) * 8;
        CopyInRow(this->workGm.dhPrevWsGm, this->ubTmp, mStart * H, 0,
                  mCnt, H, H_aligned, 0);
        PipeBarrier<PIPE_ALL>();
        CopyOutRow(this->outputGm.dhPrevGm, this->ubTmp, mStart * H, 0,
                   mCnt, H, 0, H_aligned);
    }


<<<<<<< HEAD
    // MM3: dx = d_gi @ w_ih^T  [TB,3H]×[3H,I]=[TB,I]
    __aicore__ inline void ProcessDxMM() {
        if (GetBlockIdx() >= this->dxMMTiling.usedCoreNum) { return; }
        if (GetBlockIdx() == 0) {
            int64_t TB = this->tiling->timeStep * this->tiling->batch;
            int64_t I = this->tiling->inputSize;
            int64_t cols = this->tiling->hiddenSize * GRU_GATE_SIZE;
            DumpTensor(this->workGm.dGiGm, 830, TB * cols);
            DumpTensor(this->inputGm.wInputGm, 831, I * cols);
        }
        this->dxMM.SetTensorA(this->workGm.dGiGm[this->dxOffsets.AOffset], false);
        this->dxMM.SetTensorB(this->inputGm.wInputGm[this->dxOffsets.BOffset], true);
        this->ApplyTail(this->dxMM, this->dxMMTiling, this->dxTail);
        this->dxMM.IterateAll(this->outputGm.dxGm[this->dxOffsets.COffset], false);
        if (GetBlockIdx() == 0) {
            int64_t TB = this->tiling->timeStep * this->tiling->batch;
            int64_t I = this->tiling->inputSize;
            DumpTensor(this->outputGm.dxGm, 832, TB * I);
        }
    }

    // Reduce bias: d_gi [TB,3H] sum over TB → db_ih [3H], d_gh [B,3H] sum over B → db_hh [3H]
    __aicore__ inline void ProcessBiasReduce(GlobalTensor<float>& srcGm, GlobalTensor<DTYPE>& dstGm,
                                              int64_t rows, int64_t cols) {
        int64_t baseN = this->tiling->baseReduceN;
        int64_t nReduceCnt = this->tiling->nReduceCnt;
        int64_t singleCoreReduceN = this->tiling->singleCoreReduceN;
        if (nReduceCnt <= 0) return;
        int64_t nIdx = GetBlockIdx() % nReduceCnt;
        if (nIdx >= nReduceCnt) return;
        int64_t nStart = nIdx * singleCoreReduceN;
        int64_t nCnt = (nIdx == nReduceCnt - 1) ? this->tiling->singleCoreReduceNTail : singleCoreReduceN;
        if (nStart >= cols || nCnt <= 0) return;
        if (nStart + nCnt > cols) nCnt = cols - nStart;

        int64_t nAligned = ((nCnt + 7) / 8) * 8;
        int64_t colAligned = ((cols + 7) / 8) * 8;

        // Zero the UB temp buffer
        Duplicate(this->ubTmp, 0.0f, nAligned);
        // Sum rows
        for (int64_t r = 0; r < rows; ++r) {
            CopyInRow(srcGm, this->ubTmp2, r * cols + nStart, 0, 1, nCnt, nAligned, 0);
            PipeBarrier<PIPE_ALL>();
            Add(this->ubTmp, this->ubTmp, this->ubTmp2, nAligned);
            PipeBarrier<PIPE_V>();
        }
        // Write result to output
        CopyOutRow(dstGm, this->ubTmp, nStart, 0, 1, nCnt, 0, nAligned);
        PipeBarrier<PIPE_MTE3>();
=======
    // MM3: dx = d_gi × w_input^T  [TB,3H]×[3H,I]=[TB,I]  (gru.py:89)
    __aicore__ inline void ProcessDxMM() {
        if (GetBlockIdx() >= this->dxMMTiling.usedCoreNum) { return; }
        this->dxMM.SetTensorA(this->workGm.dGiGm[this->dxOffsets.AOffset]);
        this->dxMM.SetTensorB(this->inputGm.wInputGm[this->dxOffsets.BOffset]);
        this->ApplyTail(this->dxMM, this->dxMMTiling, this->dxTail);
        this->dxMM.IterateAll(this->outputGm.dxGm[this->dxOffsets.COffset], false);
>>>>>>> ac1a6b337 (gru_grad: implement GRU backward operator, vector phase correct, matmul transpose broken)
    }

    // 注意: dwMM 输出为 gate-major [3H(rows), I+H(cols)]; 输出存储为 feature-major (I,3H)/(H,3H),
    //       二者互为转置。此处用 element GetValue/SetValue 转置(验证用, 小 shape OK);
    //       大 shape 请换 AscendC::Transpose 或 DataCopy(transpose) 算子。

    // DumpTensor: dump 关键中间量与 gru.py 比对 (单核 dump 避免重复; desc 为标识)
    __aicore__ inline void DumpKeyTensors() {
        if (GetBlockIdx() != 0) {
            return;
        }
        const int64_t B = this->tiling->batch;
        const int64_t H = this->tiling->hiddenSize;
        const int64_t I = this->tiling->inputSize;
        const int64_t T = this->tiling->timeStep;

        DumpTensor(this->workGm.dGiGm[(T - 1) * B * H * GRU_GATE_SIZE], 1,
                   static_cast<uint32_t>(B * H * GRU_GATE_SIZE));                 // d_gi 末步
        DumpTensor(this->workGm.dGhGm, 2,
                   static_cast<uint32_t>(B * H * GRU_GATE_SIZE));                 // d_gh
        DumpTensor(this->workGm.xWsGm[(T - 1) * B * (I + H)], 3,
                   static_cast<uint32_t>(B * (I + H)));                           // [x|h] 末步
        DumpTensor(this->workGm.dhPrevWsGm, 4,
                   static_cast<uint32_t>(B * H));                                 // grad_h_prev
                DumpTensor(this->outputGm.dhPrevGm, 6,
                   static_cast<uint32_t>(B * H));                                 // dh_prev 输出
        DumpTensor(this->outputGm.dxGm, 7,
                   static_cast<uint32_t>(T * B * I));                            // dx 输出
        DumpTensor(this->outputGm.dwInputGm, 8,
                   static_cast<uint32_t>(I * H * GRU_GATE_SIZE));                // dw_input 输出
        DumpTensor(this->outputGm.dwHiddenGm, 9,
                   static_cast<uint32_t>(H * H * GRU_GATE_SIZE));                // dw_hidden 输出
    }
};

#endif  // _GRU_GRAD_KERNEL_H_
