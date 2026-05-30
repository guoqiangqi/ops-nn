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

// isVecND2Nz=true: VEC做ND→NZ, cube读NZ不需padding; enUnitFlag=true: 结果写回GM
constexpr MatmulConfig MM_CFG_ND2NZ{false, false, true, 0, 0, 0, false, false, false, false, false, 0, 0, 0, 0, 0, 0, 0, true};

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

#define PRINT_VAR(x) AscendC::printf(#x " = %d\n", x)
#define DUMP(x) AscendC::DumpTensor(x, __LINE__, 128);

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
        AscendC::printf("GetBlockNum() is %d \n", GetBlockNum());
        for (int64_t tIdx = this->tiling->timeStep - 1; tIdx >= 0; tIdx--) {
            SyncAll();
            this->ProcessVector(tIdx);
            SyncAll();
            AscendC::printf("ProcessVector \n");
            this->ProcessDgateMM(tIdx);
            SyncAll();
            AscendC::printf("ProcessDgateMM \n");
            this->AccumulateDhPrev();
            SyncAll();
            AscendC::printf("AccumulateDhPrev \n");
        }
        SyncAll();
        this->StoreDhPrev();
        SyncAll();
        AscendC::printf("StoreDhPrev \n");
        // ===== Weight matmuls (一次性) =====
        this->ProcessDwIhMM();
        SyncAll();
        AscendC::printf("ProcessDwIhMM \n");
        this->ProcessDwHhMM();
        SyncAll();
        AscendC::printf("ProcessDwHhMM \n");
        this->ProcessDxMM();
        SyncAll();
        AscendC::printf("ProcessDxMM \n");

        // ===== Bias reduce =====
        int64_t TB = this->tiling->timeStep * this->tiling->batch;
        int64_t cols = this->tiling->hiddenSize * GRU_GATE_SIZE;
        this->ProcessBiasReduce(this->workGm.dGiGm, this->outputGm.dbInputGm, TB, cols);
        SyncAll();
        this->ProcessBiasReduce(this->workGm.dGhGm, this->outputGm.dbHiddenGm, TB, cols);
        AscendC::printf("end \n");
    }

    TPipe pipe;

    // ====== matmul 对象声明 ======
    // 模板参数顺序: AType, BType, CType, BiasType (位置/格式/dtype)
    // C 恒为 float (与前向一致), matmul 不带 bias(bias 梯度走 reduce)
    matmul::Matmul<matmul::MatmulType<TPosition::GM, CubeFormat::ND, DTYPE>,
                   matmul::MatmulType<TPosition::GM, CubeFormat::ND, DTYPE>,
                   matmul::MatmulType<TPosition::GM, CubeFormat::ND, float>,
                   matmul::MatmulType<TPosition::GM, CubeFormat::ND, DTYPE>> dgateMM;

    matmul::Matmul<matmul::MatmulType<TPosition::GM, CubeFormat::ND, DTYPE>,
                   matmul::MatmulType<TPosition::GM, CubeFormat::ND, DTYPE>,
                   matmul::MatmulType<TPosition::GM, CubeFormat::ND, float>,
                   matmul::MatmulType<TPosition::GM, CubeFormat::ND, DTYPE>, MM_CFG_ND2NZ> dwIhMM;

    matmul::Matmul<matmul::MatmulType<TPosition::GM, CubeFormat::ND, DTYPE>,
                   matmul::MatmulType<TPosition::GM, CubeFormat::ND, DTYPE>,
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
        AscendC::printf("this->dwHhOffsets.AOffset is %d\n", this->dwHhOffsets.AOffset);
        AscendC::printf("this->dwHhOffsets.BOffset is %d\n", this->dwHhOffsets.BOffset);
        AscendC::printf("this->dwHhOffsets.COffset is %d\n", this->dwHhOffsets.COffset);
        this->dwHhMM.SetTensorA(this->workGm.dGhGm[this->dwHhOffsets.AOffset], true);
        this->dwHhMM.SetTensorB(this->workGm.hPrevWsGm[this->dwHhOffsets.BOffset], false);
        this->ApplyTail(this->dwHhMM, this->dwHhMMTiling, this->dwHhTail);
        this->dwHhMM.IterateAll(this->outputGm.dwHiddenGm[this->dwHhOffsets.COffset], false);
        if (GetBlockIdx() == 0) {
            int64_t H = this->tiling->hiddenSize;
            DumpTensor(this->outputGm.dwHiddenGm, 822, H * H * GRU_GATE_SIZE);
        }
    }

    // MM3: dx = d_gi × w_input^T  [T*B,3H]×[3H,I]=[T*B,I]  -> 直接写回 dx 输出
    matmul::Matmul<matmul::MatmulType<TPosition::GM, CubeFormat::ND, DTYPE>,
                   matmul::MatmulType<TPosition::GM, CubeFormat::ND, DTYPE>,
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
        GlobalTensor<DTYPE> dbInputGm;
        GlobalTensor<DTYPE> dbHiddenGm;
    };
    struct WorkGm {
        __aicore__ inline WorkGm() = default;
        GlobalTensor<float> dGhGm;      // [TB,aligned3H]  dgateMM A, dwHhMM B, db_hh src
        GlobalTensor<float> dGiGm;      // [TB,aligned3H]  dwIhMM B, dxMM A, db_ih src
        GlobalTensor<float> hPrevWsGm;  // [TB,alignedH]   h_prev for dwHhMM B
        GlobalTensor<float> xRevWsGm;   // [TB,alignedI]   x in [t2,t1,t0] order for dwIhMM B
        GlobalTensor<float> dhPrevWsGm; // [B,H]           dgateMM C
        GlobalTensor<float> dhFromHGm;  // [TB,H]          dh_prev_from_h per-step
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
    int64_t vecBTile_{0};
    int64_t vecHTile_{0};

    __aicore__ inline int64_t Ceil(int64_t x, int64_t y) {
        return (y == 0) ? x : (x + y - 1) / y;
    }

    // 计算各核在 M/N 方向的分块偏移与尾块(沿用 gru 前向 CalcGMOffset)
    __aicore__ inline void CalcGMOffset(TCubeTiling& param, GRnnOffsets& off,
                                        GRnnTail& t, int64_t kSize) {
        t.mCoreLoop = static_cast<int32_t>(this->Ceil(param.M, param.singleCoreM));
        t.nCoreLoop = static_cast<int32_t>(this->Ceil(param.N, param.singleCoreN));

        // K-split cores: compute M/N index from blockIdx
        int64_t blockIdx = GetBlockIdx();
        t.mCoreIndx = (t.mCoreLoop <= 1) ? 0 : (blockIdx / t.nCoreLoop);
        t.nCoreIndx = (t.nCoreLoop <= 1) ? 0 : (blockIdx % t.nCoreLoop);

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

        // matmul分块偏移: kSize用aligned stride (非transposed) 或 1 (transposed)
        int64_t aligned3H = ((H * GRU_GATE_SIZE + 15) / 16) * 16;
        int64_t alignedH  = ((H + 15) / 16) * 16;
        int64_t alignedI  = ((I + 15) / 16) * 16;
        this->CalcGMOffset(this->dgateMMTiling, this->dgateOffsets, this->dgateTail, aligned3H);
        this->CalcGMOffset(this->dwIhMMTiling, this->dwIhOffsets, this->dwIhTail, 1);     // A transposed
        this->CalcGMOffset(this->dwHhMMTiling, this->dwHhOffsets, this->dwHhTail, 1);     // A transposed
        this->CalcGMOffset(this->dxMMTiling, this->dxOffsets, this->dxTail, aligned3H);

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
        this->outputGm.dbInputGm.SetGlobalBuffer(reinterpret_cast<__gm__ DTYPE*>(db_input), I * H * GRU_GATE_SIZE);
        this->outputGm.dbHiddenGm.SetGlobalBuffer(reinterpret_cast<__gm__ DTYPE*>(db_hidden), H * H * GRU_GATE_SIZE);
        (void)batch_sizes;

        // workspace 分区: 使用cube对齐stride, padding自然为0
        //   R1 dghAll [TB,aligned3H] -> dGhGm
        //   R2 dGiAll [TB,aligned3H] -> dGiGm
        //   R3 hPrevAll [TB,alignedH] -> hPrevWsGm
        //   R4 xRev    [TB,alignedI]   -> xRevWsGm
        //   R5 dhp     [B,H]           -> dhPrevWsGm
        //   R6 dhFromH [TB,H]          -> dhFromHGm
        auto ws = reinterpret_cast<__gm__ float*>(workspace);
        int64_t off = 0;
        int64_t TB = T * B;
        this->workGm.dGhGm.SetGlobalBuffer(ws + off, TB * aligned3H);                off += TB * aligned3H;          // R1
        this->workGm.dGiGm.SetGlobalBuffer(ws + off, TB * aligned3H);                off += TB * aligned3H;          // R2
        this->workGm.hPrevWsGm.SetGlobalBuffer(ws + off, TB * alignedH);             off += TB * alignedH;           // R3
        this->workGm.xRevWsGm.SetGlobalBuffer(ws + off, TB * alignedI);              off += TB * alignedI;           // R4
        this->workGm.dhPrevWsGm.SetGlobalBuffer(ws + off, B * H);                                                 // R5
        this->workGm.dhFromHGm.SetGlobalBuffer(ws + off, TB * H);                                                 // R6 [TB,H]
    }

    // MM1: grad_h_prev = d_gh × w_hh  [B,3H]×[3H,H]=[B,H]
    __aicore__ inline void ProcessDgateMM(int64_t tIdx) {
        (void)tIdx;  // 预留给 vector 阶段(本步 d_gh/d_gi 计算用)
        if (GetBlockIdx() >= GetBlockNum()) {
            return;
        }

        // A = d_gh [B,3H] at time step tIdx in dGhGm [TB,3H] (workspace in [t2,t1,t0] order)
        int64_t revT = this->tiling->timeStep - 1 - tIdx;
        int64_t tAOff = revT * this->tiling->batch * this->tiling->hiddenSize * GRU_GATE_SIZE;
        PRINT_VAR(tAOff + this->dgateOffsets.AOffset);
        PRINT_VAR(this->dgateOffsets.BOffset);
        PRINT_VAR(this->dgateOffsets.COffset);
        DUMP(this->workGm.dGhGm[tAOff + this->dgateOffsets.AOffset]);
        DUMP(this->inputGm.wHiddenGm[this->dgateOffsets.BOffset]);
        this->dgateMM.SetTensorA(this->workGm.dGhGm[tAOff + this->dgateOffsets.AOffset], false);
        this->dgateMM.SetTensorB(this->inputGm.wHiddenGm[this->dgateOffsets.BOffset], false);
        this->ApplyTail(this->dgateMM, this->dgateMMTiling, this->dgateTail);

        // C = 逐步 grad_h_prev [B,H] -> workspace R5
        DUMP(this->workGm.dhPrevWsGm[this->dgateOffsets.COffset]);
        this->dgateMM.IterateAll(this->workGm.dhPrevWsGm[this->dgateOffsets.COffset], false);
        DUMP(this->workGm.dhPrevWsGm[this->dgateOffsets.COffset]);
    }

    // MM2a: dw_ih = d_gi^T @ x  [3H,TB]×[TB,I]=[3H,I]
    // dGiGm/xRevWsGm 已在cube对齐stride上, 直接使用
    __aicore__ inline void ProcessDwIhMM() {
        if (GetBlockIdx() >= this->dwIhMMTiling.usedCoreNum) { return; }
        int64_t curSingleM = (this->dwIhTail.mCoreIndx == this->dwIhTail.notTailMCoreCount)
                           ? this->dwIhTail.tailSingleCoreM : this->dwIhMMTiling.singleCoreM;
        int64_t curSingleN = (this->dwIhTail.nCoreIndx == this->dwIhTail.notTailNCoreCount)
                           ? this->dwIhTail.tailSingleCoreN : this->dwIhMMTiling.singleCoreN;
        // SetOrgShape用aligned dim匹配workspace stride; SetTail用logical dim(3H,I)限制输出
        int64_t logicalM = this->tiling->hiddenSize * GRU_GATE_SIZE;  // 3H
        int64_t logicalN = this->tiling->inputSize;                    // I
        this->dwIhMM.SetOrgShape(this->dwIhMMTiling.M, this->dwIhMMTiling.N, this->dwIhMMTiling.Ka);
        this->dwIhMM.SetSingleShape(curSingleM, curSingleN, this->dwIhMMTiling.Ka);
        this->dwIhMM.SetTensorA(this->workGm.dGiGm[this->dwIhOffsets.AOffset], true);
        this->dwIhMM.SetTensorB(this->workGm.xRevWsGm[this->dwIhOffsets.BOffset], false);
        this->dwIhMM.SetTail(logicalM, logicalN);
        this->dwIhMM.IterateAll(this->outputGm.dwInputGm[this->dwIhOffsets.COffset], false);
        if (GetBlockIdx() == 0) {
            DumpTensor(this->outputGm.dwInputGm, 922, this->tiling->hiddenSize * this->tiling->hiddenSize * GRU_GATE_SIZE);
        }
    }

    // ====== vector phase ======

    // UB buffer 初始化 — host 预计算 B_tile/D_tile 确保 vec + matmul 不溢出
    __aicore__ inline void InitVectorBuf() {
        this->vecBTile_ = this->tiling->singleCoreM;   // host B_tile
        this->vecHTile_ = this->tiling->singleCoreN;   // host D_tile
        int64_t blkAligned = this->vecBTile_ * this->vecHTile_;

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
        AscendC::printf("CopyInRow : gmOffset is %d, ubOffset is %d, rows is %d, length is %d, gmStride is %d \n", gmOffset, ubOffset, rows, length, gmStride);
        DataCopyExtParams cp(static_cast<uint16_t>(rows),
            static_cast<uint32_t>(length * sizeof(T)),
            static_cast<uint32_t>(gmStride * sizeof(T)),  // srcStride: gap from end to next start (bytes)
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
        // srcStride: gap between UB rows in bytes. UB rows at 0, ubRowStride, 2*ubRowStride (elements).
        // gap = (ubRowStride - length) * sizeof(T), but never exceed next 32B boundary.
        // DataCopyPad srcStride unit: 32B blocks. If gap < 32B, srcStride=0 (single 32B block per row).
        AscendC::printf("CopyOutRow : gmOffset is %d, ubOffset is %d, rows is %d, length is %d, gmStride is %d \n", gmOffset, ubOffset, rows, length, gmStride);
        int64_t ubGapBytes = (ubRowStride - length) * static_cast<int64_t>(sizeof(T));
        DataCopyExtParams cp(static_cast<uint16_t>(rows),
            static_cast<uint32_t>(length * sizeof(T)),
            static_cast<uint32_t>(0),  // srcStride=0: UB is 32B-block aligned, consecutive blocks
            static_cast<uint32_t>(gmStride * sizeof(T)),  // dstStride: gap from end to next start (bytes)
            static_cast<uint32_t>(ubOffset * sizeof(T)));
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
        const int64_t B = this->tiling->batch, H = this->tiling->hiddenSize;
        const int64_t I = this->tiling->inputSize, T = this->tiling->timeStep;
        const int64_t bTile = this->vecBTile_, hTile = this->vecHTile_;
        const int64_t revT = T - 1 - tIdx;
        const int64_t gm3H = H * GRU_GATE_SIZE;           // 3H (logical gate row)
        const int64_t gm3H_aligned = ((H * GRU_GATE_SIZE + 15) / 16) * 16;  // cube-aligned
        const int64_t H_aligned = ((H + 15) / 16) * 16;
        const int64_t I_aligned_cube = ((I + 15) / 16) * 16;               // cube-aligned
        const int64_t I_aligned = ((I + 7) / 8) * 8;                       // 32B-aligned for copy
        // ===== B 分核: 计算本核 baseOffset 和 mCnt =====
        // 前 formerCoreNum 个核多处理一个 B (当 B % blockDim != 0 时)
        int64_t blockIdx = GetBlockIdx();
        int64_t blockDim = GetBlockNum();
        int64_t B_per_core = (B + blockDim - 1) / blockDim;
        int64_t formerCoreNum = this->tiling->formerCoreNum;
        int64_t baseOffset;
        int64_t mCnt;

        if (formerCoreNum == 0) {
            // B 恰好整除: 每个核 B_per_core 个
            mCnt = B_per_core;
            baseOffset = blockIdx * B_per_core;
        } else if (blockIdx < formerCoreNum) {
            // 前 formerCoreNum 个核多处理一个 B
            mCnt = B_per_core;
            baseOffset = blockIdx * B_per_core;
        } else {
            // 剩余核少处理一个 B
            mCnt = B_per_core - 1;
            baseOffset = formerCoreNum * B_per_core + (blockIdx - formerCoreNum) * (B_per_core - 1);
        }

        if (mCnt <= 0) return;

        // ===== B/H tile 切分: 在 baseOffset 基础上进一步分块 =====
        int64_t bTiles = (mCnt + bTile - 1) / bTile;
        int64_t hTiles = (H + hTile - 1) / hTile;
        // gmGateStride per h-tile: gap from end of one row's gate to start of next row's same gate
        // = full_row_stride(3H) - copy_length(hLen), varies per h-tile

        for (int64_t bT = 0; bT < bTiles; bT++) {
            int64_t bOff = bT * bTile;
            int64_t bRows = bTile;
            if (bT == bTiles - 1) bRows = mCnt - bOff;

            for (int64_t hT = 0; hT < hTiles; hT++) {
                int64_t hOff = hT * hTile;
                int64_t hLen = hTile;
                if (hT == hTiles - 1) hLen = H - hOff;
                int64_t hAligned = ((hLen + 7) / 8) * 8;   // 32B aligned UB stride
                int64_t blkAligned = bRows * hAligned;      // VEC size including padding
                int64_t ghOff   = tIdx * B * H + (baseOffset + bOff) * H + hOff;
                int64_t gmOffGi = revT * B * gm3H_aligned + (baseOffset + bOff) * gm3H_aligned + hOff;
                // gap: end of row[i] gate to start of row[i+1] same gate = aligned3H - hLen (elements)
                int64_t gmGateStride = gm3H_aligned - hLen;

                // ---- grad_h_t = dy[t] + dh_next ----
                CopyInRow(this->inputGm.dyGm, this->ubGradH, ghOff, 0, bRows, hLen, hAligned, 0);

                if (tIdx == T - 1)
                    CopyInRow(this->inputGm.dhGm, this->ubTmp, (baseOffset + bOff) * H + hOff, 0, bRows, hLen, hAligned, 0);
                else
                    CopyInRow(this->workGm.dhPrevWsGm, this->ubTmp, (baseOffset + bOff) * H + hOff, 0, bRows, hLen, hAligned, 0);
                PipeBarrier<PIPE_ALL>();
                DUMP(ubGradH);
                DUMP(ubTmp);
                Add(this->ubGradH, this->ubGradH, this->ubTmp, blkAligned);

                // ---- load gates + h_prev ----
                CopyInRow(this->inputGm.updateGateGm, this->ubUpdate, ghOff, 0, bRows, hLen, hAligned, 0);
                CopyInRow(this->inputGm.newGateGm,    this->ubNew,    ghOff, 0, bRows, hLen, hAligned, 0);
                CopyInRow(this->inputGm.resetGateGm,  this->ubReset,  ghOff, 0, bRows, hLen, hAligned, 0);
                CopyInRow(this->inputGm.hNGm,         this->ubHN,     ghOff, 0, bRows, hLen, hAligned, 0);
                if (tIdx == 0)
                    CopyInRow(this->inputGm.initHGm, this->ubHPrev, (baseOffset + bOff) * H + hOff, 0, bRows, hLen, hAligned, 0);
                else
                    CopyInRow(this->inputGm.outputHGm, this->ubHPrev, (tIdx - 1) * B * H + (baseOffset + bOff) * H + hOff, 0, bRows, hLen, hAligned, 0);

                DUMP(ubGradH);
                DUMP(ubTmp);
                DUMP(ubUpdate);
                DUMP(ubNew);
                DUMP(ubReset);
                DUMP(ubHN);
                PipeBarrier<PIPE_ALL>();
                Duplicate(this->ubGate, 1.0f, blkAligned);

                // ==== 1) d_i_new ====
                Sub(this->ubTmp,  this->ubGate, this->ubUpdate, blkAligned);
                Mul(this->ubTmp2, this->ubGradH, this->ubTmp,  blkAligned);
                Mul(this->ubTmp,  this->ubNew,   this->ubNew,   blkAligned);
                Sub(this->ubTmp,  this->ubGate,  this->ubTmp,   blkAligned);
                Mul(this->ubDHPrevFromH, this->ubTmp2, this->ubTmp, blkAligned);
                PipeBarrier<PIPE_ALL>();
                DUMP(ubDHPrevFromH);
                CopyOutRow(this->workGm.dGiGm, this->ubDHPrevFromH, gmOffGi + 2 * H, 0, bRows, hLen, gmGateStride, hAligned);

                // ==== 2) d_reset ====
                Mul(this->ubTmp,  this->ubDHPrevFromH, this->ubHN,    blkAligned);
                Mul(this->ubTmp2, this->ubTmp,  this->ubReset, blkAligned);
                Sub(this->ubTmp,  this->ubGate, this->ubReset, blkAligned);
                Mul(this->ubTmp3, this->ubTmp2, this->ubTmp,   blkAligned);
                PipeBarrier<PIPE_ALL>();
                DUMP(ubTmp3);
                CopyOutRow(this->workGm.dGiGm, this->ubTmp3, gmOffGi, 0, bRows, hLen, gmGateStride, hAligned);
                CopyOutRow(this->workGm.dGhGm, this->ubTmp3, gmOffGi, 0, bRows, hLen, gmGateStride, hAligned);
                if (GetBlockIdx() == 0 && bT == 0 && hT == 0) { AscendC::printf("gh=%f dr=%f\n", this->ubGradH.GetValue(0), this->ubTmp3.GetValue(0)); }

                // ==== 3) d_update ====
                // NOTE: PipeBarrier<PIPE_ALL>() ensures MTE3 from step2 CopyOutRow(ubTmp3)
                // completes before VEC Mul(ubTmp3) below overwrites it
                PipeBarrier<PIPE_ALL>();
                Sub(this->ubTmp,  this->ubHPrev, this->ubNew,    blkAligned);
                Mul(this->ubTmp2, this->ubGradH, this->ubTmp,    blkAligned);
                Mul(this->ubTmp,  this->ubTmp2, this->ubUpdate,  blkAligned);
                Sub(this->ubTmp2, this->ubGate,  this->ubUpdate, blkAligned);
                Mul(this->ubTmp3, this->ubTmp,   this->ubTmp2,   blkAligned);
                PipeBarrier<PIPE_ALL>();
                DUMP(ubTmp3);
                CopyOutRow(this->workGm.dGiGm, this->ubTmp3, gmOffGi + H, 0, bRows, hLen, gmGateStride, hAligned);
                CopyOutRow(this->workGm.dGhGm, this->ubTmp3, gmOffGi + H, 0, bRows, hLen, gmGateStride, hAligned);

                // ==== 4) drh = d_i_new * r ====
                // NOTE: PipeBarrier<PIPE_ALL>() ensures MTE3 from step3 CopyOutRow(ubTmp3)
                // completes before VEC Mul(ubTmp) below potentially reuses the pipeline
                PipeBarrier<PIPE_ALL>();
                // NOTE: use ubTmp NOT ubTmp3 to avoid data hazard with step3 CopyOutRow
                // (step3 MTE3 still reading ubTmp3 for d_update when this Mul would overwrite it)
                Mul(this->ubTmp, this->ubDHPrevFromH, this->ubReset, blkAligned);
                PipeBarrier<PIPE_ALL>();
                DUMP(ubTmp);
                CopyOutRow(this->workGm.dGhGm, this->ubTmp, gmOffGi + 2 * H, 0, bRows, hLen, gmGateStride, hAligned);

                // ==== dh_prev_from_h → dhFromHGm (GM，供 AccumulateDhPrev 读取) ====

                Mul(this->ubDHPrevFromH, this->ubGradH, this->ubUpdate, blkAligned);
                PipeBarrier<PIPE_ALL>();
                DUMP(ubDHPrevFromH);
                CopyOutRow(this->workGm.dhFromHGm, this->ubDHPrevFromH, (baseOffset + bOff) * H + hOff, 0, bRows, hLen, H, hAligned);
                DUMP(this->workGm.dhFromHGm);
                PipeBarrier<PIPE_MTE3>();
            } // hT

            // ---- h_prev → hPrevWsGm (H分块) ----
            for (int64_t hT = 0; hT < hTiles; hT++) {
                int64_t hOff = hT * hTile, hLen = hTile;
                if (hT == hTiles - 1) hLen = H - hOff;
                int64_t hAligned = ((hLen + 7) / 8) * 8;
                Duplicate(this->ubTmp2, 0.0f, bRows * hAligned);
                PipeBarrier<PIPE_V>();
                if (tIdx == 0)
                    CopyInRow(this->inputGm.initHGm, this->ubTmp2, (baseOffset + bOff) * H + hOff, 0, bRows, hLen, hAligned, 0);
                else
                    CopyInRow(this->inputGm.outputHGm, this->ubTmp2, (tIdx - 1) * B * H + (baseOffset + bOff) * H + hOff, 0, bRows, hLen, hAligned, 0);
                PipeBarrier<PIPE_MTE2>();
                CopyOutRow(this->workGm.hPrevWsGm, this->ubTmp2, (revT * B + baseOffset + bOff) * H_aligned + hOff, 0, bRows, hLen, 0, hAligned);
                PipeBarrier<PIPE_MTE3>();
            }

            // ---- x[t] → xRevWsGm (I分块) ----
            for (int64_t iOff = 0; iOff < I; iOff += I_aligned) {
                int64_t iLen = (I - iOff < I_aligned) ? (I - iOff) : I_aligned;
                Duplicate(this->ubTmp2, 0.0f, bRows * iLen);
                PipeBarrier<PIPE_V>();
                CopyInRow(this->inputGm.xGm, this->ubTmp2, tIdx * B * I + (baseOffset + bOff) * I + iOff, 0, bRows, iLen, iLen, 0);
                PipeBarrier<PIPE_MTE2>();
                CopyOutRow(this->workGm.xRevWsGm, this->ubTmp2, (revT * B + baseOffset + bOff) * I_aligned_cube + iOff, 0, bRows, iLen, 0, iLen);
                PipeBarrier<PIPE_MTE3>();
            }
        } // bT
    }

    // grad_h_prev = dgateMM_result + dh_prev_from_h (gru.py:42)
    __aicore__ inline void AccumulateDhPrev() {
        const int64_t B = this->tiling->batch;
        const int64_t H = this->tiling->hiddenSize;
        const int64_t bTile = this->vecBTile_, hTile = this->vecHTile_;

        // ===== B 分核: 与 ProcessVector 一致 =====
        int64_t blockIdx = GetBlockIdx();
        int64_t blockDim = GetBlockNum();
        int64_t B_per_core = (B + blockDim - 1) / blockDim;
        int64_t formerCoreNum = this->tiling->formerCoreNum;
        int64_t baseOffset;
        int64_t mCnt;

        if (formerCoreNum == 0) {
            mCnt = B_per_core;
            baseOffset = blockIdx * B_per_core;
        } else if (blockIdx < formerCoreNum) {
            mCnt = B_per_core;
            baseOffset = blockIdx * B_per_core;
        } else {
            mCnt = B_per_core - 1;
            baseOffset = formerCoreNum * B_per_core + (blockIdx - formerCoreNum) * (B_per_core - 1);
        }

        if (mCnt <= 0) return;

        // ===== B/H tile 切分 =====
        int64_t bTiles = (mCnt + bTile - 1) / bTile;
        int64_t hTiles = (H + hTile - 1) / hTile;
        for (int64_t bT = 0; bT < bTiles; bT++) {
            int64_t bOff = bT * bTile, bRows = bTile;
            if (bT == bTiles - 1) bRows = mCnt - bOff;
            for (int64_t hT = 0; hT < hTiles; hT++) {
                int64_t hOff = hT * hTile, hLen = hTile;
                if (hT == hTiles - 1) hLen = H - hOff;
                int64_t hAligned = ((hLen + 7) / 8) * 8;
                CopyInRow(this->workGm.dhPrevWsGm, this->ubTmp, (baseOffset + bOff) * H + hOff, 0, bRows, hLen, hAligned, 0);
                CopyInRow(this->workGm.dhFromHGm,  this->ubTmp2,(baseOffset + bOff) * H + hOff, 0, bRows, hLen, hAligned, 0);
                PipeBarrier<PIPE_ALL>();
                Add(this->ubTmp3, this->ubTmp, this->ubTmp2, bRows * hAligned);
                PipeBarrier<PIPE_ALL>();
                DUMP(this->workGm.dhFromHGm);
                DUMP(ubTmp);
                DUMP(ubTmp2);
                DUMP(ubTmp3);
                CopyOutRow(this->workGm.dhPrevWsGm, this->ubTmp3, (baseOffset + bOff) * H + hOff, 0, bRows, hLen, 0, hAligned);
                PipeBarrier<PIPE_MTE3>();
            }
        }
    }

    // t=0 的 grad_h_prev 写回输出 dh_prev
    __aicore__ inline void StoreDhPrev() {
        const int64_t B = this->tiling->batch;
        const int64_t H = this->tiling->hiddenSize;
        const int64_t bTile = this->vecBTile_, hTile = this->vecHTile_;

        // ===== B 分核: 与 ProcessVector 一致 =====
        int64_t blockIdx = GetBlockIdx();
        int64_t blockDim = GetBlockNum();
        int64_t B_per_core = (B + blockDim - 1) / blockDim;
        int64_t formerCoreNum = this->tiling->formerCoreNum;
        int64_t baseOffset;
        int64_t mCnt;

        if (formerCoreNum == 0) {
            mCnt = B_per_core;
            baseOffset = blockIdx * B_per_core;
        } else if (blockIdx < formerCoreNum) {
            mCnt = B_per_core;
            baseOffset = blockIdx * B_per_core;
        } else {
            mCnt = B_per_core - 1;
            baseOffset = formerCoreNum * B_per_core + (blockIdx - formerCoreNum) * (B_per_core - 1);
        }

        PRINT_VAR(formerCoreNum);
        PRINT_VAR(mCnt);
        if (mCnt <= 0) return;

        // ===== B/H tile 切分 =====
        int64_t bTiles = (mCnt + bTile - 1) / bTile;
        int64_t hTiles = (H + hTile - 1) / hTile;
        for (int64_t bT = 0; bT < bTiles; bT++) {
            int64_t bOff = bT * bTile, bRows = bTile;
            if (bT == bTiles - 1) bRows = mCnt - bOff;
            for (int64_t hT = 0; hT < hTiles; hT++) {
                int64_t hOff = hT * hTile, hLen = hTile;
                if (hT == hTiles - 1) hLen = H - hOff;
                int64_t hAligned = ((hLen + 7) / 8) * 8;
                CopyInRow(this->workGm.dhPrevWsGm, this->ubTmp, (baseOffset + bOff) * H + hOff, 0, bRows, hLen, hAligned, 0);
                
                PipeBarrier<PIPE_ALL>();
                // AscendC::DumpTensor(this->ubTmp, __LINE__, 128);
                CopyOutRow(this->outputGm.dhPrevGm, this->ubTmp, (baseOffset + bOff) * H + hOff, 0, bRows, hLen, 0, hAligned);
                // AscendC::DumpTensor(this->outputGm.dhPrevGm[(baseOffset + bOff) * H + hOff], __LINE__, 128);
                PipeBarrier<PIPE_MTE3>();
            }
        }
    }


    // MM3: dx = d_gi @ w_ih^T  [TB,3H]×[3H,I]=[TB,I]
    __aicore__ inline void ProcessDxMM() {
        if (GetBlockIdx() == 0) {
            int64_t TB = this->tiling->timeStep * this->tiling->batch;
            int64_t I = this->tiling->inputSize;
            int64_t cols = this->tiling->hiddenSize * GRU_GATE_SIZE;
            DumpTensor(this->workGm.dGiGm, 830, TB * cols);
            DumpTensor(this->inputGm.wInputGm, 831, I * cols);
        }
        AscendC::printf("this->dxOffsets.AOffset is %d\n", this->dxOffsets.AOffset);
        AscendC::printf("this->dxOffsets.BOffset is %d\n", this->dxOffsets.BOffset);
        AscendC::printf("this->dxOffsets.COffset is %d\n", this->dxOffsets.COffset);
        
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