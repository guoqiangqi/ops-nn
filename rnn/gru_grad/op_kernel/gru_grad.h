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
        for (int64_t tIdx = this->tiling->timeStep - 1; tIdx >= 0; tIdx--) {
            SyncAll();
            this->ProcessVector(tIdx);
            SyncAll();
            this->ProcessDgateMM(tIdx);
            SyncAll();
            this->AccumulateDhPrev();
        }
        SyncAll();
        this->StoreDhPrev();
        SyncAll();
        this->ProcessDwIhMM();
        SyncAll();
        this->ProcessDwHhMM();
        SyncAll();
        this->ProcessDxMM();
        SyncAll();
        int64_t TB = this->tiling->timeStep * this->tiling->batch;
        int64_t cols = this->tiling->hiddenSize * GRU_GATE_SIZE;
        this->ProcessBiasReduce(this->workGm.dGiGm, this->outputGm.dbInputGm, TB, cols);
        SyncAll();
        this->ProcessBiasReduce(this->workGm.dGhGm, this->outputGm.dbHiddenGm, TB, cols);
    }

    TPipe pipe;

    // ====== matmul 对象声明 ======
    // 模板参数顺序: AType, BType, CType, BiasType (位置/格式/dtype)
    // C 恒为 float (与前向一致), matmul 不带 bias(bias 梯度走 reduce)
    matmul::Matmul<matmul::MatmulType<TPosition::GM, CubeFormat::ND, float>,
                   matmul::MatmulType<TPosition::GM, CubeFormat::ND, DTYPE, true>,
                   matmul::MatmulType<TPosition::GM, CubeFormat::ND, float>,
                   matmul::MatmulType<TPosition::GM, CubeFormat::ND, DTYPE>> dgateMM;

    matmul::Matmul<matmul::MatmulType<TPosition::GM, CubeFormat::ND, float, true>,
                   matmul::MatmulType<TPosition::GM, CubeFormat::ND, float>,
                   matmul::MatmulType<TPosition::GM, CubeFormat::ND, float>,
                   matmul::MatmulType<TPosition::GM, CubeFormat::ND, DTYPE>> dwIhMM;

    matmul::Matmul<matmul::MatmulType<TPosition::GM, CubeFormat::ND, float, true>,
                   matmul::MatmulType<TPosition::GM, CubeFormat::ND, float>,
                   matmul::MatmulType<TPosition::GM, CubeFormat::ND, float>,
                   matmul::MatmulType<TPosition::GM, CubeFormat::ND, DTYPE>> dwHhMM;



    // MM3: dx = d_gi × w_input^T  [T*B,3H]×[3H,I]=[T*B,I]  -> 直接写回 dx 输出
    matmul::Matmul<matmul::MatmulType<TPosition::GM, CubeFormat::ND, float>,
                   matmul::MatmulType<TPosition::GM, CubeFormat::ND, DTYPE, true>,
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
        GlobalTensor<float> dxGm;
        GlobalTensor<float> dhPrevGm;
        GlobalTensor<float> dwInputGm;
        GlobalTensor<float> dwHiddenGm;
        GlobalTensor<float> dbInputGm;
        GlobalTensor<float> dbHiddenGm;
    };
    struct WorkGm {
        __aicore__ inline WorkGm() = default;
        GlobalTensor<float> dGhGm;      // [TB,3H]    dgateMM A (per step), dwHhMM B, db_hh src
        GlobalTensor<float> dGiGm;      // [TB,3H]    dwIhMM B, dxMM A, db_ih src
        GlobalTensor<float> hPrevWsGm;  // [TB,H]     h_prev for dwHhMM B
        GlobalTensor<float> xRevWsGm;   // [TB,I]     x in [t2,t1,t0] order for dwIhMM B
        GlobalTensor<float> dhPrevWsGm; // [B,H]      dgateMM C
        GlobalTensor<float> dhFromHGm;  // [B,H]      dh_prev_from_h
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
// 计算各核在 M/N 方向的分块偏移与尾块(沿用 gru 前向 CalcGMOffset)
__aicore__ inline void CalcGMOffsetForTransA(TCubeTiling& param, GRnnOffsets& off,
                                    GRnnTail& t, int64_t kSize) {
    t.mCoreLoop = static_cast<int32_t>(this->Ceil(param.M, param.singleCoreM));
    t.nCoreLoop = static_cast<int32_t>(this->Ceil(param.N, param.singleCoreN));

    int64_t blockIdx = GetBlockIdx();
    // K-split cores: clamp to valid M/N range
    t.mCoreIndx = (t.mCoreLoop <= 1) ? 0 : (blockIdx / t.nCoreLoop);
    t.nCoreIndx = (t.nCoreLoop <= 1) ? 0 : (blockIdx % t.nCoreLoop);

    t.tailSingleCoreM = param.M - (t.mCoreLoop - 1) * param.singleCoreM;
    t.tailSingleCoreN = param.N - (t.nCoreLoop - 1) * param.singleCoreN;
    t.notTailMCoreCount = t.mCoreLoop - 1;
    t.notTailNCoreCount = t.nCoreLoop - 1;

    off.AOffset = t.mCoreIndx * param.singleCoreM;   // [K,M] 行偏移
    off.BOffset = t.nCoreIndx * param.singleCoreN;   // [K,N] 列偏移
    off.COffset = t.mCoreIndx * param.N * param.singleCoreM + t.nCoreIndx * param.singleCoreN;

    // ==================== 打印调试日志 ====================
    if(param.singleCoreM != 32) {
        return;
    }
    AscendC::printf("===== CalcGMOffset Dump Start =====\n");
    AscendC::printf("blockIdx = %lld\n", blockIdx);
    AscendC::printf("param.M = %lld, param.N = %lld, param.singleCoreM = %lld, param.singleCoreN = %lld\n",
        param.M, param.N, param.singleCoreM, param.singleCoreN);
    AscendC::printf("t.mCoreLoop = %d, t.nCoreLoop = %d\n", t.mCoreLoop, t.nCoreLoop);
    AscendC::printf("t.mCoreIndx = %lld, t.nCoreIndx = %lld\n", t.mCoreIndx, t.nCoreIndx);
    AscendC::printf("t.tailSingleCoreM = %lld, t.tailSingleCoreN = %lld\n", t.tailSingleCoreM, t.tailSingleCoreN);
    AscendC::printf("t.notTailMCoreCount = %lld, t.notTailNCoreCount = %lld\n", t.notTailMCoreCount, t.notTailNCoreCount);
    AscendC::printf("kSize(K轴长度) = %lld\n", kSize);
    AscendC::printf("off.AOffset = %lld (GM A起始偏移)\n", off.AOffset);
    AscendC::printf("off.BOffset = %lld (GM B起始偏移)\n", off.BOffset);
    AscendC::printf("off.COffset = %lld (GM C起始偏移)\n", off.COffset);
    AscendC::printf("===== CalcGMOffset Dump End =====\n\n");
}

    // 计算各核在 M/N 方向的分块偏移与尾块(沿用 gru 前向 CalcGMOffset)
// 计算各核在 M/N 方向的分块偏移与尾块(沿用 gru 前向 CalcGMOffset)
__aicore__ inline void CalcGMOffsetForTransB(TCubeTiling& param, GRnnOffsets& off,
                                    GRnnTail& t, int64_t kSize) {
    t.mCoreLoop = static_cast<int32_t>(this->Ceil(param.M, param.singleCoreM));
    t.nCoreLoop = static_cast<int32_t>(this->Ceil(param.N, param.singleCoreN));

    int64_t blockIdx = GetBlockIdx();
    // K-split cores: clamp to valid M/N range
    t.mCoreIndx = (t.mCoreLoop <= 1) ? 0 : (blockIdx / t.nCoreLoop);
    t.nCoreIndx = (t.nCoreLoop <= 1) ? 0 : (blockIdx % t.nCoreLoop);

    t.tailSingleCoreM = param.M - (t.mCoreLoop - 1) * param.singleCoreM;
    t.tailSingleCoreN = param.N - (t.nCoreLoop - 1) * param.singleCoreN;
    t.notTailMCoreCount = t.mCoreLoop - 1;
    t.notTailNCoreCount = t.nCoreLoop - 1;

    off.AOffset = t.mCoreIndx * param.singleCoreM;   // [M,K] 行偏移
    off.BOffset = t.nCoreIndx * param.singleCoreN * kSize;          // [N, K] 列偏移
    off.COffset = t.mCoreIndx * param.N * param.singleCoreM + t.nCoreIndx * param.singleCoreN;

    // ==================== 打印调试日志 ====================
    if(param.singleCoreM != 32) {
        return;
    }
    AscendC::printf("===== CalcGMOffset Dump Start =====\n");
    AscendC::printf("blockIdx = %lld\n", blockIdx);
    AscendC::printf("param.M = %lld, param.N = %lld, param.singleCoreM = %lld, param.singleCoreN = %lld\n",
        param.M, param.N, param.singleCoreM, param.singleCoreN);
    AscendC::printf("t.mCoreLoop = %d, t.nCoreLoop = %d\n", t.mCoreLoop, t.nCoreLoop);
    AscendC::printf("t.mCoreIndx = %lld, t.nCoreIndx = %lld\n", t.mCoreIndx, t.nCoreIndx);
    AscendC::printf("t.tailSingleCoreM = %lld, t.tailSingleCoreN = %lld\n", t.tailSingleCoreM, t.tailSingleCoreN);
    AscendC::printf("t.notTailMCoreCount = %lld, t.notTailNCoreCount = %lld\n", t.notTailMCoreCount, t.notTailNCoreCount);
    AscendC::printf("kSize(K轴长度) = %lld\n", kSize);
    AscendC::printf("off.AOffset = %lld (GM A起始偏移)\n", off.AOffset);
    AscendC::printf("off.BOffset = %lld (GM B起始偏移)\n", off.BOffset);
    AscendC::printf("off.COffset = %lld (GM C起始偏移)\n", off.COffset);
    AscendC::printf("===== CalcGMOffset Dump End =====\n\n");
}

    // 设置当前核的尾块大小(4 种 M/N 是否为尾的组合)
    __aicore__ inline void ApplyTail(matmul::Matmul<matmul::MatmulType<TPosition::GM, CubeFormat::ND, DTYPE>,
                                                     matmul::MatmulType<TPosition::GM, CubeFormat::ND, DTYPE, true>,
                                                     matmul::MatmulType<TPosition::GM, CubeFormat::ND, float>,
                                                     matmul::MatmulType<TPosition::GM, CubeFormat::ND, DTYPE>>& mm,
                                     TCubeTiling& param, GRnnTail& t) {
        if (t.nCoreIndx == t.notTailNCoreCount && t.mCoreIndx == t.notTailMCoreCount) {
            mm.SetTail(t.tailSingleCoreM, t.tailSingleCoreN);              // M,N 都尾
            PRINT_VAR(t.tailSingleCoreM);
            PRINT_VAR(t.tailSingleCoreN);
        } else if (t.nCoreIndx == t.notTailNCoreCount) {
            mm.SetTail(param.singleCoreM, t.tailSingleCoreN);              // 仅 N 尾
            PRINT_VAR(param.singleCoreM);
            PRINT_VAR(t.tailSingleCoreN);
        } else if (t.mCoreIndx == t.notTailMCoreCount) {
            mm.SetTail(t.tailSingleCoreM, param.singleCoreN);              // 仅 M 尾
            PRINT_VAR(t.tailSingleCoreM);
            PRINT_VAR(param.singleCoreN);
        }
    }

    // 设置当前核的尾块大小(4 种 M/N 是否为尾的组合)
    __aicore__ inline void ApplyTailTrans(matmul::Matmul<matmul::MatmulType<TPosition::GM, CubeFormat::ND, DTYPE, true>,
                                                     matmul::MatmulType<TPosition::GM, CubeFormat::ND, DTYPE>,
                                                     matmul::MatmulType<TPosition::GM, CubeFormat::ND, float>,
                                                     matmul::MatmulType<TPosition::GM, CubeFormat::ND, DTYPE>>& mm,
                                     TCubeTiling& param, GRnnTail& t) {
        if (t.nCoreIndx == t.notTailNCoreCount && t.mCoreIndx == t.notTailMCoreCount) {
            mm.SetTail(t.tailSingleCoreM, t.tailSingleCoreN);              // M,N 都尾
            PRINT_VAR(t.tailSingleCoreM);
            PRINT_VAR(t.tailSingleCoreN);
        } else if (t.nCoreIndx == t.notTailNCoreCount) {
            mm.SetTail(param.singleCoreM, t.tailSingleCoreN);              // 仅 N 尾
            PRINT_VAR(param.singleCoreM);
            PRINT_VAR(t.tailSingleCoreN);
        } else if (t.mCoreIndx == t.notTailMCoreCount) {
            mm.SetTail(t.tailSingleCoreM, param.singleCoreN);              // 仅 M 尾
            PRINT_VAR(t.tailSingleCoreM);
            PRINT_VAR(param.singleCoreN);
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
        this->CalcGMOffsetForTransB(this->dgateMMTiling, this->dgateOffsets, this->dgateTail, H * GRU_GATE_SIZE);
        this->CalcGMOffsetForTransA(this->dwIhMMTiling, this->dwIhOffsets, this->dwIhTail, T * B);  // xRev [TB,I] row stride
        this->CalcGMOffsetForTransA(this->dwHhMMTiling, this->dwHhOffsets, this->dwHhTail, T * B);  // d_gh [TB,3H]
        this->CalcGMOffsetForTransB(this->dxMMTiling, this->dxOffsets, this->dxTail, H * GRU_GATE_SIZE);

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
        this->outputGm.dxGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dx), T * B * I);
        this->outputGm.dhPrevGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dh_prev), B * H);
        this->outputGm.dwInputGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dw_input), I * H * GRU_GATE_SIZE);
        this->outputGm.dwHiddenGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dw_hidden), H * H * GRU_GATE_SIZE);
        this->outputGm.dbInputGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(db_input), I * H * GRU_GATE_SIZE);
        this->outputGm.dbHiddenGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(db_hidden), H * H * GRU_GATE_SIZE);
        // workspace 分区(与 host GetWorkspaceSize 完全一致)
        //   R1 dghAll [TB,3H]   -> dGhGm (all time steps)
        //   R2 dGiAll [TB,3H]   -> dGiGm
        //   R3 hPrevAll [TB,H]  -> hPrevWsGm
        //   R4 xRev    [TB,I]   -> xRevWsGm
        //   R5 dhp     [B,H]    -> dhPrevWsGm
        //   R6 dhFromH [B,H]    -> dhFromHGm
        auto ws = reinterpret_cast<__gm__ float*>(workspace);
        int64_t off = 0;
        int64_t TB = T * B;
        this->workGm.dGhGm.SetGlobalBuffer(ws + off, TB * H * GRU_GATE_SIZE);      off += TB * H * GRU_GATE_SIZE;   // R1
        this->workGm.dGiGm.SetGlobalBuffer(ws + off, TB * H * GRU_GATE_SIZE);      off += TB * H * GRU_GATE_SIZE;   // R2
        this->workGm.hPrevWsGm.SetGlobalBuffer(ws + off, TB * H);                  off += TB * H;                  // R3
        this->workGm.xRevWsGm.SetGlobalBuffer(ws + off, TB * I);                   off += TB * I;                  // R4
        this->workGm.dhPrevWsGm.SetGlobalBuffer(ws + off, B * H);                  off += B * H;                    // R5
        this->workGm.dhFromHGm.SetGlobalBuffer(ws + off, B * H);
    }

    // MM1: grad_h_prev = d_gh × w_hh  [B,3H]×[3H,H]=[B,H]
    __aicore__ inline void ProcessDgateMM(int64_t tIdx) {
        PRINT_VAR(this->dgateMMTiling.usedCoreNum);

        
        if (GetBlockIdx() >= this->dgateMMTiling.usedCoreNum) {
            return;
        }

        // A = d_gh [B,3H] at time step tIdx in dGhGm [TB,3H] (workspace in [t2,t1,t0] order)
        int64_t revT = this->tiling->timeStep - 1 - tIdx;
        int64_t tAOff = revT * this->tiling->batch * this->tiling->hiddenSize * GRU_GATE_SIZE;
        
        PRINT_VAR(tAOff + this->dgateOffsets.AOffset);
        PRINT_VAR(this->dgateOffsets.BOffset);
        PRINT_VAR(this->dgateOffsets.COffset);

        this->dgateMM.SetTensorA(this->workGm.dGhGm[tAOff + this->dgateOffsets.AOffset], false);
        this->dgateMM.SetTensorB(this->inputGm.wHiddenGm[this->dgateOffsets.BOffset], true);
        this->ApplyTail(this->dgateMM, this->dgateMMTiling, this->dgateTail);

        // C = 逐步 grad_h_prev [B,H] -> workspace R5
        this->dgateMM.IterateAll(this->workGm.dhPrevWsGm[this->dgateOffsets.COffset], false);

        DUMP(this->workGm.dGiGm[this->dxOffsets.AOffset]);
        DUMP(this->inputGm.wInputGm[this->dxOffsets.BOffset]);
        DUMP(this->outputGm.dxGm[this->dxOffsets.COffset]);
    }

    // MM2a: dw_ih = d_gi^T @  x [3H,TB]×[TB, I]=[3H, I]
    __aicore__ inline void ProcessDwIhMM() {
        PRINT_VAR(this->dwIhMMTiling.usedCoreNum);
        if (GetBlockIdx() >= this->dwIhMMTiling.usedCoreNum) { return; }
        this->dwIhMM.SetTensorA(this->workGm.dGiGm[this->dwIhOffsets.AOffset], true);
        this->dwIhMM.SetTensorB(this->workGm.xRevWsGm[this->dwIhOffsets.BOffset], false);
        this->ApplyTailTrans(this->dwIhMM, this->dwIhMMTiling, this->dwIhTail);
        this->dwIhMM.IterateAll(this->outputGm.dwInputGm[this->dwIhOffsets.COffset], false);

        if(GetBlockIdx() == 0){
            AscendC::DumpTensor(this->workGm.dGiGm, 0, 3000);
        }

        PRINT_VAR(this->dwIhOffsets.AOffset);
        PRINT_VAR(this->dwIhOffsets.BOffset);
        PRINT_VAR(this->dwIhOffsets.COffset);
        
        DUMP(this->workGm.dGiGm[this->dwIhOffsets.AOffset]);
        DUMP(this->workGm.xRevWsGm[this->dwIhOffsets.BOffset]);
        DUMP(this->outputGm.dwInputGm[this->dwIhOffsets.COffset]);
    }

        // MM2b: dw_hh = d_gh^T @ h_prev  [3H,TB]×[TB,H]=[3H,H]
    __aicore__ inline void ProcessDwHhMM() {
        PRINT_VAR(this->dwHhMMTiling.usedCoreNum);
        if (GetBlockIdx() >= GetBlockNum()) { return; }
        this->dwHhMM.SetTensorA(this->workGm.dGhGm[this->dwHhOffsets.AOffset], true);
        this->dwHhMM.SetTensorB(this->workGm.hPrevWsGm[this->dwHhOffsets.BOffset], false);
        this->ApplyTailTrans(this->dwHhMM, this->dwHhMMTiling, this->dwHhTail);
        this->dwHhMM.IterateAll(this->outputGm.dwHiddenGm[this->dwHhOffsets.COffset], false);

        DUMP(this->workGm.dGhGm[this->dwHhOffsets.AOffset]);
        DUMP(this->workGm.hPrevWsGm[this->dwHhOffsets.BOffset]);
        DUMP(this->outputGm.dwHiddenGm[this->dwHhOffsets.COffset]);

    }
    // MM3: dx = d_gi @ w_ih^T  [TB,3H]×[3H,I]=[TB,I]

    __aicore__ inline void ProcessDxMM() {

        this->dxMM.SetTensorA(this->workGm.dGiGm[this->dxOffsets.AOffset], false);
        this->dxMM.SetTensorB(this->inputGm.wInputGm[this->dxOffsets.BOffset], true);
        this->ApplyTail(this->dxMM, this->dxMMTiling, this->dxTail);
        this->dxMM.IterateAll(this->outputGm.dxGm[this->dxOffsets.COffset], false);

        DUMP(this->workGm.dGiGm[this->dxOffsets.AOffset]);
        DUMP(this->inputGm.wInputGm[this->dxOffsets.BOffset]);
        DUMP(this->outputGm.dxGm[this->dxOffsets.COffset]);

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
    // B-split: 将 B 行分配给各核, 使用 B % blockDim 控制不均分
    __aicore__ inline bool GetCoreRows(int64_t B, int64_t &mStart, int64_t &mCnt) {
        int64_t blockDim = GetBlockNum();
        int64_t B_per_core = (B + blockDim - 1) / blockDim;
        int64_t rem = B % blockDim;
        int64_t blockIdx = GetBlockIdx();
        if (rem == 0) {
            mCnt = B_per_core;
            mStart = blockIdx * B_per_core;
        } else if (blockIdx < rem) {
            mCnt = B_per_core;
            mStart = blockIdx * B_per_core;
        } else {
            mCnt = B_per_core - 1;
            mStart = rem * B_per_core + (blockIdx - rem) * (B_per_core - 1);
        }
        return (mCnt > 0 && mStart < B);
    }

    // ===== CopyIn / CopyOut =====
    // rows: 行数, length: 每行有效元素数, alignedLen: 每行32B对齐元素数
    // gmStride: GM行跨步(字节,0=连续), ubStride: UB行跨步(32B块,0=连续)
    template <typename T>
    __aicore__ inline void CopyInRow(GlobalTensor<T>& gm, LocalTensor<float>& ub,
                                      int64_t gmOffset, int64_t ubOffset,
                                      int64_t rows, int64_t length, int64_t alignedLen,
                                      int64_t gmStride) {
        
        AscendC::printf("CopyInRow : gmOffset is %d, ubOffset is %d, rows is %d, length is %d, gmStride is %d \n", gmOffset, ubOffset, rows, length, gmStride);
        if (sizeof(T) == 2){
            auto tmpUb = ub.template ReinterpretCast<T>();
            DataCopyExtParams cp(static_cast<uint16_t>(rows),
            static_cast<uint32_t>(length * sizeof(T)),
            static_cast<uint32_t>(gmStride),
            static_cast<uint32_t>(0), 0);
            DataCopyPadExtParams<T> pp(true, 0, static_cast<uint8_t>(alignedLen - length), 0); // tail pad=0
            DataCopyPad(tmpUb[rows * alignedLen], gm[gmOffset], cp, pp);
            PipeBarrier<PIPE_ALL>();
            AscendC::Cast(ub, tmpUb[rows * alignedLen], AscendC::RoundMode::CAST_NONE, rows * alignedLen);
        } else {
            DataCopyExtParams cp(static_cast<uint16_t>(rows),
            static_cast<uint32_t>(length * sizeof(T)),
            static_cast<uint32_t>(gmStride),
            static_cast<uint32_t>(0), 0);
            DataCopyPadExtParams<T> pp(true, 0, static_cast<uint8_t>(alignedLen - length), 0); // tail pad=0
            DataCopyPad(ub, gm[gmOffset], cp, pp);
        }

    }
    template <typename GM_T>
    __aicore__ inline void CopyOutRow(GlobalTensor<GM_T>& gm, LocalTensor<float>& ub,
/                                       int64_t gmOffset, int64_t ubOffset,
                                       int64_t rows, int64_t length,
                                       int64_t gmStride, int64_t ubRowStride) {
        // srcStride: gap between UB rows in bytes. UB rows at 0, ubRowStride, 2*ubRowStride (elements).
        // gap = (ubRowStride - length) * sizeof(T), but never exceed next 32B boundary.
        // DataCopyPad srcStride unit: 32B blocks. If gap < 32B, srcStride=0 (single 32B block per row).

        AscendC::printf("CopyOutRow : gmOffset is %d, ubOffset is %d, rows is %d, length is %d, gmStride is %d \n", gmOffset, ubOffset, rows, length, gmStride);

        int64_t ubGapBytes = (ubRowStride - length) * static_cast<int64_t>(sizeof(float));
        DataCopyExtParams cp(static_cast<uint16_t>(rows),
            static_cast<uint32_t>(length * sizeof(float)),
            static_cast<uint32_t>(0),  // srcStride=0: UB is 32B-block aligned, consecutive blocks
            static_cast<uint32_t>(gmStride),
            static_cast<uint32_t>(ubOffset * sizeof(float)));
        DataCopyPad(gm[gmOffset], ub, cp);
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
        const int64_t I_aligned = ((I + 7) / 8) * 8;
        const int64_t revT = T - 1 - tIdx;
        const int64_t gm3H = H * GRU_GATE_SIZE;          // workspace stride: 3H floats per batch row
        const int64_t gmGateStride = H * 2;  // gap: 3H - H = 2H elements (sizeof handled inside CopyOutRow)

        int64_t mStart = 0, mCnt = 0;
        const int64_t B_vec = this->tiling->batch;
        if (!this->GetCoreRows(B_vec, mStart, mCnt)) { return; }
        int64_t bTiles = (mCnt + bTile - 1) / bTile;
        int64_t hTiles = (H + hTile - 1) / hTile;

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
                int64_t ghOff   = tIdx * B * H + (mStart + bOff) * H + hOff;
                int64_t gmOffGi = revT * B * gm3H + (mStart + bOff) * gm3H + hOff;

                // ---- grad_h_t = dy[t] + dh_next ----
                CopyInRow(this->inputGm.dyGm, this->ubGradH, ghOff, 0, bRows, hLen, hAligned, 0);

                DUMP(ubGradH);

                if (tIdx == T - 1)
                    CopyInRow(this->inputGm.dhGm, this->ubTmp, (mStart + bOff) * H + hOff, 0, bRows, hLen, hAligned, 0);
                else
                    CopyInRow(this->workGm.dhPrevWsGm, this->ubTmp, (mStart + bOff) * H + hOff, 0, bRows, hLen, hAligned, 0);

                DUMP(ubTmp);

                PipeBarrier<PIPE_ALL>();
                Add(this->ubGradH, this->ubGradH, this->ubTmp, blkAligned);

                // ---- load gates + h_prev ----
                CopyInRow(this->inputGm.updateGateGm, this->ubUpdate, ghOff, 0, bRows, hLen, hAligned, 0);

                DUMP(ubUpdate);

                CopyInRow(this->inputGm.newGateGm,    this->ubNew,    ghOff, 0, bRows, hLen, hAligned, 0);

                DUMP(ubNew);

                CopyInRow(this->inputGm.resetGateGm,  this->ubReset,  ghOff, 0, bRows, hLen, hAligned, 0);

                DUMP(ubReset);

                CopyInRow(this->inputGm.hNGm,         this->ubHN,     ghOff, 0, bRows, hLen, hAligned, 0);

                DUMP(ubHN);

                if (tIdx == 0)
                    CopyInRow(this->inputGm.initHGm, this->ubHPrev, (mStart + bOff) * H + hOff, 0, bRows, hLen, hAligned, 0);
                else
                    CopyInRow(this->inputGm.outputHGm, this->ubHPrev, (tIdx - 1) * B * H + (mStart + bOff) * H + hOff, 0, bRows, hLen, hAligned, 0);

                DUMP(ubHPrev);

                PipeBarrier<PIPE_ALL>();
                Duplicate(this->ubGate, 1.0f, blkAligned);

                // ==== 1) d_i_new ====
                Sub(this->ubTmp,  this->ubGate, this->ubUpdate, blkAligned);
                Mul(this->ubTmp2, this->ubGradH, this->ubTmp,  blkAligned);
                Mul(this->ubTmp,  this->ubNew,   this->ubNew,   blkAligned);
                Sub(this->ubTmp,  this->ubGate,  this->ubTmp,   blkAligned);
                Mul(this->ubDHPrevFromH, this->ubTmp2, this->ubTmp, blkAligned);
                PipeBarrier<PIPE_ALL>();
                CopyOutRow(this->workGm.dGiGm, this->ubDHPrevFromH, gmOffGi + 2 * H, 0, bRows, hLen, gmGateStride, hAligned);

                DUMP(ubDHPrevFromH);

                // ==== 2) d_reset ====
                Mul(this->ubTmp,  this->ubDHPrevFromH, this->ubHN,    blkAligned);
                Mul(this->ubTmp2, this->ubTmp,  this->ubReset, blkAligned);
                Sub(this->ubTmp,  this->ubGate, this->ubReset, blkAligned);
                Mul(this->ubTmp3, this->ubTmp2, this->ubTmp,   blkAligned);
                PipeBarrier<PIPE_ALL>();
                CopyOutRow(this->workGm.dGiGm, this->ubTmp3, gmOffGi, 0, bRows, hLen, gmGateStride, hAligned);
                CopyOutRow(this->workGm.dGhGm, this->ubTmp3, gmOffGi, 0, bRows, hLen, gmGateStride, hAligned);

                DUMP(ubTmp3);

                // ==== 3) d_update ====
                Sub(this->ubTmp,  this->ubHPrev, this->ubNew,    blkAligned);
                Mul(this->ubTmp2, this->ubGradH, this->ubTmp,    blkAligned);
                Mul(this->ubTmp,  this->ubTmp2, this->ubUpdate,  blkAligned);
                Sub(this->ubTmp2, this->ubGate,  this->ubUpdate, blkAligned);
                Mul(this->ubTmp3, this->ubTmp,   this->ubTmp2,   blkAligned);
                PipeBarrier<PIPE_ALL>();
                CopyOutRow(this->workGm.dGiGm, this->ubTmp3, gmOffGi + H, 0, bRows, hLen, gmGateStride, hAligned);
                CopyOutRow(this->workGm.dGhGm, this->ubTmp3, gmOffGi + H, 0, bRows, hLen, gmGateStride, hAligned);

                DUMP(ubTmp3);

                // ==== 4) drh ====
                Mul(this->ubTmp3, this->ubDHPrevFromH, this->ubReset, blkAligned);
                PipeBarrier<PIPE_ALL>();
                CopyOutRow(this->workGm.dGhGm, this->ubTmp3, gmOffGi + 2 * H, 0, bRows, hLen, gmGateStride, hAligned);

                DUMP(ubTmp3);

                // ==== dh_prev_from_h → dhFromHGm (GM，供 AccumulateDhPrev 读取) ====
                Mul(this->ubDHPrevFromH, this->ubGradH, this->ubUpdate, blkAligned);
                PipeBarrier<PIPE_ALL>();
                CopyOutRow(this->workGm.dhFromHGm, this->ubDHPrevFromH, (mStart + bOff) * H + hOff, 0, bRows, hLen, H, hAligned);

                DUMP(ubDHPrevFromH);

                PipeBarrier<PIPE_ALL>();
            } // hT

            // ---- h_prev → hPrevWsGm (H分块) ----
            for (int64_t hT = 0; hT < hTiles; hT++) {
                int64_t hOff = hT * hTile, hLen = hTile;
                if (hT == hTiles - 1) hLen = H - hOff;
                int64_t hAligned = ((hLen + 7) / 8) * 8;
                Duplicate(this->ubTmp2, 0.0f, bRows * hAligned);
                PipeBarrier<PIPE_ALL>();
                if (tIdx == 0)
                    CopyInRow(this->inputGm.initHGm, this->ubTmp2, (mStart + bOff) * H + hOff, 0, bRows, hLen, hAligned, 0);
                else
                    CopyInRow(this->inputGm.outputHGm, this->ubTmp2, (tIdx - 1) * B * H + (mStart + bOff) * H + hOff, 0, bRows, hLen, hAligned, 0);

                DUMP(ubTmp2);

                PipeBarrier<PIPE_ALL>();
                CopyOutRow(this->workGm.hPrevWsGm, this->ubTmp2, (revT * B + mStart + bOff) * H + hOff, 0, bRows, hLen, 0, hAligned);
                PipeBarrier<PIPE_ALL>();

                DUMP(this->workGm.hPrevWsGm[(revT * B + mStart + bOff) * H + hOff]);
            }

            // ---- x[t] → xRevWsGm (I分块) ----
            for (int64_t iOff = 0; iOff < I; iOff += I_aligned) {
                int64_t iLen = (I - iOff < I_aligned) ? (I - iOff) : I_aligned;
                Duplicate(this->ubTmp2, 0.0f, bRows * iLen);
                PipeBarrier<PIPE_V>();
                CopyInRow(this->inputGm.xGm, this->ubTmp2, tIdx * B * I + (mStart + bOff) * I + iOff, 0, bRows, iLen, iLen, 0);

                DUMP(ubTmp2);

                PipeBarrier<PIPE_ALL>();
                CopyOutRow(this->workGm.xRevWsGm, this->ubTmp2, (revT * B + mStart + bOff) * I + iOff, 0, bRows, iLen, 0, iLen);
                PipeBarrier<PIPE_ALL>();
            }
        } // bT
    }

    // grad_h_prev = dgateMM_result + dh_prev_from_h (gru.py:42)
    __aicore__ inline void AccumulateDhPrev() {
        const int64_t H = this->tiling->hiddenSize;
        
        const int64_t bTile = this->vecBTile_, hTile = this->vecHTile_;
        int64_t mStart = 0, mCnt = 0;
        const int64_t B_vec = this->tiling->batch;
        if (!this->GetCoreRows(B_vec, mStart, mCnt)) { return; }
        int64_t bTiles = (mCnt + bTile - 1) / bTile;
        int64_t hTiles = (H + hTile - 1) / hTile;
        for (int64_t bT = 0; bT < bTiles; bT++) {
            int64_t bOff = bT * bTile, bRows = bTile;
            if (bT == bTiles - 1) bRows = mCnt - bOff;
            for (int64_t hT = 0; hT < hTiles; hT++) {
                int64_t hOff = hT * hTile, hLen = hTile;
                if (hT == hTiles - 1) hLen = H - hOff;
                int64_t hAligned = ((hLen + 7) / 8) * 8;
                CopyInRow(this->workGm.dhPrevWsGm, this->ubTmp, (mStart + bOff) * H + hOff, 0, bRows, hLen, hAligned, 0);
                CopyInRow(this->workGm.dhFromHGm,  this->ubTmp2,(mStart + bOff) * H + hOff, 0, bRows, hLen, hAligned, 0);
                PipeBarrier<PIPE_ALL>();
                Add(this->ubTmp3, this->ubTmp, this->ubTmp2, bRows * hAligned);
                PipeBarrier<PIPE_ALL>();
                AscendC::printf("AccumulateDhPrev\n");
                DUMP(ubTmp);
                DUMP(ubTmp2);
                DUMP(ubTmp3);

                CopyOutRow(this->workGm.dhPrevWsGm, this->ubTmp3, (mStart + bOff) * H + hOff, 0, bRows, hLen, 0, hAligned);
                PipeBarrier<PIPE_ALL>();
            }
        }
    }

    // t=0 的 grad_h_prev 写回输出 dh_prev
    __aicore__ inline void StoreDhPrev() {
        const int64_t H = this->tiling->hiddenSize;
        
        const int64_t bTile = this->vecBTile_, hTile = this->vecHTile_;
        int64_t mStart = 0, mCnt = 0;
        const int64_t B_vec = this->tiling->batch;
        if (!this->GetCoreRows(B_vec, mStart, mCnt)) { return; }
        int64_t bTiles = (mCnt + bTile - 1) / bTile;
        int64_t hTiles = (H + hTile - 1) / hTile;
        for (int64_t bT = 0; bT < bTiles; bT++) {
            int64_t bOff = bT * bTile, bRows = bTile;
            if (bT == bTiles - 1) bRows = mCnt - bOff;
            for (int64_t hT = 0; hT < hTiles; hT++) {
                int64_t hOff = hT * hTile, hLen = hTile;
                if (hT == hTiles - 1) hLen = H - hOff;
                int64_t hAligned = ((hLen + 7) / 8) * 8;
                CopyInRow(this->workGm.dhPrevWsGm, this->ubTmp, (mStart + bOff) * H + hOff, 0, bRows, hLen, hAligned, 0);
                PipeBarrier<PIPE_ALL>();
                DUMP(ubTmp);
                CopyOutRow(this->outputGm.dhPrevGm, this->ubTmp, (mStart + bOff) * H + hOff, 0, bRows, hLen, 0, hAligned);
                PipeBarrier<PIPE_ALL>();
            }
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
            PipeBarrier<PIPE_ALL>();
        }
        // Write result to output
        CopyOutRow(dstGm, this->ubTmp, nStart, 0, 1, nCnt, 0, nAligned);
        PipeBarrier<PIPE_ALL>();
    }
};

#endif  // _GRU_GRAD_KERNEL_H_