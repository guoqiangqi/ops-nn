/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file gru_grad_a5.h
 * \brief GRU 反向 A5 (dav_3510) Kernel —— 基础 API（裸 Mmad/Fixpipe）实现，GM 解耦形态。
 *
 * 与 A2/A3 KFC 基线（rnn/gru_grad）的关系：
 *  - GM 契约不变：12 输入 / 6 输出 / workspace 前六段（dGhGm/dGiGm [TS,3H] + hPrevWs [TS,H]
 *    + xRevWs [TS,I] + dhPrevWs/dhFromHGm [B,H]）与 TilingData 结构体逐字段一致；
 *    workspace 尾段为 A5 扩展（dGiT/dGhT/dhPrevF32/dwIF32/dwHF32/dxF32），由
 *    rnn/gru_grad/op_host/a5/gru_grad_a5_tiling.cpp 显式预留。
 *  - 分块参数来源：四路 TCubeTiling（host 侧 MultiCoreMatmulTiling 产出）——本实现消费
 *    M/N/singleCoreM/singleCoreN/baseM/baseN/usedCoreNum 作为分块参数；depthA1/depthB1
 *    已由 host 钳制为 2（raw 路径无 TPipe 槽位约束，钳制保留为字段语义不变量）。
 *  - KFC 全部移除：无 matmul::Matmul / REGIST_MATMUL_OBJ / GetSysWorkSpacePtr
 *    （手驱与 KFC 不能共存，范式 patterns.md §3.4）。
 *
 * 同步控制面（cv-sync-rounds 六纪律，见 gru_grad_a5_sync.h）：
 *  时间逆向循环每步一轮 V->C + 一轮 C->V，轮次静态配对（T 步 + 1 终轮）：
 *    AIV: ProcessVector(t) -> DCCI(本核步切片) -> V2C -> C2V wait -> Accumulate
 *    AIC: V2C wait -> DgateStep(t)（簇局部行区） -> C2V set
 *  步级数据流簇内闭合（dgate 的 M 切分与 Vector 行切分同构），跨核轮次即完备排序：
 *  原 per-step 两道防御性 SyncAll()（网格栅栏）与 VecWaitCube 后的 PIPE_ALL 已移除
 *  （范式：全局停顿排簇内依赖是反模式；PIPE_S 等待本身阻塞发射流）；跨簇消费者
 *  只有终轮批量 GEMM，由终轮 SyncAll 覆盖。k 循环内 Mmad 后的 PIPE_ALL 收窄为
 *  定向 M->MTE1 事件（L0A/L0B 复用 WAR）。
 *  终轮：AIV TransposeGiGhT -> SyncAll -> V2C；AIC 批量三路 GEMM -> C2V。
 *
 * 四路 GEMM（全部基础 API，C 恒 fp32，输出 dtype 回投由 AIV ConvertOutputs 承担）：
 *  dgateMM 逐步 [B,3H]x[3H,H]->[B,H]（A=dGh 步切片，B=w_hh K 分块重载）
 *  dwIhMM  批量 [3H,TS]x[TS,I]（A=dGiT 物化，TransA 由 AIV 转置物化承担——硬件无 A 侧镜像载入）
 *  dwHhMM  批量 [3H,TS]x[TS,H]（A=dGhT 物化）
 *  dxMM    批量 [TS,3H]x[3H,I]
 */
#ifndef _GRU_GRAD_A5_KERNEL_H_
#define _GRU_GRAD_A5_KERNEL_H_

#include "kernel_operator.h"
#include "../gru_grad_tiling_data.h" // a3/a5 公用 TilingData（struct GruGradTilingData + CutBatchTiling，a5 全量消费）
#include "gru_grad_a5_sync.h"
#include "gru_grad_a5_cube.h"

using namespace AscendC;

constexpr int64_t GRU_GATE_SIZE = 3;
constexpr int64_t GATE_IDX_NEW = 2;
constexpr int64_t AIV_PER_AIC = 2;
constexpr int64_t FLOAT_BYTES = 4;
constexpr int64_t DEFAULT_UB_BUF_ELEMENTS = 4096;   // 与 host tiling DEFAULT_ELEMENTS_PER_PART 的隐式契约
constexpr int64_t ALIGN_32B_FP32 = 8;               // UB fp32 tile 行距对齐（元素）
constexpr int64_t ALIGN_32B_FP32_MASK = 7;
constexpr int64_t BLOCK_BYTES = 32;                 // DataCopyPad UB 侧 stride 单位（32B 块）
constexpr int64_t UB_TRANS_BUF_BYTES = 16384;       // 转置 pass 的 UB tile 预算（ubTmp）
constexpr int64_t TRANS_GROUP = 16;                 // 转置 pass 的 TS 维分组

struct GGemmPlan {
    int64_t M{0};
    int64_t N{0};
    int64_t K{0};
    int64_t singleCoreM{0};
    int64_t singleCoreN{0};
    int64_t usedCoreNum{0};
    int64_t mCoreLoop{0};
    int64_t nCoreLoop{0};
    int64_t mStep{0};   // L0C 子 tile 步长（16 对齐，mStep*nStep <= 64K 元素）
    int64_t nStep{0};
    int64_t kChunk{0};  // L1 K 分块（c0 对齐）
    int64_t l1AElems{0};
    int64_t l1BElems{0};
    int64_t l0CElems{0};
};

template <typename DTYPE>
class GruGradA5Kernel {
public:
    __aicore__ inline GruGradA5Kernel() = default;

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR w_input, GM_ADDR w_hidden, GM_ADDR init_h, GM_ADDR output_h,
                                GM_ADDR reset_gate, GM_ADDR update_gate, GM_ADDR new_gate, GM_ADDR h_n, GM_ADDR dy,
                                GM_ADDR dh, GM_ADDR batch_sizes, GM_ADDR dx, GM_ADDR dh_prev, GM_ADDR dw_input,
                                GM_ADDR dw_hidden, GM_ADDR db_input, GM_ADDR db_hidden,
                                const GruGradTilingData* tiling, GM_ADDR workspace)
    {
        this->tiling = tiling;
        this->T = tiling->timeStep;
        this->B = tiling->batch;
        this->H = tiling->hiddenSize;
        this->I = tiling->inputSize;
        this->totalSteps_ = tiling->totalSteps;
        this->vecBTile_ = tiling->singleCoreM;
        this->vecHTile_ = tiling->singleCoreN;

        InitGlobalBuffers(x, w_input, w_hidden, init_h, output_h, reset_gate, update_gate, new_gate, h_n, dy, dh,
                          batch_sizes, dx, dh_prev, dw_input, dw_hidden, db_input, db_hidden, workspace);
        BuildPlans();
        InitVectorBuf();
    }

    __aicore__ inline void Process()
    {
        if ASCEND_IS_AIC {
            this->CubeProcess();
        }
        if ASCEND_IS_AIV {
            this->VecProcess();
        }
        PipeBarrier<PIPE_ALL>();
    }

    TPipe pipe;

private:
    // -------------------------------------------------------------------------------------------
    // GM 契约（workspace 分段；前六段与基线逐字节一致，尾段为 A5 扩展）
    // -------------------------------------------------------------------------------------------
    __aicore__ inline void InitWorkBuffers(__gm__ uint8_t* ws)
    {
        constexpr int64_t dSize = static_cast<int64_t>(sizeof(DTYPE));
        int64_t TS = totalSteps_;
        int64_t off = 0;
        // 注：原实现用 lambda 封装 SetGlobalBuffer；CCE 中 __aicore__ 展开为 [aicore] lambda 属性，
        // 与 setD 的 aicore 调用域冲突导致 fp32/fp16 编译失败（host/aicore 调用域不匹配），改为
        // 私有 __aicore__ 成员函数 SetWorkBuf。
        setD(workGm.dGhGm, ws, off, TS * H * GRU_GATE_SIZE);
        off += TS * H * GRU_GATE_SIZE * dSize;
        setD(workGm.dGiGm, ws, off, TS * H * GRU_GATE_SIZE);
        off += TS * H * GRU_GATE_SIZE * dSize;
        setD(workGm.hPrevWsGm, ws, off, TS * H);
        off += TS * H * dSize;
        setD(workGm.xRevWsGm, ws, off, TS * I); // deprecated: kernel 未消费
        off += TS * I * dSize;
        setD(workGm.dhPrevWsGm, ws, off, B * H);
        off += B * H * dSize;
        setD(workGm.dhFromHGm, ws, off, B * H);
        off += B * H * dSize;
        // ---- A5 扩展段（host gru_grad_a5_optiling.cpp GetWorkspaceSize 同序）----
        // dW^T 重排(不变量 #11 B 侧): 只物化 xT[I,TS]/hPrevT[H,TS](体积 6x/3x↓),
        // 复用原 dGiT/dGhT 段(TS*3H ≥ TS*I 和 TS*H)
        setD(xTGm, ws, off, TS * I);
        off += TS * I * dSize;
        setD(hPrevTGm, ws, off, TS * H);
        off += TS * H * dSize;
        dhPrevF32Gm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ws + off), B * H);
        off += B * H * FLOAT_BYTES;
        dwIF32Gm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ws + off), H * GRU_GATE_SIZE * I);
        off += H * GRU_GATE_SIZE * I * FLOAT_BYTES;
        dwHF32Gm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ws + off), H * GRU_GATE_SIZE * H);
        off += H * GRU_GATE_SIZE * H * FLOAT_BYTES;
        dxF32Gm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ws + off), TS * I);
        off += TS * I * FLOAT_BYTES;
    }

    // workspace 段绑定辅助：base/off 均为字节粒度（dSize 在调用处折算）
    __aicore__ inline void setD(GlobalTensor<DTYPE>& g, __gm__ uint8_t* base, int64_t off, int64_t elems)
    {
        g.SetGlobalBuffer(reinterpret_cast<__gm__ DTYPE*>(base + off), elems);
    }

    __aicore__ inline void InitGlobalBuffers(GM_ADDR x, GM_ADDR w_input, GM_ADDR w_hidden, GM_ADDR init_h,
                                             GM_ADDR output_h, GM_ADDR reset_gate, GM_ADDR update_gate,
                                             GM_ADDR new_gate, GM_ADDR h_n, GM_ADDR dy, GM_ADDR dh,
                                             GM_ADDR batch_sizes, GM_ADDR dx, GM_ADDR dh_prev, GM_ADDR dw_input,
                                             GM_ADDR dw_hidden, GM_ADDR db_input, GM_ADDR db_hidden, GM_ADDR workspace)
    {
        this->inputGm.xGm.SetGlobalBuffer(reinterpret_cast<__gm__ DTYPE*>(x), totalSteps_ * I);
        this->inputGm.wInputGm.SetGlobalBuffer(reinterpret_cast<__gm__ DTYPE*>(w_input), I * H * GRU_GATE_SIZE);
        this->inputGm.wHiddenGm.SetGlobalBuffer(reinterpret_cast<__gm__ DTYPE*>(w_hidden), H * H * GRU_GATE_SIZE);
        this->inputGm.outputHGm.SetGlobalBuffer(reinterpret_cast<__gm__ DTYPE*>(output_h), totalSteps_ * H);
        this->inputGm.dyGm.SetGlobalBuffer(reinterpret_cast<__gm__ DTYPE*>(dy), totalSteps_ * H);
        this->inputGm.dhGm.SetGlobalBuffer(reinterpret_cast<__gm__ DTYPE*>(dh), B * H);
        this->inputGm.initHGm.SetGlobalBuffer(reinterpret_cast<__gm__ DTYPE*>(init_h), B * H);
        this->inputGm.resetGateGm.SetGlobalBuffer(reinterpret_cast<__gm__ DTYPE*>(reset_gate), totalSteps_ * H);
        this->inputGm.updateGateGm.SetGlobalBuffer(reinterpret_cast<__gm__ DTYPE*>(update_gate), totalSteps_ * H);
        this->inputGm.newGateGm.SetGlobalBuffer(reinterpret_cast<__gm__ DTYPE*>(new_gate), totalSteps_ * H);
        this->inputGm.hNGm.SetGlobalBuffer(reinterpret_cast<__gm__ DTYPE*>(h_n), totalSteps_ * H);
        this->outputGm.dxGm.SetGlobalBuffer(reinterpret_cast<__gm__ DTYPE*>(dx), totalSteps_ * I);
        this->outputGm.dhPrevGm.SetGlobalBuffer(reinterpret_cast<__gm__ DTYPE*>(dh_prev), B * H);
        this->outputGm.dwInputGm.SetGlobalBuffer(reinterpret_cast<__gm__ DTYPE*>(dw_input), I * H * GRU_GATE_SIZE);
        this->outputGm.dwHiddenGm.SetGlobalBuffer(reinterpret_cast<__gm__ DTYPE*>(dw_hidden), H * H * GRU_GATE_SIZE);
        if (this->tiling->isBias == 1) {
            this->outputGm.dbInputGm.SetGlobalBuffer(reinterpret_cast<__gm__ DTYPE*>(db_input), H * GRU_GATE_SIZE);
            this->outputGm.dbHiddenGm.SetGlobalBuffer(reinterpret_cast<__gm__ DTYPE*>(db_hidden), H * GRU_GATE_SIZE);
        }
        if (this->tiling->isSeqLength) {
            this->inputGm.batchSizesGm.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(batch_sizes), T);
        }
        this->InitWorkBuffers(reinterpret_cast<__gm__ uint8_t*>(workspace));
    }

    __aicore__ inline void InitVectorBuf()
    {
        this->pipe.InitBuffer(this->vbGradH, allocLength * FLOAT_BYTES);
        this->pipe.InitBuffer(this->vbHPrev, allocLength * FLOAT_BYTES);
        this->pipe.InitBuffer(this->vbReset, allocLength * FLOAT_BYTES);
        this->pipe.InitBuffer(this->vbUpdate, allocLength * FLOAT_BYTES);
        this->pipe.InitBuffer(this->vbNew, allocLength * FLOAT_BYTES);
        this->pipe.InitBuffer(this->vbHN, allocLength * FLOAT_BYTES);
        this->pipe.InitBuffer(this->vbDHPrevFromH, allocLength * FLOAT_BYTES);
        this->pipe.InitBuffer(this->vbTmp, allocLength * FLOAT_BYTES);
        this->pipe.InitBuffer(this->vbTmp2, allocLength * FLOAT_BYTES);
        this->pipe.InitBuffer(this->vbTmp3, allocLength * FLOAT_BYTES);
        this->pipe.InitBuffer(this->vbGate, allocLength * FLOAT_BYTES);
        this->pipe.InitBuffer(this->vbNReset, allocLength * FLOAT_BYTES);
        this->pipe.InitBuffer(this->vbNUpdate, allocLength * FLOAT_BYTES);
        this->pipe.InitBuffer(this->vbNNew, allocLength * FLOAT_BYTES);
        this->pipe.InitBuffer(this->vbNHN, allocLength * FLOAT_BYTES);
        this->pipe.InitBuffer(this->vbNHPrev, allocLength * FLOAT_BYTES);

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
        this->ubNReset = this->vbNReset.template Get<float>();
        this->ubNUpdate = this->vbNUpdate.template Get<float>();
        this->ubNNew = this->vbNNew.template Get<float>();
        this->ubNHN = this->vbNHN.template Get<float>();
        this->ubNHPrev = this->vbNHPrev.template Get<float>();
        // R17: 复用闲置的预取 hPrev 槽位作 dy 预取视图(原 ubNHPrev 无消费者)
        this->ubNDy = this->ubNHPrev;
    }

    // -------------------------------------------------------------------------------------------
    // GEMM 计划：从四路 TCubeTiling 消费分块参数（M/N/singleCoreM/singleCoreN/baseM/baseN/usedCoreNum），
    // 并按 L0C/L1 预算反推子 tile 步长与 K 分块。depthA1/depthB1 已由 host 钳制（raw 路径不消费
    // TPipe 槽位，字段仅作语义不变量保留）。
    // -------------------------------------------------------------------------------------------
    __aicore__ inline int64_t AlignDown16(int64_t v) { return v < 16 ? 16 : (v / 16) * 16; }

    __aicore__ inline void SwapTilingMN(TCubeTiling& t)
    {
        int64_t v;
        v = t.M; t.M = t.N; t.N = v;
        v = t.singleCoreM; t.singleCoreM = t.singleCoreN; t.singleCoreN = v;
        v = t.baseM; t.baseM = t.baseN; t.baseN = v;
    }

    __aicore__ inline void BuildOnePlan(GGemmPlan& p, const TCubeTiling& t)
    {
        p.M = t.M;
        p.N = t.N;
        p.K = t.Ka;
        p.singleCoreM = t.singleCoreM > 0 ? t.singleCoreM : t.M;
        p.singleCoreN = t.singleCoreN > 0 ? t.singleCoreN : t.N;
        p.usedCoreNum = t.usedCoreNum > 0 ? t.usedCoreNum : 1;
        p.mCoreLoop = (p.M + p.singleCoreM - 1) / p.singleCoreM;
        p.nCoreLoop = (p.N + p.singleCoreN - 1) / p.singleCoreN;

        int64_t mStep = (t.baseM > 0 && t.baseM <= p.singleCoreM) ? t.baseM : p.singleCoreM;
        int64_t nStep = (t.baseN > 0 && t.baseN <= p.singleCoreN) ? t.baseN : p.singleCoreN;
        // L0C 预算：mStep*nStep <= 64K 元素（fp32）
        nStep = nStep < ggcube::L0C_ELEMS / mStep ? nStep : ggcube::L0C_ELEMS / mStep;
        nStep = AlignDown16(nStep);
        mStep = mStep < ggcube::L0C_ELEMS / nStep ? mStep : ggcube::L0C_ELEMS / nStep;
        mStep = AlignDown16(mStep);
        p.mStep = mStep;
        p.nStep = nStep;

        constexpr int64_t dSize = static_cast<int64_t>(sizeof(DTYPE));
        constexpr int64_t c0 = static_cast<int64_t>(32 / sizeof(DTYPE));
        // ⚠ 片上预算封顶（范式 onchip_budget.h：L0A/L0B 各 64KB）。历史缺陷（20260914）：
        // kChunk 仅按 L1(448KB) 推导，大 H 时 L0B 溢出 → AIC 507015 或静默失配
        // （范式明示"溢出无报错，读作错数或挂死"）。
        // L0B 足迹按【分形数上取整】计：kFrac×nRep×256×dsize，其中 kFrac=CeilDiv(k,16)、
        // nRep=CeilDiv(n,16)——kChunk<16 仍占满一个 16 行 k 分形块（H2048 族 0.25% 失配实证）。
        // 故 nStep 先按"kFrac=1 时"封顶：nStep16 ≤ L0B/(256×dsize)（fp32≤1024/fp16≤2048），
        // 再按剩余 kFrac 名额封 kChunk。
        const int64_t nRepCap = static_cast<int64_t>(ggcube::L0B_BYTES) / (256 * dSize);
        if (nStep > nRepCap * ggcube::CUBE_BLOCK) {
            nStep = nRepCap * ggcube::CUBE_BLOCK;
        }
        p.nStep = nStep;
        const int64_t mAl = (mStep + 15) / 16 * 16;
        const int64_t nAl = (nStep + 15) / 16 * 16;
        const int64_t nRep = (nStep + ggcube::CUBE_BLOCK - 1) / ggcube::CUBE_BLOCK;
        const int64_t kFracCap = static_cast<int64_t>(ggcube::L0B_BYTES) / (256 * dSize * nRep);
        int64_t kC = ggcube::L1_BUDGET / (dSize * (mAl + nAl));
        // L0A: kC * mAl * dSize <= 64KB（足迹对 kC 线性）
        kC = kC < ggcube::L0A_BYTES / (dSize * mAl) ? kC : ggcube::L0A_BYTES / (dSize * mAl);
        // L0B: kFrac(kC) * nRep * 256 * dSize <= 64KB
        kC = kC < kFracCap * ggcube::CUBE_BLOCK ? kC : kFracCap * ggcube::CUBE_BLOCK;
        kC = (kC / c0) * c0;
        if (kC < c0) {
            kC = c0;
        }
        if (kC > p.K) {
            kC = p.K;
        }
        if (kC < p.K) {
            kC = (kC / 16) * 16; // 尾块单独处理，非尾块保持 16 对齐（兼 c0 对齐）
            if (kC < 16) {
                kC = 16;
            }
        }
        p.kChunk = kC;
        p.l1AElems = ggcube::CeilDiv(static_cast<uint32_t>(kC), ggcube::C0<DTYPE>()) *
                     ggcube::CeilAlign(static_cast<uint32_t>(mStep), ggcube::CUBE_BLOCK) * ggcube::C0<DTYPE>();
        p.l1BElems = ggcube::CeilDiv(static_cast<uint32_t>(nStep), ggcube::C0<DTYPE>()) *
                     ggcube::CeilAlign(static_cast<uint32_t>(kC), ggcube::CUBE_BLOCK) * ggcube::C0<DTYPE>();
        p.l0CElems = ggcube::CeilAlign(static_cast<uint32_t>(mStep), ggcube::CUBE_BLOCK) *
                     ggcube::CeilAlign(static_cast<uint32_t>(nStep), ggcube::CUBE_BLOCK);
    }

    __aicore__ inline void BuildPlans()
    {
        BuildOnePlan(this->dgatePlan, this->tiling->dgateMMParam);
        {   // dW^T = xT @ dGi: M/N 交换消费 host tiling
            TCubeTiling t = this->tiling->dwIhMMParam;
            SwapTilingMN(t);
            BuildOnePlan(this->dwIhPlan, t);
        }
        {
            TCubeTiling t = this->tiling->dwHhMMParam;
            SwapTilingMN(t);
            BuildOnePlan(this->dwHhPlan, t);
        }
        BuildOnePlan(this->dxPlan, this->tiling->dxMMParam);

        // 片上 buffer 取四路计划的最大值，一次分配
        int64_t l1A = dgatePlan.l1AElems;
        l1A = l1A > dwIhPlan.l1AElems ? l1A : dwIhPlan.l1AElems;
        l1A = l1A > dwHhPlan.l1AElems ? l1A : dwHhPlan.l1AElems;
        l1A = l1A > dxPlan.l1AElems ? l1A : dxPlan.l1AElems;
        int64_t l1B = dgatePlan.l1BElems;
        l1B = l1B > dwIhPlan.l1BElems ? l1B : dwIhPlan.l1BElems;
        l1B = l1B > dwHhPlan.l1BElems ? l1B : dwHhPlan.l1BElems;
        l1B = l1B > dxPlan.l1BElems ? l1B : dxPlan.l1BElems;
        int64_t l0C = dgatePlan.l0CElems;
        l0C = l0C > dwIhPlan.l0CElems ? l0C : dwIhPlan.l0CElems;
        l0C = l0C > dwHhPlan.l0CElems ? l0C : dwHhPlan.l0CElems;
        l0C = l0C > dxPlan.l0CElems ? l0C : dxPlan.l0CElems;

        this->l1AElems_ = l1A;
        this->l1BElems_ = l1B;
        this->l0CElems_ = l0C;
        this->l0AElems_ = l1A;
        this->l0BElems_ = l1B;
    }

    // -------------------------------------------------------------------------------------------
    // 裸 GEMM 执行器：一个 [mExt, nExt] 输出 tile（K 全量），K 分块 + M/N 子 tile 循环。
    // A/B 为 GM(ND)，C 为 GM(fp32, ND)。路径：GM->L1(Nd2Nz)->L0A/L0B(Split)->Mmad->L0C->Fixpipe->GM。
    // -------------------------------------------------------------------------------------------
    __aicore__ inline void RunGemmTiles(const GGemmPlan& p, GlobalTensor<DTYPE>& aGm, int64_t aRowPitch,
                                        GlobalTensor<DTYPE>& bGm, int64_t bRowPitch, GlobalTensor<float>& cGm,
                                        int64_t cRowPitch, int64_t m0, int64_t n0, int64_t mExt, int64_t nExt,
                                        bool batched = false, bool pipelined = false)
    {
        if (mExt <= 0 || nExt <= 0) {
            return;
        }
        // R20: 批路径的 L1 足迹 = SUPER×(chunkA+chunkB), 超预算回退逐 chunk 路径
        constexpr int64_t SUPER = 4;
        if (batched) {
            const int64_t dSize = static_cast<int64_t>(sizeof(DTYPE));
            const int64_t aBytes = (SUPER * p.l1AElems * dSize + 511) / 512 * 512;
            if (aBytes + SUPER * p.l1BElems * dSize > static_cast<int64_t>(ggcube::L1_BUDGET)) {
                batched = false;
            }
        }
        const int64_t a1Cap = batched ? (SUPER * p.l1AElems) : this->l1AElems_;
        const int64_t b1Cap = batched ? (SUPER * p.l1BElems) : this->l1BElems_;
        AscendC::LocalTensor<DTYPE> a1(TPosition::A1, 0, a1Cap);
        // ⚠ A1/B1 是同一块 L1 的逻辑视角，LocalTensor 构造函数第二参为 L1 内偏移、单位是【字节】
        // （范式 mm32_probe.asc: b1(B1, aElems * sizeof(Op), bElems)）。两者都取 0 会互踩；第一版修复
        // 误传元素数（fp32 差 4 倍）仍互踩——20260914 T=1 实证 A=0 仍产出非零。按 512B 对齐排 A 之后。
        const int64_t b1OffBytes = (a1Cap * static_cast<int64_t>(sizeof(DTYPE)) + 511) / 512 * 512;
        AscendC::LocalTensor<DTYPE> b1(TPosition::B1, b1OffBytes, b1Cap);
        AscendC::LocalTensor<DTYPE> a2(TPosition::A2, 0, this->l0AElems_);
        AscendC::LocalTensor<DTYPE> b2(TPosition::B2, 0, this->l0BElems_);
        AscendC::LocalTensor<float> c(TPosition::CO1, 0, this->l0CElems_);

        const int64_t mTiles = (mExt + p.mStep - 1) / p.mStep;
        const int64_t nTiles = (nExt + p.nStep - 1) / p.nStep;
        for (int64_t mt = 0; mt < mTiles; ++mt) {
            const int64_t mSub0 = mt * p.mStep;
            const int64_t mSubRaw = (mExt - mSub0 < p.mStep) ? (mExt - mSub0) : p.mStep;
            // fp32 Mmad 的 m<16 分形语义未实测（范式仅实测 fp16 m=2 与 m=16/64），为落在实测包络内，
            // 装载/Mmad 恒按 16 行分形整装（GM pad 行读越界只进入 workspace 相邻段，合法且不被泄出），
            // Fixpipe 仅泄出 mSubRaw 个真实行。
            const int64_t mSub = (mSubRaw + ggcube::CUBE_BLOCK - 1) / ggcube::CUBE_BLOCK * ggcube::CUBE_BLOCK;
            for (int64_t nt = 0; nt < nTiles; ++nt) {
                const int64_t nSub0 = nt * p.nStep;
                const int64_t nSub = (nExt - nSub0 < p.nStep) ? (nExt - nSub0) : p.nStep;
                // ⚠ N 侧补满 16 对齐: nSub 非 16 整除时 Nd2Nz 装出半块 NZ n-block, 后续 Mmad 按
                // CeilAlign(n,16) 计算并经 Fixpipe 泄出陈旧 L1 列(H=520: 3H=1560 尾 nSub=24 →
                // C 列[1552,1560) 全垃圾, 507015/rel0.59 实证; HEAD 存量 bug)。
                const int64_t nLd0 = (nSub + ggcube::CUBE_BLOCK - 1) / ggcube::CUBE_BLOCK * ggcube::CUBE_BLOCK;
                if (pipelined && !batched && p.K > p.kChunk && this->H <= 256) {
                    // R26 门: H>256 实证 L1 error(dgate 大 K/N 形状, 8427bba48 实证)——回退原路径。
                    // R26: 深度-1 流水——L1 双缓冲(消 MTE1→MTE2 WAR 边) + CopyIn(c+1) 预发射(与
                    // Mmad(c) 重叠, MTE2/M 不同管不同存) + Mmad 后窄事件 WaitMToMte1(R20 dW 路径
                    // 已证安全)。单 MTE2 在飞——避开 R20 批装载多描述符突发的未解管线 bug。
                    const int64_t aBuf = p.l1AElems, bBuf = p.l1BElems;
                    const int64_t dS = static_cast<int64_t>(sizeof(DTYPE));
                    const int64_t bOff2 = (2 * aBuf * dS + 511) / 512 * 512;
                    if (bOff2 + 2 * bBuf * dS <= static_cast<int64_t>(ggcube::L1_BUDGET)) {
                        LocalTensor<DTYPE> a1p(TPosition::A1, 0, 2 * aBuf);
                        LocalTensor<DTYPE> b1p(TPosition::B1, bOff2, 2 * bBuf);
                        int64_t chunkIdx = 0;
                        bool firstK = true;
                        {
                            const int64_t kSub = (p.K < p.kChunk) ? p.K : p.kChunk;
                            const int64_t kLoad = (kSub > ggcube::CUBE_BLOCK)
                                ? (kSub + ggcube::CUBE_BLOCK - 1) / ggcube::CUBE_BLOCK * ggcube::CUBE_BLOCK : kSub;
                            ggcube::CopyInNd2Nz<DTYPE>(a1p[0], aGm[(m0 + mSub0) * aRowPitch], mSub, kSub, aRowPitch,
                                                       mSub);
                            ggcube::CopyInNd2Nz<DTYPE>(b1p[0], bGm[n0 + nSub0], kLoad, nLd0, bRowPitch, kLoad);
                        }
                        for (int64_t k0 = 0; k0 < p.K; k0 += p.kChunk) {
                            const int64_t kSub = (p.K - k0 < p.kChunk) ? (p.K - k0) : p.kChunk;
                            const int64_t kLoad = (kSub > ggcube::CUBE_BLOCK)
                                ? (kSub + ggcube::CUBE_BLOCK - 1) / ggcube::CUBE_BLOCK * ggcube::CUBE_BLOCK : kSub;
                            ggsync::WaitMte2ToMte1();
                            if (chunkIdx > 0) {
                                // Mmad(c-1) 完成后 Split(c) 才可写 L0(L0B 无双缓冲, 64KB 满)。
                                // PIPE_ALL 在此处不抵消预发射: CopyIn(c) 已于上迭代底部发出,
                                // 与 Mmad(c-1) 在 MTE2/M 两管上重叠完成。
                                // ⚠ 窄事件 WaitMToMte1 于本位置实证 507015(附五同源), 禁用。
                                PipeBarrier<PIPE_ALL>();
                            }
                            const int64_t cur = (chunkIdx % 2) * aBuf;
                            const int64_t curB = (chunkIdx % 2) * bBuf;
                            ggcube::SplitA<DTYPE>(a2, a1p[cur], mSub, kSub);
                            ggcube::SplitB<DTYPE>(b2, b1p[curB], kLoad, nSub);
                            ggsync::WaitMte1ToM();
                            if (firstK) {
                                ggcube::MmadPlain<float, DTYPE, DTYPE>(c, a2, b2, mSub, nSub, kSub);
                                firstK = false;
                            } else {
                                ggcube::MmadAccum<float, DTYPE, DTYPE>(c, a2, b2, mSub, nSub, kSub);
                            }
                            if (k0 + p.kChunk < p.K) {
                                const int64_t kSubN = (p.K - k0 - p.kChunk < p.kChunk)
                                    ? (p.K - k0 - p.kChunk) : p.kChunk;
                                const int64_t kLoadN = (kSubN > ggcube::CUBE_BLOCK)
                                    ? (kSubN + ggcube::CUBE_BLOCK - 1) / ggcube::CUBE_BLOCK * ggcube::CUBE_BLOCK
                                    : kSubN;
                                const int64_t nxt = ((chunkIdx + 1) % 2) * aBuf;
                                const int64_t nxtB = ((chunkIdx + 1) % 2) * bBuf;
                                ggcube::CopyInNd2Nz<DTYPE>(a1p[nxt],
                                                           aGm[(m0 + mSub0) * aRowPitch + k0 + p.kChunk], mSub, kSubN,
                                                           aRowPitch, mSub);
                                ggcube::CopyInNd2Nz<DTYPE>(b1p[nxtB],
                                                           bGm[(k0 + p.kChunk) * bRowPitch + n0 + nSub0], kLoadN,
                                                           nLd0, bRowPitch, kLoadN);
                            }
                            ++chunkIdx;
                        }
                    } else {
                        goto vanillaKLoop;
                    }
                    goto gemmDone;
                }
                if (batched) {
                    // R20: 超块批量装载 —— SUPER 个 chunk 的 A/B 一次连发(MTE2 发射共享延迟) +
                    // 单次 WaitMte2ToMte1, 子循环内零 MTE2/零 MTE2 等待; Mmad 后窄事件(M→MTE1),
                    // 超块尾补 MTE1→MTE2(护下一超块 L1 重写)。终轮 GEMM(K=TS=6400, kChunk 被
                    // L0B 压至 16 → 400 次串行 MTE2 等待)的喂给瓶颈解法。
                    bool firstK = true;
                    for (int64_t sc0 = 0; sc0 < p.K; sc0 += p.kChunk * SUPER) {
                        int64_t nSc = (p.K - sc0 + p.kChunk - 1) / p.kChunk;
                        nSc = (nSc < SUPER) ? nSc : SUPER;
                        for (int64_t ci = 0; ci < nSc; ++ci) {
                            const int64_t k0 = sc0 + ci * p.kChunk;
                            const int64_t kSub = (p.K - k0 < p.kChunk) ? (p.K - k0) : p.kChunk;
                            const int64_t kLoad = (kSub > ggcube::CUBE_BLOCK)
                                ? (kSub + ggcube::CUBE_BLOCK - 1) / ggcube::CUBE_BLOCK * ggcube::CUBE_BLOCK
                                : kSub;
                            ggcube::CopyInNd2Nz<DTYPE>(a1[ci * p.l1AElems],
                                                       aGm[(m0 + mSub0) * aRowPitch + k0], mSub, kSub, aRowPitch,
                                                       mSub);
                            ggcube::CopyInNd2Nz<DTYPE>(b1[ci * p.l1BElems], bGm[k0 * bRowPitch + n0 + nSub0],
                                                       kLoad, nLd0, bRowPitch, kLoad);
                        }
                        ggsync::WaitMte2ToMte1();
                        for (int64_t ci = 0; ci < nSc; ++ci) {
                            const int64_t k0 = sc0 + ci * p.kChunk;
                            const int64_t kSub = (p.K - k0 < p.kChunk) ? (p.K - k0) : p.kChunk;
                            const int64_t kLoad = (kSub > ggcube::CUBE_BLOCK)
                                ? (kSub + ggcube::CUBE_BLOCK - 1) / ggcube::CUBE_BLOCK * ggcube::CUBE_BLOCK
                                : kSub;
                            ggcube::SplitA<DTYPE>(a2, a1[ci * p.l1AElems], mSub, kSub);
                            ggcube::SplitB<DTYPE>(b2, b1[ci * p.l1BElems], kLoad, nSub);
                            ggsync::WaitMte1ToM();
                            if (firstK) {
                                ggcube::MmadPlain<float, DTYPE, DTYPE>(c, a2, b2, mSub, nSub, kSub);
                                firstK = false;
                            } else {
                                ggcube::MmadAccum<float, DTYPE, DTYPE>(c, a2, b2, mSub, nSub, kSub);
                            }
                            // ⚠ M→MTE1 窄事件在 MIX AIC 语境实证必坏(与 MTE1→MTE2 同病,
                            // R22/R23 dgate 批装载"确定性坏根因未定位"即此): 换全栅栏。
                            PipeBarrier<PIPE_ALL>();
                        }
                        PipeBarrier<PIPE_ALL>();   // 超块尾全栅栏(MTE1→MTE2 边: 范式实证窄事件在此 MIX AIC 语境必坏, R20 dx 复现)
                    }
                } else {
                vanillaKLoop:
                for (int64_t k0 = 0; k0 < p.K; k0 += p.kChunk) {
                    const int64_t kSub = (p.K - k0 < p.kChunk) ? (p.K - k0) : p.kChunk;
                    // B 侧装载 K 填充到 16 倍数：范式 SplitB 的 L1 布局公式仅在被 16 整除的 K 上实测
                    // （k=32/64/128/256）；非整除 K（如 3H=24、TS=21）的分组跨步落在未测区。
                    // Mmad 仍用真实 kSub——"k 恰好按值采用，pad 通道不贡献"（范式实测）。
                    // ⚠ 仅 k>16 时填充：k≤16 的单分形形态已被小 TS 用例实测通过；若强制 16 对齐，
                    // 大 N（如 H=2048 → kChunk 被 L0B 预算压至 8）时 L0B 足迹 n16*k16*dsize 会
                    // 突破 64KB——H2048 族 0.25% 元素失配实证（20260914）。
                    const int64_t kLoad = (kSub > ggcube::CUBE_BLOCK)
                        ? (kSub + ggcube::CUBE_BLOCK - 1) / ggcube::CUBE_BLOCK * ggcube::CUBE_BLOCK
                        : kSub;
                    // GM -> L1（NZ）：srcDValue = 行起点距（元素，实现内部转 gap）
                    ggcube::CopyInNd2Nz<DTYPE>(a1, aGm[(m0 + mSub0) * aRowPitch + k0], mSub, kSub, aRowPitch, mSub);
                    ggcube::CopyInNd2Nz<DTYPE>(b1, bGm[k0 * bRowPitch + n0 + nSub0], kLoad, nLd0, bRowPitch, kLoad);
                    ggsync::WaitMte2ToMte1();
                    // L1 -> L0A/L0B
                    ggcube::SplitA<DTYPE>(a2, a1, mSub, kSub);
                    ggcube::SplitB<DTYPE>(b2, b1, kLoad, nSub);
                    ggsync::WaitMte1ToM();
                    if (k0 == 0) {
                        ggcube::MmadPlain<float, DTYPE, DTYPE>(c, a2, b2, mSub, nSub, kSub);
                    } else {
                        ggcube::MmadAccum<float, DTYPE, DTYPE>(c, a2, b2, mSub, nSub, kSub);
                    }
                    PipeBarrier<PIPE_ALL>();
                }
                }
                gemmDone:
                ggsync::WaitMToFix();
                ggcube::FixpipeL0CToGm(cGm[(m0 + mSub0) * cRowPitch + n0 + nSub0], c, mSubRaw, nSub, cRowPitch);
                ggsync::WaitFixToM();
            }
        }
    }

    // -------------------------------------------------------------------------------------------
    // AIC 主流程：时间逆向循环（簇局部 dgate）+ 批量三路 GEMM
    // -------------------------------------------------------------------------------------------
    __aicore__ inline int64_t VecRowStart(int64_t aivIdx)
    {
        const int64_t blockDim = static_cast<int64_t>(GetBlockNum()) * AIV_PER_AIC;
        const int64_t bPerCore = (this->B + blockDim - 1) / blockDim;
        const int64_t rem = this->B % blockDim;
        if (rem == 0) {
            return aivIdx * bPerCore;
        }
        if (aivIdx < rem) {
            return aivIdx * bPerCore;
        }
        return rem * bPerCore + (aivIdx - rem) * (bPerCore - 1);
    }

    __aicore__ inline int64_t VecRowCount(int64_t aivIdx)
    {
        const int64_t blockDim = static_cast<int64_t>(GetBlockNum()) * AIV_PER_AIC;
        const int64_t bPerCore = (this->B + blockDim - 1) / blockDim;
        const int64_t rem = this->B % blockDim;
        int64_t cnt = (rem == 0) ? bPerCore : ((aivIdx < rem) ? bPerCore : bPerCore - 1);
        int64_t start = VecRowStart(aivIdx);
        if (start >= this->B) {
            return 0;
        }
        if (start + cnt > this->B) {
            cnt = this->B - start;
        }
        return cnt;
    }

    // 逐步 dgateMM：AIC c 负责 AIV(2c)/AIV(2c+1) 的行区（簇局部依赖，V2C 栅栏即完备）
    __aicore__ inline void DgateStep(int64_t tIdx)
    {
        const int64_t cluster = static_cast<int64_t>(GetBlockIdx());
        const int64_t aiv0 = cluster * AIV_PER_AIC;
        const int64_t r0 = VecRowStart(aiv0);
        const int64_t r1 = VecRowStart(aiv0 + 1) + VecRowCount(aiv0 + 1);
        int64_t mExt = r1 - r0;
        if (r0 >= this->B || mExt <= 0) {
            return;
        }
        if (r0 + mExt > this->B) {
            mExt = this->B - r0;
        }

        const bool isReverse = (this->tiling->direction != 0);
        const int64_t gateIdx = isReverse ? (this->T - 1 - tIdx) : tIdx;
        int64_t aBase;
        if (this->tiling->isSeqLength) {
            int64_t compactRow = this->GetCompactRowOffset(gateIdx);
            aBase = compactRow * this->H * GRU_GATE_SIZE;
            int64_t curBatch = this->inputGm.batchSizesGm.GetValue(gateIdx);
            if (r0 >= curBatch) {
                return;
            }
            if (r0 + mExt > curBatch) {
                mExt = curBatch - r0;
            }
        } else {
            aBase = gateIdx * this->B * this->H * GRU_GATE_SIZE;
        }

        GlobalTensor<DTYPE> aGm = this->workGm.dGhGm[aBase + r0 * this->H * GRU_GATE_SIZE];
        GlobalTensor<float> cGm = this->dhPrevF32Gm[r0 * this->H];
        // R22/R23 已回退: dgate 批装载(SUPER>=2)在三组实验中确定性坏(输入源/工作区中转源均然,
        // dW 同码独过, 根因未定位——kChunk>=64 或 T 循环语境相关); T 循环 GEMM 维持逐 chunk。
        RunGemmTiles(this->dgatePlan, aGm, this->H * GRU_GATE_SIZE, this->inputGm.wHiddenGm, this->H, cGm, this->H,
                     0, 0, mExt, this->H, false, true);   // R26: 深度-1 流水
    }

    __aicore__ inline void RunDxGemm()
    {
        const int64_t blockIdx = static_cast<int64_t>(GetBlockIdx());
        const int64_t numClusters = static_cast<int64_t>(GetBlockNum());
        const int64_t TS = this->totalSteps_;
        const int64_t bandTS = (TS + numClusters - 1) / numClusters;
        const int64_t dx0 = blockIdx * bandTS;
        if (dx0 < TS) {
            const int64_t dxExt = (TS - dx0 < bandTS) ? TS - dx0 : bandTS;
            RunGemmTiles(this->dxPlan, this->workGm.dGiGm, this->H * GRU_GATE_SIZE, this->inputGm.wInputGm, this->I,
                         this->dxF32Gm, this->I, dx0, 0, dxExt, this->dxPlan.N, false);
        }
    }

    __aicore__ inline void RunDwGmms()
    {
        // dW^T 重排(不变量 #11 B 侧): dwIh^T[I,3H] = xT[I,TS] @ dGi[TS,3H]
        //                            dwHh^T[H,3H] = hPrevT[H,TS] @ dGh[TS,3H]
        // B 侧 dGi/dGh ND 直载白拿转置; A 侧为小转置 xT/hPrevT(6x/3x 体积↓)。
        const int64_t blockIdx = static_cast<int64_t>(GetBlockIdx());
        const int64_t numClusters = static_cast<int64_t>(GetBlockNum());
        const int64_t TS = this->totalSteps_;
        {
            const int64_t M = this->I;
            // ⚠ M<8 同转置缺陷: activeClusters=0 → dW GEMM 整体跳过(I=7 实证)。
            int64_t activeClusters = (numClusters < M / 8) ? numClusters : (M / 8);
            activeClusters = (activeClusters < 1) ? 1 : activeClusters;
            const int64_t band = (activeClusters > 0) ? (M + activeClusters - 1) / activeClusters : M;
            const int64_t m0 = (blockIdx < activeClusters) ? blockIdx * band : M;
            if (m0 < M) {
                const int64_t mExt = (M - m0 < band) ? (M - m0) : band;
                RunGemmTiles(this->dwIhPlan, this->xTGm, TS, this->workGm.dGiGm, this->H * GRU_GATE_SIZE,
                             this->dwIF32Gm, this->H * GRU_GATE_SIZE, m0, 0, mExt, this->dwIhPlan.N, true);
            }
        }
        {
            const int64_t M = this->H;
            int64_t activeClusters = (numClusters < M / 8) ? numClusters : (M / 8);
            activeClusters = (activeClusters < 1) ? 1 : activeClusters;   // M<8 同上
            const int64_t band = (activeClusters > 0) ? (M + activeClusters - 1) / activeClusters : M;
            const int64_t m0 = (blockIdx < activeClusters) ? blockIdx * band : M;
            if (m0 < M) {
                const int64_t mExt = (M - m0 < band) ? (M - m0) : band;
                RunGemmTiles(this->dwHhPlan, this->hPrevTGm, TS, this->workGm.dGhGm, this->H * GRU_GATE_SIZE,
                             this->dwHF32Gm, this->H * GRU_GATE_SIZE, m0, 0, mExt, this->dwHhPlan.N, true);
            }
        }
    }

    __aicore__ inline void CubeProcess()
    {
        const bool hasRows = VecRowCount(static_cast<int64_t>(GetBlockIdx()) * AIV_PER_AIC) > 0 ||
                             VecRowCount(static_cast<int64_t>(GetBlockIdx()) * AIV_PER_AIC + 1) > 0;
        // 时间逆向循环：每步一轮 V->C（消费一次）+ 一轮 C->V（set 一次）——轮次静态配对
        for (int64_t tIdx = this->T - 1; tIdx >= 0; tIdx--) {
            ggsync::CubeWaitVec();
            if (hasRows) {
                this->DgateStep(tIdx);
            }
            // Fixpipe 的 GM 写在指令退休后仍可能在 write buffer 中未落地；C2V 置位（PIPE_FIX）
            // 只等指令退休。置位前全停排空，保证消费者（AIV MTE2 读）看到最终数据。
            PipeBarrier<PIPE_ALL>();
            ggsync::CubeSignalVec();
        }
        // 终轮拆两段（dx 重叠转置）:
        //   V2C #1 —— T 循环全部 dGi/dGh 已齐(SyncAll 后), 先跑 dx GEMM(只读 dGi 原布局,
        //             不依赖转置)与 AIV 的 TransposeGiGhT 并行
        //   V2C #2 —— 转置完成后跑 dW 两路(需 dGiT/dGhT)
        ggsync::CubeWaitVec();
        this->RunDxGemm();          // dx = dGi x w_ih —— 与 AIV 转置重叠(V2C#1)
        ggsync::CubeWaitVec2();     // V2C#2: 本簇 xT/hPrevT 就绪
        this->RunDwGmms();          // dwIh/dwHh —— 需转置产物
        PipeBarrier<PIPE_ALL>();
        ggsync::CubeSignalVec();
    }

    // -------------------------------------------------------------------------------------------
    // AIV 主流程
    // -------------------------------------------------------------------------------------------
    __aicore__ inline void DcciStepSlices(int64_t tIdx)
    {
        const bool isReverse = (this->tiling->direction != 0);
        const int64_t gateIdx = isReverse ? (this->T - 1 - tIdx) : tIdx;
        int64_t mStart = 0, mCnt = 0;
        if (!this->GetCoreRows(mStart, mCnt)) {
            return;
        }
        const int64_t cols3H = this->H * GRU_GATE_SIZE;
        if (this->tiling->isSeqLength) {
            int64_t compactRow = this->GetCompactRowOffset(gateIdx);
            int64_t curBatch = this->inputGm.batchSizesGm.GetValue(gateIdx);
            if (mStart >= curBatch) {
                return;
            }
            if (mStart + mCnt > curBatch) {
                mCnt = curBatch - mStart;
            }
            GlobalTensor<DTYPE> gi;
            gi.SetGlobalBuffer(this->workGm.dGiGm.GetPhyAddr((compactRow + mStart) * cols3H), mCnt * cols3H);
            DataCacheCleanAndInvalid<DTYPE, AscendC::CacheLine::ENTIRE_DATA_CACHE>(gi);
            GlobalTensor<DTYPE> gh;
            gh.SetGlobalBuffer(this->workGm.dGhGm.GetPhyAddr((compactRow + mStart) * cols3H), mCnt * cols3H);
            DataCacheCleanAndInvalid<DTYPE, AscendC::CacheLine::ENTIRE_DATA_CACHE>(gh);
            // R21: hp DCCI 移入 ProcessVectorTail(GEMM 窗口)
        } else {
            GlobalTensor<DTYPE> gi;
            gi.SetGlobalBuffer(this->workGm.dGiGm.GetPhyAddr((gateIdx * this->B + mStart) * cols3H),
                               mCnt * cols3H);
            DataCacheCleanAndInvalid<DTYPE, AscendC::CacheLine::ENTIRE_DATA_CACHE>(gi);
            GlobalTensor<DTYPE> gh;
            gh.SetGlobalBuffer(this->workGm.dGhGm.GetPhyAddr((gateIdx * this->B + mStart) * cols3H),
                               mCnt * cols3H);
            DataCacheCleanAndInvalid<DTYPE, AscendC::CacheLine::ENTIRE_DATA_CACHE>(gh);
            // R21: hp DCCI 移入 ProcessVectorTail(GEMM 窗口)
        }
        if (!this->DhPrevUbPath()) {   // R17: 快路径下 dhFromHGm 无 GM 读者(Accumulate 直取 UB)
            GlobalTensor<DTYPE> dhf;
            dhf.SetGlobalBuffer(this->workGm.dhFromHGm.GetPhyAddr(mStart * this->H), mCnt * this->H);
            DataCacheCleanAndInvalid<DTYPE, AscendC::CacheLine::ENTIRE_DATA_CACHE>(dhf);
        }
    }

    __aicore__ inline void VecProcess()
    {
        if (this->tiling->isSeqLength) {
            this->InitDhPrev();
        }
        // 时间逆向循环：每步一轮 V->C + 一轮 C->V（双 AIV 都 set / AIC 消费一次；轮次静态配对）
        for (int64_t tIdx = this->T - 1; tIdx >= 0; tIdx--) {
            this->ProcessVector(tIdx);
            this->DcciStepSlices(tIdx);   // 纪律 5：dGi/dGh 刷新(hp 已移入 Tail 的 GEMM 窗口)
            ggsync::VecSignalCube();      // V->C（栅栏语义：双 AIV set，AIC 消费一次）
            // R21: GEMM 窗口——StoreHPrev + hp DCCI + 门/dy 预取移入(原挂 V2C 前串行链, ~2-3us/步);
            // 其 MTE2/MTE3 在 C2V 等待期间异步排空
            this->ProcessVectorTail(tIdx);
            ggsync::VecWaitCube();        // C->V（dhPrevF32 就绪）。非模板 wait 默认 PIPE_S＝发射流，
                                          // 等待本身阻塞本核后续全部发射，原随后的 PIPE_ALL 冗余，移除。
            this->AccumulateDhPrev(tIdx);
            SyncAll();                    // WAR 栅栏恢复（R6b 在 HEAD 上 B=8 实证失败——疑似 v8 真根因）
        }
        // ⚠ T 循环后必须一道全栅栏：TransposeGiGhT 按列带转置、读全部 TS 行——跨簇消费
        // 所有 AIV 的逐步 dGi/dGh 写出（B=8 小形状删除后 dW 两路错、B=64 竞态侥幸通过，
        // grad_check 实证）。逐步 DCCI 已保证可见性，此处只补完成序。
        SyncAll();
        ggsync::VecSignalCube();          // V2C#1(FLAG 9): dGi/dGh 全局齐, AIC 先跑 dx(与转置重叠)
        this->TransposeGiGhT();
        // ⚠ 转置尾部 DCCI(缓存清刷)不在 V2C#2 的 PIPE_MTE3 定序内——flag 抢跑 cache clean,
        // AIC 读到未刷写的 xT/hPrevT(B=8 小数据滞留 write buffer, rel~0.11 确定性错)。
        PipeBarrier<PIPE_ALL>();
        ggsync::VecSignalCube2();         // V2C#2(FLAG 10, 独立 ID): 本簇转置完成, AIC 跑本簇 dW GEMMs
        // 与 dW GEMMs 重叠: StoreDhPrev(读 dhPrevWs) + BiasReduce(读 dGi/dGh) 只依赖
        // T 循环产出, 不依赖 GEMM 输出 —— 原在 C2V 后串行, 白等 AIC GEMM 时间
        this->StoreDhPrev();
        if (this->tiling->isBias == 1) {
            int64_t rows = this->totalSteps_;
            int64_t cols = this->H * GRU_GATE_SIZE;
            this->ProcessBiasReduce(this->workGm.dGiGm, this->outputGm.dbInputGm, rows, cols);
            this->ProcessBiasReduce(this->workGm.dGhGm, this->outputGm.dbHiddenGm, rows, cols);
        }
        ggsync::VecWaitCube();            // 终轮 C->V（本簇 AIC 的 GEMM 完成）
        PipeBarrier<PIPE_ALL>();
        // ⚠ dW 两路 convert 行带在 N 维（cols3H）而 GEMM M 带在 M 维——簇 c 的 convert 读 dwIF32/
        // dwHF32 全部 M 行（跨簇产物），仅本簇 C2V 不足。AIV 间 SyncAll：各 AIV 为本簇 AIC 完成背书，
        // 全员通过即全簇 GEMM 完成（周期 28 零行实证：GEMM 输出正确但 convert 读到未写区）。
        SyncAll();
        this->ConvertOutputs();
    }

    __aicore__ inline int64_t GetCompactRowOffset(int64_t seqIdx)
    {
        int64_t offset = 0;
        for (int64_t i = 0; i < seqIdx; i++) {
            offset += this->inputGm.batchSizesGm.GetValue(i);
        }
        return offset;
    }

    __aicore__ inline bool GetCoreRows(int64_t& mStart, int64_t& mCnt)
    {
        int64_t blockDim = static_cast<int64_t>(GetBlockNum()) * AIV_PER_AIC;
        int64_t B_per_core = (this->B + blockDim - 1) / blockDim;
        int64_t rem = this->B % blockDim;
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
        return (mCnt > 0 && mStart < this->B);
    }

#include "gru_grad_a5_vector.h"

private:
    struct InputGm {
        __aicore__ inline InputGm() = default;
        GlobalTensor<DTYPE> xGm;
        GlobalTensor<DTYPE> wInputGm;
        GlobalTensor<DTYPE> wHiddenGm;
        GlobalTensor<DTYPE> outputHGm;
        GlobalTensor<DTYPE> dyGm;
        GlobalTensor<DTYPE> dhGm;
        GlobalTensor<DTYPE> initHGm;
        GlobalTensor<DTYPE> resetGateGm;
        GlobalTensor<DTYPE> updateGateGm;
        GlobalTensor<DTYPE> newGateGm;
        GlobalTensor<DTYPE> hNGm;
        GlobalTensor<int64_t> batchSizesGm;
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
        GlobalTensor<DTYPE> dGhGm;
        GlobalTensor<DTYPE> dGiGm;
        GlobalTensor<DTYPE> hPrevWsGm;
        GlobalTensor<DTYPE> xRevWsGm;
        GlobalTensor<DTYPE> dhPrevWsGm;
        GlobalTensor<DTYPE> dhFromHGm;
    };

    InputGm inputGm;
    OutputGm outputGm;
    WorkGm workGm;
    // A5 扩展 workspace
    GlobalTensor<DTYPE> xTGm;
    GlobalTensor<DTYPE> hPrevTGm;
    GlobalTensor<float> dhPrevF32Gm;
    GlobalTensor<float> dwIF32Gm;
    GlobalTensor<float> dwHF32Gm;
    GlobalTensor<float> dxF32Gm;

    TBuf<TPosition::VECCALC> vbGradH, vbHPrev, vbReset, vbUpdate, vbNew, vbHN, vbDHPrevFromH;
    TBuf<TPosition::VECCALC> vbTmp, vbTmp2, vbTmp3;
    TBuf<TPosition::VECCALC> vbGate;
    // 门平面预取双缓冲(下一拍 r/z/n/hn/hPrev)
    TBuf<TPosition::VECCALC> vbNReset, vbNUpdate, vbNNew, vbNHN, vbNHPrev;
    LocalTensor<float> ubGradH, ubHPrev, ubReset, ubUpdate, ubNew, ubHN, ubDHPrevFromH;
    LocalTensor<float> ubTmp, ubTmp2, ubTmp3;
    LocalTensor<float> ubGate;
    LocalTensor<float> ubNReset, ubNUpdate, ubNNew, ubNHN, ubNHPrev;
    LocalTensor<float> ubNDy;  // R17: dy 预取(复用 ubNHPrev 槽位)
    bool gatesPrefetched{false};  // 门平面预取单次消费标志

    const GruGradTilingData* tiling{nullptr};
    int64_t T{0};
    int64_t B{0};
    int64_t H{0};
    int64_t I{0};
    int64_t vecBTile_{0};
    int64_t vecHTile_{0};
    int64_t allocLength{DEFAULT_UB_BUF_ELEMENTS};
    int64_t totalSteps_{0};
    int64_t alignPara{ALIGN_32B_FP32};
    int64_t alignMask{ALIGN_32B_FP32_MASK};

    GGemmPlan dgatePlan;
    GGemmPlan dwIhPlan;
    GGemmPlan dwHhPlan;
    GGemmPlan dxPlan;
    int64_t l1AElems_{0};
    int64_t l1BElems_{0};
    int64_t l0AElems_{0};
    int64_t l0BElems_{0};
    int64_t l0CElems_{0};
};

#endif // _GRU_GRAD_A5_KERNEL_H_
