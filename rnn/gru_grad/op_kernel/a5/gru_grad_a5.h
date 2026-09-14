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
 *    AIV: ProcessVector(t) -> SyncAll -> DCCI(本核步切片) -> V2C -> C2V wait -> Accumulate -> SyncAll
 *    AIC: V2C wait -> DgateStep(t)（簇局部行区） -> C2V set
 *  终轮：AIV TransposeGiGhT -> SyncAll -> V2C；AIC 批量三路 GEMM -> C2V。
 *  dgate 的 M 切分与 Vector 行切分（GetCoreRows）同构，使每步数据依赖收缩到簇内；
 *  V->C 前的 SyncAll（AIV 网格栅栏）额外保证跨簇切片齐（防御性，纪律 1/3）。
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
        setD(dGiTGm, ws, off, TS * H * GRU_GATE_SIZE);
        off += TS * H * GRU_GATE_SIZE * dSize;
        setD(dGhTGm, ws, off, TS * H * GRU_GATE_SIZE);
        off += TS * H * GRU_GATE_SIZE * dSize;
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

    // -------------------------------------------------------------------------------------------
    // GEMM 计划：从四路 TCubeTiling 消费分块参数（M/N/singleCoreM/singleCoreN/baseM/baseN/usedCoreNum），
    // 并按 L0C/L1 预算反推子 tile 步长与 K 分块。depthA1/depthB1 已由 host 钳制（raw 路径不消费
    // TPipe 槽位，字段仅作语义不变量保留）。
    // -------------------------------------------------------------------------------------------
    __aicore__ inline int64_t AlignDown16(int64_t v) { return v < 16 ? 16 : (v / 16) * 16; }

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
        BuildOnePlan(this->dwIhPlan, this->tiling->dwIhMMParam);
        BuildOnePlan(this->dwHhPlan, this->tiling->dwHhMMParam);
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
                                        int64_t cRowPitch, int64_t m0, int64_t n0, int64_t mExt, int64_t nExt)
    {
        if (mExt <= 0 || nExt <= 0) {
            return;
        }
        AscendC::LocalTensor<DTYPE> a1(TPosition::A1, 0, this->l1AElems_);
        // ⚠ A1/B1 是同一块 L1 的逻辑视角，LocalTensor 构造函数第二参为 L1 内偏移、单位是【字节】
        // （范式 mm32_probe.asc: b1(B1, aElems * sizeof(Op), bElems)）。两者都取 0 会互踩；第一版修复
        // 误传元素数（fp32 差 4 倍）仍互踩——20260914 T=1 实证 A=0 仍产出非零。按 512B 对齐排 A 之后。
        const int64_t b1OffBytes = (this->l1AElems_ * static_cast<int64_t>(sizeof(DTYPE)) + 511) / 512 * 512;
        AscendC::LocalTensor<DTYPE> b1(TPosition::B1, b1OffBytes, this->l1BElems_);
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
                    ggcube::CopyInNd2Nz<DTYPE>(b1, bGm[k0 * bRowPitch + n0 + nSub0], kLoad, nSub, bRowPitch, kLoad);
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
        RunGemmTiles(this->dgatePlan, aGm, this->H * GRU_GATE_SIZE, this->inputGm.wHiddenGm, this->H, cGm, this->H,
                     0, 0, mExt, this->H);
    }

    __aicore__ inline void RunBatchedGmms()
    {
        // 范式铁律（rnn-cv-sync-rounds.md §四）："轮数能塌缩的前提是没有数据跨 block"。C2V 是
        // 簇内信号：C 平面跨 block 分摊会让消费者被别的 block 的 C2V 提前放行（20260914 实证
        // dxOUT=[dW行0,行1,0,0]）。改用【行带分簇】：cluster c 独占 dwI/dwH 的 [c*band,(c+1)*band)
        // 行带与 dx 的行带——生产（转置/GEMM）与消费（回投）在同一簇内闭环，全 32 簇并行。
        // dGi/dGh/x/w 等读侧为输入或 AIV 步内写（终轮 V2C 前有全局 SyncAll 覆盖，逐任务 DCCI）。
        const int64_t blockIdx = static_cast<int64_t>(GetBlockIdx());
        const int64_t numClusters = static_cast<int64_t>(GetBlockNum());
        const int64_t M3H = this->H * GRU_GATE_SIZE;
        const int64_t band3H = (M3H + numClusters - 1) / numClusters;
        const int64_t m0 = blockIdx * band3H;
        if (m0 < M3H) {
            const int64_t mExt = (M3H - m0 < band3H) ? (M3H - m0) : band3H;
            // dw_ih = dGi^T[3H,TS] x x[TS,I] -> dwIF32[3H,I]
            RunGemmTiles(this->dwIhPlan, this->dGiTGm, this->totalSteps_, this->inputGm.xGm, this->I,
                         this->dwIF32Gm, this->I, m0, 0, mExt, this->dwIhPlan.N);
            // dw_hh = dGh^T[3H,TS] x hPrev[TS,H] -> dwHF32[3H,H]
            RunGemmTiles(this->dwHhPlan, this->dGhTGm, this->totalSteps_, this->workGm.hPrevWsGm, this->H,
                         this->dwHF32Gm, this->H, m0, 0, mExt, this->dwHhPlan.N);
        }
        // dx = dGi[TS,3H] x w_ih[3H,I] -> dxF32[TS,I]（行带沿 TS）
        const int64_t TS = this->totalSteps_;
        const int64_t bandTS = (TS + numClusters - 1) / numClusters;
        const int64_t dx0 = blockIdx * bandTS;
        if (dx0 < TS) {
            const int64_t dxExt = (TS - dx0 < bandTS) ? (TS - dx0) : bandTS;
            RunGemmTiles(this->dxPlan, this->workGm.dGiGm, M3H, this->inputGm.wInputGm, this->I,
                         this->dxF32Gm, this->I, dx0, 0, dxExt, this->dxPlan.N);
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
        // 终轮 V->C（AIV 侧 SyncAll 之后的栅栏，批量 GEMM 数据全局齐）
        ggsync::CubeWaitVec();
        this->RunBatchedGmms();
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
            GlobalTensor<DTYPE> hp;
            hp.SetGlobalBuffer(this->workGm.hPrevWsGm.GetPhyAddr((compactRow + mStart) * this->H), mCnt * this->H);
            DataCacheCleanAndInvalid<DTYPE, AscendC::CacheLine::ENTIRE_DATA_CACHE>(hp);
        } else {
            GlobalTensor<DTYPE> gi;
            gi.SetGlobalBuffer(this->workGm.dGiGm.GetPhyAddr((gateIdx * this->B + mStart) * cols3H),
                               mCnt * cols3H);
            DataCacheCleanAndInvalid<DTYPE, AscendC::CacheLine::ENTIRE_DATA_CACHE>(gi);
            GlobalTensor<DTYPE> gh;
            gh.SetGlobalBuffer(this->workGm.dGhGm.GetPhyAddr((gateIdx * this->B + mStart) * cols3H),
                               mCnt * cols3H);
            DataCacheCleanAndInvalid<DTYPE, AscendC::CacheLine::ENTIRE_DATA_CACHE>(gh);
            GlobalTensor<DTYPE> hp;
            hp.SetGlobalBuffer(this->workGm.hPrevWsGm.GetPhyAddr((gateIdx * this->B + mStart) * this->H),
                               mCnt * this->H);
            DataCacheCleanAndInvalid<DTYPE, AscendC::CacheLine::ENTIRE_DATA_CACHE>(hp);
        }
        GlobalTensor<DTYPE> dhf;
        dhf.SetGlobalBuffer(this->workGm.dhFromHGm.GetPhyAddr(mStart * this->H), mCnt * this->H);
        DataCacheCleanAndInvalid<DTYPE, AscendC::CacheLine::ENTIRE_DATA_CACHE>(dhf);
    }

    __aicore__ inline void VecProcess()
    {
        if (this->tiling->isSeqLength) {
            this->InitDhPrev();
        }
        // 时间逆向循环：每步一轮 V->C + 一轮 C->V（双 AIV 都 set / AIC 消费一次；轮次静态配对）
        for (int64_t tIdx = this->T - 1; tIdx >= 0; tIdx--) {
            this->ProcessVector(tIdx);
            SyncAll();                    // AIV 网格栅栏：步 t 全部切片齐（含无工作核，纪律 1）
            this->DcciStepSlices(tIdx);   // 纪律 5：生产者写 GM 后、set 前刷新
            ggsync::VecSignalCube();      // V->C（栅栏语义：双 AIV set，AIC 消费一次）
            ggsync::VecWaitCube();        // C->V（dhPrevF32 就绪）
            PipeBarrier<PIPE_ALL>();      // 纪律 4：wait 后、Accumulate 访存前
            this->AccumulateDhPrev(tIdx);
            SyncAll();                    // Accumulate 后 WAR 栅栏（dhPrevF32 下一步复用，纪律 6）
        }
        // dW 两路的 A 侧转置物化（硬件无 A 侧镜像载入，范式不变量 #11 的明码代价）
        this->TransposeGiGhT();
        SyncAll();
        ggsync::VecSignalCube();          // 终轮 V->C
        ggsync::VecWaitCube();            // 终轮 C->V（批量 GEMM 完成）
        PipeBarrier<PIPE_ALL>();
        this->StoreDhPrev();
        this->ConvertOutputs();
        if (this->tiling->isBias == 1) {
            int64_t rows = this->totalSteps_;
            int64_t cols = this->H * GRU_GATE_SIZE;
            this->ProcessBiasReduce(this->workGm.dGiGm, this->outputGm.dbInputGm, rows, cols);
            this->ProcessBiasReduce(this->workGm.dGhGm, this->outputGm.dbHiddenGm, rows, cols);
        }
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
    GlobalTensor<DTYPE> dGiTGm;
    GlobalTensor<DTYPE> dGhTGm;
    GlobalTensor<float> dhPrevF32Gm;
    GlobalTensor<float> dwIF32Gm;
    GlobalTensor<float> dwHF32Gm;
    GlobalTensor<float> dxF32Gm;

    TBuf<TPosition::VECCALC> vbGradH, vbHPrev, vbReset, vbUpdate, vbNew, vbHN, vbDHPrevFromH;
    TBuf<TPosition::VECCALC> vbTmp, vbTmp2, vbTmp3;
    TBuf<TPosition::VECCALC> vbGate;
    LocalTensor<float> ubGradH, ubHPrev, ubReset, ubUpdate, ubNew, ubHN, ubDHPrevFromH;
    LocalTensor<float> ubTmp, ubTmp2, ubTmp3;
    LocalTensor<float> ubGate;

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
