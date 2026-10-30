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
 * \file gru_grad.h
 * \brief GRU 反向 Kernel（dav_3510）—— 基础 API（裸 Mmad/Fixpipe）实现，GM 解耦形态。
 *
 * 架构要点：
 *  - GM 契约：12 输入 / 6 输出 / workspace 段序与 host 侧 GetWorkspaceSize 逐段一致
 *    （前五段输入 dtype + 尾段 fp32 扩展，见 gru_grad_tiling_arch35.cpp）。
 *  - 分块参数：四路 TCubeTiling（host 侧 MultiCoreMatmulTiling 产出）；depthA1/depthB1
 *    由 host 钳制为 2。
 *  - 无 KFC：不使用 matmul::Matmul / REGIST_MATMUL_OBJ / GetSysWorkSpacePtr。
 *  - 同步控制面见 gru_grad_sync.h：时间逆向每步一轮 V->C + C->V，轮次静态配对；
 *    跨簇消费者只有终轮批量 GEMM，由终轮 SyncAll 覆盖。
 *  - 四路 GEMM（C 恒 fp32，输出 dtype 回投由 AIV ConvertOutputs 承担）：
 *    dgateMM 逐步 [B,3H]x[3H,H]->[B,H]；dwIhMM 批量 [3H,TS]x[TS,I]（A=dGiT 转置物化）；
 *    dwHhMM 批量 [3H,TS]x[TS,H]（A=dGhT 物化）；dxMM 批量 [TS,3H]x[3H,I]->[TS,I]。
 */
#ifndef _GRU_GRAD_ARCH35_KERNEL_H_
#define _GRU_GRAD_ARCH35_KERNEL_H_

#include "kernel_operator.h"
#include "../gru_grad_tiling_data.h" // 公用 TilingData（struct GruGradTilingData + CutBatchTiling，本实现全量消费）
#include "gru_grad_sync.h"
#include "gru_grad_cube.h"

using namespace AscendC;

constexpr int64_t GRU_GATE_SIZE = 3;
constexpr int64_t GATE_IDX_RESET = 0;  // [r|z|n] staging 列区首门：reset 门
constexpr int64_t GATE_IDX_UPDATE = 1; // update 门
constexpr int64_t GATE_IDX_NEW = 2;    // new 门
constexpr int64_t AIV_PER_AIC = 2;
constexpr int64_t FLOAT_BYTES = 4;
constexpr int64_t DEFAULT_UB_BUF_ELEMENTS = 4096;
constexpr int64_t L1_ALIGN_BYTES = 512;      // L1/L0C 分形粒度对齐（512B）
constexpr int64_t DG_RESIDENT_MIN_RATIO = 4; // dgate B 侧驻留率至少 1/4 才值得切换
constexpr int64_t ALIGN_32B_FP32 = 8;        // UB fp32 tile 行距对齐（元素）
constexpr int64_t ALIGN_32B_FP32_MASK = 7;
constexpr int64_t BLOCK_BYTES = 32;           // DataCopyPad UB 侧 stride 单位（32B 块）
constexpr int64_t UB_TRANS_BUF_BYTES = 16384; // 转置 pass 的 UB tile 预算（ubTmp）
constexpr int64_t TRANS_GROUP = 16;           // 转置 pass 的 TS 维分组
constexpr int64_t TRANS_STRIP_COLS = 256;     // 条带 run 源行数（staged [8×256]=2048 elem 单次 Gather）
constexpr int64_t TRANS_TILE_COLS = 8;    // 转置列 tile 宽（8 列 fp32 = 32B 块，子带/条带分配粒度）
constexpr int64_t BAND_NUM = 2;           // 带化路径的 N 向等分带数（带宽 hAb=H/2）
constexpr int64_t BAND_H_ALIGN = 128;     // 带化域 H 对齐门槛：hAb=H/2 须 %VL==0 且 >=VL
constexpr int64_t DBUF_SLOTS = 2;         // L1/L0C 双缓冲（乒乓）槽位数
constexpr int64_t RESIDENT_MIN_SLOTS = 2; // dgate B 侧驻留最少槽位（scratch 交替需成对）

// ------------------------------------------------------------------------------------------------
// GateGradsVF —— 门梯度链 VF 寄存器级实现（同仓其他 RNN 类算子的
// __simd_vf__ + asc_vf_call；asc_vf_call 仅 __NPU_ARCH__==3510 展开，其他编译目标为空）。
// 数值与 基线 UB 链逐位一致（同 Sub/Mul 指令序、同操作数配对与舍入点）；
// 门控梯度链的 UB 访问块数显著降低，中间量驻留向量寄存器。
// ------------------------------------------------------------------------------------------------
template <typename T>
__simd_vf__ inline void GateGradsVF(__ubuf__ T* drpAddr,  // dst0: drp = dhn·hn·r·(1−r)
                                    __ubuf__ T* dzpAddr,  // dst1: dzp = A·(hp−n)·z
                                    __ubuf__ T* dhnAddr,  // dst2: dhn = A·(1−n²)
                                    __ubuf__ T* dghnAddr, // dst3: dGh_n = r·dhn
                                    __ubuf__ T* dhfhAddr, // dst4: dhFromH = gradH·z
                                    __ubuf__ T* gradHAddr, __ubuf__ T* zAddr, __ubuf__ T* nAddr, __ubuf__ T* hpAddr,
                                    __ubuf__ T* hnAddr, __ubuf__ T* rAddr, uint32_t count, uint32_t oneRepeatSize,
                                    uint16_t repeatTimes);

// ------------------------------------------------------------------------------------------------
// GateGradsScatterVF —— 该计算链 + [r|z|n] staging 布局直写（消除 6 次 UB→UB MTE2
// 装配与 V→M2→M3 双同步，串行链收敛为单 V→M3）。前置条件 hAligned % oneRepeatSize == 0
// （整拍无尾掩码，StoreAlign 地址恒 32B 对齐）；不满足走 原装配路径。
// dGi/dGh staging 各按行写 [drp|dzp|dhn] / [drp|dzp|dGh_n]（drp/dzp 同值双平面双写）；
// dhFromH 就地覆写 hp（chunk 内先载后存、跨 chunk 地址带不相交）。
// ------------------------------------------------------------------------------------------------
template <typename T>
__simd_vf__ inline void GateGradsScatterVF(__ubuf__ T* dGiAddr,    // dGi staging [bRows, 3hA]
                                           __ubuf__ T* dGhAddr,    // dGh staging [bRows, 3hA]
                                           __ubuf__ T* dhfhAddr,   // dhFromH 平面（就地覆写 hp）
                                           __ubuf__ T* hpSaveAddr, // hp 保留平面（Tail 消费免 GM 重读）
                                           __ubuf__ T* gradHAddr, __ubuf__ T* zAddr, __ubuf__ T* nAddr,
                                           __ubuf__ T* hpAddr, __ubuf__ T* hnAddr, __ubuf__ T* rAddr, uint32_t bRows,
                                           uint32_t hAligned, uint32_t oneRepeatSize);

// ------------------------------------------------------------------------------------------------
// GateGradsBandVF —— 带化 VF：gradH 折叠 + 全宽 staging 带列直写。
// 相对 GateGradsScatterVF：
//  - 输入 +3：gemmRes（本带 M2 装载于 ubTmp3，带紧凑 [rows, hAb]）、dy（ubNDy 带切片）、
//    dhFromH(t+1)（换出 ubGate 带切片——乒乓换出恰存上步输出，Tail 预取在其后覆写）
//  - 折叠 2 Add：gradH = (gemmRes + dhFromH) + dy（与现行 Accumulate+LoadGradH 同序，
//    IEEE 加法交换律保证逐位一致）后接同 15 算子链
//  - staging 全宽 [rows, 3hA]，本带只写列区 [g*H + bandOff, +hAb)（带间列区不相交，
//    M3 仍全宽单次——免 12 次窄 M3 重构）
//  - dhFromH(t) 就地写 ubHPrev 带列（hp(t) 本带已消费）；hp 保留带列同 scatter
// ------------------------------------------------------------------------------------------------
template <typename T>
__simd_vf__ inline void GateGradsBandVF(__ubuf__ T* dGiAddr,     // dGi staging 全宽 [bRows, 3hA]
                                        __ubuf__ T* dGhAddr,     // dGh staging 全宽 [bRows, 3hA]
                                        __ubuf__ T* dhfhOutAddr, // dhFromH(t) 带写出（ubHPrev 带列就地）
                                        __ubuf__ T* hpSaveAddr,  // hp 保留带写（ubDHPrevFromH）
                                        __ubuf__ T* gemmResAddr, // gemmRes 带紧凑 [bRows, hAb]
                                        __ubuf__ T* dyAddr, __ubuf__ T* dhfhInAddr, __ubuf__ T* zAddr,
                                        __ubuf__ T* nAddr, __ubuf__ T* hpAddr, __ubuf__ T* hnAddr, __ubuf__ T* rAddr,
                                        uint32_t bRows, uint32_t hA, uint32_t hAb, uint32_t bandOff,
                                        uint32_t oneRepeatSize);

struct GGemmPlan {
    int64_t M{0};
    int64_t N{0};
    int64_t K{0};
    int64_t singleCoreM{0};
    int64_t singleCoreN{0};
    int64_t usedCoreNum{0};
    int64_t mCoreLoop{0};
    int64_t nCoreLoop{0};
    int64_t mStep{0}; // L0C 子 tile 步长（16 对齐，mStep*nStep <= 64K 元素）
    int64_t nStep{0};
    int64_t kChunk{0}; // L1 K 分块（c0 对齐）
    int64_t l1AElems{0};
    int64_t l1BElems{0};
    int64_t l0CElems{0};
};

#include "gru_grad_vf_arch35.h"

template <typename DTYPE>
class GruGradKernel {
public:
    // 512B 向上对齐（L1/L0C 分形粒度）
    __aicore__ inline int64_t AlignUp512(int64_t bytes)
    {
        return (bytes + L1_ALIGN_BYTES - 1) / L1_ALIGN_BYTES * L1_ALIGN_BYTES;
    }

    __aicore__ inline GruGradKernel() = default;

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR w_input, GM_ADDR w_hidden, GM_ADDR init_h, GM_ADDR output_h,
                                GM_ADDR reset_gate, GM_ADDR update_gate, GM_ADDR new_gate, GM_ADDR h_n, GM_ADDR dy,
                                GM_ADDR dh, GM_ADDR batch_sizes, GM_ADDR dx, GM_ADDR dh_prev, GM_ADDR dw_input,
                                GM_ADDR dw_hidden, GM_ADDR db_input, GM_ADDR db_hidden, const GruGradTilingData* tiling,
                                GM_ADDR workspace)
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
        this->PlanDgateResident();
        this->PlanWNz();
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
#include "gru_grad_dgate_arch35.h"
#include "gru_grad_aic_arch35.h"
#include "gru_grad_io_arch35.h"
#include "gru_grad_gates_arch35.h"
#include "gru_grad_band_arch35.h"
#include "gru_grad_transpose_arch35.h"

    // -------------------------------------------------------------------------------------------
    // GM 契约（workspace 分段；前六段与基线逐字节一致，尾段为本实现扩展）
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
        // xRevWs [TS,I] 段已删除：本 kernel 零消费（deprecated），host 侧同步移除预留
        setD(workGm.dhPrevWsGm, ws, off, B * H);
        off += B * H * dSize;
        setD(workGm.dhFromHGm, ws, off, B * H);
        off += B * H * dSize;
        // ---- 扩展段（host 侧 GetWorkspaceSize 同序）----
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
        // wNz 段——w_hh [3H,H] 的 NZ 像(输入 dtype)。host wNzEnabled 时分配 3H*H;
        // kernel 侧 wNzUsable_ 复核失败则不消费(段位闲置)。
        if (this->tiling->wNzEnabled != 0) {
            setD(wNzGm, ws, off, static_cast<int64_t>(H) * GRU_GATE_SIZE * H);
            this->wNzGmValid_ = true;
            off += static_cast<int64_t>(H) * GRU_GATE_SIZE * H * dSize;
        }
        // dgate K 切分部分和段 [aicoreCnt, B, H] fp32——宿主 s1Enabled 时分配
        if (this->tiling->s1Enabled != 0) {
            this->s1PartGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ws + off),
                                           static_cast<int64_t>(GetBlockNum()) * this->B * this->H);
            this->s1SegValid_ = true;
        }
    }

    // workspace 段绑定辅助：base/off 均为字节粒度（dSize 在调用处折算）
    __aicore__ inline void setD(GlobalTensor<DTYPE>& g, __gm__ uint8_t* base, int64_t off, int64_t elems)
    {
        g.SetGlobalBuffer(reinterpret_cast<__gm__ DTYPE*>(base + off), elems);
    }

    __aicore__ inline void InitGlobalBuffers(GM_ADDR x, GM_ADDR w_input, GM_ADDR w_hidden, GM_ADDR init_h,
                                             GM_ADDR output_h, GM_ADDR reset_gate, GM_ADDR update_gate,
                                             GM_ADDR new_gate, GM_ADDR h_n, GM_ADDR dy, GM_ADDR dh, GM_ADDR batch_sizes,
                                             GM_ADDR dx, GM_ADDR dh_prev, GM_ADDR dw_input, GM_ADDR dw_hidden,
                                             GM_ADDR db_input, GM_ADDR db_hidden, GM_ADDR workspace)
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
        // VECCALC 池 15×16KB + 8KB = 248KB（ascend950 UB 上限）。
        // 原 16×16KB=256KB 时第 16 块 [248KB,256KB) 与框架保留临时区（counter-mask 模式
        // 的 Duplicate/Cast 掩码暂存）重叠——条件性数据损坏。本缓冲仅承载 dy 预取
        // （原 ubNHPrev 无消费者，复用为 ubNDy），预取超 8KB 域由 pfDyCapOk_ 关闭并
        // 由 LoadGradH 回退 GM 直读。
        this->pipe.InitBuffer(this->vbNHPrev, (allocLength / DBUF_SLOTS) * FLOAT_BYTES); // 半池 8KB=allocLength/2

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
        // 复用闲置的预取 hPrev 槽位作 dy 预取视图(原 ubNHPrev 无消费者)
        this->ubNDy = this->ubNHPrev;
    }

    // -------------------------------------------------------------------------------------------
    // GEMM 计划：从四路 TCubeTiling 消费分块参数（M/N/singleCoreM/singleCoreN/baseM/baseN/usedCoreNum），
    // 并按 L0C/L1 预算反推子 tile 步长与 K 分块。depthA1/depthB1 已由 host 钳制（raw 路径不消费
    // TPipe 槽位，字段仅作语义不变量保留）。
    // -------------------------------------------------------------------------------------------
    // 按 CUBE_BLOCK(16) 对齐下取整（L0C 子 tile 步长；不足一个分形时取整分形）
    __aicore__ inline int64_t AlignDown16(int64_t v)
    {
        const int64_t blk = static_cast<int64_t>(ggcube::CUBE_BLOCK);
        return v < blk ? blk : (v / blk) * blk;
    }

    __aicore__ inline void SwapTilingMN(TCubeTiling& t)
    {
        int64_t v;
        v = t.M;
        t.M = t.N;
        t.N = v;
        v = t.singleCoreM;
        t.singleCoreM = t.singleCoreN;
        t.singleCoreN = v;
        v = t.baseM;
        t.baseM = t.baseN;
        t.baseN = v;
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
        // ⚠ 片上预算封顶（L0A/L0B 各 64KB）——kChunk 推导需以 L0B 为准。
        // L0B 足迹按【分形数上取整】计：kFrac×nRep×16x16×dsize，其中 kFrac=CeilDiv(k,16)、
        // nRep=CeilDiv(n,16)——kChunk<16 仍占满一个 16 行 k 分形块（）。
        // 故 nStep 先按"kFrac=1 时"封顶：nStep16 ≤ L0B/(256×dsize)（fp32≤1024/fp16≤2048），
        // 再按剩余 kFrac 名额封 kChunk。
        const int64_t nRepCap = static_cast<int64_t>(ggcube::L0B_BYTES) /
                                (static_cast<int64_t>(ggcube::FRACT_ELEMS) * dSize); // 每分形 16x16 元素
        if (nStep > nRepCap * ggcube::CUBE_BLOCK) {
            nStep = nRepCap * ggcube::CUBE_BLOCK;
        }
        // nStep 下限 64（受 N/L0C/nRepCap 封顶）——窄 nStep 使 b 侧 ND2NZ 行宽降至 64B
        // （GM 突发效率差），且 nTile 数与 b 侧搬运 op 数等比膨胀（dx: nStep=16 → 8 nTile × 8 chunk
        // = 64 次 26KB；提升后 2 nTile × 8 chunk = 16 次 64KB）。
        if (nStep < ggcube::CUBE_BLOCK * 4) {
            int64_t nFloor = (p.N < ggcube::CUBE_BLOCK * 4) ?
                                 ((p.N + ggcube::CUBE_BLOCK - 1) / ggcube::CUBE_BLOCK * ggcube::CUBE_BLOCK) :
                                 ggcube::CUBE_BLOCK * 4;
            nFloor = nFloor < ggcube::L0C_ELEMS / mStep ? nFloor : ggcube::L0C_ELEMS / mStep;
            nFloor = nFloor < nRepCap * ggcube::CUBE_BLOCK ? nFloor : nRepCap * ggcube::CUBE_BLOCK;
            if (nFloor > nStep) {
                nStep = nFloor;
            }
        }
        p.nStep = nStep;
        const int64_t cubeBlk = static_cast<int64_t>(ggcube::CUBE_BLOCK);
        const int64_t mAl = (mStep + cubeBlk - 1) / cubeBlk * cubeBlk; // M 侧分形对齐
        const int64_t nAl = (nStep + cubeBlk - 1) / cubeBlk * cubeBlk; // N 侧分形对齐
        const int64_t nRep = (nStep + ggcube::CUBE_BLOCK - 1) / ggcube::CUBE_BLOCK;
        const int64_t kFracCap = static_cast<int64_t>(ggcube::L0B_BYTES) /
                                 (static_cast<int64_t>(ggcube::FRACT_ELEMS) * dSize * nRep);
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
            kC = (kC / cubeBlk) * cubeBlk; // 尾块单独处理，非尾块保持分形对齐（兼 c0 对齐）
            if (kC < cubeBlk) {
                kC = cubeBlk;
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
        // 带域强制 N 二分——fp32 定长且 H%128==0 时 dgatePlan 的 baseN/singleCoreN
        // 夹到 H/2（dgTileCnt_=2，per-band Fixpipe 提供 B0 提前信号点）。仅触 dgate 一路。
        // H/2≥64 满足 nStep 下限；H/2%16==0 满足对齐；kChunk 由预算自适应（数值容差内）。
        TCubeTiling dgateT = this->tiling->dgateMMParam;
        if constexpr (sizeof(DTYPE) == 4) {
            if (!this->tiling->isSeqLength && (this->H % 128) == 0 && this->H >= 128) {
                const int64_t halfN = this->H / 2;
                if (dgateT.baseN > halfN) {
                    dgateT.baseN = halfN;
                }
                if (dgateT.singleCoreN > halfN) {
                    dgateT.singleCoreN = halfN;
                }
            }
        }
        BuildOnePlan(this->dgatePlan, dgateT);
        { // dW^T = xT @ dGi: M/N 交换消费 host tiling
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
        GlobalTensor<DTYPE> dhPrevWsGm;
        GlobalTensor<DTYPE> dhFromHGm;
    };

    InputGm inputGm;
    OutputGm outputGm;
    WorkGm workGm;
    // 扩展 workspace
    GlobalTensor<DTYPE> xTGm;
    GlobalTensor<DTYPE> hPrevTGm;
    GlobalTensor<float> dhPrevF32Gm;
    GlobalTensor<float> dwIF32Gm;
    GlobalTensor<float> dwHF32Gm;
    GlobalTensor<float> dxF32Gm;
    GlobalTensor<DTYPE> wNzGm;    // w_hh NZ 像预暂存段
    bool wNzGmValid_{false};      // host 已分配该段
    bool wNzUsable_{false};       // kernel 复核通过(writer/consumer 双方共同判据)
    GlobalTensor<float> s1PartGm; // dgate K 切分部分和段 [aicoreCnt, B, H]
    bool s1SegValid_{false};      // host 已分配该段
    bool s1Usable_{false};        // 复核通过(K 切片非空 + wNz 域)

    TBuf<TPosition::VECCALC> vbGradH, vbHPrev, vbReset, vbUpdate, vbNew, vbHN, vbDHPrevFromH;
    TBuf<TPosition::VECCALC> vbTmp, vbTmp2, vbTmp3;
    TBuf<TPosition::VECCALC> vbGate;
    // 门平面预取双缓冲(下一拍 r/z/n/hn/hPrev)
    TBuf<TPosition::VECCALC> vbNReset, vbNUpdate, vbNNew, vbNHN, vbNHPrev;
    LocalTensor<float> ubGradH, ubHPrev, ubReset, ubUpdate, ubNew, ubHN, ubDHPrevFromH;
    LocalTensor<float> ubTmp, ubTmp2, ubTmp3;
    LocalTensor<float> ubGate;
    LocalTensor<float> ubNReset, ubNUpdate, ubNNew, ubNHN, ubNHPrev;
    LocalTensor<float> ubNDy; // dy 预取(复用 ubNHPrev 槽位)
    // bias 累加器——ubGate 尾部别名视图（band 路径驻留安全区）
    // 无新 TBuf（VECCALC 池 248KB 已满），[2048, 2048+6hA) 区段与 hp 预取 [0, mCnt*hA) 无交叠
    bool gatesPrefetched{false}; // 门平面预取单次消费标志
    bool dyPrefetched{false};    // dy 预取独立标志（与 gatesPrefetched 解耦，容量门独立）
    // 快路径判定缓存（形状派生量 kernel 内恒定，VecProcess 入口一次算齐）
    bool coreRowsInit_{false}; // GetCoreRows 缓存有效位
    bool coreRowsOk_{false};
    int64_t mStart_{0};
    int64_t mCnt_{0};
    bool fastPathInit_{false};  // 谓词缓存有效位
    bool mergedShapeOk_{false}; // H%alignPara==0（merged/scatter 共同前置）
    bool scatterVOk_{false};    // hiddenSizeAligned % VL == 0（整拍约束）
    int64_t stagingCapRows_{0}; // allocLength / (3*hiddenSizeAligned)
    bool dhPrevUbPath_{false};  // DhPrevUbPath 全判定
    bool pfCapOk_{false};       // 预取容量/单tile判定
    bool pfDyCapOk_{false};     // dy 预取专属容量门（ubNDy 槽位仅 8KB，超域回退 GM 直读）
    bool hAlign8Ok_{false};     // H%alignPara==0（hp 预取门）
    bool vfMte2Dirty_{false};   // Accumulate 同步后是否有新 MTE2 喂 VF（scatter 据此条件同步）
    bool band0Early_{false};    // 本步已发 B0 提前信号（CubeProcess 补发配对）
    bool band1Early_{false};    // 本步已发 B1 末带提前信号（同上补发配对）
    bool bandPath_{false};      // 带化 AIV 主循环分派（InitFastPathCache 一次算齐）
    bool dhFromHInHp_{false};   // dhFromH 常驻缓冲位置（true=ubHPrev 合并路径）
    bool hpPreserved_{false};   // 本步 scatter 已将 hp 保留至 ubDHPrevFromH（Tail 消费）
    bool hpPrefetched{false};   // hp(t-1) 已预取至 ubGate（单次消费，乒乓换入）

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
    // dgate B 侧 L1 驻留规划（0 = 回退 原始）
    int64_t dgResident_{0};
    int64_t dgSlotBBytes_{0};
    int64_t dgSlotABytes_{0};
    int64_t dgChunkCnt_{0};
    int64_t dgTileCnt_{0};
    int64_t l1AElems_{0};
    int64_t l1BElems_{0};
    int64_t l0AElems_{0};
    int64_t l0BElems_{0};
    int64_t l0CElems_{0};
};
#endif // _GRU_GRAD_ARCH35_KERNEL_H_
