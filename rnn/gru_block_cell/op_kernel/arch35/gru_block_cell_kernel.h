/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED on an "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// GruBlockCell — Ascend 950PR (dav_3510) MIX kernel（1 AIC : 2 AIV，fp32-only）。
// reset_before 变体：
//   ru_bar = [x, h_prev]·wRu + bRu;  r = σ(ru_bar[:,0:H]);  u = σ(ru_bar[:,H:2H])
//   c = tanh([x, h_prev⊙r]·wC + bC);  h = c + u·(h_prev − c)
//
// 循环嵌套（DATAFLOW NOTES #7 的核心）：**列片 s 最外、split-K 组 g 最内**。
//   AIC: for s { for g { [A 现搬] r 门 Mmad→Fixpipe→C2V ; u 门 Mmad→Fixpipe→C2V } }
//        → CubeWaitVec（全部列片的 h⊙r 已落 GM）
//        → for s { for g { [A 现搬] c 门 Mmad→Fixpipe→C2V } }
//   AIV: for s { for g { VecWaitCube→σ 前的 Neumaier 归并→V2C }
//                → finalize→σ(r/u)→CopyOut r/u→hr=hp⊙r(VF)→CopyOut hr }
//        → for s { for g { VecWaitCube→归并→V2C }
//                → finalize→tanh(c)→CopyOut c→h=c+u·(hp−c)(VF)→CopyOut h }
//
// 为什么列片必须外提（性能契约，勿回退）：
//   UB 的 8 个平面若按**全幅 Hp** 分配，则 rowsMax=⌈mChunk/2⌉ 被 8·Hp·4B 钉死
//   （H=6144 → rowsMax=1 → mChunk=2），而权重 wRu+wC 每个 m-chunk 都要从 HBM 全量
//   重灌一遍 ⇒ 流量 = ⌈B/mChunk⌉·3(I+H)H·4。实测 B=16384/I=620/H=6144 时
//   mChunk=2 → 4.09TB → 4.1s（有效带宽 ~0.95TB/s，纯 HBM 墙）。列片外提后平面宽
//   降为 nL0c，mChunk 只受 UB×L0C 联合预算约束（与 Hp 无关），host 侧按流量模型
//   择优 ⇒ 权重重灌次数从 B/2 降到 B/mChunk。
//
// 关键约束（由 I/H 任意 ≥1、非 8/16 对齐的 shape 契约强制）：
// 1. N 向 pad 到 Hp=CeilAlign(H,8)：Fixpipe(isToUB) 要求 drain 宽度 32B 对齐。
//    pad 列承载尾块垃圾（Mmad k 按 H 精确截断，不贡献），CopyOut 按每行 tileCols
//    截断。列片宽 w=min(nL0c, Hp−s) 恒 8 对齐（nL0c 16 对齐、Hp 8 对齐、s 16 对齐）
//    ⇒ UB 平面行距取 w 即紧凑，AIV 侧全部逐元素算子可按扁平 work=rows·w 处理。
// 2. r/u 拆两次独立 N=w 的 GEMM（H%8≠0 时合并门的 GatherPlane blockLen 不可表达）。
// 3. K 按 I/H 边界分段、再按组宽 kg 分组；每组的 A 切片 [mChunk, kg] 现搬进 aK 槽
//    （x / h_prev / h⊙r 三种源共用同一槽），足迹与 I、H 均无关。
// 4. h⊙r 经 **GM workspace** 中转（pass0 逐列片写出、pass1 按 K 组读回）。原设计的
//    UB→L1 全幅回灌槽 [mChunk, Hp] 会把 mChunk 钉死在 L1/Hp（H=6144 → 16 行），
//    是列片外提后剩下的唯一硬墙；改走 GM 后额外流量仅 2·B·H·4B，换来 mChunk 解耦。
//    pass1 读回的 r 由 pass0 的 MTE3 写出、经 V2C（PIPE_MTE3 置位）+ CubeWaitVec
//    的 PIPE_ALL 双重后序保证可见。
// 5. AIV 工作集 8 个 [rowsMax, nL0c] 列片平面；别名写读先序见 Layout UB 段——
//    改别名必须重核。
// 6. M 向按 mChunk 分块，每块独立走完 pass0（全列片）→ pass1（全列片）。
//
// tiling 决策全在 host（ComputeLayoutDecision）；本文件 Layout 只消费 TilingData +
// 纯算术推导 + Bump 偏移。
//
// VF 主链：GruBlockCellResetMulVF(hr=hp⊙r)、GruBlockCellBlendVF(h=c+u·(hp−c))。
// σ/tanh 走 HL 链（regbase VF 无 Sigmoid/Tanh）；tanh 为分段补偿实现（INTRINSIC
// 近零区 1.67e7 ULP）；饱和 clamp 用 Select 而非 Mins——Mins 的 minNum 语义吞 NaN，
// 破坏 NaN 逐元素传播契约。
//
// cube 通路全走 AscendC::Te 原子层（无裸路：h⊙r 改走 GM 后 UB→L1 回灌已删除）。

#ifndef GRU_BLOCK_CELL_KERNEL_H
#define GRU_BLOCK_CELL_KERNEL_H

#include "kernel_operator.h"
#include "gru_block_cell_tiling_struct.h" // GruBlockCellTilingData
#include "gru_block_cell_layout.h"        // layout:: 常量 / Bump / RowStripe
#include "gru_block_cell_sync.h"          // sync:: 定向事件族
#include "gru_block_cell_cube.h"          // cube:: Te 数据通路
#include "gru_block_cell_vector.h"        // vector:: 激活 / VF 主链

// ===========================================================================
class GruBlockCellKernel {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR hPrev, GM_ADDR wRu, GM_ADDR wC, GM_ADDR bRu, GM_ADDR bC, GM_ADDR r,
                                GM_ADDR u, GM_ADDR c, GM_ADDR h, const GruBlockCellTilingData* td);
    __aicore__ inline void Process();

private:
    // ---- Layout：两侧（AIC/AIV）从同一组标量构造全部片上偏移——「两核同名偏移」
    // 是 AIC 的 FIX 与 AIV 的 VEC 会合的机制（无 TPipe）。
    struct Layout {
        // RowDispatch — 满行切/商余分核双模型的行分派（CubeHalf/VectorHalf 共用）。
        // 编码由 host TilingFunc 的 splitMode 字段**显式承载**（T1/K3：原算术判别式
        // `(coresUsed−1)×rowsPerCore+rowsTail==batchSize` 解码已删——隐式协议消除）：
        //   splitMode=0 满行切：主核 rowsPerCore(=sM) 行、尾核 rowsTail 行，
        //                        行基 = cluster×rowsPerCore
        //   splitMode=1 商余分核：前 rowsTail(=rem) 核 rowsPerCore(=q)+1 行、
        //                        其余 q 行，行基 = cluster×q+min(cluster,rem)
        //                        （全核启用、核间差 ≤1 行）
        __aicore__ inline void RowDispatch(uint32_t cluster, uint32_t& rowBase, uint32_t& rows) const
        {
            if (splitMode == 0) {
                rows = (cluster + 1 == coresUsed) ? rowsTail : rowsPerCore;
                rowBase = cluster * rowsPerCore;
            } else {
                rows = rowsPerCore + ((cluster < rowsTail) ? 1u : 0u);
                rowBase = cluster * rowsPerCore + gbc::layout::MinU(cluster, rowsTail);
            }
        }

        uint32_t batchSize;   // 输入维度 batch（单步 cell，无时间轴字段；B）
        uint32_t inputSize;   // 输入维度 inputSize
        uint32_t hiddenSize;  // 输入维度 hiddenSize
        uint32_t padHidden;   // host 决策：drain/平面宽（32B 对齐，记法 Hp）
        uint32_t nAl;         // host 决策：L0C / B-tile 的 N 分形范围
        uint32_t nSlice;      // host 决策：L0B 单 tile N 宽上限
        uint32_t nL0c;        // host 决策：列片宽（= L0C 片宽 = UB 平面宽）
        bool sliced;          // host 决策：nAl > nL0c（多列片）
        uint32_t rowsPerCore; // host 决策：满行切=sM / 商余分核=商 q
        uint32_t rowsTail;    // host 决策：满行切=尾核行数 / 商余=余 rem
        uint32_t coresUsed;   // host 决策：实际启用核数（blockDim）
        uint32_t splitMode;   // host 决策：0=满行切 1=商余分核（RowDispatch 显式编码）
        uint32_t mChunk;      // host 决策：单块行数（≤ rowsPerCore）
        uint32_t kc;          // host 决策：K 分块行数（16 倍数）
        uint32_t cGroups;     // host 决策：split-K 总组数
        uint32_t cGroupsX;    // host 决策：x 段组数
        uint32_t kgX;         // host 决策：x 段组宽（16 对齐）
        uint32_t kgH;         // host 决策：h 段组宽（16 对齐）
        uint32_t rowsMax;     // 派生：CeilDiv(mChunk, 2)，单 AIV drain 行数上界
        uint32_t planeElems;  // 派生：rowsMax × nL0c（列片平面容量）

        // L1（偏移，字节）：A 的 K 组流式槽 + h⊙r 全幅回灌槽 + 单 B slot + bias 共享槽
        uint32_t aKOff;       // A: K 组切片槽 [mChunk, ≤kgMax]（x / hPrev 两源共用）
        uint32_t aHOff;       // A: h⊙r 全幅回灌槽 [mChunk, Hp]（pass1 的 h 段 A 操作数）
        uint32_t bOff;        // B: 权重行块 [kc, nSlice]
        uint32_t biasSlotOff; // BT: bias 列片共享槽（r/u/c 三门按 (门, 列片) 轮用）
        uint32_t aKElems;     // aK 槽容量（元素）
        uint32_t aHElems;     // aH 槽容量（元素）
        uint32_t bElems;      // b 槽容量（元素）
        // L0（单 slot，偏移 0）：L0A/L0B/L0C/BT
        // UB（per AIV；VECOUT=drain 会合区，VECCALC=激活平面，同一 Bump 同一基址）
        uint32_t rBarOff;  // VECOUT: pass0 r drain
        uint32_t uBarOff;  // VECOUT: pass0 u drain
        uint32_t cBarOff;  // VECOUT: pass1 c drain
        uint32_t rAccOff;  // VECCALC: r 累加器
        uint32_t rCompOff; // VECCALC: r Neumaier 补偿项
        uint32_t uAccOff;  // VECCALC: u 累加器
        uint32_t uCompOff; // VECCALC: u 补偿项
        uint32_t hpOff;    // VECCALC: h_prev 现拷槽（≡t1）
        uint32_t hrOff;    // VECCALC: hr 平面（≡rBar）
        uint32_t cAccOff;  // VECCALC: c 累加器（≡uAcc）
        uint32_t cCompOff; // VECCALC: c 补偿项（≡uComp）
        uint32_t t1Off;    // VECCALC: scratch（≡hp 现拷）
        uint32_t t2Off;    // VECCALC: scratch（≡u 回读）
        uint32_t t3Off;    // VECCALC: scratch（宽路≡rAcc）
        uint32_t mskOff;   // VECCALC: uint8 mask（tanh 连接）

        // 默认构造（kernel 类需可默认构造；Init 前不消费布局值）
        __aicore__ inline Layout() : Layout(nullptr) {}

        __aicore__ inline explicit Layout(const GruBlockCellTilingData* tdIn)
            : batchSize(1),
              inputSize(1),
              hiddenSize(1),
              padHidden(gbc::layout::C0F),
              nAl(gbc::layout::CUBE_BLOCK),
              nSlice(gbc::layout::CUBE_BLOCK),
              nL0c(gbc::layout::CUBE_BLOCK),
              sliced(false),
              rowsPerCore(1),
              rowsTail(1),
              coresUsed(1),
              splitMode(0),
              mChunk(1),
              kc(gbc::layout::CUBE_BLOCK),
              cGroups(2),
              cGroupsX(1),
              kgX(gbc::layout::CUBE_BLOCK),
              kgH(gbc::layout::CUBE_BLOCK),
              rowsMax(1),
              planeElems(gbc::layout::C0F),
              aKOff(0),
              aHOff(0),
              bOff(0),
              biasSlotOff(0),
              aKElems(0),
              aHElems(0),
              bElems(0),
              rBarOff(0),
              uBarOff(0),
              cBarOff(0),
              rAccOff(0),
              rCompOff(0),
              uAccOff(0),
              uCompOff(0),
              hpOff(0),
              hrOff(0),
              cAccOff(0),
              cCompOff(0),
              t1Off(0),
              t2Off(0),
              t3Off(0),
              mskOff(0)
        {
            if (tdIn == nullptr) {
                return; // 默认构造占位（Init 前不消费）
            }
            // 决策字段全部来自 host TilingFunc（ComputeLayoutDecision）。kernel 侧
            // 只做纯算术推导（rowsMax/planeElems）与 Bump 片上偏移布局，不做任何
            // 容量/精度策略判定。决策依据见 host 侧函数注释与 tiling_struct.h。
            batchSize = static_cast<uint32_t>(tdIn->batchSize);
            inputSize = static_cast<uint32_t>(tdIn->inputSize);
            hiddenSize = static_cast<uint32_t>(tdIn->hiddenSize);
            rowsPerCore = static_cast<uint32_t>(tdIn->rowsPerCore);
            rowsTail = static_cast<uint32_t>(tdIn->rowsTail);
            coresUsed = static_cast<uint32_t>(tdIn->coreNumUsed);
            splitMode = static_cast<uint32_t>(tdIn->splitMode);
            padHidden = static_cast<uint32_t>(tdIn->padHidden);
            nAl = static_cast<uint32_t>(tdIn->nAl);
            nSlice = static_cast<uint32_t>(tdIn->nSlice);
            kc = static_cast<uint32_t>(tdIn->kc);
            nL0c = static_cast<uint32_t>(tdIn->nL0c);
            sliced = (tdIn->sliced != 0);
            mChunk = static_cast<uint32_t>(tdIn->mChunk);
            cGroups = static_cast<uint32_t>(tdIn->cGroups);
            cGroupsX = static_cast<uint32_t>(tdIn->cGroupsX);
            kgX = static_cast<uint32_t>(tdIn->kgX);
            kgH = static_cast<uint32_t>(tdIn->kgH);
            // ---- 纯算术推导（决策的确定函数）----
            rowsMax = gbc::layout::DrainRowsMax(mChunk, true);
            planeElems = rowsMax * nL0c;

            // L1 足迹（元素）：k 尾块按各自 chunk 的 parent extent 圆整，分配取最大。
            // aK 为 K 组流式槽：容量按 kgMax=max(kgX,kgH) 列——每 (列片, 组) 现搬该组
            // 的 A 切片 [mChunk, kg]，足迹与 I、H 均解耦。
            // aH 为 h⊙r 的**全幅**回灌槽 [mChunk, Hp]：pass1 的 h 段 Mmad 需要整幅 A，
            // 故 aH 不可 K 分片 —— 它是 mChunk 的上界（CeilAlign(mChunk,16)×Hp×4 ≤ L1
            // 余量），H=6144 时 mChunk ≤ 16。pass0 的 h 段**不读 aH**（改按 K 组从 GM
            // 现搬 hPrev 进 aK），因此 pass0 各列片的回灌写 aH[:, s] 与 pass0 自身的
            // A 读互不冲突（这是列片外提能与全幅回灌共存的关键）。
            const uint32_t kgMax = gbc::layout::MaxU(kgX, kgH);
            aKElems = gbc::layout::CeilDiv(kgMax, gbc::layout::C0F) *
                      gbc::layout::CeilAlign(mChunk, gbc::layout::CUBE_BLOCK) * gbc::layout::C0F;
            aHElems = gbc::layout::CeilDiv(padHidden, gbc::layout::C0F) *
                      gbc::layout::CeilAlign(mChunk, gbc::layout::CUBE_BLOCK) * gbc::layout::C0F;
            bElems = (nSlice / gbc::layout::C0F) * gbc::layout::CeilAlign(kc, gbc::layout::CUBE_BLOCK) *
                     gbc::layout::C0F;
            gbc::layout::Bump l1;
            aKOff = l1.TakeT<float>(aKElems); // A: K 组切片槽 [mChunk, ≤kgMax]
            aHOff = l1.TakeT<float>(aHElems); // A: h⊙r 全幅回灌槽 [mChunk, Hp]
            bOff = l1.TakeT<float>(bElems);   // B: 权重行块 [kc, nSlice]
            // bias 列片共享槽：容量按 nL0c（LoadBiasToBT 读 [0, sliceN)，sliceN ≤ nL0c；
            // 末片读越 Hp 界的部分落 L0C pad 列、不进 GM，与 SplitB 超读同界）。
            // r/u/c 三门按 (门, 列片) 从 GM 现搬该列段 bias（宽路指令序不变）。
            biasSlotOff = l1.TakeT<float>(gbc::cube::BtElems(nL0c));
            // L1 合计足迹 = l1.cur（Bump 游标；host 侧 CheckLayoutCapacity 同公式复刻
            // 做前置拒绝，无需在 Layout 登记冗余字段）。

            // L0（单 slot；k-chunk 间 PIPE_ALL 栅栏 + 门间 WaitFixToM 序贯复用）。
            // L0A/L0B/L0C/BT 容量不在此登记：上界由 host 决策公式钉死（nL0c 由
            // L0C×UB 联合反推、nSlice/kc 由 L0B 反推、mChunk 受 L0A 行界钳位）并由
            // tests/ut 属性测试断言；kernel 侧存一份不校验的容量字段属误导代码。

            // UB（两 AIV 同名偏移；AIC 的 FIX 以 VECOUT 偏移写入各 AIV 的 UB）：
            // 8 个 [rowsMax, nL0c] **列片**平面（6 独立 + t1/t2，t3≡rAcc）+ msk。
            // 平面行距取当前列片宽 w（≤ nL0c，恒 8 对齐）⇒ 片内紧凑，AIV 逐元素算子
            // 可按扁平 work=stripe.count×w 处理（见 DATAFLOW NOTES #1）。
            // ⚠ 别名复用的写读先序（均经既有 V2C/C2V/PIPE_ALL 栅栏闭合；改别名必须重核）：
            //   别名            末读                          首写 / 闭合屏障
            //   rBar ≡ hr       列片末轮 VF 写 hr + MTE3 读    AIC 下一列片 rBar drain——被该轮
            //                                                 V2C（MTE3 排空才置位）+ 片顶 CubeWaitVec 双重后序
            //   uBar ≡ cBar     末组 u-merge                  pass1 首片 g0 drain——被 pass0 末轮 V2C + CubeWaitVec 后序
            //   uAcc ≡ cAcc     CopyOut u（MTE3，其后有 PIPE_ALL）  pass1 首片 g0 DataCopy
            //   uComp ≡ cComp   FinFinalize(u)（片末轮）       pass1 首片 g1 Neumaier（g0 的 Duplicate 清零亦在其后）
            //   t1 ≡ hp 副本    Sigmoid/Tanh 的 V 读           hp 两次 MTE2 现拷（pass0 片末 VF hr 前 / pass1 blend
            //   前），
            //                                                 读写间有 PIPE_ALL；pass1 各列片 blend 复写 t1 故每片重拷
            //   t2 ≡ u 回读     blend 的 V 读                  pass1 片末 CopyOut c 之后的 MTE2 现拷
            //   rAcc ≡ Tanh s3  VF hr（pass0 片末轮，其后有 PIPE_ALL） pass1 的 B 端 Tanh（pass1 全程不触及 rAcc）
            //   msk             FinFinalize/Tanh 共用按需 scratch，无跨相位保持需求
            gbc::layout::Bump ub;
            rBarOff = ub.TakeT<float>(planeElems);  // VECOUT: pass0 r drain；≡ hr
            uBarOff = ub.TakeT<float>(planeElems);  // VECOUT: pass0 u drain；≡ cBar
            rAccOff = ub.TakeT<float>(planeElems);  // VECCALC: r 累加器；B 端 ≡ Tanh s3（宽路）
            rCompOff = ub.TakeT<float>(planeElems); // VECCALC: r Neumaier 补偿项
            uAccOff = ub.TakeT<float>(planeElems);  // VECCALC: u 累加器；≡ cAcc
            uCompOff = ub.TakeT<float>(planeElems); // VECCALC: u 补偿项；≡ cComp
            t1Off = ub.TakeT<float>(planeElems);    // VECCALC: scratch；≡ hp 两现拷
            t2Off = ub.TakeT<float>(planeElems);    // VECCALC: scratch；≡ u 回读
            // ---- 生命周期别名（见上表；字段名保留，Tensor 构造零改动）----
            cBarOff = uBarOff;
            cAccOff = uAccOff;
            cCompOff = uCompOff;
            hrOff = rBarOff;
            hpOff = t1Off;
            t3Off = rAccOff; // Tanh 第 3 scratch ≡ rAcc 平面（既有别名）
            mskOff = ub.Take(gbc::layout::CeilAlign(planeElems / gbc::layout::BITS_PER_BYTE,
                                                    gbc::layout::C0F)); // uint8 mask（tanh 连接）
            // UB 合计足迹 = ub.cur（Bump 游标；host 侧 CheckLayoutCapacity 同公式复刻
            // 做前置拒绝，无需在 Layout 登记冗余字段）。
        }
    };

    // ---- 单门 K 段 GEMM：A=aK 槽的 [kLo,kHi) 列块 × wGM 行块 [wRowOff+kLo, +kHi-kLo)
    // 列块 [wColOff+outBase,+sliceN)；k 按 kc 分块。outBase 为本列片的输出列基。
    // 首块种子模式 seedMode：
    // 0 = MmadBias（BT 偏置种子，覆盖 L0C——段/门的首块）
    // 1 = MmadPlain（乘积覆写种子——split-K 组 g≥1 的首块，从零起）
    // 2 = MmadAccum（在 L0C 现值上续累加——同一累加链的后续段）
    // 其余块一律 MmadAccum。
    __aicore__ inline void GateGemmRange(uint32_t a1Off, uint32_t a1Cols, uint32_t kLo, uint32_t kHi,
                                         const AscendC::GlobalTensor<float>& wGM, uint32_t wRowOff, uint32_t wColOff,
                                         uint32_t gw, uint32_t seedMode, uint32_t biasL1Off, uint32_t outBase,
                                         uint32_t mNow);

    // ---- 一个 m-chunk 的完整两段（cube 侧 / vector 侧）
    __aicore__ inline void CubeChunk(uint32_t rowBase, uint32_t mNow, bool firstChunk);
    __aicore__ inline void VectorChunk(uint32_t rowBase, uint32_t mNow);

    __aicore__ inline void CubeHalf();
    __aicore__ inline void VectorHalf();

    const GruBlockCellTilingData* td_ = nullptr;
    Layout layout_;
    AscendC::GlobalTensor<float> gmX_;     // x [B,I]
    AscendC::GlobalTensor<float> gmHPrev_; // hPrev [B,H]
    AscendC::GlobalTensor<float> gmWRu_;   // wRu [I+H,2H]
    AscendC::GlobalTensor<float> gmWC_;    // wC [I+H,H]
    AscendC::GlobalTensor<float> gmBRu_;   // bRu [2H]（[1,2H] 广播视图当前由 tiling 拒绝，见 [V3] 注释）
    AscendC::GlobalTensor<float> gmBC_;    // bC [H]（[1,H] 广播视图同上）
    AscendC::GlobalTensor<float> gmR_;     // r [B,H]
    AscendC::GlobalTensor<float> gmU_;     // u [B,H]
    AscendC::GlobalTensor<float> gmC_;     // c [B,H]
    AscendC::GlobalTensor<float> gmH_;     // h [B,H]

    static constexpr uint32_t VL_F32 = AscendC::GetVecLen() / sizeof(float);
};

// ---------------------------------------------------------------------------
// Init — GM 绑定 + Layout 构造（两侧同源标量 → 全部片上偏移一致）
// ---------------------------------------------------------------------------
__aicore__ inline void GruBlockCellKernel::Init(GM_ADDR x, GM_ADDR hPrev, GM_ADDR wRu, GM_ADDR wC, GM_ADDR bRu,
                                                GM_ADDR bC, GM_ADDR r, GM_ADDR u, GM_ADDR c, GM_ADDR h,
                                                const GruBlockCellTilingData* td)
{
    td_ = td;
    layout_ = Layout(td);
    gmX_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(x));
    gmHPrev_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(hPrev));
    gmWRu_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(wRu));
    gmWC_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(wC));
    gmBRu_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(bRu));
    gmBC_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(bC));
    gmR_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(r));
    gmU_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(u));
    gmC_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(c));
    gmH_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(h));
}

// ---------------------------------------------------------------------------
// GateGemmRange — 一个门在 K 区间 [kLo, kHi) 上的 GEMM（L0C 列片 [outBase, +nL0c)）
// B 源：wGM[(wRowOff+k)*gw + wColOff + outBase]（k ∈ [kLo,kHi)），行距 gw（wRu=2H /
// wC=H），列宽 H。A 源：aK 槽列块 k/8 起（SplitA 内 kStep 按 kcNow）。k 按 kc 分块。
// 首块种子模式 seedMode（0=Bias / 1=Plain / 2=Accum，见声明处注释）。
// 本调用只算输出列片 [outBase, min(outBase+nL0c, nAl))（L0B n0 为片内局部列偏移、
// c0 片内列偏移、bias 槽片内索引）。
// ---------------------------------------------------------------------------
__aicore__ inline void GruBlockCellKernel::GateGemmRange(uint32_t a1Off, uint32_t a1Cols, uint32_t kLo, uint32_t kHi,
                                                         const AscendC::GlobalTensor<float>& wGM, uint32_t wRowOff,
                                                         uint32_t wColOff, uint32_t gw, uint32_t seedMode,
                                                         uint32_t biasL1Off, uint32_t outBase, uint32_t mNow)
{
    const Layout& lyt = layout_;

    // 本 L0C 列片的列域（片内局部坐标 [0, sliceN)）
    const uint32_t sliceN = gbc::layout::MinU(lyt.nL0c, lyt.nAl - outBase);

    for (uint32_t k0 = kLo; k0 < kHi; k0 += lyt.kc) {
        const uint32_t kcNow = gbc::layout::MinU(lyt.kc, kHi - k0);
        const bool firstChunk = (k0 == kLo);
        // N 分片循环（L0B 上界）：b1 每片现搬 [kcNow, ns] 进 [kc, nSlice] 槽；
        // rowAvail 钳位防 GM 越行读。nSlice ≥ sliceN 时单迭代。
        for (uint32_t n0 = 0; n0 < sliceN; n0 += lyt.nSlice) {
            const uint32_t ns = gbc::layout::MinU(lyt.nSlice, sliceN - n0);
            const uint32_t colG = wColOff + outBase + n0;
            const uint32_t rowAvail = (gw > colG) ? (gw - colG) : 0;
            const uint32_t copyCols = gbc::layout::MinU(ns, rowAvail);
            if (copyCols > 0) {
                gbc::cube::CopyInNd2Nz(wGM, wRowOff + k0, colG, kcNow, copyCols, gw, lyt.bOff);
            }
            gbc::sync::WaitMte2ToMte1();
            if (n0 == 0) {
                gbc::cube::SplitA(a1Off, a1Cols, k0, kcNow, mNow);
            }
            gbc::cube::SplitB(lyt.bOff, kcNow, ns);
            if (seedMode == 0 && firstChunk) {
                gbc::cube::LoadBiasToBT(biasL1Off, n0, ns); // BT 每片重装该列段 bias
            }
            gbc::sync::WaitMte1ToM();
            gbc::cube::MmadGate(mNow, sliceN, n0, ns, kcNow, seedMode, firstChunk);
            // 下一片 SplitB 复用 L0B/BT、下一 k 块 SplitA 复用 L0A——定向事件对
            // （范式误区3错误3）：M→MTE1 排 L0A/L0B/BT 复用，MTE1→MTE2 排 b1/aK/bias 复写。
            gbc::sync::WaitMToMte1();
            gbc::sync::WaitMte1ToMte2();
        }
    }
}

// ---------------------------------------------------------------------------
// CubeChunk — 一个 m-chunk 的 cube 侧：
//   pass0（全列片 × 全组，r/u 两门）→ CubeWaitVec（h⊙r 已全部落 GM）
//   → pass1（全列片 × 全组，c 门）。
// 前一块的收尾 V2C 由循环顶部的 CubeWaitVec 消费（WAR：UB drain tile 的复用排在
// 其后）。每列片、每组一轮 C2V/V2C 握手；轮次配平见文件头 DATAFLOW NOTES 与
// gbc::sync 注释（每块 AIV 置位 2·nTiles·cGroups 次，cube 消费同数）。
// ---------------------------------------------------------------------------
__aicore__ inline void GruBlockCellKernel::CubeChunk(uint32_t rowBase, uint32_t mNow, bool firstChunk)
{
    const Layout& lyt = layout_;
    // 片上张量由 gbc::cube:: Te 助手按 Layout 槽偏移现构，不预建 LocalTensor 视图。

    if (!firstChunk) {
        gbc::sync::CubeWaitVec(); // 前一块 epilogue 完成（rBar/uBar 可覆写）
    }

    // ---- pass0 · r/u 两门：[x|h_prev] @ wRu + bRu，列片外提 × split-K 分组内嵌。
    // 每组：A 切片现搬进 aK → r 门 Mmad → drain rBar → u 门 Mmad → drain uBar →
    // C2V（同轮交付 r/u 两组部分和，轮数不翻倍）。bias 仅首组（g==0，必为 x 段首组）
    // 种子，按列片从 GM 现搬进共享槽。
    // （r_bar/u_bar 的 GEMM 噪声经 σ 压缩后仍以 2.4e-7 级残差经 h⊙r 回流进 c——
    // 三门全部走 AIV Neumaier 补偿合并。）
    for (uint32_t s = 0; s < lyt.padHidden; s += lyt.nL0c) {
        const uint32_t w = gbc::layout::MinU(lyt.nL0c, lyt.padHidden - s);
        const uint32_t frameN = gbc::layout::MinU(lyt.nL0c, lyt.nAl - s); // L0C 帧宽（Mmad cParent 同源）
        for (uint32_t g = 0; g < lyt.cGroups; ++g) {
            if (s > 0 || g > 0) {
                gbc::sync::CubeWaitVec(); // AIV 已消费上一轮 rBar/uBar
                gbc::sync::WaitFixToM();  // 上一轮 drain 排空后方可覆写 L0C
            }
            const bool isX = (g < lyt.cGroupsX);
            const uint32_t kg = isX ? lyt.kgX : lyt.kgH;
            const uint32_t kLim = isX ? lyt.inputSize : lyt.hiddenSize;
            const uint32_t k0 = isX ? (g * lyt.kgX) : ((g - lyt.cGroupsX) * lyt.kgH);
            const uint32_t kw = gbc::layout::MinU(kLim - k0, kg);
            // A 切片现搬（x / h_prev 均按 K 组从 GM 进 aK；aH 全程只被回灌写）
            gbc::cube::CopyInNd2Nz(isX ? gmX_ : gmHPrev_, rowBase, k0, mNow, kw, kLim, lyt.aKOff);
            if (g == 0 && s < lyt.hiddenSize) {
                gbc::cube::CopyInBiasPad(gmBRu_, s, 2 * lyt.hiddenSize, gbc::layout::MinU(lyt.hiddenSize - s, w),
                                         lyt.biasSlotOff);
            }
            gbc::sync::WaitMte2ToMte1();
            // r 门（wRu 列块 [0,H)，bRu[0:H]）
            GateGemmRange(lyt.aKOff, kw, 0, kw, gmWRu_, isX ? k0 : (lyt.inputSize + k0), 0, 2 * lyt.hiddenSize,
                          (g == 0) ? 0 : 1, (g == 0) ? lyt.biasSlotOff : 0u, s, mNow);
            gbc::sync::WaitMToFix();
            gbc::cube::DrainToUB(lyt.rBarOff, 0, w, mNow, frameN, w);
            gbc::sync::WaitFixToM(); // L0C 复用于 u 门
            if (g == 0 && s < lyt.hiddenSize) {
                gbc::cube::CopyInBiasPad(gmBRu_, lyt.hiddenSize + s, 2 * lyt.hiddenSize,
                                         gbc::layout::MinU(lyt.hiddenSize - s, w), lyt.biasSlotOff);
                gbc::sync::WaitMte2ToMte1();
            }
            // u 门（wRu 列块 [H,2H)，bRu[H:2H]）；A 切片与 r 门同槽复用（同 k 区间）
            GateGemmRange(lyt.aKOff, kw, 0, kw, gmWRu_, isX ? k0 : (lyt.inputSize + k0), lyt.hiddenSize,
                          2 * lyt.hiddenSize, (g == 0) ? 0 : 1, (g == 0) ? lyt.biasSlotOff : 0u, s, mNow);
            gbc::sync::WaitMToFix();
            gbc::cube::DrainToUB(lyt.uBarOff, 0, w, mNow, frameN, w);
            gbc::sync::CubeSignalVec(); // 本轮 r/u 部分和已落 UB（列片 s）
        }
    }

    // ---- 等待 AIV 把全部列片的 h⊙r 回灌进 L1 aH ----
    // V2C 为 FIFO barrier：消费末列片末组的那一轮即蕴含前面全部轮次（含各列片的
    // FeedbackToL1）已完成；CubeWaitVec 尾随的 PIPE_ALL 使 aH 对后续 MTE1 可见。
    gbc::sync::CubeWaitVec(); // 内含 PIPE_ALL：pass0 末轮 drain 的 FIX 亦已排空

    // ---- pass1 · c 门：[x | h⊙r] @ wC + bC，同款列片外提 × split-K 分组。
    // x 段按 K 组从 GM 现搬进 aK；h 段读 **aH 全幅回灌槽**（pass0 各列片已把
    // h⊙r 写满 [0,Hp) 列），故 h 段的 kLo/kHi 是 aH 内的绝对列区间。
    // bias 仅首组种子。每组一段 Mmad → drain cBar → C2V，轮间 CubeWaitVec 为 cBar
    // 的 WAR 屏障。----
    for (uint32_t s = 0; s < lyt.padHidden; s += lyt.nL0c) {
        const uint32_t w = gbc::layout::MinU(lyt.nL0c, lyt.padHidden - s);
        const uint32_t frameN = gbc::layout::MinU(lyt.nL0c, lyt.nAl - s);
        for (uint32_t g = 0; g < lyt.cGroups; ++g) {
            if (s > 0 || g > 0) {
                gbc::sync::CubeWaitVec(); // AIV 已消费上一轮 cBar
                gbc::sync::WaitFixToM();  // 上一轮 drain 排空后方可覆写 L0C
            }
            const bool isX = (g < lyt.cGroupsX);
            const uint32_t kg = isX ? lyt.kgX : lyt.kgH;
            const uint32_t kLim = isX ? lyt.inputSize : lyt.hiddenSize;
            const uint32_t k0 = isX ? (g * lyt.kgX) : ((g - lyt.cGroupsX) * lyt.kgH);
            const uint32_t kw = gbc::layout::MinU(kLim - k0, kg);
            if (isX) {
                gbc::cube::CopyInNd2Nz(gmX_, rowBase, k0, mNow, kw, kLim, lyt.aKOff);
                if (g == 0 && s < lyt.hiddenSize) {
                    gbc::cube::CopyInBiasPad(gmBC_, s, lyt.hiddenSize, gbc::layout::MinU(lyt.hiddenSize - s, w),
                                             lyt.biasSlotOff);
                }
                gbc::sync::WaitMte2ToMte1();
                GateGemmRange(lyt.aKOff, kw, 0, kw, gmWC_, k0, 0, lyt.hiddenSize, (g == 0) ? 0 : 1,
                              (g == 0) ? lyt.biasSlotOff : 0u, s, mNow);
            } else {
                // h 段：A 为 aH 全幅回灌槽，K 区间用绝对列偏移 [k0, k0+kw)。
                // bias 只可能落在 g==0，而 cGroupsX ≥ 1 保证 g==0 恒为 x 段组，
                // 故本支无 bias 装载（seedMode 恒 1 = Plain 覆写，组间由 AIV 合并）。
                GateGemmRange(lyt.aHOff, lyt.hiddenSize, k0, k0 + kw, gmWC_, lyt.inputSize + k0, 0, lyt.hiddenSize, 1,
                              0u, s, mNow);
            }
            gbc::sync::WaitMToFix();
            gbc::cube::DrainToUB(lyt.cBarOff, 0, w, mNow, frameN, w);
            gbc::sync::CubeSignalVec(); // 本轮部分和已落 UB（列片 s）
        }
    }
}

// ---------------------------------------------------------------------------
// CubeHalf — 本 cluster 的全部 m-chunk（batch 行切，无跨核栅栏）
// ---------------------------------------------------------------------------
__aicore__ inline void GruBlockCellKernel::CubeHalf()
{
    const Layout& lyt = layout_;
    // ⚠ 950 核号约定：AIC 的 GetBlockIdx() 即 cluster 号
    const uint32_t cluster = static_cast<uint32_t>(AscendC::GetBlockIdx());
    uint32_t blockBase;
    uint32_t rowsThisCore;
    lyt.RowDispatch(cluster, blockBase, rowsThisCore); // 满行切/商余分核双模型行分派
    if (blockBase >= lyt.batchSize) {
        return; // 无行的 cluster：与伴 AIV 一同早退，不参与任何 flag 轮
    }
    const uint32_t nChunk = gbc::layout::CeilDiv(rowsThisCore, lyt.mChunk);
    for (uint32_t ci = 0; ci < nChunk; ++ci) {
        const uint32_t mNow = gbc::layout::MinU(lyt.mChunk, rowsThisCore - ci * lyt.mChunk);
        CubeChunk(blockBase + ci * lyt.mChunk, mNow, ci == 0);
    }
    // 收尾等待：消费末块末轮的 V2C，使整个 launch 的 V2C 轮次零残留（跨 launch
    // 的 flag 残留可能满足下一次 launch 的早期等待——防患于未然）。
    gbc::sync::CubeWaitVec();
    AscendC::PipeBarrier<PIPE_ALL>;
}

// ---------------------------------------------------------------------------
// VectorChunk — 一个 m-chunk 的 AIV 侧：pass0 全列片 → pass1 全列片
// ---------------------------------------------------------------------------
__aicore__ inline void GruBlockCellKernel::VectorChunk(uint32_t rowBase, uint32_t mNow)
{
    const Layout& lyt = layout_;
    AscendC::LocalTensor<float> rBar(AscendC::TPosition::VECOUT, lyt.rBarOff, lyt.planeElems);
    AscendC::LocalTensor<float> uBar(AscendC::TPosition::VECOUT, lyt.uBarOff, lyt.planeElems);
    AscendC::LocalTensor<float> cBar(AscendC::TPosition::VECOUT, lyt.cBarOff, lyt.planeElems);
    AscendC::LocalTensor<float> rAcc(AscendC::TPosition::VECCALC, lyt.rAccOff, lyt.planeElems);
    AscendC::LocalTensor<float> rComp(AscendC::TPosition::VECCALC, lyt.rCompOff, lyt.planeElems);
    AscendC::LocalTensor<float> uAcc(AscendC::TPosition::VECCALC, lyt.uAccOff, lyt.planeElems);
    AscendC::LocalTensor<float> uComp(AscendC::TPosition::VECCALC, lyt.uCompOff, lyt.planeElems);
    AscendC::LocalTensor<float> hp(AscendC::TPosition::VECCALC, lyt.hpOff, lyt.planeElems);
    AscendC::LocalTensor<float> hr(AscendC::TPosition::VECCALC, lyt.hrOff, lyt.planeElems);
    AscendC::LocalTensor<float> cAcc(AscendC::TPosition::VECCALC, lyt.cAccOff, lyt.planeElems);
    AscendC::LocalTensor<float> cComp(AscendC::TPosition::VECCALC, lyt.cCompOff, lyt.planeElems);
    AscendC::LocalTensor<float> t1(AscendC::TPosition::VECCALC, lyt.t1Off, lyt.planeElems);
    AscendC::LocalTensor<float> t2(AscendC::TPosition::VECCALC, lyt.t2Off, lyt.planeElems);
    AscendC::LocalTensor<float> t3(AscendC::TPosition::VECCALC, lyt.t3Off, lyt.planeElems);
    AscendC::LocalTensor<uint8_t> msk(
        AscendC::TPosition::VECCALC, lyt.mskOff,
        gbc::layout::CeilAlign(lyt.planeElems / gbc::layout::BITS_PER_BYTE, gbc::layout::C0F));
    AscendC::LocalTensor<float> aH(AscendC::TPosition::A1, lyt.aHOff, lyt.aHElems);

    // 与 drain 相同的 stripe（本 AIV 独占的行区间）
    const gbc::layout::RowStripe stripe = gbc::layout::DrainStripe(mNow, true,
                                                                   static_cast<uint32_t>(AscendC::GetSubBlockIdx()));
    const bool hasRows = stripe.count > 0;
    const uint32_t gRow = rowBase + stripe.base; // 本 AIV 起始的全局行

    // ---- pass0：逐列片完成 r/u 的补偿累加 → 门激活 → reset_before 乘 → 落 GM ----
    // 每组：VecWaitCube → rBar/uBar 并入 (rAcc,rComp)/(uAcc,uComp) → VecSignalCube
    // （下一轮 drain 的 WAR 屏障）。g=0 直接以首组部分和初始化累加器。
    // ⚠ 列片收尾（finalize/sigmoid/copyout/hp/VF/hr 落 GM）必须并入**末组轮内**再
    // VecSignalCube：V2C 按 FIFO 计数配对，且 cube 的 pass0→pass1 CubeWaitVec 消费的
    // 正是末列片末组的 V2C——收尾若单独成轮，cube 会在 hr 尚未落 GM 时就开始 pass1
    // 读 aH（静默错数）。并入后每块 V2C 严格 2·nTiles·cGroups 设 = 同数等，轮次配平。
    for (uint32_t s = 0; s < lyt.padHidden; s += lyt.nL0c) {
        const uint32_t w = gbc::layout::MinU(lyt.nL0c, lyt.padHidden - s);
        const uint32_t tileCols = (s < lyt.hiddenSize) ? gbc::layout::MinU(w, lyt.hiddenSize - s) : 0;
        const uint32_t work = stripe.count * w;
        const uint64_t gmOff = static_cast<uint64_t>(gRow) * lyt.hiddenSize + s;
        const uint16_t rep = static_cast<uint16_t>(AscendC::CeilDivision(work, VL_F32));

        // CopyOut / h_prev 搬入共用：每行 tileCols 精确；stride=0 时硬件按 32B 圆整
        // 源/目的行距（UB 侧自动得 w*4 = CeilAlign(tileCols*4,32)，GM 侧精确 tileCols*4）
        AscendC::DataCopyExtParams rowExt;
        rowExt.blockCount = static_cast<uint16_t>(stripe.count);
        rowExt.blockLen = tileCols * sizeof(float);
        rowExt.srcStride = 0;
        rowExt.dstStride = 0;

        if (hasRows) {
            AscendC::Duplicate(rComp, 0.0f, work);
            AscendC::Duplicate(uComp, 0.0f, work);
        }
        for (uint32_t g = 0; g < lyt.cGroups; ++g) {
            gbc::sync::VecWaitCube();
            AscendC::PipeBarrier<PIPE_ALL>();
            if (hasRows) {
                if (g == 0) {
                    AscendC::DataCopy(rAcc, rBar, work);
                    AscendC::DataCopy(uAcc, uBar, work);
                    // 轮尾定向事件（范式误区3错误3）：rBar/uBar 的 V 读须先于本轮
                    // VecSignalCube 的 MTE3 跨核置位完成——命名 V→MTE3 hazard。
                    gbc::sync::WaitVToMte3();
                } else {
                    // Neumaier（Knuth TwoSum，无分支形态）：t = a + p 的舍入损失进补偿项。
                    // ⚠ accumulator 回拷（UB→UB DataCopy，V 管指令）与下一链对 t1 的复写
                    // 同属 V 管，程序序即保序；此处 PIPE_V 为条款口径的同管防御标记。
                    AscendC::Add(t1, rAcc, rBar, work);
                    AscendC::Sub(t2, rAcc, t1, work);
                    AscendC::Add(t2, t2, rBar, work);
                    AscendC::Add(rComp, rComp, t2, work);
                    AscendC::DataCopy(rAcc, t1, work);
                    AscendC::PipeBarrier<PIPE_V>(); // t1 拷贝读完成前不得复写（同管保序）
                    AscendC::Add(t1, uAcc, uBar, work);
                    AscendC::Sub(t2, uAcc, t1, work);
                    AscendC::Add(t2, t2, uBar, work);
                    AscendC::Add(uComp, uComp, t2, work);
                    AscendC::DataCopy(uAcc, t1, work);
                    // 轮尾定向事件（非末组轮）：uBar/rBar 的 V 读须先于 VecSignalCube 的
                    // MTE3 跨核置位——命名 V→MTE3 hazard。
                    gbc::sync::WaitVToMte3();
                }
                if (g == lyt.cGroups - 1) {
                    // 列片收尾（并入末轮，见上 ⚠）。hp 现拷进 t1（≡hpOff；Sigmoid 的
                    // t1 V 读与 MTE2 写之间有上一行 PIPE_ALL）
                    gbc::layout::FinFinalize(rAcc, rComp, t1, t2, msk, work); // r_bar 就绪
                    gbc::layout::FinFinalize(uAcc, uComp, t1, t2, msk, work); // u_bar 就绪
                    AscendC::PipeBarrier<PIPE_V>(); // FinFinalize 与 SigmoidVec 同为 V 管指令，同管保序
                    gbc::vector::SigmoidVec(rAcc, t1, t2, work); // r = σ(r_bar)（就地）
                    gbc::vector::SigmoidVec(uAcc, t1, t2, work); // u = σ(u_bar)（就地）
                    // 定向事件对（原 PIPE_ALL）：V 写 rAcc/uAcc → MTE3（CopyOut r/u/hr 读）
                    // 与 → MTE2（hp 现拷写 t1 槽）双 hazard，分别命名闭合。
                    gbc::sync::WaitVToMte3();
                    gbc::sync::WaitVToMte2();
                    AscendC::DataCopyPad(gmR_[gmOff], rAcc, rowExt); // 输出 r（fp32 直出，字节精确）
                    AscendC::DataCopyPad(gmU_[gmOff], uAcc, rowExt); // 输出 u（pass1 blend 经 t2 回读）
                    AscendC::DataCopyPad(hp, gmHPrev_[gmOff], rowExt,
                                         AscendC::DataCopyPadExtParams<float>{}); // h_prev 副本（t1 槽）
                    AscendC::PipeBarrier<PIPE_ALL>(); // MTE2 写 hp → VF 读（跨管必须全栅栏，见文件头）
                    // ★ reset_before：hr = h_prev ⊙ r（VF 主链；hr 落 rBar 平面——
                    // 末组 r-merge 已消费完该 drain，同 AIV 程序序）
                    asc_vf_call<GruBlockCellResetMulVF<float>>(reinterpret_cast<__ubuf__ float*>(hr.GetPhyAddr()),
                                                               reinterpret_cast<__ubuf__ float*>(hp.GetPhyAddr()),
                                                               reinterpret_cast<__ubuf__ float*>(rAcc.GetPhyAddr()),
                                                               work, VL_F32, rep);
                    AscendC::PipeBarrier<PIPE_ALL>(); // VF 异步读闭合 → 回灌（必须全栅栏：VF 异步单元
                                                      // 完成不被命名 V 管事件闭合，定向化实测 pass1 全错）
                    // 回灌 UB→L1：只写 aH 的 [s, s+w) 列块区间、本 stripe 的行区间
                    // （950 独有，不过 GM）。pass0 的 h 段不读 aH，故与本片/后续片的
                    // pass0 GEMM 无竞争；pass1 由块级 CubeWaitVec 保证全幅已写满。
                    gbc::vector::FeedbackToL1(aH, hr,
                                              gbc::layout::NzLayout(mNow, lyt.padHidden, gbc::layout::C0F, mNow), w,
                                              s / gbc::layout::C0F, stripe);
                }
            }
            gbc::sync::VecSignalCube(); // ⚠ count==0 的 AIV 也必须 set——barrier
        }
    }

    // ---- pass1：逐列片完成 c_bar 的补偿累加 + 候选激活 + 状态更新 ----
    // 每组：VecWaitCube → cBar 并入 (cAcc,cComp) → VecSignalCube（下一轮 drain 的
    // WAR 屏障）。g=0 直接以首组部分和初始化累加器；g≥1 用 Neumaier：
    // t = cAcc + p; cComp += (cAcc − t) + p; cAcc = t（组间合并近精确）。
    for (uint32_t s = 0; s < lyt.padHidden; s += lyt.nL0c) {
        const uint32_t w = gbc::layout::MinU(lyt.nL0c, lyt.padHidden - s);
        const uint32_t tileCols = (s < lyt.hiddenSize) ? gbc::layout::MinU(w, lyt.hiddenSize - s) : 0;
        const uint32_t work = stripe.count * w;
        const uint64_t gmOff = static_cast<uint64_t>(gRow) * lyt.hiddenSize + s;
        const uint16_t rep = static_cast<uint16_t>(AscendC::CeilDivision(work, VL_F32));

        AscendC::DataCopyExtParams rowExt;
        rowExt.blockCount = static_cast<uint16_t>(stripe.count);
        rowExt.blockLen = tileCols * sizeof(float);
        rowExt.srcStride = 0;
        rowExt.dstStride = 0;

        if (hasRows) {
            AscendC::Duplicate(cComp, 0.0f, work); // 补偿项清零（首组前）
        }
        for (uint32_t g = 0; g < lyt.cGroups; ++g) {
            gbc::sync::VecWaitCube();
            AscendC::PipeBarrier<PIPE_ALL>();
            if (hasRows) {
                if (g == 0) {
                    AscendC::DataCopy(cAcc, cBar, work); // 首组部分和即累加器初值
                    // 轮尾定向事件（原 PIPE_ALL）：cBar 的 V 读先于本轮 VecSignalCube 的
                    // MTE3 跨核置位——命名 V→MTE3 hazard。
                    gbc::sync::WaitVToMte3();
                } else {
                    // Neumaier：大数吃小数的舍入损失进补偿项
                    AscendC::Add(t1, cAcc, cBar, work);   // t = cAcc + p
                    AscendC::Sub(t2, cAcc, t1, work);     // cAcc − t
                    AscendC::Add(t2, t2, cBar, work);     // + p
                    AscendC::Add(cComp, cComp, t2, work); // cComp += (cAcc − t) + p
                    AscendC::DataCopy(cAcc, t1, work);    // cAcc = t
                    // 轮尾定向事件（非末组轮，原 PIPE_ALL）：cBar 的 V 读先于 VecSignalCube
                    // 的 MTE3 跨核置位——命名 V→MTE3 hazard。
                    gbc::sync::WaitVToMte3();
                }
            }
            gbc::sync::VecSignalCube(); // ⚠ count==0 的 AIV 也必须 set——barrier
        }
        if (hasRows) {
            gbc::layout::FinFinalize(cAcc, cComp, t1, t2, msk, work); // c_bar 就绪（含有限性守卫）
            AscendC::PipeBarrier<PIPE_V>(); // FinFinalize 与 TanhVec 同为 V 管指令，同管保序
            // Tanh 的第 3 scratch 落 rAcc 平面（≡t3Off；rAcc 自 pass0 末列片 VF hr 后
            // 无人触及，pass1 各组亦只用 cAcc/cComp/t1/t2）
            gbc::vector::TanhVec(cAcc, cAcc, t1, t2, t3, msk, work); // c = tanh(c_bar)（分段补偿）
            gbc::sync::WaitVToMte3(); // V 写 cAcc → MTE3 读（原 PIPE_ALL；命名 V→MTE3）
            AscendC::DataCopyPad(gmC_[gmOff], cAcc, rowExt); // 输出 c
            AscendC::PipeBarrier<PIPE_ALL>(); // c 的 MTE3 读完成前不得就地改写（全栅栏：随后消费者是 VF，
                                              // MTE3→VF 界面不适用命名事件，保守 PIPE_ALL）
            // blend 双源现拷（Layout 别名表：uAcc≡cAcc 已被 pass1 复用、hp 副本在 t1 槽
            // 被本片各组 merge 覆写——两源均须重取；gmU_ 于 pass0 已落盘，回读值逐位
            // 相同，数学不变）
            AscendC::DataCopyPad(t2, gmU_[gmOff], rowExt, AscendC::DataCopyPadExtParams<float>{});     // u 回读副本
            AscendC::DataCopyPad(t1, gmHPrev_[gmOff], rowExt, AscendC::DataCopyPadExtParams<float>{}); // h_prev 副本
            AscendC::PipeBarrier<PIPE_ALL>(); // MTE2 写 t1/t2 → VF 读（跨管必须全栅栏，见文件头）
            // h = c + u·(hp − c)（VF 主链，Sub/Mul/Add 三步形态；就地写回 cAcc 平面）
            asc_vf_call<GruBlockCellBlendVF<float>>(reinterpret_cast<__ubuf__ float*>(cAcc.GetPhyAddr()),
                                                    reinterpret_cast<__ubuf__ float*>(cAcc.GetPhyAddr()),
                                                    reinterpret_cast<__ubuf__ float*>(t2.GetPhyAddr()),
                                                    reinterpret_cast<__ubuf__ float*>(t1.GetPhyAddr()), work, VL_F32,
                                                    rep);
            AscendC::PipeBarrier<PIPE_ALL>(); // VF 异步读闭合 → MTE3 输出 h（必须全栅栏，同上 VF 规则）
            AscendC::DataCopyPad(gmH_[gmOff], cAcc, rowExt); // 输出 h（cAcc 平面就地复用）
            // 下一列片首组的 DataCopy(cAcc/cComp) 为 V 管写，与本片末尾的 MTE3 读跨管：
            // 由下一片首轮的 VecWaitCube 后 PipeBarrier<PIPE_ALL> 闭合（与既有块间口径一致）。
        }
        // 末列片末组的 VecSignalCube 即本块的 V2C 收尾（下一块 pass0 drain 的 WAR
        // 屏障；本片后续 tanh/blend/copyout 只读 AIV 私有平面与 GM，与 cube 无竞争）。
    }
}

// ---------------------------------------------------------------------------
// VectorHalf — 本 cluster 的全部 m-chunk（与 CubeHalf 同一套行切/块切标量）
// ---------------------------------------------------------------------------
__aicore__ inline void GruBlockCellKernel::VectorHalf()
{
    const Layout& lyt = layout_;
    // ⚠ 950 核号约定：AIV 的 GetBlockIdx() 是扁平 subcore 号，÷ 核比得 cluster
    const uint32_t cluster = static_cast<uint32_t>(AscendC::GetBlockIdx()) /
                             static_cast<uint32_t>(AscendC::GetTaskRatio());
    uint32_t blockBase;
    uint32_t rowsThisCore;
    lyt.RowDispatch(cluster, blockBase, rowsThisCore); // 满行切/商余分核双模型行分派
    if (blockBase >= lyt.batchSize) {
        return;
    }
    const uint32_t nChunk = gbc::layout::CeilDiv(rowsThisCore, lyt.mChunk);
    for (uint32_t ci = 0; ci < nChunk; ++ci) {
        const uint32_t mNow = gbc::layout::MinU(lyt.mChunk, rowsThisCore - ci * lyt.mChunk);
        VectorChunk(blockBase + ci * lyt.mChunk, mNow);
    }
    AscendC::PipeBarrier<PIPE_ALL>;
}

// ---------------------------------------------------------------------------
// Process — MIX 分派（cube 半 / vector 半）
// ---------------------------------------------------------------------------
__aicore__ inline void GruBlockCellKernel::Process()
{
    if ASCEND_IS_AIC {
        CubeHalf();
    }
    if ASCEND_IS_AIV {
        VectorHalf();
    }
    AscendC::PipeBarrier<PIPE_ALL>;
}

#endif // GRU_BLOCK_CELL_KERNEL_H
