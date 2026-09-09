/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License).
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// =============================================================================
// gru_block_cell_package/op_kernel/arch35/gru_block_cell_kernel.h
// =============================================================================
//
// ROLE: GruBlockCell 的 Ascend 950PR (dav_3510 / arch35) MIX kernel —— cube 半
//   + vector 半同文件，按 `if ASCEND_IS_AIC / if ASCEND_IS_AIV` 分支（DESIGN.md
//   §5 开发视图 / §10 Kernel 侧计算方案）。
//
//   数学链（DESIGN.md §1.3，reset_before 变体，fp32 全链直出无 Cast）：
//     r_u_bar = [x, h_prev]·wRu + bRu        (pass0：门控 GEMM，K = I+H)
//     r = σ(r_u_bar[:, 0:H])   u = σ(r_u_bar[:, H:2H])
//     c = tanh([x, h_prev⊙r]·wC + bC)        (pass1：候选 GEMM，K = I+H)
//     h = c + u·(h_prev − c)
//
//   流水线（DESIGN-BRANCH-0.md §3，单 launch MIX 1 AIC : 2 AIV，两段 GEMM 步内串行，
//   pass1 依赖 pass0 输出的 r 经 UB→L1 回灌）：
//     AIC : [A/bias 搬入] pass0(r,u 两门 GEMM)→Fixpipe(isToUB)→C2V
//           CubeWaitVec(等 AIV 回灌 h⊙r)→pass1(c GEMM)→Fixpipe→C2V
//     AIV : VecWaitCube→σ(r/u)→CopyOut r/u→h_prev 副本→hr=h_prev⊙r(VF)→
//           FeedbackToL1(UB→L1)→V2C
//           VecWaitCube→tanh(c)→CopyOut c→h=c+u·(hp−c)(VF, 就地)→CopyOut h→V2C
//
// DATAFLOW REALIZATION NOTES（对 DESIGN.md §10.5 字面伪码的三处等价实现期落定，
//   均由 §4.2 测试矩阵的 shape 契约（I/H 任意 ≥1，非 8/16 对齐）强制）：
//   1. N 方向 pad 到 Hp = CeilAlign(H, 8)（§6 小 N pad 的推广；Layout 字段
//      padHidden，下文 Hp 均指该量）：Fixpipe(isToUB)
//      要求 drain 宽度 32B 对齐（kernel_struct_fixpipe.h CheckFixpipeParams：
//      nSize*sizeof(T)%32==0），H%8≠0 时以 Hp 为 drain 宽度，pad 列承载 L1/BT
//      尾块垃圾（Mmad k 按 H 精确截断，pad 列不贡献），CopyOut 按每行 H 字节精确
//      截断（DataCopyPad，§2.4；UB 源行距自动圆整到 Hp*4）。
//   2. pass0 的 r/u 两门拆为两次独立 N=Hp 的 GEMM（DESIGN §10.5 的 GatherPlane 在
//      H%8≠0 时 blockLen 不可表达；两门分立后 drain 直接产出连续 [m,Hp] 平面，门序
//      r|u 语义不变——wRu 列块 [0,H)/[H,2H) 分别作 B 操作数）。
//   3. K 按 I/H 边界分两段 Mmad（x 段带 BT 偏置种子 + h 段累加），再按 kc 行分块
//      装入 L0B（单 tile B 操作数 [K,N] 超 64KB——§9.4 L1 常驻超限回退的推广；
//      Mmad 尾块 k 精确截断，无需补零）。
//   4. x 的 A 平面按 k-group 流式装载（大 I 的 L1 溢出根因修复）：整幅
//      [mChunk, I] NZ 布局的 L1 足迹 ≈ 64×I 字节（rowsAligned≥16 的分形下限），
//      I 声明域内可达 65535（host gate 上界 2^31−1）⇒ 大 I 必然击穿 512KB L1
//      （实测 I=5998：aX 375KB + aH/b/bias 159KB = 534KB；I=384×rowsAligned=496：
//      aX 744KB——MTE2 写越 L1 界，设备报 aicore error 263/82 + l1 error info）。
//      改为每个 split-K 组把该组 K 区间的 x 切片 [mNow, ≤kgX] 现搬进小槽 aXg
//      （kgX 恒 16 ⇒ 足迹 ≤ 64×rowsAligned 字节，与 I 无关；组内 r/u 两门复用
//      同一切片，pass1 x 段重搬）。aH 仍整幅常驻（pass1 回灌 h⊙r 需要
//      [mNow, Hp] 全平面）。B 操作数的 L1 常驻同样按 N 片收窄（见
//      GateGemmRange 注释）：原整幅 [kc, nAl] 槽 64×nAl 字节在 nAl>1024 时与 aH
//      叠加击穿 L1（H=4096 实测 574KB → MTE 越界）；片驻 [kc, nSlice] 槽恒 64KB。
//      收窄后 L1 上界 ≈ 64×rowsAl(aXg) + 512×CeilDiv(Hp,8)(aH) + 64KB(b) +
//      12×nAl(bias)——在可行域（Hp ≤ 4096，由 L0C 256KB = 16×nAl×4B 所界）内
//      恒 ≤ ~378KB；Hp > 4096 为现架构不可行（L0C 满幅 N 列 + drain 全宽读，
//      H/N 方向分片需设计裁定），由 host tiling gate 干净拒绝
//      （CheckHiddenUbCapacity）。
//   5. AIV 工作集平面 14 → 8（大 H UB 溢出修复）：静态足迹原为
//      14×[rowsMax,Hp] 平面（drain/累加器/补偿/scratch 全分立），rowsMax=1
//      （大 H 的 mChunk 下限）时 56.5×Hp 超 196KB——H>~3476 即 UB 越界
//      （EZ9999，冻结套件 22 例属此类）。经生命周期核验的别名复用缩到
//      8 平面（≡ DESIGN §9.1 perRowBytes=32H 的 8 平面模型）：hr≡rBar、
//      cBar≡uBar、cAcc≡uAcc、cComp≡uComp、hp 两现拷≡t1、u 回读≡t2、
//      Tanh 第 3 scratch≡rAcc（B 端）——别名先序逐条见 Layout UB 段注释；
//      blend 的 u/hp 双源改为 GM 现拷（值逐位相同，数学不变）。mChunk 预算
//      公式有意保留 14 平面保守口径（块切分/轮次/数值与修复前逐位一致）。
//      新容量界 Hp ≤ 6088，超界由 host tiling gate 干净拒绝（见
//      gru_block_cell_tiling_arch35.cpp CheckHiddenUbCapacity）。
//   M 方向：rowsPerCore 行按 mChunk 分块处理（tiling 的 sM 16 行下限 × 大 H 的 UB
//   预算冲突时核内细分；每块独立走完整 pass0→epilogue0→pass1→epilogue1 双轮）。
//
// SYNC（DESIGN.md §10.6，DESIGN-BRANCH-0 §3）：
//   H1 pass0 drain→AIV 读 : CubeSignalVec/VecWaitCube (CrossCoreSetFlag<0x2,PIPE_FIX>)
//   H2 AIV 回灌→AIC 读    : VecSignalCube/CubeWaitVec (CrossCoreSetFlag<0x2,PIPE_MTE3>；
//                           ⚠ V2C 是 barrier——两个 AIV 都要 set，cube 只消费一次)
//   H3 pass1 drain→AIV 读 : 同 H1
//   核内 MTE2/MTE1/M/FIX/V 顺序沿用 sh:: 定向事件族（sync_helper 同源）。
//   无跨核栅栏（batch 行切，块间零依赖，DESIGN §9.5）。
//
// VF 主链（工作流硬约束 + DESIGN §1.3 代数重排）：
//   GruBlockCellResetMulVF  hr = hp ⊙ r        （★ reset_before 逐元素乘）
//   GruBlockCellBlendVF     h  = c + u·(hp−c)   （Sub/Mul/Add 三步形态，就地）
//   激活 σ/tanh 用 HL 链（regbase VF 无 Reg::Sigmoid/Reg::Tanh，DESIGN §11.1）；
//   tanh 为分段补偿实现（默认 INTRINSIC 近零区 1.67e7 ULP，DESIGN §1.4 精度点②），
//   饱和 clamp 用 Select 而非 Mins——Mins 按 minNum 语义会吞 NaN，破坏 §1.4 的
//   NaN 逐元素传播契约。
//
// OPERATOR NAME VARIANTS:
//   PascalCase   : GruBlockCell   — GruBlockCellKernel 类、VF 函数前缀
//   snake_case   : gru_block_cell  — 文件名
//   UPPER_SNAKE  : GRU_BLOCK_CELL  — （本文件未直接使用）
// =============================================================================

#ifndef GRU_BLOCK_CELL_KERNEL_H
#define GRU_BLOCK_CELL_KERNEL_H

#include "kernel_operator.h"              // Ascend C kernel framework
#include "gru_block_cell_tiling_struct.h" // GruBlockCellTilingData（DESIGN §7）

// ===========================================================================
// 基础常量与纯标量布局算术（onchip_budget.h / cube_helper.h 同源，fp32 单dtype版）
// ===========================================================================
namespace gru {

constexpr uint32_t CUBE_BLOCK = 16; // M/N 侧分形边长（元素，与 dtype 无关）
constexpr uint32_t C0_BYTES = 32;   // ⚠ 字节；fp32 的 C0 = 8 元素（分形 16x8）
constexpr uint32_t C0F = C0_BYTES / sizeof(float);
constexpr uint32_t BT_ALIGN = 64; // BT 表突发粒度（字节）

// 片上容量（dav_3510，buffer_limits.hpp 同源）
constexpr uint32_t CAP_L0B = 64 * 1024;
constexpr uint32_t CAP_L0C = 256 * 1024; // CO1 fp32 满幅（DESIGN.md §9.4 arch35 常量）
// AIV 侧可用 UB（DESIGN-BRANCH-0 §4：arch35 196608B；两 AIV 各一份）
constexpr uint32_t UB_AVAIL = 196608;
// UB 预算/静态足迹公式常量（Layout 构造器；与 tiling 侧 CheckHiddenUbCapacity
//   同源同界——host gate 复刻下列公式做前置拒绝，改动须双侧同步）：
constexpr uint32_t BUDGET_PLANE_NUM = 14;   // mChunk 预算的保守平面数（有意保留，见构造器注释）
constexpr uint32_t STATIC_PLANE_NUM = 8;    // 别名复用后的静态 UB 平面数
constexpr uint32_t UB_RESERVE_BYTES = 1024; // UB 预留对齐余量

__aicore__ inline uint32_t CeilDiv(uint32_t a, uint32_t b) { return (a + b - 1) / b; }
__aicore__ inline uint32_t CeilAlign(uint32_t a, uint32_t b) { return CeilDiv(a, b) * b; }
__aicore__ inline uint32_t MinU(uint32_t a, uint32_t b) { return (a < b) ? a : b; }

// ---------------------------------------------------------------------------
// Bump — 单一 on-chip buffer 的运行期布局器（每笔分配对齐 32B；DataCopy 族以
// 32B 块表达长度/步长，不对齐的起始偏移会整块漂移）。
// ---------------------------------------------------------------------------
struct Bump {
    uint32_t cur;
    __aicore__ inline explicit Bump(uint32_t base = 0) : cur(base) {}
    __aicore__ inline uint32_t Take(uint32_t bytes)
    {
        uint32_t o = cur;
        cur += CeilAlign(bytes, C0_BYTES);
        return o;
    }
    template <typename T>
    __aicore__ inline uint32_t TakeT(uint32_t elems)
    {
        return Take(elems * sizeof(T));
    }
};

// ---------------------------------------------------------------------------
// NzLayout — NZ 分形布局（(m,k) → (k/c0)*rowsAligned*c0 + m*c0 + k%c0）。
//   rowsAligned 是**父 tile**的对齐行数（外层步长），与 rows 分立：紧凑 tile 与
//   大 tile 的列块切片同形不同步长（DESIGN §10.9 门平面抽取 stride 陷阱同源）。
// ---------------------------------------------------------------------------
struct NzLayout {
    uint32_t rows;
    uint32_t cols;
    uint32_t c0;
    uint32_t rowsAligned;

    __aicore__ inline NzLayout(uint32_t r, uint32_t c, uint32_t c0In, uint32_t parentRows)
        : rows(r), cols(c), c0(c0In), rowsAligned(CeilAlign(parentRows, CUBE_BLOCK))
    {}
    __aicore__ inline uint32_t ColBlock(uint32_t kb) const { return kb * rowsAligned * c0; }
};

// ---------------------------------------------------------------------------
// RowStripe — 一个 AIV 独占的行区间。L1 无写仲裁，双 AIV 回灌安全完全依赖
//   「写回分区 == drain 交付分区」这一构造不变量（DESIGN §10.3 RowStripe 同源）。
// ---------------------------------------------------------------------------
struct RowStripe {
    uint32_t base;
    uint32_t count;
};

// Fixpipe(isToUB) 交付给单 AIV 的行数（ALLOCATION 上界；odd m 下 AIV1 实际
// 有效行数少一，pad 行不携带数据）。
__aicore__ inline uint32_t DrainRowsMax(uint32_t m, bool splitM) { return splitM ? CeilDiv(m, 2) : m; }

// ---------------------------------------------------------------------------
// FinFinalize — Neumaier 累加的收尾：acc += comp，附有限性守卫（2-scratch 形态：
//   t1 先承载 |acc| 供比较，消费后复用作 acc+comp——UB 平面数从 14 缩到
//   8 时去掉了独立 t3 平面，A/B 端收尾与激活共用 t1/t2 两 scratch）。
//   部分和含 ±Inf/NaN 时 TwoSum 的补偿项无定义（Inf−Inf=NaN），按 §1.4
//   「Inf 经激活饱和 / NaN 逐元素传播」契约直接采用主和：
//     msk = (|acc| ≤ FLT_MAX)（NaN 比较恒 false）；acc = msk ? acc+comp : acc。
// ---------------------------------------------------------------------------
constexpr float FLT_MAX_LIMIT = 3.402823466385288598e+38F; // FLT_MAX

__aicore__ inline void FinFinalize(const AscendC::LocalTensor<float>& acc, const AscendC::LocalTensor<float>& comp,
                                   const AscendC::LocalTensor<float>& t1, const AscendC::LocalTensor<float>& t2,
                                   const AscendC::LocalTensor<uint8_t>& msk, uint32_t n)
{
    AscendC::Abs(t1, acc, n);
    AscendC::Duplicate(t2, FLT_MAX_LIMIT, n);
    AscendC::Compares(msk, t1, t2, AscendC::CMPMODE::LE, n); // finite 判定（NaN 恒 false）
    AscendC::Add(t1, acc, comp, n);                          // t1 = acc+comp（|acc| 已被消费，scratch 复用）
    AscendC::Select(acc, msk, t1, acc, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, n);
}

// DrainToUB(splitM=true) 交给本 AIV 的 stripe：每 AIV 得 CeilDiv(m,2) 行、
//   AIV k 从 k*CeilDiv(m,2) 起（硬件实测 CeilDiv 而非 m/2；m=1 时 AIV1 为 0 行）。
__aicore__ inline RowStripe DrainStripe(uint32_t m, bool splitM, uint32_t subBlockIdx)
{
    RowStripe s;
    if (splitM) {
        const uint32_t half = CeilDiv(m, 2);
        s.base = subBlockIdx * half;
        s.count = (s.base >= m) ? 0 : (MinU(m - s.base, half));
    } else {
        s.base = 0;
        s.count = (subBlockIdx == 0) ? m : 0;
    }
    return s;
}

} // namespace gru

// ===========================================================================
// ch:: — AIC 侧数据通路（cube_helper.h 同源，fp32 特化）
//   GM → L1 → L0A/L0B/BT → Mmad → L0C → UB，全部由 cube 发射。
//   无 TPipe / 无 Matmul<> / 无 REGIST_MATMUL_OBJ（KFC 禁令，DESIGN §10）。
// ===========================================================================
namespace ch {

using gru::Bump;
using gru::C0F;
using gru::CeilAlign;
using gru::CeilDiv;
using gru::CUBE_BLOCK;
using gru::NzLayout;

// BT 表足迹（元素）：按 64B 突发粒度向上取整（copy_cbuf_to_bt 断言 blockLen 为
// 偶数个 4B 元素即 8 的倍数；64B 对齐后恒满足）。
__aicore__ inline uint32_t BtElems(uint32_t n)
{
    return gru::CeilAlign(n * sizeof(float), gru::BT_ALIGN) / sizeof(float);
}

// GM(ND) → L1(NZ)。parentRows 通常即 rows；写入更大 tile 的列块切片时传父行数。
//   k 尾块（cols 非 8 倍）的末分形 pad 通道不写（保留 L1 旧值）——Mmad 的 k 精确
//   截断使其不贡献（实测 K-tail free，无需补零纪律）。
template <typename T>
__aicore__ inline void CopyInNd2Nz(const AscendC::LocalTensor<T>& l1, const AscendC::GlobalTensor<T>& gm, uint32_t rows,
                                   uint32_t cols, uint32_t srcRowStride, uint32_t parentRows)
{
    AscendC::Nd2NzParams p;
    p.ndNum = 1;
    p.nValue = static_cast<uint16_t>(rows);
    p.dValue = static_cast<uint16_t>(cols);
    p.srcNdMatrixStride = 0;
    // srcDValue 在 3510（__NPU_ARCH__==3510）为 uint64_t
    // （kernel_struct_data_copy.h），直接承载大跨度 srcRowStride（=Layout.inputSize，host
    // gate 上界 2^31−1，见 tiling_struct.h GRU_BLOCK_CELL_MAX_DIM），不得经
    // uint16_t 截断。
    p.srcDValue = srcRowStride;
    p.dstNzC0Stride = static_cast<uint16_t>(CeilAlign(parentRows, CUBE_BLOCK));
    p.dstNzNStride = 1;
    p.dstNzMatrixStride = 0;
    AscendC::DataCopy(l1, gm, p);
}

// bias GM → L1：字节精确（长度 2H/H 来自用户 shape，禁用 32B 截断的 DataCopy，
// DESIGN §2.4 / RNN 范式不变量 #7）。dst 需 BtElems 容量（BT 装载按 64B 圆整读）。
__aicore__ inline void CopyInBiasPad(const AscendC::LocalTensor<float>& l1, const AscendC::GlobalTensor<float>& gm,
                                     uint32_t elems)
{
    AscendC::DataCopyExtParams p;
    p.blockCount = 1;
    p.blockLen = elems * sizeof(float);
    p.srcStride = 0;
    p.dstStride = 0;
    AscendC::DataCopyPadExtParams<float> pad; // isPad=false：仅精确长度，不补值
    AscendC::DataCopyPad(l1, gm, p, pad);
}

// L1(NZ) → L0A(NZ)：直拷（两侧同为 NZ；分形布局实测唯一解，勿加转置）。
// ⚠ 签名收 layout 而非裸 m：一个 m 同时驱动 mStep/srcStride/dstStride，Mmad 再以
//   自身 m 读 L0A——四者必须同数（tile parent extent == SplitA m == Mmad m）。
template <typename T>
__aicore__ inline void SplitA(const AscendC::LocalTensor<T>& l0a, const AscendC::LocalTensor<T>& l1,
                              const gru::NzLayout& src, uint32_t k)
{
    const uint32_t mFrac = src.rowsAligned / CUBE_BLOCK;
    AscendC::LoadData2DParamsV2 p;
    p.mStep = static_cast<uint16_t>(mFrac);
    p.kStep = static_cast<uint16_t>(CeilDiv(k, gru::C0_BYTES / sizeof(T)));
    p.srcStride = static_cast<uint16_t>(mFrac);
    p.dstStride = static_cast<uint16_t>(mFrac);
    AscendC::LoadData(l0a, l1, p);
}

// L1(NZ) → L0B(ZN)：必须转置（L0B 原生 ZN）。fp32 专属参数：转置粒度恒 16x16
//   元素 = 2 个 16x8 源分形，一次 repeat 吃 kFrac 间隔的两个源分形（LoadData2DParams
//   的 V1 转发构造硬编码 srcFracGap=0 抓相邻对——实测错位，必须 V2 结构体）。
//   ⚠ srcStride/dstFracGap/srcFracGap 是公式（kFrac/nRep 的函数），不是常数。
//   n0 为 N 分片基列：源基址平移到 L1 tile 的列块 n0/8（块内行按 16 行
//   分形排布，列块步长 kFrac×128 元素）；片宽 n 的源访问覆盖 2*CeilDiv(n,16) 个
//   n 块——B tile 按 nAl 列分配即全覆盖（超读落在 pad 列 → L0C pad 列 → 不 drain）。
//   n0=0 且 n=nAl 时与分片前行为逐位一致。
template <typename T>
__aicore__ inline void SplitB(const AscendC::LocalTensor<T>& l0b, const AscendC::LocalTensor<T>& l1, uint32_t k,
                              uint32_t n, uint32_t n0)
{
    static_assert(sizeof(T) == 4, "SplitB here is the fp32 two-fractal form (DESIGN-BRANCH-0 §5 ★)");
    const uint32_t kFrac = CeilDiv(k, CUBE_BLOCK);
    const uint32_t nRep = CeilDiv(n, CUBE_BLOCK);
    const uint32_t dstOffset = nRep * CUBE_BLOCK * CUBE_BLOCK;
    const uint32_t srcOffset = CUBE_BLOCK * gru::C0_BYTES / sizeof(T); // 一个分形，恒 512B
    const uint32_t srcBase = (n0 / (gru::C0_BYTES / sizeof(T))) * kFrac * srcOffset;
    AscendC::LoadData2dTransposeParamsV2 p;
    p.startIndex = 0;
    p.repeatTimes = static_cast<uint8_t>(nRep);
    p.srcStride = static_cast<uint16_t>(2 * kFrac); // 一次 repeat 吃两个 512B 单位
    p.dstGap = 0;
    p.dstFracGap = static_cast<uint16_t>(nRep - 1);  // 两个目的半块间隔 nRep-1 单位
    p.srcFracGap = static_cast<uint16_t>(kFrac - 1); // 两个源分形间隔 kFrac-1（非相邻）
    p.addrMode = 0;
    for (uint32_t i = 0; i < kFrac; ++i) {
        AscendC::LoadDataWithTranspose(l0b[i * dstOffset], l1[srcBase + i * srcOffset], p);
    }
}

// L1 → BT（bias 表）：BT 硬件把一行 bias 广播到全部 M 行，免 UB 侧逐行复制。
__aicore__ inline void LoadBiasToBT(const AscendC::LocalTensor<float>& bt, const AscendC::LocalTensor<float>& l1Bias,
                                    uint32_t n)
{
    AscendC::DataCopyParams cp;
    cp.blockCount = 1;
    cp.blockLen = static_cast<uint16_t>(gru::CeilAlign(n * sizeof(float), gru::BT_ALIGN) / AscendC::ONE_BLK_SIZE);
    cp.srcStride = 0;
    cp.dstStride = 0;
    AscendC::DataCopy(bt, l1Bias, cp);
}

// Mmad 的 m 有下限 2（m=1 实测静默错数；多余输出行落在 L0C pad 行，drain 按真实
// m 交付、不读 pad 行）。
__aicore__ inline uint32_t MmadM(uint32_t m) { return (m < 2) ? 2 : m; }

// 4 操作数带 BT 偏置：bias 张量的 C2 位推导 cmatrixSource=true，BT 地址取自张量
//   （per-call 寻址）。⚠ cmatrixInitVal 必须 false——true 会丢弃 BT 种子
//   （DESIGN §10.9 cmatrixSource 生命周期；每门首个 Mmad 各自置位一次）。
template <typename TC, typename TA, typename TB>
__aicore__ inline void MmadBias(const AscendC::LocalTensor<TC>& l0c, const AscendC::LocalTensor<TA>& l0a,
                                const AscendC::LocalTensor<TB>& l0b, const AscendC::LocalTensor<float>& bt, uint32_t m,
                                uint32_t n, uint32_t k)
{
    AscendC::MmadParams mp;
    mp.m = MmadM(m);
    mp.n = CeilAlign(n, CUBE_BLOCK); // ⚠ CUBE_BLOCK（16 元素）而非 32B；与 L0C 布局一致
    mp.k = k;                        // k 精确截断：尾块 pad 通道不贡献
    mp.cmatrixInitVal = false;
    AscendC::Mmad(l0c, l0a, l0b, bt, mp);
}

// K 累加（cmatrixInitVal=false + 无 bias = 在 L0C 现值上累加）。
template <typename TC, typename TA, typename TB>
__aicore__ inline void MmadAccum(const AscendC::LocalTensor<TC>& l0c, const AscendC::LocalTensor<TA>& l0a,
                                 const AscendC::LocalTensor<TB>& l0b, uint32_t m, uint32_t n, uint32_t k)
{
    AscendC::MmadParams mp;
    mp.m = MmadM(m);
    mp.n = CeilAlign(n, CUBE_BLOCK);
    mp.k = k;
    mp.cmatrixSource = false;
    mp.cmatrixInitVal = false;
    AscendC::Mmad(l0c, l0a, l0b, mp);
}

// 覆写种子（cmatrixInitVal=true + 无 bias = L0C 由本乘积**重新初始化**，丢弃现值）。
//   split-K 组循环里，组 g≥1 的部分和必须从零起——drain 只读不清零 L0C，若沿用
//   MmadAccum 会把上一组残值累进（实测 c 前缀和相加 → tanh 饱和 → O(1) 错值）。
template <typename TC, typename TA, typename TB>
__aicore__ inline void MmadPlain(const AscendC::LocalTensor<TC>& l0c, const AscendC::LocalTensor<TA>& l0a,
                                 const AscendC::LocalTensor<TB>& l0b, uint32_t m, uint32_t n, uint32_t k)
{
    AscendC::MmadParams mp;
    mp.m = MmadM(m);
    mp.n = CeilAlign(n, CUBE_BLOCK);
    mp.k = k;
    mp.cmatrixSource = false;
    mp.cmatrixInitVal = true;
    AscendC::Mmad(l0c, l0a, l0b, mp);
}

// ---------------------------------------------------------------------------
// L0C → UB（Fixpipe，950 独有 isToUB 通路）。
//   ⚠ 必须自建 CFG_ROW_MAJOR_UB={ROW_MAJOR,true}：预置 CFG_ROW_MAJOR/CFG_NZ 的
//   isToUB=false，drain 会静默空转（配错的表现是"融合无收益"而非报错）。
//   n 为 drain 宽度（Hp，32B 对齐）；srcStride=行 pitch；splitM=true 即
//   dualDstCtl=0b01：tile 按 M 拆半，各 AIV 得 CeilDiv(m,2) 行（mSize 需偶数，
//   CeilAlign(m,2) 保证）。
//   分段 drain：实测 Fixpipe nSize 存在 2^12 硬件域（Hp=4088 全通 /
//   Hp=4096 全列损坏——r/u/c/h 同时坏、与 B/I 无关；CopyOut blockLen 16,352B
//   仍失败排除 MTE3 侧）。n > DRAIN_CHUNK 时按 16 对齐列段循环 drain：段基
//   L0C 偏移 = (off/16)×srcStride×16（n-burst × srcStride × 16，dav_c310
//   FixpipeL0cToUB 同源），UB 侧 ub[off]、行 pitch 恒为全平面宽 n——单片域
//   （n ≤ 2048，含全部既往形态）off=0/cn=n/dstStride=n 与原单次调用逐位一致。
//   大 H：ubPitch 参数化 UB 行距（L0C 列片 drain 落全宽平面的列偏移
//   ub[outBase]，行距 = Hp 全平面宽；单片调用 ubPitch == n 与原实现逐位一致）。
// ---------------------------------------------------------------------------
constexpr AscendC::FixpipeConfig CFG_ROW_MAJOR_UB = {AscendC::CO2Layout::ROW_MAJOR, true};

// drain 单段列宽上限（2^12 域内且 16 对齐；Hp≤2048 的既往形态不触发分段）
constexpr uint32_t DRAIN_CHUNK = 2048;

__aicore__ inline void DrainToUB(const AscendC::LocalTensor<float>& ub, const AscendC::LocalTensor<float>& l0c,
                                 uint32_t m, uint32_t n, bool splitM, uint32_t ubPitch)
{
    AscendC::FixpipeParamsArch3510<AscendC::CO2Layout::ROW_MAJOR> fp;
    fp.srcStride = static_cast<uint16_t>(CeilAlign(m, CUBE_BLOCK));
    if (splitM) {
        fp.mSize = CeilAlign(m, 2);
        fp.dualDstCtl = 0b01;
    } else {
        fp.mSize = static_cast<uint16_t>(m);
        fp.dualDstCtl = 0b00;
        fp.subBlockId = false;
    }
    for (uint32_t off = 0; off < n; off += DRAIN_CHUNK) {
        const uint32_t cn = gru::MinU(DRAIN_CHUNK, n - off);
        fp.nSize = static_cast<uint16_t>(cn);
        fp.dstStride = ubPitch; // UB 行 pitch（列片 drain 时为全平面宽 Hp）
        const uint32_t srcOff = (off / CUBE_BLOCK) * fp.srcStride * CUBE_BLOCK;
        AscendC::Fixpipe<float, float, CFG_ROW_MAJOR_UB>(ub[off], l0c[srcOff], fp);
    }
}

} // namespace ch

// ===========================================================================
// sh:: — 全部同步（sync_helper.h 同源）。一个握手的两端强制同文件相邻：
//   配对错误（1 set : 1 consume / 2:2）死锁，且死锁的 kernel 无法自报。
//
// 栅栏粒度口径（dav_3510，含实测回归依据）：
//   · V 管内（含 UB→UB DataCopy——CANN 走 copy_ubuf_to_ubuf，V 管指令）程序序
//     即硬件保序，PipeBarrier<PIPE_V>() 在 3510 编译为空指令（kernel_reg.h
//     PipeBarrierImpl 对 PIPE_V 不发射 sync），仅作同管防御性标记；
//   · GM→UB（MTE2）写 → VF（__simd_vf__ 异步执行单元）读**必须 PIPE_ALL**：
//     实测（run_example B4/I8/H8，两轮复现）将此类界面降为
//     PipeBarrier<PIPE_MTE2>() 后 pass1（c/h）输出 100% 超差而 pass0（r/u）
//     正常——MTE2 排空不足以对 VF 异步读建立可见性，细粒度屏障在该界面无效；
//   · 跨管界面（V 读 → MTE3 跨核置位 / VF 异步闭合 / Mmad 后 L0 复用）保留
//     PIPE_ALL——降级为 PIPE_V（空指令）会静默失去跨管顺序。
// ===========================================================================
namespace sh {

// 核内：Set+Wait 同一事件 id 的全停（功能参考正确性优先；软件流水化留作优化）。
// ⚠ EVENT_ID0 为 cce_aicore_intrinsics.h 的全局枚举；SetFlag<E>/WaitFlag<E> 形参
//   为 int32_t（kernel_event.h SetFlagImpl(int32_t)）。
template <AscendC::HardEvent E>
__aicore__ inline void PipeWait(int32_t id = EVENT_ID0)
{
    AscendC::SetFlag<E>(id);
    AscendC::WaitFlag<E>(id);
}

__aicore__ inline void WaitMte2ToMte1() { PipeWait<AscendC::HardEvent::MTE2_MTE1>(); } // GM→L1 后
__aicore__ inline void WaitMte1ToM() { PipeWait<AscendC::HardEvent::MTE1_M>(); }       // L1→L0/BT 后
__aicore__ inline void WaitMToFix() { PipeWait<AscendC::HardEvent::M_FIX>(); }         // Mmad 后
__aicore__ inline void WaitFixToM() { PipeWait<AscendC::HardEvent::FIX_M>(); }         // drain 后复用 L0C

// ---- 跨核（AIC ↔ 2 AIV）----
constexpr uint16_t FLAG_C2V = 8;
constexpr uint16_t FLAG_V2C = 9;

// CUBE → VECTOR：drain 落 UB 后由 FIX 管置位；两个 AIV 各自 wait。
__aicore__ inline void CubeSignalVec() { AscendC::CrossCoreSetFlag<0x2, PIPE_FIX>(FLAG_C2V); }
__aicore__ inline void VecWaitCube() { AscendC::CrossCoreWaitFlag(FLAG_C2V); }

// VECTOR → CUBE：⚠ barrier 而非计数信号量——两个 AIV 都要 set，cube 恰好消费一次
//   （1:1 与 2:2 配对均死锁，实测）。cube 的 wait 在 M 管，但对回灌数据的后续读在
//   MTE2/MTE1，故附带全栅栏。
__aicore__ inline void VecSignalCube() { AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(FLAG_V2C); }
__aicore__ inline void CubeWaitVec()
{
    AscendC::CrossCoreWaitFlag<0x2, PIPE_M>(FLAG_V2C);
    AscendC::PipeBarrier<PIPE_ALL>();
}

} // namespace sh

// ===========================================================================
// vh:: — AIV 侧：激活 / 回灌（vec_helper.h 同源，NaN 语义加固）
// ===========================================================================
namespace vh {

using gru::C0F;

// sigmoid(x) = 1/(1+exp(-x))，in-place on dst[0:n]；t1/t2 为 scratch。
//   Div 而非 Reciprocal：vrec 是 ~4e-3 快速近似。NaN 逐元素传播、±Inf 饱和
//   （Exp(∓Inf)→0/Inf → 1/(1+0)=1 / 1/Inf=0），与 §1.4 特殊值契约一致。
__aicore__ inline void SigmoidVec(const AscendC::LocalTensor<float>& dst, const AscendC::LocalTensor<float>& t1,
                                  const AscendC::LocalTensor<float>& t2, uint32_t n)
{
    AscendC::Muls(t1, dst, -1.0f, n);
    AscendC::Exp(t1, t1, n);
    AscendC::Adds(t1, t1, 1.0f, n);
    AscendC::Duplicate(t2, 1.0f, n);
    AscendC::Div(dst, t2, t1, n);
}

// tanh(x)，分段补偿（DESIGN §1.4 精度点②：默认 (e^{2x}−1)/(e^{2x}+1) 在近零区
//   有 1.67e7 ULP 抵消误差——|x|<6e-8 时 e^{2x} 舍入为 1.0f，tanh 硬归零）。
//   近零区用奇多项式（x·(1+O(x²))，相对精度存活），远离零用 exp 形式（答案不在
//   零附近，无抵消），Select 连接。系数为 devkit 最小极大集（0.55 切分）。
//   ⚠ 饱和 clamp 用 Select 而非 Mins：Mins 的 minNum 语义 min(NaN,20)=20 会吞
//   NaN；Select(GT ? 20 : x) 对 NaN 恒走 x 支路 → NaN 传播（§1.4 / §4.2 #9）。
__aicore__ inline void TanhVec(const AscendC::LocalTensor<float>& dst, const AscendC::LocalTensor<float>& src,
                               const AscendC::LocalTensor<float>& t1, const AscendC::LocalTensor<float>& t2,
                               const AscendC::LocalTensor<float>& t3, const AscendC::LocalTensor<uint8_t>& msk,
                               uint32_t n)
{
    // --- 近零：tanh(x) = x + x³·P(x²) ---
    AscendC::Mul(t1, src, src, n); // t1 = x²
    AscendC::Muls(t2, t1, 0.0157296831f, n);
    AscendC::Adds(t2, t2, -0.0523029624f, n);
    AscendC::Mul(t2, t2, t1, n);
    AscendC::Adds(t2, t2, 0.133152977f, n);
    AscendC::Mul(t2, t2, t1, n);
    AscendC::Adds(t2, t2, -0.333327681f, n);
    AscendC::Mul(t2, t2, t1, n);  // t2 = x²·P
    AscendC::Mul(t2, t2, src, n); // t2 = x³·P
    AscendC::Add(t2, t2, src, n); // t2 = x + x³·P

    // --- 远离零：(e^{2x}−1)/(e^{2x}+1)，x>20 处 Select 饱和（e^{2x} fp32 溢出） ---
    AscendC::Muls(t3, src, 2.0f, n);
    AscendC::Duplicate(t1, 20.0f, n); // t1 此处空闲（x² 已被消费）
    AscendC::Compares(msk, t3, 20.0f, AscendC::CMPMODE::GT, n);
    AscendC::Select(t3, msk, t1, t3, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, n);
    AscendC::Exp(t3, t3, n);
    AscendC::Adds(t1, t3, 1.0f, n);  // t1 = e+1
    AscendC::Adds(t3, t3, -1.0f, n); // t3 = e−1
    AscendC::Div(t3, t3, t1, n);

    // --- 连接：|x| < 0.55 走多项式（NaN 比较恒 false → 走 exp 支路 → NaN）---
    AscendC::Abs(t1, src, n);
    AscendC::Compares(msk, t1, 0.55f, AscendC::CMPMODE::LT, n);
    AscendC::Select(dst, msk, t2, t3, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, n);
}

// ---------------------------------------------------------------------------
// 回灌 UB → L1：按列块手摆 NZ（⚠ 不能用 DataCopy(l1, ub, Nd2NzParams)——该重载
//   先经 stack buffer 中转再单次连续 burst，dstNzC0Stride 不进寻址，只能产紧凑
//   tile，写不进大 tile 的列块切片；扁平重载直落 CopyUbufToCbuf，布局自述）。
//   srcCols（Hp）必须 8 对齐——srcStride 以 32B 块计，行距非整块不可表达（硬约束）。
//   dstColBlock0=0：h⊙r 独占 tile（K 按 I/H 边界分段后无需列块偏移）。
// ---------------------------------------------------------------------------
__aicore__ inline void FeedbackToL1(const AscendC::LocalTensor<float>& l1, const AscendC::LocalTensor<float>& src,
                                    const gru::NzLayout& dstTile, uint32_t srcCols, uint32_t dstColBlock0,
                                    const gru::RowStripe& stripe)
{
    const uint32_t c0 = dstTile.c0;
    const uint32_t srcBlocks = srcCols / c0;
    for (uint32_t j = 0; j < srcBlocks; ++j) {
        AscendC::DataCopyParams cp;
        cp.blockCount = static_cast<uint16_t>(stripe.count); // 每行一个 32B 块
        cp.blockLen = 1;                                     // c0 元素恰 32B
        cp.srcStride = static_cast<uint16_t>(srcBlocks - 1); // 跳过本行其余源列块
        cp.dstStride = 0;                                    // NZ 块内行连续
        AscendC::DataCopy(l1[dstTile.ColBlock(dstColBlock0 + j) + stripe.base * c0], src[j * c0], cp);
    }
}

} // namespace vh

// ===========================================================================
// VF 函数 — 逐元素主链（__simd_vf__ + asc_vf_call，工作流硬约束）
//   两处均按 DESIGN §1.3 的代数形态：reset_before 乘 / Sub-Mul-Add 三步 blend。
//   in-place 安全性：每个 repeat 内 load→compute→store 触及不相交元素段。
// ===========================================================================

// hr = hp ⊙ r（★ reset_before：r 先与 h_prev 逐元素相乘再进候选 GEMM，§1.2）
template <typename T>
__simd_vf__ inline void GruBlockCellResetMulVF(__ubuf__ T* dstAddr, __ubuf__ T* src0Addr, __ubuf__ T* src1Addr,
                                               uint32_t count, uint32_t oneRepeatSize, uint16_t repeatTimes)
{
    AscendC::Reg::RegTensor<T> srcReg0;
    AscendC::Reg::RegTensor<T> srcReg1;
    AscendC::Reg::RegTensor<T> dstReg;
    AscendC::Reg::MaskReg mask;
    AscendC::Reg::AddrReg aReg;
    for (uint16_t i = 0; i < repeatTimes; ++i) {
        aReg = AscendC::Reg::CreateAddrReg<T>(i, oneRepeatSize);
        uint32_t remain = count - static_cast<uint32_t>(i) * oneRepeatSize; // UpdateMask 收非 const 引用
        mask = AscendC::Reg::UpdateMask<T>(remain);
        AscendC::Reg::LoadAlign(srcReg0, src0Addr, aReg);
        AscendC::Reg::LoadAlign(srcReg1, src1Addr, aReg);
        AscendC::Reg::Mul(dstReg, srcReg0, srcReg1, mask);
        AscendC::Reg::StoreAlign(dstAddr, dstReg, aReg, mask);
    }
}

// h = c + u·(hp − c)（Sub/Mul/Add 三步形态，避免显式构造 1−u；hAddr==cAddr 时
//   in-place：c 的载入先于同段写回）
template <typename T>
__simd_vf__ inline void GruBlockCellBlendVF(__ubuf__ T* hAddr, __ubuf__ T* cAddr, __ubuf__ T* uAddr, __ubuf__ T* hpAddr,
                                            uint32_t count, uint32_t oneRepeatSize, uint16_t repeatTimes)
{
    AscendC::Reg::RegTensor<T> cReg;
    AscendC::Reg::RegTensor<T> uReg;
    AscendC::Reg::RegTensor<T> hpReg;
    AscendC::Reg::RegTensor<T> tReg;
    AscendC::Reg::RegTensor<T> hReg;
    AscendC::Reg::MaskReg mask;
    AscendC::Reg::AddrReg aReg;
    for (uint16_t i = 0; i < repeatTimes; ++i) {
        aReg = AscendC::Reg::CreateAddrReg<T>(i, oneRepeatSize);
        uint32_t remain = count - static_cast<uint32_t>(i) * oneRepeatSize; // UpdateMask 收非 const 引用
        mask = AscendC::Reg::UpdateMask<T>(remain);
        AscendC::Reg::LoadAlign(hpReg, hpAddr, aReg);
        AscendC::Reg::LoadAlign(cReg, cAddr, aReg);
        AscendC::Reg::LoadAlign(uReg, uAddr, aReg);
        AscendC::Reg::Sub(tReg, hpReg, cReg, mask); // hp − c
        AscendC::Reg::Mul(tReg, uReg, tReg, mask);  // u·(hp − c)
        AscendC::Reg::Add(hReg, cReg, tReg, mask);  // c + u·(hp − c)
        AscendC::Reg::StoreAlign(hAddr, hReg, aReg, mask);
    }
}

// ===========================================================================
// GruBlockCellKernel<T> — MIX kernel 主体（cube 半 + vector 半）
// ===========================================================================
template <typename T>
class GruBlockCellKernel {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR hPrev, GM_ADDR wRu, GM_ADDR wC, GM_ADDR bRu, GM_ADDR bC, GM_ADDR r,
                                GM_ADDR u, GM_ADDR c, GM_ADDR h, const GruBlockCellTilingData* td);
    __aicore__ inline void Process();

private:
    // ---- Layout：两侧（AIC/AIV）从同一组标量构造全部片上偏移——「两核同名偏移」
    //      是 AIC 的 FIX 与 AIV 的 VEC 会合的机制（无 TPipe，DESIGN §11.5）。
    struct Layout {
        uint32_t batchSize;    // 输入维度 batch（单步 cell，无时间轴字段；DESIGN §2 记法 B）
        uint32_t inputSize;    // 输入维度 inputSize（DESIGN §2 记法 I）
        uint32_t hiddenSize;   // 输入维度 hiddenSize（DESIGN §2 记法 H）
        uint32_t padHidden;    // CeilAlign(hiddenSize, 8)：drain/平面宽度（32B 对齐；DESIGN 记法 Hp）
        uint32_t nAl;          // CeilAlign(Hp, 16)：L0C / B-tile 的 N 范围
        uint32_t nSlice;       // L0B 单 tile 的 N 宽上限（fp32：1024；nAl 超限按 N 分片）
        uint32_t nL0c;         // L0C 单片 N 宽（大 H：mAligned×nL0c ≤ 256KB；
                               //   nAl > nL0c 时门 GEMM 按 L0C 列片循环，单片=nAl 全域）
        bool sliced;           // nAl > nL0c：L0C 列片路径（bias 共享槽 + 片循环 + 按片 drain）
        bool segScratch;       // t1/t2/t3/msk 按行段宽分配（Hp>6088 的 UB 扩容）
        uint32_t segRow;       // segScratch 时每行列段宽（元素；min(Hp, 2048)）
        uint32_t scratchElems; // t1/t2/t3 元素数（宽路=planeElems；段路=rowsMax×segRow）
        uint32_t rowsPerCore;  // 每核主行数（= tiling sM）
        uint32_t rowsTail;     // 尾核行数
        uint32_t coresUsed;    // 实际启用核数（blockDim）
        uint32_t mChunk;       // 单块行数（UB 预算反推，≤ rowsPerCore）
        uint32_t kc;           // K 分块行数（L0B 预算反推，16 倍数）
        uint32_t cGroups;      // c-gate split-K 总组数
        uint32_t cGroupsX;     // x 段组数
        uint32_t cGroupsH;     // h 段组数
        uint32_t kgX;          // x 段组宽（16 对齐）
        uint32_t kgH;          // h 段组宽（16 对齐）
        uint32_t rowsMax;      // CeilDiv(mChunk, 2)：单 AIV drain 行数上界
        uint32_t planeElems;   // rowsMax × Hp

        // L1（偏移，字节）：A x/h 两 tile + 单 B slot + 3 张 bias 表
        uint32_t aXOff;       // A: x 流式槽
        uint32_t aHOff;       // A: h 平面（pass1 被回灌覆盖）
        uint32_t bOff;        // B: 权重行块
        uint32_t biasROff;    // BT: bRu[0:H]
        uint32_t biasUOff;    // BT: bRu[H:2H]
        uint32_t biasCOff;    // BT: bC[0:H]
        uint32_t biasSlotOff; // sliced：bias 列片共享槽（替代 3 张全宽表）
        uint32_t aXElems;     // aX 槽容量（元素）
        uint32_t aHElems;     // aH 槽容量（元素）
        uint32_t bElems;      // b 槽容量（元素）
        // L0（单 slot，偏移 0）：L0A/L0B/L0C/BT
        uint32_t a2Elems; // L0A 容量（元素）
        uint32_t b2Elems; // L0B 容量（元素）
        uint32_t cElems;  // L0C 容量（元素）
        uint32_t btElems; // BT 容量（元素）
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
              padHidden(gru::C0F),
              nAl(gru::CUBE_BLOCK),
              nSlice(gru::CUBE_BLOCK),
              nL0c(gru::CUBE_BLOCK),
              sliced(false),
              segScratch(false),
              segRow(gru::C0F),
              scratchElems(gru::C0F),
              rowsPerCore(1),
              rowsTail(1),
              coresUsed(1),
              mChunk(1),
              kc(gru::CUBE_BLOCK),
              cGroups(2),
              cGroupsX(1),
              cGroupsH(1),
              kgX(gru::CUBE_BLOCK),
              kgH(gru::CUBE_BLOCK),
              rowsMax(1),
              planeElems(gru::C0F),
              aXOff(0),
              aHOff(0),
              bOff(0),
              biasROff(0),
              biasUOff(0),
              biasCOff(0),
              biasSlotOff(0),
              aXElems(0),
              aHElems(0),
              bElems(0),
              a2Elems(0),
              b2Elems(0),
              cElems(0),
              btElems(0),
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
            batchSize = static_cast<uint32_t>(tdIn->batchSize);
            inputSize = static_cast<uint32_t>(tdIn->inputSize);
            hiddenSize = static_cast<uint32_t>(tdIn->hiddenSize);
            padHidden = gru::CeilAlign(hiddenSize, gru::C0F); // ≥ 8（H ≥ 1）
            nAl = gru::CeilAlign(padHidden, gru::CUBE_BLOCK); // L0C N 分形对齐
            rowsPerCore = static_cast<uint32_t>(tdIn->rowsPerCore);
            rowsTail = static_cast<uint32_t>(tdIn->rowsTail);
            coresUsed = static_cast<uint32_t>(tdIn->coreNumUsed);

            // mChunk：单 AIV 工作集预算反推。⚠ 平面数缩容后静态分配实为 8 平面
            //   （见下方 UB 段），本预算公式**有意保留 14 平面的保守口径**——
            //   mChunk 取值与缩容前逐位一致（既有形态的块切分/握手轮次/数值
            //   全部不变，回归面最小化）；8 平面静态足迹在 mChunk ≤ 2×budget14
            //   域内恒 ≤ ~112KB，大 H（budget14→1、mChunk=2、rowsMax=1）时为
            //   32×Hp+msk（Hp ≤ 6088 可行，与 tiling 侧容量 gate 同界）。
            //   tiling 的 sM 有 16 行下限（M 分形），大 H 时由核内细分兑现
            //   「H 增大 → 每核行数缩小」（DESIGN §9.4）；留 1KB 对齐余量。
            const uint32_t perRowBytes = gru::BUDGET_PLANE_NUM * padHidden * sizeof(float) + padHidden / gru::C0F;
            uint32_t budget = (gru::UB_AVAIL > gru::UB_RESERVE_BYTES + perRowBytes) ?
                                  (gru::UB_AVAIL - gru::UB_RESERVE_BYTES) / perRowBytes :
                                  1;
            if (budget < 1) {
                budget = 1;
            }
            mChunk = gru::MinU(rowsPerCore, 2 * budget);
            if (mChunk < 1) {
                mChunk = 1; // B=1 / rowsTail=1 兜底
            }
            rowsMax = gru::DrainRowsMax(mChunk, true);
            planeElems = rowsMax * padHidden;

            // nL0c：L0C（CO1）单片 N 列宽（大 H 扩容）。满幅 N 列布局把
            //   Hp 限在 4096（16 行分形 × nAl × 4B ≤ 256KB——L0C 满幅即 CheckHiddenUbCapacity
            //   原 L0C 界）；nAl 超出时按 nL0c 宽列片循环（片内 K 全程累加、片基落 UB
            //   平面列偏移、行距 Hp）。单片判定优先：mAligned×nAl ≤ 256KB 即整幅单片
            //   （mAligned>16 的全部既有形态 Hp≤388 → nAl≤400 恒单片；mAligned=16 时
            //   单片 ⟺ nAl ≤ 4096），指令序与切片前逐条一致。
            {
                const uint32_t mAligned = gru::CeilAlign(mChunk, gru::CUBE_BLOCK);
                if (mAligned * nAl <= gru::CAP_L0C / sizeof(float)) {
                    nL0c = nAl;
                } else {
                    nL0c = gru::CAP_L0C / sizeof(float) / mAligned; // 16 整除（两操作数均 16 倍数）
                }
                sliced = (nAl > nL0c);
            }

            // kc：B-tile [kc, nSlice] fp32 同驻 L0B 与 L1——4·nSlice·CeilAlign(kc,16) ≤ 64KB。
            //   ⚠ nSlice 先行钳位（Form-B 根因修复）：NZ 分形行对齐 16 使 B-tile 的
            //   L0B 占用下限为 nAl×16 元素，nAl > 1024 时 [16, nAl] 必然 > 64KB（原实现 kc
            //   被 floor 到 16 后 L0B 溢出 → AIC_ERROR，H=1032 即复现）。故 N 方向按
            //   nSlice = min(nAl, 1024) 分片装载，kc 按分片宽反推（≥16 恒成立）；
            //   nAl ≤ 1024 时单片覆盖全域，与分片前行为逐位一致。
            nSlice = gru::MinU(nAl, gru::CAP_L0B / (sizeof(float) * gru::CUBE_BLOCK));
            const uint32_t kcCap = gru::CAP_L0B / (sizeof(float) * nSlice);
            kc = (kcCap / gru::CUBE_BLOCK) * gru::CUBE_BLOCK;
            if (kc < gru::CUBE_BLOCK) {
                kc = gru::CUBE_BLOCK;
            }

            // cGroups：r/u/c 三门的 split-K 组数（精度治理）。fp32 L0C 顺序累加的
            // 舍入噪声 rms 随 K 线性（实测 K=512/1024/2048 → 2.2/3.6/6.0e-7），近零
            // 输出的容差≈atol=1e-6 被击穿（c 直接超差；r/u 经 σ 压缩后以 2.4e-7 级
            // 残差经 h⊙r 求和回流进 c，成为主导项）。分组（≈64 行/组，16 对齐——
            // SplitA 列块偏移需 k/8 整数）使组内噪声 ∝ 组宽、组间由 AIV Neumaier
            // 补偿求和精确合并 → 噪声 rms/√P。x 段与 h 段各自从 0 起分组（段内偏移
            // 恒 16 对齐；K 融合边界 k0−I 在 I 非 8 倍时不可表达，故不跨段并组）。
            cGroupsX = gru::CeilDiv(inputSize, C_GROUP_ROWS);
            if (cGroupsX < 1) {
                cGroupsX = 1;
            }
            kgX = gru::CeilAlign(gru::CeilDiv(inputSize, cGroupsX), gru::CUBE_BLOCK);
            cGroupsX = gru::CeilDiv(inputSize, kgX);
            cGroupsH = gru::CeilDiv(hiddenSize, C_GROUP_ROWS);
            if (cGroupsH < 1) {
                cGroupsH = 1;
            }
            kgH = gru::CeilAlign(gru::CeilDiv(hiddenSize, cGroupsH), gru::CUBE_BLOCK);
            cGroupsH = gru::CeilDiv(hiddenSize, kgH);
            cGroups = cGroupsX + cGroupsH; // ≥ 2（I/H 各至少 1 组）

            // L1 足迹（元素）：k 尾块按各自 chunk 的 parent extent 圆整，分配取最大。
            //   aX 为流式槽（DATAFLOW NOTES #4）：容量按 kgX 列（恒 16），每 k-group
            //   现搬该组 x 切片——足迹与 I 解耦（L1 溢出修复）；aH 为整幅
            //   回灌目标槽（[mChunk, Hp] 全平面，AIV FeedbackToL1 写入）。
            aXElems = gru::CeilDiv(kgX, gru::C0F) * gru::CeilAlign(mChunk, gru::CUBE_BLOCK) * gru::C0F;
            aHElems = gru::CeilDiv(padHidden, gru::C0F) * gru::CeilAlign(mChunk, gru::CUBE_BLOCK) * gru::C0F;
            bElems = (nSlice / gru::C0F) * gru::CeilAlign(kc, gru::CUBE_BLOCK) * gru::C0F;
            gru::Bump l1;
            aXOff = l1.TakeT<float>(aXElems); // A: x 流式槽 [mChunk, ≤kgX]（每 k-group 现搬）
            aHOff = l1.TakeT<float>(aHElems); // A: h 平面 [mChunk, Hp]（pass1 被回灌覆盖）
            bOff = l1.TakeT<float>(bElems);   // B: 权重行块 [kc, nSlice]（按 k-chunk × N 片现搬）
            // bias 表容量按 nAl（非 Hp）：N 分片后 LoadBiasToBT 读取 [n0, n0+ns)，
            //   ns 对齐到 16、末片覆盖到 nAl——Hp 非整 16 时读越 Hp 界（pad 列进 L0C
            //   pad、不 drain），表须给到 nAl 宽（与 SplitB 超读同界）。
            //   sliced（nAl > 4096，大 H）：3 张全宽表 + aH(64×Hp) 击穿 512KB
            //   L1（H=6559 实测 565KB）→ 改单张 nL0c 宽共享槽，按 (门, 列片) 从 GM
            //   现搬该列段 bias（宽路指令序不变）。
            if (sliced) {
                biasSlotOff = l1.TakeT<float>(ch::BtElems(nL0c)); // 共享槽：r/u/c 三门列片轮用
                biasROff = biasUOff = biasCOff = biasSlotOff;
            } else {
                biasROff = l1.TakeT<float>(ch::BtElems(nAl)); // bRu[0:H]
                biasUOff = l1.TakeT<float>(ch::BtElems(nAl)); // bRu[H:2H]
                biasCOff = l1.TakeT<float>(ch::BtElems(nAl)); // bC[0:H]
            }
            // L1 合计足迹 = l1.cur（Bump 游标；host 侧 CheckHiddenUbCapacity
            //   同公式复刻做前置拒绝，无需在 Layout 登记冗余字段）。

            // L0（单 slot；k-chunk 间 PIPE_ALL 栅栏 + 门间 WaitFixToM 序贯复用）
            a2Elems = gru::CeilDiv(kc, gru::C0F) * gru::CeilAlign(mChunk, gru::CUBE_BLOCK) * gru::C0F;
            // L0B 装载按 N 分片：单片足迹 [kc, nSlice] ≤ 64KB（nAl ≤ 1024 时即全域）
            b2Elems = (nSlice / gru::C0F) * gru::CeilAlign(kc, gru::CUBE_BLOCK) * gru::C0F;
            // L0C 按列片（大 H）：c0 = [mAligned, nL0c]，片内列偏移 (n0/16)×
            //   mAligned×16；单片（nL0c==nAl）与切片前 cElems 逐值一致
            cElems = gru::CeilAlign(mChunk, gru::CUBE_BLOCK) * nL0c;
            btElems = ch::BtElems(nSlice); // BT 每片重装（≤ BtElems(1024)=4KB，已验证界内）

            // UB（两 AIV 同名偏移；AIC 的 FIX 以 VECOUT 偏移写入各 AIV 的 UB）。
            //   UB 平面预算修复：静态分配从 14 个 [rowsMax,Hp] 平面缩到
            //   8 个（+msk）——与 DESIGN §9.1 P 结论表的 perRowBytes=32H（8 平面×
            //   4H）同模。原 14 平面在 rowsMax=1（mChunk=2 下限，大 H 时 budget
            //   归 1）时足迹 56.5×Hp 超过 196KB——Hp>~3484（H>3476）即 UB 溢出
            //   → 设备 EZ9999（22 条冻结用例属此类）。
            //   8 平面 + 下方别名复用后静态足迹 ≤ 32×Hp+msk：Hp ≤ 6088 全域可行
            //   （mChunk 公式不变 ⇒ 既有形态的块切分/轮次/数值逐位不变）。
            //   ⚠ 别名复用的写读先序（全部经既有 V2C/C2V/PIPE_ALL 栅栏闭合，
            //   逐条核过，改动须重核）：
            //     rBar ≡ hr   ：hr 于段0 末轮 VF 写（末组 r-merge 之后，同 AIV
            //                  程序序）+ FeedbackToL1 读（MTE3）；AIC 下一次 rBar
            //                  drain 被末 c 组 V2C（MTE3 排空才置位）+ 块顶
            //                  CubeWaitVec 双重后序。
            //     uBar ≡ cBar ：uBar 末读在末组 u-merge；cBar 首写在 pass1 g0
            //                  drain，被 pass0 末轮 V2C（含 Feedback MTE3 排空）
            //                  + AIC 侧 CubeWaitVec 后序。
            //     uAcc ≡ cAcc：uAcc 末读 = CopyOut u（MTE3，其后既有 PIPE_ALL）；
            //                  cAcc 首写 = pass1 g0 DataCopy。
            //     uComp ≡ cComp：uComp 末读 = FinFinalize(u)（段0 末轮）；cComp
            //                  首写 = 段1 g1 Neumaier（段1 g0 前的 Duplicate 清零
            //                  亦在其后）。
            //     t1 ≡ hp 副本：hp 两次现拷（段0 末轮 VF hr 前 / 段1 收尾 blend
            //                  前）——Sigmoid/Tanh 对 t1 的 V 读与 MTE2 写之间有
            //                  既有 PIPE_ALL；段1 各组 merge 复写 t1 故须重拷。
            //     t2 ≡ u 回读 ：blend 的 u 副本——段1 末 CopyOut c 之后的 MTE2
            //                  现拷（gmU_ 早在段0 末轮落盘，取值逐位相同）。
            //     rAcc ≡ Tanh 第 3 scratch：rAcc 末读 = VF hr（段0 末轮，其后
            //                  既有 PIPE_ALL）；B 端 Tanh 复用其平面（pass1 全程
            //                  无人触及）。
            //   msk 为 FinFinalize/Tanh 共用按需 scratch，无跨相位保持需求。
            //   大 H UB 扩容（segScratch）：Hp > 6088 时 8 全宽平面 + msk
            //   超 196KB（Hp=6560 → 209.9KB）——t1/t2/t3/msk 降为**行段宽** scratch
            //   （segRow = min(Hp, 2048)；全部逐元素 V op / VF / 现拷按 (行, 列段)
            //   循环，平面本体仍全宽，见 VectorChunk segScratch 分支），静态足迹
            //   6 全宽平面 + 3 段 scratch + msk（Hp=6560 → 182.3KB）。宽路（Hp ≤
            //   6088）布局与修复前逐值一致。
            const uint32_t mskBytesWide = gru::CeilAlign(planeElems / 8, gru::C0F);
            segScratch = (gru::STATIC_PLANE_NUM * planeElems * sizeof(float) + mskBytesWide >
                          gru::UB_AVAIL - gru::UB_RESERVE_BYTES);
            segRow = gru::MinU(padHidden, VEC_SEG_SCRATCH);
            scratchElems = segScratch ? (rowsMax * segRow) : planeElems;
            gru::Bump ub;
            rBarOff = ub.TakeT<float>(planeElems);  // VECOUT: pass0 r drain；≡ hr
            uBarOff = ub.TakeT<float>(planeElems);  // VECOUT: pass0 u drain；≡ cBar
            rAccOff = ub.TakeT<float>(planeElems);  // VECCALC: r 累加器；B 端 ≡ Tanh s3（宽路）
            rCompOff = ub.TakeT<float>(planeElems); // VECCALC: r Neumaier 补偿项
            uAccOff = ub.TakeT<float>(planeElems);  // VECCALC: u 累加器；≡ cAcc
            uCompOff = ub.TakeT<float>(planeElems); // VECCALC: u 补偿项；≡ cComp
            t1Off = ub.TakeT<float>(scratchElems);  // VECCALC: scratch；≡ hp 两现拷
            t2Off = ub.TakeT<float>(scratchElems);  // VECCALC: scratch；≡ u 回读
            if (segScratch) {
                t3Off = ub.TakeT<float>(scratchElems); // VECCALC: 段路 Tanh 第 3 scratch 独立槽
            }
            // ---- 生命周期别名（见上表；字段名保留，Tensor 构造零改动）----
            cBarOff = uBarOff;
            cAccOff = uAccOff;
            cCompOff = uCompOff;
            hrOff = rBarOff;
            hpOff = t1Off;
            if (!segScratch) {
                t3Off = rAccOff; // 宽路：Tanh 第 3 scratch ≡ rAcc 平面（既有别名）
            }
            mskOff = ub.Take(gru::CeilAlign(scratchElems / 8, gru::C0F)); // uint8 mask（tanh 连接）
            // UB 合计足迹 = ub.cur（Bump 游标；host 侧 CheckHiddenUbCapacity 同
            //   公式复刻做前置拒绝，无需在 Layout 登记冗余字段）。
        }

        // c-gate split-K 组宽目标（精度治理，见构造器注释；实测：组宽 64 时组内
        // 绝对噪声 rms≈1.1e-7@K=2048，32 行组宽再降 √2——近零 |c| 元素容差 1e-6
        // 需 ≥9σ 余量；实际组宽向上对齐 16）
        static constexpr uint32_t C_GROUP_ROWS = 16;

        // segScratch 行段宽（大 H UB 扩容）：t1/t2/t3/msk 每行按此宽度分
        //   段循环；2048 元素 = 8KB fp32（3 scratch + msk 共 ~25KB，与 6 全宽平面
        //   之和在 Hp ≤ 7080 域内 ≤ 196KB）
        static constexpr uint32_t VEC_SEG_SCRATCH = 2048;
    };

    // ---- 单门 K 段 GEMM：A=a1 的 [kLo,kHi) 列块 × wGM 行块 [wRowOff+kLo, +kHi-kLo)
    //      列块 [wColOff+outBase,+H)；k 按 kc 分块。outBase 为本 L0C 列片的输出
    //      列基（大 H：nAl > nL0c 时 CubeChunk 按片调用；单片 outBase=0
    //      与原实现逐条一致）。首块种子模式 seedMode：
    //        0 = MmadBias（BT 偏置种子，覆盖 L0C——段/门的首块）
    //        1 = MmadPlain（乘积覆写种子——split-K 组 g≥1 的首块，从零起）
    //        2 = MmadAccum（在 L0C 现值上续累加——同一累加链的后续段）
    //      其余块一律 MmadAccum。
    __aicore__ inline void GateGemmRange(const AscendC::LocalTensor<float>& a1, uint32_t kLo, uint32_t kHi,
                                         const AscendC::GlobalTensor<float>& wGM, uint32_t wRowOff, uint32_t wColOff,
                                         uint32_t gw, uint32_t seedMode, const AscendC::LocalTensor<float>* biasL1,
                                         uint32_t outBase, uint32_t mNow);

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
template <typename T>
__aicore__ inline void GruBlockCellKernel<T>::Init(GM_ADDR x, GM_ADDR hPrev, GM_ADDR wRu, GM_ADDR wC, GM_ADDR bRu,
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
//   B 源：wGM[(wRowOff+k)*gw + wColOff + outBase]（k ∈ [kLo,kHi)），行距 gw（wRu=2H /
//   wC=H），列宽 H。A 源：a1 列块 k/8 起（SplitA 内 kStep 按 kcNow）。k 按 kc 分块。
//   首块种子模式 seedMode（0=Bias / 1=Plain / 2=Accum，见声明处注释）。
//   大 H：outBase>0 时本调用只算输出列片 [outBase, min(outBase+nL0c, nAl))
//   （L0B n0 为片内局部列偏移、c0 片内列偏移、bias 槽片内索引）；outBase=0 且
//   nL0c==nAl 时指令序与原实现逐条一致。
// ---------------------------------------------------------------------------
template <typename T>
__aicore__ inline void GruBlockCellKernel<T>::GateGemmRange(const AscendC::LocalTensor<float>& a1, uint32_t kLo,
                                                            uint32_t kHi, const AscendC::GlobalTensor<float>& wGM,
                                                            uint32_t wRowOff, uint32_t wColOff, uint32_t gw,
                                                            uint32_t seedMode,
                                                            const AscendC::LocalTensor<float>* biasL1, uint32_t outBase,
                                                            uint32_t mNow)
{
    const Layout& lyt = layout_;
    AscendC::LocalTensor<float> b1(AscendC::TPosition::B1, lyt.bOff, lyt.bElems);
    AscendC::LocalTensor<float> a2(AscendC::TPosition::A2, 0, lyt.a2Elems);
    AscendC::LocalTensor<float> b2(AscendC::TPosition::B2, 0, lyt.b2Elems);
    AscendC::LocalTensor<float> c0(AscendC::TPosition::CO1, 0, lyt.cElems);
    AscendC::LocalTensor<float> bt(AscendC::TPosition::C2, 0, lyt.btElems);

    // ⚠ parent extent == SplitA m == Mmad m：本块的 mNow 驱动全部四处（tile 每块
    //   以其自身的 mNow 重写——短块占前缀，proj_impl 同款不变量）。
    const gru::NzLayout aLay(mNow, kHi, gru::C0F, mNow);

    // 本 L0C 列片的列域（片内局部坐标 [0, sliceN)）
    const uint32_t sliceN = gru::MinU(lyt.nL0c, lyt.nAl - outBase);

    for (uint32_t k0 = kLo; k0 < kHi; k0 += lyt.kc) {
        const uint32_t kcNow = gru::MinU(lyt.kc, kHi - k0);
        const bool firstChunk = (k0 == kLo);
        // N 分片循环（Form-B 修复 + L1 上界修复）：
        //   · L0B 单片 ≤ [kc, nSlice] ≤ 64KB；片基 n0 的 Mmad 以 L0C 列偏移
        //     (n0/16)×CeilAlign(m,16)×16 元素落位——L0C n-fractal 步长 =
        //     CeilAlign(m,16)×16 元素，与 Fixpipe(isToUB) 读侧 srcStride=mAligned
        //     的布局同源（dav_c310 FixpipeL0cToUB：srcOffset = n-burst × srcStride × 16），
        //     MmadM(m)∈[m,2] 不改变 CeilAlign(·,16) 取值，写读两侧恒一致。
        //   · B 操作数的 L1 常驻同样按片收窄：原整幅 [kc, nAl] tile 在
        //     nAl > 1024 时 64×nAl 字节（nAl=4096 即 256KB）+ aH 262KB 击穿 512KB L1
        //     （H=4096 实测 MTE 写越界 EZ9999）。改为每片现搬 [kcNow, ns] 进
        //     [kc, nSlice] 槽（恒 64KB），MTE2 总字节不变（每 k 块每片各读一次，
        //     与原整幅单读等量）；nAl ≤ 1024 时单片即全域，指令序与原实现逐条一致。
        //     片间 b1 覆写安全：上一片 SplitB 的 MTE1 读先于其 Mmad，被 Mmad 后的
        //     PIPE_ALL 栅栏闭合。
        //   · SplitA 并入首片（n0==0）迭代：其前的 WaitMte2ToMte1 同时闭合本片
        //     B 拷与 CubeChunk 侧 aX 流式拷（MTE2 按序）。
        //   · 大 H：n0 为 L0C 片内局部偏移，GM 列 = wColOff+outBase+n0
        //     （rowAvail 同步平移）；单片（outBase=0, sliceN=nAl）与原实现逐条一致。
        for (uint32_t n0 = 0; n0 < sliceN; n0 += lyt.nSlice) {
            const uint32_t ns = gru::MinU(lyt.nSlice, sliceN - n0);
            // 拷贝宽度按 GM 行内剩余钳位（wRu u 门/wC 的行剩余 gw−wColOff−outBase−n0
            // 可能小于 ns，H%8≠0 时末片甚至可整片越行）：n-pad 列不被 drain（语义同旧
            // 整幅拷贝的尾块），但 GM 读取本身不得越过行尾（末行会越出张量界）。
            // rowAvail==0 的整片跳过拷贝，SplitB/Mmad 照常落 L0C pad 列（≥Hp 不
            // drain）。nAl ≤ 1024 单片域 rowAvail ≥ H ≥ 1，路径与旧实现逐条一致。
            const uint32_t colG = wColOff + outBase + n0;
            const uint32_t rowAvail = (gw > colG) ? (gw - colG) : 0;
            const uint32_t copyCols = gru::MinU(ns, rowAvail);
            const uint64_t srcOff = (static_cast<uint64_t>(wRowOff) + k0) * gw + colG;
            if (copyCols > 0) {
                ch::CopyInNd2Nz<float>(b1, wGM[srcOff], kcNow, copyCols, gw, kcNow);
            }
            sh::WaitMte2ToMte1();
            if (n0 == 0) {
                ch::SplitA<float>(a2, a1[aLay.ColBlock(k0 / gru::C0F)], aLay, kcNow);
            }
            ch::SplitB<float>(b2, b1, kcNow, ns, 0);
            if (seedMode == 0 && firstChunk) {
                ch::LoadBiasToBT(bt, (*biasL1)[n0], ns); // BT 每片重装该列段 bias
            }
            sh::WaitMte1ToM();
            const uint32_t cSliceOff = (n0 / gru::CUBE_BLOCK) * gru::CeilAlign(mNow, gru::CUBE_BLOCK) * gru::CUBE_BLOCK;
            if (seedMode == 0 && firstChunk) {
                ch::MmadBias<float, float, float>(c0[cSliceOff], a2, b2, bt, mNow, ns, kcNow);
            } else if (seedMode == 1 && firstChunk) {
                ch::MmadPlain<float, float, float>(c0[cSliceOff], a2, b2, mNow, ns, kcNow);
            } else {
                ch::MmadAccum<float, float, float>(c0[cSliceOff], a2, b2, mNow, ns, kcNow);
            }
            // 下一片 SplitB 复用 L0B/BT、下一 k 块 SplitA 复用 L0A（其 MTE1 装载不得
            // 越过本 Mmad 的读）——全栅栏。
            AscendC::PipeBarrier<PIPE_ALL>();
        }
    }
}

// ---------------------------------------------------------------------------
// CubeChunk — 一个 m-chunk 的 cube 侧：
//   pass0(r,u 两门) → C2V → 等回灌 → pass1(c 门) → C2V。
//   前一块的收尾 V2C 由循环顶部的 CubeWaitVec 消费（WAR：UB drain tile 与 h-tile
//   的复用都排在其后）。
// ---------------------------------------------------------------------------
template <typename T>
__aicore__ inline void GruBlockCellKernel<T>::CubeChunk(uint32_t rowBase, uint32_t mNow, bool firstChunk)
{
    const Layout& lyt = layout_;
    AscendC::LocalTensor<float> aX(AscendC::TPosition::A1, lyt.aXOff, lyt.aXElems);
    AscendC::LocalTensor<float> aH(AscendC::TPosition::A1, lyt.aHOff, lyt.aHElems);
    AscendC::LocalTensor<float> l1BiasR(AscendC::TPosition::A1, lyt.biasROff, ch::BtElems(lyt.nAl));
    AscendC::LocalTensor<float> l1BiasU(AscendC::TPosition::A1, lyt.biasUOff, ch::BtElems(lyt.nAl));
    AscendC::LocalTensor<float> l1BiasC(AscendC::TPosition::A1, lyt.biasCOff, ch::BtElems(lyt.nAl));
    // sliced（大 H）：bias 列片共享槽（r/u/c 三门按片轮用，容量 BtElems(nL0c)；
    //   每片 GM 现搬该列段，MTE2 由 GateGemmRange 内 WaitMte2ToMte1 闭合）
    AscendC::LocalTensor<float> biasSlot(AscendC::TPosition::A1, lyt.biasSlotOff, ch::BtElems(lyt.nL0c));
    AscendC::LocalTensor<float> l0c(AscendC::TPosition::CO1, 0, lyt.cElems);
    AscendC::LocalTensor<float> rBar(AscendC::TPosition::VECOUT, lyt.rBarOff, lyt.planeElems);
    AscendC::LocalTensor<float> uBar(AscendC::TPosition::VECOUT, lyt.uBarOff, lyt.planeElems);
    AscendC::LocalTensor<float> cBar(AscendC::TPosition::VECOUT, lyt.cBarOff, lyt.planeElems);

    if (!firstChunk) {
        sh::CubeWaitVec(); // 前一块 epilogue1 完成（rBar/uBar 可覆写）
    }

    // ---- A 平面 + bias 表搬入（本块的 mNow 为父行数）----
    //   x 平面不在此搬——按 k-group 流式现搬（DATAFLOW NOTES #4：整幅 [mNow, I] 的
    //   L1 足迹随 I 无界，大 I 击穿 512KB L1 → MTE2 越界 → EZ9999）。
    //   h_prev 仍整幅常驻（pass1 回灌目标槽）。
    //   bias：宽路（nAl ≤ nL0c 单片）整表搬入，指令序不变；sliced 改按 (门, 列片)
    //   GM 现搬进共享槽（3 张全宽表 + aH 击穿 L1，见 Layout 注释）。
    ch::CopyInNd2Nz<float>(aH, gmHPrev_[static_cast<uint64_t>(rowBase) * lyt.hiddenSize], mNow, lyt.hiddenSize,
                           lyt.hiddenSize, mNow);
    if (!lyt.sliced) {
        ch::CopyInBiasPad(l1BiasR, gmBRu_[0], lyt.hiddenSize);
        ch::CopyInBiasPad(l1BiasU, gmBRu_[lyt.hiddenSize], lyt.hiddenSize);
        ch::CopyInBiasPad(l1BiasC, gmBC_[0], lyt.hiddenSize);
    }
    sh::WaitMte2ToMte1();

    // ---- pass0 · r/u 两门：[x|h_prev] @ wRu + bRu，与 c 门同款 split-K 分组
    //      （r_bar/u_bar 的 GEMM 噪声经 σ 压缩后仍以 2.4e-7 级残差经 h⊙r 回流进
    //      c——三门全部补偿）。每组：r 门段 Mmad → drain rBar → u 门段 Mmad →
    //      drain uBar → C2V（同轮交付两组部分和，轮数不翻倍）。bias 仅首组种子。
    //      x 段按组现搬切片到 aX（r/u 两门复用；组间覆写安全：上组 SplitA 的
    //      MTE1 读由其 Mmad→drain→组顶 CubeWaitVec(PIPE_ALL) 先序保证完成）。
    //      大 H：组内按 L0C 列片 [s, s+nL0c) 循环（片内 K 全程累加 → 按片
    //      drain 落 rBar[s]/uBar[s]、行距 Hp）；单片（Hp ≤ nL0c，全部既有形态）时
    //      s=0 单迭代，指令序与片循环前逐条一致。C2V 仍在组尾（AIV 侧零改动）。----
    for (uint32_t g = 0; g < lyt.cGroups; ++g) {
        if (g > 0) {
            sh::CubeWaitVec(); // AIV 已消费上一组 rBar/uBar
            sh::WaitFixToM();  // 上一组 drain 排空后方可覆写 L0C
        }
        const uint32_t xk0 = (g < lyt.cGroupsX) ? g * lyt.kgX : lyt.inputSize;
        const uint32_t xk1 = (g < lyt.cGroupsX) ? gru::MinU(lyt.inputSize, xk0 + lyt.kgX) : lyt.inputSize;
        const uint32_t hk0 = (g >= lyt.cGroupsX) ? (g - lyt.cGroupsX) * lyt.kgH : 0;
        const uint32_t hk1 = (g >= lyt.cGroupsX) ? gru::MinU(lyt.hiddenSize, hk0 + lyt.kgH) : 0;
        // 本组 x 切片一次现搬（列片循环内复用；aX 与输出列片无关）
        if (xk1 > xk0) {
            ch::CopyInNd2Nz<float>(aX, gmX_[static_cast<uint64_t>(rowBase) * lyt.inputSize + xk0], mNow, xk1 - xk0,
                                   lyt.inputSize, mNow);
        }
        for (uint32_t s = 0; s < lyt.padHidden; s += lyt.nL0c) {
            const uint32_t w = gru::MinU(lyt.nL0c, lyt.padHidden - s);
            if (s > 0) {
                sh::WaitFixToM(); // 前片 uBar drain 排空后方可覆写 L0C
            }
            // r 门（wRu 列块 [0,H)，bRu[0:H]）；x 切片相对 k 从 0 计（wRowOff 平移到 xk0）
            if (lyt.sliced && g == 0 && s < lyt.hiddenSize) {
                ch::CopyInBiasPad(biasSlot, gmBRu_[s], gru::MinU(lyt.hiddenSize - s, w));
            }
            if (xk1 > xk0) {
                GateGemmRange(aX, 0, xk1 - xk0, gmWRu_, xk0, 0, 2 * lyt.hiddenSize, (g == 0) ? 0 : 1,
                              (g == 0) ? (lyt.sliced ? &biasSlot : &l1BiasR) : nullptr, s, mNow);
            }
            if (hk1 > hk0) {
                GateGemmRange(aH, hk0, hk1, gmWRu_, lyt.inputSize, 0, 2 * lyt.hiddenSize, (xk1 > xk0) ? 2 : 1, nullptr,
                              s, mNow);
            }
            sh::WaitMToFix();
            ch::DrainToUB(rBar[s], l0c, mNow, w, true, lyt.padHidden);
            sh::WaitFixToM(); // L0C 复用于 u 门
            // u 门（wRu 列块 [H,2H)，bRu[H:2H]）；x 切片与本组 r 门同槽复用（同 k 区间）
            if (lyt.sliced && g == 0 && s < lyt.hiddenSize) {
                ch::CopyInBiasPad(biasSlot, gmBRu_[lyt.hiddenSize + s], gru::MinU(lyt.hiddenSize - s, w));
            }
            if (xk1 > xk0) {
                GateGemmRange(aX, 0, xk1 - xk0, gmWRu_, xk0, lyt.hiddenSize, 2 * lyt.hiddenSize, (g == 0) ? 0 : 1,
                              (g == 0) ? (lyt.sliced ? &biasSlot : &l1BiasU) : nullptr, s, mNow);
            }
            if (hk1 > hk0) {
                GateGemmRange(aH, hk0, hk1, gmWRu_, lyt.inputSize, lyt.hiddenSize, 2 * lyt.hiddenSize,
                              (xk1 > xk0) ? 2 : 1, nullptr, s, mNow);
            }
            sh::WaitMToFix();
            ch::DrainToUB(uBar[s], l0c, mNow, w, true, lyt.padHidden);
        }
        sh::CubeSignalVec(); // H1: 本组 r/u 部分和已落 UB（全部列片）
    }

    // ---- 等待 AIV 回灌 h⊙r（覆盖 aH 后 H 列）----
    sh::CubeWaitVec(); // H2（内含 PIPE_ALL：u drain 的 FIX 亦已排空）

    // ---- pass1 · c 门：[x | h⊙r] @ wC + bC，按段分组 split-K（精度治理：
    //      组内 L0C 累加噪声 ∝ 组宽，组间由 AIV Neumaier 精确合并）。x 段
    //      [0,I) 与 h 段 [0,H) 各自分组（段内偏移 16 对齐）；每组一段 Mmad →
    //      drain cBar → C2V，组间 CubeWaitVec 为 cBar 的 WAR 屏障；bias 仅
    //      首组（x 段第 0 组，覆盖 k=0）种子。大 H：组内同款 L0C 列片
    //      循环（cBar[s] 按片 drain）；单片指令序与片循环前逐条一致。----
    for (uint32_t g = 0; g < lyt.cGroups; ++g) {
        if (g > 0) {
            sh::CubeWaitVec(); // AIV 已消费上一组 cBar
            sh::WaitFixToM();  // 上一组 drain 排空后方可覆写 L0C
        }
        if (g < lyt.cGroupsX) {
            const uint32_t k0 = g * lyt.kgX;
            const uint32_t k1 = gru::MinU(lyt.inputSize, k0 + lyt.kgX);
            // 首组（x 段第 0 组，覆盖 k=0）以 BT 偏置种子；组 ≥1 从零起（Plain 覆写）。
            // x 切片按组现搬（pass0 末次的 aX 槽内容已被后续组覆写，不可跨段复用）
            ch::CopyInNd2Nz<float>(aX, gmX_[static_cast<uint64_t>(rowBase) * lyt.inputSize + k0], mNow, k1 - k0,
                                   lyt.inputSize, mNow);
            for (uint32_t s = 0; s < lyt.padHidden; s += lyt.nL0c) {
                const uint32_t w = gru::MinU(lyt.nL0c, lyt.padHidden - s);
                if (s > 0) {
                    sh::WaitFixToM(); // 前片 cBar drain 排空后方可覆写 L0C
                }
                if (lyt.sliced && g == 0 && s < lyt.hiddenSize) {
                    ch::CopyInBiasPad(biasSlot, gmBC_[s], gru::MinU(lyt.hiddenSize - s, w));
                }
                GateGemmRange(aX, 0, k1 - k0, gmWC_, k0, 0, lyt.hiddenSize, (g == 0) ? 0 : 1,
                              (g == 0) ? (lyt.sliced ? &biasSlot : &l1BiasC) : nullptr, s, mNow);
                sh::WaitMToFix();
                ch::DrainToUB(cBar[s], l0c, mNow, w, true, lyt.padHidden);
            }
        } else {
            const uint32_t gh = g - lyt.cGroupsX;
            const uint32_t k0 = gh * lyt.kgH;
            const uint32_t k1 = gru::MinU(lyt.hiddenSize, k0 + lyt.kgH);
            for (uint32_t s = 0; s < lyt.padHidden; s += lyt.nL0c) {
                const uint32_t w = gru::MinU(lyt.nL0c, lyt.padHidden - s);
                if (s > 0) {
                    sh::WaitFixToM(); // 前片 cBar drain 排空后方可覆写 L0C
                }
                GateGemmRange(aH, k0, k1, gmWC_, lyt.inputSize, 0, lyt.hiddenSize, 1 /*组首 Plain 覆写*/, nullptr, s,
                              mNow);
                sh::WaitMToFix();
                ch::DrainToUB(cBar[s], l0c, mNow, w, true, lyt.padHidden);
            }
        }
        sh::CubeSignalVec(); // H3：本组部分和已落 UB（末组的 V2C 由下一块循环顶消费）
    }
}

// ---------------------------------------------------------------------------
// CubeHalf — 本 cluster 的全部 m-chunk（batch 行切，无跨核栅栏）
// ---------------------------------------------------------------------------
template <typename T>
__aicore__ inline void GruBlockCellKernel<T>::CubeHalf()
{
    const Layout& lyt = layout_;
    // ⚠ 950 核号约定：AIC 的 GetBlockIdx() 即 cluster 号
    const uint32_t cluster = static_cast<uint32_t>(AscendC::GetBlockIdx());
    const uint32_t blockBase = cluster * lyt.rowsPerCore;
    if (blockBase >= lyt.batchSize) {
        return; // 无行的 cluster：与伴 AIV 一同早退，不参与任何 flag 轮
    }
    const uint32_t rowsThisCore = (cluster + 1 == lyt.coresUsed) ? lyt.rowsTail : lyt.rowsPerCore;
    const uint32_t nChunk = gru::CeilDiv(rowsThisCore, lyt.mChunk);
    for (uint32_t ci = 0; ci < nChunk; ++ci) {
        const uint32_t mNow = gru::MinU(lyt.mChunk, rowsThisCore - ci * lyt.mChunk);
        CubeChunk(blockBase + ci * lyt.mChunk, mNow, ci == 0);
    }
    // 收尾等待：消费末块末轮的 V2C，使整个 launch 的 V2C 轮次零残留（跨 launch
    // 的 flag 残留可能满足下一次 launch 的早期等待——防患于未然）。
    sh::CubeWaitVec();
    AscendC::PipeBarrier<PIPE_ALL>();
}

// ---------------------------------------------------------------------------
// VectorChunk — 一个 m-chunk 的 AIV 侧两轮 epilogue
// ---------------------------------------------------------------------------
template <typename T>
__aicore__ inline void GruBlockCellKernel<T>::VectorChunk(uint32_t rowBase, uint32_t mNow)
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
    AscendC::LocalTensor<float> t1(AscendC::TPosition::VECCALC, lyt.t1Off, lyt.scratchElems);
    AscendC::LocalTensor<float> t2(AscendC::TPosition::VECCALC, lyt.t2Off, lyt.scratchElems);
    AscendC::LocalTensor<float> t3(AscendC::TPosition::VECCALC, lyt.t3Off, lyt.scratchElems);
    AscendC::LocalTensor<uint8_t> msk(AscendC::TPosition::VECCALC, lyt.mskOff,
                                      gru::CeilAlign(lyt.scratchElems / 8, gru::C0F));
    AscendC::LocalTensor<float> aH(AscendC::TPosition::A1, lyt.aHOff, lyt.aHElems);

    // 与 drain 相同的 stripe（L1 无写仲裁——回灌必须写 drain 交付给本核的行区间）
    const gru::RowStripe stripe = gru::DrainStripe(mNow, true, static_cast<uint32_t>(AscendC::GetSubBlockIdx()));
    const bool hasRows = stripe.count > 0;
    const uint32_t work = stripe.count * lyt.padHidden;
    const uint32_t gRow = rowBase + stripe.base; // 本 AIV 起始的全局行
    const uint64_t gmOff = static_cast<uint64_t>(gRow) * lyt.hiddenSize;
    const uint16_t rep = static_cast<uint16_t>(AscendC::CeilDivision(work, VL_F32));

    // CopyOut / h_prev 搬入共用：每行 H 字节精确；stride=0 时硬件按 32B 圆整源/目的
    // 行距（UB 侧自动得 Hp*4 = CeilAlign(H*4,32)，GM 侧精确 H*4）
    AscendC::DataCopyExtParams rowExt;
    rowExt.blockCount = static_cast<uint16_t>(stripe.count);
    rowExt.blockLen = lyt.hiddenSize * sizeof(float);
    rowExt.srcStride = 0;
    rowExt.dstStride = 0;

    // 大 H UB 扩容（segScratch，Hp > 6088）：t1/t2/t3/msk 为行段宽
    // scratch（segRow = min(Hp,2048)），全部逐元素 V op / VF / GM 现拷按
    // (行, 列段) 循环；drain/累加器/补偿项平面本体仍全宽。与宽路逐元素
    // 等价（所涉操作全部逐元素、无跨元素依赖，段边界只切 op 调用粒度；
    // pad 列 [H,Hp) 携带陈旧值但不外漏——CopyOut 按行 H 字节截断、回灌
    // 后 Mmad k 精确截断，与宽路陈旧 t1 语义一致）。握手轮次与宽路同构
    // （V2C 仍在组尾、段0 收尾并入末组轮）。
    if (lyt.segScratch) {
        const uint32_t segW = lyt.segRow;
        if (hasRows) {
            for (uint32_t r = 0; r < stripe.count; ++r) {
                for (uint32_t s = 0; s < lyt.padHidden; s += segW) {
                    const uint32_t off = r * lyt.padHidden + s;
                    const uint32_t w2 = gru::MinU(segW, lyt.padHidden - s);
                    AscendC::Duplicate(rComp[off], 0.0f, w2);
                    AscendC::Duplicate(uComp[off], 0.0f, w2);
                }
            }
        }
        for (uint32_t g = 0; g < lyt.cGroups; ++g) {
            sh::VecWaitCube();
            AscendC::PipeBarrier<PIPE_ALL>();
            if (hasRows) {
                if (g == 0) {
                    AscendC::DataCopy(rAcc, rBar, work); // 全平面整拷（无 scratch 参与）
                    AscendC::DataCopy(uAcc, uBar, work);
                    // 轮尾全栅栏：rBar/uBar 的 V 读须先于本轮 VecSignalCube 的
                    // MTE3 跨核置位完成（跨管依赖，必须 PIPE_ALL）。
                    AscendC::PipeBarrier<PIPE_ALL>();
                } else {
                    for (uint32_t r = 0; r < stripe.count; ++r) {
                        for (uint32_t s = 0; s < lyt.padHidden; s += segW) {
                            const uint32_t off = r * lyt.padHidden + s;
                            const uint32_t w2 = gru::MinU(segW, lyt.padHidden - s);
                            // Neumaier（同宽路，段粒度）：t = a+p 的舍入损失进补偿项
                            AscendC::Add(t1, rAcc[off], rBar[off], w2);
                            AscendC::Sub(t2, rAcc[off], t1, w2);
                            AscendC::Add(t2, t2, rBar[off], w2);
                            AscendC::Add(rComp[off], rComp[off], t2, w2);
                            AscendC::DataCopy(rAcc[off], t1, w2);
                            AscendC::PipeBarrier<PIPE_V>(); // t1 拷贝读完成前不得复写（同管保序）
                            AscendC::Add(t1, uAcc[off], uBar[off], w2);
                            AscendC::Sub(t2, uAcc[off], t1, w2);
                            AscendC::Add(t2, t2, uBar[off], w2);
                            AscendC::Add(uComp[off], uComp[off], t2, w2);
                            AscendC::DataCopy(uAcc[off], t1, w2);
                            // 段尾全栅栏（非末组轮的轮尾）：rBar/uBar 的 V 读须先于
                            // VecSignalCube 的 MTE3 跨核置位（跨管，必须 PIPE_ALL）。
                            AscendC::PipeBarrier<PIPE_ALL>();
                        }
                    }
                }
                if (g == lyt.cGroups - 1) {
                    // 段0 收尾（并入末轮，同宽路 ⚠）：finalize/σ/copyout 逐段，hp 现拷
                    // 进 t1（段宽）后 VF hr 逐段落 rBar 平面对应列段
                    for (uint32_t r = 0; r < stripe.count; ++r) {
                        for (uint32_t s = 0; s < lyt.padHidden; s += segW) {
                            const uint32_t off = r * lyt.padHidden + s;
                            const uint32_t w2 = gru::MinU(segW, lyt.padHidden - s);
                            gru::FinFinalize(rAcc[off], rComp[off], t1, t2, msk, w2);
                            gru::FinFinalize(uAcc[off], uComp[off], t1, t2, msk, w2);
                        }
                    }
                    AscendC::PipeBarrier<PIPE_V>(); // FinFinalize 与 SigmoidVec 同为 V 管指令，同管保序
                    for (uint32_t r = 0; r < stripe.count; ++r) {
                        for (uint32_t s = 0; s < lyt.padHidden; s += segW) {
                            const uint32_t off = r * lyt.padHidden + s;
                            const uint32_t w2 = gru::MinU(segW, lyt.padHidden - s);
                            vh::SigmoidVec(rAcc[off], t1, t2, w2);
                            vh::SigmoidVec(uAcc[off], t1, t2, w2);
                        }
                    }
                    AscendC::PipeBarrier<PIPE_ALL>();                // V 写 rAcc/uAcc/t1 → MTE3/MTE2（跨管）
                    AscendC::DataCopyPad(gmR_[gmOff], rAcc, rowExt); // 输出 r（按行整拷）
                    AscendC::DataCopyPad(gmU_[gmOff], uAcc, rowExt); // 输出 u（blend 回读源）
                    // hp 副本#1（段宽 t1）+ ★ reset_before hr 逐段 VF；hr 全平面就绪后回灌
                    for (uint32_t r = 0; r < stripe.count; ++r) {
                        for (uint32_t s = 0; s < lyt.padHidden; s += segW) {
                            const uint32_t off = r * lyt.padHidden + s;
                            const uint32_t w2 = gru::MinU(segW, lyt.padHidden - s);
                            const uint32_t len = (s < lyt.hiddenSize) ? gru::MinU(w2, lyt.hiddenSize - s) : 0;
                            if (len > 0) {
                                AscendC::DataCopyExtParams seg;
                                seg.blockCount = 1;
                                seg.blockLen = len * sizeof(float);
                                seg.srcStride = 0;
                                seg.dstStride = 0;
                                AscendC::DataCopyPad(t1,
                                                     gmHPrev_[gmOff + static_cast<uint64_t>(r) * lyt.hiddenSize + s],
                                                     seg, AscendC::DataCopyPadExtParams<float>{});
                            }
                            AscendC::PipeBarrier<PIPE_ALL>(); // MTE2 写 t1 → VF 读（跨管必须全栅栏，见文件头）
                            const uint16_t rep2 = static_cast<uint16_t>(AscendC::CeilDivision(w2, VL_F32));
                            asc_vf_call<GruBlockCellResetMulVF<float>>(
                                reinterpret_cast<__ubuf__ float*>(hr[off].GetPhyAddr()),
                                reinterpret_cast<__ubuf__ float*>(t1.GetPhyAddr()),
                                reinterpret_cast<__ubuf__ float*>(rAcc[off].GetPhyAddr()), w2, VL_F32, rep2);
                            AscendC::PipeBarrier<PIPE_ALL>(); // VF 读 t1 完成前下段不得覆写
                        }
                    }
                    // 回灌 UB→L1（hr 全平面；写本 stripe 行区间；950 独有，不过 GM）
                    vh::FeedbackToL1(aH, hr, gru::NzLayout(mNow, lyt.padHidden, gru::C0F, mNow), lyt.padHidden, 0,
                                     stripe);
                }
            }
            sh::VecSignalCube(); // ⚠ count==0 的 AIV 也必须 set——barrier
        }
        // 段1（segScratch）：c_bar Neumaier + tanh + blend，同款逐段
        if (hasRows) {
            for (uint32_t r = 0; r < stripe.count; ++r) {
                for (uint32_t s = 0; s < lyt.padHidden; s += segW) {
                    const uint32_t off = r * lyt.padHidden + s;
                    const uint32_t w2 = gru::MinU(segW, lyt.padHidden - s);
                    AscendC::Duplicate(cComp[off], 0.0f, w2);
                }
            }
        }
        for (uint32_t g = 0; g < lyt.cGroups; ++g) {
            sh::VecWaitCube();
            AscendC::PipeBarrier<PIPE_ALL>();
            if (hasRows) {
                if (g == 0) {
                    AscendC::DataCopy(cAcc, cBar, work);
                    // 轮尾全栅栏：cBar 的 V 读须先于本轮 VecSignalCube 的 MTE3
                    // 跨核置位完成（跨管依赖，必须 PIPE_ALL）。
                    AscendC::PipeBarrier<PIPE_ALL>();
                } else {
                    for (uint32_t r = 0; r < stripe.count; ++r) {
                        for (uint32_t s = 0; s < lyt.padHidden; s += segW) {
                            const uint32_t off = r * lyt.padHidden + s;
                            const uint32_t w2 = gru::MinU(segW, lyt.padHidden - s);
                            AscendC::Add(t1, cAcc[off], cBar[off], w2);
                            AscendC::Sub(t2, cAcc[off], t1, w2);
                            AscendC::Add(t2, t2, cBar[off], w2);
                            AscendC::Add(cComp[off], cComp[off], t2, w2);
                            AscendC::DataCopy(cAcc[off], t1, w2);
                            // 段尾全栅栏（非末组轮的轮尾）：cBar 的 V 读须先于
                            // VecSignalCube 的 MTE3 跨核置位（跨管，必须 PIPE_ALL）。
                            AscendC::PipeBarrier<PIPE_ALL>();
                        }
                    }
                }
            }
            sh::VecSignalCube(); // ⚠ count==0 的 AIV 也必须 set——barrier
        }
        if (hasRows) {
            for (uint32_t r = 0; r < stripe.count; ++r) {
                for (uint32_t s = 0; s < lyt.padHidden; s += segW) {
                    const uint32_t off = r * lyt.padHidden + s;
                    const uint32_t w2 = gru::MinU(segW, lyt.padHidden - s);
                    gru::FinFinalize(cAcc[off], cComp[off], t1, t2, msk, w2);
                }
            }
            AscendC::PipeBarrier<PIPE_V>(); // FinFinalize 与 TanhVec 同为 V 管指令，同管保序
            for (uint32_t r = 0; r < stripe.count; ++r) {
                for (uint32_t s = 0; s < lyt.padHidden; s += segW) {
                    const uint32_t off = r * lyt.padHidden + s;
                    const uint32_t w2 = gru::MinU(segW, lyt.padHidden - s);
                    vh::TanhVec(cAcc[off], cAcc[off], t1, t2, t3, msk, w2);
                }
            }
            AscendC::PipeBarrier<PIPE_ALL>();                // V 写 cAcc → MTE3 读（跨管）
            AscendC::DataCopyPad(gmC_[gmOff], cAcc, rowExt); // 输出 c
            AscendC::PipeBarrier<PIPE_ALL>();                // c 的 MTE3 读完成前不得就地改写
            // blend 双源现拷（u 回读 → t2、h_prev 副本#2 → t1，段宽）+ VF blend 逐段
            for (uint32_t r = 0; r < stripe.count; ++r) {
                for (uint32_t s = 0; s < lyt.padHidden; s += segW) {
                    const uint32_t off = r * lyt.padHidden + s;
                    const uint32_t w2 = gru::MinU(segW, lyt.padHidden - s);
                    const uint32_t len = (s < lyt.hiddenSize) ? gru::MinU(w2, lyt.hiddenSize - s) : 0;
                    if (len > 0) {
                        AscendC::DataCopyExtParams seg;
                        seg.blockCount = 1;
                        seg.blockLen = len * sizeof(float);
                        seg.srcStride = 0;
                        seg.dstStride = 0;
                        AscendC::DataCopyPad(t2, gmU_[gmOff + static_cast<uint64_t>(r) * lyt.hiddenSize + s], seg,
                                             AscendC::DataCopyPadExtParams<float>{});
                        AscendC::DataCopyPad(t1, gmHPrev_[gmOff + static_cast<uint64_t>(r) * lyt.hiddenSize + s], seg,
                                             AscendC::DataCopyPadExtParams<float>{});
                    }
                    AscendC::PipeBarrier<PIPE_ALL>(); // MTE2 写 t1/t2 → VF 读（跨管必须全栅栏，见文件头）
                    const uint16_t rep2 = static_cast<uint16_t>(AscendC::CeilDivision(w2, VL_F32));
                    asc_vf_call<GruBlockCellBlendVF<float>>(reinterpret_cast<__ubuf__ float*>(cAcc[off].GetPhyAddr()),
                                                            reinterpret_cast<__ubuf__ float*>(cAcc[off].GetPhyAddr()),
                                                            reinterpret_cast<__ubuf__ float*>(t2.GetPhyAddr()),
                                                            reinterpret_cast<__ubuf__ float*>(t1.GetPhyAddr()), w2,
                                                            VL_F32, rep2);
                    AscendC::PipeBarrier<PIPE_ALL>(); // VF 读 t1/t2 完成前下段不得覆写
                }
            }
            AscendC::DataCopyPad(gmH_[gmOff], cAcc, rowExt); // 输出 h（cAcc 平面就地复用）
        }
        return; // segScratch 路径到此为止（下方为宽路原实现，逐位保留）
    }

    // 段0：r/u 各组部分和的 Neumaier 累加 → 门激活 → reset_before 乘 → 回灌
    // 每组：VecWaitCube → rBar/uBar 并入 (rAcc,rComp)/(uAcc,uComp) → VecSignalCube
    // （下一组 drain 的 WAR 屏障）。g=0 直接以首组部分和初始化累加器。
    // ⚠ 段0 收尾（finalize/sigmoid/copyout/hp/VF/回灌）必须并入**末组轮内**再
    //   VecSignalCube：V2C 按 FIFO 计数配对，若回灌单独成轮，cube 的反馈等待按
    //   序消费的是末组 V2C——自反馈起 cube 恒领先一轮，drain 覆写与 AIV 读
    //   rBar/cBar 竞态（实测 kg=16 间歇性 O(1) 错值、单 AIV 全行受害）。并入后
    //   每块 V2C 严格 2P 设 = 2P 等，轮次配平。
    if (hasRows) {
        AscendC::Duplicate(rComp, 0.0f, work);
        AscendC::Duplicate(uComp, 0.0f, work);
    }
    for (uint32_t g = 0; g < lyt.cGroups; ++g) {
        sh::VecWaitCube();
        AscendC::PipeBarrier<PIPE_ALL>();
        if (hasRows) {
            if (g == 0) {
                AscendC::DataCopy(rAcc, rBar, work);
                AscendC::DataCopy(uAcc, uBar, work);
                // 轮尾全栅栏：除 V 管内 DataCopy→后续 V 读（同管保序）外，主要职责是
                // rBar/uBar 的 V 读先于本轮 VecSignalCube 的 MTE3 跨核置位完成——
                // 降级为 PIPE_V（3510 空指令）会破坏 V2C 协议，必须 PIPE_ALL。
                AscendC::PipeBarrier<PIPE_ALL>();
            } else {
                // Neumaier（Knuth TwoSum，无分支形态）：t = a + p 的舍入损失进补偿项。
                // ⚠ accumulator 回拷（UB→UB DataCopy，V 管指令）与下一链对 t1 的复写
                //   同属 V 管，程序序即保序；此处 PIPE_V 为条款口径的同管防御标记。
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
                // 轮尾全栅栏（非末组轮）：uBar/rBar 的 V 读须先于 VecSignalCube 的
                // MTE3 跨核置位——同管 PIPE_V 不足以闭合该跨管依赖，必须 PIPE_ALL。
                AscendC::PipeBarrier<PIPE_ALL>();
            }
            if (g == lyt.cGroups - 1) {
                // 段0 收尾（并入末轮，见上 ⚠）。hp 现拷进 t1（≡hpOff；Sigmoid 的
                // t1 V 读与 MTE2 写之间有上一行 PIPE_ALL）
                gru::FinFinalize(rAcc, rComp, t1, t2, msk, work); // r_bar 就绪
                gru::FinFinalize(uAcc, uComp, t1, t2, msk, work); // u_bar 就绪
                AscendC::PipeBarrier<PIPE_V>();     // FinFinalize 与 SigmoidVec 同为 V 管指令，同管保序
                vh::SigmoidVec(rAcc, t1, t2, work); // r = σ(r_bar)（就地）
                vh::SigmoidVec(uAcc, t1, t2, work); // u = σ(u_bar)（就地）
                AscendC::PipeBarrier<PIPE_ALL>();   // V 写 rAcc/uAcc/t1 → MTE3/MTE2（跨管）
                AscendC::DataCopyPad(gmR_[gmOff], rAcc, rowExt); // 输出 r（fp32 直出，字节精确）
                AscendC::DataCopyPad(gmU_[gmOff], uAcc, rowExt); // 输出 u（blend 稍后经 t2 回读）
                AscendC::DataCopyPad(hp, gmHPrev_[gmOff], rowExt,
                                     AscendC::DataCopyPadExtParams<float>{}); // h_prev 副本#1（t1 槽）
                AscendC::PipeBarrier<PIPE_ALL>(); // MTE2 写 hp → VF 读（跨管必须全栅栏，见文件头）
                // ★ reset_before：hr = h_prev ⊙ r（VF 主链；hr 落 rBar 平面——
                //   末组 r-merge 已消费完该 drain，同 AIV 程序序）
                asc_vf_call<GruBlockCellResetMulVF<float>>(reinterpret_cast<__ubuf__ float*>(hr.GetPhyAddr()),
                                                           reinterpret_cast<__ubuf__ float*>(hp.GetPhyAddr()),
                                                           reinterpret_cast<__ubuf__ float*>(rAcc.GetPhyAddr()), work,
                                                           VL_F32, rep);
                AscendC::PipeBarrier<PIPE_ALL>(); // VF 异步读闭合 → MTE3 回灌（跨管，必须全栅栏）
                // 回灌 UB→L1（aH 的 [0,Hp) 列块，写本 stripe 的行区间；950 独有，不过 GM）
                vh::FeedbackToL1(aH, hr, gru::NzLayout(mNow, lyt.padHidden, gru::C0F, mNow), lyt.padHidden, 0, stripe);
            }
        }
        sh::VecSignalCube(); // ⚠ count==0 的 AIV 也必须 set——barrier
    }

    // 段1：c_bar 各组部分和的 Neumaier 补偿累加 + 候选激活 + 状态更新
    // 每组：VecWaitCube → cBar 并入 (cAcc,cComp) → VecSignalCube（下一组 drain 的
    // WAR 屏障）。g=0 直接以首组部分和初始化累加器；g≥1 用 Neumaier：
    //   t = cAcc + p; cComp += (cAcc − t) + p; cAcc = t（组间合并近精确）。
    if (hasRows) {
        AscendC::Duplicate(cComp, 0.0f, work); // 补偿项清零（首组前）
    }
    for (uint32_t g = 0; g < lyt.cGroups; ++g) {
        sh::VecWaitCube();
        AscendC::PipeBarrier<PIPE_ALL>();
        if (hasRows) {
            if (g == 0) {
                AscendC::DataCopy(cAcc, cBar, work); // 首组部分和即累加器初值
                // 轮尾全栅栏：cBar 的 V 读须先于本轮 VecSignalCube 的 MTE3 跨核
                // 置位完成（跨管依赖，必须 PIPE_ALL）。
                AscendC::PipeBarrier<PIPE_ALL>();
            } else {
                // Neumaier：大数吃小数的舍入损失进补偿项
                AscendC::Add(t1, cAcc, cBar, work);   // t = cAcc + p
                AscendC::Sub(t2, cAcc, t1, work);     // cAcc − t
                AscendC::Add(t2, t2, cBar, work);     // + p
                AscendC::Add(cComp, cComp, t2, work); // cComp += (cAcc − t) + p
                AscendC::DataCopy(cAcc, t1, work);    // cAcc = t
                // 轮尾全栅栏（非末组轮）：cBar 的 V 读须先于 VecSignalCube 的 MTE3
                // 跨核置位（跨管依赖，必须 PIPE_ALL）。
                AscendC::PipeBarrier<PIPE_ALL>();
            }
        }
        sh::VecSignalCube(); // ⚠ count==0 的 AIV 也必须 set——barrier
    }
    if (hasRows) {
        gru::FinFinalize(cAcc, cComp, t1, t2, msk, work); // c_bar 就绪（含有限性守卫）
        AscendC::PipeBarrier<PIPE_V>();                   // FinFinalize 与 TanhVec 同为 V 管指令，同管保序
        // Tanh 的第 3 scratch 落 rAcc 平面（≡t3Off；rAcc 自段0 末轮 VF hr 后
        // 无人触及，pass1 各组亦只用 cAcc/cComp/t1/t2）
        vh::TanhVec(cAcc, cAcc, t1, t2, t3, msk, work);  // c = tanh(c_bar)（分段补偿）
        AscendC::PipeBarrier<PIPE_ALL>();                // V 写 cAcc → MTE3 读（跨管）
        AscendC::DataCopyPad(gmC_[gmOff], cAcc, rowExt); // 输出 c
        AscendC::PipeBarrier<PIPE_ALL>();                // c 的 MTE3 读完成前不得就地改写
        // blend 双源现拷（Layout 别名表：uAcc≡cAcc 已被 pass1 复用、hp 副本#1
        //   在 t1 槽被段1 各组 merge 覆写——两源均须重取；gmU_ 于段0 末轮已
        //   落盘，回读值逐位相同，数学不变）
        AscendC::DataCopyPad(t2, gmU_[gmOff], rowExt, AscendC::DataCopyPadExtParams<float>{});     // u 回读副本
        AscendC::DataCopyPad(t1, gmHPrev_[gmOff], rowExt, AscendC::DataCopyPadExtParams<float>{}); // h_prev 副本#2
        AscendC::PipeBarrier<PIPE_ALL>(); // MTE2 写 t1/t2 → VF 读（跨管必须全栅栏，见文件头）
        // h = c + u·(hp − c)（VF 主链，Sub/Mul/Add 三步形态；就地写回 cAcc 平面）
        asc_vf_call<GruBlockCellBlendVF<float>>(reinterpret_cast<__ubuf__ float*>(cAcc.GetPhyAddr()),
                                                reinterpret_cast<__ubuf__ float*>(cAcc.GetPhyAddr()),
                                                reinterpret_cast<__ubuf__ float*>(t2.GetPhyAddr()),
                                                reinterpret_cast<__ubuf__ float*>(t1.GetPhyAddr()), work, VL_F32, rep);
        AscendC::PipeBarrier<PIPE_ALL>(); // VF 异步读闭合 → MTE3 输出 h（跨管，必须全栅栏）
        AscendC::DataCopyPad(gmH_[gmOff], cAcc, rowExt); // 输出 h（cAcc 平面就地复用）
    }
    // 末组 VecSignalCube 即本块的 V2C 收尾（下一块 pass0 drain 的 WAR 屏障；段1
    // 后续 tanh/blend/copyout 只读 AIV 私有平面与 GM，与 cube 无竞争——末块无人
    // 消费该 flag，无害）。
}

// ---------------------------------------------------------------------------
// VectorHalf — 本 cluster 的全部 m-chunk（与 CubeHalf 同一套行切/块切标量）
// ---------------------------------------------------------------------------
template <typename T>
__aicore__ inline void GruBlockCellKernel<T>::VectorHalf()
{
    const Layout& lyt = layout_;
    // ⚠ 950 核号约定：AIV 的 GetBlockIdx() 是扁平 subcore 号，÷ 核比得 cluster
    const uint32_t cluster = static_cast<uint32_t>(AscendC::GetBlockIdx()) /
                             static_cast<uint32_t>(AscendC::GetTaskRatio());
    const uint32_t blockBase = cluster * lyt.rowsPerCore;
    if (blockBase >= lyt.batchSize) {
        return;
    }
    const uint32_t rowsThisCore = (cluster + 1 == lyt.coresUsed) ? lyt.rowsTail : lyt.rowsPerCore;
    const uint32_t nChunk = gru::CeilDiv(rowsThisCore, lyt.mChunk);
    for (uint32_t ci = 0; ci < nChunk; ++ci) {
        const uint32_t mNow = gru::MinU(lyt.mChunk, rowsThisCore - ci * lyt.mChunk);
        VectorChunk(blockBase + ci * lyt.mChunk, mNow);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}

// ---------------------------------------------------------------------------
// Process — MIX 分派（cube 半 / vector 半，DESIGN §10.3）
// ---------------------------------------------------------------------------
template <typename T>
__aicore__ inline void GruBlockCellKernel<T>::Process()
{
    if ASCEND_IS_AIC {
        CubeHalf();
    }
    if ASCEND_IS_AIV {
        VectorHalf();
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}

#endif // GRU_BLOCK_CELL_KERNEL_H
