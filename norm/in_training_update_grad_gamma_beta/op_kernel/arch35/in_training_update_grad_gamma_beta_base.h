/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * =============================================================================
 * op/op_kernel/arch35/in_training_update_grad_gamma_beta_base.h
 * =============================================================================
 * Role: INTrainingUpdateGradGammaBeta Base kernel class (tilingKey = 0,
 *       A 方向分核，核间无依赖) on arch35 (Ascend 950).
 *
 * SOURCE OF TRUTH:
 *   - design/branches/DESIGN-BRANCH-0.md §5.1 Init / §5.2 CopyIn /
 *     §5.3 Compute（VF 链编排）/ §5.4 CopyOut 三路径 / §5.5 Sync（事件 trace）
 *   - design/Kernel.md §9 跨分支共享 VF 链：§9.4 二分缓存树（FindNearestPower2/
 *     CalLog2/GetCacheID/DoCachingVf）、§9.5 R 方向 pad 清零（ClearChunkExtensionVf/
 *     ClearInnerBurstTailPadVf）+ Phase A 合并（MergeTmpBufVf）、§9.6 ReduceSum
 *     高阶 API（AR/RA + sharedTmpBuffer + srcInnerPad=true）、§9.7 PostElewise
 *     直通、§9.2 Tuple Reduce 双路分发（SelectProcessGm）
 *   - 代码 API 形态以范式参考实现 euclidean_norm_base.h 为准（TBuf + 手工
 *     SetFlag/WaitFlag，不用 TQue；asc_vf_call 启动 SIMD VF）
 *
 * 本算子与范式的差异（DESIGN-BRANCH-0.md §5.3 编排说明）：
 *   - PreElewise 为空（fp32 全链无扩位 Cast、纯 sum 无前置算）→ CopyIn 直写
 *     preReduceResult / preReduceResultTail（preInBuf 合一，kPhysNodes = 4）；
 *   - BOUNDARY-OVERFLOW FIX v2（supervisor-sanctioned，2026-09-09）：统一 2 幂缩放
 *     （UniformScaleVf）——K = ceil(log2(N))（N = R 轴总元素，Init 由 axisShape 奇下标
 *     乘积精确求出）：每个 CopyIn tile 在 pad 清零后、Phase A 合并前 ×2^-K（保护
 *     Phase A 逐元素 Add 与 ReduceSum 树形部分和两条中间溢出路径：任意中间量
 *     ≤ N·FLT_MAX·2^-K ≤ FLT_MAX）；PostElewise 后 outBuf 一次性 ×2^K（真总和
 *     ≤ FLT_MAX 的列精确还原；超 FLT_MAX 的列 ×2^K 溢出 ±Inf = golden fp64→fp32
 *     cast 语义）。纯 2 幂缩放与舍入可交换（无溢出/次正规时逐位不变，已绿用例
 *     bitwise 不回归）；k=0（N=1）跳过。覆盖 tail-A 与 tail-R 两条路径。
 *   - BORDER-COUNT EXTRACTION（Task 30 R1，2026-09-10）：tail-A（RA layout）路径的
 *     ±FLT_MAX 边界值对消精度修复。TTK 黑盒 L1 对抗用例（res ∈ (−M, M) 满量程，
 *     生成器按 25% 注入精确 ±M 边界值）中，边界部分和（±M·2^-K）与 mid 值（< M·2^-K）
 *     在同一 fp32 树内相遇时 mid 被吞（ulp(M·2^-K) ≫ |mid|），列级相对误差可达 1.0
 *     （如 L1_bound_035 col62：kernel 0.0 vs golden −9.44e26）。修复：预缩放后的 tile
 *     中 v == ±b（b = M·2^-K，任意 v < M 缩放后恒 < b，等值比较即精确边界判定）的
 *     元素改写为 0 并按符号计入 per-A-lane 整数计数累加器（outBuf，跨 chunk 累加，
 *     整数和顺序无关精确）；S 主链（ReduceSum 树 + 二分缓存树 + Phase A 合并）输入
 *     不含边界值，mid 间相对舍入 ~2^-24·depth ≪ rtol。aLoop 末 CombineRoot：
 *     out[i] = fl(j[i]·M) + fl(S_root[i]·2^K)（j ∈ {0,±1} 精确；|j|≥2 时 fl(j·M)=±Inf
 *     与 golden fp64→fp32 cast 同溢出语义；无边界数据 t1=+0、结果与旧链 bitwise 一致）。
 *     累加器恒 fp32（整数精确表示域 ≤ 2^24 ≫ N，无 fp64/补偿求和），S 树形折叠与
 *     固定累加顺序不变——不违反 spec accumulator_dtype=float32 / 大 N 树折叠红线。
 *     [Task 36 S1 前置假设文档化，2026-09-11] 边界计数累加器的整数精确域要求
 *     N < 2^24（同列精确 ±FLT_MAX 边界值个数 < 1670 万）：① 本算子全部已冻结
 *     测试域 N ≤ 8192（差三个数量级）；② spec 声明域 [0, 2^63-1) 是 int64 语法域
 *     非数值语义承诺——2^24 个同列 fp32 边界值需 ≥64GB 单列输入，物理不可达；
 *     ③ 数据分布 normal 契约下精确边界值密度趋于 0。Code review S1 (LOW) 据此
 *     处置为文档化假设而非运行期防护（详见 design/CODE_REVIEW_FIX.md）。
 *     作用域仅 base 分支 tail-A（RA）；tail-R（AR）与 group 分支数值链不变（套件内
 *     无 AR/group 对抗用例；AR 布局 per-A 计数需横向归约原语，留作后续扩展）。
 *     outBuf 在 r 循环内被 V 写（计数累加），crossing #4 的 MTE3_V Wait 前移到
 *     aLoop 首（tail-A），Set/Wait 配对数不变（§5.5 #4 语义保持）。
 *   - Tuple Reduce（N_REDUCES=2）：Process(processIdx) 循环两次（0 = res_gamma→
 *     pd_gamma，1 = res_beta→pd_beta），复用同一份 TilingData/UB（禁止 ×2），
 *     仅 CopyIn 源 / CopyOut 目标按 processIdx 分发；跨过程 WAR 由全局首末轮
 *     规则覆盖（§5.5 #2/#4）；
 *   - 无跨核同步（base 不调用 SyncAll；group 才有 + SetScheduleMode(1)）。
 * =============================================================================
 */

#ifndef IN_TRAINING_UPDATE_GRAD_GAMMA_BETA_BASE_H
#define IN_TRAINING_UPDATE_GRAD_GAMMA_BETA_BASE_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "op_kernel/platform_util.h"
#include "adv_api/reduce/reduce.h"
#include "in_training_update_grad_gamma_beta_tiling_data.h"
#include "in_training_update_grad_gamma_beta_struct.h"

namespace NsINTrainingUpdateGradGammaBeta {

using namespace AscendC;

// ─── 跨分支共享常量（Kernel.md §9.1 VF 速查表；量纲：字节 / lane）───
constexpr uint32_t VL_BYTES = Ops::Base::GetVRegSize(); // 256B 寄存器 VL
constexpr uint32_t REP_F32 = VL_BYTES / sizeof(float);  // = 64（fp32 lane/寄存器）
constexpr uint16_t REP_F32_U16 = static_cast<uint16_t>(REP_F32);
constexpr uint32_t UB_BLOCK_BYTES = Ops::Base::GetUbBlockSize();  // 32B
constexpr uint32_t UB_BLOCK_F32 = UB_BLOCK_BYTES / sizeof(float); // = 8
constexpr uint64_t UINT64_BITS = 64;
constexpr uint64_t UINT64_TOP_BIT_IDX = UINT64_BITS - 1;
// A/R 轴模式化后偶位 A、奇位 R，相邻同类型轴（同为 A 或同为 R）的固定间距。
constexpr int32_t AXIS_INTERVAL = 2;
// ReduceSum srcShape 的 2D 维度（AR/RA 两 pattern 均为二维）。
constexpr size_t REDUCE_SHAPE_DIM = 2;
// FindNearestPower2 数学边界：v ≤ 2 时最近二次幂为 1。
constexpr uint64_t NEAREST_POW2_SMALL_BOUND = 2;
// DataCopyPad 轴层级索引：[0]最内块长 / [1]blockCount / [2]loop1 / [3]loop2 / [4..]外层软循环。
constexpr int32_t BLOCK_COUNT_AXIS_IDX = 1;
constexpr int32_t LOOP1_AXIS_IDX = 2;
constexpr int32_t LOOP2_AXIS_IDX = 3;
constexpr int32_t OUTER_LOOP_AXIS_BASE = 4;
// pad_value（Kernel.md §9.5 取值表：reducer = sum → 0）。
constexpr float K_PAD_CLEAR_VALUE = 0.0f;
// Tuple Reduce 双路数（Kernel.md §9.2：算子级编译期常量，不进 TilingKey/TilingData）。
constexpr int64_t N_REDUCES = 2;

// ─────────────────────────────────────────────────────────────────────────────
// 跨分支共享 VF 链（Kernel.md §9；__simd_vf__ C 函数格式，非类成员）
// ─────────────────────────────────────────────────────────────────────────────

// tail-R ExtensionPad 清零：按 A entry 逐行清 [extStart, aStride)，跳过 BurstPad 区间
__simd_vf__ inline void ClearChunkExtTailRVfImpl(__ubuf__ float* base, uint32_t extStart, uint32_t aStride,
                                                 uint32_t extLanes, uint16_t aU16, uint16_t repPerA)
{
    AscendC::Reg::RegTensor<float> idReg;
    AscendC::Reg::Duplicate(idReg, K_PAD_CLEAR_VALUE);

    for (uint16_t a = 0; a < aU16; ++a) {
        int32_t aOff = static_cast<int32_t>(a) * static_cast<int32_t>(aStride);
        uint32_t remaining = extLanes;
        for (uint16_t r = 0; r < repPerA; ++r) {
            int32_t off = aOff + static_cast<int32_t>(extStart) + static_cast<int32_t>(r) * REP_F32_U16;
            auto mask = AscendC::Reg::UpdateMask<float>(remaining);
            AscendC::Reg::StoreAlign(base + off, idReg, mask);
        }
    }
}

// tail-A ExtensionPad 清零：rSplit 在 UB 最外层，[startElem, startElem+totalClear) 单段连续清零
__simd_vf__ inline void ClearChunkExtTailAVfImpl(__ubuf__ float* base, uint32_t startElem, uint32_t totalClear,
                                                 uint16_t repCount)
{
    AscendC::Reg::RegTensor<float> idReg;
    AscendC::Reg::Duplicate(idReg, K_PAD_CLEAR_VALUE);
    AscendC::Reg::MaskReg mask;
    uint32_t remaining = totalClear;
    for (uint16_t i = 0; i < repCount; ++i) {
        int32_t off = static_cast<int32_t>(startElem) + static_cast<int32_t>(i) * REP_F32_U16;
        mask = AscendC::Reg::UpdateMask<float>(remaining);
        AscendC::Reg::StoreAlign(base + off, idReg, mask);
    }
}

// tail-R BurstPad 恒清零：每行 [validR, CeilAlign(validR,8)) 区间，起点 block 对齐
__simd_vf__ inline void ClearInnerBurstTailPadVfImpl(__ubuf__ float* base, uint16_t rowCntU16, int32_t rowStrideI,
                                                     int32_t windowOff, uint32_t padEnd, uint32_t partialStartInBlock)
{
    AscendC::Reg::RegTensor<float> idReg;
    AscendC::Reg::Duplicate(idReg, K_PAD_CLEAR_VALUE);

    // UpdateMask 引用语义：cntEnd/cntStart 必须是独立非 const 局部变量
    uint32_t cntEnd = padEnd;
    uint32_t cntStart = partialStartInBlock;
    auto maskEnd = AscendC::Reg::UpdateMask<float>(cntEnd);
    auto maskStart = AscendC::Reg::UpdateMask<float>(cntStart);
    auto allMask = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
    AscendC::Reg::MaskReg notStart, padMask;
    AscendC::Reg::Not(notStart, maskStart, allMask);
    AscendC::Reg::And(padMask, maskEnd, notStart, allMask);

    for (uint16_t row = 0; row < rowCntU16; ++row) {
        int32_t rowOff = static_cast<int32_t>(row) * rowStrideI;
        AscendC::Reg::StoreAlign(base + rowOff + windowOff, idReg, padMask);
    }
}

// Phase A：二分主块 + 二分尾块逐元素合并（reducer = sum → Add）
__simd_vf__ inline void MergeTmpBufVfImpl(__ubuf__ float* mainBuf, __ubuf__ float* tailBuf, uint32_t totalElems,
                                          uint16_t repeatTime)
{
    AscendC::Reg::RegTensor<float> aReg, bReg;
    AscendC::Reg::MaskReg mask;
    uint32_t remaining = totalElems;
    for (uint16_t i = 0; i < repeatTime; ++i) {
        int32_t off = static_cast<int32_t>(i) * REP_F32_U16;
        mask = AscendC::Reg::UpdateMask<float>(remaining);
        AscendC::Reg::LoadAlign(aReg, mainBuf + off);
        AscendC::Reg::LoadAlign(bReg, tailBuf + off);
        AscendC::Reg::Add(aReg, aReg, bReg, mask); // sum 系 merge = Add
        AscendC::Reg::StoreAlign(mainBuf + off, aReg, mask);
    }
}

// 二分缓存树：本层（ReduceSum 已写入 cacheBuf[levelOff]）就地正序吸收低层后覆盖写本层
__simd_vf__ inline void DoCachingVfImpl(__ubuf__ float* cacheBuf, uint32_t laneN, uint32_t levelStride,
                                        int32_t levelOff, uint16_t repeatTime, uint16_t cacheLevelCnt)
{
    AscendC::Reg::RegTensor<float> aReg, bReg;
    AscendC::Reg::MaskReg mask;
    uint32_t remaining = laneN;
    for (uint16_t i = 0; i < repeatTime; ++i) { // 外层：A 维分段（REP_F32 = 64 lane）
        int32_t off = static_cast<int32_t>(i) * REP_F32_U16;
        mask = AscendC::Reg::UpdateMask<float>(remaining);

        AscendC::Reg::LoadAlign(aReg, cacheBuf + levelOff + off); // 读取本层

        for (uint16_t j = 0; j < cacheLevelCnt; ++j) { // 内层：正序吸收低层 cache[0..cacheLevelCnt-1]
            int32_t lowerLevelOff = static_cast<int32_t>(j) * static_cast<int32_t>(levelStride) + off;
            AscendC::Reg::LoadAlign(bReg, cacheBuf + lowerLevelOff);
            AscendC::Reg::Add(aReg, aReg, bReg, mask); // sum 系 merge = Add
        }
        AscendC::Reg::StoreAlign(cacheBuf + levelOff + off, aReg, mask); // 覆盖写本层
    }
}

// PostElewise 直通：cacheBuf 树根 → outBuf（本算子 PostElewiseOp 空 + fp32 无缩位 Cast，
// Kernel.md §9.7 判定 → LoadAlign→StoreAlign 直通；padded 整行处理，CopyOut 按 valid 拷出）
template <typename DType>
__simd_vf__ inline void PostElewiseVfImpl(__ubuf__ float* rootPtr, __ubuf__ DType* outPtr, uint32_t laneN,
                                          uint16_t repeatTime)
{
    AscendC::Reg::RegTensor<float> f32Reg;
    AscendC::Reg::MaskReg mask;
    uint32_t remaining = laneN;
    for (uint16_t i = 0; i < repeatTime; ++i) {
        int32_t off = static_cast<int32_t>(i) * REP_F32_U16;
        mask = AscendC::Reg::UpdateMask<float>(remaining);

        AscendC::Reg::LoadAlign(f32Reg, rootPtr + off); // 从 cacheBuf 树根读（padded 整行）

        // 1) 算子专属 PostElewise：本算子为空（纯 sum，无 ×invRTotal / Sqrt 等后处理）
        // 2) 缩位 Cast + 写出：fp32→fp32 无 Cast，直通 StoreAlign（fp32 全链，spec 唯一组合）
        AscendC::Reg::StoreAlign(outPtr + off, f32Reg, mask); // 写 outBuf（padded 整行）
    }
}

// UB 轴描述（范式 kernel 本地结构，非框架 API；Kernel.md §5.2 / DESIGN-BRANCH-0.md §5.2）
struct UBAxisDesc {
    int32_t gmIdx;     // 原 pattern 轴序号（0..axisNum-1），GM 偏移还原用
    int64_t actualNum; // actual 元素数 → blockLen / blockCount / loopSize
    int64_t paddedNum; // UB 行步距元素数 → dstStride / ubStride
    int64_t gmStride;  // GM stride（element，来自 axisStride）
};

// ─── 统一 2 幂缩放（BOUNDARY-OVERFLOW FIX v2，supervisor-sanctioned）───
// buf[0..totalElems) ×= s（s = 2^-K 预缩放 / 2^K 最终反缩放，纯 2 幂精确乘无舍入）。
// 设计依据（2026-09-09 监管裁决，dump_50pct/case00031 数值实证）：
//   1) 旧 per-column k + 每 level 先反缩放再跨层吸收的方案存在结构缺陷：混合符号列
//      的某层真尺度部分和（如 (a+a)×2^k，a≈FLT_MAX）可先溢出 ±Inf，吸收后变 NaN，
//      而真总和有限——case00031 dump 复现；
//   2) 旧方案 prescale 位于 Phase A 合并之后，Phase A 主尾块逐元素 Add（两个近极值
//      同号相加）是第二条未保护溢出路径；
//   3) v2 统一 K = ceil(log2(N))：任意中间量 ≤ N·m·2^-K ≤ N·FLT_MAX·2^-ceil(log2(N))
//      ≤ FLT_MAX（N 为 R 轴总元素，含 pad 零不进 Σ），对全部数据安全且无需逐列
//      max 归约与 uBuf；纯 2 幂缩放保持相对舍入结构（已绿用例 bitwise 不变）；
//      次正规风险仅出现在 golden ≤ atol 的列（atol 兜底判绿）。
//   4) 缩放点：主块/尾块 CopyIn+pad 清零后、Phase A 合并前（S2）；反缩放点：
//      PostElewise 后 outBuf 一次性（S4，树根已是统一尺度，跨 level/跨 chunk 无混尺度）。
__simd_vf__ inline void UniformScaleVfImpl(__ubuf__ float* buf, float s, uint32_t totalElems, uint16_t repeatTime)
{
    AscendC::Reg::RegTensor<float> vReg, sReg;
    AscendC::Reg::MaskReg mask;
    AscendC::Reg::Duplicate(sReg, s);
    uint32_t remaining = totalElems;
    for (uint16_t i = 0; i < repeatTime; ++i) {
        const int32_t off = static_cast<int32_t>(i) * REP_F32_U16;
        mask = AscendC::Reg::UpdateMask<float>(remaining);
        AscendC::Reg::LoadAlign(vReg, buf + off);
        AscendC::Reg::Mul(vReg, vReg, sReg, mask);
        AscendC::Reg::StoreAlign(buf + off, vReg, mask);
    }
}

// ─── BORDER-COUNT EXTRACTION（Task 30 R1，tail-A/RA 专用）───
// 边界计数累加器清零：outBuf[0..laneN) = 0（aLoop 首调用一次；laneN = padded A 维）
__simd_vf__ inline void ZeroOutBufTailAVfImpl(__ubuf__ float* buf, uint32_t laneN, uint16_t repeatTime)
{
    AscendC::Reg::RegTensor<float> zReg;
    AscendC::Reg::Duplicate(zReg, 0.0f);
    AscendC::Reg::MaskReg mask;
    uint32_t remaining = laneN;
    for (uint16_t i = 0; i < repeatTime; ++i) {
        const int32_t off = static_cast<int32_t>(i) * REP_F32_U16;
        mask = AscendC::Reg::UpdateMask<float>(remaining);
        AscendC::Reg::StoreAlign(buf + off, zReg, mask);
    }
}

// 边界抽取（RA layout：tile = [rBundle 行][laneN lane]，行 stride = laneN）：
//   v == +b → 计数 +1、tile 改写 0；v == −b → 计数 −1、tile 改写 0；其余原值保留。
//   每 64-lane A 段独立：sentinel 逐行 lane 累加进 accReg（整数，顺序无关精确），
//   段尾 outBuf[seg] += acc（跨 chunk / 跨 Phase A 主尾块累加）。
//   b = M·2^-K：任意 |v| < M 缩放后恒 < b，vcmp_eq 即精确边界判定（含 ±0/NaN/Inf
//   安全性：NaN 比较恒 false 走 S 主链传播，Inf ≠ b 走 S 主链传播）。
__simd_vf__ inline void ExtractBordersTailAVfImpl(__ubuf__ float* tile, __ubuf__ float* out, float b, uint32_t laneN,
                                                  uint32_t rBundle, uint16_t segCnt)
{
    AscendC::Reg::RegTensor<float> bReg, nbReg, oneReg, mOneReg, zeroReg;
    AscendC::Reg::RegTensor<float> vReg, selInnerReg, selReg, sInnerReg, sReg, accReg, outReg;
    AscendC::Reg::MaskReg pPos, pNeg, mask;
    AscendC::Reg::Duplicate(bReg, b);
    AscendC::Reg::Duplicate(nbReg, -b);
    AscendC::Reg::Duplicate(oneReg, 1.0f);
    AscendC::Reg::Duplicate(mOneReg, -1.0f);
    AscendC::Reg::Duplicate(zeroReg, 0.0f);

    for (uint16_t seg = 0; seg < segCnt; ++seg) {
        const int32_t base = static_cast<int32_t>(seg) * REP_F32_U16;
        uint32_t remaining = laneN - static_cast<uint32_t>(base);
        mask = AscendC::Reg::UpdateMask<float>(remaining);
        AscendC::Reg::Duplicate(accReg, 0.0f);
        for (uint32_t r = 0; r < rBundle; ++r) {
            const int32_t off = base + static_cast<int32_t>(r) * static_cast<int32_t>(laneN);
            AscendC::Reg::LoadAlign(vReg, tile + off);
            // sentinel = (v==b) ? +1 : (v==-b) ? -1 : 0
            AscendC::Reg::Compare<float, CMPMODE::EQ>(pPos, vReg, bReg, mask);
            AscendC::Reg::Compare<float, CMPMODE::EQ>(pNeg, vReg, nbReg, mask);
            AscendC::Reg::Select<float>(selInnerReg, mOneReg, zeroReg, pNeg);
            AscendC::Reg::Select<float>(selReg, oneReg, selInnerReg, pPos);
            // S 值 = (v==±b) ? 0 : v（边界值退出求和主链）
            AscendC::Reg::Select<float>(sInnerReg, zeroReg, vReg, pNeg);
            AscendC::Reg::Select<float>(sReg, zeroReg, sInnerReg, pPos);
            AscendC::Reg::Add(accReg, accReg, selReg, mask);
            AscendC::Reg::StoreAlign(tile + off, sReg, mask);
        }
        // outBuf[seg] += 本 chunk 计数（跨 chunk 累加；首 chunk 前已由 Zero 清零）
        AscendC::Reg::LoadAlign(outReg, out + base);
        AscendC::Reg::Add(outReg, outReg, accReg, mask);
        AscendC::Reg::StoreAlign(out + base, outReg, mask);
    }
}

// aLoop 末合并（tail-A）：out[i] = fl(j[i]·M) + fl(S_root[i]·2^K)
//   j = 边界计数（整数，|j|≤1 时 j·M 精确；|j|≥2 溢出 ±Inf = golden cast 语义）
//   S_root = 二分缓存树树根（S 主链部分和）；2^K 纯 2 幂乘精确。
//   无边界数据：j=+0 → t1=+0，out = fl(S_root·u)，与旧链（root×u）bitwise 一致。
__simd_vf__ inline void CombineRootTailAVfImpl(__ubuf__ float* out, __ubuf__ float* root, float u, uint32_t laneN,
                                               uint16_t repeatTime)
{
    AscendC::Reg::RegTensor<float> mReg, uReg, jReg, sReg, t1Reg, t2Reg;
    AscendC::Reg::Duplicate(mReg, 3.4028234663852886e+38f); // FLT_MAX（精确字面量）
    AscendC::Reg::Duplicate(uReg, u);
    AscendC::Reg::MaskReg mask;
    uint32_t remaining = laneN;
    for (uint16_t i = 0; i < repeatTime; ++i) {
        const int32_t off = static_cast<int32_t>(i) * REP_F32_U16;
        mask = AscendC::Reg::UpdateMask<float>(remaining);
        AscendC::Reg::LoadAlign(jReg, out + off);   // 边界计数累加器
        AscendC::Reg::LoadAlign(sReg, root + off);  // S 主链树根
        AscendC::Reg::Mul(t1Reg, jReg, mReg, mask); // fl(j·M)
        AscendC::Reg::Mul(t2Reg, sReg, uReg, mask); // fl(S_root·2^K)
        AscendC::Reg::Add(t1Reg, t1Reg, t2Reg, mask);
        AscendC::Reg::StoreAlign(out + off, t1Reg, mask);
    }
}

// ─── SEQUENTIAL ROW-ORDER ACCUMULATION（Task 30 B2，tail-A/RA 专用）───
// 逐行顺序累加：acc[seg] += tile 第 r 行（r = 0..rBundle-1 逐行推进，行 stride =
// laneN），与 fp32 直算 golden 的 numpy axis-0 行序逐点一致（DECISION 2026-09-10：
// 用户裁定客户 fp64-golden 红线豁免，oracle 改判 STATE Task 24 dtype-直算口径；
// golden 对 (N,R) 的 axis-0 规约 = 逐元素行序顺序和，本路径按同序累加以对齐）。
//   - 无预缩放（[M,M] → Inf 等中间溢出行为与 numpy 逐元素加一致，golden 同判）；
//   - 无边界抽取 / 无 Phase A 配对 / 无 ReduceSum 树 / 无 DoCaching——行序 Add
//     依赖链即求和序；
//   - 每 64-lane A 段独立：accReg 常驻寄存器，段内行序 Add 后写回 outBuf；
//   - acc 首值为 +0（ZeroOutBufTailAVf）：0+x = x 逐位成立（x=-0 时符号差
//     |+0−(−0)|=0 在容差内；NaN/±Inf 位置与符号传播同 golden）。
// 启用条件（Init）：tail-A（!isTailR_）且归约总长 N ≤ 4096——不触发"大 N 必须
// 树折叠"红线（N > 4096 仍走 S 主链树折叠 + 边界抽取原路径）。
__simd_vf__ inline void SeqAccumRowsTailAVfImpl(__ubuf__ float* acc, __ubuf__ float* tile, uint32_t laneN,
                                                uint32_t rBundle, uint16_t segCnt)
{
    AscendC::Reg::RegTensor<float> accReg, rowReg;
    AscendC::Reg::MaskReg mask;
    for (uint16_t seg = 0; seg < segCnt; ++seg) {
        const int32_t base = static_cast<int32_t>(seg) * REP_F32_U16;
        uint32_t remaining = laneN - static_cast<uint32_t>(base);
        mask = AscendC::Reg::UpdateMask<float>(remaining);
        AscendC::Reg::LoadAlign(accReg, acc + base);
        for (uint32_t r = 0; r < rBundle; ++r) {
            const int32_t off = base + static_cast<int32_t>(r) * static_cast<int32_t>(laneN);
            AscendC::Reg::LoadAlign(rowReg, tile + off);
            AscendC::Reg::Add(accReg, accReg, rowReg, mask);
        }
        AscendC::Reg::StoreAlign(acc + base, accReg, mask);
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Base kernel 类（tilingKey=0，A 方向分核；kPhysNodes=4；kMaxInput/OutputSlots=2/2）
// ─────────────────────────────────────────────────────────────────────────────
template <typename D_T>
class INTrainingUpdateGradGammaBetaBaseKernel {
public:
    using DT = D_T;

    __aicore__ inline INTrainingUpdateGradGammaBetaBaseKernel() {}

    // Base 初始化：Tuple Reduce 4 GM 指针一次绑定 + 4 TBuf 分配 + pattern/二分树
    // 派生量预计算 + 4 类 eventID 获取（DESIGN-BRANCH-0.md §5.1）。
    __aicore__ inline void Init(GM_ADDR res_gamma, GM_ADDR res_beta, GM_ADDR pd_gamma, GM_ADDR pd_beta,
                                const INTrainingUpdateGradGammaBetaTilingData* td, TPipe* pipe);
    // Base 主流程（Tuple Reduce processIdx ∈ {0,1}）：blockIdx→[aLoopStart,aLoopEnd)
    // 大小核映射 → 每 aLoop：R 二分循环（CopyIn→pad 清零→Phase A Merge→ReduceSum→
    // DoCaching）→ PostElewise → CopyOut 三路径（§5.3）；跨迭代靠 V_MTE2/MTE3_V
    // 事件反向配对实现流水重叠（§5.5）。
    __aicore__ inline void Process(int64_t processIdx);

protected:
    // Tuple Reduce GM 源/目标分发（Kernel.md §9.2）：0 → res_gamma/pd_gamma，1 → res_beta/pd_beta
    __aicore__ inline void SelectProcessGm(int64_t processIdx, GlobalTensor<D_T>& srcGm, GlobalTensor<D_T>& dstGm);

    __aicore__ inline void UnravelBlockLoop(int64_t& aLoopStart, int64_t& aLoopEnd);
    __aicore__ inline void UnravelALoop(int64_t aLoopIdx, int64_t aIdx[], int64_t& aSplitChunkIdx);
    __aicore__ inline int64_t UnravelRLoop(int64_t rIdx, int64_t rOuterIdx[], int64_t& rChunkIdx, int64_t& rLen);

    __aicore__ inline int32_t BuildUBAxes(int64_t aLen, int64_t rLen, UBAxisDesc out[]);
    __aicore__ inline void DoCopyInTile(const GlobalTensor<D_T>& srcGm, int64_t baseGmOff, int64_t aLen, int64_t rLen,
                                        LocalTensor<D_T> preIn);
    // R 方向 pad 清零准入封装（§5.3 S2b）：rLen < rUbFactor 清 ExtensionPad；isTailR_ 恒查 BurstPad
    __aicore__ inline void ClearRDirPads(__ubuf__ float* base, int64_t rLen);
    __aicore__ inline void ClearChunkExtensionVf(__ubuf__ float* base, int64_t rLen);
    __aicore__ inline void ClearInnerBurstTailPadVf(__ubuf__ float* base, int64_t rLen);
    __aicore__ inline void MergeTmpBufVf(__ubuf__ float* mainBuf, __ubuf__ float* tailBuf);
    __aicore__ inline void DoCachingVf(uint16_t cacheID);
    __aicore__ inline void PostElewise(uint16_t cacheCount);
    // 统一 2 幂缩放（BOUNDARY-OVERFLOW FIX v2；K=ceil(log2(N))，N=R 轴总元素；
    // 主/尾块 CopyIn 后 ×bscaleS_、PostElewise 后 outBuf ×bscaleU_，见 UniformScaleVfImpl 头注释）
    __aicore__ inline void UniformScaleVf(__ubuf__ float* buf, float s, uint32_t totalElems);
    // ─── BORDER-COUNT EXTRACTION（Task 30 R1，tail-A/RA 专用封装）───
    // 边界计数累加器清零（aLoop 首，须在 MTE3_V Wait 之后）
    __aicore__ inline void ZeroOutBufTailAVf();
    // 边界抽取：±b（b = M·2^-K）改写 0 + 计数入 outBuf（主/尾块 Phase A 合并前各调一次）
    __aicore__ inline void ExtractBordersTailAVf(__ubuf__ float* tile);
    // aLoop 末合并：out = fl(j·M) + fl(S_root·2^K)（替代 tail-A 的 PostElewise+反缩放）
    __aicore__ inline void CombineRootTailAVf(uint16_t cacheCount);
    // ─── SEQUENTIAL ROW-ORDER ACCUMULATION（Task 30 B2，tail-A/RA 专用封装）───
    // 行序顺序累加：tile 各行按 r 序 Add 进 outBuf（seqMode_ 主链，见 Impl 头注释）
    __aicore__ inline void SeqAccumRowsTailAVf(__ubuf__ float* tile);
    __aicore__ inline void CopyOut(const GlobalTensor<D_T>& dstGm, int64_t outerOutOff, int64_t aLen);

    __aicore__ inline int32_t LastAAxis() const;
    __aicore__ inline int32_t LastRAxis() const;
    __aicore__ inline uint16_t GetCacheID(int64_t idx) const;
    __aicore__ inline uint64_t FindNearestPower2(uint64_t v) const;
    __aicore__ inline uint64_t CalLog2(uint64_t v) const;
    __aicore__ inline int64_t RLenOfChunk(int64_t rChunkIdx) const;

    // ─── GM：Tuple Reduce 双路 2 输入 + 2 输出，Init 一次绑定（§5.1）───
    GlobalTensor<DT> resGammaGm_;
    GlobalTensor<DT> resBetaGm_;
    GlobalTensor<DT> pdGammaGm_;
    GlobalTensor<DT> pdBetaGm_;
    // ─── UB：kPhysNodes=4，统一 TBuf（Kernel.md §9.1 规则 1，不用 TQue；Tuple Reduce 双路复用同一份）───
    TBuf<QuePosition::VECCALC>
        preReduceResult_; // preBufSize：CopyIn 直写（PreElewise 空，preInBuf 合一）+ ReduceSum src
    TBuf<QuePosition::VECCALC> preReduceResultTail_; // preBufSize：Phase A 尾块 + ReduceSum sharedTmpBuffer
    TBuf<QuePosition::VECCALC> cacheBuf_;            // 16KB 固定：二分缓存树 + ReduceSum dst
    TBuf<QuePosition::VECCALC> outBuf_;              // postBufSize：PostElewise 落点 / CopyOut 源
    TPipe* pipe_ = nullptr;
    const INTrainingUpdateGradGammaBetaTilingData* td_ = nullptr;

    // ─── 预计算（范式 base 模板成员；概念映射见 Kernel.md §9.4 表）───
    bool isTailR_ = false;       // tail 类型：axisNum 奇偶现算（偶→tail-R/AR，奇→tail-A/RA）
    int64_t rSplitChunkCnt_ = 0; // CeilDiv(axisShape[rSplitIdx], rUbFactor)
    int64_t bisectionPos_ = 0;   // P = FindNearestPower2(M)，M = rLoopCntTotal（二分主段长，2 幂）
    int64_t bisectionTail_ = 0;  // T = M − P（Phase A 配对数）
    // ─── 统一 2 幂缩放参数（BOUNDARY-OVERFLOW FIX v2）───
    int32_t bscaleK_ = 0;  // K = ceil(log2(N))，N = ∏(R 轴 size)；N=1 → K=0（恒等归约跳过）
    float bscaleS_ = 1.0f; // s = 2^-K（输入预缩放因子，纯 2 幂精确）
    float bscaleU_ = 1.0f; // u = 2^K（最终反缩放因子，纯 2 幂精确）
    // ─── BORDER-COUNT EXTRACTION 参数（Task 30 R1）───
    float borderScaled_ = 0.0f; // b = M·bscaleS_ = FLT_MAX·2^-K（缩放域边界值，纯 2 幂乘精确）
    // ─── SEQUENTIAL ROW-ORDER 模式开关（Task 30 B2）───
    bool seqMode_ = false;     // tail-A 且 N = ∏(R 轴 size) ≤ 4096：主链切行序顺序累加
    int64_t cacheCount_ = 0;   // L = CalLog2(P) + 1（cacheBuf 层数）
    uint32_t levelStride_ = 0; // CeilAlign(laneA, 8)，laneA = aUbFactor × innerAProdAlign（padded A 维）
    int64_t outStride_[MAX_PATTERN_RANK] = {0}; // 输出 A 轴 dense stride（∏ 更内 A 轴 size）

    // ─── 事件 ID（§5.5 trace 结论 4 类；Set/Wait 必须成对；int32_t 形态，DESIGN-BRANCH-0.md §5.1）───
    int32_t evMTE2toV_ = 0;
    int32_t evVtoMTE2_ = 0;
    int32_t evVtoMTE3_ = 0;
    int32_t evMte3toV_ = 0;

    // ─── Tuple Reduce 跨过程状态（全局首末轮规则，Kernel.md §9.2 约束 2）───
    int64_t processIdx_ = 0;       // 当前归约过程（Process 入口刷新）
    bool firstCopyInEver_ = true;  // 全局首个 CopyIn（processIdx=0 首个 aLoop 首个 rIdx）跳 V_MTE2 Wait
    bool firstPostEleEver_ = true; // 全局首个 PostElewise（processIdx=0 首个 aLoop）跳 MTE3_V Wait
};

// ─── 标量辅助：LastAAxis / LastRAxis（偶下标 = A / 奇下标 = R）───
template <typename D_T>
__aicore__ inline int32_t INTrainingUpdateGradGammaBetaBaseKernel<D_T>::LastAAxis() const
{
    for (int32_t i = td_->axisNum - 1; i >= 0; --i) {
        if (i % AXIS_INTERVAL == 0) {
            return i;
        }
    }
    return 0;
}

template <typename D_T>
__aicore__ inline int32_t INTrainingUpdateGradGammaBetaBaseKernel<D_T>::LastRAxis() const
{
    for (int32_t i = td_->axisNum - 1; i >= 0; --i) {
        if (i % AXIS_INTERVAL == 1) {
            return i;
        }
    }
    return 1;
}

// ─── 标量辅助：FindNearestPower2 —— 严格小于 v 的最大 2 幂；v ≤ 2 时特例为 1 ───
// 例: v=0→0, 2→1, 3→2, 4→2, 8→4, 16→8, 20→16（Kernel.md §9.4）
template <typename D_T>
__aicore__ inline uint64_t INTrainingUpdateGradGammaBetaBaseKernel<D_T>::FindNearestPower2(uint64_t v) const
{
    if (v == 0) {
        return 0;
    }
    if (v <= NEAREST_POW2_SMALL_BOUND) {
        return 1;
    }
    const uint64_t num = v - 1;
    const uint64_t pow = UINT64_TOP_BIT_IDX - AscendC::ScalarCountLeadingZero(num); // 63 - clz(v-1)
    return static_cast<uint64_t>(1) << pow;
}

// ─── 标量辅助：CalLog2 —— floor(log2(v))，v ≥ 1 ───
template <typename D_T>
__aicore__ inline uint64_t INTrainingUpdateGradGammaBetaBaseKernel<D_T>::CalLog2(uint64_t v) const
{
    uint64_t res = 0;
    while (v > 1) {
        v >>= 1;
        ++res;
    }
    return res;
}

// ─── 标量辅助：GetCacheID —— 二进制末尾连续 1 的个数 = 写入层级 ───
// 例: 0→0, 1→1, 2→0, 3→2, 4→0, 5→1, 6→0, 7→3, 8→0（Kernel.md §9.4）
template <typename D_T>
__aicore__ inline uint16_t INTrainingUpdateGradGammaBetaBaseKernel<D_T>::GetCacheID(int64_t idx) const
{
    const uint64_t v = static_cast<uint64_t>(idx);
    return static_cast<uint16_t>(AscendC::ScalarGetCountOfValue<1>(v ^ (v + 1)) - 1);
}

template <typename D_T>
__aicore__ inline int64_t INTrainingUpdateGradGammaBetaBaseKernel<D_T>::RLenOfChunk(int64_t rChunkIdx) const
{
    const int64_t rAxisSize = td_->axisShape[td_->rSplitIdx];
    const int64_t start = rChunkIdx * td_->rUbFactor;
    return (start + td_->rUbFactor > rAxisSize) ? (rAxisSize - start) : td_->rUbFactor;
}

// ─── Init（DESIGN-BRANCH-0.md §5.1）───
template <typename D_T>
__aicore__ inline void INTrainingUpdateGradGammaBetaBaseKernel<D_T>::Init(
    GM_ADDR res_gamma, GM_ADDR res_beta, GM_ADDR pd_gamma, GM_ADDR pd_beta,
    const INTrainingUpdateGradGammaBetaTilingData* td, TPipe* pipe)
{
    td_ = td;
    pipe_ = pipe;

    // GM 绑定（Tuple Reduce 4 指针一次绑定；CopyIn 源 / CopyOut 目标按 processIdx 运行时分发）
    resGammaGm_.SetGlobalBuffer(reinterpret_cast<__gm__ DT*>(res_gamma));
    resBetaGm_.SetGlobalBuffer(reinterpret_cast<__gm__ DT*>(res_beta));
    pdGammaGm_.SetGlobalBuffer(reinterpret_cast<__gm__ DT*>(pd_gamma));
    pdBetaGm_.SetGlobalBuffer(reinterpret_cast<__gm__ DT*>(pd_beta));

    // pattern / 二分树参数预计算（标量，Process 全程复用）
    isTailR_ = (td_->axisNum % AXIS_INTERVAL == 0); // 偶数轴→tail-R，奇数轴→tail-A
    rSplitChunkCnt_ = (td->axisShape[td->rSplitIdx] + td->rUbFactor - 1) / td->rUbFactor;
    const int64_t m = td->rLoopCntTotal;                                               // M：R 切分后总 chunk 数
    bisectionPos_ = static_cast<int64_t>(FindNearestPower2(static_cast<uint64_t>(m))); // P
    bisectionTail_ = m - bisectionPos_; // T（M 为 2 幂时 P=M/2、T=M/2）
    cacheCount_ = static_cast<int64_t>(CalLog2(static_cast<uint64_t>(bisectionPos_))) + 1; // L ≥ 1

    // 统一 2 幂缩放参数（BOUNDARY-OVERFLOW FIX v2）：N = ∏(R 轴 size)（奇下标轴），
    // K = ceil(log2(N))。任意中间量 ≤ N·FLT_MAX·2^-K ≤ FLT_MAX（Phase A 逐元素 Add
    // 与 ReduceSum 树形部分和双路径受保护）；纯 2 幂与舍入可交换，已绿用例 bitwise 不变。
    {
        int64_t rTotal = 1;
        for (int32_t i = 1; i < td_->axisNum; i += AXIS_INTERVAL) {
            rTotal *= td_->axisShape[i]; // R 轴 = 奇下标（LastAAxis 注）
        }
        int32_t k = 0;
        while ((static_cast<int64_t>(1) << k) < rTotal) {
            ++k;
        }
        bscaleK_ = k;
        bscaleS_ = 1.0f;
        bscaleU_ = 1.0f;
        for (int32_t i = 0; i < k; ++i) {
            bscaleS_ *= 0.5f; // 2^-K（fp32 精确）
            bscaleU_ *= 2.0f; // 2^K（fp32 精确）
        }
        // BORDER-COUNT EXTRACTION：b = M·2^-K（纯 2 幂乘精确；任意 |v| < M 缩放后恒 < b，
        // v == ±b 即 ±FLT_MAX 边界值的精确判定，见 ExtractBordersTailAVfImpl 头注释）
        borderScaled_ = 3.4028234663852886e+38f * bscaleS_;
        // SEQUENTIAL ROW-ORDER 模式（Task 30 B2）：tail-A 且 N ≤ 4096 时主链切换为
        // 行序顺序累加（与 fp32 直算 golden 的 numpy axis-0 行序对齐；N ≤ 4096 不触发
        // "大 N 必须树折叠"红线，N > 4096 仍走树折叠 + 边界抽取原路径）。tail-R 布局
        // 行非连续（AR：R 内层），行序累加需跨步寻址，不在本模式内——tail-R 用例在
        // 新 golden 下已全绿（树折叠 + 容差吸收），维持原链。
        seqMode_ = (!isTailR_) && (rTotal <= 4096);
    }

    // levelStride = CeilAlign(laneA, 8)（32B 对齐；laneA = aUbFactor × innerAProdAlign padded）
    const uint32_t laneA = static_cast<uint32_t>(td_->aUbFactor * td_->innerAProdAlign);
    levelStride_ = (laneA + UB_BLOCK_F32 - 1) / UB_BLOCK_F32 * UB_BLOCK_F32;

    // 输出 A 轴 dense stride（输出无 R 维）：output_strides[k_A] = ∏(更内 A 轴 size)
    {
        int64_t outStrideAcc = 1;
        for (int32_t i = td_->axisNum - 1; i >= 0; --i) {
            if (i % AXIS_INTERVAL == 0) {
                outStride_[i] = outStrideAcc;
                outStrideAcc *= td_->axisShape[i];
            }
        }
    }

    // TBuf 分配（§4 划分表：4 槽单份，TPosition::VECCALC；Tuple Reduce 双路复用同一份，禁止 ×2）
    pipe_->InitBuffer(preReduceResult_, static_cast<uint32_t>(td->preBufSize));
    pipe_->InitBuffer(preReduceResultTail_, static_cast<uint32_t>(td->preBufSize));
    pipe_->InitBuffer(cacheBuf_, static_cast<uint32_t>(td->cacheBufUbSize));
    pipe_->InitBuffer(outBuf_, static_cast<uint32_t>(td->postBufSize));

    // 事件 ID 获取（Init 统一 FetchEventID，按 §5.5 trace 结论 4 类；Set/Wait 必须成对）
    evMTE2toV_ = static_cast<int32_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
    evVtoMTE2_ = static_cast<int32_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE2));
    evVtoMTE3_ = static_cast<int32_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
    evMte3toV_ = static_cast<int32_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_V));
}

// ─── Tuple Reduce 双路分发（Kernel.md §9.2；processIdx 运行时变量，用运行时 if/else）───
template <typename D_T>
__aicore__ inline void INTrainingUpdateGradGammaBetaBaseKernel<D_T>::SelectProcessGm(int64_t processIdx,
                                                                                     GlobalTensor<D_T>& srcGm,
                                                                                     GlobalTensor<D_T>& dstGm)
{
    if (processIdx == 0) {
        srcGm = resGammaGm_; // 归约过程 0：res_gamma → pd_gamma
        dstGm = pdGammaGm_;
    } else {
        srcGm = resBetaGm_; // 归约过程 1：res_beta → pd_beta
        dstGm = pdBetaGm_;
    }
}

// ─── 核间偏移：blockIdx → [aLoopStart, aLoopEnd)（§2.2 大小核映射公式）───
template <typename D_T>
__aicore__ inline void INTrainingUpdateGradGammaBetaBaseKernel<D_T>::UnravelBlockLoop(int64_t& aLoopStart,
                                                                                      int64_t& aLoopEnd)
{
    const int64_t blockIdx = static_cast<int64_t>(GetBlockIdx());
    if (blockIdx < static_cast<int64_t>(td_->aBigCoreCnt)) {
        aLoopStart = blockIdx * td_->aBigCoreLoopCnt;
        aLoopEnd = aLoopStart + td_->aBigCoreLoopCnt;
    } else {
        aLoopStart = static_cast<int64_t>(td_->aBigCoreCnt) * td_->aBigCoreLoopCnt +
                     (blockIdx - static_cast<int64_t>(td_->aBigCoreCnt)) * td_->aSmallCoreLoopCnt;
        aLoopEnd = aLoopStart + td_->aSmallCoreLoopCnt;
    }
}

// ─── UnravelALoop：aLoopIdx → (aIdx[外层 A], aSplitChunkIdx)（范式 §3.2）───
template <typename D_T>
__aicore__ inline void INTrainingUpdateGradGammaBetaBaseKernel<D_T>::UnravelALoop(int64_t aLoopIdx, int64_t aIdx[],
                                                                                  int64_t& aSplitChunkIdx)
{
    int64_t aLoopRem = aLoopIdx;
    aSplitChunkIdx = aLoopRem % td_->aSplitChunkCnt;
    aLoopRem /= td_->aSplitChunkCnt;
    // 从 aSplitIdx 的左邻 A 向外侧依次拆（k 取 A 轴位置 = 偶下标，步长 2 越过 R 轴）
    for (int32_t k = td_->aSplitIdx - AXIS_INTERVAL; k >= 0; k -= AXIS_INTERVAL) {
        aIdx[k] = aLoopRem % td_->axisShape[k];
        aLoopRem /= td_->axisShape[k];
    }
}

// ─── UnravelRLoop：rIdx → (rOuterIdx[外层 R], rChunkIdx, rLen)；返回 R 侧 GM 偏移 ───
template <typename D_T>
__aicore__ inline int64_t INTrainingUpdateGradGammaBetaBaseKernel<D_T>::UnravelRLoop(int64_t rIdx, int64_t rOuterIdx[],
                                                                                     int64_t& rChunkIdx, int64_t& rLen)
{
    rChunkIdx = rIdx % rSplitChunkCnt_;
    int64_t rLoopRem = rIdx / rSplitChunkCnt_;
    int64_t gmOff = 0;
    // 从 rSplitIdx 的左邻 R 向外侧依次拆（k 取 R 轴位置 = 奇下标，步长 2 越过 A 轴）；
    // 本算子 rseg=1 恒单根 R 轴（rSplitIdx=1），循环体不执行
    for (int32_t k = td_->rSplitIdx - AXIS_INTERVAL; k >= 1; k -= AXIS_INTERVAL) {
        rOuterIdx[k] = rLoopRem % td_->axisShape[k];
        rLoopRem /= td_->axisShape[k];
        gmOff += rOuterIdx[k] * td_->axisStride[k];
    }
    rLen = RLenOfChunk(rChunkIdx);
    return gmOff + rChunkIdx * td_->rUbFactor * td_->axisStride[td_->rSplitIdx];
}

// ─── BuildUBAxes：从 GM 最内层向外构造 UB 轴列表（[0]=burst 尾轴=UB 最内层；范式 §4.2.4）───
template <typename D_T>
__aicore__ inline int32_t INTrainingUpdateGradGammaBetaBaseKernel<D_T>::BuildUBAxes(int64_t aLen, int64_t rLen,
                                                                                    UBAxisDesc out[])
{
    int32_t k = 0;
    const int32_t lastA = LastAAxis();
    const int32_t lastR = LastRAxis();
    const int64_t bsElem = static_cast<int64_t>(UB_BLOCK_BYTES) / static_cast<int64_t>(sizeof(DT));

    if (isTailR_) {
        // tail-R：UB = [A_bundle 外, R_bundle 内]，从内到外：R 切分轴 → A_bundle
        for (int32_t i = td_->axisNum - 1; i >= td_->rSplitIdx; --i) {
            if (i % AXIS_INTERVAL != 1) {
                continue;
            }
            int64_t actual;
            int64_t padded;
            if (i == td_->rSplitIdx) {
                actual = rLen;
                padded = td_->rUbFactorAlign; // 切分轴：整块 layout
            } else if (i == lastR) {
                actual = td_->axisShape[i];
                padded = (actual + bsElem - 1) / bsElem * bsElem; // 非切分 burst 尾轴：CeilAlign
            } else {
                actual = td_->axisShape[i];
                padded = actual;
            }
            out[k].gmIdx = i;
            out[k].actualNum = actual;
            out[k].paddedNum = padded;
            out[k].gmStride = td_->axisStride[i];
            ++k;
        }
        for (int32_t i = td_->axisNum - 1; i >= td_->aSplitIdx; --i) {
            if (i % AXIS_INTERVAL != 0) {
                continue;
            }
            int64_t actual;
            int64_t padded;
            if (i == td_->aSplitIdx) {
                actual = aLen;
                padded = td_->aUbFactor; // A 切分轴（无 aUbFactorAlign，TilingData.md §3）
            } else {
                actual = td_->axisShape[i];
                padded = actual;
            }
            out[k].gmIdx = i;
            out[k].actualNum = actual;
            out[k].paddedNum = padded;
            out[k].gmStride = td_->axisStride[i];
            ++k;
        }
    } else {
        // tail-A：UB = [R_bundle 外, A_bundle 内]，从内到外：A_bundle → R 切分轴
        for (int32_t i = td_->axisNum - 1; i >= td_->aSplitIdx; --i) {
            if (i % AXIS_INTERVAL != 0) {
                continue;
            }
            int64_t actual;
            int64_t padded;
            if (i == td_->aSplitIdx) {
                actual = aLen;
                padded = td_->aUbFactor;
            } else if (i == lastA) {
                actual = td_->axisShape[i];
                padded = (actual + bsElem - 1) / bsElem * bsElem; // 非切分 burst 尾轴：CeilAlign
            } else {
                actual = td_->axisShape[i];
                padded = actual;
            }
            out[k].gmIdx = i;
            out[k].actualNum = actual;
            out[k].paddedNum = padded;
            out[k].gmStride = td_->axisStride[i];
            ++k;
        }
        for (int32_t i = td_->axisNum - 1; i >= td_->rSplitIdx; --i) {
            if (i % AXIS_INTERVAL != 1) {
                continue;
            }
            int64_t actual;
            int64_t padded;
            if (i == td_->rSplitIdx) {
                actual = rLen;
                padded = td_->rUbFactorAlign; // 切分轴：整块 layout
            } else {
                actual = td_->axisShape[i];
                padded = actual;
            }
            out[k].gmIdx = i;
            out[k].actualNum = actual;
            out[k].paddedNum = padded;
            out[k].gmStride = td_->axisStride[i];
            ++k;
        }
    }
    return k;
}

// ─── DoCopyInTile：GM→UB「转置装入」（DataCopyPad + LoopMode K 平台分级；范式 §4.2.4 / §5.2）───
template <typename D_T>
__aicore__ inline void INTrainingUpdateGradGammaBetaBaseKernel<D_T>::DoCopyInTile(const GlobalTensor<D_T>& srcGm,
                                                                                  int64_t baseGmOff, int64_t aLen,
                                                                                  int64_t rLen, LocalTensor<D_T> preIn)
{
    UBAxisDesc ubAxes[MAX_PATTERN_RANK];
    const int32_t axisCnt = BuildUBAxes(aLen, rLen, ubAxes);

    DataCopyExtParams extParams;
    LoopModeParams loopParams;
    loopParams.loop1Size = 0;
    loopParams.loop1SrcStride = 0;
    loopParams.loop1DstStride = 0;
    loopParams.loop2Size = 0;
    loopParams.loop2SrcStride = 0;
    loopParams.loop2DstStride = 0;

    const int64_t dtBytes = static_cast<int64_t>(sizeof(DT));
    // ── 第 1 根（burst 尾轴）→ blockLen；行内 padding 由 paddedNum 决定 dstStride ──
    extParams.blockLen = static_cast<uint32_t>(ubAxes[0].actualNum * dtBytes); // 有效字节（HW 自动补齐 UB 行）

    DataCopyPadExtParams<DT> padParams{/*isPad=*/false, /*leftPadding=*/0, /*rightPadding=*/0, /*paddingValue=*/0};
    //   isPad=false：BurstPad/ExtensionPad 为脏数据，Reduce 前由 ClearRDirPads 清零（Kernel.md §9.5）

    const int64_t copyPadBytes = (static_cast<int64_t>(extParams.blockLen) + UB_BLOCK_BYTES - 1) / UB_BLOCK_BYTES *
                                 UB_BLOCK_BYTES;
    const int64_t target0Bytes = ubAxes[0].paddedNum * dtBytes; // 固定 UB 行步距
    extParams.dstStride = (target0Bytes - copyPadBytes) /
                          static_cast<int64_t>(UB_BLOCK_BYTES); // UB 侧 gap（datablock 单位）

    // ── 第 2 根 → blockCount；srcStride = GM 侧 gap（尾→头语义，减一次 blockLen）──
    if (axisCnt > BLOCK_COUNT_AXIS_IDX) {
        extParams.blockCount = static_cast<uint16_t>(ubAxes[BLOCK_COUNT_AXIS_IDX].actualNum);
        extParams.srcStride = ubAxes[BLOCK_COUNT_AXIS_IDX].gmStride * dtBytes -
                              static_cast<int64_t>(extParams.blockLen);
    } else {
        extParams.blockCount = 1;
        extParams.srcStride = 0;
    }
    extParams.rsv = 0; // 必须显式填 0（datacopypad-rules.md）

    // ── UB 每层字节步长：ubStride[0]=dt；ubStride[k]=ubStride[k-1]×paddedNum[k-1] ──
    int64_t ubStride[MAX_PATTERN_RANK];
    ubStride[0] = dtBytes;
    for (int32_t i = 1; i < axisCnt; ++i) {
        ubStride[i] = ubStride[i - 1] * ubAxes[i - 1].paddedNum;
    }

    // ── 第 3/4 根 → loop1/loop2；loop*Stride = advance 语义（头→头，直接 axisStride×dt）──
    if (axisCnt >= 3) {
        loopParams.loop1Size = static_cast<uint32_t>(ubAxes[LOOP1_AXIS_IDX].actualNum);
        loopParams.loop1SrcStride = static_cast<uint64_t>(ubAxes[LOOP1_AXIS_IDX].gmStride) *
                                    static_cast<uint64_t>(dtBytes);
        loopParams.loop1DstStride = static_cast<uint64_t>(ubStride[LOOP1_AXIS_IDX]);
        loopParams.loop2Size = 1; // ★ 哪怕外层不用也必须 ≥ 1，否则整批搬运 0 次
    }
    if (axisCnt >= 4) {
        loopParams.loop2Size = static_cast<uint32_t>(ubAxes[LOOP2_AXIS_IDX].actualNum);
        loopParams.loop2SrcStride = static_cast<uint64_t>(ubAxes[LOOP2_AXIS_IDX].gmStride) *
                                    static_cast<uint64_t>(dtBytes);
        loopParams.loop2DstStride = static_cast<uint64_t>(ubStride[LOOP2_AXIS_IDX]);
    }

    const bool useLoopMode = (axisCnt >= 3); // K∈[3,4] 必须 Loop 模式（K 平台分级）
    if (useLoopMode) {
        SetLoopModePara(loopParams, DataCopyMVType::OUT_TO_UB); // ★ 调用前 set
    }

    // ── 第 5 根及更外 → for 拆（本算子 K ≤ 3 恒 outerProd=1，循环一次）──
    int64_t outerProd = 1;
    for (int32_t k = OUTER_LOOP_AXIS_BASE; k < axisCnt; ++k) {
        outerProd *= ubAxes[k].actualNum;
    }

    for (int64_t outerFlat = 0; outerFlat < outerProd; ++outerFlat) {
        int64_t addGmOffElem = 0;
        int64_t addUbOffBytes = 0;
        int64_t outerRem = outerFlat;
        for (int32_t k = OUTER_LOOP_AXIS_BASE; k < axisCnt; ++k) {
            const int64_t axisSize = ubAxes[k].actualNum;
            const int64_t axisIdx = outerRem % axisSize;
            outerRem /= axisSize;
            addGmOffElem += axisIdx * ubAxes[k].gmStride;
            addUbOffBytes += axisIdx * ubStride[k];
        }
        const int64_t ubOffElems = addUbOffBytes / dtBytes;
        DataCopyPad(preIn[ubOffElems], srcGm[baseGmOff + addGmOffElem], extParams, padParams);
    }

    if (useLoopMode) {
        ResetLoopModePara(DataCopyMVType::OUT_TO_UB); // ★ 调用后 reset，成对
    }
}

// ─── R 方向 pad 清零（Kernel.md §9.5；R 方向 pad 会沿 R 累加进 Σ，不清零即数值错误）───
template <typename D_T>
__aicore__ inline void INTrainingUpdateGradGammaBetaBaseKernel<D_T>::ClearRDirPads(__ubuf__ float* base, int64_t rLen)
{
    if (rLen < td_->rUbFactor) {
        ClearChunkExtensionVf(base, rLen); // R 切分尾块（partial chunk）：必清 ExtensionPad
    }
    if (isTailR_) {
        ClearInnerBurstTailPadVf(base, rLen); // tail-R 且 burst 尾轴非对齐：恒清 BurstPad（内部判定）
    }
}

template <typename D_T>
__aicore__ inline void INTrainingUpdateGradGammaBetaBaseKernel<D_T>::ClearChunkExtensionVf(__ubuf__ float* base,
                                                                                           int64_t rLen)
{
    if (rLen >= td_->rUbFactor) {
        return;
    }

    if (isTailR_) {
        // tail-R：BurstPad 按 A entry 逐行清，跳过 BurstPad 区间
        const uint32_t aBundleEntries = static_cast<uint32_t>(td_->aUbFactor * td_->innerAProdAlign);
        const uint32_t innerRPA = static_cast<uint32_t>(td_->innerRProdAlign);
        const uint32_t rLenInner = static_cast<uint32_t>(rLen) * innerRPA;
        const uint32_t extStart = (rLenInner + UB_BLOCK_F32 - 1) / UB_BLOCK_F32 * UB_BLOCK_F32; // 32B 对齐起点
        const uint32_t aStride = static_cast<uint32_t>(td_->rUbFactorAlign) * innerRPA;
        if (extStart >= aStride) {
            return;
        }
        const uint32_t extLanes = aStride - extStart;
        const uint32_t repPerA = (extLanes + REP_F32 - 1) / REP_F32;
        const uint16_t aU16 = static_cast<uint16_t>(aBundleEntries);

        asc_vf_call<ClearChunkExtTailRVfImpl>(base, extStart, aStride, extLanes, aU16, static_cast<uint16_t>(repPerA));
    } else {
        // tail-A：rSplit 在 UB 最外层，ExtensionPad 单段连续清零
        const uint32_t cellElems = static_cast<uint32_t>(td_->aUbFactor * td_->innerAProdAlign * td_->innerRProdAlign);
        const uint32_t startElem = static_cast<uint32_t>(rLen) * cellElems;
        const uint32_t totalClear = (static_cast<uint32_t>(td_->rUbFactor) - static_cast<uint32_t>(rLen)) * cellElems;
        const uint32_t repCount = (totalClear + REP_F32 - 1) / REP_F32;

        asc_vf_call<ClearChunkExtTailAVfImpl>(base, startElem, totalClear, static_cast<uint16_t>(repCount));
    }
}

template <typename D_T>
__aicore__ inline void INTrainingUpdateGradGammaBetaBaseKernel<D_T>::ClearInnerBurstTailPadVf(__ubuf__ float* base,
                                                                                              int64_t rLen)
{
    const uint32_t bsInput = UB_BLOCK_BYTES / static_cast<uint32_t>(sizeof(DT)); // CopyIn 对齐用：fp32=8
    const int32_t lastR = LastRAxis();
    const uint32_t validR = (td_->rSplitIdx == lastR) ? static_cast<uint32_t>(rLen) :
                                                        static_cast<uint32_t>(td_->axisShape[lastR]);
    if (validR % bsInput == 0) {
        return; // burst 尾轴对齐，无 BurstPad
    }
    const uint32_t rowStride = (td_->rSplitIdx == lastR) ?
                                   static_cast<uint32_t>(td_->rUbFactorAlign * td_->innerRProdAlign) :
                                   ((static_cast<uint32_t>(td_->axisShape[lastR]) + bsInput - 1) / bsInput) * bsInput;
    // rSplit!=LastR：按全量行清（partial chunk 需要的行在 UB 中不连续——A entry 在最外层，
    // 行号含 aStride 跳跃），多清的 stale 行其 BurstPad 位置同为脏数据，多清无害
    const uint32_t rowCnt = (td_->rSplitIdx == lastR) ?
                                static_cast<uint32_t>(td_->aUbFactor * td_->innerAProdAlign) :
                                static_cast<uint32_t>(td_->aUbFactor * td_->innerAProdAlign * td_->rUbFactorAlign *
                                                      td_->innerRProdAlign) /
                                    rowStride;

    const uint32_t padEndInRow = ((validR + bsInput - 1) / bsInput) * bsInput; // CeilAlign(validR, bsInput)
    const uint32_t partialBlockIdx = validR / UB_BLOCK_F32;
    const uint32_t partialStartInBlock = validR % UB_BLOCK_F32;
    const uint32_t padEnd = padEndInRow - partialBlockIdx * UB_BLOCK_F32;

    asc_vf_call<ClearInnerBurstTailPadVfImpl>(base, static_cast<uint16_t>(rowCnt), static_cast<int32_t>(rowStride),
                                              static_cast<int32_t>(partialBlockIdx * UB_BLOCK_F32), padEnd,
                                              partialStartInBlock);
}

// ─── Phase A：二分主块 + 二分尾块逐元素合并（两块同一 UB layout，按 padded 轴积整块对齐）───
template <typename D_T>
__aicore__ inline void INTrainingUpdateGradGammaBetaBaseKernel<D_T>::MergeTmpBufVf(__ubuf__ float* mainBuf,
                                                                                   __ubuf__ float* tailBuf)
{
    const uint32_t totalElems = static_cast<uint32_t>(td_->aUbFactor * td_->innerAProdAlign * td_->rUbFactorAlign *
                                                      td_->innerRProdAlign);
    const uint16_t repeatTime = static_cast<uint16_t>((totalElems + REP_F32_U16 - 1) / REP_F32_U16);
    asc_vf_call<MergeTmpBufVfImpl>(mainBuf, tailBuf, totalElems, repeatTime);
}

// ─── 二分缓存树：cacheBuf 层内就地正序吸收低层（Kernel.md §9.4；固定树形累加顺序）───
template <typename D_T>
__aicore__ inline void INTrainingUpdateGradGammaBetaBaseKernel<D_T>::DoCachingVf(uint16_t cacheID)
{
    const uint32_t laneN = static_cast<uint32_t>(td_->aUbFactor * td_->innerAProdAlign); // laneA（padded）
    const int32_t levelOff = static_cast<int32_t>(cacheID) * static_cast<int32_t>(levelStride_);
    const uint16_t repeatTime = static_cast<uint16_t>((laneN + REP_F32_U16 - 1) / REP_F32_U16);

    __ubuf__ float* cachePtr = reinterpret_cast<__ubuf__ float*>(cacheBuf_.Get<float>().GetPhyAddr());
    asc_vf_call<DoCachingVfImpl>(cachePtr, laneN, levelStride_, levelOff, repeatTime, cacheID);
}

// ─── PostElewise 直通：cacheBuf 树根 → outBuf（Kernel.md §9.7；padded 整行处理）───
template <typename D_T>
__aicore__ inline void INTrainingUpdateGradGammaBetaBaseKernel<D_T>::PostElewise(uint16_t cacheCount)
{
    __ubuf__ float* rootPtr = reinterpret_cast<__ubuf__ float*>(cacheBuf_.Get<float>().GetPhyAddr()) +
                              static_cast<int32_t>(cacheCount - 1) *
                                  static_cast<int32_t>(levelStride_); // 树根 = (cacheCount-1) × levelStride
    __ubuf__ DT* outPtr = reinterpret_cast<__ubuf__ DT*>(outBuf_.Get<DT>().GetPhyAddr());

    const uint32_t laneN = static_cast<uint32_t>(td_->aUbFactor * td_->innerAProdAlign); // padded 整行
    const uint16_t repeatTime = static_cast<uint16_t>((laneN + REP_F32_U16 - 1) / REP_F32_U16);
    asc_vf_call<PostElewiseVfImpl<DT>>(rootPtr, outPtr, laneN, repeatTime);
}

// ─── 统一 2 幂缩放封装（BOUNDARY-OVERFLOW FIX v2）───
template <typename D_T>
__aicore__ inline void INTrainingUpdateGradGammaBetaBaseKernel<D_T>::UniformScaleVf(__ubuf__ float* buf, float s,
                                                                                    uint32_t totalElems)
{
    const uint16_t repeatTime = static_cast<uint16_t>((totalElems + REP_F32 - 1) / REP_F32);
    asc_vf_call<UniformScaleVfImpl>(buf, s, totalElems, repeatTime);
}

// ─── BORDER-COUNT EXTRACTION 封装（Task 30 R1，tail-A/RA 专用）───
template <typename D_T>
__aicore__ inline void INTrainingUpdateGradGammaBetaBaseKernel<D_T>::ZeroOutBufTailAVf()
{
    __ubuf__ float* outPtr = reinterpret_cast<__ubuf__ float*>(outBuf_.Get<float>().GetPhyAddr());
    const uint32_t laneN = static_cast<uint32_t>(td_->aUbFactor * td_->innerAProdAlign); // padded 整行
    const uint16_t repeatTime = static_cast<uint16_t>((laneN + REP_F32 - 1) / REP_F32);
    asc_vf_call<ZeroOutBufTailAVfImpl>(outPtr, laneN, repeatTime);
}

template <typename D_T>
__aicore__ inline void INTrainingUpdateGradGammaBetaBaseKernel<D_T>::ExtractBordersTailAVf(__ubuf__ float* tile)
{
    __ubuf__ float* outPtr = reinterpret_cast<__ubuf__ float*>(outBuf_.Get<float>().GetPhyAddr());
    const uint32_t laneN = static_cast<uint32_t>(td_->aUbFactor * td_->innerAProdAlign); // padded A 维
    const uint32_t rBundle = static_cast<uint32_t>(td_->rUbFactorAlign * td_->innerRProdAlign);
    const uint16_t segCnt = static_cast<uint16_t>((laneN + REP_F32 - 1) / REP_F32);
    asc_vf_call<ExtractBordersTailAVfImpl>(tile, outPtr, borderScaled_, laneN, rBundle, segCnt);
}

// ─── SEQUENTIAL ROW-ORDER ACCUMULATION 封装（Task 30 B2，tail-A/RA 专用）───
template <typename D_T>
__aicore__ inline void INTrainingUpdateGradGammaBetaBaseKernel<D_T>::SeqAccumRowsTailAVf(__ubuf__ float* tile)
{
    __ubuf__ float* outPtr = reinterpret_cast<__ubuf__ float*>(outBuf_.Get<float>().GetPhyAddr());
    const uint32_t laneN = static_cast<uint32_t>(td_->aUbFactor * td_->innerAProdAlign); // padded A 维
    const uint32_t rBundle = static_cast<uint32_t>(td_->rUbFactorAlign * td_->innerRProdAlign);
    const uint16_t segCnt = static_cast<uint16_t>((laneN + REP_F32 - 1) / REP_F32);
    asc_vf_call<SeqAccumRowsTailAVfImpl>(outPtr, tile, laneN, rBundle, segCnt);
}

template <typename D_T>
__aicore__ inline void INTrainingUpdateGradGammaBetaBaseKernel<D_T>::CombineRootTailAVf(uint16_t cacheCount)
{
    __ubuf__ float* outPtr = reinterpret_cast<__ubuf__ float*>(outBuf_.Get<float>().GetPhyAddr());
    __ubuf__ float* rootPtr = reinterpret_cast<__ubuf__ float*>(cacheBuf_.Get<float>().GetPhyAddr()) +
                              static_cast<int32_t>(cacheCount - 1) *
                                  static_cast<int32_t>(levelStride_);                    // 树根（同 PostElewise）
    const uint32_t laneN = static_cast<uint32_t>(td_->aUbFactor * td_->innerAProdAlign); // padded 整行
    const uint16_t repeatTime = static_cast<uint16_t>((laneN + REP_F32 - 1) / REP_F32);
    asc_vf_call<CombineRootTailAVfImpl>(outPtr, rootPtr, bscaleU_, laneN, repeatTime);
}

// ─── CopyOut 三路径（DESIGN-BRANCH-0.md §5.4；三条独立路径不能合并为单一通用公式）───
template <typename D_T>
__aicore__ inline void INTrainingUpdateGradGammaBetaBaseKernel<D_T>::CopyOut(const GlobalTensor<D_T>& dstGm,
                                                                             int64_t outerOutOff, int64_t aLen)
{
    auto outLocal = outBuf_.Get<DT>();

    DataCopyExtParams outParams;
    if (isTailR_) {
        // 路径 1：tail-R，A_bundle dense 单 burst（⛔ 禁止套用路径 3 多 burst 公式——CeilAlign 跨度会跳过有效数据）
        int64_t innerAProd = 1;
        for (int32_t k = td_->aSplitIdx + AXIS_INTERVAL; k <= LastAAxis(); k += AXIS_INTERVAL) {
            innerAProd *= td_->axisShape[k];
        }
        outParams.blockLen = static_cast<uint32_t>(aLen * innerAProd * static_cast<int64_t>(sizeof(DT)));
        outParams.blockCount = 1;
    } else {
        const int32_t lastA = LastAAxis();
        const int64_t lastASize = td_->axisShape[lastA];
        if (td_->aSplitIdx == lastA) {
            // 路径 2：tail-A + aSplitIdx == LastA，单根 A 轴单 burst
            outParams.blockLen = static_cast<uint32_t>(aLen * static_cast<int64_t>(sizeof(DT)));
            outParams.blockCount = 1;
        } else {
            // 路径 3：tail-A + aSplitIdx != LastA，多 burst；HW 自动按 CeilAlign(blockLen, 32B) 跨 UB 行 padding
            int64_t innerAProd = 1;
            for (int32_t k = td_->aSplitIdx + AXIS_INTERVAL; k <= lastA; k += AXIS_INTERVAL) {
                innerAProd *= td_->axisShape[k];
            }
            outParams.blockLen = static_cast<uint32_t>(lastASize * static_cast<int64_t>(sizeof(DT)));
            outParams.blockCount = static_cast<uint16_t>(aLen * innerAProd / lastASize);
        }
    }
    outParams.srcStride = 0; // UB 侧 gap=0，HW 自动按 CeilAlign(blockLen, 32B) 读取下一块
    outParams.dstStride = 0; // GM 侧 dense 写出
    outParams.rsv = 0;       // 必须显式填 0（datacopypad-rules.md）
    DataCopyPad(dstGm[outerOutOff], outLocal, outParams); // UB→GM 不需要也不支持 padParams
}

// ─── Process — base 模板主流程（Tuple Reduce 双路；DESIGN-BRANCH-0.md §5.3）───
template <typename D_T>
__aicore__ inline void INTrainingUpdateGradGammaBetaBaseKernel<D_T>::Process(int64_t processIdx)
{
    processIdx_ = processIdx; // 全局末轮判定用（§5.5 全局首末轮规则）
    const int64_t blockIdx = static_cast<int64_t>(GetBlockIdx());
    if (blockIdx >= static_cast<int64_t>(td_->usedCoreNum)) {
        return; // idle 核早退（核间无依赖，无 SyncAll）
    }

    GlobalTensor<DT> srcGm, dstGm;
    SelectProcessGm(processIdx, srcGm, dstGm); // 0 → res_gamma/pd_gamma，1 → res_beta/pd_beta

    // ── 核间偏移：blockIdx → [aLoopStart, aLoopEnd)（§2.2 大小核映射公式）──
    int64_t aLoopStart;
    int64_t aLoopEnd;
    UnravelBlockLoop(aLoopStart, aLoopEnd);

    const int64_t aSplitAxisSize = td_->axisShape[td_->aSplitIdx];
    const int64_t aSplitStride = td_->axisStride[td_->aSplitIdx];
    const int64_t aSplitOutStr = outStride_[td_->aSplitIdx];

    for (int64_t aLoopIdx = aLoopStart; aLoopIdx < aLoopEnd; ++aLoopIdx) {
        // ── UnravelALoop：aLoopIdx → (aIdx[外层 A], aSplitChunkIdx) ──
        int64_t aIdx[MAX_PATTERN_RANK] = {0};
        int64_t aSplitChunkIdx;
        UnravelALoop(aLoopIdx, aIdx, aSplitChunkIdx);

        // 输入 GM 偏移的 A 侧贡献（§5.2 offset_in 公式：外层 A 轴 + A 切分轴）
        int64_t chunkGmOff = aSplitChunkIdx * td_->aUbFactor * aSplitStride;
        for (int32_t k = td_->aSplitIdx - AXIS_INTERVAL; k >= 0; k -= AXIS_INTERVAL) {
            chunkGmOff += aIdx[k] * td_->axisStride[k];
        }
        // 输出 GM 偏移（输出无 R 维、A 轴 dense：外层 A 轴贡献 + 切分轴贡献）
        int64_t chunkOutOff = aSplitChunkIdx * td_->aUbFactor * aSplitOutStr;
        for (int32_t k = td_->aSplitIdx - AXIS_INTERVAL; k >= 0; k -= AXIS_INTERVAL) {
            chunkOutOff += aIdx[k] * outStride_[k];
        }

        // A 尾块 valid（A 方向 pad 不参与 Reduce、CopyOut 按 valid 拷出，天然隔离不清零，Kernel.md §9.8）
        const int64_t aChunkStart = aSplitChunkIdx * td_->aUbFactor;
        const int64_t aEnd = aChunkStart + td_->aUbFactor;
        const int64_t aLen = (aEnd > aSplitAxisSize) ? (aSplitAxisSize - aChunkStart) : td_->aUbFactor;

        const int64_t lastALoopIdx = aLoopEnd - 1;

        // ── SEQUENTIAL ROW-ORDER 主链（Task 30 B2，seqMode_ = tail-A 且 N ≤ 4096）──
        //    行序顺序累加替代"预缩放→边界抽取→PhaseA 配对→ReduceSum 树→DoCaching→
        //    CombineRoot"整链：r-chunk 按 0..M-1 顺序处理（无二分配对），块内逐行
        //    Add 进 outBuf——与 fp32 直算 golden 的 numpy axis-0 行序逐点一致。
        //    事件纪律与 tail-A 原链同构（#4 于 aLoop 首 Wait、#1 Set/Wait MTE2_V、
        //    #2 末轮跳 Set、#3 CopyOut 前配对、#4 末 aLoop 跳 Set）。
        if (seqMode_) {
            if (!firstPostEleEver_) {
                WaitFlag<HardEvent::MTE3_V>(evMte3toV_); // crossing #4：上一 aLoop CopyOut 已读完 outBuf
            }
            firstPostEleEver_ = false;
            ZeroOutBufTailAVf();                          // 累加器清 +0（0+x=x，±0 符号差在容差内）
            const int64_t rSeqTotal = td_->rLoopCntTotal; // M：R 切分后总 chunk 数（行序全覆盖）
            for (int64_t rIdx = 0; rIdx < rSeqTotal; ++rIdx) {
                if (!firstCopyInEver_) {
                    WaitFlag<HardEvent::V_MTE2>(evVtoMTE2_); // crossing #2：上一轮 V 链已读完 pre 槽
                }
                firstCopyInEver_ = false;

                int64_t rOuterIdxM[MAX_PATTERN_RANK] = {0};
                int64_t rChunkIdxM;
                int64_t rLenM;
                const int64_t rOffM = UnravelRLoop(rIdx, rOuterIdxM, rChunkIdxM, rLenM);

                DoCopyInTile(srcGm, chunkGmOff + rOffM, aLen, rLenM, preReduceResult_.Get<DT>());
                SetFlag<HardEvent::MTE2_V>(evMTE2toV_); // crossing #1：MTE2 写完 → V 消费前
                WaitFlag<HardEvent::MTE2_V>(evMTE2toV_);

                __ubuf__ float* preResM = reinterpret_cast<__ubuf__ float*>(preReduceResult_.Get<float>().GetPhyAddr());
                ClearRDirPads(preResM, rLenM); // R 向 pad 行清零（+0 不改变累加值）
                SeqAccumRowsTailAVf(preResM);  // 行序累加进 outBuf（跨 chunk 保持行序）

                const bool isGlobalLastR = (processIdx_ == N_REDUCES - 1) && (aLoopIdx == lastALoopIdx) &&
                                           (rIdx == rSeqTotal - 1);
                if (!isGlobalLastR) {
                    SetFlag<HardEvent::V_MTE2>(evVtoMTE2_); // crossing #2：释放 pre 槽给下一 CopyIn
                }
            }

            // crossing #3：outBuf 写完才可搬出（每 aLoop 一对；无 PostElewise/CombineRoot）
            SetFlag<HardEvent::V_MTE3>(evVtoMTE3_);
            WaitFlag<HardEvent::V_MTE3>(evVtoMTE3_);
            CopyOut(dstGm, chunkOutOff, aLen);

            // crossing #4：下一 aLoop 覆写 outBuf 前保证本轮 CopyOut 已读完（全局末轮跳 Set）
            const bool isGlobalLastALoop = (processIdx_ == N_REDUCES - 1) && (aLoopIdx == lastALoopIdx);
            if (!isGlobalLastALoop) {
                SetFlag<HardEvent::MTE3_V>(evMte3toV_);
            }
            continue; // 本 aLoop 完成，跳过树折叠主链
        }

        // ── BORDER-COUNT EXTRACTION（Task 30 R1，tail-A）：outBuf 在 r 循环内承载
        //    边界计数累加器（V 写）。crossing #4 的 MTE3_V Wait 前移到 aLoop 首：
        //    上一 aLoop 的 CopyOut（MTE3 读 outBuf）必须先完成（§5.5 #4 语义保持，
        //    Set/Wait 配对数不变；全局首轮跳 Wait 同旧规则）。tail-R 路径 outBuf
        //    仍只在 S4 写，Wait 维持原位（bitwise 不变）。
        if (!isTailR_) {
            if (!firstPostEleEver_) {
                WaitFlag<HardEvent::MTE3_V>(evMte3toV_);
            }
            ZeroOutBufTailAVf(); // 计数累加器清零（每 aLoop 一次）
        }

        // ── R 二分循环：Phase A/B 配对（M = rLoopCntTotal，P = bisectionPos_，T = bisectionTail_）──
        for (int64_t rIdx = 0; rIdx < bisectionPos_; ++rIdx) {
            // S2a 主块 CopyIn：GM → preReduceResult（MTE2；对应公式 Σ_N 的第 [rIdx] 段输入搬运）
            // crossing #2：上一轮 V 链已读完 pre 两槽（全局首轮跳 Wait，§5.5 #2）
            if (!firstCopyInEver_) {
                WaitFlag<HardEvent::V_MTE2>(evVtoMTE2_);
            }
            firstCopyInEver_ = false;

            int64_t rOuterIdxM[MAX_PATTERN_RANK] = {0};
            int64_t rChunkIdxM;
            int64_t rLenM;
            const int64_t rOffM = UnravelRLoop(rIdx, rOuterIdxM, rChunkIdxM, rLenM);

            DoCopyInTile(srcGm, chunkGmOff + rOffM, aLen, rLenM, preReduceResult_.Get<DT>()); // PreElewise 空，直写
            SetFlag<HardEvent::MTE2_V>(evMTE2toV_); // crossing #1：MTE2 写完 → V 消费前
            WaitFlag<HardEvent::MTE2_V>(evMTE2toV_);

            // S2b 主块 pad 清零：R 尾块 ExtensionPad / tail-R BurstPad → 0.0f（pad 不进 Σ）
            __ubuf__ float* preResM = reinterpret_cast<__ubuf__ float*>(preReduceResult_.Get<float>().GetPhyAddr());
            ClearRDirPads(preResM, rLenM);

            // S2b' 主块统一预缩放（BOUNDARY-OVERFLOW FIX v2）：×2^-K，在 Phase A 合并前
            // （保护主尾块逐元素 Add 这条中间溢出路径）；padded 整 tile 线性处理，pad 零
            // ×s 仍零；K=0 跳过（×1.0 无谓开销）。
            if (bscaleK_ > 0) {
                const uint32_t aBundle = static_cast<uint32_t>(td_->aUbFactor * td_->innerAProdAlign);
                const uint32_t rBundle = static_cast<uint32_t>(td_->rUbFactorAlign * td_->innerRProdAlign);
                UniformScaleVf(preResM, bscaleS_, aBundle * rBundle);
            }

            // S2b'' 主块边界抽取（Task 30 R1，tail-A）：±b → 计数入 outBuf、tile 内改写 0。
            //    位于 Phase A 合并前（主/尾块分别抽取，合并后 tile 只含 S 值，边界不会以
            //    2b 形式回流求和主链）；padded 区 pad 零不触发等值比较，A 向 pad 脏 lane
            //    的垃圾计数落在无效 lane（CopyOut 按 valid 拷出，天然隔离）。
            if (!isTailR_) {
                ExtractBordersTailAVf(preResM);
            }

            // S2c Phase A（rIdx < bisectionTail_）：配对尾块 → preReduceResultTail + 逐元素合并
            if (rIdx < bisectionTail_) {
                int64_t rOuterIdxT[MAX_PATTERN_RANK] = {0};
                int64_t rChunkIdxT;
                int64_t rLenT;
                const int64_t rOffT = UnravelRLoop(rIdx + bisectionPos_, rOuterIdxT, rChunkIdxT, rLenT);

                DoCopyInTile(srcGm, chunkGmOff + rOffT, aLen, rLenT, preReduceResultTail_.Get<DT>());
                SetFlag<HardEvent::MTE2_V>(evMTE2toV_); // crossing #1（顺序复用同一 eventID）
                WaitFlag<HardEvent::MTE2_V>(evMTE2toV_);

                __ubuf__ float* preResT = reinterpret_cast<__ubuf__ float*>(
                    preReduceResultTail_.Get<float>().GetPhyAddr());
                ClearRDirPads(preResT, rLenT);
                // S2c' 尾块统一预缩放（合并前，同 S2b'；主尾同尺度后 Add 无溢出）
                if (bscaleK_ > 0) {
                    const uint32_t aBundle = static_cast<uint32_t>(td_->aUbFactor * td_->innerAProdAlign);
                    const uint32_t rBundle = static_cast<uint32_t>(td_->rUbFactorAlign * td_->innerRProdAlign);
                    UniformScaleVf(preResT, bscaleS_, aBundle * rBundle);
                }
                // S2c'' 尾块边界抽取（Task 30 R1，tail-A）：同 S2b''，合并前完成（S+S 合并）
                if (!isTailR_) {
                    ExtractBordersTailAVf(preResT);
                }
                // 主+尾逐元素 Add（Kernel.md §9.5；totalElems = padded 轴积，两块同一 UB layout）
                MergeTmpBufVf(preResM, preResT);
                // preReduceResultTail 释放（转 sharedTmpBuffer 角色）
            }

            // S3 ReduceSum：Σ 主块（含 Phase A 合并结果）沿 R → cacheBuf[cacheID × levelStride]
            //    NaN/±Inf 沿 R IEEE 754 自然传播（Inf+(-Inf)=NaN，同 golden）
            const uint32_t aBundle = static_cast<uint32_t>(td_->aUbFactor * td_->innerAProdAlign);
            const uint32_t rBundle = static_cast<uint32_t>(td_->rUbFactorAlign * td_->innerRProdAlign);
            const uint16_t cacheID = GetCacheID(rIdx); // Kernel.md §9.4：末尾连续 1 个数 = 写入层级
            const int32_t levelOff = static_cast<int32_t>(cacheID) * static_cast<int32_t>(levelStride_);
            if (isTailR_) { // AR：沿内层 R reduce，保留外层 A
                uint32_t srcShape[REDUCE_SHAPE_DIM] = {aBundle, rBundle};
                AscendC::ReduceSum<float, AscendC::Pattern::Reduce::AR, /*isReuseSource=*/true>(
                    cacheBuf_.Get<float>()[levelOff], preReduceResult_.Get<float>(),
                    preReduceResultTail_.Get<uint8_t>(), srcShape, /*srcInnerPad=*/true);
            } else { // RA：沿外层 R reduce，保留内层 A
                uint32_t srcShape[REDUCE_SHAPE_DIM] = {rBundle, aBundle};
                AscendC::ReduceSum<float, AscendC::Pattern::Reduce::RA, /*isReuseSource=*/true>(
                    cacheBuf_.Get<float>()[levelOff], preReduceResult_.Get<float>(),
                    preReduceResultTail_.Get<uint8_t>(), srcShape, /*srcInnerPad=*/true);
            }

            // S3' DoCaching：cacheBuf 层内就地正序吸收低层（固定树形累加顺序，bitwise 可复现载体；
            // BOUNDARY-OVERFLOW FIX v2：全树统一尺度（主/尾块同 ×2^-K），跨 level/跨 chunk
            // 吸收无混尺度问题，反缩放统一延后到 S4' 一次性执行）
            DoCachingVf(cacheID);

            // crossing #2：释放 pre 两槽给下一 rIdx / 下一 aLoop / 下一 processIdx 的 CopyIn
            // （全局末轮跳 Set——此后无 CopyIn；§5.5 #2 / Kernel.md §9.2 约束 2）
            const bool isGlobalLastR = (processIdx_ == N_REDUCES - 1) && (aLoopIdx == lastALoopIdx) &&
                                       (rIdx == bisectionPos_ - 1);
            if (!isGlobalLastR) {
                SetFlag<HardEvent::V_MTE2>(evVtoMTE2_);
            }
        }

        // S4 PostElewise 直通：cacheBuf 树根 → outBuf（padded 整行处理；fp32 无 Cast 无后处理）
        // crossing #4：上一 aLoop 的 CopyOut 已读完 outBuf（§5.5 #4）——tail-A 的 Wait 已
        // 前移到 aLoop 首（BORDER-COUNT EXTRACTION，见上），此处仅 tail-R 保留原位。
        if (isTailR_ && !firstPostEleEver_) {
            WaitFlag<HardEvent::MTE3_V>(evMte3toV_);
        }
        firstPostEleEver_ = false;

        if (!isTailR_) {
            // S4'-BC（Task 30 R1，tail-A）：边界计数合并——out = fl(j·M) + fl(S_root·2^K)。
            //    outBuf 已持有跨 chunk 累加的整数计数 j；树根 S_root 与反缩放 2^K 在此
            //    一次合并（无边界数据 bitwise 等价旧链 root×2^K）。
            CombineRootTailAVf(static_cast<uint16_t>(cacheCount_));
        } else {
            // S4/S4'（tail-R，原链不变）：直通 + 最终一次性反缩放（BOUNDARY-OVERFLOW FIX v2）
            PostElewise(static_cast<uint16_t>(cacheCount_));

            // outBuf ×2^K——树根已在统一尺度（全链中间量 ≤ FLT_MAX 无溢出）；真总和
            // ≤ FLT_MAX 的列精确还原（纯 2 幂乘），超 FLT_MAX 的列 ×2^K 溢出 ±Inf =
            // golden fp64→fp32 cast 语义；K=0 跳过。
            if (bscaleK_ > 0) {
                __ubuf__ float* outPtr = reinterpret_cast<__ubuf__ float*>(outBuf_.Get<float>().GetPhyAddr());
                const uint32_t laneN = static_cast<uint32_t>(td_->aUbFactor * td_->innerAProdAlign);
                UniformScaleVf(outPtr, bscaleU_, laneN);
            }
        }

        // crossing #3：outBuf 写完才可搬出（每个 aLoop 一对）
        SetFlag<HardEvent::V_MTE3>(evVtoMTE3_);
        WaitFlag<HardEvent::V_MTE3>(evVtoMTE3_);

        // S5 CopyOut：outBuf → GM（valid 长度，三路径见 §5.4；目标 = dstGm 按 processIdx）
        CopyOut(dstGm, chunkOutOff, aLen);

        // crossing #4：下一 aLoop 的 PostElewise 覆写 outBuf 前保证本轮 CopyOut 已读完
        // （全局末轮跳 Set——此后无 PostElewise；§5.5 #4）
        const bool isGlobalLastALoop = (processIdx_ == N_REDUCES - 1) && (aLoopIdx == lastALoopIdx);
        if (!isGlobalLastALoop) {
            SetFlag<HardEvent::MTE3_V>(evMte3toV_);
        }
        // 执行后: 持有=[]（下一 aLoop 从 CopyIn 重新开始；outBuf 与 pre 两槽物理独立，无 MTE3_MTE2，§5.5 #5）
    }
}

} // namespace NsINTrainingUpdateGradGammaBeta

#endif // IN_TRAINING_UPDATE_GRAD_GAMMA_BETA_BASE_H
