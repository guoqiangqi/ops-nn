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
// gru_block_cell_package/op_host/arch35/gru_block_cell_tiling_arch35.cpp
// =============================================================================
//
// ROLE: GruBlockCell host 侧 Tiling 注册与入口（arch35 / Ascend 950）。
//
// 实现要点：
//   - TilingData 结构体按 DESIGN.md §7 落地（op_kernel/arch35/
//     gru_block_cell_tiling_struct.h，全局唯一 GruBlockCellTilingData，非模板）；
//   - TPL 按 DESIGN.md §6 为 fp32-only 单档（tilingKey 恒 0）；
//   - TilingFuncGruBlockCell 按 DESIGN.md §9 完整实现：
//       §9.3 五道校验 gate（dtype → format → rank/dims → shape 七条，非法
//            → GRAPH_FAILED 拒绝）；
//       §9.4 UB 预算反推每核行数 sM（perRowBytes = 32H、16 对齐、UB 变体）；
//       Branch-0 §2 batch 行多核切分（rowsPerCore = sM、尾核、B=1 单核兜底）；
//       GEMM 两 pass 切分（K = I+H，pass0 N=2H / pass1 N=H 的 pad 与
//            无 pad 三态，validN 记录有效宽供 CopyOut 截断）；
//       §9.7 FillAndLogTilingData 全字段赋值 + SetBlockDim/SetTilingKey；
//       §9.8 注册链：IMPL_OP_OPTILING(GruBlockCell).Tiling(...).
//            TilingParse<GruBlockCellCompileInfo>(...)。
//   - 多核切分按 DESIGN-BRANCH-0 §2 原文读法对齐（rowsPerCore = sM、
//     coresUsed = CeilDiv(B, sM)），两读法（§9.5 负载均衡 vs §2 满行切）在
//     §4.2 矩阵 #1–9 全形态取值重合（决策依据详见 MultiCoreSplitRows 注释）。
//
// OPERATOR NAME VARIANTS:
//   PascalCase   : GruBlockCell   — IMPL_OP_OPTILING、函数名后缀
//   snake_case   : gru_block_cell  — 文件名
//   UPPER_SNAKE  : GRU_BLOCK_CELL  — GET_TPL_TILING_KEY 宏
//
// =============================================================================

#include "register/op_def_registry.h"             // IMPL_OP_OPTILING, OP_ADD
#include "op_common/log/log.h"                    // OP_LOGE, OP_LOGI, OP_CHECK_NULL_WITH_CONTEXT
#include "op_common/op_host/util/platform_util.h" // PlatformAscendC（含 tiling/platform/platform_ascendc.h）
#include "../../op_kernel/arch35/gru_block_cell_tiling_struct.h" // GruBlockCellTilingData（DESIGN §7）
#include "../../op_kernel/arch35/gru_block_cell_struct.h" // GRU_BLOCK_CELL_TPL_FP32 / GET_TPL_TILING_KEY（DESIGN §6）
#include "gru_block_cell_tiling_arch35.h"                 // GruBlockCellCompileInfo

#include <algorithm>

namespace optiling {

// ---------------------------------------------------------------------------
// gru_block_cell helpers — DESIGN §9 切分公式（fp32-only 单分支 tilingKey=0）
// ---------------------------------------------------------------------------
namespace gru_block_cell {

// 输入数量（DESIGN §2.1：x/hPrev/wRu/wC/bRu/bC，均 REQUIRED）
constexpr size_t INPUT_NUM = 6;
// M 分形 16 对齐（DESIGN §9.5 alignM / Branch-0 §2）
constexpr int64_t ALIGN_M = 16;
// Mmad baseN=16 对齐：H<16 小 N pad（DESIGN §6/§8，运行时参数不进 tilingKey）
constexpr int64_t ALIGN_N = 16;
// 每核行数下限（M 分形保底 16 行，H 无上限机理的兜底）
constexpr int64_t MIN_ROWS_PER_CORE = 16;
// fp32 元素字节数
constexpr int64_t BYTES_PER_FP32 = 4;
// §9.1 P 结论表的激活平面数（r/u/hr/hp/t1 共 5 个 [sM,H] plane，S5-S6 峰值）
constexpr int64_t ACT_PLANE_NUM = 5;
// [V6] 片上容量上限（dav_3510，kernel 侧 CAP_L0C/UB_AVAIL 同源；int64_t
// 承载，if 比较与 OP_LOGE %ld 实参两处复用，保证占位符类型逐位一致）
constexpr int64_t AIV_UB_BYTES = 196608;      // AIV UB（DESIGN-BRANCH-0 §4：arch35 196608B）
constexpr int64_t UB_RESERVE_BYTES = 1024;    // UB 预留对齐余量（kernel 侧 UB_RESERVE_BYTES 同值）
constexpr int64_t L0C_CAP_BYTES = 256 * 1024; // L0C（CO1 满幅 16×nAl×4B）
constexpr int64_t L1_CAP_BYTES = 512 * 1024;  // L1
constexpr int64_t UB_CAP_BYTES = AIV_UB_BYTES - UB_RESERVE_BYTES; // AIV UB（预留 1KB）
// ---- [V6] CheckHiddenUbCapacity 公式常量（与 kernel 侧 gru::/Layout 常量同源
//      同界：kernel Layout 为权威实现，本 gate 复刻其足迹公式做 host 前置拒绝，
//      改动须双侧同步）----
constexpr int64_t HP_ALIGN_ELEMS = 8;        // kernel padHidden 对齐粒度（gru::C0F，fp32 C0=8 元素）
constexpr int64_t NAL_ALIGN_FRACTAL = 16;    // kernel nAl 对齐粒度（gru::CUBE_BLOCK 分形边长）
constexpr int64_t L0C_SINGLE_SLICE_N = 4096; // L0C 满幅单片 N 域界（16 行分形×4096×4B=256KB）
constexpr int64_t FRACTAL_MIN_ROWS = 16;     // mChunk=2 下限时的行分形（CeilAlign(2,16)）
constexpr int64_t KGROUP_X_ELEMS = 16;       // split-K x 段组宽（kernel Layout kgX 恒 16）
constexpr int64_t BIAS_TABLE_NUM = 3;        // 宽路 bias 全宽表数（r/u/c 三张）
constexpr int64_t BTILE_BYTES = 64 * 1024;   // B 权重片驻槽（[kc,nSlice] 恒 64KB）
constexpr int64_t BT_ALIGN_BYTES = 64;       // BT 表突发对齐（gru::BT_ALIGN）
constexpr int64_t UB_PLANE_NUM_WIDE = 8;     // 宽路静态 UB 平面数（kernel STATIC_PLANE_NUM）
constexpr int64_t UB_PLANE_NUM_SEG = 6;      // segScratch 路全宽平面数
constexpr int64_t SEG_SCRATCH_NUM = 3;       // 行段宽 scratch 数（t1/t2/t3）
constexpr int64_t SEG_ROW_ELEMS = 2048;      // 行段宽上限（kernel VEC_SEG_SCRATCH）
constexpr int64_t BITS_PER_BYTE = 8;         // msk 位图换算（1 bit/元素）

inline int64_t CeilDiv(int64_t a, int64_t b) { return (a + b - 1) / b; }

inline int64_t AlignUp(int64_t v, int64_t f) { return CeilDiv(v, f) * f; }

inline int64_t AlignDown(int64_t v, int64_t f) { return (v / f) * f; }

// ---------------------------------------------------------------------------
// CheckDtypeAllFp32 — [V1] dtype gate（§9.3 / §8 分支判定）
//
// 6 输入 dtype 一致且全 fp32（§2.2 唯一组合）；非 fp32 / 混合 dtype 报
// "dtype mismatch" 并拒绝（GRAPH_FAILED）。fp32-only 单档：tilingKey 恒 0。
// dtype 经 context->GetInputDesc（CompileTimeTensorDesc）
// 获取，不再走 GetInputTensor（TilingContext 按条款口径仅经 GetInputTensor
// 暴露 tiling 数据依赖 Tensor，非数据依赖时其 desc 有效性无框架保证）。
// ---------------------------------------------------------------------------
static bool CheckDtypeAllFp32(gert::TilingContext* context)
{
    for (size_t i = 0; i < INPUT_NUM; ++i) {
        const auto* inputDesc = context->GetInputDesc(i);
        if (inputDesc == nullptr) {
            OP_LOGE(context->GetNodeName(), "input[%zu] desc is null", i);
            return false;
        }
        if (inputDesc->GetDataType() != ge::DT_FLOAT) {
            OP_LOGE(context->GetNodeName(), "dtype mismatch: input[%zu] must be fp32, cur dtype=%d", i,
                    static_cast<int32_t>(inputDesc->GetDataType()));
            return false;
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// CheckFormatAllNd — [V2] format gate（§9.3）
//
// 全输入 ND（OpDef 仅声明 ND，此处 tiling 期防御性复检，origin/storage 双查）。
// format 与 dtype 同一 API 风险根，一并迁移至
// GetInputDesc（CompileTimeTensorDesc::GetStorageFormat/GetOriginFormat）。
// ---------------------------------------------------------------------------
static bool CheckFormatAllNd(gert::TilingContext* context)
{
    for (size_t i = 0; i < INPUT_NUM; ++i) {
        const auto* inputDesc = context->GetInputDesc(i);
        if (inputDesc == nullptr) {
            OP_LOGE(context->GetNodeName(), "input[%zu] desc is null", i);
            return false;
        }
        if (inputDesc->GetStorageFormat() != ge::FORMAT_ND || inputDesc->GetOriginFormat() != ge::FORMAT_ND) {
            OP_LOGE(context->GetNodeName(), "format not supported: input[%zu] must be ND, storage=%d origin=%d", i,
                    static_cast<int32_t>(inputDesc->GetStorageFormat()),
                    static_cast<int32_t>(inputDesc->GetOriginFormat()));
            return false;
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// CheckShapeAndGetDims — [V3][V4][V5] rank / dims / shape 七条布局校验
//
// §9.3 校验顺序的 rank/dims/shape 段（§3.1 七条同源）：
//   [V3] x/hPrev/wRu/wC rank=2，bRu/bC rank=1；
//   [V4] B/I/H >= 1（空 tensor 拒绝，§2.4）且 <= 2^31−1（int64→uint32 窄化
//        回绕防线，见 tiling_struct.h GRU_BLOCK_CELL_MAX_DIM；DESIGN §2.4
//        声明域 B∈[1,2^31−1]）；
//   [V5] dim0(x)==dim0(hPrev)、wRu==[I+H,2H]、wC==[I+H,H]、bRu==[2H]、bC==[H]。
// 校验通过后回填 batchSize（x.dim0）/ inputSize（x.dim1）/ hiddenSize（hPrev.dim1）。
//
// bRu/bC rank-2 [1,N] 广播视图（spec rank_range [1,2]）维持拒绝的依据（实测
//   登记）：InferShape 已放行 rank2 dim0==1，但 GEIR 在线图路对 rank-2 size-1
//   视图输入的投递存在框架层缺陷——tiling 放行后 pass1（c/h）数值损坏而
//   pass0（r/u）正常，且与 bias 取值无关（零偏置仍错、hPrev=0 仍错、wC=0
//   恢复），仅改输入声明形状即可复现/消失；原版 kernel 加同样放行亦逐位复现
//   （非实现层引入）。在本 gate 放行 = 把干净 GRAPH_FAILED 拒绝变成静默错数，
//   严格更差，故维持 rank1 拒绝，待框架侧裁定后再放开（放开时 [1,N] 与 [N]
//   ND 连续存储逐字节同布局，kernel 平表读取无需改动）。
// ---------------------------------------------------------------------------
static bool CheckShapeAndGetDims(gert::TilingContext* context, int64_t& batchSize, int64_t& inputSize,
                                 int64_t& hiddenSize)
{
    const gert::StorageShape* shapes[INPUT_NUM] = {nullptr};
    for (size_t i = 0; i < INPUT_NUM; ++i) {
        shapes[i] = context->GetInputShape(i);
        if (shapes[i] == nullptr) {
            OP_LOGE(context->GetNodeName(), "input[%zu] shape is null", i);
            return false;
        }
    }
    // [V3] rank：x/hPrev/wRu/wC rank=2
    for (size_t i = 0; i < 4; ++i) {
        if (shapes[i]->GetStorageShape().GetDimNum() != 2) {
            OP_LOGE(context->GetNodeName(), "rank mismatch: input[%zu] must be rank 2", i);
            return false;
        }
    }
    // [V3] rank：bRu/bC rank=1（rank-2 [1,N] 广播视图的处置见上方函数头注释）
    for (size_t i = 4; i < INPUT_NUM; ++i) {
        if (shapes[i]->GetStorageShape().GetDimNum() != 1) {
            OP_LOGE(context->GetNodeName(), "rank mismatch: input[%zu] must be rank 1", i);
            return false;
        }
    }
    // [V4] dims：B/I/H >= 1 且 <= 2^31−1（窄化回绕防线 + K=I+H 加法安全）
    batchSize = shapes[0]->GetStorageShape().GetDim(0);
    inputSize = shapes[0]->GetStorageShape().GetDim(1);
    hiddenSize = shapes[1]->GetStorageShape().GetDim(1);
    if (batchSize < 1 || inputSize < 1 || hiddenSize < 1) {
        OP_LOGE(context->GetNodeName(), "invalid dims: B/I/H must be >= 1, cur B=%ld I=%ld H=%ld", batchSize, inputSize,
                hiddenSize);
        return false;
    }
    if (batchSize > GRU_BLOCK_CELL_MAX_DIM || inputSize > GRU_BLOCK_CELL_MAX_DIM) {
        OP_LOGE(context->GetNodeName(),
                "invalid dims: B/I must be <= %ld (kernel uint32 layout bound), cur B=%ld I=%ld",
                GRU_BLOCK_CELL_MAX_DIM, batchSize, inputSize);
        return false;
    }
    // [V5] shape 七条（§3.1）：dim0(x)==dim0(hPrev)
    if (shapes[1]->GetStorageShape().GetDim(0) != batchSize) {
        OP_LOGE(context->GetNodeName(), "shape mismatch: dim0(x)=%ld != dim0(hPrev)=%ld", batchSize,
                shapes[1]->GetStorageShape().GetDim(0));
        return false;
    }
    // wRu == [I+H, 2H]
    if (shapes[2]->GetStorageShape().GetDim(0) != inputSize + hiddenSize ||
        shapes[2]->GetStorageShape().GetDim(1) != 2 * hiddenSize) {
        OP_LOGE(context->GetNodeName(), "shape mismatch: wRu must be [%ld,%ld], cur [%ld,%ld]", inputSize + hiddenSize,
                2 * hiddenSize, shapes[2]->GetStorageShape().GetDim(0), shapes[2]->GetStorageShape().GetDim(1));
        return false;
    }
    // wC == [I+H, H]
    if (shapes[3]->GetStorageShape().GetDim(0) != inputSize + hiddenSize ||
        shapes[3]->GetStorageShape().GetDim(1) != hiddenSize) {
        OP_LOGE(context->GetNodeName(), "shape mismatch: wC must be [%ld,%ld], cur [%ld,%ld]", inputSize + hiddenSize,
                hiddenSize, shapes[3]->GetStorageShape().GetDim(0), shapes[3]->GetStorageShape().GetDim(1));
        return false;
    }
    // bRu == [2H]
    if (shapes[4]->GetStorageShape().GetDim(0) != 2 * hiddenSize) {
        OP_LOGE(context->GetNodeName(), "shape mismatch: bRu must be [%ld], cur [%ld]", 2 * hiddenSize,
                shapes[4]->GetStorageShape().GetDim(0));
        return false;
    }
    // bC == [H]
    if (shapes[5]->GetStorageShape().GetDim(0) != hiddenSize) {
        OP_LOGE(context->GetNodeName(), "shape mismatch: bC must be [%ld], cur [%ld]", hiddenSize,
                shapes[5]->GetStorageShape().GetDim(0));
        return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// CheckHiddenUbCapacity — [V6] kernel 片上容量 gate
//
// 复刻 op_kernel/arch35/gru_block_cell_kernel.h Layout 在 mChunk 下限（=2，
// 大 H 时 budget 归 1）下的三项片上足迹公式，超界即设备域越界（EZ9999）。
// 本 gate 把边界前移到 host 拒绝：超界 shape 得到干净 GRAPH_FAILED，而非
// 设备崩溃污染同批后续用例的执行环境（实测 EZ9999 后紧邻用例曾出现间歇性
// 数值污染）。
//
// 大 H 扩容：kernel 侧已实现 L0C N 列片（nL0c=min(nAl, 4096)，片内 K 全程
// 累加 + 按片 drain）+ bias 共享槽（sliced 时 3 张全宽表改单张 nL0c 宽槽按片
// GM 现搬）+ 行段 scratch（Hp>6088 时 t1/t2/t3/msk 降为 min(Hp,2048) 行段宽，
// 逐 (行,列段) 循环）——支持域从 H ≤ 4096 扩至片上可行域：
//   L1（最紧）：aXg(1KB) + aH(64×Hp) + b(片驻恒 64KB) + bias 槽(16KB) ≤ 512KB
//        ⇒ Hp ≤ 6896（aH 全幅 [mChunk,Hp] h⊙r 回灌槽为 pass1 A 操作数，H 方向
//        不可再分——超出须 GM workspace，DESIGN-BRANCH-0 §8「无 GM workspace」
//        禁止，属设计层裁定，非本 gate 可扩）；
//   L0C：16×nL0c×4 = 256KB 恒满足（片宽由构造保证，无需检查）；
//   UB：6 全宽平面 + 3 行段 scratch(2048) + msk ≤ 196KB−1KB（Hp ≤ 6896 域内
//        恒满足，防御性保留）。
// 单片区（nAl ≤ 4096，全部既有形态）：三检查公式逐字节保持原样——既有
// 拒绝边界不变。
//
// 已知设计偏差（登记）：spec/DESIGN §2.4 声明 H∈[1,65535]，本 gate 将
// (6896,65535] 段以 GRAPH_FAILED 干净拒绝。依据：DESIGN §6/§9.4 的「H 无上限
// 机理」仅覆盖 UB 侧（sM 随 H 缩小）；pass1 的 A 操作数回灌槽 aH 为
// [mChunk,Hp] 全幅（H 方向不可分片——Mmad 需整幅 A），其 L1 足迹 64×Hp 与
// sM 无关，Hp>6896 必然击穿 512KB L1。支持该段须 GM workspace 中转（违反
// DESIGN-BRANCH-0 §8）或 N 方向分片多轮回灌的握手重构（设计层裁定）。
// ---------------------------------------------------------------------------
static bool CheckHiddenUbCapacity(gert::TilingContext* context, int64_t hiddenSize)
{
    const int64_t hp = gru_block_cell::AlignUp(hiddenSize, HP_ALIGN_ELEMS); // kernel padHidden
    const int64_t nAl = gru_block_cell::AlignUp(hp, NAL_ALIGN_FRACTAL);     // kernel nAl
    if (nAl <= L0C_SINGLE_SLICE_N) {
        // 单片区（kernel nL0c == nAl）：原三检查，逐字节保持
        // L0C（CO1 满幅 N 列）：mChunk 下限 2 → CeilAlign(2,16)=16 行分形
        const int64_t l0cBytes = FRACTAL_MIN_ROWS * nAl * BYTES_PER_FP32;
        // L1（A1）：aXg + aH + b(片驻) + bias×3（全宽表）
        const int64_t aXgBytes = CeilDiv(KGROUP_X_ELEMS, HP_ALIGN_ELEMS) * FRACTAL_MIN_ROWS * HP_ALIGN_ELEMS *
                                 BYTES_PER_FP32; // CeilDiv(kgX=16,8)×rowsAl(16)×C0F(8)×4B
        const int64_t aHBytes = CeilDiv(hp, HP_ALIGN_ELEMS) * FRACTAL_MIN_ROWS * HP_ALIGN_ELEMS *
                                BYTES_PER_FP32; // CeilDiv(Hp,8)×16×8×4
        const int64_t bBytes = BTILE_BYTES;     // [kc, nSlice] 片驻恒 64KB
        const int64_t biasBytes = BIAS_TABLE_NUM * gru_block_cell::AlignUp(nAl * BYTES_PER_FP32, BT_ALIGN_BYTES);
        const int64_t l1Bytes = aXgBytes + aHBytes + bBytes + biasBytes;
        // UB（per AIV）：8 平面 + msk（1 bit/元素 → hp/8 字节，C0F 字节对齐）
        const int64_t ubBytes = UB_PLANE_NUM_WIDE * BYTES_PER_FP32 * hp +
                                gru_block_cell::AlignUp(hp / BITS_PER_BYTE, HP_ALIGN_ELEMS);

        if (l0cBytes > L0C_CAP_BYTES) {
            OP_LOGE(context->GetNodeName(),
                    "hidden size %ld exceeds kernel L0C capacity: 16*%ld*4=%ld > %ld (nAl=%ld; "
                    "L0C full-N layout caps Hp at 4096, H/N-direction slicing required, see "
                    "gru_block_cell_kernel.h Layout)",
                    hiddenSize, nAl, l0cBytes, L0C_CAP_BYTES, nAl);
            return false;
        }
        if (l1Bytes > L1_CAP_BYTES || ubBytes > UB_CAP_BYTES) {
            OP_LOGE(context->GetNodeName(),
                    "hidden size %ld exceeds kernel on-chip capacity: L1=%ld (cap %ld) UB=%ld (cap %ld)", hiddenSize,
                    l1Bytes, L1_CAP_BYTES, ubBytes, UB_CAP_BYTES);
            return false;
        }
        return true;
    }
    // 列片区（大 H 扩容路径，kernel sliced==true：nL0c=4096、bias 槽、
    //   segScratch 由 Hp>6088 触发）：mChunk=2（budget14=1）→ mAligned=16 恒成立
    const int64_t aXgBytes = CeilDiv(KGROUP_X_ELEMS, HP_ALIGN_ELEMS) * FRACTAL_MIN_ROWS * HP_ALIGN_ELEMS *
                             BYTES_PER_FP32; // CeilDiv(kgX=16,8)×rowsAl(16)×C0F(8)×4B
    const int64_t aHBytes = CeilDiv(hp, HP_ALIGN_ELEMS) * FRACTAL_MIN_ROWS * HP_ALIGN_ELEMS *
                            BYTES_PER_FP32; // CeilDiv(Hp,8)×16×8×4 = 64×Hp
    const int64_t bBytes = BTILE_BYTES;     // [kc, nSlice=1024] 片驻恒 64KB
    const int64_t biasSlotBytes = gru_block_cell::AlignUp(L0C_SINGLE_SLICE_N * BYTES_PER_FP32,
                                                          BT_ALIGN_BYTES); // BtElems(nL0c=4096)×4
    const int64_t l1Bytes = aXgBytes + aHBytes + bBytes + biasSlotBytes;
    // UB（per AIV，rowsMax=1）：6 全宽平面 + 3 行段 scratch(min(Hp,2048)) + msk
    const int64_t segRow = (hp < SEG_ROW_ELEMS) ? hp : SEG_ROW_ELEMS; // 大 H 域 hp>4096 → 恒 2048
    const int64_t ubBytes = UB_PLANE_NUM_SEG * BYTES_PER_FP32 * hp + SEG_SCRATCH_NUM * BYTES_PER_FP32 * segRow +
                            gru_block_cell::AlignUp(segRow / BITS_PER_BYTE, HP_ALIGN_ELEMS);
    if (l1Bytes > L1_CAP_BYTES || ubBytes > UB_CAP_BYTES) {
        OP_LOGE(context->GetNodeName(),
                "hidden size %ld exceeds kernel on-chip capacity (sliced path): L1=%ld (cap %ld) "
                "UB=%ld (cap %ld); on-chip domain caps Hp at 6896 (aH full-width feedback tile, "
                "DESIGN-BRANCH-0 §8 no-GM-workspace), beyond requires design ruling",
                hiddenSize, l1Bytes, L1_CAP_BYTES, ubBytes, UB_CAP_BYTES);
        return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// ReadPlatform — 平台信息（§9.9 GetPlatformInfo arch35）
//
// coreNum 取 Cube（AIC）核数：Branch-0 §2「coresUsed ≤ Cube 核数」——
// __mix__(1,2) 下 blockDim 以 AIC 块为单位（1 AIC : 2 AIV 由固有配比承载）。
// ubSize 为 AIV 侧可用 UB 字节数（Branch-0 §4：arch35 196608B 量级）。
// ---------------------------------------------------------------------------
static bool ReadPlatform(gert::TilingContext* context, int64_t& coreNum, int64_t& ubSize)
{
    fe::PlatFormInfos* platformInfo = context->GetPlatformInfo();
    if (platformInfo == nullptr) {
        OP_LOGE(context->GetNodeName(), "platform info is null");
        return false;
    }
    auto platform = platform_ascendc::PlatformAscendC(platformInfo);
    uint64_t ubSizeU64 = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSizeU64);
    coreNum = static_cast<int64_t>(platform.GetCoreNumAic());
    ubSize = static_cast<int64_t>(ubSizeU64);
    return true;
}

// ---------------------------------------------------------------------------
// ComputeRowsPerCoreByUbBudget — §9.4 UB 预算反推每核行数 sM（fp32 唯一路径）
//
//   perRowBytes = (ruBar drain 2H + cBar drain H + 5 激活平面 H) × fp32 字节
//               = 32H（§9.1 P 结论表 S5-S6 峰值工作集）
//   sM = max(16, min(B, AlignDown(ubSize / perRowBytes, 16)))
// （M 分形 16 对齐 + 16 行下限；H 增大 → sM 自动缩小，H 无上限的机理）
// ---------------------------------------------------------------------------
static int64_t ComputeRowsPerCoreByUbBudget(int64_t batchSize, int64_t hiddenSize, int64_t ubSize)
{
    const int64_t perRowBytes = (2 * hiddenSize + hiddenSize + ACT_PLANE_NUM * hiddenSize) * BYTES_PER_FP32; // = 32H
    const int64_t sMub = AlignDown(ubSize / perRowBytes, ALIGN_M);
    return std::max(MIN_ROWS_PER_CORE, std::min(batchSize, sMub));
}

// ---------------------------------------------------------------------------
// MultiCoreSplitRows — 分支 0 多核切分（DESIGN-BRANCH-0 §2「具体切分计算」
// 原文读法，batch 行切，块间零跨核栅栏）：
//
//   rowsPerCore = sM                       // 每核取 §9.4 UB 预算反推的满行数
//   coresUsed   = CeilDiv(B, sM)           // ≤ Cube 核数；B < cores 时自然收缩
//   rowsTail    = B - (coresUsed - 1) * sM // 尾核行数（可能 < sM，CopyOut 按 work 截断）
//
// 超时根因修复（coresUsed 钳位）：§2 注记「coresUsed ≤ Cube 核数」在
//   B > coreNum×sM 区域被裸公式 CeilDiv(B, sM) 违反（B=8083/sM=16 → blockDim=506
//   ≫ 28 物理 cluster）。GEIR 图模式在 SetScheduleMode(1)（MIX batch 派发，
//   跨核握手正确性所必需）下，超配块使 AIC/AIV batch 无法全量常驻
//   28 cluster → 跨核握手停摆（实测 NPU util 99% / Aicore 0%，>300s 零前进；
//   同 tiling 经 kernel 直启通路 24.6s PASS 佐证 kernel 本身健康）。修复：
//   raw 超核时钳位到 coreNum 并把行重均衡到 rowsPerCore = CeilAlign(CeilDiv(B,
//   coreNum), 16)（≥ sM；kernel 侧按 mChunk 核内再切，UB/L1 预算只看 mChunk，
//   不受 rowsPerCore 影响）；CeilAlign 膨胀可能使实际核数回缩，故以
//   CeilDiv(B, rowsPerCore) 收敛。raw ≤ coreNum 时与 §2 原式逐位一致（TilingUT
//   37 例全在此域，取值不变）。
//
// 公式对齐说明：§9.5 伪码 "CeilAlign(B / coreNum, alignM)" 的 ceil-division
//   负载均衡读法 min(AlignUp(CeilDiv(B, coreNum), 16), sM) 与 §2 满行切读法在
//   §4.2 全矩阵 #1–9 及公共 UT 全部正向形态上取值重合，但在 B < coreNum×sM
//   且负载均衡值 < sM 的一般区域分叉（如 B=64/H=64：负载均衡 4 核×16 行 vs
//   §2 1 核×96 行）。Branch-0 §2 为分支切分的权威公式（§3「B 超单核容量时
//   多核并行承担，核内无 tile 循环」同源），故以设计为准取 §2 读法：切分仅由
//   (B, H, ubSize) 决定，coreNum 不参与（§9.10 确定性：同 shape 切分为纯函数）。
//   B=1 时 coresUsed=1 单核兜底（B >= 1 由 [V4] gate 保证，除零/负行数不可达）；
//   H 维不参与分核（串行依赖在步内不在行间）。
// ---------------------------------------------------------------------------
struct RowSplit {
    int64_t rowsPerCore; // 每核主行数（= sM，对齐到 16 的 M 分形）
    int64_t rowsTail;    // 尾核行数
    int64_t coresUsed;   // 实际启用核数（blockDim）
};

static RowSplit MultiCoreSplitRows(int64_t batchSize, int64_t sM, int64_t coreNum)
{
    RowSplit r;
    const int64_t aicNum = (coreNum < 1) ? 1 : coreNum; // 平台查询防御（除零/空核）
    const int64_t rawCores = CeilDiv(batchSize, sM);
    if (rawCores <= aicNum) {
        r.rowsPerCore = sM;     // §2: rowsPerCore = sM
        r.coresUsed = rawCores; // §2: coresUsed = ceil(B / sM)
    } else {
        // 钳位分支：重均衡行数后按 §2 同式收敛尾核
        r.rowsPerCore = AlignUp(CeilDiv(batchSize, aicNum), ALIGN_M);
        r.coresUsed = CeilDiv(batchSize, r.rowsPerCore);
    }
    r.rowsTail = batchSize - (r.coresUsed - 1) * r.rowsPerCore; // §2: 尾核行数
    return r;
}

} // namespace gru_block_cell

// ---------------------------------------------------------------------------
// TilingFuncGruBlockCell(context) — tiling entry point called by CANN runtime
//
// DESIGN §9.9 整体结构：异常值校验 → UB 切分（sM 预算反推）→ 多核切分
// （batch 行切）→ GEMM 两 pass tiling → FillAndLogTilingData →
// SetBlockDim + SetTilingKey（fp32-only 单档 key=0）。
//
// Parameters:
//   context — TilingContext with input shapes, platform info, etc.
//
// Returns: ge::graphStatus
// ---------------------------------------------------------------------------
static ge::graphStatus TilingFuncGruBlockCell(gert::TilingContext* context)
{
    // arch35 TilingFunc 入口日志（runtime 调度路由检测钩子，plog INFO 可见）
    OP_LOGI(context->GetNodeName(), "Enter TilingFuncGruBlockCell");
    // ---- §9.3 五道校验 gate：dtype → format → rank/dims → shape（非法 → 拒绝）----
    if (!gru_block_cell::CheckDtypeAllFp32(context)) {
        return ge::GRAPH_FAILED;
    }
    if (!gru_block_cell::CheckFormatAllNd(context)) {
        return ge::GRAPH_FAILED;
    }
    int64_t batchSize = 0;
    int64_t inputSize = 0;
    int64_t hiddenSize = 0;
    if (!gru_block_cell::CheckShapeAndGetDims(context, batchSize, inputSize, hiddenSize)) {
        return ge::GRAPH_FAILED;
    }
    if (!gru_block_cell::CheckHiddenUbCapacity(context, hiddenSize)) {
        return ge::GRAPH_FAILED;
    }

    // ---- [V7] 声明输出 shape 冲突拒绝（对齐 InferShape 侧 DeclaredShapeConflict
    //      先例，图模式输出描述符校验语义）：TilingContext::GetOutputShape 为
    //      在线流程中 tiling 期可见的输出 shape 末端核验点（origin/storage 双查）；
    //      声明完全具体且 ≠ [B,H] → 拒绝。实测 CANN 9.0.0 GEIR 在线流程不向本
    //      入口透传声明输出 shape（探针实验：声明 (999,999) 下 origin/storage 均
    //      未携带声明值，检查不触发——框架侧透传缺口维持登记）；本检查对透传
    //      声明 shape 的流程（aclnn 描述符/后续 GE 版本）生效，合法调用（未
    //      声明/动态/一致）不受影响。----
    for (size_t k = 0; k < 4; ++k) {
        const gert::StorageShape* os = context->GetOutputShape(k);
        if (os == nullptr) {
            continue;
        }
        const gert::Shape& st = os->GetStorageShape();
        const gert::Shape& og = os->GetOriginShape();
        auto shapeConflict = [batchSize, hiddenSize](const gert::Shape& s) {
            if (s.GetDimNum() == 0) {
                return false; // 未声明
            }
            for (size_t d = 0; d < s.GetDimNum(); ++d) {
                if (s.GetDim(d) < 0) {
                    return false; // 含未知维（动态声明）
                }
            }
            return s.GetDimNum() != 2 || s.GetDim(0) != batchSize || s.GetDim(1) != hiddenSize;
        };
        if (shapeConflict(st) || shapeConflict(og)) {
            OP_LOGE(context->GetNodeName(),
                    "shape mismatch: output[%zu] declared shape conflicts with inferred [%ld,%ld] (storage rank=%zu "
                    "origin rank=%zu)",
                    k, batchSize, hiddenSize, st.GetDimNum(), og.GetDimNum());
            return ge::GRAPH_FAILED;
        }
    }

    // ---- §9.9 GetPlatformInfo arch35：Cube 核数 + AIV 侧 UB 预算 ----
    int64_t coreNum = 0;
    int64_t ubSize = 0;
    if (!gru_block_cell::ReadPlatform(context, coreNum, ubSize)) {
        return ge::GRAPH_FAILED;
    }

    // ---- §9.4 UB 预算反推每核行数 sM ----
    const int64_t sM = gru_block_cell::ComputeRowsPerCoreByUbBudget(batchSize, hiddenSize, ubSize);

    // ---- Branch-0 §2 batch 行多核切分（rowsPerCore = sM；超核钳位见
    //      MultiCoreSplitRows 注释；尾核 / B=1 单核）----
    const gru_block_cell::RowSplit split = gru_block_cell::MultiCoreSplitRows(batchSize, sM, coreNum);

    // ---- GEMM 两 pass tiling：K = I+H（两 pass 同 K）；pass0 N=2H / pass1 N=H，
    //      pad 至 16（paddedN），validN 记录有效宽供 CopyOut 截断（三态：无 pad /
    //      pass0 pad / 双 pad）----
    const int64_t kDim = inputSize + hiddenSize;

    // ---- §9.7 FillAndLogTilingData：全字段赋值（§7 字段表）----
    GruBlockCellTilingData* td = context->GetTilingData<GruBlockCellTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, td);
    td->tilingKey = static_cast<int64_t>(GET_TPL_TILING_KEY(GRU_BLOCK_CELL_TPL_FP32)); // fp32-only 恒 0（§6）
    td->usedCoreNum = split.coresUsed;
    td->batchSize = batchSize;
    td->inputSize = inputSize;
    td->hiddenSize = hiddenSize;
    for (int64_t p = 0; p < MAX_GEMM_PASSES; ++p) {
        const int64_t rawN = (p == 0) ? 2 * hiddenSize : hiddenSize; // pass0 门控 GEMM 2H；pass1 候选 GEMM H
        td->gemm[p].m = split.rowsPerCore;
        td->gemm[p].n = gru_block_cell::AlignUp(rawN, gru_block_cell::ALIGN_N);
        td->gemm[p].k = kDim;
        td->gemm[p].validN = rawN;
        td->gemm[p].singleCoreM = split.rowsPerCore;
        td->gemm[p].mTail = split.rowsTail;
    }
    td->rowsPerCore = split.rowsPerCore;
    td->rowsTail = split.rowsTail;
    td->coreNumUsed = split.coresUsed;
    td->planeElems = split.rowsPerCore * hiddenSize;
    td->ruBarElems = split.rowsPerCore * 2 * hiddenSize;
    td->cBarElems = split.rowsPerCore * hiddenSize;
    td->wRuL1Elems = kDim * 2 * hiddenSize;
    td->wCL1Elems = kDim * hiddenSize;
    td->btRuElems = 2 * hiddenSize;
    td->btCElems = hiddenSize;

    OP_LOGI(context->GetNodeName(),
            "[GruBlockCell] B=%ld I=%ld H=%ld cores=%ld rowsPerCore=%ld tail=%ld sM=%ld K=%ld padN0=%ld padN1=%ld "
            "planeElems=%ld ub=%ld coreNum=%ld",
            td->batchSize, td->inputSize, td->hiddenSize, td->coreNumUsed, td->rowsPerCore, td->rowsTail, sM, kDim,
            td->gemm[0].n, td->gemm[1].n, td->planeElems, ubSize, coreNum);

    // ---- §9.7 SetBlockDim + SetTilingKey（fp32-only 单档，AIC:AIV=1:2 由
    //      __mix__(1,2) 固有配比承载）。setter 返回值逐个校验，失败即拒绝
    //      （tiling output 槽位缺失时静默继续会导致 blockDim/tilingKey 未写入
    //      的错误状态）。----
    if (context->SetBlockDim(static_cast<uint32_t>(split.coresUsed)) != ge::GRAPH_SUCCESS) {
        OP_LOGE(context->GetNodeName(), "failed to set block dim");
        return ge::GRAPH_FAILED;
    }
    if (context->SetTilingKey(GET_TPL_TILING_KEY(GRU_BLOCK_CELL_TPL_FP32)) != ge::GRAPH_SUCCESS) {
        OP_LOGE(context->GetNodeName(), "failed to set tiling key");
        return ge::GRAPH_FAILED;
    }

    // ---- 批调度模式（MIX 跨核握手加固）。kernel 侧 CubeSignalVec/
    //      VecSignalCube 的跨核 wait 仅在 AIC 与其 2 AIV 作为 batch 派发时严格
    //      成立（实测：批调度关闭约 6% 概率挂死、开启后 240 次零挂死；本算子
    //      每个 m-chunk 骑 2 轮握手，保险值得这一行）。不改 TilingData 任何
    //      字段。失败必须拒绝而非静默继续——批调度未生效时 MIX 跨核握手按上述
    //      实测表现为运行时挂死，非可诊断报错。----
    if (context->SetScheduleMode(1U) != ge::GRAPH_SUCCESS) {
        OP_LOGE(context->GetNodeName(),
                "failed to set schedule mode (batch mode required for MIX cross-core handshake)");
        return ge::GRAPH_FAILED;
    }

    // Branch-0 §8：无 GM workspace（中间量全走片上：L1 常驻 + UB drain + UB→L1 回灌）
    size_t* workspaces = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, workspaces);
    workspaces[0] = 0;
    return ge::GRAPH_SUCCESS;
}

// ---------------------------------------------------------------------------
// TilingPrepareForGruBlockCell(context) — compile-time preparation
//
// This function is called during graph compilation (before runtime tiling).
// It populates the GruBlockCellCompileInfo struct with platform hardware info
// (core count, UB size) so the tiling function doesn't need to query it repeatedly.
//
// Parameters:
//   context — TilingParseContext used during graph compilation
//
// Returns: ge::graphStatus
// ---------------------------------------------------------------------------
ge::graphStatus TilingPrepareForGruBlockCell(gert::TilingParseContext* context)
{
    fe::PlatFormInfos* platformInfo = context->GetPlatformInfo();
    auto compileInfo = context->GetCompiledInfo<GruBlockCellCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);
    auto ap = platform_ascendc::PlatformAscendC(platformInfo);
    compileInfo->coreNum = ap.GetCoreNumAiv();
    ap.GetCoreMemSize(platform_ascendc::CoreMemType::UB, compileInfo->ubSize);
    return ge::GRAPH_SUCCESS;
}

// ---------------------------------------------------------------------------
// IMPL_OP_OPTILING(GruBlockCell) — register tiling functions with CANN
// （DESIGN §9.8 Host 侧注册）
//
// .Tiling(TilingFuncGruBlockCell):
//   Registers the runtime tiling function for GruBlockCell.
//
// .TilingParse<GruBlockCellCompileInfo>(TilingPrepareForGruBlockCell):
//   Registers the compile-time preparation function with the compile info type.
//   GruBlockCellCompileInfo carries platform info from compile time to runtime.
// ---------------------------------------------------------------------------
IMPL_OP_OPTILING(GruBlockCell)
    .Tiling(TilingFuncGruBlockCell)
    .TilingParse<GruBlockCellCompileInfo>(TilingPrepareForGruBlockCell);

} // namespace optiling
