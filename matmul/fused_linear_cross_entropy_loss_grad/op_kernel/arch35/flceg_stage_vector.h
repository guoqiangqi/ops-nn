/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms of conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file flceg_stage_vector.h
 * \brief 段2：Vector 段（AIV 角色）——产出 U = P·grad[:,None] − onehot(maskedTarget)·(1−maskBit)[:,None]
 *        并物化到 GM workspace U（dtype = input dtype）。
 *
 * 高性能模式（MODE=highPerf）：P = softmaxOptional 按值原样消费（不重新归一化/再稳定化，spec 消费语义）。
 * 省显存模式（MODE=memSave，迭代二）：P 重建链——读 fwdGemm 产出的 logits stripe 槽（GM workspace
 * 双缓冲，slot = stripe%2）→ 减**给定的**全局行 max（AP-004 禁止本地重算）→ Exp（max-shift 后 ≤0，
 * 数值稳定）→ 除**给定的**全局行 sum → 行广播乘 grad → one-hot 散射减 → U 物化。数值链逐算子承袭
 * probe_memsave_fp16_int64（NPU 验证通过：Subs/Exp/Divs/Muls 标量变体族 + Cast CAST_RINT）。
 *
 * 行广播范式基线承载（DESIGN.md §3.5「行广播范式推导」）：行系数（grad/maskBit）按行批量搬入 UB，
 * 逐行以标量变体/等价链展开（广播发生在 UB 内部计算阶段；BC-4 决策链基线不触发 NDDMA/UB BRC
 * 硬件广播路径）。one-hot 行散射减为每行 1 元素定位写（结构性例外，spec formula np.clip 对齐）。
 *
 * 数据搬运纪律（api-datacopy）：DataCopyExtParams GM→UB 时 srcStride 单位=字节（GM 侧）、
 * dstStride 单位=32B 块（UB 侧）；UB→GM 镜像；blockCount=行数 ≤ rb(16) ≤ 32（DAV_3510 2D strided
 * 隐式上限钳制）；UB 侧行 pitch 16 元素对齐（fp32 行 64B / fp16·bf16 行 32B，满足 32B 硬对齐下限）。
 */

#ifndef FLCEG_STAGE_VECTOR_H
#define FLCEG_STAGE_VECTOR_H

#include "kernel_operator.h"
#include "flceg_tiling_data.h"

using namespace AscendC;

namespace flceg {

constexpr uint32_t FLCEG_ALIGN_UNIT = 16;  // 元素粒度：fp32 行 64B / fp16·bf16 行 32B，均 32B 对齐
constexpr uint32_t FLCEG_MASK_BUF_BYTES = 64;  // targetMask 行区间字节段 + slack（32B 对齐上限）

__aicore__ inline uint32_t FlcegAlignUp16(uint32_t x)
{
    return (x + FLCEG_ALIGN_UNIT - 1) / FLCEG_ALIGN_UNIT * FLCEG_ALIGN_UNIT;
}

template <typename TIn, typename TIdx>
class FlcegVectorStage {
public:
    __aicore__ inline FlcegVectorStage() {}
    __aicore__ inline void Init(const FlcegTilingData *__restrict tilingData, TPipe *pipe,
        GM_ADDR softmaxOptional, GM_ADDR grad, GM_ADDR targetMask, GM_ADDR maskedTarget,
        GM_ADDR logitsMaxOptional, GM_ADDR sumExpLogitsOptional, GM_ADDR userWorkspace);
    // 高性能模式：P 直通 softmaxOptional，逐 tile 产出 U 分片
    __aicore__ inline void ProcessHighPerf();
    // 省显存模式：消费 wave 内两个 stripe 槽（fwdGemm 已产出）→ softmax 重建 + 更新链 → U 物化
    __aicore__ inline void ProcessMemSaveWave(uint32_t wave);

private:
    __aicore__ inline void ProcessTile(uint32_t rowIdx, uint32_t colIdx);
    __aicore__ inline void ProcessMemSaveTile(uint32_t stripe, uint32_t rowIdx, uint32_t colIdx);

    const FlcegTilingData *__restrict tilingData_ = nullptr;
    TPipe *pipe_ = nullptr;
    GlobalTensor<float> softmaxGm_;        // 高性能模式 P 来源（[BT, V] FP32，只读直通）
    GlobalTensor<float> gradGm_;           // [BT] FP32
    GlobalTensor<float> lmaxGm_;           // memSave：logitsMaxOptional [BT] FP32（给定的全局行 max，AP-004）
    GlobalTensor<float> lsumGm_;           // memSave：sumExpLogitsOptional [BT] FP32（给定的全局行 sum）
    GlobalTensor<float> logitsGm_;         // memSave：fwdGemm logits 双缓冲槽（userWorkspace + wsUSize，2×[R,V] FP32）
    GlobalTensor<uint8_t> maskGm_;         // [MASK_BYTES] LSB-first 位图
    GlobalTensor<TIdx> idxGm_;              // [BT] maskedTarget 局部索引
    GlobalTensor<TIn> uGm_;                 // GM workspace U [BT, V]（dtype=input dtype）

    TQue<QuePosition::VECIN, 2> inQue_;    // softmax/logits tile FP32（双槽串行消费：tile 级 MTE2→V 事件配对）
    TQue<QuePosition::VECOUT, 2> outQue_;  // U tile（TIn）（双槽串行消费：V→MTE3 事件配对 + MTE3 排空余量）
    TBuf<> auxBuf_;                         // 行向量辅助：grad / lmax / lsum / idx / mask 字节段 / 行系数 scratch

    uint32_t bt_ = 0;
    uint32_t v_ = 0;
    uint32_t rb_ = 0;    // vecBtTile：行方向 tile
    uint32_t cb_ = 0;    // vecVTile：列方向 tile
    uint32_t rowCnt_ = 0;
    uint32_t colCnt_ = 0;
    uint32_t tileCnt_ = 0;
    uint32_t stripeRows_ = 0;   // R（memSave）
    uint32_t stripeCnt_ = 0;    // ceil(BT / R)（memSave）
    uint32_t blockIdx_ = 0;      // AIV 全局核索引（MIX 下 = block_idx * ration + sub_idx）
    uint32_t aivStride_ = 1;     // AIV 参与核总数（blockDim × ration；GetTaskRation 运行期获取）
};

template <typename TIn, typename TIdx>
__aicore__ inline void FlcegVectorStage<TIn, TIdx>::Init(const FlcegTilingData *__restrict tilingData, TPipe *pipe,
    GM_ADDR softmaxOptional, GM_ADDR grad, GM_ADDR targetMask, GM_ADDR maskedTarget,
    GM_ADDR logitsMaxOptional, GM_ADDR sumExpLogitsOptional, GM_ADDR userWorkspace)
{
    tilingData_ = tilingData;
    pipe_ = pipe;
    bt_ = static_cast<uint32_t>(tilingData->bt);
    v_ = static_cast<uint32_t>(tilingData->v);
    rb_ = tilingData->vecBtTile;
    cb_ = tilingData->vecVTile;
    rowCnt_ = tilingData->vecRowCnt;
    colCnt_ = tilingData->vecColCnt;
    tileCnt_ = tilingData->vecTileCnt;
    stripeRows_ = tilingData->stripeRows;
    stripeCnt_ = tilingData->stripeCnt;
    blockIdx_ = GetBlockIdx();

    softmaxGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(softmaxOptional));
    gradGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(grad));
    lmaxGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(logitsMaxOptional));
    lsumGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(sumExpLogitsOptional));
    maskGm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(targetMask));
    idxGm_.SetGlobalBuffer(reinterpret_cast<__gm__ TIdx *>(maskedTarget));
    uGm_.SetGlobalBuffer(reinterpret_cast<__gm__ TIn *>(userWorkspace));
    // memSave logits 双缓冲槽：布局 = [U | slot0 [R,V] FP32 | slot1 [R,V] FP32]（DESIGN §3.8）
    logitsGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(userWorkspace) +
        tilingData->wsUSize / static_cast<int64_t>(sizeof(float)));

    // 高性能模式 vector 任务在全部 AIV 间轮转分块（tile t → AIV global idx t % aivStride；
    // 轮转消除小 tile 数下 blockIdx 边界不确定性，P-1 实测定稿）
    const uint32_t blockDim = tilingData->blockDim;
    const int64_t taskRation = GetTaskRation();  // MIX 下 AIV 侧返回组内 AIV 数（AIC 侧恒 1）
    aivStride_ = blockDim * static_cast<uint32_t>(taskRation > 0 ? taskRation : 1);

    // UB 规划（DESIGN §3.9/§3.10；MIX split-core 模式下 AIV UB 与 AIC Matmul shareUbSize 同池竞争，
    // 每核 248KB 预算）：迭代三性能定稿 cb=1024（host 侧 VEC_V_TILE_MAX 钳制）→ 峰值
    // in 2×64KB + out 2×32KB + aux ~4.4KB ≈ 196KB ≤ 248KB；TQue 双槽为串行消费形态
    //（tile 间不预取，MTE3 排空余量），非双缓冲流水——迭代三复核穿刺 SB/DB 对比数据无效
    //（穿刺 SB 路径缺列块拷贝），流水机制未采纳、维持迭代二已验证串行形态
    pipe_->InitBuffer(inQue_, 2, rb_ * cb_ * sizeof(float));   // FP32 P/logits tile
    pipe_->InitBuffer(outQue_, 2, rb_ * cb_ * sizeof(TIn));    // U tile（TIn）
    const uint32_t auxBytes = rb_ * sizeof(float)              // grad 行段
        + rb_ * sizeof(float)                                   // logitsMax 行段（memSave）
        + rb_ * sizeof(float)                                   // sumExpLogits 行段（memSave）
        + rb_ * sizeof(TIdx)                                   // maskedTarget 行段
        + FLCEG_MASK_BUF_BYTES                                 // targetMask 字节段
        + cb_ * sizeof(float);                                 // 行系数 scratch（highPerf Duplicate 目标行）
    pipe_->InitBuffer(auxBuf_, auxBytes);
}

template <typename TIn, typename TIdx>
__aicore__ inline void FlcegVectorStage<TIn, TIdx>::ProcessTile(uint32_t rowIdx, uint32_t colIdx)
{
    const uint32_t rowTail = tilingData_->vecRowTail;
    const uint32_t colTail = tilingData_->vecColTail;
    const uint32_t r0 = rowIdx * rb_;
    const uint32_t rows = (rowIdx == rowCnt_ - 1) ? rowTail : rb_;
    const uint32_t c0 = colIdx * cb_;
    const uint32_t cols = (colIdx == colCnt_ - 1) ? colTail : cb_;
    const uint32_t pitch = FlcegAlignUp16(cols);  // UB 行 pitch：16 元素对齐（32B 硬对齐下限）

    // ── 批量搬入（一批多行一次 2D/1D DataCopyPad；GM 侧元素对齐即可，字节粒度 blockLen）──
    LocalTensor<float> inTile = inQue_.AllocTensor<float>();
    DataCopyExtParams inParams{static_cast<uint16_t>(rows), static_cast<uint32_t>(cols * sizeof(float)),
        static_cast<int64_t>((v_ - cols) * sizeof(float)),                // GM srcStride：字节
        static_cast<int64_t>((pitch - cols) * sizeof(float) / 32), 0};   // UB dstStride：32B 块
    DataCopyPadExtParams<float> inPad{false, 0, 0, 0.0f};
    DataCopyPad(inTile, softmaxGm_[static_cast<int64_t>(r0) * v_ + c0], inParams, inPad);

    LocalTensor<float> gradUb = auxBuf_.GetWithOffset<float>(rb_, 0);
    DataCopyExtParams gradParams{1, static_cast<uint32_t>(rows * sizeof(float)), 0, 0, 0};
    DataCopyPadExtParams<float> gradPad{false, 0, 0, 0.0f};
    DataCopyPad(gradUb, gradGm_[r0], gradParams, gradPad);

    const uint32_t idxOff = 3 * rb_ * sizeof(float);  // grad/lmax/lsum 各占 rb×4B（lmax/lsum 仅 memSave 消费）
    LocalTensor<TIdx> idxUb = auxBuf_.GetWithOffset<TIdx>(rb_, idxOff);
    DataCopyExtParams idxParams{1, static_cast<uint32_t>(rows * sizeof(TIdx)), 0, 0, 0};
    DataCopyPadExtParams<TIdx> idxPad{false, 0, 0, static_cast<TIdx>(0)};
    DataCopyPad(idxUb, idxGm_[r0], idxParams, idxPad);

    const uint32_t maskOff = idxOff + rb_ * sizeof(TIdx);
    LocalTensor<uint8_t> maskUb = auxBuf_.GetWithOffset<uint8_t>(FLCEG_MASK_BUF_BYTES, maskOff);
    const uint32_t byteStart = r0 >> 3;
    const uint32_t byteCnt = ((r0 + rows - 1) >> 3) - byteStart + 1;  // 覆盖 bit 段 [r0, r0+rows)
    DataCopyExtParams maskParams{1, byteCnt, 0, 0, 0};
    DataCopyPadExtParams<uint8_t> maskPad{false, 0, 0, 0};
    DataCopyPad(maskUb, maskGm_[byteStart], maskParams, maskPad);

    inQue_.EnQue(inTile);
    LocalTensor<float> uF32 = inQue_.DeQue<float>();  // 等 MTE2 就绪；FP32 链原位更新：u := p·g − onehot

    const uint32_t scratchOff = maskOff + FLCEG_MASK_BUF_BYTES;
    LocalTensor<float> gRow = auxBuf_.GetWithOffset<float>(cb_, scratchOff);
    for (uint32_t i = 0; i < rows; i++) {
        // 行广播乘（BC-2~BC-4 基线：行系数 UB 内部标量展开，Duplicate+Mul 等价链，逐行 1 次）
        const float g = gradUb.GetValue(i);
        Duplicate(gRow, g, pitch);
        Mul(uF32[i * pitch], uF32[i * pitch], gRow, pitch);

        // one-hot 行散射减（每行 1 元素定位写，结构性例外；LSB-first 解包，仅读前 BT 个 bit）
        int64_t idx = static_cast<int64_t>(idxUb.GetValue(i));
        idx = idx < 0 ? 0 : (idx >= static_cast<int64_t>(v_) ? static_cast<int64_t>(v_) - 1 : idx);  // np.clip
        const uint32_t globalBit = r0 + i;
        const uint8_t mbyte = maskUb.GetValue((globalBit >> 3) - byteStart);
        const float upd = 1.0f - static_cast<float>((mbyte >> (globalBit & 7)) & 1);
        if (upd != 0.0f && idx >= static_cast<int64_t>(c0) && idx < static_cast<int64_t>(c0 + cols)) {
            const uint32_t off = i * pitch + static_cast<uint32_t>(idx - static_cast<int64_t>(c0));
            uF32.SetValue(off, uF32.GetValue(off) - upd);
        }
    }
    // ── U 舍入物化：整 tile 单次向量 Cast（FP32→input dtype，CAST_RINT 就近舍入）→ 2D 写出 GM ──
    // api-pipeline 完整流水线模板：Cast（V pipe 写 outTile）后必须 EnQue 建立 V→MTE3 同步点、
    // DeQue 等 V 完成后才可发起 DataCopyPad——此前"先搬后 EnQue"的写序使 MTE3 读到未写完数据
    // （issue_20261121：rows>1 时首行丢失的直接根因，实测 BT=8 row0 未落盘而 row1-7 正确）。
    LocalTensor<TIn> outTile = outQue_.AllocTensor<TIn>();
    AscendC::Cast(outTile, uF32, RoundMode::CAST_RINT, rows * pitch);
    inQue_.FreeTensor(uF32);
    outQue_.EnQue(outTile);                             // 同步点：标记 V 侧生产完成
    LocalTensor<TIn> outReady = outQue_.DeQue<TIn>();   // 同步点：等待 V 完成后再发起 MTE3
    DataCopyExtParams outParams{static_cast<uint16_t>(rows), static_cast<uint32_t>(cols * sizeof(TIn)),
        static_cast<int64_t>((pitch - cols) * sizeof(TIn) / 32),        // UB srcStride：32B 块
        static_cast<int64_t>((v_ - cols) * sizeof(TIn)), 0};            // GM dstStride：字节
    DataCopyPad(uGm_[static_cast<int64_t>(r0) * v_ + c0], outReady, outParams);
    outQue_.FreeTensor(outReady);                       // tile 级 MTE3 排空后归还（TQue 管理）
}

template <typename TIn, typename TIdx>
__aicore__ inline void FlcegVectorStage<TIn, TIdx>::ProcessHighPerf()
{
    // 轮转分块：AIV global idx i 处理 tile i, i+aivStride_, ...（全 AIV 覆盖全部 tile）
    for (uint32_t t = blockIdx_; t < tileCnt_; t += aivStride_) {
        // tile 顺序：行优先（行系数局部性），tileId = rowIdx * colCnt_ + colIdx
        ProcessTile(t / colCnt_, t % colCnt_);
    }
}

template <typename TIn, typename TIdx>
__aicore__ inline void FlcegVectorStage<TIn, TIdx>::ProcessMemSaveTile(uint32_t stripe, uint32_t rowIdx,
    uint32_t colIdx)
{
    const uint32_t colTail = tilingData_->vecColTail;
    // stripe 内行区间：[rowIdx*rb, ...)，行数以 stripe 行数封顶（尾 stripe 行数 < R）
    const uint32_t rowsInStripe = (stripe == stripeCnt_ - 1) ?
        (bt_ - (stripeCnt_ - 1) * stripeRows_) : stripeRows_;
    const uint32_t rowInStripe = rowIdx * rb_;
    const uint32_t rows = (rowInStripe + rb_ <= rowsInStripe) ? rb_ : (rowsInStripe - rowInStripe);
    const uint32_t r0 = stripe * stripeRows_ + rowInStripe;  // 全局行号（U/logits 槽按全局行寻址）
    const uint32_t c0 = colIdx * cb_;
    const uint32_t cols = (colIdx == colCnt_ - 1) ? colTail : cb_;
    const uint32_t pitch = FlcegAlignUp16(cols);  // UB 行 pitch：16 元素对齐（32B 硬对齐下限）
    const uint32_t slot = stripe & 1U;            // 双缓冲槽 = stripe % 2
    const int64_t slotBase = static_cast<int64_t>(slot) * stripeRows_ * v_;

    // ── 批量搬入（logits tile 来自 fwdGemm 产出的 GM 槽；行向量辅助同高性能模式）──
    LocalTensor<float> inTile = inQue_.AllocTensor<float>();
    DataCopyExtParams inParams{static_cast<uint16_t>(rows), static_cast<uint32_t>(cols * sizeof(float)),
        static_cast<int64_t>((v_ - cols) * sizeof(float)),                // GM srcStride：字节（槽行 stride=V）
        static_cast<int64_t>((pitch - cols) * sizeof(float) / 32), 0};   // UB dstStride：32B 块
    DataCopyPadExtParams<float> inPad{false, 0, 0, 0.0f};
    DataCopyPad(inTile, logitsGm_[slotBase + static_cast<int64_t>(rowInStripe) * v_ + c0], inParams, inPad);

    LocalTensor<float> gradUb = auxBuf_.GetWithOffset<float>(rb_, 0);
    DataCopyExtParams gradParams{1, static_cast<uint32_t>(rows * sizeof(float)), 0, 0, 0};
    DataCopyPadExtParams<float> gradPad{false, 0, 0, 0.0f};
    DataCopyPad(gradUb, gradGm_[r0], gradParams, gradPad);

    const uint32_t lmaxOff = rb_ * sizeof(float);
    LocalTensor<float> lmaxUb = auxBuf_.GetWithOffset<float>(rb_, lmaxOff);
    DataCopyExtParams lmaxParams{1, static_cast<uint32_t>(rows * sizeof(float)), 0, 0, 0};
    DataCopyPadExtParams<float> lmaxPad{false, 0, 0, 0.0f};
    DataCopyPad(lmaxUb, lmaxGm_[r0], lmaxParams, lmaxPad);

    const uint32_t lsumOff = lmaxOff + rb_ * sizeof(float);
    LocalTensor<float> lsumUb = auxBuf_.GetWithOffset<float>(rb_, lsumOff);
    DataCopyExtParams lsumParams{1, static_cast<uint32_t>(rows * sizeof(float)), 0, 0, 0};
    DataCopyPadExtParams<float> lsumPad{false, 0, 0, 0.0f};
    DataCopyPad(lsumUb, lsumGm_[r0], lsumParams, lsumPad);

    const uint32_t idxOff = lsumOff + rb_ * sizeof(float);
    LocalTensor<TIdx> idxUb = auxBuf_.GetWithOffset<TIdx>(rb_, idxOff);
    DataCopyExtParams idxParams{1, static_cast<uint32_t>(rows * sizeof(TIdx)), 0, 0, 0};
    DataCopyPadExtParams<TIdx> idxPad{false, 0, 0, static_cast<TIdx>(0)};
    DataCopyPad(idxUb, idxGm_[r0], idxParams, idxPad);

    const uint32_t maskOff = idxOff + rb_ * sizeof(TIdx);
    LocalTensor<uint8_t> maskUb = auxBuf_.GetWithOffset<uint8_t>(FLCEG_MASK_BUF_BYTES, maskOff);
    const uint32_t byteStart = r0 >> 3;
    const uint32_t byteCnt = ((r0 + rows - 1) >> 3) - byteStart + 1;  // 覆盖 bit 段 [r0, r0+rows)
    DataCopyExtParams maskParams{1, byteCnt, 0, 0, 0};
    DataCopyPadExtParams<uint8_t> maskPad{false, 0, 0, 0};
    DataCopyPad(maskUb, maskGm_[byteStart], maskParams, maskPad);

    inQue_.EnQue(inTile);
    LocalTensor<float> uF32 = inQue_.DeQue<float>();  // 等 MTE2 就绪；FP32 链原位重建：u := exp(l−max)/sum·g − onehot

    for (uint32_t i = 0; i < rows; i++) {
        // 省显存 softmax 重建链（FP32 语义，probe_memsave_fp16_int64 NPU 验证形态）：
        // sub 给定全局 max（AP-004 禁本地重算）→ exp（max-shift 后 ≤0）→ div 给定全局 sum → 乘 grad
        const float mx = lmaxUb.GetValue(i);
        const float sm = lsumUb.GetValue(i);
        const float g = gradUb.GetValue(i);
        Subs(uF32[i * pitch], uF32[i * pitch], mx, cols);
        Exp(uF32[i * pitch], uF32[i * pitch], static_cast<int32_t>(cols));
        Divs(uF32[i * pitch], uF32[i * pitch], sm, cols);
        Muls(uF32[i * pitch], uF32[i * pitch], g, cols);

        // one-hot 行散射减（每行 1 元素定位写，结构性例外；LSB-first 解包，仅读前 BT 个 bit）
        int64_t idx = static_cast<int64_t>(idxUb.GetValue(i));
        idx = idx < 0 ? 0 : (idx >= static_cast<int64_t>(v_) ? static_cast<int64_t>(v_) - 1 : idx);  // np.clip
        const uint32_t globalBit = r0 + i;
        const uint8_t mbyte = maskUb.GetValue((globalBit >> 3) - byteStart);
        const float upd = 1.0f - static_cast<float>((mbyte >> (globalBit & 7)) & 1);
        if (upd != 0.0f && idx >= static_cast<int64_t>(c0) && idx < static_cast<int64_t>(c0 + cols)) {
            const uint32_t off = i * pitch + static_cast<uint32_t>(idx - static_cast<int64_t>(c0));
            uF32.SetValue(off, uF32.GetValue(off) - upd);
        }
    }

    // ── U 舍入物化：整 tile 单次向量 Cast（FP32→input dtype，CAST_RINT 就近舍入）→ 2D 写出 GM ──
    // V→MTE3 同步纪律同 ProcessTile（issue_20261121 根因 2：Cast 后必须 EnQue/DeQue 建立同步点）
    LocalTensor<TIn> outTile = outQue_.AllocTensor<TIn>();
    AscendC::Cast(outTile, uF32, RoundMode::CAST_RINT, rows * pitch);
    inQue_.FreeTensor(uF32);
    outQue_.EnQue(outTile);                             // 同步点：标记 V 侧生产完成
    LocalTensor<TIn> outReady = outQue_.DeQue<TIn>();   // 同步点：等待 V 完成后再发起 MTE3
    DataCopyExtParams outParams{static_cast<uint16_t>(rows), static_cast<uint32_t>(cols * sizeof(TIn)),
        static_cast<int64_t>((pitch - cols) * sizeof(TIn) / 32),        // UB srcStride：32B 块
        static_cast<int64_t>((v_ - cols) * sizeof(TIn)), 0};            // GM dstStride：字节
    DataCopyPad(uGm_[static_cast<int64_t>(r0) * v_ + c0], outReady, outParams);
    outQue_.FreeTensor(outReady);                       // tile 级 MTE3 排空后归还（TQue 管理）
}

template <typename TIn, typename TIdx>
__aicore__ inline void FlcegVectorStage<TIn, TIdx>::ProcessMemSaveWave(uint32_t wave)
{
    // wave w 消费 stripe {2w, 2w+1}（fwdGemm 段已产出至槽 0/1；段间 SyncAll 保证全量就绪）。
    // tile 任务 = 两 stripe 的 [行块 × 列块] 并集，在全部 AIV 间轮转分块（P-1 定稿映射）。
    const uint32_t s0 = wave * 2;
    const uint32_t s1 = s0 + 1;
    const bool hasS1 = s1 < stripeCnt_;
    const uint32_t tailRows = bt_ - (stripeCnt_ - 1) * stripeRows_;  // 尾 stripe 行数（< R）
    const uint32_t rows0 = (s0 == stripeCnt_ - 1) ? tailRows : stripeRows_;
    const uint32_t rows1 = hasS1 ? ((s1 == stripeCnt_ - 1) ? tailRows : stripeRows_) : 0;
    const uint32_t rowBlocks0 = (rows0 + rb_ - 1) / rb_;
    const uint32_t rowBlocks1 = hasS1 ? (rows1 + rb_ - 1) / rb_ : 0;
    const uint32_t tiles0 = rowBlocks0 * colCnt_;
    const uint32_t totalTiles = tiles0 + rowBlocks1 * colCnt_;

    for (uint32_t t = blockIdx_; t < totalTiles; t += aivStride_) {
        if (t < tiles0) {
            ProcessMemSaveTile(s0, t / colCnt_, t % colCnt_);
        } else {
            const uint32_t u = t - tiles0;
            ProcessMemSaveTile(s1, u / colCnt_, u % colCnt_);
        }
    }
}

}  // namespace flceg

#endif  // FLCEG_STAGE_VECTOR_H
