/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file unsorted_segment_prod_tiling.h
 * \brief unsorted_segment_prod_tiling
 */

#ifndef UNSORTED_SEGMENT_PROD_TILING_H
#define UNSORTED_SEGMENT_PROD_TILING_H

#include "index/unsorted_segment_common/op_host/arch35/unsorted_segment_tiling_common.h"
#include "index/unsorted_segment_common/op_host/arch35/unsorted_segment_simt_tiling.h"
#include "index/unsorted_segment_common/op_host/arch35/unsorted_segment_simd_spilt_col_tiling.h"
#include "index/unsorted_segment_common/op_host/arch35/unsorted_segment_sort_simt_tiling.h"
#include "index/unsorted_segment_common/op_host/arch35/unsorted_segment_output_fullload_tiling.h"

namespace optiling {

// ---------------------------UnsortedSegmentProd Simt Tiling---------------------------
class UnsortedSegmentProdSimtTiling : public UnsortedSegmentSimtTiling {
public:
    explicit UnsortedSegmentProdSimtTiling(gert::TilingContext* context) : UnsortedSegmentSimtTiling(context) {}
    ~UnsortedSegmentProdSimtTiling() override {}

protected:
    // v3-c: prod 专用增核. 仅对分核严重不足(curEff<CORE/2)的小 input 降 maxThread + 降 UB_MIN_FACTOR(2048→256),
    // 使小 input sparse 用例分更多核, CAS 近线性加速. 大 input 保持 compileInfo maxThread 不变(回归安全).
    ge::graphStatus DoOpTiling() override;
};

// ---------------------------UnsortedSegmentProd Simd Split Column Tiling---------------------------
class UnsortedSegmentProdSimdSplitColTiling : public UnsortedSegmentSimdSplitColTiling {
public:
    explicit UnsortedSegmentProdSimdSplitColTiling(gert::TilingContext* context)
        : UnsortedSegmentSimdSplitColTiling(context)
    {}
    ~UnsortedSegmentProdSimdSplitColTiling() override {}

protected:
    // v4: 扩大 SplitCol 适用范围. common baseA=min(1024/db, normBlock) 使 output 大用例 outUbsize 超 UB
    // → IsFullLoad false 退回 Simt(CAS 瓶颈). prod 减小 baseA 上限(1024→256), 让 output 大用例 IsFullLoad 通过
    // → 走 vector 归约(无 CAS, 按 input 行顺序精度严格不变). 仅 prod override, max/min 走 common.
    bool IsCapable() override;
};

// ---------------------------UnsortedSegmentProd Simt Sort Tiling---------------------------
class UnsortedSegmentProdSortSimtTiling : public UnsortedSegmentSortSimtTiling {
public:
    explicit UnsortedSegmentProdSortSimtTiling(gert::TilingContext* context) : UnsortedSegmentSortSimtTiling(context) {}
    ~UnsortedSegmentProdSortSimtTiling() override {}

protected:
    // 收紧 innerDim 门槛：common 默认 innerDim<512 过宽，innerDim 中等的 ratio>=5 用例落 SortSimt 劣化
    // （000132 innerDim=308）。全量实测 inner<32（1 warp）0 劣化 48 达标，inner>=32（000010 inner=56）
    // 劣化。用元素门槛 innerDim<32（瓶颈是 warp 对齐）。
    bool IsCapable() override;
};

// ---------------------------UnsortedSegmentProd OutFl Tiling---------------------------
// output 全 load 路径: output 小且 ratio 大的用例. 复用 common OutFl tiling(IsCapable 含 UB 判定),
// kernel 走 prod 侧副本 KernelUnsortedSegmentProdOutFl(末尾 CAS 乘合并).
class UnsortedSegmentProdOutFlTiling : public UnsortedSegmentOutFlTiling {
public:
    explicit UnsortedSegmentProdOutFlTiling(gert::TilingContext* context) : UnsortedSegmentOutFlTiling(context) {}
    ~UnsortedSegmentProdOutFlTiling() override {}

protected:
    // prod 经济门槛: 仅 inputOuter >> outputSize×核数 时走 OutFl, 否则末尾CAS(output×核数)多于Simt(inputOuter)而亏损
    // (POC: 000170 inputOuter=10080 走 OutFl 比 Simt 慢3x, 因 output×核数=38k > inputOuter)
    bool IsCapable() override;
};

// ---------------------------UnsortedSegmentProd Input Partition Tiling (v10)---------------
// v9 SplitCol 按 inner 列分核, usedCore = CeilDiv(inner, 32B/dtype); inner 小 -> 单核/少核,
// 且 vector 通道浪费(inner=1 时 cols=1 但 colsAlign=8). 27 例不达标中 11 例为 usedCore=1
// 的 SplitCol. 本模板改按 input 行分核(满核) + workspace 多核并行 merge.
// 精度: 仅整数(int32/uint32)启用 —— 模 2^32 乘法结合律成立, 分核 bit-exact;
// 浮点归约顺序改变会使 prod 连乘误差指数放大, 故严格排除.
class UnsortedSegmentProdInputPartTiling : public UnsortedSegmentBaseTiling {
public:
    explicit UnsortedSegmentProdInputPartTiling(gert::TilingContext* context) : UnsortedSegmentBaseTiling(context) {}
    ~UnsortedSegmentProdInputPartTiling() override {}

protected:
    bool IsCapable() override;
    ge::graphStatus DoOpTiling() override;
    ge::graphStatus GetWorkspaceSize() override;
    ge::graphStatus PostTiling() override;
    uint64_t GetTilingKey() const override;
    void DumpTilingInfo() override;
    void SetTilingData();

    uint64_t innerAlign_ = 0;
    uint64_t ySize_ = 0;
    uint64_t normRowNum_ = 0;
    uint64_t baseS_ = 1;
    uint64_t partCoreNum_ = 0;
    uint64_t mergeNormNum_ = 0;
    uint64_t mergeChunk_ = 0;
};

// -------------------UnsortedSegmentProd Segment Sort Tiling (v13-B)-------------
// B 类用例(000011/000062/000172/000132, inner 144-400)走 SplitCol 时, normBlockData=CeilDiv(inner,56)
// 恰为 32B 最小列块, 使 baseA 恒为 8: 每核只负责 8 列带却要扫全部 input 行做 scalar GetValue 判归属,
// scalar 指令总量 = 核数 × inputOuter(实测 scalar 0.82-0.91 主导, mte2 仅 0.09-0.16)。
// 而 v10/v11 的 input 行分核要求每核持有完整 output 部分积(ySize 39K-205K 元素), 超 UB 被自动排除。
//
// 本模板改按 segment 分核(kernel: unsorted_segment_prod_segment_sort.h, prod 自包含实现):
//   Phase1 按 segment_id 全局排序(M<=8192 单核一次 Sort; M 更大时并行归并排序 -- 多核排等长 run +
//          merge-path 归并树), 产出 sortedIds[M] 与 originPos[M](排序位置→原始行号);
//   Phase2 每核按 count-balanced 位置区间拥有 segment, 对各段行整行连乘写回 output,
//          只走 O(M/核数) 个排序位置 -- 零 ids 读放大(v11 的 output 行分核正是死于读放大=核数倍);
//          跨核边界段用 partialGm + SyncAll 由 owner 合并, 全程零 CAS。
//
// 精度: originPos 保持段内原始行序连乘, 与 SplitCol 乘序一致 -> 浮点安全, 整数 bit-exact
//       (优于 v10/v11 的 input 行分核 -- 后者改变乘法顺序, 非 bit-exact)。
// 适配: kernel 先 InitGmProd 把 output 置 1(prod 的 identity), 再累乘, 故 Phase2 可直接以 output
//       当前值为累乘起点。
class UnsortedSegmentProdSegmentSortTiling : public UnsortedSegmentBaseTiling {
public:
    explicit UnsortedSegmentProdSegmentSortTiling(gert::TilingContext* context) : UnsortedSegmentBaseTiling(context) {}
    ~UnsortedSegmentProdSegmentSortTiling() override {}

protected:
    bool IsCapable() override;
    ge::graphStatus DoOpTiling() override;
    ge::graphStatus GetWorkspaceSize() override;
    ge::graphStatus PostTiling() override;
    uint64_t GetTilingKey() const override;
    void DumpTilingInfo() override;
    void SetTilingData();

    uint64_t blockNum_ = 1;            // 实际使用的核数
    uint64_t blockTilingSize_ = 0;     // 每前置核负责的 x 元素数 = perCoreRows × innerDim
    uint64_t tailBlockTilingSize_ = 0; // 末核负责的 x 元素数
    uint64_t padM_ = 0;                // 并行归并排序 pad 后的 M(workspace 尺寸依据, 须与 kernel 一致)
};

} // namespace optiling
#endif // UNSORTED_SEGMENT_PROD_TILING_H
