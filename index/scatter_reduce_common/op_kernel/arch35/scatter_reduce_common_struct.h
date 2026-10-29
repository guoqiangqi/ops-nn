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
 * \file scatter_reduce_common_struct.h
 * \brief Shared definitions for the non-nd scatter reduce ops (ScatterMax/Min/Mul/Div).
 *        Independent implementation (does not depend on scatter_add). Modern direct-struct tiling.
 */
#ifndef SCATTER_REDUCE_COMMON_STRUCT_H
#define SCATTER_REDUCE_COMMON_STRUCT_H

#include <cstdint>

namespace ScatterReduceCommon {
// reduce mode, passed as a template parameter to the kernel
constexpr uint64_t MODE_MAX = 0;
constexpr uint64_t MODE_MIN = 1;
constexpr uint64_t MODE_MUL = 2;
constexpr uint64_t MODE_DIV = 3;

// tiling key template modes
// UB 访问与掩码均按 block 对齐; 该文件 host/kernel 共用, 故不引 AscendC 命名空间,
// 取值与 AscendC::ONE_BLK_SIZE 一致(kernel 侧有静态断言校验)。
constexpr uint32_t UB_BLOCK_BYTES = 32;
// 位掩码 1 bit/元素, 故一个 block 覆盖 UB_BLOCK_BYTES * 8 个元素。

constexpr uint64_t TPL_ADDR_32 = 0; // index address fits in uint32
constexpr uint64_t TPL_ADDR_64 = 1; // index address needs uint64

// SIMT atomic tiling data (direct struct; read in kernel via GET_TILING_DATA_WITH_STRUCT).
// semantics: for each index entry m, var[indices[m]] (a slice of sliceSize elems) is reduced with
// updates[m] by the reduce mode. The total update-element space (indicesNum * sliceSize) is split
// across cores (block tiling) then iterated in UB chunks.
struct ScatterReduceSimtTilingData {
    uint64_t blockNum;            // number of cores actually used
    uint64_t blockTilingSize;     // update elements handled per front core
    uint64_t tailBlockTilingSize; // update elements handled on the last used core
    uint64_t sliceSize;           // elements per index slice (product of var tail dims)
    uint64_t varFirstDim;         // var dim0 size (index bound)
    uint64_t scalarPath; // 1 = 整个 var + indices 能同时放进 UB, 走单核标量路径; host 按实测 UB 判定
    uint64_t sortTile;   // 排序分片元素数, host 按 UB 实测容量反解并 32 对齐(不写死)
    uint64_t ubChunkMax; // phase-3 列切分上限, host 按 UB 实测容量与每列存活开销反解
    // ↓ 原子/分桶路径的规格, 一律由 host 按实测 UB 反解下发, 内核不再写死任何预算常量。
    uint64_t atomicTile;  // 原子路径每轮搬入的索引数(idx + updates 两块缓冲由此定)
    uint64_t atomicSlots; // 一批在飞的 granule 槽数(批末等待由此摊薄)
    uint64_t bucketRows; // 分桶路径的桶内 var 行数(= UB 窗口 / 切片字节, 向下取 2 的幂), 0 表示不走分桶
    // 分桶路径的 UB 预算(字节)。必须由 host 下发而不能在内核里用 bucketRows*rowBytes 反推 ——
    // bucketRows 被向下取到 2 的幂(为了让"行号→桶号"退化成一次移位), 反推会把预算算小最多一半,
    // 于是暂存深度被压到门槛以下、该进分桶的用例被挡回老路(L1_086 实测 D 算成 3 而真值是 7)。
    uint64_t ubUsable;
    // 选路由 host 判定并下发, 内核只照此执行 —— 入口条件集中在一处、可审计, 且结果随 tiling data
    // 出现在跑批输出里, 可以逐例证明"这条用例确实走了那条路"(此前只能靠耗时反推, 曾因此漏掉
    // uint8 门控没放行、优化代码全是死代码的问题)。
    //   0 = 单核 scalar   1 = 原子 sliceSize==1   2 = 原子 sliceSize>=2
    //   3 = 按行归属分桶   4 = 排序(行折叠/列折叠)
    uint64_t pathId;
};
} // namespace ScatterReduceCommon

#endif // SCATTER_REDUCE_COMMON_STRUCT_H
