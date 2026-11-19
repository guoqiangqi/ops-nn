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

// uint8 的 x^0x80 翻转每轮搬这么多字节, 需要 x/a/b 三块等宽暂存(共 3 倍)。
// host/kernel 共用这一个常量: host 的 UB 账本按 3 * 该值预留, 内核按该值开缓冲 ——
// 从前 host 写 3UL*16UL*1024UL、内核写自己的 XF_TILE, 是两份字面量, 改一边就对不上账。
constexpr uint32_t XF_FLIP_TILE_BYTES = 16U * 1024U;

constexpr uint64_t TPL_ADDR_32 = 0; // index address fits in uint32
constexpr uint64_t TPL_ADDR_64 = 1; // index address needs uint64

// updates 预取队列深度。内核 ScatterReduceSimt::PREFETCH_DEPTH 取自此处, host 的 UB 账本同源,
// 避免 host 写 1+8、内核写 8 的两份字面量。
constexpr uint64_t SORT_PREFETCH_DEPTH = 8;

// 分桶路径的 UB 布局常量。从前只存在于 op_kernel 的 bucket.h 里, 于是 host 判不了这条路可行,
// pathId 只能报"原子/排序"二选一(注释自承 L1_054 报 3 而实际走原子)。搬到共享头: host 据此判
// 可行性与几何并下发, 内核据此开缓冲, 一份账本。
constexpr uint64_t BKT_RESERVE_BYTES = 8UL * UB_BLOCK_BYTES;
// 以下四个是**流式搬运的摊销尺寸**, 不是按 UB 反解的容量量 —— 二者的区别要说清, 否则后人会误以为
// 它们该像 sortTile 那样反解:
//   它们每个 tile 的 DMA 量已远超突发摊销点(P3 是 IDX_TILE*(keySz+rowBytes), int32+ss=7 档约 65KB),
//   再加大收益为零, 却要从 bucketRows 手里抢 UB —— 而 bucketRows 才是容量关键量(窗口越大桶越少、
//   游标竞争越小), 所以把余量留给它才是对的。往下减到约 256 条以下才会开始受固定开销支配。
//   即: 取值落在曲线的平坦区, 不是调出来的数。
// 唯一有约束力的条件是"P1/P3 的 UB 布局装不装得下", 这一条由 host 的 ResolveBucketPlan 逐式校验。
constexpr uint64_t BKT_IDX_TILE = 2048UL;      // P1/P3 的 idx+updates 搬运条数(反解起点)
constexpr uint64_t BKT_IDX_TILE_MIN = 64UL;    // 反解下限: 再小则每片固定开销占比失控
// TPipe 的 InitBuffer 对**每一块**都按 32B 向上取整, 账本按裸字节求和会系统性低估。
// 🔴 650 在 T=1024 时账本 p3=126,688 vs ubUsable=126,720 —— 只差 32B, 而 P3 有 17 块,
//    对齐取整最多多吃 17x31B ⇒ 实际越界(plog errcode 341)。P1 9 块同理。
//    "账本必须等于真实分配"包括**对齐取整**这一项。
constexpr uint64_t BKT_P1_BUFS = 9UL;
constexpr uint64_t BKT_P3_BUFS = 17UL;
constexpr uint64_t BKT_SCAN_TILE = 4096UL; // 计数表流读条数
constexpr uint64_t BKT_GRAN_STAGE = 512UL; // P3 的 granule 暂存槽数
constexpr uint64_t BKT_GRAN_READ = 1024UL; // P4 的 granule 读回条数
constexpr uint64_t BKT_GRAN_BYTES = 32UL;  // granule 载荷: row(int32) + sliceSize x ACC_T, 填到 32B
constexpr uint64_t BKT_MAX_SLICE = 7UL;    // 超过则 granule 载荷装不下宽切片
// 跨端共享的尺寸算式修饰: 设备侧需要 __aicore__ 才能以运行期实参生成实体(host 侧该关键字不存在)。
// 本仓此前只共享**常量**, 共享**函数**从这里开始 —— 目的是让 host 预算与内核分配永远只有一份算式。
#if defined(__CCE_AICORE__)
#define SRC_SHARED_FN __aicore__ inline
#else
#define SRC_SHARED_FN inline
#endif

// 分桶的 acc 域宽度恒 4 字节: half->float、sizeof==4 原生、其余 ->int32(见 bucket.h 的 ACC_T)。
constexpr uint64_t BKT_ACC_BYTES = 4UL;

// UB 驻留折叠的每块缓冲元素余量(向量整块写最多多写 VL-1 个)。host 算 atomicFoldStride/
// atomicFoldWupBytes 与算 reserve 必须共用这一个数。
// 🔴 这份余量是**定额**: 折叠四块吃 4 x PAD x 4B, wup 吃 PAD x sliceSize x 4B —— 后者被 sliceSize
//    放大, ss=29 时白吃 33.8KB。漏进账本的后果是 Mul_L0_049(fp16, ss=29)的 aivec UB 1.9 倍越界
//    (VEC_ERROR), 而 ss==1 的用例只白吃 5KB 故侥幸不崩。
constexpr uint64_t ATOMIC_FOLD_PAD_ELEMS = 256UL;
// wup(updates 抬到 ACC 域)的余量只需 **32B 对齐**, 不是 256 元素:
// 折叠四块是按命中序索引、VL 宽向量存, 故需 VL-1 个元素余量; 而 wup 是 updates 的稠密副本
// (按 j*sliceSize+c 索引), 抬宽走张量级 Adds/Cast/SubwordWiden, 只会写到 count 为止。
// 🔴 若给 wup 也按 256 元素留余量, 余量会被 sliceSize 放大 —— ss=6592 时单是余量就要 6.75MB
//    (tile 已压到 1), 直接撑爆 UB: ScatterMax_L0_013/017 的 VEC_ERROR 即此。
constexpr uint64_t ATOMIC_WUP_ALIGN_ELEMS = UB_BLOCK_BYTES / BKT_ACC_BYTES;
SRC_SHARED_FN uint64_t AtomicFoldWupBytes(uint64_t tile, uint64_t sliceSize)
{
    return (tile * sliceSize + ATOMIC_WUP_ALIGN_ELEMS) * BKT_ACC_BYTES;
}
// 折叠四块的分区跨距: (tile + PAD) 个 int32, 且**向上取到 32B**。四块共用一块缓冲按跨距分区,
// 跨距不是 32B 倍数时 sRowUb_/sOrgI_/bndArr_ 的起点就不对齐 —— AscendC::Sort 与 LocalTensor 级
// DataCopy 都要求 32B 对齐(见"Reg 原语硬约束"第 5 条), 实测 VEC_ERROR。
// 🔴 tile 大时跨距碰巧对齐(tile=1024 -> 5120B), 只有 tile 被压到个位数的超宽切片才暴露:
//    ScatterMax_L0_013(ss=6592 -> tile=2 -> 跨距 1032B)即此。
SRC_SHARED_FN uint64_t AtomicFoldStrideBytes(uint64_t tile)
{
    const uint64_t raw = (tile + ATOMIC_FOLD_PAD_ELEMS) * sizeof(int32_t);
    return (raw + UB_BLOCK_BYTES - 1UL) / UB_BLOCK_BYTES * UB_BLOCK_BYTES;
}

// AscendC::Sort 不传 sharedTmpBuffer 时, 内部 PopStackBuffer 会把 UB 剩余量整块当暂存且不校验容量,
// 需 512 + (11 + valueBytes) * align32(count) 字节(布局见 toolkit sort_impl.h: ArrangeCommonTmpBuffer)。
// 账本漏这一笔 ⇒ 剩余不够时越界写 UB, 全核 aivec errcode 341(ScatterMul_L1_002)。故显式分配并计账。
constexpr uint64_t SORT_API_ALIGN_ELEMS = 32UL;
constexpr uint64_t SORT_API_BUCKET_BYTES = 512UL;
constexpr uint64_t SORT_API_IDX_BYTES_PER_ELEM = 11UL; // u8 键 1 + u16 序 2 + 局部序 4 + 下一轮序 4
SRC_SHARED_FN uint64_t SortApiTmpBytes(uint64_t count, uint64_t valueBytes)
{
    const uint64_t a = (count + SORT_API_ALIGN_ELEMS - 1UL) / SORT_API_ALIGN_ELEMS * SORT_API_ALIGN_ELEMS;
    return SORT_API_BUCKET_BYTES + (SORT_API_IDX_BYTES_PER_ELEM + valueBytes) * a;
}
// 每元素项与定额项分开给出, 供 perTile_ / fixedPad_ 两段账分别计入。
SRC_SHARED_FN uint64_t SortApiTmpBytesPerElem(uint64_t valueBytes)
{
    return SORT_API_IDX_BYTES_PER_ELEM + valueBytes;
}
SRC_SHARED_FN uint64_t SortApiTmpFixedBytes(uint64_t valueBytes)
{
    return SORT_API_BUCKET_BYTES + SortApiTmpBytesPerElem(valueBytes) * SORT_API_ALIGN_ELEMS;
}

// UB 驻留折叠路的每元素字节: idx + updates + pos + 折叠四块(int32) + wup(ACC 域)。
// 🔴 host 用它做预算, 内核用它按**自己收缩后的 tile** 开缓冲 —— 一份算式两个使用者。
//    atomic_common.h 那条"内核一律透传 host 尺寸"的本意是"别有两套算式", 不是"内核不许缩":
//    本路径的第二大项是 acc, 而 acc 只有运行期预扫出 span 才知道, host 反解时用的是原子
//    granule 路的 slots x slotBytes —— 项都不对。于是 host 定的 tile 偏大、内核发现装不下却
//    无权收缩, 只能整条回落(L0_049 实测 13.8ms -> 74.7ms)。让内核按同一算式缩即可两全。
SRC_SHARED_FN uint64_t AtomicUbBytesPerElem(uint64_t keyBytes, uint64_t sliceSize, uint64_t varBytes, uint64_t accBytes)
{
    return keyBytes + sliceSize * varBytes + sizeof(int32_t) + 4UL * sizeof(int32_t) + sliceSize * accBytes;
}

SRC_SHARED_FN uint64_t AtomicFoldPadBytes(uint64_t sliceSize)
{
    (void)sliceSize;
    return ATOMIC_FOLD_PAD_ELEMS * 4UL * sizeof(int32_t) + ATOMIC_WUP_ALIGN_ELEMS * BKT_ACC_BYTES;
}

// 排序相位每元素的 UB 字节: 键 + 排序结果 + Sort 载荷(uint32) + 全局位置(int64)。
// 与基线一致 —— 界外条目的剔除是"排完再切片"(界外必然落在前缀/后缀), 不需要任何额外缓冲。
// valPayload: ss==1 且 var 宽度为 1/4 字节时, 位置载荷改携带重排后的 updates 值比特, 排序阶段
// 因此多三块暂存(updates / 展宽 / 重排结果)。按**已选通路**计, 不让它偷占其他档的容量。
// 局部排序相位每元素字节。
constexpr uint64_t SortLocalUbBytesPerElem(uint64_t keyBytes, uint64_t varBytes, bool valPayload)
{
    const uint64_t base = keyBytes * 2UL + sizeof(uint32_t) + sizeof(int64_t);
    return base + (valPayload ? (varBytes + 2UL * sizeof(int32_t)) : 0UL);
}

// 归并相位每元素字节: 输出键/载荷 + 两路切片(键+载荷) + 位置, 共 7 块。
constexpr uint64_t SortMergeUbBytesPerElem(uint64_t keyBytes)
{
    return 3UL * keyBytes + 3UL * sizeof(int64_t) + sizeof(int32_t);
}

// 每块段折叠缓冲的元素余量: 向量整块写最多多写 VL-1 个, 取 256 覆盖各 dtype 的 VL。
// host 的 reserve 与 kernel 的 InitBuffer 共用这一个数, 不各写一份字面量。
constexpr uint64_t SORT_SEG_PAD_ELEMS = 256UL;

// 段折叠相位(排序通路第三相位, 在 pipe_.Reset() 之后 ⇒ 与前两相位是"取最大"而非叠加)每元素字节:
//   恒需 —— 本片键 + 前一条键(求段界) + 段界表(int32);
//   仅窗口向量折叠档 —— 位置载荷(int64) + var 窗口 + acc 窗口(int32) + 归约三数组(int32 x3) + 除零掩码(int32)。
// 🔴 与 sort.h 的 InitBuffer 同生同灭: 那五块在内核里由 `if constexpr (kWinFold)` 门控, 这里就必须
//    同样按 winFold 计。两边错配过一次 —— 内核无条件开、账本没这一项, sortTile 按归并相位(40B/元素)
//    反解而段折叠实需 41B/元素, 整卡 aivec UB 越界, 表现为 650/662/Mul_L0_049 的 VEC_ERROR。
constexpr uint64_t SortSegFoldUbBytesPerElem(uint64_t keyBytes, uint64_t varBytes, bool winFold)
{
    const uint64_t base = keyBytes * 2UL + sizeof(int32_t);
    const uint64_t win = sizeof(int64_t) + varBytes + sizeof(int32_t) + 3UL * sizeof(int32_t) + sizeof(int32_t);
    return base + (winFold ? win : 0UL);
}

// sortTile 必须同时满足三个相位 —— 取三者的最大者反解, 否则后续相位会写出 UB。
constexpr uint64_t SortUbBytesPerElem(uint64_t keyBytes, uint64_t varBytes, bool valPayload, bool winFold)
{
    const uint64_t a = SortLocalUbBytesPerElem(keyBytes, varBytes, valPayload);
    const uint64_t b = SortMergeUbBytesPerElem(keyBytes);
    const uint64_t c = SortSegFoldUbBytesPerElem(keyBytes, varBytes, winFold);
    const uint64_t m = (a > b) ? a : b;
    return (m > c) ? m : c;
}

// 排序折叠路径的 UB 账本: host 反解 chunkW 容量与内核开 buffer 共用这一份式子
// (此前两处各写一遍, 改一边即错配)。
struct SortFoldBufPlan {
    uint64_t colBytes; // 每列合计字节
    bool needRowAcc;   // 窄类型 widen 暂存 / 缩放域折叠的 updates 尾数
    bool needTmp;      // int8 符号扩展 / 缩放域折叠的指数累加(int32)
    bool scaledFold;   // 缩放域折叠: 另需指数增量(int32) + 两张比较掩码
};

// 账本必须如实反映**内核真实分配**: 三个折叠入口都无条件开 acc/var/rowAcc/tmp/updQue 五块。
// 按通路省 buffer 要内核那半一起改(条件化 InitBuffer), 只改这里会把容量算大 -> UB 越界。
constexpr SortFoldBufPlan SortFoldPlan(uint64_t paramBytes, uint64_t accBytes, uint64_t mode, bool isFloat)
{
    const bool scaledFold = isFloat && (mode == MODE_MUL || mode == MODE_DIV); // 尾数 x 整数指数双寄存
    uint64_t bytes = accBytes * 2UL + paramBytes * (1UL + SORT_PREFETCH_DEPTH) + sizeof(int32_t);
    bytes += scaledFold ? (sizeof(int32_t) + 1UL) : 0UL; // 指数增量 + 两张掩码(按 1B/列 计)
    return SortFoldBufPlan{bytes, true, true, scaledFold};
}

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
    // 分桶路径的几何, 全部由 host 一次判定并下发(此前 host 另算一份 bucketRows 下发、内核自己
    // 反推一套, 两份算式并存且下发值无人读)。rows == 0 表示 host 判定这条路不可行。
    uint64_t bucketRows;  // 桶内 var 行数(2 的幂, 桶号 = row >> log2(rows))
    uint64_t bucketNum;   // 桶数 = ceil(varFirstDim / bucketRows)
    uint64_t bktBaseOff;  // workspace: 桶基址表的字节偏移
    uint64_t bktPairsOff; // workspace: (row,value) 对区的字节偏移
    // 排序路径的单核搬运字节(makespan)。分桶的成本**本质上依赖命中分布**(单个桶不可再分, 最重的核
    // 至少要吃掉 maxBkt 个 granule), host 静态估不准, 所以不让 host 独裁选路: host 只算这条全静态的
    // 排序侧成本并下发, 内核在 P2 拿到真实 total/maxBkt 后代入分桶侧成本与它比。
    // 这替代了从前的 "maxBkt > 8 x 均值" —— 那个 8 是魔数, 且比的是均衡度而不是成本。
    uint64_t sortMakespanBytes;
    // 分桶路径的 UB 预算(字节)。必须由 host 下发而不能在内核里用 bucketRows*rowBytes 反推 ——
    // bucketRows 被向下取到 2 的幂(为了让"行号→桶号"退化成一次移位), 反推会把预算算小最多一半,
    // 于是暂存深度被压到门槛以下、该进分桶的用例被挡回老路(L1_086 实测 D 算成 3 而真值是 7)。
    uint64_t ubUsable;
    // ↓ 原子路径每块 UB 缓冲的**字节数**, 由 host 一次算准下发, 内核只透传给 InitBuffer。
    // 从前内核按 tile*sizeof(INDICES_T) / tile*sliceBytes / tile*sizeof(int32_t) 自己乘,
    // 而 host 的预算用 perTile = keyBytes + updCopies*sliceSize*varBytes + sizeof(int32_t)
    // 另算一遍 —— 同一笔账两套算式, 少算一个通道就 UB 越界(G2-kernel-initbuffer-selfsized)。
    // 现在 host 用同一组中间量既算预算又填这几个字段, 二者按构造一致。
    uint64_t atomicIdxBytes; // 索引缓冲: atomicTile * sizeof(索引 dtype)
    uint64_t atomicUpdBytes; // updates 缓冲: atomicTile * sliceSize * sizeof(var dtype)
    uint64_t atomicPosBytes; // 命中位置缓冲: atomicTile * sizeof(int32_t)
    // granule 槽宽(元素数)。内核此前自己算 (sliceSize + 2*GRAN + GRAN-1)/GRAN*GRAN,
    // 与 host ResolveAtomicUbSpec 的 slotSpan 是同一算式的两份拷贝(原注释明写"必须逐字一致")。
    // 改由 host 下发, 内核不再复刻该算式。
    uint64_t atomicSlotSpan;
    uint64_t atomicFoldStride;
    uint64_t atomicFoldWupBytes;
    // 排序分片长度(条数): 排序 scratch 只按**一片**定尺, 与全量 M 无关。
    //
    // 原先 scratch 是 O(全量 M)(sortedIdx|originPos|scratchKeys|scratchPos, 每条目
    // 2*(keySz+posSz) 字节), 于是 workspace 随 M 线性膨胀, 把算子支持的更新条数
    // bound_034 的 M 正好是 2^31, 天花板已被踩穿)。改为分片后 workspace 恒定,
    // M 多大都切成若干片依次排序+折叠, 没有隐含上限。
    // 片长由 host 按固定预算反解下发, 内核不自推(与 ubUsable/atomic* 同一范式)。
    uint64_t sortChunkM;
    // 排序 scratch 各区的定位长度 padM = P2*runLen0(按片长算)。由 host 下发, 内核不再复刻那套推导。
    uint64_t sortPadM;
    // 归并 run 数 P2。host 按忙核字节在 [P2min, 2^K>=核数] 上闭式极小化(见 SortRunCount),
    // 内核不再自推 —— 否则 scratch 定尺与几何会出自两份算式。
    uint64_t sortRunCount;
    // 内核从 userWsBase_ 起可用的 workspace 字节数。只有 host 知道真正申请了多少(它按排序布局与
    // 分桶布局的较大者定尺), 内核不得再从 padM 反算 —— 那会得出另一个数。
    uint64_t wsUserBytes;
    // 变长 run 的长度表 [P2] 占的 workspace 字节(前缀在 UB 里由各核自算, 不落盘)。
    // 界外条目在局部排序**装载那一刻**就被丢掉(那一遍读本来就要做, 在固有下界内), 于是各 run 长度
    // 不再等于 runLen0。归并树按 (base,len) 走, 每轮搬的是界内条目数而不是全量 M。
    // 没有判据、没有阈值: 界外条目在任何形态下都不该进排序, 不需要判。
    uint64_t runLenBytes;
    // 选路由 host 判定并下发, 内核只照此执行 —— 入口条件集中在一处、可审计, 且结果随 tiling data
    // 出现在跑批输出里, 可以逐例证明"这条用例确实走了那条路"(此前只能靠耗时反推, 曾因此漏掉
    // uint8 门控没放行、优化代码全是死代码的问题)。
    //   0 = 单核 scalar   1 = 原子 sliceSize==1   2 = 原子 sliceSize>=2
    //   3 = 按行归属分桶   4 = 排序(行折叠/列折叠)
    uint64_t pathId;
    // 并行轴: 取两条轴"单核搬运字节"较小者(host 按成本模型推导, 非阈值)。
    // 列轴无偏积无集合同步但参与核数受列数限制; 位置轴全核参与但偏积要往返。0 = 位置轴  1 = 列轴
    uint64_t parallelAxis;
    // 列轴切分: 先定并行粒度(每核一段连续列), 再由 UB 容量决定段内切几刀。
    // 顺序反了(先顶满 UB 再发列块)会让尾轮只有部分核在干活。
    uint64_t colsPerCore; // 每核负责的列数 = ceil(sliceSize / 列轴参与核数)
    uint64_t colChunk;    // 核内每轮处理的列数 = ceil(colsPerCore / ceil(colsPerCore / ubChunkMax))
    // UB 驻留折叠路的可用容量。**不能复用 ubUsable** —— 后者带着 /2, 那个对半是分桶路为"var 窗口 +
    // (row,value) 对缓冲"两个窗口留的; UB 驻留路只开一套缓冲, 继承那份保守性等于白丢一半 UB
    // (实测 L1_639 2148us vs 1056us、L1_020 778us vs 370us, 正好 2 倍)。
    // 一条路一个容量: host 各算一次, 内核各用各的, 账本依旧同源。
    uint64_t atomicUbCap;
    // 分桶 P1/P3 的片内条数: host 按真实 UB 从 BKT_IDX_TILE 折半反解而来(见 ResolveBucketPlan)。
    // 内核必须消费这个值而不是 BKT_IDX_TILE 常量 —— 否则又是"host 预算 / 内核分配"两套算式。
    uint64_t bktIdxTile;
};
} // namespace ScatterReduceCommon

#endif // SCATTER_REDUCE_COMMON_STRUCT_H
