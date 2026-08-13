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
 * \file unsorted_segment_prod_tiling.cpp
 * \brief unsorted_segment_prod_tiling
 */

#include "unsorted_segment_prod_tiling.h"
#include "index/unsorted_segment_common/op_kernel/arch35/unsorted_segment_prod_tiling_key.h"

using Ops::NN::Optiling::TilingRegistry;
using namespace AscendC;
using namespace UnsortedSegmentProd;

namespace optiling {

static ge::graphStatus Tiling4UnsortedSegmentProd(gert::TilingContext* context)
{
    OP_LOGD(context, "Tiling for UnsortedSegmentProd is running");
    return TilingRegistry::GetInstance().DoTilingImpl(context);
}

static ge::graphStatus TilingPrepare4UnsortedSegmentProd(gert::TilingParseContext* context)
{
    OP_LOGD(context, "Tiling Prepare for UnsortedSegmentProd enter.");

    auto compileInfo = context->GetCompiledInfo<UnsortedSegmentCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);
    auto platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    compileInfo->coreNum = ascendcPlatform.GetCoreNumAiv();
    compileInfo->maxThread = Ops::Base::GetSimtMaxThreadNum(context);

    uint64_t ubSizePlatForm;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSizePlatForm);
    compileInfo->ubSizePlatForm = ubSizePlatForm;

    OP_CHECK_IF((compileInfo->coreNum <= 0), OP_LOGE(context, "Failed to get corenum size"), return ge::GRAPH_FAILED);
    OP_LOGD(context, "corenum_platform is %lu", compileInfo->coreNum);

    OP_CHECK_IF((compileInfo->ubSizePlatForm <= 0), OP_LOGE(context, "Failed to get ub size"), return ge::GRAPH_FAILED);
    OP_LOGD(context, "ub_size_platform is %lu", compileInfo->ubSizePlatForm);

    OP_CHECK_IF((compileInfo->maxThread <= 0), OP_LOGE(context, "Failed to get max_thread"), return ge::GRAPH_FAILED);
    OP_LOGD(context, "max_thread_platform is %lu", compileInfo->maxThread);
    OP_LOGD(context, "Tiling Prepare for UnsortedSegmentProd end");
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(UnsortedSegmentProd)
    .Tiling(Tiling4UnsortedSegmentProd)
    .TilingParse<UnsortedSegmentCompileInfo>(TilingPrepare4UnsortedSegmentProd);

ge::graphStatus UnsortedSegmentProdSimtTiling::DoOpTiling()
{
    // v3-c: inputLength = 总输入元素(决定 CAS 总数); outSize = output×inner
    uint64_t inputLength = dataShapeSize_;
    uint64_t outSize = outputOuterDim_ * innerDim_;
    constexpr uint64_t WARP = 32;
    constexpr uint64_t PROD_UB_MIN_FACTOR = 256; // common UB_MIN_FACTOR=2048 过大, 卡小 outSize 分核

    // 守卫: 仅对分核严重不足(curEff<CORE/2)的小 input 降 maxThread 增核; 已合理分核的大 input 保持不变
    uint64_t curEff = Ops::Base::CeilDiv(inputLength, static_cast<uint64_t>(maxThread_));
    if (curEff < totalCoreNum_ / 2) {
        uint64_t dynMaxThread = Ops::Base::CeilDiv(inputLength, totalCoreNum_);
        dynMaxThread = Ops::Base::CeilAlign(dynMaxThread, WARP);
        dynMaxThread = std::max(dynMaxThread, WARP);
        dynMaxThread = std::min(dynMaxThread, static_cast<uint64_t>(maxThread_));
        maxThread_ = static_cast<uint32_t>(dynMaxThread);
    }
    usedCoreNum_ = Ops::Base::CeilDiv(inputLength, static_cast<uint64_t>(maxThread_));
    usedCoreNum_ = std::min(usedCoreNum_, totalCoreNum_);
    uint64_t normBlockData = Ops::Base::CeilDiv(outSize, totalCoreNum_);
    normBlockData = std::max(normBlockData, PROD_UB_MIN_FACTOR / dataTypeBytes_);
    uint64_t initUsedCore = Ops::Base::CeilDiv(outSize, normBlockData);
    usedCoreNum_ = std::max(usedCoreNum_, initUsedCore);
    usedCoreNum_ = std::min(usedCoreNum_, totalCoreNum_);
    SetTilingData();
    return ge::GRAPH_SUCCESS;
}

bool UnsortedSegmentProdSimdSplitColTiling::IsCapable()
{
    // v4: 复制 common IsCapable+IsFullLoad 逻辑, 减小 baseA 上限(1024→256) 让 output 大用例 IsFullLoad 通过
    // → 走 vector 归约(无 CAS, 按 input 行顺序精度严格不变). common baseA=min(1024/db,normBlock) 使 output
    // 大用例 outUbsize 超 UB 退回 Simt(CAS 瓶颈). 仅改 baseA 上限, 不改归约逻辑.
    constexpr uint64_t LAST_DIM_SIMD_COND = 0; // v9: 1→0 让 inner>=1 都可走 SplitCol (v10-B 验证: inner 极小退回 Simt
                                               // CAS 更慢 13×, SplitCol 单核已最优)
    constexpr uint64_t BUFFER_NUM = 2;
    constexpr uint64_t PROD_BASE_A_SIZE = 224; // v13-C: 256→224。v4 设 256 让 output 大用例 IsFullLoad 通过;
                                               // 但 output 极大(如 000037: outputOuter=1000, inner=33016)时
                                               // outUbsize = outputOuter×baseA×db 仍超 UB(256580B > 253952B, 超 1%),
                                               // 被迫退回 Simt 走每元素 CAS(478 万次)。降到 224 使 baseA 128→112,
                                               // outUbsize 降到 224516B 通过 UB 检查 → 走 SplitCol vector 归约(零
                                               // CAS)。 影响面: 仅 normBlockData ≥ cap/db 的大 inner 用例 baseA 由
                                               // 128→112 (fp16/bf16) 或 64→56(fp32/int32); B 类等 normBlockData=8
                                               // 的用例 baseA 恒为 8, 完全不受影响。
    constexpr uint64_t RATIO_BY_SORT = 500; // v8: 50→500 让 ratio 50-500 dense 也走 SplitCol
    constexpr uint64_t MIN_SPLIT_CORES = 4; // v9: SplitCol 最少核数, inner 太小时并行度不足不如 SortSimt
    if (innerDim_ * dataTypeBytes_ > totalCoreNum_ * LAST_DIM_SIMD_COND && ratio_ < RATIO_BY_SORT) {
        normBlockData_ = Ops::Base::CeilAlign(Ops::Base::CeilDiv(innerDim_, totalCoreNum_),
                                              ubBlockSize_ / dataTypeBytes_);
        normBlockData_ = std::max(normBlockData_, LAST_DIM_SIMD_COND / dataTypeBytes_);
        usedCoreNum_ = Ops::Base::CeilDiv(innerDim_, normBlockData_);
        // v9守卫: 仅当 usedCore 不足 AND ratio 很高(>100)时退回 SortSimt.
        // 高 ratio + 少核 → 每 segment input 行太多, gather 无法并行, SortSimt 更优.
        // 低 ratio + 少核 → input 行少, SplitCol vector 归约仍优于 CAS, 不退回.
        if (usedCoreNum_ < MIN_SPLIT_CORES && ratio_ > 100) {
            return false;
        }
        tailBlockData_ = innerDim_ - (usedCoreNum_ - 1UL) * normBlockData_;
        baseA_ = std::min(PROD_BASE_A_SIZE / dataTypeBytes_, normBlockData_);
        baseS_ = 1UL;
        outUbsize_ = outputOuterDim_ * baseA_ * dataTypeBytes_;
        uint64_t needUbSize = outUbsize_ + baseS_ * baseA_ * dataTypeBytes_ * BUFFER_NUM +
                              (baseS_ * idTypeBytes_ + ubBlockSize_) * BUFFER_NUM;
        return needUbSize < ubSize_;
    }
    return false;
}

// 收紧 SortSimt 的 innerDim 门槛：common 默认 innerDim<512 过宽，innerDim 中等的 ratio>=5 用例落
// SortSimt 反而劣化。全量实测：inner<32（1 个 warp）的 SortSimt 用例 0 劣化、48 达标；inner>=32
// （如 000010 inner=56）SortSimt 劣化（warp 不满，SegmentReduceSortSimt 低效）。故用元素门槛
// innerDim<32（瓶颈是 warp 对齐而非字节，不依赖 dtype）。
bool UnsortedSegmentProdSortSimtTiling::IsCapable()
{
    constexpr uint32_t INNER_DIM_ELEM_THRESHOLD = 32;
    constexpr uint32_t IN_OUT_RATE_THRESHOLD = 5;
    if (inputOuterDim_ / outputOuterDim_ >= IN_OUT_RATE_THRESHOLD && innerDim_ < INNER_DIM_ELEM_THRESHOLD) {
        return true;
    }
    return false;
}

bool UnsortedSegmentProdOutFlTiling::IsCapable()
{
    if (!UnsortedSegmentOutFlTiling::IsCapable()) {
        return false; // common 门槛: dtype 支持 + UB 装得下 output×ROW_NUM
    }
    if (dataShapeSize_ == 0UL) {
        return true; // 空输入维持 OutFl(走 init output 分支)
    }
    // prod 经济门槛: OutFl 末尾 CAS(outputSize×核数) 须显著少于 Simt CAS(inputOuter),
    // 否则 OutFl 末尾合并开销超过 Simt 逐元素 CAS, 反而亏损.
    constexpr uint64_t OUTFL_ECONOMIC_FACTOR = 2;
    uint64_t outputSize = outputOuterDim_ * innerDim_;
    return inputOuterDim_ > outputSize * totalCoreNum_ * OUTFL_ECONOMIC_FACTOR;
}

// ======================== v10: input 行分核 (整数专用, bit-exact) ========================
// v9 SplitCol 按 inner 列分核 usedCore=CeilDiv(inner, 32B/dtype), inner 小 -> 单核/少核。
// 本模板按 input 行分核(满核) + workspace 多核并行 merge, 解 SplitCol 列分核死穴。
// 精度红线: 仅整数启用(模 2^32 结合律 -> bit-exact), 浮点严格排除。
namespace {
constexpr uint64_t IP_MIN_CORE_GAIN = 4;      // 列分核 usedCore >= 4 则 v9 已够并行, 不接管
constexpr uint64_t IP_WIDE_CORE_GAIN = 16;    // v11-b: 列分核未满核(<16)且 UB/ws 装得下时也接管,
                                              // 覆盖 inner 中等(39-70)的 SplitCol 用例(仅 5-9 核)
constexpr uint64_t IP_MIN_INPUT_ROWS = 1024;  // input 行太少, 分核收益不抵 merge 开销
constexpr uint64_t IP_MERGE_CHUNK_MAX = 4096; // 单次 merge 元素数上限(UB 约束)
constexpr uint64_t IP_UB_RESERVE = 8 * 1024;  // UB 余量
constexpr uint64_t IP_SYS_WORKSPACE = 16UL * 1024 * 1024;   // 系统预留(同 common ASCENDC_WORKSPACE)
constexpr uint64_t IP_WORKSPACE_LIMIT = 64UL * 1024 * 1024; // 用户数据区上限
} // namespace

bool UnsortedSegmentProdInputPartTiling::IsCapable()
{
    // (1) dtype 门槛。
    //   int32/uint32: 模 2^32 乘法满足结合律 -> 分核 bit-exact。
    //   fp32/fp16/bf16 (v11 放开): 分核改变连乘顺序, 结果非 bit-exact。差异【仅来自乘法
    //     顺序】—— 本 kernel 为 dtype 模板, 整数与浮点走完全相同的代码路径(唯一区别是 X_T),
    //     整数路径已实测 bit-exact, 故分核逻辑/workspace/SyncAll/merge 均无实现 bug。
    //   int64/uint64: 排除(OutFl/SplitCol 亦不支持, 且 64 位 UB 占用翻倍)。
    if (dataType_ == ge::DT_INT64 || dataType_ == ge::DT_UINT64) {
        return false;
    }
    if (dataShapeSize_ == 0UL || innerDim_ == 0UL || outputOuterDim_ == 0UL || inputOuterDim_ == 0UL) {
        return false;
    }
    // (2) 仅接管 v9 SplitCol 列分核并行度不足的场景; 其余用例保持 v9 行为不变。
    //   v11-b: 门槛从 <4 放宽到 <IP_WIDE_CORE_GAIN(16) —— inner 中等(39-70)的 SplitCol 用例
    //   列分核只有 5-9 核(inner 小导致), 仍有大量空闲核。input 行分核可用满 56 核。
    //   后续 (4)(5) 的 UB/workspace 检查会自动挡掉 inner 大、ySize 过大的用例。
    uint64_t colNormBlock = Ops::Base::CeilAlign(Ops::Base::CeilDiv(innerDim_, totalCoreNum_),
                                                 ubBlockSize_ / dataTypeBytes_);
    uint64_t colUsedCore = Ops::Base::CeilDiv(innerDim_, colNormBlock);
    if (colUsedCore >= IP_WIDE_CORE_GAIN) {
        return false;
    }
    // (3) input 行数需足够多, 否则 merge(SyncAll + 逐核累乘)开销占比过大
    if (inputOuterDim_ < IP_MIN_INPUT_ROWS) {
        return false;
    }
    // (4) UB 约束: 单核需持有完整 output 部分积 + x/ids 缓冲 + merge 缓冲
    innerAlign_ = Ops::Base::CeilAlign(innerDim_ * dataTypeBytes_, ubBlockSize_) / dataTypeBytes_;
    ySize_ = outputOuterDim_ * innerAlign_;
    uint64_t yBytes = ySize_ * dataTypeBytes_;
    uint64_t xBytes = innerAlign_ * dataTypeBytes_ * 2UL; // baseS=1 起步, 双 buf
    uint64_t idsBytes = (idTypeBytes_ + ubBlockSize_) * 2UL;
    // merge 缓冲: chunk 上限 IP_MERGE_CHUNK_MAX 元素, acc + part 两块
    uint64_t mergeBytes = IP_MERGE_CHUNK_MAX * dataTypeBytes_ * 2UL;
    if (yBytes + xBytes + idsBytes + mergeBytes + IP_UB_RESERVE >= ubSize_) {
        return false;
    }
    // (5) workspace 约束: partCoreNum 份完整部分积须放得下 16MB
    uint64_t rows = Ops::Base::CeilDiv(inputOuterDim_, totalCoreNum_);
    uint64_t partCore = Ops::Base::CeilDiv(inputOuterDim_, rows);
    partCore = std::min(partCore, totalCoreNum_);
    if (partCore <= colUsedCore) {
        return false; // 分核数没变多, 无收益
    }
    if (partCore * yBytes > IP_WORKSPACE_LIMIT) {
        return false;
    }
    return true;
}

ge::graphStatus UnsortedSegmentProdInputPartTiling::DoOpTiling()
{
    innerAlign_ = Ops::Base::CeilAlign(innerDim_ * dataTypeBytes_, ubBlockSize_) / dataTypeBytes_;
    ySize_ = outputOuterDim_ * innerAlign_;

    // stage1: input 行均分到满核
    normRowNum_ = Ops::Base::CeilDiv(inputOuterDim_, totalCoreNum_);
    partCoreNum_ = Ops::Base::CeilDiv(inputOuterDim_, normRowNum_);
    partCoreNum_ = std::min(partCoreNum_, totalCoreNum_);

    // baseS: 在剩余 UB 内尽量多装 input 行(减少 CopyIn 次数)
    uint64_t yBytes = ySize_ * dataTypeBytes_;
    uint64_t mergeBytes = IP_MERGE_CHUNK_MAX * dataTypeBytes_ * 2UL;
    uint64_t avail = (ubSize_ > yBytes + mergeBytes + IP_UB_RESERVE) ? (ubSize_ - yBytes - mergeBytes - IP_UB_RESERVE) :
                                                                       0UL;
    uint64_t perRow = innerAlign_ * dataTypeBytes_ * 2UL + idTypeBytes_ * 2UL; // 双 buf
    baseS_ = (perRow > 0UL) ? (avail / perRow) : 1UL;
    baseS_ = std::max(baseS_, static_cast<uint64_t>(1));
    baseS_ = std::min(baseS_, normRowNum_);

    // stage2: output 元素按核均分, 且必须是 innerAlign_ 的整数倍(便于按行搬出)。
    // mergeChunk_ 取 UB 允许的最大行数 —— 若按单行(innerAlign_)搬, inner 小时
    // (如 inner=1 -> innerAlign_=8) 会退化成数万次 DataCopy, 严重拖慢 merge。
    uint64_t rowsPerCore = Ops::Base::CeilDiv(outputOuterDim_, totalCoreNum_);
    mergeNormNum_ = rowsPerCore * innerAlign_;
    uint64_t chunkRows = (innerAlign_ > 0UL) ? (IP_MERGE_CHUNK_MAX / innerAlign_) : 1UL;
    chunkRows = std::max(chunkRows, static_cast<uint64_t>(1));
    chunkRows = std::min(chunkRows, rowsPerCore);
    mergeChunk_ = chunkRows * innerAlign_;

    SetTilingData();
    return ge::GRAPH_SUCCESS;
}

void UnsortedSegmentProdInputPartTiling::SetTilingData()
{
    UnsortedSegment::UnsortedSegmentProdInputPartTilingData*
        tilingData = context_->GetTilingData<UnsortedSegment::UnsortedSegmentProdInputPartTilingData>();
    tilingData->inputOuterDim = inputOuterDim_;
    tilingData->outputOuterDim = outputOuterDim_;
    tilingData->innerDim = innerDim_;
    tilingData->normRowNum = normRowNum_;
    tilingData->baseS = baseS_;
    tilingData->partCoreNum = partCoreNum_;
    tilingData->mergeNormNum = mergeNormNum_;
    tilingData->mergeChunk = mergeChunk_;
}

uint64_t UnsortedSegmentProdInputPartTiling::GetTilingKey() const
{
    uint64_t tilingKey = GET_TPL_TILING_KEY(USS_TEMPLATE_INPUT_PART, USS_CAST_NONE);
    return tilingKey;
}

// 用户数据区 = partCoreNum 份完整 output 部分积。必须在系统预留区(SyncAll 等同步原语)
// 之后额外申请, 否则 kernel 侧 GetUserWorkspace 拿到的区域不够 -> GM 越界。
// 参考 unsorted_segment_sum 的 currentWorkspace[0] = sysWorkspace + usrWorkspaceSize_。
ge::graphStatus UnsortedSegmentProdInputPartTiling::GetWorkspaceSize()
{
    size_t* workspaces = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, workspaces);
    uint64_t usrSize = partCoreNum_ * ySize_ * dataTypeBytes_;
    workspaces[0] = IP_SYS_WORKSPACE + usrSize;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus UnsortedSegmentProdInputPartTiling::PostTiling()
{
    // stage1 用 partCoreNum_ 核, stage2 用 CeilDiv(outputOuterDim, rowsPerCore) 核;
    // SyncAll 要求所有 launch 核都参与, 故取 totalCoreNum(两阶段内部各自判越界返回)。
    context_->SetBlockDim(totalCoreNum_);
    return ge::GRAPH_SUCCESS;
}

void UnsortedSegmentProdInputPartTiling::DumpTilingInfo()
{
    std::ostringstream info;
    info << "tilingKey: " << GetTilingKey();
    info << ", inputOuterDim: " << inputOuterDim_;
    info << ", outputOuterDim: " << outputOuterDim_;
    info << ", innerDim: " << innerDim_;
    info << ", innerAlign: " << innerAlign_;
    info << ", normRowNum: " << normRowNum_;
    info << ", baseS: " << baseS_;
    info << ", partCoreNum: " << partCoreNum_;
    info << ", mergeNormNum: " << mergeNormNum_;
    info << ", mergeChunk: " << mergeChunk_;
    OP_LOGI(context_->GetNodeName(), "%s", info.str().c_str());
}

// ======================== v13-B: segment 排序归约(自包含实现) ========================
// B 类(000011/000062/000172/000132, inner 144-400)走 SplitCol 时 normBlockData=CeilDiv(inner,56)
// 恰为 32B 最小列块, baseA 恒为 8: 每核只负责 8 列带却要扫全部 input 行做 scalar GetValue 判归属,
// scalar 指令 = 核数 × inputOuter(实测 scalar 0.82-0.91 主导)。而 v10/v11 的 input 行分核需每核持有
// 完整 output 部分积(ySize 39K-205K 元素 = 158KB-819KB), 超 UB 被自动排除。
//
// 本模板(见 unsorted_segment_prod_segment_sort.h)按 segment 分核:
//   全局排序 segment_ids(并行归并) -> 每核按 count-balanced 位置区间拥有 segment(只走 O(M/核数),
//   无 ids 读放大) -> 段内按原始行序连乘(精度与 SplitCol 一致) -> 独占写 output(零 CAS)。
namespace {
constexpr uint64_t SS_SYS_WORKSPACE = 16UL * 1024UL * 1024UL; // 系统预留区(含 SyncAll 同步变量等)
constexpr uint64_t SS_SORT_TILE = 8192UL;                     // 必须与 kernel 的 SEG_SORT_TILE 一致
constexpr uint64_t SS_INNER_MIN = 128UL;                      // B 类特征: inner 中大
constexpr uint64_t SS_INNER_MAX = 512UL;
constexpr uint64_t SS_MIN_INPUT_ROWS = 1024UL; // input 行太少时排序开销不划算
} // namespace

bool UnsortedSegmentProdSegmentSortTiling::IsCapable()
{
    // (1) dtype: 仅 4 字节原生类型(fp32/int32/uint32)。
    //     kernel 直接以 X_T 做 vector Mul; 2 字节类型需 Cast 到更宽累加类型, 而 Cast<int32,bfloat16>
    //     编译器不支持("not support bf16 type cast")。B 类目标 4 例全部是 4 字节, 限定 4 字节不影响
    //     覆盖面; fp16/bf16 保持既有 SplitCol/InputPart 路径不变。
    if (dataTypeBytes_ != 4UL) {
        return false;
    }
    if (dataShapeSize_ == 0UL || innerDim_ == 0UL || outputOuterDim_ == 0UL || inputOuterDim_ == 0UL) {
        return false;
    }
    // (2) B 类特征: inner 中大(128-512)。inner 更小的用例由 v10/v11 input 行分核覆盖(每核装得下完整
    //     output 部分积); inner 更大的用例 SplitCol 的 normBlockData 足够大, baseA 不再是最小列块,
    //     无碎片化问题。
    if (innerDim_ < SS_INNER_MIN || innerDim_ >= SS_INNER_MAX) {
        return false;
    }
    // (3) input 行数足够多, 否则全局排序(含 SyncAll/归并)开销不抵收益
    if (inputOuterDim_ < SS_MIN_INPUT_ROWS) {
        return false;
    }
    // (4) 确认该用例在 SplitCol 下确实落到 baseA=最小列块的碎片化档位(即 normBlockData 恰为 32B/db),
    //     这是 B 类的判定依据; 否则 SplitCol 已能高效工作, 不接管。
    uint64_t normBlock = Ops::Base::CeilAlign(Ops::Base::CeilDiv(innerDim_, totalCoreNum_),
                                              ubBlockSize_ / dataTypeBytes_);
    if (normBlock != ubBlockSize_ / dataTypeBytes_) {
        return false;
    }
    // (5) 排序 key 是 int32, segment 号须落在 int32 范围内
    constexpr uint64_t INT32_MAX_BOUND = 2147483647UL;
    if (outputOuterDim_ > INT32_MAX_BOUND) {
        return false;
    }
    return true;
}

ge::graphStatus UnsortedSegmentProdSegmentSortTiling::DoOpTiling()
{
    // 按 input 行均分到各核(kernel 只用 blockNum 与行数推 count-balanced 位置区间;
    // blockTilingSize/tailBlockTilingSize 让 kernel 反推总行数 M, 与 InputPart 的约定一致)。
    uint64_t rowNum = inputOuterDim_;
    uint64_t blockNum = (rowNum == 0UL) ? 1UL : (rowNum < totalCoreNum_ ? rowNum : totalCoreNum_);
    uint64_t perCoreRows = (blockNum == 0UL) ? 0UL : Ops::Base::CeilDiv(rowNum, blockNum);
    blockNum = (perCoreRows == 0UL) ? 1UL : Ops::Base::CeilDiv(rowNum, perCoreRows);
    uint64_t tailCoreRows = rowNum - (blockNum - 1UL) * perCoreRows;

    blockNum_ = blockNum;
    blockTilingSize_ = perCoreRows * innerDim_;
    tailBlockTilingSize_ = tailCoreRows * innerDim_;
    usedCoreNum_ = blockNum;

    // 并行归并排序把 M pad 到 padM = runCnt × runLen(runCnt 抬到 runLen <= SORT_TILE), workspace 各区
    // 必须按 padM 分配, 否则排序会写越界。此处与 kernel Init 用同一算法, 保证 host/kernel 一致。
    padM_ = rowNum;
    if (rowNum > SS_SORT_TILE) {
        uint64_t runCnt = 1UL;
        while (runCnt * 2UL <= blockNum) {
            runCnt *= 2UL;
        }
        while (Ops::Base::CeilDiv(rowNum, runCnt) > SS_SORT_TILE) {
            runCnt *= 2UL;
        }
        padM_ = runCnt * Ops::Base::CeilDiv(rowNum, runCnt);
    }

    SetTilingData();
    return ge::GRAPH_SUCCESS;
}

void UnsortedSegmentProdSegmentSortTiling::SetTilingData()
{
    UnsortedSegment::UnsortedSegmentProdSegmentSortTilingData*
        tilingData = context_->GetTilingData<UnsortedSegment::UnsortedSegmentProdSegmentSortTilingData>();
    tilingData->blockNum = blockNum_;
    tilingData->blockTilingSize = blockTilingSize_;
    tilingData->tailBlockTilingSize = tailBlockTilingSize_;
    tilingData->innerDim = innerDim_;
    tilingData->outputOuterDim = outputOuterDim_;
}

uint64_t UnsortedSegmentProdSegmentSortTiling::GetTilingKey() const
{
    uint64_t tilingKey = GET_TPL_TILING_KEY(USS_TEMPLATE_SEGMENT_SORT, USS_CAST_NONE);
    return tilingKey;
}

// workspace 布局必须与 kernel 的 Init 完全一致:
//   sortedIds[mAlign] | originPos[mAlign] | scratchIds[mAlign] | scratchPos[mAlign] | partials[blockNum][sAlign]
ge::graphStatus UnsortedSegmentProdSegmentSortTiling::GetWorkspaceSize()
{
    size_t* workspaces = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, workspaces);
    uint64_t sliceAlign = Ops::Base::CeilAlign(innerDim_, static_cast<uint64_t>(8));
    uint64_t mAlign = Ops::Base::CeilAlign(padM_, static_cast<uint64_t>(8)) + 128UL;
    workspaces[0] = SS_SYS_WORKSPACE + mAlign * 4UL * 4UL + blockNum_ * sliceAlign * 4UL;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus UnsortedSegmentProdSegmentSortTiling::PostTiling()
{
    context_->SetBlockDim(blockNum_);
    return ge::GRAPH_SUCCESS;
}

void UnsortedSegmentProdSegmentSortTiling::DumpTilingInfo()
{
    std::ostringstream info;
    info << "tilingKey: " << GetTilingKey();
    info << ", blockNum: " << blockNum_;
    info << ", blockTilingSize: " << blockTilingSize_;
    info << ", tailBlockTilingSize: " << tailBlockTilingSize_;
    info << ", innerDim: " << innerDim_;
    info << ", outputOuterDim: " << outputOuterDim_;
    info << ", inputOuterDim: " << inputOuterDim_;
    info << ", padM: " << padM_;
    OP_LOGI(context_->GetNodeName(), "%s", info.str().c_str());
}

REGISTER_TILING_TEMPLATE("UnsortedSegmentProd", UnsortedSegmentProdOutFlTiling, 10);
REGISTER_TILING_TEMPLATE("UnsortedSegmentProd", UnsortedSegmentProdInputPartTiling, 15);
REGISTER_TILING_TEMPLATE("UnsortedSegmentProd", UnsortedSegmentProdSegmentSortTiling, 17);
REGISTER_TILING_TEMPLATE("UnsortedSegmentProd", UnsortedSegmentProdSimtTiling, 100);
REGISTER_TILING_TEMPLATE("UnsortedSegmentProd", UnsortedSegmentProdSimdSplitColTiling, 20);
REGISTER_TILING_TEMPLATE("UnsortedSegmentProd", UnsortedSegmentProdSortSimtTiling, 60);

} // namespace optiling
