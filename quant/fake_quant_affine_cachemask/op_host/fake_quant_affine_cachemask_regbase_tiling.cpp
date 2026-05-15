/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * CANN Open Software License Agreement Version 2.0
 */

/*!
 * \file fake_quant_affine_cachemask_tiling_arch35.cpp
 * \brief Tiling 入口（arch35 / ascend950）。覆盖 16 个 TilingKey 实例（4 PT + 4 TPC + 4 PC + 4 PH）。
 *
 * 计算流程：
 *   1. GetPlatformInfo()     → coreNum, ubSize
 *   2. GetOpInputs()         → totalNum, scaleNumel, xDtype, zpDtype, axisVal, qmin, qmax
 *   3. GetWorkspaceSize()    → workspace[0] = 16MB
 *   4. SelectMode()          → perMode (0=PT / 2=PC / 3=PH)
 *   5. CalcTiling()          → 按 perMode 分发到 CalcPTTiling / CalcPCTiling / CalcPHTiling
 *   6. WriteTilingData()     → 集中写 TilingData 字段
 *   7. ASCENDC_TPL_SEL_PARAM → 设置 TilingKey
 *
 * per-mode 路由（仅在 Tiling 内决策，aclnn 不变）：
 *   - scale.numel == 1                              → PER_MODE=0 (PerTensor)
 *   - scale.numel  > 1, axis ∈ {-1, rank-1} (尾轴)  → PER_MODE=2 (PerChannel)
 *   - 其它（scale.numel>1 且 axis 不在尾轴）         → PER_MODE=3 (PerHead)
 *   注：TPC (PER_MODE=1) 实例保留但不再从此路由（向后兼容）。
 */

#include <algorithm>
#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/arch35/fake_quant_affine_cachemask_tiling_data.h"
#include "../op_kernel/arch35/fake_quant_affine_cachemask_tiling_key.h"

namespace optiling {
namespace fakequantaffinecachemaskregbase {

using Ops::Base::CeilDiv;
using Ops::Base::CeilAlign;

// ---------------------------------------------------------------------------
// 常量
// ---------------------------------------------------------------------------
constexpr size_t   WORKSPACE_NUM  = 1;
constexpr uint32_t WS_SYS_SIZE    = 16U * 1024U * 1024U;

constexpr size_t INPUT_IDX_X     = 0;
constexpr size_t INPUT_IDX_SCALE = 1;
constexpr size_t INPUT_IDX_ZP    = 2;
constexpr size_t ATTR_IDX_AXIS   = 0;
constexpr size_t ATTR_IDX_QMIN   = 1;
constexpr size_t ATTR_IDX_QMAX   = 2;

// VL 按 fp32 视图（VF 主步长 = 64）
constexpr int64_t VL_FP32              = 64;
constexpr int64_t RESERVED_UB_BYTES    = 1024;
constexpr int64_t CACHE_LINE_BYTES     = 32;   // arch35 cache line
constexpr int64_t BLOCK_SIZE_ELEMS     = 8;    // 32B / sizeof(fp32)，PH blockAxis=2 判据

constexpr int64_t EMPIRICAL_SMALL_THRESHOLD = 4096;
constexpr int64_t EMPIRICAL_SMALL_TILE_LEN  = 512;

// UB 活节点字节数（DB=2）
// per-tensor / per-head：inX + outY + outMask + fixed(scale 32B + zp 32B)
constexpr int64_t kPTFp32BytesPerElem = 4 * 2 + 4 * 2 + 1 * 2;  // 18
constexpr int64_t kPTFp32FixedBytes   = 32 + 32;
constexpr int64_t kPTFp16BytesPerElem = 2 * 2 + 2 * 2 + 1 * 2;  // 10
constexpr int64_t kPTFp16FixedBytes   = 32 + 32;

static_assert(kPTFp32BytesPerElem == 18, "fp32 per-tensor bytesPerElem mismatch");
static_assert(kPTFp16BytesPerElem == 10, "fp16 per-tensor bytesPerElem mismatch");

// ---------------------------------------------------------------------------
// 数据结构：各分支计算结果的中间载体，统一传给 WriteTilingData
// ---------------------------------------------------------------------------
struct TilingResult {
    // 核切分
    int64_t blockFactor     = 0;
    int64_t blockTailFactor = 0;
    int64_t blockAxis       = 0;
    int64_t blockUnion      = 1;
    int64_t numCore         = 0;
    // UB 切分
    int64_t ubAxis          = 0;
    int64_t baseN           = 1;
    int64_t baseLen         = 0;
    int64_t tileLength      = 0;   // per-tensor 专用，保留向后兼容
    // 合轴后形状
    int64_t dim0            = 1;
    int64_t dim1            = 0;
    int64_t dim2            = 0;
    // 旧字段兼容（PC/TPC/PH kernel 仍在读）
    int64_t axisDim         = 0;
    int64_t tailNum         = 0;
    int64_t headNum         = 0;
    int64_t tailDim         = 0;
    int64_t scaleLen        = 0;
};

// ---------------------------------------------------------------------------
// 辅助函数
// ---------------------------------------------------------------------------
static int64_t GetCoreNum(int64_t factor, int64_t coreNum)
{
    if (factor <= 0 || coreNum <= 0) { return 0; }
    int64_t elePerCore = CeilDiv(factor, coreNum);
    return CeilDiv(factor, elePerCore);
}

static int64_t GetCoreNumDoubleCut(int64_t shapeDim0, int64_t shapeDim1, int64_t coreNum)
{
    if (shapeDim0 <= 0) { return 0; }
    int64_t yCoreNum = coreNum / shapeDim0;
    if (yCoreNum == 0) { return 0; }
    return shapeDim0 * GetCoreNum(shapeDim1, yCoreNum);
}

static int64_t DtypeBytes(ge::DataType dt)
{
    return (dt == ge::DT_FLOAT16) ? 2 : 4;
}

static void GetPTProfile(ge::DataType xDtype, int64_t* bpe, int64_t* fixed)
{
    if (xDtype == ge::DT_FLOAT16) {
        *bpe   = kPTFp16BytesPerElem;
        *fixed = kPTFp16FixedBytes;
    } else {
        *bpe   = kPTFp32BytesPerElem;
        *fixed = kPTFp32FixedBytes;
    }
}

static int64_t ComputeTileLength(
    int64_t ubSize, int64_t workElems, int64_t perCoreElems,
    int64_t bytesPerElem, int64_t fixedBytes)
{
    if (bytesPerElem <= 0) { return VL_FP32; }
    int64_t avail      = ubSize - fixedBytes - RESERVED_UB_BYTES;
    int64_t maxTileLen = (avail > 0) ? (avail / bytesPerElem) : VL_FP32;
    int64_t tileLen    = (maxTileLen / VL_FP32) * VL_FP32;
    if (tileLen < VL_FP32) { tileLen = VL_FP32; }

    if (workElems > 0 && workElems <= EMPIRICAL_SMALL_THRESHOLD) {
        int64_t small = std::min<int64_t>(EMPIRICAL_SMALL_TILE_LEN, CeilAlign(workElems, VL_FP32));
        if (small < tileLen) { tileLen = small; }
    }
    if (perCoreElems > 0 && perCoreElems < tileLen) {
        int64_t coreTile = CeilAlign(perCoreElems, VL_FP32);
        if (coreTile < tileLen) { tileLen = coreTile; }
        if (tileLen < VL_FP32)  { tileLen = VL_FP32; }
    }
    return tileLen;
}

// ---------------------------------------------------------------------------
// 平台 / Workspace
// ---------------------------------------------------------------------------
static ge::graphStatus GetPlatformInfo(
    gert::TilingContext* context, int64_t* coreNum, int64_t* ubSize)
{
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    *coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(*coreNum == 0, OP_LOGE(context, "coreNum is 0"), return ge::GRAPH_FAILED);

    uint64_t ubSizeU = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSizeU);
    *ubSize = static_cast<int64_t>(ubSizeU);
    OP_CHECK_IF(*ubSize <= 0, OP_LOGE(context, "ubSize is 0"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
{
    size_t* ws = context->GetWorkspaceSizes(WORKSPACE_NUM);
    OP_CHECK_NULL_WITH_CONTEXT(context, ws);
    ws[0] = WS_SYS_SIZE;
    return ge::GRAPH_SUCCESS;
}

// ---------------------------------------------------------------------------
// Step 1：SelectMode — 路由判断
// ---------------------------------------------------------------------------
static uint32_t SelectMode(int64_t scaleNumel, int64_t axisVal, int64_t xRank)
{
    if (scaleNumel <= 1) { return 0U; }  // PerTensor
    const bool isTailAxis = (axisVal == -1) || (xRank > 0 && axisVal == xRank - 1);
    return isTailAxis ? 2U : 3U;          // PerChannel : PerHead
}

// ---------------------------------------------------------------------------
// Step 2：CalcPTTiling — per-tensor 分核 + UB
// ---------------------------------------------------------------------------
static ge::graphStatus CalcPTTiling(
    gert::TilingContext* context,
    int64_t totalNum, ge::DataType xDtype,
    int64_t coreNum, int64_t ubSize,
    TilingResult* r)
{
    // MergeInputShape: (1, totalNum)
    const int64_t tBytes        = DtypeBytes(xDtype);
    const int64_t cacheLineElems = CACHE_LINE_BYTES / tBytes;

    int64_t cacheSegs       = CeilDiv(totalNum, cacheLineElems);
    int64_t actCoreNum      = GetCoreNum(cacheSegs, coreNum);
    int64_t blockFactor     = CeilDiv(cacheSegs, actCoreNum) * cacheLineElems;
    int64_t usedCoreNum     = CeilDiv(totalNum, blockFactor);
    int64_t blockTailFactor = totalNum - blockFactor * (usedCoreNum - 1);
    if (blockTailFactor <= 0) { blockTailFactor = blockFactor; }

    int64_t bpe = 0, fixed = 0;
    GetPTProfile(xDtype, &bpe, &fixed);

    r->blockFactor     = blockFactor;
    r->blockTailFactor = blockTailFactor;
    r->blockAxis       = 1;   // 切 dim1（N 轴），§3.1 规范
    r->blockUnion      = 1;
    r->numCore         = usedCoreNum;
    r->ubAxis          = 1;
    r->baseN           = 1;
    r->baseLen         = 0;
    r->tileLength      = ComputeTileLength(ubSize, totalNum, blockFactor, bpe, fixed);
    r->dim0            = 1;
    r->dim1            = totalNum;
    r->dim2            = 0;

    OP_LOGD(context->GetNodeName(),
            "FakeQuant PT: tBytes=%ld cle=%ld bf=%ld btf=%ld used=%ld total=%ld",
            tBytes, cacheLineElems, blockFactor, blockTailFactor, usedCoreNum, totalNum);
    return ge::GRAPH_SUCCESS;
}

// ---------------------------------------------------------------------------
// Step 3：CalcTPCTiling — transpose-per-channel（向后兼容，不路由至此）
// ---------------------------------------------------------------------------
static ge::graphStatus CalcTPCTiling(
    gert::TilingContext* context,
    int64_t totalNum, int64_t scaleNumel,
    ge::DataType xDtype, ge::DataType zpDtype,
    int64_t coreNum, int64_t ubSize,
    TilingResult* r)
{
    int64_t axisDim = scaleNumel;
    OP_CHECK_IF(axisDim <= 0 || totalNum % axisDim != 0,
                OP_LOGE(context, "TPC axisDim invalid: axisDim=%ld totalNum=%ld", axisDim, totalNum),
                return ge::GRAPH_FAILED);
    int64_t tailNum = totalNum / axisDim;

    int64_t blockFactor     = std::max<int64_t>(1, CeilDiv(axisDim, coreNum));
    int64_t usedCoreNum     = CeilDiv(axisDim, blockFactor);
    int64_t blockTailFactor = axisDim - blockFactor * (usedCoreNum - 1);

    // UB profile：scale/zp 一次性加载整个 axisDim
    int64_t tSize  = DtypeBytes(xDtype);
    int64_t zpSize = DtypeBytes(zpDtype);
    int64_t scaleBytes = std::max<int64_t>(32, ((axisDim * tSize  + 31) / 32) * 32);
    int64_t zpBytes    = std::max<int64_t>(32, ((axisDim * zpSize + 31) / 32) * 32);
    int64_t fixedBytes = scaleBytes + zpBytes;
    int64_t bpe        = (xDtype == ge::DT_FLOAT16) ? kPTFp16BytesPerElem : kPTFp32BytesPerElem;

    r->blockFactor     = blockFactor;
    r->blockTailFactor = blockTailFactor;
    r->blockAxis       = 0;
    r->blockUnion      = 1;
    r->numCore         = usedCoreNum;
    r->ubAxis          = 0;
    r->baseN           = 1;
    r->baseLen         = 0;
    r->tileLength      = ComputeTileLength(ubSize, tailNum, tailNum, bpe, fixedBytes);
    r->dim0            = 1;
    r->dim1            = axisDim;
    r->dim2            = 0;
    r->axisDim         = axisDim;
    r->tailNum         = tailNum;

    OP_LOGD(context->GetNodeName(),
            "FakeQuant TPC: tile=%ld bf=%ld btf=%ld used=%ld axisDim=%ld tailNum=%ld",
            r->tileLength, blockFactor, blockTailFactor, usedCoreNum, axisDim, tailNum);
    return ge::GRAPH_SUCCESS;
}

// ---------------------------------------------------------------------------
// Step 4：CalcPCTiling — per-channel 分核 + UB（双轴枚举）
// ---------------------------------------------------------------------------
static ge::graphStatus CalcPCTiling(
    gert::TilingContext* context,
    int64_t totalNum, int64_t scaleNumel,
    ge::DataType xDtype, ge::DataType zpDtype,
    int64_t coreNum, int64_t ubSize,
    TilingResult* r)
{
    // MergeInputShape PC: (headNum, tailDim)
    int64_t tailDim = scaleNumel;
    OP_CHECK_IF(tailDim <= 0 || totalNum % tailDim != 0,
                OP_LOGE(context, "PC tailDim invalid: tailDim=%ld totalNum=%ld", tailDim, totalNum),
                return ge::GRAPH_FAILED);
    int64_t headNum = totalNum / tailDim;
    int64_t dim0 = headNum, dim1 = tailDim;

    const int64_t tBytes         = DtypeBytes(xDtype);
    const int64_t cacheLineElems = CACHE_LINE_BYTES / tBytes;

    // 枚举 blockAxis=0（切行）vs blockAxis=1（切列）
    int64_t actCore0     = GetCoreNum(dim0, coreNum);
    int64_t dim1Segs     = CeilDiv(dim1, cacheLineElems);
    int64_t actCore1     = GetCoreNum(dim1Segs, coreNum);

    int64_t blockAxis, actCoreNum, blockFactor, blockTailFactor;
    if (actCore0 >= actCore1) {
        blockAxis       = 0;
        actCoreNum      = actCore0;
        blockFactor     = std::max<int64_t>(1, CeilDiv(dim0, actCoreNum));
        blockTailFactor = dim0 - blockFactor * (actCoreNum - 1);
    } else {
        blockAxis       = 1;
        actCoreNum      = actCore1;
        blockFactor     = CeilDiv(dim1Segs, actCoreNum) * cacheLineElems;
        blockTailFactor = dim1 - blockFactor * (actCoreNum - 1);
    }
    if (blockTailFactor <= 0) { blockTailFactor = blockFactor; }

    // UB 切分：baseN × baseLen 二维 tile
    const int64_t zBytes           = DtypeBytes(zpDtype);
    const int64_t DB               = 2;
    const int64_t bytesPerLenAtN1  = (tBytes + tBytes + 1 + tBytes + zBytes) * DB;
    const int64_t bytesPerNRow     = (tBytes + tBytes + 1) * DB;
    const int64_t bytesScalePerLen = (tBytes + zBytes) * DB;
    const int64_t availableUb      = ubSize - RESERVED_UB_BYTES;

    int64_t maxBase = (bytesPerLenAtN1 > 0) ? (availableUb / bytesPerLenAtN1) : VL_FP32;
    maxBase = (maxBase / cacheLineElems) * cacheLineElems;
    if (maxBase < cacheLineElems) { maxBase = cacheLineElems; }

    int64_t blockBase = CeilAlign(
        (blockAxis == 0) ? dim1 : blockFactor, cacheLineElems);

    int64_t baseN = 1, baseLen = 0, ubAxis = 1;
    if (blockBase <= maxBase / 2) {
        baseLen              = blockBase;
        int64_t scaleZpBytes = bytesScalePerLen * baseLen;
        int64_t leftBytes    = availableUb - scaleZpBytes;
        int64_t blockInnerN  = (blockAxis == 0) ? blockFactor : dim0;
        int64_t maxN         = (leftBytes > 0 && bytesPerNRow > 0)
            ? leftBytes / (bytesPerNRow * baseLen) : 1;
        baseN  = std::max<int64_t>(1, std::min(maxN, blockInnerN));
        ubAxis = 0;
    } else {
        baseLen = std::max(cacheLineElems, std::min(blockBase, maxBase));
        baseN   = 1;
        ubAxis  = 1;
    }

    r->blockFactor     = blockFactor;
    r->blockTailFactor = blockTailFactor;
    r->blockAxis       = blockAxis;
    r->blockUnion      = 1;
    r->numCore         = actCoreNum;
    r->ubAxis          = ubAxis;
    r->baseN           = baseN;
    r->baseLen         = baseLen;
    r->tileLength      = baseLen;
    r->dim0            = dim0;
    r->dim1            = dim1;
    r->dim2            = 0;
    r->headNum         = headNum;
    r->tailDim         = tailDim;

    OP_LOGD(context->GetNodeName(),
            "FakeQuant PC: blockAxis=%ld baseN=%ld baseLen=%ld maxBase=%ld "
            "bf=%ld btf=%ld used=%ld headNum=%ld tailDim=%ld",
            blockAxis, baseN, baseLen, maxBase, blockFactor, blockTailFactor,
            actCoreNum, headNum, tailDim);
    return ge::GRAPH_SUCCESS;
}

// ---------------------------------------------------------------------------
// Step 5：CalcPHTiling — per-head 分核 + UB（三轴枚举）
// ---------------------------------------------------------------------------
static ge::graphStatus CalcPHTiling(
    gert::TilingContext* context,
    const gert::StorageShape* xShapeArg,
    int64_t xRank, int64_t axisVal, int64_t scaleNumel,
    ge::DataType xDtype, ge::DataType zpDtype,
    int64_t coreNum, int64_t ubSize,
    TilingResult* r)
{
    // MergeInputShape PH: (B, M=scaleLen, N)
    int64_t axisNorm = (axisVal < 0) ? (xRank + axisVal) : axisVal;
    int64_t dim0 = 1;
    for (int64_t d = 0; d < axisNorm; ++d) {
        dim0 *= xShapeArg->GetStorageShape().GetDim(d);
    }
    int64_t dim1 = xShapeArg->GetStorageShape().GetDim(axisNorm);  // = scaleNumel
    int64_t dim2 = 1;
    for (int64_t d = axisNorm + 1; d < xRank; ++d) {
        dim2 *= xShapeArg->GetStorageShape().GetDim(d);
    }
    OP_CHECK_IF(dim1 <= 0 || dim2 <= 0,
                OP_LOGE(context, "PH shape invalid: dim0=%ld dim1=%ld dim2=%ld axisNorm=%ld",
                        dim0, dim1, dim2, axisNorm),
                return ge::GRAPH_FAILED);

    const int64_t tBytes         = DtypeBytes(xDtype);
    const int64_t cacheLineElems = CACHE_LINE_BYTES / tBytes;
    const int64_t dim2CacheSegs  = CeilDiv(dim2, cacheLineElems);

    // 三轴并行度枚举
    int64_t usedCore0 = GetCoreNum(dim0, coreNum);
    int64_t usedCore1 = GetCoreNumDoubleCut(dim0, dim1, coreNum);
    int64_t usedCore2 = GetCoreNumDoubleCut(dim0 * dim1, dim2CacheSegs, coreNum);

    int64_t blockAxis  = 0;
    int64_t actCoreNum = usedCore0;
    if (usedCore1 > actCoreNum) { blockAxis = 1; actCoreNum = usedCore1; }
    if (usedCore2 > actCoreNum && dim2 > BLOCK_SIZE_ELEMS) {
        blockAxis = 2; actCoreNum = usedCore2;
    }

    // 按选定轴计算 blockFactor / blockTailFactor / blockUnion
    int64_t blockFactor = 0, blockTailFactor = 0, blockUnion = 1;
    if (blockAxis == 0) {
        blockFactor     = std::max<int64_t>(1, CeilDiv(dim0, actCoreNum));
        blockTailFactor = dim0 - blockFactor * (actCoreNum - 1);
        blockUnion      = 1;
    } else if (blockAxis == 1) {
        blockUnion      = std::max<int64_t>(1, actCoreNum / dim0);
        blockFactor     = std::max<int64_t>(1, CeilDiv(dim1, blockUnion));
        blockTailFactor = dim1 - blockFactor * (blockUnion - 1);
    } else {
        blockUnion      = std::max<int64_t>(1, actCoreNum / (dim0 * dim1));
        blockFactor     = std::max<int64_t>(cacheLineElems,
                              CeilDiv(dim2CacheSegs, blockUnion) * cacheLineElems);
        blockTailFactor = dim2 - blockFactor * (blockUnion - 1);
    }
    if (blockTailFactor <= 0) { blockTailFactor = blockFactor; }

    // UB 切分（三级退化，参考 quantize CalcPerHeadUBFactor）
    const int64_t zBytes          = DtypeBytes(zpDtype);
    const int64_t DB              = 2;
    const int64_t bytesPerLenPerN = (tBytes + tBytes + 1) * DB;
    const int64_t availableUb     = ubSize - RESERVED_UB_BYTES - 32 - 32;  // 减 scale/zp 固定段

    int64_t maxBase = (bytesPerLenPerN > 0) ? (availableUb / bytesPerLenPerN) : VL_FP32;
    maxBase = (maxBase / cacheLineElems) * cacheLineElems;
    if (maxBase < cacheLineElems) { maxBase = cacheLineElems; }

    int64_t dim2Aligned      = CeilAlign(dim2, cacheLineElems);
    int64_t blockSizeAligned = CeilAlign(blockFactor, cacheLineElems);

    int64_t ubAxis = 0, baseN = 1, baseLen = 0;
    if (blockAxis == 0) {
        if (dim1 * dim2Aligned <= maxBase) {
            ubAxis = 0; baseN = dim1; baseLen = dim2Aligned;
        } else if (dim2Aligned <= maxBase) {
            ubAxis = 1;
            baseN  = std::max<int64_t>(1, maxBase / dim2Aligned);
            baseLen = dim2Aligned;
        } else {
            ubAxis = 2; baseN = 1; baseLen = maxBase;
        }
    } else if (blockAxis == 1) {
        if (dim2Aligned <= maxBase) {
            ubAxis  = 1;
            baseN   = std::max<int64_t>(1, std::min(blockFactor, maxBase / dim2Aligned));
            baseLen = dim2Aligned;
        } else {
            ubAxis = 2; baseN = 1; baseLen = maxBase;
        }
    } else {
        ubAxis  = 2;
        baseN   = 1;
        baseLen = std::max(cacheLineElems, std::min(blockSizeAligned, maxBase));
    }

    r->blockFactor     = blockFactor;
    r->blockTailFactor = blockTailFactor;
    r->blockAxis       = blockAxis;
    r->blockUnion      = blockUnion;
    r->numCore         = actCoreNum;
    r->ubAxis          = ubAxis;
    r->baseN           = baseN;
    r->baseLen         = baseLen;
    r->tileLength      = baseLen;
    r->dim0            = dim0;
    r->dim1            = dim1;
    r->dim2            = dim2;
    r->axisDim         = scaleNumel;
    r->headNum         = dim0 * dim1;
    r->tailDim         = dim2;
    r->scaleLen        = scaleNumel;

    OP_LOGD(context->GetNodeName(),
            "FakeQuant PH: dim0=%ld dim1=%ld dim2=%ld blockAxis=%ld blockUnion=%ld "
            "bf=%ld btf=%ld used=%ld ubAxis=%ld baseN=%ld baseLen=%ld scaleLen=%ld",
            dim0, dim1, dim2, blockAxis, blockUnion,
            blockFactor, blockTailFactor, actCoreNum, ubAxis, baseN, baseLen, scaleNumel);
    return ge::GRAPH_SUCCESS;
}

// ---------------------------------------------------------------------------
// Step 6：WriteTilingData — 集中写 TilingData 字段
// ---------------------------------------------------------------------------
static void WriteTilingData(
    gert::TilingContext* context,
    FakeQuantAffineCachemaskRegbaseTilingData* tiling,
    const TilingResult& r)
{
    tiling->blockFactor     = r.blockFactor;
    tiling->blockTailFactor = r.blockTailFactor;
    tiling->tileLength      = r.tileLength;
    tiling->baseN           = r.baseN;
    tiling->baseLen         = r.baseLen;
    tiling->dim0            = r.dim0;
    tiling->dim1            = r.dim1;
    tiling->dim2            = r.dim2;
    tiling->blockAxis       = r.blockAxis;
    tiling->ubAxis          = r.ubAxis;
    tiling->numCore         = r.numCore;
    tiling->blockUnion      = r.blockUnion;
    tiling->scaleLen        = r.scaleLen;
    // 旧字段兼容
    tiling->axisDim         = r.axisDim;
    tiling->tailNum         = r.tailNum;
    tiling->headNum         = r.headNum;
    tiling->tailDim         = r.tailDim;

    context->SetBlockDim(r.numCore > 0 ? static_cast<uint32_t>(r.numCore) : 1U);
}

// ---------------------------------------------------------------------------
// 入口
// ---------------------------------------------------------------------------
ge::graphStatus FakeQuantAffineCachemaskTilingFunc(gert::TilingContext* context)
{
    // 1. 平台信息
    int64_t coreNum = 0, ubSize = 0;
    OP_CHECK_IF(GetPlatformInfo(context, &coreNum, &ubSize) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetPlatformInfo error"), return ge::GRAPH_FAILED);

    // 2. 读取算子输入
    auto xShapePtr = context->GetInputShape(INPUT_IDX_X);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShapePtr);
    int64_t totalNum = xShapePtr->GetStorageShape().GetShapeSize();
    int64_t xRank    = static_cast<int64_t>(xShapePtr->GetStorageShape().GetDimNum());

    auto scaleShapePtr = context->GetInputShape(INPUT_IDX_SCALE);
    OP_CHECK_NULL_WITH_CONTEXT(context, scaleShapePtr);
    int64_t scaleNumel = scaleShapePtr->GetStorageShape().GetShapeSize();

    auto xDescPtr = context->GetInputDesc(INPUT_IDX_X);
    OP_CHECK_NULL_WITH_CONTEXT(context, xDescPtr);
    ge::DataType xDtype = xDescPtr->GetDataType();

    auto zpDescPtr = context->GetInputDesc(INPUT_IDX_ZP);
    OP_CHECK_NULL_WITH_CONTEXT(context, zpDescPtr);
    ge::DataType zpDtype = zpDescPtr->GetDataType();

    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const int64_t* axisPtr = attrs->GetAttrPointer<int64_t>(ATTR_IDX_AXIS);
    const int64_t* qminPtr = attrs->GetAttrPointer<int64_t>(ATTR_IDX_QMIN);
    const int64_t* qmaxPtr = attrs->GetAttrPointer<int64_t>(ATTR_IDX_QMAX);
    OP_CHECK_NULL_WITH_CONTEXT(context, axisPtr);
    OP_CHECK_NULL_WITH_CONTEXT(context, qminPtr);
    OP_CHECK_NULL_WITH_CONTEXT(context, qmaxPtr);

    // 3. Workspace
    OP_CHECK_IF(GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetWorkspaceSize error"), return ge::GRAPH_FAILED);

    // 4. TilingData 初始化（公共字段）
    auto* tiling = context->GetTilingData<FakeQuantAffineCachemaskRegbaseTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_IF(memset_s(tiling, sizeof(*tiling), 0, sizeof(*tiling)) != EOK,
                OP_LOGE(context, "memset tiling data error"), return ge::GRAPH_FAILED);
    tiling->totalNum = totalNum;
    tiling->quantMin = *qminPtr;
    tiling->quantMax = *qmaxPtr;
    tiling->axis     = *axisPtr;

    // 5. SelectMode
    int64_t axisVal = *axisPtr;
    uint32_t perMode = SelectMode(scaleNumel, axisVal, xRank);

    // 空 tensor 早返回
    if (totalNum == 0) {
        int64_t bpe = 0, fixed = 0;
        GetPTProfile(xDtype, &bpe, &fixed);
        tiling->tileLength = ComputeTileLength(ubSize, 0, 0, bpe, fixed);
        tiling->blockUnion = 1;
        context->SetBlockDim(1);
        ASCENDC_TPL_SEL_PARAM(context, static_cast<uint32_t>(xDtype),
                              static_cast<uint32_t>(zpDtype), perMode);
        return ge::GRAPH_SUCCESS;
    }

    // 6. CalcTiling（按 perMode 分发）
    TilingResult r;
    ge::graphStatus st = ge::GRAPH_FAILED;
    if (perMode == 0U) {
        st = CalcPTTiling(context, totalNum, xDtype, coreNum, ubSize, &r);
    } else if (perMode == 1U) {
        st = CalcTPCTiling(context, totalNum, scaleNumel, xDtype, zpDtype, coreNum, ubSize, &r);
    } else if (perMode == 2U) {
        st = CalcPCTiling(context, totalNum, scaleNumel, xDtype, zpDtype, coreNum, ubSize, &r);
    } else {
        st = CalcPHTiling(context, xShapePtr, xRank, axisVal,
                          scaleNumel, xDtype, zpDtype, coreNum, ubSize, &r);
    }
    if (st != ge::GRAPH_SUCCESS) { return st; }

    // 7. WriteTilingData
    WriteTilingData(context, tiling, r);

    // 8. TilingKey
    ASCENDC_TPL_SEL_PARAM(context, static_cast<uint32_t>(xDtype),
                          static_cast<uint32_t>(zpDtype), perMode);
    return ge::GRAPH_SUCCESS;
}

}  // namespace fakequantaffinecachemaskregbase
}  // namespace optiling
