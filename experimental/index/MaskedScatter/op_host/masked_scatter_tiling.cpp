/**
 * MaskedScatter 算子 Host 侧 Tiling 实现
 *
 * Tiling 策略：
 *   - 将 x/mask 的总元素数均分到各核心
 *   - 每个核心内按 tileSize 分块处理
 *   - tilingkey=0: updates 为标量（元素数为1），直接读取
 *   - tilingkey=1: updates 为张量，按 mask 中 True 的顺序依次读取
 */

#include "log/log.h"
#include "util/math_util.h"
#include "op_host/tiling_util.h"
#include "op_host/tiling_templates_registry.h"
#include "../op_kernel/masked_scatter_tiling_data.h"
#include "../op_kernel/masked_scatter_tiling_key.h"

namespace optiling {

constexpr uint32_t WS_SYS_SIZE = 0;
struct MaskedScatterCompileInfo {};

static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE(context, "context is nullptr"), return ge::GRAPH_FAILED);
    size_t usrSize = 0;
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = usrSize + sysWorkspaceSize;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus MaskedScatterTilingFunc(gert::TilingContext* context)
{
    MaskedScatterTilingData* tiling = context->GetTilingData<MaskedScatterTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_IF(
        memset_s(tiling, sizeof(MaskedScatterTilingData), 0, sizeof(MaskedScatterTilingData)) != EOK,
        OP_LOGE(context, "set tiling data error"), return ge::GRAPH_FAILED);

    // ---------- 1. 平台信息 ----------
    uint64_t ubSize;
    uint32_t coreNum;
    auto plat = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    plat.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    coreNum = plat.GetCoreNum();

    // ---------- 2. 输入 shape ----------
    // x: 输入张量 (input 0)
    // mask: 布尔掩码 (input 1)
    // updates: 更新张量 (input 2)
    auto xShape       = context->GetInputShape(0)->GetStorageShape();
    auto updatesShape = context->GetInputShape(2)->GetStorageShape();

    // ---------- 3. 计算总元素数 ----------
    uint32_t totalElements = 1;
    for (int32_t i = 0; i < xShape.GetDimNum(); i++) {
        totalElements *= static_cast<uint32_t>(xShape.GetDim(i));
    }
    uint32_t updatesElements = 1;
    for (int32_t i = 0; i < updatesShape.GetDimNum(); i++) {
        updatesElements *= static_cast<uint32_t>(updatesShape.GetDim(i));
    }

    OP_CHECK_IF(totalElements == 0,
        OP_LOGE(context, "totalElements is 0"), return ge::GRAPH_FAILED);

    // ---------- 4. 获取 dtype 长度 ----------
    uint32_t typeLength = 0;
    auto dt = context->GetInputDesc(0)->GetDataType();
    ge::TypeUtils::GetDataTypeLength(dt, typeLength);
    if (typeLength == 0) typeLength = 4;

    // ---------- 5. 计算对齐单位 ----------
    uint32_t alignNum = 32 / typeLength;
    if (alignNum == 0) alignNum = 1;

    // ---------- 6. 确定使用核心数 ----------
    uint32_t usedCoreNum = coreNum;
    if (totalElements < coreNum) {
        usedCoreNum = totalElements;
    }
    if (usedCoreNum == 0) usedCoreNum = 1;

    // ---------- 7. 单核心处理数据量 ----------
    // coreDataNum = ceil(totalElements / usedCoreNum)
    uint32_t coreDataNum = (totalElements + usedCoreNum - 1) / usedCoreNum;
    // 对齐到 alignNum
    coreDataNum = (coreDataNum + alignNum - 1) / alignNum * alignNum;

    // ---------- 8. 计算 tileSize ----------
    // UB 内存分配：x buffer + mask buffer + y buffer，各 BUFFER_NUM 份
    constexpr uint64_t RESERVED_UB = 2048;
    constexpr uint32_t BUFFER_NUM  = 2;
    uint64_t availUb = (ubSize > RESERVED_UB) ? (ubSize - RESERVED_UB) : (ubSize / 2);
    // 每个元素占用：x(typeLength) + mask(1 byte) + y(typeLength)，乘以 BUFFER_NUM
    uint64_t bytesPerElem = (typeLength * 2 + 1) * BUFFER_NUM;
    uint64_t maxTileElems = (bytesPerElem > 0) ? (availUb / bytesPerElem) : 1024;
    // 对齐
    if (alignNum > 1) {
        maxTileElems = (maxTileElems / alignNum) * alignNum;
    }
    if (maxTileElems == 0) maxTileElems = alignNum;
    if (maxTileElems > coreDataNum) maxTileElems = coreDataNum;

    uint32_t tileSize = static_cast<uint32_t>(maxTileElems);

    // ---------- 9. 计算 tileNum 和 tailDataNum ----------
    uint32_t tileNum     = (coreDataNum + tileSize - 1) / tileSize;
    uint32_t tailDataNum = coreDataNum % tileSize;
    if (tailDataNum == 0 && tileNum > 0) tailDataNum = tileSize;

    // ---------- 10. 计算 tilingkey ----------
    // tilingkey=0: updates 为标量（元素数为1），直接读取
    // tilingkey=1: updates 为张量，按 mask 中 True 的顺序依次读取
    uint32_t tilingKey = (updatesElements == 1) ? TILING_KEY_SCALAR : TILING_KEY_TENSOR;

    // ---------- 11. 写入 Tiling 参数 ----------
    tiling->totalElements   = totalElements;
    tiling->updatesElements = updatesElements;
    tiling->coreDataNum     = coreDataNum;
    tiling->tileNum         = tileNum;
    tiling->tileSize        = tileSize;
    tiling->tailDataNum     = tailDataNum;
    tiling->coreNum         = usedCoreNum;
    tiling->tilingKey       = tilingKey;

    // ---------- 12. workspace / blockDim ----------
    OP_CHECK_IF(
        GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetWorkspaceSize error"),
        return ge::GRAPH_FAILED);
    context->SetBlockDim(usedCoreNum);
    context->SetTilingKey(tilingKey);

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForMaskedScatter(
    [[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(MaskedScatter)
    .Tiling(MaskedScatterTilingFunc)
    .TilingParse<MaskedScatterCompileInfo>(TilingParseForMaskedScatter);

} // namespace optiling
