#include "l1_loss_grad_tiling.h"
#include "register/op_def_registry.h"
#include "register/op_impl_registry.h"
#include "graph/utils/type_utils.h"
#include "tiling/platform/platform_ascendc.h"
#include "../op_kernel/l1_loss_grad_tiling_data.h"
#include "../op_kernel/l1_loss_grad_tiling_key.h"
#include "securec.h"
#include <iostream>
#include <string>

// 定义常用的宏，方便错误检查
#define OP_LOGE(ctx, msg) std::cerr << "[ERROR] " << msg << std::endl;
#define OP_CHECK_IF(cond, log, ret) \
    if (cond) {                     \
        log;                        \
        ret;                        \
    }
#define OP_CHECK_NULL_WITH_CONTEXT(ctx, ptr) \
    if (ptr == nullptr) {                    \
        OP_LOGE(ctx, #ptr " is null");       \
        return ge::GRAPH_FAILED;             \
    }

namespace optiling {

#define BLOCK_SIZE 32U
// 组合 UB 使用的粗略系数：predict/label/grads/output 再加临时，参考设计文档 UB_FACTOR≈4~5
#define UB_DATA_NUMBER 8U 
constexpr uint32_t UB_FACTOR = 5;
constexpr uint32_t BUFFER_NUM = 2;

// 1. TilingParse
static ge::graphStatus TilingParseForL1LossGrad([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

// 2. 获取平台信息
static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE(context, "context is nullptr"), return ge::GRAPH_FAILED);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    coreNum = ascendcPlatform.GetCoreNumAiv(); // 910B使用Aiv
    if(coreNum == 0) coreNum = 1;
    
    OP_CHECK_IF(ubSize == 0, OP_LOGE(context, "ubSize is 0"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

// 3. 获取 Workspace 大小
static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE(context, "context is nullptr"), return ge::GRAPH_FAILED);

    // 与 UT 预期保持一致，按 16MB 申请 workspace。若平台需要可改为实际查询值。
    constexpr uint32_t WORKSPACE_BYTES = 16 * 1024 * 1024;
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    if (currentWorkspace != nullptr) {
        currentWorkspace[0] = WORKSPACE_BYTES;
    }
    return ge::GRAPH_SUCCESS;
}

// 4. 获取 Shape 和属性
static ge::graphStatus GetShapeAttrsInfo(
    gert::TilingContext* context,
    uint64_t& inputNum,
    uint64_t& inputBytes,
    float& scaleValue,
    uint32_t& dtype)
{
    OP_CHECK_IF(context == nullptr || context->GetInputShape(1) == nullptr,
                OP_LOGE(context, "context error"), return ge::GRAPH_FAILED);

    // predict是输入1（输入顺序为 grads, predict, label）
    inputNum = context->GetInputShape(1)->GetStorageShape().GetShapeSize();
    OP_CHECK_IF(inputNum == 0, OP_LOGE(context, "inputNum is 0"), return ge::GRAPH_FAILED);

    auto inputDataType = context->GetInputDesc(1)->GetDataType();
    if (inputDataType == ge::DT_FLOAT) {
        dtype = 0;
    } else if (inputDataType == ge::DT_FLOAT16) {
        dtype = 1;
    } else if (inputDataType == ge::DT_BF16) {
        dtype = 2;
    } else {
        return ge::GRAPH_FAILED;
    }

    uint32_t typeLength = 0;
    ge::TypeUtils::GetDataTypeLength(inputDataType, typeLength);
    OP_CHECK_IF(typeLength == 0, OP_LOGE(context, "typeLength is 0"), return ge::GRAPH_FAILED);
    inputBytes = typeLength;

    std::string reduction = "mean";
    auto* attrs = context->GetAttrs();
    if (attrs != nullptr && attrs->GetAttrNum() > 0) {
        const char* reductionStr = attrs->GetAttrPointer<char>(0);
        if (reductionStr != nullptr) {
            reduction = std::string(reductionStr);
        }
    }
    scaleValue = 1.0f;
    if (reduction == "mean") {
        scaleValue = 1.0f / static_cast<float>(inputNum);
    }

    return ge::GRAPH_SUCCESS;
}

// 5. 计算核心切分参数
static inline uint64_t AlignUp(uint64_t x, uint64_t align)
{
    return (x + align - 1) / align * align;
}

static inline uint64_t DivCeil(uint64_t a, uint64_t b)
{
    return (a + b - 1) / b;
}

// 6. 主 Tiling 函数 
static ge::graphStatus L1LossGradTilingFunc(gert::TilingContext* context)
{
    // [1] 获取 TilingData 指针
    L1LossGradTilingData* tiling = context->GetTilingData<L1LossGradTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    
    // [2] 初始化清零
    memset_s(tiling, sizeof(L1LossGradTilingData), 0, sizeof(L1LossGradTilingData));

    uint64_t ubSize;
    int64_t coreNum;
    // [3] 获取 UB 大小和可用核数
    OP_CHECK_IF(GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetPlatformInfo error"), return ge::GRAPH_FAILED);

    uint64_t inputNum, inputBytes;
    float scaleValue = 1.0f;
    uint32_t dtype = 0;
    // [4] 获取输入元素个数、每个元素的字节数、缩放系数(1/N)及数据类型
    OP_CHECK_IF(GetShapeAttrsInfo(context, inputNum, inputBytes, scaleValue, dtype) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetShapeAttrsInfo error"), return ge::GRAPH_FAILED);

    // [5] 计算对齐后的总块数 (Block = 32 Bytes)
    uint64_t totalBytes = inputNum * inputBytes;
    uint64_t totalAligned = AlignUp(totalBytes, BLOCK_SIZE);
    uint64_t totalBlockNum = totalAligned / BLOCK_SIZE;
    OP_CHECK_IF(totalBlockNum == 0, OP_LOGE(context, "totalBlockNum is 0"), return ge::GRAPH_FAILED);

    // [6] 核数调整
    // 如果总数据块数少于核数（例如只有 10 个块，但有 20 个核），则只启动 10 个核
    if (static_cast<uint64_t>(coreNum) > totalBlockNum) {
        coreNum = static_cast<int64_t>(totalBlockNum);
    }
    if (coreNum <= 0) {
        coreNum = 1; // 兜底至少 1 个核
    }

    // [7] 计算基准块数和余数
    uint64_t everyCoreBlockNum = totalBlockNum / static_cast<uint64_t>(coreNum);
    uint64_t tailBlockNum = totalBlockNum % static_cast<uint64_t>(coreNum);// 余数

    // [8] 计算每个核的数据量（大核多一块）
    uint64_t smallCoreDataNum = (everyCoreBlockNum * BLOCK_SIZE) / inputBytes;
    uint64_t bigCoreDataNum = ((everyCoreBlockNum + 1) * BLOCK_SIZE) / inputBytes;

    // [9] 计算 UB 能容纳的最大 Block 数
    // UB_FACTOR=5: 预留给 predict, label, grads, output, diff 等 tensor 的空间系数
    // BUFFER_NUM=2: 双缓冲，UB 必须分两份
    uint64_t tileBlockNum = (ubSize / BLOCK_SIZE) / UB_FACTOR / BUFFER_NUM;
    if (tileBlockNum == 0) tileBlockNum = 1;

    // [10] 转换为单次搬运的元素个数
    uint64_t tileDataNum = (tileBlockNum * BLOCK_SIZE) / inputBytes;
    if (tileDataNum == 0) tileDataNum = 1;

    // [11] 边界约束
    // 单次切分量不需要超过单核的总任务量
    uint64_t maxCoreDataNum = (smallCoreDataNum > bigCoreDataNum) ? smallCoreDataNum : bigCoreDataNum;
    if (tileDataNum > maxCoreDataNum) {
        tileDataNum = maxCoreDataNum;
    }
    if (tileDataNum > inputNum) {
        tileDataNum = inputNum;
        coreNum = 1;
        everyCoreBlockNum = totalBlockNum; // 全部给单核
        tailBlockNum = 0;
        smallCoreDataNum = inputNum;
        bigCoreDataNum = inputNum;
    }

    // [12] Lambda 函数：计算循环次数和尾部数据量
    // 分块计数：向上取整得到 tileNum，余数决定 tailDataNum
    auto CalcTileInfo = [&](uint64_t coreDataNum, uint64_t& finalTileNum, uint64_t& tailDataNum) {
        finalTileNum = DivCeil(coreDataNum, tileDataNum);
        uint64_t remain = coreDataNum % tileDataNum;
        tailDataNum = (remain == 0) ? tileDataNum : remain;
    };

    // 分别为小核和大核计算循环次数和尾部数据量
    uint64_t finalSmallTileNum, finalBigTileNum, smallTailDataNum, bigTailDataNum;
    CalcTileInfo(smallCoreDataNum, finalSmallTileNum, smallTailDataNum);
    CalcTileInfo(bigCoreDataNum, finalBigTileNum, bigTailDataNum);

    tiling->smallCoreDataNum = smallCoreDataNum;
    tiling->bigCoreDataNum = bigCoreDataNum;
    tiling->finalBigTileNum = finalBigTileNum;
    tiling->finalSmallTileNum = finalSmallTileNum;
    tiling->tileDataNum = tileDataNum;
    tiling->smallTailDataNum = smallTailDataNum;
    tiling->bigTailDataNum = bigTailDataNum;
    tiling->tailBlockNum = tailBlockNum;
    tiling->scaleValue = scaleValue;
    tiling->dtype = dtype;

    GetWorkspaceSize(context);

    context->SetBlockDim(coreNum);
    uint64_t tilingKey = GET_TPL_TILING_KEY(0);
    context->SetTilingKey(tilingKey);

    return ge::GRAPH_SUCCESS;
}

// 7. 注册
IMPL_OP_OPTILING(L1LossGrad).Tiling(L1LossGradTilingFunc).TilingParse<L1LossGradCompileInfo>(TilingParseForL1LossGrad);

} // namespace optiling