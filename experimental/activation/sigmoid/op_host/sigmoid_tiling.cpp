

#include "log/log.h"
#include "util/math_util.h"
#include "tiling_base/tiling_util.h"
#include "tiling/platform/platform_ascendc.h"
#include "register/op_impl_registry.h"
#include "tiling_base/tiling_templates_registry.h"
#include "sigmoid_tiling.h"
#include "tiling_key_name.h"

namespace optiling {
using namespace Ops::NN::OpTiling;
const uint32_t BUFFER_NUM = 2;
#define HIGH_PERFORMANCE 0
#define THRESHOLD_4K     4096
#define THRESHOLD_16K    16384
#define THRESHOLD_64K    65536
#define THRESHOLD_128K   131072
#define THRESHOLD_512K   524288
#define DATA_PER_CORE   1024
#define CORES_TIER1     4
#define CORES_TIER2     8
#define CORES_TIER3     16

struct SigmoidCompileInfo {};

static ge::graphStatus TilingParseForSigmoid([[maybe_unused]] gert::TilingParseContext* context)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE(context, "context is nullptr"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static int limitCoreNum(int maxCoreNum, int inputNum) {
    if (inputNum < THRESHOLD_4K) {
        // 每1024个数据使用1个核心，至少使用1核
        int cores = (inputNum + DATA_PER_CORE - 1) / DATA_PER_CORE;
        return cores > 0 ? cores : 1;
    } else if (inputNum < THRESHOLD_16K) {
        return CORES_TIER1;
    } else if (inputNum < THRESHOLD_64K) {
        return CORES_TIER2;
    } else if (inputNum < THRESHOLD_512K) {
        return CORES_TIER3;
    } else {
        return maxCoreNum;
    }
}
static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    TilingData tiling;
    uint64_t ubSize;
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    auto coreNum = ascendcPlatform.GetCoreNum();

    int64_t blockSize = 32;
    auto socVersion = ascendcPlatform.GetSocVersion();
    auto dataType = context->GetInputDesc(0)->GetDataType();
    
    // Based on the input length and the number of inputs, the number of bytes of the input data type is obtained
    uint32_t inputNum = context->GetInputShape(0)->GetStorageShape().GetShapeSize();
    uint32_t typeLength = 0;
    ge::TypeUtils::GetDataTypeLength(context->GetInputDesc(0)->GetDataType(), typeLength);
    uint32_t inputLength = inputNum * typeLength;
    uint32_t inputBytes = inputLength / inputNum;
    
    coreNum = limitCoreNum(coreNum, inputNum);

    uint32_t ubDataNumber = 10;
    uint64_t tilingKey = 0;
    

#if defined(HIGH_PERFORMANCE)&&HIGH_PERFORMANCE == 1
    if (socVersion == platform_ascendc::SocVersion::ASCEND310P && dataType == ge::DT_BF16) {
        tilingKey = TILING_KEY_POLY_WITH_CAST; //使用多项式计算且需要cast
    } else if (socVersion == platform_ascendc::SocVersion::ASCEND310P){
        tilingKey = TILING_KEY_POLY_NO_CAST; //使用多项式计算但无需cast
    } else if (dataType == ge::DT_BF16) {
        tilingKey = TILING_KEY_COMMON_WITH_CAST; //常规计算需要转为float
    } else
#endif
    if ((socVersion == platform_ascendc::SocVersion::ASCEND910    ||
        socVersion == platform_ascendc::SocVersion::ASCEND910_93 ||
        socVersion == platform_ascendc::SocVersion::ASCEND910B   ||
        socVersion == platform_ascendc::SocVersion::ASCEND310P)  && 
        (dataType == ge::DT_FLOAT16 || dataType == ge::DT_BF16)){
        tilingKey = TILING_KEY_COMMON_WITH_CAST;// 常规计算需要转为float
        ubDataNumber = 6; //输入输出双缓冲
    } else {
        tilingKey = TILING_KEY_COMMON_NO_CAST;// 常规计算无需转类型
        ubDataNumber = 5;
    }
    if (socVersion == platform_ascendc::SocVersion::ASCEND910){
        tilingKey += TILING_KEY_CLIP_INPUT_OFFSET; //需要裁剪输入
    }
    context->SetTilingKey(tilingKey);


    // The number of 32B data blocks that can be used for each data. DOUBLE BUFFER is already counted here
    uint32_t tileBlockNum = (ubSize / blockSize) / ubDataNumber;
    uint32_t tileDataNum = (tileBlockNum * blockSize) / inputBytes;

    // Input data for 32B alignment
    uint32_t inputLengthAlgin32 = (((inputLength + blockSize - 1) / blockSize) * blockSize);
    // There is at least 32B of data on each core, satisfying several settings for several cores. The maximum number of audits is the actual number of audits
    coreNum = (coreNum <  inputLengthAlgin32 / blockSize) ? coreNum : inputLengthAlgin32 / blockSize;
    coreNum = (coreNum >= 1) ? coreNum : 1;
    uint32_t everyCoreInputBlockNum = inputLengthAlgin32 / blockSize / coreNum;
    uint32_t tailBlockNum = (inputLengthAlgin32 / blockSize) % coreNum;
    
    // Small chunks are calculated and sliced several times using the number of data on each core
    uint32_t smallCoreDataNum = everyCoreInputBlockNum * blockSize / inputBytes;
    uint32_t smallTileNum = everyCoreInputBlockNum / tileBlockNum;
    uint32_t finalSmallTileNum = (everyCoreInputBlockNum % tileBlockNum) == 0 ? smallTileNum : smallTileNum + 1;
    // Tail block calculation for small chunks of data
    uint32_t smallTailDataNum = smallCoreDataNum - (tileDataNum * smallTileNum);
    smallTailDataNum = smallTailDataNum == 0 ? tileDataNum : smallTailDataNum;
    
    // The total length of a large block of data is 32B larger than that of a small block of data
    everyCoreInputBlockNum += 1;
    uint32_t bigCoreDataNum = everyCoreInputBlockNum * blockSize / inputBytes;
    uint32_t bigTileNum = everyCoreInputBlockNum / tileBlockNum;
    uint32_t finalBigTileNum = (everyCoreInputBlockNum % tileBlockNum) == 0 ? bigTileNum : bigTileNum + 1;
    uint32_t bigTailDataNum = bigCoreDataNum - tileDataNum * bigTileNum;
    bigTailDataNum = bigTailDataNum == 0 ? tileDataNum : bigTailDataNum;
    
    tiling.set_smallCoreDataNum(smallCoreDataNum);
    tiling.set_bigCoreDataNum(bigCoreDataNum);
    tiling.set_tileDataNum(tileDataNum);
    tiling.set_smallTailDataNum(smallTailDataNum);
    tiling.set_bigTailDataNum(bigTailDataNum);
    tiling.set_finalSmallTileNum(finalSmallTileNum);
    tiling.set_finalBigTileNum(finalBigTileNum);
    tiling.set_tailBlockNum(tailBlockNum);

    
    context->SetBlockDim(coreNum);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;
    return ge::GRAPH_SUCCESS;

}
IMPL_OP_OPTILING(Sigmoid).Tiling(TilingFunc).TilingParse<SigmoidCompileInfo>(TilingParseForSigmoid);
}
