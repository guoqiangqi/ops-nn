#ifndef LOGSOFTMAX_GRAD_TILING_H_
#define LOGSOFTMAX_GRAD_TILING_H_

#include "register/tilingdata_base.h"
#include "tiling/tiling_api.h"
namespace optiling {

struct LogSoftmaxGradCompileInfo {
    // 目前 TilingParse 不需要额外信息，留空即可
};
    
// 与内核对齐的 tiling 数据结构
BEGIN_TILING_DATA_DEF(LogSoftmaxGradTilingData)
    TILING_DATA_FIELD_DEF(int64_t, outerSize);
    TILING_DATA_FIELD_DEF(int64_t, axisSize);
    TILING_DATA_FIELD_DEF(int64_t, innerSize);
    TILING_DATA_FIELD_DEF(int64_t, totalElems);
    TILING_DATA_FIELD_DEF(uint32_t, needCoreNum);
    TILING_DATA_FIELD_DEF(uint32_t, tileSize);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(LogSoftmaxGrad, LogSoftmaxGradTilingData)

// 如果你已经用的是 gert::TilingContext + IMPL_OP_OPTILING，
// 下面这个旧的 stub 接口其实可以删掉或先注释掉：
// ge::graphStatus LogSoftmaxGradTilingFunc(TilingDef *tiling);

} // namespace optiling

#endif // LOGSOFTMAX_GRAD_TILING_H_
