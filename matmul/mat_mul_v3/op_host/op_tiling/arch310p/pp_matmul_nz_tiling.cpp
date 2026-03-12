#include "pp_matmul_nz_tiling.h"

#include <cmath>
#include <algorithm>

#include "log/log.h"
#include "error_util.h"
#include "platform/platform_ascendc.h"
#include "mat_mul_v3/op_kernel/arch310p/pp_matmul_nz_tiling_data.h"
#include "mat_mul_v3/op_kernel/mat_mul_v3_tiling_key.h"

namespace {
constexpr uint32_t BLK = 16;
constexpr uint32_t AXES_ALIGN_SIZE = 512;
constexpr uint32_t FP16_SIZE = 2;
constexpr uint32_t FP32_SIZE = 4;
constexpr uint32_t L0AB_PP_FP16 = 131072;
constexpr uint32_t L0CSIZE = 262144;
constexpr uint32_t CUBE_BLK = 256;
constexpr uint32_t L2SIZE = 8 * 1024 * 1024;
constexpr float L2_BW = 5.0f;
constexpr float HBM_BW = 1.0f;

template<typename T>
inline T CeilDiv(T num, T div)
{
    return div == 0 ? 0 : (num + div - 1) / div;
}
} // namespace

namespace optiling {

bool IsPpMatmulNzScenario(gert::TilingContext *context)
{
    if (context == nullptr) return false;

    fe::PlatFormInfos *platformInfo = context->GetPlatformInfo();
    if (platformInfo == nullptr) return false;

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    if (ascendcPlatform.GetSocVersion() != platform_ascendc::SocVersion::ASCEND310P) {
        return false;
    }

    auto descB = context->GetInputDesc(1);
    if (descB == nullptr) return false;

    ge::Format formatB = static_cast<ge::Format>(ge::GetPrimaryFormat(descB->GetStorageFormat()));
    if (formatB != ge::FORMAT_FRACTAL_NZ) return false;

    auto descA = context->GetInputDesc(0);
    if (descA == nullptr) return false;

    ge::Format formatA = static_cast<ge::Format>(ge::GetPrimaryFormat(descA->GetStorageFormat()));
    if (formatA != ge::FORMAT_FRACTAL_NZ) return false;

    ge::DataType dtypeA = descA->GetDataType();
    return (dtypeA == ge::DT_FLOAT16);
}

ge::graphStatus PpMatmulNzTilingFunc(gert::TilingContext *context)
{
    auto x1Shape = context->GetInputShape(0);
    auto x2Shape = context->GetInputShape(1);
    if (!x1Shape || !x2Shape) return ge::GRAPH_FAILED;

    auto x1Origin = x1Shape->GetOriginShape();
    auto x2Origin = x2Shape->GetOriginShape();
    auto dims = x1Origin.GetDimNum();
    uint32_t batch = 1, M, K, N;

    if (dims == 2) {
        M = x1Origin.GetDim(0);
        K = x1Origin.GetDim(1);
        N = x2Origin.GetDim(1);
    } else if (dims == 3) {
        batch = x1Origin.GetDim(0);
        M = x1Origin.GetDim(1);
        K = x1Origin.GetDim(2);
        N = x2Origin.GetDim(2);
    } else {
        return ge::GRAPH_FAILED;
    }

    auto platformInfo = context->GetPlatformInfo();
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    uint32_t cores = ascendcPlatform.GetCoreNum();

    // Tile selection cost model
    uint32_t bestBaseM = 16;
    uint32_t bestBaseN = 16;
    float costMin = 1e9f;
    uint32_t baseMax = AXES_ALIGN_SIZE / FP16_SIZE;
    for (uint32_t baseM = 16; baseM <= baseMax; baseM <<= 1) {
        for (uint32_t baseN = 16; baseN <= baseMax; baseN <<= 1) {
            if (L0CSIZE < FP32_SIZE * baseM * baseN)
                continue;

            uint32_t ml = CeilDiv(M, baseM);
            uint32_t nl = CeilDiv(N, baseN);
            uint32_t cn = batch * ml * nl;
            uint32_t bd = std::min(cn, cores);

            uint32_t mOnce = (bd < nl) ? baseM : (bd / nl) * baseM;
            uint32_t nOnce = (bd < nl) ? cores * baseN : N;

            float ac = (static_cast<uint64_t>(mOnce) * K * FP16_SIZE > L2SIZE) ? L2_BW / HBM_BW : 1.0f;
            float bc = (static_cast<uint64_t>(nOnce) * K * FP16_SIZE > L2SIZE) ? L2_BW / HBM_BW : 1.0f;
            float cost = 1.0f / (ac * baseN) + 1.0f / (bc * baseM);

            if (cost < costMin) {
                costMin = cost;
                bestBaseM = baseM;
                bestBaseN = baseN;
            }
        }
    }

    uint32_t s = bestBaseM + bestBaseN;
    uint32_t kMax = s ? (L0AB_PP_FP16 / s) : L0AB_PP_FP16;
    uint32_t bestBaseK = (kMax < CUBE_BLK) ? (kMax / BLK * BLK) : (kMax / CUBE_BLK * CUBE_BLK);

    // Read transpose attrs
    auto attrs = context->GetAttrs();
    bool tA = *attrs->GetAttrPointer<bool>(0);
    bool tB = *attrs->GetAttrPointer<bool>(1);

    uint32_t mLoop = CeilDiv(M, bestBaseM);
    uint32_t kLoop = CeilDiv(K, bestBaseK);
    uint32_t nLoop = CeilDiv(N, bestBaseN);
    uint32_t coreLoop = batch * mLoop * nLoop;

    bool enablePreload = (kLoop > 1) || (coreLoop > cores);

    uint32_t swizzlDirect = (mLoop > nLoop ? 0 : 1);
    uint32_t swizzlDim = (swizzlDirect == 0) ? mLoop : nLoop;
    uint32_t swizzlCount = std::max(1u, (uint32_t)std::sqrt((float)swizzlDim));

    // Encode pp_matmul tiling key: bits [2]=tA, [1]=tB, [0]=enablePreload
    uint32_t ppTilingKey = (static_cast<uint32_t>(tA) << 2) |
                           (static_cast<uint32_t>(tB) << 1) |
                           static_cast<uint32_t>(enablePreload);

    // Write PpMatmulFp16NzTilingData directly to raw tiling buffer
    PpMatmulFp16NzTilingData td{};
    td.opShape.batchSize = batch;
    td.opShape.m = M;
    td.opShape.k = K;
    td.opShape.n = N;
    td.opShape.m0 = bestBaseM;
    td.opShape.k0 = bestBaseK;
    td.opShape.n0 = bestBaseN;
    td.mLoop = mLoop;
    td.kLoop = kLoop;
    td.nLoop = nLoop;
    td.coreLoop = coreLoop;
    td.swizzlCount = swizzlCount;
    td.tilingKey = ppTilingKey;
    td.blockDim = cores;
    td.swizzlDirect = swizzlDirect;
    td.splitk = 1;

    OPS_CHECK_NULL_WITH_CONTEXT(context, context->GetRawTilingData());
    size_t tilingDataSize = sizeof(PpMatmulFp16NzTilingData);
    errno_t ret = memcpy_s(context->GetRawTilingData()->GetData(),
                           context->GetRawTilingData()->GetCapacity(),
                           &td, tilingDataSize);
    if (ret != EOK) {
        OP_LOGE(context->GetNodeName(), "memcpy_s failed, ret=%d", ret);
        return ge::GRAPH_FAILED;
    }
    context->GetRawTilingData()->SetDataSize(tilingDataSize);

    // V3 tiling key: use the single 310P NZ combo
    uint64_t v3TilingKey = GET_TPL_TILING_KEY(
        static_cast<uint64_t>(MAT_MUL_V3_BASE_FULLLOAD),
        static_cast<uint64_t>(MAT_MUL_V3_BASE_SPLIT_K),
        static_cast<uint64_t>(MAT_MUL_V3_BASE_FIXOPTI),
        static_cast<uint64_t>(MAT_MUL_V3_MIXND2NZ_FALSE),
        static_cast<uint64_t>(MAT_MUL_V3_K_NOT_SHIFT));
    context->SetTilingKey(v3TilingKey);
    context->SetBlockDim(std::min(cores, coreLoop));

    size_t *workspaces = context->GetWorkspaceSizes(1);
    if (workspaces != nullptr) {
        workspaces[0] = 0;
    }

    OP_LOGI(context->GetNodeName(),
            "PpMatmulNz tiling: M=%u K=%u N=%u batch=%u m0=%u k0=%u n0=%u cores=%u blockDim=%u",
            M, K, N, batch, bestBaseM, bestBaseK, bestBaseN, cores, std::min(cores, coreLoop));

    return ge::GRAPH_SUCCESS;
}

} // namespace optiling
