#include <cmath>

#include "log/log.h"             
#include "tiling_base/tiling_util.h"
#include "tiling_base/tiling_templates_registry.h"
#include "pp_matmul_fp16_nz/op_kernel/pp_matmul_fp16_nz_tiling_data.h"
#include "pp_matmul_fp16_nz/op_kernel/pp_matmul_fp16_nz_tiling_key.h"

namespace {
    uint32_t BLK = 16;
    uint32_t AXES_ALIGN_SIZE = 512;
    uint32_t FP16_SIZE = 2;
    uint32_t FP32_SIZE = 4;
    uint32_t L0AB_PP_FP16 = 131072;
    uint32_t L0CSIZE = 262144;
    uint32_t CUBE_BLK = 256;
    uint32_t L2SIZE = 8 * 1024 * 1024;
    float L2_BW = 5.0f;
    float HBM_BW = 1.0f;
}

namespace optiling {                                                                            

template<typename T>
inline T CeilDiv(T num, T div)
{
    return div == 0 ? 0 : (num + div - 1) / div;
}

struct PpMatmulFp16NzCompileInfo {};

static ge::graphStatus TilingParseForPpMatmulFp16Nz([[maybe_unused]] gert::TilingParseContext*
context) {
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus PpMatmulFp16NzTilingFunc(gert::TilingContext* context) {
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

    auto td = context->GetTilingData<PpMatmulFp16NzTilingData>();
    if (!td) return ge::GRAPH_FAILED;

    auto platformInfo = context->GetPlatformInfo();
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    uint32_t cores = ascendcPlatform.GetCoreNum();

    bool priFlag = (M >= N);

    uint32_t bestBaseM = 16;
    uint32_t bestBaseN = 16;
    float costMin = 1e9;
    uint32_t baseMax = AXES_ALIGN_SIZE / FP16_SIZE;
    for (uint32_t baseM = 16; baseM <= baseMax; baseM <<= 1)
        for (uint32_t baseN = 16; baseN <= baseMax; baseN <<= 1) {
            if (L0CSIZE < FP32_SIZE * baseM * baseN) 
                continue;
            
            uint32_t m0c = baseM;
            uint32_t n0c = baseN;
            uint32_t ml = CeilDiv(M, m0c);
            uint32_t nl = CeilDiv(N, n0c);
            uint32_t cn = batch * ml * nl;
            uint32_t bd = std::min(cn, cores);

            uint32_t mOnce = (bd < nl) ? m0c : (bd / nl) * m0c;
            uint32_t nOnce = (bd < nl) ? cores * n0c : N;

            float ac = (static_cast<uint64_t>(mOnce) * K * FP16_SIZE > L2SIZE) ? L2_BW / HBM_BW : 1.0f;
            float bc = (static_cast<uint64_t>(nOnce) * K * FP16_SIZE > L2SIZE) ? L2_BW / HBM_BW : 1.0f;
            float cost = 1.0f / (ac * n0c) + 1.0f / (bc * m0c);

            if (cost < costMin) {
                costMin = cost;
                bestBaseM = m0c;
                bestBaseN = n0c;
            }
        }

    uint32_t s = bestBaseM + bestBaseN;
    uint32_t kMax = s ? (L0AB_PP_FP16 / s) : L0AB_PP_FP16;
    uint32_t bestBaseK = (kMax < CUBE_BLK) ? (kMax / BLK * BLK) : (kMax / CUBE_BLK * CUBE_BLK);

    td->opShape.batchSize = batch;
    td->opShape.m = M;
    td->opShape.k = K;
    td->opShape.n = N;
    td->opShape.m0 = bestBaseM;
    td->opShape.k0 = bestBaseK;
    td->opShape.n0 = bestBaseN;
    td->mLoop = CeilDiv(M, bestBaseM);
    td->kLoop = CeilDiv(K, bestBaseK);
    td->nLoop = CeilDiv(N, bestBaseN);
    td->coreLoop = batch * td->mLoop * td->nLoop;
    td->blockDim = cores;
    td->splitk = 1; // not used in code?

    auto attrs = context->GetAttrs();
    bool tA = *attrs->GetAttrPointer<bool>(0);
    bool tB = *attrs->GetAttrPointer<bool>(1);

    bool enablePreload = (td->kLoop > 1) || (td->coreLoop > cores);


    uint32_t swizzlDirect = (td->mLoop > td->nLoop ? 0 : 1);
    uint32_t swizzlDim = (swizzlDirect == 0) ? td->mLoop : td->nLoop;
    td->swizzlCount = std::max(1u, (uint32_t)std::sqrt((float)swizzlDim));

    td->swizzlDirect = swizzlDirect;

    uint64_t tilingKey = GET_TPL_TILING_KEY(swizzlDirect, tA, tB, enablePreload);

    td->tilingKey = tilingKey;
    td->blockDim = cores;
    
    context->SetBlockDim(std::min(cores, td->coreLoop));
    context->SetTilingKey(tilingKey);

    // Allocate workspace for kernel DFX (printf/DumpTensor)                                                                                
    size_t* workspaces = context->GetWorkspaceSizes(1);                                                                                     
    if (workspaces) {                                                                                                                       
        workspaces[0] = 1 * 1024 * 1024;  // 1MB for DFX                                                                                    
    }                                                                                                                                       

    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(PpMatmulFp16Nz).Tiling(PpMatmulFp16NzTilingFunc).TilingParse<PpMatmulFp16NzCompileInfo>(TilingParseForPpMatmulFp16Nz);
} // namespace optiling