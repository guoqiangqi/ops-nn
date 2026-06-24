/* gemma_rms_norm_v2 — op_host Tiling 主线（arch35，Phase 6 framework 对接）。
 *
 * ⚠ 共享纪律（§12 + trap-007）：本文件 **不重写** tiling 算法，直接 #include tiling/ 下唯一一份
 *   函数实现（gemma_rms_norm_v2_tiling_func.h）。host TilingFunc 仅负责：
 *     1) 从 context 取 x/gamma shape、dtype、epsilon、UB/coreNum 真值（GetCoreMemSize/GetCoreNumAiv）；
 *     2) 调用 gemma_tiling::ComputeTiling(...) 得 TilingComputeOut；
 *     3) 把数值写入 RANK 模板 POD（<4>/<8>，REGISTER_NONE_TILING 下经 GetTilingData<POD<R>>() 直写裸码流）；
 *     4) SetTilingKey(GET_TPL_TILING_KEY(RANK, isEmptyTensor, isTailR)) + SetBlockDim + workspace。
 *   禁止在此另写一套 split-axis / 多核 / 对齐逻辑（两份实现即 trap-007 FAIL）。
 *
 * TilingData POD 真值源 = op_kernel/arch35/gemma_rms_norm_v2_tiling_struct.h（kernel GET_TILING_DATA_WITH_STRUCT
 *   直读）；本文件 include 该 POD（与 tiling_func.h 的 POD 二进制兼容，trap-007 单源头）。
 *
 * workspace：ws[0]=GetLibApiWorkSpaceSize()（不可省/不可 0，否则 507035，trap-020）。
 */

#include <string>
#include <sstream>
#include <cstring>

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/platform_util.h"
#include "tiling/platform/platform_ascendc.h"

// 唯一一份 host 自由函数实现（共享复用，trap-007）。内含与 kernel POD 二进制兼容的纯 POD
//   gemma_tiling::GemmaRmsNormV2TilingData<kRank>（无 __aicore__ 成员，host 可直接写裸码流）。
//   kernel 侧 GET_TILING_DATA_WITH_STRUCT 直读同布局 POD，二进制兼容（trap-007 单源头）。
#include "../../tiling/gemma_rms_norm_v2_tiling_func.h"
// TilingKey 模板声明（ASCENDC_TPL_ARGS_DECL → GET_TPL_TILING_KEY 依赖；纯 template_argument.h，host 安全）。
#include "../../op_kernel/arch35/gemma_rms_norm_v2_struct.h"

namespace optiling {

using namespace gemma_tiling;
// host 写的是 tiling_func.h 的纯 POD（与 kernel tiling_struct.h POD 二进制兼容；后者带 __aicore__ 成员，
//   host 编译期不可见，故 host 端统一用 gemma_tiling::GemmaRmsNormV2TilingData）。
template <int64_t kRank>
using GemmaRmsNormV2TilingData = gemma_tiling::GemmaRmsNormV2TilingData<kRank>;

// ── 编译期信息（入图场景依赖；UB/coreNum 真值在 TilingPrepare 取，缓存供 Tiling 用）──
struct GemmaRmsNormV2CompileInfo {
    uint64_t ubSize = 0;
    int64_t  coreNum = 0;
};

// 维测 helper：int64 数组转字符串。
static std::string Arr2String(const int64_t* arr, int64_t n)
{
    std::ostringstream oss;
    oss << "[";
    for (int64_t i = 0; i < n; ++i) {
        oss << arr[i];
        if (i + 1 < n) oss << ",";
    }
    oss << "]";
    return oss.str();
}

// ── dtype 映射：ge::DataType → GemmaDtype（仅 fp32/fp16/bf16 三档；其余 FAIL）──
static bool MapDtype(ge::DataType dt, GemmaDtype* out)
{
    if (dt == ge::DT_FLOAT)        { *out = GemmaDtype::kFp32; return true; }
    if (dt == ge::DT_FLOAT16)      { *out = GemmaDtype::kFp16; return true; }
    if (dt == ge::DT_BF16)         { *out = GemmaDtype::kBf16; return true; }
    return false;
}

// ── 把 ComputeTiling 输出 + strides 灌入 RANK 模板 POD（<4>/<8>），写裸 tiling 码流 ──
template <int64_t kRank>
static void FillTilingData(GemmaRmsNormV2TilingData<kRank>* dst, const TilingComputeOut& out,
                           GemmaDtype dt, float eps, int64_t coreNum,
                           const int64_t shapeF[], int64_t rank)
{
    std::memset(dst, 0, sizeof(GemmaRmsNormV2TilingData<kRank>));

    // 多核切分（fused-A 线性分核；空 Tensor 时 balance 为 0，coreNum 取 1 早退）。
    int64_t usedCore = out.isEmptyTensor ? 1
                       : (out.balance.aLoopCntTotal > 0
                          ? (out.balance.aLoopCntTotal < coreNum ? out.balance.aLoopCntTotal : coreNum)
                          : 1);
    if (usedCore < 1) usedCore = 1;
    dst->coreNum           = usedCore;
    dst->aLoopCntTotal     = out.balance.aLoopCntTotal;
    dst->aBigCoreLoopCnt   = out.balance.aBigCoreLoopCnt;
    dst->aSmallCoreLoopCnt = out.balance.aSmallCoreLoopCnt;
    dst->aBigCoreCnt       = out.balance.aBigCoreCnt;
    dst->blockDim          = usedCore;
    int64_t aUb = out.aUbFactor < 1 ? 1 : out.aUbFactor;
    int64_t aSplitChunkCnt = out.aTotal > 0 ? CeilDiv(out.aTotal, aUb) : 0;
    dst->tailA             = out.aTotal - (aSplitChunkCnt > 0 ? (aSplitChunkCnt - 1) * aUb : 0);
    dst->innerAProd        = 1;
    dst->innerAProdAlign   = out.innerAProdAlign < 1 ? 1 : out.innerAProdAlign;
    dst->aUbFactor         = out.aUbFactor;
    dst->aUbFactorAlign    = out.aUbFactorAlign;
    dst->aBlockFactor      = out.aUbFactor;
    dst->innerRProd        = 1;
    dst->innerRProdAlign   = 1;
    dst->rUbFactor         = out.rUbFactor;
    dst->rUbFactorAlign    = out.rUbFactorAlign;
    dst->perBufElemsSafe   = FloorAlign(out.aUbFactorAlign * out.rUbFactorAlign, kVfOneRepeatElems);
    if (dst->perBufElemsSafe < kVfOneRepeatElems) dst->perBufElemsSafe = kVfOneRepeatElems;
    dst->perBufElems       = out.aUbFactorAlign * out.rUbFactorAlign;
    dst->rLoopCntTotal     = out.rLoopCnt;
    dst->bisectionPos      = out.cache.bisectionPos;
    dst->bisectionTail     = out.cache.bisectionTail;
    dst->cacheCount        = out.cache.cacheCount;
    dst->cacheBufUbSize    = out.cache.cacheCount * out.aUbFactorAlign * kSizeofFp32;
    dst->aSplitChunkCnt    = aSplitChunkCnt;
    dst->aTotal            = out.aTotal;
    dst->rTotal            = out.rTotal;
    dst->mPrefix           = out.mPrefix;
    dst->rankActual        = rank;
    // 修 Bug B：invRTotal/epsilon 以 int64 位承载（bit-cast 写入）——绕过 float 字段 tiling 传输破坏。
    {
        float invR = (out.rTotal > 0) ? (1.0f / static_cast<float>(out.rTotal)) : 0.0f;
        uint32_t ib = 0, eb = 0;
        std::memcpy(&ib, &invR, sizeof(float));
        std::memcpy(&eb, &eps, sizeof(float));
        dst->invRTotalBits = static_cast<int64_t>(ib);
        dst->epsilonBits   = static_cast<int64_t>(eb);
    }
    dst->schMode           = out.schMode;
    dst->rState            = static_cast<int>(out.rState);
    dst->dtypeKey          = static_cast<int>(dt);
    dst->isEmptyTensor     = out.isEmptyTensor ? 1 : 0;

    // per-input strides 预计算（broadcast §5 / B6 / H4；kernel 主循环直读）。
    int64_t inS[8][8]  = {{0}};
    int64_t outS[8][8] = {{0}};
    PrecomputeInputStrides(shapeF, rank, out.mPrefix, inS, outS);
    for (int64_t a = 0; a < kRank; ++a) {
        int64_t xs   = (a < rank) ? inS[0][a]  : 0;
        int64_t gs   = (a < rank) ? inS[1][a]  : 0;
        int64_t ys   = (a < rank) ? outS[0][a] : 0;
        int64_t rs   = (a < rank) ? outS[1][a] : 0;
        dst->input_strides[0][a]  = xs;
        dst->input_strides[1][a]  = gs;
        dst->output_strides[0][a] = ys;
        dst->output_strides[1][a] = rs;
        dst->xStride[a]     = xs;
        dst->gammaStride[a] = gs;
        dst->yStride[a]     = ys;
        dst->rstdStride[a]  = rs;
    }
}

// ── 主线 Tiling 类（GetShapeInfo → DoTilingAndSet<R> → SetTilingKey + SetBlockDim）──
class GemmaRmsNormV2Tiling {
public:
    explicit GemmaRmsNormV2Tiling(gert::TilingContext* ctx) : ctx_(ctx) {}

    ge::graphStatus RunTiling()
    {
        ge::graphStatus ret = GetShapeInfo();
        if (ret != ge::GRAPH_SUCCESS) return ret;

        // RANK 模板分档（PickRankBucket：rank≤4→4 / rank≥5→8）。
        int64_t mapped = (rank_ <= 4) ? GEMMA_RMS_NORM_CUST_RANK_4 : GEMMA_RMS_NORM_CUST_RANK_8;
        if (mapped == GEMMA_RMS_NORM_CUST_RANK_4) {
            ret = DoTilingAndSet<4>();
        } else {
            ret = DoTilingAndSet<8>();
        }
        return ret;
    }

private:
    ge::graphStatus GetShapeInfo()
    {
        auto* ci = reinterpret_cast<const GemmaRmsNormV2CompileInfo*>(ctx_->GetCompileInfo());
        OP_CHECK_NULL_WITH_CONTEXT(ctx_, ci);
        ubSize_ = static_cast<int64_t>(ci->ubSize);
        coreNum_ = ci->coreNum;
        OP_CHECK_IF(coreNum_ <= 0, OP_LOGE(ctx_->GetNodeName(), "coreNum is 0"), return ge::GRAPH_FAILED);
        OP_CHECK_IF(ubSize_ <= 0, OP_LOGE(ctx_->GetNodeName(), "ubSize is 0"), return ge::GRAPH_FAILED);

        // x shape
        auto xShapePtr = ctx_->GetInputShape(0);
        OP_CHECK_NULL_WITH_CONTEXT(ctx_, xShapePtr);
        gert::Shape xs = xShapePtr->GetStorageShape();
        rank_ = static_cast<int64_t>(xs.GetDimNum());
        if (rank_ < 1) rank_ = 1;
        OP_CHECK_IF(rank_ > kMaxRank, OP_LOGE(ctx_->GetNodeName(), "rank %ld > 8", rank_),
                    return ge::GRAPH_FAILED);
        for (int64_t d = 0; d < rank_; ++d) shapeF_[d] = xs.GetDim(d);

        // gamma shape（→ gammaRank → m = rank − gammaRank）
        auto gShapePtr = ctx_->GetInputShape(1);
        OP_CHECK_NULL_WITH_CONTEXT(ctx_, gShapePtr);
        gert::Shape gs = gShapePtr->GetStorageShape();
        gammaRank_ = static_cast<int64_t>(gs.GetDimNum());
        if (gammaRank_ < 1) gammaRank_ = 1;
        OP_CHECK_IF(gammaRank_ > rank_,
                    OP_LOGE(ctx_->GetNodeName(), "gammaRank %ld > rank %ld", gammaRank_, rank_),
                    return ge::GRAPH_FAILED);

        // dtype（x）
        auto inputDesc = ctx_->GetInputDesc(0);
        OP_CHECK_NULL_WITH_CONTEXT(ctx_, inputDesc);
        ge::DataType dt = inputDesc->GetDataType();
        OP_CHECK_IF(!MapDtype(dt, &dtype_),
                    OP_LOGE(ctx_->GetNodeName(), "unsupported dtype %d", static_cast<int>(dt)),
                    return ge::GRAPH_FAILED);

        // epsilon attr（OPTIONAL，默认 1e-6）
        epsilon_ = 1e-6f;
        auto* attrs = ctx_->GetAttrs();
        if (attrs != nullptr && attrs->GetAttrNum() > 0) {
            const float* epsPtr = attrs->GetFloat(0);
            if (epsPtr != nullptr) epsilon_ = *epsPtr;
        }

        OP_LOGI(ctx_->GetNodeName(),
                "GetShapeInfo done rank=%ld gammaRank=%ld m=%ld dtype=%d ub=%ld core=%ld eps=%f",
                rank_, gammaRank_, rank_ - gammaRank_, static_cast<int>(dt), ubSize_, coreNum_,
                static_cast<double>(epsilon_));
        return ge::GRAPH_SUCCESS;
    }

    template <int64_t R>
    ge::graphStatus DoTilingAndSet()
    {
        // 1) 调唯一一份函数实现（共享，trap-007）。
        GemmaTilingEnv env{ubSize_, coreNum_};
        TilingComputeOut out = ComputeTiling(shapeF_, rank_, gammaRank_, dtype_, epsilon_, env);

        // cache tree 超阈 → TILING_FAIL（设计无 group 兜底，主路径 norm≤8192 不触发）。
        OP_CHECK_IF(out.tilingFail,
                    OP_LOGE(ctx_->GetNodeName(),
                            "cache tree over budget: cacheCount=%ld aUbFactorAlign=%ld (>16KB), need smaller tile",
                            out.cache.cacheCount, out.aUbFactorAlign),
                    return ge::GRAPH_FAILED);

        // 2) 写 RANK 模板 POD（裸 tiling 码流；REGISTER_NONE_TILING 下 capacity ≥ sizeof(POD<R>)）。
        auto* tiling = ctx_->GetTilingData<GemmaRmsNormV2TilingData<R>>();
        OP_CHECK_NULL_WITH_CONTEXT(ctx_, tiling);
        FillTilingData<R>(tiling, out, dtype_, epsilon_, coreNum_, shapeF_, rank_);

        // 3) BlockDim
        ctx_->SetBlockDim(static_cast<uint32_t>(tiling->blockDim));

        // 4) TilingKey：GET_TPL_TILING_KEY(RANK, isEmptyTensor, isTailR)（DTYPE 由框架 DTYPE_X 另铺）。
        //    empty 坍缩 isTailR=0（与 _struct.h SEL 一致）。
        uint64_t rankVal      = static_cast<uint64_t>(R);
        uint64_t isEmptyVal   = out.isEmptyTensor ? 1U : 0U;
        uint64_t isTailRVal   = (out.isEmptyTensor ? 0U : (out.isTailR ? 1U : 0U));
        ctx_->SetTilingKey(GET_TPL_TILING_KEY(rankVal, isEmptyVal, isTailRVal));

        // 5) 维测：split / multicore / cache / strides（线上故障定位必打）。
        OP_LOGI(ctx_->GetNodeName(),
                "TilingData split: axis=A aTotal=%ld rTotal=%ld mPrefix=%ld aUbFactor=%ld aUbFactorAlign=%ld "
                "rUbFactor=%ld rUbFactorAlign=%ld aSplitChunkCnt=%ld tailA=%ld",
                tiling->aTotal, tiling->rTotal, tiling->mPrefix, tiling->aUbFactor, tiling->aUbFactorAlign,
                tiling->rUbFactor, tiling->rUbFactorAlign, tiling->aSplitChunkCnt, tiling->tailA);
        OP_LOGI(ctx_->GetNodeName(),
                "TilingData multicore: num_cores=%ld total_tiles=%ld tiles_main=%ld big_loop=%ld cores_tail=%ld blockDim=%ld",
                tiling->coreNum, tiling->aLoopCntTotal, tiling->aSmallCoreLoopCnt, tiling->aBigCoreLoopCnt,
                tiling->aBigCoreCnt, tiling->blockDim);
        OP_LOGI(ctx_->GetNodeName(),
                "TilingData cache: rLoopCntTotal=%ld bisectionPos=%ld bisectionTail=%ld cacheCount=%ld "
                "cacheBufUbSize=%ld invRTotal=%f epsilon=%f schMode=%d rState=%d dtypeKey=%d isEmpty=%d key=%lu",
                tiling->rLoopCntTotal, tiling->bisectionPos, tiling->bisectionTail, tiling->cacheCount,
                tiling->cacheBufUbSize, static_cast<double>(tiling->GetInvRTotal()),
                static_cast<double>(tiling->GetEpsilon()), tiling->schMode, tiling->rState, tiling->dtypeKey,
                tiling->isEmptyTensor,
                static_cast<unsigned long>(GET_TPL_TILING_KEY(rankVal, isEmptyVal, isTailRVal)));
        OP_LOGI(ctx_->GetNodeName(),
                "TilingData strides: xStride=%s gammaStride=%s yStride=%s rstdStride=%s",
                Arr2String(tiling->xStride, R).c_str(), Arr2String(tiling->gammaStride, R).c_str(),
                Arr2String(tiling->yStride, R).c_str(), Arr2String(tiling->rstdStride, R).c_str());

        return ge::GRAPH_SUCCESS;
    }

    gert::TilingContext* ctx_;
    int64_t ubSize_ = 0;
    int64_t coreNum_ = 0;
    int64_t rank_ = 0;
    int64_t gammaRank_ = 0;
    GemmaDtype dtype_ = GemmaDtype::kFp32;
    float epsilon_ = 1e-6f;
    int64_t shapeF_[kMaxRank] = {0};
};

// ── Tiling 入口 ──
static ge::graphStatus TilingFuncGemmaRmsNormV2(gert::TilingContext* context)
{
    GemmaRmsNormV2Tiling t(context);
    ge::graphStatus ret = t.RunTiling();
    if (ret != ge::GRAPH_SUCCESS) return ret;

    // workspace：ws[0]=GetLibApiWorkSpaceSize()（不可省/不可 0，否则 507035 trap-020）。
    size_t* ws = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, ws);
    fe::PlatFormInfos* platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    ws[0] = ascendcPlatform.GetLibApiWorkSpaceSize();
    return ge::GRAPH_SUCCESS;
}

// ── TilingParse：缓存 UB/coreNum 真值入 CompileInfo（入图场景依赖）──
static ge::graphStatus TilingPrepareForGemmaRmsNormV2(gert::TilingParseContext* context)
{
    fe::PlatFormInfos* platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    auto* compileInfo = context->GetCompiledInfo<GemmaRmsNormV2CompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    compileInfo->coreNum = ascendcPlatform.GetCoreNumAiv();
    uint64_t ubSize = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    compileInfo->ubSize = ubSize;
    OP_CHECK_IF(compileInfo->coreNum == 0, OP_LOGE(context, "coreNum is 0"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(compileInfo->ubSize == 0, OP_LOGE(context, "ubSize is 0"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(GemmaRmsNormV2)
    .Tiling(TilingFuncGemmaRmsNormV2)
    .TilingParse<GemmaRmsNormV2CompileInfo>(TilingPrepareForGemmaRmsNormV2);

} // namespace optiling
