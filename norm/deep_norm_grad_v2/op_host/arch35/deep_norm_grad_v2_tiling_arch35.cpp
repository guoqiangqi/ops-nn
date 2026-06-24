/* deep_norm_grad_v2 — op_host tiling 入口（arch35 / DAV_3510）。Phase 6 developer 填实。
 *
 * 两部分：
 *   ① HostTilingProbe（保留）：证明 op_host 编译单元真正链接到 tiling/ 共享自由函数实现
 *      （reduce.trap-007 单源；与 verify/UT 调同一套 NormalizeAxes / UbSplit / FindSplitAxis / TilingKey 编码）。
 *   ② optiling framework 胶水（新增）：TilingContext 取 shape/dtype/attr → 调共享自由函数 → 填【kernel POD】
 *      （op_kernel/arch35/deep_norm_grad_v2_tiling_struct.h::DeepNormGradV2TilingData<RANK>，
 *       这是 kernel apt GET_TILING_DATA_WITH_STRUCT 读的真值结构）→ SetTilingKey（ASCENDC_TPL_SEL_PARAM
 *       isRank8×isTailR，dtype 由 DTYPE_DY 框架注入）→ SetBlockDim → workspace（GetLibApiWorkSpaceSize，trap-020）
 *       → SetNeedAtomic(true)（REDUCE-B AtomicAdd 前提：框架 kernel launch 前对 atomic 输出 GM 清零，MED-1）。
 *
 * ⚠ kernel POD ≠ tiling/ 的 namespaced POD：kernel 实际读 op_kernel/arch35 的全局 DeepNormGradV2TilingData<RANK>。
 *   本文件 include 该头并按 kernel 字段口径填表（split/multicore/max_bro_shape/input_strides/aUbFactorAlignA/...）。
 */
#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"

// ① 共享自由函数（单源；HostTilingProbe 用）。
#include "deep_norm_grad_v2_tiling_impl.h"
// ② kernel POD 真值结构（optiling 填表对象；含 ASCENDC_TPL_* via struct.h 链）。
#include "../../op_kernel/arch35/deep_norm_grad_v2_tiling_struct.h"
#include "../../op_kernel/arch35/deep_norm_grad_v2_struct.h"   // ASCENDC_TPL_ARGS_DECL + key 编解码（GET_TPL_TILING_KEY 用）

// ─────────────────────────────────────────────────────────────────────────────
// ① HostTilingProbe（保留：单源链接自检桩）
// ─────────────────────────────────────────────────────────────────────────────
namespace deep_norm_grad_v2_tiling {

struct HostTilingProbe {
    static int32_t NormalizeReduceA(uint64_t shape[], AxisType ty[], int32_t n) {
        return NormalizeAxes(shape, ty, n);
    }
    static UbSplitResult SolveUbSplit(uint64_t totalA, uint64_t rTotal, uint64_t dtypeBytes,
                                      uint64_t coreNum) {
        UbSplitResult r{};
        bool isTailR = false;
        uint64_t aInit = UbSplitStep1_InitA(/*maxInnerAInit*/16384, dtypeBytes, totalA, coreNum, false);
        const uint64_t bytesPerRElem = 120;
        uint64_t rUb = UbSplitStep2_R(kNetBytes, aInit, bytesPerRElem, rTotal, kAlignElems,
                                      /*outBytes*/0, isTailR);
        uint64_t aExp = UbSplitStep3_ExpandA(aInit, rUb, rTotal, kNetBytes,
                                             /*bytesPerAElem*/dtypeBytes * 4, totalA, kAlignElems, 0);
        r.aUbFactor = aExp;
        r.aUbFactorAlign = CeilAlign(aExp, kAlignElems);
        r.rUbFactor = rUb;
        r.rUbFactorAlign = CeilAlign(rUb, kAlignElems);
        r.rLoopCnt = CeilDiv(rTotal, rUb);
        r.isTailR = isTailR;
        return r;
    }
    static bool CacheGuard(uint64_t rLoopCntTotal, uint64_t aTotalAlign, uint64_t iaa) {
        return CheckCacheBudget(rLoopCntTotal, aTotalAlign, iaa);
    }
    static SplitAxisResult PickSplit(const uint64_t shape[], int32_t rank) {
        return FindSplitAxisSafe(shape, rank, kPerBufElemsCap);
    }
    static bool ShapeCompatible(const uint64_t inShape[], const uint64_t maxBroShape[], int32_t rank) {
        return CheckBroadcastShape(inShape, maxBroShape, rank);
    }
    static int32_t Key(uint64_t rank, DtypeX dt, RState rs, bool empty) {
        return EncodeTilingKey(rank, dt, rs, empty);
    }
    static int32_t SelectKey(uint64_t rank, DtypeX dt,
                             uint64_t aLoopCntTotal, uint64_t rLoopCntTotal, uint64_t coreNum,
                             bool isTailR, bool isEmpty, bool cacheOk) {
        TemplateType tt = PickTemplateType(aLoopCntTotal, rLoopCntTotal, coreNum);
        if (!cacheOk && !isEmpty && rLoopCntTotal >= 2ULL) tt = TemplateType::kGroup;
        return EncodeTilingKey(rank, dt, tt, isTailR, isEmpty);
    }
};

} // namespace deep_norm_grad_v2_tiling

// ─────────────────────────────────────────────────────────────────────────────
// ② optiling framework 胶水（填 kernel POD + key + blockdim + workspace + atomic clean）
// ─────────────────────────────────────────────────────────────────────────────
namespace optiling {

using Ops::Base::CeilDiv;
using Ops::Base::CeilAlign;
using Ops::Base::FloorAlign;
namespace dng = deep_norm_grad_v2_tiling;   // 共享自由函数命名空间别名

// 输入/输出下标（与 OpDef / kernel POD 锁定）。
constexpr size_t kInIdxDy    = 0;
constexpr size_t kInIdxX     = 1;
constexpr size_t kInIdxGamma = 3;
constexpr size_t kAttrIdxAlpha = 0;
constexpr int64_t kAlign64   = 64;          // VF 单 repeat 对齐（fp32 256B/4）
constexpr int64_t kBlk8      = 8;           // 32B/sizeof(fp32) datablock
constexpr uint64_t kCacheBufBytesConst = 16384ULL;   // 单类 cacheBuf 固定 16KB（needs_bisection）

struct DeepNormGradV2CompileInfo {};      // 入图场景依赖，必须定义

// dtype → dtypeKey（0=fp32 / 1=fp16 / 2=bf16），同时给 TilingKey dtype 维口径。
static int32_t DtypeToKey(ge::DataType dt) {
    if (dt == ge::DT_FLOAT16) return 1;
    if (dt == ge::DT_BF16)    return 2;
    return 0;   // DT_FLOAT
}

// 按 RANK 档填 kernel POD（模板复用：<4> 与 <8> 字段同名，仅数组维不同）。
template <int RANK>
static ge::graphStatus FillTiling(gert::TilingContext* context,
                                  const gert::Shape& xShape, const gert::Shape& gammaShape,
                                  int64_t rank, int64_t gammaRank,
                                  ge::DataType mainDtype, float alpha,
                                  int64_t coreNum, uint64_t /*ubSize*/,
                                  bool& isRank8Out, bool& isTailROut, bool& isEmptyOut)
{
    auto* td = reinterpret_cast<DeepNormGradV2TilingData<RANK>*>(
        context->GetRawTilingData()->GetData());
    OP_CHECK_NULL_WITH_CONTEXT(context, td);
    OP_CHECK_IF(context->GetRawTilingData()->GetCapacity() < sizeof(DeepNormGradV2TilingData<RANK>),
                OP_LOGE(context, "raw tiling capacity < sizeof POD<%d>", RANK), return ge::GRAPH_FAILED);
    (void)memset_s(td, sizeof(*td), 0, sizeof(*td));

    // ── max_bro_shape = x.shape（前补 1 到 RANK 档；rank<=RANK）──
    int64_t mbs[RANK];
    for (int i = 0; i < RANK; ++i) mbs[i] = 1;
    int64_t pad = RANK - static_cast<int>(rank);     // 高位补 1（左对齐到低位放真实维）
    if (pad < 0) pad = 0;
    for (int64_t d = 0; d < rank; ++d) mbs[pad + d] = xShape.GetDim(d);
    for (int i = 0; i < RANK; ++i) td->max_bro_shape[i] = mbs[i];

    // ── norm 维段 = x 后 gammaRank 维（M 段）；非 norm 段 = 前缀（P 段）──
    int64_t normN = 1;
    for (int64_t i = 0; i < gammaRank; ++i) normN *= gammaShape.GetDim(i);
    int64_t pTotal = 1;
    for (int64_t d = 0; d < rank - gammaRank; ++d) pTotal *= xShape.GetDim(d);
    if (normN <= 0) normN = 1;
    if (pTotal <= 0) pTotal = 1;

    // 空 tensor 判定（任一输出元素数为 0）。
    bool isEmpty = (xShape.GetShapeSize() == 0) || (gammaShape.GetShapeSize() == 0);
    isEmptyOut = isEmpty;

    // ── REDUCE-A：A=P（保留行）/ R=M（norm 归约）──
    td->rank      = rank;
    td->normN     = normN;
    td->alpha     = alpha;
    td->oneDiv    = (normN != 0) ? (-1.0f / static_cast<float>(normN)) : 0.0f;
    td->aTotalA   = pTotal;
    td->rTotalA   = normN;
    // 内层乘积：本算子 split 落 P 段最内、norm 全在 split 轴之后 → 单 P 行 A 内层=1、R 内层=1。
    td->innerAProd      = 1;
    td->innerAProdAlign = 1;
    td->innerRProd      = 1;
    td->innerRProdAlign = 1;
    td->aUbFactorA      = 1;                         // 每 tile = 1 个 P 行（split.a_i=1）
    td->aUbFactorAlignA = static_cast<int64_t>(CeilAlign<int64_t>(1, kBlk8));   // lane 对齐 32B（cache 输出 32B 起址）

    // ── §3bis 流式 R(norm 轴) 切分（消死代码 + 消单槽越界，issue 发现 1/2）──
    //   切 R ⟺ CeilAlign(normN,64) > cap(6912)：大 M 切出 rUbFactorA<normN、rLoopCntTotalA≥2 → bisection 真激活；
    //   小 M（含 M≤2048 已 PASS 区）单 chunk 全载，rLoopCntTotalA=1，与现行为 bit-exact 等价。
    //   强制 rUbFactorAlignA ≤ cap：kernel 每 chunk buf 只装 1 chunk（rLen≤cap），寻址 rBundle≤cap 永不越界。
    const int64_t cap       = static_cast<int64_t>(dng::kPerBufElemsCap);            // 6912 elems（03-budget §1.3）
    // H16/trap-021：VF 256B(64 元素 fp32) 块读对齐安全口径——chunk 上限须 floor 到 kVfOneRepeatElems(64)，
    //   否则 fp32 LoadAlign 末段 256B 块读越界（errcode 341 / 507035）。cap 本身 6912%64==0 已对齐，显式声明留证。
    const int64_t per_buf_elems_safe = static_cast<int64_t>(
        (dng::kPerBufElemsCap / dng::kVfOneRepeatElems) * dng::kVfOneRepeatElems);    // floor(6912/64)*64 = 6912
    const int64_t normAlign = static_cast<int64_t>(CeilAlign<int64_t>(normN, kAlign64));
    int64_t rUbFactorA = normN;
    int64_t rUbFactorAlignA = normAlign;
    int64_t rLoopCntTotalA = 1;
    bool routeToGroup = false;
    if (normAlign > cap) {
        // 大 M：必须切 R。chunk 取 per_buf 单槽容量 safe cap（流式 buf 只装 1 chunk，§0bis：PEAK=8 槽=NET 已含全槽预算，
        //   单槽 cap=NET/8/4=6912 即单 chunk 物理上限；rUbFactorA 取 ≤ safe cap 的 64 对齐最大值）。
        //   与 04-tiling §3bis.2 实例表一致：M=8192→6912(rLoopCnt=2) / M=16384→6912(3) / M=300000→6912(44)。
        int64_t cand = (normN < per_buf_elems_safe) ? normN : per_buf_elems_safe;     // min(normN, safe cap)
        rUbFactorA = static_cast<int64_t>(FloorAlign<int64_t>(cand, kAlign64));       // 纯 R 切 → FloorAlign(64)（F2），≤ safe cap
        if (rUbFactorA <= 0) { routeToGroup = true; rUbFactorA = cap; }               // 装不下 → group（trap-018/§11）
        rUbFactorAlignA = rUbFactorA;                                                 // 多 chunk：align == factor（每 chunk 起址 64 倍数）
        rLoopCntTotalA  = static_cast<int64_t>(CeilDiv(static_cast<uint64_t>(normN),
                                                       static_cast<uint64_t>(rUbFactorA)));   // ≥2（normAlign>cap）
    }
    td->rUbFactorA      = rUbFactorA;
    td->rUbFactorAlignA = rUbFactorAlignA;
    td->rLoopCntTotalA  = rLoopCntTotalA;
    // bisection（host/kernel 同源 FindNearestPower2 + CalLog2，trap-018）。
    int64_t bisPos = static_cast<int64_t>(dng::FindNearestPower2(static_cast<uint64_t>(td->rLoopCntTotalA)));
    if (bisPos < 1) bisPos = 1;
    td->bisectionPos = bisPos;
    td->cacheCountA  = dng::CalLog2(static_cast<uint64_t>(bisPos)) + 1;

    // 硬约束①：单槽越界防线（issue 发现 2）——rUbFactorAlignA 必须 ≤ cap（kernel 寻址范围 ≤ InitBuffer）。
    //   若不满足（仅 routeToGroup 兜底路径可能触及）→ 钳到 cap，避免静默 507035。
    if (td->rUbFactorAlignA > cap) {
        td->rUbFactorAlignA = cap;
        td->rUbFactorA      = (td->rUbFactorA > cap) ? cap : td->rUbFactorA;
        routeToGroup = true;
    }
    // 硬约束②：cacheBuf 16KB（§2.3/§3bis.1）——cacheCountA × aTotalA × 4 > 16384 → group 兜底。
    //   本算子 aTotalA bundle 输出 = laneN(=8) 量级；cacheCountA ≤ 6 → 远不触阈，保留判据完整性。
    if (static_cast<int64_t>(td->cacheCountA) * td->aUbFactorAlignA * static_cast<int64_t>(sizeof(float)) > 16384) {
        routeToGroup = true;
    }
    (void)routeToGroup;   // group 路由由 §3bis.3 衔接：本档 A 多核充足走 normal 多 chunk；group 为超长 R 兜底

    // ── REDUCE-B：A=M（norm 保留 = gamma 元素数）/ R=P（非 norm 归约）──
    td->aTotalB        = normN;
    td->rTotalB        = pTotal;
    td->rLoopCntTotalB = 1;
    td->cacheCountB    = 1;

    // ── isTailR：REDUCE-A Pattern=AR, axisNum=2 → isTailR=true（design §1 / 04-tiling §1.2）──
    bool isTailR = true;
    td->isTailR = isTailR ? 1 : 0;
    isTailROut  = isTailR;

    // ── per_buf_bytes：单 TBuf 槽字节 = 1 个 R-chunk（rUbFactorAlignA ≤ cap），流式 buf 只装 1 chunk ──
    //   §0bis：E 语义收敛为「1 个 ≤cap chunk」；多 chunk 时 rUbFactorAlignA=rUbFactorA≤cap，单 chunk 时=normAlign≤cap。
    int64_t perBufElems = td->rUbFactorAlignA;       // 单 chunk norm 元素（align）≤ cap
    if (perBufElems < kBlk8) perBufElems = kBlk8;
    int64_t perBufElemsCap = static_cast<int64_t>(dng::kPerBufElemsCap);
    if (perBufElems > perBufElemsCap) perBufElems = perBufElemsCap;
    td->per_buf_bytes = perBufElems * static_cast<int64_t>(sizeof(float));

    // ── split：沿 P 段最外有效轴切（每 tile 1 个 P 行 bundle）；norm 内层全装入 ──
    // splitAxis = 第一个 norm 维的前一维（= pad + (rank-gammaRank) - 1），落在 P 段最内；
    // 若无 P 段（纯 norm，pTotal==1）则 split 落 norm 段首维（退化单 tile）。
    int64_t splitAxis;
    if (rank - gammaRank >= 1) {
        splitAxis = pad + (rank - gammaRank) - 1;    // P 段最内轴
    } else {
        splitAxis = pad;                             // 纯 norm：split 落首 norm 轴
    }
    if (splitAxis < 0) splitAxis = 0;
    if (splitAxis >= RANK) splitAxis = RANK - 1;
    int64_t splitDim = td->max_bro_shape[splitAxis];
    if (splitDim < 1) splitDim = 1;
    td->split.axis     = splitAxis;
    td->split.a_i      = 1;                           // 每 tile split 轴 1 段（1 个 P 行）
    td->split.a_o      = splitDim;                    // 外切段数 = split 轴长
    td->split.a_i_tail = 1;

    // ── 多核：total_tiles = outerProd(split 轴之前 P 维) × a_o；只切 A（C2）──
    int64_t outerProd = 1;
    for (int64_t d = 0; d < splitAxis; ++d) outerProd *= td->max_bro_shape[d];
    int64_t totalTiles = outerProd * td->split.a_o;
    if (totalTiles < 1) totalTiles = 1;
    int64_t usedCores = (totalTiles < coreNum) ? totalTiles : coreNum;
    if (usedCores < 1) usedCores = 1;
    td->multicore.num_cores   = usedCores;
    td->multicore.total_tiles = totalTiles;
    td->multicore.tiles_main  = totalTiles / usedCores;
    td->multicore.cores_tail  = totalTiles % usedCores;
    td->usedCoreNum           = usedCores;
    td->aLoopCntTotal         = totalTiles;
    td->aSplitChunkCnt        = td->split.a_o;
    td->aSmallCoreLoopCnt     = td->multicore.tiles_main;
    td->aBigCoreCnt           = td->multicore.cores_tail;
    td->aBigCoreLoopCnt       = td->multicore.tiles_main + (td->multicore.cores_tail > 0 ? 1 : 0);

    // ── num_inputs / num_outputs ──
    td->num_inputs  = kMaxInputSlots;
    td->num_outputs = kMaxOutputSlots;

    // ── input/output shapes + strides（广播轴 stride=0；连续行优先）──
    // 输入对齐 shape：dy/x/gx = x.shape；gamma 前补 1 到 RANK（norm 维放低位，P 维=1 广播）；
    //                mean/rstd = x 前几维 (P...)，norm 维=1 广播。
    auto fillContigStride = [](const int64_t shp[RANK], int64_t strideOut[RANK]) {
        int64_t acc = 1;
        for (int i = RANK - 1; i >= 0; --i) { strideOut[i] = acc; acc *= shp[i]; }
    };
    auto applyBroadcast = [](const int64_t shp[RANK], const int64_t mbsArr[RANK], int64_t strideOut[RANK]) {
        // 广播轴（shp==1 且 mbs>1）→ stride=0。
        for (int i = 0; i < RANK; ++i) {
            if (shp[i] == 1 && mbsArr[i] > 1) strideOut[i] = 0;
        }
    };

    int64_t fullShp[RANK];     // = max_bro_shape（dy/x/gx）
    for (int i = 0; i < RANK; ++i) fullShp[i] = td->max_bro_shape[i];

    int64_t gammaShp[RANK];    // gamma：低 gammaRank 维放 norm，其余 = 1（沿 P 广播）
    for (int i = 0; i < RANK; ++i) gammaShp[i] = 1;
    for (int64_t i = 0; i < gammaRank; ++i) gammaShp[RANK - 1 - i] = gammaShape.GetDim(gammaRank - 1 - i);

    int64_t meanShp[RANK];     // mean/rstd：P 维放真实、norm 维 = 1（沿 M 广播）
    for (int i = 0; i < RANK; ++i) meanShp[i] = td->max_bro_shape[i];
    for (int64_t i = 0; i < gammaRank; ++i) meanShp[RANK - 1 - i] = 1;   // norm 段置 1

    // 6 路输入。
    auto setInput = [&](int slot, const int64_t shp[RANK]) {
        int64_t st[RANK];
        // stride 按入参“紧凑连续”布局（非广播轴）算，再把广播轴清 0。
        int64_t compact[RANK];
        for (int i = 0; i < RANK; ++i) compact[i] = shp[i];
        int64_t acc = 1;
        for (int i = RANK - 1; i >= 0; --i) { st[i] = acc; acc *= compact[i]; }
        for (int i = 0; i < RANK; ++i) {
            td->input_shapes[slot][i] = shp[i];
            td->input_strides[slot][i] = (shp[i] == 1 && td->max_bro_shape[i] > 1) ? 0 : st[i];
        }
    };
    setInput(0, fullShp);     // dy
    setInput(1, fullShp);     // x
    setInput(2, fullShp);     // gx
    setInput(3, gammaShp);    // gamma（沿 P 广播）
    setInput(4, meanShp);     // mean（沿 M 广播）
    setInput(5, meanShp);     // rstd（沿 M 广播）

    // 4 路输出：dx/dgx = x.shape（连续）；dbeta/dgamma = gamma.shape（norm 维保留，P 维 size=1 = 归约掉）。
    //   ⚠ 7c 实测修正：dbeta/dgamma 的 P 维在输出 shape 里是 size=1（被 REDUCE-B 归约），但 kernel 用
    //   【effective coord（含真实 P 坐标）】算 outOff。若 size-1 维 stride 取连续值（=M），则不同 P 行
    //   coord_p×M → 写到 GM 越界/错位（各 P 行写不同段）→ 多核 dbeta/dgamma 全错 + 潜在 OOB。
    //   故 size==1 的输出维必须 stride=0（该维 coord 不参与 GM 偏移，所有 P 行写同一 [0..M) 段 → AtomicAdd
    //   跨 P 求和）。dx/dgx 输出 P 维 size>1（=x.shape），stride 正常连续，不受影响。
    auto setOutput = [&](int slot, const int64_t shp[RANK]) {
        int64_t st[RANK]; int64_t acc = 1;
        for (int i = RANK - 1; i >= 0; --i) { st[i] = acc; acc *= shp[i]; }
        for (int i = 0; i < RANK; ++i) {
            td->output_shapes[slot][i] = shp[i];
            td->output_strides[slot][i] = (shp[i] == 1) ? 0 : st[i];   // 归约/size-1 维 stride=0
        }
    };
    setOutput(0, fullShp);    // dx
    setOutput(1, fullShp);    // dgx
    setOutput(2, gammaShp);   // dbeta（gamma shape）
    setOutput(3, gammaShp);   // dgamma
    (void)fillContigStride; (void)applyBroadcast;   // lambda 留作文档化口径（实际用 setInput/setOutput）

    // ── 控制位 / workspace ──
    td->isEmptyTensor = isEmpty ? 1 : 0;
    td->templateType  = 0;                            // normal（功能路径；group 由超长 R 触发，本档单 tile 不进）
    td->dtypeKey      = DtypeToKey(mainDtype);

    int64_t libWs = static_cast<int64_t>(Ops::Base::GetWorkspaceSize(context));   // GetLibApiWorkSpaceSize
    td->usrWorkspaceBytes = 0;                        // normal 无 usr workspace
    td->sysWorkspaceBytes = libWs;                    // ≠0 正确（trap-020）
    td->rGroupCnt = 0;

    // ── UB 五分类字节（kernel 反推 slot 容量；cacheBuf 固定 16KB×类）──
    td->preReduceUbSize  = td->per_buf_bytes;
    td->postReduceUbSize = td->per_buf_bytes;
    td->tmpBufUbSize     = td->per_buf_bytes;         // 单 tmpBuf 槽（bisection 主/尾各此值）
    td->cacheBufUbSize   = static_cast<int64_t>(kCacheBufBytesConst);

    // isRank8（broadcast key 维）。
    isRank8Out = (rank > 4);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus DeepNormGradV2TilingFunc(gert::TilingContext* context)
{
    // 1) 平台信息（coreNum / ubSize）。
    auto* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    int64_t coreNum = static_cast<int64_t>(ascendcPlatform.GetCoreNumAiv());
    OP_CHECK_IF(coreNum <= 0, OP_LOGE(context, "coreNum is 0"), return ge::GRAPH_FAILED);
    uint64_t ubSize = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);

    // 2) shape / dtype / attr。
    auto xStorage = context->GetInputShape(kInIdxX);
    OP_CHECK_NULL_WITH_CONTEXT(context, xStorage);
    auto gammaStorage = context->GetInputShape(kInIdxGamma);
    OP_CHECK_NULL_WITH_CONTEXT(context, gammaStorage);
    const gert::Shape& xShape = xStorage->GetStorageShape();
    const gert::Shape& gammaShape = gammaStorage->GetStorageShape();

    int64_t rank = static_cast<int64_t>(xShape.GetDimNum());
    int64_t gammaRank = static_cast<int64_t>(gammaShape.GetDimNum());
    if (rank < 1) rank = 1;
    if (gammaRank < 1) gammaRank = (rank >= 1) ? 1 : 0;
    OP_CHECK_IF(gammaRank > rank, OP_LOGE(context, "gammaRank %ld > rank %ld", gammaRank, rank),
                return ge::GRAPH_FAILED);

    auto inputDesc = context->GetInputDesc(kInIdxDy);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    ge::DataType mainDtype = inputDesc->GetDataType();
    const std::set<ge::DataType> supported = {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16};
    OP_CHECK_IF(supported.count(mainDtype) == 0, OP_LOGE(context, "unsupported dy dtype %d",
                static_cast<int>(mainDtype)), return ge::GRAPH_FAILED);

    auto* attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const float* alphaPtr = attrs->GetFloat(kAttrIdxAlpha);
    OP_CHECK_NULL_WITH_CONTEXT(context, alphaPtr);
    float alpha = *alphaPtr;

    // 3) 填 kernel POD（按 RANK 档分派 <4> / <8>；rank<=4→<4>、rank>4→<8>）。
    bool isRank8 = false, isTailR = true, isEmpty = false;
    ge::graphStatus st;
    if (rank <= 4) {
        st = FillTiling<4>(context, xShape, gammaShape, rank, gammaRank, mainDtype, alpha,
                           coreNum, ubSize, isRank8, isTailR, isEmpty);
    } else {
        st = FillTiling<8>(context, xShape, gammaShape, rank, gammaRank, mainDtype, alpha,
                           coreNum, ubSize, isRank8, isTailR, isEmpty);
    }
    OP_CHECK_IF(st != ge::GRAPH_SUCCESS, OP_LOGE(context, "FillTiling failed"), return ge::GRAPH_FAILED);

    // 4) raw tiling data size（NONE_TILING 不自动 set；按所填 POD 档显式置）。
    size_t podSize = (rank <= 4) ? sizeof(DeepNormGradV2TilingData<4>)
                                 : sizeof(DeepNormGradV2TilingData<8>);
    context->GetRawTilingData()->SetDataSize(podSize);

    // 5) blockdim。
    int64_t usedCores = 1;
    {
        // 与 FillTiling 同算（total_tiles 解码已写 td；此处用 POD 回读保证一致）。
        auto* rawd = context->GetRawTilingData()->GetData();
        if (rank <= 4) usedCores = reinterpret_cast<DeepNormGradV2TilingData<4>*>(rawd)->usedCoreNum;
        else           usedCores = reinterpret_cast<DeepNormGradV2TilingData<8>*>(rawd)->usedCoreNum;
    }
    if (usedCores < 1) usedCores = 1;
    context->SetBlockDim(static_cast<uint32_t>(usedCores));

    // 6) workspace slot（必须声明，即使 sysWs=0；GetLibApiWorkSpaceSize，trap-020）。
    size_t* ws = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, ws);
    ws[0] = static_cast<size_t>(Ops::Base::GetWorkspaceSize(context));

    // 7) AtomicAdd GM 清零前提（MED-1）：REDUCE-B dbeta/dgamma 用 AtomicAdd 累加，
    //    框架须在 kernel launch 前对 atomic 输出 GM 清零 → SetNeedAtomic(true)（CANN 9.1.0 registry-invoke
    //    机制：置位后 runtime 在 launch 前对声明为 atomic 的输出做 atomic-clean，满足 AtomicAdd 契约）。
    OP_CHECK_IF(context->SetNeedAtomic(true) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "SetNeedAtomic failed"), return ge::GRAPH_FAILED);

    // 8) TilingKey（ASCENDC_TPL_SEL_PARAM：isRank8 × isTailR；dtype 由 DTYPE_DY 框架按 Input(0) 注入）。
    //    与 op_kernel/arch35/deep_norm_grad_v2_struct.h ASCENDC_TPL_ARGS_DECL(isRank8, isTailR) 对位。
    uint64_t isRank8Val = isRank8 ? 1U : 0U;
    uint64_t isTailRVal = isTailR ? 1U : 0U;
    ASCENDC_TPL_SEL_PARAM(context, isRank8Val, isTailRVal);

    // ── 真值 path-tag（据已落 RawTilingData 读取，非 Python 静态预测；供上板 plog 取 rLoopCntTotalA 真值）──
    //   driver 的 predict_path_tag 不可信（注释仍写 rLoopCntTotalA 恒=1，已被流式 R 切分作废）；以本 OP_LOGI 为准。
    int64_t tagNormN, tagRLoopA, tagRUbA, tagBisPos;
    if (rank <= 4) {
        auto* p = reinterpret_cast<DeepNormGradV2TilingData<4>*>(context->GetRawTilingData()->GetData());
        tagNormN = p->normN; tagRLoopA = p->rLoopCntTotalA; tagRUbA = p->rUbFactorA; tagBisPos = p->bisectionPos;
    } else {
        auto* p = reinterpret_cast<DeepNormGradV2TilingData<8>*>(context->GetRawTilingData()->GetData());
        tagNormN = p->normN; tagRLoopA = p->rLoopCntTotalA; tagRUbA = p->rUbFactorA; tagBisPos = p->bisectionPos;
    }
    const int64_t tagBisTail = tagRLoopA - tagBisPos;
    OP_LOGI(context, "deep_norm_grad_v2 tiling: rank=%ld isRank8=%d isTailR=%d isEmpty=%d "
            "normN=%ld pTotal=%ld usedCores=%ld dtypeKey=%d "
            "PATHTAG rLoopCntA=%ld bisectionA=%s tailPairedA=%s rUbFactorA=%ld bisectionPos=%ld",
            rank, static_cast<int>(isRank8), static_cast<int>(isTailR), static_cast<int>(isEmpty),
            static_cast<long>(tagNormN),
            0L, usedCores, DtypeToKey(mainDtype),
            static_cast<long>(tagRLoopA),
            (tagRLoopA >= 2 ? "on" : "off"),
            (tagBisTail > 0 ? "y" : "n"),
            static_cast<long>(tagRUbA), static_cast<long>(tagBisPos));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingPrepareForDeepNormGradV2(
    [[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(DeepNormGradV2)
    .Tiling(DeepNormGradV2TilingFunc)
    .TilingParse<DeepNormGradV2CompileInfo>(TilingPrepareForDeepNormGradV2);

} // namespace optiling
