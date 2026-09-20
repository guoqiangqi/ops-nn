/**
 * =============================================================================
 * ops-nn/optim/lstm_block_cell_grad/op_host/arch35/lstm_block_cell_grad_tiling_arch35.cpp
 * =============================================================================
 * Role: Implementation of the host-side TilingFunc for the LSTMBlockCellGrad
 *        operator on ascend950 (arch35).  Authoritative design:
 *        docs/LstmBlockCellGrad/design/HostTiling.md (公共切分) and
 *        docs/LstmBlockCellGrad/design/BranchRoute.md (tilingKey 路由) —
 *        tilingKey = (use_peephole << 2) | dtypeIdx ∈ {0, 1, 4, 5}.
 *
 *        Task 27: the Task 25 placeholder fill is replaced by the real
 *        partitioning math.  Flow (HostTiling.md §9, 判定顺序与 BranchRoute.md
 *        「分支优先级与互斥」一致):
 *          1. Platform query  — GetPlatformInfo() + PlatformAscendC:
 *             coreNum (GetCoreNumAiv) / ubSize (GetCoreMemSize(UB)) /
 *             cacheLineSize (Ops::Base::GetCacheLineSize), 逐项非 0 校验.
 *             NOTE: never read platform facts from GetCompileInfo — the
 *             aclnn/UT path may carry a stale or dummy CompileInfo.
 *          2. Negative validation (先行, 不路由到任何 tilingKey): ① null →
 *             ② rank (12×rank-2 + 4×rank-1) → ③ shape 契约 (icfo 布局) →
 *             ④ dtype ({FP32,FP16} 且 16 输入同 dtype).  任一失败 →
 *             GRAPH_FAILED.  空张量 (B==0/C==0) 不属于负向 (合法正向).
 *          3. Empty-tensor short-circuit (先于切分数学): B==0 || C==0 →
 *             HandleEmptyTensor 退化 TilingData (usedCoreNum=1, 切分字段
 *             退化占位 1), 跳过 UB/多核切分求解.
 *          4. tilingKey 判定: dtypeIdx = x.dtype 查 OpDef 注册组合表
 *             (float32→0 / float16→1) × use_peephole attr(索引 0, 缺省 false)
 *             → GET_TPL_TILING_KEY(dtypeIdx, usePeephole).
 *          5. 切分数学 (仅非空): ComputeCTile (cell 优先整载) → ComputeBTile
 *             (剩余预算反解) → MultiCoreSplit (大小核均衡; 切分轴随分支 —
 *             peep=false 切 batch 行、peep=true 切 cell 列, 精度修复方案
 *             §2.1) → FillAndLogTilingData (13 字段全赋值 + 全量 OP_LOGI).
 *          6. 下发 context (所有路径含空张量): SetTilingKey / SetBlockDim
 *             (usedCoreNum, 严禁 0) / SetWorkspaceSize (ws[0] = 仅系统段
 *             GetLibApiWorkSpaceSize — 精度修复后全 tilingKey 无用户段) /
 *             SetScheduleMode（精度修复后无 SyncAll，各分支均不再设置——声明无语义且构成固件触发面）.
 *
 * Contents:
 *   - Negative validation helpers (HostTiling.md §3.2)
 *   - Empty-tensor short-circuit (HostTiling.md §3.3)
 *   - UB split solvers ComputeCTile / ComputeBTile (HostTiling.md §4.2)
 *   - MultiCoreSplit (HostTiling.md §5.1)
 *   - TilingFuncLSTMBlockCellGrad: entry / orchestration (HostTiling.md §9)
 *   - TilingPrepareForLSTMBlockCellGrad: TilingParse (HostTiling.md §8)
 *   - IMPL_OP_OPTILING(LSTMBlockCellGrad).Tiling(...).TilingParse<...>(...)
 *
 * Operator name variants:
 *   - PascalCase:   LSTMBlockCellGrad  (OpType / registration name)
 *   - snake_case:   lstm_block_cell_grad
 *   - UPPER_SNAKE:  LSTM_BLOCK_CELL_GRAD
 *   - camelCase:    lstmBlockCellGrad
 * =============================================================================
 */

// lstm_block_cell_grad_tiling_data.h: LSTMBlockCellGradTilingData — the design's
// 13-field summary struct (docs/LstmBlockCellGrad/design/TilingData.md),
// shared with the device kernel entry (GET_TILING_DATA_WITH_STRUCT).
#include "../../op_kernel/arch35/lstm_block_cell_grad_tiling_data.h"
// lstm_block_cell_grad_struct.h: ASCENDC_TPL_ARGS_DECL / GET_TPL_TILING_KEY —
// encodes tilingKey = (use_peephole << 2) | dtypeIdx (TilingKey.md 位编码).
#include "../../op_kernel/arch35/lstm_block_cell_grad_struct.h"
// op_def_registry.h: IMPL_OP_OPTILING registration macro (also pulls in
// gert::TilingContext / gert::TilingParseContext).
#include "register/op_def_registry.h"
// log.h: OP_LOGI / OP_LOGE / OP_CHECK_NULL_WITH_CONTEXT (工程约束 §7.4:
// 每字段 OP_LOGI 打印、OP_LOGE 含具体变量值).
#include "op_common/log/log.h"
// platform_util.h: Ops::Base::GetCacheLineSize (256B, 接口取值严禁写死);
// also pulls in tiling/platform/platform_ascendc.h transitively.
#include "op_common/op_host/util/platform_util.h"
// platform_ascendc.h: PlatformAscendC — GetCoreNumAiv / GetCoreMemSize /
// GetLibApiWorkSpaceSize (explicit include, HostTiling.md §4.2/§5.2).
#include "tiling/platform/platform_ascendc.h"
// Own header: LSTMBlockCellGradCompileInfo + function declarations.
#include "lstm_block_cell_grad_tiling_arch35.h"

#include <algorithm>
#include <cstdint>

namespace optiling {

namespace {
// ---------------------------------------------------------------------------
// Constants (HostTiling.md §3.2 / OpDef input order, LSTMBlockCellGrad_def.cpp)
// Input order (0 起): 0=x 1=cs_prev 2=h_prev 3=w 4=wci 5=wcf 6=wco 7=b
//                     8=i 9=cs 10=f 11=o 12=ci 13=co 14=cs_grad 15=h_grad
// ---------------------------------------------------------------------------
constexpr int64_t kNumInputs = 16;

// Fixed rank contract: 12 rank-2 tensor inputs + 4 rank-1 vector inputs
// (rank violation → shape_mismatch, N1; HostTiling.md §3.2 ②).
constexpr int64_t kExpectedRank[kNumInputs] = {
    2, 2, 2, 2, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2};

// (batch,cell) tensor inputs whose shape must equal (B, C) — icfo layout
// contract (HostTiling.md §3.2 ③-1/③-2): cs_prev/h_prev/i/cs/f/o/ci/co/
// cs_grad/h_grad.
constexpr int64_t kBatchCellInputs[10] = {1, 2, 8, 9, 10, 11, 12, 13, 14, 15};

// Integer helpers (int64, HostTiling.md §4.2).
inline int64_t CeilDivInt(int64_t a, int64_t b)
{
    return (a + b - 1) / b;
}

inline int64_t FloorAlign(int64_t v, int64_t f)
{
    return (v / f) * f;
}

inline int64_t CeilAlign(int64_t v, int64_t f)
{
    return CeilDivInt(v, f) * f;
}

// ---------------------------------------------------------------------------
// LstmShape — the three free dims + derived icfo column width
// (HostTiling.md §3.1: 全局 shape 提取, 无合轴).
// ---------------------------------------------------------------------------
struct LstmShape {
    int64_t batchSize;   // B = x.shape[0]
    int64_t numInputs;   // N = x.shape[1] (仅参与 w 行数契约校验, kernel 不消费)
    int64_t cellSize;    // H = cs_prev.shape[1] (==0 空张量正向)
    int64_t dicfoWidth;  // C4 = 4 * H (icfo 四列块宽, dicfo/b 列宽)
};

// ExtractShapes — read B / N / C / C4 from x / cs_prev origin shapes.
// Called after ①null + ②rank checks so GetDim(0)/GetDim(1) are in-contract
// (HostTiling.md §3.1: rank 已由负向校验保证).
void ExtractShapes(gert::TilingContext* ctx, LstmShape* s)
{
    const auto& xShape = ctx->GetInputShape(0)->GetOriginShape();
    const auto& csShape = ctx->GetInputShape(1)->GetOriginShape();
    s->batchSize = xShape.GetDim(0);
    s->numInputs = xShape.GetDim(1);
    s->cellSize = csShape.GetDim(1);
    s->dicfoWidth = 4 * s->cellSize;  // 恒为 4 的倍数 (icfo 列块)
}

// ---------------------------------------------------------------------------
// ① CheckNullInputs — any null input desc/shape pointer → null_input (N10)
// (HostTiling.md §3.2 ①; BranchRoute.md 分支优先级第 1 步, 不路由).
// ---------------------------------------------------------------------------
ge::graphStatus CheckNullInputs(gert::TilingContext* ctx)
{
    for (int64_t i = 0; i < kNumInputs; i++) {
        if (ctx->GetInputDesc(static_cast<size_t>(i)) == nullptr) {
            OP_LOGE(ctx->GetNodeName(), "input[%ld] desc is nullptr (null_input)", i);
            return ge::GRAPH_FAILED;
        }
        if (ctx->GetInputShape(static_cast<size_t>(i)) == nullptr) {
            OP_LOGE(ctx->GetNodeName(), "input[%ld] shape is nullptr (null_input)", i);
            return ge::GRAPH_FAILED;
        }
    }
    return ge::GRAPH_SUCCESS;
}

// ---------------------------------------------------------------------------
// ② CheckRankContract — any 0-dim scalar or rank mismatch → shape_mismatch
// (N1; HostTiling.md §3.2 ②).  GetDimNum() returns size_t → static_cast.
// ---------------------------------------------------------------------------
ge::graphStatus CheckRankContract(gert::TilingContext* ctx)
{
    for (int64_t i = 0; i < kNumInputs; i++) {
        const size_t dimNum = ctx->GetInputShape(static_cast<size_t>(i))->GetOriginShape().GetDimNum();
        if (static_cast<int64_t>(dimNum) != kExpectedRank[i]) {
            OP_LOGE(ctx->GetNodeName(), "input[%ld] rank %lu != expected %ld: rank must be 2 (12 tensor inputs) or 1 (wci/wcf/wco/b)",
                    i, static_cast<unsigned long>(dimNum), kExpectedRank[i]);
            return ge::GRAPH_FAILED;
        }
    }
    return ge::GRAPH_SUCCESS;
}

// ---------------------------------------------------------------------------
// ③ CheckShapeContract — icfo layout consistency (N2~N7; HostTiling.md §3.2 ③).
//   ③-1 batch 维一致: 10 个 (batch,cell) 输入 shape[0] == B (N2)
//   ③-2 cell 维一致: 上述输入 shape[1] == C (N3); wci/wcf/wco 长度 == C (N7)
//   ③-3 w.shape == (N + C, 4*C) (N4/N6)
//   ③-4 b.shape[0] == w.shape[1] == 4*C (N5)
//   B/C/N 均 ≥ 0 (0 = 合法空张量, 不在此拒绝, §3.3 短路承载); 无 2 幂对齐假设.
// ---------------------------------------------------------------------------
ge::graphStatus CheckShapeContract(gert::TilingContext* ctx, const LstmShape& s)
{
    const int64_t B = s.batchSize;
    const int64_t C = s.cellSize;
    const int64_t N = s.numInputs;
    const int64_t C4 = s.dicfoWidth;

    // ③-1 batch dim of the (batch,cell) tensor inputs
    for (int64_t i : kBatchCellInputs) {
        const int64_t dim0 = ctx->GetInputShape(static_cast<size_t>(i))->GetOriginShape().GetDim(0);
        if (dim0 != B) {
            OP_LOGE(ctx->GetNodeName(), "input[%ld] shape[0]=%ld != batch=%ld (batch dim mismatch)", i, dim0, B);
            return ge::GRAPH_FAILED;
        }
    }
    // ③-2 cell dim of the (batch,cell) tensor inputs
    for (int64_t i : kBatchCellInputs) {
        const int64_t dim1 = ctx->GetInputShape(static_cast<size_t>(i))->GetOriginShape().GetDim(1);
        if (dim1 != C) {
            OP_LOGE(ctx->GetNodeName(), "input[%ld] shape[1]=%ld != cell=%ld (cell dim mismatch)", i, dim1, C);
            return ge::GRAPH_FAILED;
        }
    }
    // ③-2 peephole vector lengths == C (wci/wcf/wco)
    for (int64_t i : {int64_t(4), int64_t(5), int64_t(6)}) {
        const int64_t dim0 = ctx->GetInputShape(static_cast<size_t>(i))->GetOriginShape().GetDim(0);
        if (dim0 != C) {
            OP_LOGE(ctx->GetNodeName(), "input[%ld] shape[0]=%ld != cell=%ld (wci/wcf/wco length mismatch)", i, dim0, C);
            return ge::GRAPH_FAILED;
        }
    }
    // ③-3 w.shape == (N + C, 4*C) — rows = num_inputs + cell, cols = 4*cell
    const auto& wShape = ctx->GetInputShape(3)->GetOriginShape();
    if (wShape.GetDim(0) != N + C || wShape.GetDim(1) != C4) {
        OP_LOGE(ctx->GetNodeName(), "w shape (%ld,%ld) != (num_inputs+cell, 4*cell)=(%ld,%ld)",
                wShape.GetDim(0), wShape.GetDim(1), N + C, C4);
        return ge::GRAPH_FAILED;
    }
    // ③-4 b.shape[0] == 4*C
    const int64_t bLen = ctx->GetInputShape(7)->GetOriginShape().GetDim(0);
    if (bLen != C4) {
        OP_LOGE(ctx->GetNodeName(), "b shape[0]=%ld != 4*cell=%ld", bLen, C4);
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

// ---------------------------------------------------------------------------
// ④ CheckDtypeSupportAndCombination — dtype must be in the OpDef registered
// combination table {DT_FLOAT, DT_FLOAT16} (N8) and all 16 inputs share one
// dtype (N9, 混合 dtype 违反 TF type_attr T 单一 dtype 语义)
// (HostTiling.md §3.2 ④; no BF16 — TF 原生 allowed=[DT_HALF,DT_FLOAT] 对齐).
// ---------------------------------------------------------------------------
ge::graphStatus CheckDtypeSupportAndCombination(gert::TilingContext* ctx)
{
    const ge::DataType first = ctx->GetInputDesc(0)->GetDataType();  // x.dtype 为准
    if (first != ge::DT_FLOAT && first != ge::DT_FLOAT16) {
        OP_LOGE(ctx->GetNodeName(), "input[0] dtype=%d not supported (must be DT_FLOAT/DT_FLOAT16)",
                static_cast<int>(first));
        return ge::GRAPH_FAILED;
    }
    for (int64_t i = 1; i < kNumInputs; i++) {
        if (ctx->GetInputDesc(static_cast<size_t>(i))->GetDataType() != first) {
            OP_LOGE(ctx->GetNodeName(), "input[%ld] dtype mixed (all 16 inputs must share x dtype)", i);
            return ge::GRAPH_FAILED;
        }
    }
    return ge::GRAPH_SUCCESS;
}

// ---------------------------------------------------------------------------
// QueryDtypeIndexByOpDef — dtypeIdx = x.dtype 下标 in the OpDef registered
// dtype combination table (.DataType({DT_FLOAT, DT_FLOAT16}) = spec.yaml
// supported_combinations 1/2): float32→0 / float16→1 (TilingKey.md 位编码;
// 值=下标).  Called after ④ so dtype ∈ {FP32, FP16} is guaranteed.
// ---------------------------------------------------------------------------
int64_t QueryDtypeIndexByOpDef(ge::DataType dtype)
{
    return (dtype == ge::DT_FLOAT16) ? 1 : 0;
}

// ---------------------------------------------------------------------------
// HandleEmptyTensor — empty-tensor short-circuit degenerate fill
// (HostTiling.md §3.3; B==0 / H==0 是合法正向, 先于切分数学, 不改变路由).
// batchSize/cellSize 原样透传, 切分字段退化占位 (kernel 首步短路即返回,
// 不消费); usedCoreNum=1 (SetBlockDim(1), 严禁 0); bTile/cTile ≥ 1 避免
// kernel 侧 0 除.
// ---------------------------------------------------------------------------
void HandleEmptyTensor(const LstmShape& s, LSTMBlockCellGradTilingData* td)
{
    td->batchSize = s.batchSize;  // 原样透传 0 (或正常 B 值, H==0 场景 B 任意 ≥0)
    td->cellSize = s.cellSize;    // 原样透传 0 (或正常 H 值)
    td->numInputs = s.numInputs;  // 原样透传
    td->dicfoWidth = s.dicfoWidth;  // 4*H (H==0 时为 0)
    td->usedCoreNum = 1;            // 退化: 单核 (严禁 0)
    td->bigCoreCnt = 0;             // 退化占位
    td->bigCoreCols = 0;            // 退化占位
    td->smallCoreCols = 0;          // 退化占位
    td->bTile = 1;                  // 退化占位 (≥1, 避免 kernel 侧 0 除)
    td->cTile = 1;                  // 退化占位
    td->cTileAlign = 1;             // 退化占位
    td->cTileNum = 1;               // 退化占位
    td->cTileLast = 1;              // 退化占位
}

// ---------------------------------------------------------------------------
// ComputeCTile — UB split Step 1 (HostTiling.md §4.2): cell 方向优先整载,
// bTile=1 下界情形解 cTileAlign 上界.  预算不等式:
//   (perElem + vecOv) × cTileAlign ≤ ubAvailable
// cAlignMax 向下取整后按 alignUnit (256B/sizeof(T)) 行步长对齐; cTile 取
// valid 列宽 (可非对齐、非 2 幂), cTileAlign 为 padded 行步长 (双字段).
// 返回 false 当连一块对齐行都放不下 (Ascend950: FP32 6400B / FP16 8448B,
// 实际不可达 — 防御性校验, 范式「连一个 block 都装不下」同口径).
// ---------------------------------------------------------------------------
bool ComputeCTile(int64_t C, int64_t alignUnit, int64_t perElem, int64_t vecOv, int64_t ubAvailable,
                  int64_t* cTileOut, int64_t* cTileAlignOut)
{
    const int64_t cAlignMax = ubAvailable / (perElem + vecOv);  // 向下取整
    const int64_t cAlign = FloorAlign(cAlignMax, alignUnit);    // 行步长 256B 对齐
    if (cAlign < alignUnit) {
        return false;  // 连一块对齐行都放不下 (防御性)
    }
    const int64_t cTile = std::min(C, cAlign);  // valid 列宽 (可非 2 幂, 如 179/1967)
    *cTileOut = cTile;
    *cTileAlignOut = CeilAlign(cTile, alignUnit);  // padded 行步长
    return true;
}

// ---------------------------------------------------------------------------
// ComputeBTile — UB split Step 2 (HostTiling.md §4.2): 向量域固定段先扣除,
// 剩余预算全给 batch 方向.  batch 方向无 VF 对齐需求 (VF 长度沿 cell),
// bTile 取 valid 值; bTileMax 防御性下界 1 (任意 B ≥ 1 可解, 禁拒跑).
// ---------------------------------------------------------------------------
int64_t ComputeBTile(int64_t B, int64_t cTileAlign, int64_t perElem, int64_t vecOv, int64_t ubAvailable)
{
    const int64_t remain = ubAvailable - vecOv * cTileAlign;  // 向量域固定段先扣除
    int64_t bTileMax = remain / (perElem * cTileAlign);       // 向下取整
    bTileMax = std::max(bTileMax, static_cast<int64_t>(1));   // 防御性下界
    return std::min(B, bTileMax);                             // valid 行数, 无对齐需求
}

// ---------------------------------------------------------------------------
// MultiCoreSplit — 切分轴大小核均衡 (HostTiling.md §5.1, 对齐范式
// ComputeFusedALoopSplit 的大小核公式; 切分轴随分支: peep=false 传 batch 行数
// B、peep=true 传 cell 列数 C — 精度修复方案 §2.1, TilingData 字段为双语义).
// 仅 splitAxis ≥ 1 进入 (B==0/H==0 由 §3.3 host 短路填 usedCoreNum=1, 不达此处):
//   usedCoreNum  = min(coreNum, max(splitAxis, 1))   — 严禁超过物理核数
//   smallCoreCols = splitAxis / usedCoreNum          — FloorDiv: 小核单元数
//   bigCoreCnt    = splitAxis % usedCoreNum          — 前 bigCoreCnt 个核为大核 (可为 0)
//   bigCoreCols   = smallCoreCols + (bigCoreCnt > 0 ? 1 : 0)  — CeilDiv
// ---------------------------------------------------------------------------
void MultiCoreSplit(int64_t splitAxis, int64_t coreNum, LSTMBlockCellGradTilingData* td)
{
    const int32_t usedCoreNum = static_cast<int32_t>(std::min(coreNum, std::max(splitAxis, static_cast<int64_t>(1))));
    const int64_t smallCoreCols = splitAxis / usedCoreNum;  // FloorDiv: 小核单元数
    const int32_t bigCoreCnt = static_cast<int32_t>(splitAxis % usedCoreNum);
    const int64_t bigCoreCols = smallCoreCols + ((bigCoreCnt > 0) ? 1 : 0);  // CeilDiv: 大核单元数
    td->usedCoreNum = usedCoreNum;  // = SetBlockDim 值 (TilingData.md 字段表)
    td->bigCoreCnt = bigCoreCnt;
    td->bigCoreCols = bigCoreCols;
    td->smallCoreCols = smallCoreCols;
}
} // namespace

// ---------------------------------------------------------------------------
// TilingFuncLSTMBlockCellGrad — tiling entry point called by the CANN runtime
// (HostTiling.md §9 整体结构; 判定顺序 = BranchRoute.md「分支优先级与互斥」).
// ---------------------------------------------------------------------------
ge::graphStatus TilingFuncLSTMBlockCellGrad(gert::TilingContext* context)
{
    OP_LOGI(context->GetNodeName(), "Enter TilingFuncLSTMBlockCellGrad");
    // ---- Step 1: platform query (§4.2/§5; GetPlatformInfo + PlatformAscendC,
    //      逐项非 0 校验; 严禁依赖 CompileInfo — aclnn/UT 通路可能携带
    //      dummy CompileInfo) ----
    fe::PlatFormInfos* platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    platform_ascendc::PlatformAscendC ascendcPlatform(platformInfo);
    const int64_t coreNum = static_cast<int64_t>(ascendcPlatform.GetCoreNumAiv());
    uint64_t ubSizeU64 = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSizeU64);
    const int64_t ubSize = static_cast<int64_t>(ubSizeU64);
    const int64_t cacheLineSize = static_cast<int64_t>(Ops::Base::GetCacheLineSize(context));  // 256B 接口取值
    if (coreNum == 0 || ubSize == 0 || cacheLineSize == 0) {
        OP_LOGE(context->GetNodeName(), "invalid platform info: coreNum=%ld, ubSize=%ld, cacheLineSize=%ld",
                coreNum, ubSize, cacheLineSize);
        return ge::GRAPH_FAILED;
    }

    // ---- Step 2: negative validation 先行 (§3.2; null → rank → shape 契约 →
    //      dtype, 任一失败 return GRAPH_FAILED, 不路由到任何 tilingKey) ----
    if (CheckNullInputs(context) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (CheckRankContract(context) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    LstmShape shape{};
    ExtractShapes(context, &shape);  // rank 契约已保证 GetDim(0)/GetDim(1) 合法
    if (CheckShapeContract(context, shape) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (CheckDtypeSupportAndCombination(context) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    // TilingData buffer (13-field summary struct, all 4 tilingKey 分支共用)
    LSTMBlockCellGradTilingData* td = context->GetTilingData<LSTMBlockCellGradTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, td);

    // ---- Step 3: empty-tensor short-circuit (§3.3, 先于切分数学; B==0/C==0
    //      是合法正向, 不改变路由 — 随后照常按 dtype×use_peephole 落 key) ----
    const bool isEmpty = (shape.batchSize == 0) || (shape.cellSize == 0);
    if (isEmpty) {
        HandleEmptyTensor(shape, td);  // 退化 TilingData (usedCoreNum=1, 占位 1)
    }

    // ---- Step 4: tilingKey 判定 (§7.3; def 驱动 dtype × use_peephole attr) ----
    const ge::DataType dtype = context->GetInputDesc(0)->GetDataType();
    const int64_t dtypeIdx = QueryDtypeIndexByOpDef(dtype);  // float32→0 / float16→1
    const auto* attrs = context->GetAttrs();                 // attr 按索引访问, 禁止按名
    const bool* peepPtr = (attrs != nullptr) ? attrs->GetAttrPointer<bool>(0) : nullptr;
    const int32_t usePeephole = (peepPtr != nullptr && *peepPtr) ? 1 : 0;  // OPTIONAL 缺省 false

    // ---- Step 5: 切分数学 (§4/§5, 仅非空路径; 空张量已短路) ----
    if (!isEmpty) {
        // dtype 分支参数 (§4.2): sizeof(T) 是唯一分支变量; 平台参数走接口获取.
        // 预算统一按最重路径 (peephole=true) 求解, false 分支复用同一 tile 尺寸.
        const int64_t sizeofT = (dtype == ge::DT_FLOAT16) ? 2 : 4;
        const int64_t alignUnit = cacheLineSize / sizeofT;  // FP32=64 / FP16=128 元素
        // tile 域: 9 入(T) + 5 出(T) + 5 FP32 暂存 → 每元素字节
        const int64_t perElem = 14 * sizeofT + 5 * static_cast<int64_t>(sizeof(float));
        // 向量域: 3 窥孔向量(T) + 3 FP32 累加器 → 每列开销
        const int64_t vecOverhead = 3 * sizeofT + 3 * static_cast<int64_t>(sizeof(float));
        const int64_t ubAvailable = ubSize;  // 无 cacheBuf 固定段 (线性固定序合并)

        // 多核切分 (§5.1) 先于 UB 切分 — 精度修复方案 §2.1: 切分轴随分支门控,
        // peep=true 切 cell 列 (kernel 每核持有列片、走全 batch 单链累加 =
        // golden 串行序), peep=false 仍切 batch 行; 字段为双语义
        // (bigCoreCols/smallCoreCols). peep=true 的 cTile 须按「每核列片」
        // 求解而非全局 C (列切分后单核 VF 行宽 = 本核列片宽, 按全局 C 求
        // tile 会造成 cTileAlign ≫ 列片的 lane 空转与 bTile 骤减).
        MultiCoreSplit(usePeephole == 1 ? shape.cellSize : shape.batchSize, coreNum, td);

        // cTile 求解轴: peep=true = 每核列片宽 (取大核片 CeilDiv(C, usedCoreNum)
        // 为代表, 小核片更短、kernel 现算 CeilDiv(本核片, cTile) 局部轮数);
        // peep=false = 全局 C (核内 cTile 分轮).
        const int64_t cTileAxis = (usePeephole == 1)
            ? ((static_cast<int64_t>(td->bigCoreCnt) > 0) ? td->bigCoreCols : td->smallCoreCols)
            : shape.cellSize;

        int64_t cTile = 0;
        int64_t cTileAlign = 0;
        if (!ComputeCTile(cTileAxis, alignUnit, perElem, vecOverhead, ubAvailable, &cTile, &cTileAlign)) {
            OP_LOGE(context->GetNodeName(),
                    "UB budget cannot hold one aligned row: dtypeIdx=%ld, alignUnit=%ld, perElem=%ld, vecOverhead=%ld, ub=%ld",
                    dtypeIdx, alignUnit, perElem, vecOverhead, ubAvailable);
            return ge::GRAPH_FAILED;
        }
        const int64_t bTile = ComputeBTile(shape.batchSize, cTileAlign, perElem, vecOverhead, ubAvailable);

        td->batchSize = shape.batchSize;    // x.shape[0]
        td->cellSize = shape.cellSize;      // cs_prev.shape[1]
        td->numInputs = shape.numInputs;    // x.shape[1] (仅校验用, kernel 不消费)
        td->dicfoWidth = shape.dicfoWidth;  // 4*C (icfo 四列块宽)
        td->bTile = bTile;
        td->cTile = cTile;
        td->cTileAlign = cTileAlign;
        if (usePeephole == 1) {
            // peep=true: 轮数字段按大核列片计 (kernel 由本核 sliceLen_ 现算,
            // 此处为 TilingData 完整性与日志口径).
            td->cTileNum = CeilDivInt(td->bigCoreCols, cTile);
            td->cTileLast = td->bigCoreCols - (td->cTileNum - 1) * cTile;
        } else {
            td->cTileNum = CeilDivInt(shape.cellSize, cTile);  // cell 方向轮数 (全局一致)
            td->cTileLast = shape.cellSize - (td->cTileNum - 1) * cTile;  // 末轮 valid 列数
        }
        // 注: batch 方向轮数不设字段 — kernel 由 blockIdx 现算 CeilDiv(本核行数, bTile)
    }

    // ---- Step 6: 下发 context (所有路径含空张量; §7.3) ----
    // SetTilingKey: 无条件 (含空张量) — GET_TPL_TILING_KEY = (use_peephole<<2)|dtypeIdx ∈ {0,1,4,5}
    const uint64_t tilingKey = GET_TPL_TILING_KEY(static_cast<uint64_t>(dtypeIdx), static_cast<uint64_t>(usePeephole));
    context->SetTilingKey(tilingKey);

    // SetBlockDim: usedCoreNum (空张量恒 1, 严禁 0; ≤ 物理核数由 min 保证)
    context->SetBlockDim(static_cast<uint32_t>(td->usedCoreNum));

    // SetWorkspaceSize (§5.2): ws[0] = 系统段. 精度修复方案 §2.1: peep=true
    // 列切分直写输出切片, 不再追加 [3][usedCoreNum][C] FP32 用户段 (口径与
    // peep=false 一致, 全 tilingKey 仅系统段; 旧用户段布局废除).
    const size_t sysWorkspaceSize = static_cast<size_t>(ascendcPlatform.GetLibApiWorkSpaceSize());
    const size_t usrWorkspaceBytes = 0;
    size_t* workspaceSizes = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, workspaceSizes);
    workspaceSizes[0] = sysWorkspaceSize + usrWorkspaceBytes;

    // SetScheduleMode: 精度修复后 peep=true 无 SyncAll/跨核屏障（列切分各核
    // 独立端到端，fix §2.3），随 SyncAll 删除而不再设置 — 与 peep=false 口径
    // 一致（调度模式声明曾伴随 SyncAll 硬约束，屏障不存在时该声明无语义且
    // 构成固件触发面，一并移除）。

    // ---- 全量 OP_LOGI 打印 (§7.1/§7.4: 每字段必须打印, 两条路径均打印) ----
    OP_LOGI(context->GetNodeName(),
            "shape: B=%ld, C=%ld, N=%ld, C4=%ld, dtypeIdx=%ld, usePeephole=%d, isEmpty=%d",
            td->batchSize, td->cellSize, td->numInputs, td->dicfoWidth, dtypeIdx, usePeephole,
            isEmpty ? 1 : 0);
    OP_LOGI(context->GetNodeName(), "multicore: usedCoreNum=%d, bigCoreCnt=%d, bigCoreCols=%ld, smallCoreCols=%ld",
            td->usedCoreNum, td->bigCoreCnt, td->bigCoreCols, td->smallCoreCols);
    OP_LOGI(context->GetNodeName(), "tile: bTile=%ld, cTile=%ld, cTileAlign=%ld, cTileNum=%ld, cTileLast=%ld",
            td->bTile, td->cTile, td->cTileAlign, td->cTileNum, td->cTileLast);
    OP_LOGI(context->GetNodeName(), "tilingKey=%lu, blockDim=%d, workspace0=%lu (sys=%lu, usr=%lu)",
            static_cast<unsigned long>(tilingKey), td->usedCoreNum,
            static_cast<unsigned long>(workspaceSizes[0]), static_cast<unsigned long>(sysWorkspaceSize),
            static_cast<unsigned long>(usrWorkspaceBytes));
    return ge::GRAPH_SUCCESS;
}

// ---------------------------------------------------------------------------
// TilingPrepareForLSTMBlockCellGrad — compile-time preparation (HostTiling.md
// §8).  Fills LSTMBlockCellGradCompileInfo with platform hardware info during
// graph compilation.  The runtime TilingFunc does not consume this struct
// (platform facts re-queried per call, see TilingFuncLSTMBlockCellGrad).
// ---------------------------------------------------------------------------
ge::graphStatus TilingPrepareForLSTMBlockCellGrad(gert::TilingParseContext* context)
{
    fe::PlatFormInfos* platformInfo = context->GetPlatformInfo();
    auto compileInfo = context->GetCompiledInfo<LSTMBlockCellGradCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);
    platform_ascendc::PlatformAscendC ascendcPlatform(platformInfo);
    compileInfo->coreNum = ascendcPlatform.GetCoreNumAiv();
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, compileInfo->ubSize);
    return ge::GRAPH_SUCCESS;
}

// =============================================================================
// IMPL_OP_OPTILING(LSTMBlockCellGrad) — Host 侧注册 (HostTiling.md §8)
//
// .Tiling(TilingFuncLSTMBlockCellGrad):
//   Registers the runtime tiling function for LSTMBlockCellGrad (verbatim TF
//   OpType name — the UT resolves this registration via the CANN registry).
//
// .TilingParse<LSTMBlockCellGradCompileInfo>(TilingPrepareForLSTMBlockCellGrad):
//   Compile-time platform info carrier (coreNum/ubSize); no
//   TilingInputsDataDependency (HostTiling.md §2 — no value-dependent inputs).
// =============================================================================
IMPL_OP_OPTILING(LSTMBlockCellGrad)
    .Tiling(TilingFuncLSTMBlockCellGrad)
    .TilingParse<LSTMBlockCellGradCompileInfo>(TilingPrepareForLSTMBlockCellGrad);

} // namespace optiling
