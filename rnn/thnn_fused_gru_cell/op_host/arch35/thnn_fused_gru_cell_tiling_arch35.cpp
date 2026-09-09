/**
 * =============================================================================
 * thnn_fused_gru_cell_package/op_host/arch35/thnn_fused_gru_cell_tiling_arch35.cpp
 * =============================================================================
 * Role: Host-side tiling implementation for ThnnFusedGruCell on arch35
 *        (Ascend 950), transcribed from docs/thnn_fused_gru_cell/DESIGN.md
 *        §9「Host 侧 Tiling 方案」(公共 tiling 量) + §8「分支判定与场景覆盖」
 *        (分支判定) + §7 (TilingData 字段，不增不删) + Branch-0 切分公式
 *        (develop/design/DESIGN-BRANCH-0.md §2「具体切分计算 (Tiling
 *        formulas)」——本算子单分支 tilingKey 集 = {0}，分支切分即公共切分，
 *        Task 27 并入公共实现):
 *
 *   Pipeline (DESIGN §9.13 Tiling 整体结构):
 *     TilingFuncThnnFusedGruCell
 *       └─ ThnnFusedGruCellTiling::RunTiling()
 *            ├─ ReadPlatform()        §9.6/§9.12  三源回退：CompileInfo →
 *            │                         ctx PlatformInfo → PlatformInfoManager
 *            │                         直查（TTK kernel 通路）；逐源非 0 校验
 *            ├─ ReadShapes()          §9.6  3 必选 + 2 可选 bias(GetOptional-
 *            │                         InputShape 空指针=缺省) + 2 输出
 *            ├─ ValidateChain()       §9.7  空指针→dtype→format→维度上限→
 *            │                         attr(N/A)→shape 关系；任一失败报错返回
 *            │                         (先于 tilingKey 路由, §8.1 前置截断)
 *            ├─ numel==0? → FillMinimalTilingData() §9.7 空 Tensor 兜底:
 *            │              totalTiles=0/numCores=0 + SetBlockDim(1) + key=0
 *            ├─ PadAndSqueezeGateSpace() §9.6 门控元素空间 (1,1,B,H) + 分段
 *            │              视图 shapes/strides（左补 1 至 RANK=4）
 *            ├─ DoTilingAndSet()      §9.11 FindSplitAxis(§9.8 + §10.8 → §9.8
 *            │              切分耦合约束回填 = BRANCH-0 §2 ①–③ 形态 A/B/C) →
 *            │              MultiCoreSplit(§9.9 = §2 ④) → 全字段赋值 + 维测
 *            │              日志 + SetBlockDim
 *            └─ SetTilingKey(GET_TPL_TILING_KEY(THNN_FUSED_GRU_CELL_RANK_4))
 *                           → 位编码值 0（§6.1；dtype 不进 tilingKey, §6）
 *
 *   公共 tiling 量 (DESIGN §9.2/§9.8, 全 dtype 统一 fp32 口径):
 *     perBufBytes = (ubSize / PHYS_NODES=5) & ~31   (262144 → 52416B)
 *     perBufElems = perBufBytes / 4                 (→ 13104, UB 切分容量输入)
 *
 *   Branch-0 切分公式 (DESIGN-BRANCH-0.md §2, Task 27 并入公共实现):
 *     ② 切分耦合约束 (DESIGN §10.8 → §9.8 回填): 多行 tile 的 ws 段 CopyOut
 *        走 DataCopyPad 多块 2D 路径, 硬件前提 rowBytes = H·sizeof(dtype)
 *        % 32B == 0; 未对齐 H 且 B > 1 → FindSplitAxis 退化为单行 tile
 *        (axis=3): aI = min(H, perBufElems)、aO = ceil(H/aI)、
 *        totalTiles = B × aO (① 的 k=2/k=0 命中仅当 tile 单行 B==1 或 H
 *        32B 对齐时接受)。
 *     形态枚举 (§2 ③, P = perBufElems, alignOk = (H·sizeof(dtype))%32==0):
 *        A: H > P 或 (!alignOk && B > 1)  → axis=3 单行 tile
 *        B: H ≤ P 且 alignOk 且 B·H > P   → axis=2 多行 tile (aI=floor(P/H))
 *        C: B·H ≤ P 且 (alignOk 或 B==1)  → axis=0 全量单 tile (aI=1)
 *
 *   Workspace: GetWorkspaceSizes(1) + ws[0] = 0 (无 Host 侧 Workspace 需求,
 *   范式切分后处理约束「必须显式设置」, §9.10/§9.11).
 *
 * Contents:
 *   - namespace thnn_fused_gru_cell: PadAndSqueezeGateSpace / FindSplitAxis /
 *     MultiCoreSplit (§9.6/§9.8/§9.9 范式模板).
 *   - class ThnnFusedGruCellTiling: tiling orchestrator.
 *   - TilingFuncThnnFusedGruCell: runtime tiling entry (registered).
 *   - TilingPrepareForThnnFusedGruCell: compile-time entry (TilingParse).
 *   - IMPL_OP_OPTILING(ThnnFusedGruCell).Tiling(...).TilingParse<...>(...)
 *
 * Operator name variants:
 *   - PascalCase:   ThnnFusedGruCell
 *   - snake_case:   thnn_fused_gru_cell
 *   - UPPER_SNAKE:  THNN_FUSED_GRU_CELL
 *   - camelCase:    thnnFusedGruCell
 * =============================================================================
 */

// register/op_def_registry.h: IMPL_OP_OPTILING registration macro.
#include "register/op_def_registry.h"
// op_common/log/log.h: OP_LOGE / OP_LOGI / OP_CHECK_NULL_WITH_CONTEXT.
#include "op_common/log/log.h"
// op_common/op_host/util/platform_util.h: pulls in tiling_context.h,
// tiling_parse_context.h and tiling/platform/platform_ascendc.h
// (platform_ascendc::PlatformAscendC, used by TilingParse and by the
//  CompileInfo-null fallback inside ReadPlatform).
#include "op_common/op_host/util/platform_util.h"
// platform/platform_info.h + platform/platform_infos_def.h: fe::PlatformInfo
// Manager / fe::PlatFormInfos / fe::OptionalInfos（ReadPlatform ③
// PlatformInfoManager 直查回退所需完整类型定义）。
#include "platform/platform_info.h"
#include "platform/platform_infos_def.h"
// thnn_fused_gru_cell_tiling_struct.h: ThnnFusedGruCellTilingData<RANK> /
// SplitResult / MultiCoreResult / PHYS_NODES / MAX_INPUT_SLOTS /
// MAX_OUTPUT_SLOTS (DESIGN §7, shared with the device kernel).
#include "../../op_kernel/arch35/thnn_fused_gru_cell_tiling_struct.h"
// thnn_fused_gru_cell_struct.h: THNN_FUSED_GRU_CELL_RANK_4 + ASCENDC_TPL
// declarations backing GET_TPL_TILING_KEY (RANK_4 → DECL 下标 0 → key=0, §6.1).
#include "../../op_kernel/arch35/thnn_fused_gru_cell_struct.h"
// Own header: ThnnFusedGruCellCompileInfo (TilingParse 载体, §9.12).
#include "thnn_fused_gru_cell_tiling_arch35.h"

#include <algorithm>
#include <set>
#include <sstream>
#include <vector>

namespace optiling {

// 仅实例化 RANK=4 档（DESIGN §6.1/§7：tilingKey=0，RANK_8 为设计性空位）。
using ThnnFusedGruCellTilingDataRank4 = ThnnFusedGruCellTilingData<THNN_FUSED_GRU_CELL_RANK_4>;

namespace thnn_fused_gru_cell {

// ---------------------------------------------------------------------------
// §9.7 校验链常量
// ---------------------------------------------------------------------------
// dtype 白名单 = spec.yaml §2.2 的 3 个同 dtype 组合（def 驱动 dtype 设计：
// 未声明 dtype / 跨 dtype 组合均在此拦截 → dtype_not_supported, §3.2）。
static const std::set<ge::DataType> SUPPORTED_DTYPES = {ge::DT_BF16, ge::DT_FLOAT16, ge::DT_FLOAT};
// format 白名单 = §2.3：全部 IO FORMAT_ND。
static const std::set<ge::Format> SUPPORTED_FORMATS = {ge::FORMAT_ND};
// RANK DECL 枚举域上限（§6.1）；实际输入 rank ≤ 2（由 shape 校验精确锁定）。
constexpr int64_t MAX_RANK = 8;
// IR 槽位（proto.md §1：input_gates / hidden_gates / hx 必选，input_bias /
// hidden_bias 可选——aclnn 空指针 = 缺省 ≡ 全零, §2.1）。
constexpr size_t INPUT_GATES_IDX = 0;
constexpr size_t HIDDEN_GATES_IDX = 1;
constexpr size_t HX_IDX = 2;
constexpr size_t INPUT_BIAS_IDX = 3;
constexpr size_t HIDDEN_BIAS_IDX = 4;
// perBufElems 的 fp32 口径（§9.2 结论表：bf16/fp16 CopyIn 后立即 Cast 到 fp32
// 计算域，真正填满 buffer 的是 fp32；不随输入 dtype 变化）。
constexpr int64_t FP32_BYTES = 4;
// 32B 对齐掩码（TBuf 硬件要求, ONE_BLK_SIZE）。
constexpr int64_t UB_ALIGN_MASK = ~31;

// ---------------------------------------------------------------------------
// ShapeDims(shape) — gert::StorageShape → dim vector（GetStorageShape 取
// 运行时 shape）。
// ---------------------------------------------------------------------------
static std::vector<int64_t> ShapeDims(const gert::StorageShape* shape)
{
    std::vector<int64_t> dims;
    const gert::Shape& s = shape->GetStorageShape();
    dims.reserve(s.GetDimNum());
    for (size_t d = 0; d < s.GetDimNum(); ++d) {
        dims.push_back(s.GetDim(d));
    }
    return dims;
}

// ---------------------------------------------------------------------------
// Numel(dims) — 展平元素总数。
// ---------------------------------------------------------------------------
static int64_t Numel(const std::vector<int64_t>& dims)
{
    int64_t n = 1;
    for (int64_t d : dims) {
        n *= d;
    }
    return n;
}

// ---------------------------------------------------------------------------
// PadAndSqueezeGateSpace — 门控元素空间坐标系构造（DESIGN §9.6，范式
// PadAndSqueeze 的分段视图适配）：
//   maxBroShape = (1,1,B,H)（RANK=4 左补 1）；各输入 / 输出以分段视图接入：
//     in0/in1 gates   (1,1,B,3H) stride (0,0,3H,1)
//     in2     hx      (1,1,B,H)  stride (0,0,H,1)
//     in3/in4 bias    (1,1,1,3H 在位 / 1,1,1,1 缺省) stride (0,0,0,1)
//                    （batch 维 stride=0 = NDDMA 随路广播轴；缺省槽内容不被
//                     kernel 消费，biasFlags 位 0 时 Init 跳过 GM 绑定, §7.2）
//     out0    hy      (1,1,B,H)  stride (0,0,H,1)
//     out1    storage (1,1,B,5H) stride (0,0,5H,1)
// 前置：§9.7 校验链已通过 —— B = input_gates.shape[0] == hx.shape[0]、
// H = hx.shape[1]（§3.1 锚点）；gates 列数 == 3H。
// ---------------------------------------------------------------------------
static void PadAndSqueezeGateSpace(const std::vector<std::vector<int64_t>>& rawInputShapes,
                                   const std::vector<std::vector<int64_t>>& rawOutputShapes,
                                   std::vector<int64_t>& maxBroShape,
                                   std::vector<std::vector<int64_t>>& normalInputShapes,
                                   std::vector<std::vector<int64_t>>& normalOutputShapes,
                                   std::vector<std::vector<int64_t>>& inputStrides,
                                   std::vector<std::vector<int64_t>>& outputStrides)
{
    constexpr int64_t RANK = THNN_FUSED_GRU_CELL_RANK_4;   // Host 恒选 RANK_4 档（§6.1）
    const int64_t B = rawInputShapes[INPUT_GATES_IDX][0];  // 校验 #6 已锁定 == hx.shape[0]
    const int64_t H = rawInputShapes[HX_IDX][1];           // 输出分配锚点（§3.1）
    (void)rawOutputShapes;  // 输出视图由 (B,H) 确定性推导（= §3.1 推导结果, §9.6 产出表）
    auto padToRank = [&](int64_t d0, int64_t d1) {         // 左补 1 至 RANK=4（只在最前面补 1）
        std::vector<int64_t> p(static_cast<size_t>(RANK - 2), 1);
        p.push_back(d0);
        p.push_back(d1);
        return p;
    };
    maxBroShape = padToRank(B, H);                         // UB / 多核切分坐标系（§7.3 约束 1）

    normalInputShapes.assign(static_cast<size_t>(MAX_INPUT_SLOTS), {});
    inputStrides.assign(static_cast<size_t>(MAX_INPUT_SLOTS), {});
    normalInputShapes[INPUT_GATES_IDX] = padToRank(B, 3 * H);
    inputStrides[INPUT_GATES_IDX] = {0, 0, 3 * H, 1};      // input_gates
    normalInputShapes[HIDDEN_GATES_IDX] = padToRank(B, 3 * H);
    inputStrides[HIDDEN_GATES_IDX] = {0, 0, 3 * H, 1};     // hidden_gates
    normalInputShapes[HX_IDX] = padToRank(B, H);
    inputStrides[HX_IDX] = {0, 0, H, 1};                   // hx
    for (size_t s : {INPUT_BIAS_IDX, HIDDEN_BIAS_IDX}) {   // 可选 bias：batch 维 stride=0 → 随路广播
        const bool present = !rawInputShapes[s].empty();
        normalInputShapes[s] = padToRank(1, present ? 3 * H : 1);
        inputStrides[s] = {0, 0, 0, 1};                    //   (0,1)：bias 段 (H,) 沿 batch 维广播
    }

    normalOutputShapes.assign(static_cast<size_t>(MAX_OUTPUT_SLOTS), {});
    outputStrides.assign(static_cast<size_t>(MAX_OUTPUT_SLOTS), {});
    normalOutputShapes[0] = padToRank(B, H);
    outputStrides[0] = {0, 0, H, 1};                       // hy
    normalOutputShapes[1] = padToRank(B, 5 * H);
    outputStrides[1] = {0, 0, 5 * H, 1};                   // storage
}

// ---------------------------------------------------------------------------
// DtypeElemBytes(dtype) — 派发锚点 input_gates 的元素字节数（§2.2 三个同
// dtype 组合：bfloat16 / float16 → 2B、float → 4B；校验链已保证 dtype ∈
// 白名单）。用于 ② 切分耦合约束的 rowBytes = H × sizeof(dtype) 判定
// (DESIGN-BRANCH-0.md §2 ② / DESIGN §10.8 → §9.8 回填)。
// ---------------------------------------------------------------------------
static int64_t DtypeElemBytes(ge::DataType dtype)
{
    return (dtype == ge::DT_FLOAT) ? 4 : 2;
}

// ---------------------------------------------------------------------------
// FindSplitAxis — UB 单切分（DESIGN §9.8 + §10.8 → §9.8 切分耦合约束回填
// = DESIGN-BRANCH-0.md §2 ①–③；本算子单分支 tilingKey 集 = {0}，分支切分
// 即公共切分，Task 27 并入）：以左补 1 后的 maxBroShape (1,1,B,H) 为坐标
// 系，按形态 A/B/C 枚举选择单根切分轴（P = perBufElems、alignOk =
// (H·sizeof(dtype)) % 32 == 0）：
//   形态 A（H > P，或 !alignOk 且 B > 1——未对齐 H 退化，含 B·H ≤ P 的小
//           shape）：单行 tile，axis=3、aI = min(H,P)、aO = ceil(H/aI)、
//           aITail = H%aI（整除时 = aI）；totalTiles 由 MultiCoreSplit 按
//           ∏_{j<axis} d_j × aO = B × aO 计算（② 耦合约束：多行 tile 的
//           ws 段 CopyOut 走 DataCopyPad 多块 2D 路径，硬件前提 rowBytes
//           32B 对齐；未对齐时每 tile 单行、CopyOut 恒走单块连续路径 1）。
//   形态 B（H ≤ P 且 alignOk 且 B·H > P）：多行 tile，axis=2、
//           aI = floor(P/H)、aO = ceil(B/aI)、aITail = B%aI（整除时 = aI）。
//   形态 C（B·H ≤ P 且 alignOk 或 B == 1）：全量单 tile，axis=0（padding
//           轴）、aI = 1、aO = 1、aITail = 1。
// 产出的 axis 已是 RANK=4 maxBroShape 坐标系内的最终值（H 轴 → 3、B 轴
// → 2、全量 → 0，§7.2 split.axis 字段语义）。
// ---------------------------------------------------------------------------
static bool FindSplitAxis(const std::vector<int64_t>& maxBroShape, int64_t elemBytes, int64_t ubPerCore,
                          SplitResult& out)
{
    const int64_t perBufBytes = (ubPerCore / PHYS_NODES) & UB_ALIGN_MASK;  // §9.2：PHYS_NODES=5
    const int64_t perBufElems = perBufBytes / FP32_BYTES;                  // 262144 → 52416 → 13104
    if (perBufElems < 1) {
        OP_LOGE("FindSplitAxis", "perBufElems(%ld) must be >= 1 (ubSize=%ld)", perBufElems, ubPerCore);
        return false;
    }
    const int64_t B = maxBroShape[2];                                      // batch 维（§9.6：(1,1,B,H)）
    const int64_t H = maxBroShape[3];                                      // hidden 维
    const bool alignOk = ((H * elemBytes) % 32) == 0;                      // ② rowBytes 32B 对齐判定
    if (H > perBufElems || (!alignOk && B > 1)) {
        // 形态 A：沿 H 切 / 未对齐 H 退化，单行 tile（axis=3）
        out.axis = 3;
        out.aI = (H < perBufElems) ? H : perBufElems;                      // aI = min(H, P)（元素数，≥1）
        out.aO = (H + out.aI - 1) / out.aI;                                // 外轴 tile 数
        const int64_t rem = H % out.aI;
        out.aITail = (rem == 0) ? out.aI : rem;                            // 尾块（H=1 / 奇数 H 等, §7.2）
    } else if (B * H > perBufElems) {
        // 形态 B：沿 B 切、多行 tile（axis=2；到达此处必有 alignOk——
        // !alignOk && B==1 与 B·H > P（即 H > P）互斥，!alignOk && B>1 已被
        // 形态 A 收纳，§2 ③ 谓词互斥完备）
        out.axis = 2;
        out.aI = perBufElems / H;                                          // floor(P/H)（H ≤ P → ≥1）
        out.aO = (B + out.aI - 1) / out.aI;
        const int64_t rem = B % out.aI;
        out.aITail = (rem == 0) ? out.aI : rem;
    } else {
        // 形态 C：全量单 tile（axis=0 padding 轴；B·H ≤ P 且 alignOk 或 B==1）
        out.axis = 0;                                                      // d=1 → totalTiles=1
        out.aI = 1;
        out.aO = 1;
        out.aITail = 1;
    }
    return true;
}

// ---------------------------------------------------------------------------
// MultiCoreSplit — 多核切分（DESIGN §9.9 = DESIGN-BRANCH-0.md §2 ④）：以 UB
// 切分产出的 tile 为单元核间均衡分配（前 coresTail 个核各多处理 1 个 tile，
// 任意两核 tile 数差 ≤ 1，§2 ⑥）；totalTiles = aO × ∏_{j<axis} d_j
// （axis=0 → 1；axis=2 → aO；axis=3 → B×aO，padding 轴 d=1 不贡献——形态 A
// 未对齐退化 totalTiles = B × aO）；numCores = min(totalTiles, coreNum) 保证
// BlockDim ≤ 物理核数。
// ---------------------------------------------------------------------------
static bool MultiCoreSplit(const std::vector<int64_t>& maxBroShape, const SplitResult& ubSplit,
                           int64_t coreNum, MultiCoreResult& out)
{
    if (coreNum < 1) {
        OP_LOGE("MultiCoreSplit", "coreNum(%ld) must be >= 1", coreNum);
        return false;
    }
    int64_t outerProd = 1;
    for (int64_t j = 0; j < ubSplit.axis; j++) {           // UB 外轴全量循环连乘
        outerProd *= maxBroShape[j];
    }
    out.totalTiles = outerProd * ubSplit.aO;               // tile 总数（axis=0 → 1）
    out.numCores = (out.totalTiles < coreNum) ? out.totalTiles : coreNum;
    out.tilesMain = out.totalTiles / out.numCores;
    out.coresTail = out.totalTiles % out.numCores;         // 前 coresTail 个核各处理 tilesMain+1
    return true;
}

} // namespace thnn_fused_gru_cell

// ---------------------------------------------------------------------------
// Arr2String(arr, n) — int64 数组格式化为 "[a,b,c,...]"（维测日志用）。
// ---------------------------------------------------------------------------
static std::string Arr2String(const int64_t* arr, int64_t n)
{
    std::ostringstream oss;
    oss << "[";
    if (n > 0) {
        for (int64_t i = 0; i < n - 1; ++i) {
            oss << arr[i] << ",";
        }
        oss << arr[n - 1];
    }
    oss << "]";
    return oss.str();
}

// ===========================================================================
// class ThnnFusedGruCellTiling — tiling 编排器（DESIGN §9.13 整体结构）
// ===========================================================================
class ThnnFusedGruCellTiling {
public:
    explicit ThnnFusedGruCellTiling(gert::TilingContext* ctx)
        : ctx_(ctx),
          rawInputShapes_(static_cast<size_t>(MAX_INPUT_SLOTS)),
          rawOutputShapes_(static_cast<size_t>(MAX_OUTPUT_SLOTS))
    {
    }

    // -----------------------------------------------------------------------
    // RunTiling() — 主入口（§9.13）：
    //   GetShapeInfo（平台常数 + shape 获取 + §9.7 校验链）→ 空 Tensor 兜底 →
    //   PadAndSqueezeGateSpace（§9.6）→ DoTilingAndSet（§9.11）→ 设 TilingKey。
    // -----------------------------------------------------------------------
    ge::graphStatus RunTiling()
    {
        // 1) GetShapeInfo：平台信息 + shape 获取 + 校验链
        auto ret = ReadPlatform();
        if (ret != ge::GRAPH_SUCCESS) {
            return ret;
        }
        ret = ReadShapes();
        if (ret != ge::GRAPH_SUCCESS) {
            return ret;
        }
        ret = ValidateChain();
        if (ret != ge::GRAPH_SUCCESS) {
            return ret;  // 报错返回，不进入路由（§8.1 前置截断）
        }

        // 2) 空 Tensor 兜底（§9.7/§9.13）：校验链通过后 input_gates.numel==0
        //    （即 B==0 或 H==0）→ totalTiles=0/numCores=0 + SetBlockDim(1)
        //    （范式红线：严禁 SetBlockDim(0)）；kernel 侧 GetCoreRange 判
        //    usedCoreNum==0 零 tile 立即返回（§10）。aclnn 主路径已在适配层
        //    短路（不发射 kernel），本兜底仅防御 GE/GEIR 图模式直连。
        if (thnn_fused_gru_cell::Numel(rawInputShapes_[thnn_fused_gru_cell::INPUT_GATES_IDX]) == 0) {
            ret = FillMinimalTilingData();
            if (ret != ge::GRAPH_SUCCESS) {
                return ret;
            }
            if (ctx_->SetBlockDim(1) != ge::GRAPH_SUCCESS) {
                return ge::GRAPH_FAILED;
            }
            if (ctx_->SetTilingKey(GET_TPL_TILING_KEY(THNN_FUSED_GRU_CELL_RANK_4)) != ge::GRAPH_SUCCESS) {
                return ge::GRAPH_FAILED;
            }
            return ge::GRAPH_SUCCESS;
        }

        // 3) 输入预处理（§9.6 门控元素空间坐标系）
        thnn_fused_gru_cell::PadAndSqueezeGateSpace(rawInputShapes_, rawOutputShapes_, maxBroShape_,
                                                    normalInputShapes_, normalOutputShapes_, inputStrides_,
                                                    outputStrides_);
        rank_ = 2;  // 实际有效 rank（(B,H)；本算子输入固定 rank==2，§9.6）

        // 4) DoTilingAndSet（§9.11：切分链 + 全字段赋值 + 维测日志 + SetBlockDim）
        ret = DoTilingAndSet();
        if (ret != ge::GRAPH_SUCCESS) {
            return ret;
        }

        // 5) 设 TilingKey（§9.11）：effective rank ≤ 4 恒成立（§6.1）→ 唯一可
        //    路由分支 RANK_4；GET_TPL_TILING_KEY 按 DECL 枚举列表下标编码 →
        //    位编码值 0（RANK_8 为设计性空位、永不设置）。dtype 不进 TilingKey
        //    （范式红线，§6）：key 与 dtype 正交，3 个声明组合由 OpDef DataType
        //    列外层枚举在编译期各产 1 个 .o（def 驱动）。
        if (ctx_->SetTilingKey(GET_TPL_TILING_KEY(THNN_FUSED_GRU_CELL_RANK_4)) != ge::GRAPH_SUCCESS) {
            return ge::GRAPH_FAILED;
        }
        return ge::GRAPH_SUCCESS;
    }

private:
    // -----------------------------------------------------------------------
    // ReadPlatform() — 平台信息获取（§9.6/§9.12），按优先级三源回退：
    //   ① TilingParse 编译期写入的 CompileInfo（aclnn/GE 主路径）；
    //   ② ctx_->GetPlatformInfo() + PlatformAscendC（aclnn 通路可能不调用
    //      TilingParse，GetCompileInfo 返回 null 时）；
    //   ③ fe::PlatformInfoManager 直查（TTK kernel 通路 DoOpTilingForCompile
    //      不初始化 TilingContext 平台信息——②拿到未初始化垃圾值（coreNum
    //      随机、ubSize=0），同进程 tbe 编译流程已按 SoC 初始化
    //      PlatformInfoManager 单例，直查可得真实平台参数）。
    //   每个来源的返回值均过 PlatformInfoValid() 校验（非 0 + 合理上界，
    //   §9.6 严禁写死平台参数——上界仅为垃圾值甄别，非平台参数硬编码），
    //   任一通过即采纳；三源皆败才报错返回。
    // -----------------------------------------------------------------------
    // 平台信息合法性甄别：非 0 且不超合理上界（AIV 核数 ≤ 1024、UB ≤ 64MB，
    // 现网 Ascend950 AIV≈50 / UB=256KB，上界留足余量）。未初始化垃圾值的
    // 实测形态：coreNum 随机大数（如 409017397）或 ubSize=0，均被此甄别拒绝。
    static bool PlatformInfoValid(uint64_t coreNum, uint64_t ubSize)
    {
        constexpr uint64_t MAX_PLAUSIBLE_CORES = 1024;
        constexpr uint64_t MAX_PLAUSIBLE_UB_BYTES = 64UL * 1024UL * 1024UL;
        return coreNum != 0 && ubSize != 0 &&
               coreNum <= MAX_PLAUSIBLE_CORES && ubSize <= MAX_PLAUSIBLE_UB_BYTES;
    }

    // 从给定 PlatFormInfos 查询 AIV 核数与 UB 字节数（不校验，调用方裁决）。
    static void QueryPlatformAscendC(const fe::PlatFormInfos* platformInfo, uint64_t& coreNum, uint64_t& ubSize)
    {
        auto plat = platform_ascendc::PlatformAscendC(const_cast<fe::PlatFormInfos*>(platformInfo));
        coreNum = plat.GetCoreNumAiv();
        plat.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    }

    ge::graphStatus ReadPlatform()
    {
        // ① CompileInfo 主路径（TilingParse 编译期写入，§9.12）
        const auto* compileInfo = ctx_->GetCompileInfo<ThnnFusedGruCellCompileInfo>();
        if (compileInfo != nullptr) {
            coreNum_ = compileInfo->coreNum;
            ubSize_ = compileInfo->ubSize;
        }
        // ② ctx 平台信息（aclnn 通路 GetCompileInfo 为 null 时）
        if (!PlatformInfoValid(coreNum_, ubSize_)) {
            fe::PlatFormInfos* platformInfo = ctx_->GetPlatformInfo();
            if (platformInfo != nullptr) {
                QueryPlatformAscendC(platformInfo, coreNum_, ubSize_);
            }
        }
        // ③ PlatformInfoManager 直查回退（TTK kernel 通路：② 为未初始化垃圾值）
        if (!PlatformInfoValid(coreNum_, ubSize_)) {
            fe::PlatFormInfos localInfos;
            fe::OptionalInfos optInfos;
            auto& mgr = fe::PlatformInfoManager::GeInstance();
            if (mgr.GetPlatformInfoWithOutSocVersion(localInfos, optInfos) == 0) {
                QueryPlatformAscendC(&localInfos, coreNum_, ubSize_);
            }
            if (!PlatformInfoValid(coreNum_, ubSize_)) {
                // 管理器未初始化时兜底：按安装环境默认 SoC 初始化后重查一次
                if (mgr.InitializePlatformInfo() == 0 &&
                    mgr.GetPlatformInfoWithOutSocVersion(localInfos, optInfos) == 0) {
                    QueryPlatformAscendC(&localInfos, coreNum_, ubSize_);
                }
            }
            if (PlatformInfoValid(coreNum_, ubSize_)) {
                OP_LOGI(ctx_->GetNodeName(),
                        "platform info from PlatformInfoManager fallback: coreNum(%lu), ubSize(%lu)",
                        static_cast<unsigned long>(coreNum_), static_cast<unsigned long>(ubSize_));
            }
        }
        if (!PlatformInfoValid(coreNum_, ubSize_)) {
            OP_LOGE(ctx_->GetNodeName(), "invalid platform info: coreNum(%lu), ubSize(%lu)",
                    static_cast<unsigned long>(coreNum_), static_cast<unsigned long>(ubSize_));
            return ge::GRAPH_FAILED;
        }
        return ge::GRAPH_SUCCESS;
    }

    // -----------------------------------------------------------------------
    // ReadShapes() — 原始 shape 获取（§9.6）：3 必选（GetInputShape）+ 2 可选
    // bias（GetOptionalInputShape；空指针 = 缺省 ≡ 全零，不报错，置
    // biasFlags 对应位 0）+ 2 输出（hy / storage）。
    // -----------------------------------------------------------------------
    ge::graphStatus ReadShapes()
    {
        for (size_t idx : {thnn_fused_gru_cell::INPUT_GATES_IDX, thnn_fused_gru_cell::HIDDEN_GATES_IDX,
                           thnn_fused_gru_cell::HX_IDX}) {
            const auto* shape = ctx_->GetInputShape(idx);
            OP_CHECK_NULL_WITH_CONTEXT(ctx_, shape);  // §9.7 #0：必选输入空 → null_input
            rawInputShapes_[idx] = thnn_fused_gru_cell::ShapeDims(shape);
        }
        const auto* ibShape = ctx_->GetOptionalInputShape(thnn_fused_gru_cell::INPUT_BIAS_IDX);
        inputBiasPresent_ = (ibShape != nullptr);
        if (ibShape != nullptr) {
            rawInputShapes_[thnn_fused_gru_cell::INPUT_BIAS_IDX] = thnn_fused_gru_cell::ShapeDims(ibShape);
        }
        const auto* hbShape = ctx_->GetOptionalInputShape(thnn_fused_gru_cell::HIDDEN_BIAS_IDX);
        hiddenBiasPresent_ = (hbShape != nullptr);
        if (hbShape != nullptr) {
            rawInputShapes_[thnn_fused_gru_cell::HIDDEN_BIAS_IDX] = thnn_fused_gru_cell::ShapeDims(hbShape);
        }
        for (size_t i = 0; i < static_cast<size_t>(MAX_OUTPUT_SLOTS); i++) {
            const auto* shape = ctx_->GetOutputShape(i);
            OP_CHECK_NULL_WITH_CONTEXT(ctx_, shape);
            rawOutputShapes_[i] = thnn_fused_gru_cell::ShapeDims(shape);
        }
        return ge::GRAPH_SUCCESS;
    }

    // -----------------------------------------------------------------------
    // ValidateChain() — Tiling 入口异常值校验链（§9.7；顺序固定：空指针 →
    // dtype → format → 维度上限 → attr(N/A) → shape，任一失败 return
    // GRAPH_FAILED，先于 tilingKey 路由）。
    // -----------------------------------------------------------------------
    ge::graphStatus ValidateChain()
    {
        const char* node = ctx_->GetNodeName();

        // 0) 空指针：input_gates / hidden_gates / hx 必选非空（ReadShapes 已拦截
        //    shape；此处拦 desc）。可选 bias 空指针 = 缺省，合法，跳过该校验项。
        const auto* gatesDesc = ctx_->GetInputDesc(thnn_fused_gru_cell::INPUT_GATES_IDX);
        OP_CHECK_NULL_WITH_CONTEXT(ctx_, gatesDesc);
        const auto* hgDesc = ctx_->GetInputDesc(thnn_fused_gru_cell::HIDDEN_GATES_IDX);
        OP_CHECK_NULL_WITH_CONTEXT(ctx_, hgDesc);
        const auto* hxDesc = ctx_->GetInputDesc(thnn_fused_gru_cell::HX_IDX);
        OP_CHECK_NULL_WITH_CONTEXT(ctx_, hxDesc);

        // 1) dtype 白名单 + 同 dtype 组合（派发锚点 input_gates, §3.2 #1–#2）：
        //    白名单 = §2.2 三组合（def 驱动）；在位输入 hidden_gates / hx /
        //    input_bias / hidden_bias dtype == input_gates.dtype。
        const ge::DataType dtype = gatesDesc->GetDataType();
        dtype_ = dtype;  // 缓存派发锚点 dtype：② alignOk 判定 rowBytes = H·sizeof(dtype) 的输入（BRANCH-0 §2 ②）
        if (thnn_fused_gru_cell::SUPPORTED_DTYPES.find(dtype) == thnn_fused_gru_cell::SUPPORTED_DTYPES.end()) {
            OP_LOGE(node, "dtype_not_supported: input_gates dtype(%d) not in {bfloat16, float16, float}",
                    static_cast<int>(dtype));
            return ge::GRAPH_FAILED;
        }
        for (const auto* desc : {hgDesc, hxDesc}) {
            if (desc->GetDataType() != dtype) {
                OP_LOGE(node, "dtype_not_supported: in-place input dtype(%d) != input_gates dtype(%d)",
                        static_cast<int>(desc->GetDataType()), static_cast<int>(dtype));
                return ge::GRAPH_FAILED;
            }
        }
        for (size_t idx : {thnn_fused_gru_cell::INPUT_BIAS_IDX, thnn_fused_gru_cell::HIDDEN_BIAS_IDX}) {
            const bool present = (idx == thnn_fused_gru_cell::INPUT_BIAS_IDX) ? inputBiasPresent_
                                                                              : hiddenBiasPresent_;
            if (!present) {
                continue;
            }
            const auto* desc = ctx_->GetOptionalInputDesc(idx);
            OP_CHECK_NULL_WITH_CONTEXT(ctx_, desc);
            if (desc->GetDataType() != dtype) {
                OP_LOGE(node, "dtype_not_supported: bias input(%lu) dtype(%d) != input_gates dtype(%d)",
                        static_cast<unsigned long>(idx), static_cast<int>(desc->GetDataType()),
                        static_cast<int>(dtype));
                return ge::GRAPH_FAILED;
            }
        }

        // 2) format：全部输入 + 输出 storage format ∈ {ND}（§2.3；GetStorageFormat
        //    取运行时 format）。
        for (const auto* desc : {gatesDesc, hgDesc, hxDesc}) {
            if (thnn_fused_gru_cell::SUPPORTED_FORMATS.find(desc->GetStorageFormat()) ==
                thnn_fused_gru_cell::SUPPORTED_FORMATS.end()) {
                OP_LOGE(node, "format_not_supported: input storage format(%d) != FORMAT_ND",
                        static_cast<int>(desc->GetStorageFormat()));
                return ge::GRAPH_FAILED;
            }
        }
        for (size_t idx : {thnn_fused_gru_cell::INPUT_BIAS_IDX, thnn_fused_gru_cell::HIDDEN_BIAS_IDX}) {
            const bool present = (idx == thnn_fused_gru_cell::INPUT_BIAS_IDX) ? inputBiasPresent_
                                                                              : hiddenBiasPresent_;
            if (!present) {
                continue;
            }
            const auto* desc = ctx_->GetOptionalInputDesc(idx);
            if (thnn_fused_gru_cell::SUPPORTED_FORMATS.find(desc->GetStorageFormat()) ==
                thnn_fused_gru_cell::SUPPORTED_FORMATS.end()) {
                OP_LOGE(node, "format_not_supported: bias input(%lu) storage format(%d) != FORMAT_ND",
                        static_cast<unsigned long>(idx), static_cast<int>(desc->GetStorageFormat()));
                return ge::GRAPH_FAILED;
            }
        }
        for (size_t i = 0; i < static_cast<size_t>(MAX_OUTPUT_SLOTS); i++) {
            const auto* desc = ctx_->GetOutputDesc(i);
            OP_CHECK_NULL_WITH_CONTEXT(ctx_, desc);
            if (thnn_fused_gru_cell::SUPPORTED_FORMATS.find(desc->GetStorageFormat()) ==
                thnn_fused_gru_cell::SUPPORTED_FORMATS.end()) {
                OP_LOGE(node, "format_not_supported: output(%lu) storage format(%d) != FORMAT_ND",
                        static_cast<unsigned long>(i), static_cast<int>(desc->GetStorageFormat()));
                return ge::GRAPH_FAILED;
            }
        }

        // 3) 维度上限：全部 IO rank ≤ MAX_RANK=8（本算子恒过——真实 rank 约束
        //    由 5) 精确锁定）。
        for (const auto& dims : rawInputShapes_) {
            if (static_cast<int64_t>(dims.size()) > thnn_fused_gru_cell::MAX_RANK) {
                OP_LOGE(node, "shape_mismatch: input rank(%lu) exceeds max supported dim %ld",
                        static_cast<unsigned long>(dims.size()), thnn_fused_gru_cell::MAX_RANK);
                return ge::GRAPH_FAILED;
            }
        }
        for (const auto& dims : rawOutputShapes_) {
            if (static_cast<int64_t>(dims.size()) > thnn_fused_gru_cell::MAX_RANK) {
                OP_LOGE(node, "shape_mismatch: output rank(%lu) exceeds max supported dim %ld",
                        static_cast<unsigned long>(dims.size()), thnn_fused_gru_cell::MAX_RANK);
                return ge::GRAPH_FAILED;
            }
        }

        // 4) attr 值域：N/A —— 本算子无 attr（§2.1），跳过。

        // 5) shape 关系（= §3.1 校验链 #2–#7，aten checkSizes factor=3 口径）。
        const std::vector<int64_t>& gates = rawInputShapes_[thnn_fused_gru_cell::INPUT_GATES_IDX];
        const std::vector<int64_t>& hiddenGates = rawInputShapes_[thnn_fused_gru_cell::HIDDEN_GATES_IDX];
        const std::vector<int64_t>& hx = rawInputShapes_[thnn_fused_gru_cell::HX_IDX];
        // 5a. rank(input_gates) == 2（#2）
        if (gates.size() != 2) {
            OP_LOGE(node, "shape_mismatch: input_gates rank(%lu) != 2",
                    static_cast<unsigned long>(gates.size()));
            return ge::GRAPH_FAILED;
        }
        // 5b. hidden_gates.shape == input_gates.shape（#3）
        if (hiddenGates != gates) {
            OP_LOGE(node, "shape_mismatch: hidden_gates shape != input_gates shape");
            return ge::GRAPH_FAILED;
        }
        // 5c. rank(hx) == 2（#4）
        if (hx.size() != 2) {
            OP_LOGE(node, "shape_mismatch: hx rank(%lu) != 2", static_cast<unsigned long>(hx.size()));
            return ge::GRAPH_FAILED;
        }
        const int64_t B = gates[0];
        const int64_t H = hx[1];
        // 5d. input_gates.shape[1] == 3 * hx.shape[1]（#5 门控三等分与 hx 对齐）
        if (gates[1] != 3 * H) {
            OP_LOGE(node, "shape_mismatch: input_gates.shape[1](%ld) != 3 * hx.shape[1](%ld)", gates[1], H);
            return ge::GRAPH_FAILED;
        }
        // 5e. hx.shape[0] == input_gates.shape[0]（#6 batch 维一致）
        if (hx[0] != B) {
            OP_LOGE(node, "shape_mismatch: hx.shape[0](%ld) != input_gates.shape[0](%ld)", hx[0], B);
            return ge::GRAPH_FAILED;
        }
        // 5f. bias 在位时：rank == 1 且 numel == 3*H（#7；两 bias 同 size 由
        //     numel==3H 联动锁定）
        for (size_t idx : {thnn_fused_gru_cell::INPUT_BIAS_IDX, thnn_fused_gru_cell::HIDDEN_BIAS_IDX}) {
            const bool present = (idx == thnn_fused_gru_cell::INPUT_BIAS_IDX) ? inputBiasPresent_
                                                                              : hiddenBiasPresent_;
            if (!present) {
                continue;
            }
            const std::vector<int64_t>& bias = rawInputShapes_[idx];
            if (bias.size() != 1 || thnn_fused_gru_cell::Numel(bias) != 3 * H) {
                OP_LOGE(node, "shape_mismatch: bias(%lu) must be rank-1 with numel == 3*H(%ld)",
                        static_cast<unsigned long>(idx), 3 * H);
                return ge::GRAPH_FAILED;
            }
        }
        return ge::GRAPH_SUCCESS;
    }

    // -----------------------------------------------------------------------
    // FillMinimalTilingData() — §9.7 空 Tensor 兜底：totalTiles=0 / numCores=0
    // （无专用 EMPTY 字段重映射, §7.3 约束 4）+ perBufBytes（shape 无关平台
    // 常量，每条成功路径均填写, §9.2）；其余字段保持清零。
    // -----------------------------------------------------------------------
    ge::graphStatus FillMinimalTilingData()
    {
        auto* tiling = ctx_->GetTilingData<ThnnFusedGruCellTilingDataRank4>();
        OP_CHECK_NULL_WITH_CONTEXT(ctx_, tiling);
        *tiling = ThnnFusedGruCellTilingDataRank4{};
        tiling->multicore.totalTiles = 0;
        tiling->multicore.numCores = 0;
        tiling->multicore.tilesMain = 0;
        tiling->multicore.coresTail = 0;
        tiling->perBufBytes = (static_cast<int64_t>(ubSize_) / PHYS_NODES) & ~31LL;
        return ge::GRAPH_SUCCESS;
    }

    // -----------------------------------------------------------------------
    // DoTilingAndSet() — §9.11：填 ThnnFusedGruCellTilingData<4>（§7.1 字段，
    // 不增不删）+ 维测日志 + SetBlockDim(numCores)。切分链先行（§9.8 → §9.9）。
    // -----------------------------------------------------------------------
    ge::graphStatus DoTilingAndSet()
    {
        auto* tiling = ctx_->GetTilingData<ThnnFusedGruCellTilingDataRank4>();
        OP_CHECK_NULL_WITH_CONTEXT(ctx_, tiling);
        *tiling = ThnnFusedGruCellTilingDataRank4{};  // 全字段清零后逐项赋值（防御脏 buffer）

        const int64_t ubPerCore = static_cast<int64_t>(ubSize_);

        // 1) 切分链（§9.8 UB 切分（含 §10.8 → §9.8 切分耦合约束回填 =
        //    BRANCH-0 §2 ①–③ 形态 A/B/C）→ §9.9 多核切分 = §2 ④）；
        //    maxBroShape_ 已是左补 1 的 RANK=4 坐标系 → split.axis 即最终值
        //    （§7.2 split.axis 字段语义）。elemBytes 供 ② alignOk 判定。
        const int64_t elemBytes = thnn_fused_gru_cell::DtypeElemBytes(dtype_);
        if (!thnn_fused_gru_cell::FindSplitAxis(maxBroShape_, elemBytes, ubPerCore, tiling->split)) {
            return ge::GRAPH_FAILED;
        }
        if (!thnn_fused_gru_cell::MultiCoreSplit(maxBroShape_, tiling->split, static_cast<int64_t>(coreNum_),
                                                 tiling->multicore)) {
            return ge::GRAPH_FAILED;
        }
        tiling->perBufBytes = (ubPerCore / PHYS_NODES) & ~31LL;  // PHYS_NODES=5（§9.2）→ 52416

        // 2) rank / maxBroShape（左补 1 至 R=4：(1,1,B,H)）
        tiling->rank = rank_;
        for (int64_t d = 0; d < THNN_FUSED_GRU_CELL_RANK_4; d++) {
            tiling->maxBroShape[d] = maxBroShape_[static_cast<size_t>(d)];
        }

        // 3) biasFlags / numInputs / numOutputs（§7.3 约束 2：aclnn 空指针语义的
        //    唯一 kernel 侧表达——bit0=input_bias（槽 3）、bit1=hidden_bias（槽 4））
        tiling->biasFlags = (inputBiasPresent_ ? 0x1 : 0x0) | (hiddenBiasPresent_ ? 0x2 : 0x0);
        tiling->numInputs = 3 + ((tiling->biasFlags & 0x1) ? 1 : 0) + ((tiling->biasFlags & 0x2) ? 1 : 0);
        tiling->numOutputs = 2;  // hy / storage

        // 4) inputShapes / inputStrides：§9.6 产出已是 RANK=4 左补 1 形态，直接
        //    写入；缺省 bias 槽 shape=(1,1,1,1)/stride=(0,0,0,1)——kernel 以
        //    biasFlags 位 0 跳过 GM 绑定（§7.2），槽内容不被消费。
        for (int64_t i = 0; i < MAX_INPUT_SLOTS; i++) {
            for (int64_t d = 0; d < THNN_FUSED_GRU_CELL_RANK_4; d++) {
                tiling->inputShapes[i][d] = normalInputShapes_[static_cast<size_t>(i)][static_cast<size_t>(d)];
                tiling->inputStrides[i][d] = inputStrides_[static_cast<size_t>(i)][static_cast<size_t>(d)];
            }
        }
        // 5) outputShapes / outputStrides（2 槽全用）
        for (int64_t i = 0; i < MAX_OUTPUT_SLOTS; i++) {
            for (int64_t d = 0; d < THNN_FUSED_GRU_CELL_RANK_4; d++) {
                tiling->outputShapes[i][d] = normalOutputShapes_[static_cast<size_t>(i)][static_cast<size_t>(d)];
                tiling->outputStrides[i][d] = outputStrides_[static_cast<size_t>(i)][static_cast<size_t>(d)];
            }
        }

        // 6) 维测日志（§9.11：外部参数 + TilingData 全量，Arr2String 从 struct
        //    数组打印、含 R 维 padding）
        LogTilingData(tiling);

        // 7) SetBlockDim(numCores)（§9.11；此处 totalTiles ≥ 1 → numCores ≥ 1，
        //    恒非 0。空 tensor 兜底已在 RunTiling 拦截为 SetBlockDim(1)）
        if (ctx_->SetBlockDim(static_cast<uint32_t>(tiling->multicore.numCores)) != ge::GRAPH_SUCCESS) {
            return ge::GRAPH_FAILED;
        }
        return ge::GRAPH_SUCCESS;
    }

    // -----------------------------------------------------------------------
    // LogTilingData(tiling) — 维测日志（§9.11 步骤 6）。
    // -----------------------------------------------------------------------
    void LogTilingData(ThnnFusedGruCellTilingDataRank4* tiling)
    {
        OP_LOGI(ctx_->GetNodeName(),
                "TilingData: perBufBytes=%ld rank=%ld biasFlags=%ld maxBroShape=%s "
                "split(axis=%ld aI=%ld aO=%ld aITail=%ld) "
                "multi(cores=%ld tiles=%ld main=%ld coreTail=%ld) numIn=%ld numOut=%ld",
                tiling->perBufBytes, tiling->rank, tiling->biasFlags,
                Arr2String(tiling->maxBroShape, THNN_FUSED_GRU_CELL_RANK_4).c_str(), tiling->split.axis,
                tiling->split.aI, tiling->split.aO, tiling->split.aITail, tiling->multicore.numCores,
                tiling->multicore.totalTiles, tiling->multicore.tilesMain, tiling->multicore.coresTail,
                tiling->numInputs, tiling->numOutputs);
        for (int64_t i = 0; i < MAX_INPUT_SLOTS; i++) {
            OP_LOGI(ctx_->GetNodeName(), "TilingData input[%ld]: shape=%s stride=%s", i,
                    Arr2String(tiling->inputShapes[i], THNN_FUSED_GRU_CELL_RANK_4).c_str(),
                    Arr2String(tiling->inputStrides[i], THNN_FUSED_GRU_CELL_RANK_4).c_str());
        }
        for (int64_t i = 0; i < MAX_OUTPUT_SLOTS; i++) {
            OP_LOGI(ctx_->GetNodeName(), "TilingData output[%ld]: shape=%s stride=%s", i,
                    Arr2String(tiling->outputShapes[i], THNN_FUSED_GRU_CELL_RANK_4).c_str(),
                    Arr2String(tiling->outputStrides[i], THNN_FUSED_GRU_CELL_RANK_4).c_str());
        }
    }

    // --- 成员变量（GetShapeInfo 阶段读取） ---
    gert::TilingContext* ctx_;                             // tiling context（读 shape / 写 TilingData）
    std::vector<std::vector<int64_t>> rawInputShapes_;     // 原始输入 shape（5 槽；缺省 bias = 空 vector）
    std::vector<std::vector<int64_t>> rawOutputShapes_;    // 原始输出 shape（2 槽：hy / storage）
    bool inputBiasPresent_ = false;                        // IR 槽 3 在位（aclnn 空指针 = 缺省）
    bool hiddenBiasPresent_ = false;                       // IR 槽 4 在位
    ge::DataType dtype_ = ge::DT_UNDEFINED;                // 派发锚点 input_gates dtype（§3.2；
                                                           //   ② alignOk 判定 rowBytes 输入，BRANCH-0 §2 ②）
    int64_t rank_ = 0;                                     // 实际有效 rank（恒 2：(B,H)）
    uint64_t coreNum_ = 0;                                 // AIV 核数（CompileInfo / PlatformInfo）
    uint64_t ubSize_ = 0;                                  // per-core UB 字节数
    // --- 成员变量（PadAndSqueezeGateSpace 产出，§9.6） ---
    std::vector<int64_t> maxBroShape_;                     // 门控元素空间 (1,1,B,H)
    std::vector<std::vector<int64_t>> normalInputShapes_;  // 各槽 shape（RANK=4 左补 1）
    std::vector<std::vector<int64_t>> normalOutputShapes_; // hy / storage（RANK=4 左补 1）
    std::vector<std::vector<int64_t>> inputStrides_;       // (B,H) 元素空间 GM stride（元素）
    std::vector<std::vector<int64_t>> outputStrides_;      // (B,H) 元素空间 GM stride（元素）
};

// ---------------------------------------------------------------------------
// TilingFuncThnnFusedGruCell(context) — 运行期 tiling 入口（§9.12，CANN
// framework 经 IMPL_OP_OPTILING 注册调用）：校验链 → 空 tensor 兜底 → 预处理
// → 切分 → 填 TilingData → 设 key/dim → Workspace=0。
// ---------------------------------------------------------------------------
static ge::graphStatus TilingFuncThnnFusedGruCell(gert::TilingContext* context)
{
    ThnnFusedGruCellTiling tiling(context);
    auto ret = tiling.RunTiling();  // §9.13 整体结构（内部含 §9.7 校验链与空 tensor 兜底）
    if (ret != ge::GRAPH_SUCCESS) {
        return ret;
    }
    size_t* workspaces = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, workspaces);
    workspaces[0] = 0;  // 显式置零（无 Host 侧 Workspace 需求，§9.10/§9.11）
    return ge::GRAPH_SUCCESS;
}

// ---------------------------------------------------------------------------
// TilingPrepareForThnnFusedGruCell(context) — 编译期入口（§9.12 TilingParse）：
// 无实际 tensor 数据，仅取平台常数写入 CompileInfo 供运行期 TilingFunc 只读。
// ---------------------------------------------------------------------------
ge::graphStatus TilingPrepareForThnnFusedGruCell(gert::TilingParseContext* context)
{
    fe::PlatFormInfos* platformInfo = context->GetPlatformInfo();
    auto compileInfo = context->GetCompiledInfo<ThnnFusedGruCellCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);
    auto ap = platform_ascendc::PlatformAscendC(platformInfo);
    compileInfo->coreNum = ap.GetCoreNumAiv();
    ap.GetCoreMemSize(platform_ascendc::CoreMemType::UB, compileInfo->ubSize);
    return ge::GRAPH_SUCCESS;  // coreNum / ubSize 由 TilingFunc 侧校验非 0（§9.6）
}

// ---------------------------------------------------------------------------
// IMPL_OP_OPTILING(ThnnFusedGruCell) — Host 侧注册（§9.12）：
//   .Tiling(TilingFuncThnnFusedGruCell)：运行期 tiling 函数；
//   .TilingParse<ThnnFusedGruCellCompileInfo>(TilingPrepareForThnnFusedGruCell)：
//     编译期准备函数 + CompileInfo 载体（coreNum/ubSize 平台常数中转）。
// 无值依赖输入 → 不加 .TilingInputsDataDependency（§9.5 N/A）。
// ---------------------------------------------------------------------------
IMPL_OP_OPTILING(ThnnFusedGruCell)
    .Tiling(TilingFuncThnnFusedGruCell)
    .TilingParse<ThnnFusedGruCellCompileInfo>(TilingPrepareForThnnFusedGruCell);

} // namespace optiling
