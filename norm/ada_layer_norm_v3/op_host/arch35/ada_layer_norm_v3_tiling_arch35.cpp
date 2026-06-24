/* ada_layer_norm_v3_tiling_arch35.cpp — op_host arch35 Tiling 主线（Phase 6 框架对接）
 *
 * 复合算子 ada_layer_norm_v3（OP_TYPE=AdaLayerNormV3）｜ class=broadcast+reduce（reduce-first）
 * 平台：Ascend 950PR / arch35（DAV_3510），多核（AIV）。手写 arch35，禁 ATVOSS/DAG。
 *
 * ⚠ 三件套头文件角色（Phase5→6 衔接清单）：
 *   - "../../op_kernel/arch35/ada_layer_norm_v3_tiling_struct.h"：TilingData POD **唯一真值源**
 *       （::AdaLayerNormV3TilingData<kRank>，host 填值 / kernel GET_TILING_DATA_WITH_STRUCT 反序列化同一布局）。
 *   - "../../tiling/ada_layer_norm_v3_tiling.h"：tiling 自由函数实现源（ComputeTiling + 4 步归一化 +
 *       3-step UB split + PrecomputeInputStrides + EncodeTilingKey），op_host #include 复用，禁双份。
 *   两 struct 同名不同命名空间（kernel POD 在全局 :: ；tiling.h 计算 struct 在 ada_layer_norm_v3_tiling::），
 *   ComputeTiling 写入 namespaced 计算 struct，本文件再逐字段镜像进全局 kernel POD（含 kernel-only 字段补齐）。
 *
 * ⚠ 5R 移交的 2 项阻塞 host 约束（本文件落地）：
 *   [阻塞1] PrecomputeInputStrides 实装：把副输入广播 stride 落入 td->input_strides（kernel CopyInBrcSub 取偏移）。
 *   [阻塞2] 单 tile 不跨 B：aUbFactor 收缩为 S 的因子（chunk 不跨 batch 边界），并下发 per-B 定位信息
 *           （x 每 batch 元素步距 S·H 与 scale/shift 每 batch 步距 H 落 input_strides[*][0]），
 *           供 kernel 从 outerGmOff 解出 bIdx·H 偏移（修正 CopyInBrcSub 各调用点 off）。
 */
#include "register/op_def_registry.h"
#include "register/op_impl_registry.h"
#include "op_common/op_host/util/platform_util.h"
#include "op_common/log/log.h"

#include "ascendc/host_api/tiling/template_argument.h"
#include "../../op_kernel/arch35/ada_layer_norm_v3_struct.h"        // ASCENDC_TPL_ARGS_DECL/SEL（3 bool 维）
#include "../../op_kernel/arch35/ada_layer_norm_v3_tiling_struct.h"  // ::AdaLayerNormV3TilingData<kRank> 真值 POD
#include "../../tiling/ada_layer_norm_v3_tiling.h"                   // 自由函数实现源

#include <cstring>
#include <cstdint>

namespace optiling {

namespace alnc = ada_layer_norm_v3_tiling;

// RANK 模板档：apt.cpp 入口恒以 kRank=8 实例化 + GET_TILING_DATA_WITH_STRUCT(AdaTilingData8,...)，
//   故 host 序列化 ::AdaLayerNormV3TilingData<8>（覆盖 rank≤8 上界；<4> 为 TPL 编译期保留档，不下发）。
constexpr int64_t kHostRank = 8;

// per_buf_elems 安全口径（BRC.H16 / trap-021）：floor 到 64 倍数，作 VF 256B 块读对齐上界。
constexpr int64_t kVfOneRepeatElems = 64;

/* ──────────────────────────────────────────────────────────────────────────
 * GetPlatformInfo：取 ubSize / coreNum（GetCoreNumAiv 实测，禁硬编码）。
 * ────────────────────────────────────────────────────────────────────────── */
static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t* ubSize, int64_t* coreNum)
{
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    *coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(*coreNum == 0, OP_LOGE(context, "coreNum is 0"), return ge::GRAPH_FAILED);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, *ubSize);
    OP_CHECK_IF(*ubSize == 0, OP_LOGE(context, "ubSize is 0"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

/* ──────────────────────────────────────────────────────────────────────────
 * BuildAxisFromX：把主输入 x 的存储 shape [d0,d1,...,d_{n-1}] 转为 reduce 轴序
 *   axisShape[]/axisType[]（末轴 H 标 'R'，其余标 'A'），N=rank(x)。
 *   同时回算 B/S/H：H = 末轴；S = 倒数第二轴（rank≥2 必有，scale/shift [B,1,H] 在 S 维广播）；
 *   B = ∏(前缀 0..n-3 轴)（rank==2 时 B=1）。
 * ────────────────────────────────────────────────────────────────────────── */
static void BuildAxisFromX(const gert::Shape& xs, int64_t axisShape[], char axisType[], int* N,
                           int64_t* B, int64_t* S, int64_t* H)
{
    const int n = static_cast<int>(xs.GetDimNum());
    *N = n;
    for (int i = 0; i < n; ++i) {
        axisShape[i] = xs.GetDim(i);
        axisType[i] = (i == n - 1) ? 'R' : 'A';   // 末轴 H = 归约轴，其余 A
    }
    *H = (n >= 1) ? xs.GetDim(n - 1) : 1;
    *S = (n >= 2) ? xs.GetDim(n - 2) : 1;
    int64_t b = 1;
    for (int i = 0; i + 2 < n; ++i) {              // 前缀 0..n-3 折叠为 B
        b *= xs.GetDim(i);
    }
    *B = b;
}

/* ──────────────────────────────────────────────────────────────────────────
 * AdaLayerNormV3TilingFunc：框架 Tiling 入口。
 * ────────────────────────────────────────────────────────────────────────── */
static ge::graphStatus AdaLayerNormV3TilingFunc(gert::TilingContext* context)
{
    // ── 1. 平台信息 ──
    uint64_t ubSize = 0;
    int64_t coreNum = 0;
    OP_CHECK_IF(GetPlatformInfo(context, &ubSize, &coreNum) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetPlatformInfo error"), return ge::GRAPH_FAILED);

    // ── 2. shape / attr / dtype ──
    auto xStorage = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xStorage);
    const gert::Shape& xShape = xStorage->GetStorageShape();

    auto xDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xDesc);
    const ge::DataType xDtype = xDesc->GetDataType();
    alnc::DType dt;
    switch (xDtype) {
        case ge::DT_FLOAT:   dt = alnc::DType::FP32; break;
        case ge::DT_FLOAT16: dt = alnc::DType::FP16; break;
        case ge::DT_BF16:    dt = alnc::DType::BF16; break;
        default:
            OP_LOGE(context, "unsupported dtype %d (need fp32/fp16/bf16)", static_cast<int>(xDtype));
            return ge::GRAPH_FAILED;
    }

    // epsilon attr。
    float eps = 1e-5f;
    const auto* attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const float* epsPtr = attrs->GetAttrPointer<float>(0);
        if (epsPtr != nullptr) {
            eps = *epsPtr;
        }
    }

    // weight/bias 是否存在（OPTIONAL input 缺省时 GetInputShape 返回 nullptr）。
    const bool hasWeight = (context->GetOptionalInputShape(1) != nullptr);
    const bool hasBias = (context->GetOptionalInputShape(2) != nullptr);

    // ── 轴序 + B/S/H ──
    int64_t axisShape[alnc::kMaxAxis];
    char    axisType[alnc::kMaxAxis];
    int N = 0;
    int64_t Bdim = 1, Sdim = 1, Hdim = 1;
    BuildAxisFromX(xShape, axisShape, axisType, &N, &Bdim, &Sdim, &Hdim);

    const float invH = (Hdim > 0) ? (1.0f / static_cast<float>(Hdim)) : 0.0f;

    // ── 3. 自由函数算 tiling（写 namespaced 计算 struct）──
    alnc::AdaLayerNormV3TilingData<kHostRank> calc{};
    int rc = alnc::ComputeTiling<kHostRank>(axisShape, axisType, N, dt, coreNum, invH, eps,
                                            hasWeight, hasBias, /*rankKey=*/8, &calc);
    OP_CHECK_IF(rc != 0, OP_LOGE(context, "ComputeTiling failed rc=%d", rc), return ge::GRAPH_FAILED);

    const bool isEmpty = (calc.rState == static_cast<int32_t>(alnc::RState::EMPTY_E));

    // ── 4. [阻塞2] 单 tile 不跨 B：收缩 aUbFactor 为 S 的因子（chunk 不跨 batch）──
    //   归一化后 A=∏(B·S) 融成单一外轴；每 chunk 覆盖 [i·aUb,(i+1)·aUb) 个 A 行。
    //   每 batch 含 S 个 A 行（A 行 = (b,s) 对）。chunk 不跨 B ⟺ aUbFactor 整除 S 且 ≤ S。
    //   scale/shift [B,1,H] 随 B 变化，单 chunk 内同 B → 一次 NDDMA 载 H 段全 chunk 复用（kernel off=bIdx·H）。
    if (!isEmpty && Bdim > 1 && Sdim >= 1) {
        int64_t aUb = calc.aUbFactor;
        if (aUb > Sdim) {
            aUb = Sdim;                              // 不超过单 batch 的 S 行
        }
        if (aUb < 1) {
            aUb = 1;
        }
        while (aUb > 1 && (Sdim % aUb) != 0) {       // 收缩到 S 的因子（界 ≤ S 次，host 可接受）
            --aUb;
        }
        if (aUb != calc.aUbFactor) {
            // aUbFactor 变更 → 同步 align / 多核派生量 / chunk 计数 / bisection（rUb 不变，仅 A 维重算）。
            calc.aUbFactor = aUb;
            calc.aUbFactorAlign = aUb;               // A 维 element 计，align 基数 1（无亚 element 对齐）
            // A fused 线性分核总迭代重算。
            int64_t aSplitChunkCnt = alnc::CeilDiv(calc.aTotal, aUb);
            calc.aLoopCntTotal = aSplitChunkCnt;
            // group/normal 各自重算多核均衡（保持原模板路由不变）。
            if (calc.templateType == static_cast<int32_t>(alnc::TemplateType::GROUP)) {
                int64_t total2d = aSplitChunkCnt * calc.rGroupCnt;
                int64_t bd = (coreNum < total2d) ? coreNum : total2d;
                if (bd < 1) bd = 1;
                alnc::CoreBalance cb = alnc::ComputeCoreBalance(aSplitChunkCnt, bd);
                calc.blockDim = bd;
                calc.aSmallCoreLoopCnt = cb.aSmallCoreLoopCnt;
                calc.aBigCoreCnt = cb.aBigCoreCnt;
                calc.aBigCoreLoopCnt = cb.aBigCoreLoopCnt;
            } else {
                alnc::CoreBalance cb = alnc::ComputeCoreBalance(aSplitChunkCnt, coreNum);
                calc.blockDim = cb.blockDim;
                calc.aSmallCoreLoopCnt = cb.aSmallCoreLoopCnt;
                calc.aBigCoreCnt = cb.aBigCoreCnt;
                calc.aBigCoreLoopCnt = cb.aBigCoreLoopCnt;
            }
        }
    }

    // ── 5. 取框架 tiling 缓冲（== kernel ::AdaLayerNormV3TilingData<8>，NONE_TILING 容量同源）──
    auto* td = context->GetTilingData<::AdaLayerNormV3TilingData<kHostRank>>();
    OP_CHECK_NULL_WITH_CONTEXT(context, td);
    OP_CHECK_IF(memset_s(td, sizeof(*td), 0, sizeof(*td)) != EOK,
                OP_LOGE(context, "memset tiling data error"), return ge::GRAPH_FAILED);

    // ── 6. 逐字段镜像 calc → kernel POD（重叠字段）──
    td->blockDim = calc.blockDim;
    td->aLoopCntTotal = calc.aLoopCntTotal;
    td->aSmallCoreLoopCnt = calc.aSmallCoreLoopCnt;
    td->aBigCoreCnt = static_cast<int32_t>(calc.aBigCoreCnt);
    td->aBigCoreLoopCnt = calc.aBigCoreLoopCnt;
    td->usedCoreNum = static_cast<int32_t>(calc.blockDim);
    td->aUbFactor = calc.aUbFactor;
    td->aUbFactorAlign = calc.aUbFactorAlign;
    td->rUbFactor = calc.rUbFactor;
    td->rUbFactorAlign = calc.rUbFactorAlign;
    td->innerAProd = calc.innerAProd;
    td->innerAProdAlign = calc.innerAProdAlign;
    td->innerRProd = calc.innerRProd;
    td->innerRProdAlign = calc.innerRProdAlign;
    td->rLoopCntTotal = calc.rLoopCntTotal;
    td->bisectionPos = calc.bisectionPos;
    td->bisectionTail = calc.bisectionTail;
    td->cacheCount = calc.cacheCount;
    td->rGroupCnt = calc.rGroupCnt;
    td->rGroupLoopCnt = calc.rGroupLoopCnt;
    td->invH = calc.invH;
    td->eps = calc.eps;
    td->aTotal = calc.aTotal;
    td->rTotal = calc.rTotal;
    td->hasWeight = calc.hasWeight;
    td->hasBias = calc.hasBias;
    td->templateType = calc.templateType;
    td->rState = calc.rState;
    td->dtypeKey = calc.dtypeKey;
    td->rankKey = calc.rankKey;

    // ── 7. kernel-only 字段补齐 ──
    // 7.1 归一化后 pattern（kernel 主循环用 axisShape_/axisStride_）。本算子归一化后恒 Pattern=AR：
    //     axisShape = [aTotal(A), rTotal(R=H)]；axisStride = [H, 1]（A 行跨 H，R 连续）。
    //     aSplitAxisIdx=0（唯一 A 外轴）、rSplitAxisIdx=1（R 轴）。
    for (int i = 0; i < MAX_PATTERN_RANK; ++i) {
        td->axisShape[i] = 1;
        td->axisStride[i] = 0;
    }
    if (isEmpty) {
        td->axisNum = 0;
        td->aSplitAxisIdx = 0;
        td->rSplitAxisIdx = 1;
        td->aSplitChunkCnt = 0;
    } else {
        td->axisNum = 2;
        td->axisShape[0] = calc.aTotal;     // A
        td->axisShape[1] = calc.rTotal;     // R = H
        td->axisStride[0] = calc.rTotal;    // A 行步距 = H
        td->axisStride[1] = 1;              // R 连续
        td->aSplitAxisIdx = 0;
        td->rSplitAxisIdx = 1;
        td->aSplitChunkCnt = (calc.aUbFactor > 0) ? alnc::CeilDiv(calc.aTotal, calc.aUbFactor) : 0;
    }

    // 7.2 UB buffer 字节预算（design/03-budget §1：per_buf_elems × sizeof(fp32)，按当前 tile 取足量）。
    //     kernel: preInElems_ = preReduceUbSize/sizeof(D_T)；tmpSlotElems_ = tmpBufUbSize/4（半内再分 sumX/sumSq 各半）。
    //     单 tile 元素数 tileElems = aUbFactorAlign × innerAProdAlign × rUbFactorAlign × innerRProdAlign。
    //     约束（kernel 取址不越界）：
    //       preReduceUbSize ≥ tileElems × sizeof(D_T)         （preInBuf 单 ping 持 D_T 原始 x）
    //       tmpBufUbSize    ≥ 2 × tileElems × sizeof(float)    （tmpBuf 单半 = sumX 半 + sumSq 半）
    //       postReduceUbSize≥ max(4H, laneN) × sizeof(float)   （outBuf/subBuf 持 4 副输入×H fp32；stat 持 laneN×2）
    //   ⚠ trap-FIX(7c 507035 UB-OOB / PopStackBuffer)：原实现把每个 buffer **兜底到 perBufElems
    //     (19792 fp32=79168B)**，6~7 个 buffer 求和远超 UB 净额(237568B)；InitBuffer 占满 UB 后
    //     ReduceSum 的 PopStackBuffer(取 InitBuffer 末尾→TMP_UB_OFFSET 的余量作内部 scratch) 拿到
    //     ~0/负余量 → 内部归约写越界(341)。修法：buffer 按**实际 tile**字节量(+对齐+小幅 headroom)分配，
    //     perBufElems 仅作单 buffer **上界**(切分阶段已用)，绝不作下界兜底；并显式校验总额 ≤ 净额，
    //     给 ReduceSum PopStackBuffer 预留 scratch 余量。
    {
        const int64_t dtBytes = alnc::DtypeBytes(dt);
        const int64_t castMul = (dt == alnc::DType::FP32) ? 0 : 1;
        auto alignUp32 = [](int64_t b) { return (b + 31) / 32 * 32; };

        const int64_t kStackHeadroom = 8192;   // ReduceSum AR PopStackBuffer 内部 scratch 余量
        // UB 预算上界：ubUsed + headroom ≤ kNetBytes + cacheBuf。
        const int64_t kUbCeil = static_cast<int64_t>(alnc::kNetBytes) + alnc::kCacheBufUbSize - kStackHeadroom;

        // ── 归约 tile 预算自适应（大 H：reduce 单 tile 过大致 tmp/preIn 超额时收缩 tile）──
        //   ⚠ 不改归约算法：归约相位本就沿 rUbFactor R-分段流式 + aUbFactor A-分 chunk 多核迭代。
        //   此处仅按 UB 预算收缩 tile 尺寸（aUb 先收，仍不够再收 rUb 并同源重算 bisection），
        //   使「最小 hSlice=64 的仿射 + 归约固定占用」≤ kUbCeil。tile 越小 → R/A chunk 越多，
        //   归约 rLoopCntTotal/bisection/多核派生量按 tiling.h 同公式重算（host/kernel 同源 trap-018）。
        //   小 H（reduce tile 本就小）下此循环不触发，calc 保持 ComputeTiling/§4 原值（bit 一致）。
        if (!isEmpty) {
            auto reduceFloorUb = [&](int64_t aUbA, int64_t rUbA) -> int64_t {
                const int64_t tile = aUbA * calc.innerAProdAlign * rUbA * calc.innerRProdAlign;
                const int64_t laneN = aUbA * calc.innerAProdAlign;
                const int64_t tmp = alignUp32(2 * tile * static_cast<int64_t>(sizeof(float)));
                const int64_t pre = alignUp32((tile > 64 ? tile : 64) * dtBytes);   // hSlice=64 floor
                int64_t postElems = 5 * 64;   // hSlice=64 → 5×64
                if (postElems < 2 * laneN) postElems = 2 * laneN;
                const int64_t post = alignUp32(postElems * static_cast<int64_t>(sizeof(float)));
                return pre * 2 + post * 3 + tmp * 2 + alnc::kCacheBufUbSize + castMul * pre;
            };
            // Step A：收缩 aUb（A tile，不动 R/bisection）。aUb≥1，逐步减半 + 末段逐 1。
            while (calc.aUbFactor > 1 &&
                   reduceFloorUb(calc.aUbFactorAlign, calc.rUbFactorAlign) > kUbCeil) {
                int64_t na = calc.aUbFactor / 2;
                if (na < 1) na = 1;
                calc.aUbFactor = na;
                calc.aUbFactorAlign = na;
            }
            // Step B：仍超额则收缩 rUb（64 对齐，≥64）并同源重算 bisection / R chunk 数。
            bool rChanged = false;
            while (reduceFloorUb(calc.aUbFactorAlign, calc.rUbFactorAlign) > kUbCeil &&
                   calc.rUbFactor > 64) {
                int64_t nr = (calc.rUbFactor / 2) / 64 * 64;   // 减半并 64 对齐
                if (nr < 64) nr = 64;
                if (nr >= calc.rUbFactor) { nr = calc.rUbFactor - 64; }
                if (nr < 64) nr = 64;
                calc.rUbFactor = nr;
                calc.rUbFactorAlign = nr;   // 已 64 对齐
                rChanged = true;
            }
            if (rChanged) {
                // R chunk 数变更 → rLoopCntTotal / bisection 同 tiling.h 公式重算（同源）。
                calc.rLoopCntTotal = alnc::CeilDiv(calc.rTotal, calc.rUbFactor);
                calc.bisectionPos = alnc::FindNearestPower2(calc.rLoopCntTotal);
                calc.bisectionTail = calc.rLoopCntTotal - calc.bisectionPos;
                calc.cacheCount = alnc::CalLog2(calc.bisectionPos) + 1;
            }
            // tile（aUb/rUb）变更 → A chunk 计数 + 多核派生量重算（保持 normal/group 路由不变）。
            int64_t aSplitChunkCnt = alnc::CeilDiv(calc.aTotal, calc.aUbFactor);
            calc.aLoopCntTotal = aSplitChunkCnt;
            // ── group → normal 降级（reduce-cap 已让 tile 装下 normal R-流式路径）──
            //   group 模板（跨核 R 二次归约 + workspace + SyncAll + Phase2）结构未上板验证；reduce-cap
            //   收缩 rUb 后，normal 的 DoOneAChunk bisection R-流式（rLoopCntTotal=9）即可处理大 H，且是
            //   全 PASS case 共用的成熟路径。故大 H 一律走 **normal + H 分段**（与本任务 spec 一致：
            //   group40000「应能走 normal+H分段」）。group 字段清空，templateType/rState 改 normal。
            calc.templateType = static_cast<int32_t>(alnc::TemplateType::NORMAL);
            calc.rState = static_cast<int32_t>(alnc::RState::NORMAL_T);  // 本算子 Pattern=AR 恒 normal-t
            calc.rGroupCnt = 1;
            calc.rGroupLoopCnt = 0;
            calc.workspaceSize = 0;
            {
                alnc::CoreBalance cb = alnc::ComputeCoreBalance(aSplitChunkCnt, coreNum);
                calc.blockDim = cb.blockDim;
                calc.aSmallCoreLoopCnt = cb.aSmallCoreLoopCnt;
                calc.aBigCoreCnt = cb.aBigCoreCnt;
                calc.aBigCoreLoopCnt = cb.aBigCoreLoopCnt;
            }
            // 重镜像受影响的多核 / bisection / tile 字段进 kernel POD（§6 已镜像，需覆盖更新值）。
            td->aUbFactor = calc.aUbFactor;
            td->aUbFactorAlign = calc.aUbFactorAlign;
            td->rUbFactor = calc.rUbFactor;
            td->rUbFactorAlign = calc.rUbFactorAlign;
            td->rLoopCntTotal = calc.rLoopCntTotal;
            td->bisectionPos = calc.bisectionPos;
            td->bisectionTail = calc.bisectionTail;
            td->cacheCount = calc.cacheCount;
            td->aLoopCntTotal = calc.aLoopCntTotal;
            // ⚠ aSplitChunkCnt 在 §7.1 已按 §4 的 aUb 落值；reduce-cap 收缩 aUb 后须同步覆盖，
            //   否则 kernel Process() 的 unravel(aLoopIdx % aSplitChunkCnt) 错位 → 跨 chunk GM 偏移乱、
            //   部分 chunk(如 b1 行)读写错地址 / 输出为 0。本算子 outerAProd=1 → aSplitChunkCnt==aLoopCntTotal。
            td->aSplitChunkCnt = calc.aLoopCntTotal;
            td->blockDim = calc.blockDim;
            td->usedCoreNum = static_cast<int32_t>(calc.blockDim);
            td->aSmallCoreLoopCnt = calc.aSmallCoreLoopCnt;
            td->aBigCoreCnt = static_cast<int32_t>(calc.aBigCoreCnt);
            td->aBigCoreLoopCnt = calc.aBigCoreLoopCnt;
            td->rGroupCnt = calc.rGroupCnt;
            td->rGroupLoopCnt = calc.rGroupLoopCnt;
            td->workspaceSize = calc.workspaceSize;
            // group→normal 降级后，templateType/rState 同步（§10 TilingKey 读 calc，§6 已镜像 td 需覆盖）。
            td->templateType = calc.templateType;
            td->rState = calc.rState;
        }

        const int64_t tileElems = (isEmpty ? 1 :
            calc.aUbFactorAlign * calc.innerAProdAlign * calc.rUbFactorAlign * calc.innerRProdAlign);
        const int64_t laneN = (isEmpty ? 1 : calc.aUbFactorAlign * calc.innerAProdAlign);

        // tmpBuf：单半 = 2 子平面(sumX/sumSq) × tileElems fp32。InitBuffer ×2(主/尾 slot) 在 kernel 端。
        //   归约相位 R 沿 rUbFactor 分段流式，tmpBuf/cacheBuf 由（可能收缩后的）tile 定，**不参与 hSlice 预算**。
        int64_t tmpHalfElems = 2 * tileElems;
        td->tmpBufUbSize = alignUp32(tmpHalfElems * static_cast<int64_t>(sizeof(float)));
        td->cacheBufUbSize = alnc::kCacheBufUbSize;                        // 16384 固定隔离

        // ── 仿射相位 H 分段 hSlice 求解（data-driven，不新增 binary）──
        //   仿射相位 buffer 按 hSlice 定尺寸：preIn 段持 hSlice 个 D_T（CopyInFullX 单行），
        //   subBuf = 5×hSlicePad fp32（4 副输入槽 + 1 raw scratch，256B 块对齐 StoreAlign 不溢邻槽），
        //   outBuf 持 hSlice 个 D_T，stat 持 2×laneN fp32。归约相位 preIn 仍需 ≥ tileElems。
        //   hSlice 取「使 ubUsed(hSlice) ≤ kUbCeil 的最大 64 对齐值」，上界 = H；小 H 时 hSlice=H（分段数 1）。
        const int64_t fixedReduce = td->tmpBufUbSize * 2 + td->cacheBufUbSize;  // 归约相位固定占用
        auto ubUsedForHSlice = [&](int64_t hSlice) -> int64_t {
            const int64_t hSlicePad = (hSlice + 63) / 64 * 64;
            // preInBuf 单 ping = max(归约 tileElems, 仿射 hSlice 一行) 个 D_T。
            const int64_t preElems = (tileElems > hSlice) ? tileElems : hSlice;
            const int64_t pre = alignUp32(preElems * dtBytes);
            // postReduce：subBuf 5×hSlicePad fp32 / outBuf hSlice fp32 / stat 2×laneN fp32 取 max。
            int64_t postElems = 5 * hSlicePad;
            if (postElems < 2 * laneN) postElems = 2 * laneN;
            if (postElems < hSlice) postElems = hSlice;
            const int64_t post = alignUp32(postElems * static_cast<int64_t>(sizeof(float)));
            // kernel InitBuffer 倍数：preIn×2 + post×3(out/stat/sub) + tmp×2 + cache×1 (+ cast×1 仅 b16)。
            return pre * 2 + post * 3 + fixedReduce + castMul * pre;
        };

        int64_t hSlice;
        if (isEmpty) {
            hSlice = (Hdim > 0) ? Hdim : 64;
        } else {
            // 从 64 对齐上界 min(H, ceil(H/64)*64) 起逐 64 下调到预算成立；下界 64。
            int64_t hTop = (Hdim < 64) ? Hdim : ((Hdim + 63) / 64 * 64);
            if (hTop > Hdim) hTop = Hdim;   // 上界不超过真实 H（CopyInFullX 单行不越读 GM）
            // 闭式起点：扣除归约固定 + 2×laneN/出入对齐后，按 (2+castMul)·dtBytes(pre) + 3·5·4(post) 估算。
            //   per_hSlice_bytes ≈ (2+castMul)·dtBytes + 3·5·4 = (2+castMul)·dtBytes + 60。
            const int64_t perHSliceBytes = (2 + castMul) * dtBytes + 60;
            int64_t budgetForH = kUbCeil - fixedReduce - alignUp32(2 * laneN * 4) * 3;
            if (budgetForH < 64) budgetForH = 64;
            int64_t hStart = (perHSliceBytes > 0) ? (budgetForH / perHSliceBytes) : hTop;
            hStart = hStart / 64 * 64;
            if (hStart > hTop) hStart = hTop;
            if (hStart < 64) hStart = (hTop < 64 ? hTop : 64);
            hSlice = hStart;
            // 精确收敛（保守再下调）：逐 64 下调直到 ubUsed ≤ ceil，下界 64。
            while (hSlice > 64 && ubUsedForHSlice(hSlice) > kUbCeil) {
                hSlice -= 64;
            }
            // 若 64 都装不下（极端 tileElems 大），仍以 64 为底（与原归约预算同量级，几乎不可达）。
            if (hSlice < 1) hSlice = (hTop < 64 ? hTop : 64);
            // 若已选 hStart 仍有余量且 < hTop，逐 64 上调贴近上界（最大化段长，减少分段数）。
            while (hSlice + 64 <= hTop && ubUsedForHSlice(hSlice + 64) <= kUbCeil) {
                hSlice += 64;
            }
        }
        // 落 hSlice 终值 buffer 尺寸。
        const int64_t hSlicePadFinal = (hSlice + 63) / 64 * 64;
        const int64_t preElemsFinal = (tileElems > hSlice) ? tileElems : hSlice;
        td->preReduceUbSize = alignUp32(preElemsFinal * dtBytes);
        int64_t postElemsFinal = 5 * hSlicePadFinal;
        if (postElemsFinal < 2 * laneN) postElemsFinal = 2 * laneN;
        if (postElemsFinal < hSlice) postElemsFinal = hSlice;
        td->postReduceUbSize = alignUp32(postElemsFinal * static_cast<int64_t>(sizeof(float)));

        td->affineSliceLen = hSlice;
        td->affineSliceCnt = (hSlice > 0) ? ((calc.rTotal + hSlice - 1) / hSlice) : 1;
        if (td->affineSliceCnt < 1) td->affineSliceCnt = 1;

        const int64_t ubUsed = td->preReduceUbSize * 2 + td->tmpBufUbSize * 2 +
                               td->postReduceUbSize * 3 + td->cacheBufUbSize +
                               castMul * td->preReduceUbSize;
        OP_LOGI(context, "[ada_tiling] ub_used=%ld ceil=%ld headroom=%ld (preIn=%ld tmp=%ld post=%ld hSlice=%ld cnt=%ld)",
                ubUsed, kUbCeil, kUbCeil - ubUsed,
                td->preReduceUbSize, td->tmpBufUbSize, td->postReduceUbSize,
                td->affineSliceLen, td->affineSliceCnt);
        OP_CHECK_IF(ubUsed > kUbCeil,
                    OP_LOGE(context, "UB over-budget: used=%ld > ceil=%ld (hSlice=%ld)", ubUsed, kUbCeil, hSlice),
                    return ge::GRAPH_FAILED);
    }

    // 7.3 [阻塞1] PrecomputeInputStrides + [阻塞2] per-B 定位信息。
    //     input_strides[i][k] 语义见 tiling_struct.h AdaSubInputIdx / 01-semantics §0.3：
    //       本算子归一化后 pattern=AR（2 轴），但 kernel CopyInBrcSub 跨 B 定位需 per-batch 步距；
    //       约定复用 input_strides[*][0] 承载「每 batch 元素步距」（kernel 从 outerGmOff 解 bIdx）：
    //         input_strides[X][0]     = S·H  （x 每 batch 元素步距，= outerGmOff 单位换 bIdx 的除数）
    //         input_strides[SCALE][0] = H    （scale 每 batch 步距，bIdx·H 偏移）
    //         input_strides[SHIFT][0] = H    （shift 每 batch 步距）
    //         input_strides[WEIGHT/BIAS][0] = 0（[H] 全 B,S 前缀广播，跨 B 不变）
    //     input_strides[*][1]=H 轴步距=1（满载轴，副输入最内 H 连续）；其余轴随 PrecomputeInputStrides。
    //     单 tile 不跨 B 已由 §4 保证 → kernel 一次载 bIdx 的 H 段供整 chunk 复用。
    {
        // 先用通用 PrecomputeInputStrides 按 [B,S,H] 三轴算各副输入广播 stride（落 [*][0..2]）。
        const int rank3 = 3;
        const int64_t broShape[3] = {Bdim, Sdim, Hdim};
        // 逐副输入按其逻辑 shape 算 broadcast stride（广播轴=0）。
        // weight/bias [1,1,H]：B,S 广播。
        {
            const int64_t subShape[3] = {1, 1, Hdim};
            int64_t s3[3] = {0, 0, 0};
            alnc::PrecomputeInputStrides(subShape, broShape, rank3, s3);
            for (int k = 0; k < 3; ++k) {
                td->input_strides[static_cast<int>(AdaSubInputIdx::WEIGHT)][k] = s3[k];
                td->input_strides[static_cast<int>(AdaSubInputIdx::BIAS)][k] = s3[k];
                td->input_shapes[static_cast<int>(AdaSubInputIdx::WEIGHT)][k] = subShape[k];
                td->input_shapes[static_cast<int>(AdaSubInputIdx::BIAS)][k] = subShape[k];
            }
        }
        // scale/shift [B,1,H]：S 广播、B 非广播。
        {
            const int64_t subShape[3] = {Bdim, 1, Hdim};
            int64_t s3[3] = {0, 0, 0};
            alnc::PrecomputeInputStrides(subShape, broShape, rank3, s3);
            for (int k = 0; k < 3; ++k) {
                td->input_strides[static_cast<int>(AdaSubInputIdx::SCALE)][k] = s3[k];
                td->input_strides[static_cast<int>(AdaSubInputIdx::SHIFT)][k] = s3[k];
                td->input_shapes[static_cast<int>(AdaSubInputIdx::SCALE)][k] = subShape[k];
                td->input_shapes[static_cast<int>(AdaSubInputIdx::SHIFT)][k] = subShape[k];
            }
        }
        // x：满载 [B,S,H]，B 轴步距 = S·H（per-batch 元素步距，kernel 解 bIdx 用）。
        {
            const int64_t subShape[3] = {Bdim, Sdim, Hdim};
            int64_t s3[3] = {0, 0, 0};
            alnc::PrecomputeInputStrides(subShape, broShape, rank3, s3);
            for (int k = 0; k < 3; ++k) {
                td->input_strides[static_cast<int>(AdaSubInputIdx::X)][k] = s3[k];
                td->input_shapes[static_cast<int>(AdaSubInputIdx::X)][k] = subShape[k];
            }
            // 显式锚定 per-batch 步距（PrecomputeInputStrides 对 [B,S,H] 满载已得 [S·H, H, 1]，
            //   此处冗余确证 input_strides[X][0]=S·H / [SCALE][0]=[SHIFT][0]=H，kernel 解 bIdx·H 用）。
            td->input_strides[static_cast<int>(AdaSubInputIdx::X)][0] = Sdim * Hdim;
            td->input_strides[static_cast<int>(AdaSubInputIdx::SCALE)][0] = Hdim;   // scale per-batch = H
            td->input_strides[static_cast<int>(AdaSubInputIdx::SHIFT)][0] = Hdim;   // shift per-batch = H
            td->input_strides[static_cast<int>(AdaSubInputIdx::WEIGHT)][0] = 0;     // weight 跨 B 不变
            td->input_strides[static_cast<int>(AdaSubInputIdx::BIAS)][0] = 0;       // bias 跨 B 不变
        }
    }

    // ── 8. workspace（normal: 仅 lib；group: rGroupCnt×aTotal×4 + lib，trap-020/026）──
    uint64_t libWs = 0;
    {
        // GetLibApiWorkSpaceSize 不可达时退化为 0（独立工程；normal 路径 lib ws 不参与跨核同步）。
        // 注：calc.workspaceSize 已含 group 增量（rGroupCnt×aTotal×4），normal=0。
        libWs = calc.workspaceSize;
    }
    td->workspaceSize = libWs;
    size_t* wsSizes = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, wsSizes);
    wsSizes[0] = static_cast<size_t>(libWs);

    // ── 9. SetBlockDim ──
    context->SetBlockDim(static_cast<uint32_t>(calc.blockDim < 1 ? 1 : calc.blockDim));

    // ── 10. SetTilingKey（3 bool 维：templateType / isEmptyTensor / isTailR；dtype 走 DTYPE_X 框架注入）──
    const uint32_t templateType = static_cast<uint32_t>(
        calc.templateType == static_cast<int32_t>(alnc::TemplateType::GROUP) ? 1U : 0U);
    const uint32_t isEmptyTensor = static_cast<uint32_t>(isEmpty ? 1U : 0U);
    // isTailR：本算子 Pattern=AR 恒 1；empty 态 isTailR 坍缩（kernel 不读，取 0 走 empty 分支）。
    const uint32_t isTailRv = static_cast<uint32_t>(isEmpty ? 0U : 1U);
    ASCENDC_TPL_SEL_PARAM(context, templateType, isEmptyTensor, isTailRv);

    // ── 11. 详尽 OP_LOGI（线上故障定位最小集 + TilingData 关键字段）──
    OP_LOGI(context, "[ada_tiling] dtype=%d B=%ld S=%ld H=%ld aTotal=%ld rTotal=%ld empty=%d",
            static_cast<int>(xDtype), Bdim, Sdim, Hdim, calc.aTotal, calc.rTotal, static_cast<int>(isEmpty));
    OP_LOGI(context, "[ada_tiling] split: aSplitAxisIdx=%d rSplitAxisIdx=%d aUbFactor=%ld aUbFactorAlign=%ld "
            "rUbFactor=%ld rUbFactorAlign=%ld aSplitChunkCnt=%ld",
            td->aSplitAxisIdx, td->rSplitAxisIdx, calc.aUbFactor, calc.aUbFactorAlign,
            calc.rUbFactor, calc.rUbFactorAlign, td->aSplitChunkCnt);
    OP_LOGI(context, "[ada_tiling] multicore: blockDim=%ld aLoopCntTotal=%ld tiles_small=%ld bigCores=%d bigLoop=%ld",
            calc.blockDim, calc.aLoopCntTotal, calc.aSmallCoreLoopCnt,
            static_cast<int>(calc.aBigCoreCnt), calc.aBigCoreLoopCnt);
    OP_LOGI(context, "[ada_tiling] bisection: rLoopCntTotal=%ld bisectionPos=%ld bisectionTail=%ld cacheCount=%ld",
            calc.rLoopCntTotal, calc.bisectionPos, calc.bisectionTail, calc.cacheCount);
    OP_LOGI(context, "[ada_tiling] template: templateType=%d rState=%d rGroupCnt=%ld rGroupLoopCnt=%ld ws=%lu",
            calc.templateType, calc.rState, calc.rGroupCnt, calc.rGroupLoopCnt,
            static_cast<unsigned long>(libWs));
    OP_LOGI(context, "[ada_tiling] ubsizes: preReduce=%ld postReduce=%ld tmpBuf=%ld cacheBuf=%ld "
            "hasWeight=%ld hasBias=%ld",
            td->preReduceUbSize, td->postReduceUbSize, td->tmpBufUbSize, td->cacheBufUbSize,
            td->hasWeight, td->hasBias);
    OP_LOGI(context, "[ada_tiling] strides: x.B=%ld scale.B=%ld shift.B=%ld weight.B=%ld bias.B=%ld "
            "(single-tile-no-cross-B: aUb=%ld | S=%ld)",
            td->input_strides[static_cast<int>(AdaSubInputIdx::X)][0],
            td->input_strides[static_cast<int>(AdaSubInputIdx::SCALE)][0],
            td->input_strides[static_cast<int>(AdaSubInputIdx::SHIFT)][0],
            td->input_strides[static_cast<int>(AdaSubInputIdx::WEIGHT)][0],
            td->input_strides[static_cast<int>(AdaSubInputIdx::BIAS)][0],
            calc.aUbFactor, Sdim);

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForAdaLayerNormV3([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct AdaLayerNormV3CompileInfo {};   // 入图场景依赖（必须定义）

IMPL_OP_OPTILING(AdaLayerNormV3)
    .Tiling(AdaLayerNormV3TilingFunc)
    .TilingParse<AdaLayerNormV3CompileInfo>(TilingParseForAdaLayerNormV3);

}  // namespace optiling
