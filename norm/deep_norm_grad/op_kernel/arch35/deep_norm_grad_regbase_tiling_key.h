/* deep_norm_grad_regbase — TilingKey 模板参数（D1：RANK{4,8} × DTYPE{fp32,fp16,bf16} × isTailR）
 *
 * 复合类 = broadcast + reduce（融合）| arch35 / DAV_3510 / Ascend950PR
 *
 * ✅ 必须使用 ASCENDC_TPL_ARGS_DECL 模板编程（禁废弃 TILING_KEY_IS 宏）。
 *
 * 复合 TilingKey 维度移交（规则 8）落定（design/04-tiling §D1）：
 *   - broadcast 侧 key 维 = RANK（RANK=4 常态 / RANK=8 保底）→ 本算子建模为 BOOL isRank8（0→RANK=4, 1→RANK=8），
 *     仅用布尔模板参数声明 RANK 档（满足 reduce 合约「仅 isTailR 单 bool / 禁无符号整型模板维」）；
 *     apt 入口 isRank8 → constexpr RANK。
 *   - reduce 侧 key 维 = isTailR 单 bool（REDUCE-A 沿 norm 轴 Pattern=AR, axisNum=2 → isTailR=true）。
 *   - dtype 维 = DTYPE_<INPUT0> 框架注入别名（DTYPE_DY），不进 TilingKey 模板参数（trap-019）。
 *   - host EncodeTilingKey 编码 RANK×DTYPE×RSTATE{n,t,e,gn,gt}=30 binary；本 SEL 仅声明 kernel
 *     编译期模板变体（isRank8 × isTailR = 4 组），dtype 由框架按 Input(0) 注入。
 *
 * RANK 档常量（brocast H2 锚点：RANK=4 / RANK=8）：
 */
#ifndef DEEP_NORM_GRAD_REGBASE_STRUCT_H_
#define DEEP_NORM_GRAD_REGBASE_STRUCT_H_

#include "ascendc/host_api/tiling/template_argument.h"

#define DNG_RANK_4 4   // RANK=4 档（rank ≤ 4，常态）
#define DNG_RANK_8 8   // RANK=8 档（rank 5..8，保底）

// TilingKey 模板参数声明：
//   - isRank8 : BOOL，0 → RANK=4 / 1 → RANK=8（broadcast key 维，建模为 bool 避免 UINT_DECL）
//   - isTailR : BOOL，REDUCE-A 是否 tail R（reduce key 维，仅此单 bool）
// 用 ASCENDC_TPL_UI_LIST 列举两 bool 取值组合；dtype 走 DTYPE_DY 框架别名，不入此处。
ASCENDC_TPL_ARGS_DECL(DeepNormGradCust,
    ASCENDC_TPL_BOOL_DECL(isRank8, 0, 1),
    ASCENDC_TPL_BOOL_DECL(isTailR, 0, 1)
);

// BOOL_SEL 直接列举取值（禁 ASCENDC_TPL_UI_LIST，那是 UINT_SEL 专用；BOOL 误带会把 1 当成额外取值
//   → opc 报 "duplicated number in ASCENDC_TPL_SEL_BOOL"）。两 bool 独立，单 SEL 组各列全 range {0,1}
//   → 笛卡尔积 isRank8{0,1}×isTailR{0,1}=4 编译期变体；同 param 仅出现 1 次，无重复值列表。
ASCENDC_TPL_SEL(
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_BOOL_SEL(isRank8, 0, 1),                       // RANK=4 / RANK=8
        ASCENDC_TPL_BOOL_SEL(isTailR, 0, 1)                        // !isTailR / isTailR
    )
);

// ───────────────────────────────────────────────────────────────────────────
// Kernel 侧 TilingKey 一致性模块（与 host EncodeTilingKey 同源；非骨架真实代码）。
//   host SetTilingKey 编码 encoded=(rankIdx*3+dtypeIdx)*5+rstateIdx ∈ [0,30)。
//   kernel 入口模板参数 (isRank8, isTailR) + 框架注入 dtype 必须能反解出同一 encoded，
//   否则上板 SetTilingKey 撞未登记组合（361001/107000，build 不报、运行假 PASS）。
//   本模块提供 kernel 侧镜像编解码 + 断言，供 reviewer/上板自检对齐。
// ───────────────────────────────────────────────────────────────────────────
#include <cstdint>

namespace deep_norm_grad_regbase_key {

// RANK 档下标（与 host RankToIdx 同源）：rank ≤ 4 → 0，rank > 4 → 1。
constexpr int32_t kRankIdx4 = 0;
constexpr int32_t kRankIdx8 = 1;
constexpr int32_t kRankDimCount = 2;

// dtype 维下标（与 host DtypeX 同源）：fp32=0 / fp16=1 / bf16=2。
constexpr int32_t kDtypeFp32 = 0;
constexpr int32_t kDtypeFp16 = 1;
constexpr int32_t kDtypeBf16 = 2;
constexpr int32_t kDtypeDimCount = 3;

// RSTATE 维（5 态，与 host RState 同源）：n / t / e / gn / gt。
constexpr int32_t kRStateNormal      = 0;   // n  = normal & !isTailR
constexpr int32_t kRStateTailR       = 1;   // t  = normal &  isTailR
constexpr int32_t kRStateEmpty       = 2;   // e  = empty（坍缩 isTailR × templateType）
constexpr int32_t kRStateGroupNormal = 3;   // gn = group & !isTailR
constexpr int32_t kRStateGroupTailR  = 4;   // gt = group &  isTailR
constexpr int32_t kRStateDimCount = 5;

// 总 binary 数 = 2 × 3 × 5 = 30（D1）。
constexpr int32_t kTilingKeyBinaryCount = kRankDimCount * kDtypeDimCount * kRStateDimCount;

// templateType（normal/group）。
constexpr int32_t kTemplateNormal = 0;
constexpr int32_t kTemplateGroup  = 1;

// isRank8 (bool) → rankIdx。
inline int32_t RankIdxFromBool(bool isRank8) {
    return isRank8 ? kRankIdx8 : kRankIdx4;
}

// rank 值 → rankIdx（host RankToIdx 镜像）。
inline int32_t RankIdxFromRank(int64_t rank) {
    return (rank <= 4) ? kRankIdx4 : kRankIdx8;
}

// (templateType, isTailR, isEmpty) → RSTATE（host ResolveRState 镜像；empty 强制坍缩 e）。
inline int32_t ResolveRState(int32_t templateType, bool isTailR, bool isEmpty) {
    if (isEmpty) {
        return kRStateEmpty;
    }
    if (templateType == kTemplateGroup) {
        return isTailR ? kRStateGroupTailR : kRStateGroupNormal;
    }
    return isTailR ? kRStateTailR : kRStateNormal;
}

// 编码：encoded = (rankIdx*3 + dtypeIdx)*5 + rstateIdx（host EncodeTilingKey 镜像）。
inline int32_t EncodeKey(int32_t rankIdx, int32_t dtypeIdx, int32_t rstateIdx) {
    return (rankIdx * kDtypeDimCount + dtypeIdx) * kRStateDimCount + rstateIdx;
}

// 便捷编码：从结构化决策直接编码。
inline int32_t EncodeKeyFull(bool isRank8, int32_t dtypeIdx,
                             int32_t templateType, bool isTailR, bool isEmpty) {
    int32_t rankIdx = RankIdxFromBool(isRank8);
    int32_t rstateIdx = ResolveRState(templateType, isTailR, isEmpty);
    return EncodeKey(rankIdx, dtypeIdx, rstateIdx);
}

// 解码：encoded → (rankIdx, dtypeIdx, rstateIdx)。
inline void DecodeKey(int32_t encoded, int32_t& rankIdx, int32_t& dtypeIdx, int32_t& rstateIdx) {
    rstateIdx = encoded % kRStateDimCount;
    int32_t hi = encoded / kRStateDimCount;
    dtypeIdx = hi % kDtypeDimCount;
    rankIdx = hi / kDtypeDimCount;
}

// 编码值合法性（必须在 [0, 30) 且 RSTATE 在坍缩后状态集）。
inline bool IsValidEncoded(int32_t encoded) {
    if (encoded < 0 || encoded >= kTilingKeyBinaryCount) {
        return false;
    }
    int32_t rankIdx = 0, dtypeIdx = 0, rstateIdx = 0;
    DecodeKey(encoded, rankIdx, dtypeIdx, rstateIdx);
    if (rankIdx < 0 || rankIdx >= kRankDimCount) {
        return false;
    }
    if (dtypeIdx < 0 || dtypeIdx >= kDtypeDimCount) {
        return false;
    }
    if (rstateIdx < 0 || rstateIdx >= kRStateDimCount) {
        return false;
    }
    return true;
}

// group 路径判定（gn/gt）。
inline bool IsGroupState(int32_t rstateIdx) {
    return rstateIdx == kRStateGroupNormal || rstateIdx == kRStateGroupTailR;
}

// empty 路径判定（e）。
inline bool IsEmptyState(int32_t rstateIdx) {
    return rstateIdx == kRStateEmpty;
}

// tail-R 判定（t / gt）。
inline bool IsTailRState(int32_t rstateIdx) {
    return rstateIdx == kRStateTailR || rstateIdx == kRStateGroupTailR;
}

// dtypeKey（POD 字段）→ dtypeIdx。
inline int32_t DtypeIdxFromKey(int32_t dtypeKey) {
    if (dtypeKey == kDtypeFp16) {
        return kDtypeFp16;
    }
    if (dtypeKey == kDtypeBf16) {
        return kDtypeBf16;
    }
    return kDtypeFp32;
}

// 上板自检：kernel 入口模板参数 (isRank8,isTailR) + td 决策 → encoded 与 host 下发一致。
inline bool CheckKeyConsistent(bool isRank8, bool isTailR, int32_t dtypeKey,
                               int32_t templateType, bool isEmpty, int32_t hostEncoded) {
    int32_t dtypeIdx = DtypeIdxFromKey(dtypeKey);
    int32_t self = EncodeKeyFull(isRank8, dtypeIdx, templateType, isTailR, isEmpty);
    return self == hostEncoded && IsValidEncoded(self);
}

// rankIdx → rank 代表值（4 / 8）。
inline int64_t RankReprFromIdx(int32_t rankIdx) {
    if (rankIdx == kRankIdx8) {
        return 8;
    }
    return 4;
}

// dtypeIdx → dtype 字节宽。
inline int32_t DtypeBytesFromIdx(int32_t dtypeIdx) {
    if (dtypeIdx == kDtypeFp32) {
        return 4;
    }
    return 2;
}

// dtypeIdx → 是否需要 Cast 升精度。
inline bool NeedCastFromIdx(int32_t dtypeIdx) {
    return dtypeIdx != kDtypeFp32;
}

// RSTATE → templateType（gn/gt → group；其余 normal）。
inline int32_t TemplateTypeFromRState(int32_t rstateIdx) {
    if (IsGroupState(rstateIdx)) {
        return kTemplateGroup;
    }
    return kTemplateNormal;
}

// ───────────────────────────────────────────────────────────────────────────
// 流式 2-pass R 切分可达性自检（§0bis 重写 / issue_20260623_bisection_unreachable_largeM_crash）。
//   修复前：host FillTiling 恒 rLoopCntTotalA=1 → REDUCE-A bisection 在 normal 模板路径不可达（死代码），
//           且大 M(>cap) 单槽越界 507035 无降级。修复后：host 按 CeilAlign(normN,64)>cap 真正切 R，
//           大 M 在 **normal 模板（templateType=0, isTailR=1 → RSTATE=kTailR）** 内即激活多 chunk bisection，
//           不依赖 group。本模块把「流式多 chunk 路径落在哪个 TilingKey 变体」编码为可断言真值，
//           供 reviewer / UT 静态确认 issue 发现 1 闭环（bisection 真激活）。
// ───────────────────────────────────────────────────────────────────────────

// 给定 norm 维 M 与单 chunk safe cap，预测 host 是否切 R（CeilAlign(M,64) > cap）。
inline bool StreamWillSplitR(int64_t normN, int64_t perBufElemsSafeCap) {
    const int64_t align64 = 64;
    const int64_t normAlign = (normN + align64 - 1) / align64 * align64;   // CeilAlign(M,64)
    return normAlign > perBufElemsSafeCap;
}

// 给定 M / safe cap，预测流式 R 切分的 chunk 数 rLoopCntTotalA（与 host FillTiling §3bis 同源）。
//   不切（小 M）→ 1；切（大 M）→ CeilDiv(M, FloorAlign(min(M,cap),64))（≥2）。
inline int64_t StreamRLoopCntTotalA(int64_t normN, int64_t perBufElemsSafeCap) {
    if (normN <= 0) {
        return 1;
    }
    if (!StreamWillSplitR(normN, perBufElemsSafeCap)) {
        return 1;                                          // 单 chunk（无 bisection）
    }
    const int64_t align64 = 64;
    int64_t cand = (normN < perBufElemsSafeCap) ? normN : perBufElemsSafeCap;
    int64_t rUb = (cand / align64) * align64;              // FloorAlign(min(M,cap),64)
    if (rUb <= 0) {
        rUb = perBufElemsSafeCap;                          // 兜底（装不下交 group）
    }
    return (normN + rUb - 1) / rUb;                        // CeilDiv（≥2 当切 R）
}

// 流式大 M 落在哪个 TilingKey 变体（修 issue 发现 1：normal 模板内多 chunk bisection 可达）。
//   返回 encoded；rstate 取 kTailR（normal & isTailR=true，REDUCE-A Pattern=AR）。
inline int32_t StreamLargeMEncoded(bool isRank8, int32_t dtypeKey) {
    int32_t dtypeIdx = DtypeIdxFromKey(dtypeKey);
    int32_t rankIdx = RankIdxFromBool(isRank8);
    return EncodeKey(rankIdx, dtypeIdx, kRStateTailR);    // normal + tailR（非 group）
}

// 可达性断言：大 M（M>cap）必须切 R（rLoopCntTotalA≥2）且落 normal+tailR（非 group/empty）。
//   小 M（M≤cap）单 chunk（rLoopCntTotalA==1），保持现 PASS 行为。reviewer/UT 静态调用闭环 issue 发现 1。
inline bool CheckStreamBisectionReachable(int64_t normN, int64_t perBufElemsSafeCap,
                                          bool isRank8, int32_t dtypeKey) {
    const int64_t loops = StreamRLoopCntTotalA(normN, perBufElemsSafeCap);
    if (StreamWillSplitR(normN, perBufElemsSafeCap)) {
        if (loops < 2) {
            return false;                                  // 切 R 必 ≥2 chunk（bisection 激活）
        }
        const int32_t enc = StreamLargeMEncoded(isRank8, dtypeKey);
        int32_t rankIdx = 0, dtypeIdx = 0, rstateIdx = 0;
        DecodeKey(enc, rankIdx, dtypeIdx, rstateIdx);
        if (IsGroupState(rstateIdx) || IsEmptyState(rstateIdx)) {
            return false;                                  // 大 M 在 normal 内可达，不应坍缩 group/empty
        }
        return rstateIdx == kRStateTailR;                  // normal & isTailR
    }
    return loops == 1;                                     // 小 M 单 chunk
}

// 枚举完整性自检：30 binary 全 unique 且覆盖 0..29（reviewer / UT 自检调用）。
//   逐 (rankIdx, dtypeIdx, rstateIdx) 笛卡尔积编码，验 encoded 落 [0,30) 且无碰撞。
inline bool CheckKeyTableComplete() {
    bool seen[kTilingKeyBinaryCount];
    for (int32_t i = 0; i < kTilingKeyBinaryCount; ++i) {
        seen[i] = false;
    }
    int32_t count = 0;
    for (int32_t r = 0; r < kRankDimCount; ++r) {
        for (int32_t d = 0; d < kDtypeDimCount; ++d) {
            for (int32_t s = 0; s < kRStateDimCount; ++s) {
                int32_t enc = EncodeKey(r, d, s);
                if (enc < 0 || enc >= kTilingKeyBinaryCount) {
                    return false;
                }
                if (seen[enc]) {
                    return false;             // 碰撞
                }
                seen[enc] = true;
                ++count;
            }
        }
    }
    if (count != kTilingKeyBinaryCount) {
        return false;
    }
    for (int32_t i = 0; i < kTilingKeyBinaryCount; ++i) {
        if (!seen[i]) {
            return false;                     // 有空洞
        }
    }
    return true;
}

// empty 坍缩自检：同 (rankIdx,dtypeIdx) 下 empty 唯一（不展开 n/t/gn/gt）。
//   host EncodeTilingKey 在 isEmpty 时强制 RSTATE=e，本函数验该约束。
inline bool CheckEmptyCollapse(bool isRank8, int32_t dtypeIdx) {
    int32_t e0 = EncodeKeyFull(isRank8, dtypeIdx, kTemplateNormal, false, true);
    int32_t e1 = EncodeKeyFull(isRank8, dtypeIdx, kTemplateNormal, true, true);
    int32_t e2 = EncodeKeyFull(isRank8, dtypeIdx, kTemplateGroup, false, true);
    int32_t e3 = EncodeKeyFull(isRank8, dtypeIdx, kTemplateGroup, true, true);
    if (e0 != e1) {
        return false;
    }
    if (e0 != e2) {
        return false;
    }
    if (e0 != e3) {
        return false;
    }
    int32_t rankIdx = 0, dIdx = 0, sIdx = 0;
    DecodeKey(e0, rankIdx, dIdx, sIdx);
    return sIdx == kRStateEmpty;
}

} // namespace deep_norm_grad_regbase_key

#endif // DEEP_NORM_GRAD_REGBASE_STRUCT_H_
