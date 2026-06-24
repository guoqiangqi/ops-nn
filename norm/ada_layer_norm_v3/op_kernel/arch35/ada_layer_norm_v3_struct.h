/* ada_layer_norm_v3_struct.h — TilingKey 模板参数声明（Phase 5 developer 产物）
 *
 * 复合算子 ada_layer_norm_v3（OP_TYPE=AdaLayerNormV3）｜ class=broadcast+reduce（reduce-first）
 * 平台：Ascend 950PR / arch35（DAV_3510）。
 *
 * ── TilingKey 复合维（与 design/04-tiling.md D1 / tiling/ada_layer_norm_v3_tiling.h §7 一致）──
 *   编译期 TPL_BOOL 三维（RSTATE 复合 5 态的承载）：
 *     - templateType   : 0=normal（只切 A）/ 1=group（A×R 2D 分核 + Phase2 二次 reduce）
 *     - isEmptyTensor  : 0=非空 / 1=空 tensor（坍缩 isTailR 单态）
 *     - isTailR        : 末轴是否 R（本算子 Pattern=AR 恒 1；normal-n/group-n 的 isTailR=0 仅 TPL_SEL
 *                        编译期完整维度保留 D-015，host 选 key 永落 isTailR=1）
 *   dtype 维 : 走框架注入别名 DTYPE_X（OpDef Input(0) 名 = x → DTYPE_X），fp32/fp16/bf16 三份实例。
 *   RANK 维  : C++ 模板 kRank（TilingData template<int64_t kRank> 分档 <4>/<8>，apt.cpp 入口实例化）。
 *
 *   BINARY = RANK(2) × DTYPE(3) × RSTATE(5) = 30（design/04-tiling.md BINARY:30 自洽）。
 *   RSTATE 5 态：normal-n / normal-t / empty-e / group-n / group-t（templateType 是 TPL_BOOL 维，
 *   group 产独立 binary；empty 坍缩 isTailR）。
 *
 *   ⚠ 禁用 UINT schema 维（reduce 合约 RED.H2：reduce 侧 TilingKey schema 仅 isTailR 等 bool 维；
 *     RANK/dtype 不进 TPL schema，分别走 C++ 模板 kRank 与框架 DTYPE_X 注入）。
 *   ⚠ 禁用 TILING_KEY_IS 宏（必须 ASCENDC_TPL_ARGS_DECL/SEL 模板编程 + if constexpr 编译期分发）。
 */
#ifndef ADA_LAYER_NORM_CUST_STRUCT_H_
#define ADA_LAYER_NORM_CUST_STRUCT_H_

#include <cstdint>
#include "ascendc/host_api/tiling/template_argument.h"

ASCENDC_TPL_ARGS_DECL(
    AdaLayerNormV3,
    ASCENDC_TPL_BOOL_DECL(templateType, 0, 1),    // 0=normal/empty, 1=group
    ASCENDC_TPL_BOOL_DECL(isEmptyTensor, 0, 1),   // 0=非空, 1=空 tensor
    ASCENDC_TPL_BOOL_DECL(isTailR, 0, 1)          // 末轴是否 R（AR=1 / RA=0）
);

ASCENDC_TPL_SEL(
    // normal 模板：两种 tail 类型（normal-n / normal-t）。dtype × RANK 由 DTYPE_X / kRank 维相乘。
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_BOOL_SEL(templateType, 0),
        ASCENDC_TPL_BOOL_SEL(isEmptyTensor, 0),
        ASCENDC_TPL_BOOL_SEL(isTailR, 0, 1)       // RANK=4 + RANK=8 两档由 kRank 模板分档承载
    ),
    // 空 tensor 模板：isTailR 固定 0（kernel 不读，empty-e 坍缩单态）
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_BOOL_SEL(templateType, 0),
        ASCENDC_TPL_BOOL_SEL(isEmptyTensor, 1),
        ASCENDC_TPL_BOOL_SEL(isTailR, 0)
    ),
    // group 模板：isEmptyTensor 固定 0（group 与 empty 互斥），group-n / group-t
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_BOOL_SEL(templateType, 1),
        ASCENDC_TPL_BOOL_SEL(isEmptyTensor, 0),
        ASCENDC_TPL_BOOL_SEL(isTailR, 0, 1)
    )
);

/* ──────────────────────────────────────────────────────────────────────────
 * TilingKey 编码/解码（host/kernel 同源；与 design/04-tiling.md D1 30-key 表 + tiling/ §7 EncodeTilingKey 一致）。
 *   encoded = rankIdx*15 + dtypeIdx*5 + rstate（rankIdx∈{0,1}, dtypeIdx∈{0,1,2}, rstate∈{0..4}）。
 *   BINARY = RANK(2) × DTYPE(3) × RSTATE(5) = 30。
 * ────────────────────────────────────────────────────────────────────────── */
namespace ada_tiling_key {

constexpr int32_t kNumRank   = 2;   // RANK 档：4 / 8
constexpr int32_t kNumDtype  = 3;   // fp32 / fp16 / bf16
constexpr int32_t kNumRState = 5;   // normal-n / normal-t / empty-e / group-n / group-t
constexpr int32_t kBinary    = kNumRank * kNumDtype * kNumRState;   // = 30

// rankKey(4/8) → rankIdx(0/1)。
constexpr int32_t RankIdx(int32_t rankKey)
{
    return (rankKey == 4) ? 0 : 1;
}

// rankIdx(0/1) → rankKey(4/8)。
constexpr int32_t RankKeyOf(int32_t rankIdx)
{
    return (rankIdx == 0) ? 4 : 8;
}

// 复合 key 编码（与 tiling/ada_layer_norm_v3_tiling.h::EncodeTilingKey 公式一致，host/kernel 同源）。
constexpr int32_t EncodeKey(int32_t rankKey, int32_t dtypeIdx, int32_t rstate)
{
    return RankIdx(rankKey) * (kNumDtype * kNumRState) + dtypeIdx * kNumRState + rstate;
}

// 解码：encoded → (rankIdx, dtypeIdx, rstate)。
constexpr int32_t DecodeRankIdx(int32_t encoded)
{
    return encoded / (kNumDtype * kNumRState);
}
constexpr int32_t DecodeDtypeIdx(int32_t encoded)
{
    return (encoded / kNumRState) % kNumDtype;
}
constexpr int32_t DecodeRState(int32_t encoded)
{
    return encoded % kNumRState;
}

// RSTATE 三 bool 分解：rstate → (templateType, isEmptyTensor, isTailR)。
constexpr bool RStateTemplateType(int32_t rstate)
{
    return rstate >= 3;          // group-n(3) / group-t(4) → templateType=1
}
constexpr bool RStateIsEmpty(int32_t rstate)
{
    return rstate == 2;          // empty-e(2)
}
constexpr bool RStateIsTailR(int32_t rstate)
{
    return (rstate == 1) || (rstate == 4);   // normal-t(1) / group-t(4)
}

// 三 bool 合成 → rstate（empty 优先；group 次之；normal 兜底）。
constexpr int32_t MakeRState(bool templateType, bool isEmptyTensor, bool isTailR)
{
    return isEmptyTensor ? 2 : (templateType ? (isTailR ? 4 : 3) : (isTailR ? 1 : 0));
}

// ── 静态自洽校验（D1 30-key 枚举：encoded 0~29 全 unique；边界 key 正确）──
static_assert(kBinary == 30, "BINARY 必须为 30（design/04-tiling.md D1）");
static_assert(EncodeKey(4, 0, 1) == 1, "k1: RANK4 fp32 normal-t → encoded 1");
static_assert(EncodeKey(4, 1, 1) == 6, "k6: RANK4 fp16 normal-t → encoded 6");
static_assert(EncodeKey(4, 2, 4) == 14, "k14: RANK4 bf16 group-t → encoded 14");
static_assert(EncodeKey(8, 0, 0) == 15, "k15: RANK8 fp32 normal-n → encoded 15");
static_assert(EncodeKey(8, 2, 4) == 29, "k29: RANK8 bf16 group-t → encoded 29");
static_assert(DecodeRankIdx(29) == 1 && DecodeDtypeIdx(29) == 2 && DecodeRState(29) == 4,
              "encoded 29 解码 = (RANK8, bf16, group-t)");
static_assert(RankKeyOf(RankIdx(4)) == 4 && RankKeyOf(RankIdx(8)) == 8, "rankKey 往返一致");
static_assert(MakeRState(false, false, true) == 1, "normal-t = 1");
static_assert(MakeRState(false, true, false) == 2, "empty-e = 2");
static_assert(MakeRState(true, false, false) == 3, "group-n = 3");
static_assert(MakeRState(true, false, true) == 4, "group-t = 4");
static_assert(RStateTemplateType(4) && !RStateTemplateType(1), "group/normal templateType 分解");
static_assert(RStateIsEmpty(2) && !RStateIsEmpty(1), "empty 分解");
static_assert(RStateIsTailR(1) && RStateIsTailR(4) && !RStateIsTailR(0), "isTailR 分解");

/* ──────────────────────────────────────────────────────────────────────────
 * D1 30-key 完整枚举表（constexpr 数据，与 design/04-tiling.md D1 表逐行一致）。
 *   每行 {rankKey, dtypeIdx, rstate, encoded}；编译期校验 encoded 0~29 全 unique。
 *   rstate: 0=normal-n / 1=normal-t / 2=empty-e / 3=group-n / 4=group-t。
 * ────────────────────────────────────────────────────────────────────────── */
struct AdaKeyEntry {
    int32_t rankKey;
    int32_t dtypeIdx;
    int32_t rstate;
    int32_t encoded;
};

constexpr AdaKeyEntry kKeyTable[30] = {
    {4, 0, 0,  0}, {4, 0, 1,  1}, {4, 0, 2,  2}, {4, 0, 3,  3}, {4, 0, 4,  4},   // RANK4 fp32
    {4, 1, 0,  5}, {4, 1, 1,  6}, {4, 1, 2,  7}, {4, 1, 3,  8}, {4, 1, 4,  9},   // RANK4 fp16
    {4, 2, 0, 10}, {4, 2, 1, 11}, {4, 2, 2, 12}, {4, 2, 3, 13}, {4, 2, 4, 14},   // RANK4 bf16
    {8, 0, 0, 15}, {8, 0, 1, 16}, {8, 0, 2, 17}, {8, 0, 3, 18}, {8, 0, 4, 19},   // RANK8 fp32
    {8, 1, 0, 20}, {8, 1, 1, 21}, {8, 1, 2, 22}, {8, 1, 3, 23}, {8, 1, 4, 24},   // RANK8 fp16
    {8, 2, 0, 25}, {8, 2, 1, 26}, {8, 2, 2, 27}, {8, 2, 3, 28}, {8, 2, 4, 29},   // RANK8 bf16
};

// 编译期校验：每行 encoded == EncodeKey(rankKey, dtypeIdx, rstate)，且 encoded == 行下标。
constexpr bool KeyTableConsistent()
{
    for (int32_t i = 0; i < 30; ++i) {
        const AdaKeyEntry& e = kKeyTable[i];
        if (e.encoded != i) {
            return false;
        }
        if (e.encoded != EncodeKey(e.rankKey, e.dtypeIdx, e.rstate)) {
            return false;
        }
        if (e.rankKey != 4 && e.rankKey != 8) {
            return false;
        }
        if (e.dtypeIdx < 0 || e.dtypeIdx >= kNumDtype) {
            return false;
        }
        if (e.rstate < 0 || e.rstate >= kNumRState) {
            return false;
        }
    }
    return true;
}
static_assert(KeyTableConsistent(), "D1 30-key 表与 EncodeKey 公式不自洽（encoded 须 0~29 unique 且与公式一致）");

// 本算子可达 key 子集：Pattern=AR 恒 isTailR=true → host 选 key 永落 normal-t(1) / empty-e(2) / group-t(4)。
//   normal-n(0)/group-n(3) 不可达但 TPL_SEL 编译期完整保留（D-015 范式模板完整维度）。
constexpr bool RStateReachable(int32_t rstate)
{
    return (rstate == 1) || (rstate == 2) || (rstate == 4);
}
static_assert(RStateReachable(1) && RStateReachable(2) && RStateReachable(4),
              "normal-t / empty-e / group-t 必须可达（Pattern=AR 主路径）");
static_assert(!RStateReachable(0) && !RStateReachable(3),
              "normal-n / group-n 不可达（isTailR=0 奇数轴 RA，本算子 Pattern=AR 不命中）");

// 可达 key 子集（host 实际下发的 18 个：RANK2 × DTYPE3 × {normal-t, empty-e, group-t}3）。
//   其余 12 个（normal-n / group-n × RANK2 × DTYPE3）是 TPL_SEL 编译期保留 binary，host 不下发。
constexpr int32_t kNumReachableRState = 3;   // normal-t / empty-e / group-t
constexpr int32_t kNumReachableKey = kNumRank * kNumDtype * kNumReachableRState;   // = 18
static_assert(kNumReachableKey == 18, "可达 key 数 = 18（Pattern=AR 主路径 3 RSTATE × RANK2 × DTYPE3）");

// 可达 rstate 列表（编译期遍历用）。
constexpr int32_t kReachableRStates[kNumReachableRState] = {1, 2, 4};   // normal-t / empty-e / group-t

// 统计可达 key 总数（遍历全 30-key 表，计 RStateReachable 命中数）。
constexpr int32_t CountReachableKeys()
{
    int32_t cnt = 0;
    for (int32_t i = 0; i < 30; ++i) {
        if (RStateReachable(kKeyTable[i].rstate)) {
            ++cnt;
        }
    }
    return cnt;
}
static_assert(CountReachableKeys() == 18, "全 30-key 表中可达 key 应为 18");

// 校验可达 rstate 列表与 RStateReachable 一致。
constexpr bool ReachableListConsistent()
{
    for (int32_t i = 0; i < kNumReachableRState; ++i) {
        if (!RStateReachable(kReachableRStates[i])) {
            return false;
        }
    }
    // 反向：不在列表的 rstate 必不可达。
    for (int32_t rs = 0; rs < kNumRState; ++rs) {
        bool inList = false;
        for (int32_t j = 0; j < kNumReachableRState; ++j) {
            if (kReachableRStates[j] == rs) {
                inList = true;
            }
        }
        if (inList != RStateReachable(rs)) {
            return false;
        }
    }
    return true;
}
static_assert(ReachableListConsistent(), "可达 rstate 列表与 RStateReachable 谓词不自洽");

// dtype 索引 → 是否需要升精度 Cast（fp32 直通；fp16/bf16 路径 A 升 fp32）。
constexpr bool DtypeNeedsCast(int32_t dtypeIdx)
{
    return dtypeIdx != 0;   // 0=fp32 直通；1=fp16 / 2=bf16 升 fp32
}
static_assert(!DtypeNeedsCast(0) && DtypeNeedsCast(1) && DtypeNeedsCast(2),
              "fp32 直通 / fp16,bf16 升 fp32（路径 A）");

// dtype 索引 → 物理槽数（fp32=6 / fp16,bf16=7，+1 cast temp；design/02-physical 分档锚点）。
constexpr int32_t DtypePhysSlots(int32_t dtypeIdx)
{
    return DtypeNeedsCast(dtypeIdx) ? 7 : 6;
}
static_assert(DtypePhysSlots(0) == 6, "fp32 physical_slots = 6");
static_assert(DtypePhysSlots(1) == 7 && DtypePhysSlots(2) == 7, "fp16/bf16 physical_slots = 7（+cast temp）");

}  // namespace ada_tiling_key

#endif  // ADA_LAYER_NORM_CUST_STRUCT_H_
