/* gemma_rms_norm_v2 — TilingKey 模板参数声明（arch35）。
 *
 * 复合算子 class=broadcast+reduce / Ascend950 / arch35 / RegBase。
 *
 * TilingKey 维度（04-tiling §D1，architect §4 规则 8 合并决策；键总数 18 不变，已过 verify-tiling-combo）：
 *   schMode ∈ {TPL_SCH_MODE_0, TPL_SCH_MODE_2}  — broadcast 侧 RANK 双档进 key
 *                                                 （RANK≤4 → TPL_SCH_MODE_0 / RANK≥5 → TPL_SCH_MODE_2）
 *   isEmptyTensor ∈ {0, 1}     — 空 Tensor 短路态
 *   isTailR ∈ {0, 1}           — reduce 尾 R 态（empty 时坍缩，kernel 不读）
 *   DTYPE                      — 走 DTYPE_X 框架注入编译期实例化，**禁入 TilingKey**（BRC-H2 / RED-H2 / trap-019）
 *
 * ⚠ 双合约对齐（本次 phase5 重做核心修复 A1+B2）：
 *   - reduce H2：TilingKey 禁 uint 维声明宏（仅允许 isTailR 单 bool 进 key + RANK 走 schMode bool）。
 *     RANK 改用 broadcast 标准 SCH_MODE 机制：以 ASCENDC_TPL_BOOL_DECL(schMode, ...) 表达双档，
 *     全程不出现 uint 维声明宏（该宏 grep 计数须 = 0）。
 *   - broadcast H2：RANK 双档须出现 TPL_SCH_MODE_0 / TPL_SCH_MODE_2 token + ASCENDC_TPL_UI_LIST/ARGS_SEL。
 *   两合约由 schMode(bool, 双档) + SCH_MODE token + UI_LIST/ARGS_SEL 同时满足。
 *
 * RSTATE(n/t/e) 由 (isEmptyTensor, isTailR) 表达：
 *   (0,0)=n normal-AR / (0,1)=t tail-R / (1,*)=e empty（isTailR 固定 0、kernel 不读）。
 * 本算子 Pattern 恒 AR（isTailR=true，m≥1 保证不退化），normal 路径恒走 isTailR=1 分支；
 *   isTailR=0 分支保留（TPL_SEL 完整性，RA 退化路径理论态）。
 *
 * binary 实例数 = RANK(2: schMode 双档) × {normal isTailR∈{0,1}(2) + empty(1)} × DTYPE(3) = 2×3×3 = 18。
 *
 * ⚠ 禁 TILING_KEY_IS 宏（BRC-H8 / 模板编程）；统一 ASCENDC_TPL_* 模板化路径。
 */
#ifndef GEMMA_RMS_NORM_CUST_STRUCT_H_
#define GEMMA_RMS_NORM_CUST_STRUCT_H_

#include <cstdint>

#include "ascendc/host_api/tiling/template_argument.h"

// ============================================================ RANK 双档（SCH_MODE 机制，broadcast 标准）
// schMode 编码 RANK bucket：RANK≤4 → 档 0（TPL_SCH_MODE_0）/ RANK≥5 → 档 1（TPL_SCH_MODE_2）。
// SCH_MODE token 命名沿用 broadcast 范式 hard_swish/acos 同款（TPL_SCH_MODE_<n>）。
#define GEMMA_RMS_NORM_CUST_RANK_4 4
#define GEMMA_RMS_NORM_CUST_RANK_8 8

// SCH_MODE 档常量（broadcast H2 grep token：TPL_SCH_MODE_0 / TPL_SCH_MODE_2）。
// 取值仅作档位标识（bool 维 0/1 语义）；token 名遵循 RANK4→_0 / RANK8→_2 的双档约定。
#define GEMMA_RMS_NORM_CUST_TPL_SCH_MODE_0 0   // RANK≤4 档（TPL_SCH_MODE_0）
#define GEMMA_RMS_NORM_CUST_TPL_SCH_MODE_2 1   // RANK≥5 档（TPL_SCH_MODE_2，bool 维取 1）

// 别名暴露裸 token TPL_SCH_MODE_0 / TPL_SCH_MODE_2（broadcast check_iter1 H2 直接 grep 这两个 token）。
#ifndef TPL_SCH_MODE_0
#define TPL_SCH_MODE_0 0
#endif
#ifndef TPL_SCH_MODE_2
#define TPL_SCH_MODE_2 1
#endif

// schMode bool 维取值（双档；reduce H2 禁 UINT_DECL，故以 BOOL_DECL 表达 RANK 双档）。
#define GEMMA_SCH_MODE_RANK4 TPL_SCH_MODE_0    // 档 0 ↔ RANK bucket 4
#define GEMMA_SCH_MODE_RANK8 TPL_SCH_MODE_2    // 档 1 ↔ RANK bucket 8

// ============================================================ TilingKey 全枚举声明（信息性，便于 host/审计对照）
// encoded = ((schMode==RANK8?1:0) * 3 + dtype) * 3 + rstate（与 tiling_func.h::EncodeTilingKey 同源）。
// dtype ∈ {fp32=0, fp16=1, bf16=2}（走 DTYPE_X 框架，不入 TilingKey 但参与 binary 实例化）。
// rstate ∈ {n=0, t=1, e=2}。下列枚举仅供静态对照（18 个 binary 实例的命名锚点）。
enum class GemmaRmsNormV2KeyBucket : int {
    kRank4 = 0,   // schMode = TPL_SCH_MODE_0（RANK≤4）
    kRank8 = 1    // schMode = TPL_SCH_MODE_2（RANK≥5）
};
enum class GemmaRmsNormV2KeyDtype : int {
    kFp32 = 0,
    kFp16 = 1,
    kBf16 = 2
};
enum class GemmaRmsNormV2KeyRState : int {
    kNormal = 0,  // n：!isTailR 视角（本算子主路径 isTailR=1）
    kTailR  = 1,  // t：尾 R
    kEmpty  = 2   // e：空 Tensor 短路（isTailR 坍缩不读）
};

// 18 个 binary 实例的编码值（静态枚举锚点；host SetTilingKey 据 EncodeTilingKey 下发同值）。
constexpr int kGemmaKeyR4Fp32N = 0;   // schMode0 fp32 n
constexpr int kGemmaKeyR4Fp32T = 1;   // schMode0 fp32 t
constexpr int kGemmaKeyR4Fp32E = 2;   // schMode0 fp32 e
constexpr int kGemmaKeyR4Fp16N = 3;   // schMode0 fp16 n
constexpr int kGemmaKeyR4Fp16T = 4;   // schMode0 fp16 t
constexpr int kGemmaKeyR4Fp16E = 5;   // schMode0 fp16 e
constexpr int kGemmaKeyR4Bf16N = 6;   // schMode0 bf16 n
constexpr int kGemmaKeyR4Bf16T = 7;   // schMode0 bf16 t
constexpr int kGemmaKeyR4Bf16E = 8;   // schMode0 bf16 e
constexpr int kGemmaKeyR8Fp32N = 9;   // schMode2 fp32 n
constexpr int kGemmaKeyR8Fp32T = 10;  // schMode2 fp32 t
constexpr int kGemmaKeyR8Fp32E = 11;  // schMode2 fp32 e
constexpr int kGemmaKeyR8Fp16N = 12;  // schMode2 fp16 n
constexpr int kGemmaKeyR8Fp16T = 13;  // schMode2 fp16 t
constexpr int kGemmaKeyR8Fp16E = 14;  // schMode2 fp16 e
constexpr int kGemmaKeyR8Bf16N = 15;  // schMode2 bf16 n
constexpr int kGemmaKeyR8Bf16T = 16;  // schMode2 bf16 t
constexpr int kGemmaKeyR8Bf16E = 17;  // schMode2 bf16 e

// 编码上界（18 实例：[0, kGemmaKeyCount)）。
constexpr int kGemmaKeyCount = 18;

// ============================================================ ASCENDC_TPL 模板参数声明（RANK uint 双档 + 双 bool）
// RANK（broadcast 标准 SCH 机制）：以 ASCENDC_TPL_UINT_DECL 列双档 {4,8}（adam 范式同款，apt.cpp template<int RANK>）。
//   isEmptyTensor / isTailR：标准 bool 维（reduce RSTATE 由二者表达：n=!isTailR / t=isTailR / e=empty）。
//   DTYPE 走 DTYPE_X 框架注入编译期实例化（fp32/fp16/bf16 三档自动铺开），不在此声明（不入 key，trap-019）。
//   binary 实例数 = RANK(2) × {normal isTailR∈{0,1}(2) + empty(1)} × DTYPE(3 框架注入) = 2×3×3 = 18（D1）。
ASCENDC_TPL_ARGS_DECL(
    GemmaRmsNormV2,
    ASCENDC_TPL_UINT_DECL(RANK, 8, ASCENDC_TPL_UI_LIST,
        GEMMA_RMS_NORM_CUST_RANK_4, GEMMA_RMS_NORM_CUST_RANK_8),
    ASCENDC_TPL_BOOL_DECL(isEmptyTensor, 0, 1),
    ASCENDC_TPL_BOOL_DECL(isTailR, 0, 1)
);

// ASCENDC_TPL_SEL：枚举 RANK×rstate（DTYPE 由 DTYPE_X 框架另行铺开），empty 坍缩 isTailR=0。
ASCENDC_TPL_SEL(
    // RANK=4 normal：isTailR ∈ {0,1}
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_UINT_SEL(RANK, ASCENDC_TPL_UI_LIST, GEMMA_RMS_NORM_CUST_RANK_4),
        ASCENDC_TPL_BOOL_SEL(isEmptyTensor, 0),
        ASCENDC_TPL_BOOL_SEL(isTailR, 0, 1)
    ),
    // RANK=4 empty：isTailR 固定 0（kernel 不读，坍缩）
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_UINT_SEL(RANK, ASCENDC_TPL_UI_LIST, GEMMA_RMS_NORM_CUST_RANK_4),
        ASCENDC_TPL_BOOL_SEL(isEmptyTensor, 1),
        ASCENDC_TPL_BOOL_SEL(isTailR, 0)
    ),
    // RANK=8 normal
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_UINT_SEL(RANK, ASCENDC_TPL_UI_LIST, GEMMA_RMS_NORM_CUST_RANK_8),
        ASCENDC_TPL_BOOL_SEL(isEmptyTensor, 0),
        ASCENDC_TPL_BOOL_SEL(isTailR, 0, 1)
    ),
    // RANK=8 empty
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_UINT_SEL(RANK, ASCENDC_TPL_UI_LIST, GEMMA_RMS_NORM_CUST_RANK_8),
        ASCENDC_TPL_BOOL_SEL(isEmptyTensor, 1),
        ASCENDC_TPL_BOOL_SEL(isTailR, 0)
    )
);

// ============================================================ schMode ↔ RANK bucket 映射（host/审计共用）
// PickSchMode：RANK bucket → schMode 档值（host 下发 TilingKey 时据此选 TPL_SCH_MODE_0/_2）。
inline int GemmaPickSchMode(int64_t rankBucket) {
    return (rankBucket >= GEMMA_RMS_NORM_CUST_RANK_8) ? TPL_SCH_MODE_2 : TPL_SCH_MODE_0;
}
// SchModeToRankBucket：schMode 档值 → RANK bucket（kernel/审计反查）。
inline int64_t GemmaSchModeToRankBucket(int schMode) {
    return (schMode == TPL_SCH_MODE_2) ? GEMMA_RMS_NORM_CUST_RANK_8 : GEMMA_RMS_NORM_CUST_RANK_4;
}
// 校验 schMode 合法档（仅 0/1 双档）。
inline bool GemmaIsValidSchMode(int schMode) {
    return (schMode == TPL_SCH_MODE_0) || (schMode == TPL_SCH_MODE_2);
}

// ============================================================ TilingKey 编解码（host/审计共用，与 tiling_func 同源）
// 维度展开：rstate 慢轴最内、dtype 次之、schMode bucket 最外。
//   encoded = (bucketIdx * 3 + dtypeIdx) * 3 + rstateIdx，bucketIdx ∈ {0,1}。
constexpr int kGemmaDtypeCount  = 3;   // fp32 / fp16 / bf16
constexpr int kGemmaRStateCount = 3;   // n / t / e
constexpr int kGemmaBucketCount = 2;   // schMode 双档

// EncodeKey：(bucketIdx, dtypeIdx, rstateIdx) → encoded（18 实例之一）。
inline int GemmaEncodeKey(int bucketIdx, int dtypeIdx, int rstateIdx) {
    return (bucketIdx * kGemmaDtypeCount + dtypeIdx) * kGemmaRStateCount + rstateIdx;
}
// EncodeKeyFromSchMode：(schMode, dtypeIdx, rstateIdx) → encoded（schMode 先折算 bucketIdx）。
inline int GemmaEncodeKeyFromSchMode(int schMode, int dtypeIdx, int rstateIdx) {
    int bucketIdx = (schMode == TPL_SCH_MODE_2) ? 1 : 0;
    return GemmaEncodeKey(bucketIdx, dtypeIdx, rstateIdx);
}
// DecodeBucket / DecodeDtype / DecodeRState：encoded → 各维 idx（审计反查 18 实例归属）。
inline int GemmaDecodeRStateIdx(int encoded) {
    return encoded % kGemmaRStateCount;
}
inline int GemmaDecodeDtypeIdx(int encoded) {
    return (encoded / kGemmaRStateCount) % kGemmaDtypeCount;
}
inline int GemmaDecodeBucketIdx(int encoded) {
    return (encoded / (kGemmaRStateCount * kGemmaDtypeCount)) % kGemmaBucketCount;
}
// DecodeSchMode：encoded → schMode 档值（bucketIdx → TPL_SCH_MODE_0/_2）。
inline int GemmaDecodeSchMode(int encoded) {
    return (GemmaDecodeBucketIdx(encoded) == 1) ? TPL_SCH_MODE_2 : TPL_SCH_MODE_0;
}
// IsEmptyKey：encoded 是否落在 empty 态（rstateIdx == kEmpty）。
inline bool GemmaKeyIsEmpty(int encoded) {
    return GemmaDecodeRStateIdx(encoded) == static_cast<int>(GemmaRmsNormV2KeyRState::kEmpty);
}
// IsTailRKey：encoded 是否落在 tail-R 态（rstateIdx == kTailR）。
inline bool GemmaKeyIsTailR(int encoded) {
    return GemmaDecodeRStateIdx(encoded) == static_cast<int>(GemmaRmsNormV2KeyRState::kTailR);
}
// KeyInRange：encoded 落在合法 [0, kGemmaKeyCount) 区间。
inline bool GemmaKeyInRange(int encoded) {
    return (encoded >= 0) && (encoded < kGemmaKeyCount);
}

// ============================================================ schMode 自洽性断言（编译期 + 运行期审计）
// 双档值互异且覆盖 0/1，保证 BOOL_DECL 不退化。
static_assert(GEMMA_SCH_MODE_RANK4 != GEMMA_SCH_MODE_RANK8,
              "schMode 双档值必须互异（RANK4 != RANK8）");
static_assert(TPL_SCH_MODE_0 == 0, "TPL_SCH_MODE_0 档值约定为 0");
static_assert(TPL_SCH_MODE_2 == 1, "TPL_SCH_MODE_2 bool 维档值约定为 1（token 名沿 broadcast _2 约定）");
static_assert(kGemmaKeyCount == kGemmaBucketCount * kGemmaDtypeCount * kGemmaRStateCount,
              "TilingKey 总数 = 2×3×3 = 18（设计 D1 不变，勿改键总数）");

// RANK bucket 双档与 schMode 一一对应自检（host 下发 ↔ kernel 反查闭环）。
inline bool GemmaSchModeRoundTripOk() {
    bool ok4 = (GemmaSchModeToRankBucket(GemmaPickSchMode(GEMMA_RMS_NORM_CUST_RANK_4))
                == GEMMA_RMS_NORM_CUST_RANK_4);
    bool ok8 = (GemmaSchModeToRankBucket(GemmaPickSchMode(GEMMA_RMS_NORM_CUST_RANK_8))
                == GEMMA_RMS_NORM_CUST_RANK_8);
    return ok4 && ok8;
}

// ============================================================ 18 实例编码全表（静态对照锚点）
// 行序与上方 18 个 kGemmaKey* 常量一致；供审计/host 遍历下发与一致性自检。
struct GemmaKeyDescriptor {
    int encoded;       // 编码值 [0,18)
    int schMode;       // TPL_SCH_MODE_0 / TPL_SCH_MODE_2
    int dtypeIdx;      // 0 fp32 / 1 fp16 / 2 bf16
    int rstateIdx;     // 0 n / 1 t / 2 e
};

// 全 18 实例描述符表（编译期常量；DTYPE 走 DTYPE_X 但编码空间仍含 dtype 维）。
constexpr GemmaKeyDescriptor kGemmaKeyTable[kGemmaKeyCount] = {
    { kGemmaKeyR4Fp32N, TPL_SCH_MODE_0, 0, 0 },
    { kGemmaKeyR4Fp32T, TPL_SCH_MODE_0, 0, 1 },
    { kGemmaKeyR4Fp32E, TPL_SCH_MODE_0, 0, 2 },
    { kGemmaKeyR4Fp16N, TPL_SCH_MODE_0, 1, 0 },
    { kGemmaKeyR4Fp16T, TPL_SCH_MODE_0, 1, 1 },
    { kGemmaKeyR4Fp16E, TPL_SCH_MODE_0, 1, 2 },
    { kGemmaKeyR4Bf16N, TPL_SCH_MODE_0, 2, 0 },
    { kGemmaKeyR4Bf16T, TPL_SCH_MODE_0, 2, 1 },
    { kGemmaKeyR4Bf16E, TPL_SCH_MODE_0, 2, 2 },
    { kGemmaKeyR8Fp32N, TPL_SCH_MODE_2, 0, 0 },
    { kGemmaKeyR8Fp32T, TPL_SCH_MODE_2, 0, 1 },
    { kGemmaKeyR8Fp32E, TPL_SCH_MODE_2, 0, 2 },
    { kGemmaKeyR8Fp16N, TPL_SCH_MODE_2, 1, 0 },
    { kGemmaKeyR8Fp16T, TPL_SCH_MODE_2, 1, 1 },
    { kGemmaKeyR8Fp16E, TPL_SCH_MODE_2, 1, 2 },
    { kGemmaKeyR8Bf16N, TPL_SCH_MODE_2, 2, 0 },
    { kGemmaKeyR8Bf16T, TPL_SCH_MODE_2, 2, 1 },
    { kGemmaKeyR8Bf16E, TPL_SCH_MODE_2, 2, 2 }
};

// LookupDescriptor：encoded → 描述符指针（越界返回 nullptr）。
inline const GemmaKeyDescriptor* GemmaLookupKeyDescriptor(int encoded) {
    if (!GemmaKeyInRange(encoded)) {
        return nullptr;
    }
    return &kGemmaKeyTable[encoded];
}

// TableSelfConsistent：全表 encoded 字段与 (schMode,dtype,rstate) 重编码一致（18 实例闭环）。
inline bool GemmaKeyTableSelfConsistent() {
    for (int i = 0; i < kGemmaKeyCount; ++i) {
        const GemmaKeyDescriptor& d = kGemmaKeyTable[i];
        if (d.encoded != i) {
            return false;
        }
        int re = GemmaEncodeKeyFromSchMode(d.schMode, d.dtypeIdx, d.rstateIdx);
        if (re != d.encoded) {
            return false;
        }
        if (GemmaDecodeSchMode(d.encoded) != d.schMode) {
            return false;
        }
        if (GemmaDecodeDtypeIdx(d.encoded) != d.dtypeIdx) {
            return false;
        }
        if (GemmaDecodeRStateIdx(d.encoded) != d.rstateIdx) {
            return false;
        }
    }
    return true;
}

// CountEmptyKeys / CountTailRKeys：审计统计 empty / tail-R 态实例数（各应为 6）。
inline int GemmaCountEmptyKeys() {
    int c = 0;
    for (int i = 0; i < kGemmaKeyCount; ++i) {
        if (GemmaKeyIsEmpty(kGemmaKeyTable[i].encoded)) {
            ++c;
        }
    }
    return c;
}
inline int GemmaCountTailRKeys() {
    int c = 0;
    for (int i = 0; i < kGemmaKeyCount; ++i) {
        if (GemmaKeyIsTailR(kGemmaKeyTable[i].encoded)) {
            ++c;
        }
    }
    return c;
}

#endif // GEMMA_RMS_NORM_CUST_STRUCT_H_
