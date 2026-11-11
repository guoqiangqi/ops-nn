/**
 * ChunkLoss forward:
 *   Z = X W^T
 *   max_i / sum_i = online logsumexp state over V
 *   loss = sum_i (max_i + log(sum_i) - Z_{i,y_i}) / alpha   (ignore -> 0)
 *   dZ = (softmax(Z) - one_hot(y)) / alpha
 *   dH = dZ @ W
 *
 * Cube uses CATLASS BlockMmad (DataCopy/Nd2Nz + LoadData + Mmad + Fixpipe).
 * Pass1 streams V for online max/sum/loss; default checkpoints Z(fp16) tiles.
 * Pass2 rebuilds dZ from checkpoint (or RematZ: recompute Z GEMM, no ZFull HBM).
 * Then accumulates dH on private dHAcc stripes (deterministic: no multi-writer AtomicAdd).
 *
 * Scenario templates (r017/r028):
 *   Small   — short V: Pingpong
 *   Latency — mid-V CrossCore bound (#14): MultiStage-style per-stage flags; RematZ deferred
 *   Mid     — long-V underfill (#15/#18): Preload + N-split + Z checkpoint
 *   Large   — M fills AIC (#16/#17/#20): TileM=128 + checkpoint (#20 protected)
 *
 * r029 P0: Catlass MultiStage sync — per-stage AicDone (id<=7), drop shared flag-5.
 */

#ifndef CHUNK_LOSS_KERNEL_ARCH22_H_
#define CHUNK_LOSS_KERNEL_ARCH22_H_

#ifndef K_MAX_SHAPE_DIM
#define K_MAX_SHAPE_DIM 0
#endif

#include <cstdint>
#include <type_traits>

#include "catlass/catlass.hpp"
#include "catlass/arch/arch.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/coord.hpp"
#include "catlass/detail/callback.hpp"
#include "catlass/matrix_coord.hpp"
#include "catlass/gemm_coord.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/layout/layout.hpp"

namespace chunkloss {

// Default TileM for large-M (fills AIC). Host may dispatch TileM=64/32 when mTiles < aic.
constexpr uint32_t kTileMDefault = 128;
constexpr uint32_t kTileN = 256;
constexpr uint32_t kTileH = 256;
constexpr uint32_t kStages = 2; // Pass1 logit GM + Pass2 dZ GM double-buffer depth
// r030: kStages=4 A/B — #10 0.087→0.099 (logitAsZ) / 0.099 (ZFull) ROLLBACK.
// round_005 (catlass FullLoadA): Pass2 dH keeps dZ resident in L1 across H tiles (needLoadL1).
// round_008: AIC Fixpipe → dHAcc; same-core multi-nt uses single-writer AtomicAdd (deterministic).
// Deterministic redesign: forbid multi-writer Atomic (shared nSplit stripe / atomicLoss).
// round_016: adaptive TileM (32/64/128) when M underfills AIC; keep 128 for target shape.
// round_023: drop dead TempDh WS; pack AIV UB into one TBuf (logits|reduce|state|dz).
// round_024: Pass1 staging fp16 (cut float logit GM MTE; online matches Z checkpoint).
// round_025: Fixpipe→Z direct — ROLLBACK (strided Fixpipe slower; #20 +3%).
// FFTS AIC↔AIV flags must be id<=7 (catlass FFTS_MAX_FLAG).
// r029 P0: per-stage AicDone → sync 507015 hang → keep shared AicDone (historical).
constexpr uint16_t kFlagRemat0 = 3; // RematZ Pass2: AIC remat → AIV BuildDz (≠ AicDone)
constexpr uint16_t kFlagRemat1 = 4;
constexpr uint16_t kFlagAicDone = 5;
constexpr uint16_t kFlagAivFree0 = 6;
constexpr uint16_t kFlagAivFree1 = 7;
constexpr uint16_t kFlagTempReady = 8; // historical (mode-2)
constexpr uint16_t kFlagAddDone = 9;

CATLASS_DEVICE uint16_t FlagAivFree(uint32_t stage)
{
    return stage == 0u ? kFlagAivFree0 : kFlagAivFree1;
}
CATLASS_DEVICE uint16_t FlagRemat(uint32_t bank)
{
    return bank == 0u ? kFlagRemat0 : kFlagRemat1;
}
CATLASS_DEVICE uint16_t FlagTemp(uint32_t bank)
{
    return bank == 0u ? kFlagTempReady : kFlagAddDone;
}
constexpr int32_t kNegInfBits = static_cast<int32_t>(0xFF800000);
constexpr float kPadLogit = -1.0e30f;
constexpr uint32_t kDataPerRepeat = 64;
constexpr int32_t kMaxReduceRepeat = 255;
constexpr uint32_t kPartialStride = 8;

// Pass1 ping-pong staging in Element (fp16/bf16).
CATLASS_HOST_DEVICE uint64_t LogitElements(uint32_t aicNum, uint32_t tileM = kTileMDefault)
{
    return static_cast<uint64_t>(aicNum) * kStages * tileM * kTileN;
}

CATLASS_HOST_DEVICE uint64_t PartialFloats(uint32_t aicNum)
{
    return static_cast<uint64_t>(aicNum) * kStages * kPartialStride;
}

CATLASS_HOST_DEVICE uint64_t DhAccFloats(uint32_t aicNum, uint32_t h, uint32_t tileM = kTileMDefault)
{
    return static_cast<uint64_t>(aicNum) * tileM * h;
}

// r029 P2: Z checkpoint is tile-major [stripe][nTile][TileM][TileN] (FLOMS mmOut style),
// not row-major [stripe][TileM][V]. Same bytes when V%TileN==0; denser Pass2 LoadZ.
CATLASS_HOST_DEVICE uint32_t ZFullVPad(uint32_t v)
{
    return ((v + kTileN - 1u) / kTileN) * kTileN;
}

CATLASS_HOST_DEVICE uint64_t ZFullElements(uint32_t aicNum, uint32_t v, uint32_t tileM = kTileMDefault,
    uint32_t mTiles = 0, uint32_t nSplit = 1, uint32_t rematZ = 0, uint32_t logitAsZ = 0)
{
    // rematZ: Pass2 recomputes Z; logitAsZ (SingleN): Pass2 rereads Pass1 logit GM — no ZFull.
    if (rematZ != 0u || logitAsZ != 0u) {
        return 0;
    }
    uint32_t stripes = (nSplit > 1u && mTiles > 0u) ? mTiles : aicNum;
    return static_cast<uint64_t>(stripes) * tileM * ZFullVPad(v);
}

// Deterministic: nSplit siblings each own a private stripe (no shared AtomicAdd).
CATLASS_HOST_DEVICE uint64_t DhAccStripes(uint32_t aicNum, uint32_t mTiles = 0, uint32_t nSplit = 1)
{
    if (nSplit > 1u && mTiles > 0u) {
        return static_cast<uint64_t>(mTiles) * static_cast<uint64_t>(nSplit);
    }
    return aicNum;
}

CATLASS_HOST_DEVICE uint64_t DhAccBaseFloats(uint32_t mtOrCore, uint32_t tileM, uint32_t h, uint32_t nSplit = 1,
    uint32_t ni = 0)
{
    uint64_t stripe = (nSplit > 1u) ? (static_cast<uint64_t>(mtOrCore) * nSplit + ni) : mtOrCore;
    return stripe * static_cast<uint64_t>(tileM) * h;
}

CATLASS_HOST_DEVICE uint64_t StatePartialFloats(uint32_t aicNum, uint32_t tileM, uint32_t nSplit = 1)
{
    // Per-core max+sum partials for online logsumexp merge across N-siblings.
    if (nSplit <= 1u) {
        return 0;
    }
    return static_cast<uint64_t>(aicNum) * tileM * 2u;
}

CATLASS_HOST_DEVICE uint64_t FloatWorkspaceFloats(uint32_t aicNum, uint32_t h, uint32_t tileM = kTileMDefault,
    uint32_t mTiles = 0, uint32_t nSplit = 1)
{
    uint32_t dhStripes = static_cast<uint32_t>(DhAccStripes(aicNum, mTiles, nSplit));
    return static_cast<uint64_t>(dhStripes) * tileM * h + PartialFloats(aicNum) +
           StatePartialFloats(aicNum, tileM, nSplit);
}

CATLASS_HOST_DEVICE uint64_t WorkspaceBytes(uint32_t aicNum, uint32_t h, uint32_t v, uint32_t elementBytes,
    uint32_t tileM = kTileMDefault, uint32_t m = 0, uint32_t nSplit = 1, uint32_t rematZ = 0,
    uint32_t logitAsZ = 0)
{
    uint32_t mTiles = 0;
    if (m > 0u && tileM > 0u) {
        mTiles = (m + tileM - 1u) / tileM;
        if (mTiles == 0) {
            mTiles = 1;
        }
    }
    uint64_t logit = LogitElements(aicNum, tileM) * elementBytes;
    uint64_t floats = FloatWorkspaceFloats(aicNum, h, tileM, mTiles, nSplit) * sizeof(float);
    uint64_t zFull = ZFullElements(aicNum, v, tileM, mTiles, nSplit, rematZ, logitAsZ) * elementBytes;
    uint64_t dZ = static_cast<uint64_t>(aicNum) * kStages * tileM * kTileN * elementBytes;
    return ((logit + floats + zFull + dZ) + 511u) & ~static_cast<uint64_t>(511);
}

// Byte offset of float region (dhAcc | partial | state).
CATLASS_HOST_DEVICE uint64_t FloatBaseBytes(uint32_t aicNum, uint32_t tileM, uint32_t elementBytes)
{
    return LogitElements(aicNum, tileM) * elementBytes;
}

CATLASS_HOST_DEVICE uint64_t DhAccOffsetFloats(uint32_t /*aicNum*/, uint32_t /*tileM*/ = kTileMDefault)
{
    return 0; // relative to float base
}

CATLASS_HOST_DEVICE uint64_t PartialOffsetFloats(uint32_t aicNum, uint32_t h, uint32_t tileM = kTileMDefault,
    uint32_t mTiles = 0, uint32_t nSplit = 1)
{
    uint32_t dhStripes = static_cast<uint32_t>(DhAccStripes(aicNum, mTiles, nSplit));
    return static_cast<uint64_t>(dhStripes) * tileM * h;
}

CATLASS_HOST_DEVICE uint64_t StatePartialOffsetFloats(uint32_t aicNum, uint32_t h, uint32_t tileM,
    uint32_t mTiles = 0, uint32_t nSplit = 1)
{
    return PartialOffsetFloats(aicNum, h, tileM, mTiles, nSplit) + PartialFloats(aicNum);
}

CATLASS_HOST_DEVICE uint64_t ZFullBytesOffset(uint32_t aicNum, uint32_t h, uint32_t tileM, uint32_t elementBytes,
    uint32_t mTiles = 0, uint32_t nSplit = 1)
{
    return FloatBaseBytes(aicNum, tileM, elementBytes) +
           FloatWorkspaceFloats(aicNum, h, tileM, mTiles, nSplit) * sizeof(float);
}

CATLASS_HOST_DEVICE uint64_t DzBytesOffset(uint32_t aicNum, uint32_t h, uint32_t v, uint32_t elementBytes,
    uint32_t tileM = kTileMDefault, uint32_t mTiles = 0, uint32_t nSplit = 1, uint32_t rematZ = 0,
    uint32_t logitAsZ = 0)
{
    return ZFullBytesOffset(aicNum, h, tileM, elementBytes, mTiles, nSplit) +
           ZFullElements(aicNum, v, tileM, mTiles, nSplit, rematZ, logitAsZ) * elementBytes;
}

// Host: fill AIC when M is small.
// - Prefer maxPer==1 (one M-tile/core) to avoid CrossCore amplification on long V.
// - If still underfilled and nTiles is modest, allow maxPer==2 (helps mid-V like #14).
// - Large M: minimize maxPer, prefer TileM=128 (protect target #20).
CATLASS_HOST_DEVICE uint32_t SelectTileM(uint32_t m, uint32_t aicNum, uint32_t v = 0)
{
    if (aicNum == 0) {
        aicNum = 1;
    }
    const uint32_t cands[3] = {32u, 64u, 128u};
    uint32_t nTiles = v == 0 ? 0u : (v + kTileN - 1u) / kTileN;
    uint32_t best = kTileMDefault;
    uint32_t bestUsed = 0;
    bool foundUnit = false;
    for (uint32_t i = 0; i < 3; ++i) {
        uint32_t tm = cands[i];
        uint32_t mTiles = (m + tm - 1u) / tm;
        if (mTiles == 0) {
            mTiles = 1;
        }
        uint32_t used = mTiles < aicNum ? mTiles : aicNum;
        uint32_t maxPer = (mTiles + aicNum - 1u) / aicNum;
        if (maxPer != 1u) {
            continue;
        }
        if (!foundUnit || used > bestUsed || (used == bestUsed && tm > best)) {
            best = tm;
            bestUsed = used;
            foundUnit = true;
        }
    }
    // Modest V: allow one extra M-tile/core to fill remaining AICs (#14 TileM=32).
    // A/B r027: removing this (force TileM=64 or N-split 112) slowed #14 0.44→0.56/0.47.
    constexpr uint32_t kAllowDoubleNTiles = 32u;
    if (foundUnit && bestUsed < aicNum && nTiles > 0u && nTiles <= kAllowDoubleNTiles) {
        for (uint32_t i = 0; i < 3; ++i) {
            uint32_t tm = cands[i];
            uint32_t mTiles = (m + tm - 1u) / tm;
            if (mTiles == 0) {
                mTiles = 1;
            }
            uint32_t used = mTiles < aicNum ? mTiles : aicNum;
            uint32_t maxPer = (mTiles + aicNum - 1u) / aicNum;
            if (maxPer > 2u) {
                continue;
            }
            if (used > bestUsed || (used == bestUsed && tm > best)) {
                best = tm;
                bestUsed = used;
            }
        }
        return best;
    }
    if (foundUnit) {
        return best;
    }
    uint32_t bestMaxPer = 0xffffffffu;
    best = kTileMDefault;
    bestUsed = 0;
    for (uint32_t i = 0; i < 3; ++i) {
        uint32_t tm = cands[i];
        uint32_t mTiles = (m + tm - 1u) / tm;
        if (mTiles == 0) {
            mTiles = 1;
        }
        uint32_t used = mTiles < aicNum ? mTiles : aicNum;
        uint32_t maxPer = (mTiles + aicNum - 1u) / aicNum;
        if (used > bestUsed || (used == bestUsed && maxPer < bestMaxPer) ||
            (used == bestUsed && maxPer == bestMaxPer && tm > best)) {
            best = tm;
            bestUsed = used;
            bestMaxPer = maxPer;
        }
    }
    return best;
}

// Scenario templates (r017/r028/r030):
//   Small    — tiny shapes still Pingpong
//   ShortV   — nTiles∈[2,4]: Preload(+Callback opt); was misrouted Small (#04/#10)
//   SingleN  — nTiles==1: large TileM, Preload; cut V-pingpong tax (#12)
//   Latency  — mid-V CrossCore (#14): Callback; RematZ deferred
//   Mid      — long-V underfill (#15/#18): Preload + N-split + Z checkpoint
//   Large    — M saturates AIC (#16/#17/#20): TileM=128 + checkpoint
enum class Scenario : uint32_t {
    Small = 0,
    Mid = 1,
    Large = 2,
    Latency = 3,
    ShortV = 4,
    SingleN = 5,
    LargeLite = 6, // mid-V Large (#19); never #20
};

struct ScenarioCfg {
    Scenario scenario = Scenario::Large;
    uint32_t tileM = kTileMDefault;
    uint32_t nSplit = 1; // >1: N-siblings per M-tile (ShortM/LongV Mid)
    uint32_t rematZ = 0; // 1: Pass2 rematerializes Z; skip ZFull HBM
    bool preloadZ = true;
    bool fullLoadH = true;
    bool callbackZ = false; // Latency-only: PreloadAsyncWithCallback (r029 isolate)
    bool batchZ = false;    // Latency-only: coalesce AicDone every 2 N-tiles (P1 Step3)
    bool logitAsZ = false;  // SingleN: Pass2 reads logit GM; skip ZFull (r030)
};

CATLASS_HOST_DEVICE ScenarioCfg SelectScenario(uint32_t m, uint32_t h, uint32_t v, uint32_t aicNum)
{
    ScenarioCfg cfg;
    if (aicNum == 0) {
        aicNum = 1;
    }
    uint32_t nTiles = (v + kTileN - 1u) / kTileN;
    uint32_t hTiles = (h + kTileH - 1u) / kTileH;
    uint32_t mTiles128 = (m + kTileMDefault - 1u) / kTileMDefault;
    if (mTiles128 == 0) {
        mTiles128 = 1;
    }
    cfg.tileM = SelectTileM(m, aicNum, v);
    cfg.nSplit = 1;
    cfg.rematZ = 0;
    cfg.callbackZ = false;
    cfg.batchZ = false;
    cfg.logitAsZ = false;
    cfg.fullLoadH = (hTiles > 1u);

    // Large M: protect #20. mid-V → LargeLite (#19) for Element dH / AtomicAdd loss.
    constexpr uint32_t kLatencyMaxNTiles = 32u;
    constexpr uint32_t kLargeLiteMaxV = 4096u;
    if (mTiles128 >= aicNum) {
        const bool lite = (v <= kLargeLiteMaxV);
        cfg.scenario = lite ? Scenario::LargeLite : Scenario::Large;
        cfg.tileM = kTileMDefault;
        cfg.nSplit = 1;
        // RematZ FlagRemat path KEEP (FORCE_REMAT); default OFF — #19 0.187→0.308 (+Z GEMM) ROLLBACK.
        cfg.rematZ = 0;
        cfg.callbackZ = false;
        cfg.batchZ = false;
        cfg.preloadZ = true;
        cfg.fullLoadH = true;
        return cfg;
    }

    uint64_t gemmElems = static_cast<uint64_t>(m) * static_cast<uint64_t>(h) * static_cast<uint64_t>(v);
    constexpr uint64_t kMidElems = 256ull * 1024ull * 1024ull;
    if (nTiles >= 16u || gemmElems >= kMidElems) {
        cfg.preloadZ = true;
        cfg.fullLoadH = true;
        cfg.nSplit = 1;
        uint32_t mTilesAdapt = (m + cfg.tileM - 1u) / cfg.tileM;
        if (mTilesAdapt == 0) {
            mTilesAdapt = 1;
        }
        uint32_t usedAdapt = mTilesAdapt < aicNum ? mTilesAdapt : aicNum;
        // Long-V Mid (#15/#18): N-split + Z checkpoint (cube-bound; RematZ would 2× GEMM).
        // Strict `>` so #13 (V=8192 → nTiles==32) falls through to Latency/ShortM RematZ.
        constexpr uint32_t kNSplitMinNTiles = 32u;
        if ((mTiles128 == 1u || usedAdapt < aicNum) && nTiles > kNSplitMinNTiles) {
            cfg.scenario = Scenario::Mid;
            uint32_t bestTm = 0;
            uint32_t bestNs = 0;
            uint32_t bestUsed = 0;
            const uint32_t tmCands[2] = {112u, 128u};
            for (uint32_t ci = 0; ci < 2; ++ci) {
                uint32_t tm = tmCands[ci];
                uint32_t mt = (m + tm - 1u) / tm;
                if (mt == 0) {
                    mt = 1;
                }
                if (mt >= aicNum) {
                    continue;
                }
                uint32_t ns = aicNum / mt;
                if (ns < 2u || nTiles < ns) {
                    continue;
                }
                uint32_t used = mt * ns;
                if (used > bestUsed || (used == bestUsed && tm > bestTm)) {
                    bestUsed = used;
                    bestTm = tm;
                    bestNs = ns;
                }
            }
            if (bestNs >= 2u) {
                cfg.tileM = bestTm;
                cfg.nSplit = bestNs;
                uint32_t localNt = (nTiles + bestNs - 1u) / bestNs;
                if (localNt <= 4u) {
                    cfg.preloadZ = false;
                }
            }
            return cfg;
        }
        // Mid-V underfill (#14) or ShortM long-V (#13): Latency RematZ.
        if (nTiles <= kLatencyMaxNTiles) {
            // #13 ShortM: N-split checkpoint. Cap nSplit to cut SyncAll/merge cost (r028 A/B).
            if (mTiles128 == 1u) {
                cfg.scenario = Scenario::Mid;
                cfg.rematZ = 0;
                cfg.tileM = kTileMDefault;
                // Preload KEEP (flat～微利). Latency+Callback A/B: #13 ~0.072 flat → ROLLBACK.
                cfg.preloadZ = true;
                cfg.fullLoadH = true;
                uint32_t mt128 = (m + cfg.tileM - 1u) / cfg.tileM;
                if (mt128 == 0) {
                    mt128 = 1;
                }
                if (mt128 < aicNum) {
                    uint32_t ns = aicNum / mt128;
                    constexpr uint32_t kShortMMaxSplit = 4u; // nSplit=2 A/B: #13 0.080→0.123 ROLLBACK
                    if (ns > kShortMMaxSplit) {
                        ns = kShortMMaxSplit;
                    }
                    if (ns >= 2u && nTiles >= ns) {
                        cfg.nSplit = ns;
                    }
                }
                return cfg;
            }
            // #14: skipCe≈full → CE税~2%，瓶颈是 TileM=32 CrossCore vs baseline chunk GEMM.
            // r030: Mid N-split 吃满 AIC；A/B 128×16(0.150) 差于 112×20(0.140) → 先 max used 再 TileM.
            // r027 旧 CE 路径下 N-split 曾变差；Brcb 后重测。
            if (mTiles128 >= 4u && mTiles128 < aicNum && nTiles >= 8u) {
                uint32_t bestTm = 0;
                uint32_t bestNs = 0;
                uint32_t bestUsed = 0;
                const uint32_t tmCands[3] = {112u, 128u, 64u};
                for (uint32_t ci = 0; ci < 3; ++ci) {
                    uint32_t tm = tmCands[ci];
                    uint32_t mt = (m + tm - 1u) / tm;
                    if (mt == 0) {
                        mt = 1;
                    }
                    if (mt >= aicNum) {
                        continue;
                    }
                    uint32_t ns = aicNum / mt;
                    if (ns < 2u || nTiles < ns) {
                        continue;
                    }
                    uint32_t used = mt * ns;
                    if (used > bestUsed || (used == bestUsed && tm > bestTm)) {
                        bestUsed = used;
                        bestTm = tm;
                        bestNs = ns;
                    }
                }
                if (bestNs >= 2u) {
                    cfg.scenario = Scenario::Mid;
                    cfg.tileM = bestTm;
                    cfg.nSplit = bestNs;
                    // RematZ 0.208 / preload0 0.144 / Callback flat → KEEP preload Mid checkpoint.
                    cfg.rematZ = 0;
                    cfg.preloadZ = true;
                    cfg.fullLoadH = true;
                    cfg.callbackZ = false;
                    cfg.batchZ = false;
                    return cfg;
                }
            }
            // Latency Callback fallback (r029).
            cfg.scenario = Scenario::Latency;
            cfg.rematZ = 0;
            cfg.preloadZ = true;
            cfg.callbackZ = true;
            cfg.batchZ = false;
            cfg.nSplit = 1;
            return cfg;
        }
        cfg.scenario = Scenario::Mid;
        return cfg;
    }

    // r030: short-V losers (#04/#10/#12) must not stay on Small Pingpong (msprof mac~2–3%).
    // SingleN only when enough M-stripes (TileM=128); tiny M stays Small (#03 regress otherwise).
    if (nTiles == 1u && mTiles128 >= 4u) {
        // #12: TileM=128 + logitAsZ fused CE→dZ; Pingpong Z.
        cfg.scenario = Scenario::SingleN;
        cfg.tileM = kTileMDefault;
        cfg.nSplit = 1;
        cfg.preloadZ = false;
        cfg.fullLoadH = (hTiles > 1u);
        cfg.callbackZ = false;
        cfg.logitAsZ = true;
        return cfg;
    }
    if (nTiles <= 4u && mTiles128 < aicNum) {
        // ShortV (#04/#10): Pingpong+Element dH. Callback/BatchZ A/B: #10 0.082→0.098 ROLLBACK.
        cfg.scenario = Scenario::ShortV;
        cfg.nSplit = 1;
        // Preload A/B (#10): median 0.034→0.037 flat/worse → KEEP pingpong.
        cfg.preloadZ = false;
        cfg.fullLoadH = (hTiles > 1u);
        cfg.callbackZ = false;
        cfg.batchZ = false;
        // logitAsZ when nTiles≤kStages (#04=2). #10 nTiles=4 needs kStages=4 — A/B regress ROLLBACK.
        cfg.logitAsZ = (nTiles <= kStages);
        // TileM=128/64 A/B (#10): 抬 skipCe 或墙钟变差 → KEEP SelectTileM(=32).
        return cfg;
    }

    // Small: Pingpong; FullLoadA only when H multi-tile helps.
    cfg.scenario = Scenario::Small;
    cfg.preloadZ = false;
    cfg.fullLoadH = (hTiles > 1u);
    return cfg;
}

struct Params {
    GM_ADDR hidden;
    GM_ADDR weight;
    GM_ADDR labels;
    GM_ADDR loss;
    GM_ADDR maxOut;
    GM_ADDR sumOut;
    GM_ADDR dH;
    GM_ADDR workspace;
    uint32_t m;
    uint32_t h;
    uint32_t v;
    uint32_t aicNum;
    uint32_t nSplit;
    uint32_t rematZ; // 1: Latency template — rematerialize Z in Pass2, no ZFull (deferred)
    uint32_t skipMaxSum; // 1: P3 — skip GM dump of max/sum (loss/dH only)
    uint32_t logitAsZ; // 1: SingleN — Pass2 CopyLogits from staging; no ZFull
    uint32_t skipCe; // 1: diagnostic — Z+StoreDz+dH only (no Online CE / BuildDz math)
    float alpha;
    int64_t ignoreIndex;
};

template <class Element, uint32_t TileM = kTileMDefault, bool kPreloadZ = true, bool kFullLoadH = true,
    bool kCallbackZ = false, bool kBatchZ = false>
class Kernel {
public:
    static constexpr uint32_t kTileM = TileM;
    static constexpr uint32_t kHalfM = TileM / 2u;
    static constexpr bool kUsePreloadZ = kPreloadZ;
    static constexpr bool kUseFullLoadH = kFullLoadH;
    static constexpr bool kUseCallbackZ = kCallbackZ;
    static constexpr bool kUseBatchZ = kBatchZ && kCallbackZ; // batch only with Callback path
    using ArchTag = Catlass::Arch::AtlasA2;
    // Latency-only Callback (r029); Mid/Large: classic Preload+ShuffleK; Small: Pingpong.
    // r026: UnitFlag=false hung → keep unitFlag=true on Callback.
    using DispatchPolicyZ = std::conditional_t<kCallbackZ,
        Catlass::Gemm::MmadAtlasA2PreloadAsyncWithCallback<1, 2, 2, 2, 1, true, true>,
        std::conditional_t<kPreloadZ, Catlass::Gemm::MmadAtlasA2Preload<true, true>,
            Catlass::Gemm::MmadAtlasA2Pingpong<true>>>;
    // Large/Mid or multi-H: FullLoadA; Small single-H: Pingpong.
    using DispatchPolicyH = std::conditional_t<kFullLoadH, Catlass::Gemm::MmadAtlasA2FullLoadA<true>,
        Catlass::Gemm::MmadAtlasA2Pingpong<true>>;
    using L1TileShapeZ = Catlass::GemmShape<TileM, kTileN, 256>;
    using L0TileShapeZ = Catlass::GemmShape<TileM, kTileN, 64>;
    using L1TileShapeH = Catlass::GemmShape<TileM, kTileH, 256>;
    using L0TileShapeH = Catlass::GemmShape<TileM, kTileH, 64>;
    using LayoutRow = Catlass::layout::RowMajor;
    using LayoutCol = Catlass::layout::ColumnMajor;
    using ATypeZ = Catlass::Gemm::GemmType<Element, LayoutRow>;
    using BTypeZ = Catlass::Gemm::GemmType<Element, LayoutCol>;
    using CTypeZ = Catlass::Gemm::GemmType<Element, LayoutRow>; // r024: fp16 staging
    using ATypeH = Catlass::Gemm::GemmType<Element, LayoutRow>;
    using BTypeH = Catlass::Gemm::GemmType<Element, LayoutRow>;
    using CTypeH = Catlass::Gemm::GemmType<float, LayoutRow>;
    using BlockMmadZ =
        Catlass::Gemm::Block::BlockMmad<DispatchPolicyZ, L1TileShapeZ, L0TileShapeZ, ATypeZ, BTypeZ, CTypeZ>;
    using BlockMmadH =
        Catlass::Gemm::Block::BlockMmad<DispatchPolicyH, L1TileShapeH, L0TileShapeH, ATypeH, BTypeH, CTypeH>;

    CATLASS_DEVICE
    Kernel()
    {}

    // Prefer value-init over static_cast<Element>(0): bisheng rejects scalar bf16 casts.
    CATLASS_DEVICE static Element ElementZero()
    {
        return Element{};
    }

    template <int32_t CORE_TYPE = g_coreType>
    CATLASS_DEVICE void operator()(Params const& params);

    template <>
    CATLASS_DEVICE void operator()<AscendC::AIC>(Params const& params)
    {
        Catlass::Arch::Resource<ArchTag> resource;

        uint32_t nSplit = params.nSplit < 1u ? 1u : params.nSplit;
        uint32_t mTiles = (params.m + kTileM - 1) / kTileM;
        if (mTiles == 0) {
            mTiles = 1;
        }
        uint32_t nTiles = (params.v + kTileN - 1) / kTileN;
        uint32_t hTiles = (params.h + kTileH - 1) / kTileH;

        AscendC::GlobalTensor<Element> gmX;
        AscendC::GlobalTensor<Element> gmW;
        AscendC::GlobalTensor<Element> gmLogit;
        AscendC::GlobalTensor<Element> gmDz;
        AscendC::GlobalTensor<float> gmDhAcc;
        constexpr uint32_t kElemBytes = static_cast<uint32_t>(sizeof(Element));
        gmX.SetGlobalBuffer((__gm__ Element*)params.hidden);
        gmW.SetGlobalBuffer((__gm__ Element*)params.weight);
        gmLogit.SetGlobalBuffer((__gm__ Element*)params.workspace);
        gmDz.SetGlobalBuffer((__gm__ Element*)(params.workspace +
            DzBytesOffset(params.aicNum, params.h, params.v, kElemBytes, kTileM, mTiles, nSplit, params.rematZ,
                params.logitAsZ)));
        gmDhAcc.SetGlobalBuffer(
            (__gm__ float*)(params.workspace + FloatBaseBytes(params.aicNum, kTileM, kElemBytes)) +
            DhAccOffsetFloats(params.aicNum, kTileM));

        LayoutRow layoutX(params.m, params.h);
        LayoutCol layoutWT(params.h, params.v);
        LayoutRow layoutW(params.v, params.h);
        LayoutRow layoutLogit(kTileM, kTileN);
        LayoutRow layoutDz(kTileM, kTileN);
        LayoutRow layoutDhTile(kTileM, kTileH, static_cast<int64_t>(params.h));

        uint32_t core = AscendC::GetBlockIdx();
        uint32_t mtBegin = 0;
        uint32_t mtStep = 1;
        uint32_t ni = 0;
        uint32_t ntStep = 1;
        if (nSplit > 1u) {
            if (core >= mTiles * nSplit) {
                return;
            }
            mtBegin = core % mTiles;
            mtStep = mTiles;
            ni = core / mTiles;
            ntStep = nSplit;
        } else {
            mtBegin = core;
            mtStep = params.aicNum;
            ni = 0;
            ntStep = 1;
        }

        for (uint32_t mt = mtBegin; mt < mTiles; mt += mtStep) {
            uint32_t m0 = mt * kTileM;
            uint32_t actualM = m0 + kTileM <= params.m ? kTileM : params.m - m0;
            int64_t offX = layoutX.GetOffset(Catlass::MatrixCoord(m0, static_cast<uint32_t>(0)));
            uint64_t dhBase = DhAccBaseFloats(nSplit > 1u ? mt : core, kTileM, params.h, nSplit, ni);

            {
                BlockMmadZ blockZ(resource);
                uint32_t tileIter = 0;
                if constexpr (kUseCallbackZ) {
                    // Latency-only MultiStage-style Fixpipe callbacks (isolated from Mid/Large).
                    // kBatchZ: Set AicDone only on odd/last tile → AIV Wait count ≈ nTiles/2.
                    struct WaitAivFreeFn {
                        uint32_t stage{0};
                        CATLASS_DEVICE void operator()() const
                        {
                            AscendC::CrossCoreWaitFlag(FlagAivFree(stage));
                        }
                    };
                    struct SetAicDoneFn {
                        CATLASS_DEVICE void operator()() const
                        {
                            AscendC::CrossCoreSetFlag<2, PIPE_FIX>(kFlagAicDone);
                        }
                    };
                    WaitAivFreeFn waitAivFreeFn[kStages];
                    SetAicDoneFn setAicDoneFn;
                    for (uint32_t s = 0; s < kStages; ++s) {
                        waitAivFreeFn[s].stage = s;
                    }
                    uint32_t stageId = 0;
                    uint32_t stageUsed = 0;
                    uint32_t localNt = 0;
                    for (uint32_t t = ni; t < nTiles; t += ntStep) {
                        ++localNt;
                    }
                    for (uint32_t nt = ni; nt < nTiles; nt += ntStep) {
                        uint32_t stage = tileIter & (kStages - 1u);
                        uint32_t n0 = nt * kTileN;
                        uint32_t actualN = n0 + kTileN <= params.v ? kTileN : params.v - n0;
                        int64_t offW = layoutWT.GetOffset(Catlass::MatrixCoord(static_cast<uint32_t>(0), n0));
                        uint64_t slot = (static_cast<uint64_t>(core) * kStages + stage) * kTileM * kTileN;
                        Callback callbackBeforeFixpipe{};
                        if (stageUsed == kStages) {
                            callbackBeforeFixpipe = MakeCallback(&waitAivFreeFn[stageId]);
                        } else {
                            ++stageUsed;
                        }
                        Callback callbackAfterFixpipe{};
                        if constexpr (kUseBatchZ) {
                            bool lastTile = (tileIter + 1u >= localNt);
                            if (((tileIter & 1u) == 1u) || lastTile) {
                                callbackAfterFixpipe = MakeCallback(&setAicDoneFn);
                            }
                        } else {
                            callbackAfterFixpipe = MakeCallback(&setAicDoneFn);
                        }
                        blockZ(gmX[offX], layoutX, gmW[offW], layoutWT, gmLogit[slot], layoutLogit,
                            Catlass::GemmCoord(actualM, actualN, params.h), callbackBeforeFixpipe,
                            callbackAfterFixpipe);
                        stageId = (stageId + 1u < kStages) ? (stageId + 1u) : 0u;
                        ++tileIter;
                    }
                    blockZ.SynchronizeBlock();
                    while (stageUsed > 0u) {
                        uint32_t drainId = (stageId >= stageUsed) ? (stageId - stageUsed)
                                                                  : (stageId + kStages - stageUsed);
                        AscendC::CrossCoreWaitFlag(FlagAivFree(drainId));
                        --stageUsed;
                    }
                } else {
                    for (uint32_t nt = ni; nt < nTiles; nt += ntStep) {
                        uint32_t stage = tileIter & (kStages - 1u);
                        if (tileIter >= kStages) {
                            AscendC::CrossCoreWaitFlag(FlagAivFree(stage));
                        }
                        uint32_t n0 = nt * kTileN;
                        uint32_t actualN = n0 + kTileN <= params.v ? kTileN : params.v - n0;
                        int64_t offW = layoutWT.GetOffset(Catlass::MatrixCoord(static_cast<uint32_t>(0), n0));
                        uint64_t slot = (static_cast<uint64_t>(core) * kStages + stage) * kTileM * kTileN;
                        bool hasNext = (nt + ntStep < nTiles);
                        uint32_t n0Next = hasNext ? (nt + ntStep) * kTileN : n0;
                        uint32_t actualNNext =
                            hasNext ? (n0Next + kTileN <= params.v ? kTileN : params.v - n0Next) : actualN;
                        int64_t offWNext = layoutWT.GetOffset(Catlass::MatrixCoord(static_cast<uint32_t>(0), n0Next));
                        if constexpr (kUsePreloadZ) {
                            blockZ(gmX[offX], layoutX, gmW[offW], layoutWT, gmLogit[slot], layoutLogit, gmX[offX],
                                gmW[offWNext], Catlass::GemmCoord(actualM, actualN, params.h),
                                Catlass::GemmCoord(actualM, actualNNext, params.h),
                                /*isFirstBlock=*/(tileIter == 0), hasNext);
                        } else {
                            (void)hasNext;
                            (void)n0Next;
                            (void)actualNNext;
                            (void)offWNext;
                            blockZ(gmX[offX], layoutX, gmW[offW], layoutWT, gmLogit[slot], layoutLogit,
                                Catlass::GemmCoord(actualM, actualN, params.h));
                        }
                        AscendC::CrossCoreSetFlag<2, PIPE_FIX>(kFlagAicDone);
                        ++tileIter;
                    }
                    // Defer drain only for true single-N-tile fuse (multi-tile needs stage reuse Wait).
                    if (!(params.logitAsZ != 0u && nTiles == 1u)) {
                        uint32_t pending = tileIter < kStages ? tileIter : kStages;
                        for (uint32_t i = 0; i < pending; ++i) {
                            uint32_t stage = (tileIter - pending + i) & (kStages - 1u);
                            AscendC::CrossCoreWaitFlag(FlagAivFree(stage));
                        }
                    }
                }
            } // destroy BlockMmadZ before Pass2 (shared Resource — never live Z+H together)
            uint64_t dzCore = static_cast<uint64_t>(core) * kStages * kTileM * kTileN;
            // Deterministic: always FP32 private dHAcc + AIV ordered merge/cast (no Element Atomic dH).

            if (params.rematZ != 0u) {
                // RematZ Pass2: remat Z → FlagRemat → Wait AivFree → dH (nSplit OK; ≠ AicDone).
                uint32_t tileIter = 0;
                for (uint32_t nt = ni; nt < nTiles; nt += ntStep) {
                    uint32_t n0 = nt * kTileN;
                    uint32_t actualN = n0 + kTileN <= params.v ? kTileN : params.v - n0;
                    uint32_t bank = tileIter & 1u;
                    uint64_t slot = (static_cast<uint64_t>(core) * kStages + bank) * kTileM * kTileN;
                    uint64_t dzSlot = dzCore + static_cast<uint64_t>(bank) * kTileM * kTileN;
                    int64_t offW = layoutWT.GetOffset(Catlass::MatrixCoord(static_cast<uint32_t>(0), n0));
                    {
                        BlockMmadZ blockZ(resource);
                        if constexpr (kUseCallbackZ) {
                            struct SetRematFn {
                                uint32_t bank{0};
                                CATLASS_DEVICE void operator()() const
                                {
                                    AscendC::CrossCoreSetFlag<2, PIPE_FIX>(FlagRemat(bank));
                                }
                            };
                            SetRematFn setRematFn{bank};
                            Callback cbBefore{};
                            Callback cbAfter = MakeCallback(&setRematFn);
                            blockZ(gmX[offX], layoutX, gmW[offW], layoutWT, gmLogit[slot], layoutLogit,
                                Catlass::GemmCoord(actualM, actualN, params.h), cbBefore, cbAfter);
                        } else if constexpr (kUsePreloadZ) {
                            blockZ(gmX[offX], layoutX, gmW[offW], layoutWT, gmLogit[slot], layoutLogit, gmX[offX],
                                gmW[offW], Catlass::GemmCoord(actualM, actualN, params.h),
                                Catlass::GemmCoord(actualM, actualN, params.h), /*isFirstBlock=*/true,
                                /*hasNext=*/false);
                            AscendC::CrossCoreSetFlag<2, PIPE_FIX>(FlagRemat(bank));
                        } else {
                            blockZ(gmX[offX], layoutX, gmW[offW], layoutWT, gmLogit[slot], layoutLogit,
                                Catlass::GemmCoord(actualM, actualN, params.h));
                            AscendC::CrossCoreSetFlag<2, PIPE_FIX>(FlagRemat(bank));
                        }
                    }
                    AscendC::CrossCoreWaitFlag(FlagAivFree(bank));
                    // Private dHAcc stripe: single-writer AtomicAdd only for same-core nt>0.
                    BlockMmadH blockH(resource);
                    if (tileIter > 0u) {
                        AscendC::SetAtomicAdd<float>();
                    }
                    for (uint32_t ht = 0; ht < hTiles; ++ht) {
                        uint32_t h0 = ht * kTileH;
                        uint32_t actualH = h0 + kTileH <= params.h ? kTileH : params.h - h0;
                        int64_t offWh = layoutW.GetOffset(Catlass::MatrixCoord(n0, h0));
                        if constexpr (kUseFullLoadH) {
                            bool needLoadL1 = (ht == 0);
                            blockH(gmDz[dzSlot], layoutDz, gmW[offWh], layoutW, gmDhAcc[dhBase + h0], layoutDhTile,
                                Catlass::GemmCoord(actualM, actualH, actualN), needLoadL1);
                        } else {
                            blockH(gmDz[dzSlot], layoutDz, gmW[offWh], layoutW, gmDhAcc[dhBase + h0], layoutDhTile,
                                Catlass::GemmCoord(actualM, actualH, actualN));
                        }
                    }
                    if (tileIter > 0u) {
                        AscendC::SetAtomicNone();
                    }
                    AscendC::CrossCoreSetFlag<2, PIPE_FIX>(FlagTemp(bank));
                    ++tileIter;
                }
            } else {
                // Checkpoint / logitAsZ Pass2 dH: always FP32 private dHAcc (deterministic cast path).
                BlockMmadH blockH(resource);
                uint32_t tileIter = 0;
                for (uint32_t nt = ni; nt < nTiles; nt += ntStep) {
                    uint32_t n0 = nt * kTileN;
                    uint32_t actualN = n0 + kTileN <= params.v ? kTileN : params.v - n0;
                    uint32_t bank = tileIter & (kStages - 1u);
                    uint64_t dzSlot = dzCore + static_cast<uint64_t>(bank) * kTileM * kTileN;
                    AscendC::CrossCoreWaitFlag(FlagAivFree(bank));
                    if (tileIter > 0u) {
                        AscendC::SetAtomicAdd<float>();
                    }
                    for (uint32_t ht = 0; ht < hTiles; ++ht) {
                        uint32_t h0 = ht * kTileH;
                        uint32_t actualH = h0 + kTileH <= params.h ? kTileH : params.h - h0;
                        int64_t offWh = layoutW.GetOffset(Catlass::MatrixCoord(n0, h0));
                        if constexpr (kUseFullLoadH) {
                            bool needLoadL1 = (ht == 0);
                            blockH(gmDz[dzSlot], layoutDz, gmW[offWh], layoutW, gmDhAcc[dhBase + h0], layoutDhTile,
                                Catlass::GemmCoord(actualM, actualH, actualN), needLoadL1);
                        } else {
                            blockH(gmDz[dzSlot], layoutDz, gmW[offWh], layoutW, gmDhAcc[dhBase + h0], layoutDhTile,
                                Catlass::GemmCoord(actualM, actualH, actualN));
                        }
                    }
                    if (tileIter > 0u) {
                        AscendC::SetAtomicNone();
                    }
                    AscendC::CrossCoreSetFlag<2, PIPE_FIX>(FlagTemp(bank));
                    ++tileIter;
                }
            }
            (void)offX;
        }
    }

    template <>
    CATLASS_DEVICE void operator()<AscendC::AIV>(Params const& params)
    {
        uint32_t sub = AscendC::GetSubBlockIdx();
        uint32_t core = AscendC::GetBlockIdx() / AscendC::GetSubBlockNum();
        uint32_t nSplit = params.nSplit < 1u ? 1u : params.nSplit;
        uint32_t mTiles = (params.m + kTileM - 1) / kTileM;
        if (mTiles == 0) {
            mTiles = 1;
        }
        uint32_t nTiles = (params.v + kTileN - 1) / kTileN;
        uint32_t hTiles = (params.h + kTileH - 1) / kTileH;
        float invAlpha = 1.0f / params.alpha;
        float acc = 0.0f;

        // Single UB pool (r023): logits | reduce(max/sum) | brcb | preMax/preSum/keep | scratch | dz
        constexpr uint32_t kReduceFloats = (kHalfM * kTileN / kDataPerRepeat) * 2u;
        constexpr uint32_t kOffMax = kHalfM * kTileN;
        constexpr uint32_t kOffSum = kOffMax + kReduceFloats;
        constexpr uint32_t kOffBrcb = kOffSum + kReduceFloats;
        constexpr uint32_t kOffPreMax = kOffBrcb + kHalfM * 8u;
        constexpr uint32_t kOffPreSum = kOffPreMax + kHalfM;
        constexpr uint32_t kOffKeep = kOffPreSum + kHalfM;
        constexpr uint32_t kOffScratch = kOffKeep + kHalfM;
        constexpr uint32_t kOffDzBytes = (kOffScratch + 32u) * static_cast<uint32_t>(sizeof(float));
        constexpr uint32_t kUbBytes = kOffDzBytes + kHalfM * kTileN * static_cast<uint32_t>(sizeof(Element));

        AscendC::TPipe pipe;
        AscendC::TBuf<AscendC::TPosition::VECCALC> bufUb;
        pipe.InitBuffer(bufUb, kUbBytes);

        auto logits = bufUb.GetWithOffset<float>(kHalfM * kTileN, 0);
        auto maxTensor = bufUb.GetWithOffset<float>(kReduceFloats, kOffMax * sizeof(float));
        auto sumTensor = bufUb.GetWithOffset<float>(kReduceFloats, kOffSum * sizeof(float));
        auto brcbMax = bufUb.GetWithOffset<float>(kHalfM * 8u, kOffBrcb * sizeof(float));
        auto preMax = bufUb.GetWithOffset<float>(kHalfM, kOffPreMax * sizeof(float));
        auto preSum = bufUb.GetWithOffset<float>(kHalfM, kOffPreSum * sizeof(float));
        auto keepMax = bufUb.GetWithOffset<float>(kHalfM, kOffKeep * sizeof(float));
        auto scratch = bufUb.GetWithOffset<float>(32u, kOffScratch * sizeof(float));
        auto dzUb = bufUb.GetWithOffset<Element>(kHalfM * kTileN, kOffDzBytes);

        AscendC::GlobalTensor<Element> gmLogit;
        AscendC::GlobalTensor<Element> gmZ;
        AscendC::GlobalTensor<Element> gmDz;
        AscendC::GlobalTensor<float> gmDhAcc;
        AscendC::GlobalTensor<int64_t> gmLabel;
        AscendC::GlobalTensor<float> gmPartial;
        AscendC::GlobalTensor<float> gmState;
        AscendC::GlobalTensor<float> gmLoss;
        AscendC::GlobalTensor<float> gmMaxOut;
        AscendC::GlobalTensor<float> gmSumOut;
        AscendC::GlobalTensor<Element> gmDH;
        constexpr uint32_t kElemBytes = static_cast<uint32_t>(sizeof(Element));
        uint64_t floatBase = FloatBaseBytes(params.aicNum, kTileM, kElemBytes);
        gmLogit.SetGlobalBuffer((__gm__ Element*)params.workspace);
        gmZ.SetGlobalBuffer((__gm__ Element*)(params.workspace +
            ZFullBytesOffset(params.aicNum, params.h, kTileM, kElemBytes, mTiles, nSplit)));
        gmDz.SetGlobalBuffer((__gm__ Element*)(params.workspace +
            DzBytesOffset(params.aicNum, params.h, params.v, kElemBytes, kTileM, mTiles, nSplit, params.rematZ,
                params.logitAsZ)));
        gmDhAcc.SetGlobalBuffer((__gm__ float*)(params.workspace + floatBase) + DhAccOffsetFloats(params.aicNum, kTileM));
        gmLabel.SetGlobalBuffer((__gm__ int64_t*)params.labels);
        gmPartial.SetGlobalBuffer((__gm__ float*)(params.workspace + floatBase) +
            PartialOffsetFloats(params.aicNum, params.h, kTileM, mTiles, nSplit));
        gmState.SetGlobalBuffer((__gm__ float*)(params.workspace + floatBase) +
            StatePartialOffsetFloats(params.aicNum, params.h, kTileM, mTiles, nSplit));
        gmLoss.SetGlobalBuffer((__gm__ float*)params.loss);
        gmMaxOut.SetGlobalBuffer((__gm__ float*)params.maxOut);
        gmSumOut.SetGlobalBuffer((__gm__ float*)params.sumOut);
        gmDH.SetGlobalBuffer((__gm__ Element*)params.dH);

        uint32_t mtBegin = 0;
        uint32_t mtStep = 1;
        uint32_t ni = 0;
        uint32_t ntStep = 1;
        bool active = true;
        if (nSplit > 1u) {
            if (core >= mTiles * nSplit) {
                active = false;
            } else {
                mtBegin = core % mTiles;
                mtStep = mTiles;
                ni = core / mTiles;
                ntStep = nSplit;
            }
        } else {
            mtBegin = core;
            mtStep = params.aicNum;
            ni = 0;
            ntStep = 1;
        }

        if (active) {
            for (uint32_t mt = mtBegin; mt < mTiles; mt += mtStep) {
                uint32_t m0 = mt * kTileM;
                uint32_t actualM = m0 + kTileM <= params.m ? kTileM : params.m - m0;
                uint32_t half = actualM / 2;
                uint32_t rowBegin = sub == 0 ? 0 : half;
                uint32_t rows = sub == 0 ? half : actualM - half;
                uint32_t rowsEven = rows & ~1u;

                bool valid[kHalfM];
                bool got[kHalfM];
                float tgt[kHalfM];
                int64_t lab[kHalfM];
                float oddM = kPadLogit;
                float oddS = 0.0f;
                for (uint32_t i = 0; i < kHalfM; ++i) {
                    valid[i] = false;
                    got[i] = false;
                    tgt[i] = 0.0f;
                    lab[i] = params.ignoreIndex;
                }
                if (rows > 0) {
                    AscendC::Duplicate(preMax.template ReinterpretCast<int32_t>(), kNegInfBits, rows);
                    AscendC::Duplicate(preSum, 0.0f, rows);
                    // GM labels: DataCopyPad → UB, then once-per-row Local GetValue (no GM GetValue).
                    AscendC::LocalTensor<int64_t> labUb = maxTensor.template ReinterpretCast<int64_t>();
                    AscendC::DataCopyPadExtParams<int64_t> labPad{false, 0, 0, static_cast<int64_t>(0)};
                    AscendC::DataCopyPad(labUb, gmLabel[m0 + rowBegin],
                        {1, static_cast<uint32_t>(rows * sizeof(int64_t)), 0, 0, 0}, labPad);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
                    for (uint32_t i = 0; i < rows; ++i) {
                        lab[i] = labUb.GetValue(i);
                        valid[i] = lab[i] != params.ignoreIndex && lab[i] >= 0 &&
                                   lab[i] < static_cast<int64_t>(params.v);
                    }
                }

                uint32_t vPad = ZFullVPad(params.v);
                uint64_t zBase = (nSplit > 1u) ? static_cast<uint64_t>(mt) * kTileM * vPad
                                              : static_cast<uint64_t>(core) * kTileM * vPad;
                uint32_t tileIter = 0;
                for (uint32_t nt = ni; nt < nTiles; nt += ntStep) {
                    uint32_t stage = tileIter & (kStages - 1u);
                    // Latency batchZ: one Wait covers even+odd pair (AIC Sets only on odd/last).
                    if constexpr (kUseBatchZ) {
                        if ((tileIter & 1u) == 0u) {
                            AscendC::CrossCoreWaitFlag(kFlagAicDone);
                        }
                    } else {
                        AscendC::CrossCoreWaitFlag(kFlagAicDone);
                    }
                    uint32_t n0 = nt * kTileN;
                    uint32_t actualN = n0 + kTileN <= params.v ? kTileN : params.v - n0;
                    uint64_t slot = (static_cast<uint64_t>(core) * kStages + stage) * kTileM * kTileN;
                    if (rows > 0) {
                        // Checkpoint: prior StoreDz uses dzUb; drain before CopyLogits reuses it.
                        bool storeZ = (params.rematZ == 0u && params.logitAsZ == 0u);
                        if (storeZ && tileIter > 0u) {
                            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                        }
                        // Element → AivFree → StoreZ(MTE2_MTE3) → Cast → tgt from float logits.
                        // Read tgt after Cast: scalar Element→float (esp. bf16) is rejected by bisheng.
                        // StoreZ before Cast so MTE3 ∥ Cast (both only read dzUb).
                        CopyLogitsElement(dzUb, gmLogit[slot + static_cast<uint64_t>(rowBegin) * kTileN], rows,
                            actualN);
                        if (!(params.logitAsZ != 0u && nTiles == 1u)) {
                            AscendC::CrossCoreSetFlag<2, PIPE_MTE2>(FlagAivFree(stage));
                        }
                        if (storeZ) {
                            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
                            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
                            StoreDzTile(gmZ, dzUb, zBase, rowBegin, rows, n0, actualN, params.v);
                            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                        }
                        CastLogitsFromElement(logits, dzUb, rows, actualN);
                        if (params.skipCe == 0u) {
                            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
                            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
                            int64_t nBegin = static_cast<int64_t>(n0);
                            for (uint32_t i = 0; i < rows; ++i) {
                                if (!valid[i] || got[i]) {
                                    continue;
                                }
                                int64_t y = lab[i];
                                if (y >= nBegin && y < nBegin + static_cast<int64_t>(actualN)) {
                                    tgt[i] = logits.GetValue(i * kTileN + static_cast<uint32_t>(y - nBegin));
                                    got[i] = true;
                                }
                            }
                            if ((rows & 1u) != 0) {
                                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
                                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
                                UpdateOddRowAt(logits, rows - 1u, actualN, oddM, oddS, scratch, brcbMax);
                            }
                            if (rowsEven > 0) {
                                OnlineMax(logits, maxTensor, preMax, rowsEven);
                                AscendC::Adds(keepMax, maxTensor, 0.0f, rowsEven);
                                OnlineSum(logits, sumTensor, brcbMax, preMax, preSum, maxTensor, rowsEven);
                                AscendC::Adds(preMax, keepMax, 0.0f, rowsEven);
                                AscendC::Adds(preSum, sumTensor, 0.0f, rowsEven);
                            }
                        }
                    } else if (!(params.logitAsZ != 0u && nTiles == 1u)) {
                        AscendC::CrossCoreSetFlag<2, PIPE_MTE2>(FlagAivFree(stage));
                    }
                    ++tileIter;
                }
                if (params.rematZ == 0u && params.logitAsZ == 0u && rows > 0 && tileIter > 0u) {
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                }

                if (params.skipCe == 0u && rows > 0) {
                    if ((rows & 1u) != 0) {
                        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
                        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
                        preMax.SetValue(rows - 1u, oddM);
                        preSum.SetValue(rows - 1u, oddS);
                    }
                }

                uint64_t dhBase = DhAccBaseFloats(nSplit > 1u ? mt : core, kTileM, params.h, nSplit, ni);
                // nSplit: publish state + zero each sibling's private dhAcc, then ONE SyncAll.
                if (nSplit > 1u) {
                    if (params.skipCe == 0u && rows > 0) {
                        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                        AscendC::DataCopyPad(gmState[static_cast<uint64_t>(core) * kTileM + rowBegin], preMax,
                            {1, static_cast<uint32_t>(rows * sizeof(float)), 0, 0, 0});
                        AscendC::DataCopyPad(
                            gmState[static_cast<uint64_t>(params.aicNum) * kTileM +
                                    static_cast<uint64_t>(core) * kTileM + rowBegin],
                            preSum, {1, static_cast<uint32_t>(rows * sizeof(float)), 0, 0, 0});
                        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
                    }
                    if (rows > 0) {
                        AscendC::Duplicate(logits, 0.0f, rows * kTileH);
                        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                        for (uint32_t ht = 0; ht < hTiles; ++ht) {
                            uint32_t h0 = ht * kTileH;
                            uint32_t actualH = h0 + kTileH <= params.h ? kTileH : params.h - h0;
                            StoreDhTile(gmDhAcc, logits, dhBase, rowBegin, rows, h0, actualH, params.h);
                        }
                        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
                    }
                    AscendC::SyncAll();
                }
                if (params.skipCe == 0u && nSplit > 1u) {
                    if (rows > 0) {
                        // logits UB: [nSplit][kHalfM] max | [nSplit][kHalfM] sum (nSplit≤4, kHalfM≤64).
                        AscendC::LocalTensor<float> mBuf = logits;
                        AscendC::LocalTensor<float> sBuf = logits[nSplit * kHalfM];
                        AscendC::DataCopyPadExtParams<float> pad{false, 0, 0, 0.0f};
                        for (uint32_t c = 0; c < nSplit; ++c) {
                            uint32_t sib = mt + c * mTiles;
                            AscendC::DataCopyExtParams cp{1, static_cast<uint32_t>(rows * sizeof(float)), 0, 0, 0};
                            AscendC::DataCopyPad(mBuf[c * kHalfM],
                                gmState[static_cast<uint64_t>(sib) * kTileM + rowBegin], cp, pad);
                            AscendC::DataCopyPad(sBuf[c * kHalfM],
                                gmState[static_cast<uint64_t>(params.aicNum) * kTileM +
                                        static_cast<uint64_t>(sib) * kTileM + rowBegin],
                                cp, pad);
                        }
                        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
                        // Fold siblings with vector Max/Sub/Exp/Mul/Add (nSplit=2..4; no per-row Get/Set).
                        AscendC::LocalTensor<float> t0 = keepMax;
                        AscendC::LocalTensor<float> t1 = maxTensor;
                        AscendC::Adds(preMax, mBuf, 0.0f, rows);
                        AscendC::Adds(preSum, sBuf, 0.0f, rows);
                        AscendC::PipeBarrier<PIPE_V>();
                        for (uint32_t c = 1; c < nSplit; ++c) {
                            AscendC::Max(t1, preMax, mBuf[c * kHalfM], rows);
                            AscendC::PipeBarrier<PIPE_V>();
                            AscendC::Sub(t0, preMax, t1, rows);
                            AscendC::Sub(preMax, mBuf[c * kHalfM], t1, rows);
                            AscendC::PipeBarrier<PIPE_V>();
                            AscendC::Exp(t0, t0, rows);
                            AscendC::Exp(preMax, preMax, rows);
                            AscendC::PipeBarrier<PIPE_V>();
                            AscendC::Mul(t0, preSum, t0, rows);
                            AscendC::Mul(preMax, sBuf[c * kHalfM], preMax, rows);
                            AscendC::PipeBarrier<PIPE_V>();
                            AscendC::Add(preSum, t0, preMax, rows);
                            AscendC::Adds(preMax, t1, 0.0f, rows);
                            AscendC::PipeBarrier<PIPE_V>();
                        }
                    }
                }

                if (params.skipCe == 0u && rows > 0) {
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                    // Only one N-sibling writes max/sum outputs (P3: skipMaxSum skips GM dump).
                    if (params.skipMaxSum == 0u && (nSplit == 1u || ni == 0u)) {
                        AscendC::DataCopyPad(gmMaxOut[m0 + rowBegin], preMax,
                            {1, static_cast<uint32_t>(rows * sizeof(float)), 0, 0, 0});
                        AscendC::DataCopyPad(gmSumOut[m0 + rowBegin], preSum,
                            {1, static_cast<uint32_t>(rows * sizeof(float)), 0, 0, 0});
                    }
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                    // Vector Ln + masked nll reduce (avoid per-row GetValue into acc).
                    AscendC::Ln(keepMax, preSum, rows);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Add(maxTensor, preMax, keepMax, rows);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Duplicate(sumTensor, 0.0f, rows);
                    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
                    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
                    for (uint32_t i = 0; i < rows; ++i) {
                        if (valid[i] && got[i]) {
                            sumTensor.SetValue(i, tgt[i]);
                        }
                    }
                    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID2);
                    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID2);
                    AscendC::Sub(maxTensor, maxTensor, sumTensor, rows);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
                    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
                    for (uint32_t i = 0; i < rows; ++i) {
                        if (!valid[i] || !got[i]) {
                            maxTensor.SetValue(i, 0.0f);
                        }
                    }
                    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID2);
                    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID2);
                    AscendC::WholeReduceSum(scratch, maxTensor, static_cast<uint64_t>(rows), 1, 1, 1, 8);
                    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID3);
                    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID3);
                    acc += scratch.GetValue(0);
                }

                // dhAcc already zeroed + SyncAll'd with nSplit merge barrier above.
                uint64_t dzCore = static_cast<uint64_t>(core) * kStages * kTileM * kTileN;
                uint32_t localTiles = 0;
                for (uint32_t nt = ni; nt < nTiles; nt += ntStep) {
                    ++localTiles;
                }
                tileIter = 0;
                if (params.rematZ != 0u) {
                    // RematZ: Wait AIC remat into logit banks; no ZFull LoadZ.
                    for (uint32_t nt = ni; nt < nTiles; nt += ntStep) {
                        uint32_t n0 = nt * kTileN;
                        uint32_t actualN = n0 + kTileN <= params.v ? kTileN : params.v - n0;
                        uint32_t bank = tileIter & 1u;
                        uint64_t dzSlot = dzCore + static_cast<uint64_t>(bank) * kTileM * kTileN;
                        uint64_t slot = (static_cast<uint64_t>(core) * kStages + bank) * kTileM * kTileN;
                        AscendC::CrossCoreWaitFlag(FlagRemat(bank));
                        if (rows > 0) {
                            CopyLogits(logits, dzUb, gmLogit[slot + static_cast<uint64_t>(rowBegin) * kTileN], rows,
                                actualN);
                            BuildDz(logits, dzUb, preMax, preSum, brcbMax, keepMax, valid, lab, rows, actualN, n0,
                                invAlpha);
                            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                            uint32_t dzCount =
                                ((rows * kTileN * sizeof(Element) + 31u) / 32u) * 32u / sizeof(Element);
                            AscendC::DataCopy(gmDz[dzSlot + static_cast<uint64_t>(rowBegin) * kTileN], dzUb, dzCount);
                            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
                            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
                        }
                        AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(FlagAivFree(bank));
                        ++tileIter;
                    }
                } else if (params.logitAsZ != 0u) {
                    // logitAsZ: Pass2 rereads Pass1 logit GM (SingleN UB reuse when localTiles==1).
                    for (uint32_t nt = ni; nt < nTiles; nt += ntStep) {
                        uint32_t n0 = nt * kTileN;
                        uint32_t actualN = n0 + kTileN <= params.v ? kTileN : params.v - n0;
                        uint32_t bank = tileIter & (kStages - 1u);
                        uint64_t dzSlot = dzCore + static_cast<uint64_t>(bank) * kTileM * kTileN;
                        uint64_t slot = (static_cast<uint64_t>(core) * kStages + bank) * kTileM * kTileN;
                        if (rows > 0) {
                            if (localTiles == 1u && (rows & 1u) == 0u && actualN == kTileN) {
                                BuildDzFromExp(logits, dzUb, preSum, brcbMax, keepMax, valid, lab, rows, actualN, n0,
                                    invAlpha);
                            } else {
                                CopyLogits(logits, dzUb, gmLogit[slot + static_cast<uint64_t>(rowBegin) * kTileN],
                                    rows, actualN);
                                BuildDz(logits, dzUb, preMax, preSum, brcbMax, keepMax, valid, lab, rows, actualN, n0,
                                    invAlpha);
                            }
                            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                            uint32_t dzCount =
                                ((rows * kTileN * sizeof(Element) + 31u) / 32u) * 32u / sizeof(Element);
                            AscendC::DataCopy(gmDz[dzSlot + static_cast<uint64_t>(rowBegin) * kTileN], dzUb, dzCount);
                            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
                            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
                        }
                        AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(FlagAivFree(bank));
                        ++tileIter;
                    }
                } else {
                    for (uint32_t nt = ni; nt < nTiles; nt += ntStep) {
                        uint32_t n0 = nt * kTileN;
                        uint32_t actualN = n0 + kTileN <= params.v ? kTileN : params.v - n0;
                        uint32_t bank = tileIter & (kStages - 1u);
                        uint64_t dzSlot = dzCore + static_cast<uint64_t>(bank) * kTileM * kTileN;
                        uint64_t slot = (static_cast<uint64_t>(core) * kStages + bank) * kTileM * kTileN;
                        if (tileIter >= kStages) {
                            AscendC::CrossCoreWaitFlag(FlagTemp(bank));
                        }
                        (void)slot;
                        if (rows > 0) {
                            LoadZAsLogits(logits, dzUb, gmZ, zBase, rowBegin, rows, n0, actualN, params.v);
                            // skipCe: reuse Element Z as fake dZ (same HBM traffic as BuildDz store).
                            if (params.skipCe == 0u) {
                                BuildDz(logits, dzUb, preMax, preSum, brcbMax, keepMax, valid, lab, rows, actualN, n0,
                                    invAlpha);
                            }
                            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                            uint32_t dzCount =
                                ((rows * kTileN * sizeof(Element) + 31u) / 32u) * 32u / sizeof(Element);
                            AscendC::DataCopy(gmDz[dzSlot + static_cast<uint64_t>(rowBegin) * kTileN], dzUb, dzCount);
                            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
                            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
                        }
                        AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(FlagAivFree(bank));
                        ++tileIter;
                    }
                }
                // Deterministic: wait AIC FlagTemp, ordered nSplit merge into si=0, Cast → gmDH.
                {
                    uint32_t pending = localTiles < kStages ? localTiles : kStages;
                    for (uint32_t i = 0; i < pending; ++i) {
                        uint32_t bank = (localTiles - pending + i) & (kStages - 1u);
                        AscendC::CrossCoreWaitFlag(FlagTemp(bank));
                    }
                    // One SyncAll for all cores (incl. idle); leader merges then casts — no extra barrier.
                    if (nSplit > 1u) {
                        AscendC::SyncAll();
                    }
                    if (rows > 0 && (nSplit == 1u || ni == 0u)) {
                        uint64_t dhDst = DhAccBaseFloats(nSplit > 1u ? mt : core, kTileM, params.h, nSplit, 0);
                        if (nSplit > 1u) {
                            // Leader si=0: merge sibling partials in ascending si (FP32 Add).
                            constexpr uint32_t kMergeH = kTileH / 2u;
                            for (uint32_t si = 1u; si < nSplit; ++si) {
                                uint64_t dhSrc = DhAccBaseFloats(mt, kTileM, params.h, nSplit, si);
                                for (uint32_t ht = 0; ht < hTiles; ++ht) {
                                    uint32_t h0 = ht * kTileH;
                                    uint32_t actualH = h0 + kTileH <= params.h ? kTileH : params.h - h0;
                                    for (uint32_t hoff = 0; hoff < actualH; hoff += kMergeH) {
                                        uint32_t chunk = (hoff + kMergeH <= actualH) ? kMergeH : (actualH - hoff);
                                        uint32_t cols = rows * chunk;
                                        AscendC::LocalTensor<float> ubDst = logits;
                                        AscendC::LocalTensor<float> ubSrc = logits[cols];
                                        LoadDhTile(ubDst, gmDhAcc, dhDst, rowBegin, rows, h0 + hoff, chunk, params.h);
                                        LoadDhTile(ubSrc, gmDhAcc, dhSrc, rowBegin, rows, h0 + hoff, chunk, params.h);
                                        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                                        AscendC::Add(ubDst, ubDst, ubSrc, cols);
                                        AscendC::PipeBarrier<PIPE_V>();
                                        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                                        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                                        StoreDhTile(gmDhAcc, ubDst, dhDst, rowBegin, rows, h0 + hoff, chunk, params.h);
                                        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
                                        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
                                    }
                                }
                            }
                        }
                        for (uint32_t ht = 0; ht < hTiles; ++ht) {
                            uint32_t h0 = ht * kTileH;
                            uint32_t actualH = h0 + kTileH <= params.h ? kTileH : params.h - h0;
                            LoadDhTile(logits, gmDhAcc, dhDst, rowBegin, rows, h0, actualH, params.h);
                            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                            AscendC::Cast(dzUb, logits, AscendC::RoundMode::CAST_RINT, rows * kTileH);
                            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
                            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
                            StoreDhElem(gmDH, dzUb, static_cast<uint64_t>(m0 + rowBegin) * params.h + h0, rows,
                                actualH, params.h);
                            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);
                            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);
                        }
                    }
                }
            }
        } else if (nSplit > 1u) {
            // Idle: match active — merge+clear folded into one SyncAll, then store barrier.
            AscendC::SyncAll(); // after Pass1 publish+clear
            AscendC::SyncAll(); // before dH store
        }

        AscendC::Duplicate(scratch, 0.0f, kPartialStride);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
        // Deterministic loss: private partial + SyncAll + core0 fixed-index reduce (no AtomicAdd).
        scratch.SetValue(0, acc);
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::DataCopy(gmPartial[(core * kStages + sub) * kPartialStride], scratch, kPartialStride);
        AscendC::SyncAll();
        if (core == 0 && sub == 0) {
            uint32_t nPartial = params.aicNum * kStages;
            AscendC::DataCopy(logits, gmPartial, nPartial * kPartialStride);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
            float total = 0.0f;
            for (uint32_t i = 0; i < nPartial; ++i) {
                total += logits.GetValue(i * kPartialStride);
            }
            scratch.SetValue(0, total / params.alpha);
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
            AscendC::DataCopyPad(gmLoss, scratch, {1, static_cast<uint32_t>(sizeof(float)), 0, 0, 0});
        }
    }


private:
    CATLASS_DEVICE
    static void StoreDzTile(AscendC::GlobalTensor<Element> gmZ, AscendC::LocalTensor<Element>& ub, uint64_t zBase,
        uint32_t rowBegin, uint32_t rows, uint32_t n0, uint32_t actualN, uint32_t /*v*/)
    {
        // Tile-major: [nTile][TileM][TileN] within stripe (r029 P2).
        uint32_t nt = n0 / kTileN;
        uint64_t tileBase = zBase + (static_cast<uint64_t>(nt) * kTileM + rowBegin) * kTileN;
        AscendC::GlobalTensor<Element> dst = gmZ[tileBase];
        if (actualN == kTileN) {
            AscendC::DataCopy(dst, ub, rows * kTileN);
            return;
        }
        bool srcAligned = ((kTileN - actualN) * sizeof(Element)) % 32u == 0;
        if (srcAligned) {
            // UB→GM: srcStride=UB gap (32B blocks), dstStride=GM gap (bytes) within TileN-pitched rows.
            uint32_t srcGapBlocks = ((kTileN - actualN) * sizeof(Element)) / 32u;
            AscendC::DataCopyExtParams params{static_cast<uint16_t>(rows),
                static_cast<uint32_t>(actualN * sizeof(Element)), srcGapBlocks,
                static_cast<uint32_t>((kTileN - actualN) * sizeof(Element)), 0};
            AscendC::DataCopyPad(dst, ub, params);
            return;
        }
        for (uint32_t r = 0; r < rows; ++r) {
            AscendC::DataCopyPad(dst[static_cast<uint64_t>(r) * kTileN], ub[r * kTileN],
                {1, static_cast<uint32_t>(actualN * sizeof(Element)), 0, 0, 0});
        }
    }

    CATLASS_DEVICE
    static void LoadZAsLogits(AscendC::LocalTensor<float>& logits, AscendC::LocalTensor<Element>& dzUb,
        AscendC::GlobalTensor<Element> gmZ, uint64_t zBase, uint32_t rowBegin, uint32_t rows, uint32_t n0,
        uint32_t actualN, uint32_t /*v*/)
    {
        // Prior BuildDz Exp mutates logits on PIPE_V; drain before MTE2 refill.
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
        uint32_t nt = n0 / kTileN;
        uint64_t tileBase = zBase + (static_cast<uint64_t>(nt) * kTileM + rowBegin) * kTileN;
        AscendC::GlobalTensor<Element> src = gmZ[tileBase];
        if (actualN == kTileN) {
            AscendC::DataCopy(dzUb, src, rows * kTileN);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::Cast(logits, dzUb, AscendC::RoundMode::CAST_NONE, rows * kTileN);
            return;
        }
        const Element kZero = ElementZero();
        AscendC::Duplicate(dzUb, kZero, rows * kTileN);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
        bool dstAligned = ((kTileN - actualN) * sizeof(Element)) % 32u == 0;
        if (dstAligned) {
            // GM→UB: srcStride=GM gap (bytes) across TileN-pitched rows, dstStride=UB gap (32B).
            uint32_t dstGapBlocks = ((kTileN - actualN) * sizeof(Element)) / 32u;
            AscendC::DataCopyExtParams params{static_cast<uint16_t>(rows),
                static_cast<uint32_t>(actualN * sizeof(Element)),
                static_cast<uint32_t>((kTileN - actualN) * sizeof(Element)), dstGapBlocks, 0};
            AscendC::DataCopyPadExtParams<Element> pad{false, 0, 0, kZero};
            AscendC::DataCopyPad(dzUb, src, params, pad);
        } else {
            for (uint32_t r = 0; r < rows; ++r) {
                AscendC::DataCopyPad(dzUb[r * kTileN], src[static_cast<uint64_t>(r) * kTileN],
                    {1, static_cast<uint32_t>(actualN * sizeof(Element)), 0, 0, 0},
                    {false, 0, 0, kZero});
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::Cast(logits, dzUb, AscendC::RoundMode::CAST_NONE, rows * kTileN);
        AscendC::PipeBarrier<PIPE_V>();
        // BuildDz Exp spans TileN — pad cols must be kPadLogit, not 0.
        FillPadLogit(logits, rows, actualN);
    }

    CATLASS_DEVICE
    static void LoadDhTile(AscendC::LocalTensor<float>& ub, AscendC::GlobalTensor<float> gmDhAcc, uint64_t dhBase,
        uint32_t rowBegin, uint32_t rows, uint32_t h0, uint32_t actualH, uint32_t h)
    {
        AscendC::GlobalTensor<float> src = gmDhAcc[dhBase + static_cast<uint64_t>(rowBegin) * h + h0];
        if (actualH == kTileH && h == kTileH) {
            AscendC::DataCopy(ub, src, rows * kTileH);
            return;
        }
        uint32_t dstGapBlocks = ((kTileH - actualH) * sizeof(float)) / 32u;
        AscendC::DataCopyExtParams params{static_cast<uint16_t>(rows),
            static_cast<uint32_t>(actualH * sizeof(float)),
            static_cast<uint32_t>((h - actualH) * sizeof(float)), dstGapBlocks, 0};
        AscendC::DataCopyPadExtParams<float> pad{false, 0, 0, 0.0f};
        AscendC::DataCopyPad(ub, src, params, pad);
    }

    CATLASS_DEVICE
    static void StoreDhTile(AscendC::GlobalTensor<float> gmDhAcc, AscendC::LocalTensor<float>& ub, uint64_t dhBase,
        uint32_t rowBegin, uint32_t rows, uint32_t h0, uint32_t actualH, uint32_t h)
    {
        AscendC::GlobalTensor<float> dst = gmDhAcc[dhBase + static_cast<uint64_t>(rowBegin) * h + h0];
        if (actualH == kTileH && h == kTileH) {
            AscendC::DataCopy(dst, ub, rows * kTileH);
            return;
        }
        uint32_t srcGapBlocks = ((kTileH - actualH) * sizeof(float)) / 32u;
        AscendC::DataCopyExtParams params{static_cast<uint16_t>(rows),
            static_cast<uint32_t>(actualH * sizeof(float)), srcGapBlocks,
            static_cast<uint32_t>((h - actualH) * sizeof(float)), 0};
        AscendC::DataCopyPad(dst, ub, params);
    }

    CATLASS_DEVICE
    static void StoreDhElem(AscendC::GlobalTensor<Element> gmDH, AscendC::LocalTensor<Element>& ub, uint64_t gmOffset,
        uint32_t rows, uint32_t actualH, uint32_t h)
    {
        AscendC::GlobalTensor<Element> dst = gmDH[gmOffset];
        if (actualH == kTileH && h == kTileH) {
            AscendC::DataCopy(dst, ub, rows * kTileH);
            return;
        }
        bool srcAligned = ((kTileH - actualH) * sizeof(Element)) % 32u == 0;
        if (srcAligned) {
            uint32_t srcGapBlocks = ((kTileH - actualH) * sizeof(Element)) / 32u;
            AscendC::DataCopyExtParams params{static_cast<uint16_t>(rows),
                static_cast<uint32_t>(actualH * sizeof(Element)), srcGapBlocks,
                static_cast<uint32_t>((h - actualH) * sizeof(Element)), 0};
            AscendC::DataCopyPad(dst, ub, params);
            return;
        }
        for (uint32_t r = 0; r < rows; ++r) {
            AscendC::DataCopyPad(dst[static_cast<uint64_t>(r) * h], ub[r * kTileH],
                {1, static_cast<uint32_t>(actualH * sizeof(Element)), 0, 0, 0});
        }
    }

    // GM → Element UB only (no Cast). Caller may AivFree immediately after for CE∥GEMM.
    CATLASS_DEVICE
    static void CopyLogitsElement(AscendC::LocalTensor<Element>& dzUb, AscendC::GlobalTensor<Element> gmRows,
        uint32_t rows, uint32_t actualN)
    {
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
        if (actualN == kTileN) {
            AscendC::DataCopy(dzUb, gmRows, rows * kTileN);
            return;
        }
        const Element kZero = ElementZero();
        AscendC::Duplicate(dzUb, kZero, rows * kTileN);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        bool dstAligned = ((kTileN - actualN) * sizeof(Element)) % 32u == 0;
        if (dstAligned) {
            // GM→UB: srcStride=GM gap (bytes) across TileN-pitched rows, dstStride=UB gap (32B).
            // srcStride=0 made row r+1 read pad cols of row r (V=16 → max=0,sum=16 on odd rows).
            uint32_t dstGapBlocks = ((kTileN - actualN) * sizeof(Element)) / 32u;
            AscendC::DataCopyExtParams params{static_cast<uint16_t>(rows),
                static_cast<uint32_t>(actualN * sizeof(Element)),
                static_cast<uint32_t>((kTileN - actualN) * sizeof(Element)), dstGapBlocks, 0};
            AscendC::DataCopyPadExtParams<Element> pad{false, 0, 0, kZero};
            AscendC::DataCopyPad(dzUb, gmRows, params, pad);
        } else {
            for (uint32_t r = 0; r < rows; ++r) {
                AscendC::DataCopyPad(dzUb[r * kTileN], gmRows[r * kTileN],
                    {1, static_cast<uint32_t>(actualN * sizeof(Element)), 0, 0, 0},
                    {false, 0, 0, kZero});
            }
        }
    }

    CATLASS_DEVICE
    static void CastLogitsFromElement(AscendC::LocalTensor<float>& logits, AscendC::LocalTensor<Element>& dzUb,
        uint32_t rows, uint32_t actualN)
    {
        // Caller drains MTE3 if StoreZ used the same Element UB.
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        if (actualN == kTileN) {
            AscendC::Cast(logits, dzUb, AscendC::RoundMode::CAST_NONE, rows * kTileN);
            return;
        }
        AscendC::Duplicate(logits, kPadLogit, rows * kTileN);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(logits, dzUb, AscendC::RoundMode::CAST_NONE, rows * kTileN);
        AscendC::PipeBarrier<PIPE_V>();
        // Cast of zero-padded Element cols → 0; restore kPadLogit via Duplicate (aligned) / scalar tail.
        FillPadLogit(logits, rows, actualN);
    }

    CATLASS_DEVICE
    static void CopyLogits(AscendC::LocalTensor<float>& logits, AscendC::LocalTensor<Element>& dzUb,
        AscendC::GlobalTensor<Element> gmRows, uint32_t rows, uint32_t actualN)
    {
        // Pass2 path: Element load + Cast.
        CopyLogitsElement(dzUb, gmRows, rows, actualN);
        CastLogitsFromElement(logits, dzUb, rows, actualN);
    }

    // Pad cols with kPadLogit. Prefer Duplicate when float offset 32B-aligned (actualN%8==0).
    CATLASS_DEVICE
    static void FillPadLogit(AscendC::LocalTensor<float>& logits, uint32_t rows, uint32_t actualN)
    {
        if (actualN >= kTileN) {
            return;
        }
        uint32_t pad = kTileN - actualN;
        if ((actualN & 7u) == 0u) {
            for (uint32_t r = 0; r < rows; ++r) {
                AscendC::Duplicate(logits[r * kTileN + actualN], kPadLogit, pad);
            }
            AscendC::PipeBarrier<PIPE_V>();
            return;
        }
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
        for (uint32_t r = 0; r < rows; ++r) {
            for (uint32_t c = actualN; c < kTileN; ++c) {
                logits.SetValue(r * kTileN + c, kPadLogit);
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
    }

    // Zero pad cols (BuildDz). Same alignment rule as FillPadLogit.
    // Caller must have drained PIPE_V→S before entry when using the scalar tail path.
    CATLASS_DEVICE
    static void FillPadZero(AscendC::LocalTensor<float>& logits, uint32_t rows, uint32_t actualN, bool const* valid)
    {
        if (actualN >= kTileN) {
            return;
        }
        uint32_t pad = kTileN - actualN;
        if ((actualN & 7u) == 0u) {
            AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID2);
            for (uint32_t r = 0; r < rows; ++r) {
                if (!valid[r]) {
                    continue;
                }
                AscendC::Duplicate(logits[r * kTileN + actualN], 0.0f, pad);
            }
            AscendC::PipeBarrier<PIPE_V>();
            return;
        }
        for (uint32_t r = 0; r < rows; ++r) {
            if (!valid[r]) {
                continue;
            }
            for (uint32_t c = actualN; c < kTileN; ++c) {
                logits.SetValue(r * kTileN + c, 0.0f);
            }
        }
    }

    CATLASS_DEVICE
    static void UpdateOddRowAt(AscendC::LocalTensor<float>& logits, uint32_t row, uint32_t actualN, float& oddM,
        float& oddS, AscendC::LocalTensor<float>& scratch, AscendC::LocalTensor<float>& brcbMax)
    {
        // Pad cols already kPadLogit. In-place Sub/Exp on the odd row (Pass2 reloads Z; even rows untouched).
        AscendC::LocalTensor<float> rowZ = logits[row * kTileN];
        AscendC::WholeReduceMax(scratch, rowZ, static_cast<uint64_t>(kDataPerRepeat), 4, 1, 1, 8);
        AscendC::PipeBarrier<PIPE_V>();
        uint64_t dupMask[2] = {0b1010101010101010101010101010101010101010101010101010101010101010u, 0};
        AscendC::Duplicate(scratch.template ReinterpretCast<int32_t>(), kNegInfBits, dupMask, 1, 1, 8);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::BlockReduceMax(scratch, scratch, 1, static_cast<uint64_t>(kDataPerRepeat), 1, 1, 8);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID3);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID3);
        float tileMax = scratch.GetValue(0);
        float newMax = oddM > tileMax ? oddM : tileMax;

        AscendC::Duplicate(scratch, newMax, 8);
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
        AscendC::Brcb(brcbMax, scratch, 1, {1, 8});
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::BinaryRepeatParams rp{1, 1, 0, 32, 32, 1};
        AscendC::Sub(rowZ, rowZ, brcbMax, static_cast<uint64_t>(kDataPerRepeat), 1, rp);
        AscendC::Sub(rowZ[kDataPerRepeat], rowZ[kDataPerRepeat], brcbMax,
            static_cast<uint64_t>(kDataPerRepeat), 1, rp);
        AscendC::Sub(rowZ[kDataPerRepeat * 2], rowZ[kDataPerRepeat * 2], brcbMax,
            static_cast<uint64_t>(kDataPerRepeat), 1, rp);
        AscendC::Sub(rowZ[kDataPerRepeat * 3], rowZ[kDataPerRepeat * 3], brcbMax,
            static_cast<uint64_t>(kDataPerRepeat), 1, rp);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Exp(rowZ, rowZ, kTileN);
        AscendC::PipeBarrier<PIPE_V>();
        int32_t halfRepeat = 2;
        AscendC::WholeReduceSum(scratch, rowZ, static_cast<uint64_t>(kDataPerRepeat), halfRepeat, 2, 1, 8);
        AscendC::WholeReduceSum(scratch[halfRepeat * 2], rowZ[halfRepeat * kDataPerRepeat],
            static_cast<uint64_t>(kDataPerRepeat), halfRepeat, 2, 1, 8);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::WholeReduceSum(scratch, scratch, static_cast<uint64_t>(8), 1, 1, 1, 1);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID3);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID3);
        float tileSum = scratch.GetValue(0);

        float scale = 0.0f;
        if (oddS != 0.0f) {
            scratch.SetValue(0, oddM - newMax);
            for (uint32_t i = 1; i < 8; ++i) {
                scratch.SetValue(i, -80.0f);
            }
            AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
            AscendC::Exp(scratch, scratch, 8);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID3);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID3);
            scale = scratch.GetValue(0);
        }
        oddS = oddS * scale + tileSum;
        oddM = newMax;
        (void)actualN;
    }

    // logits already hold exp(z-m) from OnlineSum (SingleN even-row full tile).
    // brcbMax/keepMax: same Brcb-scale scratch as BuildDz (caller passes reduce temps).
    CATLASS_DEVICE
    static void BuildDzFromExp(AscendC::LocalTensor<float>& logits, AscendC::LocalTensor<Element>& dzUb,
        AscendC::LocalTensor<float>& preSum, AscendC::LocalTensor<float>& brcbMax,
        AscendC::LocalTensor<float>& keepMax, bool const* valid, int64_t const* lab, uint32_t rows, uint32_t actualN,
        uint32_t n0, float invAlpha)
    {
        PackDzRowScale(keepMax, preSum, valid, rows, invAlpha);
        uint8_t repeatSub = static_cast<uint8_t>(rows);
        AscendC::BinaryRepeatParams rp{1, 1, 0, 32, 32, 1};
        AscendC::Brcb(brcbMax, keepMax, static_cast<uint8_t>((rows + 7) / 8), {1, 8});
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(logits, logits, brcbMax, static_cast<uint64_t>(kDataPerRepeat), repeatSub, rp);
        AscendC::Mul(logits[kDataPerRepeat], logits[kDataPerRepeat], brcbMax,
            static_cast<uint64_t>(kDataPerRepeat), repeatSub, rp);
        AscendC::Mul(logits[kDataPerRepeat * 2], logits[kDataPerRepeat * 2], brcbMax,
            static_cast<uint64_t>(kDataPerRepeat), repeatSub, rp);
        AscendC::Mul(logits[kDataPerRepeat * 3], logits[kDataPerRepeat * 3], brcbMax,
            static_cast<uint64_t>(kDataPerRepeat), repeatSub, rp);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
        // Sparse onehot subtract — inherently per-hit scalar (≤1 col / row).
        for (uint32_t r = 0; r < rows; ++r) {
            if (!valid[r]) {
                continue;
            }
            int64_t y = lab[r];
            int64_t nBegin = static_cast<int64_t>(n0);
            if (y >= nBegin && y < nBegin + static_cast<int64_t>(actualN)) {
                uint32_t col = static_cast<uint32_t>(y - nBegin);
                float v = logits.GetValue(r * kTileN + col);
                logits.SetValue(r * kTileN + col, v - invAlpha);
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID2);
        AscendC::Cast(dzUb, logits, AscendC::RoundMode::CAST_RINT, rows * kTileN);
    }

    // keepMax[r] = valid[r] ? invAlpha / preSum[r] : 0  via vector Div + sparse clear.
    CATLASS_DEVICE
    static void PackDzRowScale(AscendC::LocalTensor<float>& keepMax, AscendC::LocalTensor<float>& preSum,
        bool const* valid, uint32_t rows, float invAlpha)
    {
        AscendC::Duplicate(keepMax, invAlpha, rows);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Div(keepMax, keepMax, preSum, rows);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
        for (uint32_t r = 0; r < rows; ++r) {
            if (!valid[r]) {
                keepMax.SetValue(r, 0.0f);
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID2);
    }

    CATLASS_DEVICE
    static void BuildDz(AscendC::LocalTensor<float>& logits, AscendC::LocalTensor<Element>& dzUb,
        AscendC::LocalTensor<float>& preMax, AscendC::LocalTensor<float>& preSum,
        AscendC::LocalTensor<float>& brcbMax, AscendC::LocalTensor<float>& keepMax, bool const* valid,
        int64_t const* lab, uint32_t rows, uint32_t actualN, uint32_t n0, float invAlpha)
    {
        // dZ = (exp(z - m) / s) / alpha - onehot/alpha  on valid rows; else 0.
        AscendC::Brcb(brcbMax, preMax, static_cast<uint8_t>((rows + 7) / 8), {1, 8});
        AscendC::PipeBarrier<PIPE_V>();
        uint8_t repeatSub = static_cast<uint8_t>(rows);
        AscendC::BinaryRepeatParams rp{1, 1, 0, 32, 32, 1};
        AscendC::Sub(logits, logits, brcbMax, static_cast<uint64_t>(kDataPerRepeat), repeatSub, rp);
        AscendC::Sub(logits[kDataPerRepeat], logits[kDataPerRepeat], brcbMax, static_cast<uint64_t>(kDataPerRepeat),
            repeatSub, rp);
        AscendC::Sub(logits[kDataPerRepeat * 2], logits[kDataPerRepeat * 2], brcbMax,
            static_cast<uint64_t>(kDataPerRepeat), repeatSub, rp);
        AscendC::Sub(logits[kDataPerRepeat * 3], logits[kDataPerRepeat * 3], brcbMax,
            static_cast<uint64_t>(kDataPerRepeat), repeatSub, rp);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Exp(logits, logits, rows * kTileN);
        AscendC::PipeBarrier<PIPE_V>();
        PackDzRowScale(keepMax, preSum, valid, rows, invAlpha);
        AscendC::Brcb(brcbMax, keepMax, static_cast<uint8_t>((rows + 7) / 8), {1, 8});
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(logits, logits, brcbMax, static_cast<uint64_t>(kDataPerRepeat), repeatSub, rp);
        AscendC::Mul(logits[kDataPerRepeat], logits[kDataPerRepeat], brcbMax,
            static_cast<uint64_t>(kDataPerRepeat), repeatSub, rp);
        AscendC::Mul(logits[kDataPerRepeat * 2], logits[kDataPerRepeat * 2], brcbMax,
            static_cast<uint64_t>(kDataPerRepeat), repeatSub, rp);
        AscendC::Mul(logits[kDataPerRepeat * 3], logits[kDataPerRepeat * 3], brcbMax,
            static_cast<uint64_t>(kDataPerRepeat), repeatSub, rp);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
        // Pad zero: Duplicate when actualN%8==0; else scalar (misaligned Duplicate → 507015).
        FillPadZero(logits, rows, actualN, valid);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
        // Sparse onehot subtract — keep scalar (≤1 col / row).
        for (uint32_t r = 0; r < rows; ++r) {
            if (!valid[r]) {
                continue;
            }
            int64_t y = lab[r];
            if (y >= static_cast<int64_t>(n0) && y < static_cast<int64_t>(n0 + actualN)) {
                uint32_t col = static_cast<uint32_t>(y - static_cast<int64_t>(n0));
                logits.SetValue(r * kTileN + col, logits.GetValue(r * kTileN + col) - invAlpha);
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        AscendC::Cast(dzUb, logits, AscendC::RoundMode::CAST_RINT, rows * kTileN);
    }

    CATLASS_DEVICE
    static void OnlineMax(AscendC::LocalTensor<float>& logits, AscendC::LocalTensor<float>& maxTensor,
        AscendC::LocalTensor<float>& preMax, uint32_t rows)
    {
        int32_t repeatTimes = static_cast<int32_t>(rows * kTileN / kDataPerRepeat);
        if (repeatTimes > kMaxReduceRepeat) {
            int32_t first = (repeatTimes / 2 + 7) / 8 * 8;
            int32_t second = repeatTimes - first;
            AscendC::WholeReduceMax(maxTensor, logits, static_cast<uint64_t>(kDataPerRepeat), first, 1, 1, 8);
            AscendC::WholeReduceMax(maxTensor[first * 2], logits[first * kDataPerRepeat],
                static_cast<uint64_t>(kDataPerRepeat), second, 1, 1, 8);
        } else {
            AscendC::WholeReduceMax(maxTensor, logits, static_cast<uint64_t>(kDataPerRepeat), repeatTimes, 1, 1, 8);
        }
        AscendC::PipeBarrier<PIPE_V>();
        uint8_t dupRepeat = static_cast<uint8_t>((rows * 8 + kDataPerRepeat - 1) / kDataPerRepeat);
        uint64_t dupMask[2] = {0b1010101010101010101010101010101010101010101010101010101010101010u, 0};
        AscendC::Duplicate(maxTensor.template ReinterpretCast<int32_t>(), kNegInfBits, dupMask, dupRepeat, 1, 8);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::BlockReduceMax(maxTensor, maxTensor, dupRepeat, static_cast<uint64_t>(kDataPerRepeat), 1, 1, 8);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Max(maxTensor, maxTensor, preMax, rows);
    }

    CATLASS_DEVICE
    static void OnlineSum(AscendC::LocalTensor<float>& logits, AscendC::LocalTensor<float>& sumTensor,
        AscendC::LocalTensor<float>& brcbMax, AscendC::LocalTensor<float>& preMax,
        AscendC::LocalTensor<float>& preSum, AscendC::LocalTensor<float>& maxTensor, uint32_t rows)
    {
        uint8_t brcbRepeat = static_cast<uint8_t>((rows + 7) / 8);
        AscendC::Brcb(brcbMax, maxTensor, brcbRepeat, {1, 8});
        AscendC::Sub(preMax, preMax, maxTensor, rows);
        // Zero sum early: overlaps Brcb/Sub(preMax); drops a later PipeBarrier.
        AscendC::Duplicate(sumTensor, 0.0f, rows * 8);
        AscendC::PipeBarrier<PIPE_V>();
        uint8_t repeatSub = static_cast<uint8_t>(rows);
        AscendC::BinaryRepeatParams repeatParams{1, 1, 0, 32, 32, 1};
        AscendC::Sub(logits, logits, brcbMax, static_cast<uint64_t>(kDataPerRepeat), repeatSub, repeatParams);
        AscendC::Sub(logits[kDataPerRepeat], logits[kDataPerRepeat], brcbMax, static_cast<uint64_t>(kDataPerRepeat),
            repeatSub, repeatParams);
        AscendC::Sub(logits[kDataPerRepeat * 2], logits[kDataPerRepeat * 2], brcbMax,
            static_cast<uint64_t>(kDataPerRepeat), repeatSub, repeatParams);
        AscendC::Sub(logits[kDataPerRepeat * 3], logits[kDataPerRepeat * 3], brcbMax,
            static_cast<uint64_t>(kDataPerRepeat), repeatSub, repeatParams);
        // Exp(preMax) ∥ Exp(logits) — independent dst; Mul(preSum) only needs preMax.
        AscendC::Exp(preMax, preMax, rows);
        AscendC::Exp(logits, logits, rows * kTileN);
        AscendC::Mul(preSum, preSum, preMax, rows);
        AscendC::PipeBarrier<PIPE_V>();
        int32_t halfRepeat = static_cast<int32_t>(rows * 2);
        AscendC::WholeReduceSum(sumTensor, logits, static_cast<uint64_t>(kDataPerRepeat), halfRepeat, 2, 1, 8);
        AscendC::WholeReduceSum(sumTensor[halfRepeat * 2], logits[halfRepeat * kDataPerRepeat],
            static_cast<uint64_t>(kDataPerRepeat), halfRepeat, 2, 1, 8);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::WholeReduceSum(sumTensor, sumTensor, static_cast<uint64_t>(8), static_cast<int32_t>(rows), 1, 1, 1);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(sumTensor, preSum, sumTensor, rows);
    }
};

template <class Element, uint32_t TileM = kTileMDefault, bool kPreloadZ = true, bool kFullLoadH = true,
    bool kCallbackZ = false, bool kBatchZ = false>
CATLASS_GLOBAL void Launch(uint64_t hardwareSyncAddr, Params params)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    AscendC::SetSyncBaseAddr(hardwareSyncAddr);
    Kernel<Element, TileM, kPreloadZ, kFullLoadH, kCallbackZ, kBatchZ> op;
    op(params);
}

} // namespace chunkloss

#endif
