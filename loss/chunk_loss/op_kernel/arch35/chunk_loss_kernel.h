/**
 * ChunkLoss forward:
 *   Z = X W^T
 *   max_i / sum_i = online logsumexp state over V
 *   loss = sum_i (max_i + log(sum_i) - Z_{i,y_i}) / alpha   (ignore -> 0)
 *   dZ = (softmax(Z) - one_hot(y)) / alpha
 *   dH = dZ @ W
 *
 * Cube uses CATLASS BlockMmad on Ascend950/DAV_3510 (arch35 migration from arch22).
 * Pass1 streams V for online max/sum/loss and checkpoints Z(fp16) tiles.
 * Pass2 rebuilds dZ from checkpointed Z (no Z rematerialize GEMM), then
 * accumulates dH with BlockMmad + vector Add on dHAcc.
 */

#ifndef CHUNK_LOSS_KERNEL_ARCH35_H_
#define CHUNK_LOSS_KERNEL_ARCH35_H_

#ifndef K_MAX_SHAPE_DIM
#define K_MAX_SHAPE_DIM 0
#endif

#include <cstdint>

#include "catlass/catlass.hpp"
#include "catlass/arch/arch.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/coord.hpp"
#include "catlass/matrix_coord.hpp"
#include "catlass/gemm_coord.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/layout/layout.hpp"

namespace chunkloss {

constexpr uint32_t kTileM = 128;
constexpr uint32_t kTileN = 256;
constexpr uint32_t kTileH = 256;
constexpr uint32_t kStages = 2;
// round_004 (nobound-02): double-buffer Pass2 temp so AIV accumulate(nt) overlaps AIC H(nt+1).
constexpr uint32_t kTempBanks = 2;
// round_005 (catlass FullLoadA): Pass2 dH keeps dZ resident in L1 across H tiles (needLoadL1).
// round_008: AIC Fixpipe → dHAcc; nt>0 single-writer AtomicAdd (per-core private stripe, deterministic).
constexpr uint32_t kHalfM = kTileM / 2;
constexpr uint16_t kFlagAicDone = 5;
constexpr uint16_t kFlagAivFree0 = 6;
constexpr uint16_t kFlagAivFree1 = 7;
constexpr uint16_t kFlagTempReady = 8;
constexpr uint16_t kFlagAddDone = 9;
constexpr int32_t kNegInfBits = static_cast<int32_t>(0xFF800000);
constexpr float kPadLogit = -1.0e30f;
constexpr uint32_t kDataPerRepeat = 64;
constexpr int32_t kMaxReduceRepeat = 255;
constexpr uint32_t kPartialStride = 8;

CATLASS_HOST_DEVICE uint64_t LogitFloats(uint32_t aicNum)
{
    return static_cast<uint64_t>(aicNum) * kStages * kTileM * kTileN;
}

CATLASS_HOST_DEVICE uint64_t PartialFloats(uint32_t aicNum)
{
    return static_cast<uint64_t>(aicNum) * kStages * kPartialStride;
}

CATLASS_HOST_DEVICE uint64_t DhAccFloats(uint32_t aicNum, uint32_t h)
{
    return static_cast<uint64_t>(aicNum) * kTileM * h;
}

CATLASS_HOST_DEVICE uint32_t HTilesOf(uint32_t h)
{
    return (h + kTileH - 1u) / kTileH;
}

// Per-core temp: banks × hTiles × TileM × TileH (banks enable Pass2 AIC/AIV overlap).
CATLASS_HOST_DEVICE uint64_t TempDhFloats(uint32_t aicNum, uint32_t h)
{
    return static_cast<uint64_t>(aicNum) * kTempBanks * HTilesOf(h) * kTileM * kTileH;
}

CATLASS_HOST_DEVICE uint64_t ZFullElements(uint32_t aicNum, uint32_t v)
{
    return static_cast<uint64_t>(aicNum) * kTileM * v;
}

// Extra trailing args match arch22 bench / tiling call sites; ignored on arch35 (fixed TileM).
CATLASS_HOST_DEVICE uint64_t WorkspaceBytes(uint32_t aicNum, uint32_t h, uint32_t v, uint32_t elementBytes,
    uint32_t /*tileM*/ = kTileM, uint32_t /*m*/ = 0, uint32_t /*nSplit*/ = 1, uint32_t /*rematZ*/ = 0,
    uint32_t /*logitAsZ*/ = 0)
{
    uint64_t floats =
        LogitFloats(aicNum) + DhAccFloats(aicNum, h) + TempDhFloats(aicNum, h) + PartialFloats(aicNum);
    uint64_t zFull = ZFullElements(aicNum, v) * elementBytes;
    uint64_t dZ = static_cast<uint64_t>(aicNum) * kStages * kTileM * kTileN * elementBytes;
    return ((floats * sizeof(float) + zFull + dZ) + 511u) & ~static_cast<uint64_t>(511);
}

CATLASS_HOST_DEVICE uint64_t DhAccOffsetFloats(uint32_t aicNum)
{
    return LogitFloats(aicNum);
}

CATLASS_HOST_DEVICE uint64_t TempDhOffsetFloats(uint32_t aicNum, uint32_t h)
{
    return LogitFloats(aicNum) + DhAccFloats(aicNum, h);
}

CATLASS_HOST_DEVICE uint64_t PartialOffsetFloats(uint32_t aicNum, uint32_t h)
{
    return TempDhOffsetFloats(aicNum, h) + TempDhFloats(aicNum, h);
}

CATLASS_HOST_DEVICE uint64_t ZFullBytesOffset(uint32_t aicNum, uint32_t h)
{
    return (LogitFloats(aicNum) + DhAccFloats(aicNum, h) + TempDhFloats(aicNum, h) + PartialFloats(aicNum)) *
           sizeof(float);
}

CATLASS_HOST_DEVICE uint64_t DzBytesOffset(uint32_t aicNum, uint32_t h, uint32_t v, uint32_t elementBytes)
{
    return ZFullBytesOffset(aicNum, h) + ZFullElements(aicNum, v) * elementBytes;
}

// Host scenario stubs — arch35 keeps fixed TileM=128 / no N-split; fields exist so
// shared bench_chunk_loss.cpp and chunk_loss.cpp entry compile on dav-3510.
enum class Scenario : uint32_t {
    Small = 0,
    Mid = 1,
    Large = 2,
    Latency = 3,
    ShortV = 4,
    SingleN = 5,
    LargeLite = 6,
};

struct ScenarioCfg {
    Scenario scenario = Scenario::Large;
    uint32_t tileM = kTileM;
    uint32_t nSplit = 1;
    uint32_t rematZ = 0;
    bool preloadZ = true;
    bool fullLoadH = true;
    bool callbackZ = false;
    bool batchZ = false;
    bool logitAsZ = false;
};

CATLASS_HOST_DEVICE ScenarioCfg SelectScenario(uint32_t /*m*/, uint32_t /*h*/, uint32_t /*v*/, uint32_t /*aicNum*/)
{
    ScenarioCfg cfg;
    cfg.scenario = Scenario::Large;
    cfg.tileM = kTileM;
    cfg.nSplit = 1;
    cfg.rematZ = 0;
    cfg.preloadZ = true;
    cfg.fullLoadH = true;
    cfg.callbackZ = false;
    cfg.batchZ = false;
    cfg.logitAsZ = false;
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
    uint32_t nSplit;     // reserved (arch35: always 1)
    uint32_t rematZ;     // reserved
    uint32_t skipMaxSum; // reserved
    uint32_t logitAsZ;   // reserved
    uint32_t skipCe;     // reserved
    float alpha;
    int64_t ignoreIndex;
};

template <class Element>
class Kernel {
public:
    using ArchTag = Catlass::Arch::Ascend950;
    // arch35: MmadPingpong<Ascend950> (non-TLA). Preload/ShuffleK/FullLoadA = Stage6.
    using DispatchPolicyZ = Catlass::Gemm::MmadPingpong<ArchTag, true>;
    // Pass2 dH: MmadPingpong (FullLoadA TLA-only on 950; Stage6 to restore).
    using DispatchPolicyH = Catlass::Gemm::MmadPingpong<ArchTag, true>;
    using L1TileShapeZ = Catlass::GemmShape<kTileM, kTileN, 256>;
    using L0TileShapeZ = Catlass::GemmShape<kTileM, kTileN, 64>;
    using L1TileShapeH = Catlass::GemmShape<kTileM, kTileH, 256>;
    using L0TileShapeH = Catlass::GemmShape<kTileM, kTileH, 64>;
    using LayoutRow = Catlass::layout::RowMajor;
    using LayoutCol = Catlass::layout::ColumnMajor;
    using ATypeZ = Catlass::Gemm::GemmType<Element, LayoutRow>;
    using BTypeZ = Catlass::Gemm::GemmType<Element, LayoutCol>;
    using CTypeZ = Catlass::Gemm::GemmType<float, LayoutRow>;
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

    template <int32_t CORE_TYPE = g_coreType>
    CATLASS_DEVICE void operator()(Params const& params);

    template <>
    CATLASS_DEVICE void operator()<AscendC::AIC>(Params const& params)
    {
        Catlass::Arch::Resource<ArchTag> resource;

        AscendC::GlobalTensor<Element> gmX;
        AscendC::GlobalTensor<Element> gmW;
        AscendC::GlobalTensor<float> gmLogit;
        AscendC::GlobalTensor<Element> gmDz;
        AscendC::GlobalTensor<float> gmDhAcc;
        gmX.SetGlobalBuffer((__gm__ Element*)params.hidden);
        gmW.SetGlobalBuffer((__gm__ Element*)params.weight);
        gmLogit.SetGlobalBuffer((__gm__ float*)params.workspace);
        gmDz.SetGlobalBuffer((__gm__ Element*)(params.workspace +
            DzBytesOffset(params.aicNum, params.h, params.v, static_cast<uint32_t>(sizeof(Element)))));
        gmDhAcc.SetGlobalBuffer((__gm__ float*)params.workspace + DhAccOffsetFloats(params.aicNum));

        LayoutRow layoutX(params.m, params.h);
        LayoutCol layoutWT(params.h, params.v);
        LayoutRow layoutW(params.v, params.h);
        LayoutRow layoutLogit(kTileM, kTileN);
        LayoutRow layoutDz(kTileM, kTileN);
        // Tile into full-H row-major dHAcc: dstStride = H.
        LayoutRow layoutDhTile(kTileM, kTileH, static_cast<int64_t>(params.h));

        uint32_t core = AscendC::GetBlockIdx();
        uint32_t mTiles = (params.m + kTileM - 1) / kTileM;
        uint32_t nTiles = (params.v + kTileN - 1) / kTileN;
        uint32_t hTiles = (params.h + kTileH - 1) / kTileH;

        for (uint32_t mt = core; mt < mTiles; mt += params.aicNum) {
            uint32_t m0 = mt * kTileM;
            uint32_t actualM = m0 + kTileM <= params.m ? kTileM : params.m - m0;
            int64_t offX = layoutX.GetOffset(Catlass::MatrixCoord(m0, static_cast<uint32_t>(0)));

            // Pass1: Z tiles for online max/sum on AIV (Preload next W tile across nt).
            {
                BlockMmadZ blockZ(resource);
                uint32_t tileIter = 0;
                for (uint32_t nt = 0; nt < nTiles; ++nt) {
                    uint32_t stage = tileIter & 1u;
                    if (tileIter >= kStages) {
                        AscendC::CrossCoreWaitFlag(stage == 0 ? kFlagAivFree0 : kFlagAivFree1);
                    }
                    uint32_t n0 = nt * kTileN;
                    uint32_t actualN = n0 + kTileN <= params.v ? kTileN : params.v - n0;
                    int64_t offW = layoutWT.GetOffset(Catlass::MatrixCoord(static_cast<uint32_t>(0), n0));
                    uint64_t slot = (static_cast<uint64_t>(core) * kStages + stage) * kTileM * kTileN;
                    blockZ(gmX[offX], layoutX, gmW[offW], layoutWT, gmLogit[slot], layoutLogit,
                        Catlass::GemmCoord(actualM, actualN, params.h));
                    AscendC::CrossCoreSetFlag<2, PIPE_FIX>(kFlagAicDone);
                    ++tileIter;
                }
                uint32_t pending = tileIter < kStages ? tileIter : kStages;
                for (uint32_t i = 0; i < pending; ++i) {
                    uint32_t stage = (tileIter - pending + i) & 1u;
                    AscendC::CrossCoreWaitFlag(stage == 0 ? kFlagAivFree0 : kFlagAivFree1);
                }
            }

            // Pass2 (round_008): Fixpipe → dHAcc; nt>0 AtomicAdd. AIV only BuildDz + final cast.
            uint64_t dzCore = static_cast<uint64_t>(core) * kStages * kTileM * kTileN;
            uint64_t dhBase = static_cast<uint64_t>(core) * kTileM * params.h;
            {
                BlockMmadH blockH(resource);
                for (uint32_t nt = 0; nt < nTiles; ++nt) {
                    uint32_t n0 = nt * kTileN;
                    uint32_t actualN = n0 + kTileN <= params.v ? kTileN : params.v - n0;
                    uint32_t bank = nt & 1u;
                    uint64_t dzSlot = dzCore + static_cast<uint64_t>(bank) * kTileM * kTileN;
                    AscendC::CrossCoreWaitFlag(bank == 0 ? kFlagAivFree0 : kFlagAivFree1);
                    if (nt > 0) {
                        AscendC::SetAtomicAdd<float>();
                    }
                    for (uint32_t ht = 0; ht < hTiles; ++ht) {
                        uint32_t h0 = ht * kTileH;
                        uint32_t actualH = h0 + kTileH <= params.h ? kTileH : params.h - h0;
                        int64_t offWh = layoutW.GetOffset(Catlass::MatrixCoord(n0, h0));
                        blockH(gmDz[dzSlot], layoutDz, gmW[offWh], layoutW, gmDhAcc[dhBase + h0], layoutDhTile,
                            Catlass::GemmCoord(actualM, actualH, actualN));
                    }
                    if (nt > 0) {
                        AscendC::SetAtomicNone();
                    }
                    AscendC::CrossCoreSetFlag<2, PIPE_FIX>(bank == 0 ? kFlagTempReady : kFlagAddDone);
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
        AscendC::TPipe pipe;

        AscendC::TBuf<AscendC::TPosition::VECCALC> bufLogits;
        AscendC::TBuf<AscendC::TPosition::VECCALC> bufMax;
        AscendC::TBuf<AscendC::TPosition::VECCALC> bufSum;
        AscendC::TBuf<AscendC::TPosition::VECCALC> bufBrcb;
        AscendC::TBuf<AscendC::TPosition::VECCALC> bufPreMax;
        AscendC::TBuf<AscendC::TPosition::VECCALC> bufPreSum;
        AscendC::TBuf<AscendC::TPosition::VECCALC> bufKeep;
        AscendC::TBuf<AscendC::TPosition::VECCALC> bufScratch;
        AscendC::TBuf<AscendC::TPosition::VECCALC> bufDz;
        pipe.InitBuffer(bufLogits, kHalfM * kTileN * sizeof(float));
        pipe.InitBuffer(bufMax, (kHalfM * kTileN / kDataPerRepeat) * 2 * sizeof(float));
        pipe.InitBuffer(bufSum, (kHalfM * kTileN / kDataPerRepeat) * 2 * sizeof(float));
        pipe.InitBuffer(bufBrcb, kHalfM * 8 * sizeof(float));
        pipe.InitBuffer(bufPreMax, kHalfM * sizeof(float));
        pipe.InitBuffer(bufPreSum, kHalfM * sizeof(float));
        pipe.InitBuffer(bufKeep, kHalfM * sizeof(float));
        pipe.InitBuffer(bufScratch, 32 * sizeof(float));
        pipe.InitBuffer(bufDz, kHalfM * kTileN * sizeof(Element));

        auto logits = bufLogits.Get<float>();
        auto maxTensor = bufMax.Get<float>();
        auto sumTensor = bufSum.Get<float>();
        auto brcbMax = bufBrcb.Get<float>();
        auto preMax = bufPreMax.Get<float>();
        auto preSum = bufPreSum.Get<float>();
        auto keepMax = bufKeep.Get<float>();
        auto scratch = bufScratch.Get<float>();
        auto dzUb = bufDz.Get<Element>();

        AscendC::GlobalTensor<float> gmLogit;
        AscendC::GlobalTensor<Element> gmZ;
        AscendC::GlobalTensor<Element> gmDz;
        AscendC::GlobalTensor<float> gmDhAcc;
        AscendC::GlobalTensor<int64_t> gmLabel;
        AscendC::GlobalTensor<float> gmPartial;
        AscendC::GlobalTensor<float> gmLoss;
        AscendC::GlobalTensor<float> gmMaxOut;
        AscendC::GlobalTensor<float> gmSumOut;
        AscendC::GlobalTensor<Element> gmDH;
        gmLogit.SetGlobalBuffer((__gm__ float*)params.workspace);
        gmZ.SetGlobalBuffer((__gm__ Element*)(params.workspace + ZFullBytesOffset(params.aicNum, params.h)));
        gmDz.SetGlobalBuffer((__gm__ Element*)(params.workspace +
            DzBytesOffset(params.aicNum, params.h, params.v, static_cast<uint32_t>(sizeof(Element)))));
        gmDhAcc.SetGlobalBuffer((__gm__ float*)params.workspace + DhAccOffsetFloats(params.aicNum));
        gmLabel.SetGlobalBuffer((__gm__ int64_t*)params.labels);
        gmPartial.SetGlobalBuffer((__gm__ float*)params.workspace + PartialOffsetFloats(params.aicNum, params.h));
        gmLoss.SetGlobalBuffer((__gm__ float*)params.loss);
        gmMaxOut.SetGlobalBuffer((__gm__ float*)params.maxOut);
        gmSumOut.SetGlobalBuffer((__gm__ float*)params.sumOut);
        gmDH.SetGlobalBuffer((__gm__ Element*)params.dH);

        uint32_t mTiles = (params.m + kTileM - 1) / kTileM;
        uint32_t nTiles = (params.v + kTileN - 1) / kTileN;
        uint32_t hTiles = (params.h + kTileH - 1) / kTileH;
        float invAlpha = 1.0f / params.alpha;
        float acc = 0.0f;

        for (uint32_t mt = core; mt < mTiles; mt += params.aicNum) {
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
                for (uint32_t i = 0; i < rows; ++i) {
                    lab[i] = gmLabel.GetValue(m0 + rowBegin + i);
                    valid[i] = lab[i] != params.ignoreIndex && lab[i] >= 0 &&
                               lab[i] < static_cast<int64_t>(params.v);
                }
            }

            // Pass1 online max/sum + checkpoint Z(fp16) before online mutates logits.
            uint64_t zBase = static_cast<uint64_t>(core) * kTileM * params.v;
            uint32_t tileIter = 0;
            for (uint32_t nt = 0; nt < nTiles; ++nt) {
                uint32_t stage = tileIter & 1u;
                AscendC::CrossCoreWaitFlag(kFlagAicDone);
                uint32_t n0 = nt * kTileN;
                uint32_t actualN = n0 + kTileN <= params.v ? kTileN : params.v - n0;
                uint64_t slot = (static_cast<uint64_t>(core) * kStages + stage) * kTileM * kTileN;
                if (rows > 0) {
                    CopyLogits(logits, gmLogit[slot + static_cast<uint64_t>(rowBegin) * kTileN], rows, actualN);
                    AscendC::Cast(dzUb, logits, AscendC::RoundMode::CAST_RINT, rows * kTileN);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                    StoreDzTile(gmZ, dzUb, zBase, rowBegin, rows, n0, actualN, params.v);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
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
                        UpdateOddRowAt(logits, rows - 1u, actualN, oddM, oddS, scratch);
                    }
                    if (rowsEven > 0) {
                        OnlineMax(logits, maxTensor, preMax, rowsEven);
                        AscendC::Adds(keepMax, maxTensor, 0.0f, rowsEven);
                        OnlineSum(logits, sumTensor, brcbMax, preMax, preSum, maxTensor, rowsEven);
                        AscendC::Adds(preMax, keepMax, 0.0f, rowsEven);
                        AscendC::Adds(preSum, sumTensor, 0.0f, rowsEven);
                    }
                }
                AscendC::CrossCoreSetFlag<2, PIPE_MTE2>(stage == 0 ? kFlagAivFree0 : kFlagAivFree1);
                ++tileIter;
            }

            if (rows > 0) {
                if ((rows & 1u) != 0) {
                    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
                    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
                    preMax.SetValue(rows - 1u, oddM);
                    preSum.SetValue(rows - 1u, oddS);
                }
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                AscendC::DataCopyPad(gmMaxOut[m0 + rowBegin], preMax,
                    {1, static_cast<uint32_t>(rows * sizeof(float)), 0, 0, 0});
                AscendC::DataCopyPad(gmSumOut[m0 + rowBegin], preSum,
                    {1, static_cast<uint32_t>(rows * sizeof(float)), 0, 0, 0});
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
                for (uint32_t base = 0; base < rows; base += 8) {
                    uint32_t n = rows - base > 8 ? 8 : rows - base;
                    for (uint32_t i = 0; i < 8; ++i) {
                        scratch.SetValue(i, i < n ? preSum.GetValue(base + i) : 1.0f);
                    }
                    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
                    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
                    AscendC::Ln(keepMax, scratch, 8);
                    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
                    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
                    for (uint32_t i = 0; i < n; ++i) {
                        if (!valid[base + i] || !got[base + i]) {
                            continue;
                        }
                        acc += preMax.GetValue(base + i) + keepMax.GetValue(i) - tgt[base + i];
                    }
                }
            }

            // Pass2 (round_008): AIV BuildDz only; AIC AtomicAdds into dHAcc. Flags still pace dZ banks.
            uint64_t dhBase = static_cast<uint64_t>(core) * kTileM * params.h;
            uint64_t dzCore = static_cast<uint64_t>(core) * kStages * kTileM * kTileN;
            for (uint32_t nt = 0; nt < nTiles; ++nt) {
                uint32_t n0 = nt * kTileN;
                uint32_t actualN = n0 + kTileN <= params.v ? kTileN : params.v - n0;
                uint32_t bank = nt & 1u;
                uint64_t dzSlot = dzCore + static_cast<uint64_t>(bank) * kTileM * kTileN;
                if (nt >= kTempBanks) {
                    // Reuse dZ bank only after AIC finished H for nt-2 (one Set/Wait pair per nt).
                    AscendC::CrossCoreWaitFlag(bank == 0 ? kFlagTempReady : kFlagAddDone);
                }
                if (rows > 0) {
                    LoadZAsLogits(logits, dzUb, gmZ, zBase, rowBegin, rows, n0, actualN, params.v);
                    BuildDz(logits, dzUb, preMax, preSum, brcbMax, keepMax, valid, lab, rows, actualN, n0, invAlpha);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                    uint32_t dzCount = ((rows * kTileN * sizeof(Element) + 31u) / 32u) * 32u / sizeof(Element);
                    AscendC::DataCopy(gmDz[dzSlot + static_cast<uint64_t>(rowBegin) * kTileN], dzUb, dzCount);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
                }
                AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(bank == 0 ? kFlagAivFree0 : kFlagAivFree1);
            }
            {
                uint32_t pending = nTiles < kTempBanks ? nTiles : kTempBanks;
                for (uint32_t i = 0; i < pending; ++i) {
                    uint32_t bank = (nTiles - pending + i) & 1u;
                    AscendC::CrossCoreWaitFlag(bank == 0 ? kFlagTempReady : kFlagAddDone);
                }
            }

            if (rows > 0) {
                for (uint32_t ht = 0; ht < hTiles; ++ht) {
                    uint32_t h0 = ht * kTileH;
                    uint32_t actualH = h0 + kTileH <= params.h ? kTileH : params.h - h0;
                    LoadDhTile(logits, gmDhAcc, dhBase, rowBegin, rows, h0, actualH, params.h);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                    AscendC::Cast(dzUb, logits, AscendC::RoundMode::CAST_RINT, rows * kTileH);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
                    StoreDhElem(gmDH, dzUb, static_cast<uint64_t>(m0 + rowBegin) * params.h + h0, rows, actualH,
                        params.h);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);
                }
            }
        }

        AscendC::Duplicate(scratch, 0.0f, kPartialStride);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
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
        uint32_t rowBegin, uint32_t rows, uint32_t n0, uint32_t actualN, uint32_t v)
    {
        AscendC::GlobalTensor<Element> dst = gmZ[zBase + static_cast<uint64_t>(rowBegin) * v + n0];
        if (actualN == kTileN && v == kTileN) {
            AscendC::DataCopy(dst, ub, rows * kTileN);
            return;
        }
        bool srcAligned = ((kTileN - actualN) * sizeof(Element)) % 32u == 0;
        if (srcAligned) {
            uint32_t srcGapBlocks = ((kTileN - actualN) * sizeof(Element)) / 32u;
            AscendC::DataCopyExtParams params{static_cast<uint16_t>(rows),
                static_cast<uint32_t>(actualN * sizeof(Element)), srcGapBlocks,
                static_cast<uint32_t>((v - actualN) * sizeof(Element)), 0};
            AscendC::DataCopyPad(dst, ub, params);
            return;
        }
        for (uint32_t r = 0; r < rows; ++r) {
            AscendC::DataCopyPad(dst[static_cast<uint64_t>(r) * v], ub[r * kTileN],
                {1, static_cast<uint32_t>(actualN * sizeof(Element)), 0, 0, 0});
        }
    }

    CATLASS_DEVICE
    static void LoadZAsLogits(AscendC::LocalTensor<float>& logits, AscendC::LocalTensor<Element>& dzUb,
        AscendC::GlobalTensor<Element> gmZ, uint64_t zBase, uint32_t rowBegin, uint32_t rows, uint32_t n0,
        uint32_t actualN, uint32_t v)
    {
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
        AscendC::GlobalTensor<Element> src = gmZ[zBase + static_cast<uint64_t>(rowBegin) * v + n0];
        if (actualN == kTileN) {
            if (v == kTileN) {
                AscendC::DataCopy(dzUb, src, rows * kTileN);
            } else {
                AscendC::DataCopyExtParams params{static_cast<uint16_t>(rows),
                    static_cast<uint32_t>(kTileN * sizeof(Element)),
                    static_cast<uint32_t>((v - kTileN) * sizeof(Element)), 0, 0};
                AscendC::DataCopyPadExtParams<Element> pad{false, 0, 0, static_cast<Element>(0)};
                AscendC::DataCopyPad(dzUb, src, params, pad);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::Cast(logits, dzUb, AscendC::RoundMode::CAST_NONE, rows * kTileN);
            return;
        }
        AscendC::Duplicate(dzUb, static_cast<Element>(0), rows * kTileN);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
        bool dstAligned = ((kTileN - actualN) * sizeof(Element)) % 32u == 0;
        if (dstAligned) {
            uint32_t dstGapBlocks = ((kTileN - actualN) * sizeof(Element)) / 32u;
            AscendC::DataCopyExtParams params{static_cast<uint16_t>(rows),
                static_cast<uint32_t>(actualN * sizeof(Element)),
                static_cast<uint32_t>((v - actualN) * sizeof(Element)), dstGapBlocks, 0};
            AscendC::DataCopyPadExtParams<Element> pad{false, 0, 0, static_cast<Element>(0)};
            AscendC::DataCopyPad(dzUb, src, params, pad);
        } else {
            for (uint32_t r = 0; r < rows; ++r) {
                AscendC::DataCopyPad(dzUb[r * kTileN], src[static_cast<uint64_t>(r) * v],
                    {1, static_cast<uint32_t>(actualN * sizeof(Element)), 0, 0, 0},
                    {false, 0, 0, static_cast<Element>(0)});
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::Cast(logits, dzUb, AscendC::RoundMode::CAST_NONE, rows * kTileN);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
        // BuildDz Exp spans TileN — pad cols must be kPadLogit, not 0.
        for (uint32_t r = 0; r < rows; ++r) {
            for (uint32_t c = actualN; c < kTileN; ++c) {
                logits.SetValue(r * kTileN + c, kPadLogit);
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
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

    CATLASS_DEVICE
    static void CopyLogits(AscendC::LocalTensor<float>& logits, AscendC::GlobalTensor<float> gmRows, uint32_t rows,
        uint32_t actualN)
    {
        // Drain prior OnlineSum Exp/Mul on `logits` before MTE2/V overwrite (same as arch22).
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
        if (actualN == kTileN) {
            AscendC::DataCopy(logits, gmRows, rows * kTileN);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
        } else {
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::Duplicate(logits, kPadLogit, rows * kTileN);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
            for (uint32_t r = 0; r < rows; ++r) {
                for (uint32_t c = 0; c < actualN; ++c) {
                    logits.SetValue(r * kTileN + c, gmRows.GetValue(r * kTileN + c));
                }
            }
            AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        }
    }

    CATLASS_DEVICE
    static void UpdateOddRowAt(AscendC::LocalTensor<float>& logits, uint32_t row, uint32_t actualN, float& oddM,
        float& oddS, AscendC::LocalTensor<float>& scratch)
    {
        float tileMax = kPadLogit;
        for (uint32_t c = 0; c < actualN; ++c) {
            float z = logits.GetValue(row * kTileN + c);
            if (z > tileMax) {
                tileMax = z;
            }
        }
        float newMax = oddM > tileMax ? oddM : tileMax;
        float tileSum = 0.0f;
        for (uint32_t c = 0; c < actualN; c += 8) {
            uint32_t nElt = actualN - c > 8 ? 8 : actualN - c;
            for (uint32_t i = 0; i < 8; ++i) {
                float z = i < nElt ? logits.GetValue(row * kTileN + c + i) : newMax - 80.0f;
                scratch.SetValue(i, z - newMax);
            }
            AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
            AscendC::Exp(scratch, scratch, 8);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID3);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID3);
            for (uint32_t i = 0; i < nElt; ++i) {
                tileSum += scratch.GetValue(i);
            }
        }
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
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
        for (uint32_t r = 0; r < rows; ++r) {
            float s = preSum.GetValue(r);
            float scale = (valid[r] && s > 0.0f) ? (invAlpha / s) : 0.0f;
            AscendC::Muls(logits[r * kTileN], logits[r * kTileN], scale, kTileN);
        }
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
        (void)keepMax;
        (void)repeatSub;
        (void)rp;
        for (uint32_t r = 0; r < rows; ++r) {
            if (!valid[r]) {
                for (uint32_t c = 0; c < kTileN; ++c) {
                    logits.SetValue(r * kTileN + c, 0.0f);
                }
                continue;
            }
            for (uint32_t c = actualN; c < kTileN; ++c) {
                logits.SetValue(r * kTileN + c, 0.0f);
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
        AscendC::Exp(preMax, preMax, rows);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Exp(logits, logits, rows * kTileN);
        AscendC::Mul(preSum, preSum, preMax, rows);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Duplicate(sumTensor, 0.0f, rows * 8);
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

// Template extras match arch22 Launch call sites in bench; arch35 ignores TileM/policy.
template <class Element, uint32_t TileM = kTileM, bool kPreloadZ = true, bool kFullLoadH = true,
    bool kCallbackZ = false, bool kBatchZ = false>
CATLASS_GLOBAL void Launch(uint64_t hardwareSyncAddr, Params params)
{
    (void)TileM;
    (void)kPreloadZ;
    (void)kFullLoadH;
    (void)kCallbackZ;
    (void)kBatchZ;
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    AscendC::SetSyncBaseAddr(hardwareSyncAddr);
    Kernel<Element> op;
    op(params);
}

} // namespace chunkloss

#endif
