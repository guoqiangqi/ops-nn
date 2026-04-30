/**
 * White-box unit test for CalcSceneOne and CalcSceneTwo.
 * Compile: g++ -std=c++17 -Wall -Werror -o test_tiling test_tiling.cpp && ./test_tiling
 */
#include <cstdint>
#include <cstdio>
#include <algorithm>

// ============================================================================
// Constants (from design doc)
// ============================================================================
constexpr uint64_t CACHE_BUF_SIZE = 16384;
constexpr int64_t  MIN_DATA_PER_UB = 2048;

// ============================================================================
// Helper functions (equivalent to Ops::Base)
// ============================================================================
namespace Ops { namespace Base {
int64_t CeilDiv(int64_t a, int64_t b) { return (a + b - 1) / b; }
uint64_t CeilAlign(uint64_t value, uint64_t alignment) {
    if (alignment == 0) return value;
    return ((value + alignment - 1) / alignment) * alignment;
}
uint64_t FloorAlign(uint64_t value, uint64_t alignment) {
    if (alignment == 0) return value;
    return (value / alignment) * alignment;
}
} } // namespace Ops::Base

// ============================================================================
// TilingParams (from tiling_arch35.cpp)
// ============================================================================
struct TilingParams {
    bool isGroup = false;
    bool isRA = true;
    int64_t r = 0, a = 0;
    int64_t rUbFactor = 0, aUbFactor = 0;
    int64_t aBlkFactor = 0;
    int64_t rBlkCnt = 0, rBlkFactor = 0;
    int64_t usedCoreNum = 0;
    int64_t preReduceUbSize = 0, posReduceUbSize = 0, cacheReduceUbSize = 0;
};

// ============================================================================
// CalcSceneOne (exact copy)
// ============================================================================
static int CalcSceneOne(int64_t r, int64_t a, int64_t coreNum, int64_t ubAvailable,
                        int64_t dtypeSize, int64_t blockSizeElems, int64_t cacheLineElems,
                        TilingParams& params)
{
    params.isRA = true;
    int64_t ai = std::min(a, cacheLineElems);
    ai = static_cast<int64_t>(Ops::Base::CeilAlign(
        static_cast<uint64_t>(ai), static_cast<uint64_t>(blockSizeElems)));
    int64_t fixedCost = ai * 4 * dtypeSize;
    int64_t varCostPerRi = ai * (4 * dtypeSize + static_cast<int64_t>(sizeof(float)));
    int64_t ri = std::max(static_cast<int64_t>(1), (ubAvailable - fixedCost) / varCostPerRi);

    if (ri >= r) {
        // Case 1: R fits in one UB load -> Normal
        params.isGroup = false;
        params.rUbFactor = r;
        int64_t aiNewVarCost = r * (4 * dtypeSize + static_cast<int64_t>(sizeof(float)));
        int64_t aiNewFixedCost = 4 * dtypeSize;
        int64_t aiNew = ubAvailable / (aiNewVarCost + aiNewFixedCost);
        aiNew = std::max(ai, aiNew);
        aiNew = static_cast<int64_t>(Ops::Base::FloorAlign(
            static_cast<uint64_t>(aiNew), static_cast<uint64_t>(blockSizeElems)));
        aiNew = std::max(aiNew, static_cast<int64_t>(1));
        int64_t aBlkFactor = Ops::Base::CeilDiv(a, coreNum);
        aBlkFactor = static_cast<int64_t>(Ops::Base::CeilAlign(
            static_cast<uint64_t>(aBlkFactor), static_cast<uint64_t>(blockSizeElems)));
        aBlkFactor = std::max(aBlkFactor, ai);
        params.aBlkFactor = aBlkFactor;
        params.usedCoreNum = Ops::Base::CeilDiv(a, aBlkFactor);
        params.aUbFactor = std::min(aBlkFactor, aiNew);
        params.preReduceUbSize = params.rUbFactor * params.aUbFactor * dtypeSize;
        params.posReduceUbSize = params.aUbFactor * dtypeSize;
        params.cacheReduceUbSize = params.rUbFactor * params.aUbFactor * static_cast<int64_t>(sizeof(float));
    } else {
        // Case 2: R too large -> multi-pass
        params.rUbFactor = ri;
        params.aUbFactor = ai;
        int64_t ro = Ops::Base::CeilDiv(r, ri);
        int64_t ao = Ops::Base::CeilDiv(a, ai);

        if (ao <= coreNum / 2) {
            // Case 2.1: Group template
            params.isGroup = true;
            int64_t rBlkCnt = coreNum / ao;
            rBlkCnt = std::min(ro, rBlkCnt);
            params.rBlkCnt = rBlkCnt;
            params.rBlkFactor = Ops::Base::CeilDiv(r, rBlkCnt);
            params.usedCoreNum = ao * rBlkCnt;

            if (params.usedCoreNum <= coreNum / 2) {
                int64_t riMin = std::max(static_cast<int64_t>(1),
                                         MIN_DATA_PER_UB / (ai * dtypeSize));
                int64_t maxRBlkCnt = coreNum / ao;
                for (int64_t cand = rBlkCnt + 1; cand <= maxRBlkCnt; cand++) {
                    int64_t candRi = Ops::Base::CeilDiv(r, cand);
                    if (candRi < riMin) break;
                    if (cand * ao > coreNum) break;
                    params.rBlkCnt = cand;
                    params.rUbFactor = candRi;
                    params.rBlkFactor = candRi;
                    params.usedCoreNum = ao * cand;
                }
            }
        } else {
            // Case 2.2: Normal template (A-axis multi-core)
            params.isGroup = false;
            int64_t aBlkFactor = Ops::Base::CeilDiv(a, coreNum);
            aBlkFactor = static_cast<int64_t>(Ops::Base::CeilAlign(
                static_cast<uint64_t>(aBlkFactor), static_cast<uint64_t>(blockSizeElems)));
            aBlkFactor = std::max(aBlkFactor, ai);
            params.aBlkFactor = aBlkFactor;
            params.usedCoreNum = Ops::Base::CeilDiv(a, aBlkFactor);
        }
        params.preReduceUbSize = params.rUbFactor * params.aUbFactor * dtypeSize;
        params.posReduceUbSize = params.aUbFactor * dtypeSize;
        params.cacheReduceUbSize = params.rUbFactor * params.aUbFactor * static_cast<int64_t>(sizeof(float));
    }
    return 0;
}

// ============================================================================
// CalcSceneTwo (exact copy)
// ============================================================================
static int CalcSceneTwo(int64_t r, int64_t /*a*/, int64_t coreNum, int64_t ubAvailable,
                        int64_t dtypeSize, int64_t cacheLineElems, uint64_t blockSize,
                        TilingParams& params)
{
    params.isRA = false;
    int64_t alignedChunk = static_cast<int64_t>(blockSize);
    int64_t riVarCost = 4 * dtypeSize + static_cast<int64_t>(sizeof(float));
    int64_t riMax = (ubAvailable - 4 * alignedChunk) / riVarCost;
    int64_t ri = std::max(static_cast<int64_t>(1), riMax);
    ri = static_cast<int64_t>(Ops::Base::FloorAlign(
        static_cast<uint64_t>(ri), static_cast<uint64_t>(cacheLineElems)));
    ri = std::max(ri, static_cast<int64_t>(1));
    int64_t rBlkFactor = Ops::Base::CeilDiv(r, coreNum);
    rBlkFactor = static_cast<int64_t>(Ops::Base::CeilAlign(
        static_cast<uint64_t>(rBlkFactor), static_cast<uint64_t>(cacheLineElems)));
    rBlkFactor = std::max(rBlkFactor, MIN_DATA_PER_UB / dtypeSize);
    rBlkFactor = std::min(rBlkFactor, r);
    params.rBlkFactor = rBlkFactor;
    params.rUbFactor = std::min(rBlkFactor, ri);
    params.usedCoreNum = Ops::Base::CeilDiv(r, rBlkFactor);
    params.aUbFactor = 1;
    params.aBlkFactor = 1;
    params.isGroup = (params.usedCoreNum > 1);
    if (params.isGroup) {
        params.rBlkCnt = params.usedCoreNum;
    }
    params.preReduceUbSize = static_cast<int64_t>(Ops::Base::CeilAlign(
        static_cast<uint64_t>(params.rUbFactor * params.aUbFactor * dtypeSize), blockSize));
    params.posReduceUbSize = static_cast<int64_t>(Ops::Base::CeilAlign(
        static_cast<uint64_t>(params.aUbFactor * dtypeSize), blockSize));
    params.cacheReduceUbSize = static_cast<int64_t>(Ops::Base::CeilAlign(
        static_cast<uint64_t>(params.rUbFactor * params.aUbFactor * static_cast<int64_t>(sizeof(float))),
        blockSize));
    return 0;
}

// ============================================================================
// Test infrastructure
// ============================================================================
static int g_pass = 0, g_fail = 0;

#define TEST(n) printf("\n=== %s ===\n", n);
#define CHECK(cond, fmt, ...) \
    do { \
        if (!(cond)) { printf("  FAIL: " fmt "\n", ##__VA_ARGS__); g_fail++; } \
        else { printf("  OK:   " fmt "\n", ##__VA_ARGS__); g_pass++; } \
    } while(0)

void Print(const TilingParams& p) {
    printf("  isG=%d isRA=%d R=%ld A=%ld rUF=%ld aUF=%ld aBF=%ld rBC=%ld rBF=%ld cores=%ld"
           " | pre=%ld pos=%ld cache=%ld\n",
           p.isGroup, p.isRA, p.r, p.a, p.rUbFactor, p.aUbFactor,
           p.aBlkFactor, p.rBlkCnt, p.rBlkFactor, p.usedCoreNum,
           p.preReduceUbSize, p.posReduceUbSize, p.cacheReduceUbSize);
}

int main() {
    // Hardware defaults: ubSize=256KB, cacheLine=32B
    const int64_t  ubAvail = 256 * 1024 - (int64_t)CACHE_BUF_SIZE; // 245760
    const int64_t  core32  = 32;
    const uint64_t blk32   = 32;
    const int64_t  fp16    = 2, fp32 = 4;
    const int64_t  blkE16  = 16, blkE32 = 8;  // blockSize/dtypeSize
    const int64_t  clE16   = 16, clE32  = 8;
    TilingParams p;

    // ========================================================================
    // Branch map for CalcSceneOne:
    //   B1:  ri >= R                     -> Case 1  (Normal, R fits in UB)
    //   B2:  ri < R
    //     B2.1:  ao <= coreNum/2         -> Case 2.1 (Group)
    //       B2.1.1:  usedCoreNum <= coreNum/2  -> enters dynamic adj block
    //       B2.1.2:  usedCoreNum >  coreNum/2  -> no dynamic adj
    //     B2.2:  ao >  coreNum/2         -> Case 2.2 (Normal, A-axis only)
    // ========================================================================

    // --- B1: R=10, ri~=1279 >= 10 -> Case 1 Normal ---
    TEST("S1-B1: R=10 A=512 fp16 -> R fits UB (Normal)")
    p = TilingParams{};
    CalcSceneOne(10, 512, core32, ubAvail, fp16, blkE16, clE16, p); Print(p);
    CHECK(p.isGroup == false && p.rUbFactor == 10,
          "B1: isGroup=false, rUbFactor=R=10");
    CHECK(p.aUbFactor > 0, "aUbFactor=%ld", p.aUbFactor);

    // --- B1 edge: R=1 minimal ---
    TEST("S1-B1-edge: R=1 A=64 fp16 -> minimal R")
    p = TilingParams{};
    CalcSceneOne(1, 64, core32, ubAvail, fp16, blkE16, clE16, p); Print(p);
    CHECK(p.isGroup == false && p.rUbFactor == 1,
          "B1-edge: rUbFactor=1");

    // --- B1: fp32 dtype ---
    TEST("S1-B1-fp32: R=10 A=512 fp32 -> Normal")
    p = TilingParams{};
    CalcSceneOne(10, 512, core32, ubAvail, fp32, blkE32, clE32, p); Print(p);
    CHECK(p.isGroup == false && p.rUbFactor == 10,
          "B1-fp32: isGroup=false, rUbFactor=10");

    // --- B2.2: R=10000 > ri(~1279), A=10000 -> ao=CeilDiv(10000,16)=625 > 16, Normal ---
    TEST("S1-B2.2: R=10000 A=10000 fp16 -> large A, Normal (A-axis multi-core)")
    p = TilingParams{};
    CalcSceneOne(10000, 10000, core32, ubAvail, fp16, blkE16, clE16, p); Print(p);
    CHECK(p.isGroup == false, "B2.2: isGroup=false");
    CHECK(p.aBlkFactor > 0, "aBlkFactor=%ld > 0", p.aBlkFactor);
    CHECK(p.rUbFactor > 0 && p.rUbFactor < 10000, "rUbFactor=%ld (UB tiling)", p.rUbFactor);

    // --- B2.1.2: R large, A small -> Group, usedCoreNum > coreNum/2 -> NO dynamic adj ---
    // R=10000, A=64: ao=CeilDiv(64,16)=4 <= 16, ro=CeilDiv(10000,1279)=8
    // rBlkCnt = min(8, 32/4=8) = 8, usedCoreNum=32 > 16 -> skip dynamic adj
    TEST("S1-B2.1.2: R=10000 A=64 fp16 core=32 -> Group, no dyn adj")
    p = TilingParams{};
    CalcSceneOne(10000, 64, core32, ubAvail, fp16, blkE16, clE16, p); Print(p);
    CHECK(p.isGroup == true, "B2.1.2: isGroup=true");
    CHECK(p.usedCoreNum > core32/2, "usedCoreNum=%ld > 16 -> skip dynamic adj", p.usedCoreNum);

    // --- B2.1.2 variant: R=8000 -> ro=CeilDiv(8000,1279)=7, slightly smaller
    TEST("S1-B2.1.2b: R=8000 A=64 fp16 core=32 -> Group, no dyn adj")
    p = TilingParams{};
    CalcSceneOne(8000, 64, core32, ubAvail, fp16, blkE16, clE16, p); Print(p);
    CHECK(p.isGroup == true, "B2.1.2b: isGroup=true");

    // --- B2.1.1: usedCoreNum <= coreNum/2 -> enters dynamic adj, loop executes ---
    // R=2000, A=32, core=32: ai=16, ri=1279, ro=CeilDiv(2000,1279)=2, ao=CeilDiv(32,16)=2
    // rBlkCnt=min(2,16)=2, usedCoreNum=4 <= 16 -> enters if-block
    // maxRBlkCnt=coreNum/ao=16, loop increases rBlkCnt:
    //   cand=3: candRi=CeilDiv(2000,3)=667 >= riMin(64), 3*2=6 <= 32 -> accept
    //   cand=4: candRi=CeilDiv(2000,4)=500 >= 64, 4*2=8 <= 32 -> accept
    //   ...
    //   cand=8: candRi=CeilDiv(2000,8)=250 >= 64, 8*2=16 <= 32 -> accept
    //   cand=9: candRi=CeilDiv(2000,9)=223 >= 64, 9*2=18 <= 32 -> accept
    //   ...
    //   cand=16: candRi=CeilDiv(2000,16)=125 >= 64, 16*2=32 <= 32 -> accept (max)
    //   cand=17: candRi=CeilDiv(2000,17)=118 >= 64, 17*2=34 > 32 -> break
    // Final: rBlkCnt=16, usedCoreNum=ao*16=32
    TEST("S1-B2.1.1: R=2000 A=32 fp16 core=32 -> Group, dynamic adj increases rBlkCnt")
    p = TilingParams{};
    CalcSceneOne(2000, 32, core32, ubAvail, fp16, blkE16, clE16, p); Print(p);
    CHECK(p.isGroup == true, "isGroup=true");
    CHECK(p.usedCoreNum == 32, "usedCoreNum=%ld (was 4, now 32 via dynamic adj)", p.usedCoreNum);
    CHECK(p.rBlkCnt == 16, "rBlkCnt=%ld (was 2, now 16)", p.rBlkCnt);
    CHECK(p.rUbFactor < 1279, "rUbFactor=%ld (was 1279, reduced by dynamic adj)", p.rUbFactor);

    // ========================================================================
    // Branch map for CalcSceneTwo:
    //   B3:  usedCoreNum == 1  -> isGroup=false (single core)
    //   B4:  usedCoreNum >  1  -> isGroup=true  (multi-core group)
    //   B5:  rBlkFactor clamped to R (when R is very small)
    //   B6:  ri limits rUbFactor
    // ========================================================================

    // --- B3: R=100, rBlkFactor=CeilDiv(100,32)=4, max(4,1024)=1024, min(1024,100)=100
    //          usedCoreNum=CeilDiv(100,100)=1 -> single core ---
    TEST("S2-B3: R=100 A=1 fp16 core=32 -> single core, rBlkFactor clamped")
    p = TilingParams{};
    CalcSceneTwo(100, 1, core32, ubAvail, fp16, clE16, blk32, p); Print(p);
    CHECK(p.isGroup == false && p.isRA == false, "B3: isGroup=false, isRA=false");
    CHECK(p.usedCoreNum == 1, "usedCoreNum=1");
    CHECK(p.rBlkFactor == 100, "rBlkFactor clamped to R=100");

    // --- B5: R=5 tiny -> rBlkFactor clamped to R=5 ---
    TEST("S2-B5: R=5 A=1 fp16 -> rBlkFactor clamped to R=5")
    p = TilingParams{};
    CalcSceneTwo(5, 1, core32, ubAvail, fp16, clE16, blk32, p); Print(p);
    CHECK(p.rBlkFactor == 5 && p.usedCoreNum == 1, "B5: rBlkFactor=R=5");

    // --- B4: R=100000 -> rBlkFactor=CeilDiv(100000,32)=3125, ceilalign(3125,16)=3136
    //          max(3136,1024)=3136, min(3136,100000)=3136
    //          usedCoreNum=CeilDiv(100000,3136)=32 -> multi-core group ---
    TEST("S2-B4: R=100000 A=1 fp16 core=32 -> multi-core group")
    p = TilingParams{};
    CalcSceneTwo(100000, 1, core32, ubAvail, fp16, clE16, blk32, p); Print(p);
    CHECK(p.isGroup == true, "B4: isGroup=true");
    CHECK(p.usedCoreNum > 1, "usedCoreNum=%ld > 1", p.usedCoreNum);
    CHECK(p.rBlkCnt == p.usedCoreNum, "rBlkCnt=%ld == usedCoreNum", p.rBlkCnt);

    // --- B4 fp32 ---
    TEST("S2-B4-fp32: R=100000 A=1 fp32 core=32 -> multi-core group")
    p = TilingParams{};
    CalcSceneTwo(100000, 1, core32, ubAvail, fp32, clE32, blk32, p); Print(p);
    CHECK(p.isGroup == true, "B4-fp32: isGroup=true, usedCoreNum=%ld", p.usedCoreNum);

    // --- B4 large: R=500000 fp16 ---
    TEST("S2-B4-large: R=500000 A=1 fp16 core=32")
    p = TilingParams{};
    CalcSceneTwo(500000, 1, core32, ubAvail, fp16, clE16, blk32, p); Print(p);
    CHECK(p.isGroup == true, "B4-large: isGroup=true");
    CHECK(p.rBlkFactor >= p.rUbFactor, "rBlkFactor(%ld) >= rUbFactor(%ld)", p.rBlkFactor, p.rUbFactor);

    // --- B6: small UB -> ri limits rUbFactor ---
    // ubAvail=2048, riMax=(2048-128)/12=160, floorAlign(160,16)=160
    // rBlkFactor=1040, rUbFactor=min(1040,160)=160 -> ri is the bottleneck
    TEST("S2-B6: R=10000 A=1 fp16 core=32 ubAvail=2048 -> ri limits rUbFactor")
    p = TilingParams{};
    CalcSceneTwo(10000, 1, core32, 2048, fp16, clE16, blk32, p); Print(p);
    CHECK(p.rUbFactor > 0, "B6: rUbFactor=%ld (limited by ri)", p.rUbFactor);
    CHECK(p.usedCoreNum >= 1, "usedCoreNum=%ld", p.usedCoreNum);

    // ========================================================================
    printf("\n================================================================\n");
    printf("  Branch          | Status\n");
    printf("----------------------------------------------------------------\n");
    printf("  B1  (ri>=R)     | S1-B1, S1-B1-edge, S1-B1-fp32\n");
    printf("  B2.2 (Normal)   | S1-B2.2\n");
    printf("  B2.1.2 (Grp)    | S1-B2.1.2, S1-B2.1.2b\n");
    printf("  B2.1.1 (dyn adj)  | S1-B2.1.1 (loop increases rBlkCnt 2->16, cores 4->32)\n");
    printf("  B3  (S2 single) | S2-B3\n");
    printf("  B4  (S2 multi)  | S2-B4, S2-B4-fp32, S2-B4-large\n");
    printf("  B5  (clamp R)   | S2-B5\n");
    printf("  B6  (ri limit)  | S2-B6\n");
    printf("================================================================\n");
    printf("  Total: %d passed, %d failed\n", g_pass, g_fail);
    printf("================================================================\n");
    return g_fail > 0 ? 1 : 0;
}
