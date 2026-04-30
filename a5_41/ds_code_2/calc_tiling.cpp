#include <cstdint>
#include <cstdio>
#include <algorithm>

// === Helpers (same as production code) ===
namespace Ops { namespace Base {
int64_t CeilDiv(int64_t a, int64_t b) { return (a + b - 1) / b; }
uint64_t CeilAlign(uint64_t v, uint64_t a) { return a ? ((v + a - 1) / a) * a : v; }
uint64_t FloorAlign(uint64_t v, uint64_t a) { return a ? (v / a) * a : v; }
} }

constexpr uint64_t CACHE_BUF_SIZE = 16384;
constexpr int64_t  MIN_DATA_PER_UB = 2048;

struct Params {
    bool isG, isRA; int64_t r,a, rUF,aUF, aBF, rBC,rBF, usedCore;
    int64_t pre,pos,cache;
};

// === CalcSceneOne (DB flag added) ===
static void CalcSceneOne(int64_t R, int64_t A, int64_t core, int64_t ubA,
                         int64_t dsz, int64_t blkE, int64_t clE, Params& p,
                         bool doubleBuffer = false) {
    p.isRA = true;
    int64_t ai = std::min(A, clE);
    ai = static_cast<int64_t>(Ops::Base::CeilAlign(ai, static_cast<uint64_t>(blkE)));
    // preReduceIn: 4路×(1 or 2 for DB) = 4 or 8
    int64_t preMul = doubleBuffer ? 8 : 4;
    int64_t fc = ai * 4 * dsz;
    int64_t vc = ai * (preMul * dsz + static_cast<int64_t>(sizeof(float)));
    int64_t ri = std::max((int64_t)1, (ubA - fc) / vc);
    if (ri >= R) {
        p.isG = false; p.rUF = R;
        int64_t nvc = R * (preMul * dsz + static_cast<int64_t>(sizeof(float)));
        int64_t an = ubA / (nvc + 4 * dsz);
        an = std::max(ai, an);
        an = static_cast<int64_t>(Ops::Base::FloorAlign(an, static_cast<uint64_t>(blkE)));
        an = std::max(an, (int64_t)1);
        int64_t bf = Ops::Base::CeilDiv(A, core);
        bf = static_cast<int64_t>(Ops::Base::CeilAlign(bf, static_cast<uint64_t>(blkE)));
        bf = std::max(bf, ai); p.aBF = bf; p.usedCore = Ops::Base::CeilDiv(A, bf);
        p.aUF = std::min(bf, an);
        p.pre = p.rUF * p.aUF * dsz; p.pos = p.aUF * dsz;
        p.cache = p.rUF * p.aUF * static_cast<int64_t>(sizeof(float));
    } else {
        p.rUF = ri; p.aUF = ai;
        int64_t ro = Ops::Base::CeilDiv(R, ri);
        int64_t ao = Ops::Base::CeilDiv(A, ai);
        if (ao <= core / 2) {
            p.isG = true; int64_t bc = std::min(ro, core / ao);
            p.rBC = bc; p.rBF = Ops::Base::CeilDiv(R, bc);
            p.usedCore = ao * bc;
            if (p.usedCore <= core / 2) {
                int64_t rm = std::max((int64_t)1, MIN_DATA_PER_UB / (ai * dsz));
                int64_t mx = core / ao;
                for (int64_t c = bc + 1; c <= mx; c++) {
                    int64_t cr = Ops::Base::CeilDiv(R, c);
                    if (cr < rm || c * ao > core) break;
                    p.rBC = c; p.rUF = cr; p.rBF = cr; p.usedCore = ao * c;
                }
            }
        } else {
            p.isG = false;
            int64_t bf = Ops::Base::CeilDiv(A, core);
            bf = static_cast<int64_t>(Ops::Base::CeilAlign(bf, static_cast<uint64_t>(blkE)));
            bf = std::max(bf, ai); p.aBF = bf; p.usedCore = Ops::Base::CeilDiv(A, bf);
        }
        p.pre = p.rUF * p.aUF * dsz; p.pos = p.aUF * dsz;
        p.cache = p.rUF * p.aUF * static_cast<int64_t>(sizeof(float));
    }
}

// === CalcSceneTwo (exact copy) ===
#if 0
static void CalcSceneTwo(int64_t R, int64_t /*A*/, int64_t core, int64_t ubA,
                         int64_t dsz, int64_t clE, uint64_t blk, Params& p) {
    p.isRA = false;
    int64_t ac = static_cast<int64_t>(blk);
    int64_t vc = 4 * dsz + static_cast<int64_t>(sizeof(float));
    int64_t rm = (ubA - 4 * ac) / vc;
    int64_t ri = std::max((int64_t)1, rm);
    ri = static_cast<int64_t>(Ops::Base::FloorAlign(ri, static_cast<uint64_t>(clE)));
    ri = std::max(ri, (int64_t)1);
    int64_t bf = Ops::Base::CeilDiv(R, core);
    bf = static_cast<int64_t>(Ops::Base::CeilAlign(bf, static_cast<uint64_t>(clE)));
    bf = std::max(bf, MIN_DATA_PER_UB / dsz); bf = std::min(bf, R);
    p.rBF = bf; p.rUF = std::min(bf, ri); p.usedCore = Ops::Base::CeilDiv(R, bf);
    p.aUF = 1; p.aBF = 1;
    p.isG = (p.usedCore > 1); if (p.isG) p.rBC = p.usedCore;
    p.pre = static_cast<int64_t>(Ops::Base::CeilAlign(
        static_cast<uint64_t>(p.rUF * p.aUF * dsz), blk));
    p.pos = static_cast<int64_t>(Ops::Base::CeilAlign(static_cast<uint64_t>(p.aUF * dsz), blk));
    p.cache = static_cast<int64_t>(Ops::Base::CeilAlign(
        static_cast<uint64_t>(p.rUF * p.aUF * static_cast<int64_t>(sizeof(float))), blk));
}
#endif

void Print(const char* label, const Params& p, uint64_t cacheLineSize) {
    printf("%s: isG=%d isRA=%d R=%ld A=%ld rUF=%ld aUF=%ld aBF=%ld rBC=%ld rBF=%ld cores=%ld\n",
           label, p.isG, p.isRA, p.r, p.a, p.rUF, p.aUF, p.aBF, p.rBC, p.rBF, p.usedCore);
    printf("     pre=%ld pos=%ld cache=%ld\n", p.pre, p.pos, p.cache);
    int64_t aAlign = static_cast<int64_t>(Ops::Base::CeilAlign(
        static_cast<uint64_t>(p.a), cacheLineSize / static_cast<uint64_t>(sizeof(float))));
    int64_t ws = p.isG ? p.rBC * aAlign * static_cast<int64_t>(sizeof(float)) : 0;
    printf("     workspace=%ld\n", ws);
}

int main() {
    const int64_t UB     = 248 * 1024;                // 248KB
    const int64_t ubAvail = UB - (int64_t)CACHE_BUF_SIZE;  // 237568
    const int64_t core   = 56;      // coreNum = 56
    const uint64_t cl    = 256;     // cacheLineSize = 256

    // fp16: A=256B => 128 elements, R=1024000B => 512000 elements
    {
        int64_t dsz = 2;
        int64_t blkE = 32 / dsz;    // 16 (blockSize=32)
        int64_t clE  = static_cast<int64_t>(cl) / dsz;  // 128
        int64_t R_elems = 1024000 / dsz;  // 512000
        int64_t A_elems = 256 / dsz;      // 128

        printf("\n========== fp16 (dtypeSize=2) ==========\n");
        printf("  blkE=%ld clE=%ld R=%ld A=%ld ubAvail=%ld core=%ld\n",
               blkE, clE, R_elems, A_elems, ubAvail, core);

        Params p = {};
        p.r = R_elems; p.a = A_elems;
        CalcSceneOne(R_elems, A_elems, core, ubAvail, dsz, blkE, clE, p, false);
        Print("fp16-noDB", p, cl);

        p = Params{};
        p.r = R_elems; p.a = A_elems;
        CalcSceneOne(R_elems, A_elems, core, ubAvail, dsz, blkE, clE, p, true);
        Print("fp16-DB", p, cl);
    }

    // fp32: A=256B => 64 elements, R=1024000B => 256000 elements
    {
        int64_t dsz = 4;
        int64_t blkE = 32 / dsz;    // 8 (blockSize=32)
        int64_t clE  = static_cast<int64_t>(cl) / dsz;  // 64
        int64_t R_elems = 1024000 / dsz;  // 256000
        int64_t A_elems = 256 / dsz;      // 64

        printf("\n========== fp32 (dtypeSize=4) ==========\n");
        printf("  blkE=%ld clE=%ld R=%ld A=%ld ubAvail=%ld core=%ld\n",
               blkE, clE, R_elems, A_elems, ubAvail, core);

        Params p = {};
        p.r = R_elems; p.a = A_elems;
        CalcSceneOne(R_elems, A_elems, core, ubAvail, dsz, blkE, clE, p, false);
        Print("fp32-noDB", p, cl);

        p = Params{};
        p.r = R_elems; p.a = A_elems;
        CalcSceneOne(R_elems, A_elems, core, ubAvail, dsz, blkE, clE, p, true);
        Print("fp32-DB", p, cl);
    }

    return 0;
}
