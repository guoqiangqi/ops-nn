/* test_aclnn_block_lstm.cpp -- the INSTALLED BlockLSTM / BlockLstmGrad, reached through aclnn.
 *
 * The arithmetic is already pinned: the same kernel sources, launched raw with `<<<>>>`,
 * agree with this same oracle at 9 shapes (forward worst 2.2e-06, backward worst 9.0e-07).
 * So this test is not asking "does the LSTM compute the right thing". It is asking whether
 * the PACKAGE -- OpDef, InferShape, TilingFunc, the generated aclnn wrapper, the
 * socVersion-indexed kernel binary, the framework's workspace and its blockDim -- changed
 * any of it.
 *
 * Same oracle as the probes (blstm_oracle.h), on purpose.
 *
 * `seq_len_max` goes in as an aclIntArray, NOT an aclTensor.
 *
 * `w_grad` / `b_grad` are uploaded ZEROED because the kernel accumulates into them with GM
 * atomic add. Everything else is POISONED with -1234.5.
 *
 *   ./taclnn T B I H [seqLenMax]
 */
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "acl/acl.h"
#include "aclnnop/aclnn_block_lstm.h"
#include "aclnnop/aclnn_block_lstm_grad.h"

#include "blstm_oracle.h"

#define OK(e) do { auto _r = (e); if (_r != 0) { \
    printf("FAIL %s -> %d\n     %s\n", #e, (int)_r, aclGetRecentErrMsg()); return 1; } } while (0)

namespace {

constexpr float POISON = -1234.5f;
constexpr int G = blstmref::G;

struct Ten {
    aclTensor* t = nullptr;
    void* dev = nullptr;
    size_t n = 0;
    std::vector<int64_t> shp, st;
};

int Make(Ten& o, std::vector<int64_t> shape, const float* host, float fill)
{
    o.shp = std::move(shape);
    o.n = 1;
    for (auto d : o.shp) { o.n *= (size_t)d; }
    const size_t bytes = o.n * sizeof(float);
    OK(aclrtMalloc(&o.dev, bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    if (host != nullptr) {
        OK(aclrtMemcpy(o.dev, bytes, host, bytes, ACL_MEMCPY_HOST_TO_DEVICE));
    } else {
        std::vector<float> f(o.n, fill);
        OK(aclrtMemcpy(o.dev, bytes, f.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE));
    }
    o.st.assign(o.shp.size(), 1);
    for (int q = (int)o.shp.size() - 2; q >= 0; --q) { o.st[q] = o.st[q + 1] * o.shp[q + 1]; }
    o.t = aclCreateTensor(o.shp.data(), o.shp.size(), ACL_FLOAT, o.st.data(), 0, ACL_FORMAT_ND,
                          o.shp.data(), o.shp.size(), o.dev);
    return 0;
}

std::vector<float> Down(const Ten& t)
{
    std::vector<float> h(t.n, 0.0f);
    aclrtMemcpy(h.data(), t.n * sizeof(float), t.dev, t.n * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
    return h;
}

}   // namespace

int main(int argc, char** argv)
{
    setbuf(stdout, nullptr);
    const int T = argc > 1 ? atoi(argv[1]) : 8;
    const int B = argc > 2 ? atoi(argv[2]) : 16;
    const int I = argc > 3 ? atoi(argv[3]) : 32;
    const int H = argc > 4 ? atoi(argv[4]) : 64;
    const int SL = argc > 5 ? atoi(argv[5]) : T;
    const int K = I + H, N = G * H;
    const size_t PL = (size_t)T * B * H;

    OK(aclInit(nullptr));
    OK(aclrtSetDevice(0));
    aclrtStream stream = nullptr;
    OK(aclrtCreateStream(&stream));

    srand(7);
    auto rnd = [](int n, float s) {
        std::vector<float> v(n);
        for (int i = 0; i < n; ++i) { v[i] = s * ((float)rand() / RAND_MAX * 2.0f - 1.0f); }
        return v;
    };
    std::vector<float> x = rnd(T * B * I, 1.0f), cs0 = rnd(B * H, 0.1f), h0 = rnd(B * H, 0.1f),
                       w = rnd(K * N, 0.3f), bv = rnd(N, 0.1f);
    std::vector<float> zeroH(H, 0.0f);
    std::vector<float> csg = rnd(T * B * H, 0.3f), hgr = rnd(T * B * H, 1.0f);

    std::vector<float> ri(PL), rcs(PL), rf(PL), ro(PL), rci(PL), rco(PL), rh(PL);
    blstmref::ForwardMasked(T, B, I, H, SL, x, cs0, h0, w, bv,
                            &ri, &rcs, &rf, &ro, &rci, &rco, &rh);
    std::vector<float> fi(PL), fcs(PL), ff(PL), fo(PL), fci(PL), fco(PL), fh(PL);
    blstmref::Forward(T, B, I, H, x, cs0, h0, w, bv, &fi, &fcs, &ff, &fo, &fci, &fco, &fh);

    int64_t slm = SL;
    const aclIntArray* slmArr = aclCreateIntArray(&slm, 1);
    Ten tX, tCs0, tH0, tW, tWci, tWcf, tWco, tB;
    OK(Make(tX, {T, B, I}, x.data(), 0.0f));
    OK(Make(tCs0, {B, H}, cs0.data(), 0.0f));
    OK(Make(tH0, {B, H}, h0.data(), 0.0f));
    OK(Make(tW, {K, N}, w.data(), 0.0f));
    OK(Make(tWci, {H}, zeroH.data(), 0.0f));
    OK(Make(tWcf, {H}, zeroH.data(), 0.0f));
    OK(Make(tWco, {H}, zeroH.data(), 0.0f));
    OK(Make(tB, {N}, bv.data(), 0.0f));

    Ten oI, oCs, oF, oO, oCi, oCo, oH;
    Ten* fwdOut[7] = {&oI, &oCs, &oF, &oO, &oCi, &oCo, &oH};
    for (int q = 0; q < 7; ++q) { OK(Make(*fwdOut[q], {T, B, H}, nullptr, POISON)); }

    uint64_t wsF = 0;
    aclOpExecutor* exF = nullptr;
    OK(aclnnBlockLstmGetWorkspaceSize(slmArr, tX.t, tCs0.t, tH0.t, tW.t, tWci.t, tWcf.t, tWco.t,
                                        tB.t, 0.0, 0.0, false, (char*)"ifco",
                                        oI.t, oCs.t, oF.t, oO.t, oCi.t, oCo.t, oH.t, &wsF, &exF));
    void* wsFp = nullptr;
    if (wsF != 0) { OK(aclrtMalloc(&wsFp, wsF, ACL_MEM_MALLOC_HUGE_FIRST)); }
    OK(aclnnBlockLstm(wsFp, wsF, exF, stream));
    OK(aclrtSynchronizeStream(stream));

    const char* fname[7] = {"i", "cs", "f", "o", "ci", "co", "h"};
    const std::vector<float>* fref[7] = {&ri, &rcs, &rf, &ro, &rci, &rco, &rh};
    float worstF = 0.0f;
    const char* whereF = "";
    int unwrittenF = 0;
    for (int q = 0; q < 7; ++q) {
        const std::vector<float> got = Down(*fwdOut[q]);
        for (size_t e = 0; e < got.size(); ++e) { unwrittenF += (got[e] == POISON); }
        const float r = blstmref::Rel(got, *fref[q], 1.0f);
        if (r > worstF) { worstF = r; whereF = fname[q]; }
    }

    std::vector<float> rxg((size_t)T * B * I), rcsp((size_t)B * H), rhp((size_t)B * H),
                       rwg((size_t)K * N), rbg(N), rdg((size_t)T * B * N);
    blstmref::Backward(T, B, I, H, SL, x, cs0, h0, w, fi, fcs, ff, fo, fci, fco, fh, csg, hgr,
                       &rxg, &rcsp, &rhp, &rwg, &rbg, &rdg);

    Ten gI, gCs, gF, gO, gCi, gCo, gH, gCsG, gHG;
    OK(Make(gI, {T, B, H}, fi.data(), 0.0f));
    OK(Make(gCs, {T, B, H}, fcs.data(), 0.0f));
    OK(Make(gF, {T, B, H}, ff.data(), 0.0f));
    OK(Make(gO, {T, B, H}, fo.data(), 0.0f));
    OK(Make(gCi, {T, B, H}, fci.data(), 0.0f));
    OK(Make(gCo, {T, B, H}, fco.data(), 0.0f));
    OK(Make(gH, {T, B, H}, fh.data(), 0.0f));
    OK(Make(gCsG, {T, B, H}, csg.data(), 0.0f));
    OK(Make(gHG, {T, B, H}, hgr.data(), 0.0f));

    Ten oXg, oCsp, oHp, oWg, oWciG, oWcfG, oWcoG, oBg;
    OK(Make(oXg, {T, B, I}, nullptr, POISON));
    OK(Make(oCsp, {B, H}, nullptr, POISON));
    OK(Make(oHp, {B, H}, nullptr, POISON));
    OK(Make(oWg, {K, N}, nullptr, 0.0f));
    OK(Make(oBg, {N}, nullptr, 0.0f));
    OK(Make(oWciG, {H}, nullptr, POISON));
    OK(Make(oWcfG, {H}, nullptr, POISON));
    OK(Make(oWcoG, {H}, nullptr, POISON));

    uint64_t wsG = 0;
    aclOpExecutor* exG = nullptr;
    OK(aclnnBlockLstmGradGetWorkspaceSize(slmArr, tX.t, tCs0.t, tH0.t, tW.t, tWci.t, tWcf.t,
                                            tWco.t, tB.t, gI.t, gCs.t, gF.t, gO.t, gCi.t, gCo.t,
                                            gH.t, gCsG.t, gHG.t, false, (char*)"ifco",
                                            oXg.t, oCsp.t, oHp.t, oWg.t, oWciG.t, oWcfG.t,
                                            oWcoG.t, oBg.t, &wsG, &exG));
    void* wsGp = nullptr;
    if (wsG != 0) { OK(aclrtMalloc(&wsGp, wsG, ACL_MEM_MALLOC_HUGE_FIRST)); }
    OK(aclnnBlockLstmGrad(wsGp, wsG, exG, stream));
    OK(aclrtSynchronizeStream(stream));

    struct { const char* nm; Ten* t; const std::vector<float>* ref; } gOut[5] = {
        {"x_grad", &oXg, &rxg}, {"cs_prev_grad", &oCsp, &rcsp}, {"h_prev_grad", &oHp, &rhp},
        {"w_grad", &oWg, &rwg}, {"b_grad", &oBg, &rbg},
    };
    float worstG = 0.0f;
    const char* whereG = "";
    int unwrittenG = 0;
    for (int q = 0; q < 5; ++q) {
        const std::vector<float> got = Down(*gOut[q].t);
        for (size_t e = 0; e < got.size(); ++e) { unwrittenG += (got[e] == POISON); }
        const float r = blstmref::Rel(got, *gOut[q].ref, 1e-6f);
        if (r > worstG) { worstG = r; whereG = gOut[q].nm; }
    }
    int peepPoison = 0, peepNonZero = 0;
    Ten* peep[3] = {&oWciG, &oWcfG, &oWcoG};
    for (int q = 0; q < 3; ++q) {
        const std::vector<float> got = Down(*peep[q]);
        for (size_t e = 0; e < got.size(); ++e) {
            peepPoison += (got[e] == POISON);
            peepNonZero += (got[e] != 0.0f && got[e] != POISON);
        }
    }

    const bool ok = worstF < 2e-5f && unwrittenF == 0 && worstG < 2e-5f && unwrittenG == 0 &&
                    peepPoison == 0 && peepNonZero == 0;
    printf("T=%d B=%d I=%d H=%d seq=%d  wsF=%llu wsG=%llu\n", T, B, I, H, SL,
           (unsigned long long)wsF, (unsigned long long)wsG);
    printf("RESULT: %s fwd=%.3e (%s) bwd=%.3e (%s) unwritten=%d/%d peep_unwritten=%d peep_nonzero=%d\n",
           ok ? "PASS" : "FAIL", worstF, whereF, worstG, whereG, unwrittenF, unwrittenG,
           peepPoison, peepNonZero);

    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();
    return ok ? 0 : 1;
}
