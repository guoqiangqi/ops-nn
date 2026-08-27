/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_lstm_grad.cpp
 * \brief LstmGrad kernel unit test on the CPU simulator.
 *
 * The archive inputs are SYNTHESISED BY A FORWARD REFERENCE in this file rather than read from a
 * fixture, so h, c, i, j, f, o and tanhc are mutually consistent by construction -- an archive whose
 * gates do not correspond to its states would make every gradient wrong for a reason that has nothing
 * to do with the backward.
 *
 * The backward reference is then written out independently, in double precision, from the BPTT
 * equations. Comparing against a recorded output instead would carry the gate order over from
 * whatever produced the recording, and a wrong gate permutation leaves the gradient smooth and
 * plausible.
 *
 * The tiling is filled by calling THE SAME host pickers the operator's TilingFunc calls.
 *
 * Unlike the forward, this kernel contains no Compares/Select, so the CPU simulator's
 * predicate-register model is not involved and the whole kernel can be scored here.
 */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <memory>
#include <vector>
#include <gtest/gtest.h>
#include "tikicpulib.h"

#include "../../../op_host/arch35/lstm_grad_budget.h"
#include "../../../op_kernel/arch35/lstm_grad_tiling_data.h"

extern "C" __global__ __aicore__ void lstm_grad(GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR init_h, GM_ADDR init_c,
                                                GM_ADDR h, GM_ADDR c, GM_ADDR in_i, GM_ADDR in_j, GM_ADDR in_f,
                                                GM_ADDR in_o, GM_ADDR tanhc, GM_ADDR dy, GM_ADDR dh, GM_ADDR dc,
                                                GM_ADDR seq_length, GM_ADDR dw, GM_ADDR db, GM_ADDR dx, GM_ADDR dh_prev,
                                                GM_ADDR dc_prev, GM_ADDR workspace, GM_ADDR tiling);

namespace {

constexpr uint32_t kGates = 4;
constexpr float kTol = 1e-4F;

struct Shape {
    uint32_t t, b, i, h;
};

struct GmDeleter {
    void operator()(uint8_t* ptr) const
    {
        if (ptr != nullptr) {
            AscendC::GmFree(ptr);
        }
    }
};
using GmBuffer = std::unique_ptr<uint8_t, GmDeleter>;

GmBuffer AllocGm(size_t bytes)
{
    auto buf = GmBuffer(static_cast<uint8_t*>(AscendC::GmAlloc(bytes)));
    if (buf != nullptr) {
        std::memset(buf.get(), 0, bytes);
    }
    return buf;
}

float* AsFloat(const GmBuffer& buf) { return reinterpret_cast<float*>(buf.get()); }

float FillValue(uint32_t seed) { return 0.05F * static_cast<float>((seed * 37U) % 41U) - 1.0F; }

double Sigmoid(double v) { return 1.0 / (1.0 + std::exp(-v)); }

/* Gate columns of `w` are ordered i, f, j, o. Rows [0, I) pair with x; rows [I, I+H) are W_hh already
 * transposed and pair with h_{t-1}. */
struct Forward {
    std::vector<float> h, c, gi, gj, gf, go, tanhc; // each [T][B][H], as the kernel will read them
};

Forward RunForwardReference(const Shape& s, const float* x, const float* w, const float* bias, const float* h0,
                            const float* c0)
{
    const uint32_t plane = s.t * s.b * s.h;
    Forward fwdRef;
    for (auto* v : {&fwdRef.h, &fwdRef.c, &fwdRef.gi, &fwdRef.gj, &fwdRef.gf, &fwdRef.go, &fwdRef.tanhc}) {
        v->assign(plane, 0.0F);
    }
    std::vector<double> hPrev(s.b * s.h);
    std::vector<double> cPrev(s.b * s.h);
    for (uint32_t k = 0; k < s.b * s.h; ++k) {
        hPrev[k] = h0[k];
        cPrev[k] = c0[k];
    }
    const uint32_t wCols = kGates * s.h;
    for (uint32_t t = 0; t < s.t; ++t) {
        for (uint32_t b = 0; b < s.b; ++b) {
            for (uint32_t hh = 0; hh < s.h; ++hh) {
                double pre[kGates];
                for (uint32_t g = 0; g < kGates; ++g) {
                    double acc = bias[g * s.h + hh];
                    for (uint32_t k = 0; k < s.i; ++k) {
                        acc += static_cast<double>(x[(t * s.b + b) * s.i + k]) * w[k * wCols + g * s.h + hh];
                    }
                    for (uint32_t k = 0; k < s.h; ++k) {
                        acc += hPrev[b * s.h + k] * w[(s.i + k) * wCols + g * s.h + hh];
                    }
                    pre[g] = acc;
                }
                const double gateI = Sigmoid(pre[0]);
                const double gateF = Sigmoid(pre[1]);
                const double gateJ = std::tanh(pre[2]);
                const double gateO = Sigmoid(pre[3]);
                const double cNew = gateF * cPrev[b * s.h + hh] + gateI * gateJ;
                const double tanhCNew = std::tanh(cNew);
                const uint32_t off = (t * s.b + b) * s.h + hh;
                fwdRef.gi[off] = static_cast<float>(gateI);
                fwdRef.gf[off] = static_cast<float>(gateF);
                fwdRef.gj[off] = static_cast<float>(gateJ);
                fwdRef.go[off] = static_cast<float>(gateO);
                fwdRef.c[off] = static_cast<float>(cNew);
                fwdRef.tanhc[off] = static_cast<float>(tanhCNew);
                fwdRef.h[off] = static_cast<float>(gateO * tanhCNew);
            }
        }
        for (uint32_t b = 0; b < s.b; ++b) {
            for (uint32_t hh = 0; hh < s.h; ++hh) {
                const uint32_t off = (t * s.b + b) * s.h + hh;
                hPrev[b * s.h + hh] = fwdRef.h[off];
                cPrev[b * s.h + hh] = fwdRef.c[off];
            }
        }
    }
    return fwdRef;
}

struct Backward {
    std::vector<double> dx;     // [T][B][I]
    std::vector<double> dw;     // [I+H][4H]
    std::vector<double> db;     // [4H]
    std::vector<double> dhPrev; // [B][H]
    std::vector<double> dcPrev; // [B][H]
};

/* dy is the gradient of the OUTPUT SEQUENCE and is added at every step; dh and dc are the gradients
 * of the returned FINAL states and seed the carries. Seeding from dy[T-1] instead would count it
 * twice, and adding dc per step would apply the final cell gradient everywhere. */
Backward RunBackwardReference(const Shape& s, const float* x, const float* w, const Forward& f, const float* h0,
                              const float* c0, const float* dy, const float* dhIn, const float* dcIn)
{
    const uint32_t wCols = kGates * s.h;
    Backward g;
    g.dx.assign(static_cast<size_t>(s.t) * s.b * s.i, 0.0);
    g.dw.assign(static_cast<size_t>(s.i + s.h) * wCols, 0.0);
    g.db.assign(wCols, 0.0);
    g.dhPrev.assign(static_cast<size_t>(s.b) * s.h, 0.0);
    g.dcPrev.assign(static_cast<size_t>(s.b) * s.h, 0.0);

    std::vector<double> dhCarry(s.b * s.h);
    std::vector<double> dcCarry(s.b * s.h);
    for (uint32_t k = 0; k < s.b * s.h; ++k) {
        dhCarry[k] = dhIn[k];
        dcCarry[k] = dcIn[k];
    }

    std::vector<double> dG(s.b * wCols);
    for (uint32_t step = 0; step < s.t; ++step) {
        const uint32_t t = s.t - 1U - step;
        for (uint32_t b = 0; b < s.b; ++b) {
            for (uint32_t hh = 0; hh < s.h; ++hh) {
                const uint32_t off = (t * s.b + b) * s.h + hh;
                const double gi = f.gi[off];
                const double gf = f.gf[off];
                const double gj = f.gj[off];
                const double go = f.go[off];
                const double gco = f.tanhc[off];
                const double cPrev = (t == 0U) ? static_cast<double>(c0[b * s.h + hh]) :
                                                 static_cast<double>(f.c[((t - 1U) * s.b + b) * s.h + hh]);

                const double dhv = dhCarry[b * s.h + hh] + dy[off];
                double dcv = dcCarry[b * s.h + hh] + (1.0 - gco * gco) * dhv * go;

                const double dO = dhv * gco * go * (1.0 - go);
                const double dJ = dcv * gi * (1.0 - gj * gj);
                const double dI = dcv * gj * gi * (1.0 - gi);
                const double dF = dcv * cPrev * gf * (1.0 - gf);
                dcCarry[b * s.h + hh] = dcv * gf;

                dG[b * wCols + 0U * s.h + hh] = dI;
                dG[b * wCols + 1U * s.h + hh] = dF;
                dG[b * wCols + 2U * s.h + hh] = dJ;
                dG[b * wCols + 3U * s.h + hh] = dO;
            }
        }
        for (uint32_t b = 0; b < s.b; ++b) {
            // dh for the earlier step: dG_t @ W_hh, over all 4H gate columns
            for (uint32_t hh = 0; hh < s.h; ++hh) {
                double acc = 0.0;
                for (uint32_t n = 0; n < wCols; ++n) {
                    acc += dG[b * wCols + n] * w[(s.i + hh) * wCols + n];
                }
                dhCarry[b * s.h + hh] = acc;
            }
            // dx
            for (uint32_t ii = 0; ii < s.i; ++ii) {
                double acc = 0.0;
                for (uint32_t n = 0; n < wCols; ++n) {
                    acc += dG[b * wCols + n] * w[ii * wCols + n];
                }
                g.dx[(t * s.b + b) * s.i + ii] = acc;
            }
            // dw and db, reducing over both t and b
            for (uint32_t n = 0; n < wCols; ++n) {
                const double dgv = dG[b * wCols + n];
                g.db[n] += dgv;
                for (uint32_t ii = 0; ii < s.i; ++ii) {
                    g.dw[ii * wCols + n] += static_cast<double>(x[(t * s.b + b) * s.i + ii]) * dgv;
                }
                for (uint32_t hh = 0; hh < s.h; ++hh) {
                    const double hPrev = (t == 0U) ? static_cast<double>(h0[b * s.h + hh]) :
                                                     static_cast<double>(f.h[((t - 1U) * s.b + b) * s.h + hh]);
                    g.dw[(s.i + hh) * wCols + n] += hPrev * dgv;
                }
            }
        }
    }
    g.dhPrev = dhCarry;
    g.dcPrev = dcCarry;
    return g;
}

void ExpectNear(const char* name, const float* actual, const std::vector<double>& expect, float tol)
{
    for (size_t k = 0; k < expect.size(); ++k) {
        EXPECT_NEAR(actual[k], static_cast<float>(expect[k]), tol) << name << " element " << k;
    }
}

void RunShape(const Shape& s)
{
    const uint32_t mBlk = fwd::PickRowsPerBlock(s.b, lstmtiling::MAX_CLUSTERS);
    ASSERT_GT(mBlk, 0U);
    ASSERT_EQ(s.b % mBlk, 0U);
    ASSERT_TRUE(lgradtiling::RecurrenceFits(s.b, s.i, s.h, s.t, mBlk));
    uint32_t tcX = 0;
    uint32_t iChunk = 0;
    uint32_t tcW = 0;
    uint32_t jChunk = 0;
    ASSERT_TRUE(lgradtiling::PickGradTiling(s.b, s.i, s.h, s.t, s.t, mBlk, &tcX, &iChunk, &tcW, &jChunk));

    const uint32_t wCols = kGates * s.h;
    const size_t seqBytes = static_cast<size_t>(s.t) * s.b * s.h * sizeof(float);
    const size_t stateBytes = static_cast<size_t>(s.b) * s.h * sizeof(float);

    GmBuffer x = AllocGm(static_cast<size_t>(s.t) * s.b * s.i * sizeof(float));
    GmBuffer w = AllocGm(static_cast<size_t>(s.i + s.h) * wCols * sizeof(float));
    GmBuffer bias = AllocGm(static_cast<size_t>(wCols) * sizeof(float));
    GmBuffer initH = AllocGm(stateBytes);
    GmBuffer initC = AllocGm(stateBytes);
    GmBuffer inH = AllocGm(seqBytes);
    GmBuffer inC = AllocGm(seqBytes);
    GmBuffer inI = AllocGm(seqBytes);
    GmBuffer inJ = AllocGm(seqBytes);
    GmBuffer inF = AllocGm(seqBytes);
    GmBuffer inO = AllocGm(seqBytes);
    GmBuffer inTanhc = AllocGm(seqBytes);
    GmBuffer dy = AllocGm(seqBytes);
    GmBuffer dhIn = AllocGm(stateBytes);
    GmBuffer dcIn = AllocGm(stateBytes);
    GmBuffer seqLength = AllocGm(sizeof(int64_t));
    /* dw and db START ZEROED: the kernel accumulates into them with an atomic add. AllocGm memsets. */
    GmBuffer dw = AllocGm(static_cast<size_t>(s.i + s.h) * wCols * sizeof(float));
    GmBuffer db = AllocGm(static_cast<size_t>(wCols) * sizeof(float));
    GmBuffer dx = AllocGm(static_cast<size_t>(s.t) * s.b * s.i * sizeof(float));
    GmBuffer dhPrev = AllocGm(stateBytes);
    GmBuffer dcPrev = AllocGm(stateBytes);
    GmBuffer tiling = AllocGm(sizeof(LstmGradTilingData));
    ASSERT_NE(x.get(), nullptr);
    ASSERT_NE(tiling.get(), nullptr);

    auto* td = reinterpret_cast<LstmGradTilingData*>(tiling.get());
    td->batch = s.b;
    td->inputSize = s.i;
    td->hiddenSize = s.h;
    td->timeStep = s.t;
    td->seqLenMax = s.t;
    td->rowsPerBlock = mBlk;
    td->blockDim = s.b / mBlk;
    td->tChunkX = tcX;
    td->iChunk = iChunk;
    td->tChunkW = tcW;
    td->jChunk = jChunk;
    td->offDg = 0;
    td->offXhT = s.t * s.b * kGates * s.h;
    const size_t wsFloats = static_cast<size_t>(td->offXhT) +
                            static_cast<size_t>(td->blockDim) * (s.i + s.h) * s.t * mBlk;
    GmBuffer workspace = AllocGm(wsFloats * sizeof(float));
    ASSERT_NE(workspace.get(), nullptr);

    for (uint32_t k = 0; k < s.t * s.b * s.i; ++k) {
        AsFloat(x)[k] = FillValue(k + 1U);
    }
    for (uint32_t k = 0; k < (s.i + s.h) * wCols; ++k) {
        AsFloat(w)[k] = 0.1F * FillValue(k + 7U);
    }
    for (uint32_t k = 0; k < wCols; ++k) {
        AsFloat(bias)[k] = 0.2F * FillValue(k + 3U);
    }
    for (uint32_t k = 0; k < s.b * s.h; ++k) {
        AsFloat(initH)[k] = 0.3F * FillValue(k + 11U);
        AsFloat(initC)[k] = 0.4F * FillValue(k + 13U);
        AsFloat(dhIn)[k] = 0.1F * FillValue(k + 17U);
        AsFloat(dcIn)[k] = 0.1F * FillValue(k + 19U);
    }
    for (uint32_t k = 0; k < s.t * s.b * s.h; ++k) {
        AsFloat(dy)[k] = 0.2F * FillValue(k + 23U);
    }

    /* The archive the kernel reads is produced by the forward reference, so it is self-consistent. */
    const Forward fwdRef = RunForwardReference(s, AsFloat(x), AsFloat(w), AsFloat(bias), AsFloat(initH),
                                               AsFloat(initC));
    std::memcpy(inH.get(), fwdRef.h.data(), seqBytes);
    std::memcpy(inC.get(), fwdRef.c.data(), seqBytes);
    std::memcpy(inI.get(), fwdRef.gi.data(), seqBytes);
    std::memcpy(inJ.get(), fwdRef.gj.data(), seqBytes);
    std::memcpy(inF.get(), fwdRef.gf.data(), seqBytes);
    std::memcpy(inO.get(), fwdRef.go.data(), seqBytes);
    std::memcpy(inTanhc.get(), fwdRef.tanhc.data(), seqBytes);

    const Backward ref = RunBackwardReference(s, AsFloat(x), AsFloat(w), fwdRef, AsFloat(initH), AsFloat(initC),
                                              AsFloat(dy), AsFloat(dhIn), AsFloat(dcIn));

    AscendC::SetKernelMode(KernelMode::MIX_MODE);
    ICPU_RUN_KF(lstm_grad, td->blockDim, x.get(), w.get(), bias.get(), initH.get(), initC.get(), inH.get(), inC.get(),
                inI.get(), inJ.get(), inF.get(), inO.get(), inTanhc.get(), dy.get(), dhIn.get(), dcIn.get(),
                seqLength.get(), dw.get(), db.get(), dx.get(), dhPrev.get(), dcPrev.get(), workspace.get(),
                tiling.get());

    ExpectNear("dx", AsFloat(dx), ref.dx, kTol);
    ExpectNear("dh_prev", AsFloat(dhPrev), ref.dhPrev, kTol);
    ExpectNear("dc_prev", AsFloat(dcPrev), ref.dcPrev, kTol);
    /* dw and db reduce over both t and b, so they carry more accumulated rounding than the per-row
     * outputs, and their join is a GM atomic add whose order is not fixed. The tolerance is loosened
     * for that reason, not to paper over a discrepancy. */
    ExpectNear("dw", AsFloat(dw), ref.dw, 1e-3F);
    ExpectNear("db", AsFloat(db), ref.db, 1e-3F);
}

} // namespace

class LstmGradKernel : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "LstmGradKernel SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "LstmGradKernel TearDown" << std::endl; }
};

TEST_F(LstmGradKernel, lstm_grad_kernel_matches_reference_at_a_whole_vector_repeat) { RunShape({2U, 2U, 16U, 64U}); }

/* The smallest legal hidden size. It drives the buffers whose byte length is only just expressible:
 * the [rowsMax] scalar gather that BuildXhT uses is 4 bytes at one row per AIV, which is why its
 * element count is rounded to a 32-byte block. */
TEST_F(LstmGradKernel, lstm_grad_kernel_matches_reference_at_the_smallest_hidden_size) { RunShape({2U, 2U, 8U, 8U}); }
