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
 * \file test_lstm_grad_infershape.cpp
 * \brief LstmGrad InferShape unit tests.
 */

#include <iostream>
#include <vector>
#include <gtest/gtest.h>
#include "infershape_case_executor.h"

namespace {

constexpr int64_t T = 8;
constexpr int64_t B = 16;
constexpr int64_t I = 32;
constexpr int64_t H = 64;
constexpr int64_t G4H = 4 * H;

using TensorDesc = gert::InfershapeContextPara::TensorDescription;

std::vector<TensorDesc> MakeInputs()
{
    const TensorDesc seqPlane = {{{T, B, H}, {T, B, H}}, ge::DT_FLOAT, ge::FORMAT_ND};
    const TensorDesc statePlane = {{{B, H}, {B, H}}, ge::DT_FLOAT, ge::FORMAT_ND};
    return {
        {{{T, B, I}, {T, B, I}}, ge::DT_FLOAT, ge::FORMAT_ND},       // x
        {{{I + H, G4H}, {I + H, G4H}}, ge::DT_FLOAT, ge::FORMAT_ND}, // w
        {{{G4H}, {G4H}}, ge::DT_FLOAT, ge::FORMAT_ND},               // b
        statePlane,                                                  // init_h
        statePlane,                                                  // init_c
        seqPlane,                                                    // h
        seqPlane,                                                    // c
        seqPlane,                                                    // i
        seqPlane,                                                    // j
        seqPlane,                                                    // f
        seqPlane,                                                    // o
        seqPlane,                                                    // tanhc
        seqPlane,                                                    // dy
        statePlane,                                                  // dh
        statePlane,                                                  // dc
    };
}

std::vector<TensorDesc> MakeOutputs()
{
    return {
        {{{I + H, G4H}, {I + H, G4H}}, ge::DT_FLOAT, ge::FORMAT_ND}, // dw
        {{{G4H}, {G4H}}, ge::DT_FLOAT, ge::FORMAT_ND},               // db
        {{{T, B, I}, {T, B, I}}, ge::DT_FLOAT, ge::FORMAT_ND},       // dx
        {{{B, H}, {B, H}}, ge::DT_FLOAT, ge::FORMAT_ND},             // dh_prev
        {{{B, H}, {B, H}}, ge::DT_FLOAT, ge::FORMAT_ND},             // dc_prev
    };
}

} // namespace

class LstmGradInfershape : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "LstmGradInfershape SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "LstmGradInfershape TearDown" << std::endl; }
};

/* Every output mirrors the shape of the input it differentiates, and the shapes are COPIED from those
 * inputs rather than recomputed from T / B / I / H. Recomputing would let the same number arrive from
 * two directions, and one of them could be wrong without contradicting the other. */
TEST_F(LstmGradInfershape, lstm_grad_infershape_outputs_mirror_their_inputs)
{
    gert::InfershapeContextPara para("LstmGrad", MakeInputs(), MakeOutputs(),
                                     {
                                         {"direction", Ops::NN::AnyValue::CreateFrom<std::string>("UNIDIRECTIONAL")},
                                         {"gate_order", Ops::NN::AnyValue::CreateFrom<std::string>("ifjo")},
                                     });
    std::vector<std::vector<int64_t>> expect = {
        {I + H, G4H}, // dw   <- w
        {G4H},        // db   <- b
        {T, B, I},    // dx   <- x
        {B, H},       // dh_prev <- init_h
        {B, H},       // dc_prev <- init_c
    };
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, expect);
}
