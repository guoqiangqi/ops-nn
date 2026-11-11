/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or
 * modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 *
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS
 * SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT
 * NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of
 * the software repository for the full text of the License.
 */

// Standalone Host serialization regression; build both with and without CHECK_ARCH35.
#include <cassert>
#include <cstring>
#include <iostream>
#include <vector>
#ifdef CHECK_ARCH35
#include "loss/chunk_loss_grad/op_host/arch35/chunk_loss_grad_tiling.h"
#include "loss/chunk_loss_grad/op_kernel/arch35/chunk_loss_grad_tiling_data.h"
using Host = optiling::ChunkLossGradArch35TilingData;
using Wire = ChunkLossGradArch35TilingData;
#else
#include "loss/chunk_loss_grad/op_host/arch22/chunk_loss_grad_tiling.h"
#include "loss/chunk_loss_grad/op_kernel/arch22/chunk_loss_grad_tiling_data.h"
using Host = optiling::ChunkLossGradArch22TilingData;
using Wire = ChunkLossGradArch22TilingData;
#endif
int main()
{
    Host host;
    host.set_ignoreIndex(INT64_MIN + 3);
    host.set_alpha(1.25f);
    host.set_reserved(0);
    host.set_numTokens(129);
    host.set_hiddenDim(4097);
    host.set_vocabSize(257);
    host.set_coreNum(3);
    host.set_tokenTile(32);
    host.set_vocabTile(128);
    host.set_vectorChunk(4096);
    host.set_logitsBytes(16384);
    host.set_logitsGradBytes(8192);
    host.set_partialBytes(2097664);
    host.set_coreWorkspaceBytes(4219904);
    host.logitsTiling.set_M(32);
    host.logitsTiling.set_N(128);
    host.logitsTiling.set_Ka(4097);
    host.logitsTiling.set_baseM(16);
    host.logitsTiling.set_baseN(64);
    host.logitsTiling.set_baseK(256);
    host.weightTiling.set_M(128);
    host.weightTiling.set_N(4097);
    host.weightTiling.set_Ka(32);
    host.weightTiling.set_baseM(32);
    host.weightTiling.set_baseN(128);
    host.weightTiling.set_baseK(32);
#ifdef CHECK_ARCH35
    host.set_scheduleMode(2);
    host.set_tokenPitch(144);
    host.set_cacheElements(192);
    host.set_residentAccum(1);
    host.set_accumElements(272);
    host.set_slotCount(2);
#endif
    assert(host.GetDataSize() == sizeof(Wire));
    std::vector<unsigned char> buffer(host.GetDataSize());
    host.SaveToBuffer(buffer.data(), buffer.size());
    Wire wire;
    std::memcpy(&wire, buffer.data(), sizeof(wire));
    assert(wire.ignoreIndex == INT64_MIN + 3);
    assert(wire.alpha == 1.25f && wire.reserved == 0);
    assert(wire.numTokens == 129 && wire.hiddenDim == 4097 && wire.vocabSize == 257);
    assert(wire.coreNum == 3 && wire.tokenTile == 32 && wire.vocabTile == 128 && wire.vectorChunk == 4096);
    assert(wire.logitsBytes == 16384 && wire.logitsGradBytes == 8192 && wire.partialBytes == 2097664);
    assert(wire.coreWorkspaceBytes == 4219904);
    assert(wire.logitsTiling.M == 32 && wire.logitsTiling.N == 128 && wire.logitsTiling.Ka == 4097);
    assert(wire.logitsTiling.baseM == 16 && wire.logitsTiling.baseN == 64 && wire.logitsTiling.baseK == 256);
    assert(wire.weightTiling.M == 128 && wire.weightTiling.N == 4097 && wire.weightTiling.Ka == 32);
    assert(wire.weightTiling.baseM == 32 && wire.weightTiling.baseN == 128 && wire.weightTiling.baseK == 32);
#ifdef CHECK_ARCH35
    assert(wire.scheduleMode == 2 && wire.tokenPitch == 144 && wire.cacheElements == 192);
    assert(wire.residentAccum == 1 && wire.accumElements == 272 && wire.slotCount == 2);
#endif
    std::cout << "PASS tiling serialization: " << sizeof(wire) << " bytes\n";
}
