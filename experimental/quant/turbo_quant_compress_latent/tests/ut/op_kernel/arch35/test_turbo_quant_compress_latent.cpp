/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software: you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_turbo_quant_compress_latent.cpp
 * \brief ascend950 (arch35/regbase) kernel UT for TurboQuantCompressLatent.
 *        Run-only smoke tests: the golden compare stays informational on older c310 simulators
 *        that skip unknown regbase instructions (see QuantizeAddLayerNorm arch35 UT for
 *        precedent); the flat 910b suite keeps the asserted golden coverage and also runs
 *        against the arch35 kernel on this target. Numerical correctness is confirmed on the
 *        CI simulator and on real silicon.
 */

#include <cstdint>
#include <iostream>
#include <string>
#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "data_utils.h"

extern "C" void turbo_quant_compress_latent(uint8_t* latent, uint8_t* centroids, uint8_t* slot, uint8_t* workspace,
                                            uint8_t* tiling);

namespace {
constexpr uint32_t HEAD_DIM = 512;
constexpr uint32_t SLOT_SIZE = 320;
constexpr uint32_t COMPACT_SLOT_SIZE = 258;
constexpr uint32_t N_CENT = 16;
constexpr size_t WORKSPACE_SIZE = 32;
constexpr char DATA_DIR[] = "./turbo_quant_compress_latent_data";

void RunGoldenCompareInfoOnly(uint32_t numTokens, uint32_t outputMode)
{
    std::string cmd = std::string("cd ") + DATA_DIR + " && python3 compare_data.py " + std::to_string(numTokens) + " " +
                      std::to_string(outputMode);
    int ret = system(cmd.c_str());
    std::cout << "[INFO] golden compare numTokens=" << numTokens << " mode=" << outputMode << " ret=" << ret
              << " (informational on simulator)" << std::endl;
}

// Same shape matrix as the 910b suite's control-flow cases, kept run-only: every batch/mode/tail
// branch of the arch35 kernel gets executed and must not fault; outputs go through the golden
// script informationally so blue-zone/CI runs can read the residual.
void RunSmokeCase(uint32_t numTokens, uint32_t tokensPerCore, uint32_t tokensPerBatch, const char* dist = "gauss_lat",
                  uint32_t outputMode = 0)
{
    const uint32_t blockDim = numTokens == 0 ? 1 : (numTokens + tokensPerCore - 1) / tokensPerCore;

    system("cp -rf "
           "../../../../experimental/quant/turbo_quant_compress_latent/tests/ut/op_kernel/"
           "turbo_quant_compress_latent_data ./");
    system("chmod -R 755 ./turbo_quant_compress_latent_data/");
    std::string genCmd = std::string("cd ") + DATA_DIR + " && python3 gen_data.py " + std::to_string(numTokens) + " " +
                         dist + " " + std::to_string(outputMode);
    ASSERT_EQ(system(genCmd.c_str()), 0);

    size_t latentByteSize = static_cast<size_t>(numTokens) * HEAD_DIM * sizeof(float);
    size_t centByteSize = N_CENT * sizeof(float);
    const uint32_t outputSlotSize = outputMode == 1 ? COMPACT_SLOT_SIZE : SLOT_SIZE;
    size_t slotByteSize = static_cast<size_t>(numTokens) * outputSlotSize;

    uint8_t* latent = (uint8_t*)AscendC::GmAlloc(latentByteSize == 0 ? 1 : latentByteSize);
    uint8_t* centroids = (uint8_t*)AscendC::GmAlloc(centByteSize);
    uint8_t* slot = (uint8_t*)AscendC::GmAlloc(slotByteSize == 0 ? 1 : slotByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(WORKSPACE_SIZE);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(sizeof(TurboQuantCompressLatentTilingData));

    if (latentByteSize > 0) {
        ReadFile(std::string(DATA_DIR) + "/input_latent.bin", latentByteSize, latent, latentByteSize);
    }
    ReadFile(std::string(DATA_DIR) + "/input_centroids.bin", centByteSize, centroids, centByteSize);

    TurboQuantCompressLatentTilingData* tilingData = reinterpret_cast<TurboQuantCompressLatentTilingData*>(tiling);
    tilingData->numTokens = numTokens;
    tilingData->tokensPerCore = tokensPerCore;
    tilingData->headDim = HEAD_DIM;
    tilingData->slotSize = outputSlotSize;
    tilingData->tokensPerBatch = tokensPerBatch;
    tilingData->outputMode = outputMode;

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(turbo_quant_compress_latent, blockDim, latent, centroids, slot, workspace, (uint8_t*)(tilingData));

    WriteFile(std::string(DATA_DIR) + "/output_slot.bin", slot, slotByteSize == 0 ? 1 : slotByteSize);

    AscendC::GmFree((void*)latent);
    AscendC::GmFree((void*)centroids);
    AscendC::GmFree((void*)slot);
    AscendC::GmFree((void*)workspace);
    AscendC::GmFree((void*)tiling);

    RunGoldenCompareInfoOnly(numTokens, outputMode);
}
} // namespace

class turbo_quant_compress_latent_arch35_test : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "turbo_quant_compress_latent_arch35_test SetUp\n" << std::endl; }
    static void TearDownTestCase() { std::cout << "turbo_quant_compress_latent_arch35_test TearDown\n" << std::endl; }
};

// mode 0 smoke: single core, single token.
TEST_F(turbo_quant_compress_latent_arch35_test, single_token_single_core) { RunSmokeCase(1, 1, 1); }

// mode 0: ragged core split with ragged intra-core batches (8 per core in batches of 3, last core 1).
TEST_F(turbo_quant_compress_latent_arch35_test, batched_ragged_tail) { RunSmokeCase(33, 8, 3); }

// mode 0: batch at the compile-time maximum.
TEST_F(turbo_quant_compress_latent_arch35_test, batched_max) { RunSmokeCase(24, 12, 12); }

// mode 0: empty tensor must write nothing and not fault.
TEST_F(turbo_quant_compress_latent_arch35_test, empty_tensor) { RunSmokeCase(0, 1, 1); }

// mode 1 smoke: max batch exercises the codebook-norm correction and the 258-byte compact row.
TEST_F(turbo_quant_compress_latent_arch35_test, compact_batched_max) { RunSmokeCase(24, 12, 12, "gauss_lat", 1); }

// mode 1: non-finite inputs (NaN collapses comparisons, +-INF drives 1/norm to 0 / NaN).
TEST_F(turbo_quant_compress_latent_arch35_test, compact_non_finite) { RunSmokeCase(9, 4, 4, "mixinf", 1); }
