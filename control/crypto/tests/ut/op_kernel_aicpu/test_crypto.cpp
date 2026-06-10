/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "gtest/gtest.h"
#ifndef private
#define private public
#define protected public
#endif
#include "cpu_kernel_utils.h"
#include "crypto_aicpu.h"
#include "node_def_builder.h"
#include "utils/aicpu_test_utils.h"
#include "cpu_types.h"
#undef private
#undef protected

#include <algorithm>
#include <array>
#include <cstring>
#include <vector>

namespace aicpu {
uint32_t AesCtr128Crypt(CryptoInputParams* params);
uint32_t DispatchCrypto(CryptoInputParams* params);
} // namespace aicpu

class TEST_CRYPTO_UT : public testing::Test {};

namespace {
OpConfig MakeConfig(uint32_t mode = CRYPTO_ENC, uint32_t algType = AES_CTR_128)
{
    return OpConfig {CRYPTO_VERSION_A2_A3, mode, algType, CRYPTO_KEY_RAW, 0, 0};
}

CryptoInputParams MakeParams(std::array<uint8_t, AES_128_KEY_LEN>& key, std::array<uint8_t, AES_CTR_DEFAULT_IV_LEN>& iv,
    std::array<uint8_t, AES_BLOCK_SIZE>& input, std::array<uint8_t, AES_BLOCK_SIZE>& output, OpConfig& config)
{
    CryptoInputParams params;
    params.key = key.data();
    params.key_len = key.size();
    params.input = input.data();
    params.input_len = input.size();
    params.output = output.data();
    params.iv = iv.data();
    params.op_config = &config;
    return params;
}
} // namespace

TEST_F(TEST_CRYPTO_UT, TestCrypto_aes_ctr_encrypt_decrypt)
{
    std::array<uint8_t, AES_128_KEY_LEN> key = {0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07,
        0x08, 0x09, 0x0a, 0x0b, 0x0c, 0x0d, 0x0e, 0x0f};
    std::array<uint8_t, AES_CTR_DEFAULT_IV_LEN> iv = {0x10, 0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17,
        0x18, 0x19, 0x1a, 0x1b, 0x1c, 0x1d, 0x1e, 0x1f};
    std::array<uint8_t, AES_BLOCK_SIZE> plaintext = {0x20, 0x21, 0x22, 0x23, 0x24, 0x25, 0x26, 0x27,
        0x28, 0x29, 0x2a, 0x2b, 0x2c, 0x2d, 0x2e, 0x2f};
    std::array<uint8_t, AES_BLOCK_SIZE> ciphertext = {};
    auto encConfig = MakeConfig(CRYPTO_ENC, AES_CTR_128);
    auto encParams = MakeParams(key, iv, plaintext, ciphertext, encConfig);

    EXPECT_EQ(aicpu::AesCtr128Crypt(&encParams), CRYPTO_AICPU_SUCCESS);
    EXPECT_FALSE(std::equal(plaintext.begin(), plaintext.end(), ciphertext.begin()));

    std::array<uint8_t, AES_BLOCK_SIZE> decrypted = {};
    auto decConfig = MakeConfig(CRYPTO_DEC, AES_CTR_128);
    auto decParams = MakeParams(key, iv, ciphertext, decrypted, decConfig);

    EXPECT_EQ(aicpu::AesCtr128Crypt(&decParams), CRYPTO_AICPU_SUCCESS);
    EXPECT_TRUE(std::equal(plaintext.begin(), plaintext.end(), decrypted.begin()));
}

TEST_F(TEST_CRYPTO_UT, TestCrypto_rejects_null_params)
{
    EXPECT_EQ(aicpu::AesCtr128Crypt(nullptr), PARAM_INVALID);
}

TEST_F(TEST_CRYPTO_UT, TestCrypto_dispatch_rejects_unsupported_version)
{
    std::array<uint8_t, AES_128_KEY_LEN> key = {};
    std::array<uint8_t, AES_CTR_DEFAULT_IV_LEN> iv = {};
    std::array<uint8_t, AES_BLOCK_SIZE> input = {};
    std::array<uint8_t, AES_BLOCK_SIZE> output = {};
    auto config = MakeConfig();
    config.version = 99;
    auto params = MakeParams(key, iv, input, output, config);

    EXPECT_EQ(aicpu::DispatchCrypto(&params), UNSUPPORTED_MODE);
}

TEST_F(TEST_CRYPTO_UT, TestCrypto_need_tag_only_for_gcm)
{
    auto ctrConfig = MakeConfig(CRYPTO_ENC, AES_CTR_128);
    auto gcmConfig = MakeConfig(CRYPTO_ENC, AES_GCM_128);
    EXPECT_FALSE(IsNeedTag(&ctrConfig));
    EXPECT_TRUE(IsNeedTag(&gcmConfig));
    EXPECT_FALSE(IsNeedAad(&gcmConfig));
}

TEST_F(TEST_CRYPTO_UT, TestCrypto_compute_reports_invalid_op_config)
{
    std::array<uint8_t, AES_128_KEY_LEN> key = {};
    std::array<uint8_t, AES_BLOCK_SIZE> input = {};
    std::array<uint8_t, AES_BLOCK_SIZE> output = {};
    std::array<uint8_t, AES_CTR_DEFAULT_IV_LEN> iv = {};
    auto config = MakeConfig();
    config.mode = 99;
    std::array<uint8_t, AES_GCM_DEFAULT_TAG_LEN> tag = {};
    std::array<uint8_t, 1> aad = {};
    uint32_t y[1] = {0};
    std::vector<int64_t> keyShape = {AES_128_KEY_LEN};
    std::vector<int64_t> dataShape = {AES_BLOCK_SIZE};
    std::vector<int64_t> ivShape = {AES_CTR_DEFAULT_IV_LEN};
    std::vector<int64_t> configShape = {6};
    std::vector<int64_t> tagShape = {AES_GCM_DEFAULT_TAG_LEN};
    std::vector<int64_t> aadShape = {1};
    std::vector<int64_t> yShape = {1};

    auto nodeDef = CpuKernelUtils::CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder(nodeDef.get(), "Crypto", "Crypto")
        .Input({"key", DT_UINT8, keyShape, key.data()})
        .Input({"input", DT_UINT8, dataShape, input.data()})
        .Input({"output", DT_UINT8, dataShape, output.data()})
        .Input({"iv", DT_UINT8, ivShape, iv.data()})
        .Input({"opConfig", DT_UINT32, configShape, &config})
        .Input({"tag", DT_UINT8, tagShape, tag.data()})
        .Input({"aad", DT_UINT8, aadShape, aad.data()})
        .Output({"y", DT_UINT32, yShape, y});

    RUN_KERNEL(nodeDef, HOST, KERNEL_STATUS_OK);
    EXPECT_EQ(y[0], UNSUPPORTED_MODE);
}
