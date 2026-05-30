/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cmath>
#include <string>
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unistd.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <securec.h>

#include <openssl/evp.h>
#include <openssl/err.h>
#include <climits>

#include "log.h"
#include "log/log.h"
#include "cpu_kernel_utils.h"
#include "crypto_aicpu.h"

#include "status.h"

//  UDS_SOCKET_PATH
const char* get_socket_path()
{
    const char* path = getenv("UDS_SOCKET_PATH");
    if (path == nullptr || strlen(path) == 0) {
        return "null";
    }
    return path;
}

uint32_t GetKeyFromSpdm(const char* socketPath, const char* requestMsg, int msgLen, unsigned char* key, int keyLen = 16)
{
    if (strcmp(socketPath, "null") == 0) {
        return UDS_SOCK_GETPATH_FAILURE;
    }
    int client_fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (client_fd == -1) {
        return UDS_SOCK_CREATE_FAILURE; //
    }
    // 2.
    struct sockaddr_un addr;
    (void)memset_s(&addr, sizeof(addr), 0, sizeof(addr));
    addr.sun_family = AF_UNIX;
    (void)strncpy_s(addr.sun_path, sizeof(addr.sun_path), socketPath, sizeof(addr.sun_path) - 1);

    // 3.
    if (connect(client_fd, (struct sockaddr*)&addr, sizeof(addr)) == -1) {
        close(client_fd);
        return UDS_SOCK_LINK_FAILURE; //
    }

    // 4.
    write(client_fd, requestMsg, msgLen);
    // 5.
    char buffer[BUF_SIZE] = {0};
    ssize_t recv_len = read(client_fd, buffer, BUF_SIZE);
    if (recv_len == -1) {
        close(client_fd);
        return UDS_SOCK_READ_FAILURE; //
    }
    for (int i = 0; i < keyLen && i < recv_len; ++i) {
        key[i] = reinterpret_cast<unsigned char*>(buffer)[i];
    }
    // 6.
    close(client_fd);
    return 0;
}

bool IsNeedTag(OpConfig* cfg)
{
    if (cfg->alg_type == static_cast<uint32_t>(AES_CTR_128)) {
        return false;
    } else if (cfg->alg_type == static_cast<uint32_t>(AES_GCM_128)) {
        return true;
    } else {
        return false;
    }
};

bool IsNeedAad(OpConfig* cfg)
{
    return false;
};
#define GCM_TAG_SIZE 16

uint32_t aes_128_gcm_encrypt(
    unsigned char* key, unsigned char* iv, const unsigned char* plaintext, int plaintext_len, unsigned char* ciphertext,
    unsigned char* tag)
{
    EVP_CIPHER_CTX* ctx = nullptr;
    if (!(ctx = EVP_CIPHER_CTX_new()))
        return CRYPTO_FAILURE;
    if (1 != EVP_EncryptInit_ex(ctx, EVP_aes_128_gcm(), NULL, reinterpret_cast<unsigned char*>(key), iv)) {
        EVP_CIPHER_CTX_free(ctx);
        return CRYPTO_FAILURE;
    }
    int len = 0;
    int ciphertext_len = 0;
    // 3.
    if (1 != EVP_EncryptUpdate(ctx, ciphertext, &len, plaintext, plaintext_len)) {
        EVP_CIPHER_CTX_free(ctx);
        return CRYPTO_FAILURE;
    }
    ciphertext_len += len;
    if (1 != EVP_EncryptFinal_ex(ctx, nullptr, &len)) {
        EVP_CIPHER_CTX_free(ctx);
        return CRYPTO_FAILURE;
    }
    EVP_CIPHER_CTX_ctrl(ctx, EVP_CTRL_GCM_GET_TAG, GCM_TAG_SIZE, tag);
    EVP_CIPHER_CTX_free(ctx);
    if (ciphertext_len != plaintext_len) {
        return CRYPTO_FAILURE;
    }
    return 0;
};

uint32_t aes_128_gcm_decrypt(
    unsigned char* key, unsigned char* iv, const unsigned char* ciphertext, int ciphertext_len,
    unsigned char* plaintext, unsigned char* tag)
{
    EVP_CIPHER_CTX* ctx = nullptr;
    if (!(ctx = EVP_CIPHER_CTX_new()))
        return CRYPTO_FAILURE;
    if (1 != EVP_DecryptInit_ex(ctx, EVP_aes_128_gcm(), NULL, reinterpret_cast<unsigned char*>(key), iv)) {
        EVP_CIPHER_CTX_free(ctx);
        return CRYPTO_FAILURE;
    }
    int len = 0;
    int plaintext_len = 0;
    EVP_CIPHER_CTX_ctrl(ctx, EVP_CTRL_GCM_SET_TAG, GCM_TAG_SIZE, (void*)tag);
    if (1 != EVP_DecryptUpdate(ctx, plaintext, &len, ciphertext, ciphertext_len)) {
        EVP_CIPHER_CTX_free(ctx);
        return CRYPTO_FAILURE;
    }
    plaintext_len += len;

    if (1 != EVP_DecryptFinal_ex(ctx, nullptr, &len)) {
        EVP_CIPHER_CTX_free(ctx);
        return AUTH_TAG_VERIFY_FAILED;
    }
    // 释放
    EVP_CIPHER_CTX_free(ctx);
    // GCM 密文长度 = 明文长度
    if (plaintext_len != ciphertext_len) {
        return CRYPTO_FAILURE;
    }
    return 0;
};

const char* const kCrypto = "Crypto";
// std::vector<uint8_t> fixed_key(16, 0x11);
namespace aicpu {

namespace {
static uint32_t CheckTensorValid(CpuKernelContext& ctx, int index, uint8_t** data, uint32_t* dataSize = nullptr)
{
    Tensor* tensor = ctx.Input(index);
    if (tensor == nullptr || tensor->GetData() == nullptr) {
        KERNEL_LOG_ERROR("Input(%d) is invalid", index);
        return CRYPTO_AICPU_INPUT_INVALID;
    }
    *data = reinterpret_cast<uint8_t*>(tensor->GetData());
    if (dataSize != nullptr) {
        *dataSize = static_cast<uint32_t>(tensor->GetDataSize());
    }
    return 0;
}

static uint32_t CheckOpConfigValid(OpConfig* cfg)
{
    if (cfg->mode != static_cast<uint32_t>(CRYPTO_ENC) && cfg->mode != static_cast<uint32_t>(CRYPTO_DEC) &&
        cfg->mode != static_cast<uint32_t>(LOAD_KEY)) {
        KERNEL_LOG_ERROR("Unsupported crypto mode=%u", cfg->mode);
        return UNSUPPORTED_MODE;
    }

    if (cfg->version != static_cast<uint32_t>(CRYPTO_VERSION_A2_A3) &&
        cfg->version != static_cast<uint32_t>(CRYPTO_VERSION_A5)) {
        KERNEL_LOG_ERROR("Unsupported crypto version=%u", cfg->version);
        return UNSUPPORTED_MODE;
    }

    if (cfg->key_type != static_cast<uint32_t>(CRYPTO_KEY_RAW)) {
        KERNEL_LOG_ERROR("Unsupported key_type=%u, only CRYPTO_KEY_RAW is supported now", cfg->key_type);
        return PARAM_INVALID;
    }

    if (cfg->alg_type != static_cast<uint32_t>(AES_CTR_128) && cfg->alg_type != static_cast<uint32_t>(AES_GCM_128)) {
        KERNEL_LOG_ERROR("Unsupported alg_type=%u", cfg->alg_type);
        return UNSUPPORTED_ALG;
    }

    return 0;
}

static uint32_t CheckCryptoParamsValid(CryptoInputParams* params)
{
    if (params->key == nullptr) {
        KERNEL_LOG_ERROR("key is nullptr");
        return PARAM_INVALID;
    }
    if (params->key_len == 0) {
        KERNEL_LOG_ERROR("key_len is 0");
        return PARAM_INVALID;
    }
    if (params->input == nullptr) {
        KERNEL_LOG_ERROR("input is nullptr");
        return PARAM_INVALID;
    }
    if (params->input_len == 0) {
        KERNEL_LOG_ERROR("input_len is 0");
        return PARAM_INVALID;
    }
    if (params->output == nullptr) {
        KERNEL_LOG_ERROR("output is nullptr");
        return PARAM_INVALID;
    }
    if (params->iv == nullptr) {
        KERNEL_LOG_ERROR("iv is nullptr");
        return PARAM_INVALID;
    }
    return 0;
}

static uint32_t CheckAlgSpecificParams(CryptoInputParams* params)
{
    constexpr uint32_t kAes128KeyLen = 16;
    uint32_t algType = params->op_config->alg_type;

    if (params->key_len != kAes128KeyLen) {
        KERNEL_LOG_ERROR("%s requires key_len=16, got key_len=%u",
            (algType == AES_CTR_128) ? "AES_CTR_128" : "AES_GCM_128", params->key_len);
        return PARAM_INVALID;
    }

    if (algType == AES_GCM_128) {
        if (params->tag == nullptr || params->tag_len == 0) {
            KERNEL_LOG_ERROR("AES_GCM_128 requires tag, tag=%p tag_len=%u", params->tag, params->tag_len);
            return PARAM_INVALID;
        }
        if (params->aad_len > 0 && params->aad == nullptr) {
            KERNEL_LOG_ERROR("aad_len > 0 but aad is nullptr, aad_len=%u", params->aad_len);
            return PARAM_INVALID;
        }
    }

    return 0;
}
} // namespace

uint32_t CryptoCpuKernel::InitAndCheck(CpuKernelContext& ctx)
{
    uint32_t ret = CheckTensorValid(ctx, 0, &input_params_.key, &input_params_.key_len);
    if (ret != 0) return ret;

    ret = CheckTensorValid(ctx, 1, &input_params_.input, &input_params_.input_len);
    if (ret != 0) return ret;

    ret = CheckTensorValid(ctx, 2, &input_params_.output);
    if (ret != 0) return ret;

    ret = CheckTensorValid(ctx, 3, &input_params_.iv);
    if (ret != 0) return ret;

    OpConfig* opConfig = nullptr;
    ret = CheckTensorValid(ctx, 4, reinterpret_cast<uint8_t**>(&opConfig));
    if (ret != 0) return ret;
    input_params_.op_config = opConfig;

    if (input_params_.op_config == nullptr) {
        KERNEL_LOG_ERROR("op_config is nullptr");
        return CRYPTO_AICPU_INPUT_INVALID;
    }

    ret = CheckOpConfigValid(input_params_.op_config);
    if (ret != 0) return ret;

    if (IsNeedTag(input_params_.op_config)) {
        ret = CheckTensorValid(ctx, 5, &input_params_.tag, &input_params_.tag_len);
        if (ret != 0) return ret;
    } else {
        input_params_.tag = nullptr;
        input_params_.tag_len = 0;
    }

    if (IsNeedAad(input_params_.op_config)) {
        uint8_t* aad = nullptr;
        ret = CheckTensorValid(ctx, 6, &aad, &input_params_.aad_len);
        if (ret != 0) return ret;
        input_params_.aad = (input_params_.aad_len == 0) ? nullptr : aad;
    } else {
        input_params_.aad = nullptr;
        input_params_.aad_len = 0;
    }

    ret = CheckCryptoParamsValid(&input_params_);
    if (ret != 0) return ret;

    ret = CheckAlgSpecificParams(&input_params_);
    if (ret != 0) return ret;

    return 0;
}

uint32_t CheckCryptoParams(CryptoInputParams* params)
{
    if (params == nullptr || params->op_config == nullptr) {
        KERNEL_LOG_ERROR("Crypt failed: params or op_config is nullptr");
        return PARAM_INVALID;
    }

    if (params->input_len > static_cast<uint32_t>(INT_MAX)) {
        KERNEL_LOG_ERROR("AesCtr128Crypt failed: input_len too large=%u", params->input_len);
        return PARAM_INVALID;
    }

    const OpConfig* cfg = params->op_config;

    if (cfg->mode != CRYPTO_ENC && cfg->mode != CRYPTO_DEC && cfg->mode != LOAD_KEY) {
        KERNEL_LOG_ERROR("Crypt failed: unsupported mode=%u", cfg->mode);
        return UNSUPPORTED_MODE;
    }
    return CRYPTO_AICPU_SUCCESS;
}

static uint32_t LoadKeyFromSpdm(CryptoInputParams* params)
{
    auto cfg = params->op_config;
    const char* udsPath = get_socket_path();
    SpdmReqMsg msg;
    msg.version = cfg->version;
    msg.alg_type = cfg->alg_type;
    msg.key_id = cfg->key_id;
    msg.key_type = cfg->key_type;
    return GetKeyFromSpdm(
        udsPath, reinterpret_cast<const char*>(&msg), sizeof(SpdmReqMsg), params->key, params->key_len);
}

static uint32_t AesCtr128Encrypt(EVP_CIPHER_CTX* evpCtx, CryptoInputParams* params, int* outLen1, int* outLen2)
{
    if (EVP_EncryptInit_ex(evpCtx, EVP_aes_128_ctr(), nullptr, params->key, params->iv) != 1) {
        KERNEL_LOG_ERROR("EVP_EncryptInit_ex AES_CTR_128 failed");
        return PARAM_INVALID;
    }

    if (EVP_EncryptUpdate(evpCtx, params->output, outLen1, params->input, static_cast<int>(params->input_len)) != 1) {
        KERNEL_LOG_ERROR("EVP_EncryptUpdate AES_CTR_128 failed");
        return PARAM_INVALID;
    }

    if (EVP_EncryptFinal_ex(evpCtx, params->output + *outLen1, outLen2) != 1) {
        KERNEL_LOG_ERROR("EVP_EncryptFinal_ex AES_CTR_128 failed");
        return PARAM_INVALID;
    }
    return CRYPTO_AICPU_SUCCESS;
}

static uint32_t AesCtr128Decrypt(EVP_CIPHER_CTX* evpCtx, CryptoInputParams* params, int* outLen1, int* outLen2)
{
    if (EVP_DecryptInit_ex(evpCtx, EVP_aes_128_ctr(), nullptr, params->key, params->iv) != 1) {
        KERNEL_LOG_ERROR("EVP_DecryptInit_ex AES_CTR_128 failed");
        return PARAM_INVALID;
    }

    if (EVP_DecryptUpdate(evpCtx, params->output, outLen1, params->input, static_cast<int>(params->input_len)) != 1) {
        KERNEL_LOG_ERROR("EVP_DecryptUpdate AES_CTR_128 failed");
        return PARAM_INVALID;
    }

    if (EVP_DecryptFinal_ex(evpCtx, params->output + *outLen1, outLen2) != 1) {
        KERNEL_LOG_ERROR("EVP_DecryptFinal_ex AES_CTR_128 failed");
        return PARAM_INVALID;
    }
    return CRYPTO_AICPU_SUCCESS;
}

static uint32_t RunAesCtr128ByMode(EVP_CIPHER_CTX* evpCtx, CryptoInputParams* params, int* outLen1, int* outLen2)
{
    auto cfg = params->op_config;
    if (cfg->mode == CRYPTO_ENC) {
        return AesCtr128Encrypt(evpCtx, params, outLen1, outLen2);
    }
    if (cfg->mode == CRYPTO_DEC) {
        return AesCtr128Decrypt(evpCtx, params, outLen1, outLen2);
    }
    return PARAM_INVALID;
}

uint32_t AesCtr128Crypt(CryptoInputParams* params)
{
    uint32_t res = CheckCryptoParams(params);
    if (res != CRYPTO_AICPU_SUCCESS)
        return res;
    if (params->op_config->mode == LOAD_KEY) {
        return LoadKeyFromSpdm(params);
    }

    EVP_CIPHER_CTX* evpCtx = EVP_CIPHER_CTX_new();
    if (evpCtx == nullptr) {
        KERNEL_LOG_ERROR("EVP_CIPHER_CTX_new failed");
        return PARAM_INVALID;
    }

    int outLen1 = 0;
    int outLen2 = 0;
    uint32_t ret = RunAesCtr128ByMode(evpCtx, params, &outLen1, &outLen2);
    EVP_CIPHER_CTX_free(evpCtx);
    if (ret != CRYPTO_AICPU_SUCCESS) {
        return ret;
    }

    if (static_cast<uint32_t>(outLen1 + outLen2) != params->input_len) {
        KERNEL_LOG_ERROR(
            "AES_CTR_128 output length mismatch, out_len=%d input_len=%u", outLen1 + outLen2, params->input_len);
        return PARAM_INVALID;
    }

    KERNEL_LOG_INFO(
        "AES_CTR_128 success, mode=%u, input_len=%u, output_len=%d", params->op_config->mode, params->input_len,
        outLen1 + outLen2);
    return CRYPTO_AICPU_SUCCESS;
}

uint32_t AesGcm128Crypt(CryptoInputParams* params)
{
    uint32_t res = CheckCryptoParams(params);
    if (res != CRYPTO_AICPU_SUCCESS)
        return res;
    auto cfg = params->op_config;
    if (cfg->mode == LOAD_KEY) {
        return LoadKeyFromSpdm(params);
    }
    if (cfg->mode == CRYPTO_ENC) {
        res =
            aes_128_gcm_encrypt(params->key, params->iv, params->input, params->input_len, params->output, params->tag);
    } else if (cfg->mode == CRYPTO_DEC) {
        res =
            aes_128_gcm_decrypt(params->key, params->iv, params->input, params->input_len, params->output, params->tag);
    } else {
        res = PARAM_INVALID;
    }
    return res;
}

uint32_t DispatchCryptoV1(CryptoInputParams* params)
{
    if (params == nullptr || params->op_config == nullptr) {
        KERNEL_LOG_ERROR("DispatchCryptoV1 failed: params or op_config is nullptr");
        return PARAM_INVALID;
    }

    switch (params->op_config->alg_type) {
        case static_cast<uint32_t>(AES_CTR_128):
            return AesCtr128Crypt(params);

        case static_cast<uint32_t>(AES_GCM_128):
            return AesGcm128Crypt(params);

        default:
            KERNEL_LOG_ERROR("DispatchCryptoV1 failed: unsupported alg_type=%u", params->op_config->alg_type);
            return UNSUPPORTED_ALG;
    }
    return 0;
}

uint32_t DispatchCryptoV2(CryptoInputParams* params)
{
    if (params == nullptr || params->op_config == nullptr) {
        KERNEL_LOG_ERROR("DispatchCryptoV2 failed: params or op_config is nullptr");
        return PARAM_INVALID;
    }
    switch (params->op_config->alg_type) {
        case static_cast<uint32_t>(AES_CTR_128):
            return AesCtr128Crypt(params);

        case static_cast<uint32_t>(AES_GCM_128):
            return AesGcm128Crypt(params);

        default:
            KERNEL_LOG_ERROR("DispatchCryptoV2 failed: unsupported alg_type=%u", params->op_config->alg_type);
            return UNSUPPORTED_ALG;
    }
    return UNSUPPORTED_ALG;
}

uint32_t DispatchCrypto(CryptoInputParams* params)
{
    if (params == nullptr || params->op_config == nullptr) {
        KERNEL_LOG_ERROR("DispatchCrypto failed: params or op_config is nullptr");
        return PARAM_INVALID;
    }

    switch (params->op_config->version) {
        case static_cast<uint32_t>(CRYPTO_VERSION_A2_A3):
            return DispatchCryptoV1(params);

        case static_cast<uint32_t>(CRYPTO_VERSION_A5):
            return DispatchCryptoV2(params);

        default:
            KERNEL_LOG_ERROR("DispatchCrypto failed: unsupported version=%u", params->op_config->version);
            return UNSUPPORTED_MODE;
    }
}

uint32_t CryptoCpuKernel::Compute(CpuKernelContext& ctx)
{
    auto y = reinterpret_cast<uint32_t*>(ctx.Output(0)->GetData()); // PC
    y[0] = static_cast<uint32_t>(0);

    KERNEL_LOG_INFO("start crypto_aicpu cpukernelFunc");
    uint32_t res = 0;
    try {
        res = InitAndCheck(ctx);
    } catch (const std::exception& e) {
        y[0] = static_cast<uint32_t>(res);
        return KERNEL_STATUS_OK;
    }

    if (res != CRYPTO_AICPU_SUCCESS) {
        KERNEL_LOG_ERROR("Invalid params in InitAndCheck, ret=%u", res);
        y[0] = static_cast<uint32_t>(res);
        return KERNEL_STATUS_OK;
    }

    try {
        res = DispatchCrypto(&input_params_);
    } catch (const std::exception& e) {
        y[0] = static_cast<uint32_t>(res);
        return KERNEL_STATUS_OK;
    }
    if (res != CRYPTO_AICPU_SUCCESS) {
        KERNEL_LOG_ERROR("DispatchCrypto failed, ret=%u", res);
        y[0] = static_cast<uint32_t>(res);
        return KERNEL_STATUS_OK;
    }

    KERNEL_LOG_INFO("crypto_aicpu cpukernelFunc success");
    y[0] = static_cast<uint32_t>(res);
    return KERNEL_STATUS_OK;
}

REGISTER_CPU_KERNEL(kCrypto, CryptoCpuKernel);
} // namespace aicpu
