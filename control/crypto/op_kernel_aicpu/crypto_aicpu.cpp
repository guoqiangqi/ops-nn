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
#include <arpa/inet.h>
#include <endian.h>
#include <unistd.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <securec.h>

#include <openssl/evp.h>
#include <openssl/err.h>
#include <openssl/rand.h>
#include <climits>

#include "log.h"
#include "log/log.h"
#include "cpu_kernel_utils.h"
#include "crypto_aicpu.h"

#include "status.h"

namespace {
    const std::string SOCKET_DIR = "/home/HwHiAiUser/kms_proxy";
    const std::string SOCKET_PATH = SOCKET_DIR + "/kmsproxy_uds_socket";
    constexpr int32_t SERVER_SOCK_BACKLOG = 10;
    const uint32_t MAX_MSG_LEN = 1024 * 1024;
}

uint32_t BuildReqMsg(OpConfig* cfg, UdsReqMsgHead* msg)
{
    if (msg == nullptr || cfg == nullptr) {
        return PARAM_INVALID;
    }
    msg->version = cfg->version;
    msg->opCode = KMS_PROXY_H2D_ENC_KEY_REQ;
    msg->bodyLen = sizeof(UdsReqMsgHead);
    if (RAND_bytes(reinterpret_cast<unsigned char*>(&(msg->sessionId)), sizeof(uint64_t)) != 1) {
        return CRYPTO_FAILURE;
    };
    msg->deviceId = cfg->device_id;
    msg->algId = cfg->alg_type;
    msg->count = 1;
    msg->keyId = cfg->key_id;
    return 0;
}

void HtoNReqMsg(UdsReqMsgHead* req, UdsReqMsgHead* dst)
{
    dst->version = htonl(req->version);
    dst->opCode = htonl(req->opCode);
    dst->bodyLen = htonl(req->bodyLen);
    dst->retCode = htonl(req->retCode);
    dst->sessionId = htobe64(req->sessionId);
    dst->deviceId = htonl(req->deviceId);
    dst->algId = htonl(req->algId);
    dst->count = htonl(req->count);
    dst->keyId = htonl(req->keyId);
}

void NtoHReqMsg(UdsReqMsgHead* req, UdsReqMsgHead* dst)
{
    dst->version = ntohl(req->version);
    dst->opCode = ntohl(req->opCode);
    dst->bodyLen = ntohl(req->bodyLen);
    dst->retCode = ntohl(req->retCode);
    dst->sessionId = be64toh(req->sessionId);
    dst->deviceId = ntohl(req->deviceId);
    dst->algId = ntohl(req->algId);
    dst->count = ntohl(req->count);
    dst->keyId = ntohl(req->keyId);
}

void HtoNRespMsg(UdsRespMsgHead* resp, UdsRespMsgHead* dst)
{
    dst->version = htonl(resp->version);
    dst->opCode = htonl(resp->opCode);
    dst->bodyLen = htonl(resp->bodyLen);
    dst->retCode = htonl(resp->retCode);
    dst->sessionId = htobe64(resp->sessionId);
    dst->deviceId = htonl(resp->deviceId);
    dst->algId = htonl(resp->algId);
    dst->count = htonl(resp->count);
    dst->keyId = htonl(resp->keyId);
    dst->keyType = htonl(resp->keyType);
    dst->keyLen = htonl(resp->keyLen);
}

void NtoHRespMsg(UdsRespMsgHead* resp, UdsRespMsgHead* dst)
{
    dst->version = ntohl(resp->version);
    dst->opCode = ntohl(resp->opCode);
    dst->bodyLen = ntohl(resp->bodyLen);
    dst->retCode = ntohl(resp->retCode);
    dst->sessionId = be64toh(resp->sessionId);
    dst->deviceId = ntohl(resp->deviceId);
    dst->algId = ntohl(resp->algId);
    dst->count = ntohl(resp->count);
    dst->keyId = ntohl(resp->keyId);
    dst->keyType = ntohl(resp->keyType);
    dst->keyLen = ntohl(resp->keyLen);
}

// 解析并检查收到的respMsg，如正常将收到的秘钥写入 key
uint32_t ParseAndCheckRespMsg(UdsReqMsgHead* req, uint8_t* respMsg, uint32_t recvLen, uint8_t* key, uint32_t keyLen)
{
    if (!req || !respMsg || !key) {
        return PARAM_INVALID;
    }
    UdsRespMsgHead resp;
    // 先转换成主机字节序
    NtoHRespMsg(reinterpret_cast<UdsRespMsgHead*>(respMsg), &resp);
    if (resp.retCode != 0) {
        return resp.retCode;
    }
    if (req->version != resp.version) {
        return UDS_RESP_INVALID_VERSION;
    }
    if (req->deviceId != resp.deviceId) {
        return UDS_RESP_INVALID_DEVICEID;
    }
    if (req->sessionId != resp.sessionId) {
        return UDS_RESP_SESSION_ID_UNMATCH;
    }
    if (req->algId != resp.algId) {
        return UDS_RESP_INVALID_ALGID;
    }
    if (req->keyId != resp.keyId) {
        return UDS_RESP_INVALID_KEYID;
    }
    if (resp.keyLen != keyLen) {
        return PARAM_INVALID;
    }
    if (resp.bodyLen != recvLen) {
        return MSG_LEN_INVALID;
    }
    uint8_t* keyData = reinterpret_cast<uint8_t*>(respMsg) + sizeof(UdsRespMsgHead);
    memcpy_s(key, keyLen, keyData, keyLen);
    return 0;
}

static uint32_t OpenUdsSocket(const char* socketPath, int32_t* clientFd)
{
    if (socketPath == nullptr || clientFd == nullptr) {
        return PARAM_INVALID;
    }

    int32_t fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd == -1) {
        return UDS_SOCK_CREATE_FAILURE;
    }

    struct sockaddr_un addr;
    (void)memset_s(&addr, sizeof(addr), 0, sizeof(addr));
    addr.sun_family = AF_UNIX;
    (void)strncpy_s(addr.sun_path, sizeof(addr.sun_path), socketPath, sizeof(addr.sun_path) - 1);

    if (connect(fd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) == -1) {
        close(fd);
        return UDS_SOCK_LINK_FAILURE;
    }

    *clientFd = fd;
    return 0;
}

static uint32_t SendUdsReqMsg(int32_t clientFd, UdsReqMsgHead* sendMsg)
{
    if (sendMsg == nullptr) {
        return PARAM_INVALID;
    }

    UdsReqMsgHead networkSendMsg;
    HtoNReqMsg(sendMsg, &networkSendMsg);
    uint32_t sendLen = sizeof(UdsReqMsgHead);
    uint32_t networkSendLen = htonl(sendLen);
    ssize_t len = write(clientFd, &networkSendLen, sizeof(uint32_t));
    if (len != static_cast<ssize_t>(sizeof(uint32_t))) {
        return UDS_SOCK_LINK_FAILURE;
    }

    uint32_t actSendLen = 0;
    const uint8_t* sendData = reinterpret_cast<const uint8_t*>(&networkSendMsg);
    while (actSendLen < sendLen) {
        ssize_t curSendLen = write(clientFd, sendData + actSendLen, sendLen - actSendLen);
        if (curSendLen <= 0) {
            return UDS_SOCK_LINK_FAILURE;
        }
        actSendLen += static_cast<uint32_t>(curSendLen);
    }
    return 0;
}

static uint32_t RecvUdsRespMsg(int32_t clientFd, std::vector<uint8_t>* recvMsg)
{
    if (recvMsg == nullptr) {
        return PARAM_INVALID;
    }

    uint32_t recvMsgLen = 0;
    ssize_t len = read(clientFd, &recvMsgLen, sizeof(uint32_t));
    if (len != static_cast<ssize_t>(sizeof(uint32_t))) {
        return UDS_SOCK_READ_FAILURE;
    }
    recvMsgLen = ntohl(recvMsgLen);
    if (recvMsgLen == 0 || recvMsgLen > MAX_MSG_LEN) {
        return MSG_LEN_INVALID;
    }

    recvMsg->resize(recvMsgLen);
    uint32_t recvdLen = 0;
    while (recvdLen < recvMsgLen) {
        ssize_t curRecvLen = read(clientFd, recvMsg->data() + recvdLen, recvMsgLen - recvdLen);
        if (curRecvLen <= 0) {
            return UDS_SOCK_READ_FAILURE;
        }
        recvdLen += static_cast<uint32_t>(curRecvLen);
    }
    return 0;
}

uint32_t GetKeyFromUds(const char* socketPath, OpConfig *cfg, unsigned char* key, uint32_t keyLen = 16)
{
    int32_t clientFd = -1;
    auto ret = OpenUdsSocket(socketPath, &clientFd);
    if (ret != 0) {
        return ret;
    }

    UdsReqMsgHead sendMsg;
    ret = BuildReqMsg(cfg, &sendMsg);
    if (ret != 0) {
        close(clientFd);
        return ret;
    }
    ret = SendUdsReqMsg(clientFd, &sendMsg);
    if (ret != 0) {
        close(clientFd);
        return ret;
    }
    std::vector<uint8_t> recvMsg;
    ret = RecvUdsRespMsg(clientFd, &recvMsg);
    if (ret != 0) {
        close(clientFd);
        return ret;
    }

    ret = ParseAndCheckRespMsg(&sendMsg, recvMsg.data(), static_cast<uint32_t>(recvMsg.size()), key, keyLen);
    // 清理秘钥
    memset_s(recvMsg.data(), recvMsg.size(), 0, recvMsg.size());
    close(clientFd);
    return ret;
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

// 当前不开启aad参数
bool IsNeedAad(OpConfig* cfg)
{
    return false;
};
#define GCM_TAG_SIZE 16

uint32_t aes_128_gcm_encrypt(
    unsigned char* key, unsigned char* iv, const unsigned char* plaintext, uint32_t plaintext_len,
    unsigned char* ciphertext, unsigned char* tag)
{
    EVP_CIPHER_CTX* ctx = nullptr;
    if (!(ctx = EVP_CIPHER_CTX_new()))
        return CRYPTO_FAILURE;
    if (1 != EVP_EncryptInit_ex(ctx, EVP_aes_128_gcm(), NULL, reinterpret_cast<unsigned char*>(key), iv)) {
        EVP_CIPHER_CTX_free(ctx);
        return CRYPTO_FAILURE;
    }
    int32_t len = 0;
    uint32_t ciphertext_len = 0;
    if (1 != EVP_EncryptUpdate(ctx, ciphertext, &len, plaintext, static_cast<int32_t>(plaintext_len))) {
        EVP_CIPHER_CTX_free(ctx);
        return CRYPTO_FAILURE;
    }
    ciphertext_len += static_cast<uint32_t>(len);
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
    unsigned char* key, unsigned char* iv, const unsigned char* ciphertext, uint32_t ciphertext_len,
    unsigned char* plaintext, unsigned char* tag)
{
    EVP_CIPHER_CTX* ctx = nullptr;
    if (!(ctx = EVP_CIPHER_CTX_new()))
        return CRYPTO_FAILURE;
    if (1 != EVP_DecryptInit_ex(ctx, EVP_aes_128_gcm(), NULL, reinterpret_cast<unsigned char*>(key), iv)) {
        EVP_CIPHER_CTX_free(ctx);
        return CRYPTO_FAILURE;
    }
    int32_t len = 0;
    uint32_t plaintext_len = 0;
    EVP_CIPHER_CTX_ctrl(ctx, EVP_CTRL_GCM_SET_TAG, GCM_TAG_SIZE, (void*)tag);
    if (1 != EVP_DecryptUpdate(ctx, plaintext, &len, ciphertext, static_cast<int32_t>(ciphertext_len))) {
        EVP_CIPHER_CTX_free(ctx);
        return CRYPTO_FAILURE;
    }
    plaintext_len += static_cast<uint32_t>(len);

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
namespace aicpu {

namespace {
static uint32_t CheckTensorValid(CpuKernelContext& ctx, int32_t index, uint8_t** data, uint32_t* dataSize = nullptr)
{
    Tensor* tensor = ctx.Input(index);
    if (tensor == nullptr || tensor->GetData() == nullptr) {
        KERNEL_LOG_ERROR("[CryptoKernel] Input(%d) is invalid", index);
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
        KERNEL_LOG_ERROR("[CryptoKernel] Unsupported crypto mode=%u", cfg->mode);
        return UNSUPPORTED_MODE;
    }

    if (cfg->version != static_cast<uint32_t>(CRYPTO_VERSION_A2_A3) &&
        cfg->version != static_cast<uint32_t>(CRYPTO_VERSION_A5)) {
        KERNEL_LOG_ERROR("[CryptoKernel] Unsupported crypto version=%u", cfg->version);
        return UNSUPPORTED_MODE;
    }

    if (cfg->key_type != static_cast<uint32_t>(CRYPTO_KEY_RAW)) {
        KERNEL_LOG_ERROR(
            "[CryptoKernel] Unsupported key_type=%u, only CRYPTO_KEY_RAW is supported now", cfg->key_type);
        return PARAM_INVALID;
    }

    if (cfg->alg_type != static_cast<uint32_t>(AES_CTR_128) && cfg->alg_type != static_cast<uint32_t>(AES_GCM_128)) {
        KERNEL_LOG_ERROR("[CryptoKernel] Unsupported alg_type=%u", cfg->alg_type);
        return UNSUPPORTED_ALG;
    }

    return 0;
}

static uint32_t CheckCryptoParamsValid(CryptoInputParams* params)
{
    if (params->key == nullptr) {
        KERNEL_LOG_ERROR("[CryptoKernel] key is nullptr");
        return PARAM_INVALID;
    }
    if (params->key_len == 0) {
        KERNEL_LOG_ERROR("[CryptoKernel] key_len is 0");
        return PARAM_INVALID;
    }
    if (params->input == nullptr) {
        KERNEL_LOG_ERROR("[CryptoKernel] input is nullptr");
        return PARAM_INVALID;
    }
    if (params->input_len == 0) {
        KERNEL_LOG_ERROR("[CryptoKernel] input_len is 0");
        return PARAM_INVALID;
    }
    if (params->output == nullptr) {
        KERNEL_LOG_ERROR("[CryptoKernel] output is nullptr");
        return PARAM_INVALID;
    }
    if (params->iv == nullptr) {
        KERNEL_LOG_ERROR("[CryptoKernel] iv is nullptr");
        return PARAM_INVALID;
    }
    return 0;
}

static uint32_t CheckAlgSpecificParams(CryptoInputParams* params)
{
    constexpr uint32_t kAes128KeyLen = 16;
    uint32_t algType = params->op_config->alg_type;

    if (params->key_len != kAes128KeyLen) {
        KERNEL_LOG_ERROR("[CryptoKernel] %s requires key_len=16, got key_len=%u",
            (algType == AES_CTR_128) ? "AES_CTR_128" : "AES_GCM_128", params->key_len);
        return PARAM_INVALID;
    }

    if (algType == AES_GCM_128) {
        if (params->tag == nullptr || params->tag_len == 0) {
            KERNEL_LOG_ERROR(
                "[CryptoKernel] AES_GCM_128 requires tag, tag=%p tag_len=%u", params->tag, params->tag_len);
            return PARAM_INVALID;
        }
        if (params->aad_len > 0 && params->aad == nullptr) {
            KERNEL_LOG_ERROR("[CryptoKernel] aad_len > 0 but aad is nullptr, aad_len=%u", params->aad_len);
            return PARAM_INVALID;
        }
    }

    return 0;
}
} // namespace

uint32_t CryptoCpuKernel::InitAndCheck(CpuKernelContext& ctx)
{
    uint32_t ret = CheckTensorValid(ctx, IN_KEY, &input_params_.key, &input_params_.key_len);
    if (ret != 0) return ret;

    ret = CheckTensorValid(ctx, IN_INPUT, &input_params_.input, &input_params_.input_len);
    if (ret != 0) return ret;

    ret = CheckTensorValid(ctx, IN_OUTPUT, &input_params_.output);
    if (ret != 0) return ret;

    ret = CheckTensorValid(ctx, IN_IV, &input_params_.iv);
    if (ret != 0) return ret;

    OpConfig* opConfig = nullptr;
    ret = CheckTensorValid(ctx, IN_OP_CONFIG, reinterpret_cast<uint8_t**>(&opConfig));
    if (ret != 0) return ret;
    input_params_.op_config = opConfig;

    if (input_params_.op_config == nullptr) {
        KERNEL_LOG_ERROR("[CryptoKernel] op_config is nullptr");
        return CRYPTO_AICPU_INPUT_INVALID;
    }

    ret = CheckOpConfigValid(input_params_.op_config);
    if (ret != 0) return ret;

    if (IsNeedTag(input_params_.op_config)) {
        ret = CheckTensorValid(ctx, IN_TAG, &input_params_.tag, &input_params_.tag_len);
        if (ret != 0) return ret;
    } else {
        input_params_.tag = nullptr;
        input_params_.tag_len = 0;
    }

    if (IsNeedAad(input_params_.op_config)) {
        // add参数在后续拓展场景为可选参数，当前不使用
    uint8_t* aad = nullptr;
        ret = CheckTensorValid(ctx, IN_AAD, &aad, &input_params_.aad_len);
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
        KERNEL_LOG_ERROR("[CryptoKernel] Crypt failed: params or op_config is nullptr");
        return PARAM_INVALID;
    }

    if (params->input_len > static_cast<uint32_t>(INT_MAX)) {
        KERNEL_LOG_ERROR("[CryptoKernel] AesCtr128Crypt failed: input_len too large=%u", params->input_len);
        return PARAM_INVALID;
    }

    const OpConfig* cfg = params->op_config;

    if (cfg->mode != CRYPTO_ENC && cfg->mode != CRYPTO_DEC && cfg->mode != LOAD_KEY) {
        KERNEL_LOG_ERROR("[CryptoKernel] Crypt failed: unsupported mode=%u", cfg->mode);
        return UNSUPPORTED_MODE;
    }
    return CRYPTO_AICPU_SUCCESS;
}

static uint32_t AesCtr128Encrypt(EVP_CIPHER_CTX* evpCtx, CryptoInputParams* params, int32_t* outLen1, int32_t* outLen2)
{
    if (EVP_EncryptInit_ex(evpCtx, EVP_aes_128_ctr(), nullptr, params->key, params->iv) != 1) {
        KERNEL_LOG_ERROR("[CryptoKernel] EVP_EncryptInit_ex AES_CTR_128 failed");
        return PARAM_INVALID;
    }

    if (EVP_EncryptUpdate(
        evpCtx, params->output, outLen1, params->input, static_cast<int32_t>(params->input_len)) != 1) {
        KERNEL_LOG_ERROR("[CryptoKernel] EVP_EncryptUpdate AES_CTR_128 failed");
        return PARAM_INVALID;
    }

    if (EVP_EncryptFinal_ex(evpCtx, params->output + *outLen1, outLen2) != 1) {
        KERNEL_LOG_ERROR("[CryptoKernel] EVP_EncryptFinal_ex AES_CTR_128 failed");
        return PARAM_INVALID;
    }
    return CRYPTO_AICPU_SUCCESS;
}

static uint32_t AesCtr128Decrypt(EVP_CIPHER_CTX* evpCtx, CryptoInputParams* params, int32_t* outLen1, int32_t* outLen2)
{
    if (EVP_DecryptInit_ex(evpCtx, EVP_aes_128_ctr(), nullptr, params->key, params->iv) != 1) {
        KERNEL_LOG_ERROR("[CryptoKernel] EVP_DecryptInit_ex AES_CTR_128 failed");
        return PARAM_INVALID;
    }

    if (EVP_DecryptUpdate(
        evpCtx, params->output, outLen1, params->input, static_cast<int32_t>(params->input_len)) != 1) {
        KERNEL_LOG_ERROR("[CryptoKernel] EVP_DecryptUpdate AES_CTR_128 failed");
        return PARAM_INVALID;
    }

    if (EVP_DecryptFinal_ex(evpCtx, params->output + *outLen1, outLen2) != 1) {
        KERNEL_LOG_ERROR("[CryptoKernel] EVP_DecryptFinal_ex AES_CTR_128 failed");
        return PARAM_INVALID;
    }
    return CRYPTO_AICPU_SUCCESS;
}

static uint32_t RunAesCtr128ByMode(
    EVP_CIPHER_CTX* evpCtx, CryptoInputParams* params, int32_t* outLen1, int32_t* outLen2)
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
        return GetKeyFromUds(SOCKET_PATH.c_str(), params->op_config, params->key, params->key_len);
    }

    EVP_CIPHER_CTX* evpCtx = EVP_CIPHER_CTX_new();
    if (evpCtx == nullptr) {
        KERNEL_LOG_ERROR("[CryptoKernel] EVP_CIPHER_CTX_new failed");
        return PARAM_INVALID;
    }

    int32_t outLen1 = 0;
    int32_t outLen2 = 0;
    uint32_t ret = RunAesCtr128ByMode(evpCtx, params, &outLen1, &outLen2);
    EVP_CIPHER_CTX_free(evpCtx);
    if (ret != CRYPTO_AICPU_SUCCESS) {
        return ret;
    }

    if (static_cast<uint32_t>(outLen1 + outLen2) != params->input_len) {
        KERNEL_LOG_ERROR(
            "[CryptoKernel] AES_CTR_128 output length mismatch, out_len=%d input_len=%u", outLen1 + outLen2,
            params->input_len);
        return PARAM_INVALID;
    }

    KERNEL_LOG_INFO(
        "[CryptoKernel] AES_CTR_128 success, mode=%u, input_len=%u, output_len=%d", params->op_config->mode,
        params->input_len, outLen1 + outLen2);
    return CRYPTO_AICPU_SUCCESS;
}

uint32_t AesGcm128Crypt(CryptoInputParams* params)
{
    uint32_t res = CheckCryptoParams(params);
    if (res != CRYPTO_AICPU_SUCCESS)
        return res;
    auto cfg = params->op_config;
    if (cfg->mode == LOAD_KEY) {
        return GetKeyFromUds(SOCKET_PATH.c_str(), params->op_config, params->key, params->key_len);
    }
    if (cfg->mode == CRYPTO_ENC) {
        res =
            aes_128_gcm_encrypt(
                params->key, params->iv, params->input, params->input_len, params->output, params->tag);
    } else if (cfg->mode == CRYPTO_DEC) {
        res =
            aes_128_gcm_decrypt(
                params->key, params->iv, params->input, params->input_len, params->output, params->tag);
    } else {
        res = PARAM_INVALID;
    }
    return res;
}

uint32_t DispatchCryptoV1(CryptoInputParams* params)
{
    if (params == nullptr || params->op_config == nullptr) {
        KERNEL_LOG_ERROR("[CryptoKernel] DispatchCryptoV1 failed: params or op_config is nullptr");
        return PARAM_INVALID;
    }

    switch (params->op_config->alg_type) {
        case static_cast<uint32_t>(AES_CTR_128):
            return AesCtr128Crypt(params);

        case static_cast<uint32_t>(AES_GCM_128):
            return AesGcm128Crypt(params);

        default:
            KERNEL_LOG_ERROR(
                "[CryptoKernel] DispatchCryptoV1 failed: unsupported alg_type=%u", params->op_config->alg_type);
            return UNSUPPORTED_ALG;
    }
    return 0;
}

uint32_t DispatchCryptoV2(CryptoInputParams* params)
{
    if (params == nullptr || params->op_config == nullptr) {
        KERNEL_LOG_ERROR("[CryptoKernel] DispatchCryptoV2 failed: params or op_config is nullptr");
        return PARAM_INVALID;
    }
    switch (params->op_config->alg_type) {
        case static_cast<uint32_t>(AES_CTR_128):
            return AesCtr128Crypt(params);

        case static_cast<uint32_t>(AES_GCM_128):
            return AesGcm128Crypt(params);

        default:
            KERNEL_LOG_ERROR(
                "[CryptoKernel] DispatchCryptoV2 failed: unsupported alg_type=%u", params->op_config->alg_type);
            return UNSUPPORTED_ALG;
    }
    return UNSUPPORTED_ALG;
}

uint32_t DispatchCrypto(CryptoInputParams* params)
{
    if (params == nullptr || params->op_config == nullptr) {
        KERNEL_LOG_ERROR("[CryptoKernel] DispatchCrypto failed: params or op_config is nullptr");
        return PARAM_INVALID;
    }

    switch (params->op_config->version) {
        case static_cast<uint32_t>(CRYPTO_VERSION_A2_A3):
            return DispatchCryptoV1(params);

        case static_cast<uint32_t>(CRYPTO_VERSION_A5):
            return DispatchCryptoV2(params);

        default:
            KERNEL_LOG_ERROR(
                "[CryptoKernel] DispatchCrypto failed: unsupported version=%u", params->op_config->version);
            return UNSUPPORTED_MODE;
    }
}

uint32_t CryptoCpuKernel::Compute(CpuKernelContext& ctx)
{
    auto out = reinterpret_cast<uint32_t*>(ctx.Output(0)->GetData());
    out[0] = static_cast<uint32_t>(0);

    KERNEL_LOG_INFO("start crypto_aicpu cpukernelFunc");
    uint32_t res = 0;
    try {
        res = InitAndCheck(ctx);
    } catch (const std::exception& e) {
        KERNEL_LOG_ERROR("[CryptoKernel] An exception occurred in InitAndCheck, ret=%u", res);
        return KERNEL_STATUS_PARAM_INVALID;
    }

    if (res != CRYPTO_AICPU_SUCCESS) {
        KERNEL_LOG_ERROR("[CryptoKernel] Invalid params in InitAndCheck, ret=%u", res);
        return KERNEL_STATUS_PARAM_INVALID;
    }

    try {
        res = DispatchCrypto(&input_params_);
    } catch (const std::exception& e) {
        KERNEL_LOG_ERROR("[CryptoKernel] An exception occurred in DispatchCrypto, ret=%u", res);
        return KERNEL_STATUS_PARAM_INVALID;
    }
    if (res != CRYPTO_AICPU_SUCCESS) {
        KERNEL_LOG_ERROR("[CryptoKernel] DispatchCrypto failed, ret=%u", res);
        return KERNEL_STATUS_PARAM_INVALID;
    }

    KERNEL_LOG_INFO("[CryptoKernel] crypto_aicpu cpukernelFunc success");
    out[0] = static_cast<uint32_t>(res);
    return KERNEL_STATUS_OK;
}

REGISTER_CPU_KERNEL(kCrypto, CryptoCpuKernel);
} // namespace aicpu
