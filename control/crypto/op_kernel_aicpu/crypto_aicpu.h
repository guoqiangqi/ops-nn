/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef AICPU_CRYPTO_CPU_KERNELS_H_
#define AICPU_CRYPTO_CPU_KERNELS_H_

#include "cpu_kernel.h"

#define MSG_LEN_INVALID 200000
#define PARAM_INVALID 200001
#define BUFFER_TOO_SMALL 200002
#define UNSUPPORTED_ALG 200003
#define UNSUPPORTED_MODE 200004
#define AUTH_TAG_VERIFY_FAILED 200005
#define CRYPTO_AICPU_SUCCESS 0
#define CRYPTO_AICPU_INPUT_INVALID 10000
#define CRYPTO_FAILURE 10006

#define BUF_SIZE 1024
#define UDS_SOCK_CREATE_FAILURE 110000
#define UDS_SOCK_LINK_FAILURE 110001
#define UDS_SOCK_READ_FAILURE 110002
#define UDS_SOCK_GETPATH_FAILURE 110003

#define UDS_RESP_SUCCESS 0
#define UDS_RESP_INVALID_KEYID 300001
#define UDS_RESP_INVALID_DEVICEID 300002
#define UDS_RESP_INVALID_ALGID 300003
#define UDS_RESP_MSG_PARSE_FAILURE 300004
#define UDS_RESP_CONNECT_FAILURE 300005
#define UDS_RESP_INVALID_VERSION 300006

#define UDS_RESP_FAILURE 300007
#define UDS_RESP_SESSION_ID_UNMATCH 300008


constexpr uint32_t IVLEN = 32;
constexpr uint32_t AES_128_KEY_LEN = 16;
constexpr uint32_t AES_BLOCK_SIZE = 16;
constexpr uint32_t AES_GCM_DEFAULT_TAG_LEN = 16;
constexpr uint32_t AES_CTR_DEFAULT_IV_LEN = 16;
constexpr uint32_t AES_GCM_DEFAULT_IV_LEN = 12;

enum CryptoAlgType {
    AES_CTR_128 = 1,
    AES_GCM_128 = 2
};

enum CryptoMode {
    LOAD_KEY = 0,
    CRYPTO_ENC = 1,
    CRYPTO_DEC = 2
};

enum CryptoVersion {
    CRYPTO_VERSION_A2_A3 = 1,
    CRYPTO_VERSION_A5 = 2
};

enum CryptoKeyType {
    CRYPTO_KEY_RAW = 1,    // key
    CRYPTO_KEY_HANDLE = 2, // key / key handle
    CRYPTO_KEY_CONTEXT = 3 // key
};

enum ReqOpCode {
    KMS_AGENT_H2D_ENC_KEY_REQ = 1, // 向KMSagent请求密钥
    KMS_AGENT_H2D_ENC_KEY_RSP = 2, // 向KMSagent请求密钥的回复
    KMS_AGENT_H2D_ENC_KEY_UPDATE_REQ = 3, // 更新密钥
    KMS_AGENT_H2D_ENC_KEY_UPDATE_RSP = 4, // 更新密钥的回复
    KMS_PROXY_H2D_ENC_KEY_REQ = 5, // 向KMSproxy请求密钥
    KMS_PROXY_H2D_ENC_KEY_RSP = 6 // 向KMSproxy请求密钥的回复
};

enum InputIndex {
    IN_KEY = 0,
    IN_INPUT = 1,
    IN_OUTPUT = 2,
    IN_IV = 3,
    IN_OP_CONFIG = 4,
    IN_TAG = 5,
    IN_AAD = 6
};

struct OpConfig {
    uint32_t version;  // A2A3version == 1 A5version == 2
    uint32_t mode;     //
    uint32_t alg_type; // CryptoAlgType
    uint32_t key_type;
    uint32_t key_id;
    uint32_t device_id;
};

#pragma pack(1)
struct UdsReqMsgHead {
    uint32_t version; // 版本
    uint32_t opCode = 5;  // 报文操作类型, 5, 算子向kms-proxy 请求
    uint32_t bodyLen; // 报文整体长度
    uint64_t sessionId; // CSPRNG 随机数
    uint32_t deviceId;  // 设备id
    uint32_t algId;  // 算法id
    uint32_t count; // 默认为 1 请求一个秘钥
    uint32_t keyId; // 秘钥id
};

struct UdsRespMsgHead {
    uint32_t version;
    uint32_t opCode; // 6, kms-proxy 返回给算子
    uint32_t bodyLen; // 报文长度
    uint32_t retCode; // 错误码
    uint64_t sessionId; // CSPRNG 随机数，应和 UdsReqMsg 里的 sessionId 相同
    uint32_t deviceId;  // 设备id
    uint32_t algId; // 算法id
    uint32_t count; // 默认为 1，返回一个秘钥
    uint32_t keyId; // 秘钥Id
    uint32_t keyType; // 标识秘钥方向, h2d/d2h
    uint32_t keyLen; // 秘钥长度
};

#pragma pack()
// struct
struct CryptoInputParams {
    //
    uint8_t* key = nullptr;
    uint32_t key_len = 0;
    uint8_t* input = nullptr;
    uint32_t input_len = 0;
    uint8_t* output = nullptr;
    uint8_t* iv = nullptr;
    OpConfig* op_config = nullptr;
    //
    uint8_t* tag = nullptr;
    uint32_t tag_len = 0;
    uint8_t* aad = nullptr;
    uint32_t aad_len = 0;
};

struct CipherParseResult {
    uint32_t mode;
    uint32_t version;
    uint8_t* iv = nullptr;
    uint32_t iv_len = 32;
    uint8_t* tag = nullptr;
    uint32_t tag_len = 0;
    uint32_t alg_type;
    uint32_t key_type;
    uint8_t* aad = nullptr;
    uint32_t aad_len = 0;
    uint8_t* cipher_data = nullptr;
    uint32_t cipher_len = 0;
};

bool IsNeedTag(OpConfig* cfg);

bool IsNeedAad(OpConfig* cfg);

namespace aicpu {

class CryptoCpuKernel : public CpuKernel {
public:
    ~CryptoCpuKernel() = default;
    uint32_t Compute(CpuKernelContext& ctx) override;
    //

private:
    uint32_t InitAndCheck(CpuKernelContext& ctx);
    CryptoInputParams input_params_;
};

} // namespace aicpu

#endif
