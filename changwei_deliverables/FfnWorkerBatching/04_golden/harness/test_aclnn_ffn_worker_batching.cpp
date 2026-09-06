/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <vector>
#include <memory>
#include <cstring>
#include <ctime>
#include <string>
#include "acl/acl.h"
#include "aclnnop/aclnn_ffn_worker_batching.h"

#define CHECK_RET(cond, return_expr) \
  do {                               \
    if (!(cond)) {                   \
      return_expr;                   \
    }                                \
  } while (0)

#define LOG_PRINT(message, ...)     \
  do {                              \
    printf(message, ##__VA_ARGS__); \
  } while (0)

int64_t GetShapeSize(const std::vector<int64_t>& shape) {
  int64_t shapeSize = 1;
  for (auto i : shape) {
    shapeSize *= i;
  }
  return shapeSize;
}

int Init(int32_t deviceId, aclrtStream* stream) {
  auto ret = aclInit(nullptr);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
  ret = aclrtSetDevice(deviceId);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
  ret = aclrtCreateStream(stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);
  return 0;
}

void Finalize(int32_t deviceId, aclrtStream stream) {
  aclrtDestroyStream(stream);
  aclrtResetDevice(deviceId);
  aclFinalize();
}

template <typename T>
int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr,
                    aclDataType dataType, aclTensor** tensor) {
  auto size = GetShapeSize(shape) * sizeof(T);
  auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
  ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

  std::vector<int64_t> stride(shape.size(), 1);
  for (int64_t i = shape.size() - 2; i >= 0; i--) {
    stride[i] = shape[i + 1] * stride[i + 1];
  }
  *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, stride.data(), 0, aclFormat::ACL_FORMAT_ND,
                            shape.data(), shape.size(), *deviceAddr);
  return 0;
}

int CreateAclTensorNoData(const std::vector<int64_t>& shape, void** deviceAddr, aclDataType dataType,
                          aclTensor** tensor) {
  auto size = GetShapeSize(shape) * sizeof(int8_t);
  if (dataType == ACL_INT32) { size = GetShapeSize(shape) * sizeof(int32_t); }
  if (dataType == ACL_INT64) { size = GetShapeSize(shape) * sizeof(int64_t); }
  if (dataType == ACL_FLOAT) { size = GetShapeSize(shape) * sizeof(float); }
  if (dataType == ACL_FLOAT16) { size = GetShapeSize(shape) * sizeof(int16_t); }
  // 上游漏了 BF16 分支,bf16 会落到默认的 sizeof(int8_t) → 只分配一半内存,
  // 内核按 2 字节/元素写就越界,报 Invalid addr / rtMemcpy 507899。
  if (dataType == ACL_BF16) { size = GetShapeSize(shape) * sizeof(int16_t); }
  // 0 元素输出(如 expert_num=0 时的 group_list [0,2])仍要给一块底座:aclrtMalloc(0) 返 100000,
  // 驱动自己先失败就走不到算子的参数校验,DFX 负向用例会验成"驱动的错"而非算子的拒收。
  // tensor 的 shape 不变,只是底下缓冲至少 32B。
  const size_t allocSize = size ? size : 32;
  auto ret = aclrtMalloc(deviceAddr, allocSize, ACL_MEM_MALLOC_HUGE_FIRST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
  // 输出缓冲先清零:算子没写到的区域必然是 0,与上一次分配的残留脏数据彻底区分。
  // 不清零的话,"整行看着对"可能只是恰好残留了对的字节(实测踩过)。
  ret = aclrtMemset(*deviceAddr, allocSize, 0, allocSize);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemset failed. ERROR: %d\n", ret); return ret);

  std::vector<int64_t> stride(shape.size(), 1);
  for (int64_t i = shape.size() - 2; i >= 0; i--) {
    stride[i] = shape[i + 1] * stride[i + 1];
  }
  *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, stride.data(), 0, aclFormat::ACL_FORMAT_ND,
                            shape.data(), shape.size(), *deviceAddr);
  return 0;
}

constexpr uint64_t kBufAlignSize = 512;

inline uint64_t AlignUp(uint64_t num, uint64_t align) {
  return ((num + align - 1) / align) * align;
}

#pragma pack(push, 1)
struct FfnDataDesc {
  volatile int32_t flag;
  volatile int32_t layer_id;
  volatile int32_t expert_ids[0];
};

struct ScheduleContext {
  struct CommonArea {
    uint32_t session_num;           // Number of attention nodes
    uint32_t micro_batch_num;
    uint32_t micro_batch_size;
    uint32_t selected_expert_num;   // topK + 1
    uint32_t expert_num;            // experts per layer
    uint32_t attn_to_ffn_token_size;
    uint32_t ffn_to_attn_token_size;
    int32_t  schedule_mode;         // 0: Ffn only 1: Attention only
    int8_t   reserve0[96];
  };
  struct ControlArea {
    int32_t run_flag;               // 0 : exited  1 : running
    int8_t reserve2[124];
  };
  struct FfnArea {
    uint64_t token_info_buf;        // Points to device memory.
    uint64_t token_info_buf_size;
    uint64_t token_data_buf;        // Points to device memory.
    uint64_t token_data_buf_size;
    uint64_t polling_index;
    int8_t   reserve3[88];
    uint64_t layer_ids_buf;
    uint64_t layer_ids_buf_size;
    uint64_t session_ids_buf;
    uint64_t session_ids_buf_size;
    uint64_t micro_batch_ids_buf;
    uint64_t micro_batch_ids_buf_size;
    uint64_t expert_ids_buf;
    uint64_t expert_ids_buf_size;
    uint32_t out_num;
    int8_t   reserve4[60];
  };
  struct AttentionArea {
    uint64_t token_info_buf;
    uint64_t token_info_buf_size;
    uint64_t token_data_buf;
    uint64_t token_data_buf_size;
    uint32_t micro_batch_id;
    int8_t   reserve5[92];
  };
  CommonArea    common;
  ControlArea   control;
  AttentionArea attention;
  FfnArea       ffn;
  int8_t        reserve6[384];      // Padding to 1024 bytes.
};
static_assert(sizeof(ScheduleContext) == 1024, "ScheduleContext size must be 1024 bytes");
#pragma pack(pop)

// 参数化:所有场景维度经命令行传入,便于批量跑批与场景覆盖(见 04_golden/HOWTO.md §4)。
//   --a/--m/--bs/--k/--h/--e  形状与专家数   --token_dtype 0=fp16 1=bf16 2=int8
//   --need_schedule 0=NORM 1=RECV           --repeat N 性能模式(重复 N 次取均值)
//   --mask N  前 N 个 token 的 expert_id 置无效大值(N<0 全部)  --flag 0/1 块就绪标志
//   --dump <dir>  把 8 个输出逐个落盘为 <dir>/<name>.bin,供 golden 离线对拍
static int64_t ArgI(int argc, char** argv, const char* key, int64_t dft) {
  for (int i = 1; i + 1 < argc; ++i) if (!strcmp(argv[i], key)) return atoll(argv[i + 1]);
  return dft;
}
static const char* ArgS(int argc, char** argv, const char* key, const char* dft) {
  for (int i = 1; i + 1 < argc; ++i) if (!strcmp(argv[i], key)) return argv[i + 1];
  return dft;
}
static void DumpBin(const std::string& dir, const char* name, void* devAddr, size_t bytes) {
  if (dir.empty() || bytes == 0) return;
  std::vector<uint8_t> host(bytes);
  if (aclrtMemcpy(host.data(), bytes, devAddr, bytes, ACL_MEMCPY_DEVICE_TO_HOST) != ACL_SUCCESS) return;
  FILE* f = fopen((dir + "/" + name + ".bin").c_str(), "wb");
  if (!f) return;
  fwrite(host.data(), 1, bytes, f);
  fclose(f);
}

int main(int argc, char** argv) {
  int32_t deviceId = (int32_t)ArgI(argc, argv, "--device", 0);
  const int64_t argA  = ArgI(argc, argv, "--a", 1);
  const int64_t argM  = ArgI(argc, argv, "--m", 1);
  const int64_t argBS = ArgI(argc, argv, "--bs", 8);
  const int64_t argK  = ArgI(argc, argv, "--k", 9);
  const int64_t argH  = ArgI(argc, argv, "--h", 4096);
  const int64_t argE  = ArgI(argc, argv, "--e", 8);
  const int64_t argTD = ArgI(argc, argv, "--token_dtype", 0);
  const int64_t argNS = ArgI(argc, argv, "--need_schedule", 0);
  const int64_t argRep = ArgI(argc, argv, "--repeat", 1);
  const std::string dumpDir = ArgS(argc, argv, "--dump", "");
  const int64_t argFlag = ArgI(argc, argv, "--flag", 1);   // 0 = 该块未就绪(仅 RECV 扫描看,NORM 不看)
  // 被 mask 的 token 用**大值 expert_id** 表达(docs/aclnnFfnWorkerBatching.md 第 24 行:
  // "被mask的token初始化为大值";内核判据 expert_id >= expertStart_=1000000,见
  // op_kernel/ffn_wb_sort_base.h:49 + 各 sort 的 CompareScalar(-eid, -expertStart_, GT))。
  //   --mask N : 前 N 个 token 置无效;N<0 表示全部
  const int64_t argMask = ArgI(argc, argv, "--mask", 0);
  constexpr int32_t MASK_EXPERT_ID = 1000000;
  // --fill 0=逐字节伪随机(默认) 1=inf/nan/极值位模式(新精度档的 inf-nan range 维)
  const int64_t argFill = ArgI(argc, argv, "--fill", 0);
  aclrtStream stream;
  auto ret = Init(deviceId, &stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

  // 2. 构造输入与输出，需要根据API的接口自定义构造
  ScheduleContext scheduleContext = {};
  scheduleContext.common.session_num = (uint32_t)argA;
  scheduleContext.common.micro_batch_num = (uint32_t)argM;
  scheduleContext.common.micro_batch_size = (uint32_t)argBS;
  scheduleContext.common.selected_expert_num = (uint32_t)argK;   // topK + 1
  scheduleContext.common.expert_num = (uint32_t)argE;
  // token_data 里每个 token 占的**字节数**,必须等于实际行宽,否则内核按错的行间距取数。
  // 上游写死 512,与 H 无关——H=4096 fp16 实际是 8192B/token,导致 gather 到错误的源行
  // (实测 y 取到源行 i/2,而其自报的 ids 是对的)。此处按 rowBytes 动态设置。
  scheduleContext.common.attn_to_ffn_token_size =
      (uint32_t)((argTD == 2) ? (argH + 32) : argH * 2);
  scheduleContext.common.ffn_to_attn_token_size = 512;
  scheduleContext.common.schedule_mode = 0;         // Ffn only
  scheduleContext.control.run_flag = 1;             // running
  scheduleContext.ffn.polling_index = 0;
  // NORM 路径(need_schedule=0)的总长度 = out_num * BS * K(见 op_kernel/ffn_wb_common.h:288),
  // out_num 标识多少个 attention session 的数据有效。上游 examples 漏设此字段,
  // 导致 totalLength=0、算子空跑(actual_token_num=0)。此处按 session_num 补上。
  scheduleContext.ffn.out_num = scheduleContext.common.session_num;

  // 属性参数
  int64_t expertNum = argE;                                  // 每层专家数 × layer_num
  int64_t A = scheduleContext.common.session_num;        // Attention worker数量
  int64_t BS = scheduleContext.common.micro_batch_size;  // micro batch size
  int64_t K = scheduleContext.common.selected_expert_num;// topK + 1
  int64_t H = argH;                                       // hidden size
  int64_t Y = A * BS * K;
  std::vector<int64_t> maxOutShapeValue = {A, BS, K, H};
  int64_t tokenDtype = argTD;   // FP16
  int64_t needSchedule = argNS; // 仅做batching
  int64_t layerNum = 1;

  // 初始化Ffn token_info_buf
  uint64_t flagAndLayerIdSize = sizeof(FfnDataDesc);
  uint64_t tokenInfoSize = (sizeof(int32_t) * static_cast<uint64_t>(K) * BS + flagAndLayerIdSize) *
                           static_cast<uint64_t>(scheduleContext.common.micro_batch_num) *
                           static_cast<uint64_t>(scheduleContext.common.session_num);
  scheduleContext.ffn.token_info_buf_size = tokenInfoSize;
  void* tokenInfoBuf = nullptr;
  ret = aclrtMalloc(&tokenInfoBuf, tokenInfoSize, ACL_MEM_MALLOC_HUGE_FIRST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("malloc token info buf failed. ERROR: %d\n", ret); return ret);
  scheduleContext.ffn.token_info_buf = reinterpret_cast<uint64_t>(tokenInfoBuf);

  // 填充token_info_buf：flag=1，layer_id，expert_ids
  std::vector<int32_t> hostTokenInfo(tokenInfoSize / sizeof(int32_t), 0);
  int32_t* pInt = hostTokenInfo.data();
  for (uint32_t s = 0; s < scheduleContext.common.session_num; ++s) {
    for (uint32_t m = 0; m < scheduleContext.common.micro_batch_num; ++m) {
      *pInt++ = (int32_t)argFlag;   // flag;0 表示该块未就绪,整块 mask
      *pInt++ = 0;            // layer_id
      for (uint32_t i = 0; i < BS * K; ++i) {
        const int64_t flat = static_cast<int64_t>(s) * BS * K + i;   // 与 expert_ids_buf 同一编号
        const bool masked = (argMask < 0) || (flat < argMask);
        // expert_num=0 是 DFX 负向用例:取模前必须守,否则驱动自己先除零(SIGFPE)崩掉,
        // 根本走不到算子的参数校验。
        const uint32_t eNum = scheduleContext.common.expert_num;
        *pInt++ = masked ? MASK_EXPERT_ID
                         : static_cast<int32_t>(eNum ? (i % eNum) : 0);  // expert_id
      }
    }
  }
  ret = aclrtMemcpy(tokenInfoBuf, tokenInfoSize, hostTokenInfo.data(), tokenInfoSize, ACL_MEMCPY_HOST_TO_DEVICE);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("cpy token info buf failed. ERROR: %d\n", ret); return ret);

  // 初始化Ffn token_data_buf
  // token_dtype=2 时每 token 尾部额外 BLOCK_BYTES=32 承载 fp32 scale(见 01_requirement §3.2)
  const uint64_t rowBytes = (tokenDtype == 2) ? (uint64_t)(H + 32) : (uint64_t)H * 2;
  // token_data_buf 的布局是 [A, M, BS, K, HS](见 op_kernel/ffn_wb_gather_out_all.h:278,
  // 内核按 strideSession = M*BS*K*HS 寻址):每个 session 常驻 M 个 micro batch 的数据,
  // 由 micro_batch_ids 选中其一。按 Y=A*BS*K 分配会在 M>1 且 A>1 时被内核读越界。
  const uint64_t tokenDataRows =
      static_cast<uint64_t>(A) * scheduleContext.common.micro_batch_num * BS * K;
  uint64_t tokenDataSize = tokenDataRows * rowBytes;
  scheduleContext.ffn.token_data_buf_size = tokenDataSize;
  void* tokenDataBuf = nullptr;
  ret = aclrtMalloc(&tokenDataBuf, tokenDataSize, ACL_MEM_MALLOC_HUGE_FIRST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("malloc token data buf failed. ERROR: %d\n", ret); return ret);
  scheduleContext.ffn.token_data_buf = reinterpret_cast<uint64_t>(tokenDataBuf);
  // 逐**字节**确定性伪随机:行内也有变化,才能测出行内错位/字节序类缺陷。
  // 常量或逐行常量填充测不到这些——行内怎么错都还是同一个值。
  // PRNG 用 splitmix 变体,golden 侧(run_scenarios.py)按同一公式复现,保证两边逐字节一致。
  std::vector<int8_t> hostTokenData(tokenDataSize);
  for (uint64_t i = 0; i < tokenDataSize; ++i) {
    uint64_t x = i * 0x9E3779B97F4A7C15ull + 0xD1B54A32D192ED03ull;
    x ^= x >> 30; x *= 0xBF58476D1CE4E5B9ull; x ^= x >> 27;
    hostTokenData[i] = (int8_t)(x >> 33);
  }
  // --fill 1:把 payload 换成 inf/nan/极值的**位模式**。本算子按字节原样搬运,
  // 这一维验的是"位模式一个 bit 都不能被改动"(含 NaN——很多实现会在 cast/规约里把
  // signaling NaN 变成 quiet NaN,或把 -0 变 +0)。fp16/bf16 每元素 2B,int8 的尾部 32B 是
  // fp32 scale,故按 2B/4B 两种粒度分别铺。
  if (argFill == 1) {
    static const uint16_t kPat16[] = {
        0x7C00, 0xFC00, 0x7E00, 0xFE00, 0x7C01, 0x0001, 0x8000, 0x7BFF,  // fp16:±inf/±qNaN/sNaN/denorm/-0/max
        0x7F80, 0xFF80, 0x7FC0, 0xFFC0, 0x7F81, 0x0080, 0x8000, 0x7F7F}; // bf16 同类
    const uint64_t rowW = rowBytes;
    for (int64_t r = 0; r < Y; ++r) {
      uint8_t *row = reinterpret_cast<uint8_t *>(hostTokenData.data()) + r * rowW;
      const uint64_t payload = (tokenDtype == 2) ? (uint64_t)H : (uint64_t)H * 2;
      for (uint64_t b = 0; b + 1 < payload; b += 2) {
        uint16_t v = kPat16[((r + b / 2) % (sizeof(kPat16) / sizeof(kPat16[0])))];
        memcpy(row + b, &v, sizeof(v));
      }
      if (tokenDtype == 2) {   // 尾部 32B:前 4B 是 fp32 scale,铺 fp32 的 inf/nan 位模式
        static const uint32_t kPat32[] = {0x7F800000u, 0xFF800000u, 0x7FC00000u, 0xFFC00000u,
                                          0x7F800001u, 0x00000001u, 0x80000000u, 0x7F7FFFFFu};
        uint32_t v = kPat32[r % (sizeof(kPat32) / sizeof(kPat32[0]))];
        memcpy(row + H, &v, sizeof(v));
      }
    }
  }
  ret = aclrtMemcpy(tokenDataBuf, tokenDataSize, hostTokenData.data(), tokenDataSize, ACL_MEMCPY_HOST_TO_DEVICE);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("cpy token data buf failed. ERROR: %d\n", ret); return ret);

  // NORM 路径(need_schedule=0)的真实输入来自 FfnArea 的这几个 buf,不是 token_info
  // (token_info 是 RECV 路径扫描用的)。上游 examples 未分配,内核解引用空指针 → 向量核异常。
  //   expert_ids_buf     : out_num*BS*K 个 int32,排序输入(op.Init 的第一个参数)
  //   session_ids_buf    : A 个 int32,按 attention worker 查表(gather_out_all.h:87)
  //   micro_batch_ids_buf: A 个 int32,同上
  uint64_t expertIdsSize = static_cast<uint64_t>(A) * BS * K * sizeof(int32_t);
  void* expertIdsBuf = nullptr;
  ret = aclrtMalloc(&expertIdsBuf, expertIdsSize, ACL_MEM_MALLOC_HUGE_FIRST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("malloc expert ids buf failed. ERROR: %d\n", ret); return ret);
  std::vector<int32_t> hostExpertIds(A * BS * K);
  for (size_t i = 0; i < hostExpertIds.size(); ++i) {
    const bool masked = (argMask < 0) || (static_cast<int64_t>(i) < argMask);
    const uint32_t eNum = scheduleContext.common.expert_num;   // 见上:expert_num=0 需守取模
    hostExpertIds[i] = masked ? MASK_EXPERT_ID
                              : static_cast<int32_t>(eNum ? (i % eNum) : 0);
  }
  ret = aclrtMemcpy(expertIdsBuf, expertIdsSize, hostExpertIds.data(), expertIdsSize, ACL_MEMCPY_HOST_TO_DEVICE);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("cpy expert ids buf failed. ERROR: %d\n", ret); return ret);
  scheduleContext.ffn.expert_ids_buf = reinterpret_cast<uint64_t>(expertIdsBuf);
  scheduleContext.ffn.expert_ids_buf_size = expertIdsSize;

  uint64_t idsTableSize = static_cast<uint64_t>(A) * sizeof(int32_t);
  void* sessionIdsBuf = nullptr;
  ret = aclrtMalloc(&sessionIdsBuf, idsTableSize, ACL_MEM_MALLOC_HUGE_FIRST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("malloc session ids buf failed. ERROR: %d\n", ret); return ret);
  std::vector<int32_t> hostSessionIds(A);
  for (int64_t i = 0; i < A; ++i) hostSessionIds[i] = static_cast<int32_t>(i);
  ret = aclrtMemcpy(sessionIdsBuf, idsTableSize, hostSessionIds.data(), idsTableSize, ACL_MEMCPY_HOST_TO_DEVICE);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("cpy session ids buf failed. ERROR: %d\n", ret); return ret);
  scheduleContext.ffn.session_ids_buf = reinterpret_cast<uint64_t>(sessionIdsBuf);
  scheduleContext.ffn.session_ids_buf_size = idsTableSize;

  void* microBatchIdsBuf = nullptr;
  ret = aclrtMalloc(&microBatchIdsBuf, idsTableSize, ACL_MEM_MALLOC_HUGE_FIRST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("malloc micro batch ids buf failed. ERROR: %d\n", ret); return ret);
  // 各 session 落在不同的 micro batch 上,token_data 的 M 维跨步才真正被测到;
  // 全填 0 的话 M 维形同虚设(旧用例正是因此漏过了 M>1 的地址计算)。
  std::vector<int32_t> hostMicroBatchIds(A);
  for (int64_t i = 0; i < A; ++i) {
    hostMicroBatchIds[i] = static_cast<int32_t>(i % scheduleContext.common.micro_batch_num);
  }
  ret = aclrtMemcpy(microBatchIdsBuf, idsTableSize, hostMicroBatchIds.data(), idsTableSize, ACL_MEMCPY_HOST_TO_DEVICE);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("cpy micro batch ids buf failed. ERROR: %d\n", ret); return ret);
  scheduleContext.ffn.micro_batch_ids_buf = reinterpret_cast<uint64_t>(microBatchIdsBuf);
  scheduleContext.ffn.micro_batch_ids_buf_size = idsTableSize;

  // 创建scheduleContext aclTensor
  std::vector<int64_t> scheduleContextShape = {1024};
  void* scheduleContextDeviceAddr = nullptr;
  aclTensor* scheduleContextRef = nullptr;
  std::vector<int8_t> hostCtxData(1024, 0);
  std::memcpy(hostCtxData.data(), &scheduleContext, sizeof(ScheduleContext));
  ret = CreateAclTensor(hostCtxData, scheduleContextShape, &scheduleContextDeviceAddr, aclDataType::ACL_INT8,
                        &scheduleContextRef);
  CHECK_RET(ret == ACL_SUCCESS, return ret);

  // 创建输出 aclTensor
  std::vector<int64_t> yShape = {Y, H};
  void* yDeviceAddr = nullptr;
  aclTensor* yRef = nullptr;
  const aclDataType yDt = (tokenDtype == 0) ? aclDataType::ACL_FLOAT16
                        : (tokenDtype == 1) ? aclDataType::ACL_BF16 : aclDataType::ACL_INT8;
  ret = CreateAclTensorNoData(yShape, &yDeviceAddr, yDt, &yRef);
  CHECK_RET(ret == ACL_SUCCESS, return ret);

  std::vector<int64_t> groupListShape = {expertNum, 2};
  void* groupListDeviceAddr = nullptr;
  aclTensor* groupListRef = nullptr;
  ret = CreateAclTensorNoData(groupListShape, &groupListDeviceAddr, aclDataType::ACL_INT64, &groupListRef);
  CHECK_RET(ret == ACL_SUCCESS, return ret);

  std::vector<int64_t> oneDimShape = {Y};
  void* sessionIdsAddr = nullptr;
  aclTensor* sessionIdsRef = nullptr;
  ret = CreateAclTensorNoData(oneDimShape, &sessionIdsAddr, aclDataType::ACL_INT32, &sessionIdsRef);
  CHECK_RET(ret == ACL_SUCCESS, return ret);

  void* microBatchIdsAddr = nullptr;
  aclTensor* microBatchIdsRef = nullptr;
  ret = CreateAclTensorNoData(oneDimShape, &microBatchIdsAddr, aclDataType::ACL_INT32, &microBatchIdsRef);
  CHECK_RET(ret == ACL_SUCCESS, return ret);

  void* tokenIdsAddr = nullptr;
  aclTensor* tokenIdsRef = nullptr;
  ret = CreateAclTensorNoData(oneDimShape, &tokenIdsAddr, aclDataType::ACL_INT32, &tokenIdsRef);
  CHECK_RET(ret == ACL_SUCCESS, return ret);

  void* expertOffsetsAddr = nullptr;
  aclTensor* expertOffsetsRef = nullptr;
  ret = CreateAclTensorNoData(oneDimShape, &expertOffsetsAddr, aclDataType::ACL_INT32, &expertOffsetsRef);
  CHECK_RET(ret == ACL_SUCCESS, return ret);

  void* dynamicScaleAddr = nullptr;
  aclTensor* dynamicScaleRef = nullptr;
  ret = CreateAclTensorNoData(oneDimShape, &dynamicScaleAddr, aclDataType::ACL_FLOAT, &dynamicScaleRef);
  CHECK_RET(ret == ACL_SUCCESS, return ret);

  std::vector<int64_t> actualTokenNumShape = {1};
  void* actualTokenNumAddr = nullptr;
  aclTensor* actualTokenNumRef = nullptr;
  ret = CreateAclTensorNoData(actualTokenNumShape, &actualTokenNumAddr, aclDataType::ACL_INT64, &actualTokenNumRef);
  CHECK_RET(ret == ACL_SUCCESS, return ret);

  // 创建maxOutShape aclIntArray
  aclIntArray* maxOutShapeArray = aclCreateIntArray(maxOutShapeValue.data(), maxOutShapeValue.size());

  // 3. 调用CANN算子库API
  uint64_t workspaceSize = 0;
  aclOpExecutor* executor = nullptr;
  ret = aclnnFfnWorkerBatchingGetWorkspaceSize(scheduleContextRef, expertNum, maxOutShapeArray, tokenDtype,
                                               needSchedule, layerNum, yRef, groupListRef, sessionIdsRef,
                                               microBatchIdsRef, tokenIdsRef, expertOffsetsRef, dynamicScaleRef,
                                               actualTokenNumRef, &workspaceSize, &executor);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnFfnWorkerBatchingGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);

  void* workspaceAddr = nullptr;
  if (workspaceSize > 0) {
    ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
  }

  ret = aclnnFfnWorkerBatching(workspaceAddr, workspaceSize, executor, stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnFfnWorkerBatching failed. ERROR: %d\n", ret); return ret);
  aclrtSynchronizeStream(stream);
  if (argRep > 1) {   // 性能模式:warmup 已由上面这次完成,再跑 argRep 次取均值
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int64_t r = 0; r < argRep; ++r) {
      aclnnFfnWorkerBatching(workspaceAddr, workspaceSize, executor, stream);
    }
    aclrtSynchronizeStream(stream);
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double us = ((t1.tv_sec - t0.tv_sec) * 1e6 + (t1.tv_nsec - t0.tv_nsec) / 1e3) / (double)argRep;
    LOG_PRINT("PERF avg_us = %.3f (repeat=%ld)\n", us, argRep);
  }

  // 4.（固定写法）同步等待任务执行结束
  ret = aclrtSynchronizeStream(stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

  // 5. 获取输出结果，将device侧内存上的结果拷贝至host侧
  int64_t actualTokenNum = 0;
  ret = aclrtMemcpy(&actualTokenNum, sizeof(int64_t), actualTokenNumAddr, sizeof(int64_t), ACL_MEMCPY_DEVICE_TO_HOST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy actual_token_num failed. ERROR: %d\n", ret); return ret);
  LOG_PRINT("actual_token_num = %ld.\n", actualTokenNum);

  std::vector<int64_t> groupListHost(expertNum * 2, 0);
  ret = aclrtMemcpy(groupListHost.data(), expertNum * 2 * sizeof(int64_t), groupListDeviceAddr,
                    expertNum * 2 * sizeof(int64_t), ACL_MEMCPY_DEVICE_TO_HOST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy group_list failed. ERROR: %d\n", ret); return ret);
  for (int64_t i = 0; i < expertNum; i++) {
    LOG_PRINT("group_list[%ld] = [expert_id=%ld, token_num=%ld]\n", i, groupListHost[i * 2], groupListHost[i * 2 + 1]);
  }

  // 输入也落盘:golden 直接读驱动**实际用的**字节,不再两边各自生成随机数。
  // 两边复现同一套 PRNG 极易错(C++ uint64 逻辑右移 vs torch int64 算术右移,负数结果不同),
  // 直接传实际输入把这一整类风险消掉。
  if (!dumpDir.empty()) {
    FILE* f1 = fopen((dumpDir + "/in_token_data.bin").c_str(), "wb");
    if (f1) { fwrite(hostTokenData.data(), 1, hostTokenData.size(), f1); fclose(f1); }
    FILE* f2 = fopen((dumpDir + "/in_token_info.bin").c_str(), "wb");
    if (f2) { fwrite(hostTokenInfo.data(), sizeof(int32_t), hostTokenInfo.size(), f2); fclose(f2); }
    FILE* f3 = fopen((dumpDir + "/in_expert_ids.bin").c_str(), "wb");
    if (f3) { fwrite(hostExpertIds.data(), sizeof(int32_t), hostExpertIds.size(), f3); fclose(f3); }
    FILE* f4 = fopen((dumpDir + "/in_micro_batch_ids.bin").c_str(), "wb");
    if (f4) { fwrite(hostMicroBatchIds.data(), sizeof(int32_t), hostMicroBatchIds.size(), f4); fclose(f4); }
  }

 // 落盘 8 个输出,供 golden 离线二进制对拍
  const uint64_t yBytes = (uint64_t)Y * ((tokenDtype == 2) ? (uint64_t)H : (uint64_t)H * 2);
  DumpBin(dumpDir, "y", yDeviceAddr, yBytes);
  DumpBin(dumpDir, "group_list", groupListDeviceAddr, (uint64_t)expertNum * 2 * sizeof(int64_t));
  DumpBin(dumpDir, "session_ids", sessionIdsAddr, (uint64_t)Y * sizeof(int32_t));
  DumpBin(dumpDir, "micro_batch_ids", microBatchIdsAddr, (uint64_t)Y * sizeof(int32_t));
  DumpBin(dumpDir, "token_ids", tokenIdsAddr, (uint64_t)Y * sizeof(int32_t));
  DumpBin(dumpDir, "expert_offsets", expertOffsetsAddr, (uint64_t)Y * sizeof(int32_t));
  DumpBin(dumpDir, "dynamic_scale", dynamicScaleAddr, (uint64_t)Y * sizeof(float));
  DumpBin(dumpDir, "actual_token_num", actualTokenNumAddr, sizeof(int64_t));
  LOG_PRINT("PARAMS A=%ld M=%ld BS=%ld K=%ld H=%ld E=%ld token_dtype=%ld need_schedule=%ld Y=%ld\n",
            argA, argM, argBS, argK, argH, argE, argTD, argNS, Y);

  // 6. 释放aclTensor与aclIntArray
  aclDestroyTensor(scheduleContextRef);
  aclDestroyTensor(yRef);
  aclDestroyTensor(groupListRef);
  aclDestroyTensor(sessionIdsRef);
  aclDestroyTensor(microBatchIdsRef);
  aclDestroyTensor(tokenIdsRef);
  aclDestroyTensor(expertOffsetsRef);
  aclDestroyTensor(dynamicScaleRef);
  aclDestroyTensor(actualTokenNumRef);
  aclDestroyIntArray(maxOutShapeArray);

  // 7. 释放device资源
  aclrtFree(scheduleContextDeviceAddr);
  aclrtFree(yDeviceAddr);
  aclrtFree(groupListDeviceAddr);
  aclrtFree(sessionIdsAddr);
  aclrtFree(microBatchIdsAddr);
  aclrtFree(tokenIdsAddr);
  aclrtFree(expertOffsetsAddr);
  aclrtFree(dynamicScaleAddr);
  aclrtFree(actualTokenNumAddr);
  aclrtFree(tokenInfoBuf);
  aclrtFree(tokenDataBuf);
  if (workspaceSize > 0) {
    aclrtFree(workspaceAddr);
  }

  Finalize(deviceId, stream);
  return 0;
}
