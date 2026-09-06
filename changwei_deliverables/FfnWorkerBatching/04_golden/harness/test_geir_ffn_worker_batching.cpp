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
#include <fstream>
#include <string.h>
#include <stdint.h>
#include <vector>
#include <string>
#include <map>
#include "assert.h"
#include "graph.h"
#include "types.h"
#include "tensor.h"
#include "ge_error_codes.h"
#include "ge_api_types.h"
#include "ge_api.h"
#include "array_ops.h"
#include "ge_ir_build.h"

// 本环境的 CANN 无 experiment_ops.h(开发机版本才有);算子原型在自带的 proto 头里,
// 装包后位于 $CANN/opp/vendors/custom_transformer/op_proto/inc/。
#include "acl/acl.h"
#include "ffn_worker_batching_proto.h"
#include "nn_other.h"
// 原为相对路径 ../op_graph/,脱离算子仓 examples/ 目录后失效;改由 -I 提供
// (装包后在 $CANN/opp/vendors/custom_transformer/op_proto/inc/)。
#include "ffn_worker_batching_proto.h"

#define FAILED -1
#define SUCCESS 0

using namespace ge;
using std::map;
using std::string;
using std::vector;

#define ADD_INPUT(intputIndex, intputName, intputDtype, inputShape)                          \
    vector<int64_t> placeholder##intputIndex##_shape = inputShape;                           \
    auto placeholder##intputIndex = op::Data("placeholder" + intputIndex).set_attr_index(0); \
    TensorDesc placeholder##intputIndex##_desc =                                             \
        TensorDesc(ge::Shape(placeholder##intputIndex##_shape), FORMAT_ND, intputDtype);     \
    placeholder##intputIndex##_desc.SetPlacement(ge::kPlacementHost);                        \
    placeholder##intputIndex##_desc.SetFormat(FORMAT_ND);                                    \
    Tensor tensor_placeholder##intputIndex;                                                  \
    ret = GenScheduleContextData(placeholder##intputIndex##_shape,                                      \
        tensor_placeholder##intputIndex,                                                     \
        placeholder##intputIndex##_desc,                                                     \
        intputDtype,                                                                         \
        2);                                                                                  \
    if (ret != SUCCESS) {                                                                    \
        printf("%s - ERROR - [XIR]: Generate input data failed\n", GetTime().c_str());       \
        return FAILED;                                                                       \
    }                                                                                        \
    placeholder##intputIndex.update_input_desc_x(placeholder##intputIndex##_desc);           \
    input.push_back(tensor_placeholder##intputIndex);                                        \
    graph.AddOp(placeholder##intputIndex);                                                   \
    ffn_worker_batching_op.set_input_##intputName(placeholder##intputIndex);                       \
    inputs.push_back(placeholder##intputIndex);

#define ADD_OUTPUT(outputIndex, outputName, outputDtype, outputShape)                        \
    TensorDesc outputName##outputIndex##_desc =                                              \
        TensorDesc(ge::Shape(outputShape), FORMAT_ND, outputDtype);                          \
    ffn_worker_batching_op.update_output_desc_##outputName(outputName##outputIndex##_desc);

#define ADD_INPUT_ATTR(attrName, attrValue)                                                  \
    ffn_worker_batching_op.set_attr_##attrName(attrValue);

#define LOG_PRINT(message, ...)     \
  do {                              \
    printf(message, ##__VA_ARGS__); \
  } while (0)

// 场景/DFX 用例的参数入口:环境变量没设就用默认值(不设任何变量 = 原正向冒烟,行为不变)。
static int64_t EnvI(const char *key, int64_t dft)
{
    const char *v = getenv(key);
    return (v && *v) ? atoll(v) : dft;
}

// 构图与输入构造共用同一份参数,二者必须一致(否则 shape 与 ScheduleContext 对不上,GE 直接拒图)。
struct FfnCfg {
    int64_t A, M, BS, K, H, E, TD, NS, MASK;
    int64_t Y() const { return A * BS * K; }
    int64_t RowBytes() const { return (TD == 2) ? (H + 32) : (H * 2); }
};
static FfnCfg GetCfg()
{
    FfnCfg c{};
    c.A = EnvI("FFN_A", 16);
    c.M = EnvI("FFN_M", 1);
    c.BS = EnvI("FFN_BS", 8);
    c.K = EnvI("FFN_K", 9);
    c.H = EnvI("FFN_H", 4096);
    c.E = EnvI("FFN_E", 8);
    c.TD = EnvI("FFN_TD", 2);      // 0=fp16 1=bf16 2=int8(+尾部 32B fp32 scale)
    c.NS = EnvI("FFN_NS", 1);      // 0=NORM(TilingKey 100) 1=RECV(101)
    c.MASK = EnvI("FFN_MASK", 0);  // 前 N 个 token 的 expert_id 置无效大值(<0 全部)
    return c;
}
static DataType YDtype(int64_t td)
{
    return (td == 2) ? DT_INT8 : ((td == 1) ? DT_BF16 : DT_FLOAT16);
}
constexpr int32_t MASK_EXPERT_ID = 1000000;  // 内核 expertStart_,>= 即视为被 mask

string GetTime()
{
    time_t timep;
    time(&timep);
    char tmp[64];
    strftime(tmp, sizeof(tmp), "%Y-%m-%d %H:%M:%S,000", localtime(&timep));
    return tmp;
}

uint32_t GetDataTypeSize(DataType dt)
{
    uint32_t dilation = 1;
    uint32_t oneByte = 1;
    uint32_t twoByte = 2;
    uint32_t fourByte = 4;
    uint32_t eightByte = 8;

    if (dt == ge::DT_FLOAT) {
        dilation = fourByte;
    } else if (dt == ge::DT_FLOAT16) {
        dilation = twoByte;
    } else if (dt == ge::DT_BF16) {
        dilation = twoByte;
    } else if (dt == ge::DT_INT16) {
        dilation = twoByte;
    } else if (dt == ge::DT_UINT16) {
        dilation = twoByte;
    } else if (dt == ge::DT_INT32) {
        dilation = fourByte;
    } else if (dt == ge::DT_UINT32) {
        dilation = fourByte;
    } else if (dt == ge::DT_INT64) {
        dilation = eightByte;
    } else if (dt == ge::DT_UINT64) {
        dilation = eightByte;
    } else if (dt == ge::DT_INT8) {
        dilation = oneByte;
    }
    return dilation;
}

int32_t GenOnesData(
    vector<int64_t> shapes, Tensor &input_tensor, TensorDesc &input_tensor_desc, DataType data_type, int value)
{
    input_tensor_desc.SetRealDimCnt(shapes.size());
    size_t size = 1;
    for (uint32_t i = 0; i < shapes.size(); i++) {
        size *= shapes[i];
    }
    uint32_t data_len = size * GetDataTypeSize(data_type);
    int32_t *pData = new (std::nothrow) int32_t[data_len];
    for (uint32_t i = 0; i < size; ++i) {
        *(pData + i) = value;
    }
    input_tensor = Tensor(input_tensor_desc, reinterpret_cast<uint8_t *>(pData), data_len);
    return SUCCESS;
}


// ===== 真实 ScheduleContext 构造 =====
// 原 ADD_INPUT 用 GenOnesData 把 1024B 全填常量 2,内核解析出 curMicroBatchID=0x200000002
// 直接触发 DFX 断言。这里按 op_kernel 的实际契约构造:结构体内存的是**设备地址**(二级指针),
// 必须先 aclrtMalloc 出各缓冲、灌数据,再把地址回填进 1024B 结构体。
#pragma pack(push, 1)
struct FfnDataDesc { volatile int32_t flag; volatile int32_t layer_id; volatile int32_t expert_ids[0]; };
struct GeSchedCtx {
  struct { uint32_t session_num, micro_batch_num, micro_batch_size, selected_expert_num, expert_num,
                    attn_to_ffn_token_size, ffn_to_attn_token_size; int32_t schedule_mode; int8_t rsv0[96]; } common;
  struct { int32_t run_flag; int8_t rsv2[124]; } control;
  struct { uint64_t token_info_buf, token_info_buf_size, token_data_buf, token_data_buf_size; uint32_t micro_batch_id; int8_t rsv5[92]; } attention;
  struct { uint64_t token_info_buf, token_info_buf_size, token_data_buf, token_data_buf_size, polling_index;
           int8_t rsv3[88]; uint64_t layer_ids_buf, layer_ids_buf_size, session_ids_buf, session_ids_buf_size,
           micro_batch_ids_buf, micro_batch_ids_buf_size, expert_ids_buf, expert_ids_buf_size; uint32_t out_num; int8_t rsv4[60]; } ffn;
  int8_t rsv6[384];
};
#pragma pack(pop)
static_assert(sizeof(GeSchedCtx) == 1024, "ScheduleContext must be 1024 bytes");

static void *DevFill(const void *host, size_t bytes) {
  void *dev = nullptr;
  if (aclrtMalloc(&dev, bytes, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) return nullptr;
  if (aclrtMemcpy(dev, bytes, host, bytes, ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS) return nullptr;
  return dev;
}

int32_t GenScheduleContextData(
    vector<int64_t> shapes, Tensor &input_tensor, TensorDesc &input_tensor_desc, DataType data_type, int /*value*/)
{
  const FfnCfg cfg = GetCfg();                                    // 与构图共用同一份参数
  const int64_t A = cfg.A, M = cfg.M, BS = cfg.BS, K = cfg.K, H = cfg.H, E = cfg.E;
  const int64_t Y = cfg.Y();
  const int64_t rowBytes = cfg.RowBytes();     // int8:H+32(尾部承载 fp32 scale);fp16/bf16:H*2
  aclrtSetDevice(0);

  GeSchedCtx ctx{};
  ctx.common.session_num = A; ctx.common.micro_batch_num = M; ctx.common.micro_batch_size = BS;
  ctx.common.selected_expert_num = K; ctx.common.expert_num = E;
  // attn_to_ffn_token_size 是 token_data 的**行间距字节数**,必须等于实际行宽。
  // 原写死 512(与 H 无关)——内核会按错的行距取源行;先前只因 token_data 填的是常量 1、
  // 校验和对行内错位不敏感才没暴露。与 aclnn 驱动同口径按 rowBytes 设。
  ctx.common.attn_to_ffn_token_size = static_cast<uint32_t>(rowBytes);
  ctx.common.ffn_to_attn_token_size = 512;
  ctx.common.schedule_mode = 0; ctx.control.run_flag = 1; ctx.ffn.polling_index = 0;
  ctx.ffn.out_num = static_cast<uint32_t>(A);

  // token_info:逐 (session, micro_batch) 的 FfnDataDesc{flag, layer_id, expert_ids[BS*K]}(RECV 路径扫描用)
  const size_t perBlk = 2 + BS * K, tiCnt = A * M * perBlk;
  vector<int32_t> hTi(tiCnt, 0);
  for (int64_t s = 0; s < A; ++s) for (int64_t m = 0; m < M; ++m) {
    int32_t *b = hTi.data() + (s * M + m) * perBlk;
    b[0] = 1; b[1] = 0;
    for (int64_t i = 0; i < BS * K; ++i) {
      const int64_t flat = s * BS * K + i;
      const bool masked = (cfg.MASK < 0) || (flat < cfg.MASK);
      b[2 + i] = masked ? MASK_EXPERT_ID : static_cast<int32_t>(E ? (i % E) : 0);
    }
  }
  ctx.ffn.token_info_buf = reinterpret_cast<uint64_t>(DevFill(hTi.data(), tiCnt * sizeof(int32_t)));
  ctx.ffn.token_info_buf_size = tiCnt * sizeof(int32_t);

  // 逐**字节**确定性伪随机(与 aclnn 驱动同一 splitmix 公式,golden 侧按同一公式复现):
  // 原来填常量 1,行内怎么错位、gather 到哪一行,校验和都一样——等于测不出搬运缺陷。
  // token_data_buf 的布局是 [A, M, BS, K, HS](见 op_kernel/ffn_wb_gather_out_all.h:278),
  // 每 session 常驻 M 个 micro batch;按 Y=A*BS*K 分配会在 M>1 且 A>1 时被内核读越界。
  vector<int8_t> hTd(static_cast<size_t>(A) * M * BS * K * rowBytes);
  for (uint64_t i = 0; i < hTd.size(); ++i) {
    uint64_t x = i * 0x9E3779B97F4A7C15ull + 0xD1B54A32D192ED03ull;
    x ^= x >> 30; x *= 0xBF58476D1CE4E5B9ull; x ^= x >> 27;
    hTd[i] = (int8_t)(x >> 33);
  }
  ctx.ffn.token_data_buf = reinterpret_cast<uint64_t>(DevFill(hTd.data(), hTd.size()));
  ctx.ffn.token_data_buf_size = hTd.size();

  vector<int32_t> hEid(Y);
  for (int64_t i = 0; i < Y; ++i) {
    const bool masked = (cfg.MASK < 0) || (i < cfg.MASK);
    hEid[i] = masked ? MASK_EXPERT_ID : static_cast<int32_t>(E ? (i % E) : 0);
  }
  ctx.ffn.expert_ids_buf = reinterpret_cast<uint64_t>(DevFill(hEid.data(), Y * sizeof(int32_t)));
  ctx.ffn.expert_ids_buf_size = Y * sizeof(int32_t);

  // micro_batch_ids 填 i%M:各 session 落在不同 micro batch,token_data 的 M 维跨步才被测到。
  vector<int32_t> hSid(A), hMid(A);
  for (int64_t i = 0; i < A; ++i) {
    hSid[i] = static_cast<int32_t>(i);
    hMid[i] = static_cast<int32_t>(i % M);
  }
  ctx.ffn.session_ids_buf = reinterpret_cast<uint64_t>(DevFill(hSid.data(), A * sizeof(int32_t)));
  ctx.ffn.session_ids_buf_size = A * sizeof(int32_t);
  ctx.ffn.micro_batch_ids_buf = reinterpret_cast<uint64_t>(DevFill(hMid.data(), A * sizeof(int32_t)));
  ctx.ffn.micro_batch_ids_buf_size = A * sizeof(int32_t);

  if (!ctx.ffn.token_info_buf || !ctx.ffn.token_data_buf || !ctx.ffn.expert_ids_buf ||
      !ctx.ffn.session_ids_buf || !ctx.ffn.micro_batch_ids_buf) {
    printf("ERROR: aclrtMalloc/Memcpy for schedule_context buffers failed\n");
    return FAILED;
  }

  // 输入落盘,供 golden 离线对拍(文件名与 aclnn 驱动一致,两条腿共用同一个 python 加载器)。
  {
    struct { const char *name; const void *p; size_t n; } dumps[] = {
        {"in_token_info.bin", hTi.data(), hTi.size() * sizeof(int32_t)},
        {"in_token_data.bin", hTd.data(), hTd.size()},
        {"in_expert_ids.bin", hEid.data(), hEid.size() * sizeof(int32_t)},
        {"in_micro_batch_ids.bin", hMid.data(), hMid.size() * sizeof(int32_t)},
    };
    for (auto &d : dumps) {
      FILE *f = fopen(d.name, "wb");
      if (f) { fwrite(d.p, 1, d.n, f); fclose(f); }
    }
  }

  input_tensor_desc.SetRealDimCnt(shapes.size());
  uint8_t *pData = new (std::nothrow) uint8_t[1024];
  memcpy(pData, &ctx, sizeof(ctx));
  input_tensor = Tensor(input_tensor_desc, pData, 1024);
  return SUCCESS;
}

int32_t WriteDataToFile(string bin_file, uint64_t data_size, uint8_t *inputData)
{
    FILE *fp;
    fp = fopen(bin_file.c_str(), "w");
    fwrite(inputData, sizeof(uint8_t), data_size, fp);
    fclose(fp);
    return SUCCESS;
}

int CreateOppInGraph(DataType inDtype, std::vector<ge::Tensor> &input, std::vector<Operator> &inputs,
    std::vector<Operator> &outputs, Graph &graph)
{
    Status ret = SUCCESS;
    // 自定义代码：添加单算子定义到图中
    auto ffn_worker_batching_op = op::FfnWorkerBatching("ffn_worker_batching");

    // shape定义(全部由 FfnCfg 推导,与 GenScheduleContextData 用的是同一份参数)
    const FfnCfg cfg = GetCfg();
    const int64_t Y = cfg.Y();
    std::vector<int64_t> schedule_context_shape = {1024};

    std::vector<int64_t> y_shape = {Y, cfg.H};
    std::vector<int64_t> group_list_shape = {cfg.E, 2};
    std::vector<int64_t> session_ids_shape = {Y};
    std::vector<int64_t> micro_batch_ids_shape = {Y};
    std::vector<int64_t> token_ids_shape = {Y};
    std::vector<int64_t> expert_offsets_shape = {Y};
    std::vector<int64_t> dynamic_scale_shape = {Y};
    std::vector<int64_t> actual_token_num_shape = {1};
    
    // 添加输入（顺序严格匹配 proto.h）
    ADD_INPUT(1, schedule_context, inDtype, schedule_context_shape);
    
    // 添加输出（顺序严格匹配 proto.h）
    ADD_OUTPUT(1, y, YDtype(cfg.TD), y_shape);
    ADD_OUTPUT(2, group_list, DT_INT64, group_list_shape);
    ADD_OUTPUT(3, session_ids, DT_INT32, session_ids_shape);
    ADD_OUTPUT(4, micro_batch_ids, DT_INT32, micro_batch_ids_shape);
    ADD_OUTPUT(5, token_ids, DT_INT32, token_ids_shape);
    ADD_OUTPUT(6, expert_offsets, DT_INT32, expert_offsets_shape);
    ADD_OUTPUT(7, dynamic_scale, DT_FLOAT, dynamic_scale_shape);
    ADD_OUTPUT(8, actual_token_num, DT_INT64, actual_token_num_shape);

    std::vector<int64_t> max_out_shape_value = {cfg.A, cfg.BS, cfg.K, cfg.H};

    //添加属性
    // DFX 负向用例用环境变量改属性(FFN_DFX_E / FFN_DFX_TD),默认值即正向冒烟,不影响原用法。
    ADD_INPUT_ATTR(expert_num, cfg.E);
    ADD_INPUT_ATTR(max_out_shape, max_out_shape_value);
    // 原值 8 是把上一行 expert_num 的值抄下来了;token_dtype 只能取 0(fp16)/1(bf16)/2(int8),
    // tiling GetAttrsInfo 直接拒收。此处取 2,与上面声明的 y=DT_INT8、dynamic_scale 有效相一致。
    ADD_INPUT_ATTR(token_dtype, cfg.TD);
    ADD_INPUT_ATTR(need_schedule, cfg.NS);
    ADD_INPUT_ATTR(layer_num, 1);


    outputs.push_back(ffn_worker_batching_op);
    // 添加完毕
    return SUCCESS;
}

int main(int argc, char *argv[])
{
    const char *graph_name = "tc_ge_irrun_test";
    Graph graph(graph_name);
    std::vector<ge::Tensor> input;

    printf("%s - INFO - [XIR]: Start to initialize ge using ge global options\n", GetTime().c_str());
    std::map<AscendString, AscendString> global_options = {{"ge.exec.deviceId", "0"}, {"ge.graphRunMode", "1"}};
    Status ret = ge::GEInitialize(global_options);
    if (ret != SUCCESS) {
        printf("%s - INFO - [XIR]: Initialize ge using ge global options failed\n", GetTime().c_str());
        return FAILED;
    }
    printf("%s - INFO - [XIR]: Initialize ge using ge global options success\n", GetTime().c_str());

    std::vector<Operator> inputs{};
    std::vector<Operator> outputs{};

    std::cout << argv[1] << std::endl;
    char *endptr;

    DataType inDtype = DT_INT8;   // schedule_context 注册为 int8(见 vendor aic-ascend950-ops-info.json);原写 DT_INT32 致 GE 引擎选择失败
    std::cout << inDtype << std::endl;

    ret = CreateOppInGraph(inDtype, input, inputs, outputs, graph);
    if (ret != SUCCESS) {
        printf("%s - ERROR - [XIR]: Create ir session using build options failed\n", GetTime().c_str());
        return FAILED;
    }

    if (!inputs.empty() && !outputs.empty()) {
        graph.SetInputs(inputs).SetOutputs(outputs);
    }

    std::map<AscendString, AscendString> build_options = {

    };
    printf("%s - INFO - [XIR]: Start to create ir session using build options\n", GetTime().c_str());
    ge::Session *session = new Session(build_options);

    if (session == nullptr) {
        printf("%s - ERROR - [XIR]: Create ir session using build options failed\n", GetTime().c_str());
        return FAILED;
    }
    printf("%s - INFO - [XIR]: Create ir session using build options success\n", GetTime().c_str());
    printf("%s - INFO - [XIR]: Start to add compute graph to ir session\n", GetTime().c_str());

    std::map<AscendString, AscendString> graph_options = {
        // vendor 已带编好的 ascend950 binary(op_impl/ai_core/tbe/kernel/ascend950/
        // ffn_worker_batching_apt/*.o + .json)。默认 GE 会在图编译期 JIT 重编 TBE impl,
        // 本环境重编失败(Pre-compile op failed)。关掉 JIT 让它直接用 binary。
        {"ge.jit_compile", "0"},
    };
    uint32_t graph_id = 0;
    ret = session->AddGraph(graph_id, graph, graph_options);

    printf("%s - INFO - [XIR]: Session add ir compute graph to ir session success\n", GetTime().c_str());
    printf("%s - INFO - [XIR]: dump graph to txt\n", GetTime().c_str());
    std::string file_path = "./dump";
    aclgrphDumpGraph(graph, file_path.c_str(), file_path.length());
    printf("%s - INFO - [XIR]: Start to run ir compute graph\n", GetTime().c_str());
    std::vector<ge::Tensor> output;
    ret = session->RunGraph(graph_id, input, output);
    if (ret != SUCCESS) {
        printf("%s - INFO - [XIR]: Run graph failed\n", GetTime().c_str());
        delete session;
        GEFinalize();
        return FAILED;
    }
    printf("%s - INFO - [XIR]: Session run ir compute graph success\n", GetTime().c_str());

    int input_num = input.size();
    for (int i = 0; i < input_num; i++) {
        std::cout << "input " << i << " dtype :  " << input[i].GetTensorDesc().GetDataType() << std::endl;
        string input_file = "./tc_ge_irrun_test_0008_npu_input_" + std::to_string(i) + ".bin";
        uint8_t *input_data_i = input[i].GetData();
        int64_t input_shape = input[i].GetTensorDesc().GetShape().GetShapeSize();
        std::cout << "this is " << i << "th input, input shape size =" << input_shape << std::endl;
        uint32_t data_size = input_shape * GetDataTypeSize(input[i].GetTensorDesc().GetDataType());
        WriteDataToFile((const char *)input_file.c_str(), data_size, input_data_i);
    }

    int output_num = output.size();
    for (int i = 0; i < output_num; i++) {
        std::cout << "output " << i << " dtype :  " << output[i].GetTensorDesc().GetDataType() << std::endl;
        string output_file = "./tc_ge_irrun_test_0008_npu_output_" + std::to_string(i) + ".bin";
        uint8_t *output_data_i = output[i].GetData();
        int64_t output_shape = output[i].GetTensorDesc().GetShape().GetShapeSize();
        std::cout << "this is " << i << "th output, output shape size =" << output_shape << std::endl;
        uint32_t data_size = output_shape * GetDataTypeSize(output[i].GetTensorDesc().GetDataType());
        WriteDataToFile((const char *)output_file.c_str(), data_size, output_data_i);
        // 原实现把任意 dtype 的输出一律按 int32* 解读、并按**元素数**循环:
        // int8 输出会读越界 4 倍 → 段错误(实测退出码 139);且逐元素 printf 会刷出百万行日志。
        // 改为按真实 dtype 解读,只打前 8 个元素 + 校验和,全量数据已落 .bin 供离线对拍。
        auto dt = output[i].GetTensorDesc().GetDataType();
        const int64_t kShow = output_shape < 8 ? output_shape : 8;
        int64_t checksum = 0;
        printf("  first %ld:", kShow);
        for (int64_t j = 0; j < output_shape; j++) {
            int64_t v = 0;
            switch (dt) {
                case DT_INT8:   v = ((int8_t *)output_data_i)[j]; break;
                case DT_INT32:  v = ((int32_t *)output_data_i)[j]; break;
                case DT_INT64:  v = ((int64_t *)output_data_i)[j]; break;
                case DT_FLOAT:  v = (int64_t)((float *)output_data_i)[j]; break;
                default:        v = ((int8_t *)output_data_i)[j]; break;
            }
            checksum += v;
            if (j < kShow) printf(" %ld", v);
        }
        printf("  | checksum=%ld  (full dump -> %s)\n", checksum, output_file.c_str());
    }

    ge::AscendString error_msg = ge::GEGetErrorMsgV2();
    std::string error_str(error_msg.GetString());
    std::cout << "Error message: " << error_str << std::endl;
    ge::AscendString warning_msg = ge::GEGetWarningMsgV2();
    std::string warning_str(warning_msg.GetString());
    std::cout << "Warning message: " << warning_str << std::endl;
    printf("%s - INFO - [XIR]: Start to finalize ir graph session\n", GetTime().c_str());
    ret = ge::GEFinalize();
    if (ret != SUCCESS) {
        printf("%s - INFO - [XIR]: Finalize ir graph session failed\n", GetTime().c_str());
        return FAILED;
    }
    printf("%s - INFO - [XIR]: Finalize ir graph session success\n", GetTime().c_str());
    return SUCCESS;
}