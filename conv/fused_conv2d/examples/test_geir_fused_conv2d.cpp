/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_geir_fused_conv2d.cpp
 * \brief 本地把 FusedConv2d 编成**离线 .om** —— 图模式。
 *
 * ## 为什么需要这条路
 *
 * `atc --singleop` 的 json **表达不了实例数 > 1 的 DYNAMIC 输入**。这一条是在本算子
 * 上实测的（不是推断）：
 *   - 7 个 desc / 1 个 filter 的用例一路穿过 FE 进到 tiling，被 tiling 里
 *     「实例数必须正好 2」那条校验挡下，报「实际 1」—— 也就是
 *     GetIrInputInstanceInfo(IR_FILTERS)->GetInstanceNum() 返回 1；
 *   - 不给缺席可选输入留 RESERVED 占位的用例，位置映射恰好按「filters 只占一个槽」
 *     错位：bias2 的 int32 落到了 dequant_scale2 上。
 * `dynamic_input` 这个 json 键确实存在、也确实被 parser 读（传布尔值会报
 * `E10032 ... type must be string, but is boolean`），但它**不声明实例数**。
 *
 * 而 aclnn 那条路在本项目里结构性不可用：它是运行时 API，要求**执行机**上有
 * libnnopbase.so 和装好的算子包，而板子只有嵌入式 MC62、没有 CANN toolkit。
 *
 * 所以只剩图模式：**在本地**建图、给 filters 建 2 个实例、编成自包含的 .om，
 * 再把 .om 拷到板上执行。这保住了整套 harness 的不变量 —— 编译在本地，执行在远端。
 *
 * ## 这条路在仓里没有先例，注意边界
 *
 * 仓里 347 个 test_geir_*.cpp **没有一个产出 .om** —— 全部走
 * `ge::Session::AddGraph` + `RunGraph`，是在本机真实 NPU 上**在线(JIT)执行**。
 * 所以本文件是两段拼接：
 *   - 建图那半段（Data 节点、create_dynamic_input_*、属性）照
 *     conv/conv2d/examples/arch35/test_geir_conv2d.cpp 和
 *     norm/multi_add_rms_norm_dynamic_quant/examples/arch35/test_geir_*.cpp:90-96 抄；
 *   - 离线编译那半段（aclgrphBuildInitialize/BuildModel/SaveModel）仓里零先例，
 *     签名取自 toolkit 的 ge/ge_ir_build.h:68/94-96/110。
 *
 * **不要调 GEInitialize / Session** —— 离线和在线是互斥的两套入口。
 *
 * ## 跑法
 *
 *   source <CANN>/set_env.sh
 *   export ASCEND_CUSTOM_OPP_PATH=<装算子包的地方>/vendors/custom_nn
 *   bash build.sh --run_example fused_conv2d graph --example_name=fused_conv2d
 *
 * 文件**必须放在 examples/ 下，不能放 examples/arch35/**：build.sh:1620 的 glob 是
 * `examples/${pattern}*.cpp`，而 :1621 那条扫 `examples/arch35/` 的分支条件只认
 * ascend950/ascend350/ascend960dt/ascend960pr，**不含 mc62**。放错目录会得到一句
 * 含糊的 "doesn't have graph examples."（build.sh:1653），不是编译错误，很容易误判。
 */

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include "array_ops.h"  // op::Data
// **故意不包含 ge_error_codes.h。** 它自己就警告「已废弃，改用 graph/error_codes.h」，
// 而这个 TU 已经通过 ../op_graph/fused_conv2d_proto.h -> register/op_impl_registry.h
// -> exe_graph/runtime/... -> external/ge_common/api_error_codes.h 拉进了另一套
// 错误码头。两套都在静态初始化期往 ge::StatusFactory 注册，而 StatusFactory 是个
// 持有 map<uint32_t,string> 的单例 —— 进程退出时 free() 报 invalid pointer，
// gdb 栈底就是 ge::StatusFactory::~StatusFactory()。我们没用到这个头里的任何东西
// （graphStatus / GRAPH_SUCCESS 由 graph.h 带进来），所以直接不包含。
#include "ge_ir_build.h"
#include "graph.h"
#include "tensor.h"
#include "types.h"

#include "../op_graph/fused_conv2d_proto.h"

using namespace ge;

namespace {

// abort() 不会刷 stdout 缓冲，而这个工具正是以 abort 收场的 —— 所以每一步都要
// 立刻 fflush，否则日志会在崩溃点之前就断掉，看起来像是停在上一步。
#define STEP(fmt, ...)                       \
    do {                                     \
        printf("[geir] " fmt "\n", ##__VA_ARGS__); \
        fflush(stdout);                      \
    } while (0)

constexpr int kOk = 0;
constexpr int kFail = -1;

// ge_api_types.h:217 `const char_t *const SOC_VERSION = "ge.socVersion";`
//
// **必须放 aclgrphBuildInitialize 的 global_options。** 同文件 :748-749 把 SOC_VERSION
// 列在 global_options 集合里，注释写明 "for interface: aclgrphBuildInitialize"；而
// :689-740 的 ir_builder_suppported_options（"for interface: aclgrphBuildModel"）里
// **没有**它。放错地方的表现大概是 soc 没生效、按默认芯片编，而不是报错。
//
// 另外：仓里所有 test_geir 都是在线模式，靠 `ge.graphRunMode=1` 打开 device 0 之后
// 让 GE 自己探测芯片型号，**从没有人显式给过 soc 字符串**。离线编译没有 device 可
// 探测，所以这里必须显式给 —— 这也是本文件最可能失败的地方之一。
constexpr const char* kSocVersionKey = "ge.socVersion";
constexpr const char* kSocVersion = "MC62CM12AA";

// base_int8 那条用例的形状，和 harness 生成的 singleop.json 逐字一致，方便对比。
const std::vector<int64_t> kXShape = {1, 32, 288, 112};
const std::vector<int64_t> kFilter1Shape = {9, 4, 16, 32};   // conv1 的核，FRACTAL_Z 摊成 ND
const std::vector<int64_t> kFilter2Shape = {18, 6, 16, 32};  // conv2 的核
const std::vector<int64_t> kBias1Shape = {64};
const std::vector<int64_t> kBias2Shape = {96};
const std::vector<int64_t> kQuantScale1Shape = {64};
const std::vector<int64_t> kQuantScale2Shape = {96};
const std::vector<int64_t> kYShape = {1, 96, 144, 56};

TensorDesc MakeDesc(const std::vector<int64_t>& shape, DataType dtype)
{
    TensorDesc desc(ge::Shape(shape), FORMAT_ND, dtype);
    desc.SetFormat(FORMAT_ND);
    desc.SetOriginFormat(FORMAT_ND);
    return desc;
}

// 建一个 Data 节点当图的输入。
//
// **`set_attr_index(i)` 决定这个输入在 .om 里的序号。** 也就是说 .om 的输入顺序是
// 我们自己定的，和算子 IR 的端口序、和「GE 把动态输入追加到静态输入之后」那条
// 都无关 —— 那条讲的是 tiling 侧 compute node 的内部端口序，是另一个层面
// （见 multi_add_rms_norm_dynamic_quant_tiling_arch35.cpp:79 的实测注释）。
//
// 名字起成有意义的，板侧用 aclmdlGetInputIndexByName 按名字取，不硬编码顺序。
op::Data MakeData(const std::string& name, int index, const std::vector<int64_t>& shape, DataType dtype,
                  Graph& graph, std::vector<Operator>& graphInputs)
{
    auto data = op::Data(name.c_str());
    data.set_attr_index(index);
    TensorDesc desc = MakeDesc(shape, dtype);
    data.update_input_desc_x(desc);
    data.update_output_desc_y(desc);
    graph.AddOp(data);
    graphInputs.push_back(data);
    return data;
}

int BuildOfflineOm(const char* outPath)
{
    Graph graph("fused_conv2d_offline");
    std::vector<Operator> graphInputs;

    int idx = 0;
    auto x = MakeData("x", idx++, kXShape, DT_INT8, graph, graphInputs);
    auto filter1 = MakeData("filters_0", idx++, kFilter1Shape, DT_INT8, graph, graphInputs);
    auto filter2 = MakeData("filters_1", idx++, kFilter2Shape, DT_INT8, graph, graphInputs);
    auto bias1 = MakeData("bias1", idx++, kBias1Shape, DT_INT32, graph, graphInputs);
    auto bias2 = MakeData("bias2", idx++, kBias2Shape, DT_INT32, graph, graphInputs);
    auto quantScale1 = MakeData("quant_scale1", idx++, kQuantScale1Shape, DT_UINT64, graph, graphInputs);
    auto quantScale2 = MakeData("quant_scale2", idx++, kQuantScale2Shape, DT_UINT64, graph, graphInputs);

    auto op = op::FusedConv2d("fused_conv2d");

    op.set_input_x(x);
    op.update_input_desc_x(MakeDesc(kXShape, DT_INT8));

    // ---- 这就是整件事的目的：一个 DYNAMIC list，两个实例 ----
    // create_dynamic_input_filters(num) 先声明实例数，再 set_dynamic_input_filters(i, d)
    // 逐个接。两个方法都是 DYNAMIC_INPUT 宏自动生成的
    // （operator_reg.h 的 DYNAMIC_INPUT：create_dynamic_input_##x / set_dynamic_input_##x /
    //  update_dynamic_input_desc_##x）。
    //
    // 还有一个 create_dynamic_input_byindex_filters(num, index) 变体，能把动态输入放在
    // 指定的 IR 位置而不是追加到末尾。这里先用普通版 —— 仓里唯一的先例
    // （test_geir_multi_add_rms_norm_dynamic_quant.cpp:90）用的是普通版，而这条路本身
    // 零先例，不宜同时引入两个变数。如果端口序出问题，byindex 那个是第一备选。
    // **用 byindex 变体，显式把这个 list 放在 IR 序 1。** 普通的
    // create_dynamic_input_filters(num) 默认 isPushBack=true，是**追加**到输入表
    // 末尾（operator_reg.h 的 DYNAMIC_INPUT 宏：
    //   create_dynamic_input_##x(uint32_t num, bool isPushBack = true)）。
    // 那正是别人踩过的坑 ——
    // multi_add_rms_norm_dynamic_quant_tiling_arch35.cpp:79 记着「GE 的
    // create_dynamic_input_x1() 把动态输入追加到静态输入之后（实测端口序
    // x2,gamma,x1）」。我们的 filters 在 IR 里是序号 1，追加到末尾会让 node 的
    // 输入表和 IR 对不上，表现就是 infershape 里 GetDynamicInputShape(1,1)
    // 拿到的 desc 不是我们设的那个（实测 dimNum=1 而不是 4，而 Operator 上
    // 读回来是对的 [18,6,16,32]）。
    op.create_dynamic_input_byindex_filters(2, 1);
    op.set_dynamic_input_filters(0, filter1);
    op.set_dynamic_input_filters(1, filter2);
    op.update_dynamic_input_desc_filters(0, MakeDesc(kFilter1Shape, DT_INT8));
    op.update_dynamic_input_desc_filters(1, MakeDesc(kFilter2Shape, DT_INT8));

    op.set_input_bias1(bias1);
    op.update_input_desc_bias1(MakeDesc(kBias1Shape, DT_INT32));
    op.set_input_bias2(bias2);
    op.update_input_desc_bias2(MakeDesc(kBias2Shape, DT_INT32));

    // ---- dequant_scale2 **故意不设** ----
    // 缺席的 OPTIONAL 输入在图模式里就是「什么都不做」：不调 set_input_*，也不给空 desc。
    // 这不是推断，仓里有跳过**中间**某个 OPTIONAL 的先例：QuantBatchMatmulV4 的
    // bias 在 IR 序 2、x1_scale/x2_scale 在它后面，而
    // matmul/quant_batch_matmul_v4/examples/arch35/test_geir_*.cpp:215-218 整个跳过 bias、
    // 照常设置后面两个。底层机制也对得上 —— 我们装出来的
    // kernel/config/mc62/binary_info_config.json 里写着
    // "optionalInputMode": "gen_placeholder"，缺席的可选输入由框架生成占位符，
    // kernel 的参数槽位数不随缺席变化。
    //
    // 这条通路是「int8 进 / int8 出」：出口走 VREQ8 逐通道重量化，所以不传
    // dequant_scale2。传了反而会被 tiling 判成另一条通路。
    op.set_input_quant_scale1(quantScale1);
    op.update_input_desc_quant_scale1(MakeDesc(kQuantScale1Shape, DT_UINT64));
    op.set_input_quant_scale2(quantScale2);
    op.update_input_desc_quant_scale2(MakeDesc(kQuantScale2Shape, DT_UINT64));

    // 属性。ListInt 直接用花括号初始化列表，不用包 vector
    // （先例 test_geir_quant_conv2d.cpp:146-151）。值和 base_int8 的 singleop.json 一致。
    op.set_attr_fixed_shift1(42);
    op.set_attr_fixed_shift2(42);
    op.set_attr_relu1(true);
    op.set_attr_relu2(true);
    op.set_attr_kernel_size({3, 3});
    op.set_attr_strides({1, 2});
    op.set_attr_pads({1, 1, 1, 1});
    op.set_attr_a16w8_shift1(29);

    // 输出 desc 必须手动设全，dtype 不靠 infer。
    op.update_output_desc_y(MakeDesc(kYShape, DT_INT8));

    std::vector<Operator> graphOutputs{op};
    graph.SetInputs(graphInputs).SetOutputs(graphOutputs);

    STEP("graph built: %zu inputs (filters 建了 2 个实例), 1 output", graphInputs.size());

    // 把刚设进去的 desc 读回来 —— infershape 报 filters1 只有 1 维，先确认是
    // 「我没设上」还是「设上了但没传到 node」。get_dynamic_input_desc_filters(i)
    // 是 DYNAMIC_INPUT 宏生成的读取器（operator_reg.h）。
    for (uint32_t i = 0; i < 2U; ++i) {
        TensorDesc d = op.get_dynamic_input_desc_filters(i);
        ge::Shape s = d.GetShape();
        std::string dims;
        for (size_t k = 0; k < s.GetDimNum(); ++k) {
            dims += std::to_string(s.GetDim(k));
            if (k + 1 < s.GetDimNum()) dims += ",";
        }
        STEP("readback filters[%u]: dimNum=%zu dims=[%s] dtype=%d", i, s.GetDimNum(),
             dims.c_str(), static_cast<int>(d.GetDataType()));
    }
    {
        TensorDesc d = op.get_input_desc_x();
        STEP("readback x: dimNum=%zu dtype=%d", d.GetShape().GetDimNum(),
             static_cast<int>(d.GetDataType()));
    }

    // ---------------- 离线编译 ----------------
    STEP("building global options map ...");
    std::map<AscendString, AscendString> globalOptions = {
        {AscendString(kSocVersionKey), AscendString(kSocVersion)},
    };
    STEP("calling aclgrphBuildInitialize(soc=%s) ...", kSocVersion);
    if (aclgrphBuildInitialize(globalOptions) != GRAPH_SUCCESS) {
        printf("[geir] ERROR aclgrphBuildInitialize failed (soc=%s)\n", kSocVersion);
        return kFail;
    }

    STEP("aclgrphBuildInitialize OK");

    ModelBufferData model;
    std::map<AscendString, AscendString> buildOptions = {};
    STEP("calling aclgrphBuildModel ...");
    graphStatus ret = aclgrphBuildModel(graph, buildOptions, model);
    if (ret != GRAPH_SUCCESS) {
        printf("[geir] ERROR aclgrphBuildModel failed, ret=%u\n", static_cast<uint32_t>(ret));
        aclgrphBuildFinalize();
        return kFail;
    }
    STEP("aclgrphBuildModel OK, model length = %llu bytes",
         static_cast<unsigned long long>(model.length));

    // aclgrphSaveModel 会自动补 .om 后缀，所以这里给的是不带后缀的路径。
    if (aclgrphSaveModel(outPath, model) != GRAPH_SUCCESS) {
        printf("[geir] ERROR aclgrphSaveModel failed, path=%s\n", outPath);
        aclgrphBuildFinalize();
        return kFail;
    }
    STEP("saved %s.om", outPath);

    STEP("calling aclgrphBuildFinalize ...");
    aclgrphBuildFinalize();
    STEP("aclgrphBuildFinalize OK");
    return kOk;
}

}  // namespace

int main(int argc, char** argv)
{
    const char* outPath = (argc > 1) ? argv[1] : "fused_conv2d_dyn";
    STEP("soc=%s  out=%s.om", kSocVersion, outPath);
    if (BuildOfflineOm(outPath) != kOk) {
        STEP("FAILED");
        return 1;
    }
    STEP("SUCCESS — 下面如果还崩，那就是退出期的静态析构，和编译结果无关");
    return 0;
}
