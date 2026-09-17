# npu-vf-testkits

默认验收使用 **Python → torch.ops 扩展 → aclnnLSTM → l0op → packaged kernel**。
默认桥接只描述原始输入、分配输出并执行公共 API；不在胶水中 padding、widen、融合 bias、
循环调用单层或处理空输出。公开入口不支持的输入必须报错，不能换 backend 报 PASS。
这覆盖 ACLNN 以下调用链，但不覆盖上游 op-plugin 的 PyTorch dispatch。

| CMake `NPU_VF_FORWARD_BACKEND` | 用途 | 覆盖范围 |
| --- | --- | --- |
| `aclnn`（默认） | 主验收 | 公共 ACLNN 参数/多层分派及以下框架、kernel |
| `l0op` | 定位测试 | testkit 做 VF 整理；生产 L0、infer、tiling、kernel |
| `raw_diagnostic` | 数值 probe | testkit 整理、手工 tiling、`<<<>>>` 下发 |

扩展 `_C.forward_backend` 暴露编译时路径；runner 必须核对它，评分不得混用不同路径。
500 条用例、严格输入指纹/评分与 CPU 自测位于 `tests/forward500/`。
默认路径当前仅支持 forward，拒绝 reachable autograd；`train=True` 不等于 backward。
raw 历史结果不能改名为 ACLNN 验收结果。

`torch.ops.npu_vf_testkits.lstm` 是三种显式构建路径共用的测试入口，
输入/输出签名对齐 aten 的非 packed `lstm.input`，便于逐槽比较 `y / h_n / c_n`。
目录为 `rnn/single_layer_lstm/tests/st/npu-vf-testkits/`，Python 包名保持
`npu_vf_testkits`；`csrc/` 存放 C++ 源码。

| 测试腿 | 执行入口 | dtype |
| --- | --- | --- |
| NPU 被测 | 默认本次候选 ACLNN 库及 OPP | 用例声明的 FP32 / FP16 / BF16；拒绝也如实报告 |
| CPU golden | `torch._VF.lstm`，CPU | 输入先按用例 dtype 量化，再转换到 FP64 计算 |
| GPU reference | `torch._VF.lstm`，CUDA 默认分派 | 与用例相同 dtype |

当前 GPU 基准链选定官方 PyTorch `2.12.1+cu132`。允许 cuDNN 和 matmul TF32，
关闭 autocast，保留并记录默认中间计算/归约设置；以 profiler 记录实际后端，
不强制每个用例都走 cuDNN，也不在失败后静默切换实现。三腿必须核对输入指纹和属性后才评分。

```text
lstm(Tensor input, Tensor[] hx, Tensor[] params, bool has_biases, int num_layers,
     float dropout, bool train, bool bidirectional, bool batch_first)
     -> (Tensor, Tensor, Tensor)
```

## 直接 kernel 与公共调用链的边界

仅显式诊断构建自己完成参数融合、补齐、逐层组合、输出裁剪，直接或经 L0 调用 kernel。
它们用于隔离数值问题；**不是公共 ACLNN API 的端到端测试**。
`train=True` 保留 forward 的训练模式语义，不等于执行了 backward。

`l0op::SingleLayerLstm` 可以由 C++ host 调用：仓库
`rnn/dynamic_rnn/op_api/aclnn_lstm.cpp` 就在逐层处理时调用它。
但该 l0op 入口通过 `ADD_TO_LAUNCHER_LIST_AICORE` 向 executor 添加算子节点，
仍依赖 OpType/OpDef、推导、框架 tiling、已安装 binary 和 executor 执行流程；
它不是本目录的 `<<<>>>` raw launcher，也不是独立公开的 ACLNN 两阶段接口。

当前本地 op-plugin `master` 的 `66a1b1bdf0238312a6dbb66505c3175d9458cadb` 中，
`LSTMKernelNpuOpApi.cpp` 的 `ShouldFallbackToAclOp` 仍有 `params.size()!=4` 检查，
但 **Ascend950 非 packed `lstm.input` 已绕过该 helper**，通过 `_lstm_npu` 调用
`aclnnLSTM`。这一改动来自 `139f3ad9a66b343a1086e221fa2e4e3019f35a39`；
其他 SoC 和 packed `lstm.data` 不适用此例外。因此不能再以这个检查断言多层无法到达本算子。
这是源码路由结论，不证明当前已安装 `torch_npu` 含有同一修改。

公共 `aclnnLSTM` 仍有自己的 dtype、形状和输出契约。本候选的 Ascend950 非 packed
路径由 `rnn/dynamic_rnn/op_api/lstm_ascend950.h` 在生产 executor 内完成输入拓宽、
门权重补齐、分别拓宽后相加的 bias、多层组合和输出裁剪，支持 FP32/FP16/BF16。
`SingleLayerLstmSupports` 检查的是整理后的物理张量：FP32 `x`、正尺寸、I/H 对齐到 8、
单方向及预算可行。逻辑 I/H 单独传给 L0/tiling；层间使用 FP32 保存态。
B=0/H=0 由公共 API 返回空结果，I=0 仍执行递归计算。双向和非零 dropout 明确拒绝。
这些行为不在默认 testkit 胶水中实现，也不等于 stock CANN 已包含本候选修改。
**raw/l0op 诊断路径的通过率不能写成公共 API 的通过率。**

## 诊断路径的源码能力与限制（不是默认 ACLNN 的支持声明）

前向实现 FP32 / FP16 / BF16、单层/多层和两种 `batch_first` 布局。
逐层组合沿用前一层 FP32 保存态作为下一层输入；对外结果回到用例 dtype。
内部 bias 为 FP32，输入/保存态与权重的 dtype 不必相同；launcher 根据 `DTYPE_W`
选择实例，不能把所有内部张量都解释成调用者的 dtype。

默认补齐启用时，I 和 H 在所有 dtype 下都补到 8 的倍数；逻辑 I=0 使用一块零填充输入。
物理存储尺寸与原始逻辑 I/H 分别保留，避免补齐改变 overflow 修复路径的逻辑归约次序。
单层是一次逻辑层调用，多层则逐层组合；实际设备 launch 数以对应实现和 trace 为准。

源码已包含真实 autograd 节点、`SingleLayerLstmGrad` launcher，以及 FP32 / FP16 / BF16
三种梯度实例。反向 tiling 按实际 UB 预算搜索时间、batch、gate 和列分块，
不再是旧版 `H<=32`、`T*B<=63` 的固定窗口。存在源码能力不等于本轮验证了反向；
**当前验证范围仅为 500 条正向及相关单测，不包含 backward。**

本 testkit 明确拒绝未实现的组合，不静默 fallback：

- 不提供 packed `lstm.data` 或 `seq_length` 掩码入口。
- 不组合双向 LSTM；要求 `has_biases=True`、`dropout=0`。
- 超出当前 planner 预算或违反参数契约时直接报错。

## 源码与构建

```text
csrc/ops/lstm/
├── op_kernel/lstm_launch_{fp32,fp16,bf16}.cpp + lstm_launch.inc
├── op_kernel/lstm_grad_launch.cpp
├── op_host/lstm_tiling.{h,cpp}、lstm_grad_tiling.{h,cpp}
└── op_plugin/lstm_plugin.cpp、lstm_l0.{h,cpp}、lstm_aclnn.{h,cpp}
```

诊断 kernel 不拷贝：顶层 CMake 从本目录向上三级定位 `SLL_ROOT`，raw launcher 直接 include
`${SLL_ROOT}/op_kernel/arch35/single_layer_lstm.cpp`，每个 `DTYPE_W` 独立编译。
直接下发使用 runtime tiling 数据读取宏，与算子包生成的编译/注册路径不同。
host planner 复用算子预算/布局头，但仍是独立的 gert-free adapter；
不能据此声称生产 `gert::TilingContext` 路径也已经执行。

```sh
bash build.sh --soc=ascend950 --install
```

CMake 默认 `-DNPU_VF_FORWARD_BACKEND=aclnn`，诊断路径需显式选择。
默认运行必须设置 `NPU_VF_ACLNN_LIBRARY` 为本次源码构建的 ACLNN 库绝对路径，
并设置 `ASCEND_CUSTOM_OPP_PATH` 为本次 OPP vendor 目录。桥接用 `dladdr` 核对两个公共符号
来自选定库；验收还须核对 OPP host/device 文件的实际装载路径、哈希和调用 trace。
仅导入 extension 不等于通过计算测试；不得依赖 stock 库作为隐式替代。

需要匹配的 bisheng、CANN、torch 和 torch_npu 环境。构建及运行记录应保留源码提交、
生成库哈希、工具链和设备身份；更改 tiling struct 后必须一起重编 host 和 kernel。
编译机器与运行镜像还须满足 C++ 运行库 ABI 要求，不能仅凭编译成功判定可运行。

## 验证边界

环境、产物哈希和严格评分状态见 [本候选验证记录](tests/forward500/VALIDATION.md)。

本候选已经通过默认 ACLNN 链路在 Ascend950 执行全部 500 行并保存输出；六条原先在
设备调用前被主机内存准入拒绝的行，通过逐张量转移的低内存输入构造补测，输入指纹
与原始 CPU FP64/同 dtype CUDA 参考完全一致。原拒绝回执保留，不作为数值 FAIL。
精度结果以对应库哈希的严格三方评分为准；执行成功不等于精度 PASS。
CUDA 不支持的 H=0 行必须列为 NOT_SCORED，不能以 NPU/CPU 空张量契约检查替代三方 PASS。
相关 host UT 为 30/30，CPU harness 契约测试为 44/44；二者不是设备精度或性能测试。
本轮没有 backward、性能基准或上游 `torch._VF.lstm` NPU dispatch 的端到端验证。
