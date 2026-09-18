# npu-vf-testkits

默认验收使用 **Python → torch.ops 扩展 → aclnnLSTM → l0op → packaged kernel**。
默认桥接只描述原始输入、分配输出并执行公共 API；不在胶水中 padding、widen、融合 bias、
循环调用单层或处理空输出。公开入口不支持的输入必须报错，不能换 backend 报 PASS。
这覆盖 ACLNN 以下调用链，但不覆盖上游 op-plugin 的 PyTorch dispatch。

| CMake `NPU_VF_FORWARD_BACKEND` | 用途 | 覆盖范围 |
| --- | --- | --- |
| `aclnn`（默认） | 主验收 | 公共 ACLNN 参数/多层分派及以下框架、kernel |
| `l0op` | 定位测试 | 正向：testkit 做 VF 整理，进入生产 L0；反向仍为 raw 诊断入口 |
| `raw_diagnostic` | 数值 probe | testkit 整理、独立 tiling、`<<<>>>` 下发；不覆盖公共 API |

扩展 `_C.forward_backend` 暴露编译时路径；runner 必须核对它，评分不得混用不同路径。
500 条用例、严格输入指纹/评分与 CPU 自测位于 `tests/forward500/`。
默认路径的 autograd 保存真实 forward 返回的七项状态，并调用显式选择的
`aclnnLstmBackward`，不转到 raw。`train=True` 本身仍不等于执行 backward。
接通调用不代表所有 dtype/shape 已支持：公共 backward 的 FP16/BF16 契约问题
必须原样报告；不得在测试胶水内升精度或 padding 来掩盖它们。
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
B=0/H=0 的正向公共结果为空，I=0 仍执行递归计算。反向 B=0 将参数梯度写零，
H=0 将非空 dx 写零；I=0 仍计算隐藏状态及参数梯度。双向和非零 dropout 明确拒绝。
公共输入/输出保持 case dtype，默认训练桥接直接请求七项 FP32 保存状态，
由生产 ACLNN 处理内部 dtype 转换。CUDA 参考允许 PyTorch ATen 路径并记录实际选择。
这些行为不在默认 testkit 胶水中实现，也不等于 stock CANN 已包含本候选修改。
**raw/l0op 诊断路径的通过率不能写成公共 API 的通过率。**

## 源码与构建

```text
npu-vf-testkits/
├── npu_vf_testkits/                 Python VF-shaped 入口
├── csrc/
│   ├── extension.cpp               _C 初始化、编译 backend 标识
│   ├── bindings/                   默认 torch.ops 注册
│   ├── adapters/                   ATen ↔ ACLNN 描述/生命周期桥接
│   └── diagnostics/                显式选择才编译；不是主验收实现
│       ├── lstm_diagnostic.cpp     旧 VF 整理、逐层组合、autograd
│       ├── lstm_l0.{h,cpp}         诊断用 L0 host 桥
│       ├── tiling/                 独立 gert-free planner
│       └── direct_launch/          混合 host/device 的 bisheng TU
├── cmake/sources.cmake              三条路径的互斥源码清单
└── tests/                          接口契约、构建边界、forward500 评分
```

默认扩展只编译 `extension.cpp`、`bindings/lstm_aclnn_register.cpp` 和
`adapters/lstm_aclnn.cpp` 三个 host TU。它不编译本地 tiling、device 源码或
`<<<>>>` launcher；不注册上游 `aten::lstm`，也不是 op-plugin 的替代实现。
计算实现来自独立构建的候选 ACLNN/OPP，源码唯一来源仍是生产算子目录。

诊断代码的复用点、绕过的生产边界及 backward 限制见
[diagnostics/README.md](csrc/diagnostics/README.md)。
目录中不再使用 `op_kernel/op_host/op_plugin` 来命名测试胶水。

```sh
bash build.sh --soc=ascend950 --install
```

CMake 默认 `-DNPU_VF_FORWARD_BACKEND=aclnn`，诊断路径需显式选择。
默认运行必须设置 `NPU_VF_ACLNN_LIBRARY` 为本次源码构建的 ACLNN 库绝对路径，
并设置 `ASCEND_CUSTOM_OPP_PATH` 为本次 OPP vendor 目录。桥接用 `dladdr` 核对两个公共符号
来自选定库；验收还须核对 OPP host/device 文件的实际装载路径、哈希和调用 trace。
仅导入 extension 不等于通过计算测试；不得依赖 stock 库作为隐式替代。

反向另外要求 `NPU_VF_ACLNN_BACKWARD_LIBRARY` 为候选公共 backward DSO 的绝对路径，
OPP 搜索路径须显式包含同一候选的 Grad 配置及 binary。forward 和 backward 各自
通过 `dladdr` 核对实际符号来源；库缺失、prepare/execute 失败均报错，不 fallback。
保存平面按公共 API 顺序 i/j/f/o/h/c/tanhc 原样保留；不存在“随机填存档”的测试路径。
backward 的 rank-3 基础格式描述遵循 op-plugin 的 NCL metadata 约定，不改变存储字节。
未使用的 forward 输出其上游梯度置零；`train=False` 的可达反向及 double backward
明确拒绝。所有梯度 dtype 和 shape 仍由公共接口及实际返回值验证。

构建沿用 CANN/bisheng、torch 和 torch_npu 环境；默认三个 TU 按 host C++ 编译，
只有诊断 direct-launch TU 使用 `-xasc --npu-arch=...`。这次目录重构不更换编译器链。
构建及运行记录应保留源码提交、
生成库哈希、工具链和设备身份；更改 tiling struct 后必须一起重编 host 和 kernel。
编译机器与运行镜像还须满足 C++ 运行库 ABI 要求，不能仅凭编译成功判定可运行。

无需 CANN/NPU 的构建边界检查（另需本机 `cmake`）：

```sh
python -m unittest discover -s tests -p test_source_layout.py -v
```

该检查验证源码选择与隔离，不代表 extension 编译或 NPU 计算通过。

## 验证边界

本次目录重构的编译/导入与契约检查见 [testkit 重构验证](tests/TESTKIT_REFACTOR.md)。
以下 500 条记录属于重构前的指定库哈希，不自动转记为重构后扩展的设备计算结果。

环境、产物哈希和严格评分状态见 [本候选验证记录](tests/forward500/VALIDATION.md)。

本候选已经通过默认 ACLNN 链路在 Ascend950 执行全部 500 行并保存输出；六条原先在
设备调用前被主机内存准入拒绝的行，通过逐张量转移的低内存输入构造补测，输入指纹
与原始 CPU FP64/同 dtype CUDA 参考完全一致。原拒绝回执保留，不作为数值 FAIL。
精度结果以对应库哈希的严格三方评分为准；执行成功不等于精度 PASS。
历史候选的 H=0 行仍保留 NOT_SCORED，不能以旧空张量结果替代三方 PASS。
本次移植候选的 H=0 改为接受，由独立公共 API 正反向用例验收；旧拒绝回执保持历史身份。
相关 host UT 为 30/30，CPU harness 契约测试为 44/44；二者不是设备精度或性能测试。
上述历史 forward500 不包含 backward 或性能。新增公共接线 smoke 使用
`tests/aclnn_public_smoke.py`；它不是完整三方反向精度集，也不覆盖上游 PyTorch dispatch。

## MR 反向修复移植

本次集成基于 MR 分支 `feat/single-layer-lstm` 的 `6d14734c2`，移植 v2 的 mixed-dtype、
workspace 初始化与空形状修复。已有 v2 `499/500 + stress6 6/6` 不能算作集成候选结果。
正向 compensated reduction 保留 MR 实现；BF16 overflow prepass 保持删除。

`lstm_train` 必须通过 `grad_seed_dtype=` 或 `NPU_VF_TESTKITS_SEED_DTYPE` 指定行声明类型；
CPU FP64、同 dtype CUDA、NPU 都先将 CPU FP64 梯度种子量化到该类型，再转成各腿类型。
没有 autograd graph 时明确报错。独立三方反向评分入口见 `../ttk-helper/README.md`。
