# DynamicAUGRU 测试设计

## 目录结构

测试目录采用与 BatchMultiClassNonMaxSuppression 相同的组织方式：

```text
tests/
├── CMakeLists.txt
├── assets/
│   └── inputs.py
├── golden/
│   └── cpu_golden.py
└── ut/
    ├── CMakeLists.txt
    ├── op_host/
    │   ├── CMakeLists.txt
    │   ├── test_dynamic_augru_infershape.cpp
    │   └── test_dynamic_augru_tiling.cpp
    └── op_graph/
        ├── CMakeLists.txt
        └── test_dynamic_augru_graph_infer.cpp
```

`golden/cpu_golden.py` 集中实现 Torch FP64 CPU Golden、FP32 GPU 参考、TTK 精度配置、NumPy 输入输出接口及 CPU 自测，
作为 `DynamicAUGRUTestSpec` 插件入口。自测仅在直接运行该文件时执行。
`assets/inputs.py` 提供 `dynamic_augru_inputs` 输入定制函数。
Host UT 使用仓库的 GoogleTest 和 InferShapeContextFaker 调用生产推导函数，
通过 `OP_HOST_UT` / `UT_TEST_ALL` 接入构建；Operator 图推导测试已迁至 op_graph，
通过 `OP_GRAPH_UT` / `UT_TEST_ALL` 链接图插件，包含真实 proto 并校验七输出。

## Host 单元测试

| 场景 | 检查内容 |
| --- | --- |
| 静态非对齐输入 | 七输出均为 `[T,B,H]` |
| 可选输入缺省 | 无 bias、seq_length、init_h 时可推导 |
| 序列控制 | INT32 `[B]` 与 FP16 `[T,B,H]` mask |
| 动态维度 | `-1` 时间维与 `-2` 未知输入秩 |
| 非法输入 | x 秩、输入投影维度、隐藏门宽、attention batch 不匹配 |
| 非法可选输入 | bias 宽度、seq_length 秩/batch、mask 隐藏维、init_h 首维错误 |

在配置好的 CANN 开发环境中，从仓库根目录执行：

```bash
bash build.sh --ops=dynamic_augru --soc=ascend950 --ophost -u
```

## Golden 与输入定制

参考使用 Torch 的 matmul、sigmoid、tanh、where 和 Tensor shape/dtype 操作。
CPU golden 输入显式转换为 FP64，投影、激活和状态递推均使用 FP64；GPU/XPU 三方入口保持普通 FP32。
普通调用在七个输出写回处转换成公开 dtype，写回舍入不反馈。TTK Promote 模式接受框架提升后的输入，
CPU 中间计算及输出均保留 FP64；GPU/XPU 输出仍遵循公开 dtype。
当前 kernel 已删除 SIMT 及旧补偿路由，所有 Shape 使用 官方 Matmul 输入/循环投影及官方 Sigmoid、Tanh、Fma 等向量 API；详见详细设计第 10 节。
Torch 张量输入保留设备；CPU TTK 插件传入主机数组，计算后仅在出口调用 `.numpy()`。

本次检查 PyTorch 2.14.0+cpu 的 `torch._C._jit_get_all_schemas()` 没有 AUGRU schema。
`aten::gru.input/data` 不接受 attention 输入，仅返回两个输出，不能直接实现本接口的
attention 调制和七输出，因此采用 Torch 小算子组合。此结论限定该框架版本。

输出顺序为 `y`、`output_h`、`update`、`update_att`、`reset`、`new`、`hidden_new`。
状态 dtype 按 bias_input、bias_hidden、init_h、x 的顺序选择首个非缺省输入。
支持 `zrh` / `rzh` 门序、INT32 length 选择以及 FP16 mask 算术语义。

输入定制将 attention 限定到 `[0,1]`，将 FP16 mask 转为按 batch 区分长度的 0/1 mask。
命名为 `dynamic_augru_special_<编号>_nonfinite_<nan|posinf|neginf>_<输入>_<位置>_...`
的用例可注入非有限值；位置支持 first、middle、tail，以及 x/weight_att 的 padding。
修改同步写入原始输入，兼容读取返回值和读取原数组的测试入口。

FP16、FP32 均使用 TTK 内置 `cross_check` 的最宽松预设 **L0**：
NPU/GPU 最大相对误差比 ≤ 10，平均相对误差比 ≤ 2，RMSE 比 ≤ 2；
小值域使用 TTK 内置规则。已移除自定义 `compare`，避免覆盖内置判据。
L0 是三方预设中最宽松的一档，不保证比原来的固定 isclose 容差更宽松。
必须配置 XPU 服务，`third_party["torch"]` 在 XPU 上使用普通 FP32 计算，关闭 autocast 和 CUDA TF32。
缺少三方输出时由 TTK 报错，不回退到二方比较。此前 326 条 isclose 通过记录不代表 L0 已通过。

NaN 位置、Inf 位置与符号必须完全一致。INT32 length 的 padding 不应将未选中的
NaN/Inf 混入保留状态；FP16 mask 保持算术行为，不能假设 `0 * NaN` 为零。

## 设备回归

在可导入 TTK 的环境中，以外部用例文件执行，并将结果写入仓库外目录：

```bash
python -m ttk kernel \
  -i /path/to/dynamic_augru_cases.csv \
  --plugin /path/to/ops-nn-public/rnn/dynamic_augru/tests/golden/cpu_golden.py \
  -d false -b release --compare cross_check --provider torch \
  --config /path/to/ttk-xpu.conf.yaml \
  -o /tmp/dynamic_augru_results.csv \
  --dev 1 --device-whitelist 0 --pc 1 --run 1 --warmup false --task-prof false
```

设备回归应覆盖两种输出 dtype、两门序、三种序列模式、非对齐维度、非有限值，
以及精度路由、缓存容量、DMA 边界和大规模输入。非法属性必须核对 Host 拒绝原因，
不能把任意执行失败视为通过。CPU Golden 和 Host UT 不代表设备精度、内存或性能验收。

临时 CSV 生成器、历史执行日志、结果表、内存预算和候选包诊断工具不纳入本算子源码交付。

## CPU Golden 回归

安装 Torch、NumPy，并在算子目录执行：

```bash
python tests/golden/cpu_golden.py -v
```

覆盖手算七输出、两种状态 dtype、门序、attention、optional 输入、length/mask 的
NaN 差异、三方入口 Tensor 输出、大 Shape 和 NumPy 接口。
CPU 使用 FP64，GPU/XPU 使用普通 FP32；自测检查两条入口的中间计算 dtype，不能替代设备实跑。

## 当前官方 API 实现验证结果（2026-09-17）

Ascend 950、CANN 9.2.0 下完成 390 条三方比对，CPU Torch FP64、GPU Torch FP32，
使用 TTK `cross_check / L0`，未调整阈值。四个 release 内核配置编译成功。

| 范围 | 用例数 | 精度通过 | 精度失败 |
| --- | ---: | ---: | ---: |
| 小 shape | 326 | 317 | 9 |
| 大 shape | 64 | 62 | 2 |
| 合计 | 390 | 379 | 11 |

首轮另有 5 条因共享 GPU 显存不足而缺失第三方输出，使用原始输入单独回放后全部通过；
上表为回放后的有效结果。390 条执行和越界检查全部通过，2730 项输出指标均使用 L0。
执行通过不代表性能达标，当前实现尚未达到全量精度通过。

精度失败用例：

- `dynamic_augru_precision_boundary_12_float16_t33_h512`
- `dynamic_augru_precision_boundary_15_float32_t32_h513`
- `dynamic_augru_precision_boundary_16_float16_t16_h768`
- `dynamic_augru_precision_boundary_18_float16_t17_h768`
- `dynamic_augru_precision_boundary_19_float32_t17_h768`
- `dynamic_augru_cache_boundary_06_float16_h1537`
- `dynamic_augru_cache_boundary_07_float32_h1537`
- `dynamic_augru_special_901_nonfinite_posinf_init_h_tail_multicore`
- `dynamic_augru_special_1001_nonfinite_nan_init_h_middle_cached_float32`
- `dynamic_augru_xlarge_20_float16_mask_t63_b1100_i257_h511`
- `dynamic_augru_xlarge_22_float16_length_t64_b870_i512_h1024`

其中 `special_1001` 为 hidden_new 的最大相对误差比 13.9554 超过 L0 上限 10；
其余 10 条为小值域误差计数比超过上限 2。单项失败不表示所有指标均劣于 GPU。
不同轮次的小 shape 随机输入未必一致，不能仅凭失败数变化判断实现改善或退化。
