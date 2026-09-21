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

## 官方 API 默认 Tanh 基线验证结果（2026-09-17）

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

## 官方分段 Tanh 定向验证（2026-09-20）

唯一计算改动为显式选择 `TanhAlgo::SUBSECTION_COMPENSATION`，保持官方 FP32 regbase
计算、CPU FP64 Golden、GPU FP32 参考及 TTK `cross_check / L0` 判据。四个 release 配置编译通过。
使用 2026-09-17 全量运行中落盘的 11 条失败输入回放，84 个输入张量逐字节一致。

原 11 条失败中 6 条通过、5 条仍失败，执行和越界检查全部通过。
另测 30 条小 shape（非对齐、两种输出 dtype、两种门序、三种序列模式、NaN/Inf/padding），
精度、执行和越界检查全部通过；该批是独立造数的补充回归，不作为与旧全量的同输入 A/B。
CPU FP64 Golden 重算存在至多 2.3093e-14 的差异；以同一份旧 Golden 复核后，
77 个输出的新旧小值域超差数量均与 TTK 记录一致。
转为通过的是 `precision_boundary_15`、`precision_boundary_16`、`precision_boundary_18`、
`cache_boundary_06`、`special_1001` 和 `xlarge_20`。

| 仍失败用例 | 主要变化（小值域 NPU 超差数量） |
| --- | --- |
| `cache_boundary_07` | update 5→3，update_att 6→9；reset 转为通过 |
| `special_901` | y/output_h 仍为 6，GPU 为 2 |
| `precision_boundary_19` | y/output_h 仍为 32，GPU 为 15 |
| `xlarge_22` | update 仍为 7，update_att 112→140，reset 8→9 |
| `precision_boundary_12` | y/output_h 转为通过；new 超差数量为 4，hidden_new 5→10，仍失败 |

该改动对部分输出存在退化，不能将 6 条通过直接外推为全量仅剩 5 条失败。
此版本尚未重跑全量 390 条，也未完成性能对比。


## 同一 tiling 的 K=32 投影分段实验（2026-09-20）

在官方分段 Tanh 基础上，输入/循环投影均使用官方 Matmul 每 K=32 独立计算，
首段覆盖输出并加入 bias，后续段用 FP32 atomic add 归并。各 core 独占输出行，
每段 `End` 完成后再提交下一段。TilingKey、host 分支、workspace 和原 Sub + Fma 状态更新不变。
不新增 SIMT、自定义补偿或 FP64 kernel，CPU FP64/GPU FP32 和 TTK L0 判据不变。

原 11 条失败输入固定回放：9 PASS / 2 FAIL（小 shape 7/9，大 shape 2/2）。
84 个实际输入张量散列与旧 dump 一致，77 个输出以同一旧 Golden 复核小值域计数。
剩余 `special_901` 的 y/output_h 超差数为 NPU 6、GPU 2；`precision_boundary_19` 为 NPU 32、GPU 15。
对应 RMSE 比约 0.0002624 和 0.01263，整体误差改善不能替代小值域计数判据。
`xlarge_22` 的 update/update_att/reset 超差数从默认 Tanh 基线的 7/112/8 降为 0/1/0。

另测 30 条边界回归：29 PASS / 1 FAIL。`special_035` 的 hidden_new MARE 比 10.76137 > 10；
冻结该轮实际输入回放分段 Tanh 基线为 PASS，确认分段投影也会带来新增退化。
41 条用例执行、越界与 GPU 参考全部 PASS，精度合计 38 PASS / 3 FAIL；尚未验证全量 390 条。
该改动是待优化的精度候选，不能作为全量验收通过的实现。

已撤回的同输入小 shape 试验：加权和状态更新 3/9、K=128 分段 5/9、bias 后加 3/9。
K=32 叠加加权和可达 8/9，但边界回归 special_034 产生 NaN/Inf mismatch，故也撤回。
不为失败 shape 增加特判或新 tiling 路径。

### 性能抽测

同一设备、同一固定输入，TTK run=3，关闭 Golden，仅作性能抽测。基线为官方分段 Tanh。

| 用例 | 基线 us | K=32 us | 耗时比 |
| --- | --- | --- | --- |
| `dynamic_augru_cache_boundary_07_float32_h1537` | 6803.642 | 9207.588 | 1.353 |
| `dynamic_augru_precision_boundary_12_float16_t33_h512` | 2690.800 | 5152.908 | 1.915 |

仅两条小 shape 抽测，不代表全量或大 shape 性能。性能任务的精度状态不计入任何精度通过数。


## regbase 状态减法局部补偿（2026-09-20，上一阶段）

在上述 K=32 基线上，仅用官方 Add/Sub/Fma 对状态更新的减法应用 TwoDiff 残差补偿。
Compare/Select 保留补偿结果为 NaN 时的原表达式结果。复用已有 buffer，不增加 tiling 路径、
workspace、SIMT 或跨步高低位状态。四配置编译通过，CPU/GPU Golden 和 TTK L0 判据保持不变。

同输入结果：原失败小 shape 8/9、边界回归 30/30、原失败大 shape 2/2；合计 40/41 通过。
相对 K=32 基线，special_901 的 y/output_h 小值域超差数由 6 降为 3（GPU 2），
special_035 的 hidden_new MARE 比由 10.76137 降到 7.39424；均转为 PASS，没有新增失败用例。
precision_boundary_19 的 y/output_h 仍为 NPU 32 / GPU 15，小值域计数比 2.1333 > 2，尚未修复。
41 条执行、越界检查及 GPU 参考全部 PASS；当前版本尚未重跑全量 390 条。

30 条边界回归此次使用 K=32 运行落盘的实际输入，222 个输入散列一致，并以同一 Golden 复核小值计数。
首次回放有 13 条可选空输入字段格式错误而未执行，改为 None 后仅补跑这 13 条；
最终结果由原 17 条执行成功样本与补跑 13 条合并，配置错误不算精度失败。

### 局部补偿性能抽测

同一设备、固定输入、run=3；本组比较 K=32 基线和加入局部补偿后的版本，关闭 Golden。

| 用例 | K=32 基线 us | 局部补偿 us | 耗时比 |
| --- | --- | --- | --- |
| `dynamic_augru_cache_boundary_07_float32_h1537` | 9204.180 | 9211.887 | 1.001 |
| `dynamic_augru_precision_boundary_12_float16_t33_h512` | 5139.570 | 5169.714 | 1.006 |

两条抽测不代表全量或大 shape 性能。此处性能任务不计入精度通过数。


## 短段投影归并和近零 reset 重排（2026-09-20，当前版本）

为修复 precision_boundary_19，当前实现使用输入 K=16、隐藏 K=8 的官方 Matmul，
通过同一 regbase Kahan 函数归并，bias 在舍弃累加残差前加入。
reset 激活前值在 [-1,1] 时，候选门用 `(gx + gh/2) + (gh/2)*Tanh(s/2)`，
以官方分段 Tanh/Fma 保留 sigmoid 偏离 1/2 的小量；区间外及重排为 NaN 时保持原表达式。
保留上一阶段状态减法的局部 TwoDiff，不引入额外递推状态、SIMT、手写激活函数或新的 tiling 路径。
Host 新增两个对齐的 [B,3H] FP32 投影缓冲，输入投影在递推前分块复用它们；Host/Kernel 必须成套部署。

在相同冻结输入上，原失败小 shape 9/9、补充边界 30/30、原失败大 shape 2/2，合计 **41/41 PASS**。
41 条执行、越界及 GPU 参考状态均 PASS。四个 release 内核配置编译通过，26 项 host 单测通过。
CPU Torch FP64、GPU Torch FP32、TTK cross_check/L0 及全部阈值未改。

precision_boundary_19 的 y/output_h 小值域超差计数从 NPU 32 / GPU 15 降为 15 / 15。
其中 t=0,b=16,h=659 的误差由 2.51765e-8 降为约 2.16284e-10，低于 2^-30；
有效长度为 1 的该状态在 17 个输出时间步重复，修复它使 17 个超差计数一起消失，未改变 padding 行为。
其余 15 个点仍可超差，但小值计数与其他指标符合 L0，不宣称与 FP64 逐位一致。

当前验证为同输入定向回归 41 条，**尚未重跑本版本全量 390 条**，不得外推为全量通过。
编译安装包为 official_short_projections_v1；中间候选的同步异常或精度退化不属于本版本结果。

### 当前修复版本的性能抽测

同卡、同固定输入、run=3，关闭 Golden；对照前一版 K=32 + 状态 TwoDiff。

| 用例 | 前一版 us | 当前 us | 耗时比 |
| --- | --- | --- | --- |
| `dynamic_augru_cache_boundary_07_float32_h1537` | 9215.814 | 40904.498 | 4.439 |
| `dynamic_augru_precision_boundary_12_float16_t33_h512` | 5171.036 | 30099.961 | 5.821 |

这两条抽测显示精度改进有明显性能代价，主要来自更多 Matmul 调用、同步及归并读写。
不代表全量或大 shape 性能；性能任务不计入精度通过数，当前实现还需要后续性能优化。

### 2026-09-20 arch35 VV 同步清理回归

删除 27 处冗余 `PipeBarrier<PIPE_V>()`，保持全部计算、tiling 和跨流水 event。
Ascend 950 的 VV 同步由硬件保证；当前 toolkit 对该调用实现为空操作。
4 种 release 配置重编译通过，`.o` 与清理前逐字节相同，属于代码清理，不宣称性能收益。

固定输入验证：历史失败小 shape 9/9、边界回归 30/30、历史失败大 shape 2/2，
合计 41/41 PASS；287 项输出维持 cross_check/L0，执行、内存检查与 GPU 参考状态均 PASS。
306 个实际输入张量与基线一致，287 个 NPU 输出文件也逐字节一致。
本轮未重跑全量 390 条，也未重新测性能。

证据目录：`test-results/dynamic_augru_regbase_20260917_093505/`；
报告 `regbase_vv_sync_cleanup_report.md`，结果 `vv_cleanup_fixed41_result.csv`，
二进制审核 `vv_cleanup_binary_identity.json`。

### 2026-09-20 regbase 寄存器融合回归

将 Kahan 投影归并、候选激活前值和 TwoDiff 状态更新分别合并为官方 Reg API 计算段。
Host、workspace、tiling、Matmul 分块和跨流水 event 保持清理版行为。
四种 release 配置编译通过。固定小 shape 9/9、边界回归 30/30、大 shape 2/2，
合计 41/41 PASS；287 项输出维持 cross_check/L0，执行、内存检查、GPU 参考状态均 PASS。
306 个实际输入与基线一致，287 个 NPU 输出文件与基线逐字节一致。未重跑全量 390 条。

同卡同输入、run=3 的性能抽测（Golden 关闭，不计入精度验证）：

| 用例 | 清理版 us | 寄存器融合版 us | 耗时下降 |
| --- | ---: | ---: | ---: |
| `dynamic_augru_cache_boundary_07_float32_h1537` | 40878.326 | 37085.332 | 9.28% |
| `dynamic_augru_precision_boundary_12_float16_t33_h512` | 30104.641 | 25900.135 | 13.97% |

首次性能任务第一条发生 `rtSetDevice / ACL_ERROR_RT_DEV_SETUP_ERROR`，未进入 kernel；
保留失败记录，重试两条均 PASS。上述表格使用成功重试的完整对照，不能推广为全量性能收益。
证据目录同上：`regbase_register_fusion_report.md`、`register_fusion_fixed41_result.csv`、
`register_fusion_perf_comparison.json`；精度和性能任务均有独立日志。

### 寄存器融合版全量 390 条三方验证

`official_register_fusion_v1` 首轮完整执行 390 条，**389 PASS / 1 FAIL**，尚未全量过关。
小 shape 325/326、大 shape 64/64；全部 390 条执行、内存越界检查、GPU 参考状态 PASS。
2730 项输出维持 cross_check/L0（CPU FP64，GPU/NPU FP32），2729 项通过。
未修改阈值、计算或用例，未用重试替换首轮结果。

唯一失败：`dynamic_augru_gen_148_f32_none_rzh_b4_i33_h65`（T2/B4/I33/H65）。
仅 `new`（输出索引 5）的小值域超限点计数 NPU=3、GPU=1，比值 3 超过上限 2；
MARE/MERE/RMSE 比值分别约 0.308227/0.003073/0.000191，均通过。
用失败 dump 的相同输入在融合前 `official_vv_cleanup_v1` 复验，同样失败，
5 个实际输入哈希相同、7 个 NPU 输出逐字节一致；该失败不是此次寄存器融合引入。

证据目录同上：`regbase_register_fusion_full390_report.md`、
`register_fusion_full390_v1_result.csv`、`register_fusion_full390_v1_summary.json`。
固定失败输入复现用例：`cases/register_full390_failures_replay.csv`。

### 2026-09-21 精度修复冻结基线

在现有 regbase 路径内，输入维度不超过 64 时改用 K=8 输入投影分块，保留 Kahan 归并；
短输入候选计算使用官方 Tanh 恒等式和寄存器融合乘加，其他输入保持原中心化候选公式。
没有新增 SIMT 或 TilingKey。CPU Golden 保持 FP64，GPU/NPU 计算保持 FP32，阈值未放宽。

`candidate_splitcenter2_full390_v1` 完整执行 390 条，390 PASS、0 FAIL、0 SKIP；
精度及内存检查均 390/390 PASS，2730 项输出全部通过 cross_check/L0。
原失败用例 `dynamic_augru_gen_148_f32_none_rzh_b4_i33_h65` 已通过。

性能单独测试，关闭 Golden 比较；精度结论来自上述独立精度任务。
同卡、单进程、run=10、warmup=true、task-prof=true，修复前寄存器融合版与当前版
各完成 390 条 NPU 性能采集，当前版另完成 390 条 GPU xpu-perf 采集。
当前 NPU/基线 NPU 耗时比几何平均为 1.04593，中位数为 1.00401；
106 条耗时增加超过 5%，4 条减少超过 5%。输入维度不超过 64 的 218 条用例
耗时比几何平均增加 8.590%；其余 172 条减少 0.263%。本次仅记录结果，未做性能优化。
当前 NPU/GPU 耗时比几何平均为 1.35691，剔除 50 条 xlarge 后为 0.99945；
这些是该用例集的设备耗时比较，不代表端到端或所有 shape 的性能。

证据目录：`test-results/dynamic_augru_regbase_20260917_093505/`。
精度结果：`candidate_splitcenter2_full390_v1_result.csv`；
性能结果：`perf_baseline_full390_20260921_result.csv`、
`perf_candidate_full390_20260921_result.csv`、`perf_comparison_20260921.csv`。
冻结 kernel 与 `install_candidate_standard_v1` 中已验证源码一致。
