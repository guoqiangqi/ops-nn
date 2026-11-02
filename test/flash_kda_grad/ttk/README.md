# flash_kda_grad × TTK

本目录通过 TTK（ops-test-kit）的 E2E 通路调用 FlashKDA 反向算子，提供接口适配、
CPU 参考实现、验收配置、CSV 资产和运行脚本。单元测试、metadata/调度测试及 CPU
参考实现自检统一放在 [`../ut/test_flash_kda_grad_ut.py`](../ut/test_flash_kda_grad_ut.py)。
在仓库根目录运行：

```bash
python -m pytest test/flash_kda_grad/ut/test_flash_kda_grad_ut.py
python -m pytest test/flash_kda_grad/ut/test_flash_kda_grad_ut.py --whitebox
```

需要只运行 CPU 测试时添加 `-m 'not npu and not ascendc_toolchain'`；仅检查 TTK
参考实现可添加 `-k test_ttk_reference`。仍需安装该测试模块依赖的 PyTorch 和
CANNBotDSL；本文件同时包含 NPU 与工具链测试，按原有 marker 筛选。

CPU whitebox 的前端与 lowering 校验共用一次编译，保留 8 个代表用例，覆盖
保存缓存/重算两种模式下的 masked、full、mixed、staged 路径，以及 beta 输入/
梯度的三种 dtype 配对和两种 gate dtype；不再逐一编译它们的全部交叉组合。
全部 72 个导出变体的参数及 ABI 仍由轻量测试枚举检查；完整 AOT 编译检查仍由
带 `ascendc_toolchain` 标记的测试承担。

原 `test/flash_kda_grad/test_flash_kda_grad.py` 的参考公式、缓存适配和精度检查
已迁入上述 UT 模块，原文件已删除。独立 CLI 入口也随之迁移，例如：

```bash
python test/flash_kda_grad/ut/test_flash_kda_grad_ut.py --profile --help
python test/flash_kda_grad/ut/test_flash_kda_grad_ut.py --compare-bin --help
```

TTK 的 `api.py`、`spec.py` 仍使用本目录 `flash_kda_grad_ttk/golden.py`，
不导入 UT 模块。测试日志、profile 结果和 bin 对比报告应写到代码仓库之外。

## 1. 文件与入口

```text
test/flash_kda_grad/ttk/
├── flash_kda_grad_ttk/
│   ├── api.py                      # npu(...)：NPU 算子 / CPU 参考分派
│   ├── golden.py                   # 前向缓存、逐 token golden、分阶段反向 peer
│   ├── spec.py                     # golden / peer 与 TTK 默认 cross_check L2
│   └── __init__.py                 # 导出 npu
├── cases/
│   ├── cases_bnsd.csv              # 默认 E2E 用例
│   ├── flash_kda_grad_stc.csv      # 130 条 STC，含 30 条新增重算专项
│   └── flash_kda_grad_exception.csv # 异常用例，单独维护
├── ttk.conf.yaml                   # XPU 服务地址
├── ttk.conf.yaml.example           # 配置示例
├── run_kda.sh                      # 运行、落盘和回放
├── run_ttk.sh                      # validate / list / l2
└── run_one.sh                      # 固定环境的 L2 快捷入口
```

被测入口为 `flash_kda_grad_ttk.npu`，接受 PyTorch 张量，因此使用 E2E 通路。
NPU 分支优先加载当前仓库 `samples/flash_kda_grad` 中的算子，再尝试已安装的
`ops.flash_kda_grad`。CPU 分支调用参考实现。

## 2. 输入、输出与缓存

[`api.py`](flash_kda_grad_ttk/api.py) 的输入顺序如下，BSND 布局交换 S/N 轴：

| 顺序 | 张量 | shape（BNSD） | dtype |
|---|---|---|---|
| 1–2 | `q`, `k` | `[B,Nq,S,128]` | BF16 |
| 3 | `v` | `[B,Nv,S,128]` | BF16 |
| 4 | `g` | `[B,Nv,S,128]` | BF16 |
| 5 | `beta` | `[B,Nv,S]` | BF16 |
| 6 | `A_log` | `[Nv]` | FP32 |
| 7 | `dt_bias` | `[Nv,128]` | FP32 |
| 8 | `initial_state` | `[B,Nv,128,128]` | FP32 |
| 9 | `do` | `[B,Nv,S,128]` | BF16 |
| 10 | `dht` | `[B,Nv,128,128]` | FP32 |

属性包括 `scale`、`gate_mode`（bounded/softplus）、`lower_bound`、
`allow_neg_eigval`、`layout`（BNSD/BSND）、`cache_source`（ref/fwd）及三个
`use_*_in_kernel` 开关。

输出顺序固定为 `dq, dk, dv, dh0, dg, dbeta, dA, dBias`。
其中 `dh0/dA/dBias` 为 FP32，其余梯度遵循对应输入的 dtype。

默认 `cache_source=ref`：适配器在 CPU 上构造前向缓存，上传到 NPU，再生成 AICPU
metadata 并调用反向算子。peer 使用相同的缓存构造规则与 BF16 舍入点。
`cache_source=fwd` 则调用真实前向算子生成缓存，用于检查前向与反向的完整链路；
此时结果也包含前向实现的影响。

通过 `disable_recompute` 属性逐用例选择模式：`False` 启用重算，`True` 消费已保存
的缓存。显式属性优先于环境变量；仅省略或传 `None` 时回退到导入适配器时读取的
`KDA_GRAD_RECOMPUTE`，未设置该环境变量时默认使用保存缓存。

STC 共 130 条，统一放在 `flash_kda_grad_stc.csv`，编号连续为 001–130，
沿用已有 TTK 格式；异常用例仍单独放在 `flash_kda_grad_exception.csv`。

- 原有 96 条的参数、数据范围和精度设置不变。
- `kdag_stc_022/065/066/067` 以边界用例替换原先 CPU autograd 开销过大的配置，
  保留编号，参数见下表。
- 新增 `kdag_stc_101` 至 `kdag_stc_130`，全部
  按重算模式设计。覆盖三种布局各 10 条、BF16/FP32 gate 和 beta 组合，以及
  63/64/65、127/128/129、1025 长度、空序列、变长、GVA、N=128、初始状态、
  可选 bias 和全部八种融合开关组合。按最新统一重算实现更新 `remark`，记录输入
  dtype、整块/尾块数量及尾块须走 staged 的约束；这些字段用于说明覆盖范围，
  不执行运行时调度断言。无尾块时仍由 metadata 选择调度，不固定设备核数。

| 编号 | 布局 | 长度及物理存储 | Nq / Nv | 模式 | 有效 token-head |
|---|---|---|---|---|---|
| 022 | TND | B=31，`[0,1,63,64,65]` 重复六组，再加 129；总 T=1287 | 1 / 2 | 保存缓存 | 2574 |
| 065 | BNSD | B=2，物理 S=64，有效长度 `[17,0]` | 127 / 127 | 保存缓存 | 2159 |
| 066 | BSND | B=1，物理 S=33，有效长度 `[31]` | 1 / 128 | 重算 | 3968 |
| 067 | TND | B=3，长度 `[511,512,513]`；总 T=1536 | 1 / 1 | 重算 | 1536 |

四条替换用例的输入已改变，必须重新生成 golden，不能复用这些编号对应的旧缓存。

新增和替换用例保持 `D=128`、`Chunk=64`、`1 <= Nq <= Nv <= 128`，且满足
`B*S <= 1M`（TND 按总 token 数计算）。为控制逐 token autograd 成本，每条新增
重算专项的 `有效 token 数 * Nv` 不超过 2860，四条替换用例不超过 3968；
不替代独立的大规模性能或容量测试。

重算用例通过 `attributes.disable_recompute=False` 直接控制 NPU 重算；
当前 `api.py:npu()` 已接入并透传该参数，无须另外设置环境变量。
CPU golden 和 peer 仍使用原有实现及 cross_check L2，不能用放宽门限来使新路径通过。

按第 4、5 节配置好环境和 XPU 服务后，可从 TTK 目录执行：

```bash
"$KDA_PY" -m ttk e2e \
  -i "$KDA_ASSETS/cases/flash_kda_grad_stc.csv" \
  --plugin "$KDA_ASSETS/flash_kda_grad_ttk/spec.py" \
  --config "$KDA_ASSETS/ttk.conf.yaml" \
  --devices "$KDA_DEVICES" --seed "$KDA_SEED" \
  --pc 1 --proc-no-reuse --proc-timeout 3000 \
  --warmup=false --run 1 --task-prof false -o "$KDA_OUT"
```

每条用例按 CSV 的 `disable_recompute` 属性选择保存缓存或重算，显式属性不会被
全局环境变量覆盖。不同模式的结果和 manual-data 缓存应可区分，避免混淆。
仅运行某一条时在命令末尾添加 `-t kdag_stc_022` 等用例名；不加筛选则运行全部 130 条。

### 重算异常契约

`flash_kda_grad_exception.csv` 单独维护 60 条异常目录，原 001–050 不变；
051–060 新增重算模式的初始状态类型、末维、序列数、头数、device 错误，以及
缺失 Aqk、Akk、q_rtsd、beta 激活缓存和错误 k_rstd dtype。全部显式设置
`disable_recompute=False`，预期在重算缓存分配和主计算前抛出 `ValueError`。
`initial_state=None` 是合法零初态；可重算的七项缓存可省略，均不作为异常。

普通 TTK E2E 不解释 `remark.mutation`，且 Aqk/Akk 等缓存由适配器内部构造。
异常目录的实际变异和预期异常断言由现有 CSV 契约测试执行，不能把普通 E2E 的
运行失败直接当成异常拦截成功。从算子仓库根目录运行 CPU 契约测试：

```bash
python -m pytest -q -s --whitebox -m 'not npu' \
  test/flash_kda_grad/ut/test_flash_kda_grad_ut.py \
  -k 'exception_csv_host_contract or exception_csv_special_contract'
```

在已选择目标 NPU 的进程中，改为筛选 `exception_csv_npu_contract` 可验证真实 NPU
Tensor 的 Host 拦截；测试设有分配/计算哨兵，非法输入进入重算分配或计算准备即失败。
这部分验证参数契约，不修改 golden、数值门限、SDK 或 TTK 框架。

## 3. Golden、peer 与判据

当前 [`spec.py`](flash_kda_grad_ttk/spec.py) 使用以下实现：

| 角色 | 实现 | 计算方式 |
|---|---|---|
| golden | `golden.token_golden_backward` | FP32 逐 token 递推并由 autograd 求导，不模拟 BF16 中间存储；返回时由 spec 转换输出 dtype |
| peer | `golden.bf16_peer` | BF16 前向缓存及矩阵乘操作数，按 chunk 公式显式反传 |
| 被测 | `flash_kda_grad_ttk.npu` | NPU 上调用实际反向算子，CPU 上调用分阶段参考实现 |

`golden.py` 中也保留了 `emulated_autograd_backward` 等参考接口，但它们不是
当前 spec 的 golden 入口。CPU 被测分支与 peer 共用分阶段反向实现，因此 CPU 运行
可用于检查接入链路，不能据此得出 NPU 精度结论。

所有输出统一采用 TTK 框架内置的 `cross_check L2`，仅声明标准名和级别：

```python
tolerance = {
    "bfloat16": {"standard": "cross_check", "level": "L2"},
    "float32": {"standard": "cross_check", "level": "L2"},
}
```

门限和小值域参数均由 TTK 的 L2 预设提供，项目不覆盖这些参数。
`run_kda.sh` 的默认运行、`l2` 和 `replay` 均使用同一配置；`run_ttk.sh`、
`run_one.sh` 也使用该配置，无其他验收档位或环境变量切换。

`cross_check` 比较被测实现和 peer 各自相对 golden 的误差，需关注
`mare_ratio`、`mere_ratio`、`rmse_ratio`。L2 使用比值门限 2.0 / 1.2 / 1.2。
运行时通过 `--plugin` 加载 `spec.py`，不传 `--compare` 覆盖其判据。

## 4. 环境准备

以下路径均需替换为运行机器上的实际路径。`KDA_ROOT` 是算子仓库，`TTK_REPO`
是包含 `ttk/` 包的 ops-test-kit 目录。Python 环境需安装 PyTorch、torch_npu、
CANNBotDSL、算子依赖及 TTK 依赖。

```bash
source /usr/local/Ascend/cann/set_env.sh
export KDA_ROOT=/path/to/cannbot-dsl
export KDA_ASSETS="$KDA_ROOT/test/flash_kda_grad/ttk"
export TTK_REPO=/path/to/ops-test-kit
export KDA_PY=/path/to/python3
export TTK_PY="$KDA_PY"
export PYTHONPATH="$KDA_ASSETS:${PYTHONPATH:-}"

# 结果与 manual data 放在代码仓库之外
export KDA_OUT=/tmp/flash_kda_grad_result.csv
export KDA_MANUAL_DATA=/tmp/flash_kda_grad_manual_data
export KDA_DEVICES=0
export KDA_SEED=20261027

cd "$TTK_REPO"
"$KDA_PY" -c 'import torch, torch_npu; print(torch.__version__, torch.npu.device_count())'
"$KDA_PY" -m ttk info
```

TTK worker 和 XPU server 都必须能导入 `flash_kda_grad_ttk`，因此两端都要设置
`PYTHONPATH`。脚本中的 Python、CANN 和仓库默认路径来自特定运行环境；换机器时
先覆盖环境变量，CANN 安装位置不同则使用下文手工命令。

## 5. 运行方法

### 常用脚本

沿用上一节的环境变量，从任意目录使用绝对路径调用：

```bash
bash "$KDA_ASSETS/run_kda.sh" validate       # CSV / API 签名校验
bash "$KDA_ASSETS/run_kda.sh" list           # 列出用例
bash "$KDA_ASSETS/run_kda.sh" run --devices "$KDA_DEVICES" --seed "$KDA_SEED"
KDA_CASE=bnsd_s130 bash "$KDA_ASSETS/run_kda.sh" run --devices "$KDA_DEVICES" --seed "$KDA_SEED"
bash "$KDA_ASSETS/run_kda.sh" exec --devices "$KDA_DEVICES"       # 执行，不比较 golden
bash "$KDA_ASSETS/run_kda.sh" l2 --devices "$KDA_DEVICES"         # TTK 默认 L2
bash "$KDA_ASSETS/run_kda.sh" dump --seed "$KDA_SEED"             # 输入 / golden 落盘
bash "$KDA_ASSETS/run_kda.sh" replay --devices "$KDA_DEVICES"     # 读取 manual data，按 L2 回放

bash "$KDA_ASSETS/run_ttk.sh" l2             # spec.py 的 L2 配置，自动启动 XPU
bash "$KDA_ASSETS/run_ttk.sh" l2 -t bnsd_s130
```

`run_kda.sh` 还支持 `xpu` 模式，可单独启动本机 CPU peer 服务。
常用变量及脚本差异：

| 变量 | 用途 |
|---|---|
| `KDA_CASES` | 替换 CSV，默认 `cases/cases_bnsd.csv` |
| `KDA_OUT` | 结果 CSV；建议显式指定仓库外路径 |
| `KDA_CASE` | `run_kda.sh` 的用例筛选，等价于 `-t` |
| `KDA_PC` / `KDA_RUN` | `run_kda.sh` 的每卡进程数 / 执行次数，均默认 1 |
| `KDA_PROF=true` | 为 `run_kda.sh` 开启 profiling，默认关闭 |
| `KDA_MANUAL_DATA` | `run_kda.sh` 的落盘 / 回放目录 |
| `KDA_XPU_PORT` | `run_kda.sh` 的本机 XPU 端口，默认 9090 |
| `KDA_PY` / `TTK_PY` | 分别指定 `run_kda.sh` / `run_ttk.sh` 的 Python |
| `KDA_DEVICES` / `KDA_SEED` | `run_ttk.sh`、`run_one.sh` 读取；`run_kda.sh` 用 `--devices` / `--seed` 传入 |
| `TTK_CONFIG` | `run_ttk.sh` 使用的 XPU 配置，默认本目录 `ttk.conf.yaml` |

`run_kda.sh` 的 cross_check 模式生成本机端口配置；远端 XPU 使用手工命令和自定义
配置。`run_ttk.sh` 的自动启动逻辑固定检查本机 9090 端口。
`run_one.sh` 保留为固定环境快捷入口，使用前需检查其中的路径和设备设置。

### 手工运行与 XPU 服务

以下命令沿用第 4 节环境，工作目录为 `$TTK_REPO`：

```bash
"$KDA_PY" -m ttk e2e -i "$KDA_ASSETS/cases/cases_bnsd.csv" --validate
"$KDA_PY" -m ttk list -i "$KDA_ASSETS/cases/cases_bnsd.csv"

# cross_check 需要 XPU；服务未启动时执行一次
setsid nohup "$KDA_PY" -m ttk.remote.server.xpu_server --port 9090 \
  > /tmp/flash_kda_grad_xpu.log 2>&1 < /dev/null &
pgrep -af xpu_server

# 确认服务日志显示就绪后运行，使用 spec.py 声明的 TTK 默认 L2
"$KDA_PY" -m ttk e2e -i "$KDA_ASSETS/cases/cases_bnsd.csv" \
  --plugin "$KDA_ASSETS/flash_kda_grad_ttk/spec.py" --config "$KDA_ASSETS/ttk.conf.yaml" \
  --devices "$KDA_DEVICES" --seed "$KDA_SEED" --pc 1 --proc-no-reuse \
  --proc-timeout 3000 --warmup=false --run 1 --task-prof false -o "$KDA_OUT"
```

远端 XPU 的 host/port 写入自定义配置，并让 `--config` 指向该文件；可参考
[`ttk.conf.yaml.example`](ttk.conf.yaml.example)。

## 6. 结果解读与排障

结果 CSV 使用 `-o` 或 `KDA_OUT` 指定。终端和精度明细中的八个输出位置依次为
`dq, dk, dv, dh0, dg, dbeta, dA, dBias`。常用字段：

[`spec.py`](flash_kda_grad_ttk/spec.py) 的 `pre_compare` 钩子会在终端和 `ttk.log`
打印八个梯度的数值表：首尾各 10 个元素、绝对差异最大的 10 个元素，以及最大有限
绝对误差和非有限值数量。`Index` 是展平后的元素下标，
`AbsDiff = abs(NpuOut - GoldenOut)`，`RateDiff = AbsDiff / abs(GoldenOut)`；golden
为零时，两者相等显示 0，否则显示 inf（NaN 保持显示 NaN）。空输出或形状不一致会
单独标注。表格仅供定位问题，不给逐元素误差另设 PASS/FAIL；最终结论仍由原生
`cross_check L2` 三方判据给出，golden、三方参考和阈值均不改变。
原生比较明细仍在 `ttk-compare.log`。设置 `KDA_COMPARE_DETAILS=0` 可关闭额外打印和扫描。

改 `api.py` 的签名时记得：**不要加 `from __future__ import annotations`**——TTK 的
`_annotation_to_type` 只认真实类型对象，字符串注解会全部退化成按参数名猜类型
（`beta` 会被猜成 `float`，`gate_mode` 会被猜成 `Tensor`）。

### TND 与有效序列长度

TTK adapter、golden 和 CPU peer 接受相同的可选 Tensor 参数，位于 `dht` 后：
`cu_seqlens=None, seqused=None`。原有十个 Tensor 的调用保持兼容。

- `layout="TND"`：传连续 int32 `[B+1]` 的 `cu_seqlens`，首项 0、末项 T，允许相邻项相等（空序列）；不传 `seqused`。
- `layout="BNSD"` / `"BSND"`：可传连续 int32 `[B]` 的 `seqused`，每项位于 `[0,S]`；省略表示全部使用 S 个 token。不传 `cu_seqlens`。
- NPU 路径的长度 Tensor 必须与 q 同设备。golden/peer 使用同一组长度数值；padding 区输入梯度为零。
- `initial_state` / `dht` 的 batch 维表示逻辑序列数 B，TND 的 B 不能由 q 的 token 维推断。

NPU 入口保持请求的实际 layout；参考缓存按有效长度生成，并映射到当前算子的 padded chunk 轴或 TND 预留 chunk 槽位。`cache_source="fwd"` 也将长度传给前向 metadata。
用 CSV 运行变长用例时，长度 Tensor 需要通过 TTK 自定义输入或已有输入文件提供精确值，不能将随机 int32 数据当作合法的前缀和。
