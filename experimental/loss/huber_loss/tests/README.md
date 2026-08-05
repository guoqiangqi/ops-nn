# HuberLoss 测试说明

本文件说明 HuberLoss 算子的精度用例、性能用例与完整复现步骤。所有数据均在
Atlas A2（910B3）+ CANN 9.0.0 社区版真机上实测。

## 一、环境准备

```bash
# 注意：set_env.sh 内部有 `export X=...:$X` 形式的追加，在 `set -u` 下会中断该行，
# 导致 CMAKE_PREFIX_PATH 未设置、cmake 找不到 tikicpulib。故 source 前后需切换 -u。
set +u
source "$HOME/Ascend/cann-9.0.0/set_env.sh"
set -u

ASC="$HOME/Ascend/cann-9.0.0"
VEND="$ASC/opp/vendors/custom_nn"
export LD_LIBRARY_PATH="$ASC/lib64:$VEND/op_api/lib:$LD_LIBRARY_PATH"

# 本环境（社区版）tikicpulib 在 $ASC/tools/...，而 set_env.sh 假定商用包布局
# $ASC/toolkit/tools/...，跑 opkernel UT 前需显式补入：
export CMAKE_PREFIX_PATH="$ASC/tools/tikicpulib/lib/cmake:$CMAKE_PREFIX_PATH"
```

## 二、编译与部署算子包

```bash
cd <ops-nn 仓根目录>
bash build.sh --pkg --experimental --soc=ascend910b --ops=huber_loss -j16
./build_out/cann-ops-nn-custom_linux-aarch64.run --quiet --install-for-all
```

`--experimental` 必须带（算子位于 `experimental/` 目录），否则报
`huber_loss is not exists, please check.`

部署后可校验部署副本与源码一致：

```bash
md5sum experimental/loss/huber_loss/op_kernel/huber_loss.h \
       "$VEND/op_impl/ai_core/tbe/custom_nn_impl/ascendc/huber_loss/huber_loss.h"
```

## 三、单元测试

```bash
# ophost UT：InferShape 3 + Tiling 12 + 独立 2 = 17 个用例
bash build.sh -u --ophost --experimental --ops=huber_loss -j16
# 期望：[  PASSED  ] 17 tests.

# opkernel UT：CPU 仿真（tikicpulib），3 dtype × 3 reduction × 多核/单核/边界 = 16 个用例
bash build.sh -u --opkernel --experimental --ops=huber_loss -j16
# 期望：[  PASSED  ] 16 tests.
```

opkernel UT 的 soc 参数必须取 tikicpulib 支持列表中的名字（本仓用 `ascend910B1`）。
CANN 的 `tools/tikicpulib/lib/cmake/tikicpulib-config.cmake` 仅为 `PRODUCT_TYPE_LIST_*`
中列出的 product_type 创建 `tikicpulib::<soc>` 这个 ALIAS，其中**不含小写 `ascend910b`**。

## 四、aclnn 示例

```bash
bash build.sh --run_example huber_loss eager cust --vendor_name=custom
```

aclnn 接口签名顺序为 `(input, target, delta, reduction, output)`，与框架生成的一致。

## 五、精度测试

### 5.1 用例集构成（共 97909 个）

| 类别 | 数量 | 说明 |
|---|---|---|
| 边界用例 | 909 | 显式数值 + golden。含 delta 切换点 ±eps、0/±0.0/±1、dtype max、min_normal、min_subnormal、空张量（mean→NaN / sum→0） |
| 随机泛化用例 | 97000 | 3 dtype × 3 reduction × 23 种 shape（1~65536）× 3 个 delta（0.25/1.0/10.0）× 2 个值域（[-1,1]、[-100,100]）；按规则注入 ±Inf、NaN、-0.0 |

生成器：`verify/gen_mass_cases.py`（产出 `verify/cases_100k/*.json`）
→ `verify/json_to_pack.py`（转二进制 pack，供 C++ 高速读取）。

shape 覆盖：1, 2, 3, 7, 8, 9, 63, 64, 65, 127, 128, 129, 255, 256, 257, 511, 512, 513,
1023, 1024, 1025, 2047, 2048, 65536 —— 含 32B/512B 对齐边界的 ±1、多核非整除、
每核 1 元素、单核与多核切换点。

### 5.2 golden 来源（关键）

**golden 由 PyTorch 官方实现直接生成**，不使用任何自行复刻的实现：

```bash
python3 verify/remote_src/gen_torch_golden.py \
        /tmp/opencode/cases_pack /tmp/hl/cases_pack_torch
```

该脚本对每个用例的 input/target 调用 `torch.nn.functional.huber_loss`，
按原 dtype 的 bit pattern 写回 golden 段（bf16 经 `view(torch.uint16)`）。
需设 `TORCH_DEVICE_BACKEND_AUTOLOAD=0` 以跳过 torch_npu 自动加载。

> 历史教训：早期由 numpy 自行复刻 golden，对 reduction 的量化时机理解有误，
> 实测与 PyTorch 在 97909 个用例中有 18000 个（18.4%）不一致。现已废弃该做法。

### 5.3 执行精度回归

```bash
g++ -std=c++17 -O2 -Wall -o precision_regression verify/remote_src/precision_regression.cpp \
    -I"$ASC/include" -I"$VEND/op_api/include" \
    -L"$ASC/lib64" -lascendcl -lnnopbase -L"$VEND/op_api/lib" -lcust_opapi \
    -Wl,-rpath,"$ASC/lib64" -Wl,-rpath,"$VEND/op_api/lib"

./precision_regression /tmp/hl/cases_pack_torch --quiet-groups
```

可选参数：`--min-n=N` / `--max-n=N`（按元素数过滤）、`--file=xxx.pack`（只跑单个分片）、
`--skip=N` / `--max=N`。

### 5.4 判定标准（两套，报告中均给出）

**判据一（任务书指定）**：AscendOpTest 默认阈值 + 与 CPU `aten::huber_loss` 对齐。
tolerance/errorRate 为 float32 1e-4、float16 1e-3、bfloat16 4e-3；
双 NaN 通过；±Inf 先替换为 dtype max 再比较；`|expect|>=1` 看相对误差、`<1` 看绝对误差；
`count(invalid) > size*errorRate` 才失败。**归约输出仅 1 个元素，errorRate 无法摊薄。**

**判据二（官方生态算子精度标准，`opbase` 仓 `experimental_standard.md`）**：
golden 取"更高精度的实现"（驱动内用 double 全程计算），
`MERE = avg(|actual-golden|/(|golden|+1e-7))`、`MARE = max(...)`，
通过条件 `MERE < Threshold` 且 `MARE < 10*Threshold`，
Threshold 为 float32 `2^-13`、float16 `2^-10`、bfloat16 `2^-7`。

驱动会同时输出两套结果，并单列两类采样点：
「真值低于该 dtype 最小正规数」（下溢，公式保护项主导）与「目标精度域溢出为 Inf」。

### 5.5 预期结果

```
total: pass=97909 fail=0 error=0
float32   tol=1e-04 | pass=32637 fail=0 worstRel=3.233e-07 worstAbs=1.192e-07
float16   tol=1e-03 | pass=32636 fail=0 worstRel=0.000e+00 worstAbs=0.000e+00
bfloat16  tol=4e-03 | pass=32636 fail=0 worstRel=0.000e+00 worstAbs=0.000e+00
VERDICT(official standard): PASS
```

float16 / bfloat16 与 PyTorch CPU **逐 bit 一致**。

## 六、性能测试

### 6.1 用例设计

主判定用例的**单个输入张量均为 256MB**（双输入 512MB），远超 L2，避免缓存导致带宽虚高：

| 编号 | dtype | reduction | 元素数 | 单张量 |
|---|---|---|---|---|
| P01 | float32 | none | 64M | 256MB |
| P02 | float16 | none | 128M | 256MB |
| P03 | bfloat16 | none | 128M | 256MB |
| P04 | float32 | mean / sum | 64M | 256MB |
| P05 | float16 | mean / sum | 128M | 256MB |
| P06 | bfloat16 | mean / sum | 128M | 256MB |

另设 L2 对照用例（float32 16M = 64MB、float16 16M = 32MB），用于证明主判定用例确已超出缓存
——对照用例的有效带宽会超过 HBM 实际上界，**不作判定**。

### 6.2 执行

```bash
g++ -std=c++17 -O2 -Wall -o perf_bench verify/remote_src/perf_bench.cpp \
    -I"$ASC/include" -I"$VEND/op_api/include" \
    -L"$ASC/lib64" -lascendcl -lnnopbase -L"$VEND/op_api/lib" -lcust_opapi \
    -Wl,-rpath,"$ASC/lib64" -Wl,-rpath,"$VEND/op_api/lib"

# host wall-clock：预热 10 轮 + 正式 100 轮取中位
./perf_bench --warmup=10 --iters=100 --csv

# NPU 侧 Task Duration 与流水计数器
"$ASC/tools/profiler/bin/msprof" \
    --application="./perf_bench --warmup=3 --iters=10 --no-control --no-d2d" \
    --output=./prof --aic-metrics=PipeUtilization --ai-core=on
python3 verify/remote_src/parse_msprof.py ./prof
```

### 6.3 bound 判定口径

算术强度约 `0.67 FLOP/Byte`，整体 memory bound；但 reduction 路径不写出大张量，
且 FP16/BF16 升 FP32 后需处理 2 倍元素数，实测为 compute bound。
任务书要求「达到 80% 的 compute bound 或者 memory bound」，故按每个用例的**主导瓶颈**判定：

```
memory 达成率  = aiv_mte2_time / Task Duration
compute 达成率 = aiv_vec_time  / Task Duration
有效带宽       = (读字节 + 写字节) / Task Duration
```

三项时间均取自 msprof 硬件计数器（`op_summary.csv`），同机同 kernel，
不依赖厂商标称带宽，也不拿被测算子自身当峰值。达成率 100% 的含义是
"该通路全程满载、另一侧被完全掩盖"，即对应 bound 的理论上界。

> 本环境 **Ascend-DMI 不可用**；`aclrtMemcpy` D2D 走 SDMA 通路实测仅 9.5 GB/s，
> 不能作为 AIV 访存通路的峰值基线，故采用上述通路活跃占比口径。
> `parse_msprof.py` 输出中的 `mte2Peak` 一列对 reduction 用例会算出 2300~2900 GB/s，
> 那是 MTE2 活跃期的瞬时口径，**不是 HBM 带宽**，勿用作基线。

### 6.4 预期结果

| 编号 | 主导瓶颈 | 达成率 | 判定 |
|---|---|---|---|
| P01 float32 none | memory | 98.8% | PASS |
| P02 float16 none | memory | 96.6% | PASS |
| P03 bfloat16 none | memory | 95.3% | PASS |
| P06 bfloat16 mean/sum | compute | 87.9% | PASS |
| P05 float16 mean/sum | compute | 86.3% | PASS |
| P04 float32 mean/sum | compute | 68.6% | 特别说明 |

同机 HBM 上界佐证：`none` 路径 768MB / 约 660us ≈ **1220 GB/s**，
三种 dtype 的 `none` 有效带宽落在 1205~1222 GB/s 窄带内且 MTE2 活跃占比 95~99%。

P04 未达 80% 的原因与优化方向见 `docs/cann-community-task-2026/self-test-report.md`
第四节"性能特别说明"。

## 七、专项诊断工具

以下工具用于定位问题，非常规回归流程，但可复现报告中的关键结论：

| 工具 | 用途 | 关键结论 |
|---|---|---|
| `verify/remote_src/diag_cases.cpp` | 单用例精确诊断（独立 buffer/executor + 输出哨兵 + 三方对比） | 复核 NaN 传播正确（`id=120857` 返回 `0x7FFF`） |
| `verify/remote_src/sequence_probe.cpp` | 执行序列敏感性（14 组场景，子进程 + 超时隔离） | 定位 workspace 系统区被覆盖导致的卡死；修复后 14/14 ok |
| `verify/remote_src/stall_probe.cpp` | dtype × reduction × N（到 1M）挂死边界矩阵 | 63/63 ok |
| `verify/remote_src/probe_torch_bf16_path.py` | 逐 bit 判定 PyTorch CPU 的 fp16/bf16 运算序列 | fp16 走全程 fp32；bf16 会把 `a-b` 量化回 bf16 |
| `verify/formula_ulp_audit.py` | `min` 重写式 vs PyTorch 原式的量化差异审计 | fp16/bf16 下逐 bit 相同；fp32 仅 delta=10 大值域有 1 bit 差异（相对误差 1.19e-07） |

用法示例：

```bash
./diag_cases /tmp/hl/cases_pack_torch 120857 104456      # 按用例 id 精确诊断
./sequence_probe 45                                      # 每个场景 45s 超时
./stall_probe 25
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python3 probe_torch_bf16_path.py
```
