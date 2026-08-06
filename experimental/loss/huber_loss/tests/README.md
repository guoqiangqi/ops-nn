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

```text
total: pass=97909 fail=0 error=0
float32   tol=1e-04 | pass=32637 fail=0 worstRel=3.233e-07 worstAbs=1.192e-07
float16   tol=1e-03 | pass=32636 fail=0 worstRel=0.000e+00 worstAbs=0.000e+00
bfloat16  tol=4e-03 | pass=32636 fail=0 worstRel=0.000e+00 worstAbs=0.000e+00
VERDICT(official standard): PASS
```

float16 / bfloat16 与 PyTorch CPU **逐 bit 一致**。

### 5.6 扩量泛化回归（950 万用例，可选）

固定用例集之外，可跑分批滚动的大规模泛化回归以降低"撞到未覆盖组合"的风险。
每批「生成（PyTorch golden）→ 回归 → 清理」，峰值存储恒定约 260MB：

```bash
bash verify/remote/45_massive_regression.sh 100 100000 2000   # 100 批 × 10 万
```

shape 池加入 4095 ~ 33000 的大 shape 以覆盖非首 tile 场景，非有限值注入位置在张量内随机。

> **磁盘注意**：脚本对失败批次会 `cp` 整份 pack 作证据（每份约 2.1G）。
> 长跑时务必限制保留数量，否则会撑爆磁盘（实测 93 个失败批次占用 189G，
> 导致 `Disk quota exceeded` 并使工程目录被清理）。

实测结果（golden 固定单线程 PyTorch，见下方说明）：

```text
run D  total =  6500000   pass =  6500000   fail = 0   error = 0
run E  total = 10000000   pass =  9999999   fail = 1   error = 0   耗时 3375s
-----------------------------------------------------------------
合计   total = 16500000   fail = 1          失败率 6.1e-8
```

该 1 例失败如实列出：`id=911866184 bfloat16 sum N=512 delta=0.25`，
`npu=72.5`、`torchGolden=72.0`、`worstRel=6.897e-03 > 阈值 4e-3`。

从真实失败 pack 的原始字节分析（`verify/remote_src/analyze_fail_from_pack.py`）：
对已量化的逐元素 loss 做 float64 精确求和得 **S = 72.25000762939453**，
bf16 相邻网格点 72.0 / 72.5（ulp=0.5）、中点 72.25，**S 超过中点 7.62939e-06**，
故正确 RNE 结果为 72.5：

| 累加方式 | 结果 | 量化到 bf16 |
|---|---|---|
| host fp32 顺序累加 | 72.25 | 72.0（正落中点，ties-to-even） |
| host fp32 pairwise | 72.25000762939453 | **72.5** |
| host float64 精确 | 72.25000762939453 | **72.5** |
| 本算子（NPU，3 次复跑一致） | — | **72.5** |
| PyTorch golden（单线程） | — | 72.0 |

即本算子与 float64 精确值一致、PyTorch golden 偏差 1 ulp。但判据是「与 CPU 结果对齐」，
故仍计为失败、不作豁免。不修改实现去通过它的理由（会偏离精确值、劣化官方精度标准余量、
PyTorch cascade 依赖线程数不可靠复现）见自测报告。

复现该分析：`bash verify/remote/87_analyze_real_fail.sh`

> **golden 生成必须固定 PyTorch 线程数（重要）**
>
> 实测发现 **PyTorch CPU 的 `sum`/`mean` 结果依赖 `torch.set_num_threads()`**：
> `at::parallel_for` 的 grain size 为 32768，元素数超过它才分块并行，
> 分块改变 cascade 求和的结合顺序进而改变舍入。
> 例（同一输入，只改线程数）：
>
> ```text
> bfloat16 sum n=33000 delta=1.0 seed=11: T1=0x4A05(2.17907e+06)  T2..T16=0x4A04(2.16269e+06)
> float32  sum n=33000 delta=10.0 seed=11: T1=0x4B9AF3A1          T2..T16=0x4B9AF3A2
> n=20000（未跨过 grain size）: 全部 dtype/reduction 零线程依赖
> ```
>
> 因此所有 golden 一律显式 `torch.set_num_threads(1)`：单线程是确定性参考语义、
> 无并行舍入误差、可复现。不固定线程数则 golden 随机器核数与负载而变，作判据不合格。
>
> ⚠️ 早期的 `gen_batch_cases.py`（单进程版）未设线程数，**其 golden 不可用于判定**，已废弃。

**风险量化（若未固定线程数）**：50 万用例、v3 均匀覆盖、**同一批数据**仅换 golden
的生成线程数（`bash verify/remote/88_thread_risk_quantify.sh`）：

| golden 生成方式 | 判定失败数 | 失败率 |
|---|---|---|
| 单线程 | **0** | 0 |
| 多线程（16 核） | 24（全为 `bfloat16 sum N=33000`） | 0.0048% |

golden 因线程数改变的 1884 个用例（0.377%）中，以 float64 精确和为裁判：
**单线程 golden 更准 1253 例（66.5%）**、多线程更准 631 例（33.5%）、无相等。
典型样例（bf16 在 10279 附近 ulp=64、网格点 10240/10304、中点 10272，精确值 10279.47）：

```text
id=914881823 bfloat16 sum N=33000 delta=1.0
  单线程 golden = 10304.0（正确）   多线程 golden = 10240.0（偏 1 ulp）   float64 = 10279.4662
```

**建议复现测试与验收时固定 `torch.set_num_threads(1)`**：既确定可复现，实测也以约 2:1
更接近精确值。

复现相关结论：

```bash
bash verify/remote/78_probe_torch_threads.sh   # PyTorch 归约的线程依赖实证（决定性实验）
bash verify/remote/77_multiseed_divergence.sh  # 多 seed 对照（三个生成器）
bash verify/remote/58_accum_accuracy.sh        # 用 fp32/fp16 输出量化累加机制精度
bash verify/remote/52_bf16_sum_path.sh         # PyTorch bf16 sum 内部路径逐 bit 假设检验
bash verify/remote/76_verify_v3_gen.sh         # v3 生成器的覆盖均匀性验证
```

> **另一个已修的生成器缺陷**：v1/v2 生成器中 dtype/reduction/delta/值域由索引周期决定、
> 而 shape 由 `rng.choice` 随机选，因 `rng.uniform(lo,hi,n)` 消耗 2n 个随机数、
> n 又来自上一次 choice，形成反馈使 shape 与索引周期**锁相**，导致精确组合严重欠采样
> （实测同 seed 下 `bfloat16+sum+N=33000+delta=1.0` 的 golden 中位数：一版 2.16e+06、
> 另一版 1.04e+04，本应各占一半）。`gen_batch_cases_v3.py` 将 shape 也纳入索引轮转
> （`n = SHAPES[(i // 54) % len(SHAPES)]`），54×31=1674 个连续索引穷举全部组合，
> 覆盖严格均匀且完全确定。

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

```text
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

9 个主判定用例（3 dtype × 3 reduction）**全部达标**，最低达成率 **96.0%**：

| 编号 | dtype | reduction | 有效带宽(GB/s) | 基线模式 | 基线 | memory 达成率 | compute 达成率 | 主导瓶颈 | 判定 |
|---|---|---|---|---|---|---|---|---|
| P01 | float32 | none | 1158.8 | 读2写1 | 1136.5 | **102.0%** | 30.9% | memory | PASS |
| P02 | float32 | mean | 1391.2 | 纯读512MB | 1373.4 | **101.3%** | 64.9% | memory | PASS |
| P03 | float32 | sum | 1387.1 | 纯读512MB | 1373.4 | **101.0%** | 64.9% | memory | PASS |
| P04 | float16 | none | 1119.4 | 读2写1 | 1136.5 | **98.5%** | 67.7% | memory | PASS |
| P05 | float16 | mean | 880.4 | 纯读512MB | 1373.4 | 64.1% | **95.7%** | compute | PASS |
| P06 | float16 | sum | 887.1 | 纯读512MB | 1373.4 | 64.6% | **95.7%** | compute | PASS |
| P07 | bfloat16 | none | 1135.9 | 读2写1 | 1136.5 | **99.9%** | 79.5% | memory | PASS |
| P08 | bfloat16 | mean | 789.6 | 纯读512MB | 1373.4 | 57.5% | **96.2%** | compute | PASS |
| P09 | bfloat16 | sum | 778.0 | 纯读512MB | 1373.4 | 56.6% | **96.2%** | compute | PASS |

**最低达成率 95.7%**。即使把达成率截断到 100%，最低仍为 95.7%，依然全部达标。

memory 基线取同机、同访存模式、**同规模**、同一次会话内连续测量的官方 aclnn 算子上界：

| 官方算子 | 访存模式 | 实测带宽 | 用途 |
|---|---|---|---|
| `aclnnAdd` | 读 2N + 写 N | **1136.5** | `none` 的分母（该模式最快者） |
| `aclnnMul` / `aclnnMaximum` / `aclnnSub` | 读 2N + 写 N | 1128.1 / 1126.9 / 1126.3 | 同模式交叉验证 |
| `aclnnAbs` | 读 N + 写 N | 1194.0 | 交叉参考 |
| `aclnnReduceSum`（读 512MB） | 纯读 | **1373.4** | `mean`/`sum` 的分母（同规模） |
| `aclnnReduceSum`（读 256MB） | 纯读 | 1255.8 | 规模效应对照 |

两点要注意：

1. 四个「读 2N + 写 N」官方算子带宽落在 1126.3~1136.5 的**极窄带内（差异 0.9%）**，
   该一致性表明它是硬件在此访存模式下的可达上界，而非单个算子的实现缺陷。
2. 纯读存在 **9.4% 规模效应**（512MB 1373.4 vs 256MB 1255.8 GB/s）。
   `mean`/`sum` 读两个输入共 512MB，必须用 512MB 基线；
   早期误用 256MB 基线曾把 fp32 mean 虚报为 109.6%（实为 101.3%），已纠正。

复现：`bash verify/remote/71_attainment_v2.sh`（同一会话内连续测算子性能、官方基线、msprof）。

同机 HBM 上界佐证：`none` 路径 768MB / 约 660us ≈ **1220 GB/s**，
三种 dtype 的 `none` 有效带宽落在窄带内且 MTE2 活跃占比 95~99%。

> **历史口径纠正（两次，均已修正）**
>
> **第一次**：早期用 `aiv_mte2_time / Task Duration`（搬入通路活跃占比）作 memory 达成率的分母，
> 据此得出「float32 mean/sum 仅 68.6%，需特别说明」。该口径自相矛盾——它给出 63.7% 的
> 同一用例有效带宽为 1382 GB/s，高于官方纯读算子的实测带宽。说明 `mte2_time` 反映
> MTE2 指令活跃时间而非数据传输时间，不能作带宽达成率的分母。改为官方算子实测基线口径。
>
> **第二次**：基线本身有两处缺陷——(a) 纯读基线只读 256MB，而 `mean`/`sum` 读 512MB，
> 规模不匹配（实测存在 9.4% 规模效应）导致达成率虚高；(b) 每种模式只用一个官方算子作分母，
> 若该算子实现不优则虚高。现改为**同规模基线 + 每模式取多个官方算子的最快者**，
> 使分母尽可能高、判定尽可能保守。修正后 memory 达成率由 102%~110% 变为 98.5%~102.0%，
> 更贴合"已打满硬件可达带宽"的事实。9 个用例仍全部达标，最低 95.7%。

## 七、专项诊断工具

以下工具用于定位问题，非常规回归流程，但可复现报告中的关键结论：

| 工具 | 用途 | 关键结论 |
|---|---|---|
| `verify/remote_src/diag_cases.cpp` | 单用例精确诊断（独立 buffer/executor + 输出哨兵 + 三方对比） | 复核 NaN 传播正确（`id=120857` 返回 `0x7FFF`） |
| `verify/remote_src/sequence_probe.cpp` | 执行序列敏感性（14 组场景，子进程 + 超时隔离） | 定位 workspace 系统区被覆盖导致的卡死；修复后 14/14 ok |
| `verify/remote_src/stall_probe.cpp` | dtype × reduction × N（到 1M）挂死边界矩阵 | 63/63 ok |
| `verify/remote_src/probe_torch_bf16_path.py` | 逐 bit 判定 PyTorch CPU 的 fp16/bf16 运算序列 | fp16 走全程 fp32；bf16 会把 `a-b` 量化回 bf16 |
| `verify/formula_ulp_audit.py` | `min` 重写式 vs PyTorch 原式的量化差异审计 | fp16/bf16 下逐 bit 相同；fp32 仅 delta=10 大值域有 1 bit 差异（相对误差 1.19e-07） |
| `verify/remote_src/nonfinite_multitile_test.cpp` | Inf/NaN 落在首/中/末 tile 的专项（N=100000，约 12 tile） | 48/48 通过；据此发现并修复 Kahan 补偿遇 Inf 自毁 |
| `verify/remote_src/gen_probe_n.py` | 按指定 N 列表生成用例（golden 由 PyTorch 生成） | 支撑末核元素数对照实验 |
| `verify/remote/58_accum_accuracy.sh` | 用 fp32/fp16 输出量化归约累加机制本身的精度 | 累加误差 1.98e-07，且与 PyTorch **逐 bit 一致**（mismatch=0） |
| `verify/remote/59_bf16_seed_control.sh` | 多 seed 对照，检验单 seed 对照实验的结论 | 证明「末核元素数 %64==0 则零失败」是同 seed 巧合 |
| `verify/remote_src/probe_bf16_sum_path.py` | PyTorch bf16 `sum` 内部路径逐 bit 假设检验（6 假设 × 48 组） | `torch.sum(elem_bf16)` 命中 48/48；fp32/fp64 累加假设仅 39/48 |

用法示例：

```bash
./diag_cases /tmp/hl/cases_pack_torch 120857 104456      # 按用例 id 精确诊断
./sequence_probe 45                                      # 每个场景 45s 超时
./stall_probe 25
./nonfinite_test
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python3 probe_torch_bf16_path.py
```

> **方法论提示**：数值问题的对照实验必须做 seed 重复。本项目曾因单 seed 的
> 干净对照（4 个 N，两组 0 失败、两组 4~6 失败）误判因果，
> 换 4 个 seed 后该相关性完全消失。
