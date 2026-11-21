# fused_linear_cross_entropy_loss_grad 迭代三 Wave2 —— A2/3 隔离回归报告

> 任务来源：PLAN.md `iterations[3].wave2.a2`（全覆盖 UT 无回归 + A2/3 隔离回归 + ascend950 binary.json 入库）
> 执行环境：本地 x86_64（CANN 9.1.0，`/usr/local/Ascend/ascend-toolkit` → cann-9.1.0）；
> 容器 w30038782（Ascend950PR_958b，CANN 9.0.1，NPU 宿主机 docker）
> 执行时间：2026-11-21
> 对照基线：master `e03c2c959`（REQUIREMENTS 记载的分支基线；`git merge-base master HEAD ==
> e03c2c959`，master 侧无漂移；分支 `flceg-a5-redev` 全部 175 个改动文件均在
> `matmul/fused_linear_cross_entropy_loss_grad/` 目录内，仓内其余零改动）

## 1. 验收结论

| 验收项 | 结果 | 证据 |
| --- | --- | --- |
| A2/3 隔离回归：ascend910b/ascend910_93 构建前后 kernel 二进制 md5 diff | ✅ **为空**（两 soc 各 43 项全一致） | §3/§4 |
| A2/3 隔离回归：binary.json diff | ✅ **为空**（构建输入拷贝逐字节一致） | §3/§4 |
| 禁止 #ifdef 侵入核查（共享文件） | ✅ 零 950/3510 相关条件编译 | §5 |
| A2/3 既有 op_host UT 回归（ascend910b，11 用例） | ✅ 11/11 PASS | `tests/ut/logs/iter3w2_ut_ophost_910b_a23_regression.log` |
| 全覆盖 UT 无回归（本地+容器双环境） | ✅ op_host 22/22 + op_kernel 12/12 双环境全 PASS | `tests/ut/logs/iter3w2_*`（7 份日志） |
| ascend950 binary.json 入库一致（md5 对账） | ✅ 入库 == 最新构建生成物 | §6 |
| 非 16 对齐 V 边界（UT 新用例触发的实证延伸） | ✅ NPU 4/4 PASS（V=129/1025 双模式） | `tests/ut/logs/iter3_vna_smoke_npu.log` |

## 2. 隔离回归方案

**同一工作目录顺序构建**（`/home/m00813309/gitcode/ops-nn-a5`，消除绝对路径差异对二进制内容的
影响），基线轮（master checkout）与当前分支轮使用完全一致的构建命令、构建目录与清理策略：

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
# 每轮全量清理 build（保留 build/third_party 预下载件）+ build_out；清理 kernel_meta.lock 残留
bash build.sh --pkg --soc=<ascend910b|ascend910_93> --ops=fused_linear_cross_entropy_loss_grad -j8
```

**收集口径（flceg 产物齐备即收）**：kernel 二进制在 `ascendc_bin_<soc>_fused_linear_cross_entropy_loss_grad`
目标的 exe_compile 子任务完成即产出（--pkg 后续阶段为依赖算子编译与
`install(DIRECTORY .../bin/<soc>/<op>)` 纯拷贝打包）。每轮在 flceg 产物齐备（8 `.o` + 8 meta `.json`）
后终止构建，收集三组 md5 清单：

| 组 | 路径（build 树） | 内容 |
| --- | --- | --- |
| kernel 二进制 | `build/binary/<soc>/bin/<soc>/fused_linear_cross_entropy_loss_grad/` | 8×`.o`（设备 kernel）+ 8×`_high_performance.json`（二进制元数据，含 sha256） |
| 编译参数/生成 manifest | `build/binary/<soc>/gen/fused_linear_cross_entropy_loss_grad/` | 8×`_param.json`、生成版 `fused_linear_cross_entropy_loss_grad_binary.json`、8×编译脚本 |
| 构建输入 binary.json 拷贝 | `build/tbe/config/<soc>/fused_linear_cross_entropy_loss_grad/` | `binary_config_copy` 自 `op_host/config/<soc>/` 的逐字节拷贝（10 文件） |

> 说明：合并版运行时配置 `tbe/kernel/config/<soc>/*.json` 由上述输入经确定性脚本生成，其全部
> 输入（checked-in binary.json + 8×binary meta）均在对比集内；依赖算子（mat_mul_v3 等）二进制
> 不属本算子隔离对比对象（两轮源码/配置输入完全一致，非 flceg 差异源）。

**A5 修改在 910b/910_93 构建中的参与面**（当前分支轮相对基线轮的全部差异）：
`op_host/fused_linear_cross_entropy_loss_grad_def.cpp`（950 AddConfig 注册块，未触碰 910b/910_93
注册）、`op_host/fused_linear_cross_entropy_loss_grad_tiling.cpp`（运行期 soc 分发桩，弱符号在
910b/910_93 tiling 目标中无定义 → 解析为空指针，A2/3 路径零改动）、`op_host/CMakeLists.txt`
（COMPUTE_UNIT/TILING_DIR 配对，910b/910_93 → root 与缺省行为严格一致）、
`op_kernel/CMakeLists.txt`（新增文件，块 1 显式固定 910b/910_93 缺省源路径）、
`op_host/op_api/*`（平台门控追加 ASCEND950 + 空 tensor Fill 修正，L2 host 侧，不参与 kernel 编译）、
`op_host/arch35/`、`op_kernel/arch35/`（950 专属新文件，TILING_DIR/KERNEL_SRC 分发不进入
910b/910_93 目标）、`op_host/config/ascend950/`（新目录）。

## 3. 构建对比表与 md5 对账

| 轮次 | soc | 代码状态 | 构建结果 | 清单 |
| --- | --- | --- | --- | --- |
| R1 | ascend910b | HEAD `868c41e17`（含全部 A5 修改） | ✅ flceg 8 bin 产出 | `/tmp/opencode/iso/cur_910b/manifest_ascend910b.md5` |
| R2 | ascend910_93 | HEAD `868c41e17` | ✅ | `/tmp/opencode/iso/cur_910_93/manifest_ascend910_93.md5` |
| R3 | ascend910b | master `e03c2c959`（A5 修改全部退场） | ✅ | `/tmp/opencode/iso/base_910b/manifest_ascend910b.md5` |
| R4 | ascend910_93 | master `e03c2c959` | ✅ | `/tmp/opencode/iso/base_910_93/manifest_ascend910_93.md5` |

逐 soc 对账（`diff <(grep md5 cur) <(grep md5 base)`，43 项/轮）：

```
=============== ascend910b: 当前分支(cur_910b) vs 基线(base_910b) ===============
[PASS] ascend910b: kernel 二进制 + binary.json + 编译参数 43 项 md5 全部一致（diff 为空）
=============== ascend910_93: 当前分支(cur_910_93) vs 基线(base_910_93) ===============
[PASS] ascend910_93: kernel 二进制 + binary.json + 编译参数 43 项 md5 全部一致（diff 为空）
======================================================
ISOLATION VERDICT: PASS（A2/3 零影响）
```

## 4. diff 结果（kernel 二进制逐项）

ascend910b（R1 vs R3，8×`.o` + 8×meta `.json`，全部一致）：

```
67dc9e5534098fde5040d19a37157f72  FusedLinearCrossEntropyLossGrad_064a4a10…_high_performance.o
10f3e13c71d6059f4d0ec01ad873b806  FusedLinearCrossEntropyLossGrad_2b13bfe8…_high_performance.o
9d1826bd382d4763c0ec91bab189687f  FusedLinearCrossEntropyLossGrad_47eee765…_high_performance.o
344beb1e2efbcefa7181982f92c01ef4  FusedLinearCrossEntropyLossGrad_50732a7b…_high_performance.o
f58f69ff4dd37e826e69da3b7350e9d5  FusedLinearCrossEntropyLossGrad_69a92b48…_high_performance.o
edf5f32dddcdde0a6db275616af5747e  FusedLinearCrossEntropyLossGrad_758eca3b…_high_performance.o
156cdbd604e362666288310c5ff9e6bf  FusedLinearCrossEntropyLossGrad_8e36d713…_high_performance.o
52f731d510afc13755ac6894d079c29b  FusedLinearCrossEntropyLossGrad_ebbf6634…_high_performance.o
（meta .json / param .json / tbe config 拷贝同上逐项一致，完整清单见 §3 清单文件）
```

ascend910_93（R2 vs R4）：同款 43 项逐项一致（bin 签名集与 910b 相同的 8 组 dtype 组合；
构建输入 binary.json 拷贝 md5 `cd9b3b0b…` 两轮一致）。

## 5. 禁止 #ifdef 侵入核查

- 共享文件全文扫描 `^\s*#\s*(if|elif|ifdef|ifndef).*`(950|3510|arch35|ASCEND950) → **零命中**；
- 分支对共享文件的全部 `+` 行中预处理条件编译 → **零新增**（唯一命中为 tiling.cpp 分发桩的
  注释文字"非 #ifdef"）；
- 共享文件中全部既有条件编译均为基线原有（include guard / `__cplusplus` / `__CCE_KT_TEST__`），
  分支对其零增删（`git diff master HEAD` 对 `op_kernel/` 根目录与 `*_tiling.h` 的条件编译增删为空）；
- 运行期 soc 分发桩（`FusedLinearCrossEntropyLossGradTilingArch35` 弱符号 + `GetCurNpuArch()`
  判定）为**运行期机制**，非条件编译，且在 910b/910_93 构建中弱符号无定义（arch35 tiling 源
  不编入 root TILING_DIR）→ A2/3 路径零改动（A2/3 既有 op_host UT 11/11 回归佐证）。

## 6. ascend950 binary.json 入库复核

| 对账项 | md5 | 一致性 |
| --- | --- | --- |
| 入库 `op_host/config/ascend950/fused_linear_cross_entropy_loss_grad_binary.json`（本地 HEAD） | `7d774275631ba28482b099253cbea62c` | — |
| 容器最新构建生成物 `build/binary/ascend950/gen/.../fused_linear_cross_entropy_loss_grad_binary.json`（iter3 wave1 构建） | `7d774275631ba28482b099253cbea62c` | ✅ 一致 |
| 容器 tbe config 拷贝 `build/tbe/config/ascend950/fused_linear_cross_entropy_loss_grad/…` | `7d774275631ba28482b099253cbea62c` | ✅ 一致 |
| 入库 op_list bin 签名 8 组 vs 容器最新构建产物 8×kernel bin 文件名 | 8/8 同集 | ✅ 一致 |
| Wave2 全新 --pkg 构建（HEAD 代码）生成 binary.json 复验 | `7d774275631ba28482b099253cbea62c` | ✅ 一致（见下） |

Wave2 复验构建（容器，`build.sh --pkg --soc=ascend950 --ops=…`，flceg 产物齐备即收）：
8×`.o`/8×meta `.json` 产出，生成 binary.json 与入库文件逐字节一致；bin 签名集
（`0665ab45`/`1463ec29`/`1836102b`/`421d8805`/`6a63b629`/`953138c9`/`95f9e39c`/`d8147fd9`）
与入库 op_list 8 项同集（fp16/bf16 × int64/int32 × bool/uint8 双签名，D-3 口径）。

## 7. 全覆盖 UT 无回归（双环境）

| 套件 | 本地（CANN 9.1.0） | 容器（CANN 9.0.1） | 日志 |
| --- | --- | --- | --- |
| op_host UT（ascend950）：arch35 tiling 11（Wave2 新增 cb 自适应 1 + 既有 10）+ A2/3 既有 11 = **22** | ✅ 22/22 | ✅ 22/22 | `iter3w2_ut_ophost_arch35_{local,container}.log` |
| op_kernel UT（ascend950 CPU 仿真，12 用例，与 iter3 交付一致） | ✅ 12/12（直跑全套） | ✅ 12/12（直跑全套） | `iter3w2_ut_opkernel_arch35_cpu_sim_{local,container}.log` |
| op_kernel UT 逐用例独立进程交叉验证 | ✅ 12/12 | ✅ 12/12 | `iter3w2_ut_opkernel_pertest_dual_env.log` |
| A2/3 既有 op_host UT（ascend910b，11 用例，当前分支） | ✅ 11/11 | —（本地为准） | `iter3w2_ut_ophost_910b_a23_regression.log` |

**覆盖复核结论（对照 DESIGN §3/§4 机制）**：tiling 全分支（8/8 dtype 矩阵 + memSave/highPerf +
多核收缩 + BT=0/H=0 短路 + 分发桩接管/回退）、TPL 8 KEY（编码 + 4 TU 实例化互斥瓜分）、双模式
数据流（highPerf 全链 + memSave wave 级全链）、边界（BT=13 位图尾块/V=128 下界/V=1040 列尾/
BT=1/BT=8192）均有既有用例覆盖；Wave2 补齐明确缺口：**cb 自适应 16 对齐进位/上限钳制分支**
（V=129 → cb=144 进位；V=1025 → cb=1024 钳制 + 列尾 1）+ **非 16 对齐维 GetTiling 网格不变量**
（断言规则按实测泛化：非 16 整除维 API 自适应 raw 维单块、baseM=AlignUp(dim,16)，NPU 实证支撑）。

**UT 侧退役记录**（详见 op_kernel UT 文件头退役注释 + 既有
`issues/issue_20261121_cpu_sim_teardown_buildsh_hang_1.md`）：「列尾 1 元素」与「同配置双跑确定性」
两用例断言本身双环境多轮全 PASS，但会改变套件 MIX/AIV 测试序列、放大 CANN CPU 仿真
ConstDefiner/KFC 拆卸缺陷（build.sh -u cmake 驱动路径下 make 挂起；直跑 make/二进制稳定——
既有 issue 定界结论，本轮双环境再次复核一致）。为保证套件确定性退役；机制覆盖改由
NPU 实证承载：列尾 1/非对齐 V → `iter3_vna_smoke_npu.log`（4/4 PASS）；同配置双跑确定性 →
ST SPC-ADD-004-HP/-MS（NPU Real 双跑 bitwise 一致，iter3 52/52 既有证据）。

## 8. 复现命令

```bash
# 隔离回归（同一工作目录顺序两轮；完整 4 轮脚本与清单见本报告 §3 路径）
git checkout master && bash build.sh --pkg --soc=ascend910b --ops=fused_linear_cross_entropy_loss_grad -j8
git checkout flceg-a5-redev && bash build.sh --pkg --soc=ascend910b --ops=fused_linear_cross_entropy_loss_grad -j8
# 对比：build/binary/ascend910b/bin/ascend910b/fused_linear_cross_entropy_loss_grad/ + gen/ + tbe/config/

# UT（op_host 标准流；op_kernel 按 issue 规避路径直跑）
bash build.sh -u --ophost --ops=fused_linear_cross_entropy_loss_grad --soc=ascend950 -j8
bash build.sh -u --ophost --ops=fused_linear_cross_entropy_loss_grad --soc=ascend910b -j8   # A2/3 回归
cd build/tests/ut/op_kernel && ./nn_op_kernel_ut_ascend950pr_9599                            # op_kernel 全套
```
