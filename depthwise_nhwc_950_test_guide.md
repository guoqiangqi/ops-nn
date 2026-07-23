# Depthwise Conv2d_v2 NHWC 适配 — 950 服务器测试指令

| 项目 | 内容 |
|------|------|
| 分支 | `feat/depthwise-nhwc` |
| 目标芯片 | ascend950 (A5 / arch35) |
| 文档日期 | 2026-07-23 |
| 前置报告 | `depthwise_nhwc_test_report.md`(本机 910B3 环境分析与修复记录) |

---

## 一、适用场景

本机(910B3/arch22)已完成 UT 编译验证和 Python golden 校验,但 NPU e2e 精度因设备不匹配无法运行。以下指令用于在 **ascend950 (A5) 远程 NPU 服务器**上完成端到端验证。

### 重要:避免全量编译

**不要使用** `bash build.sh --ophost --opapi --opkernel -j$(nproc)` — 这会编译全量数百个算子,`-j$(nproc)` 满并行会导致内存峰值 64-128GB,直接宕机。

本文档提供两个轻量方案:
- **方案 B(TTK kernel 模式)**:从源码编译单个 kernel,无需预构建 op 库,**最轻量**
- **方案 A(轻量 pkg 构建)**:`--pkg --ops=conv2d_v2 -j4`,仅编译 conv2d_v2 及其依赖(18 个算子)

---

## 二、前置条件

| 项 | 要求 |
|----|------|
| NPU 设备 | ascend950 (A5),`npu-smi info` 可见 |
| CANN 工具链 | 已安装,`ASCEND_HOME_PATH` 已设置 |
| 编译器 | ccec(bisheng)在 `$ASCEND_HOME_PATH/bin/` 下 |
| 代码仓库 | `feat/depthwise-nhwc` 分支已 checkout |
| 第三方依赖 | `third_party/` 目录存在 |
| TTK 工具 | `/path/to/ops-test-kit`(方案 B 需要) |

### 环境检查命令

```bash
# 1. 确认 NPU 设备为 950
npu-smi info

# 2. 确认 CANN 环境
echo $ASCEND_HOME_PATH
ls $ASCEND_HOME_PATH/bin/ccec

# 3. 确认代码分支和修复
cd /path/to/ops-nn_5969
git branch --show-current    # 应为 feat/depthwise-nhwc
grep -n '"NCHW"},' conv/conv2d_v2/tests/ut/op_tiling/test_conv2d_v2_ascendc_tiling.cpp | tail -1
# 预期: 7593: ... "NCHW"},  (不是 "NCHW"})),)

# 4. 确认 TTK(方案 B)
cd /path/to/ops-test-kit
python3 -m ttk info    # 应显示 950 设备
```

---

## 三、测试流程总览

```
方案 B(推荐,最轻量):
  TTK kernel 模式 — 从源码编译单个 conv2d_v2 kernel,直接在 NPU 执行+golden 比对
      ↓
方案 A(完整 e2e):
  轻量 pkg 构建(--pkg --ops=conv2d_v2 -j4) → 安装 → example e2e
      ↓
UT + Python golden(可选,已在 910B3 验证通过)
```

---

## 四、方案 B — TTK kernel 模式(推荐,最轻量)

### 原理

TTK kernel 模式从源码直接编译单个 conv2d_v2 kernel(不需要预构建 ophost/opapi/opkernel),在 NPU 上执行,并用 `golden.py` 生成参考结果做精度比对。**不触发全量编译,内存极低**。

### 已准备的测试用例

CSV 文件:`conv/conv2d_v2/tests/st/arch35/ttk_kernel_conv2dv2_st.csv`

新增 4 个 depthwise 用例(文件末尾):

| 用例名 | 格式 | 参数 |
|--------|------|------|
| `ttk_kernel_conv2dv2_dw_nchw_fp16` | NCHW | ci=16=groups, co=16, kh=kw=3, pad=1, fp16 |
| `ttk_kernel_conv2dv2_dw_nhwc_fp16` | NHWC | ci=16=groups, co=16, kh=kw=3, pad=1, fp16 |
| `ttk_kernel_conv2dv2_dw_nhwc_ci32_fp16` | NHWC | ci=32=groups, co=32, kh=kw=3, pad=1, fp16 |
| `ttk_kernel_conv2dv2_dw_nhwc_fp32` | NHWC | ci=16=groups, co=16, kh=kw=3, pad=1, fp32 |

golden 插件:`conv/conv2d_v2/tests/assets/golden.py`(`conv2d_v2_golden` 函数,已支持 NHWC via `process_formats_a5`)

### Step B1: 运行单个 NHWC depthwise 测试

```bash
cd /path/to/ops-test-kit

CSV=/path/to/ops-nn_5969/conv/conv2d_v2/tests/st/arch35/ttk_kernel_conv2dv2_st.csv
PLUGIN=/path/to/ops-nn_5969/conv/conv2d_v2/tests/assets/

python3 -m ttk kernel \
  -i "$CSV" \
  -t ttk_kernel_conv2dv2_dw_nhwc_fp16 \
  --plugin "$PLUGIN" \
  -c -d false
```

参数说明:
- `-t` 指定单个用例名(避免批量)
- `--plugin` 加载 golden.py(input.py 同目录自动加载)
- `-c` 开启静态 shape 编译(按 CSV 中的具体维度编译专用 kernel)
- `-d false` **关闭动态 shape 编译**(动态编译默认开启,不加会先跑动态编译,非常慢且可能卡住)

### Step B2: 运行全部 4 个 depthwise 用例

```bash
cd /path/to/ops-test-kit

CSV=/path/to/ops-nn_5969/conv/conv2d_v2/tests/st/arch35/ttk_kernel_conv2dv2_st.csv
PLUGIN=/path/to/ops-nn_5969/conv/conv2d_v2/tests/assets/

python3 -m ttk kernel \
  -i "$CSV" \
  -t ttk_kernel_conv2dv2_dw_nchw_fp16,ttk_kernel_conv2dv2_dw_nhwc_fp16,ttk_kernel_conv2dv2_dw_nhwc_ci32_fp16,ttk_kernel_conv2dv2_dw_nhwc_fp32 \
  --plugin "$PLUGIN" \
  -c -d false \
  --single-log --dump-on-fail
```

### 预期结果

```
########################
Performance result:                Comparison result:                 Memory check:
DYN_PERF: SUCCESS                 DYN_GOLD: PASS                      DYN_MEM: PASS
CST_PERF: SUCCESS                 CST_GOLD: PASS                      CST_MEM: PASS
STATUS: SUCCESS                   PRECISION_STATUS: PASS
########################
```

| 检查项 | 预期 |
|--------|------|
| 编译 | `SUCCESS`(kernel 从源码编译通过) |
| 精度比对 | `PASS`(NPU 输出与 golden.py 参考一致) |
| 内存检查 | `PASS` |

### 验证命令

```bash
# 查看结果 CSV
cat /path/to/ops-nn_5969/conv/conv2d_v2/tests/st/arch35/ttk_kernel_conv2dv2_st_result.csv

# 检查是否有失败
grep -i "fail\|error" /path/to/ops-nn_5969/conv/conv2d_v2/tests/st/arch35/ttk_kernel_conv2dv2_st_result.csv
```

### 常见失败排查

| 错误 | 可能原因 | 解决 |
|------|----------|------|
| `SOC_NOT_SUPPORT` | 设备不是 950,或 conv2dv2 未注册 | 确认 `npu-smi info` 显示 950 |
| `COMPILE_FAILED` | kernel 源码编译失败 | 检查 ccec 工具链,查看 `--dump-on-fail` 输出 |
| `PRECISION_FAIL` | NPU 输出与 golden 不一致 | 检查 `conv2d_v2_depthwise_simplify.h` NHWC 分支 |
| golden `UNSUPPORTED` | golden.py 未被加载 | 确认 `--plugin` 路径指向 `tests/assets/` 目录 |

---

## 五、方案 A — 轻量 pkg 构建 + example e2e

### 原理

`--pkg --ops=conv2d_v2` 仅编译 conv2d_v2 及其依赖(18 个算子,非全量数百个),`-j4` 限制并行度控制内存。构建后安装到 vendor OPP,运行 example 做 e2e 精度验证。

### 内存估算

| 项 | 内存占用 |
|----|---------|
| ophost 编译(g++, -j4) | ~2GB |
| kernel 编译(ccec, -j4) | ~8-16GB(每个 ccec 进程 2-4GB) |
| 峰值总计 | ~16GB |
| 全量编译对比(-j32) | ~64-128GB(宕机原因) |

> **若 950 服务器内存 < 16GB**:使用 `-j2` 替代 `-j4`,或仅使用方案 B。

### Step A1: 轻量构建

```bash
cd /path/to/ops-nn_5969

bash build.sh --pkg --ops=conv2d_v2 \
  --soc=ascend950 \
  --cann_3rd_lib_path=third_party \
  -j4 2>&1 | tee build_pkg.log
```

### 预期结果

| 检查项 | 预期 |
|--------|------|
| 退出码 | `0` |
| ophost 编译 | `Built target ophost_nn`(~5 秒) |
| kernel 编译 | `Build binary success!`(~10-30 分钟) |
| 产物 | `build_out/` 下生成安装包 |

### 验证命令

```bash
echo "EXIT_CODE=$?"
grep -c "error:" build_pkg.log         # 预期: 0
grep "Build binary success" build_pkg.log
ls build_out/                           # 预期: 列出安装包文件
```

### Step A2: 安装 op 库

```bash
# 方式1: 使用安装脚本(若 build_out 下有安装包)
cd build_out
bash scripts/install.sh

# 方式2: 手动设置环境变量(免安装)
export ASCEND_OPP_PATH=/path/to/ops-nn_5969/build/opp
```

### Step A3: 运行 example e2e

```bash
cd /path/to/ops-nn_5969

bash build.sh --run_example conv2d_v2 eager \
  --soc=ascend950 \
  --cann_3rd_lib_path=third_party 2>&1 | tee build_example.log
```

### 预期输出

```
========== Depthwise Conv2d_v2 NCHW Test ==========
shape: batch=1 ci=16 co=16 hi=16 wi=16 kh=3 kw=3 groups=16 ho=16 wo=16
First 10 results: 0.4000 0.7500 1.0500 1.3500 1.6500 1.9500 2.2500 2.5500 2.8500 3.1500
First 10 golden:  0.4000 0.7500 1.0500 1.3500 1.6500 1.9500 2.2500 2.5500 2.8500 3.1500
PASS: all 4096 elements match (eps=0.010000)
PASS NCHW Test: SUCCESS
NCHW depthwise test: PASS


========== Depthwise Conv2d_v2 NHWC Test ==========
shape: batch=1 ci=16 co=16 hi=16 wi=16 kh=3 kw=3 groups=16 ho=16 wo=16
First 10 results: 0.4000 1.8100 3.2200 4.6300 6.0400 7.4500 8.8600 10.2700 11.6800 13.0900
First 10 golden:  0.4000 1.8100 3.2200 4.6300 6.0400 7.4500 8.8600 10.2700 11.6800 13.0900
PASS: all 4096 elements match (eps=0.010000)
PASS NHWC Test: SUCCESS
NHWC depthwise test: PASS
```

### 判定标准

| 检查项 | 预期 |
|--------|------|
| NCHW 精度比对 | `PASS: all 4096 elements match` |
| NHWC 精度比对 | `PASS: all 4096 elements match` |
| NCHW 最终结果 | `NCHW depthwise test: PASS` |
| NHWC 最终结果 | `NHWC depthwise test: PASS` |

### 验证命令

```bash
grep -E "PASS|FAIL|ERROR|Test:" build_example.log
grep -i "error:" build_example.log    # 预期: 无输出
```

### 常见失败排查

| 错误 | 可能原因 | 解决 |
|------|----------|------|
| `GetWorkspaceSize ERROR 161002` | kernel binary 未构建或未安装 | 确认 Step A1 成功,Step A2 安装完成 |
| `aclrtMalloc ERROR 107002` | 设备不匹配或内存不足 | 确认 `npu-smi info` 显示 950 |
| `FAIL: N/4096 elements mismatch` | kernel 计算逻辑有误 | 检查 NHWC `if constexpr` 分支 |
| `GetWorkspaceSize ERROR 100000` | op 未注册 | 确认 ophost 库已安装到 vendor 目录 |

---

## 六、UT 测试(host 侧 tiling 逻辑)

> 已在 910B3 本机验证通过,950 上可选重复执行。

### 命令

```bash
cd /path/to/ops-nn_5969

bash build.sh -u --ophost --ops=conv2d_v2 \
  --soc=ascend950 \
  --cann_3rd_lib_path=third_party \
  -j4 2>&1 | tee build_ut.log
```

### 预期结果

```
[==========] Running 6 tests from 1 test suite.
[ RUN      ] NewConv2dCases/Conv2dParameterizedTest.RunConv2DCase/505
[       OK ] NewConv2dCases/Conv2dParameterizedTest.RunConv2DCase/505 (1 ms)
[ RUN      ] NewConv2dCases/Conv2dParameterizedTest.RunConv2DCase/506
[       OK ] NewConv2dCases/Conv2dParameterizedTest.RunConv2DCase/506 (0 ms)
[ RUN      ] NewConv2dCases/Conv2dParameterizedTest.RunConv2DCase/507
[       OK ] NewConv2dCases/Conv2dParameterizedTest.RunConv2DCase/507 (0 ms)
[ RUN      ] NewConv2dCases/Conv2dParameterizedTest.RunConv2DCase/508
[       OK ] NewConv2dCases/Conv2dParameterizedTest.RunConv2DCase/508 (0 ms)
[ RUN      ] NewConv2dCases/Conv2dParameterizedTest.RunConv2DCase/509
[       OK ] NewConv2dCases/Conv2dParameterizedTest.RunConv2DCase/509 (0 ms)
[ RUN      ] NewConv2dCases/Conv2dParameterizedTest.RunConv2DCase/510
[       OK ] NewConv2dCases/Conv2dParameterizedTest.RunConv2DCase/510 (0 ms)
[  PASSED  ] 6 tests.
```

| 用例 | 格式 | 参数 | 预期 |
|------|------|------|------|
| 505 | NCHW | ci=16, fp16 | PASS |
| 506 | NCHW | ci=32, fp16 | PASS |
| 507 | NHWC | ci=16, fp16 | PASS |
| 508 | NHWC | ci=32, fp16 | PASS |
| 509 | NCHW | ci=16, fp32 | PASS |
| 510 | NHWC | ci=16, fp32 | PASS |

### 验证命令

```bash
grep -E "RunConv2DCase/50[5-9]|RunConv2DCase/510|PASSED|FAILED" build_ut.log
grep "FAILED" build_ut.log    # 预期: 无输出
```

---

## 七、Python golden 校验

> 已在 910B3 本机验证通过,950 上可选重复执行。

### 命令

```bash
cd /path/to/ops-nn_5969
python3 conv/conv2d_v2/examples/arch35/compute_golden.py
```

### 预期输出

```
[5] Cross-format consistency (NCHW output[n,c,h,w] == NHWC output[n,h,w,c]):
    PASS: All elements match across formats (same value, different layout)

[6] Summary:
    NCHW: min=0.400000 max=72.600000 mean=34.170703
    NHWC: min=0.400000 max=72.600000 mean=34.170703
```

---

## 八、一键测试脚本

```bash
#!/bin/bash
set -e

REPO_DIR="/path/to/ops-nn_5969"
TTK_DIR="/path/to/ops-test-kit"
SOC="ascend950"
LIB_PATH="third_party"
CSV="$REPO_DIR/conv/conv2d_v2/tests/st/arch35/ttk_kernel_conv2dv2_st.csv"
PLUGIN="$REPO_DIR/conv/conv2d_v2/tests/assets/"
LOG_DIR="/tmp/depthwise_950_logs"

mkdir -p "$LOG_DIR"

# ========== 方案 B: TTK kernel ==========
echo "======== Plan B: TTK kernel mode ========"
cd "$TTK_DIR"
python3 -m ttk kernel \
  -i "$CSV" \
  -t ttk_kernel_conv2dv2_dw_nchw_fp16,ttk_kernel_conv2dv2_dw_nhwc_fp16,ttk_kernel_conv2dv2_dw_nhwc_ci32_fp16,ttk_kernel_conv2dv2_dw_nhwc_fp32 \
  --plugin "$PLUGIN" \
  -c -d false --single-log --dump-on-fail 2>&1 | tee "$LOG_DIR/plan_b_ttk.log"

echo "=== TTK results ==="
grep -E "PASS|FAIL|SUCCESS|ERROR|STATUS" "$LOG_DIR/plan_b_ttk.log"

# ========== 方案 A: 轻量 pkg 构建 + e2e ==========
echo "======== Plan A: lightweight pkg build + e2e ========"
cd "$REPO_DIR"
bash build.sh --pkg --ops=conv2d_v2 --soc=$SOC --cann_3rd_lib_path=$LIB_PATH -j4 2>&1 | tee "$LOG_DIR/plan_a_build.log"
grep "Build binary success" "$LOG_DIR/plan_a_build.log" && echo "Build OK" || echo "Build FAIL"

echo "=== Run example ==="
bash build.sh --run_example conv2d_v2 eager --soc=$SOC --cann_3rd_lib_path=$LIB_PATH 2>&1 | tee "$LOG_DIR/plan_a_example.log"
grep -E "PASS|FAIL|depthwise test:" "$LOG_DIR/plan_a_example.log"

# ========== UT + golden ==========
echo "======== UT + golden ========"
bash build.sh -u --ophost --ops=conv2d_v2 --soc=$SOC --cann_3rd_lib_path=$LIB_PATH -j4 2>&1 | tee "$LOG_DIR/ut.log"
grep -E "RunConv2DCase/50[5-9]|RunConv2DCase/510|PASSED|FAILED" "$LOG_DIR/ut.log"

python3 conv/conv2d_v2/examples/arch35/compute_golden.py 2>&1 | tee "$LOG_DIR/golden.log"
grep "Cross-format" "$LOG_DIR/golden.log"

echo "======== All done. Logs in $LOG_DIR/ ========"
```

---

## 九、预期结果汇总

| 方案 | 测试项 | 预期结果 | 验证维度 |
|------|--------|----------|----------|
| B | TTK kernel NCHW | `STATUS: SUCCESS, PRECISION_STATUS: PASS` | kernel 编译+精度 |
| B | TTK kernel NHWC | `STATUS: SUCCESS, PRECISION_STATUS: PASS` | kernel 编译+精度 |
| A | pkg 构建 | `Build binary success!` | 编译链路 |
| A | NCHW e2e | `NCHW depthwise test: PASS` | NPU e2e 精度 |
| A | NHWC e2e | `NHWC depthwise test: PASS` | NPU e2e 精度 |
| - | UT depthwise | 6/6 PASS | host tiling 选路 |
| - | tiling key | 3386, groupType=3 | 简化核路径 |
| - | golden 一致性 | PASS (4096/4096) | 算法正确性 |

**全部通过即表示 NHWC 适配在 ascend950 上验证完整。**

---

## 十、已知限制

1. **golden.py stride 解析**:NHWC 时 `strides=[1,H,W,1]`,但 golden.py:244 按 NCHW 顺序解析 `strides[2]=H, strides[3]=W`。当前所有用例 stride=1 不受影响。若 stride!=1 需修复 golden.py 的 stride 解析逻辑。

2. **方案 A 依赖链**:`--ops=conv2d_v2` 编译 conv2d_v2 及其 18 个依赖算子(含 mat_mul_v3、conv3d_v2 等)的 kernel。若某个依赖算子编译失败,会阻塞 conv2d_v2。可尝试 `--opkernel --ops=conv2d_v2` 仅编 ophost+kernel(跳过 opapi)。

3. **方案 A 安装**:`--pkg` 生成的安装包需用 `install.sh` 安装到 vendor OPP 目录,或设 `ASCEND_OPP_PATH` 环境变量指向 build 目录。

---

## 十一、参考文件

| 文件 | 说明 |
|------|------|
| `conv/conv2d_v2/tests/st/arch35/ttk_kernel_conv2dv2_st.csv` | TTK kernel 测试用例(含 4 个 depthwise NHWC) |
| `conv/conv2d_v2/tests/assets/golden.py` | golden 插件(`conv2d_v2_golden`,支持 NHWC) |
| `conv/conv2d_v2/tests/assets/input.py` | input 插件 |
| `conv/conv2d_v2/examples/arch35/test_aclnn_conv2d_v2.cpp` | e2e 测试程序(方案 A) |
| `conv/conv2d_v2/examples/arch35/compute_golden.py` | Python golden 参考 |
| `conv/conv2d_v2/tests/ut/op_tiling/test_conv2d_v2_ascendc_tiling.cpp` | UT 用例(505-510) |
| `conv/conv2d_v2/op_kernel/arch35/conv2d_v2_depthwise_simplify.h` | kernel 核心(NHWC `if constexpr`) |
| `depthwise_nhwc_test_report.md` | 本机(910B3)测试报告与修复记录 |
