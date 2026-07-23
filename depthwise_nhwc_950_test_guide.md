# Depthwise Conv2d_v2 NHWC 适配 — 950 服务器测试指令

| 项目 | 内容 |
|------|------|
| 分支 | `feat/depthwise-nhwc` |
| 目标芯片 | ascend950 (A5 / arch35) |
| 文档日期 | 2026-07-23 |
| 前置报告 | `depthwise_nhwc_test_report.md`(本机 910B3 环境分析与修复记录) |

---

## 一、适用场景

本机(910B3/arch22)已完成 UT 编译验证和 Python golden 校验,但 NPU e2e 精度因设备不匹配无法运行。以下指令用于在 **ascend950 (A5) 远程 NPU 服务器**上完成完整的端到端验证。

---

## 二、前置条件

| 项 | 要求 |
|----|------|
| NPU 设备 | ascend950 (A5),`npu-smi info` 可见 |
| CANN 工具链 | 已安装,`ASCEND_HOME_PATH` 已设置 |
| 编译器 | ccec(bisheng)在 `$ASCEND_HOME_PATH/bin/` 下 |
| 代码仓库 | `feat/depthwise-nhwc` 分支已 checkout,包含本机修复 |
| 第三方依赖 | `third_party/` 目录存在(或通过 `--cann_3rd_lib_path` 指定) |

### 环境检查命令

```bash
# 1. 确认 NPU 设备为 950
npu-smi info

# 2. 确认 CANN 环境
echo $ASCEND_HOME_PATH
ls $ASCEND_HOME_PATH/bin/ccec

# 3. 确认代码分支
cd /path/to/ops-nn_5969
git branch --show-current    # 应为 feat/depthwise-nhwc

# 4. 确认修复已存在(检查关键行)
grep -n '"NCHW"},' conv/conv2d_v2/tests/ut/op_tiling/test_conv2d_v2_ascendc_tiling.cpp | tail -1
# 预期: 7593: ... "NCHW"},
# (不是 "NCHW"})), 说明宏闭合修复已生效)
```

---

## 三、测试流程总览

```
Step 1: 构建 op 库 + kernel 二进制 (ophost + opapi + opkernel)
    ↓
Step 2: 运行 aclnn e2e example (NCHW + NHWC 精度比对)
    ↓
Step 3: 运行 UT (host 侧 tiling 逻辑验证)
    ↓
Step 4: 运行 Python golden (跨格式一致性校验)
```

---

## 四、Step 1 — 构建 op 库 + kernel 二进制

### 命令

```bash
cd /path/to/ops-nn_5969

bash build.sh --ophost --opapi --opkernel \
  --soc=ascend950 \
  --cann_3rd_lib_path=third_party \
  -j$(nproc) 2>&1 | tee build_step1.log
```

### 预期结果

| 检查项 | 预期 |
|--------|------|
| 退出码 | `0` |
| 日志末尾 | `[100%] Built target ...`(无 `error:`) |
| `error:` 行数 | `0` |
| 产物 | `build_out/` 下生成 ophost_nn.so / opapi_nn.so / kernel binary |

### 验证命令

```bash
echo "EXIT_CODE=$?"
grep -c "error:" build_step1.log     # 预期: 0
ls build_out/*.so 2>/dev/null         # 预期: 列出 ophost_nn.so 等
```

> **若失败**:检查 ccec 编译器是否可用、`--soc=ascend950` 是否被正确识别、磁盘空间是否充足。

---

## 五、Step 2 — 运行 aclnn e2e example

### 命令

```bash
cd /path/to/ops-nn_5969

bash build.sh --run_example conv2d_v2 eager \
  --soc=ascend950 \
  --cann_3rd_lib_path=third_party 2>&1 | tee build_step2.log
```

### 预期输出

程序会依次执行 NCHW 和 NHWC 两组测试,每组:
1. 调用 `aclnnConvolutionGetWorkspaceSize` + `aclnnConvolution` 在 NPU 上执行 depthwise conv
2. 读回结果并与 C++ golden 逐元素比对(eps=0.01)

**完整预期输出:**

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

| 检查项 | 预期 | 说明 |
|--------|------|------|
| NCHW `GetWorkspaceSize` | 返回 `ACL_SUCCESS` (0) | 无 ERROR 161002 |
| NHWC `GetWorkspaceSize` | 返回 `ACL_SUCCESS` (0) | 无 ERROR 161002 |
| NCHW `aclrtMalloc` | 返回 `ACL_SUCCESS` (0) | 无 ERROR 107002 |
| NHWC `aclrtMalloc` | 返回 `ACL_SUCCESS` (0) | 无 ERROR 107002 |
| NCHW 精度比对 | `PASS: all 4096 elements match` | eps=0.01 |
| NHWC 精度比对 | `PASS: all 4096 elements match` | eps=0.01 |
| NCHW 最终结果 | `NCHW depthwise test: PASS` | |
| NHWC 最终结果 | `NHWC depthwise test: PASS` | |

### 验证命令

```bash
echo "=== 检查关键结果 ==="
grep -E "PASS|FAIL|ERROR|Test:" build_step2.log

echo "=== 检查是否有错误码 ==="
grep -i "error:" build_step2.log    # 预期: 无输出

echo "=== 提取 results 与 golden 比对 ==="
grep "First 10" build_step2.log
```

> **精度说明**:NPU 在 fp16 下计算,golden 在 fp32 下计算。`First 10 results` 与 `First 10 golden` 可能有微小差异(最后几位小数),但 eps=0.01 容差内应全部通过。若 results 与 golden 完全相同,说明精度极佳。

### 常见失败排查

| 错误 | 可能原因 | 解决 |
|------|----------|------|
| `GetWorkspaceSize ERROR 161002` | kernel binary 未构建或未安装 | 确认 Step 1 成功执行 |
| `aclrtMalloc ERROR 107002` | 设备不匹配或内存不足 | 确认 `npu-smi info` 显示 950,且无其他进程占用 |
| `FAIL: N/4096 elements mismatch` | kernel 计算逻辑有误 | 检查 `conv2d_v2_depthwise_simplify.h` 中 NHWC 分支 |
| `GetWorkspaceSize ERROR 100000` | op 未注册 | 确认 ophost/opapi 库已安装到 vendor 目录 |

---

## 六、Step 3 — 运行 UT

### 命令

```bash
cd /path/to/ops-nn_5969

# 构建 UT(编译 + 执行)
bash build.sh -u --ophost --ops=conv2d_v2 \
  --soc=ascend950 \
  --cann_3rd_lib_path=third_party \
  -j$(nproc) 2>&1 | tee build_step3.log
```

### 预期输出

构建完成后,自动执行 gtest。关注 depthwise 用例(`RunConv2DCase/505-510`):

```
[==========] Running 6 tests from 1 test suite.
[----------] 6 tests from NewConv2dCases/Conv2dParameterizedTest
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
[----------] 6 tests from NewConv2dCases/Conv2dParameterizedTest (3 ms total)
[  PASSED  ] 6 tests.
```

### 判定标准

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
echo "=== depthwise 用例结果 ==="
grep -E "PASSED|FAILED|RunConv2DCase/50[5-9]|RunConv2DCase/510" build_step3.log

echo "=== 失败用例(预期无输出) ==="
grep "FAILED" build_step3.log
```

### tiling 选路验证(可选)

```bash
# 单独运行 NHWC 用例 507 并开启日志,确认 groupType=3 (简化核)
UT_BIN=build/tests/ut/op_host/nn_op_host_ut
ASCEND_GLOBAL_LOG_LEVEL=0 ASCEND_SLOG_PRINT_TO_STDOUT=1 \
  "$UT_BIN" --gtest_filter="NewConv2dCases/Conv2dParameterizedTest.RunConv2DCase/507" 2>&1 \
  | grep "tiling key:"
```

**预期输出**:
```
Conv2DV2 AscendC: tiling key: 3386. ... groupType[3] ...
```

`groupType=3` = `CONV_GROUP_TYPE_OPT_SIMPLIFIED_GROUP_CONV`(简化深度卷积核)。

---

## 七、Step 4 — Python golden 校验

### 命令

```bash
cd /path/to/ops-nn_5969
python3 conv/conv2d_v2/examples/arch35/compute_golden.py
```

### 预期输出

```
============================================================
Depthwise Conv2d Golden Calculator
  batch=1 ci=16=groups=16 co=16
  hi=16 wi=16 kh=3 kw=3 stride=(1,1) pad=(1,1)
  ho=16 wo=16 total_output=4096
============================================================

[1] Computing NCHW golden...
    Done. 4096 elements.

[2] Computing NHWC golden...
    Done. 4096 elements.

[3] NCHW golden (first 10 values, layout [n][c][h][w]):
    output[0,0,0,0] = 0.400000
    output[0,0,0,1] = 0.750000
    output[0,0,0,2] = 1.050000
    output[0,0,0,3] = 1.350000
    output[0,0,0,4] = 1.650000
    output[0,0,0,5] = 1.950000
    output[0,0,0,6] = 2.250000
    output[0,0,0,7] = 2.550000
    output[0,0,0,8] = 2.850000
    output[0,0,0,9] = 3.150000

[4] NHWC golden (first 10 values, layout [n][h][w][c]):
    output[0,0,0,0] = 0.400000
    output[0,0,0,1] = 1.810000
    output[0,0,0,2] = 3.220000
    output[0,0,0,3] = 4.630000
    output[0,0,0,4] = 6.040000
    output[0,0,0,5] = 7.450000
    output[0,0,0,6] = 8.860000
    output[0,0,0,7] = 10.270000
    output[0,0,0,8] = 11.680000
    output[0,0,0,9] = 13.090000

[5] Cross-format consistency (NCHW output[n,c,h,w] == NHWC output[n,h,w,c]):
    PASS: All elements match across formats (same value, different layout)

[6] Summary:
    Total elements: 4096
    NCHW: min=0.400000 max=72.600000 mean=34.170703
    NHWC: min=0.400000 max=72.600000 mean=34.170703
```

### 判定标准

| 检查项 | 预期 |
|--------|------|
| 跨格式一致性 | `PASS: All elements match across formats` |
| NCHW/NHWC min/max/mean | 完全相同(仅布局不同) |

---

## 八、一键测试脚本

将以下内容保存为 `run_950_test.sh` 并执行:

```bash
#!/bin/bash
set -e

REPO_DIR="/path/to/ops-nn_5969"
SOC="ascend950"
LIB_PATH="third_party"
LOG_DIR="/tmp/depthwise_950_logs"

mkdir -p "$LOG_DIR"
cd "$REPO_DIR"

echo "========================================"
echo "Step 1: Build op libs + kernel binary"
echo "========================================"
bash build.sh --ophost --opapi --opkernel --soc=$SOC --cann_3rd_lib_path=$LIB_PATH -j$(nproc) 2>&1 | tee "$LOG_DIR/step1_build.log"
grep -c "error:" "$LOG_DIR/step1_build.log" && echo "Step 1: BUILD OK" || echo "Step 1: BUILD FAIL"

echo "========================================"
echo "Step 2: Run aclnn e2e example"
echo "========================================"
bash build.sh --run_example conv2d_v2 eager --soc=$SOC --cann_3rd_lib_path=$LIB_PATH 2>&1 | tee "$LOG_DIR/step2_example.log"
echo "=== Results ==="
grep -E "PASS|FAIL|ERROR|Test:" "$LOG_DIR/step2_example.log"

echo "========================================"
echo "Step 3: Run UT"
echo "========================================"
bash build.sh -u --ophost --ops=conv2d_v2 --soc=$SOC --cann_3rd_lib_path=$LIB_PATH -j$(nproc) 2>&1 | tee "$LOG_DIR/step3_ut.log"
echo "=== Depthwise cases ==="
grep -E "RunConv2DCase/50[5-9]|RunConv2DCase/510|PASSED|FAILED" "$LOG_DIR/step3_ut.log"

echo "========================================"
echo "Step 4: Python golden"
echo "========================================"
python3 conv/conv2d_v2/examples/arch35/compute_golden.py 2>&1 | tee "$LOG_DIR/step4_golden.log"
grep "Cross-format" "$LOG_DIR/step4_golden.log"

echo "========================================"
echo "All steps completed. Check logs in $LOG_DIR/"
echo "========================================"
```

---

## 九、预期结果汇总

| Step | 测试项 | 预期结果 | 验证维度 |
|------|--------|----------|----------|
| 1 | op 构建 | EXIT_CODE=0, 无 error | 编译链路 |
| 2 | NCHW e2e | `NCHW depthwise test: PASS` (4096/4096 match) | NPU 精度 |
| 2 | NHWC e2e | `NHWC depthwise test: PASS` (4096/4096 match) | NPU 精度 |
| 3 | UT depthwise | 6/6 PASS | host tiling 选路 |
| 3 | UT NCHW 回归 | 500-504 PASS | 无回归 |
| 3 | tiling key | 3386, groupType=3 | 简化核路径 |
| 4 | golden 一致性 | PASS (4096/4096) | 算法正确性 |

**全部通过即表示 NHWC 适配在 ascend950 上验证完整。**

---

## 十、参考文件

| 文件 | 说明 |
|------|------|
| `conv/conv2d_v2/examples/arch35/test_aclnn_conv2d_v2.cpp` | e2e 测试程序(含 NCHW+NHWC+golden 比对) |
| `conv/conv2d_v2/examples/arch35/compute_golden.py` | Python golden 参考 |
| `conv/conv2d_v2/tests/ut/op_tiling/test_conv2d_v2_ascendc_tiling.cpp` | UT 用例(505-510 为 depthwise) |
| `conv/conv2d_v2/op_kernel/arch35/conv2d_v2_depthwise_simplify.h` | kernel 核心(NHWC `if constexpr` 分支) |
| `depthwise_nhwc_test_report.md` | 本机(910B3)测试报告与修复记录 |
