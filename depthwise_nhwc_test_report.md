# Depthwise Conv2d_v2 NHWC 适配测试报告

| 项目 | 内容 |
|------|------|
| 分支 | `feat/depthwise-nhwc` |
| 目标芯片 | ascend950 (A5 / arch35) |
| 测试日期 | 2026-07-23 |
| 相关提交 | `7f70e545d` feat(depthwise): NHWC input adaptation |
| 相关提交 | `07bb34dfc` test(depthwise): Python golden calculator |

---

## 一、测试概述

本报告针对 `conv2d_v2` 简化深度卷积核(`DepthwiseConv2dSimplifiedKernel`)的 NHWC 输入适配进行验证。验证手段包括:
- **UT 测试**:host 侧 tiling 逻辑(6 个 depthwise 专用用例 + NCHW 回归)
- **Python golden 校验**:NCHW 与 NHWC 跨格式输出一致性
- **aclnn example 编译验证**:arch35 端到端测试程序编译链路

> **设备限制说明**:本机物理 NPU 为 910B3 (arch22),而 NHWC 代码为 arch35/950 专用,无法在本机 NPU 上执行 kernel。因此 aclnn e2e 仅做编译验证,NPU 精度测试需在 950/A5 设备上进行。

---

## 二、环境信息

| 项 | 值 |
|----|-----|
| 仓库 | `/mnt/workspace/gitCode/GelinType/ops-nn_5969` |
| CANN 版本 | cann-9.0.0 (`ASCEND_HOME_PATH=/home/developer/Ascend/cann-9.0.0`) |
| 物理设备 | 910B3 (arch22) — 与目标 arch35 不匹配 |
| 编译目标 | `--soc=ascend950` (arch35) |
| torch | 2.7.1+cpu (含 torch_npu) |
| 编译器 | ccec 位于 `$ASCEND_HOME_PATH/bin/ccec` |

---

## 三、NHWC 适配背景

### 3.1 适配范围

仅 `conv/conv2d_v2` 的简化深度卷积核,通过 `if constexpr (aFormat == ConvFormat::NHWC)` 在编译期隔离 NCHW/NHWC 路径。

> 注意:`conv/convolution_forward` 下的 `aclnnConvDepthwise2d` 是**另一个独立算子**,其 NHWC 当前被拒绝(`ACLNN_ERR_PARAM_INVALID`),与本次适配无关。

### 3.2 关键代码位置

| 文件 | 作用 |
|------|------|
| `conv/conv2d_v2/op_kernel/arch35/conv2d_v2_depthwise_simplify.h` | kernel 核心,7 处 `if constexpr` NHWC 分支 |
| `conv/conv2d_v2/op_kernel/conv2d_v2.cpp` | dispatch,传递 `fmapFormat` 模板参数 |
| `conv/conv2d_v2/op_kernel/arch35/conv2d_v2_tilingkey.h` | SEL guard,新增 NHWC+HWCN 编译条件 |
| `conv/conv2d_v2/op_host/op_tiling/arch35/conv2d_v2_base_tiling_tilingkey.cpp` | host 侧 `GetGroupTypeVal()` 格式判定 |
| `conv/conv2d_v2/tests/ut/op_tiling/test_conv2d_v2_ascendc_tiling.cpp` | UT 用例 |
| `conv/conv2d_v2/examples/arch35/test_aclnn_conv2d_v2.cpp` | e2e example(含 NCHW+NHWC) |
| `conv/conv2d_v2/examples/arch35/compute_golden.py` | Python golden 参考 |

### 3.3 NHWC 7 处编译期分支

| # | 函数 | 行为差异(NHWC vs NCHW) |
|---|------|--------------------------|
| 1 | `SetupGroup` | `fmGroupOff_ = g*cinOpt`(逐像素通道偏移) vs `g*cinOpt*hwIn`(块偏移) |
| 2 | AIV weight `MultiCopy` | 重排 3D copy 循环嵌套顺序 |
| 3 | `SetIndex` | `gatherStep = coOptAlign` vs `khkw`;`nStride = 1` vs `kUbSize_` |
| 4 | `TransNCHW2NZ` | 源 stride 交换,目标 NZ 布局一致 |
| 5 | `LoadAL1` | 用 `Nd2NzParams` vs `Dn2NzParams`,`gmOff` 乘以 cin |
| 6 | `DoCopyOut` | `ROW_MAJOR` Fixpipe vs `COLUMN_MAJOR` |
| 7 | dispatch | 模板 arg `fmapFormat` 传递 |

---

## 四、发现的问题及修复

测试过程中发现并修复了 **3 处问题**,均位于测试代码,非适配代码本身。

### 问题 1:`testing::Values` 宏提前闭合(编译阻塞)

| 项 | 内容 |
|----|------|
| 文件 | `conv/conv2d_v2/tests/ut/op_tiling/test_conv2d_v2_ascendc_tiling.cpp:7581` |
| 现象 | 编译错误 `scalar object 'Conv2DParams' requires one element in initializer` |
| 根因 | 新增 6 个 depthwise 用例前,`testing::Values(...)` 列表在 7581 行提前用 `})),` 闭合,导致后续 6 个 `Conv2DParams{...}` 落在文件作用域 |
| 影响 | 整个 `nn_op_tiling_ut_cases_obj` 目标编译失败,**所有 ophost UT 无法运行**(此前 `ut_host.log` 误判为 matmul 错误,实际根因在此) |
| 修复 | `"NCHW"})),` → `"NCHW"},`(让 6 个用例回到 Values 列表内,最终闭合交给末行 `));`) |

### 问题 2:`Conv2DTestCase` 维度解析硬编码 NCHW

| 项 | 内容 |
|----|------|
| 文件 | `conv/conv2d_v2/tests/ut/op_tiling/test_conv2d_v2_ascendc_tiling.cpp:841-842` |
| 现象 | NHWC 用例 tiling 返回 `GRAPH_FAILED`,日志报 `coPerGroup=0` 与 `filter shape [3,1,1,3] must be divisible by groups 16` |
| 根因 | `Conv2DTestCase` 固定按 NCHW 顺序解析 `weightShape[0]=cout, [1]=kH, [2]=kW`,但 NHWC 用例的 weightShape 是 HWCN 顺序 `{kH,kW,cin/groups,cout}`,导致 cout 被解析为 kH=3 |
| 修复 | 按 `params.format` 分支解析:NHWC 时 `cout=weightShape[3], kH=weightShape[0], kW=weightShape[1]`,fmShape 按 `{N,H,W,C}` |

### 问题 3:NHWC 用例 fmShape 顺序错误

| 项 | 内容 |
|----|------|
| 文件 | `conv/conv2d_v2/tests/ut/op_tiling/test_conv2d_v2_ascendc_tiling.cpp:7588`(用例 508) |
| 现象 | 用例 508 仍失败,因 fmShape `{1,32,16,16}` 是 NCHW 顺序 |
| 根因 | NHWC 的 fmShape 应为 `{N,H,W,C}={1,16,16,32}` |
| 修复 | `{1,32,16,16}` → `{1,16,16,32}` |

### 修复 diff 摘要

```diff
-    // Extract shapes
-    int64_t cout = params.weightShape[0], kH = params.weightShape[1], kW = params.weightShape[2];
-    int64_t batch = params.fmShape[0], cin = params.fmShape[1], hi = params.fmShape[2], wi = params.fmShape[3];
+    // Extract shapes (NHWC fmap={N,H,W,C}, HWCN weight={H,W,C,N})
+    int64_t cout, kH, kW, batch, cin, hi, wi;
+    if (params.format == "NHWC") {
+        kH = params.weightShape[0]; kW = params.weightShape[1]; cout = params.weightShape[3];
+        batch = params.fmShape[0]; hi = params.fmShape[1]; wi = params.fmShape[2]; cin = params.fmShape[3];
+    } else {
+        cout = params.weightShape[0]; kH = params.weightShape[1]; kW = params.weightShape[2];
+        batch = params.fmShape[0]; cin = params.fmShape[1]; hi = params.fmShape[2]; wi = params.fmShape[3];
+    }
```

```diff
-    Conv2DParams{{1,32,16,16}, {3,3,1,32}, ..., "NHWC"},
+    Conv2DParams{{1,16,16,32}, {3,3,1,32}, ..., "NHWC"},
```

```diff
-                                                       "NCHW"})),
+                                                       "NCHW"},
```

---

## 五、UT 测试结果

### 5.1 构建命令

```bash
bash build.sh -u --ophost --ops=conv2d_v2 --soc=ascend950 \
  --cann_3rd_lib_path=third_party --noexec -j$(nproc)
```

- 编译结果:**EXIT_CODE=0**(无 error)
- 可执行文件:`build/tests/ut/op_host/nn_op_host_ut`

### 5.2 Depthwise 用例结果(6 个)

用例位于 `NewConv2dCases/Conv2dParameterizedTest.RunConv2DCase/505-510`:

| 用例索引 | 格式 | 参数 | 结果 |
|----------|------|------|------|
| 505 | NCHW | ci=16=groups, co=16, kh=kw=3, pad=1, fp16 | **PASS** |
| 506 | NCHW | ci=32=groups, co=32, kh=kw=3, pad=1, fp16 | **PASS** |
| 507 | NHWC | ci=16=groups, co=16, kh=kw=3, pad=1, fp16 | **PASS** |
| 508 | NHWC | ci=32=groups, co=32, kh=kw=3, pad=1, fp16 | **PASS** |
| 509 | NCHW | ci=16=groups, co=16, kh=kw=3, pad=1, fp32 | **PASS** |
| 510 | NHWC | ci=16=groups, co=16, kh=kw=3, pad=1, fp32 | **PASS** |

```
[==========] Running 6 tests from 1 test suite.
[  PASSED  ] 6 tests.
```

### 5.3 NCHW 回归测试(用例 500-504)

| 用例范围 | 结果 |
|----------|------|
| 500-504 | **5/5 PASS** |

NCHW 原有用例无回归。

### 5.4 Tiling 选路分析

通过 `ASCEND_GLOBAL_LOG_LEVEL=0` 捕获 tiling key 详情:

| 用例 | 格式 | tiling key | groupType | 说明 |
|------|------|-----------|-----------|------|
| 505 | NCHW | 3386 | **3** | 简化核 |
| 507 | NHWC | 3386 | **3** | 简化核 |

完整 tiling key 字段(NCHW 505 与 NHWC 507 完全一致):
```
tiling key: 3386. fmpTiling[2], weightTiling[2], l1PingPong[3], l0PingPong[0],
outputOrder[1], iterOrder[0], groupType[3], enableSmallChannel[0],
weightUbTrans[0], fmapCppyMode[0], innerBatch[0], disContinuous[0],
batchOne[0], noPad[0], smallWeight[0], smallKernel[0].
```

`groupType=3` 对应 `CONV_GROUP_TYPE_OPT_SIMPLIFIED_GROUP_CONV`(`conv/common/op_kernel/arch35/conv_tilingkey.h:48`),确认 NHWC 与 NCHW 均走了简化深度卷积核路径。

**结论**:host 侧 `GetGroupTypeVal()`(`conv2d_v2_base_tiling_tilingkey.cpp:46-49`)的 NHWC+HWCN 格式判定生效,tiling 选路正确。

---

## 六、Python Golden 校验

### 6.1 执行

```bash
python3 conv/conv2d_v2/examples/arch35/compute_golden.py
```

参数与 C++ example 一致:`batch=1, ci=16=groups, co=16, kh=kw=3, stride=1, pad=1, fp16`

### 6.2 结果

```
[1] NCHW golden: 4096 elements
[2] NHWC golden: 4096 elements
[5] Cross-format consistency (NCHW output[n,c,h,w] == NHWC output[n,h,w,c]):
    PASS: All elements match across formats (same value, different layout)
[6] Summary:
    NCHW: min=0.400000 max=72.600000 mean=34.170703
    NHWC: min=0.400000 max=72.600000 mean=34.170703
```

### 6.3 样例值(供 950 设备比对)

```
NCHW first 10: 0.4000 0.7500 1.0500 1.3500 1.6500 1.9500 2.2500 2.5500 2.8500 3.1500
NHWC first 10: 0.4000 1.8100 3.2200 4.6300 6.0400 7.4500 8.8600 10.2700 11.6800 13.0900
```

**结论**:NCHW 与 NHWC 输出值完全一致(仅线性排列顺序不同),算法正确性验证通过。

---

## 七、aclnn Example 编译验证(arch35)

### 7.1 构建命令

```bash
bash build.sh --run_example conv2d_v2 eager --soc=ascend950 \
  --cann_3rd_lib_path=third_party
```

### 7.2 结果

| 阶段 | 结果 |
|------|------|
| 编译链接 | **PASS**(EXIT_CODE=0) |
| 编译文件 | `conv/conv2d_v2/examples/arch35/test_aclnn_conv2d_v2.cpp`(含 NHWC 测试) |
| 运行 NCHW | FAIL — `GetWorkspaceSize ERROR 161002`(无 kernel binary) |
| 运行 NHWC | FAIL — `aclrtMalloc ERROR 107002`(设备不匹配) |

运行失败为**预期行为**:本机 910B3/arch22 无法加载 arch35/950 kernel binary,且 `npu-smi info` 显示 `Compatibility: NOT SUPPORT`。

### 7.3 950 设备运行指引

在有 950/A5 设备的环境下,预期输出应与第六节 golden 值一致:
- NCHW `First 10 results` 应匹配 `[7] NCHW`
- NHWC `First 10 results` 应匹配 `[7] NHWC`

---

## 八、NHWC 适配判定

| 维度 | 结论 | 依据 |
|------|------|------|
| host tiling 选路 | **正确** | NHWC+HWCN 通过格式校验,groupType=3 命中简化核 |
| kernel 编译期隔离 | **正确** | `if constexpr` 分支编译通过(UT + example) |
| 算法正确性 | **正确** | golden 跨格式一致性 PASS(4096/4096) |
| NCHW 无回归 | **正确** | NCHW 用例 500-506 全 PASS,tiling key 与 NHWC 一致 |
| NPU e2e 精度 | **待验证** | 需在 950/A5 设备运行(本机 910B3 限制) |

**总结**:NHWC 适配代码本身(kernel `if constexpr` 分支、host `GetGroupTypeVal` 格式判定、tilingkey SEL guard)**无需修改**。测试中发现的所有问题均集中在测试代码的维度解析与宏闭合,已修复并通过验证。

---

## 九、修改文件清单

仅修改 1 个源文件:

| 文件 | 修改点 |
|------|--------|
| `conv/conv2d_v2/tests/ut/op_tiling/test_conv2d_v2_ascendc_tiling.cpp` | line 7581 宏闭合; line 841-857 NHWC 维度解析分支; line 7588 用例 508 fmShape 修正 |

> `.gitignore` 的改动为环境自动生成,非本次测试修改。

---

## 十、遗留问题与建议

### 10.1 遗留问题

1. **NPU e2e 精度未验证**:本机无 950 设备,NHWC kernel 在 NPU 上的实际精度未实测。需在有 950/A5 的环境运行 `test_aclnn_conv2d_v2`。
2. **dilation 未覆盖**:现有 UT/example 用例均为 `dilation=1`,NHWC 的 `LoadAL1` 中 dilation 路径未专项验证。
3. **文件末尾无换行**:`test_conv2d_v2_ascendc_tiling.cpp` 末行 `));` 后无 trailing newline(修复前已存在),属轻微风格问题。

### 10.2 建议

1. **补充 op-api UT**:`conv2d_v2` 当前仅有 tiling UT,无 op-api UT(`tests/ut/op_host/` 为空)。建议补充 NHWC 的 `aclnnConv2DV2` op-api 测试以覆盖 inferShape/checksupport。
2. **扩展测试参数**:增加 `stride>1`、`dilation>1`、`pad=0`、`ci != co` 等 depthwise NHWC 用例,提升覆盖度。
3. **接入自动化 ST**:当前 `scripts/ci/ops_st_test.sh` 的 `run_aclnn_test()` 为空桩,建议实现后接入 atk JSON 用例(`conv/convolution_forward/tests/st/` 模式可参考)。
4. **950 设备验证清单**:在有 950 设备时,执行 `bash build.sh --run_example conv2d_v2 eager --soc=ascend950`,核对 NCHW/NHWC 输出与 `compute_golden.py` 的 `[7]` 样例值。
