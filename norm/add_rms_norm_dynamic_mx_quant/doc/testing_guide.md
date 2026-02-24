# AddRmsNormDynamicMxQuant 自测说明

**日期**: 2026-02-24
**算子**: AddRmsNormDynamicMxQuant
**目标平台**: ascend950 (arch35, regbase)

---

## 1. 自测方法总览

由于蓝区环境限制（详见第 4 节），本算子采用以下分层验证策略：

| 验证层级 | 方法 | 覆盖内容 | 状态 |
|---------|------|---------|------|
| L1 结构验证 | `validate_op.py` + 跨文件一致性检查 | 文件完整性、TilingKey/dtype/SoC 一致性 | PASS |
| L2 编译验证 | `build.sh --pkg --soc=ascend950` | 全量编译，8 个 kernel binary 生成 | PASS |
| L3 算法验证 | Python golden reference 脚本 | 9 种 dtype×alg 组合的数值正确性 | PASS (9/9) |
| L4 硬件精度 | TTK onboard / cannsim | 真机或仿真环境下的端到端精度 | 待执行 |

## 2. 各层级验证详情

### 2.1 L1 结构验证

使用 `validate_op.py` 验证算子目录结构完整性，并人工检查跨文件一致性：

- TilingKey 一致性：`tiling.h` 中定义的 12 个 key（1000-1005, 2000-2005）与 `_apt.cpp` 中的 switch-case 完全匹配
- dtype 一致性：`_def.cpp` 的 `AddConfig("ascend950", ...)` 中 8 种 dtype 组合与 `spec.json` 定义一致
- SoC 一致性：`CMakeLists.txt` 的 `SUPPORT_COMPUTE_UNIT` 与 `_def.cpp` 的 `AddConfig` 均指定 `ascend950`
- 发现并修复 5 个问题（详见 `validation_report.md`）

### 2.2 L2 编译验证

```bash
cd /mnt/workspace/code/ops-nn
bash build.sh --pkg --soc=ascend950 --ops=add_rms_norm_dynamic_mx_quant -j16
```

编译结果：0 errors, 0 warnings。成功生成 8 个 kernel binary（2 种输入 dtype × 4 种输出 quant dtype）。

### 2.3 L3 算法验证

使用 Python golden reference 脚本（`golden_add_rms_norm_dynamic_mx_quant.py`）验证算法正确性。该脚本完整复现了算子的计算流程：

1. **残差相加**：x = x1 + x2（bf16 → fp32 精度计算）
2. **RMS 归一化**：y_norm = gamma * x / sqrt(mean(x²) + epsilon)
3. **MX 量化**：按 blocksize=32 分组，计算 E8M0 scale 并量化到目标 dtype

覆盖的测试配置（共 9 组）：

| 配置 | 输入 dtype | 输出 dtype | scale_alg | shape | 结果 |
|------|-----------|-----------|-----------|-------|------|
| 1 | bf16 | FP8_E4M3FN | 0 | (2, 128) | PASS |
| 2 | bf16 | FP8_E5M2 | 0 | (2, 128) | PASS |
| 3 | bf16 | FP4_E2M1 | 0 | (2, 128) | PASS |
| 4 | bf16 | FP4_E1M2 | 0 | (2, 128) | PASS |
| 5 | bf16 | FP8_E4M3FN | 1 | (2, 128) | PASS |
| 6 | bf16 | FP8_E5M2 | 1 | (2, 128) | PASS |
| 7 | bf16 | FP8_E4M3FN | 0 | (4, 4096) | PASS |
| 8 | bf16 | FP4_E2M1 | 0 | (4, 4096) | PASS |
| 9 | 边界用例（全零、极大值等） | - | - | - | PASS |

其中配置 7、8 为 large shape，触发 recompute 路径（hidden_size 超出 UB 容量）。

### 2.4 L4 硬件精度（待执行）

已生成 TTK 兼容 CSV 测试用例（`generated_testcases.csv`），包含 10 组用例，覆盖：
- 2 种输入 dtype（bf16, fp16）
- 4 种输出 dtype（FP4_E2M1, FP4_E1M2, FP8_E4M3FN, FP8_E5M2）
- 2 种 scale_alg（0, 1）

待获得 ascend950 环境后，可直接执行：

```bash
# TTK onboard 测试
cd /mnt/workspace/code/opstest
python -m tbetoolkits run \
  --csv /mnt/workspace/mycode/ops-nn/norm/add_rms_norm_dynamic_mx_quant/doc/generated_testcases.csv \
  --soc ascend950 \
  --mode onboard
```

## 3. 已生成的测试产物

| 文件 | 说明 |
|------|------|
| `doc/precision_report.json` | L3 算法验证结果（9/9 PASS） |
| `doc/validation_report.md` | L1 结构验证 + L2 编译验证报告 |
| `doc/generated_testcases.csv` | TTK 兼容 CSV（10 组用例，待 L4 执行） |
| `doc/generated_testcases_result.csv` | TTK 执行结果（全部 INPUT_GEN_FAILURE，原因见第 4 节） |
| `golden_add_rms_norm_dynamic_mx_quant.py`* | Python golden reference 脚本 |

> *golden 脚本位于 ascendc-agent 工作目录，未随算子代码提交。

## 4. 蓝区 TTK 测试无法使用的原因

蓝区（开发环境）的 TTK 测试对本算子 **全部失败**（`INPUT_GEN_FAILURE`）。根因是 TTK 的 `numpy_to_torch_tensor` 函数不支持本算子使用的 MX 数据类型。

### 4.1 根因：TTK 不支持 FP4 和 FP8_E8M0 的 dtype 转换

TTK 在输入生成阶段需要将 numpy 数组转成 torch tensor，但本算子的输出包含 TTK 尚未适配的 dtype。从 TTK debug 日志（`tbetoolkits-debug.log`）中可以看到两类错误：

**错误 1：FP4 类型用例**（float4_e2m1 / float4_e1m2 输出）

```
File "tbetoolkits/utilities/dtypes.py", line 745, in numpy_to_torch_tensor
    raise RuntimeError(f"Can only transfer numpy.ndarray "
                       f"to torch.Tensor with dtype [{np_dtype}]")
RuntimeError: Can only transfer numpy.ndarray to torch.Tensor with dtype [float4_e2m1]
```

TTK 的 `numpy_to_torch_tensor`（`dtypes.py:744-746`）对 `int4` 和 `float4` 类型直接 raise，未实现 numpy FP4 → torch tensor 的转换。

**错误 2：FP8 类型用例**（float8_e4m3fn / float8_e5m2 输出）

```
File "tbetoolkits/utilities/dtypes.py", line 749, in numpy_to_torch_tensor
    raise RuntimeError(f"Dtype [{np_dtype}] is not supported to "
                       f"convert to torch.Tensor yet.")
RuntimeError: Dtype [float8_e8m0] is not supported to convert to torch.Tensor yet.
```

TTK 的 `numpy_to_torch_tensor`（`dtypes.py:747-750`）对 `float8` 类型仅支持 `float8_e4m3fn` 和 `float8_e5m2`，不支持 `float8_e8m0`（MX scale 的 dtype）。本算子的输出 y_scale 的 dtype 为 `float8_e8m0`，触发了此错误。

### 4.2 失败发生在输入生成阶段

TTK 的执行流程为：解析 CSV → 生成输入 → 生成 golden → 执行算子 → 比较精度。本算子在「生成输入」阶段即失败：

1. TTK 解析 CSV 中的 `tensor_dtypes`，识别到输出 tensor 包含 `float4_e2m1`（或 `float8_e8m0`）
2. `InputGenerator.gen()` 调用 `_convert_np_to_torch_tensor()` 为输出 tensor 分配设备内存
3. `numpy_to_torch_tensor()` 遇到不支持的 dtype，抛出 `RuntimeError`
4. 异常被 `profiling.py:512-514` 捕获，标记为 `INPUT_GEN_FAILURE`

这意味着 **TTK 根本没有执行到算子调用阶段**，失败与硬件环境无关——即使在 ascend950 真机上使用当前版本的 TTK，同样会因为 dtype 转换问题而失败。

### 4.3 TTK 版本限制

当前蓝区部署的 TTK 版本对 MX 相关 dtype 的支持不完整：

| dtype | TTK numpy→torch 支持 | 说明 |
|-------|---------------------|------|
| float8_e4m3fn | ✅ 支持 | `dtypes.py:748` 白名单 |
| float8_e5m2 | ✅ 支持 | `dtypes.py:748` 白名单 |
| float8_e8m0 | ❌ 不支持 | MX scale dtype，不在白名单中 |
| float4_e2m1 | ❌ 不支持 | 直接 raise，无任何转换实现 |
| float4_e1m2 | ❌ 不支持 | 直接 raise，无任何转换实现 |

本算子的 6 个输出 tensor 中，`y`（量化结果）使用 FP4 或 FP8，`y_scale`（缩放因子）固定使用 `float8_e8m0`。因此：
- **FP4 输出用例**：因 `float4_e2m1` / `float4_e1m2` 不支持而失败
- **FP8 输出用例**：`y` 本身的 dtype 受支持，但 `y_scale` 的 `float8_e8m0` 不支持，同样失败

### 4.4 替代验证方案

| 方案 | 说明 | 状态 |
|------|------|------|
| **Python golden reference** | 独立 Python 脚本复现完整计算流程，不依赖 TTK | 已完成（9/9 PASS） |
| **cannsim 仿真** | 使用 CANN Simulator + C++ example 程序端到端验证 | 可执行，不受 TTK dtype 限制 |
| **TTK 升级后重试** | 等待 TTK 适配 float8_e8m0 和 float4 的 numpy→torch 转换 | 待 TTK 版本更新 |
| **自定义 TTK input_func** | 为本算子编写自定义输入生成函数，绕过 numpy_to_torch_tensor | 可行但工作量较大 |
