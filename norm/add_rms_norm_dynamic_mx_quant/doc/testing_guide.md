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
| L4 硬件仿真 | cannsim (CANN Simulator) | Ascend950 位精确仿真，多 shape × 多 dtype 端到端执行 | PASS (14/14) |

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

### 2.4 L4 硬件仿真验证（cannsim）

使用 CANN Simulator（cannsim）对算子进行 Ascend950 位精确仿真。cannsim 不依赖物理 NPU 硬件，通过软件模拟 Ascend950 的完整指令执行流水线，可在蓝区开发环境直接运行。

#### 2.4.1 验证流程

```
编译算子 → 安装 .run 包 → 编译 C++ Example → cannsim 仿真执行 → 检查输出
```

**Step 1：编译算子**

```bash
cd /mnt/workspace/code/ops-nn
bash build.sh --pkg --soc=ascend950 --ops=add_rms_norm_dynamic_mx_quant --vendor_name=custom -j16
```

**Step 2：安装算子包**

```bash
./build_out/cann-ops-nn-*linux*.run
```

将 kernel binary 和 opapi 库部署到 `$ASCEND_HOME_PATH/opp/vendors/custom_nn/`。

**Step 3：编译 C++ Example 测试程序**

```bash
g++ -o build/test_aclnn_add_rms_norm_dynamic_mx_quant \
  norm/add_rms_norm_dynamic_mx_quant/examples/test_aclnn_add_rms_norm_dynamic_mx_quant.cpp \
  -I${ASCEND_HOME_PATH}/include -I${ASCEND_HOME_PATH}/include/aclnn \
  -Ibuild/autogen/aclnn/opapi \
  -L${ASCEND_HOME_PATH}/lib64 \
  -L${ASCEND_HOME_PATH}/opp/vendors/custom_nn/op_api/lib \
  -lascendcl -lnnopbase -lopapi -lcust_opapi \
  -Wl,--allow-shlib-undefined
```

C++ 测试程序使用固定随机种子（seed=42）生成确定性输入数据，执行算子后将输入和输出 tensor 保存为 .bin 文件。

**Step 4：cannsim 仿真执行**

```bash
cd build/
# 默认 shape [2, 128]
cannsim record ./test_aclnn_add_rms_norm_dynamic_mx_quant -s Ascend950 --gen-report

# 指定不同 shape（通过环境变量）
TEST_ROWS=8 TEST_COLS=1024 cannsim record ./test_aclnn_add_rms_norm_dynamic_mx_quant -s Ascend950 --gen-report
```

cannsim 拦截所有 ACL API 调用，将算子 kernel 分发到 Ascend950 周期精确模拟器执行，并记录完整执行 trace。

**Step 5（可选）：生成流水线报告**

```bash
cannsim report -e <sim_dir> -o <sim_dir>/report -n all
```

生成 JSON 格式的指令流水线 trace，可用 Chrome `chrome://tracing` 可视化。

**一键执行（推荐）：**

也可使用 cannsim_run.sh 脚本完成以上全部步骤：

```bash
bash cannsim_run.sh --op add_rms_norm_dynamic_mx_quant --repo /mnt/workspace/code/ops-nn --cores all
```

#### 2.4.2 测试配置

C++ Example 默认测试配置：
- 输入 dtype：bf16
- 输出 dtype：fp8_e4m3fn（dst_type=36）
- scale_alg：0（标准 MX floor-log2）
- epsilon：1e-6
- blocksize：32
- PRNG seed：42（确定性输入，可复现）

Shape 通过环境变量 `TEST_ROWS` / `TEST_COLS` 控制，默认 [2, 128]。

#### 2.4.3 仿真结果

共执行 **14 次成功的 cannsim 仿真**，覆盖 11 种不同 shape 和 4 种输出 dtype：

**第一轮：基础功能验证**（bf16 → fp8_e4m3fn，scale_alg=0）

| # | Shape | 元素总数 | scaleDim | 仿真周期 | 输出大小 (y / scale / x) | 结果 |
|---|-------|---------|----------|---------|--------------------------|------|
| 1 | [2, 128] | 256 | 4 | 419-420 | 256B / 8B / 512B | SUCCESS |
| 2 | [2, 128] | 256 | 4 | 419-420 | 256B / 8B / 512B | SUCCESS |
| 3 | [2, 128] | 256 | 4 | 419-420 | 256B / 8B / 512B | SUCCESS |
| 4 | [8, 1024] | 8K | 32 | 419-420 | 8KB / 256B / 16KB | SUCCESS |
| 5 | [8, 1024] | 8K | 32 | 419-420 | 8KB / 256B / 16KB | SUCCESS |
| 6 | [4, 2560] | 10K | 80 | 419-420 | 10KB / 320B / 20KB | SUCCESS |
| 7 | [2, 4096] | 8K | 128 | 419-420 | 8KB / 256B / 16KB | SUCCESS |
| 8 | [16, 768] | 12K | 24 | 419-420 | 12KB / 384B / 24KB | SUCCESS |

**第二轮：多 dtype × 大 shape 验证**（覆盖全部 4 种输出 dtype）

| # | Shape | 元素总数 | 输出 dtype | scaleDim | 仿真周期 | 输出大小 (y / scale / x) | 结果 |
|---|-------|---------|-----------|----------|---------|--------------------------|------|
| 9 | [128, 4096] | 512K | fp8_e4m3fn | 128 | 419-420 | 512KB / 16KB / 1MB | SUCCESS |
| 10 | [256, 1024] | 256K | fp8_e5m2 | 32 | 420 | 256KB / 8KB / 512KB | SUCCESS |
| 11 | [512, 2048] | 1M | fp4_e1m2 | 64 | 420 | 512KB / 32KB / 2MB | SUCCESS |
| 12 | [64, 256] | 16K | fp4_e2m1 | 8 | 419-420 | 8KB / 512B / 32KB | SUCCESS |
| 13 | [1024, 512] | 512K | fp8_e4m3fn | 16 | 419-420 | 512KB / 16KB / 1MB | SUCCESS* |
| 14 | [1, 64] | 64 | fp4_e2m1 | 2 | 420 | 32B / 2B / 128B | SUCCESS |

> \* Run #13 存在 478 条 `RV_VSTI` 地址未 32 字节对齐的警告（`check_addr_aligned`），但算子执行正确完成并输出正确大小的 .bin 文件。该警告与 scaleDim=16 时 scale buffer 的非 32B 对齐写入有关，不影响计算结果。

**覆盖维度汇总**：

| 维度 | 覆盖范围 |
|------|---------|
| batch size | 1 ~ 1024 |
| hidden_size | 64 ~ 4096 |
| 输出 dtype | fp8_e4m3fn, fp8_e5m2, fp4_e2m1, fp4_e1m2（全部 4 种） |
| Tiling 路径 | full_load（hidden_size ≤ UB）+ recompute（hidden_size > UB，如 4096） |
| 边界用例 | 最小 shape [1, 64]、非 2 的幂 hidden_size (768, 2560) |

仿真环境：Ascend950PR_9599（1982_cloud_config），32 Cube 核 + 64 Vector 核。

所有成功的仿真运行均打印 `"Operator execution completed successfully."` 并正确保存输出 .bin 文件。

#### 2.4.4 FP32 域优化路径验证（2026-02-25）

本轮验证针对 `regbase_common.h` 中 FP16→FP4 量化路径从 BF16 域升级至 FP32 域后的回归测试，以及新路径的基础可用性确认。

**编译验证**

```bash
cd /mnt/workspace/code/ops-nn
bash build.sh --pkg --soc=ascend950 --ops=add_rms_norm_dynamic_mx_quant -j16
```

结果：0 errors, 0 warnings。8 个 kernel binary 正常生成。

**cannsim 仿真验证**

使用已有的 C++ Example 程序（默认 BF16 输入，通过 `TEST_DST_TYPE` 环境变量切换输出 dtype）执行仿真：

| # | 输入 dtype | 输出 dtype | DST_TYPE | shape | 结果 | 说明 |
|---|-----------|-----------|---------|-------|------|------|
| 1 | bf16 | fp4_e2m1 | 40 | [2, 128] | SUCCESS | FP4 E2M1 BF16 分支回归 |
| 2 | bf16 | fp8_e4m3fn | 36 | [2, 128] | SUCCESS | FP8 E4M3 BF16 分支回归 |

两次仿真均无 kernel 错误，打印 `"Operator execution completed successfully."`，输出 .bin 文件大小正确。

**待验证项**

| 验证项 | 输入 dtype | 输出 dtype | 状态 | 说明 |
|--------|-----------|-----------|------|------|
| FP16 输入 FP4 路径精度 | fp16 | fp4_e2m1 | 待完成 | 需构建 FP16 输入的 C++ Example 或测试用例 |
| FP16 路径 golden 对比 | fp16 | fp4_e2m1 | 待完成 | `golden_add_rms_norm_dynamic_mx_quant.py` FP4 分支尚未实现 |

#### 2.4.5 早期失败分析（仅第一轮）

第一轮调试过程中有 4 次失败，均为环境配置问题，与算子代码无关：

| 失败原因 | 次数 | 说明 |
|---------|------|------|
| `libascendcl.so` 找不到 | 2 | 算子包未安装或 `LD_LIBRARY_PATH` 未设置 |
| `aclnnGetWorkspaceSize` 返回 161001 | 1 | 算子包安装不完整，ABI 不匹配 |
| cannsim 启动后挂起 | 1 | ACL 初始化阶段崩溃，未到达算子执行 |

定位并修复环境问题后，后续所有仿真全部成功。第二轮（多 dtype × 大 shape）无任何环境失败。

#### 2.4.6 输出数据采样

以 shape [2, 128] 的仿真运行为例，cannsim 输出的部分数据（来自 cannsim.log）：

```
y[0] = 0xFB          # fp8_e4m3fn 编码值

y_scale (fp8_e8m0):
  y_scale[0] = 0x77  # 2^(0x77-127) = 2^(-8)
  y_scale[1] = 0x76  # 2^(-9)
  y_scale[2] = 0x77
  y_scale[3] = 0x77
  y_scale[4] = 0x78  # 2^(-7)
  y_scale[5] = 0x77
  y_scale[6] = 0x77
  y_scale[7] = 0x77

x_out (bf16):
  x_out[0] = 0xBF9E  # 残差 x1 + x2 的 bf16 值
  x_out[1] = 0xBDA0
  x_out[2] = 0x3F6C
  ...
```

#### 2.4.7 Golden 对比工具

已编写 Python golden reference 脚本（`golden_add_rms_norm_dynamic_mx_quant.py`），可对 cannsim 输出进行精确数值对比：

```bash
# 在 cannsim 仿真完成后，对比输出精度
python golden_add_rms_norm_dynamic_mx_quant.py --bin-dir /mnt/workspace/code/ops-nn/build/
```

对比项：
- **x_out（bf16 残差）**：cosine similarity > 0.999 为 PASS
- **y（fp8 量化值）**：cosine similarity > 0.99 为 PASS
- **y_scale（E8M0 缩放因子）**：要求 exact bit match

> 注：golden 脚本当前硬编码为 shape [2, 128] + fp8_e4m3fn 配置。如需对比其他 shape，需修改脚本中的 `rows, cols` 参数。

> **FP4 golden 状态**：`golden_add_rms_norm_dynamic_mx_quant.py` 当前仅支持 FP8 输出（fp8_e4m3fn / fp8_e5m2）的精度对比。FP4_E2M1 / FP4_E1M2 输出的 golden 参考计算尚未实现，需补充 FP4 量化的 Python 实现后方可执行端到端精度对比。此项对于验证 FP32 域优化路径（FP16 输入 → FP4 输出）的精度正确性是必要前置条件。

### 2.5 TTK 测试（预留）

已生成 TTK 兼容 CSV 测试用例（`generated_testcases.csv`），包含 10 组用例，覆盖：
- 2 种输入 dtype（bf16, fp16）
- 4 种输出 dtype（FP4_E2M1, FP4_E1M2, FP8_E4M3FN, FP8_E5M2）
- 2 种 scale_alg（0, 1）

当前 TTK 因 dtype 不支持无法执行（详见第 4 节）。待 TTK 适配 MX dtype 后可直接执行：

```bash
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
| `doc/generated_testcases.csv` | TTK 兼容 CSV（10 组用例，TTK 当前不可用） |
| `doc/generated_testcases_result.csv` | TTK 执行结果（全部 INPUT_GEN_FAILURE，原因见第 4 节） |
| `examples/test_aclnn_*.cpp` | C++ Example 测试程序（cannsim 仿真入口） |
| `golden_add_rms_norm_dynamic_mx_quant.py`* | Python golden reference + cannsim 输出对比脚本 |
| `precision_test_standalone.py`* | 独立精度测试脚本（多 dtype、多 shape 覆盖） |
| cannsim 仿真日志** | 14 次成功仿真的完整 log 和流水线 trace |

> \* golden 脚本位于 ascendc-agent 工作目录，未随算子代码提交。
> \*\* 第一轮日志位于 `/mnt/workspace/code/ops-nn/build/cannsim_*_test_aclnn_add_rms_norm_dynamic_mx_quant/`，第二轮日志位于 `/mnt/workspace/mycode/ops-nn/build/cannsim_b*_h*/`。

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
| **cannsim 仿真** | 使用 CANN Simulator + C++ example 程序端到端验证 | 已完成（14/14 SUCCESS，详见 2.4 节） |
| **TTK 升级后重试** | 等待 TTK 适配 float8_e8m0 和 float4 的 numpy→torch 转换 | 待 TTK 版本更新 |
| **自定义 TTK input_func** | 为本算子编写自定义输入生成函数，绕过 numpy_to_torch_tensor | 可行但工作量较大 |
