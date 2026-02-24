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

蓝区（开发环境）的 TTK 测试对本算子 **全部失败**（`INPUT_GEN_FAILURE`），原因如下：

### 4.1 蓝区无 ascend950 硬件

蓝区开发机配备的是 **Ascend910B3** 芯片。TTK 在蓝区执行时自动检测本地 SoC 为 `Ascend910B3`，但本算子：

- `_def.cpp` 中仅注册了 `AddConfig("ascend950", ...)`，未注册 910B 配置
- kernel binary 使用 arch35 指令集编译（`ccec for ascend950`），与 910B 指令集不兼容
- 算子依赖的 VF 硬件指令（`vfComputeMaxExp`、`vfComputeScale`、`vfComputeData`）是 ascend950 特有的

因此 TTK 在加载算子包时就会失败——找不到 910B 对应的 kernel binary。

### 4.2 TTK 不支持跨 SoC 模拟

TTK 的 onboard 模式要求本地有对应 SoC 的 NPU 设备。蓝区没有 ascend950 设备，TTK 无法执行 onboard 测试。

TTK 的 eslmodel/camodel 仿真模式理论上可以不依赖硬件，但需要对应 SoC 的仿真模型文件。蓝区环境中未部署 ascend950 的仿真模型。

### 4.3 TTK 输入生成失败的具体原因

从 `generated_testcases_result.csv` 可以看到所有用例的状态为 `INPUT_GEN_FAILURE`，SoC 被标记为 `Ascend910B3`。这是因为：

1. TTK 运行时通过 DSMI 接口检测本地硬件，得到 SoC 为 Ascend910B3
2. TTK 尝试基于 910B3 的算子包生成输入数据
3. 算子包中没有 910B3 的 kernel binary（仅有 ascend950），导致 aclnn 接口初始化失败
4. 输入数据生成阶段即报错退出，标记为 `INPUT_GEN_FAILURE`

### 4.4 替代验证方案

在获得 ascend950 环境前，可通过以下方式补充验证：

| 方案 | 说明 | 前置条件 |
|------|------|---------|
| **cannsim 仿真** | 使用 CANN Simulator 进行 bit-accurate 仿真 | 需在非 910B 主机上安装 cannsim 工具 |
| **ascend950 真机 TTK** | 在有 ascend950 设备的环境中执行 TTK onboard | 需要 ascend950 硬件环境 |
| **CI/CD 流水线** | 提交 MR 后由 CI 在 ascend950 节点上自动执行测试 | 需要 CI 环境配置 ascend950 runner |
