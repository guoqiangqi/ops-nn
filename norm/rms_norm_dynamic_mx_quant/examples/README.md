# RmsNormDynamicMxQuant Full Load Template Example

本目录包含 `rms_norm_dynamic_mx_quant` 算子 **Full Load General 模板** 的示例代码，专门测试 TilingKey=1000 (FULL_LOAD_GENERAL) 场景。

## 算子说明

`rms_norm_dynamic_mx_quant` 是一个融合算子，将 RMS Normalization 和 MX 动态量化组合在一起。

### Full Load General 模板 (TilingKey=1000)

**适用场景：**
- 输入数据可以完全加载到 UB (Unified Buffer) 中
- 数据量较小，一次性处理效率更高
- 适合 batch size 和 sequence length 较小的场景

**特点：**
- 单次加载全部数据
- 减少 GM (Global Memory) 访问次数
- 降低 tiling 开销
- 简化数据搬运流程

### 计算公式

1. **RMS Norm:**
   ```
   rstd = 1 / sqrt(mean(x^2) + epsilon)
   x_norm = x * rstd
   y_norm = x_norm * gamma
   ```

2. **MX Quant (FP8):**
   - 将数据分成 32 元素的块
   - 计算每个块的最大值
   - 计算缩放因子 (scale)
   - 量化到 FP8 格式 (E4M3FN 或 E5M2)

## 测试用例

### Test Case 1: Small Input (FP16 -> FP8 E4M3FN)
- **输入形状:** [2, 32]
- **输入类型:** FP16
- **输出类型:** FP8 E4M3FN
- **特点:** 数据完全适配 UB，最优场景

### Test Case 2: Medium Input (BF16 -> FP8 E5M2)
- **输入形状:** [4, 64]
- **输入类型:** BF16
- **输出类型:** FP8 E5M2
- **特点:** 稍大数据，仍可 full load

## 环境准备

```bash
source /home/zzz/Ascend/cann-9.0.0/set_env.sh
source /home/zzz/Ascend/cann-9.0.0/vendors/custom_nn/bin/set_env.bash
```

## 快速开始

```bash
cd norm/rms_norm_dynamic_mx_quant/examples_full_load
./run_cansim_test.sh
```

## 手动编译

```bash
g++ -O2 -std=c++17 \
    -I"${ASCEND_HOME_DIR}/x86_64-linux/include" \
    -I"${ASCEND_HOME_DIR}/vendors/custom_nn/op_api/include" \
    test_full_load_general.cpp \
    -L"${ASCEND_HOME_DIR}/x86_64-linux/lib64" \
    -L"${ASCEND_HOME_DIR}/x86_64-linux/devlib" \
    -L"${ASCEND_HOME_DIR}/vendors/custom_nn/op_api/lib" \
    -lascendcl -lnnopbase -lacl_op_executor -lcust_opapi \
    -Wl,-rpath,${ASCEND_HOME_DIR}/x86_64-linux/lib64:${ASCEND_HOME_DIR}/x86_64-linux/devlib:${ASCEND_HOME_DIR}/vendors/custom_nn/op_api/lib \
    -o test_full_load_general
```

## 运行仿真

```bash
cannsim record ./test_full_load_general -s Ascend950 --gen-report -o cansim_output
```

## 查看结果

### 查看测试日志

```bash
cat cansim_output/cannsim_*/cannsim.log | grep -A 10 "Test Case"
```

### 查看性能分析

1. 打开 Chrome 浏览器
2. 访问 `chrome://tracing`
3. 加载 `cansim_output/cannsim_*/report/trace_core0.json`

## API 参数说明

| 参数 | 类型 | 说明 |
|-----|------|------|
| x | aclTensor* | 输入张量 (FP16/BF16) |
| gamma | aclTensor* | 缩放参数 |
| betaOptional | aclTensor* | 可选偏移参数 (本示例为 nullptr) |
| epsilon | double | 防止除零的小值 (1e-6) |
| quantAlg | int64_t | 量化算法 (0: OCP, 1: cuBLAS) |
| roundModeOptional | char* | 舍入模式 ("rint") |
| dstType | int64_t | 目标类型 (35: FP8_E4M3FN, 36: FP8_E5M2) |
| yOut | aclTensor* | 输出张量 (FP8) |
| mxscaleOut | aclTensor* | MX scale 输出 (E8M0) |
| rstdOut | aclTensor* | 反标准差输出 (FP32) |

## 输出形状计算

### MX Scale 输出形状

```cpp
int64_t mxBlockNum = (N + 31) / 32;           // 块数量
int64_t mxscaleDim = (mxBlockNum + 1) / 2;    // 对齐后的维度
mxscaleOutShape = {H, mxscaleDim, 2};         // 最终形状
```

**示例:**
- N = 32: mxBlockNum = 1, mxscaleDim = 1, shape = [H, 1, 2]
- N = 64: mxBlockNum = 2, mxscaleDim = 1, shape = [H, 1, 2]
- N = 96: mxBlockNum = 3, mxscaleDim = 2, shape = [H, 2, 2]

## 性能优化建议

### 适用 Full Load 场景

- 输入数据量 < UB 容量 (通常 < 1MB)
- Batch size 较小 (≤ 8)
- Sequence length 适中 (≤ 128)

### 不适用场景

当数据量超过 UB 容量时，应考虑使用：
- **Split Axis General** (TilingKey=2000): 沿轴拆分处理
- **Full Load Optimize** (TilingKey=10000): 优化版本
- **Split Axis Optimize** (TilingKey=20000): 拆分优化版本

## 常见问题

### 1. Workspace Size 过大

**问题:** `workspaceSize` 超过预期 (如 > 100MB)

**原因:** Tiling 参数配置不当，导致计算错误

**解决:** 
- 检查输入形状是否合理
- 确保使用正确的 tiling key
- 验证 MX block size 配置

### 2. 仿真超时

**问题:** cansim 仿真超过 120 秒未完成

**原因:** 可能存在死循环或 workspace 配置问题

**解决:**
- 检查 kernel 日志中的循环次数
- 验证 tiling 数据的 blockFactor 参数
- 确认 workspace 分配成功

### 3. 类型不匹配

**问题:** `DTYPE_Y is not fp8` 错误

**原因:** 输出类型未正确设置为 FP8

**解决:**
- 确保 `dstType` 参数正确 (35 或 36)
- 检查 `yOut` 张量的数据类型

## 相关文档

- [aclnnRmsNormDynamicMxQuant API](../../../docs/aclnn_rms_norm_dynamic_mx_quant.md)
- [CANN Simulator 使用指南](../../../docs/zh/debug/cann_simulator.md)
- [Tiling 策略说明](../../../docs/tiling_strategy.md)

## 其他模板示例

- [Split Axis General](../examples_split_axis/) - 分轴通用模板
- [Full Load Optimize](../examples_full_load_opt/) - 全载优化模板
- [Split Axis Optimize](../examples_split_axis_opt/) - 分轴优化模板
