# RmsNormDynamicMxQuant FP8 Example

本目录包含用于测试 `rms_norm_dynamic_mx_quant` kernel 的示例代码，专门测试 FP8 量化场景。

## 算子说明

`rms_norm_dynamic_mx_quant` 是一个组合算子，将 RMS Normalization 和 MX 动态量化组合在一起。

### 计算公式

1. RMS Norm:
   ```
   rstd = 1 / sqrt(mean(x^2) + epsilon)
   x_norm = x * rstd
   y = x_norm * gamma
   ```

2. MX Quant (FP8):
   - 计算每个 block 的最大值
   - 计算缩放因子 (scale)
   - 将数据量化到 FP8 格式 (E4M3FN 或 E5M2)

## 测试场景

| 输入类型 | 输出类型 | 量化算法 | Axis |
|---------|---------|----------|------|
| FP16 | FP8 E4M3FN | OCP | -1 (尾轴) |
| BF16 | FP8 E4M3FN | OCP | -1 (尾轴) |

## 环境准备

```bash
source /home/zzz/Ascend/cann-9.0.0/set_env.sh
source /home/zzz/Ascend/cann-9.0.0/vendors/custom_nn/vendors/custom_nn/bin/set_env.bash
```

## 快速开始

```bash
cd norm/rms_norm_dynamic_mx_quant/examples
./run_cansim_test.sh
```

## 手动编译

```bash
g++ -O2 -std=c++17 \
    -I"${ASCEND_HOME_DIR}/x86_64-linux/include" \
    -I"${ASCEND_HOME_DIR}/vendors/custom_nn/vendors/custom_nn/op_api/include" \
    test_rms_norm_dynamic_mx_quant_fp8.cpp \
    -L"${ASCEND_HOME_DIR}/x86_64-linux/lib64" \
    -L"${ASCEND_HOME_DIR}/x86_64-linux/devlib" \
    -L"${ASCEND_HOME_DIR}/vendors/custom_nn/vendors/custom_nn/op_api/lib" \
    -lascendcl -lnnopbase -lacl_op_executor -lcust_opapi \
    -Wl,-rpath,${ASCEND_HOME_DIR}/x86_64-linux/lib64:${ASCEND_HOME_DIR}/x86_64-linux/devlib:${ASCEND_HOME_DIR}/vendors/custom_nn/vendors/custom_nn/op_api/lib \
    -o test_rms_norm_dynamic_mx_quant_fp8
```

## 运行仿真

```bash
cannsim record ./test_rms_norm_dynamic_mx_quant_fp8 -s Ascend950 --gen-report -o cansim_output
```

## 查看结果

### 精度验证

```bash
cat cansim_output/cannsim_*/cannsim.log | grep -A 20 "Test RmsNorm"
```

### 性能分析

1. 打开 Chrome 浏览器
2. 访问 `chrome://tracing`
3. 加载 `cansim_output/cannsim_*/report/trace_core0.json`

## API 参数说明

| 参数 | 类型 | 说明 |
|-----|------|------|
| x | aclTensor* | 输入张量 |
| gamma | aclTensor* | 缩放参数 |
| betaOptional | aclTensor* | 可选偏移参数 |
| epsilon | double | 防止除零的小值 |
| quantAlg | int64_t | 量化算法 (0: OCP, 1: cuBLAS) |
| roundModeOptional | char* | 舍入模式 |
| dstType | int64_t | 目标类型 (42: FP8_E4M3FN, 43: FP8_E5M2) |
| yOut | aclTensor* | 输出张量 |
| mxscaleOut | aclTensor* | MX scale 输出 |
| rstdOut | aclTensor* | 反标准差输出 |

## 参考文档

- [aclnnRmsNormDynamicMxQuant API](../../../docs/aclnn_rms_norm_dynamic_mx_quant.md)
- [CANN Simulator 使用指南](../../../docs/zh/debug/cann_simulator.md)
