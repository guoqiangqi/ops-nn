# Dynamic MX Quant Tail Axis FP8 - CANN Simulator 测试

本目录包含用于测试 `dynamic_mx_quant_tail_axis_fp8.h` kernel 的示例代码和仿真脚本。

## 测试覆盖场景

| 测试函数 | 输入类型 | 输出类型 | Scale算法 |
|---------|---------|---------|----------|
| FP8E4M3FN_FP16 | FP16 | FP8 E4M3FN | OCP (scaleAlg=0) |
| FP8E4M3FN_BF16 | BF16 | FP8 E4M3FN | OCP (scaleAlg=0) |
| FP8E5M2_FP16 | FP16 | FP8 E5M2 | OCP (scaleAlg=0) |
| FP8E5M2_BF16 | BF16 | FP8 E5M2 | OCP (scaleAlg=0) |
| FP8_cuBLAS | BF16 | FP8 E4M3FN | cuBLAS (scaleAlg=1) |

## 环境准备

### 1. 安装 CANN Toolkit

参考 [环境部署文档](../../../docs/zh/context/quick_install.md) 安装 CANN toolkit 包。

### 2. 设置环境变量

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
```

### 3. 验证 cannsim 工具

```bash
cannsim --help
```

## 快速开始

### 方式一：使用脚本自动执行

```bash
cd quant/dynamic_mx_quant/examples
chmod +x run_cansim_test.sh
./run_cansim_test.sh --soc=Ascend950 --vendor_name=custom
```

### 方式二：手动执行

#### 1. 编译算子包

```bash
cd /path/to/ops-nn
bash build.sh --pkg --soc=Ascend950 --vendor_name=custom --ops=dynamic_mx_quant
```

#### 2. 安装算子包

```bash
./build_out/cann-ops-quant-custom_linux-*.run --install
```

#### 3. 编译测试程序

```bash
mkdir -p build && cd build
g++ -O2 -std=c++17 \
    -I"${ASCEND_HOME_DIR}/include" \
    ../quant/dynamic_mx_quant/examples/test_dynamic_mx_quant_tail_axis_fp8.cpp \
    -L"${ASCEND_HOME_DIR}/lib64" \
    -lascendcl -lacl_op_compiler -lascendalog -lge_runner \
    -o test_dynamic_mx_quant_tail_axis_fp8
```

#### 4. 执行仿真

```bash
cannsim record ./test_dynamic_mx_quant_tail_axis_fp8 -s Ascend950 --gen-report
```

## 查看仿真结果

### 精度验证

仿真日志输出在 `cannsim_*/cannsim.log`，查看测试输出：

```bash
cat cannsim_*/cannsim.log | grep -A 20 "Test DynamicMxQuant"
```

预期输出示例：
```
=== Test DynamicMxQuant TailAxis FP8 E4M3FN with FP16 input ===
yOut first 10 values:
  yOut[0] = 0x38
  yOut[1] = 0x38
  ...
mxscaleOut values:
  mxscaleOut[0] = 0x80
  ...
```

### 性能分析

1. 打开 Chrome 浏览器，访问 `chrome://tracing`
2. 将生成的 `trace_core0.json` 文件拖入浏览器
3. 使用快捷键分析流水：
   - W: 放大
   - S: 缩小
   - A: 左移
   - D: 右移

### 流水字段说明

| 字段名 | 含义 |
|-------|------|
| VECTOR | 向量运算单元 |
| SCALAR | 标量运算单元 |
| Cube | 矩阵乘运算单元 |
| MTE1 | 数据搬运: L1 -> {L0A/L0B, UBUF} |
| MTE2 | 数据搬运: {DDR/GM, L2} -> {L1, L0A/B, UBUF} |
| MTE3 | 数据搬运: UBUF -> {DDR/GM, L2, L1} |
| FLOWCTRL | 控制流指令 |

## 文件说明

```
quant/dynamic_mx_quant/examples/
├── test_dynamic_mx_quant_tail_axis_fp8.cpp  # 测试代码
├── run_cansim_test.sh                       # 自动化仿真脚本
└── README.md                                # 本文档
```

## 参考

- [CANN Simulator 使用文档](../../../docs/zh/debug/cann_simulator.md)
- [aclnnDynamicMxQuant API 文档](../docs/aclnnDynamicMxQuant.md)
