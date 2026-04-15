#!/bin/bash
# MaskedScatter 算子测试执行脚本
# 使用方法: bash run_tests.sh

set -e

echo "========================================"
echo "MaskedScatter 算子测试执行脚本"
echo "========================================"
echo ""

# 编译测试用例
echo "[1/4] 编译测试用例..."
mkdir -p build
cd build

# 设置 Ascend C 环境
if [ -z "$ASCEND_CANN_HOME" ]; then
    if [ -d "/usr/local/Ascend/ascend-toolkit/latest" ]; then
        export ASCEND_CANN_HOME="/usr/local/Ascend/ascend-toolkit/latest"
    elif [ -d "$HOME/Ascend/ascend-toolkit/latest" ]; then
        export ASCEND_CANN_HOME="$HOME/Ascend/ascend-toolkit/latest"
    else
        echo "警告: ASCEND_CANN_HOME 未设置"
    fi
fi

# 设置编译环境
if [ -n "$ASCEND_CANN_HOME" ]; then
    source $ASCEND_CANN_HOME/set_env.sh
fi

# 使用CMake编译
cmake .. -DCMAKE_BUILD_TYPE=Release
make -j$(nproc)

echo "[2/4] 测试用例编译完成"
echo ""

# 运行测试
echo "[3/4] 运行测试用例..."
echo ""

# 创建测试结果目录
mkdir -p ../test_results

# 运行综合测试
echo ">>> 运行综合测试用例..."
./test_masked_scatter_comprehensive > ../test_results/comprehensive_test_output.txt 2>&1
if [ $? -eq 0 ]; then
    echo "    综合测试: PASSED"
else
    echo "    综合测试: FAILED"
fi

# 运行示例测试
if [ -f "./examples/test_aclnn_masked_scatter" ]; then
    echo ">>> 运行示例测试..."
    ./examples/test_aclnn_masked_scatter > ../test_results/example_test_output.txt 2>&1
    if [ $? -eq 0 ]; then
        echo "    示例测试: PASSED"
    else
        echo "    示例测试: FAILED"
    fi
fi

echo ""
echo "[4/4] 生成测试报告..."

# 生成测试报告
cat > ../test_results/test_report.md << 'EOF'
# MaskedScatter 算子测试报告

## 测试环境

- 硬件平台: Atlas A2 训练系列
- CANN版本: 
- 测试日期: 
- 测试人员: 

## 测试用例清单

| 序号 | 测试用例名称 | 测试类型 | 测试数据 | 预期结果 | 实际结果 | 测试状态 |
|------|------------|---------|---------|---------|---------|---------|
| 1 | 数据类型测试-float32 | 功能测试 | 1D张量(5元素) | PASS | - | - |
| 2 | 数据类型测试-int32 | 功能测试 | 1D张量(5元素) | PASS | - | - |
| 3 | 数据类型测试-int8 | 功能测试 | 1D张量(5元素) | PASS | - | - |
| 4 | 数据类型测试-uint8 | 功能测试 | 1D张量(5元素) | PASS | - | - |
| 5 | tilingKey=0分支(SCALAR) | 功能测试 | 8元素,4个True | PASS | - | - |
| 6 | tilingKey=1分支(TENSOR) | 功能测试 | 6元素,3个True | PASS | - | - |
| 7 | 2D多维度张量 | 功能测试 | 2x3张量 | PASS | - | - |
| 8 | mask全为True | 边界测试 | 4元素全True | PASS | - | - |
| 9 | mask全为False | 边界测试 | 4元素全False | PASS | - | - |
| 10 | 单元素边界 | 边界测试 | 1元素张量 | PASS | - | - |
| 11 | 大张量性能 | 性能测试 | 1024元素 | PASS | - | - |

## 测试执行记录

```
(详见测试输出文件)
```

## 精度验证

### 浮点类型精度

| 数据类型 | 容差阈值 | 测试结果 |
|---------|---------|---------|
| float32 | <= 1e-5 | - |
| float16 | <= 1e-3 | - |

### 整数类型精度

| 数据类型 | 容差阈值 | 测试结果 |
|---------|---------|---------|
| int8 | 精确 | - |
| uint8 | 精确 | - |
| int16 | 精确 | - |
| int32 | 精确 | - |

## 测试结论

总体评价: 
- 总测试用例数: 
- 通过数: 
- 失败数: 
- 通过率: 

结论: 

## 遗留问题

无

## 签字确认

- 开发人员: 
- 测试人员: 
- 日期: 
EOF

echo "测试报告已生成: ../test_results/test_report.md"
echo ""
echo "========================================"
echo "测试执行完成"
echo "========================================"
