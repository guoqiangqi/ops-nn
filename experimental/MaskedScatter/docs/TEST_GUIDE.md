# MaskedScatter 算子测试步骤指导文档

## 一、测试环境准备

### 1.1 硬件要求

- Atlas A2 训练系列产品
- 开发服务器/主机

### 1.2 软件依赖

| 软件 | 版本要求 | 说明 |
|------|---------|------|
| CANN | >= 8.0.RC1 | 昇腾计算架构 |
| GCC/G++ | >= 7.3.0 | C++编译器 |
| CMake | >= 3.10 | 构建工具 |

### 1.3 环境变量配置

```bash
# 设置CANN环境变量
export ASCEND_CANN_HOME=/usr/local/Ascend/ascend-toolkit/latest
source $ASCEND_CANN_HOME/set_env.sh

# 设置编译工具链
export PATH=$ASCEND_CANN_HOME/bin:$PATH
export LD_LIBRARY_PATH=$ASCEND_CANN_HOME/lib64:$LD_LIBRARY_PATH
```

---

## 二、编译算子

### 2.1 进入算子工程目录

```bash
cd /path/to/MaskedScatter
```

### 2.2 创建编译目录

```bash
mkdir -p build
cd build
```

### 2.3 配置并编译

```bash
# 配置CMake
cmake .. -DCMAKE_BUILD_TYPE=Release

# 编译
make -j$(nproc)
```

### 2.4 验证编译结果

```bash
# 检查生成的可执行文件
ls -la build/examples/test_aclnn_masked_scatter
ls -la build/tests/ut/test_masked_scatter_comprehensive
```

---

## 三、执行测试

### 3.1 运行综合测试用例

```bash
cd build/tests/ut
./test_masked_scatter_comprehensive
```

**预期输出**:
```
=================================================
MaskedScatter 算子综合测试
=================================================
ACL初始化成功

[Test float32] float32 数据类型测试
  [PASSED]

[Test int32] int32 数据类型测试
  [PASSED]

...

=================================================
测试结果: 11/11 通过
=================================================
```

### 3.2 运行示例测试

```bash
cd build/examples
./test_aclnn_masked_scatter
```

**预期输出**:
```
MaskedScatter result:
  y[0] = 10.0000  (expected 10.0000)
  y[1] = 2.0000  (expected 2.0000)
  y[2] = 20.0000  (expected 20.0000)
  y[3] = 4.0000  (expected 4.0000)
  y[4] = 30.0000  (expected 30.0000)
Test PASSED
```

---

## 四、测试用例说明

### 4.1 测试用例清单

| 序号 | 测试用例 | 说明 | tilingKey |
|------|---------|------|-----------|
| 1 | 数据类型测试-float32 | 验证float32类型计算正确性 | TENSOR(1) |
| 2 | 数据类型测试-int32 | 验证int32类型计算正确性 | TENSOR(1) |
| 3 | 数据类型测试-int8 | 验证int8类型计算正确性 | TENSOR(1) |
| 4 | 数据类型测试-uint8 | 验证uint8类型计算正确性 | TENSOR(1) |
| 5 | tilingKey=0分支(SCALAR) | 验证updates为标量时正确性 | SCALAR(0) |
| 6 | tilingKey=1分支(TENSOR) | 验证updates为张量时正确性 | TENSOR(1) |
| 7 | 2D多维度张量 | 验证多维度张量处理 | TENSOR(1) |
| 8 | mask全为True | 验证全True mask处理 | TENSOR(1) |
| 9 | mask全为False | 验证全False mask处理 | TENSOR(1) |
| 10 | 单元素边界 | 验证最小规模输入 | TENSOR(1) |
| 11 | 大张量性能 | 验证大规模数据处理 | TENSOR(1) |

### 4.2 精度验收标准

| 数据类型 | 精度要求 | 测试判定 |
|---------|---------|---------|
| float32 | 最大绝对误差 <= 1e-5 | PASS |
| float16 | 最大绝对误差 <= 1e-3 | PASS |
| int8/uint8/int16/int32 | 精确匹配 | PASS |

---

## 五、测试结果记录

### 5.1 执行测试并记录结果

```bash
# 创建测试结果目录
mkdir -p test_results

# 运行测试并保存输出
./test_masked_scatter_comprehensive > test_results/test_output.txt 2>&1

# 查看测试通过数量
grep "测试结果" test_results/test_output.txt
```

### 5.2 常见问题排查

| 问题现象 | 可能原因 | 解决方法 |
|---------|---------|---------|
| aclInit failed | ACL环境未正确配置 | 检查CANN安装和set_env.sh |
| aclrtSetDevice failed | 设备被占用或不存在 | 检查设备状态 |
| GetWorkspaceSize failed | 输入参数错误 | 检查输入张量参数 |
| 精度测试失败 | 计算结果不准确 | 检查算子实现逻辑 |

### 5.3 测试报告模板

```markdown
# MaskedScatter 算子测试报告

## 测试环境
- 硬件: Atlas A2 训练系列
- CANN版本: 
- 测试日期: 

## 测试结果
- 总测试用例: 11
- 通过: 
- 失败: 
- 通过率: 

## 详细结果
| 测试用例 | 状态 | 备注 |
|---------|------|------|
| ... | PASS/FAIL | |

## 结论
- 精度: 符合/不符合验收标准
- 功能: 正常/异常

## 签字
- 测试人员: 
- 日期: 
```

---

## 六、注意事项

1. **执行顺序**: 必须先编译成功，才能运行测试
2. **设备状态**: 确保Atlas设备正常可用
3. **环境变量**: 确保CANN环境变量正确设置
4. **结果验证**: 所有测试用例必须通过才能认为算子开发完成
5. **性能测试**: 大张量测试用于验证多核并行和数据分块是否正常工作

---

## 七、联系方式

如有问题，请联系：
- 算子开发负责人: [姓名]
- 邮箱: [邮箱]
