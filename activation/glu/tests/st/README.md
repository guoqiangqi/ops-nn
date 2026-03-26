# GLU 算子 ST 测试

## 概述

本目录包含 GLU（Gated Linear Unit）算子的系统测试（ST）代码，支持 Mock 和 Real 两种测试模式。

## 目录结构

```
glu/tests/st/
├── test_aclnn_glu.cpp      # ST 测试主程序
├── CMakeLists.txt           # CMake 构建配置
├── run.sh                   # 编译并执行测试脚本
├── testcases/               # 测试用例目录
│   └── glu_test_cases.csv   # 测试用例表（15 个用例）
└── README.md                # 本文档
```

## 测试模式

### Mock 模式

- **用途**：CPU Golden 验证，无需真实 NPU 设备
- **特点**：
  - 仅使用 CPU 计算 Golden 结果
  - 验证算子逻辑正确性
  - 快速验证测试代码
- **适用场景**：开发阶段、CI/CD 流水线

### Real 模式

- **用途**：真实 NPU 精度验证
- **特点**：
  - 调用真实 ACLNN 接口
  - 在 NPU 上执行算子
  - 与 CPU Golden 比对精度
- **适用场景**：最终验收、性能测试

## 快速开始

### Mock 模式测试

```bash
# 在 glu/tests/st/ 目录下执行
bash run.sh --mode mock
```

### Real 模式测试

```bash
# 1. 设置 CANN 工具包环境变量
export ASCEND_TOOLKIT_HOME=/path/to/ascend-toolkit

# 2. 执行测试
bash run.sh --mode real
```

## 测试用例覆盖

测试用例文件：`testcases/glu_test_cases.csv`

| 维度 | 覆盖范围 |
|------|---------|
| **数据类型** | float32, float16, bfloat16 |
| **Shape** | 小 (2,4,6), 中 (4,8,12), 大 (8,16,24) |
| **Dim** | 0, 1, -1 |
| **总用例数** | 15 |

## 测试结果

### Mock 模式测试结果

```
========================================
测试总结
========================================
总用例数: 15
通过: 15
失败: 0
通过率: 100.00%
========================================
```

### CPU Golden 自测

测试代码包含 3 个 CPU Golden 自测用例：
1. 简单 3D 张量，dim=0
2. 3D 张量，dim=1
3. 负数 dim

所有自测用例均通过。

## 精度标准

| 数据类型 | 相对误差 (rtol) | 绝对误差 (atol) |
|---------|----------------|----------------|
| float32 | 1e-5 | 1e-8 |
| float16 | 1e-3 | 1e-5 |
| bfloat16 | 1e-3 | 1e-5 |

## 开发完成标准

- [x] test_aclnn_glu.cpp 开发完成（含 CPU Golden、精度比对、测试用例）
- [x] CMakeLists.txt 配置完成（支持 Mock/Real 模式）
- [x] run.sh 脚本完成
- [x] Mock 模式编译通过
- [x] CPU Golden 自测通过
- [x] 测试用例覆盖率 100%（15/15）

## 下一步

等待算子代码就绪后，可执行 Real 模式测试进行 NPU 精度验收。

## 参考文档

- [GLU 算子文档](../../docs/aclnnGlu.md)
- [ST 测试开发指南](/.claude/skills/ascendc-custom-op-template/references/st-test-guide.md)
