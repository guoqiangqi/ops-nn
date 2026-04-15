# ScatterAdd 算子说明

## 概述

ScatterAdd 算子使用 Ascend C 编程语言实现，基于 Atlas A2 训练系列产品。核心逻辑是将 `updates` 张量中的值累加到 `var` 张量中由 `indices` 指定的对应位置上。

## 数学表达式

```
var[indices[i]] += updates[i]
```

## 支持的数据类型

| 输入/输出 | 数据类型 | 说明 |
|---------|---------|------|
| var     | float32, float16, int32 | 被更新的全局变量张量 |
| indices | int32   | 索引张量 |
| updates | float32, float16, int32 | 提供更新值的张量 |
| var_out | float32, float16, int32 | 更新后的输出张量 |

## 支持的硬件

- Atlas A2 训练系列产品 (ascend910b)

## 目录结构

```
scatter_add/
├── CMakeLists.txt                      # 算子编译入口
├── examples/
│   └── test_aclnn_scatter_add.cpp       # aclnn 调用示例
├── op_host/                             # Host 侧实现
│   ├── CMakeLists.txt                   # Host 编译配置
│   ├── scatter_add_def.cpp              # 算子信息库
│   ├── scatter_add_infershape.cpp       # Shape 推导
│   ├── scatter_add_tiling.cpp           # Tiling 策略
│   └── config/ascend910b/
│       ├── scatter_add_binary.json      # 二进制配置
│       └── scatter_add_simplified_key.ini # 简化 key 配置
├── op_kernel/                          # Device 侧实现
│   ├── scatter_add.cpp                  # Kernel 入口
│   ├── scatter_add.h                    # Kernel 实现
│   ├── scatter_add_tiling_data.h       # Tiling 数据结构
│   └── scatter_add_tiling_key.h        # Tiling Key 定义
└── op_graph/                           # 图模式实现
    ├── CMakeLists.txt                  # 图模式编译配置
    └── scatter_add_proto.h              # 算子原型定义
```

## 编译部署

```bash
# 编译算子包
bash build.sh --pkg --soc=ascend910b --ops=scatter_add --experimental

# 安装
./build_out/cann-ops-nn-custom_linux-x86_64.run
```

## aclnn 调用示例

参考 `examples/test_aclnn_scatter_add.cpp`

## 核心设计

1. **硬件原子加**：使用 `SetAtomicAdd` 开启硬件原子加特性，解决多核并发写入冲突
2. **满核策略**：优先使用所有可用 AI Core 进行并行计算
3. **双缓冲**：启用双缓冲优化，掩盖数据搬运延迟
4. **32 Bytes 对齐**：遵循 Ascend C 内存对齐规范
