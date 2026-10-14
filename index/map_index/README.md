# MapIndex

## 功能说明

MapIndex 用于根据输入张量的层级索引关系计算映射索引，输出为 0 维标量（INT32）。

根据 `x`（输入索引）、`data_seq`（数据序列）和可选的 `level_index`（层级索引）之间的层级关系，映射出目标索引值。可选属性 `transpose` 控制索引的排列方向。

## 产品支持情况

- <term>Ascend 950PR&950DT系列产品</term>：支持
- <term>Atlas A3系列产品</term>：支持

## 算子原型

| 参数 | 输入/输出 | 数据类型 | 格式 | 必选/可选 |
|------|----------|---------|------|----------|
| x | 输入 | INT32 | ND | 必选 |
| data_seq | 输入 | INT32 | ND | 必选 |
| level_index | 输入 | INT32 | ND | 可选 |
| y | 输出 | INT32 | ND | 必选 |

**属性：**

| 属性名 | 类型 | 默认值 | 说明 |
|--------|------|--------|------|
| transpose | Bool | false | 控制索引排列方向 |

## 约束说明

- `x`：1 维 Tensor，长度范围 [1, 24000]（DAV_3510 平台）或 [1, 400]（其他平台）
- `data_seq`：1 维 Tensor，长度须为 `x` 长度的整数倍，且 `data_seq_length / x_length <= 256`（DAV_3510）或 `<= 100`（其他平台）
- `level_index`（可选）：1 维 Tensor，长度须等于 `data_seq_length / x_length`
- `x` 和 `data_seq` **不支持动态 shape**（未知维 -1 / 未知秩 -2 会被拒绝）
- `level_index` 为未知维（-1）或未知秩（-2）时，DAV_3510 平台跳过长度校验
- 输出 `y`：0 维标量 Tensor，数据类型为 INT32

## 接口说明

本算子仅通过图模式（GE）调用，不提供 aclnn 两段式接口。如需在图中使用，请参考 [examples](examples/) 中的示例代码。

## 目录结构

```
map_index/
├── CMakeLists.txt              # 构建配置
├── README.md                   # 本文档
├── examples/                   # GE 图模式示例
│   └── test_geir_map_index.cpp
├── op_graph/                   # 原型定义
│   └── map_index_proto.h
├── op_host/                    # host 侧实现
│   ├── map_index_def.cpp       # 算子定义（注册）
│   └── map_index_infershape.cpp  # shape/dtype 推导
├── op_kernel/                  # kernel 实现
│   └── ...
└── tests/                      # UT 测试
    └── ut/
        └── op_host/
            └── test_map_index_infershape.cpp
```

## 贡献

如您想要贡献该算子的 Ascend C 实现，请参考[贡献流程](../../CONTRIBUTING.md)。
