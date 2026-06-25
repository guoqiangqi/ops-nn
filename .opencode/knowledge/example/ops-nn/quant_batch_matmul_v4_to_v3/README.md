# QuantBatchMatmulV4ToV3 示例说明

该示例用于学习 ops-nn 仓中“旧框架融合规则 → 新 PatternFusionPass + ES API”的迁移方式，重点覆盖：

- 单算子替换：`QuantBatchMatmulV4` 替换为 `QuantBatchMatmulV3`
- optional input 的 Pattern 构造
- 源/目标算子输入数量和顺序不一致时的输入重映射
- `MeetRequirements()` 中保留“不融合”场景
- `Replacement()` 中保留输入/输出 desc，并转换源/目标算子默认 attr
- CSV 参数化 UT 验证融合和跳过融合两类路径

## 目录

```text
quant_batch_matmul_v4_to_v3/
├── old_version/
│   ├── op_graph/fusion_pass/
│   │   ├── quant_batch_matmul_v4_to_v3_fusion_pass.cc
│   │   └── quant_batch_matmul_v4_to_v3_fusion_pass.h
│   └── tests/ut/op_graph/
│       └── quant_batch_matmul_v4_to_v3_fusion_pass_test.cpp
└── new_version/
    ├── op_graph/fusion_pass/
    │   ├── quant_batch_matmul_v4_to_v3_fusion_pass.cpp
    │   └── quant_batch_matmul_v4_to_v3_fusion_pass.h
    └── tests/ut/op_graph/
        ├── CMakeLists.txt
        ├── test_quant_batch_matmul_v4_to_v3_fusion_pass.cpp
        └── test_quant_batch_matmul_v4_to_v3_fusion_pass.csv
```

## 新版 pass 逻辑

### 常量和输入映射

新版实现先固定源算子 V4 和目标算子 V3 的 IR 输入 index：

- V4 有 2 个 required input 和 8 个 optional input。
- V3 有 6 个输入。
- `V4_V3_INDEX_MAP` 显式维护源/目标输入映射。

关键映射：

| V4 输入 | V3 输入 | 说明 |
| --- | --- | --- |
| `x1` | `x1` | 保持 |
| `x2` | `x2` | 保持 |
| `bias` | `bias` | V4 index 2 → V3 index 4 |
| `x1_scale` | `pertoken_scale` | V4 index 3 → V3 index 5 |
| `x2_scale` | `scale` | V4 index 4 → V3 index 2 |
| `x2_offset` | `offset` | V4 index 7 → V3 index 3 |

未映射的 V4 输入不会传给 V3，例如 `y_scale`、`x1_offset`、`y_offset`、`x2_table`。

### `Patterns()`

`Patterns()` 构造 9 个 pattern，用来覆盖 optional input 缺失 0 到 8 个的实际输入数量。

实现方式：

1. `CreateInputs<10>()` 创建完整 V4 输入数组。
2. 前 2 个 required input 保持非空。
3. 从第一个 optional input 开始连续置 `nullptr`。
4. 调用 `es::QuantBatchMatmulV4(...)` 时仍按 V4 IR 固定参数顺序传入。
5. `CaptureTensor` 捕获 V4 输出节点，供 `MeetRequirements()` 和 `Replacement()` 获取真实匹配节点。

这里要注意：Pattern 里的 `nullptr` 主要用于调整“可匹配输入数量”。框架不感知具体哪个 optional input 被置空，只检查最后非空输入数量是否匹配实际图。

### `MeetRequirements()`

`MeetRequirements()` 只负责判断是否需要替换，返回 `false` 表示保留 V4。

当前跳过两类场景：

1. V4 原生支持场景：
   - `x1 = DT_FLOAT8_E4M3FN`
   - `x2 = DT_FLOAT4_E2M1` 或 `DT_FLOAT`
   - `y = DT_BF16` 或 `DT_FLOAT16`

2. A8W8 G-B quant 场景：
   - `x1/x2 = DT_INT8`
   - `x1_scale/x2_scale = DT_FLOAT`
   - `y = DT_BF16`
   - `x1_scale` 维度数等于 `x1` 维度数，且 `x2_scale` 维度数等于 `x2` 维度数

其余匹配到的 V4 节点返回 `true`，进入 `Replacement()`。

### `Replacement()`

`Replacement()` 完成真实替换图构造：

1. 通过 `GetCapturedTensor()` 取到 V4 节点。
2. 遍历 `V4_V3_INDEX_MAP`。
3. 对每个存在的 V4 输入，用 `GetInputDesc(v4idx, desc) == GRAPH_SUCCESS` 判断输入是否存在。
4. replacement graph 的输入用连续 `CreateInput(index++)` 创建。
5. V3 ES API 调用仍按 V3 IR 固定输入顺序传参。
6. 从 V4 读取 `dtype`、`transpose_x1`、`transpose_x2`、`group_size`。
7. 将 V4 默认 `group_size = -1` 转成 V3 默认 `group_size = 0`。
8. 创建 `QuantBatchMatmulV3` 后，用 `UpdateInputDesc(v3idx, desc)` 恢复输入 desc。
9. 用 V4 输出 desc 更新 V3 输出 desc。
10. 使用 `REG_FUSION_PASS(...).Stage(CustomPassStage::kCompatibleInherited)` 注册在兼容旧框架阶段。

这个例子的关键是区分两个 index：

- `CreateInput(index++)` 是 replacement 子图边界输入的连续编号。
- `v3Input[v3idx]` 是目标算子固定 IR 输入位置。

二者不能混用。

该 pass 没有走通用 `InferShape()` 辅助函数，而是直接把 V4 输入/输出 desc 更新到 V3 节点上。迁移类似规则时，要根据注册阶段和目标算子推导能力选择“调用 InferShape”还是“手动保留 desc”，不要机械套一个模板。

## UT 逻辑

新版 UT 使用 CSV 参数化：

- CMake 通过 `configure_file` 复制 CSV，并注入 `QUANT_BATCH_MATMUL_V4_TO_V3_FUSION_PASS_CSV_PATH`。
- UT 读取 CSV，解析 dtype、bool、int、optional input 开关和期望结果。
- `BuildGraph()` 构造一个 V4 源图，按参数把不存在的 optional input 置 `nullptr`。
- `pass.Run(graph, passContext)` 调用真实 fusion pass。
- 测试检查：
  - 返回状态是否符合预期。
  - V4/V3 节点数量是否符合 `expect_fusion`。
  - 发生融合时，检查 V3 输入 dtype、输出 dtype、`dtype`、`transpose_x1`、`transpose_x2`、`group_size`。

CSV 中 4 个 case 覆盖：

| case | 预期 |
| --- | --- |
| INT8 x INT8，完整映射输入，`group_size = -1` | 融合，V4 → V3，`group_size` 转成 0 |
| FP8/FP4/BF16 V4 原生支持 | 不融合，返回 `GRAPH_NOT_CHANGED` |
| A8W8 G-B quant scale 维度匹配 | 不融合，返回 `GRAPH_NOT_CHANGED` |
| INT8 x INT8，带 per-token scale/offset，`group_size = 32` | 融合，attr 保持 32 |

## 迁移经验

- optional input 的 Pattern 构造关注输入数量，不需要枚举所有 optional input 组合。
- 判断实际图中 optional input 是否存在，用 `GetInputDesc(index, desc)`。
- 版本间输入不一致时，必须维护显式输入映射表。
- 目标 ES API 的输入顺序按目标 IR，不能按源 IR 或边界输入顺序直接传。
- 源/目标算子默认值不同的 attr 要在 `Replacement()` 中转换，并在 UT 中加专门 case。
- UT 不只看 `SUCCESS`，还要检查源节点消失、目标节点出现、输入 desc 和关键 attr 是否正确。
