# renorm 算子迭代执行计划

## 迭代一：骨架搭建

**目标**：单 TilingKey 骨架 + 验证其他 TilingKey 分支

### 主线代码 (A1-Main)

- 实现 TilingKey=1 的骨架（p > 0 且 p != inf，dim == last_dim，FP32）
- 包含：op_host Tiling 计算、op_kernel 基础计算流程、op_api 两段式接口
- 验证：编译通过 + 基础 shape 精度测试通过

### 穿刺验证 (A1-P)

| 穿刺编号 | 场景 | TilingKey | dtype | dim | 目标 |
|----------|------|-----------|-------|-----|------|
| P-01 | p=2, 子张量小([1M,2],dim=0), FP32 | 0 | FP32 | 0 | 验证批处理模式：大量小子张量合并 tile |
| P-02 | p=2, 子张量大([2,1M],dim=0), FP32 | 1 | FP32 | 0 | 验证分 chunk 模式：大子张量分 chunk 归约 |
| P-03 | p=2, 子张量适中([128,64],dim=0), FP16 | 2 | FP16 | 0 | 验证 FP16 精度转换 + 子张量适中单次处理 |
| P-04 | p=2, 3D张量([2,3,4],dim=1), BF16 | 2 | BF16 | 1 | 验证 BF16 + 3D 多轴归约 |
| P-05 | p=0, dim=0, FP32 | 3 | FP32 | 0 | 验证 0-范数（非零值计数） |
| P-06 | p=inf, dim=0, FP32 | 4 | FP32 | 0 | 验证 inf-范数（绝对值最大） |
| P-07 | maxNorm=0, FP32 | 5 | FP32 | -1 | 验证 maxNorm=0 直接输出零 |

### B 任务

- L0 标准用例开发（基础 shape + 单 dtype）
- C++ ST 测试工程搭建

### A2 任务

- op_host 核心路径 UT（Tiling 计算、参数校验）

## 迭代二：策略整合

**目标**：多 TilingKey 整合 + 验证迭代三难点

### 主线代码 (A1-Main)

- 整合迭代一穿刺结果 → 多 TilingKey 实现
- 添加 FP16/BF16 精度转换策略
- 添加非连续 Tensor 支持
- 添加 p=0/p=inf/maxNorm=0 分支

### 穿刺验证 (A1-P)

| 穿刺编号 | 场景 | 目标 |
|----------|------|------|
| P-07 | 非连续 Tensor | 验证 strides 处理 |
| P-08 | 大 shape (dim轴 > UB容量) | 验证分 chunk 归约 |
| P-09 | 3D/4D/5D shape | 验证高维处理 |

### B 任务

- C++ 多 shape 用例开发

### A2 任务

- Tiling 分支 UT 覆盖

## 迭代三：全量覆盖

**目标**：全功能实现

### 主线代码 (A1-Main)

- 整合迭代二穿刺结果 → 全功能实现
- 优化 Double Buffer 流水
- 补齐所有边界处理

### B 任务

- C++ 全 dtype + 边界 + 广播用例

### A2 任务

- 全覆盖 UT（所有 TilingKey + dtype 组合）

## 穿刺结果判定规则

| 判定 | 条件 |
|------|------|
| 通过 | NPU 上精度测试 rtol/atol 达标 |
| 失败 | NPU 上精度不达标 / 编译失败 / 运行崩溃 |
| Mock | 仅 CPU Mock 通过（需标注，不计为 NPU 验证） |
