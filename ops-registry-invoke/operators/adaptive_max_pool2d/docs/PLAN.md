# AdaptiveMaxPool2D 迭代执行计划

## 修订记录

| 版本 | 修订内容 | 修订时间 | 修订人(gitId) |
|-----|---------|---------|-------|
| v1.0 | 初始版本 | 2026-05-16 | CANNBot |

## 迭代一穿刺列表

> 单 dtype (fp16)，验证核心搬运-规约-搬出流水线

| 任务类型 | TilingKey | Dtype | IdxType | 切分路径 | 验证目标 |
|---------|-----------|-------|---------|---------|---------|
| 主线 | D_T_X=half, IDX_TYPE=0 | fp16 | int32 | NO_SPLIT | 基础流水线：NDDMA搬入 -> ComputeMax规约 -> 批量搬出 |
| 穿刺1 | D_T_X=half, IDX_TYPE=0 | fp16 | int32 | SPLIT_H | H轴切分：跨切片历史结果比较更新 |
| 穿刺2 | D_T_X=half, IDX_TYPE=0 | fp16 | int32 | SPLIT_W | W轴切分：极端大窗口逐行处理 |
| 穿刺3 | D_T_X=half, IDX_TYPE=0 | fp16 | int32 | NO_SPLIT(上采样) | 上采样场景：H_out > H_in，窗口可能退化为1x1 |

**并行要求**：主线 + 穿刺1 + 穿刺2 + 穿刺3 必须同一次响应发起

### 迭代一验证 shape 规格

| 用例 | input shape | output_size | 预期切分模式 | 验证点 |
|------|------------|-------------|-------------|--------|
| 基础 | (2, 3, 8, 8) | (4, 4) | NO_SPLIT | 正常下采样 |
| 小窗口 | (1, 1, 4, 4) | (2, 2) | NO_SPLIT | 最小有效输入 |
| 大窗口H切分 | (1, 1, 256, 256) | (1, 1) | SPLIT_H | 全局最大池化，窗口=256x256 |
| 大窗口W切分 | (1, 1, 512, 512) | (1, 1) | SPLIT_W | 极大窗口 |
| 上采样 | (1, 1, 4, 4) | (8, 8) | NO_SPLIT | H_out>H_in，窗口1x1 |
| 等大小 | (1, 1, 7, 7) | (7, 7) | NO_SPLIT | H_out=H_in，窗口1x1 |
| 多核 | (8, 64, 16, 16) | (4, 4) | NO_SPLIT | 多核并行 + 负载均衡 |

### 迭代一交付件

| 交付件 | 文件路径 | 说明 |
|--------|---------|------|
| TilingData | `op_kernel/arch35/adaptive_max_pool2d_tiling_data.h` | 数据结构定义 |
| TilingKey | `op_kernel/arch35/adaptive_max_pool2d_tiling_key.h` | 模板参数（仅 fp16+int32） |
| Tiling 实现 | `op_host/arch35/adaptive_max_pool2d_tiling.cpp` | Host 侧切分逻辑 |
| 算子定义 | `op_host/adaptive_max_pool2d_def.cpp` | OpDef 注册 |
| InferShape | `op_host/adaptive_max_pool2d_infershape.cpp` | 输出 shape 推导 |
| Kernel 入口 | `op_kernel/adaptive_max_pool2d_arch35.cpp` | 单 TilingKey 入口 |
| Kernel 父类 | `op_kernel/arch35/adaptive_max_pool2d_base.h` | NDDMA搬运 + 批量搬出 + 窗口计算 |
| Kernel 子类 | `op_kernel/arch35/adaptive_max_pool2d.h` | ComputeMax VF 规约 |
| Tiling UT | `tests/ut/op_host/test_adaptive_max_pool2d_tiling.cpp` | Tiling 参数验证 |
| ST L0 | `tests/st/` | fp16 基础 shape 精度验证 |

## 迭代二整合目标

整合迭代一全部 TilingKey（D_T_X=half, IDX_TYPE=0），确保三种切分路径（NO_SPLIT / SPLIT_H / SPLIT_W）和上采样场景全部通过。

## 迭代二穿刺列表

> 验证迭代三需要的多 dtype 和多 indices dtype 支持

| 任务类型 | 验证目标 | Dtype | IdxType | 说明 |
|---------|---------|-------|---------|------|
| 穿刺1 | bf16 精度提升 | bfloat16 | int32 | 验证 DIST_UNPACK + Cast 提升 float 精度路径 |
| 穿刺2 | fp32 直接计算 | float32 | int32 | 验证 float32 路径 |
| 穿刺3 | int64 索引 | float16 | int64 | 验证 int64 索引输出路径 |
| 穿刺4 | NaN 处理 | float16 | int32 | 验证包含 NaN 输入时的三阶段规约语义 |
| 穿刺5 | 3D 输入 | float16 | int32 | 验证 (C, H, W) 3D 输入路径（N=1 展开） |

### 迭代二验证 shape 规格

| 用例 | input shape | output_size | dtype | idx_type | 验证点 |
|------|------------|-------------|-------|----------|--------|
| bf16 基础 | (2, 3, 8, 8) | (4, 4) | bfloat16 | int32 | bf16 -> float 提升 |
| fp32 基础 | (2, 3, 8, 8) | (4, 4) | float32 | int32 | float32 直接计算 |
| int64 索引 | (2, 3, 8, 8) | (4, 4) | float16 | int64 | int64 索引输出 |
| 含 NaN | (1, 1, 4, 4) 带 NaN | (2, 2) | float16 | int32 | NaN 传播 + 最后 NaN 位置 |
| 3D 输入 | (3, 8, 8) | (4, 4) | float16 | int32 | 3D 输入路径 |
| 全 NaN | (1, 1, 4, 4) 全 NaN | (2, 2) | float16 | int32 | 全 NaN 窗口处理 |

## 迭代三全覆盖目标

> 整合迭代二穿刺结果 -> 全功能覆盖

| 覆盖维度 | 内容 | 说明 |
|---------|------|------|
| 全 dtype | float16, bfloat16, float32 | 3 种输入数据类型 |
| 全 idx dtype | int32, int64 | 2 种索引输出类型 |
| 全切分路径 | NO_SPLIT, SPLIT_H, SPLIT_W | 3 种切分模式 x 全 dtype |
| 上采样 | H_out > H_in, W_out > W_in | 窗口退化为 1x1 |
| 边界 case | H_out=1,W_out=1 (全局池化); H_out=H_in (恒等); 3D输入; 空 tensor | 特殊场景 |
| NaN 处理 | 含 NaN、全 NaN、全 -inf、多个相同最大值 | PyTorch 语义兼容 |
| 多核 | 大 batch + 大 channel | 多核负载均衡验证 |

### 迭代三交付件

| 交付件 | 说明 |
|--------|------|
| 全 TilingKey | 6 种组合 (3 dtype x 2 idx_type) |
| L0 API | `op_api/adaptive_max_pool2d.h/.cpp` |
| L2 API | `op_api/aclnn_adaptive_max_pool2d.h/.cpp` |
| 图模式 | `op_graph/adaptive_max_pool2d_proto.h` |
| 调用示例 | `examples/test_aclnn_adaptive_max_pool2d.cpp` |
| 完整 UT | Tiling 全分支 + API 层 UT |
| 完整 ST | 全 dtype + 全 idx_type + 全切分路径 + 边界 + NaN |
| README | `README.md` 算子说明 |

## 穿刺结果判定

| 状态 | 处理 |
|------|------|
| 通过 | 复用代码，进入下一迭代 |
| 部分成功 | 分析失败原因，参考已通过逻辑修复，同迭代内重试 |
| 失败 | 记录根因到 LOG.md，下一迭代重做；若涉及 API 不可用则升级为风险项 |

### 关键判定标准

| 维度 | 通过标准 |
|------|---------|
| output 精度 | MERE < Threshold, MARE < 10*Threshold (见 REQUIREMENTS 4.4) |
| indices 正确性 | 二进制一致（多最大值时 output[indices] == golden_output） |
| 切分正确性 | SPLIT_H / SPLIT_W 路径下与 NO_SPLIT 小窗口结果一致 |
| NaN 语义 | 含 NaN 时输出 NaN，索引为最后一个 NaN 位置 |
| 多核一致性 | 不同核数下结果一致 |
