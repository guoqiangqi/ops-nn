# ApplyCamePart3 需求规格

## 1. 背景与目标

将 A2 canndev 中的 `ApplyCamePart3` 迁移至 ops-nn 交付基线，为 Ascend 950 提供 arch35 RegBase 实现。迁移必须保持公开输入、输出、属性和数学语义一致，并满足交付仓库的注册、二进制、测试和文档规范。

## 2. 接口契约

| 类别 | 名称 | dtype | shape | 说明 |
|---|---|---|---|---|
| 输入 | `u` | float32 | `[N, M]` | 待裁剪更新量 |
| 输入 | `m` | float16/float32/bfloat16 | `[N, M]` | 一阶矩输入 |
| 输入 | `eps` | float32 | `[1]` | 统计量偏置 |
| 输入 | `beta1` | float32 | `[1]` | 一阶矩系数 |
| 输入 | `clip_threshold` | float32 | `[1]` | 裁剪阈值 |
| 输入 | `sum_square_u` | float32 | `[1]` | 全局平方和 |
| 可选输入 | `global_shape` | int64 | `[2]` | 全局 `[N, M]`；缺省时使用本地 shape |
| 属性 | `use_first_moment` | bool | 标量 | 默认 false |
| 输出 | `m` | 与输入 `m` 相同 | `[N, M]` | 更新或透传的一阶矩 |
| 输出 | `sum_u_r` | float32 | `[N]` | `stat` 的行和 |
| 输出 | `sum_u_c` | float32 | `[M]` | `stat` 的列和 |
| 输出 | `sum_u_rc` | float32 | `[1]` | `stat` 的总和 |

所有 Tensor 使用 ND format。`N`、`M` 必须大于 0；不支持空 Tensor。`global_shape` 按 A2 契约表示原始 `[N, M]`，调用方通常应传入正维度值。

## 3. 数学语义

```text
G = global_shape if supplied else [N, M]
s = sum_square_u / (G[0] * G[1]) / clip_threshold
u_hat = u / max(1, s)
m_new = beta1 * m + (1 - beta1) * u_hat
stat = (u_hat - m_new)^2 + eps
```

- `use_first_moment=true`：输出 `m = cast(m_new, dtype(input m))`。
- `use_first_moment=false`：输出 `m = input m`；`stat` 仍基于 `m_new` 计算。
- 三个统计输出均使用 FP32 计算和累加。
- 裁剪的标量分支严格沿用 A2 kernel：仅当 `s > 1` 时采用 `s`，否则采用 1；因此 `clip_threshold=0` 等 IEEE 特殊值不在 host 侧拒绝。

## 4. 产品与接口边界

- 支持：Ascend 950 / DAV_3510，GE 图模式，以及 CANN 已有的实验性
  `aclnnApplyCamePart3` ABI。本仓使用 `aclnn_exclude` 避免重复生成同名接口，
  不代表排除 ACLNN 调用。
- A2/A3 实现由 canndev 分别注册 `ascend910b` 和 `ascend910_93`；本仓新增
  Ascend 950 实现，保持同一 ACLNN ABI 的算法和参数排列。
- 不支持：AICPU、空 Tensor、非 ND format、rank 非 2 的矩阵。
- host 侧只校验 Tensor 的 dtype 和 shape，不读取 device Tensor 的数值；`global_shape` 和四个标量按 A2 的 FP32/IEEE 行为在 kernel 中执行。
- ACLNN 的 `sum_u_rc` 输出 shape 为 `[1]`。Ascend 950 真机验证中 `[1]`
  能正常执行，而零维标量 `[]` 在 `GetWorkspaceSize` 阶段返回参数错误。

## 5. 非功能要求

- 使用 RegBase 编程模型和 arch35 目录结构。
- 64 个 FP32 元素为向量基本粒度，尾块必须通过 mask 和 DataCopyPad 安全处理。
- kernel 入口调用 `ENABLE_DETERMINISTIC()` 并使用 schedule mode 1；每个局部累加地址只由一个 producer 写入，多核 partial 采用固定 producer 次序合并。
- workspace 计算必须做溢出检查，并保留 16 MiB 系统 workspace。
- 三种 `m` dtype、两种切分方向、可选输入和属性双分支均须覆盖。

## 6. 验收条件

1. Ascend 950 的三个 dtype kernel 均编译成功。
2. host infer-shape/dtype 与 tiling UT 全部通过。
3. 标准 `tests/assets/golden.py` 可被TTK注册发现，核心公式使用PyTorch Tensor组合实现，golden单元测试全部通过。
4. TTK release-binary泛化不少于800条，覆盖三种dtype、行/列切分、尾块、可选输入、属性和标量边界。
5. package生成成功；Ascend 950上`m`输出精度满足float32 `1e-4`、float16 `1e-3`、bfloat16 `4e-3`，三个统计输出满足`1e-4`；内存越界检查通过。
6. Ascend 950 上 `aclnnApplyCamePart3` 通路不少于 50 条合法用例，覆盖三种
   `m` dtype、行/列边界、可选 `global_shape` 和属性双分支，四个输出均通过公式校验。
7. GEIR发布二进制通路不少于50条，每条完成四输出三方cross-check，并产出有效XPU耗时字段。
8. 独立三方精度不少于100条，GPU存在时以TTK `cross_check` L1作为正式判据，不使用dtype is-close诊断兜底。
9. 跨设备性能不少于200条，GPU使用`torch.compile(fullgraph=True)`且计时排除编译和预热。

实测中第8项的严格L1为380/416 PASS、36/416 FAIL，因此当前算子整体正式验收结论为**FAIL**。
