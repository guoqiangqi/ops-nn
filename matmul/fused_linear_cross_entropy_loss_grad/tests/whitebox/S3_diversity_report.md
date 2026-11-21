# S3 多样性报告 — fused_linear_cross_entropy_loss_grad

## Agent Summary

| 字段 | 值 |
|---|---|
| cases | 48 |
| paths | 24 |
| params | 5 |
| warnings | 0 |
| warning_items | none |

## 结论

**PASS** — 所有参数均有多样性覆盖。

## 基本信息

| 指标 | 值 |
|---|---|
| 用例总数 | 48 |
| 路径数 | 24 |
| Tiling Key 数 | 8 |
| reachable | 48 |

## 路径覆盖

### 可达路径（8 条）

0, 1, 2, 3, 4, 5, 6, 7

### Tiling 可达 / Kernel 不可达（0 条）

无

### Kernel Orphan（0 条）

无

## 参数多样性

| 参数 | 去重数 | 类型 | 范围 |
|---|---|---|---|
| bt | 35 | int | [0, 2048] |
| h | 35 | int | [0, 7528] |
| idxDtype | 2 | str | DT_INT32, DT_INT64 |
| inDtype | 2 | str | DT_BF16, DT_FLOAT16 |
| memSave | 2 | str | False, True |

## 路径分布

| 指标 | 值 |
|---|---|
| 路径数 | 24 |
| 最小 witness | 1 |
| 最大 witness | 3 |
| 平均 witness | 2.0 |
