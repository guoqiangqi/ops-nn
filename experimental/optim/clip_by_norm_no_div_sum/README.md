# ClipByNormNoDivSum (experimental)

## 概述

`ClipByNormNoDivSum` 是 TensorFlow 图融合阶段产生的子结构 —— 注释见上游 op_proto
(`elewise_calculation_ops.h`)："Confuse select, maximum, greater and sqrt"。
本算子把 `sqrt(where(x > g0, x, s1))` 与 `where(x > g0, sqrt(...), x)`、
`max(_, m1)` 等 element-wise 原语融合成一个 kernel，省掉中间 tensor。

**本实现**：从独立算子工程 `lt-ClipByNormNoDivSum` 迁入（评估 10/10 PASS，geomean
speedup 1.08x over DSL reference）；首版只落地 `ascend950` / `ascend910b` 目标。

## 数学表达

```
tmp1 = where(x > greater_zeros, x,    select_ones)
tmp2 = sqrt(tmp1)
tmp3 = where(x > greater_zeros, tmp2, x)
y    = max(tmp3, maximum_ones)
```

等价 numpy：

```python
select_result  = np.where(x > greater_zeros, x,             select_ones)
sqrt_result    = np.sqrt(select_result)
select1_result = np.where(x > greater_zeros, sqrt_result,   x)
y              = np.maximum(select1_result, maximum_ones)
```

## 接口

| 位置 | 名称 | dtype | format | 备注 |
|------|------|-------|--------|------|
| Input 0 | `x`             | float16 / float32 | ND | 主张量 |
| Input 1 | `greater_zeros` | float16 / float32 | ND | 比较阈值 |
| Input 2 | `select_ones`   | float16 / float32 | ND | 第一条 select 分支 |
| Input 3 | `maximum_ones`  | float16 / float32 | ND | max 下限 |
| Output 0 | `y`            | float16 / float32 | ND | 同 x shape / dtype |

四路输入支持逐元素 broadcast，L1 层要求调用方把各 input 广播到同一 storage shape
（见 `op_host/clip_by_norm_no_div_sum_infershape.cpp`）。

## 实现要点

- **Kernel (op_kernel/)**：`KernelClipByNormNoDivSum<T>` 模板，单路 DAG
  `Compare -> Select -> Sqrt -> Select -> Max`；fp16 路径先 Cast 到 fp32 再跑
  完整算法（Sqrt 在 fp16 域会有 0.1% 级别的相对误差漂移）。
- **Tiling**：4096 elements / tile；fp16 UB 占用 ~152 KB（< 192 KB），fp32
  UB 占用 ~112 KB。`pivot` 分核策略让前 `pivot` 个核处理 `basePerCore + 1` 元素，
  其余处理 `basePerCore`，保证核间负载差 <=1 个元素。
- **256B Compare/Select 对齐**：CopyIn 先 `Duplicate(0)` 填充尾块的对齐 padding
  区，然后 DataCopyPad 写入有效数据；CopyOut 只搬 `cnt` 字节，padding 区不会写
  回 GM。

## 编译

```bash
cd /workspace/cann/ops-nn/.claude/worktrees/clip_by_norm_no_div_sum
bash build.sh --pkg --ops=clip_by_norm_no_div_sum --experimental --soc=ascend950 -j16
# 或 --soc=ascend910b 用 910B2 真机跑
mkdir -p opp && bash build_out/cann-ops-*-custom*.run --install-path=$(pwd)/opp --quiet
source opp/vendors/custom_*/bin/set_env.bash
```

## 运行示例

- `examples/arch35/test_aclnn_clip_by_norm_no_div_sum.cpp`：16 元素 fp32 两段式
  `aclnnClipByNormNoDivSumGetWorkspaceSize + aclnnClipByNormNoDivSum` 调用，
  带 CPU golden 对比。

## 历史

来源：`/workspace/lt-ClipByNormNoDivSum`（长尾算子标注），评估报告见仓根 `PROGRESS.md`
与 `SPEC_DIFF.md`（双 spec 差异表，`op_proto + TBE` 权威），Stage 10 已修复
`UB overalloc` 与 `Compare 256B alignment` 两个硬件 bug。
