# BN3DTrainingUpdate 已知问题

> 2026-08-29 泛化用例按 verification.md R0~R6 重生成时，R5 判据常量探顶（C 扫到
> 6552 边界两侧）暴露。旧 1058 例泛化集 C 上限只有 1024，这两条路径从未被测试覆盖。
> 修复后需把泛化集 C 上限恢复到 6552 以上并补 C>6552 用例。

---

## Issue 1：C > 6552 走 fallback 路径写 y 越界（确定性）

**严重度**：高 —— 用户传 C>6552 得到的是**静默无输出**（VEC_ERROR），不是报错拒收。

**触发条件（必现）**：任意 `C > 6552` 的 x。实测：
- `x=(2, 6553, 32, 1)` fp32 NCHW（rank4）
- `x=(2, 16384, 32, 1)` fp32 NCHW（rank4）
- rank5（NCDHW/NDHWC）同样预期触发（同一条 C 分支）

**为什么 6552**：kernel `op_kernel/arch35/bn3_d_training_update_kernel.h:1216` 的分派
`if (C <= 6552)` → 正常路径；`else` → `SegmentBFallbackPerPoint` 防御路径
（kernel.h:895-943，注释明确 "Big-C defensive per-point path (**never hit by the test suites**)"）。
该防御路径写 y 越界。

**复现方法**（Ascend 950，TTK kernel 直调）：
```bash
source /home/s00947290/Ascend02/cann/set_env.sh
cd /home/s00947290/tail/bn3d/ops-test-kit
python3 -m ttk kernel -i <cases.csv> \
  --plugin /home/s00947290/tail/bn3d/ops-nn/norm/bn3_d_training_update/tests/assets \
  --compare close -b=release -d=false --seed 42 -o /tmp/out.csv
```
cases.csv 里一行：`((2, 6553, 32, 1), (6553,), (6553,), (6553,), (6553,), (6553,), (6553,))`
fp32 NCHW。也可以直接用生成器改 `C_BUCKETS` 上限生成（见
`tests/st/arch35/gen_bn3d_update_generalization_cases.py`）。

**实测现象**（2026-08-29，Ascend950PR_9589）：
- `ttk-error.log`：`VEC_ERROR encountered` + `The 0th (count from 0) output memory out of bound`
- 结果 CSV：`bin_precision = NO_OUTPUT`、`BIN_MEM: FAIL`（output 0）、`bin_block_dim: 16`
- C=6553 那次耗时 0.55s（per-point 极慢），C=16384 无耗时（直接崩）

**疑似根因**：`SegmentBFallbackPerPoint` 的 `CopyOutYPointScatterF/T`（kernel.h:936-938）或
`CopyInXPointGatherT`（kernel.h:915）在 C 大时的偏移/步长越界，写到了 output0 之外。
代码里 offset 用 `int64_t`、UB 槽按 `Cpad`（`((C+7)/8)*8`）分配，需核对：
- `buf_[0]` mult/add 槽：`mult` 在 `[0,Cpad)`，`add` 在 `[Cpad,2*Cpad)` —— C=16384 时
  `2*Cpad*4B = 128KB`，UB 245KB 能放，但 `CopyOutYPointScatterF(OUT_Y, 4, off, chanStride)`
  的 scatter 偏移计算可能超输出 shape。
- 该路径从设计上就是防御性的、从未验证过，建议**修复或改为主路径覆盖**，或在 tiling
  前置拒收 C>6552（返回 GRAPH_FAILED）避免静默无输出。

**修复后验证**：泛化集 `C_BUCKETS` 恢复含 6553/8192/16384，重跑 984+ 例应全 PASS。

---

## Issue 2：C = 6552 偶发 y 输出精度竞态（间歇性，未稳定复现）

**严重度**：中 —— 间歇性，多数跑 100%，个别批量跑出现 y 部分元素错误，不崩。

**触发条件（间歇）**：`C = 6552` 恰在 `C <= 6552` 正常路径边界，`blockDim = 16`（多核）。
实测用例：`x=(2, 6552, 32, 1)` fp32 NCHW（`casec_00022_f2_nchw_2_6552_32_1`）。
bf16 同 C=6552 出现过 `99.999%`（1 元素压线），疑似同源。

**复现方法**：同 Issue 1 的 TTK 命令。**在 10 例批量上下文中**跑过一次 output0(y)
precision = `84.17%`（`exceeded atol/rtol`）；随后**隔离单跑 2 次 + 同批量复跑 1 次均 100%**。
属时序相关的偶发，需多轮批量复跑确认（建议循环跑该用例 20+ 次观察）。

**实测现象**（2026-08-29，Ascend950PR_9589）：
- 失败那次：`bin_precision: 84.1699...%,100.0%,100.0%,100.0%,100.0%`（仅 output0=y 错，
  统计量输出全对），`bin_block_dim: 16`，`bin_compile_s: BINARY_MATCH`
- 同用例隔离/复跑：`100.0%` 全对

**疑似根因**：多核 y 写一致性在 C=6552（16 block × 大 C）边界的竞态。kernel.h:1042-1046
注释声称"相邻核可能写共享边界 sliver，值相同 → 良性重复"——若两核在边界算出的值因
**读取竞态/未同步**而不同，重复写就会把正确值覆盖成错值。该边界注释假设"值恒相同"，
但 C=6552 大通道时每核切分/读入路径可能与注释假设不符。需核查：
- `Bn3dGetCoreRange`（kernel.h:1060）扁平切分下，相邻核边界元素是否**读同一份 x**、
  算同一份 mult/add（读 x 是 per-core 独立 copy，若边界元素被两核同时 CopyInX 且
  各自算出的 mult 相同，覆盖才无害）；
- SegmentBChannelMajorSmall（C=6552 走这条）的 W-split/紧凑写在 16 block 下的
  MTE3 写时序。

**修复后验证**：C=6552 用例批量循环 20+ 次全 100%，且 bf16 同形不再出现 99.999% 压线。

---

## 相关背景

- 泛化集**按最终要求含 C>6552 探顶**（2026-08-29 重新生成，1140 例）：C 量级桶 1~16384，
  其中 C>6552 共 **194 例**（6553×74 / 8192×61 / 16384×59）当前必现失败，保留供定位本缺陷。
  见 `tests/st/arch35/gen_bn3d_update_generalization_cases.py` 与
  `ttk_kernel_bn3_d_training_update_generalization_st.csv`。
- 定位方法：跑 TTK 后按 `bin_precision=NO_OUTPUT` / `BIN_MEM=FAIL` 筛出失败用例，
  或直接 `-t casec_00023_f2_nchw_2_6553_32_1`（6553 最快，~0.6s）单跑。
- 修复 Issue 1 后：C>6552 的 194 例应转 PASS，重跑全量确认。
- 修复 Issue 2 后：C=6552 边界批量循环回归（20+ 次）。
