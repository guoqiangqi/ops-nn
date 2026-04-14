# conv3dbackpropInputv2 split_cout / splitK 修复方案分析

## 1. 修复目标

修复方案的目标不应只是“把当前实验跑通”，而应当把 split_cout 的语义统一下来，至少满足下面 4 个不变量：

- `kSegment` 表示“单个 segment 的真实 Cout 通道数”
- `curCoutStartIdx_` 表示“当前 segment 在全局 Cout 维上的起始偏移”
- `singleShapeCout_` 表示“当前这一次 Iterate 实际要算的 segment Cout 数”
- `baseK` 和 `kIter` 必须严格受当前 segment 的 K 大小约束

只要这 4 个不变量没有同时成立，split_cout 还会继续出错。

## 2. 推荐修复思路

### 方案总览

推荐按下面顺序修：

1. 先修 host 侧分段公式，统一 `kSegment / kSegmentTail / kValueSegment`
2. 再修 kernel 侧 segment 状态更新，让每个 segment 都有独立的 `singleShapeCout / kIter / tailK`
3. 最后把所有 GM 偏移逻辑切到 `enableSplitK_ / curCoutStartIdx_` 上，不再通过大小比较推断 split 状态

这样做的原因是：

- Host 先给出稳定 segment 边界
- Kernel 再围绕这个边界建立本地状态
- 搬运路径最后只消费明确状态，不再做“猜测式判断”

## 3. Host 侧修复建议

### 3.1 统一分段口径

文件：

- `conv/conv3d_backprop_input_v2/op_host/op_tiling/arch35/conv3d_backprop_input_v2_inner_product_split_k_tiling.cpp`

建议：

- 全部使用 `runInfo_.dedy_cout_g` 作为 segment 的 Cout 口径
- `dedy_cout1_g` 只用于 `kValue` 这类 c0 对齐后的内部 K 表达

原因：

- kernel 侧的 `curCoutStartIdx_`、GM offset 都是按真实 Cout 通道做偏移
- 如果 host 侧 segment 用的是 `cout1` 口径，后面永远还会再出一轮语义错位

### 3.2 修正 `coutThreshold` 计算

当前问题：

- `CeilDiv(MAX_K_VALUE_SPLIT_K, hkWkK0)` 会让 `kValueSegment` 反超上限

建议改法：

- `coutThreshold = MAX_K_VALUE_SPLIT_K / hkWkK0`
- 若该值为 0，则直接禁用 splitK
- 再对 `coutThreshold` 和 `dedy_cout_g` 取 `min`

目标：

- 保证 `kValueSegment = kSegment * hkWkK0 <= MAX_K_VALUE_SPLIT_K`

### 3.3 明确 tail 公式

建议：

- `kSegmentTail = dedy_cout_g % kSegment`
- 若余数为 0，则 `kSegmentTail = kSegment`

这样写会比当前

- `dedy_cout_g - (segmentCount - 1) * kSegment`

更直观，也更不容易在后续重构时再引入 off-by-one。

### 3.4 `baseK` 对齐要向下对齐，不要向上对齐

当前代码：

- `l0Params.baseK = CeilAlign(l0Params.baseK, hkWkK0)`

这个方向是错的，因为它可能把 `baseK` 顶到 `kValueSegment` 上面。

建议：

- 先 `baseK = min(baseK, kValueSegment)`
- 如果 `baseK > hkWkK0`，再对 `hkWkK0` 做 `FloorAlign`
- 保证最终 `baseK <= kValueSegment`

如果只切 Cout，不切 hkwk，那么 `baseK` 应该是 `hkWkK0` 的整数倍，但这个对齐必须向下收缩，不能向上扩张。

## 4. Kernel 侧修复建议

### 4.1 不要再用 `kSegment_ < singleShapeCout_` 判断是否 splitK

这是当前分支最直接的错误来源。

文件：

- `conv_bp_sub_func_load_gm_to_l1.h`
- `conv_bp_sub_func_load_gm_to_l1a.h`

建议替换为：

- `if (self->ctx.enableSplitK_ && self->ctx.curCoutStartIdx_ > 0)`

或者更彻底一些：

- 只要 `enableSplitK_`，统一在 `curCoutIdx` 上加 `curCoutStartIdx_`

原因：

- splitK 是否开启，本来就有显式字段 `enableSplitK_`
- 当前 segment 的全局偏移，本来就有显式字段 `curCoutStartIdx_`
- 不需要再通过 `singleShapeCout_` 和 `kSegment_` 的大小关系去“推断”

### 4.2 每个 segment 都重建一次 segment-local K 状态

文件：

- `conv/conv3d_backprop_input_v2/op_kernel/arch35/convolution_3d_backprop/conv3d_bp_func.h`

当前代码只在尾段特判更新：

- `singleShapeCout_`
- `kIter_`
- `tailK_`
- `stepKaTail`
- `stepKbTail`

建议改法：

- 在 `IterateAll` 里为每个 segment 都统一调用一个 helper
- helper 根据 `segmentStart` 和 `segmentSize` 重算上述全部状态

推荐抽一个类似下面的逻辑：

```cpp
UpdateSplitKSegmentState(self, segmentStart, segmentSize);
```

这个 helper 内部做：

- `ctx.curCoutStartIdx_ = segmentStart`
- `ctx.singleShapeCout_ = segmentSize`
- `tmpSingleCoreK = ceil_div(segmentSize, c0) * singleShapeHWk_ * c0`
- `ctx.kIter_ = ceil_div(tmpSingleCoreK, baseK)`
- `ctx.tailK_ = ...`
- `ctx.kIterStepKaTail / stepKaTail`
- `ctx.kIterStepKbTail / stepKbTail`

这样做的好处是：

- 非尾段和尾段走同一套逻辑
- 不再需要“只在尾段重算”的分叉
- `singleShapeCout_` 的含义始终固定为“当前 segment 大小”

### 4.3 保留 `rowc_block` 的 segment 化思路，但把语义彻底补全

文件：

- `conv/conv3d_backprop_input_v2/op_kernel/arch35/conv3d_backprop_input_v2/conv3d_dx_rowc_block.h`

当前 `bd95399e6` 已经把：

- `singleShapeK_ = kSegment * hk * wk`

这个方向是对的，建议保留。

但需要同时满足：

- `SetSingleShape()` 初始化出“默认 segment”的 `singleShapeCout_`
- `IterateAll` 再在每个 segment 切换时刷新状态
- A/B GM offset 必须消费 `curCoutStartIdx_`

否则只是把 `singleShapeK_` 改小，仍然是不完整修复。

### 4.4 删除 kernel 内临时 `printf`

文件：

- `conv3d_dx_rowc_block.h`
- `conv3d_bp_func.h`

建议：

- 直接删除 `printf("lrh ...")`

原因：

- kernel 内打印会干扰性能与日志
- 这类调试痕迹说明当前实现还没有收口

## 5. 推荐的最小可落地修复版本

如果希望先用最小改动把当前精度问题止血，我建议优先做下面这组修改：

1. `CalcKSegment()` 把 `CeilDiv` 改回不超过上限的 floor 逻辑
2. 保留 `rowc_block` 当前 `singleShapeK_ = kSegment * hk * wk`
3. `IterateAll` 对每个 segment 都统一重建 `singleShapeCout_ / kIter_ / tailK_`
4. 所有 A/B 搬运处把
   `if (kSegment_ < singleShapeCout_)`
   改为
   `if (enableSplitK_)`
   或
   `if (enableSplitK_ && curCoutStartIdx_ > 0)`
5. 删除调试打印

这组修改的优点是：

- 不需要大改模板体系
- 不需要改 kernel 入口或 tiling key
- 能直接修掉当前最主要的数值错误来源

## 6. 更稳妥的中期修复版本

如果希望后续这个特性可维护，建议在最小修复后再补一轮整理：

### 6.1 收敛字段语义

建议文档化约束：

- `kSegment`：真实 Cout 数
- `kSegmentTail`：尾段 Cout 数
- `kValueSegment`：单段 K 数，单位是 K 元素数，不是 Cout 数
- `singleShapeCout_`：当前 segment Cout 数
- `curCoutStartIdx_`：当前 segment 全局 Cout 偏移

### 6.2 去掉基于隐式比较的 splitK 推断

当前代码的问题本质上是：

- 明明已经有 `enableSplitK_`
- 却没有使用它

建议后续把所有 splitK 判断统一成显式状态机，不再允许通过：

- `kSegment_ < singleShapeCout_`
- `kSegment_ < ...`

这类隐式关系做逻辑分支。

### 6.3 补测试

至少补下面 4 类：

- Host UT：验证 `kSegment / kSegmentTail / kValueSegment / baseK`
- Kernel 单元或离线数据 UT：2 个整段 + 1 个尾段
- 不同 `hk*wk` 组合下的 segment 上界测试
- 与 reference 结果做数值对比，观察最大绝对误差和相对误差

推荐至少覆盖一个容易暴露问题的形状：

- `group = 1`
- `cout` 明显大于 `kSegment`
- `cout % kSegment != 0`
- `hk * wk > 1`

因为当前 bug 正是在“多 segment + 尾段 + atomic 累加”这三个条件叠加时最明显。

## 7. 修复完成后的验证建议

建议按下面顺序验证：

1. 验证 host 侧日志中 `kValueSegment <= 65536`
2. 验证每个 segment 的 `curCoutStartIdx_` 分别为 `0, kSegment, 2*kSegment, ...`
3. 验证 A1/B1 的 GM 首地址会随 segment 变化
4. 验证尾段 `singleShapeCout_ == kSegmentTail`
5. 验证输出和 reference 的误差恢复到 splitK 关闭前的量级

如果第 2 步和第 3 步没有同时成立，说明修复还没有真正打通。

## 8. 最终建议

建议不要继续在当前代码上做零碎 patch，而是直接按“统一语义 -> 重建 segment 状态 -> 修 GM 偏移 -> 补测试”这条线收口。

原因很简单：

- 最近 5 个 commit 已经说明，单点补丁会不断把另一个环节打坏
- 当前问题不是局部算错，而是 split_cout 的边界语义没有闭环

从修复收益看，最值得优先做的是两件事：

- 把 `curCoutStartIdx_` 真正接到 A/B GM 取数路径上
- 把每个 segment 的 `singleShapeCout_ / kIter_ / tailK_` 做成显式重建流程

这两件事修对了，当前实验里的大精度问题大概率就会同步消失。

