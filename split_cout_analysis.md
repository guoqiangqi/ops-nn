# conv3dbackpropInputv2 split_cout / splitK 实现分析

## 1. 代码路径梳理

当前分支里 `conv3dbackpropInputv2` 的 `split_cout` 实际落在 `arch35` 的 inner product 路径上，主链路如下：

- Host 侧 tiling 入口：
  `conv/conv3d_backprop_input_v2/op_host/op_tiling/arch35/conv3d_backprop_input_v2_inner_product_split_k_tiling.cpp`
- Tiling 数据下发：
  `conv/conv3d_backprop_input_v2/op_host/op_tiling/arch35/conv3d_backprop_input_v2_inner_product_tiling.cpp:408-433`
- Kernel 入口模板：
  `conv/conv3d_backprop_input_v2/op_kernel/arch35/conv3d_backprop_input_v2_arch35.h:68-84`
- Basic block 调度：
  `conv/conv3d_backprop_input_v2/op_kernel/arch35/conv3d_backprop_input_v2/conv3d_dx_rowc_block.h:217-321`
- Cube 主计算循环：
  `conv/conv3d_backprop_input_v2/op_kernel/arch35/convolution_3d_backprop/conv3d_bp_func.h:990-1058`
- A/B 搬运时的 Cout 偏移使用：
  `conv/conv3d_backprop_input_v2/op_kernel/arch35/convolution_3d_backprop/impl/dav_v310/conv_bp_sub_func_load_gm_to_l1.h:371-406`
  `conv/conv3d_backprop_input_v2/op_kernel/arch35/convolution_3d_backprop/impl/dav_v310/conv_bp_sub_func_load_gm_to_l1a.h:81-110`
  `conv/conv3d_backprop_input_v2/op_kernel/arch35/convolution_3d_backprop/impl/dav_v310/conv_bp_sub_func_load_gm_to_l1a.h:364-370`
  `conv/conv3d_backprop_input_v2/op_kernel/arch35/convolution_3d_backprop/impl/dav_v310/conv_bp_sub_func_load_gm_to_l1a.h:439-445`

当前设计的目标很明确：

- Host 侧把 `Cout` 沿 K 轴分段，生成 `kSegment / kSegmentTail / kValueSegment`
- Kernel 侧在同一个 `M/N/D` 基本块内，多次循环不同的 Cout segment
- 第 1 个 segment 直接写出，后续 segment 通过 atomic 累加到同一块输出

问题不在“有没有 splitK 思路”，而在“segment 语义在 host 和 kernel 两边没有被一致实现”。

## 2. 最近 5 个 commit 分析

### 2.1 `627288259` `split Cout pre`

这是 split_cout 的首版接入，新增了：

- splitK 专用 tiling 模板：
  `conv3d_backprop_input_v2_inner_product_split_k_tiling.cpp/.h`
- 新模板参数 `splitKMode`
- kernel 侧外层 segment 循环：
  `conv3d_bp_func.h` 中 `IterateAll`

实现上的主要问题有 3 个。

第一，`kSegment` 的语义一开始就不干净。

- Host 侧 `CalcKSegment()` 当时按 `runInfo_.dedy_cout1_g` 计算 segment。
- 但 kernel 侧 `curCoutStartIdx_`、`singleShapeCout_`、A/B GM 偏移都按“真实 Cout 通道数”消费。
- `dedy_cout1_g` 是 block/c0 对齐后的分块语义，不是实际的 Cout 元素语义。

这会导致 segment 数量、segment 大小和 kernel 实际按通道推进的下标体系不一致。

第二，首版 outer loop 和 inner K loop 叠加方式本身就是错的。

证据：

- 首版 `conv3d_dx_rowc_block.h` 仍然把 `singleShapeK_` 设置为完整 `cout * hk * wk`
- 首版 `conv3d_bp_func.h` 在 `IterateAll` 里又额外做了一层
  `for (kIdx = 0; kIdx < singleShapeCout_; kIdx += kSegment_)`

结果是：

- `SetSingleShape()` 里得到的 `singleShapeCout_ / kIter_ / tailK_` 仍然按“完整 Cout”初始化
- 但外层又试图按 segment 重复启动整套 Iterate 流程
- 第二个 segment 开始，实际上会从新的 `curCoutStartIdx_` 继续把“后缀全部 Cout”再算一遍，而不是只算一个 segment

这会直接造成重复累加，精度会随着 segment 数增加而快速劣化。

第三，首版没有 tail 语义。

- 没有 `kSegmentTail`
- 最后一段不具备独立的 `singleShapeCout / kIter / tailK`

因此最后一段只能沿用前面段的迭代参数，尾块天然不正确。

结论：

- `627288259` 不是“还差优化”，而是首版逻辑就已经不成立。
- 如果实验里的精度问题是在 split_cout 场景暴露出来，这个 commit 已经足够解释。

### 2.2 `3e3e85f1e` `add kValueSegment field`

这个 commit 的方向是对的：开始意识到 host 侧需要显式下发“单个 segment 的 K 大小”。

新增了：

- `kValueSegment`
- host tiling 到 kernel tiling data 的透传
- kernel context 增加 `kValueSegment_`

但是这个修复只完成了一半。

问题点：

- `kValueSegment` 只在 host 侧 `AdjustBaseMNK()` 中参与 `baseK` 裁剪
- kernel 侧只是把它存进了 `ctx.kValueSegment_`
- 当前 kernel 里没有后续消费逻辑，字段实际上是 dead field

这意味着：

- Host 知道“单 segment 的 K 上界”
- Kernel 仍然不知道“当前这一次 Iterate 到底只应该算哪个 segment”

所以它没有修正首版最核心的问题：segment 边界没有真正约束 kernel 的 K 迭代范围。

结论：

- `3e3e85f1e` 解决的是“host 侧知道该裁 K”
- 没有解决“kernel 侧真的按 segment 算”

### 2.3 `3f7f327a8` `modify kValue`

这个 commit 把 `CalcKSegment()` 的输入从 `dedy_cout1_g` 改成了 `dedy_cout_g`。

这是正确方向。

原因是 split_cout 这个特性的 segment 语义，本质上应该是“真实 Cout 通道数的切分”，而不是 `cout1` block 数的切分。

这个修改带来的正向意义：

- `kSegment` 更接近 kernel 侧真实消费语义
- `coutSegmentCount` 不再被 `c0` 对齐语义污染

但这里仍然没有解决两个老问题：

- `IsCapable()` 还没同步改，host 侧准入和 segment 计算口径不一致
- kernel 侧 segment 边界仍然没有被正确消费

结论：

- `3f7f327a8` 是必要修正，但不是足够修正

### 2.4 `b911f0cd1` `mofify k value`

这个 commit 继续改 `CalcKSegment()`，把

- `MAX_K_VALUE_SPLIT_K / hkWkK0`

改成了

- `CeilDiv(MAX_K_VALUE_SPLIT_K, hkWkK0)`

这个改动有明显逻辑问题。

如果设计目标是“每个 segment 的 K 大小不超过 65536”，那么阈值应该是：

- `floor(65536 / hkWkK0)`

而不是 `ceil`。

举例：

- 若 `hkWkK0 = 784`
- `floor(65536 / 784) = 83`，则 `83 * 784 = 65072 <= 65536`
- `ceil(65536 / 784) = 84`，则 `84 * 784 = 65856 > 65536`

也就是说，`b911f0cd1` 反而让 `kValueSegment` 有可能重新超过它想控制的上限。

这会带来两个问题：

- splitK 的“单段上界约束”被破坏
- 后续 `baseK <= kValueSegment` 的约束也失去了原本意义

结论：

- `b911f0cd1` 不是简单的取整优化，而是把 segment 上界约束做反了

### 2.5 `bd95399e6` `kValueTail`

这是当前分支最接近“想把逻辑补全”的一次提交，新增了：

- `kSegmentTail`
- `IsCapable()` 改为使用 `dedy_cout_g`
- `conv3d_dx_rowc_block.h` 中把 `singleShapeK_` 改成 segment 大小
- `IterateAll` 在尾段重算 `singleShapeCout_ / kIter_ / tailK_`

这一步的思路是对的：既然要分段，就应该让 `singleShapeK_` 从一开始就是“当前 segment 的 K”，而不是“完整 Cout 的 K”。

但是这个 commit 引入了当前分支最致命的问题。

问题点在于，A/B GM 偏移仍然使用下面这类判断：

- `if (self->ctx.kSegment_ < self->ctx.singleShapeCout_)`

相关位置：

- `conv_bp_sub_func_load_gm_to_l1.h:376-379`
- `conv_bp_sub_func_load_gm_to_l1a.h:105-110`
- `conv_bp_sub_func_load_gm_to_l1a.h:367-370`
- `conv_bp_sub_func_load_gm_to_l1a.h:442-445`

而在 `bd95399e6` 之后：

- 非尾段时，`singleShapeCout_ == kSegment_`
- 尾段时，`singleShapeCout_ == kSegmentTail_ < kSegment_`

这意味着上述条件在所有 segment 上都为假。

结果就是：

- `curCoutStartIdx_` 虽然在 `IterateAll` 中不断推进
- 但 A1/B1 从 GM 取数时并不会把这个偏移加到 `curCoutIdx`
- 每个 segment 实际都在重复读取 `cout=0` 开头的那一段数据

这正是当前分支“实际计算存在较大的精度问题”的最直接根因。

如果用一个具体例子来说明：

- 假设 `coutG = 160`
- `kSegment = 64`
- segment 理应是 `[0,64)`, `[64,128)`, `[128,160)`

当前代码会发生的事情是：

- 第 1 段读 `[0,64)`
- 第 2 段本来应读 `[64,128)`，但偏移判断失效，仍读 `[0,64)`
- 第 3 段本来应读 `[128,160)`，仍然因为条件失效而回到 `[0,32)`

然后这些结果通过 atomic 一路累加到同一个输出块，误差会非常大。

额外还有两个实现问题：

- `conv3d_bp_func.h:1019-1029`、`conv3d_dx_rowc_block.h:235` 保留了调试 `printf`
- `CalcCurCoutSizeA1()` 里 `curCoutIdxForSize` 被写入但未实际参与最终裁剪，代码语义已经开始混乱

结论：

- `bd95399e6` 试图修正首版“segment 没有独立 K 状态”的问题
- 但同时把 GM 偏移的触发条件彻底破坏了
- 当前分支的大精度问题，优先看这里

## 3. 当前分支存在的核心逻辑问题

### 问题 1：segment 起始偏移没有真正参与 GM 取数

这是当前最严重的问题。

现状：

- `IterateAll` 正在推进 `curCoutStartIdx_`
- 但 A1/B1 取数侧用 `kSegment_ < singleShapeCout_` 来推断“是否需要 splitK 偏移”
- 这个判断在当前实现下恒不成立

影响：

- 所有 segment 都在重复读取前一段 Cout
- 输出通过 atomic 反复累加错误数据

优先级：

- P0，直接导致数值错误

### 问题 2：segment 语义在最近 5 个 commit 中来回切换

目前同一套代码里同时存在三种口径：

- `dedy_cout1_g` 口径
- `dedy_cout_g` 口径
- `singleShapeCout_` 既被当“完整 Cout”，又被当“当前 segment Cout”

影响：

- host 和 kernel 很难共享同一个不变量
- 每次补丁都只修一半，另一半会被顺手打断

优先级：

- P0，属于根因层面的设计不一致

### 问题 3：`CeilDiv` 让单 segment K 上界失效

`b911f0cd1` 之后，`coutThreshold` 可能把 `kValueSegment` 推回 65536 以上。

影响：

- splitK 的约束边界变得不可信
- host 裁 `baseK` 的基础不再稳定

优先级：

- P1，属于 host 侧分段策略错误

### 问题 4：当前 splitK 路径缺少专门测试覆盖

代码库内检索不到针对以下点的专门 UT：

- `kSegment / kSegmentTail`
- 多 segment 非尾块
- 最后一段 tail
- 多 segment atomic 累加正确性

影响：

- 这类“语义一致性错误”很难被 tiling UT 捕获
- 必须靠真实实验才暴露，回归风险很高

优先级：

- P1，属于保障缺失

## 4. 最终判断

综合最近 5 个 commit，可以得到明确结论：

- `split_cout` 不是某一个 commit 单点引入问题，而是从 `627288259` 首版开始就存在“host 分段语义与 kernel 计算边界不一致”的结构性问题
- `3e3e85f1e` 和 `3f7f327a8` 是朝正确方向补，但都没有把 segment 语义真正闭环
- `b911f0cd1` 又把 segment 上界约束做坏了
- `bd95399e6` 虽然补上了 tail 和 segment 级 `singleShapeK_`，但把当前分支最关键的 `curCoutStartIdx_` GM 偏移逻辑直接打断

所以，当前实验里观察到的“大精度问题”并不是偶发误差，而是可以从代码逻辑上稳定解释的结果，且根因已经落到了具体代码位置上。

