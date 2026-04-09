# conv3d_backprop_input_v2 bias add error analysis

## 0.1 current minimal fix supplement

After re-checking the `computeNoTiling` path, the group case

- format: `NCDHW`
- input: `(1,2,16,10,22)`
- filter: `(2,1,3,2,2)`
- output: `(1,2,52,42,112)`
- stride: `(3,4,5)`
- padding: `(1,1,1)`
- dilation: `(3,4,5)`
- group: `2`

shows that the missing bias on `C=0,1`, all `D`, `H=41` is not caused by `UpdateHkComputeStatus` / `UpdateWkComputeStatus`.

The more direct root cause in `TPL_GM_TO_L1` / `ComputeForNoTilingHWk()` is:

1. `conv3d_backprop_input_v2.h::ReCalSingleCoreShapeForOutputPad()` trims pure output-padding tail H rows from `mTail`.
2. The pure output-padding tail row is therefore not assigned to any core at all.
3. When output is zero-initialized first, that row finally stays at `0`, which is externally observed as “missing one bias”.

So the minimal fix for the `computeNoTiling` path is:

1. keep the existing `first mmad + bias` mechanism;
2. do not trim pure output-padding tail H rows in `ReCalSingleCoreShapeForOutputPad()` when bias exists;
3. let those rows still enter kernel coverage, so the normal bias injection path can write them back.

In other words, the current minimal modification set should be understood as three pieces together:

1. generalize old `isValidD_` semantics into `bias-only compute`;
2. add one real zero-input `Mmad` fallback for Hk/HkWk split paths;
3. stop prematurely trimming bias-bearing pure output-padding H tail rows in the `computeNoTiling` path.

## 0.2 next-step plan

If the current implementation is treated as the minimal fix set, the next recommended work items are:

1. systematically clean up output-padding shape-cut rules
2. verify `TPL_GM_TO_L1` H/W coverage for pure padding blocks and mixed tail blocks
3. unify host-side `initOutputFlag` handling for `output_padding_d/h/w`
4. separately implement fp16/bf16 bias -> fp32 accumulation semantics
5. add regression cases for `computeNoTiling`, Hk split, HkWk split, `group=1`, `group>1`, and `enlarge>1`

Note:

- The current code has an explicit host-side asymmetry: `SetInitOutput()` used to consider `output_padding_d/h` but not `output_padding_w`.
- This should be fixed regardless of whether it is the only root cause of a given mixed D/H/W case.
- For `computeNoTiling`, pure `output_padding_w` positions are expected to reuse the normal zero-input + bias path instead of a dedicated direct-write fallback.

## 0. 2026-04-10 修订说明

本次重新检查代码后，需要先修正一个关键前提：

1. `UpdateHkComputeStatus` / `UpdateWkComputeStatus` 不是通用路径。
   - 它们只会出现在 `loadB1Condition != TPL_GM_TO_L1` 的 Hk / HkWk 切分场景。
   - 因此，不能把“扩展 `UpdateHkComputeStatus` / `UpdateWkComputeStatus`”直接当成所有场景的统一修复方案。

2. 当前真正通用的 bias 注入机制仍然是“首个 `Mmad` 通过 BT 中的 bias 初始化 L0C”。
   - 所以更合理的修复方向不是恢复“直接写 GM”的旧分支。
   - 而是统一出一个更泛化的 `bias-only compute` 语义：当当前块没有真实卷积贡献，但理论结果仍应包含 bias 时，仍然强制执行一次零输入 `Mmad`。

3. 针对不同路径，修复点应拆成两层：
   - 通用层：把原来只表达 D 方向语义的 `isValidD_` 收敛成更通用的 bias-only 语义，复用现有 A/B 置零和首个 `Mmad + bias` 机制。
   - Hk/HkWk 切分层：仅仅把状态改成 bias-only 还不够，因为 `ComputeForTilingHkWk()` 内部还会继续按 Hk/Wk 判空并直接跳过全部 `ComputeForKIter()`；这里必须额外补一条“确实执行一次零输入 `Mmad`”的兜底路径。

4. 对“通用场景”的判断需要谨慎：
   - `TPL_GM_TO_L1` 这条不经过 `UpdateHkComputeStatus` / `UpdateWkComputeStatus` 的路径，并不等于一定有同样 bug。
   - 它更像是天然通过正常 `Mmad` 流程完成 bias 注入；是否还存在遗漏，需要结合具体 tiling / load3d 行为单独验证，不能直接照搬 Hk/HkWk 切分路径的结论。

基于上面的修正，本次实施修改采用的原则是：

- 保留现有 `bias -> BT -> first mmad` 的主路径不变；
- 将 D 方向“无真实卷积但仍需写 bias”的能力泛化为 bias-only compute；
- 在 Hk/HkWk 切分场景补充一次真正执行的 bias-only `Mmad` 兜底；
- 暂不恢复直接写 GM 的 fallback，也暂不把未经验证的 `TPL_GM_TO_L1` 路径强行改成同一套分支。

## 1. 最近 17 个提交里和问题直接相关的脉络

按时间看，最近 17 个提交里和本问题最相关的是下面几组：

1. `4786bcd9d allow bias`
   - 放开了 `Conv3DTranspose/Conv3DBackpropInputV2` 的 bias 使用限制。

2. `b2397c480 modify for bias`
   - 把 bias 路径接到 arch35 实现里。
   - 从这一版开始，bias 不再是单独的末尾向量加法，而是走 `Mmad` 的 `cmatrix` 初值通路。

3. `74ea80eb0 modify for bias add directly`
   - 发现 `output_padding_d` 位置没有正常经过 `Mmad`，因此尝试新增 `WriteBiasForOutputPaddingD`，想在 `GetTensorC` 里直接把 bias 写回 GM。

4. `a89245ee5 init l1`、`a6aa33d00/5fde6d6b1/2c32383b0 fix outputpaddingD`
   - 逐步把 `output_padding_d` 的处理改成当前逻辑：
     - `UpdateKComputeStatus` 用 `isValidD_` 标记“当前 D 位置虽然没有有效 Dk，但第一次迭代仍要走一次计算”；
     - `LoadToA1/LoadGmDataToB1` 在 `isValidD_` 时装 0；
     - 这样第一次 `Mmad` 仍会执行，从而借 `cmatrixSource=1` 把 bias 加进去。

5. `acb8a6377 for stable run`、`778b998e8 clear code`
   - 把 `WriteBiasForOutputPaddingD` 这条“直接写 GM”的分支删掉/清掉了，最终保留下来的只有 `isValidD_ + A/B 置零 + 第一次 Mmad 加 bias` 这一条路径。

6. `88f64f2bc bias convert to fp32`
   - 这个提交虽然改的是 `conv/convolution_forward/op_host/op_api/aclnn_convolution.cpp`，但它很关键：
   - 对 DAV3510 的 transposed 场景，host 侧开始强制把 bias 提升到 `float`，注释里也明确写了目标语义：
     - `L0C [conv3dBpInput(xDtype) + bias(float)] --> CAST [out(xDtype)]`
   - 这说明作者已经意识到：对 fp16/bf16 输出场景，bias 应该以 fp32 形式参与 L0C 累加。


## 2. group 场景下为什么会出现 `H=41` 少加 bias

### 2.1 先把这个用例换算成 output_padding

给定：

- format: `NCDHW`
- input(out_backprop): `(1, 2, 16, 10, 22)`
- filter: `(2, 1, 3, 2, 2)`
- output(y): `(1, 2, 52, 42, 112)`
- stride: `(3, 4, 5)`
- padding: `(1, 1, 1)`
- dilation: `(3, 4, 5)`
- group: `2`

按转置卷积公式：

- `D = (16 - 1) * 3 - 2 * 1 + (3 - 1) * 3 + 1 + output_padding_d = 52`
  - 得到 `output_padding_d = 2`
- `H = (10 - 1) * 4 - 2 * 1 + (2 - 1) * 4 + 1 + output_padding_h = 42`
  - 得到 `output_padding_h = 3`
- `W = (22 - 1) * 5 - 2 * 1 + (2 - 1) * 5 + 1 + output_padding_w = 112`
  - 得到 `output_padding_w = 3`

也就是说，这个 case 不是只有 D 方向有 output padding，而是 `D/H/W` 三个方向都有，其中 H 方向也有尾部补出来的位置。

### 2.2 当前 bias 不是“单独 add”，而是“第一次 Mmad 顺带加”

当前实现里，bias 的核心路径在：

- `conv/conv3d_backprop_input_v2/op_kernel/arch35/convolution_3d_backprop/impl/dav_v310/conv_bp_sub_func.h`

关键逻辑：

- `CalcParamsMmad()` 里只在 `kPos == 0 && isFirstDk` 时把 `cmatrixInitVal` 置 1。
- `MmadLocal()` 里如果 `cmatrixInitVal == 1`，就把 `biasBTBuf_` 当成 `C matrix` 初值送进 `Mmad`。

结论就是：

- bias 只会在“该输出块第一次真正执行 `Mmad`”时被加进去。
- 如果某个输出位置根本没有进入 `Mmad`，那么它就不会得到 bias。

这也是为什么这个问题的本质不是“bias 值错了”，而是“有些位置完全没走到 bias-add 通路”。

### 2.3 host/kernel 对 output_padding 的处理，决定了尾部位置会先被清零

host 侧：

- `conv/conv3d_backprop_input_v2/op_host/op_tiling/common/conv_backprop_input_context_utils.cpp`

关键点：

- `HandleConv3DTranspose()` 会把 `output_padding_d/h/w` 直接并进 `filter_d_dilation/filter_h_dilation/filter_w_dilation`。
- `SetInitOutput()` 在 `Conv3DTransposeV2` 且 `output_padding_d > 0 || output_padding_h > 0` 时，会把 `initOutputFlag = 1`。

所以这个 case 下：

- 输出 GM 会先被清 0。
- 然后只有真正被 kernel 计算到的位置，才会被后续 `Mmad + Fixpipe` 覆盖。

这意味着：

- 对“没有进入计算但理论上应该只有 bias 的位置”，如果没有专门补 bias，它们最后就会停留在 0。

### 2.4 当前代码只补了 D 方向“无有效 Dk”的情况，没有补 H/W 尾部

当前 arch35 内核只对 D 方向做了特殊补偿：

- `conv3d_bp_func.h` 的 `UpdateKComputeStatus()` 会在“当前 D 位置没有任何有效 Dk”时，把 `isValidD_` 置 true。
- `conv_bp_sub_func_load_gm_to_l1a.h` / `conv_bp_sub_func_load_gm_to_l1.h` 在 `isValidD_` 时，不再从 GM 取真实 A/B，而是装 0。
- 这样第一次 `Mmad` 仍然会被执行，于是 bias 还能借第一次 `Mmad` 被加进去。

但这里有一个非常明显的边界：

- 这个补偿只覆盖了 “D 方向无有效卷积贡献”。
- 当前代码里没有对应的 `isValidH_` / `isValidW_`，也没有 `WriteBiasForOutputPaddingH/W`。

换句话说：

- `output_padding_d` 有过修补；
- `output_padding_h/w` 没有对等修补。

### 2.5 为什么这个 case 具体表现成 `C=0,1` 的所有 D 上 `H=41` 少加 bias

对这个 case，`output_padding_h = 3`，H 尾部存在纯 output-padding 区域。

而当前代码又有两件事同时发生：

1. `ReCalSingleCoreShapeForOutputPad()` 会按 `backpropPadDown - dilationH * (hk - 1)` 裁掉 `mTail`，也就是把 H 方向尾部 output-padding 对应的 M 区间从正常计算范围里扣掉。
2. bias 又不是单独回写，而是依赖第一次 `Mmad`。

因此，对 H 尾部那些“没有真实卷积贡献、同时也没有专门 bias 补写”的位置，最终结果就是：

- 初始化阶段被清成 0；
- 正常计算阶段没有 `Mmad` 覆盖；
- 最终停留在 0，而不是 `0 + bias`。

你观察到的具体现象是：

- `C=0、1`
- 所有 D
- `H=41`
- 少加 bias

这和代码行为是吻合的：

- `H=41` 是这个 case 的最末尾 H 行，正是最容易落到纯 output-padding 区域的位置；
- 当前没有 H 方向的 bias 补写；
- 所以它会稳定表现成“少一个 bias”。

### 2.6 为什么说这是 group 场景问题，但根因并不是 group offset 算错

group 路径里，bias 基址的设置在：

- `conv/conv3d_backprop_input_v2/op_kernel/arch35/conv3d_backprop_input_v2/conv3d_backprop_input_v2.h`

`ProcessGroup()` 对每个 group 都会做：

- `offsetBias_ = nCoreIdx_ * tiling_->singleCoreCin + groupIdx * tiling_->cinG`
- `dedx_.SetBias(biasGm_[offsetBias_])`

这说明 group 场景下 bias 指针本身是按 group 切开的。

如果根因是 group bias 地址错了，通常会出现：

- 只错某个 channel/group；
- 或者加成了别组 bias；
- 或者出现 C0/C1 不一致。

但现在的现象是：

- `C=0、1` 都在同一条 `H=41` 上少加 bias；
- 且是“整行、所有 D”一致缺失。

这更像是：

- bias 指针是对的；
- 只是这一整条 H 尾部根本没走到 bias-add 通路。

所以更准确的说法是：

- 这是在 group case 下暴露出来的精度问题；
- 但根因不是 group bias offset 算错，而是 output_padding_h 尾部没有像 D 方向那样做 bias 补偿。

### 2.7 这一问题与最近 17 个提交的关系

把提交和代码串起来，问题就很清楚了：

1. `allow bias` / `modify for bias`
   - 把 bias 能力接进来了。
2. `modify for bias add directly` 到后续几次 `fix outputpaddingD`
   - 作者已经发现“有些 output padding 位置会漏 bias”。
3. 但实际修补只落在了 `output_padding_d` 上。
4. `H/W` 方向并没有被对等处理。

因此，这个 group 用例的 `H=41` 少加 bias，不是一个独立的新 bug，而是同一类问题只修了 D、没有修 H/W 的自然结果。


## 3. 为什么 fp16 / bf16 场景下也会有精度问题

### 3.1 从类型系统看，L0C 累加本来就是 float

在：

- `conv/conv3d_backprop_input_v2/op_kernel/arch35/convolution_3d_backprop/conv3d_bp_config_base.h`

定义里：

- `GetDstType<half>::Type = float`（DAV3510）
- `GetDstType<bfloat16_t>::Type = float`
- 所以 `L0cT = float`

也就是说，对 fp16 / bf16 的 conv3d backprop input：

- A/B 的乘加累积目标本来就是 float；
- 最后 `Fixpipe` 再做 `F322F16` / `F322BF16` 回写。

这条主计算链本身是“float accumulate, low-precision output”的设计。

### 3.2 但 bias 进入 L0C 的路径没有做显式 fp32 数值提升

当前 bias 装载路径：

- `FullLoadBias()` / `LoadBiasToBT()`

它们做的是：

1. `BiasT` 从 GM 拷到 L1；
2. 再把 L1 里的 `BiasT` 通过 `DataCopy` 搬到 `LocalTensor<L0cT> useBT`；
3. `MmadLocal()` 在第一次 `Mmad` 时把这个 `biasBTBuf_` 当 `cmatrix` 初值使用。

问题在于：

- 这里没有任何显式的 `Cast` / `Convert`；
- 代码层面看到的只是“按 `BiasT` 的原始精度和原始 blockBytes 做搬运”；
- 也就是说，bias 并不是以一个明确的“fp32 数值转换后再进 L0C”的路径进入累加。

结果就是：

- 如果 bias 本身是 fp16/bf16，那么 bias 误差在进入 L0C 之前就已经存在；
- L0C 虽然是 float，但它累加的是“低精度 bias + 乘加结果”，而不是“fp32 bias + 乘加结果”；
- bf16 尤其明显，因为它尾数更短，bias 本身量化误差更大。

### 3.3 最近提交已经给出了正确方向，但还没落到本算子实现上

`88f64f2bc bias convert to fp32` 的修改虽然在 `convolution_forward` 的 host API 里，但它实际上已经说明了正确语义：

- DAV3510 的 transposed 场景，bias 应该强制提升成 `float`
- 再在 L0C 中参与累加
- 最后再 cast 回输出 dtype

这和当前 `conv3d_backprop_input_v2` 内核实现形成鲜明对比：

- 当前实现里 `BiasT` 仍然保持模板原始类型；
- `SetBias()` 直接接收 `GlobalTensor<BiasT>`；
- `FullLoadBias()` / `LoadBiasToBT()` 也没有显式 fp32 转换。

所以从最近提交看，实际上已经出现了“两套语义”：

1. `convolution_forward` host 侧已经承认 transposed + DAV3510 应该把 bias 提升到 fp32；
2. `conv3d_backprop_input_v2` kernel 侧还在按原始 `BiasT` 走。

这就是 fp16 / bf16 精度问题的根本原因。

### 3.4 为什么 bf16 会更容易暴露

bf16 相比 fp16：

- 指数范围更大；
- 但尾数更短。

在 bias 这种“直接加到结果上的常量项”场景里，尾数位不足会更直接地表现成：

- bias 自身量化误差更大；
- channel 间小幅偏差更容易被放大到最终输出；
- 尤其在卷积贡献本身较小、或者某些位置本来就主要依赖 bias 的情况下，更容易被看见。

因此：

- fp16/bf16 问题的本质不是 `Fixpipe` 最后的 cast；
- 而是 bias 没有先升到 fp32 再进入 L0C。


## 4. 结论

### 4.1 group 用例里 `H=41` 少加 bias 的根因

根因不是 group bias 地址错，而是：

- 当前 bias 只在第一次 `Mmad` 时加；
- 这个 case 同时存在 `output_padding_h`；
- 最近提交只补了 D 方向无效位置的 bias 注入，没有补 H/W 尾部；
- 所以 `H=41` 这类纯 H 尾部 output-padding 位置没有走到 bias-add 通路，最终停留在初始化的 0。

### 4.2 fp16 / bf16 精度问题的根因

根因是：

- L0C 累加本来是 float；
- 但 bias 进入 L0C 前没有在本算子里被显式提升到 fp32；
- 仍按原始 `BiasT` 参与 bias 初始化；
- 所以 fp16/bf16 bias 的量化误差被直接带入最终结果。

### 4.3 从代码现状看，真正需要的修正方向

如果后续要修，方向应当是两条并行：

1. output padding 维度补齐
   - 不能只处理 `output_padding_d`
   - 还需要补 `output_padding_h/w` 的 bias 注入路径
   - 或者统一做“凡是未参与 `Mmad`、但理论结果应为 bias 的位置，都要单独回写 bias”

2. bias 精度统一
   - 对 fp16/bf16 transposed 场景，bias 应在进入 kernel 前或进入 BT 前显式转换为 fp32
   - 保证真正进入 L0C 的是 `bias(float)`，而不是原始低精度 bias

## 5. 详细代码修复方案

下面给出一套建议按“两阶段”落地的修复方案。

- 第一阶段先修功能正确性，解决 group/output_padding 场景下漏加 bias。
- 第二阶段再修精度语义，解决 fp16/bf16 bias 进入 L0C 前未提升到 fp32 的问题。

这样拆分的好处是：

- 第一阶段改动范围小，便于快速止血。
- 第二阶段涉及 bias dtype 语义、host/kernel 对齐、tiling 内存预算，适合单独验证。

### 5.1 第一阶段：修复 output_padding_h/w 场景漏加 bias

#### 5.1.1 修复目标

目标是把当前“只补 D 方向”的逻辑，扩展成“所有 output-padding 纯补位区域都能得到 bias”。

修复后应满足：

1. `output_padding_d`、`output_padding_h`、`output_padding_w` 纯补位位置都能写出 `bias`。
2. 对正常卷积位置，不改变现有 `Mmad + biasBTBuf_` 行为。
3. 对 group 场景，不改变现有 bias group offset 逻辑。

#### 5.1.2 推荐实现思路

推荐继续沿用当前代码已经存在的“伪计算一次，让第一次 `Mmad` 负责加 bias”的路线，不建议回退到“直接写 GM”的旧分支。

原因：

- 当前 `isValidD_ + A/B 置零 + 第一次 Mmad` 的路径已经和现有流水、`Fixpipe`、atomic、格式转换相兼容。
- 如果重新恢复 `WriteBiasForOutputPaddingD` 这类“绕过 L0C/Fixpipe 直接写 GM”的方式，后面还要重新处理：
  - `NCDHW/NDHWC` 两种格式
  - `splitDk`
  - `F322F16/F322BF16` cast
  - vector quant / scalar quant
  - atomic/additive write 语义
- 风险反而更大。

所以建议做法是：

- 把当前的 `isValidD_` 语义扩展成“当前输出块虽然没有真实卷积贡献，但仍需要走一次零输入 + bias 初始化计算”的统一标志。
- 这个标志不只由 D 维触发，也要由 H/W 尾部 output padding 触发。

#### 5.1.3 具体修改点

##### 修改点 A：扩展状态变量语义

文件：

- `conv/conv3d_backprop_input_v2/op_kernel/arch35/convolution_3d_backprop/conv3d_bp_impl_base.h`
- `conv/conv3d_backprop_input_v2/op_kernel/arch35/convolution_3d_backprop/conv3d_bp_func.h`

当前：

- `isValidD_` 实际只在“D 方向无有效 Dk”时置 true。

建议：

- 将 `isValidD_` 重命名为更通用的名字，例如 `needBiasOnlyCompute_`。
- 如果不希望大面积改名，也可以保留字段名，但注释和语义要改成“当前块需要零输入 Mmad 以写入 bias”。

推荐改法：

1. 在 `conv3d_bp_impl_base.h` 中把字段名改成：
   - `DEFINE_STUCT_FIELD(bool, needBiasOnlyCompute_);`
2. 在 `InitParamsPart2()` 中初始化为 false。
3. 把所有 `isValidD_` 的读写同步替换为 `needBiasOnlyCompute_`。

这样后续代码语义更清楚，不会误导成“它只和 D 有关”。

##### 修改点 B：在 `UpdateKComputeStatus()` 中同时覆盖 D/H/W 纯补位块

文件：

- `conv/conv3d_backprop_input_v2/op_kernel/arch35/convolution_3d_backprop/conv3d_bp_func.h`

当前逻辑：

- 先判断当前 `Di` 是否存在有效 `Dk`。
- 如果完全没有有效 `Dk`，且是 `curDkIdx_ == 0`，就把 `isValidD_ = true`。

问题：

- 这里只看了 D。
- 没看当前 `M` 块是否已经完全落入 H/W 尾部 output padding 区域。

建议新增一个判断函数，例如：

- `CheckNeedBiasOnlyComputeForOutputPaddingHW(Intf *self)`

职责：

- 判断当前 `curML0Idx_ / baseUseM_ / curMStartIdx_` 对应的空间块，是否完全位于 output_padding_h/w 区域。

推荐实现原则：

1. 按输出 tensor 的真实 `(hi, wi)` 坐标逐行判断当前 M 块覆盖的空间范围。
2. 只要块内存在至少一个“真实非 output-padding 位置”，就不能走 bias-only 路径。
3. 只有“整个块所有有效写回位置都落在 output_padding_h/w 纯补位区域”时，才置 `needBiasOnlyCompute_ = true`。

为什么必须按“整块全落入补位区”判定：

- 当前 `Mmad`/`Fixpipe` 粒度是一个 `(baseM, baseN)` 块。
- 如果块内一部分是正常位置、一部分是 output-padding 位置，不能整块都用 0 输入替代，否则会把正常卷积贡献也抹掉。

所以建议规则是：

- `needBiasOnlyCompute_` 只用于“整个 M 块纯补位”的情况。
- 对“块内部分尾行是 output padding”的情况，仍按正常计算走。
- 如果这类 case 仍然存在单行漏 bias，则应继续通过调小 `singleCoreM/baseM` 或对尾块单独切分解决，而不是在内核里做“半块正常、半块 bias-only”的混合逻辑。

##### 修改点 C：在 `UpdateL1ComputeInfo()` 之后统一决定是否走 bias-only

文件：

- `conv3d_bp_func.h`

当前 `UpdateL1ComputeInfo()` 顺序：

1. 计算 `baseUseM_`
2. 计算 `baseUseN_`
3. `UpdateCurHoSize()`
4. `UpdateKComputeStatus()`
5. `UpdateFullLoadL1Status()`

建议：

- 保持这个时序不变。
- 在 `UpdateKComputeStatus()` 内部加入 HW 判定，因为这个阶段已经有：
  - `baseUseM_`
  - `curML0Idx_`
  - `curMStartIdx_`
  - `hi/wi`
  - output padding 对应的边界信息

建议伪代码：

```cpp
bool isKNeedCompute = CheckValidDk(...);
bool needBiasOnly = false;

if (!isKNeedCompute && self->ctx.curDkIdx_ == 0) {
    needBiasOnly = true;  // 纯D方向无有效Dk
}

if (!isKNeedCompute && self->ctx.curDkIdx_ == 0) {
    if (CheckNeedBiasOnlyComputeForOutputPaddingHW(self)) {
        needBiasOnly = true;  // 纯H/W output-padding块
    }
}

self->ctx.needBiasOnlyCompute_ = needBiasOnly;
self->ctx.needComputeFlag_ = isKNeedCompute || needBiasOnly;
```

注意：

- `curDkIdx_ == 0` 这个限制要保留。
- 否则后续 `Dk` 迭代会重复把 bias 初始化多次。

##### 修改点 D：复用现有 A/B 置零逻辑

文件：

- `conv/conv3d_backprop_input_v2/op_kernel/arch35/convolution_3d_backprop/impl/dav_v310/conv_bp_sub_func_load_gm_to_l1.h`
- `conv/conv3d_backprop_input_v2/op_kernel/arch35/convolution_3d_backprop/impl/dav_v310/conv_bp_sub_func_load_gm_to_l1a.h`

当前已经有：

- `if (self->ctx.isValidD_) { InitZeroValue(...); return; }`

建议：

- 将这里统一切换成 `needBiasOnlyCompute_`。
- 逻辑不变，继续让 A/B 都读 0。

这样第一次 `Mmad` 的结果就会是：

- `0 * 0 + bias`

符合预期。

##### 修改点 E：补充注释，明确这是“bias-only compute”而不是“valid D”

文件：

- `conv3d_bp_func.h`
- `conv_bp_sub_func_load_gm_to_l1.h`
- `conv_bp_sub_func_load_gm_to_l1a.h`

建议加简短注释：

- 当前块没有真实卷积贡献，但理论结果仍应包含 bias。
- 因此装载零输入，复用第一次 `Mmad` 的 bias 初始化通路。

这样后续维护时不会再次误以为它只针对 D 方向。

#### 5.1.4 host/tiling 是否需要改

第一阶段建议不改 host/tiling 行为，只改 kernel。

原因：

- host 侧已经会在 `output_padding_d > 0 || output_padding_h > 0` 时开启 `initOutputFlag = 1`，输出先清零。
- 当前缺的是 kernel 没把纯补位位置重新写成 bias。

所以第一阶段不需要改：

- `conv_backprop_input_context_utils.cpp`
- `conv3d_backprop_input_v2_base_tiling.cpp`

除非验证后发现：

- 某些“部分尾行补位”仍然和当前 `baseM/singleCoreM` 的切法冲突，
- 那才考虑在 tiling 侧让尾块单独切小，以便 kernel 能形成“整块纯补位”的条件。

#### 5.1.5 第一阶段风险点

主要风险有三个：

1. `needBiasOnlyCompute_` 误判成 true
   - 会把原本该有卷积贡献的位置错误置成只有 bias。

2. 只靠 kernel 判定，无法覆盖“半块正常、半块补位”的尾块
   - 这种情况下可能仍需 tiling 配合，把尾块切得更细。

3. `splitDk` / `kernelSplit` / `group enlarge` 路径兼容性
   - 虽然 A/B 置零逻辑是共用的，但要确认这些路径不会在多次迭代里重复初始化 bias。

所以建议：

- 第一阶段先优先验证 `TPL_NO_SPLIT_KERNEL + group>1 + NCDHW` 的主路径。
- 如果主路径正确，再补 kernel split / enlarge 的回归。

### 5.2 第二阶段：修复 fp16/bf16 bias 精度问题

#### 5.2.1 修复目标

目标是让 fp16/bf16 transposed 场景满足下面语义：

- `L0C = conv_acc_fp32 + bias_fp32`
- `output = cast(L0C, fp16/bf16)`

也就是：

- bias 进入 L0C 前必须先是 fp32 值。

#### 5.2.2 推荐方案选择

这里有两个可选方案：

1. host 侧把 bias 强制转换成 fp32，再把 fp32 bias 传给 kernel
2. kernel 侧保留原始 bias dtype，在 `LoadBiasToBT()/FullLoadBias()` 中转成 fp32

推荐优先选方案 1，原因如下：

- 最近提交 `88f64f2bc` 已经在 `convolution_forward` 上朝这个方向走了。
- host 侧转换后，kernel 看到的 `BiasT` 就是 float，模板语义最清晰。
- tiling 的 bias buffer 大小也能和真实 bias dtype 一致，不会出现“host 认为是 low precision，kernel 实际又按 fp32 用”的不一致。

所以建议第二阶段主方案是：

- 在 `aclnnConvolutionBackward` / `Conv3DTransposeV2` 对接路径上，把 fp16/bf16 bias 统一提升为 fp32。

#### 5.2.3 host 侧建议修改点

需要检查并对齐的文件：

- `conv/convolution_backward/op_host/op_api/aclnn_convolution.cpp`
- 如果 `Conv3DBackpropInputV2` 还有单独 host API 包装，也要同步处理。

建议逻辑：

1. 当满足以下条件时，bias dtype 强制上提为 `DT_FLOAT`
   - transposed / conv backprop input 场景
   - DAV3510 / ascend950
   - 输出 dtype 为 `DT_FLOAT16` 或 `DT_BF16`
   - bias 存在

2. 如果输入 bias 不是 `DT_FLOAT`
   - host 侧构造临时 fp32 bias tensor
   - 再把 fp32 bias 传给 kernel

3. 元数据同步更新
   - `opInfo.biasDtype`
   - workspace / executor 中记录的 bias dtype
   - 传给 tiling 的 bias dtype 信息

#### 5.2.4 kernel 侧建议修改点

即使 host 做了转换，kernel 侧也建议加保护性约束。

文件：

- `conv3d_bp_config_base.h`
- `conv_bp_sub_func.h`

建议：

1. 在文档/注释里明确：
   - 对 fp16/bf16 transposed 场景，`BiasT` 期望为 `float`

2. 在 `FullLoadBias()` / `LoadBiasToBT()` 附近加静态约束或注释检查
   - 如果 `DstT` 是 `half/bfloat16_t`，优先要求 `BiasT` 为 `float`

3. 如果短期 host 侧还不能保证统一传 fp32
   - 可以增加一个兼容分支：
     - 当 `BiasT != float && L0cT == float` 时，先把 bias 搬到 UB/L1，再显式 cast 成 float，最后拷到 BT
   - 但这只是过渡方案，不建议作为长期主路径

原因：

- 当前 `DataCopy(useBT, biasL1Buf_, ...)` 更像“搬运布局”，不是“数值转换”。
- 继续依赖这条路径，会让 bias 精度语义不够稳定。

#### 5.2.5 tiling 侧建议修改点

文件：

- `conv/conv3d_backprop_input_v2/op_host/op_tiling/arch35/conv3d_backprop_input_v2_base_tiling.cpp`

当前：

- bias L1/BT buffer 大小是用 `dtypeByteL0c_ = runInfo_.c_dtype_bytes` 估算的。
- 这对“bias 最终按 L0cT 大小存放”是有利的。

但第二阶段仍建议补充两点：

1. 明确区分：
   - bias 输入 dtype
   - bias 参与累加 dtype

2. 如果 host 侧已把 bias 升成 fp32
   - 确保 tiling 记录的 bias dtype / buffer 大小与之匹配
   - 避免 host 传 fp32、kernel/tiling 仍按 fp16/bf16 理解

#### 5.2.6 第二阶段风险点

主要风险：

1. host/kernel bias dtype 不一致
   - 最危险，会直接导致 DataCopy 长度、layout、解释类型不一致。

2. workspace / executor 生命周期问题
   - host 侧若引入临时 fp32 bias tensor，要保证执行期可见。

3. 回归影响其他 transposed 路径
   - 例如 910B/910_93 当前可能走“upper float dtype”逻辑，要确认不被错误改坏。

### 5.3 推荐修改顺序

建议按下面顺序提交：

1. 提交 1：重构状态变量语义
   - `isValidD_` 重命名或重新注释为 bias-only compute
   - 不改行为，只做语义清理

2. 提交 2：修复 output_padding_h/w 漏加 bias
   - 在 kernel 中扩展 `needBiasOnlyCompute_` 触发条件
   - 先覆盖主路径：`NCDHW + group>1 + no kernel split`

3. 提交 3：补充 group/output_padding 回归用例
   - 覆盖本问题用例
   - 覆盖 D/H/W 各自 output padding 的单独场景

4. 提交 4：host 侧 bias 升 fp32
   - 对 fp16/bf16 transposed 场景统一 bias dtype

5. 提交 5：补充 fp16/bf16 精度回归
   - 比较开启/关闭 bias fp32 提升前后的误差

### 5.4 建议新增测试

#### 功能正确性测试

建议至少新增下面几类 case：

1. 本问题原始 case
   - `NCDHW`
   - `group=2`
   - `input=(1,2,16,10,22)`
   - `filter=(2,1,3,2,2)`
   - `output=(1,2,52,42,112)`
   - `stride=(3,4,5)`
   - `padding=(1,1,1)`
   - `dilation=(3,4,5)`
   - 检查 `C=0,1` 的所有 D 上 `H=41` 是否已正确加 bias

2. 只开 `output_padding_d`
   - 验证 D 方向现有逻辑未被改坏

3. 只开 `output_padding_h`
   - 验证 H 方向新增修复生效

4. 只开 `output_padding_w`
   - 验证 W 方向新增修复生效

5. `group=1` 对照组
   - 确保单组行为不退化

6. `group>1 + enlarge>1`
   - 确保 group enlarge 路径不重复加 bias、不漏加 bias

#### 精度测试

建议至少补下面两类：

1. `fp16 + bias(fp16)` vs `fp16 + bias(fp32)`
   - 比较最大误差和平均误差

2. `bf16 + bias(bf16)` vs `bf16 + bias(fp32)`
   - 重点关注 channel 常量偏移误差

判断标准建议：

- 不只看整 tensor 最大误差。
- 还要单独看“卷积贡献接近 0 的位置”，因为这些位置最容易暴露 bias 精度问题。

### 5.5 最终建议

如果目标是尽快解决线上问题，推荐优先级如下：

1. 先修 kernel 的 output_padding_h/w 漏加 bias
   - 这是当前功能错误，优先级最高

2. 再做 host 侧 bias 升 fp32
   - 这是精度增强，也是和最新提交方向一致的正确做法

3. 最后再考虑是否需要恢复“直接写 GM 的 bias fallback”
   - 除非发现某些尾块无法通过“整块 bias-only compute”覆盖，否则不建议重新引入

整体上，推荐的修复主线是：

- 继续以 `第一次 Mmad 初始化 C = bias` 作为统一 bias 注入机制；
- 让所有纯 output-padding 块都能走到这条机制；
- 同时保证进入这条机制的 bias 是 fp32 数值。
