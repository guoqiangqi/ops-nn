# 2026-10-15 17:21:32 CST — GroupedMatmulSituQuant 的 ops-tensor 组件化与规范化审计

> 分析时间：2026-10-15 15:17:11 CST  
> 审核平台目标：Ascend 950 / arch35 / dav-3510  
> ops-nn 审核版本：`476eed05b`  
> ops-tensor 审核版本：`52a0fc9`  
> 初次分析时间：2026-10-15 15:17:11 CST  
> 实现更新时间：2026-10-15 17:21:32 CST  
> **最新范围更正：** 用户明确要求不改其他 ops-nn 算子，因此本次不执行下文历史 Phase A，
> 不抽取、不删除 standalone/fusion-local SiTU 源码。Phase B/C/D 的实际代码、资源冲突修正和
> 验证结果见 [ops_tensor_phase_bcd_implementation.md](./ops_tensor_phase_bcd_implementation.md)。

## 1. 先给结论

不能把“规范化”简单理解为“把融合算子目录里的头文件搬进 ops-tensor”。应分成两个目标：

1. **standalone/fusion-local 重复代码不是本次范围。**
   当前 GMM 已经调用 ops-tensor 的公开 A8W4 组件；本地 `gmsq_gmm_mx.h` 只做类型和 tiling
   参数装配。SituMxQuant 的 standalone 与 fusion-local 两份实现位于同一 ops-nn 仓，
   但用户明确要求不改其他算子，所以本轮保留它们，不做公共 include 抽取。
2. **要做到真正的组件化融合，并消除 BF16 中间 workspace 和 `SyncAll()`：需要改 ops-tensor。**
   但需要新增的不是一份 standalone Situ kernel，而是：
   - 可复用的 SiTU activation tile；
   - SiTU + MX quant block epilogue；
   - 能同时编排 MXFP8×MXFP4 weight prologue、左右半区 GMM 和 epilogue 的 A8W4 fused kernel；
   - 对应 scheduler/同步契约和 UT。
3. **不能直接复用现有 `BlockEpilogueSwigluMxQuant`。** SiTU 与 SwiGLU 的数学公式、属性、
   gate/up 选择都不同；现有 SwiGLU fused kernel 还限定 A/B 都是 FP8，而当前输入是
   `A=MXFP8、B=MXFP4(ZN)`。
4. **不建议只为“目录好看”把当前 1000 多行本地快照原样提交到 ops-tensor。** 那会把算子私有
   tiling DTO、TPipe 队列和 GM→UB→GM standalone 调度带入组件仓，既没有去掉中间输出，也没有形成
   tile 级复用接口。
5. 本轮跳过去重 Phase A，只执行 ops-tensor Phase B/C 和当前融合算子 Phase D；
   详细实现以新的 Phase B/C/D 记录为准。

## 2. 当前代码实际上分成哪几层

### 2.1 Stage 1：已经在使用 ops-tensor

融合算子的 `gmsq_gmm_mx.h` 没有自己实现 MMAD。它实例化的是 ops-tensor 已有类型：

- `GroupedMatmulWithWeightQuantMx`；
- `BlockSchedulerWqgmmNResplit`；
- `GroupedWeightPrologueMx`；
- `GmmWeightQuantMxKernel`。

本地代码只固定了如下业务组合，并把 host DTO 映射成组件参数：

```text
A          = fp8_e4m3fn_t / ND
B          = fp4x2_e2m1_t / ZN
ScaleA/B   = fp8_e8m0_t
C          = bfloat16_t / ND
singleW    = false（连续多 expert 权重）
```

因此 `gmsq_gmm_mx.h` 是算子 adapter，不是重复实现的 GEMM 组件。把这个 adapter 原样搬到
ops-tensor 反而会让 ops-tensor 依赖 `GroupedMatmulSituQuantTilingData`，方向是反的。

### 2.2 Stage 2：是 ops-nn 内的完整本地快照

当前以下两份文件与 `quant/situ_mx_quant/op_kernel/arch35` 的 standalone 版本计算体一致：

```text
gmsq_situ_mx_quant_axis_last.h   335 行
gmsq_situ_mx_quant_common.h      729 行
```

差异仅包括文件名、include guard、本地 tiling DTO include 和说明注释。这一做法解决了此前跨算子
私有 `op_kernel` include 在独立打包时找不到文件的问题，也确保精度路径与 A5 standalone 基线一致；
代价是同仓两份源码需要人工保持同步。

### 2.3 当前“融合”仍是 kernel launch 级，不是 tile 级

现有入口在同一次 mixed-core launch 中按两阶段执行：

```text
AIC + AIV: A8W4 GMM -> BF16 workspace
                     -> SyncAll()
AIV:       Situ + MX quant -> E4M3 y + E8M0 yScale
```

这意味着：

- Stage 1 内，AIV 权重 prologue 可以和 AIC MMAD 流水；
- Stage 2 必须等所有 GMM tile 完成后才开始；
- BF16 `[M, 2H]` 会完整落 GM，又被 Stage 2 重新读回；
- Situ/MX quant 不能与前面已完成的 GMM tile 逐 tile 重叠。

所以，单纯移动头文件不会改善上述性能边界。

## 3. ops-tensor 已经有什么，为什么还不能直接替换

### 3.1 可直接复用的部分

ops-tensor 已有 `include/blaze/epilogue/tile/arch35/mx_quant.h`，其 `MxQuant` 已拆成：

1. `GroupMaxExp`：每 32 个值提取最大指数；
2. `GenScale`：生成 E8M0 scale 和 reciprocal；
3. `Quantize`：量化到 FP8/FP4；
4. scale/output layout 转换辅助逻辑。

这正是当前本地 `ComputeVfMaxExpVfLast`、`ComputeScaleLast`、`ComputeDataF8Last` 的可组件化目标。
新实现应优先调用该 tile API，而不是再复制一套 MX 量化寄存器代码。

ops-tensor 还已有以下设计参考：

- `block_epilogue_swiglu_mx_quant.h`：演示“双半区激活 + MX quant + 直接写 y/yScale”；
- `kernel_qgmm_swiglu_mx.h`：演示以 `N/2` 调度并配对左右半区；
- `kernel_qgmm_mx_activation_quant.h`：演示 AIC 产 UB tile、AIV epilogue 消费、双向 flag 同步；
- `kernel_wqgmm_mix_weight_prologue.h`：当前 A8W4 weight-prologue GMM 的正式组件。

### 3.2 数学公式不一致

现有 SwiGLU epilogue 计算的是：

```text
swish(gate) * up = gate / (1 + exp(-gate)) * up
```

当前 SiTU 计算的是：

```text
situ_gate = beta * tanh(gate / beta) * sigmoid(gate)
if linear_beta > 0:
    up = linear_beta * tanh(up / linear_beta)
y = situ_gate * up
```

此外还支持：

- `activateLeft=true/false` 决定左右半区哪个是 gate；
- `linearBeta=0` 的编译期分支；
- standalone 基线使用的两段 tanh 近似和 BF16 RINT 截断点。

因此，把类名从 SwiGLU 改成 SiTU 或只加两个 scalar 参数都不足以保证精度一致。

### 3.3 输入类型和布局不一致

`kernel_qgmm_swiglu_mx.h` 当前通过静态断言要求 A、B 都是 FP8，并且 B 只接受 ND/DN；当前业务是：

```text
A = MXFP8 E4M3 / ND
B = MXFP4 E2M1 / ZN
```

当前 A8W4 kernel 会让 AIV 把 FP4 weight/scale 转换并送入 L1，再由 AIC 完成 MMAD。现有 FP8×FP8
SwiGLU kernel 没有这条 prologue，所以不是换一个模板参数就能使用。

### 3.4 现有 A8W4 kernel 明确禁止 epilogue

`GmmWeightQuantMxKernel` 虽然模板参数里保留了 `BlockEpilogue`，当前实现有静态断言：

```cpp
static_assert(is_same_v<BlockEpilogue, void>,
              "GMM MX A8W4 does not support a block epilogue");
```

因此当前融合算子才只能把 BF16 写入 workspace，再启动 Stage 2。这个静态断言不是一个应直接删除的
“开关”：AIV 此时已经负责 weight prologue，加入 epilogue 后必须重新定义同一对 AIV 的资源、flag、
UB 和生命周期。

### 3.5 现有 SwiGLU kernel 只能作为参考，不能未经验证直接继承

在本次审核的 ops-tensor 版本 `52a0fc9` 中，SwiGLU kernel 已建立左右 half 的 tensor/scale
变量，但显式 `blockMmad` 调用只传入了 left 侧对象。它可能依赖更深层 dispatch 隐式处理，也可能仍处于
演进状态；仅从当前调用面不能证明两个 half 都被正确计算。

这不在本文中直接判定为缺陷，但迁移前必须增加“左右半区填不同非零数据”的 UT/板测，不能因为仓内
存在同名文件就认为它已经满足当前 A8W4 SiTU 业务。

## 4. 推荐的文件归属

| 内容 | 推荐归属 | 原因 |
| --- | --- | --- |
| op 定义、shape/dtype 校验、ACL/Torch 接口 | ops-nn 当前算子 | 属于业务接口 |
| host 侧业务 shape 与 tiling 选择 | ops-nn 当前算子 | 需要结合算子输入、workspace 和平台信息 |
| `GroupedMatmulSituQuantTilingData` | ops-nn 当前算子 | 不能让组件依赖算子 DTO |
| MXFP8×MXFP4 MMAD、weight prologue、scheduler 基础能力 | ops-tensor | 已经位于 ops-tensor |
| 通用 `MxQuant` tile | ops-tensor | 已经存在，应复用 |
| SiTU 数学 tile | ops-tensor，前提是按无 DTO 的纯 tile 接口设计 | 与现有 Gelu/SwiGLU tile 分层一致 |
| SiTU + MX quant block epilogue | ops-tensor | 是可被多个融合算子复用的块级能力 |
| A8W4 + paired-half + epilogue kernel | ops-tensor | 涉及组件内部同步和资源所有权 |
| standalone `SituMxQuantAxisLast` 的 GM 调度壳 | ops-nn 公共目录或 standalone 算子 | 不是 GEMM 组件能力 |

## 5. 建议新增/修改哪些文件

文件名以下述 ops-tensor 现有命名风格为建议，最终应以该仓 maintainer 规范为准。

### 5.1 历史方案：ops-nn 内无损去重（本轮明确不执行）

建议新增公共设备头：

```text
ops-nn/common/inc/op_kernel/situ_mx_quant/situ_mx_quant_common.h
ops-nn/common/inc/op_kernel/situ_mx_quant/situ_mx_quant_axis_last.h
```

修改：

```text
quant/situ_mx_quant/op_kernel/arch35/situ_mx_quant.cpp
matmul/grouped_matmul_situ_quant/op_kernel/arch35/grouped_matmul_situ_quant.cpp
```

两个入口都 include 公共实现，各自保留本算子的 tiling DTO。公共实现不能 include 任一算子的私有
tiling 头，而应把所需字段通过一个小型 params/view 传入。迁移完成后删除：

```text
gmsq_situ_mx_quant_axis_last.h
gmsq_situ_mx_quant_common.h
```

此阶段不得改变寄存器计算顺序、cast、mask、padding、queue 深度和 GM stride，目标是二进制/数值
等价，不以性能优化为目标。

### 5.2 第二阶段：在 ops-tensor 增加真正的组件

建议新增：

```text
include/blaze/epilogue/tile/arch35/situ.h
include/blaze/epilogue/block/block_epilogue_situ_mx_quant.h
include/blaze/gemm/kernel/kernel_wqgmm_situ_mx.h
```

若现有 scheduler 无法表达 paired-half A8W4 tile，再新增或扩展：

```text
include/blaze/gemm/block/block_scheduler_wqgmm_situ_mx.h
```

建议接口边界如下：

```cpp
struct SituParams {
    float beta;
    float linearBeta;
    bool activateLeft;
    bool hasLinearBeta;
};

struct EpilogueParams {
    GM_ADDR y;
    GM_ADDR yScale;
    SituParams situ;
};
```

tile 只接受 UB tensor、有效 M/N、对齐 stride 和 scalar params；它不能读取
`GroupedMatmulSituQuantTilingData`。block epilogue 负责：

1. 接收 gate/up 两个对应的 L0C→UB tile；
2. 按 `activateLeft` 选择左右语义；
3. 执行与 standalone 一致的 SiTU 数学；
4. 调用已有 `Tile::MxQuant<fp8_e4m3fn_t>`；
5. 直接把 y/yScale 写 GM。

new kernel 负责：

1. 以输出 H 而不是 GMM 原始 2H 为 N 调度单位；
2. 对每个 `(M tile, H tile)` 配对 `nOffset` 与 `nOffset + H`；
3. 分别准备两个 FP4 weight/scale tile；
4. 串联 AIV weight prologue、AIC 两个 half 的 MMAD、AIV epilogue；
5. 用 tile ready/free flag 代替全局 `SyncAll()`；
6. 支持 empty expert、M tail、N tail 和 groupList 0/1/2；
7. 保证单 weight/多 weight 地址模式与当前组件契约一致。

### 5.3 不建议做的修改

- 不要让 ops-tensor include `grouped_matmul_situ_quant_tiling_data.h`；
- 不要把 standalone `TPipe/TQue` 整体原样复制到 block epilogue；
- 不要直接删除 `BlockEpilogue=void` 静态断言后强行实例化；
- 不要在一次提交里同时更换 tanh 近似、MX scale 算法和 scheduler；
- 不要继续保留第三份 SiTU/MX 计算代码。

## 6. AIV 资源冲突是这次组件化最核心的难点

当前 Stage 1 中，AIV 的职责不是空闲等待，它在执行 FP4 weight prologue。要做 tile 级融合，同一组
AIV 还要执行 SiTU 和 MX quant。合理的时序应类似：

```text
tile i weight prologue -> AIC consumes tile i
                         AIV prepares tile i+1
AIC finishes gate/up i -> AIV runs SiTU+MX i
                         AIC consumes prepared tile i+1
```

但能否达到这一理想流水取决于：

- 两个 AIV 如何分工，是否一边做 prologue、一边做 epilogue；
- UB/L1 双缓冲能否同时容纳两个 half 的中间值、量化 scratch 和下一 tile 的 weight；
- AIC/AIV flag id 是否冲突；
- FP4 prologue 和 SiTU 向量计算谁是瓶颈；
- paired-half 会不会让 N 方向并行度下降。

因此，“新建 ops-tensor 文件”本身不保证更快。只有 profiler 证明 BF16 GM 往返和 Stage 2 串行占比
足够大，tile 级融合才可能继续降低 1024 shape；否则更复杂的 AIV 复用反而可能拉长关键路径。

## 7. host tiling 应如何配合

迁移后 host 仍在 ops-nn 生成业务 tiling，但输出的组件字段必须改为组件自己的中立 DTO。关键变化是：

1. `problemN` 仍表示 GMM 的 `2H`，输出 epilogue 的逻辑 N 是 `H`；
2. scheduler 的 N tile 必须在 `[0,H)` 中产生，再映射到 gate/up 两个半区；
3. `baseN` 必须同时满足 MMAD、FP4 ZN C0、MX 每 32 值分组和 UB 容量；
4. empty expert 不能进入 tile 计算，但 group offset 必须继续正确累计；
5. 最后一个 M/N tile 的有效长度与对齐长度必须分开传递；
6. 成功消除 BF16 中间输出后，用户 workspace 可降到仅保留组件确实需要的 scratch，不能继续按
   `M*2H*sizeof(BF16)` 申请。

组件不应替 host 决定所有业务 tiling；组件应公开约束和参数结构，ops-nn tiling 负责基于实际 shape、
核数和属性选值。

## 8. 分阶段实施顺序

### Phase A：代码去重（历史方案，本轮明确不执行）

1. 把 standalone/fusion-local 共用的 SiTU+MX 设备函数提到 ops-nn 公共 include；
2. 两个算子改为共同 include；
3. 做源码 diff 和输出逐 bit 对比；
4. 删除融合目录里的两份快照。

完成标准：编译产物可独立打包，现有精度和性能无回退。

### Phase B：ops-tensor 先补纯 epilogue

1. 新增 `situ.h`，只迁移 SiTU 数学；
2. 新增 `block_epilogue_situ_mx_quant.h`，复用现有 `Tile::MxQuant`；
3. 写纯 epilogue UT，对齐 standalone 输出；
4. 覆盖 `linearBeta=0/>0`、`activateLeft` 两值、M/N tail、零输入、NaN/Inf 和全零 scale。

完成标准：不依赖任何 ops-nn DTO，纯 UB 输入可得到与基线一致的 y/yScale。

### Phase C：A8W4 fused kernel

1. 新建 `kernel_wqgmm_situ_mx.h`，不要破坏现有无 epilogue A8W4 kernel；
2. 建立 paired-half scheduler 和 AIV prologue/epilogue 时序；
3. 先以正确性为目标打通一组固定 tile；
4. 再加入 tail、empty expert、groupList type 2 和多 expert；
5. 最后才移除 BF16 workspace 和 `SyncAll()`。

完成标准：所有业务 case 通过，并在板端确认端到端性能不低于当前实现。

### Phase D：融合算子切换

1. `gmsq_gmm_mx.h` 改为薄封装新 kernel，或直接在入口实例化；
2. 删除 Stage 2 standalone 调用；
3. 删除 `situMx` standalone 网格字段和 BF16 workspace 字段；
4. 保留旧路径一个版本作为回退，完成完整回归后再删除。

## 9. 必须覆盖的验收矩阵

### 9.1 精度

- A5 业务 shape：`M=1539, K=3584, G=28, N=6144, H=3072`；
- `empty_experts`；
- `m_tail_baseM` / `mx_m_tail_baseM`；
- `linear_beta_off` 与 `linear_beta_on`；
- `activateLeft=true/false`；
- groupList type 0、1、2；
- odd M、N tail、全部 expert 为空、最后 expert 为空；
- gate 和 up 使用明显不同数据，防止只计算一个 half 的错误被全零/相同数据掩盖；
- y 与 yScale 都要对比，不能只看反量化后的 y。

### 9.2 性能

- 小 shape：M≤128、512、1024；
- 中 shape：约 21k、25k；
- 大 shape：约 512k、516k；
- 分别记录 kernel 总时长、cube、weight-prologue vector、SiTU/MX vector、GM 带宽、AIC/AIV stall；
- 1024 shape 不能只比较总时长，还要确认 SiTU/MX 是否真的与后续/前序 cube tile 重叠；
- 大 shape 必须设不劣化门槛，避免为了 1024 牺牲 512k/516k。

### 9.3 构建和发布

- ops-tensor 独立 UT；
- ops-nn `--pkg --ops=grouped_matmul_situ_quant --soc=ascend950`；
- 安装包环境内编译 example，防止再次出现源码树可见但安装包缺失头文件；
- Torch extension + ACL tiling 真实调用；
- 检查 ops-nn 使用的 ops-tensor 发布版本确实包含新增公开头，不能依赖开发机源码偶然可见。

## 10. 风险与回退

| 风险 | 表现 | 回退/隔离方式 |
| --- | --- | --- |
| SiTU 公式漂移 | linear_beta 或 tail 精度失败 | Phase B 逐 bit 对齐后再接 GMM |
| paired-half 调度错误 | gate/up 串半区或只算一半 | 使用左右不同数据和独立 golden |
| AIV 资源冲突 | 小 shape 反而变慢或死锁 | 新 kernel 独立文件，不改旧 kernel |
| UB 超限 | 特定 baseM/baseN 编译或运行失败 | 编译期容量校验，缩小 tile |
| groupList offset 错误 | empty expert 后结果错位 | 单独覆盖 0/1/2 三类列表 |
| 跨仓版本不一致 | 编译找不到新头或 ABI 不匹配 | 先发布 ops-tensor，再升级 ops-nn 依赖 |
| 大 shape 回退 | 512k/516k 关键路径变长 | host tiling 保留旧两阶段 fallback key |

## 11. 最终判断（2026-10-15 17:21:32 CST 范围更正）

当前代码不是因为“没有在 ops-tensor 新建文件”而不规范：Stage 1 已经规范地复用了公开组件，当前
两阶段实现也是一个可编译、可独立打包、与 A5 standalone 数值对齐的保守实现。

用户已明确不允许修改其他 ops-nn 算子，因此上文 Phase A 只保留为历史方案，
本轮不抽取、不删除 standalone/fusion-local SiTU 源码。实际执行的是：

1. 在 ops-tensor 建立无 ops-nn DTO 依赖的 SiTU tile 和 SiTU+MX block epilogue；
2. 新建 A8W4 paired-half fused kernel，复用现有 weight prologue/MMAD/scheduler；
3. 只把 `grouped_matmul_situ_quant` 切到新组件。

实现结果、L0C 双半区修正、验证边界与局限以
[ops_tensor_phase_bcd_implementation.md](./ops_tensor_phase_bcd_implementation.md) 为准。

