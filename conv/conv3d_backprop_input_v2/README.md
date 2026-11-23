# Conv3DBackpropInputV2

## 产品支持情况

| 产品                                                     | 是否支持 |
| :------------------------------------------------------- | :------: |
| <term>Ascend 950PR&950DT系列产品</term>                   |    √     |
| <term>Atlas A3系列产品</term>|    √     |
| <term>Atlas A2系列产品</term> |    √     |
| <term>Atlas 200I/500 A2推理产品</term>    |     ×    |
| <term>Atlas推理系列产品</term>    |     ×    |
| <term>Atlas训练系列产品</term>    |     ×    |

## 功能说明

- 算子功能：计算三维卷积正向的输入张量$x$对损失函数$L$的梯度 $\frac{\partial L}{\partial x}$。

- 计算公式：

  $$
    \frac{\partial L}{\partial x_{n, c_{in}, d, i, j}} = \sum_{c_{out}=1}^{C_{out}} \sum_{r=1}^{k_D} \sum_{p=1}^{k_H} \sum_{q=1}^{k_W} \frac{\partial L}{\partial y_{n, c_{out}, d-r, i-p, j-q}}\cdot w_{c_{out}, c_{in}, r, p, q}
  $$

- 核间切K（Core-K-Split）：在满足生效条件时，算子会把归约轴 K（`Cout_g × kD × kH × kW`，沿 Cout 方向切分）拆成 `kSplit` 片，由多个 AI Core 协作计算各片的部分和，再按固定次序归约为最终结果，用于缓解"输出块数少于物理核数"（欠核）导致的算力利用率不足。该行为由 host 侧 tiling **自动判定、自动回退**，**不新增任何 attr、输入或输出，也不提供开关**；未命中生效条件时，算子走与基线完全一致的计算路径。详见[核间切K（Core-K-Split）特性说明](#核间切kcore-k-split特性说明)。

## 接口原型

```cpp
// 头文件：aclnnop/aclnn_convolution_backward.h
aclnnStatus aclnnConvolutionBackwardGetWorkspaceSize(
    const aclTensor     *gradOutput,
    const aclTensor     *input,
    const aclTensor     *weight,
    const aclIntArray   *biasSizes,
    const aclIntArray   *stride,
    const aclIntArray   *padding,
    const aclIntArray   *dilation,
    bool                 transposed,
    const aclIntArray   *outputPadding,
    int                  groups,
    const aclBoolArray  *outputMask,
    int8_t               cubeMathType,
    aclTensor           *gradInput,
    aclTensor           *gradWeight,
    aclTensor           *gradBias,
    uint64_t            *workspaceSize,
    aclOpExecutor      **executor)

aclnnStatus aclnnConvolutionBackward(
    void                *workspace,
    uint64_t             workspaceSize,
    aclOpExecutor       *executor,
    const aclrtStream    stream)
```

本算子采用两段式接口：先调用 `aclnnConvolutionBackwardGetWorkspaceSize` 获取 workspace 大小与执行器，再调用 `aclnnConvolutionBackward` 执行计算。当 `outputMask` 仅请求 `gradInput` 且 `transposed=false` 时，该接口路由到 Conv3DBackpropInputV2。**本特性不改变上述原型**（无新增入参、属性或出参），详见[输入输出契约](#输入输出契约)。

## 参数说明

| <div style="width:120px">参数名</div>  | <div style="width:120px">输入/输出/属性</div>  | <div style="width:380px">描述</div> | <div style="width:350px">数据类型</div>  | <div style="width:220px">数据格式</div> |
| ------------------| ------------------ | ------------------------------------------------------------------------------------ | ----------------- | --------------------- |
| input_size | 输入 | <ul><li>一维张量，给出待求梯度特征图的5D形状。</li><li>张量中整数的顺序由特征图格式决定，整数表示特征图各维度的长度。</li></ul> | INT32、INT64 | - |
| filter | 输入   | <ul><li>5D卷积核张量$w_{c_{out}, c_{in}, r, p, q}$。</li><li>$c_{out}$相当于'filter'的N维度。</li><li>$k_H$、$k_W$、$k_D$相当于'filter'的H维度、W维度和D维度。</li></ul> | FLOAT16、BFLOAT16、FLOAT32 | NCDHW、NDHWC、DHWCN |
| out_backprop | 输入 | <ul><li>5D输出梯度张量，等同于公式中的$\frac{\partial L}{\partial y_{n, c_{out}, d-r, i-p, j-q}}$。</li><li>数据格式与'y'一致。</li></ul> | FLOAT16、FLOAT32、BFLOAT16 | NDHWC、NCDHW |
| y  | 输出 | <ul><li>与'out_backprop'同格式的5D张量，即公式中的$\frac{\partial L}{\partial x_{n, c_{in}, d, i, j}}$。</li></ul> | FLOAT16、BFLOAT16、FLOAT32 | NDHWC、NCDHW |
| strides | 必填属性 | <ul><li>一个包含5个整数的元组或列表，用于指定滑动窗口在特征图每个维度上的步长。</li><li>轴顺序与特征图格式一致。</li></ul> | - | - |
| pads | 必填属性 | <ul><li>一个包含6个整数的元组或列表，用于指定特征图在各个方向上的填充量。</li><li>仅沿深度（D）、高度（H）和宽度（W）维度进行填充。</li><li>通过为各方向设置合适的填充值，可实现“SAME”和“VALID”两种填充模式。</li></ul> | - | - |
| dilations  | 可选属性 | <ul><li>一个包含5个整数的元组或列表，表示特征图各维度的膨胀（空洞）因子。</li><li>默认值为[1,1,1,1,1]。</li><li>轴顺序与特征图格式一致。</li></ul> | - | - |
| groups  | 可选属性 | <ul><li>整数，范围为[1,65535]，默认1。</li><li>表示从$c_{in}$到$c_{out}$的分组连接数。</li><li>$c_{in}$与$c_{out}$必须能被'groups'整除。</li><li>不同'groups'与dtype的组合支持见下方表格说明。</li></ul> | INT | - |
| data_format  | 可选属性 | <ul><li>字符串，取值必须为["NDHWC","NCDHW"]之一，默认"NDHWC"。对应关系为：batch(N)、depth(D)、height(H)、width(W)、channels(C)。</li><li>指定'out_backprop'与'y'的数据排布格式。</li></ul> | STRING | - |
| enable_hf32 | 可选属性 | <ul><li>布尔值，默认为false。用于控制是否开启HF32计算模式。</li><li>仅当输入数据类型为FLOAT32时生效。</li></ul> | BOOL | - |

- 特征图：正向卷积中的[输入特征图'x'](../conv3d_v2/README.md)。
- 不同groups取值与dtype的组合说明

    | groups |        dtype           | out_backprop format | filter format |     y format   |
    |--------|------------------------|---------------------|---------------|----------------|
    | =1     |FLOAT16/BFLOAT16/FLOAT32|       NCDHW         |      NCDHW    |     NCDHW      |
    | =1     |FLOAT16/BFLOAT16/FLOAT32|       NCDHW         |      NDHWC    |     NCDHW      |
    | =1     |FLOAT16/BFLOAT16/FLOAT32|       NCDHW         |      DHWCN    |     NCDHW      |
    | =1     |FLOAT16/BFLOAT16/FLOAT32|       NDHWC         |      NDHWC    |     NDHWC      |
    | =1     |FLOAT16/BFLOAT16/FLOAT32|       NDHWC         |      NCDHW    |     NDHWC      |
    | =1     |FLOAT16/BFLOAT16/FLOAT32|       NDHWC         |      DHWCN    |     NDHWC      |
    | \>1    |FLOAT16/BFLOAT16/FLOAT32|       NCDHW         |      NCDHW    |     NCDHW      |
    | \>1    |FLOAT16/BFLOAT16/FLOAT32|       NCDHW         |      NDHWC    |     NCDHW      |
    | \>1    |FLOAT16/BFLOAT16/FLOAT32|       NCDHW         |      DHWCN    |     NCDHW      |
    | \>1    |FLOAT16/BFLOAT16/FLOAT32|       NDHWC         |      NDHWC    |     NDHWC      |
    | \>1    |FLOAT16/BFLOAT16/FLOAT32|       NDHWC         |      NCDHW    |     NDHWC      |
    | \>1    |FLOAT16/BFLOAT16/FLOAT32|       NDHWC         |      DHWCN    |     NDHWC      |

## 约束说明

* input_size
    - 可输入的轴序列如下：
        - [batch, in_depth, in_height, in_width, in_channels]
        - [batch, in_channels, in_depth, in_height, in_width]
* out_backprop
    - N、C、D、H和W维度的取值范围必须在 [1,2147483647] 之间。
* filter
    - N(out_channels)、C(in_channels)和D维度的取值范围必须在 [1,2147483647] 之间。
    - H、W维度的取值范围必须在 [1,511] 之间。
* strides
    - N和C的维度必须为1。
    - Ascend 950PR&950DT系列产品：D、H和W维度的取值范围必须在 [1,2147483647] 之间。
    - Atlas A2系列产品、Atlas A3系列产品：H和W的维度的取值范围必须在 [1,63] 之间，D维度的取值范围必须在 [1,255] 之间。
* pads
    - 填充顺序为：[front, back, top, bottom, left, right]。
    - Ascend 950PR&950DT系列产品：D、H和W维度的取值范围必须在 [0,2147483647] 之间。
    - Atlas A2系列产品、Atlas A3系列产品：D、H和W维度的取值范围必须在 [0,255] 之间。
* dilations
    - N与C的维度必须为1。
    - Ascend 950PR&950DT系列产品：D、H和W维度的取值范围必须在 [1,2147483647] 之间。
    - Atlas A2系列产品、Atlas A3系列产品：H、W和D维度的取值范围必须在 [1,255] 之间。
* 由于硬件资源限制，算子在部分参数取值组合场景下会执行失败，请根据日志信息提示分析并排查问题。若无法解决，请单击 [Link](https://www.hiascend.com/support)获取技术支持。
* 核间切K 为算子内部的自动优化策略，不引入新的输入约束，也不改变参数、数据类型与数据格式的合法组合。是否生效由 host 侧 tiling 依据芯片型号、tiling 模板、形状规模与资源预算自动判定，不满足条件时自动回退到基线路径，调用方无需任何适配。

## 核间切K（Core-K-Split）特性说明

### 功能定位

dx 的并行度由输出块数 `totalCnt` 决定。当 `totalCnt` 远小于物理核数（DAV_3510 单卡 36 AI Core）时，大量核空闲，即"欠核"。

核间切K 把**归约轴 K 沿 Cout 切分**（不切 `kH`/`kW`，以免破坏 L1 内 im2col 的 tap 布局），每片由不同 AI Core 计算 fp32 部分和并写入 workspace，再由参与协作的各核 AIV（每核 2 个）以"**行段并行 + 片升序串行**"方式归约，cast 后写出各自行段的 `y`。

不变量：

- 既有输出块切分（M / N / Batch / Din）不变，不缩小 `baseM`/`baseN`；
- `y` 的 shape、dtype、format 与数值语义不变；
- 不新增 attr / 输入 / 输出，无开关（host 自动判定）。

### 生效条件（自动判定，无对外开关）

是否切K 由 host tiling 在 `DoLibApiTiling()` 末尾逐门判定，**所有门均为"与"关系**，任一不满足即回退为不切（`enableCoreKSplit=0`），并走基线路径。主要门控如下：

| 门 | 条件 | 说明 |
|----|------|------|
| 芯片 | `npuArch == DAV_3510` 且 `shortSocVersion == ASCEND950` | 显式排除 Ascend 350、960dt、960pr；Ascend 950 以外的产品恒不切 |
| 模板 | 仅 tiling key **101**（`inner_product`：`isBasicBlockTiling=true`、`kernelSplitMode=0`） | 96/97/98/99/100 等路径不参与 |
| KB | 未命中预置 tiling 快照（KB） | 命中即恒不切（保守分支，KB 条目不含切K 配置） |
| 特性互斥 | 非 `fullLoad`、非 C04、非 `kernel_split`、非 Fuse SoC、非 `localW`/`balancedM`；分组模式为 `ORIGIN`；`singleCoreDin == 1`；`groups > 1` 时需 `cin % cinG == 0` 且 `cout % group == 0` | 与既有并行/装载策略或形状形态互斥（vecTrans 仅在由 splitK 捷径引入时可共存） |
| dtype / 量化 | `y` 非 INT8、非 FP8E4M3、非 HIFLOAT8；`quantMode0 == 0` 且 `quantMode1 == 0` | 切片末步为纯 Cast，绕过 fixpipe 量化与向量 scale，故量化通路一律不切 |
| 类判定 | **U 类（欠核整轮）**：`totalCnt ≤ coreNum/2`；**T 类（尾轮）**：`r = totalCnt % coreNum ≠ 0`、`coreNum/r ≥ 2`、`R = totalCnt/coreNum < 7` | 见下方"类别说明" |
| 切片合法性 | `Cout_g/c0 ≥ 2`、`kSplit ≥ 2`、`totalCnt × kSplit ≤ coreNum` | `c0 = 32B / sizeof(dtype)`（2B dtype 为 16，4B dtype 为 8）；最后一条用于避免归约相被拆成多波次而互相等待 |
| 累加长度 | `sliceK = sliceCout × kH × kW ≤ 32768` **且** `mode == U` | 切片自承 K 轴，等价取代原核内 `kSegment` 的累加长度阈值；T 类因此不可达 |
| 算力强度 | `AI = macs / (aBytes + bBytes) ≥ 282 MAC/B` | `KSPLIT_AI_MIN`；`aBytes`（dy）含 `kD×kH×kW` 的 tap 放大（3×3×3 时为 27×）。切K 不复制 A/B，HBM 流量不变，带宽 bound 的 shape 切K 无收益 |
| 收益模型 | `estGain ≥ 0.13` | 由"计算 + 归约搬运与指令固定开销 + 1 次 barrier"代价模型预估，要求降幅 ≥13%（契约 10% + 3% 余量） |
| workspace | `wspK ≤ 64MB` **且** `sys + Wv + Ws' + wspK ≤ 256MB` | 双门；超限回退为不切，且**不缩小 `baseM`/`baseN`** |
| UB 预算 | 归约三块缓冲合计 `chunkM × singleCoreCin × (8 + sizeof(DstType))` 不超平台 UB | 不足则回退为不切（host 侧按平台上报 UB 保守校验，并与 kernel 同式） |

**类别说明**：

- **U 类（欠核整轮）**：所有输出块都按 K 切分，并行度由 `totalCnt` 提升至 `totalCnt × kSplit`；`blockIdx = b × kSplit + kIdx`。
- **T 类（尾轮）**：主轮仍整 K 计算且数值路径与基线逐字节一致（尾块不再由前 `r` 个核各多算一轮），尾块改由全部核按 K 切片协作。因上述"累加长度"门要求 `mode == U`，**T 类在当前实现中不可达**（产品构建与验证构建均如此）。

> 说明：在当前硬件与现网 shape 下，`AI` 全部小于 282 MAC/B（实测候选 `AI ∈ [10.4, 128]`），**产品构建不会有任何 shape 进入切K**，即对外表现为"零行为变化"。详见[性能说明](#性能说明o-7-收口)。

### 输入输出契约

| 项目 | 结论 |
|------|------|
| attr / 输入 / 输出 | **不变**。无新增属性、无新增张量、无新增 mask |
| aclnn 原型 | **不变**，仍为 `aclnnConvolutionBackward` 两段式（见[接口原型](#接口原型)） |
| dtype / format 组合 | **不变**，见[参数说明](#参数说明)中的 groups × dtype × format 表 |
| `y` 语义 | **不变**：shape、dtype、format 与数值含义（`∂L/∂x`）均与不切K 时一致 |
| workspace | 切K 生效时，usr workspace 在既有分区之后追加"K 切片部分和区"，`aclnnConvolutionBackwardGetWorkspaceSize` 返回的 `workspaceSize` 可能相应增大；**未生效时与基线数值完全相同** |
| 调用方适配 | **无需适配**：调用方只按返回的 `workspaceSize` 申请内存即可 |

### 精度口径

切K 改变了归约的**位置与次序**，因此切K shape 在数学上不可能与不切K 基线逐位（bit）一致；数值正确性按下述两条并存的口径判定，**任一不通过即判该用例 FAIL**：

| 判据 | 口径 | 说明 |
|------|------|------|
| **P1（权威门，必过）** | 逐元素 `abs(actual − golden) ≤ atol + rtol × abs(golden)`，且 `matched_ratio ≥ 0.99` | `rtol` / `atol`（含 ptol）逐用例取实参；未声明时按仓内精度标准取值 |
| **P2（补充加严门）** | `max_abs ≤ max(atol, 32 × ULP_dtype(max(abs(golden))))` | 量级归一：`ULP_dtype(v) = 2^(floor(log2(abs(v))) − m)`，`m = 10(FP16) / 7(BF16) / 23(FP32)`；`atol` 项与 P1 同源 |

- **未切K**（含当前产品构建下的全部现网 shape）：与基线**逐字节一致**，精度表现等同基线。
- 设备侧精度证据本轮覆盖 FP16 / BF16（含验证构建下的切K 用例）。FP32 受基线 `enableSplitK=1` 缺陷与测试载体固定 hf32 口径影响，设备侧证据待基线缺陷修复后补验，不在本轮结论范围内。

### 确定性保证

切K 路径满足"**同一输入、同一 shape，多次执行输出逐字节一致**"（同 context 连续 3 次 launch、跨进程重复执行均逐字节相等）。机制层面的保证：

| 层 | 保证 | 依据 |
|----|------|------|
| 部分和 | 每个"（输出块，K 切片）"片只有**一个写者**（该块的 AIC）；片内多段累加是同一核的程序序，不跨核竞争 | 片地址由 `(块, kIdx)` 唯一决定 |
| 归约 | 每个输出元素的累加次序恒为 `sliceIdx = 0,1,…,kSplit−1`（**片升序串行**），是 `kSplit` 的纯函数，**与 lane、核、到达时间无关**；无 partner、无写回 | 单轮行段归约 |
| 屏障 | 归约相**仅 1 次**全局就绪 barrier，之后无轮间同步、无写回 | `coreKSplitRounds ≡ 1`（仅契约留痕，kernel 不消费） |
| 末步 | `y` 的每个元素**唯一写者** = 拥有其行段的 lane，普通写（非 atomic） | 行段按 `laneIdx` 划分 |
| 反例排除 | 全流程**没有**跨核的原子累加；唯一的原子加发生在同一核内对**自己的**切片（程序序） | — |
| 未切K | 与基线逐字节一致（bit-exact） | 新增分支在 `enableCoreKSplit=0` 时全部不进入 |

### workspace 与资源占用

- 布局：usr workspace 顺序为 `[vecTrans 区 Wv][splitK 区 Ws'][K 切片部分和区 wspK]`；`wspK` 紧随既有分区并 512B 对齐，二者不重叠。
- 尺寸：`sliceM = CeilAlign(singleCoreM, 8)`，`sliceBytes = CeilAlign(sliceM × singleCoreCin × 4, 512)`，`wspK = 切片数 × sliceBytes`（U 类 `totalCnt × kSplit`，T 类 `r × kSplit`）。
- 预算双门：`wspK ≤ 64MB`（仅约束本特性**新增**区）且 `sys + Wv + Ws' + wspK ≤ 256MB`（本算子 usr workspace 总申报上限）；超限即回退不切，**不缩小 `baseM`/`baseN`**。
- U 类切K 时核内 `splitK` 被强制关闭（`enableSplitK=0`、`kSegment=0`），原 splitK 区不需要；`Wv`/`Ws'` 属基线既有分区，按原值申报。
- UB：归约相按每元素 `8 + sizeof(DstType)` 字节（FP16/BF16 为 10B、FP32 为 12B）核算三块缓冲（累加器 / 当前片暂存 / cast 后暂存），不足则回退。

### 内部 tiling data 增量（对外不可见）

切K 的实现依赖 host 与 kernel 之间的 tiling data 内部 ABI，**不是对外 schema**：proto、binary 注册的 dtype/format 组合均不变。新增 8 个字段，接在基线字段之后：

| 字段 | 类型 | 含义 |
|------|------|------|
| `enableCoreKSplit` | uint8 | 0 = 不切（默认）/ 1 = 切 |
| `coreKSplitMode` | uint8 | 0 = off / 1 = U（整轮）/ 2 = T（尾轮） |
| `coreKSplitNum` | uint8 | 协作核数 `kSplit`（默认 1） |
| `coreKSplitRounds` | uint8 | 归约相 barrier 次数，恒 1（0 = 不切；仅日志可观测，kernel 不消费） |
| `coreKSplitUsedCore` | uint32 | 生效时的 `blockDim` |
| `coreKSplitTailBlocks` | uint32 | 参与归约的输出块数（U 类 `totalCnt` / T 类 `r`） |
| `coreKSplitSliceCout` | uint32 | 每片 Cout 长度（`c0` 对齐） |
| `coreKSplitWspOffset` | uint32 | K 切片区在 usr workspace 内的字节偏移 |

字节布局（rebase 至上游最新 master 后）：上游把 polyphase 维度字段（`mDim/nDim/dDim/groupDim/singleCoreGroup/kValueSegment`）重排到结构尾部，基线字段 payload 止于 `[0, 280)`；本特性的 `enableCoreKSplit` 紧接其后落在 `offset 280`，8 个新增字段区间为 `[280, 300)`，尾部 `reservedK[4]` 补到 `[300, 304)`，结构总长 **304B**（`304 % 8 == 0`）。

### 性能说明（O-7 收口）

按需求 O-7 的"不适用"条款收口：**当前不存在通过算力强度门（`AI ≥ 282 MAC/B`）的现网 shape**，因此不对"目标类降幅 ≥10%"作判定，交付口径为"**机制落地 + 不退化（≤3%）+ 确定性达标**"。

| 项 | 结论 |
|----|------|
| 产品构建行为 | 全部现网 shape 在 `ai-gate` 被拒（`enableCoreKSplit=0`），与基线同路径 |
| 回归实测（相对记录基线） | 代表性候选 shape 偏差均 ≤3%（实测 +0.01% / −0.18% / +2.91%，其中 +2.91% 为与同快照构造基线比对；另 1 条无基线，仅记录 A/B 1.001×） |
| 切K / 关 A/B | 0.996× ~ 1.001×（**仅记录，不作为验收指标**）——这些 shape 均属带宽 bound，切K 不复制 A/B、HBM 流量不变，故无收益 |
| 可达性 | 若要出现可达 shape，需算力强度本质上抬升（`AI ∝ Cin`）或有效带宽/复用显著改善；届时应重新评估 `KSPLIT_AI_MIN` 与收益模型 |

> 说明：验证构建（host-only 将 `KSPLIT_AI_MIN` 置 0，kernel 不变）仅用于**功能 / 精度 / 确定性取证**，其 A/B 数据**不得用于性能验收**。

### 已知限制

| # | 限制 | 说明与影响 |
|---|------|-----------|
| 1 | **基线 `enableSplitK=1` 路径的原生缺陷** | 大 Cout（如 `Cout=4096`、`kSegment≈3632` 家族）在 master 上即可能出现 aicore exception（507015）或显著性能坍缩，与本次特性无关；已另行立项。本特性**不修复、也不掩盖**该缺陷，仅在切K 生效时强制 `enableSplitK=0` 以绕开它，未生效时行为与基线完全一致 |
| 2 | **当前硬件无非带宽 bound 可达 shape** | `AI` 门 282 拒绝全部现网候选（`AI ≤ 128`）⇒ 产品构建下切K 不生效、性能收益不可达；这是设计取舍（避免"无收益却改数值路径"），非实现缺陷 |
| 3 | **T 类（尾轮）设备侧不可达** | "累加长度"门要求 `mode == U`，T 类在产品构建与验证构建下均被拒；`t ≥ r` 的空闲 lane 边界仅由 host UT 覆盖，设备侧无落地路径 |
| 4 | **FP32 设备侧精度证据待补** | 受基线缺陷与测试载体固定 hf32 影响，本轮未取得 FP32 设备侧切K 精度证据；基线缺陷修复后补验 |

### 故障排查（`[CoreKSplit]` 日志）

切K 判定与结果通过 `OP_LOGD` 输出，统一前缀 `[CoreKSplit]`，可用 `grep CoreKSplit` 一次取全（需将日志级别开到 DEBUG）。命中启用时打印一行汇总：

```
[CoreKSplit] enable=1 mode=<0|1|2> kSplit=<n> totalCnt=<n> r=<n> usedCore=<n> sliceCout=<n> wspBytes=<n> rounds=1 estGain=<x.xxxx> chunkM=<n> xfer=<n>
```

未命中时打印 `enable=0` 及对应的拒绝原因。常见拒绝日志含义与建议：

| 日志片段 | 含义 | 建议 |
|----------|------|------|
| `ai-gate reject: AI=<x> < 282.0 (a=… b=… bytes=… macs=…)` | 算力强度不足（最常见） | 属预期行为：该 shape 为带宽 bound，切K 无收益。若确认 shape 应为算力 bound，请核对 `Cin`/`kD·kH·kW` 与 dtype 字节数后反馈 |
| `reject=d7-gate1 wspK=<n>` | 新增切K 区超过 64MB | 属预期回退；如确有需要，请评估降低单块规模（会改变数值路径，不默认启用） |
| `enable=0 (gate2 rollback) total=<n>` | usr workspace 总申报超过 256MB | 属预期回退；检查是否同时开启了 `vecTrans`/`splitK` 等占用较大的既有分区 |
| `reject=d1-kb-hit` | 命中预置 tiling 快照（KB） | 属预期行为（KB 条目不含切K 配置） |
| `reject=d2-arch` / `reject=d2-soc` / `reject=d2-no-compileinfo` | 非 DAV_3510 / 非 Ascend 950 / 取不到编译信息 | 检查目标芯片与软件包是否匹配；非 950 产品恒不切，属预期 |
| `reject=y-int8` / `reject=y-fp8/fp8e4m3` / `reject=quant enabled` | 输出 dtype 或量化配置不在支持范围内 | 属预期行为；量化通路不支持切K |
| `reject=d4-totalcnt0` | 输出块数为 0（空 shape 或参数异常） | 核对 `input_size`、`strides`、`pads`、`dilations` 与 `filter` 形状 |
| `reject=d4-ksplitreq=<n>` / `reject=d5-ksplit<2` | 尾轮不可切 / 实际片数 <2 | 属预期回退（块数或 Cout 规模不足） |
| `reject=d6-estgain=<x>` | 收益模型预估降幅 <13% | 属预期回退（计算量不足以摊销归约与 barrier 开销） |
| `d5b reject: totalCnt=<n> × kSplit=<n> > coreNum=<n>` | 协作核数超过物理核数（防御门，避免多波次 barrier 死锁） | 属预期回退；如频繁出现请反馈 |
| `d5p reject: sliceK=<n> > 32768` | 单片累加长度超过阈值 | 属预期回退（该形态在切K 路径下不受支持） |
| `ub-budget reject: need=<n> > platformUb=<n>` | 归约缓冲超出平台 UB | 属预期回退；检查 `Cin`/dtype 与平台 UB 上报值 |
| `splitK disabled by coreK(v1.5): enableSplitK=0 useUbAccum=0 kSegment=0` | 切K 生效并强制关闭核内 splitK | 正常信息，标识已进入切K 路径 |

补充说明：

- 部分互斥门（`vecTrans`（非 splitK 捷径）、`fullLoad`、C04、`kernel_split`、Fuse SoC、`localW`、small-kernel、`singleCoreDin != 1`、group 整除性，以及 T 类的 `mode != U`）**不打印拒绝日志**，直接返回不切。排障时若"没有 `enable=1` 行、也没有对应 reject 行"，应逐门复算上述条件。
- 若遇到 aicore exception / 错误码 507015，且该 shape 的基线 tiling 为 `enableSplitK=1`（`kSegment > 0`），请按[已知限制](#已知限制)第 1 条处理（属基线缺陷，与切K 无关）。

## 返回值与错误码

两段式接口均返回 `aclnnStatus` 状态码：

| 返回值 | 含义 |
|--------|------|
| `ACLNN_SUCCESS`（0） | 成功 |
| `ACLNN_ERR_PARAM_NULLPTR`（161001） | 参数校验错误，存在非法的 nullptr |
| `ACLNN_ERR_PARAM_INVALID`（161002） | 参数校验错误，如 shape / dtype / format / 属性取值不合法或超出[约束说明](#约束说明)的范围 |
| `ACLNN_ERR_RUNTIME_ERROR`（361001） | API 内部调用 NPU Runtime 接口异常 |
| `ACLNN_ERR_INNER_XXX`（561xxx） | API 内部异常 |

完整状态码与排查方式参见[aclnn返回码](../../docs/zh/context/aclnn_return_code.md)。切K 为内部策略，**不新增任何错误码**；其回退不产生错误返回。

## 调用说明

| 调用方式  | 样例代码  | 说明                 |
| -----------  | ------------------- | ---------- |
| aclnn接口   | [test_aclnn_conv3d_backprop_input_v2](examples/test_aclnn_conv3d_backprop_input_v2.cpp)  | 通过[aclnnConvolutionBackward](../convolution_backward/docs/aclnnConvolutionBackward.md)接口方式调用Conv3DBackpropInputV2算子 |

## 调用示例

以下为最小调用骨架（省略了 device / stream 初始化与张量数据填充，假设 stream 已就绪），完整可编译样例见 [test_aclnn_conv3d_backprop_input_v2](examples/test_aclnn_conv3d_backprop_input_v2.cpp)：

```cpp
#include "acl/acl.h"
#include "aclnnop/aclnn_convolution_backward.h"

// gradOutput / input / weight / gradInput 等 aclTensor 与 biasSizes / strides / pads / dilations
// 等 aclIntArray，均按“参数说明”创建
// outputMask = {true, false, false} 表示只求 gradInput（即本算子的输出 y）
bool outputMask[3] = {true, false, false};
aclBoolArray *outMask = aclCreateBoolArray(outputMask, 3);

uint64_t workspaceSize = 0;
aclOpExecutor *executor = nullptr;
aclnnStatus ret = aclnnConvolutionBackwardGetWorkspaceSize(
    gradOutput, input, weight,
    biasSizes, strides, pads, dilations,
    /*transposed=*/false, outputPadding, /*groups=*/1,
    outMask, /*cubeMathType=*/1,
    gradInput, /*gradWeight=*/nullptr, /*gradBias=*/nullptr,
    &workspaceSize, &executor);

// 按返回的 workspaceSize 申请 device 内存（切K 生效时该值可能增大，无需特殊处理）
void *workspaceAddr = nullptr;
if (workspaceSize > 0) {
    aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
}

ret = aclnnConvolutionBackward(workspaceAddr, workspaceSize, executor, stream);
aclrtSynchronizeStream(stream);
```

调用方无需为核间切K 做任何额外设置：是否切K 由算子内部根据芯片型号、tiling 模板、形状与资源预算自动决定，未生效时与基线行为一致。
