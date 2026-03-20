# ReluV3
## 一、需求背景
### 1.1 需求来源
通过社区任务完成开源仓算子贡献的需求
### 1.2 背景介绍
本 Ascendc ReluV3 算子在逻辑功能上对标TBE ReluV2算子
#### 1.2.1 ReluV2算子实现优化
基于ReluV2算子历史TBE版本使用Ascend C编程语言进行优化。
ReluV2算子实现路径为：
```
/home/developer/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/impl/ops_legacy/relu_v2.py
```
算子信息库路径为：
```
/home/developer/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/config/ascend910b/aic-ascend910b-ops-info-legacy.json
```
#### 1.2.2 ReluV2算子现状分析
##### 1.2.2.1 TBE算子支持的数据类型和数据格式
**数据类型支持：**
输入 x：float16、float32、int8、int32、uint8、bfloat16
输出 y：与输入 x 同 dtype
输出 mask：uint1
**格式与约束：**
支持格式：ND、NCHW、NHWC、NC1HWC0
约束：输入 x 的最后一维必须为 8 的倍数；形状元素总数不超过 2147483648。
##### 1.2.2.2 TBE算子实现描述
- 算子功能：激活函数，返回与输入tensor shape相同的tensor，tensor中value大于等于0时，取该value，小于0，取0。
- 计算公式：
$$
\mathrm{reluv2}(self)=
\begin{cases}
self, & self \ge 0 \\
0, & self < 0
\end{cases}
$$
##### 1.2.2.3 TBE算子实现流程图
TBE版本的整体流程图如下图所示：
```mermaid
graph TD
    %% 入口
    Start([relu_v2]) --> GetSoc[cce_product = tbe_platform.get_soc_spec 'SHORT_SOC_VERSION']
    GetSoc --> Check310P{cce_product == 'Ascend310P'}
    Check310P -- 满足 --> SetFlag[operation.get_context.add 'ElewiseMaskFlag', 'Mask']
    Check310P -- 不满足 --> GetInfo
    SetFlag --> GetInfo
    GetInfo[shape = x.get 'shape'<br/>dtype = x.get 'dtype' .lower<br/>para_check.check_shape shape<br/>para_check.check_dtype dtype, check_list]
    GetInfo --> Classify[ins = classify x, OpPatternMode.ELEWISE<br/>schedules, tensors = #91;#93;, #91;#93;]
    Classify --> ForLoop[for _x in ins]
    ForLoop --> ComputeCtx[with tbe.compute :<br/>shape_x = shape_util.variable_shape _x<br/>input_data = tvm.placeholder shape_x#91;0#93;, dtype]
    %% relu_v2_compute 内部逻辑
    ComputeCtx --> Init[inp_dtype = x.dtype<br/>shape = x.shape<br/>compatible_dtype = x.dtype<br/>vcmp_support = tbe_platform.api_check_support]
    %% 类型转换分支
    Init --> CheckBF16{if inp_dtype == 'bfloat16'}
    CheckBF16 -- 满足 --> CastFP32[x = tbe.cast_to x, 'float32'<br/>compatible_dtype = 'float32']
    CheckBF16 -- 不满足 --> CheckInt8{elif inp_dtype in 'int8', 'uint8' <br/>or not vcmp_support}
    CheckInt8 -- 满足 --> CastFP16[x = tbe.cast_to x, 'float16'<br/>compatible_dtype = 'float16']
    CheckInt8 -- 不满足 --> ReluLogic
    CastFP32 --> ReluLogic
    CastFP16 --> ReluLogic
    %% ReLU 计算分支
    ReluLogic{if tbe_platform.api_check_support 'tbe.dsl.vrelu'}
    ReluLogic -- 满足 --> VRelu[data_res = tbe.vrelu x]
    ReluLogic -- 不满足 --> VMax[tensor_zero = tbe.broadcast tvm.const 0, shape<br/>data_res = tbe.vmax x, tensor_zero]
    VRelu --> PostCast
    VMax --> PostCast
    %% 结果回转分支
    PostCast{if inp_dtype == 'bfloat16'}
    PostCast -- 满足 --> RoundBF16[data_res = tbe.round data_res, inp_dtype]
    PostCast -- 不满足 --> PostCheckInt8{elif inp_dtype in 'int8', 'uint8' <br/>or not vcmp_support}
    PostCheckInt8 -- 满足 --> CastBack[data_res = tbe.cast_to data_res, inp_dtype]
    PostCheckInt8 -- 不满足 --> SocCheck
    RoundBF16 --> SocCheck
    CastBack --> SocCheck
    %% SOC 特殊处理与 Mask 生成
    SocCheck{if tbe_platform.get_soc_spec in Ascend910B, Ascend910_93 <br/>and inp_dtype == 'int32'}
    SocCheck -- 满足 --> SocCast[x = tbe.cast_to x, 'float32']
    SocCheck -- 不满足 --> GenMask
    SocCast --> GenMask
    GenMask[mask = tbe.vcmp x, 0, 'gt', 'bit']
    %% 调度与编译
    GenMask --> AppendTensors[tensors.append input_data, res, res_mask]
    AppendTensors --> AutoSch[with tvm.target.cce :<br/>sch = tbe.auto_schedule res, res_mask<br/>schedules.append sch]
    AutoSch --> ForLoop
    ForLoop -- 循环结束 --> Build[config = name: kernel_name, tensor_list: tensors<br/>tbe.build schedules, config]
    Build --> End([end])
```

## 二、需求分析

### 2.1 外部组件依赖
不涉及外部组件依赖。
### 2.2 内部适配模块
适配Aclnn接口调用。
### 2.3 需求模块设计
#### 2.3.1 AscendC算子原型
|名称|类别|dtype|format|shape|介绍|
|-|-|-|-|-|-|
|x|输入|float16、float32、int8、int32、uint8、bfloat16|NC1HWC0|最后一维须为 8 的倍数|待进行 ReluV3 计算的输入张量，公式中的 self|
|y|输出|float16、float32、int8、int32、uint8、bfloat16|NC1HWC0|与 x 相同|ReLU 结果，y = max(x, 0)；dtype 与输入 x 保持一致|
|mask|输出|uint1|ND|与 x 相同|比较掩码，x > 0 时该位为 1，否则为 0（bit-packed 存储，8 个元素压缩为 1 字节）|

#### 2.3.2 AscendC算子相关约束
无
## 三、需求详细设计
### 3.1 使能方式
Aclnn 直调
### 3.2 需求总体设计
#### 3.2.1 host侧设计
##### 3.2.1.1 分核策略
采用 **均匀分配（大核/小核双池）** 策略将数据块分摊到各核，任意两核间处理的数据块数差至多为 1。
##### 3.2.1.2 数据分块和内存优化策略
**Mask 对齐约束与数据块粒度**
- mask 为 uint1 类型（1 bit/元素），从 UB 搬运到 GM 时需满足 DMA 的 32 Bytes 对齐要求。
最小对齐单元为：$32\text{Bytes} \times 8\text{Bits/Byte} = 256\text{Bits}$。即 256 个元素对应 256 bits 的 mask。因此，每个计算批次（Tile）处理的元素个数 `blockLen` **必须是 256 的倍数**，才能保证 mask 搬运地址与长度均满足 32 Bytes 对齐。
- 此外，`blockLen` 还须满足向量指令对齐（$\dfrac{256}{\text{sizeof}(U)}$ 的整数倍）及 UB 容量约束，最终取各约束的交集。
---
**数据块切分方案及理由**
输入张量被展平为长度为 $N = \prod_i \text{shape}[i]$ 的一维序列。采用**均匀分配（大核/小核双池）**策略
**均匀分配切分公式**
设 `blockLen` 由 mask 对齐、向量对齐及 UB 约束共同决定，将 $N$ 个元素以 `blockLen` 为粒度划分为若干块：
$$\text{totalBlocks} = \left\lceil \frac{N}{\text{blockLen}} \right\rceil$$
实际启用的核心数不超过物理核数且不多于实际块数：
$$\text{blockNum} = \min\left(C,\ \text{totalBlocks}\right)$$
将 $\text{totalBlocks}$ 均匀分配给 $\text{blockNum}$ 个核，商余分别确定"大核"和"小核"的迭代次数：
$$\text{loopCount} = \left\lfloor \frac{\text{totalBlocks}}{\text{blockNum}} \right\rfloor, \quad \text{bigCoreCount} = \text{totalBlocks} \bmod \text{blockNum}$$
- **大核**（前 `bigCoreCount` 个核）：每核执行 `loopCount + 1` 次迭代，处理 `(loopCount + 1) * blockLen` 个元素
- **小核**（后 `blockNum - bigCoreCount` 个核）：每核执行 `loopCount` 次迭代，处理 `loopCount * blockLen` 个元素
最后一次迭代若不足 `blockLen` 个元素（即 $N \bmod \text{blockLen} \neq 0$），框架自动处理尾部边界，实际搬运与计算量相应减少。
---
**LocalMemory（UB）使用分析**
UB 大小由 tiling 阶段通过 `GetCoreMemSize(CoreMemType::UB)` 从平台获取，不同芯片规格不同。
kernel 侧通过 `TPipe` 管理 UB，使用深度为 `BUFFER_NUM = 2` 的队列实现**双缓冲（Double Buffer）**：当前 tile 执行向量计算时，另一个 buffer 异步预取下一批数据，DMA 搬运与向量计算完全并行，有效隐藏访存延迟。
每个核处理 `tileDataNum` 个元素为一个 tile，UB 中同时持有以下缓冲区：
|缓冲区|队列类型|深度|单槽大小|说明|
|-|-|-|-|-|
|`inputQueueX`|VECIN|2|$\text{tileDataNum} \times \text{sizeof}(U)$|搬入输入 x，CopyIn 与 Compute 共享|
|`outputQueueY`|VECOUT|2|$\text{tileDataNum} \times \text{sizeof}(U)$|ReLU 结果 y 的输出缓冲|
|`outputQueueMask`|VECOUT|2|$\left\lceil \dfrac{\text{tileDataNum}}{8} \right\rceil$ 字节|bit-packed mask 的输出缓冲，约为 x 的 1/8|
|`tmpBuf0`|VECCALC|1|$\text{tileDataNum} \times 4$ 字节|仅 bfloat16 路径使用，用于 Cast 至 float32 的中间结果|

UB 总用量为：
$$
\text{UBtotal} = \text{BUFFERNUM} \times \text{tileDataNum} \times \bigl(2 \times \text{sizeof}(U)\bigr) + \text{BUFFERNUM} \times \left\lceil \frac{\text{tileDataNum}}{8} \right\rceil + \text{tmpBuf}
$$
mask 缓冲约为数据缓冲的 $\frac{1}{8}$，实际影响可忽略。tiling 阶段按下式估算 `tileBlockNum`（每 tile 占用的 32 Bytes 块数），其中 `ubDataNumber = 3`（对应 x / y / tmpBuf 三个数据类型相同的缓冲）：
$$
\text{tileBlockNum} = \left\lfloor \frac{\text{UBSIZE}}{\text{BLOCKSIZE} \times \text{BUFFERNUM} \times \text{ubDataNumber}} \right\rfloor
$$
`tileDataNum` 由 `tileBlockNum` 与元素字节数推导，并需向下对齐到 256 的倍数，以保证 mask 搬运满足 32 Bytes 对齐要求。host 侧另为系统 workspace 预留固定空间，不占用 UB。
##### 3.2.1.3 tilingKey规划策略

|tilingKey|调度模式|说明|
|-|-|-|
|`ELEMENTWISE_TPL_SCH_MODE_0` (0)|空输入快速退出|输入元素数为 0 时直接返回，不启动 tile 循环|
|`ELEMENTWISE_TPL_SCH_MODE_1` (1)|正常逐 tile 处理|按大核/小核双池策略循环处理所有 tile|

#### 3.2.2 kernel侧设计
##### 3.2.2.1 kernel侧实现描述
kernel 侧采用 `TPipe` + `TQue` 手动管理 UB 的方式实现。dtype 由编译时注入的 `DTYPE_X` 宏决定，kernel 入口实例化 `ReluV3<DTYPE_X>` 模板类；`TILING_KEY_IS` 宏仅用于调度模式分发（空输入快速退出 vs 正常 tile 循环）。`mask` 全链路按 `uint1` 语义实现，GM 侧按 bit-packed 方式写回（`ceil(N/8)` 字节）。
每个 `ReluV3<T>` 模板类包含三个 UB 队列（`inputQueueX`、`outputQueueY`、`outputQueueMask`），以及用于 bfloat16/整型路径类型转换的 `tmpBuf0`，通过 `Process()` 方法驱动 tile 循环：
**输出 y 数据流（ReLU 结果）：**
$$
\text{CopyIn}(x) \xrightarrow{\text{[Cast} \to \text{float]}} x_{cast} \xrightarrow{\text{Maxs}(x, 0)} y_{tmp} \xrightarrow{\text{[Cast} \to T\text{]}} y \xrightarrow{\text{CopyOut}} \text{GM}
$$
**输出 mask 数据流（比较掩码）：**
$$
\text{CopyIn}(x) \xrightarrow{\text{Compare}(x > 0,\ \text{bit-packed})} \text{masklocal} \xrightarrow{\text{CopyOut}} \text{GM (uint1)}
$$
两条输出路径复用同一次 `CopyIn` 搬入的 `xLocal` 缓冲，在 `Compute` 中先生成 y，再生成 mask，最后分别通过 `CopyOut` 写回 GM。双缓冲通过队列深度 `BUFFER_NUM = 2` 实现，DMA 搬运与向量计算交替进行。Cast 路径仅在需要类型转换的 dtype（bfloat16、int8、uint8）下执行，float16/float32/int32 路径直接对原始类型做 `Maxs` 和 `Compare`。
##### 3.2.2.2 AscendC实现流程图
```mermaid
graph TD
    Start([relu_v3 Kernel 入口]) --> GetTiling["GET_TILING_DATA<br>获取 tilingData"]
    GetTiling --> InstOp["ReluV3<DTYPE_X> op<br>编译期由 DTYPE_X 宏确定模板类型"]
    InstOp --> KeyDispatch{TILING_KEY_IS?}
    KeyDispatch -- "SCH_MODE_0: 空输入" --> EmptyReturn["直接返回，不启动 tile 循环"]
    KeyDispatch -- "SCH_MODE_1: 正常处理" --> Init["op.Init(x, y, mask, tilingData)<br>绑定 GM 地址，初始化 TPipe 队列<br>inputQueueX / outputQueueY / outputQueueMask / tmpBuf0"]
    Init --> Process["op.Process()<br>tile 循环：i = 0..tileNum-1"]
    Process --> CopyIn["CopyIn(i)<br>DataCopy: GM → inputQueueX<br>EnQue xLocal"]
    CopyIn --> Compute["Compute(i)<br>DeQue xLocal"]
    Compute --> CheckCast{需要类型转换?<br>bfloat16 / int8 / uint8}
    CheckCast -- 是 --> CastIn["Cast(xLocal → tmpBuf0/floatType)<br>中间类型计算"]
    CheckCast -- 否 --> MaxsOp["Maxs(yLocal, xLocal, 0)<br>y = max(x, 0)"]
    CastIn --> MaxsOp
    MaxsOp --> CastBack{需要回转?}
    CastBack -- 是 --> CastOut["Cast(tmpBuf0 → yLocal, T)"]
    CastBack -- 否 --> CompareOp
    CastOut --> CompareOp["Compare(maskLocal, xLocal, 0, CMPMODE::GT)<br>bit-packed mask 生成"]
    CompareOp --> EnQueOut["EnQue yLocal → outputQueueY<br>EnQue maskLocal → outputQueueMask"]
    EnQueOut --> CopyOut["CopyOut(i)<br>DataCopy: outputQueueY → GM y<br>DataCopy: outputQueueMask → GM mask"]
    CopyOut --> End([结束])
```

##### 3.2.2.3 AscendC实现流程图与TBE流程图存在的差异点和原因
|差异点|TBE 实现|AscendC 实现|原因|
|-|-|-|-|
|**调度方式**|`tbe.auto_schedule` 自动生成分块、双缓冲、DMA 策略|手动 `CopyIn → Compute → CopyOut` + `TQue`（深度 2）显式双缓冲|AscendC 将调度控制权交给开发者，可精确控制 UB 分配与流水节拍|
|**数据类型分发**|运行时 `if/elif` 判断 `inp_dtype`，每次调用均执行分支|`DTYPE_X` 宏编译期注入，`if constexpr` 零运行时开销静态选路|各 dtype 单独编译 binary，运行时无类型判断开销|


### 3.3 支持硬件
Atlas A2 训练系列产品/Atlas A2 推理系列产品
### 3.4 算子约束限制
输入 x 的最后一维须为 8 的倍数；输入张量元素总数不超过 2147483648
## 四、特性交叉分析
## 五、可维可测分析
### 5.1 精度标准/性能标准
|验收标准|描述（不涉及说明原因）|标准来源|
|-|-|-|
|精度标准|算子计算精度需满足AscendOpTest工具默认阈值|算子任务书|
|性能标准|所有核计算场景下性能不低于原 TBE 算子 95%，算子整体性能与原 TBE 算子持平|算子任务书|
### 5.2 兼容性分析
新算子，不涉及兼容性分析
