# MaxPool3D 算子设计文档

## 一、需求背景

### 1.1 需求来源

通过社区任务完成 `MaxPool3D` 算子在 `ops-nn` 开源仓中的 Ascend C 实现与 aclnn 适配。

### 1.2 背景介绍

#### 1.2.1 MaxPool3D 算子实现优化

`MaxPool3D` 对 5D 输入张量执行三维最大池化。输入按照 `data_format` 解释为 `NDHWC` 或 `NCDHW`，在 D/H/W 三个空间维度上根据 `ksize`、`strides`、`padding`、`pads`、`dilation`、`ceil_mode` 计算池化窗口，并输出窗口内最大值。

当前实现参考 CANN 内置算子原型、算子信息库和既有语义完成对齐。aclnn 入口参数顺序与
`op_api/aclnn_max_pool3_d.cpp`、`op_host/max_pool3_d_def.cpp` 中的属性注册顺序保持一致。

#### 1.2.2 MaxPool3D 算子现状分析

##### 1.2.2.1 算子支持的数据类型和数据格式

内置原型 `nn_pooling_ops.h` 中 `MaxPool3D` 输入/输出支持 `DT_FLOAT16`、`DT_FLOAT32`、`DT_DOUBLE`、`DT_BF16`。`data_format` 支持 `NDHWC` 和 `NCDHW`。`ascend910b` 算子信息库中 `MaxPool3D` 条目声明 `dynamicFormat=true`、输入输出 `shape=all`，属性列表为 `ksize,strides,padding,pads,dilation,ceil_mode,data_format`。

当前 Ascend C 实现注册在 `op_host/max_pool3_d_def.cpp` 中，支持 `DT_FLOAT16`、`DT_FLOAT`、`DT_BF16`，storage format 为 `FORMAT_ND`，通过 `data_format` 解释逻辑布局。

| 项目 | 原型能力 | 当前 Ascend C 实现 |
| --- | --- | --- |
| 输入 | `x` | `x` |
| 输出 | `y` | `y` |
| dtype | float16/float32/double/bfloat16 | float16/float32/bfloat16 |
| storage format | dynamic format | ND |
| logical format | NDHWC/NCDHW | NDHWC/NCDHW |
| attrs | ksize/strides/padding/pads/dilation/ceil_mode/data_format | 一致 |

##### 1.2.2.2 当前 Ascend C 算子实现描述

当前实现由 `op_api`、`op_host`、`op_graph` 和 `op_kernel` 共同完成：

- `op_host/max_pool3_d_def.cpp` 注册算子原型、输入输出 dtype/format 和属性。
- `op_host/max_pool3_d_infershape.cpp` 完成 shape 推导。
- `op_host/max_pool3_d_tiling.cpp` 校验 shape/attrs，计算输出维度、分核参数、workspace 和 tiling data。
- `op_kernel/max_pool3_d.cpp`、`op_kernel/max_pool3_d.h` 根据 tiling data 执行计算。
- `op_api/aclnn_max_pool3_d.cpp` 提供 aclnn 两段式接口。

当前只注册一个模板 tilingKey：`MAX_POOL3_D_TPL_SCH_MODE_GENERAL`。kernel 内根据 dtype、`data_format`、
窗口形状和 channel 数选择通用路径、NDHWC 连续 C 维向量路径，以及若干 2x2x2 专项路径。

核心计算逻辑如下：

1. 读取 tiling 中的输入输出维度、窗口大小、步长、dilation、padding。
2. 将输出线性索引映射到输出坐标。NCDHW 路径解码为 `n/c/od/oh/ow`，NDHWC 路径解码为 `n/od/oh/ow/c`。
3. 计算输入窗口起点：

```text
dStart = od * sD - fPad
hStart = oh * sH - tPad
wStart = ow * sW - lPad
```

4. 计算窗口终点：

```text
dEnd = min(dStart + (kD - 1) * dD + 1, dIn)
hEnd = min(hStart + (kH - 1) * dH + 1, hIn)
wEnd = min(wStart + (kW - 1) * dW + 1, wIn)
```

5. 对起点小于 0 的维度按 dilation 修正到第一个合法位置。
6. 以 `-inf` 初始化最大值，按 `dilation` 遍历 D/H/W 窗口，读取合法输入元素。
7. 若当前值大于最大值，或当前值为 NaN，则更新最大值。
8. 将最大值转换为输出 dtype 并写回 `y`。

##### 1.2.2.3 当前 Ascend C 算子实现流程图

```mermaid
graph TD
    A[aclnn调用] --> B[op_host注册和校验attrs]
    B --> C[InferShape推导输出shape]
    C --> D[Tiling计算输出维度和分核]
    D --> E[填充MaxPool3DTilingData]
    E --> F[设置MAX_POOL3_D_TPL_SCH_MODE_GENERAL]
    F --> G[进入max_pool3_d kernel]
    G --> H[读取tiling参数]
    H --> I{选择kernel路径}
    I --> J[通用逐元素路径]
    I --> K[NDHWC连续C维向量路径]
    I --> L[2x2x2专项路径]
    J --> M[计算输出线性索引]
    K --> M
    L --> M
    M --> N{data_format}
    N -- NCDHW --> O[解码n/c/od/oh/ow]
    N -- NDHWC --> P[解码n/od/oh/ow/c]
    O --> Q[计算窗口start/end]
    P --> Q
    Q --> R[修正padding外起点]
    R --> S[以-inf初始化maxval]
    S --> T[遍历kd/kh/kw]
    T --> U[读取输入元素]
    U --> V{val更大或val为NaN}
    V -- 是 --> W[更新maxval]
    V -- 否 --> X[保持maxval]
    W --> Y{窗口遍历完成}
    X --> Y
    Y -- 否 --> T
    Y -- 是 --> Z[写回y]
    Z --> AA[return]
```

## 二、需求分析

### 2.1 外部组件依赖

| 外部依赖 | 使用位置 | 作用 |
| --- | --- | --- |
| Ascend C kernel API | `op_kernel/max_pool3_d.h` | 使用 `GlobalTensor`、`TPipe`、`TQue`、`TBuf`、`DataCopyPad`、`Max` |
| GE/GERT 注册接口 | `op_graph`、`op_host` | 注册原型、shape 推导、dtype 推导、tiling |
| ACLNN 接口 | `examples/test_aclnn_max_pool3_d.cpp` | 两段式调用 `aclnnMaxPool3DGetWorkspaceSize` 和 `aclnnMaxPool3D` |
| PlatformAscendC | `op_host/max_pool3_d_tiling.cpp` | 获取 AIV 核数和 lib api workspace 大小 |

### 2.2 内部适配模块

| 模块 | 文件 | 作用 |
| --- | --- | --- |
| 原型模块 | `op_graph/max_pool3_d_proto.h` | 定义 `MaxPool3D` 输入、输出和属性 |
| 图推导模块 | `op_graph/max_pool3_d_graph_infer.cpp` | 输出 dtype 跟随输入 dtype |
| host 注册模块 | `op_host/max_pool3_d_def.cpp` | 注册 dtype、format、属性和 `ascend910b` AICore 配置 |
| shape 推导模块 | `op_host/max_pool3_d_infershape.cpp` | 根据输入 shape 和属性推导输出 shape |
| tiling 模块 | `op_host/max_pool3_d_tiling.cpp` | 计算分核和 `MaxPool3DTilingData` |
| kernel 模块 | `op_kernel/max_pool3_d.cpp`、`op_kernel/max_pool3_d.h` | 完成最大池化计算 |
| L0 API 模块 | `op_api/max_pool3_d.cpp`、`op_api/max_pool3_d.h` | 封装 AICore launch，创建中间输出 Tensor |
| ACLNN API 模块 | `op_api/aclnn_max_pool3_d.cpp`、`op_api/aclnn_max_pool3_d.h` | 提供两段式 aclnn 接口，完成参数校验、连续化和 ViewCopy |

### 2.3 需求模块设计

#### 2.3.1 Ascend C 算子原型

| 名称 | 类别 | dtype | shape | 说明 |
| --- | --- | --- | --- | --- |
| x | 输入 | float16/float32/bfloat16 | NDHWC: `[N,D,H,W,C]`；NCDHW: `[N,C,D,H,W]` | 输入张量 |
| y | 输出 | 与 x 相同 | NDHWC: `[N,outD,outH,outW,C]`；NCDHW: `[N,C,outD,outH,outW]` | 输出张量 |
| ksize | 属性 | list_int | 长度 1/3/5 | D/H/W 窗口大小 |
| strides | 属性 | list_int | 长度 1/3/5 | D/H/W 滑窗步长 |
| padding | 属性 | string | 标量 | `VALID/SAME/CALCULATED` |
| pads | 属性 | list_int | 长度 6 | `[front, back, top, bottom, left, right]` |
| dilation | 属性 | list_int | 长度 1/3/5 | D/H/W 采样间隔 |
| ceil_mode | 属性 | int | 0 或 1 | 输出尺寸取整方式 |
| data_format | 属性 | string | 标量 | `NDHWC/NCDHW` |

#### 2.3.2 Ascend C 算子相关约束

与 TBE 原型相比，当前 Ascend C 实现未覆盖 `double` dtype。其余当前实现约束如下：

- 输入输出 rank 必须为 5。
- storage format 为 `ND`。
- `data_format` 仅支持 `NDHWC` 和 `NCDHW`。
- `padding` 仅支持 `VALID`、`SAME`、`CALCULATED`。
- `pads` 必须为长度 6，各值非负且小于对应窗口大小。
- `ksize/strides/dilation` 支持长度 1、3、5，长度 5 时 N/C 位置必须为 1，实际 D/H/W 参数必须大于 0。
- `ksizeD*ksizeH*ksizeW <= 255`，`stridesD/H/W < 64`，`ceil_mode` 取值为 0 或 1。
- 不支持广播、argmax 输出和反向计算。

## 三、需求详细设计

### 3.1 使能方式

当前实现适配 ACLNN 调用框架。调用流程为：

```text
aclnnMaxPool3DGetWorkspaceSize(...)
aclnnMaxPool3D(...)
```

样例位于 `examples/test_aclnn_max_pool3_d.cpp`。
接口文档位于 `docs/aclnnMaxPool3D.md`。

### 3.2 需求总体设计

#### 3.2.1 host 侧设计

##### 3.2.1.1 分核策略

host 侧在 `op_host/max_pool3_d_tiling.cpp` 中计算总输出元素数：

```text
totalOut = N * outD * outH * outW * C
```

实际 block 数为：

```text
blockDim = totalOut == 0 ? 1 : min(coreNum, totalOut)
```

普通分核粒度为：

```text
normalCoreOut = ceil(totalOut / blockDim)
```

kernel 中每个核从 `blockIdx * normalCoreOut` 开始处理本核输出区间，并通过 `totalOut` 截断尾核处理量。

##### 3.2.1.2 数据分块和内存优化策略

当前 kernel 固定 tile 大小：

```text
OUTPUT_TILE_NUM = 256
UB_BLOCK_BYTES = platform::GetUbBlockSize()
outBytes = align_up(OUTPUT_TILE_NUM * sizeof(T), UB_BLOCK_BYTES)
```

LocalMemory 使用情况：

| LocalMemory | 类型 | 大小 | 用途 |
| --- | --- | --- | --- |
| `xInQue_` | `TQue<VECIN, 2>` | `2 * outBytes` | NDHWC 向量路径输入搬运 |
| `calcBuf_` | `TBuf<VECCALC>` | `outBytes` | NDHWC 向量路径保存归约结果 |
| `yOutQue_` | `TQue<VECOUT, 2>` | `2 * outBytes` | 通用路径输出 tile 和写回 |

通用路径按 256 个输出元素为一个 tile，逐元素计算最大值后写回。NDHWC 向量路径按同一输出空间位置下连续 C 维片段处理，利用连续内存搬运和向量 `Max` 完成窗口归约。

##### 3.2.1.3 tilingKey 规划策略

当前实现只设置一个模板 tilingKey：

```text
MAX_POOL3_D_TPL_SCH_MODE_GENERAL = 0
```

host 侧固定调用：

```text
context->SetTilingKey(GET_TPL_TILING_KEY(MAX_POOL3_D_TPL_SCH_MODE_GENERAL))
```

kernel 内部根据 `dataFormat`、dtype 和 C 维大小选择通用路径或 NDHWC 向量路径。

#### 3.2.2 kernel 侧设计

##### 3.2.2.1 kernel 侧实现描述

kernel 入口位于 `op_kernel/max_pool3_d.cpp`。入口读取 `MaxPool3DTilingData`，实例化 `MaxPool3DKernel<DTYPE_X>`，调用 `Init` 和 `Process`。

kernel 中包含两条计算路径：

- 通用路径 `ProcessGeneric`：按输出线性索引处理。每个输出元素调用 `DecodeOutputIndex` 解码坐标，再调用 `ComputeValue` 遍历 D/H/W 窗口，过滤 padding 外坐标并求最大值。
- NDHWC 向量路径 `ProcessNdhwcVector`：当 dtype 不是 `bfloat16`、`dataFormat=NDHWC`、`C >= VectorAlignNum()` 时启用。`VectorAlignNum()` 由 UB block 字节数和 dtype 大小计算得到。该路径对连续 channel 段搬运输入窗口数据，并使用向量 `Max` 做归约。

窗口坐标计算公式：

```text
id = od * sD + kd * dilationD - padFront
ih = oh * sH + kh * dilationH - padTop
iw = ow * sW + kw * dilationW - padLeft
```

仅当 `0 <= id < inD`、`0 <= ih < inH`、`0 <= iw < inW` 时参与最大值计算。

##### 3.2.2.2 Ascend C 实现流程图

```mermaid
graph TD
    A[aclnn调用] --> B[host读取shape和attrs]
    B --> C[推导outD/outH/outW]
    C --> D[计算totalOut和blockDim]
    D --> E[填充MaxPool3DTilingData]
    E --> F[设置tilingKey]
    F --> G[进入kernel]
    G --> H[Init GM和LocalMemory]
    H --> I{满足NDHWC向量路径?}
    I -- 是 --> J[按连续C维片段处理]
    J --> K[遍历窗口并向量Max]
    I -- 否 --> L[按输出线性区间处理]
    L --> M[逐元素解码输出坐标]
    M --> N[遍历窗口并求最大值]
    K --> O[写回y]
    N --> O
    O --> P[return]
```

##### 3.2.2.3 Ascend C 实现流程图与 TBE 流程图存在的差异点和原因

| 差异点 | TBE 实现 | 当前 Ascend C 实现 | 原因 |
| --- | --- | --- | --- |
| tilingKey | 多 tilingKey，区分 SIMT、small kernel、big kernel、big channel、ksize=1 | 单 tilingKey，kernel 内区分通用路径和 NDHWC 向量路径 | 当前实现以泛化计算路径为主，减少 host 侧分支 |
| 分核方式 | 不同 tilingKey 下采用不同任务划分 | host 按输出线性空间一维均分 | 当前实现代码中采用统一线性分核 |
| 数据搬运 | 内置 small/big kernel 有专项 UB 数据布局 | 通用路径逐元素计算，NDHWC 路径连续 C 维搬运 | 与当前 kernel 实现一致 |
| dtype | 原型包含 double | 未实现 double | 当前 op_host 仅注册 float16/float32/bfloat16 |
| NaN 比较 | SIMT 分支显式判断 `IsNan` | 通用路径和 NDHWC 向量路径均传播 NaN | 与 TBE 最大值规约语义对齐 |

### 3.3 支持硬件

Atlas A2 训练系列产品。

### 3.4 算子约束限制

- 支持 dtype：`float16/float32/bfloat16`。
- 支持逻辑格式：`NDHWC/NCDHW`。
- 输入输出 rank 必须为 5。
- `padding` 支持 `VALID/SAME/CALCULATED`。
- `ksize/strides/dilation` 长度支持 1/3/5，实际 D/H/W 值必须大于 0。
- `ksizeD*ksizeH*ksizeW <= 255`，`stridesD/H/W < 64`。
- `ceil_mode` 取值必须为 0 或 1。
- `pads` 长度固定为 6，各值非负且小于对应窗口。
- 不支持 `double`、广播、argmax 输出和反向计算。

## 四、特性交叉分析

| 特性 | 当前实现 |
| --- | --- |
| 动态 shape | host 侧根据运行时 shape 推导输出和 tiling |
| dtype | float16/float32/bfloat16 |
| format | storage format 为 ND，逻辑格式为 NDHWC/NCDHW |
| padding | VALID/SAME/CALCULATED |
| dilation | 支持 D/H/W dilation |
| ceil_mode | 支持 CALCULATED 模式下的 ceil 计算 |
| aclnn | 已提供 aclnn 两段式调用样例 |

## 五、可维可测分析

### 5.1 精度标准/性能标准

| 标准 | 描述 |
| --- | --- |
| 精度标准 | 输出满足 AscendOpTest 默认精度阈值 |
| 性能标准 | 所有核参与计算场景下性能不低于 TBE 实现的 95% |

### 5.2 兼容性分析

当前实现的 aclnn 参数顺序与 `op_api` 实现、`op_host` 属性注册顺序保持一致，输入输出 dtype 与当前
`op_host` 注册保持一致，shape 推导公式与算子原型语义保持一致。当前实现覆盖 `NDHWC/NCDHW`、
`VALID/SAME/CALCULATED`、`dilation`、`ceil_mode` 和动态 shape 场景。
