# IndexFillD 算子 Ascend C 实现设计文档

## 1 需求背景

### 1.1 需求来源

通过社区任务完成开源仓 IndexFillD 算子贡献的需求，基于 IndexFillD 算子历史 TBE 版本，使用 Ascend C 编程语言进行优化实现，提升算子执行效率与硬件适配性。

### 1.2 背景介绍

#### 1.2.1 IndexFillD 算子实现优化

基于 IndexFillD 算子历史 TBE 版本的功能与逻辑，采用 Ascend C 编程语言重构实现，充分利用 Ascend AI Core 硬件特性（如 UB 双缓冲、向量化指令、多核并行），优化算子执行性能。

IndexFillD 算子（TBE）实现路径和相关 API 路径：

- 算子原型：/opt/atomgit/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/impl/ops_legacy/index_fill_d.py

- 算子信息库：/opt/atomgit/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/config/ascend910b/aic-ascend910b-ops-info-legacy.json

#### 1.2.2 IndexFillD 算子现状分析

基于 IndexFillD 算子 TBE 版本的功能分析，当前支持的能力如下：

- **数据类型支持**：输入张量 `self` 支持 float16、float32、bool 等数据格式，填充值 `value` 数据类型与输入张量保持一致。

- **精度处理**：核心计算过程保持输入数据类型原生计算（bool 类型转换为 int8_t 适配向量化指令），无精度提升/回转逻辑，保证计算结果与输入类型一致。

- **核心计算逻辑**：通过生成辅助张量 `assist1`（填充位置标 1，其余标 0）和 `assist2`（填充位置存 `value`，其余标 0），核心数学逻辑为：`output = assist1 > 0 ? assist2 : self`。

- **形状处理**：支持动态形状（Dynamic Shape）和动态秩（Unknown Rank）输入，输出张量形状与输入张量完全一致；支持负索引，算子内部自动将负索引转换为正索引。

- **原位操作支持**：通过 `inplace` 参数控制是否覆盖输入张量：`inplace=True` 时输出覆盖输入，`inplace=False` 时生成独立输出张量。

- **维度与索引约束**：填充维度 `dim` 范围为 `[-ndim, ndim)`（`ndim` 为输入张量维度数），填充索引 `index` 需在 `dim` 维度的合法范围内。

IndexFillD 算子 TBE 版本的整体流程图（核心逻辑）：

```mermaid
flowchart TD
    A["输入：self, dim, index, value, inplace"] --> B["参数校验（dim/index合法性）"]
    B --> C["负索引转正（dim/index）"]
    C --> D["生成辅助张量assist1/assist2"]
    D --> E["逐元素计算：assist1>0?assist2:self"]
    E --> F{"inplace?"}
    F -- 是 --> G["覆盖输入张量self"]
    F -- 否 --> H["输出独立张量"]
    G & H --> I["输出结果"]
```

## 2 需求分析

### 2.1 外部组件依赖

不涉及外部组件依赖，基于 Ascend C 原生接口（如 `GlobalTensor`/`LocalTensor`/`DataCopyPad`/`MicroAPI` 向量指令）实现。

### 2.2 内部适配模块

适配 Aclnn 接口和图模式调用，基于 Ascend C 开发，支持动态形状（Dynamic Shape）及动态秩（Unknown Rank）场景，兼容 TBE 版本的功能约束与输出结果。

### 2.3 算子原型

#### 2.3.1 原型设计

|名称|类别|dtype|format|shape|介绍|
|---|---|---|---|---|---|
|self|必选输入|float16, float32, bool|ND|任意形状（支持动态形状/动态秩）|待填充的输入张量，是算子的核心输入。|
|dim|必选输入|int32|-|标量|指定填充的维度，支持负索引（如 `-1` 表示最后一维）。|
|index|必选输入|int32|1D|任意长度|指定 `dim` 维度下需要填充的索引位置，支持负索引。|
|value|必选输入|与 self 数据类型一致|-|标量|填充值，需与输入张量 `self` 数据类型匹配。|
|output|必选输出|与 self 数据类型一致|ND|与 self 形状一致|填充后的输出张量；若`inplace=True`，则与 `self` 指向同一内存。|
|inplace|可选属性|bool|-|-|是否原位操作，默认值为 `False`。`True` 时覆盖输入，`False` 生成新张量。|
#### 2.3.2 相关约束

1. **维度约束**：`dim` 的取值范围必须满足 `[-self.ndim, self.ndim)`，超出范围则算子返回错误。

2. **索引约束**：`index` 中的元素转换为正索引后，必须小于 `self` 在 `dim` 维度的大小，否则返回错误。

3. **类型约束**：`value` 的数据类型必须与 `self` 完全一致；`self` 仅支持 float16、float32、bool 三种类型。

4. **形状约束**：输出张量形状与输入张量 `self` 严格一致，不支持广播或维度变化。

5. **动态形状约束**：支持动态形状/动态秩输入，Host 侧需基于运行时实际形状生成 Tiling 策略。

### 2.4 TBE流程图
![tbe indexfilld.png](https://raw.gitcode.com/user-images/assets/9344609/836d2fb2-64dc-4f2b-abc9-271a3a18f811/tbe_indexfilld.png 'tbe indexfilld.png')

## 3 需求详细设计

### 3.1 使能方式

Aclnn 直调。

### 3.2 需求总体设计

#### 3.2.1 Host 侧设计

Host 侧核心职责为参数校验、辅助张量生成、Tiling 策略制定、Kernel 侧参数传递，具体设计如下：

##### 3.2.1.1 参数校验逻辑

1. **输入张量合法性**：校验 `self` 非空、数据类型为支持的 float16/float32/bool。

2. **维度校验**：将 `dim` 转换为正索引（如 `dim=-1` 转换为 `self.ndim-1`），校验转换后 `dim` 范围在 `[0, self.ndim)`。

3. **索引校验**：遍历 `index` 中所有元素，转换为正索引后，校验每个索引 < `self.shape[dim]`。

4. **类型校验**：校验 `value` 数据类型与 `self` 一致，不一致则返回错误。

##### 3.2.1.2 辅助张量生成

基于 `self` 的形状、`dim` 和 `index`，生成两个与 `self` 同形状的辅助张量：

- `assist1`：初始化全 0，将 `dim` 维度下 `index` 指定位置的元素设为 1。

- `assist2`：初始化全 0，将 `dim` 维度下 `index` 指定位置的元素设为 `value`。

##### 3.2.1.3 Tiling 策略

遵循**满核优先 + 32 字节内存对齐**原则，最大化利用 AI Core 多核并行能力：

1. **基础参数计算**：
       

    - 获取输入张量总元素数`elem_num = ∏(self.shape[i])`；

    - 获取数据类型字节数 `input_bytes = GetTypeBytes(self.dtype)`；

    - 获取设备 AI Core 总数 `core_num = ascendcPlatform.GetCoreNum()`；

    - 定义 32 字节对齐块大小 `BLOCK_SIZE = 32`。

2. **分核策略**：
        

    - 计算总对齐块数 `total_block_num = (elem_num * input_bytes + BLOCK_SIZE - 1) // BLOCK_SIZE`；

    - 基础核块数 `every_core_block_num = total_block_num // core_num`；

    - 尾部核数量 `tail_core_num = total_block_num % core_num`；

    - 普通核处理元素数 `normal_core_data_num = (every_core_block_num * BLOCK_SIZE) // input_bytes`；

    - 尾部核处理元素数 `tail_core_data_num = ((every_core_block_num + 1) * BLOCK_SIZE) // input_bytes`；

    - 前 `tail_core_num` 个核处理 `tail_core_data_num` 个元素，其余核处理 `normal_core_data_num` 个元素；若总块数 < 核数，则强制 `core_num=1` 避免空转。

3. **UB 分块策略**：


    - 获取 UB 总大小 `ub_size = ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB)`；

    - 定义双缓冲数量 `BUFFER_NUM = 2`；

    - 根据数据类型确定 UB 单块数据量：
                

        - float32：`ub_data_num = ub_size // (sizeof(float32) * 4) // BUFFER_NUM`（预留 input/assist1/assist2/output 缓冲）；

        - float16：`ub_data_num = ub_size // (sizeof(float16) * 4) // BUFFER_NUM`；

        - bool：`ub_data_num = ub_size // (sizeof(int8_t) * 4) // BUFFER_NUM`（bool 转 int8_t 计算）；

    - 计算每核分块数：普通核 `normal_tile_num = normal_core_data_num // ub_data_num`，尾部核 `tail_tile_num = tail_core_data_num // ub_data_num`，剩余数据作为尾部块处理。

4. **TilingData 封装**：
        

    - 封装 Tiling 关键参数：`core_num`、`normal_core_data_num`、`tail_core_data_num`、`ub_data_num`、`inplace`、`dtype`；

    - TilingKey 规划：`tiling_key = GET_TPL_TILING_KEY(0)`，BlockDim 设置为最终核数。

##### 3.2.1.4 数据传递

1. 将 `self`、`assist1`、`assist2`从 Host 内存拷贝至 Device 显存；

2. 将 TilingData 序列化后传递至 Kernel 侧；

3. 启动 Kernel 核函数，指定 BlockDim 为实际使用的核数。

#### 3.2.2 Kernel 侧设计

Kernel 侧基于 Ascend C 实现，分为 `Init` 初始化阶段和 `Process` 计算阶段，核心逻辑为「双缓冲流水处理 + 向量化计算」。

##### 3.2.2.1 Kernel 侧实现描述

###### （1）Init 初始化阶段

1. 校验 `self`/`assist1`/`assist2` 的 GM 指针、TilingData 非空；

2. 从 TilingData 读取核心参数：`core_num`、`normal_core_data_num`、`tail_core_data_num`、`ub_data_num`、`inplace`、`dtype`；

3. 绑定全局内存（GM）地址：
        

    - 当前核处理的起始偏移 `core_offset = GetBlockIdx() * normal_core_data_num`；

    - `x_gm`（self）、`assist1_gm`、`assist2_gm`、`y_gm`（output）绑定至 `core_offset` 起始的 GM 地址；

4. 初始化 UB 双缓冲队列：

    - 创建 `x_queue`/`assist1_queue`/`assist2_queue`/`y_queue`，缓冲区数量 `BUFFER_NUM=2`，单缓冲区大小 `ub_data_num * input_bytes`；

    - 为双缓冲分配 UB 内存空间，保证数据搬运与计算流水执行。

###### （2）Process 计算阶段

1. **核任务判断**：若当前核索引 ≥ `core_num`，直接结束，避免空转；

2. **循环参数初始化**：
        

    - 普通核：`loop_size = normal_tile_num`，`cur_data_num = normal_core_data_num`；

    - 尾部核：`loop_size = tail_tile_num`，`cur_data_num = tail_core_data_num`；

    - 初始化偏移 `offset = 0`，单次处理数据量 `data_len = ub_data_num`；

3. **双缓冲流水处理**：
        

    - **CopyIn**：按`data_len` 从 GM 搬运 `x_gm`/`assist1_gm`/`assist2_gm` 数据至 UB 队列，通过 `DataCopyPad` 保证 32 字节对齐；

    - **Compute**：
                

        - 从 UB 队列取出 `x_local`/`assist1_local`/`assist2_local` 数据；

        - 类型适配：bool 类型转换为 int8_t，float16/float32 保持原生类型；

        - 向量化计算：
                       `// 向量比较：assist1 > 0 生成掩码
        MicroAPI::CompareScalar<DTYPE, CMPMODE::GT>(cmp_mask, assist1_local, (DTYPE)0, mask_all);
        // 向量选择：掩码为真取 assist2，否则取 x
        MicroAPI::Select(y_local, x_local, assist2_local, cmp_mask);`

        - 将计算结果 `y_local` 入队至 `y_queue`；

    - **CopyOut**：将 `y_queue` 中的结果写回 `y_gm` 全局内存；

    - 循环执行上述步骤，直至完成 `loop_size` 次普通块处理；

4. **尾部数据处理**：处理剩余未对齐的尾部数据（`cur_data_num % ub_data_num`），执行一次 `CopyIn→Compute→CopyOut`；

5. **原位操作处理**：若 `inplace=True`，将 `y_gm` 结果覆盖至 `x_gm`（输入张量），释放独立输出内存。


### 3.3 支持硬件

|支持的芯片版本|涉及勾选|
|---|---|
|香橙派OrangePi Alpro|-|
|Atlas 200I/500 A2推理产品|-|
|Atlas 800I/T A2|√|
### 3.4 算子约束限制

1. **数据类型**：输入张量 `self` 仅支持 float16、float32、bool，填充值 `value` 类型需与 `self` 一致。

2. **维度与索引**：`dim`范围为 `[-self.ndim, self.ndim)`，`index` 转换为正索引后需小于 `self.shape[dim]`。

3. **原位操作**：`inplace=True` 时输出覆盖输入张量，需确保输入张量可写；`False` 时生成独立输出张量。

4. **形状约束**：支持动态形状/动态秩输入，输出形状与输入严格一致，不支持广播或维度变化。

5. **硬件约束**：仅支持 Atlas 800I/T A2 芯片，依赖 Ascend C 对 AI Core 向量化指令的支持。
> （注：文档部分内容可能由 AI 生成）