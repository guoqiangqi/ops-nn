# MaskedScatter 算子设计方案

## 一、需求背景

### 1.1 需求来源

MaskedScatter 算子是深度学习框架中高频使用的数据操作算子，核心语义为：根据布尔掩码张量 mask，将 updates 张量的元素按顺序散布到输入张量 x 中 mask 为 True 的位置，最终返回更新后的张量。该算子广泛应用于条件赋值、数据筛选、掩码更新等深度学习场景。

本方案基于昇腾算子开源仓开发要求，参考昇腾版本内置 MaskedScatter 算子的 TBE 实现，基于 Ascend C 编程语言完成功能一致的算子开发，适配 Atlas A2 训练系列硬件平台。

### 1.2 背景介绍

基于 MaskedScatter 算子历史 TBE 版本，使用 Ascend C 编程语言进行优化实现，保证算子功能、精度与原 TBE 版本完全对齐，性能满足验收要求，最终合入昇腾算子开源仓。

#### TBE 实现路径

MaskedScatter 算子实现路径为：

- **kernel 实现**：`/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/impl/dynamic/`
- **算子原型**：`/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_proto/inc/`
- **算子信息库**：`/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/config/ascend910b/`

### 1.3 算子现状分析

#### TBE 版本支持能力

通过对 MaskedScatter 算子 TBE 版本的功能分析，当前支持的能力如下：

- **支持的数据类型**：
  - x/updates/y：float、float16、int8、uint8、int16、int32、bfloat16
  - mask：bool

- **支持的数据格式**：ND（任意维度格式）
- **支持的张量维度**：1-8 维

#### TBE 实现使用的 API

MaskedScatter 算子 TBE 实现中主要使用以下 API：

| API 名称 | 功能说明 | 使用场景 |
|----------|----------|----------|
| `tvm.compute` | 定义计算逻辑 | 定义 mask 判断和元素赋值的核心计算 |
| `tvm.if_then_else` | 条件判断 | 判断 mask 是否为 True，决定使用 updates 还是 x |
| `tvm.reduce_axis` | 定义归约轴 | 计算 mask 中 True 的累计数量，用于 updates 索引 |
| `tvm.sum` | 累加计算 | 统计 mask 中 True 的个数，确定 updates 读取位置 |
| `tbe.dsl.broadcast` | 广播操作 | 处理输入数据的 shape 对齐（本算子不涉及广播） |
| `tbe.dsl.vadd` | 向量加法 | 用于索引计算的辅助操作 |
| `tbe.common.utils.get_shape_size` | 获取 shape 大小 | 计算输入张量的元素总数 |
| `tbe.common.utils.check_input_type` | 输入类型检查 | 验证输入数据类型是否符合要求 |
| `tbe.common.utils.check_shape_rule` | shape 规则检查 | 验证 x 与 mask shape 是否一致 |

**核心计算逻辑**：
```python
# 伪代码表示 TBE 实现的核心逻辑
for i in range(total_elements):
    # 使用 tvm.if_then_else 进行条件判断
    y[i] = tvm.if_then_else(
        mask[i] == True,           # 条件：mask 为 True
        updates[cumsum(mask, i)],  # True：从 updates 取元素（按累计True数索引）
        x[i]                        # False：保持原 x 值
    )
```

#### 算子语义约束

- 输入 x 与 mask 的 shape 必须完全一致，不支持广播操作
- 输入 updates 的元素总数，必须等于 mask 中值为 True 的元素总数
- 输出 y 与输入 x 的 shape、dtype 完全一致
- 实现算子泛化功能，满足各类合法输入场景的计算需求，适配泛化数据验收要求

#### TBE 版本整体执行流程

```mermaid
flowchart TD
    A[开始] --> B[Init 初始化阶段<br/>get_shape_size<br/>check_input_type<br/>check_shape_rule]
    B --> C[获取多核并行参数]
    C --> D[计算 Tiling 分块参数]
    D --> E[tilingkey 规划<br/>check_value_shape]
    E --> F{value/updates 是否为标量?}
    F -->|是: tilingkey=0| G[分支0: 无广播<br/>tvm.compute<br/>无broadcast调用]
    F -->|否: tilingkey=1| H[分支1: 有广播<br/>tbe.dsl.broadcast<br/>tvm.broadcast_to]
    G --> I[Process 阶段: 无广播]
    H --> J[Process 阶段: 有广播]
    I --> K{Tile 循环}
    J --> K
    K -->|i &lt; tileNum| L[CopyIn 阶段<br/>tbe.dsl.vadd<br/>tvm.if_then_else]
    L --> M[计算 GM 内存偏移]
    M --> N[分配 UB 内存<br/>tbe.allocate]
    O[搬运数据 GM→UB<br/>tvm.compute] --> P[数据压入输入队列]
    P --> Q[Compute 阶段<br/>tvm.compute<br/>tvm.reduce_axis<br/>tvm.sum]
    Q --> R[结果压入输出队列]
    R --> S[CopyOut 阶段]
    S --> T[搬运数据 UB→GM]
    T --> U{继续循环}
    U -->|是| K
    U -->|否| V[结束]
```

#### TBE 分支说明

根据 `tilingkey` 的值，TBE 实现分为两个分支：

| 分支 | tilingkey | 条件 | 使用的 API |
|------|------------|------|-----------|
| **分支0** | 0 | 无广播场景（x 与 mask shape 完全一致） | `tvm.compute`（无 broadcast） |
| **分支1** | 1 | 有广播场景（需要广播 updates） | `tbe.dsl.broadcast` / `tvm.broadcast_to` |

**Host 侧 tilingkey 规划逻辑**：
```cpp
// 获取 updates 输入的 shape
auto updatesShape = context->GetInputShape(2)->GetStorageShape();
uint32_t updatesElements = 1;
for (int32_t i = 0; i < updatesShape.GetDimNum(); i++) {
    updatesElements *= updatesShape.GetDim(i);
}

// 如果 updates 为标量（元素数为1），则 tilingkey=0
// 否则 tilingkey=1，需要广播处理
uint32_t tilingkey = (updatesElements == 1) ? 0 : 1;
```

**本方案实现**：同时支持分支0和分支1，tilingkey 由 Host 侧根据 updates shape 动态决定，适配泛化输入场景。

#### TBE 初始化阶段源码

TBE 初始化阶段主要完成输入张量定义、Tiling 参数计算、分支选择等工作：

```python
# TBE 初始化阶段伪代码（Python）

# 1. 获取输入 shape 和数据类型
x_shape = get_input_shape(0)           # 输入张量 x
mask_shape = get_input_shape(1)        # 布尔掩码 mask
updates_shape = get_input_shape(2)     # 更新张量 updates
x_dtype = get_input_dtype(0)           # 数据类型

# 2. 验证输入约束
check_input_type(x_dtype, [float16, float32, int8, uint8, int16, int32, bfloat16])
check_shape_rule(x_shape, mask_shape)  # x 与 mask shape 必须一致

# 3. 计算总元素数
total_elements = get_shape_size(x_shape)
updates_elements = get_shape_size(updates_shape)

# 4. 定义输入张量（tvm.placeholder）
x_tensor = tvm.placeholder(x_shape, name='x', dtype=x_dtype)
mask_tensor = tvm.placeholder(mask_shape, name='mask', dtype='bool')
updates_tensor = tvm.placeholder(updates_shape, name='updates', dtype=x_dtype)

# 5. 计算 tilingkey（Host 侧）
if updates_elements == 1:
    tilingkey = 0  # 分支0: updates 为标量
else:
    tilingkey = 1  # 分支1: updates 为张量

# 6. 根据 tilingkey 选择计算分支
if tilingkey == 0:
    # 分支0: 无广播，所有 True 位置填同一个标量值
    compute_func = compute_scalar_branch
else:
    # 分支1: 有广播，按 True 顺序依次取值
    compute_func = compute_tensor_branch

# 7. 定义输出张量
y_tensor = compute_func(x_tensor, mask_tensor, updates_tensor)

# 8. 构建计算图
schedule = tvm.create_schedule(y_tensor.op)
```

**分支0（tilingkey=0）核心计算逻辑**：
```python
# 分支0: updates 为标量，所有 mask==True 位置填同一个值
def compute_scalar_branch(x, mask, updates):
    # 获取标量值
    scalar_val = updates[0]
    
    # 定义计算：mask==True 填标量，mask==False 保持 x
    def compute_y(i):
        return tvm.if_then_else(
            mask[i] == True,
            scalar_val,           # mask==True: 填标量值
            x[i]                  # mask==False: 保持原 x 值
        )
    
    # 创建输出张量
    y = tvm.compute(x.shape, compute_y, name='y')
    return y
```

**分支1（tilingkey=1）核心计算逻辑**：
```python
# 分支1: updates 为张量，按 mask 中 True 的顺序依次取值
def compute_tensor_branch(x, mask, updates):
    # 计算 mask 中 True 的累计数量（用于 updates 索引）
    # 定义归约轴计算累计和
    reduce_axis = tvm.reduce_axis((0, x.shape[0]), name='k')
    
    # 定义计算：mask==True 按索引取 updates，mask==False 保持 x
    def compute_y(i):
        # 计算当前位置之前有多少个 True（用于 updates 索引）
        cumsum_mask = tvm.sum(
            tvm.if_then_else(mask[reduce_axis] == True, 1, 0),
            axis=reduce_axis
        )
        
        return tvm.if_then_else(
            mask[i] == True,
            updates[cumsum_mask],  # mask==True: 按累计数索引取 updates
            x[i]                   # mask==False: 保持原 x 值
        )
    
    # 创建输出张量
    y = tvm.compute(x.shape, compute_y, name='y')
    return y
```

#### 各阶段核心逻辑

**CopyIn 阶段源码**（TBE Python）：

```python
# CopyIn 阶段：GM → UB 数据搬入
# 计算 GM 内存偏移、分配 UB 内存、搬运数据

def copyin_stage(x_tensor, mask_tensor, updates_tensor, offset, data_num):
    """
    CopyIn 阶段：将数据从 GM 搬运到 UB
    
    参数：
        x_tensor: 输入张量 x
        mask_tensor: 布尔掩码 mask
        updates_tensor: 更新张量 updates
        offset: 当前 Tile 的 GM 偏移
        data_num: 当前 Tile 处理的数据量
    """
    
    # 1. 计算 GM 内存偏移
    # gmOffset = blockIdx * coreDataNum + tileIdx * tileSize
    gm_offset = offset
    
    # 2. 分配 UB 内存（tbe.allocate）
    # UB 内存大小需要 32 字节对齐
    x_ub = tbe.allocate(
        shape=(data_num,),
        dtype=x_tensor.dtype,
        name='x_ub',
        scope='local.UB'
    )
    mask_ub = tbe.allocate(
        shape=(data_num,),
        dtype='uint8',
        name='mask_ub',
        scope='local.UB'
    )
    
    # 3. 搬运数据 GM→UB（tvm.compute）
    # 使用 tvm.compute 定义数据搬运操作
    def load_x(i):
        return x_tensor[gm_offset + i]
    
    def load_mask(i):
        return tvm.cast(mask_tensor[gm_offset + i], 'uint8')
    
    x_ub_load = tvm.compute(
        (data_num,),
        load_x,
        name='x_ub_load'
    )
    mask_ub_load = tvm.compute(
        (data_num,),
        load_mask,
        name='mask_ub_load'
    )
    
    # 4. 数据压入输入队列（逻辑上的队列操作）
    return x_ub_load, mask_ub_load
```

**Compute 阶段源码**（TBE Python，分支0 + 分支1）：

```python
# Compute 阶段：UB 内核心计算（掩码匹配与元素赋值）

def compute_stage_scalar(x_ub, mask_ub, updates_tensor, data_num):
    """
    分支0: updates 为标量
    所有 mask==True 位置填同一个标量值
    """
    scalar_val = updates_tensor[0]
    
    def compute_y(i):
        return tvm.if_then_else(
            mask_ub[i] != 0,       # mask==True
            scalar_val,            # 填标量值
            x_ub[i]                # 保持 x 值
        )
    
    y_ub = tvm.compute(
        (data_num,),
        compute_y,
        name='y_ub_scalar'
    )
    return y_ub


def compute_stage_tensor(x_ub, mask_ub, updates_tensor, data_num, gm_offset):
    """
    分支1: updates 为张量
    按 mask 中 True 的顺序依次从 updates 取值
    """
    
    # 计算 mask 中 True 的累计数量（用于 updates 索引）
    reduce_axis = tvm.reduce_axis((0, data_num), name='k')
    
    def compute_y(i):
        # 计算当前位置之前有多少个 True
        cumsum_before = tvm.sum(
            tvm.if_then_else(mask_ub[reduce_axis] != 0, 1, 0),
            axis=reduce_axis
        )
        
        # 当前位置的 updates 索引 = gm_offset + cumsum_before
        updates_idx = gm_offset + cumsum_before
        
        return tvm.if_then_else(
            mask_ub[i] != 0,                    # mask==True
            updates_tensor[updates_idx],        # 按索引取 updates
            x_ub[i]                             # 保持 x 值
        )
    
    y_ub = tvm.compute(
        (data_num,),
        compute_y,
        name='y_ub_tensor'
    )
    return y_ub
```

**CopyOut 阶段源码**（TBE Python）：

```python
# CopyOut 阶段：UB → GM 数据搬出

def copyout_stage(y_ub, y_tensor, offset, data_num):
    """
    CopyOut 阶段：将计算结果从 UB 搬运到 GM
    
    参数：
        y_ub: UB 中的输出张量
        y_tensor: GM 中的输出张量
        offset: 当前 Tile 的 GM 偏移
        data_num: 当前 Tile 处理的数据量
    """
    
    # 1. 从输出队列取出计算结果（逻辑上的队列操作）
    # y_ub 已从 Compute 阶段获得
    
    # 2. 搬运数据 UB→GM（tvm.compute）
    def store_y(i):
        return y_ub[i]
    
    y_gm_store = tvm.compute(
        (data_num,),
        store_y,
        name='y_gm_store'
    )
    
    # 3. 释放输出 UB 内存（隐式释放）
    # TVM 会自动管理 UB 内存生命周期
    
    return y_gm_store
```

**Process 阶段（Tile 循环）源码**（TBE Python）：

```python
# Process 阶段：核心循环（逐 Tile 处理，实现流水并行）

def process_stage(x_tensor, mask_tensor, updates_tensor, y_tensor, 
                  tilingkey, total_elements, core_data_num, tile_num, tile_size):
    """
    Process 阶段：逐 Tile 循环处理
    
    参数：
        tilingkey: 0=标量, 1=张量
        total_elements: 总元素数
        core_data_num: 单核处理数据量
        tile_num: Tile 分块数
        tile_size: 每个 Tile 的大小
    """
    
    # 多核任务均分：每个核心处理 core_data_num 个元素
    core_offset = get_block_idx() * core_data_num
    
    # 逐 Tile 循环处理
    for tile_idx in range(tile_num):
        # 设置当前 Tile 处理数据量
        if tile_idx == tile_num - 1:
            process_data_num = core_data_num % tile_size
            if process_data_num == 0:
                process_data_num = tile_size
        else:
            process_data_num = tile_size
        
        tile_offset = core_offset + tile_idx * tile_size
        
        # 边界检查
        if tile_offset >= total_elements:
            break
        if tile_offset + process_data_num > total_elements:
            process_data_num = total_elements - tile_offset
        
        # CopyIn 阶段：GM → UB
        x_ub, mask_ub = copyin_stage(
            x_tensor, mask_tensor, updates_tensor,
            tile_offset, process_data_num
        )
        
        # Compute 阶段：根据 tilingkey 选择分支
        if tilingkey == 0:
            # 分支0: updates 为标量
            y_ub = compute_stage_scalar(
                x_ub, mask_ub, updates_tensor, process_data_num
            )
        else:
            # 分支1: updates 为张量
            y_ub = compute_stage_tensor(
                x_ub, mask_ub, updates_tensor, process_data_num, tile_offset
            )
        
        # CopyOut 阶段：UB → GM
        y_gm = copyout_stage(
            y_ub, y_tensor, tile_offset, process_data_num
        )
```

**CopyIn 阶段**：负责将全局内存 GM 中的输入张量（x、mask、updates），按当前 Tile 的分块偏移，搬运到片上 UB 内存中，并压入流水队列，为 Compute 阶段提供数据。

**Compute 阶段**：从输入队列取出数据，在 UB 内存中完成掩码匹配与元素赋值的核心计算，完成后将结果压入输出队列，释放输入内存。

**CopyOut 阶段**：从输出队列取出计算结果，将数据从 UB 内存搬运回 GM 全局内存，释放输出内存，完成当前 Tile 的处理。

---

## 二、需求分析

### 2.1 外部组件依赖

不涉及外部组件依赖。

### 2.2 内部适配模块

适配 Aclnn 接口和图模式调用，与原 TBE 算子接口完全对齐。

---

## 三、需求模块设计

### 3.1 算子原型

| 参数名 | 类别 | dtype | format | shape | 介绍 |
|--------|------|-------|--------|-------|------|
| x | 输入 | float/float16/int8/uint8/int16/int32/bfloat16 | ND | all | 待更新的输入张量，输出张量的初始值来自该张量 |
| mask | 输入 | bool | ND | 同 x | 布尔掩码张量，shape 必须与 x 完全一致，值为 True 的位置会被 updates 的元素更新 |
| updates | 输入 | 同 x | ND | all | 用于散布更新的张量，其元素总数必须等于 mask 中值为 True 的元素个数 |
| y | 输出 | 同 x | ND | 同 x | 输出张量，shape、dtype 与 x 完全一致，mask 为 True 的位置被 updates 的元素替换 |

### 3.2 输出相关约束

**支持硬件**：Atlas A2 训练系列产品

**支持的数据类型**：x/updates/y：float、float16、int8、uint8、int16、int32、bfloat16；mask：bool

**张量维度约束**：支持 1-8 维 ND 格式张量

**Shape 约束**：x 与 mask 的 shape 必须完全一致；输出 y 与 x 的 shape、dtype 完全一致

**广播约束**：不支持广播，所有输入张量不进行自动广播处理

---

## 四、需求详细设计

### 4.1 使能方式

| 框架 | 是否支持 |
|------|:--------:|
| TF训练/推理 | - |
| PyTorch训练/推理 | - |
| ATC推理 | - |
| **Aclnn直调** | **√** |
| OPAT调优 | - |
| SGAT子图切分 | - |

### 4.2 需求总体设计

#### 4.2.1 Host 侧设计

**Tiling 策略**：

当不需要广播的情况下，算子计算过程不涉及数据的维度信息，故在 host 侧将数据视为一维向量，仅考虑数据个数，不考虑数据维度信息。

核心参数计算包括：

- **单核心处理数据量**：coreDataNum = totalElements / coreNum
- **Tile 分块数**：tileNum = ceil(coreDataNum / tileSize)
- **尾块数据量**：tailDataNum = coreDataNum % tileSize
- **GM 偏移计算**：gmOffset = blockIdx * coreDataNum + tileIdx * tileSize

**任务均分**：coreNum 根据输入长度和块大小动态调整，确保每个核心处理的数据块数均匀。

**UB 内存优化**：根据 UB 内存大小和预定义的 BLOCK_SIZE 及 BUFFER_NUM，计算出每个 Tile 块的数据数量。

**Tiling Key 规划**：

- **tilingkey=0**：updates 为标量（元素数为1），所有 mask==True 位置填同一个值，无需广播
- **tilingkey=1**：updates 为张量（元素数>1），按 mask 中 True 的顺序依次取值

tilingkey 由 Host 侧根据 updates 的元素数动态决定，适配泛化输入场景。

**Host 侧核心源码（masked_scatter_tiling.cpp）**：

```cpp
// 1. 获取平台信息（UB 大小、核心数）
uint64_t ubSize;
uint32_t coreNum;
auto plat = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
plat.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
coreNum = plat.GetCoreNum();

// 2. 获取输入 shape，计算总元素数
auto xShape = context->GetInputShape(0)->GetStorageShape();
auto updatesShape = context->GetInputShape(2)->GetStorageShape();
uint32_t totalElements = 1;
for (int32_t i = 0; i < xShape.GetDimNum(); i++)
    totalElements *= static_cast<uint32_t>(xShape.GetDim(i));
uint32_t updatesElements = 1;
for (int32_t i = 0; i < updatesShape.GetDimNum(); i++)
    updatesElements *= static_cast<uint32_t>(updatesShape.GetDim(i));

// 3. 获取 dtype 长度，计算对齐单位
uint32_t typeLength = 0;
ge::TypeUtils::GetDataTypeLength(context->GetInputDesc(0)->GetDataType(), typeLength);
uint32_t alignNum = 32 / typeLength;

// 4. 确定使用核心数，计算单核处理数据量
uint32_t usedCoreNum = (totalElements < coreNum) ? totalElements : coreNum;
uint32_t coreDataNum = (totalElements + usedCoreNum - 1) / usedCoreNum;
coreDataNum = (coreDataNum + alignNum - 1) / alignNum * alignNum;

// 5. 计算 tileSize（基于 UB 内存大小）
uint64_t availUb = (ubSize > 2048) ? (ubSize - 2048) : (ubSize / 2);
uint64_t bytesPerElem = (typeLength * 2 + 1) * BUFFER_NUM;  // x + mask + y
uint32_t tileSize = static_cast<uint32_t>(availUb / bytesPerElem / alignNum * alignNum);

// 6. 计算 tileNum 和 tailDataNum
uint32_t tileNum = (coreDataNum + tileSize - 1) / tileSize;
uint32_t tailDataNum = coreDataNum % tileSize;

// 7. 计算 tilingkey：updates 为标量则 key=0，否则 key=1
uint32_t tilingKey = (updatesElements == 1) ? TILING_KEY_SCALAR : TILING_KEY_TENSOR;

// 8. 写入 Tiling 参数并设置 blockDim 和 tilingKey
tiling->totalElements = totalElements;   tiling->updatesElements = updatesElements;
tiling->coreDataNum   = coreDataNum;     tiling->tileNum         = tileNum;
tiling->tileSize      = tileSize;        tiling->tailDataNum     = tailDataNum;
tiling->coreNum       = usedCoreNum;     tiling->tilingKey       = tilingKey;
context->SetBlockDim(usedCoreNum);
context->SetTilingKey(tilingKey);
```

#### 4.2.2 Kernel 侧设计

进行 Init 和 Process 两个阶段，其中 Process 包括数据搬入（CopyIn）、计算（Compute）、搬出（CopyOut）三个阶段。

**Ascend C 实现使用的 API**：

| API 类别 | API 名称 | 功能说明 | 使用场景 |
|----------|----------|----------|----------|
| **内存管理** | `AllocTensor` | 分配 UB 片上内存 | CopyIn/Compute 阶段分配输入/输出缓冲区 |
| | `FreeTensor` | 释放 UB 内存 | Compute/CopyOut 阶段释放已使用的缓冲区 |
| **数据搬运** | `DataCopy` | GM 与 UB 之间数据搬运 | CopyIn 阶段 GM→UB，CopyOut 阶段 UB→GM |
| | `DataCopyPad` | 带填充的数据搬运 | 处理非对齐数据，保证 32 字节对齐 |
| **流水队列** | `EnQue` | 数据入队 | CopyIn 后将数据压入输入队列，Compute 后将结果压入输出队列 |
| | `DeQue` | 数据出队 | Compute 前从输入队列取数据，CopyOut 前从输出队列取结果 |
| **队列初始化** | `pipe.InitBuffer` | 初始化流水队列 | Init 阶段配置输入/输出队列的 Buffer 数量和大小 |
| **张量操作** | `GetValue` | 获取张量元素值 | Compute 阶段读取 x、mask、updates 的元素 |
| | `SetValue` | 设置张量元素值 | Compute 阶段写入 y 的元素 |
| | `SetGlobalBuffer` | 设置全局内存缓冲区 | Init 阶段绑定 GM 地址到 GlobalTensor |
| **并行控制** | `GetBlockIdx` | 获取当前核心编号 | Init 阶段获取多核并行参数 |
| | `GetBlockNum` | 获取总核心数 | Init 阶段计算任务均分 |

**Init 阶段**：
1. 获取多核并行参数：blockIdx、blockNum
2. 计算 Tiling 分块参数：coreDataNum、tileNum、tailDataNum
3. 从 Tiling 数据读取维度、数据类型等信息
4. 初始化 GlobalTensor（全局内存 GM 的输入/输出张量）
5. 初始化流水队列 pipe.InitBuffer，配置输入/输出队列

**数据格式处理**：

本算子仅支持 ND（任意维度）格式，处理逻辑如下：

1. **ND 格式特性**：ND 格式表示张量在内存中按行优先连续存储，无需格式转换，直接按内存偏移访问元素，支持 1-8 维张量。

2. **多维张量扁平化处理**：将 N 维张量视为一维连续内存（按行优先顺序），Tiling 分块基于元素总数（totalElements）进行。

3. **内存访问方式**：输入 x、mask、输出 y 按相同的元素索引访问；updates 按 mask 中 True 的顺序依次取值。

**Process 阶段（核心循环）**：

```mermaid
flowchart TD
    A[Init 阶段<br/>GetBlockIdx<br/>GetBlockNum<br/>SetGlobalBuffer<br/>pipe.InitBuffer] --> B{tilingkey 分支}
    B -->|tilingkey=0<br/>updates为标量| C[分支0: 无广播<br/>updates直接读取]
    B -->|tilingkey=1<br/>updates为张量| D[分支1: 有广播<br/>updates按索引读取]
    C --> E{Tile 循环<br/>i &lt; tileNum}
    D --> E
    E -->|是| F[CopyIn 阶段<br/>AllocTensor 分配UB内存<br/>DataCopyPad GM→UB<br/>EnQue 压入输入队列]
    F --> G[Compute 阶段<br/>DeQue 从输入队列取数据<br/>AllocTensor 分配输出UB<br/>GetValue 读取x/mask<br/>SetValue 写入y]
    G --> H{mask值判断}
    H -->|mask==True| I[GetValue 读取updates<br/>SetValue 写入y]
    H -->|mask==False| J[GetValue 读取x<br/>SetValue 写入y]
    I --> K[FreeTensor 释放输入UB<br/>EnQue 压入输出队列]
    J --> K
    K --> L[CopyOut 阶段<br/>DeQue 从输出队列取结果<br/>DataCopy UB→GM<br/>FreeTensor 释放输出UB]
    L --> M{继续循环}
    M -->|是| E
    M -->|否| N[结束]
```

**CopyIn 阶段**：
1. 计算当前 Tile 的 GM 内存偏移索引
2. AllocTensor 分配 UB 片上内存
3. DataCopy 将输入张量从 GM 搬运到 UB
4. EnQueue 将数据压入输入流水队列

**Compute 阶段**：
1. DeQueue 从输入队列取出待计算数据
2. AllocTensor 分配输出张量的 UB 内存
3. 数据类型处理：对于 MaskedScatter 的纯赋值操作，不涉及精度敏感计算，所有类型均直接计算
4. 核心算子逻辑：向量化掩码匹配与元素赋值
5. EnQueue 将计算结果压入输出流水队列
6. FreeTensor 释放输入张量的 UB 内存

**CopyOut 阶段**：
1. DeQueue 从输出队列取出计算结果
2. DataCopy 将结果从 UB 搬运到 GM 全局内存
3. FreeTensor 释放输出张量的 UB 内存

**Kernel 侧核心源码（masked_scatter.h）**：

```cpp
// ---- Init 阶段 ----
coreId_ = GetBlockIdx();                          // 获取当前核心编号
xGm_.SetGlobalBuffer((__gm__ T*)x);               // 绑定 GM 地址
maskGm_.SetGlobalBuffer((__gm__ uint8_t*)mask);
updatesGm_.SetGlobalBuffer((__gm__ T*)updates);
yGm_.SetGlobalBuffer((__gm__ T*)y);
pipe.InitBuffer(xInQue_,    BUFFER_NUM, xAllocSize);   // 初始化流水队列
pipe.InitBuffer(maskInQue_, BUFFER_NUM, maskAllocSize);
pipe.InitBuffer(yOutQue_,   BUFFER_NUM, xAllocSize);

// ---- CopyIn 阶段 ----
LocalTensor<T>       xLocal    = xInQue_.AllocTensor<T>();      // 分配 UB 内存
LocalTensor<uint8_t> maskLocal = maskInQue_.AllocTensor<uint8_t>();
DataCopyPad(xLocal,    xGm_[offset],    xCopyParams,    xPadParams);    // GM→UB
DataCopyPad(maskLocal, maskGm_[offset], maskCopyParams, maskPadParams);
xInQue_.EnQue(xLocal);       // 压入输入队列
maskInQue_.EnQue(maskLocal);

// ---- Compute 阶段（分支0: tilingkey=0, updates 为标量）----
LocalTensor<T>       xLocal    = xInQue_.DeQue<T>();            // 从队列取数据
LocalTensor<uint8_t> maskLocal = maskInQue_.DeQue<uint8_t>();
LocalTensor<T>       yLocal    = yOutQue_.AllocTensor<T>();     // 分配输出 UB
T scalarVal = updatesGm_.GetValue(0);                           // 读取标量值
for (uint32_t i = 0; i < dataNum; i++) {
    if (maskLocal.GetValue(i) != 0)                             // mask==True
        yLocal.SetValue(i, scalarVal);                          // 填入标量值
    else
        yLocal.SetValue(i, xLocal.GetValue(i));                 // 保持 x 值
}
xInQue_.FreeTensor(xLocal);   maskInQue_.FreeTensor(maskLocal); // 释放输入 UB
yOutQue_.EnQue(yLocal);                                         // 压入输出队列

// ---- Compute 阶段（分支1: tilingkey=1, updates 为张量）----
for (uint32_t i = 0; i < dataNum; i++) {
    if (maskLocal.GetValue(i) != 0) {                           // mask==True
        uint32_t updIdx = gmOffset + i;
        yLocal.SetValue(i, updatesGm_.GetValue(updIdx));        // 按索引取 updates
    } else {
        yLocal.SetValue(i, xLocal.GetValue(i));                 // 保持 x 值
    }
}

// ---- CopyOut 阶段 ----
LocalTensor<T> yLocal = yOutQue_.DeQue<T>();                    // 从队列取结果
DataCopyPad(yGm_[offset], yLocal, yCopyParams);                 // UB→GM
yOutQue_.FreeTensor(yLocal);                                    // 释放输出 UB

// ---- Process 阶段（tilingkey 分支选择）----
for (uint32_t i = 0; i < tileNum_; i++) {
    CopyIn(tileOffset, processDataNum);
    if (tilingKey_ == TILING_KEY_SCALAR)
        ComputeScalar(tileOffset, processDataNum);   // 分支0: 标量
    else
        ComputeTensor(tileOffset, processDataNum);   // 分支1: 张量
    CopyOut(tileOffset, processDataNum);
}
```

---

## 五、支持硬件

| 芯片版本 | 是否支持 |
|----------|:--------:|
| Atlas A2 训练系列产品 | **√** |

---

## 六、算子约束

- **不支持广播**：所有输入张量不进行自动广播处理，输入 shape 不一致直接报错
- **Shape 一致性**：x 与 mask 的 shape 必须完全一致
- **元素数量匹配**：updates 的元素总数必须等于 mask 中 True 的元素个数
- **输出一致性**：输出 y 与 x 的 shape、dtype 完全一致
- **泛化支持**：支持所有合法输入场景，适配泛化数据验收要求

---

## 七、特性交叉分析

### 7.1 可维可测分析

- 提供完整的单元测试用例，覆盖常规场景、边界场景、泛化输入场景等所有功能场景
- 支持所有指定数据类型、合法 shape 的测试验证
- 提供配套的性能测试工具与精度验证脚本

### 7.2 精度标准/性能标准

| 验收标准 | 描述 |
|----------|------|
| 精度标准 | 严格符合 AscendOpTest 工具默认阈值，具体为：float32 最大绝对误差 ≤ 1e-5，float16 最大绝对误差 ≤ 1e-3，整数类型精确计算 |
| 性能标准 | 1. 所有核参与计算场景下，性能不低于原 TBE 算子的 95%；<br>2. 针对 10us 以下的小 shape 场景，若存在 3us 以内的差值，将提供性能仿真图和分析结论 |

### 7.3 兼容性分析

新算子实现，与原 TBE 算子接口、功能完全对齐，不涉及兼容性问题。

---

## 八、版本信息

| 项目 | 版本 |
|------|------|
| 算子版本 | v1.0 |
| CANN 版本 | 算子开源仓指定版本 |
| 目标硬件 | Atlas A2 训练系列产品 |
| 开发语言 | Ascend C |

---

## 九、代码仓库

**上游开源仓地址**：https://gitcode.com/cann/ops-nn

**个人开发仓地址（fork 自上游开源仓）**：https://gitcode.com/gcw_3bzf0JPe/ops-nn/tree/feature/masked_scatter_readme

---

## 十、交付件说明

本设计文档为验收交付件之一，配套交付件包含：

- 算子工程完整代码
- 多组 aclnn 调用测试代码
- 全场景测试用例文档
- 测试自验证报告（含测试执行日志、精度/性能验证截图）
- 算子 README 使用文档
